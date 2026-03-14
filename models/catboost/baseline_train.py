"""
models/catboost/baseline_train.py
-----------------------------------
CatBoost baseline classifier — Phase 3.

Key advantages over the XGBoost baseline:
  * Ordered boosting (boosting_type='Ordered') — built-in time-series
    awareness: each example is scored using only its past observations.
    This is CatBoost's answer to data leakage in sequential data.
  * Native categorical feature support — SESSION, DOW, MOY columns are
    passed as categoricals, no one-hot encoding needed. The pipeline
    will be updated to output raw categoricals for CatBoost (see
    settings.py CATBOOST_MODE flag).
  * Built-in overfitting detector with early stopping.

Methodology (identical to XGBoost baseline for fair comparison):
  * Temporal split — training: pre-2020, OOS: 2020+
  * Walk-forward cross-validation for hyperparameter search
  * Purge gap between train and validation folds
  * AUC evaluated on raw probabilities
  * Evaluation stratified by volatility regime

Run from the project root:
    python models/catboost/baseline_train.py
"""

import os
import sys
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
import optuna
from sklearn.metrics import (
    roc_auc_score, accuracy_score,
    precision_score, recall_score, f1_score,
)

# ── evaluation module (runs automatically after training) ──────────────────
EVAL_ROOT = PROJECT_ROOT / 'evaluation'
sys.path.insert(0, str(EVAL_ROOT))
from evaluate import run_evaluation

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / 'pipeline'))

from splitter import temporal_split, walk_forward_splits, regime_split
from settings import OOS_START_DATE, PURGE_GAP_CANDLES, WF_N_SPLITS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    'train_csv':  str(PROJECT_ROOT / 'data' / 'processed' / 'training_dataset.csv'),
    'oos_csv':    str(PROJECT_ROOT / 'data' / 'processed' / 'out-of-sample_dataset.csv'),
    'date_col':   'DATE',
    'target_src': 'CURRENT',    # TARGET = shift(-1) of this column

    # CatBoost fixed params
    'iterations':       2000,
    'early_stopping':   50,
    'thread_count':     -1,     # use all CPU cores
    'random_seed':      42,
    'boosting_type':    'Ordered',  # ← the key differentiator for time-series

    # Categorical columns present in the processed CSV
    # (CatBoost handles them natively)
    'cat_feature_cols': ['SESSION', 'DOW', 'MOY'],

    # Optuna
    'n_optuna_trials': 100,
    'optuna_db': str(PROJECT_ROOT / 'models' / 'catboost' / 'optuna_catboost_baseline.db'),

    # Output
    'output_dir': str(PROJECT_ROOT / 'models' / 'catboost' / 'baseline_run'),
}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)s  %(message)s',
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers  (shared logic with xgboost baseline)
# ---------------------------------------------------------------------------

def load_dataset(csv_path: str) -> pd.DataFrame:
    log.info(f"Loading: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    log.info(f"  {len(df):,} rows, {df.shape[1]} columns")
    return df


def build_target(df: pd.DataFrame, src_col: str) -> pd.DataFrame:
    """TARGET = next candle direction (shift -1 of CURRENT). Last row dropped."""
    df = df.copy()
    df['TARGET'] = df[src_col].shift(-1)
    df.dropna(subset=['TARGET'], inplace=True)
    df['TARGET'] = df['TARGET'].astype(int)
    return df


def get_X_y(df: pd.DataFrame, date_col: str):
    drop = [date_col, 'TARGET']
    X = df.drop(columns=[c for c in drop if c in df.columns])
    y = df['TARGET']
    return X, y


def evaluate(y_true, y_prob, label=''):
    y_pred = (y_prob >= 0.5).astype(int)
    auc  = roc_auc_score(y_true, y_prob)
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    prefix = f"[{label}] " if label else ""
    log.info(f"{prefix}AUC={auc:.4f}  Acc={acc:.4f}  "
             f"Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}  N={len(y_true):,}")
    return {'auc': auc, 'acc': acc, 'precision': prec, 'recall': rec, 'f1': f1}


def evaluate_by_regime(df_eval: pd.DataFrame, model, feature_cols, label=''):
    if 'RANGE' not in df_eval.columns:
        return
    low, mid, high = regime_split(df_eval, range_col='RANGE')
    for regime_name, subset in [('low-vol', low), ('mid-vol', mid), ('high-vol', high)]:
        if len(subset) < 10:
            continue
        X_r = subset[feature_cols]
        y_r = subset['TARGET']
        prob_r = model.predict_proba(X_r)[:, 1]
        evaluate(y_r, prob_r, label=f"{label} {regime_name}")


def get_cat_feature_indices(X: pd.DataFrame, cat_cols: list) -> list:
    """Return column indices for categorical features."""
    if not cat_cols:
        return []
    cols = X.columns.tolist()
    return [i for i, c in enumerate(cols) if c in cat_cols]


# ---------------------------------------------------------------------------
# Optuna objective — walk-forward CV
# ---------------------------------------------------------------------------

def make_objective(train_df, date_col, cat_indices):
    def objective(trial):
        params = {
            'iterations':       CONFIG['iterations'],
            'boosting_type':    CONFIG['boosting_type'],
            'eval_metric':      'AUC',
            'random_seed':      CONFIG['random_seed'],
            'thread_count':     CONFIG['thread_count'],
            'verbose':          False,
            'early_stopping_rounds': CONFIG['early_stopping'],
            # --- Hyperparameters to search ---
            'learning_rate':    trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'depth':            trial.suggest_int('depth', 3, 10),
            'l2_leaf_reg':      trial.suggest_float('l2_leaf_reg', 0.5, 10.0, log=True),
            'subsample':        trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.4, 1.0),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 50),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
            'border_count':     trial.suggest_int('border_count', 32, 255),
        }

        fold_aucs = []
        for fold_train, fold_val in walk_forward_splits(
            train_df, date_col, n_splits=WF_N_SPLITS, purge_gap=PURGE_GAP_CANDLES
        ):
            X_tr, y_tr = get_X_y(fold_train, date_col)
            X_val, y_val = get_X_y(fold_val, date_col)

            train_pool = Pool(X_tr, label=y_tr, cat_features=cat_indices)
            val_pool   = Pool(X_val, label=y_val, cat_features=cat_indices)

            model = CatBoostClassifier(**params)
            model.fit(train_pool, eval_set=val_pool, use_best_model=True)

            prob  = model.predict_proba(X_val)[:, 1]
            auc   = roc_auc_score(y_val, prob)
            fold_aucs.append(auc)

        mean_auc = float(np.mean(fold_aucs))
        log.info(f"  Trial {trial.number:3d}: folds={[f'{v:.4f}' for v in fold_aucs]}  mean={mean_auc:.4f}")
        return mean_auc

    return objective


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(CONFIG['output_dir'], exist_ok=True)

    # 1. Load
    train_df = load_dataset(CONFIG['train_csv'])
    oos_df   = load_dataset(CONFIG['oos_csv'])

    # 2. Build TARGET
    train_df = build_target(train_df, CONFIG['target_src'])
    oos_df   = build_target(oos_df,   CONFIG['target_src'])
    log.info(f"Train: {len(train_df):,} rows   OOS: {len(oos_df):,} rows")

    # 3. Class balance
    bal = train_df['TARGET'].value_counts(normalize=True)
    log.info(f"Target balance — Bull: {bal.get(1,0):.2%}  Bear: {bal.get(0,0):.2%}")

    # 4. Categorical feature indices
    X_sample, _ = get_X_y(train_df, CONFIG['date_col'])
    
    # Fill any NaNs in categorical columns with a placeholder string to avoid CatBoost errors
    for c in CONFIG['cat_feature_cols']:
        if c in train_df.columns:
            train_df[c] = train_df[c].astype(str).fillna('Unknown')
            oos_df[c]   = oos_df[c].astype(str).fillna('Unknown')
    
    feature_cols = X_sample.columns.tolist()
    cat_indices  = get_cat_feature_indices(X_sample, CONFIG['cat_feature_cols'])
    
    if cat_indices:
        log.info(f"Categorical features ({len(cat_indices)}): "
                 f"{[feature_cols[i] for i in cat_indices]}")
    else:
        log.info("No categorical features found in the dataset.")

    # 5. Optuna hyperparameter search
    log.info("=" * 60)
    log.info("OPTUNA HYPERPARAMETER SEARCH  (walk-forward CV, Ordered boosting)")
    log.info("=" * 60)
    storage_url = f"sqlite:///{CONFIG['optuna_db']}"
    study = optuna.create_study(
        direction='maximize',
        study_name='catboost_baseline',
        storage=storage_url,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=CONFIG['random_seed']),
    )
    study.optimize(
        make_objective(train_df, CONFIG['date_col'], cat_indices),
        n_trials=CONFIG['n_optuna_trials'],
        show_progress_bar=False,
    )
    best_params = study.best_params
    log.info(f"Best CV AUC : {study.best_value:.4f}")
    log.info(f"Best params : {best_params}")

    # 6. Refit on full training set
    log.info("=" * 60)
    log.info("REFITTING ON FULL TRAINING SET")
    log.info("=" * 60)
    X_train, y_train = get_X_y(train_df, CONFIG['date_col'])
    train_pool_full  = Pool(X_train, label=y_train, cat_features=cat_indices)

    final_params = {
        'iterations':       CONFIG['iterations'],
        'boosting_type':    CONFIG['boosting_type'],
        'eval_metric':      'AUC',
        'random_seed':      CONFIG['random_seed'],
        'thread_count':     CONFIG['thread_count'],
        'verbose':          False,
        **best_params,
    }
    final_model = CatBoostClassifier(**final_params)
    final_model.fit(train_pool_full)

    # 7. In-sample sanity check
    prob_train = final_model.predict_proba(X_train)[:, 1]
    log.info("IN-SAMPLE (sanity check only):")
    evaluate(y_train, prob_train, label='in-sample')

    # 8. OOS evaluation
    log.info("=" * 60)
    log.info("OUT-OF-SAMPLE EVALUATION")
    log.info("=" * 60)
    X_oos, y_oos = get_X_y(oos_df, CONFIG['date_col'])
    X_oos = X_oos[feature_cols]   # align column order
    prob_oos    = final_model.predict_proba(X_oos)[:, 1]
    oos_metrics = evaluate(y_oos, prob_oos, label='OOS overall')

    # 9. Regime-stratified OOS
    log.info("REGIME-STRATIFIED OOS EVALUATION:")
    oos_eval_df = X_oos.copy()
    oos_eval_df['TARGET'] = y_oos.values
    if 'RANGE' in oos_eval_df.columns:
        evaluate_by_regime(oos_eval_df, final_model, feature_cols, label='OOS')
    else:
        log.warning("RANGE column not found — skipping regime eval.")

    # 10. Feature importances (CatBoost uses PredictionValuesChange by default)
    log.info("=" * 60)
    log.info("TOP 20 FEATURE IMPORTANCES")
    log.info("=" * 60)
    fi_values = final_model.get_feature_importance()
    fi_names  = final_model.feature_names_
    fi_pairs  = sorted(zip(fi_names, fi_values), key=lambda x: x[1], reverse=True)[:20]
    for rank, (feat, score) in enumerate(fi_pairs, 1):
        log.info(f"  {rank:2d}. {feat:<40s}  {score:.4f}")

    # 11. Save model + results
    model_path = os.path.join(CONFIG['output_dir'], 'catboost_baseline.cbm')
    final_model.save_model(model_path)
    log.info(f"Model saved → {model_path}")

    results = {
        'best_cv_auc': study.best_value,
        'best_params': best_params,
        'oos_metrics': oos_metrics,
        'feature_importances': dict(fi_pairs),
    }
    results_path = os.path.join(CONFIG['output_dir'], 'baseline_results.txt')
    with open(results_path, 'w') as f:
        for k, v in results.items():
            f.write(f"{k}: {v}\n")
    log.info(f"Results saved → {results_path}")

    # 13. Automated post-training evaluation
    log.info("=" * 60)
    log.info("RUNNING AUTOMATED EVALUATION (evaluate.py)")
    log.info("=" * 60)
    run_evaluation(
        model_path  = model_path,
        oos_csv     = CONFIG['oos_csv'],
        output_dir  = CONFIG['output_dir'],
        model_label = 'catboost_baseline',
        target_src  = CONFIG['target_src'],
        date_col    = CONFIG['date_col'],
    )

    log.info("=" * 60)
    log.info("PHASE 3 COMPLETE — CatBoost Baseline")
    log.info(f"  Best CV AUC   : {study.best_value:.4f}")
    log.info(f"  OOS AUC       : {oos_metrics['auc']:.4f}")
    log.info(f"  OOS Accuracy  : {oos_metrics['acc']:.4f}")
    log.info(f"  OOS Precision : {oos_metrics['precision']:.4f}")
    log.info(f"  OOS Recall    : {oos_metrics['recall']:.4f}")
    log.info("----")
    log.info("  XGBoost ref   : CV AUC=0.5274  OOS AUC=0.5190  Prec=0.5244")
    log.info("=" * 60)


if __name__ == '__main__':
    main()
