"""
models/xgboost/baseline_train.py
---------------------------------
XGBoost baseline classifier — Phase 2 reference run.

Key methodology improvements over the original scripts:
  * Temporal split (date-based, no random shuffling)
  * Walk-forward cross-validation for hyperparameter search
  * Purge gap between train and validation folds
  * AUC evaluated on raw probabilities (not rounded labels)
  * Early stopping on every fold
  * Evaluation stratified by volatility regime

Run from the project root:
    python models/xgboost/baseline_train.py

Or override the data path:
    RAW_CSV=data/processed/training_dataset.csv python models/xgboost/baseline_train.py
"""

import os
import sys
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ---------------------------------------------------------------------------
# Path setup — allow importing from pipeline/ regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / 'pipeline'))

from splitter import temporal_split, walk_forward_splits, regime_split
from settings import OOS_START_DATE, PURGE_GAP_CANDLES, WF_N_SPLITS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    # Dataset
    'train_csv': str(PROJECT_ROOT / 'data' / 'processed' / 'training_dataset.csv'),
    'oos_csv':   str(PROJECT_ROOT / 'data' / 'processed' / 'out-of-sample_dataset.csv'),
    'date_col':  'DATE',
    'target':    'CURRENT',       # source column; TARGET = shift(-1) done below

    # XGBoost fixed parameters
    'num_boost_round':    2000,
    'early_stopping':     50,     # rounds without improvement before halting

    # Optuna search
    'n_optuna_trials':    50,     # keep low for this baseline; increase later
    'optuna_db':          str(PROJECT_ROOT / 'models' / 'xgboost' / 'optuna_baseline.db'),

    # Output
    'output_dir':         str(PROJECT_ROOT / 'models' / 'xgboost' / 'baseline_run'),
}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)s  %(message)s',
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_dataset(csv_path: str) -> pd.DataFrame:
    log.info(f"Loading: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    log.info(f"  {len(df):,} rows, {df.shape[1]} columns")
    return df


def build_target(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Create TARGET = next candle direction (shift -1 on CURRENT).
    The last row gets TARGET=NaN and is dropped.
    """
    df = df.copy()
    df['TARGET'] = df[target_col].shift(-1)
    df.dropna(subset=['TARGET'], inplace=True)
    df['TARGET'] = df['TARGET'].astype(int)
    return df


def get_features_and_target(df: pd.DataFrame, date_col: str):
    """Return X, y dropping the date column and TARGET."""
    drop_cols = [date_col, 'TARGET']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df['TARGET']
    return X, y


def evaluate(y_true, y_prob, label: str = ''):
    """Print a full evaluation report. y_prob = raw probabilities."""
    y_pred = (y_prob >= 0.5).astype(int)
    auc  = roc_auc_score(y_true, y_prob)          # on probabilities ✓
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    prefix = f"[{label}] " if label else ""
    log.info(f"{prefix}AUC={auc:.4f}  Acc={acc:.4f}  "
             f"Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}  "
             f"N={len(y_true):,}")
    return {'auc': auc, 'acc': acc, 'precision': prec, 'recall': rec, 'f1': f1}


def evaluate_by_regime(df_eval: pd.DataFrame, model, feature_cols, label=''):
    """Stratify evaluation by candle RANGE (low / mid / high volatility)."""
    if 'RANGE' not in df_eval.columns:
        return
    low, mid, high = regime_split(df_eval, range_col='RANGE')
    for regime, subset in [('low-vol', low), ('mid-vol', mid), ('high-vol', high)]:
        if len(subset) < 10:
            continue
        X_r = subset[feature_cols]
        y_r = subset['TARGET']
        d_r = xgb.DMatrix(X_r)
        prob_r = model.predict(d_r)
        evaluate(y_r, prob_r, label=f"{label} {regime}")


# ---------------------------------------------------------------------------
# Optuna objective — walk-forward CV
# ---------------------------------------------------------------------------

def make_objective(train_df, date_col, wf_splits, purge_gap):
    def objective(trial):
        param = {
            'objective':          'binary:logistic',
            'eval_metric':        'auc',
            'verbosity':          0,
            'tree_method':        'hist',
            'max_bin':            256,
            # Hyperparameters to search
            'max_depth':          trial.suggest_int('max_depth', 3, 12),
            'learning_rate':      trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'subsample':          trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree':   trial.suggest_float('colsample_bytree', 0.4, 1.0),
            'colsample_bylevel':  trial.suggest_float('colsample_bylevel', 0.4, 1.0),
            'min_child_weight':   trial.suggest_int('min_child_weight', 1, 20),
            'gamma':              trial.suggest_float('gamma', 0.0, 5.0),
            'lambda':             trial.suggest_float('lambda', 0.1, 10.0, log=True),
            'alpha':              trial.suggest_float('alpha', 0.0, 5.0),
        }

        fold_aucs = []
        for fold_train, fold_val in walk_forward_splits(
            train_df, date_col, n_splits=wf_splits, purge_gap=purge_gap
        ):
            X_tr, y_tr = get_features_and_target(fold_train, date_col)
            X_val, y_val = get_features_and_target(fold_val, date_col)

            dtrain = xgb.DMatrix(X_tr, label=y_tr)
            dval   = xgb.DMatrix(X_val, label=y_val)

            model = xgb.train(
                param, dtrain,
                num_boost_round=CONFIG['num_boost_round'],
                evals=[(dval, 'val')],
                early_stopping_rounds=CONFIG['early_stopping'],
                verbose_eval=False,
            )
            prob = model.predict(dval)
            auc  = roc_auc_score(y_val, prob)   # raw probabilities ✓
            fold_aucs.append(auc)

        mean_auc = float(np.mean(fold_aucs))
        log.info(f"  Trial {trial.number:3d}: fold AUCs={[f'{v:.4f}' for v in fold_aucs]}  mean={mean_auc:.4f}")
        return mean_auc

    return objective


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(CONFIG['output_dir'], exist_ok=True)

    # 1. Load data
    train_df = load_dataset(CONFIG['train_csv'])
    oos_df   = load_dataset(CONFIG['oos_csv'])

    # 2. Build TARGET column on both sets
    train_df = build_target(train_df, CONFIG['target'])
    oos_df   = build_target(oos_df,   CONFIG['target'])

    log.info(f"Train set: {len(train_df):,} rows after target build")
    log.info(f"OOS set:   {len(oos_df):,} rows after target build")

    # 3. Class balance check
    bal = train_df['TARGET'].value_counts(normalize=True)
    log.info(f"Target balance — Bull: {bal.get(1,0):.2%}  Bear: {bal.get(0,0):.2%}")

    # 4. Hyperparameter search via Optuna (walk-forward CV)
    log.info("=" * 60)
    log.info("OPTUNA HYPERPARAMETER SEARCH  (walk-forward CV)")
    log.info("=" * 60)
    storage_url = f"sqlite:///{CONFIG['optuna_db']}"
    study = optuna.create_study(
        direction='maximize',
        study_name='xgb_baseline',
        storage=storage_url,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(
        make_objective(train_df, CONFIG['date_col'], WF_N_SPLITS, PURGE_GAP_CANDLES),
        n_trials=CONFIG['n_optuna_trials'],
        show_progress_bar=False,
    )
    best_params = study.best_params
    log.info(f"Best CV AUC: {study.best_value:.4f}")
    log.info(f"Best params: {best_params}")

    # 5. Refit on full training set with best params
    log.info("=" * 60)
    log.info("REFITTING ON FULL TRAINING SET")
    log.info("=" * 60)
    X_train, y_train = get_features_and_target(train_df, CONFIG['date_col'])
    feature_cols = X_train.columns.tolist()

    final_params = {
        'objective':   'binary:logistic',
        'eval_metric': 'auc',
        'verbosity':   0,
        'tree_method': 'hist',
        'max_bin':     256,
        **best_params,
    }
    dtrain_full = xgb.DMatrix(X_train, label=y_train)
    final_model = xgb.train(
        final_params, dtrain_full,
        num_boost_round=CONFIG['num_boost_round'],
        verbose_eval=False,
    )

    # 6. In-sample sanity check
    prob_train = final_model.predict(dtrain_full)
    log.info("IN-SAMPLE (expect high — sanity check only):")
    evaluate(y_train, prob_train, label='in-sample')

    # 7. Out-of-sample evaluation
    log.info("=" * 60)
    log.info("OUT-OF-SAMPLE EVALUATION (held-out, never touched)")
    log.info("=" * 60)
    X_oos, y_oos = get_features_and_target(oos_df, CONFIG['date_col'])
    doos = xgb.DMatrix(X_oos[feature_cols])   # ensure same column order
    prob_oos = final_model.predict(doos)
    oos_metrics = evaluate(y_oos, prob_oos, label='OOS overall')

    # 8. Regime-stratified OOS evaluation
    log.info("REGIME-STRATIFIED OOS EVALUATION:")
    oos_eval_df = X_oos[feature_cols].copy()
    oos_eval_df['TARGET'] = y_oos.values
    if 'RANGE' in oos_eval_df.columns:
        evaluate_by_regime(oos_eval_df, final_model, feature_cols, label='OOS')
    else:
        log.warning("RANGE column not found — skipping regime-stratified eval.")

    # 9. Top-20 feature importances
    log.info("=" * 60)
    log.info("TOP 20 FEATURE IMPORTANCES (gain)")
    log.info("=" * 60)
    fi = final_model.get_score(importance_type='gain')
    fi_sorted = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:20]
    for rank, (feat, score) in enumerate(fi_sorted, 1):
        log.info(f"  {rank:2d}. {feat:<40s}  {score:.2f}")

    # 10. Save model and results
    model_path = os.path.join(CONFIG['output_dir'], 'xgb_baseline.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(final_model, f)
    log.info(f"Model saved → {model_path}")

    results = {
        'best_cv_auc':  study.best_value,
        'best_params':  best_params,
        'oos_metrics':  oos_metrics,
        'feature_importances': dict(fi_sorted),
    }
    results_path = os.path.join(CONFIG['output_dir'], 'baseline_results.txt')
    with open(results_path, 'w') as f:
        for k, v in results.items():
            f.write(f"{k}: {v}\n")
    log.info(f"Results saved → {results_path}")

    log.info("=" * 60)
    log.info("PHASE 2 COMPLETE — XGBoost Baseline")
    log.info(f"  Best CV AUC   : {study.best_value:.4f}")
    log.info(f"  OOS AUC       : {oos_metrics['auc']:.4f}")
    log.info(f"  OOS Accuracy  : {oos_metrics['acc']:.4f}")
    log.info(f"  OOS Precision : {oos_metrics['precision']:.4f}")
    log.info(f"  OOS Recall    : {oos_metrics['recall']:.4f}")
    log.info("=" * 60)


if __name__ == '__main__':
    main()
