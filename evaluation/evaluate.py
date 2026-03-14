"""
evaluation/evaluate.py
-----------------------
Automated post-training evaluation for CatBoost models.
Called directly from baseline_train.py — zero manual steps required.

Implements 5 robustness fixes:
  1. Probability calibration     — Isotonic regression on val-OOS
  2. Validation / holdout split  — 2020 selects thresholds, 2021 verifies
  3. Regime gate                 — skip mid-vol trades in the sweep
  4. Confidence intervals        — Wilson score interval on precision
  5. Pip-weighted profitability  — RANGE-sized wins/losses minus spread cost

Output structure (inside output_dir/results/):
  summary.json
  threshold_sweep.csv              # val-OOS, calibrated probs
  threshold_sweep_gated.csv        # + regime gate applied
  holdout_verification.csv         # best thresholds checked on true holdout
  regime_metrics.csv
  calibration/
    calibrator.pkl
    reliability_diagram.png
  equity_curves/                   # count-based (+1/-1)
  equity_pip_weighted/             # RANGE-weighted, spread-adjusted
"""

import os, sys, json, logging, pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
from scipy import stats as scipy_stats

# ── pipeline imports ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'pipeline'))
from splitter import regime_split
from settings import HOLDOUT_START_DATE, SPREAD_COST_PIPS

log = logging.getLogger(__name__)

DARK_BG  = '#0d1117'
DARK_FIG = '#161b22'


# ═══════════════════════════════════════════════════════════════════════════
# 1. Data loading
# ═══════════════════════════════════════════════════════════════════════════

def load_model(model_path: str) -> CatBoostClassifier:
    model = CatBoostClassifier()
    model.load_model(model_path)
    log.info(f"Loaded model: {model_path}")
    return model


def load_oos_data(csv_path: str, target_src: str = 'CURRENT',
                  date_col: str = 'DATE') -> pd.DataFrame:
    """Load OOS CSV, build TARGET = shift(-1) of target_src."""
    df = pd.read_csv(csv_path, low_memory=False)
    for c in ['SESSION', 'DOW', 'MOY']:
        if c in df.columns:
            df[c] = df[c].astype(str).fillna('Unknown')
    df['TARGET'] = df[target_src].shift(-1)
    df.dropna(subset=['TARGET'], inplace=True)
    df['TARGET'] = df['TARGET'].astype(int)
    df['_date'] = pd.to_datetime(df[date_col])
    return df


def split_val_holdout(df: pd.DataFrame,
                      holdout_start: str = HOLDOUT_START_DATE
                      ) -> tuple:
    """Split OOS DataFrame into (val_df, holdout_df) by date."""
    cut = pd.to_datetime(holdout_start)
    val = df[df['_date'] < cut].copy()
    hold = df[df['_date'] >= cut].copy()
    log.info(f"Val-OOS:  {len(val):,} rows  ({val['DATE'].min()} → {val['DATE'].max()})")
    log.info(f"Holdout:  {len(hold):,} rows  ({hold['DATE'].min()} → {hold['DATE'].max()})")
    return val, hold


def get_X_y(df: pd.DataFrame, feature_cols: list,
            date_col: str = 'DATE') -> tuple:
    drop = [date_col, 'TARGET', '_date']
    X = df.drop(columns=[c for c in drop if c in df.columns])[feature_cols]
    y = df['TARGET'].reset_index(drop=True)
    return X.reset_index(drop=True), y


# ═══════════════════════════════════════════════════════════════════════════
# 2. Probability calibration  (Fix 1)
# ═══════════════════════════════════════════════════════════════════════════

def calibrate(raw_prob_val: np.ndarray, y_val: np.ndarray,
              raw_prob_apply: np.ndarray,
              output_dir: str) -> tuple:
    """
    Fit isotonic regression on val-OOS raw scores, apply to target set.
    Returns (calibrated_prob_apply, calibrator).
    Saves calibrator.pkl + reliability diagram.
    """
    cal = IsotonicRegression(out_of_bounds='clip')
    cal.fit(raw_prob_val, y_val)
    cal_prob = cal.predict(raw_prob_apply)

    # Reliability diagram
    calib_dir = os.path.join(output_dir, 'calibration')
    os.makedirs(calib_dir, exist_ok=True)
    _plot_reliability(raw_prob_val, y_val, cal, calib_dir)

    # Save calibrator
    cal_path = os.path.join(calib_dir, 'calibrator.pkl')
    with open(cal_path, 'wb') as f:
        pickle.dump(cal, f)
    log.info(f"  Calibrator saved → {cal_path}")
    return cal_prob, cal


def _plot_reliability(raw_prob: np.ndarray, y_true: np.ndarray,
                      calibrator, output_dir: str, n_bins: int = 10):
    """Reliability diagram — before and after calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(DARK_FIG)

    for ax, probs, title in [
        (axes[0], raw_prob,              'Before calibration (raw scores)'),
        (axes[1], calibrator.predict(raw_prob), 'After calibration (isotonic)'),
    ]:
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centres, frac_pos = [], []
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (probs >= lo) & (probs < hi)
            if mask.sum() < 5:
                continue
            bin_centres.append((lo + hi) / 2)
            frac_pos.append(y_true[mask].mean())

        ax.set_facecolor(DARK_BG)
        ax.plot([0, 1], [0, 1], '--', color='#555', lw=1)
        ax.bar(bin_centres, frac_pos, width=0.08, alpha=0.7,
               color='#7c3aed', label='Model')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(title, color='white', fontsize=10)
        ax.set_xlabel('Mean predicted score', color='white')
        ax.set_ylabel('Fraction positive (actual)', color='white')
        ax.tick_params(colors='white')
        for sp in ax.spines.values():
            sp.set_edgecolor('#333')

    fig.suptitle('Probability Calibration Check', color='white', fontsize=12)
    fig.tight_layout()
    path = os.path.join(output_dir, 'reliability_diagram.png')
    fig.savefig(path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info(f"  Reliability diagram → {path}")


# ═══════════════════════════════════════════════════════════════════════════
# 3. Confidence intervals  (Fix 4)
# ═══════════════════════════════════════════════════════════════════════════

def wilson_ci(precision: float, n: int, z: float = 1.96) -> tuple:
    """
    Wilson score confidence interval for a proportion.
    More accurate than normal approx, especially at small N.
    Returns (lower, upper).
    """
    if n == 0:
        return (0.0, 1.0)
    p = precision
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (round(max(0, centre - margin), 4),
            round(min(1, centre + margin), 4))


# ═══════════════════════════════════════════════════════════════════════════
# 4. Threshold sweep  (Fix 3 regime gate inside)
# ═══════════════════════════════════════════════════════════════════════════

def threshold_sweep(y_true: pd.Series, y_prob: np.ndarray,
                    range_col: Optional[pd.Series] = None,
                    regime_labels: Optional[pd.Series] = None,
                    apply_regime_gate: bool = False,
                    start: float = 0.50, stop: float = 0.99,
                    step: float = 0.01) -> pd.DataFrame:
    """
    Sweep thresholds. Optionally apply regime gate (skip mid-vol candles).
    Adds Wilson CI columns.
    """
    rows = []
    thresholds = np.arange(start, stop + step / 2, step)

    for t in thresholds:
        eligible = np.ones(len(y_true), dtype=bool)

        if apply_regime_gate and regime_labels is not None:
            eligible = (regime_labels != 'mid-vol').values

        signal   = (y_prob >= t) & eligible
        n_trades = int(signal.sum())
        if n_trades == 0:
            continue

        prec   = float(y_true[signal].sum() / n_trades)
        cover  = float(n_trades / len(y_true))
        ci_lo, ci_hi = wilson_ci(prec, n_trades)

        row = {
            'threshold':  round(t, 4),
            'precision':  round(prec, 4),
            'ci_lower':   ci_lo,
            'ci_upper':   ci_hi,
            'coverage':   round(cover, 4),
            'num_trades': n_trades,
        }
        if apply_regime_gate and regime_labels is not None:
            row['trades_skipped'] = int((~eligible).sum())
        rows.append(row)

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# 5. Pip-weighted equity  (Fix 5)
# ═══════════════════════════════════════════════════════════════════════════

def pip_weighted_equity(y_true: pd.Series, y_prob: np.ndarray,
                        range_pips: pd.Series, threshold: float,
                        spread_cost: float = SPREAD_COST_PIPS,
                        regime_labels: Optional[pd.Series] = None,
                        apply_regime_gate: bool = False) -> pd.Series:
    """
    Net pip P&L per candle at a given threshold.
    Win:  +range - spread_cost
    Loss: -range - spread_cost
    No trade: 0
    """
    eligible = np.ones(len(y_true), dtype=bool)
    if apply_regime_gate and regime_labels is not None:
        eligible = (regime_labels != 'mid-vol').values

    signal    = (y_prob >= threshold) & eligible
    wins      = signal & (y_true == 1)
    losses    = signal & (y_true == 0)

    pnl = pd.Series(0.0, index=y_true.index)
    pnl[wins]   =  range_pips[wins].values  - spread_cost
    pnl[losses] = -range_pips[losses].values - spread_cost
    return pnl


def pip_equity_stats(pnl: pd.Series) -> dict:
    """Summary stats for a pip P&L series."""
    cum = pnl.cumsum()
    gross_wins   = pnl[pnl > 0].sum()
    gross_losses = abs(pnl[pnl < 0].sum())
    n_trades     = int((pnl != 0).sum())
    # Maximum drawdown
    roll_max  = cum.cummax()
    drawdowns = cum - roll_max
    max_dd    = float(drawdowns.min())

    return {
        'total_pips':          round(float(cum.iloc[-1]), 1),
        'avg_pips_per_trade':  round(float(pnl[pnl != 0].mean()), 2) if n_trades else 0,
        'max_drawdown_pips':   round(max_dd, 1),
        'profit_factor':       round(gross_wins / gross_losses, 3) if gross_losses > 0 else float('inf'),
        'spread_impact_pct':   round((SPREAD_COST_PIPS * n_trades) / gross_wins * 100, 1) if gross_wins > 0 else None,
        'n_trades':            n_trades,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Plotting helpers
# ═══════════════════════════════════════════════════════════════════════════

def _dark_ax(ax):
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors='white')
    for sp in ax.spines.values():
        sp.set_edgecolor('#333')


def plot_count_equity(y_true, y_prob, band_rows, band_pct, output_path,
                      ci_col=True):
    """Count-based cumulative +1/-1 equity curves."""
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor(DARK_FIG)
    _dark_ax(ax)
    colors = plt.cm.plasma(np.linspace(0.2, 0.9, max(len(band_rows), 1)))
    for (_, row), color in zip(band_rows.iterrows(), colors):
        t = row['threshold']
        binary  = (y_prob >= t).astype(int)
        correct = ((binary == 1) & (y_true == 1)).astype(int)
        wrong   = ((binary == 1) & (y_true == 0)).astype(int) * -1
        eq      = (correct + wrong).cumsum().reset_index(drop=True)
        ci_str  = f"  CI=[{row['ci_lower']:.0%},{row['ci_upper']:.0%}]" if ci_col else ""
        label   = (f"t={t:.2f}  Prec={row['precision']:.0%}{ci_str}  "
                   f"N={row['num_trades']}")
        ax.plot(eq, color=color, lw=1.5, label=label)
    ax.axhline(0, color='white', lw=0.5, ls='--', alpha=0.4)
    ax.set_title(f"Count Equity — Precision Band {band_pct:.0%}",
                 color='white', fontsize=12)
    ax.set_xlabel("OOS candle", color='white')
    ax.set_ylabel("Cumulative trades (+1/-1)", color='white')
    ax.legend(fontsize=7, loc='upper left',
              facecolor='#1a1a2e', labelcolor='white', framealpha=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info(f"  Count equity → {output_path}")


def plot_pip_equity(y_true, y_prob, range_pips, band_rows, band_pct,
                    output_path, spread_cost, regime_labels=None,
                    apply_gate=False):
    """Pip-weighted equity curves."""
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor(DARK_FIG)
    _dark_ax(ax)
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, max(len(band_rows), 1)))
    for (_, row), color in zip(band_rows.iterrows(), colors):
        t   = row['threshold']
        pnl = pip_weighted_equity(y_true, y_prob, range_pips, t,
                                  spread_cost, regime_labels, apply_gate)
        cum = pnl.cumsum().reset_index(drop=True)
        stats = pip_equity_stats(pnl)
        label = (f"t={t:.2f}  "
                 f"Net={stats['total_pips']:+.0f}p  "
                 f"PF={stats['profit_factor']:.2f}  "
                 f"DD={stats['max_drawdown_pips']:.0f}p  "
                 f"Sprd={stats['spread_impact_pct']}%")
        ax.plot(cum, color=color, lw=1.5, label=label)
    ax.axhline(0, color='white', lw=0.5, ls='--', alpha=0.4)
    gate_tag = " [Regime Gated]" if apply_gate else ""
    ax.set_title(f"Pip-Weighted Equity — Precision Band {band_pct:.0%}{gate_tag}",
                 color='white', fontsize=12)
    ax.set_xlabel("OOS candle", color='white')
    ax.set_ylabel("Cumulative Net Pips", color='white')
    ax.legend(fontsize=7, loc='upper left',
              facecolor='#1a1a2e', labelcolor='white', framealpha=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info(f"  Pip equity → {output_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Regime evaluation
# ═══════════════════════════════════════════════════════════════════════════

def get_regime_labels(df: pd.DataFrame) -> Optional[pd.Series]:
    """Returns a Series of 'low-vol'/'mid-vol'/'high-vol' labels per row."""
    if 'RANGE' not in df.columns:
        return None
    low, mid, high = regime_split(df.reset_index(drop=True), range_col='RANGE')
    labels = pd.Series('mid-vol', index=range(len(df)))
    labels.iloc[low.index]  = 'low-vol'
    labels.iloc[high.index] = 'high-vol'
    return labels


def evaluate_by_regime(df, X, y, model, prob) -> pd.DataFrame:
    if 'RANGE' not in df.columns:
        log.warning("RANGE column not found — skipping regime evaluation.")
        return pd.DataFrame()
    low, mid, high = regime_split(df, range_col='RANGE')
    records = []
    for regime_name, subset in [('low-vol', low), ('mid-vol', mid), ('high-vol', high)]:
        if len(subset) < 20:
            continue
        idx   = subset.index
        y_r   = y.iloc[idx]
        prob_r = prob[idx]
        auc  = roc_auc_score(y_r, prob_r)
        prec = precision_score(y_r, (prob_r >= 0.5).astype(int), zero_division=0)
        rec  = recall_score(y_r, (prob_r >= 0.5).astype(int), zero_division=0)
        ci_lo, ci_hi = wilson_ci(prec, len(y_r))
        records.append({
            'regime': regime_name, 'n': len(y_r),
            'auc': round(auc, 4),
            'precision_at_50': round(prec, 4),
            'prec_ci_lower': ci_lo, 'prec_ci_upper': ci_hi,
            'recall_at_50': round(rec, 4),
        })
        log.info(f"  [{regime_name}] n={len(y_r):,}  AUC={auc:.4f}  "
                 f"Prec={prec:.4f} [{ci_lo:.4f}–{ci_hi:.4f}]")
    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════

def run_evaluation(
    model_path:  str,
    oos_csv:     str,
    output_dir:  str,
    model_label: str  = 'catboost',
    target_src:  str  = 'CURRENT',
    date_col:    str  = 'DATE',
    acc_bands:   Optional[list] = None,
    min_trades:  int  = 140,
    spread_cost: float = SPREAD_COST_PIPS,
):
    if acc_bands is None:
        acc_bands = [0.54, 0.55, 0.56, 0.57, 0.58]

    results_dir      = os.path.join(output_dir, 'results')
    equity_dir       = os.path.join(results_dir, 'equity_curves')
    pip_dir          = os.path.join(results_dir, 'equity_pip_weighted')
    pip_gated_dir    = os.path.join(results_dir, 'equity_pip_gated')
    for d in [equity_dir, pip_dir, pip_gated_dir]:
        os.makedirs(d, exist_ok=True)

    log.info("=" * 60)
    log.info("POST-TRAINING EVALUATION — CatBoost (5 robustness fixes)")
    log.info("=" * 60)

    # ── 1. Load ────────────────────────────────────────────────────────────
    model = load_model(model_path)
    full_df = load_oos_data(oos_csv, target_src, date_col)
    feature_cols = list(model.feature_names_)
    val_df, hold_df = split_val_holdout(full_df)

    X_val,  y_val  = get_X_y(val_df,  feature_cols, date_col)
    X_hold, y_hold = get_X_y(hold_df, feature_cols, date_col)

    # Raw probabilities
    raw_val  = model.predict_proba(X_val)[:, 1]
    raw_hold = model.predict_proba(X_hold)[:, 1]

    # ── 2. Calibration (Fix 1) ── fit on val, apply to holdout ─────────────
    log.info("Calibrating probabilities (isotonic regression on val-OOS)…")
    cal_hold, calibrator = calibrate(raw_val, y_val.values,
                                     raw_hold, results_dir)

    # Also calibrate val itself for threshold sweep
    cal_val = calibrator.predict(raw_val)

    # ── 3. Overall metrics (val-OOS, calibrated) ───────────────────────────
    auc_val  = roc_auc_score(y_val, cal_val)
    prec_val = precision_score(y_val, (cal_val >= 0.5).astype(int), zero_division=0)
    rec_val  = recall_score(y_val,  (cal_val >= 0.5).astype(int), zero_division=0)
    log.info(f"Val-OOS (calibrated):  AUC={auc_val:.4f}  "
             f"Prec={prec_val:.4f}  Rec={rec_val:.4f}")

    auc_hold  = roc_auc_score(y_hold, cal_hold)
    prec_hold = precision_score(y_hold, (cal_hold >= 0.5).astype(int), zero_division=0)
    rec_hold  = recall_score(y_hold,  (cal_hold >= 0.5).astype(int), zero_division=0)
    log.info(f"Holdout (calibrated):  AUC={auc_hold:.4f}  "
             f"Prec={prec_hold:.4f}  Rec={rec_hold:.4f}")

    # ── 4. Regime labels ───────────────────────────────────────────────────
    val_reset  = val_df.reset_index(drop=True)
    hold_reset = hold_df.reset_index(drop=True)
    regime_val  = get_regime_labels(val_reset)
    regime_hold = get_regime_labels(hold_reset)

    # ── 5. Threshold sweeps (Fix 2 + 3 + 4) ────────────────────────────────
    log.info("Running threshold sweeps on val-OOS (calibrated)…")
    sweep_df = threshold_sweep(y_val, cal_val,
                               apply_regime_gate=False)
    sweep_gated_df = threshold_sweep(y_val, cal_val,
                                     regime_labels=regime_val,
                                     apply_regime_gate=True)
    sweep_df.to_csv(os.path.join(results_dir, 'threshold_sweep.csv'), index=False)
    sweep_gated_df.to_csv(os.path.join(results_dir, 'threshold_sweep_gated.csv'), index=False)
    log.info(f"  Sweeps saved ({len(sweep_df)} rows each)")

    # --- Find "Bankable" Target Threshold ---
    # We want the threshold with the highest lower confidence bound on precision,
    # provided it meets our minimum trade count for statistical power.
    candidate_rows = sweep_df[sweep_df['num_trades'] >= min_trades]
    
    bankable_threshold = None
    best_bankable = None
    if not candidate_rows.empty:
        best_bankable = candidate_rows.sort_values('ci_lower', ascending=False).iloc[0]
        bankable_threshold = best_bankable['threshold']
        log.info("*" * 60)
        log.info(f"🚀 SCARCE HIGH-CONFIDENCE THRESHOLD FOUND: {bankable_threshold:.2f} 🚀")
        log.info(f"   Precision: {best_bankable['precision']:.4f}  "
                 f"CI: [{best_bankable['ci_lower']:.4f}–{best_bankable['ci_upper']:.4f}]")
        log.info(f"   Trades: {best_bankable['num_trades']}  Coverage: {best_bankable['coverage']:.1%}")
        log.info("*" * 60)
    else:
        log.warning(f"No thresholds found with >= {min_trades} trades.")

    # ── 6. Regime evaluation ───────────────────────────────────────────────
    log.info("Regime-stratified evaluation (val-OOS)…")
    val_X_for_regime = val_reset.copy()
    val_X_for_regime['TARGET'] = y_val.values
    regime_df = evaluate_by_regime(val_X_for_regime, X_val, y_val, model, cal_val)
    if not regime_df.empty:
        regime_df.to_csv(os.path.join(results_dir, 'regime_metrics.csv'), index=False)

    # ── 7. Range pips for pip-weighted equity ──────────────────────────────
    range_val  = val_reset['RANGE'].reset_index(drop=True) if 'RANGE' in val_reset.columns \
                 else pd.Series(np.ones(len(y_val)) * 20)
    range_hold = hold_reset['RANGE'].reset_index(drop=True) if 'RANGE' in hold_reset.columns \
                 else pd.Series(np.ones(len(y_hold)) * 20)

    # ── 8. Equity curves + holdout verification per band ──────────────────
    log.info("Generating equity curves per precision band…")
    best_per_band = {}
    holdout_verification = []

    for band in acc_bands:
        bup = band + 0.01

        # — unfiltered band rows from val sweep
        band_rows = sweep_df[
            (sweep_df['precision'] >= band) &
            (sweep_df['precision'] <  bup) &
            (sweep_df['num_trades'] >= min_trades)
        ].copy()

        # — gated band rows (from gated sweep)
        band_rows_g = sweep_gated_df[
            (sweep_gated_df['precision'] >= band) &
            (sweep_gated_df['precision'] <  bup) &
            (sweep_gated_df['num_trades'] >= min_trades)
        ].copy()

        band_label = f"{int(band * 100)}pct"

        if not band_rows.empty:
            # Count equity (val-OOS)
            plot_count_equity(y_val, cal_val, band_rows, band,
                              os.path.join(equity_dir, f'equity_{band_label}.png'))
            # Pip equity (val-OOS)
            plot_pip_equity(y_val, cal_val, range_val, band_rows, band,
                            os.path.join(pip_dir, f'pip_{band_label}.png'),
                            spread_cost)
        if not band_rows_g.empty:
            # Pip equity gated (val-OOS)
            plot_pip_equity(y_val, cal_val, range_val, band_rows_g, band,
                            os.path.join(pip_gated_dir, f'pip_gated_{band_label}.png'),
                            spread_cost, regime_val, apply_gate=True)

        # — best threshold = most trades in band
        src = band_rows if not band_rows.empty else band_rows_g
        if src.empty:
            log.info(f"  Band {band:.0%}: no thresholds found.")
            continue

        best = src.sort_values('num_trades', ascending=False).iloc[0]
        t_best = best['threshold']
        best_per_band[f"{band:.0%}"] = best.to_dict()

        # — holdout verification (Fix 2)
        hold_signal = (cal_hold >= t_best)
        n_hold      = int(hold_signal.sum())
        if n_hold >= 10:
            prec_h = float(y_hold[hold_signal].sum() / n_hold)
            ci_lo, ci_hi = wilson_ci(prec_h, n_hold)
            pnl_h  = pip_weighted_equity(y_hold, cal_hold, range_hold,
                                         t_best, spread_cost)
            stats_h = pip_equity_stats(pnl_h)
            holdout_verification.append({
                'band': f"{band:.0%}",
                'threshold':        t_best,
                'val_precision':    float(best['precision']),
                'val_ci_lower':     float(best['ci_lower']),
                'val_ci_upper':     float(best['ci_upper']),
                'holdout_n':        n_hold,
                'holdout_precision': round(prec_h, 4),
                'holdout_ci_lower': ci_lo,
                'holdout_ci_upper': ci_hi,
                'holdout_total_pips': stats_h['total_pips'],
                'holdout_profit_factor': stats_h['profit_factor'],
                'holdout_max_dd_pips': stats_h['max_drawdown_pips'],
                'holdout_spread_impact_pct': stats_h['spread_impact_pct'],
            })
            log.info(f"  Holdout verification [{band:.0%} @ t={t_best:.2f}]: "
                     f"Prec={prec_h:.4f} [{ci_lo:.4f}–{ci_hi:.4f}]  "
                     f"Pips={stats_h['total_pips']:+.0f}  "
                     f"PF={stats_h['profit_factor']:.2f}")
                     
    # ── 8.5 Verify Bankable Threshold ──────────────────────────────────────
    if bankable_threshold is not None:
        hold_signal = (cal_hold >= bankable_threshold)
        n_hold = int(hold_signal.sum())
        if n_hold > 0:
            prec_h = float(y_hold[hold_signal].sum() / n_hold)
            ci_lo, ci_hi = wilson_ci(prec_h, n_hold)
            pnl_h = pip_weighted_equity(y_hold, cal_hold, range_hold, bankable_threshold, spread_cost)
            stats_h = pip_equity_stats(pnl_h)
            
            holdout_verification.append({
                'band': "BANKABLE",
                'threshold': bankable_threshold,
                'val_precision': float(best_bankable['precision']),
                'val_ci_lower': float(best_bankable['ci_lower']),
                'val_ci_upper': float(best_bankable['ci_upper']),
                'holdout_n': n_hold,
                'holdout_precision': round(prec_h, 4),
                'holdout_ci_lower': ci_lo,
                'holdout_ci_upper': ci_hi,
                'holdout_total_pips': stats_h['total_pips'],
                'holdout_profit_factor': stats_h['profit_factor'],
                'holdout_max_dd_pips': stats_h['max_drawdown_pips'],
                'holdout_spread_impact_pct': stats_h['spread_impact_pct'],
            })
            log.info("*" * 60)
            log.info(f"🎯 HOLDOUT RESULTS FOR BANKABLE TARGET (t={bankable_threshold:.2f})")
            log.info(f"   Trades: {n_hold}  Prec: {prec_h:.4f} [{ci_lo:.4f}–{ci_hi:.4f}]")
            log.info(f"   Net Pips: {stats_h['total_pips']:+.0f}  PF: {stats_h['profit_factor']:.2f}")
            if stats_h['total_pips'] > 0:
                log.info("   PROFITABLE ON UNSEEN DATA! ✅")
            else:
                log.info("   FAILED ON UNSEEN DATA ❌")
            log.info("*" * 60)

    # ── 9. Save holdout verification table ────────────────────────────────
    if holdout_verification:
        hv_df = pd.DataFrame(holdout_verification)
        hv_path = os.path.join(results_dir, 'holdout_verification.csv')
        hv_df.to_csv(hv_path, index=False)
        log.info(f"  Holdout verification → {hv_path}")

    # ── 10. Summary JSON ───────────────────────────────────────────────────
    summary = {
        'model_label': model_label,
        'model_path':  model_path,
        'oos_csv':     oos_csv,
        'spread_cost_pips': spread_cost,
        'val_oos': {
            'n': int(len(y_val)),
            'auc':  round(auc_val,  4),
            'prec': round(prec_val, 4),
            'rec':  round(rec_val,  4),
        },
        'holdout': {
            'n': int(len(y_hold)),
            'auc':  round(auc_hold,  4),
            'prec': round(prec_hold, 4),
            'rec':  round(rec_hold,  4),
        },
        'best_per_precision_band': best_per_band,
        'bankable_threshold': bankable_threshold,
        'holdout_verification': holdout_verification,
        'regime_metrics': regime_df.to_dict('records') if not regime_df.empty else [],
    }
    summary_path = os.path.join(results_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=float)
    log.info(f"  Summary → {summary_path}")

    log.info("=" * 60)
    log.info("EVALUATION COMPLETE")
    log.info(f"  Results directory : {results_dir}")
    if bankable_threshold is not None:
        log.info(f"  🔥 Bankable threshold found: {bankable_threshold:.2f}")
    log.info("=" * 60)
    return summary

