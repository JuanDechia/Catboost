"""
pipeline/splitter.py
--------------------
Temporal splitting utilities for financial time-series.

All splits are strictly temporal (older data trains, newer data validates).
Never use random shuffling on time-series data.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Iterator


def temporal_split(
    df: pd.DataFrame,
    date_col: str,
    oos_start_date: str,
    purge_gap: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame into train and out-of-sample (OOS) sets by date.

    Parameters
    ----------
    df : DataFrame with a date column.
    date_col : Name of the date column (string or datetime).
    oos_start_date : First date that belongs to the OOS set ('YYYY-MM-DD').
    purge_gap : Number of rows to drop from the end of the train set to create
                a buffer between train and OOS (prevents look-ahead leakage
                from autocorrelated adjacent candles).

    Returns
    -------
    (train_df, oos_df)
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    cutoff = pd.Timestamp(oos_start_date)

    train_mask = df[date_col] < cutoff
    oos_mask   = df[date_col] >= cutoff

    train_df = df[train_mask].copy()
    oos_df   = df[oos_mask].copy()

    if purge_gap > 0:
        train_df = train_df.iloc[:-purge_gap]

    print(f"[Splitter] Train:  {len(train_df):,} rows  "
          f"({train_df[date_col].min().date()} → {train_df[date_col].max().date()})")
    print(f"[Splitter] OOS:    {len(oos_df):,} rows  "
          f"({oos_df[date_col].min().date()} → {oos_df[date_col].max().date()})")
    if purge_gap:
        print(f"[Splitter] Purge gap applied: {purge_gap} candles dropped from train tail.")

    return train_df, oos_df


def walk_forward_splits(
    train_df: pd.DataFrame,
    date_col: str,
    n_splits: int = 5,
    purge_gap: int = 6,
) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Generate expanding-window (walk-forward) train/validation fold pairs.

    The training set expands with each fold; the validation window is fixed
    as the next chunk immediately after the training cutoff (minus purge gap).

    Parameters
    ----------
    train_df  : The training-only DataFrame (OOS must already be separated).
    date_col  : Name of the date column.
    n_splits  : Number of folds.
    purge_gap : Candles to skip between train tail and validation start.

    Yields
    ------
    (fold_train, fold_val) DataFrames for each split.
    """
    df = train_df.sort_values(date_col).reset_index(drop=True)
    n = len(df)
    # Each fold validation window covers roughly 1/n_splits of the full data
    fold_size = n // (n_splits + 1)

    for i in range(1, n_splits + 1):
        train_end_idx = fold_size * i
        val_start_idx = train_end_idx + purge_gap
        val_end_idx   = min(train_end_idx + fold_size + purge_gap, n)

        if val_start_idx >= n:
            break

        fold_train = df.iloc[:train_end_idx].copy()
        fold_val   = df.iloc[val_start_idx:val_end_idx].copy()

        print(f"[WalkForward] Fold {i}/{n_splits} — "
              f"Train: {len(fold_train):,} rows, "
              f"Val: {len(fold_val):,} rows  "
              f"(gap: {purge_gap} candles)")

        yield fold_train, fold_val


def regime_split(
    df: pd.DataFrame,
    range_col: str = 'RANGE',
    low_pct: float = 0.33,
    high_pct: float = 0.67,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame into low / mid / high volatility regimes by candle RANGE.

    Used for stratified evaluation — checks if the model handles volatile
    candles (where real losses occur) differently from quiet ones.

    Returns
    -------
    (low_vol_df, mid_vol_df, high_vol_df)
    """
    low_thresh  = df[range_col].quantile(low_pct)
    high_thresh = df[range_col].quantile(high_pct)

    low  = df[df[range_col] <= low_thresh].copy()
    high = df[df[range_col] >= high_thresh].copy()
    mid  = df[(df[range_col] > low_thresh) & (df[range_col] < high_thresh)].copy()

    print(f"[Regime] Low  (≤{low_thresh:.1f} pips): {len(low):,} candles")
    print(f"[Regime] Mid  ({low_thresh:.1f}–{high_thresh:.1f} pips): {len(mid):,} candles")
    print(f"[Regime] High (≥{high_thresh:.1f} pips): {len(high):,} candles")

    return low, mid, high
