# settings.py

# Timeframe setting
TIMEFRAME = '4h' # Can be '4h', 'daily', etc.

# Mode can be 'training' or 'inference'
MODE = 'training'  # Change to 'inference' when needed

# Database paths
DATABASE_PATH_TRAINING = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/DataBases/GBPUSD/GBPUSD_H4_DATABASE.sqlite'
DATABASE_PATH_INFERENCE = 'path/to/inference/database.sqlite'

# Logging level
LOGGING_LEVEL = 'INFO'  # Can be 'DEBUG', 'INFO', 'WARNING', etc.

# Temporal split configuration for training, validation, and testing
TRAIN_START_DATE = '2010-01-01'
TRAIN_END_DATE = '2020-12-31'
VAL_START_DATE = '2021-01-01'
VAL_END_DATE = '2021-12-31'
TEST_START_DATE = '2022-01-01'
TEST_END_DATE = '2022-12-31'

# Data preprocessing toggles
DROP_OHLC_COLUMNS = True # Set to True to drop original OHLC columns after feature generation

# Timeframe configurations
TIMEFRAME_CONFIG = {
    '4h': {'periods_per_day': 6, 'seasonality_period': 42, 'volume_window': 30, 'lag_size': 18},
    '6h': {'periods_per_day': 4, 'seasonality_period': 28, 'volume_window': 20, 'lag_size': 12},
    '8h': {'periods_per_day': 3, 'seasonality_period': 21, 'volume_window': 15, 'lag_size': 9},
    '12h': {'periods_per_day': 2, 'seasonality_period': 14, 'volume_window': 10, 'lag_size': 6},
    'daily': {'periods_per_day': 1, 'seasonality_period': 30, 'volume_window': 5, 'lag_size': 3}
}

# Indicator periods
atr_periods = [50, 200]
sma_periods = [50, 200]
bull_count_periods = [50, 200]
bb_period = 50
bb_std_dev = 2
donchian_period = 50
std_close_period = 50

# Feature toggles
FEATURES_CONFIG = {
    'calculate_body_wigs': True,
    'calculate_moving_averages_on_high_low': True,
    'calculate_current_based_features': True, # Toggle for current price-based features
    'calculate_atr_features': True,
    'calculate_seasonal_features': True,
    'calculate_lag_features': False,
    'calculate_rolling_volume_features': True,
    'calculate_profit_loss_potential': True,
    'calculate_risk_reward': True,
    'add_conditional_features': True,
    'add_volatility_indicator': True,
    'calculate_bollinger_bands': True,
    'calculate_donchian_channels': True,
    'calculate_std_close': True,
    'calculate_session_feature': True,
    'calculate_time_based_features': True,
    'calculate_cyclical_time_feature': True,
    # Add other feature toggles as needed
}

# ---------------------------------------------------------------------------
# Data quality settings
# ---------------------------------------------------------------------------

# Drop raw Open/High/Low/Close from the feature set.
# Raw prices are non-stationary — model trained on 2005 levels is useless for
# 2024 levels. Keep derived features (ATR, BB, RANGE, etc.) instead.
DROP_RAW_OHLC = True

# Keep CURRENT (direction of the current candle) as an input feature.
# Set False to run without it and compare feature importances.
INCLUDE_CURRENT_AS_FEATURE = True

# ---------------------------------------------------------------------------
# Temporal split settings
# ---------------------------------------------------------------------------

# Date-based OOS boundary. All rows with DATE < OOS_START_DATE -> train/val.
# All rows with DATE >= OOS_START_DATE -> held-out test set (never touched
# during hyperparameter search).
OOS_START_DATE      = '2020-01-01'

# Second boundary inside OOS: rows before this are the *validation* OOS used
# for threshold selection & calibration; rows from this date onwards are the
# *true holdout* used only for final verification — never touched otherwise.
HOLDOUT_START_DATE  = '2021-01-01'

# Number of candles to skip between train and validation folds (purge gap).
# Prevents leakage from autocorrelated adjacent candles.
# 4H candles: 6 candles = 1 full trading day buffer.
PURGE_GAP_CANDLES = 6

# Walk-forward cross-validation: number of expanding folds used during
# hyperparameter search. Each fold trains on all data up to its cutoff.
WF_N_SPLITS = 5

# ---------------------------------------------------------------------------
# Categorical feature settings
# ---------------------------------------------------------------------------

# If True (for XGBoost/sklearn), categorical features like SESSION, DOW, MOY
# are one-hot encoded into multiple binary columns.
# If False (for CatBoost natively), they are kept as single string columns.
ONE_HOT_ENCODE_CATEGORICALS = False

# ---------------------------------------------------------------------------
# Live-trading cost model
# ---------------------------------------------------------------------------

# Typical round-trip spread cost in pips for the traded pair.
# Used in pip-weighted profitability analysis to compute net P&L.
SPREAD_COST_PIPS = 2.0
