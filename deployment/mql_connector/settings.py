# settings.py

# Mode can be 'training' or 'inference'
MODE = 'training'  # Change to 'inference' when needed

# Database paths
DATABASE_PATH_TRAINING = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/DataBases/GBPUSD/GBPUSD_H4_DATABASE.sqlite'
DATABASE_PATH_INFERENCE = 'path/to/inference/database.sqlite'

# Logging level
LOGGING_LEVEL = 'INFO'  # Can be 'DEBUG', 'INFO', 'WARNING', etc.

# Timeframe configurations
TIMEFRAME_CONFIG = {
    '4h': {'periods_per_day': 6, 'seasonality_period': 42, 'volume_window': 30, 'lag_size': 18},
    '6h': {'periods_per_day': 4, 'seasonality_period': 28, 'volume_window': 20, 'lag_size': 12},
    '8h': {'periods_per_day': 3, 'seasonality_period': 21, 'volume_window': 15, 'lag_size': 9},
    '12h': {'periods_per_day': 2, 'seasonality_period': 14, 'volume_window': 10, 'lag_size': 6},
    'daily': {'periods_per_day': 1, 'seasonality_period': 30, 'volume_window': 5, 'lag_size': 3}
}

# Indicator periods
atr_periods = [5, 50]
sma_periods = [5, 50]
ema_periods = [5, 50]
bull_count_periods = [5, 50]
bull_potential_window_size = 50

# Feature toggles
FEATURES_CONFIG = {
    'calculate_body_wigs': True,
    'calculate_moving_averages': True,
    'calculate_current_based_features': True,
    'calculate_atr_features': True,
    'calculate_potential_moving_averages': False,
    'calculate_bull_potential_features': True,
    'calculate_seasonal_features': True,
    'calculate_lag_features': False,
    'calculate_rolling_volume_features': True,
    'calculate_profit_loss_potential': True,
    'calculate_risk_reward': True,
    # Add other feature toggles as needed
}


ENVIRONMENT = 'production'  # or 'testing'
SERVER_TIME_OFFSET = 3  # MetaTrader server time offset (e.g., UTC-3)
CLOSE_TIMES = [0, 4, 8, 12, 16, 20]  # Adjust as per your environment
BUFFER_SECONDS = 0  # Adjust as needed

