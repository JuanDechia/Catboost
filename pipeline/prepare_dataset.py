import pandas as pd
import numpy as np
import os
import logging
from decimal import Decimal, ROUND_HALF_UP
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.linear_model import LinearRegression
from settings import (
    LOGGING_LEVEL, FEATURES_CONFIG, TIMEFRAME, TIMEFRAME_CONFIG,
    atr_periods, sma_periods, bull_count_periods,
    bb_period, bb_std_dev, donchian_period, std_close_period,
    DROP_RAW_OHLC, INCLUDE_CURRENT_AS_FEATURE,
    OOS_START_DATE, PURGE_GAP_CANDLES, ONE_HOT_ENCODE_CATEGORICALS,
)
from splitter import temporal_split

def load_and_clean_data(raw_csv_path):
    """
    Loads the raw OHLCV data from a CSV file, cleans it, and prepares it for feature engineering.

    Args:
        raw_csv_path (str): The path to the raw OHLCV CSV file.

    Returns:
        pandas.DataFrame: A cleaned DataFrame with a datetime index.
    """
    # Load the raw OHLCV data
    df = pd.read_csv(raw_csv_path)

    # Sanitize column names: remove '<' and '>' characters
    df.columns = [col.replace('<', '').replace('>', '') for col in df.columns]

    # Convert DATETIME column to datetime objects and set it as the index
    if 'DATETIME' in df.columns:
        df['DATETIME'] = pd.to_datetime(df['DATETIME'])
        df.set_index('DATETIME', inplace=True)
    elif 'DATE' in df.columns and 'TIME' in df.columns:
        df['DATETIME'] = pd.to_datetime(df['DATE'] + ' ' + df['TIME'])
        df.set_index('DATETIME', inplace=True)
        df = df.drop(columns=['DATE', 'TIME'])

    # Clip the 'TICKVOL' feature at the 99th percentile to handle extreme outliers
    if 'TICKVOL' in df.columns:
        upper_limit = df['TICKVOL'].quantile(0.99)
        df['TICKVOL_CAPPED'] = df['TICKVOL'].clip(upper=upper_limit)
        df = df.drop(columns=['TICKVOL'])

    # Rename columns to be consistent with the rest of the pipeline
    df_cleaned = df.rename(columns={'OPEN': 'Open', 'HIGH': 'High', 'LOW': 'Low', 'CLOSE': 'Close', 'TICKVOL_CAPPED': 'Volume'})

    return df_cleaned

class FeatureEngineer:
    def __init__(self, config):
        self.config = config
        self.timeframe_config = TIMEFRAME_CONFIG
        self.atr_periods = atr_periods
        self.sma_periods = sma_periods
        self.bull_count_periods = bull_count_periods
        self.bb_period = bb_period
        self.bb_std_dev = bb_std_dev
        self.donchian_period = donchian_period
        self.std_close_period = std_close_period

    def process(self, df, timeframe='daily'):
        """
        Process the DataFrame to calculate features based on the configuration.

        :param df: Input DataFrame
        :param timeframe: Timeframe string for seasonal features
        :return: DataFrame with calculated features
        """
        logging.info(f"Processing data in {timeframe} timeframe.")

        if self.config['calculate_body_wigs']:
            df = self.calculate_body_wigs(df)

        if self.config['calculate_moving_averages_on_high_low']:
            df = self.add_sma_on_high_low(df)

        if self.config['calculate_current_based_features']:
            df = self.calculate_current_based_features(df)

        if self.config['calculate_atr_features']:
            df = self.calculate_multiple_atr(df)

        if self.config['calculate_seasonal_features']:
            df = self.add_seasonal_features(df, timeframe)

        if self.config['calculate_lag_features']:
            df = self.add_lag_features(df, timeframe)

        if self.config['calculate_rolling_volume_features']:
            df = self.add_rolling_volume_features(df, timeframe)

        if self.config['calculate_profit_loss_potential']:
            df = self.calculate_profit_loss_potential(df)

        if self.config['calculate_risk_reward']:
            df = self.calculate_risk_reward(df)
            
        if self.config['add_conditional_features']:
            df = self.add_conditional_features(df)

        if self.config['add_volatility_indicator']:
            df = self.add_volatility_indicator(df)
            
        if self.config['calculate_bollinger_bands']:
            df = self.add_bollinger_bands(df)

        if self.config['calculate_donchian_channels']:
            df = self.add_donchian_channels(df)

        if self.config['calculate_std_close']:
            df = self.add_std_close(df)
            
        if self.config['calculate_session_feature'] and timeframe != 'daily':
            df = self.add_session_feature(df)
            
        if self.config['calculate_time_based_features']:
            df = self.add_time_based_features(df)

        if self.config['calculate_cyclical_time_feature']:
            df = self.add_cyclical_time_feature(df)

        return df

    def calculate_body_wigs(self, df):
        logging.info("Calculating BODY, UPWIG, LOWWIG, UPPOTENTIAL, DOWNPOTENTIAL.")
        df['CURRENT'] = (df['Close'] > df['Open']).astype(int)
        df['BODY'] = df.apply(lambda row: int(Decimal((row['Close'] - row['Open']) * 10000 if row['CURRENT'] == 1 else (row['Open'] - row['Close']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
        df['UPWIG'] = df.apply(lambda row: int(Decimal((row['High'] - row['Close']) * 10000 if row['CURRENT'] == 1 else (row['High'] - row['Open']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
        df['LOWWIG'] = df.apply(lambda row: int(Decimal((row['Close'] - row['Low']) * 10000 if row['CURRENT'] == 0 else (row['Open'] - row['Low']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
        df['UPPOTENTIAL'] = df.apply(lambda row: int(Decimal((row['High'] - row['Open']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
        df['DOWNPOTENTIAL'] = df.apply(lambda row: int(Decimal((row['Open'] - row['Low']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
        df['RANGE'] = df['BODY'] + df['UPWIG'] + df['LOWWIG']
        return df

    def add_sma_on_high_low(self, df):
        logging.info("Calculating SMAs on High and Low prices.")
        for period in self.sma_periods:
            df[f'SMA_HIGH_{period}'] = df['High'].rolling(window=period, min_periods=1).mean()
            df[f'SMA_LOW_{period}'] = df['Low'].rolling(window=period, min_periods=1).mean()
        return df

    def calculate_current_based_features(self, df):
        logging.info("Calculating CURRENT-based features.")
        for period in self.bull_count_periods:
            # Bullish count
            df[f'BULL_COUNT_{period}'] = df['CURRENT'].rolling(window=period).sum()

            # Trend strength
            df[f'TREND_STRENGTH_{period}'] = abs(df[f'BULL_COUNT_{period}'] - (period / 2))

        return df

    def calculate_multiple_atr(self, df):
        logging.info("Calculating ATR features.")
        df['TR'] = np.maximum(
            df['High'] - df['Low'],
            np.maximum(
                abs(df['High'] - df['Close'].shift()),
                abs(df['Low'] - df['Close'].shift())
            )
        )

        for period in self.atr_periods:
            df[f'ATR_{period}'] = df['TR'].rolling(window=period).mean()
            df[f'ATR_PCT_{period}'] = df[f'ATR_{period}'] / df['Close']

        df = df.drop('TR', axis=1)
        return df

    def add_seasonal_features(self, df, timeframe):
        logging.info("Calculating seasonal features.")
        if df.index.name != 'DATETIME':
            df.set_index('DATETIME', inplace=True)

        df = df.sort_index()
        period = self.timeframe_config[timeframe]['seasonality_period']
        decomposition = seasonal_decompose(df['Close'], period=period, model='additive', extrapolate_trend='freq')

        df['Seasonal_Trend'] = decomposition.trend
        df['Seasonal_Seasonal'] = decomposition.seasonal

        df.reset_index(inplace=True)
        return df

    def add_lag_features(self, df, timeframe):
        logging.info("Adding lag features.")
        lag_size = self.timeframe_config[timeframe]['lag_size']
        for lag in range(1, lag_size + 1):
            df[f'CURRENT_LAG_{lag}'] = df['CURRENT'].shift(lag)
        return df

    def add_rolling_volume_features(self, df, timeframe):
        logging.info("Adding rolling volume features.")
        volume_window = self.timeframe_config[timeframe]['volume_window']
        df['VOLUME_ROLLING_MEAN'] = df['Volume'].rolling(window=volume_window).mean()
        df['VOLUME_ROLLING_SUM'] = df['Volume'].rolling(window=volume_window).sum()
        df['VOLUME_ROLLING_STD'] = df['Volume'].rolling(window=volume_window).std()
        return df

    def calculate_profit_loss_potential(self, df):
        logging.info("Calculating profit and loss potential.")
        df['PROFIT-POTENTIAL'] = df.apply(lambda row: row['UPPOTENTIAL'] if row['CURRENT'] == 1 else row['DOWNPOTENTIAL'], axis=1)
        df['LOSS-POTENTIAL'] = df.apply(lambda row: row['DOWNPOTENTIAL'] if row['CURRENT'] == 1 else row['UPPOTENTIAL'], axis=1)
        return df

    def calculate_risk_reward(self, df):
        logging.info("Calculating risk-reward ratio.")
        df['RISK-REWARD'] = df.apply(lambda row: self.calculate_risk_reward_row(row), axis=1)
        return df

    @staticmethod
    def calculate_risk_reward_row(row):
        if row['LOSS-POTENTIAL'] == 0:
            return row['PROFIT-POTENTIAL']
        elif row['PROFIT-POTENTIAL'] == 0:
            return 0
        else:
            return row['PROFIT-POTENTIAL'] / row['LOSS-POTENTIAL']
            
    def add_conditional_features(self, df):
        """
        Create conditional features based on volume and range relationship,
        handling potential infinity and extremely large values.
        """
        # Ratio of range to volume, avoiding division by zero
        df['RANGE_TO_VOLUME_RATIO'] = np.where(df['Volume'] != 0, 
                                               df['RANGE'] / df['Volume'], 
                                               0)  # or np.nan if you prefer
        
        # Clip the ratio to a reasonable range
        max_ratio = df['RANGE_TO_VOLUME_RATIO'].quantile(0.99)  # 99th percentile
        df['RANGE_TO_VOLUME_RATIO'] = df['RANGE_TO_VOLUME_RATIO'].clip(upper=max_ratio)
        
        # Deviation from expected range given volume
        model = LinearRegression()
        model.fit(df[['Volume']], df['RANGE'])
        expected_range = model.predict(df[['Volume']])
        df['RANGE_DEVIATION'] = df['RANGE'] - expected_range
        
        # Clip the deviation to a reasonable range
        max_dev = df['RANGE_DEVIATION'].abs().quantile(0.99)  # 99th percentile
        df['RANGE_DEVIATION'] = df['RANGE_DEVIATION'].clip(lower=-max_dev, upper=max_dev)
        
        return df

    def add_volatility_indicator(self, df, window=30):
        """
        Create a volume-based volatility indicator, handling potential infinity and large values.
        """
        # Calculate rolling standard deviation of range
        df['RANGE_VOLATILITY'] = df['RANGE'].rolling(window=window).std()
        
        # Calculate volume-weighted range volatility, avoiding division by zero
        vol_weighted_range = (df['RANGE'] * df['Volume']).rolling(window=window).std()
        vol_mean = df['Volume'].rolling(window=window).mean()
        df['VOLUME_WEIGHTED_RANGE_VOLATILITY'] = np.where(vol_mean != 0, 
                                                          vol_weighted_range / vol_mean, 
                                                          0)  # or np.nan if you prefer
        
        # Clip the volatility measures to reasonable ranges
        for col in ['RANGE_VOLATILITY', 'VOLUME_WEIGHTED_RANGE_VOLATILITY']:
            max_val = df[col].quantile(0.99)  # 99th percentile
            df[col] = df[col].clip(upper=max_val)
        
        return df
        
    def add_bollinger_bands(self, df):
        logging.info("Calculating Bollinger Bands.")
        sma = df['Close'].rolling(window=self.bb_period).mean()
        std = df['Close'].rolling(window=self.bb_period).std()
        df['BB_UPPER'] = sma + (std * self.bb_std_dev)
        df['BB_LOWER'] = sma - (std * self.bb_std_dev)
        df['BB_WIDTH'] = df['BB_UPPER'] - df['BB_LOWER']
        return df

    def add_donchian_channels(self, df):
        logging.info("Calculating Donchian Channels.")
        df['DC_UPPER'] = df['High'].rolling(window=self.donchian_period).max()
        df['DC_LOWER'] = df['Low'].rolling(window=self.donchian_period).min()
        df['DC_WIDTH'] = df['DC_UPPER'] - df['DC_LOWER']
        return df

    def add_std_close(self, df):
        logging.info("Calculating rolling standard deviation of Close price.")
        df[f'STD_CLOSE_{self.std_close_period}'] = df['Close'].rolling(window=self.std_close_period).std()
        return df
        
    def add_session_feature(self, df):
        logging.info("Calculating session features.")
        
        def get_session(hour):
            if 15 <= hour < 19:
                return 'London_NewYork_Overlap'
            elif 10 <= hour < 11:
                return 'Tokyo_London_Overlap'
            elif 2 <= hour < 10:
                return 'Tokyo'
            elif 11 <= hour < 15:
                return 'London'
            elif 19 <= hour <= 23 or hour <= 1:
                return 'NewYork'
            else:
                return 'Off_Session'
                
        df['SESSION'] = df['TIME'].apply(get_session)
        
        if ONE_HOT_ENCODE_CATEGORICALS:
            # One-hot encode the SESSION column
            session_dummies = pd.get_dummies(df['SESSION'], prefix='SESSION')
            df = pd.concat([df, session_dummies], axis=1)
            df = df.drop(columns=['SESSION'])
        else:
            # Keep as string for native categorical handling in CatBoost
            df['SESSION'] = df['SESSION'].astype('category')
        
        return df
        
    def add_time_based_features(self, df):
        logging.info("Calculating time-based features (day of week, month of year).")
        
        date_col = pd.to_datetime(df['DATE'])
        
        df['DOW'] = date_col.dt.day_name()
        df['MOY'] = date_col.dt.month_name()
        
        if ONE_HOT_ENCODE_CATEGORICALS:
            # One-hot encode
            day_dummies = pd.get_dummies(date_col.dt.dayofweek, prefix='DOW')
            month_dummies = pd.get_dummies(date_col.dt.month, prefix='MOY')
            
            df = pd.concat([df, day_dummies, month_dummies], axis=1)
            df = df.drop(columns=['DOW', 'MOY'])
        else:
            df['DOW'] = df['DOW'].astype('category')
            df['MOY'] = df['MOY'].astype('category')
        
        return df

    def add_cyclical_time_feature(self, df):
        logging.info("Calculating cyclical time features.")
        df['TIME_SIN'] = np.sin(2 * np.pi * df['TIME'] / 24.0)
        df['TIME_COS'] = np.cos(2 * np.pi * df['TIME'] / 24.0)
        df = df.drop(columns=['TIME'])
        return df

if __name__ == '__main__':
    import os
    logging.basicConfig(level=getattr(logging, LOGGING_LEVEL),
                        format='%(asctime)s - %(levelname)s - %(message)s')

    # ------------------------------------------------------------------
    # 1. Load raw CSV (path relative to pipeline/ or override via env var)
    # ------------------------------------------------------------------
    raw_data_path = os.environ.get(
        'RAW_CSV', '../data/raw/GBPUSD.csv'
    )
    logging.info(f"Loading raw data from: {raw_data_path}")
    cleaned_df = load_and_clean_data(raw_data_path)

    # Create DATE and TIME columns from index
    cleaned_df['DATE'] = cleaned_df.index.date.astype(str)
    if TIMEFRAME != 'daily':
        cleaned_df['TIME'] = cleaned_df.index.hour
    cleaned_df.reset_index(inplace=True)

    # ------------------------------------------------------------------
    # 2. Feature engineering
    # ------------------------------------------------------------------
    feature_engineer = FeatureEngineer(FEATURES_CONFIG)
    featured_df = feature_engineer.process(cleaned_df, timeframe=TIMEFRAME)

    # Drop DATETIME (index artefact — redundant after DATE col)
    if 'DATETIME' in featured_df.columns:
        featured_df = featured_df.drop(columns=['DATETIME'])

    # Optionally drop raw OHLC prices (non-stationary, confirmed unhelpful)
    if DROP_RAW_OHLC:
        ohlc_cols = [c for c in ['Open', 'High', 'Low', 'Close'] if c in featured_df.columns]
        featured_df = featured_df.drop(columns=ohlc_cols)
        logging.info(f"Dropped raw OHLC columns: {ohlc_cols}")

    # Optionally drop CURRENT from features (keeps it for TARGET creation only)
    if not INCLUDE_CURRENT_AS_FEATURE:
        if 'CURRENT' in featured_df.columns:
            featured_df = featured_df.drop(columns=['CURRENT'])
            logging.info("Dropped CURRENT from feature set (INCLUDE_CURRENT_AS_FEATURE=False).")

    # Reorder so DATE is always the first column
    cols = featured_df.columns.tolist()
    ordered = ['DATE'] + [c for c in cols if c != 'DATE']
    featured_df = featured_df[ordered].copy()

    # Drop rows with NaN values (produced by rolling windows at the start)
    before = len(featured_df)
    featured_df.dropna(inplace=True)
    logging.info(f"Dropped {before - len(featured_df):,} NaN rows "
                 f"(rolling window warm-up). Remaining: {len(featured_df):,}")

    # ------------------------------------------------------------------
    # 3. Temporal split (date-based — no random shuffling)
    # ------------------------------------------------------------------
    train_df, oos_df = temporal_split(
        df=featured_df,
        date_col='DATE',
        oos_start_date=OOS_START_DATE,
        purge_gap=PURGE_GAP_CANDLES,
    )

    # ------------------------------------------------------------------
    # 4. Save datasets
    # ------------------------------------------------------------------
    output_dir = os.environ.get('OUTPUT_DIR', '../data/processed')
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, 'training_dataset.csv')
    oos_path   = os.path.join(output_dir, 'out-of-sample_dataset.csv')

    train_df.to_csv(train_path, index=False)
    logging.info(f"Training dataset saved  → {train_path}  ({len(train_df):,} rows)")

    oos_df.to_csv(oos_path, index=False)
    logging.info(f"OOS dataset saved       → {oos_path}  ({len(oos_df):,} rows)")
