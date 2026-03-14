import pandas as pd
import sqlite3
from decimal import Decimal, ROUND_HALF_UP
import logging
from pytz import timezone

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def ensure_index(conn, table_name, column_name):
    try:
        index_query = f"CREATE INDEX IF NOT EXISTS idx_{table_name}_{column_name} ON {table_name}({column_name})"
        conn.execute(index_query)
        logging.info(f"Index on {table_name}({column_name}) ensured.")
    except sqlite3.Error as e:
        logging.error(f"Error ensuring index on {table_name}({column_name}): {e}")

def fetch_table(conn, table_name):
    query = f"SELECT * FROM {table_name}"
    try:
        df = pd.read_sql_query(query, conn)
        logging.info(f"Data fetched for table {table_name}.")
        return df
    except sqlite3.Error as e:
        logging.error(f"Error fetching data from table {table_name}: {e}")
        return pd.DataFrame()

def convert_to_candle_timezone(fundamental_df):
    utc_minus_4 = timezone('Etc/GMT+4')
    utc_plus_3 = timezone('Etc/GMT-3')
    fundamental_df['datetime'] = pd.to_datetime(fundamental_df['date'] + ' ' + fundamental_df['time'])
    fundamental_df['datetime'] = fundamental_df['datetime'].dt.tz_localize(utc_minus_4).dt.tz_convert(utc_plus_3)
    fundamental_df['datetime'] = fundamental_df['datetime'].dt.tz_localize(None)  # Remove timezone info
    return fundamental_df

def align_fundamental_data(candle_data_df, fundamental_df, col_name):
    fundamental_df.sort_values(by='datetime', inplace=True)
    aligned_df = pd.merge_asof(candle_data_df[['DateTime']], fundamental_df[['datetime', 'value']], left_on='DateTime', right_on='datetime')
    aligned_df[col_name] = aligned_df['value']
    aligned_df.drop(columns=['datetime', 'value'], inplace=True)
    return aligned_df

def calculate_change_features(final_df):
    def calculate_change_feature(final_df, col_name):
        change_column = col_name + '_changed'
        final_df[change_column] = 1.0
        last_reset_index = 0
        for i in range(1, len(final_df)):
            if pd.notna(final_df[col_name].iloc[i]) and final_df[col_name].iloc[i] != final_df[col_name].iloc[i-1]:
                last_value = 1.0
                last_reset_index = i
            else:
                periods_since_release = i - last_reset_index
                last_value = 1.0 - 0.01 * periods_since_release
            final_df.at[final_df.index[i], change_column] = last_value

    for col in ['usd_interest_rates', 'jpy_interest_rates', 'usd_cpi', 'usd_unemployment_rate', 'jpy_cpi', 'jpy_unemployment_rate']:
        calculate_change_feature(final_df, col)
    return final_df

def calculate_risk_reward(row):
    if row['LOSS-POTENCIAL'] == 0:
        return row['PROFIT-POTENCIAL']
    elif row['PROFIT-POTENCIAL'] == 0:
        return 0
    else:
        return row['PROFIT-POTENCIAL'] / row['LOSS-POTENCIAL']

def process_data(conn):
    # Ensure DateTime column is indexed for faster queries
    ensure_index(conn, 'CandleData', 'DateTime')

    # Load all tables
    candle_data_df = fetch_table(conn, 'CandleData')
    usd_interest_df = fetch_table(conn, 'usd_interest_rates')
    jpy_interest_df = fetch_table(conn, 'jpy_interest_rates')
    usd_cpi_df = fetch_table(conn, 'usd_cpi')
    usd_unemployment_df = fetch_table(conn, 'usd_unemployment_rate')
    jpy_cpi_df = fetch_table(conn, 'jpy_cpi')
    jpy_unemployment_df = fetch_table(conn, 'jpy_unemployment_rate')

    # Convert DateTime in candle data to datetime format and sort
    candle_data_df['DateTime'] = pd.to_datetime(candle_data_df['DateTime'].str.replace('.', '-'))
    candle_data_df.sort_values(by='DateTime', inplace=True)
    candle_data_df['date'] = candle_data_df['DateTime'].dt.date
    candle_data_df['time'] = candle_data_df['DateTime'].dt.time

    # Convert fundamental data times from UTC-4 to UTC+3
    for df in [usd_interest_df, jpy_interest_df, usd_cpi_df, usd_unemployment_df, jpy_cpi_df, jpy_unemployment_df]:
        df = convert_to_candle_timezone(df)

    # Align each fundamental data with candle data
    aligned_dfs = {
        'usd_interest_rates': align_fundamental_data(candle_data_df, usd_interest_df, 'usd_interest_rates'),
        'jpy_interest_rates': align_fundamental_data(candle_data_df, jpy_interest_df, 'jpy_interest_rates'),
        'usd_cpi': align_fundamental_data(candle_data_df, usd_cpi_df, 'usd_cpi'),
        'usd_unemployment_rate': align_fundamental_data(candle_data_df, usd_unemployment_df, 'usd_unemployment_rate'),
        'jpy_cpi': align_fundamental_data(candle_data_df, jpy_cpi_df, 'jpy_cpi'),
        'jpy_unemployment_rate': align_fundamental_data(candle_data_df, jpy_unemployment_df, 'jpy_unemployment_rate')
    }

    # Merge aligned fundamental data back to the candle data
    final_df = candle_data_df.set_index('DateTime')
    for df in aligned_dfs.values():
        final_df = final_df.join(df.set_index('DateTime'))

    # Create additional features
    final_df['DAY'] = final_df.index.weekday + 1
    final_df['TIME'] = final_df.index.hour
    final_df['VOLUME'] = final_df['TickVolume'].apply(lambda x: int(Decimal(x / 10).quantize(Decimal('1'), rounding=ROUND_HALF_UP)))
    final_df['CURRENT'] = (final_df['Close'] > final_df['Open']).astype(int)
    final_df['BODY'] = final_df.apply(lambda row: int(Decimal((row['Close'] - row['Open']) * 10000 if row['CURRENT'] == 1 else (row['Open'] - row['Close']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    final_df['UPWIG'] = final_df.apply(lambda row: int(Decimal((row['High'] - row['Close']) * 10000 if row['CURRENT'] == 1 else (row['High'] - row['Open']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    final_df['LOWWIG'] = final_df.apply(lambda row: int(Decimal((row['Close'] - row['Low']) * 10000 if row['CURRENT'] == 0 else (row['Open'] - row['Low']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    final_df['UPPOTENCIAL'] = final_df.apply(lambda row: int(Decimal((row['High'] - row['Open']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    final_df['DOWNPOTENCIAL'] = final_df.apply(lambda row: int(Decimal((row['Open'] - row['Low']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    final_df['RANGE'] = final_df['BODY'] + final_df['UPWIG'] + final_df['LOWWIG']
    # Add rolling window features for 'VOLUME'
    window_size = 5
    final_df['VOLUME_ROLLING_MEAN'] = final_df['VOLUME'].rolling(window=window_size).mean()
    final_df['VOLUME_ROLLING_SUM'] = final_df['VOLUME'].rolling(window=window_size).sum()
    final_df['VOLUME_ROLLING_STD'] = final_df['VOLUME'].rolling(window=window_size).std()

    # Add lag features for 'CURRENT'
    lag_size = 3
    for lag in range(1, lag_size + 1):
        final_df[f'CURRENT_LAG_{lag}'] = final_df['CURRENT'].shift(lag)

    # Calculate change features
    final_df = calculate_change_features(final_df)

    # Create PROFIT-POTENCIAL and LOSS-POTENCIAL
    final_df['PROFIT-POTENCIAL'] = final_df.apply(lambda row: row['UPPOTENCIAL'] if row['CURRENT'] == 1 else row['DOWNPOTENCIAL'], axis=1)
    final_df['LOSS-POTENCIAL'] = final_df.apply(lambda row: row['DOWNPOTENCIAL'] if row['CURRENT'] == 1 else row['UPPOTENCIAL'], axis=1)

    # Calculate RISK-REWARD
    final_df['RISK-REWARD'] = final_df.apply(calculate_risk_reward, axis=1)

    # Reorder columns
    final_columns = [
        'date', 'time', 'usd_interest_rates', 'usd_interest_rates_changed', 'jpy_interest_rates', 'jpy_interest_rates_changed',
        'usd_cpi', 'usd_cpi_changed', 'usd_unemployment_rate', 'usd_unemployment_rate_changed',
        'jpy_cpi', 'jpy_cpi_changed', 'jpy_unemployment_rate', 'jpy_unemployment_rate_changed',
        'Open', 'High', 'Low', 'Close',
        'DAY', 'TIME', 'VOLUME', 'BODY', 'UPWIG', 'LOWWIG', 'RANGE', 'UPPOTENCIAL', 'DOWNPOTENCIAL', 'CURRENT',
        'VOLUME_ROLLING_MEAN', 'VOLUME_ROLLING_SUM', 'VOLUME_ROLLING_STD',
        'CURRENT_LAG_1', 'CURRENT_LAG_2', 'CURRENT_LAG_3',
        'PROFIT-POTENCIAL', 'LOSS-POTENCIAL', 'RISK-REWARD'
    ]
    final_df = final_df.reset_index()[final_columns]

    # Drop NaN values and reset index
    final_df = final_df.dropna().reset_index(drop=True)

    return final_df

if __name__ == "__main__":
    # Connect to the database
    conn = sqlite3.connect('C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Fundamental Data/USDJPY_DAILY_database.sqlite')

    # Process the data
    final_df = process_data(conn)

    # Save final DataFrame to CSV
    output_path = "C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/datasets_from_builder/New_full_training_dataset_combined.csv"
    final_df.to_csv(output_path, index=False)
    logging.info(f"Dataset saved to {output_path}")

    # Close the database connection
    conn.close()