import pandas as pd
import sqlite3
from decimal import Decimal, ROUND_HALF_UP
import logging
from pytz import timezone

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_and_prepare_data(conn):
    # Ensure DateTime column is indexed for faster queries
    def ensure_index(table_name, column_name):
        try:
            index_query = f"CREATE INDEX IF NOT EXISTS idx_{table_name}_{column_name} ON {table_name}({column_name})"
            conn.execute(index_query)
            logging.info(f"Index on {table_name}({column_name}) ensured.")
        except sqlite3.Error as e:
            logging.error(f"Error ensuring index on {table_name}({column_name}): {e}")

    ensure_index('CandleData', 'DateTime')

    # Function to fetch entire table as a DataFrame
    def fetch_table(table_name):
        query = f"SELECT * FROM {table_name}"
        try:
            df = pd.read_sql_query(query, conn)
            logging.info(f"Data fetched for table {table_name}.")
            return df
        except sqlite3.Error as e:
            logging.error(f"Error fetching data from table {table_name}: {e}")
            return pd.DataFrame()

    # Load all tables
    candle_data_df = fetch_table('CandleData')
    usd_interest_df = fetch_table('usd_interest_rates')
    jpy_interest_df = fetch_table('jpy_interest_rates')
    usd_cpi_df = fetch_table('usd_cpi')
    usd_unemployment_df = fetch_table('usd_unemployment_rate')

    # Convert DateTime in candle data to datetime format and sort
    candle_data_df['DateTime'] = pd.to_datetime(candle_data_df['DateTime'].str.replace('.', '-'))
    candle_data_df.sort_values(by='DateTime', inplace=True)
    candle_data_df['date'] = candle_data_df['DateTime'].dt.date
    candle_data_df['time'] = candle_data_df['DateTime'].dt.time

    return candle_data_df, usd_interest_df, jpy_interest_df, usd_cpi_df, usd_unemployment_df

# Connect to the database
conn = sqlite3.connect('C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Fundamental Data/USDJPY_DAILY_database.sqlite'
)

# Load and prepare data
candle_data_df, usd_interest_df, jpy_interest_df, usd_cpi_df, usd_unemployment_df = load_and_prepare_data(conn)

# Convert fundamental data times from UTC-4 to UTC+3
def convert_to_candle_timezone(fundamental_df):
    utc_minus_4 = timezone('Etc/GMT+4')
    utc_plus_3 = timezone('Etc/GMT-3')
    fundamental_df['datetime'] = pd.to_datetime(fundamental_df['date'] + ' ' + fundamental_df['time'])
    fundamental_df['datetime'] = fundamental_df['datetime'].dt.tz_localize(utc_minus_4).dt.tz_convert(utc_plus_3)
    fundamental_df['datetime'] = fundamental_df['datetime'].dt.tz_localize(None)  # Remove timezone info
    return fundamental_df

usd_interest_df = convert_to_candle_timezone(usd_interest_df)
jpy_interest_df = convert_to_candle_timezone(jpy_interest_df)
usd_cpi_df = convert_to_candle_timezone(usd_cpi_df)
usd_unemployment_df = convert_to_candle_timezone(usd_unemployment_df)

def align_fundamental_data(candle_data_df, fundamental_df, col_name):
    fundamental_df.sort_values(by='datetime', inplace=True)
    aligned_df = pd.merge_asof(candle_data_df[['DateTime']], fundamental_df[['datetime', 'value']], left_on='DateTime', right_on='datetime')
    aligned_df[col_name] = aligned_df['value']
    aligned_df.drop(columns=['datetime', 'value'], inplace=True)
    return aligned_df

# Align each fundamental data with candle data
usd_interest_aligned = align_fundamental_data(candle_data_df, usd_interest_df, 'usd_interest_rates')
jpy_interest_aligned = align_fundamental_data(candle_data_df, jpy_interest_df, 'jpy_interest_rates')
usd_cpi_aligned = align_fundamental_data(candle_data_df, usd_cpi_df, 'usd_cpi')
usd_unemployment_aligned = align_fundamental_data(candle_data_df, usd_unemployment_df, 'usd_unemployment_rate')

# Merge aligned fundamental data back to the candle data sequentially
final_df = candle_data_df.set_index('DateTime')
final_df = final_df.join(usd_interest_aligned.set_index('DateTime'))
final_df = final_df.join(jpy_interest_aligned.set_index('DateTime'))
final_df = final_df.join(usd_cpi_aligned.set_index('DateTime'))
final_df = final_df.join(usd_unemployment_aligned.set_index('DateTime'))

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

# Function to calculate change features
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

    calculate_change_feature(final_df, 'usd_interest_rates')
    calculate_change_feature(final_df, 'jpy_interest_rates')
    calculate_change_feature(final_df, 'usd_cpi')
    calculate_change_feature(final_df, 'usd_unemployment_rate')

    return final_df

# Calculate change features
final_df = calculate_change_features(final_df)

# Reorder columns to include Date and Time
final_columns = [
    'date', 'time', 'usd_interest_rates', 'usd_interest_rates_changed', 'jpy_interest_rates', 'jpy_interest_rates_changed',
    'usd_cpi', 'usd_cpi_changed', 'usd_unemployment_rate', 'usd_unemployment_rate_changed',
    'Open', 'High', 'Low', 'Close',
    'DAY', 'TIME', 'VOLUME', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL', 'CURRENT'
]
final_df = final_df.reset_index()[final_columns]

# Save final DataFrame to CSV
final_df.to_csv("C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/datasets_from_builder/New_USDJPY_DAILY_full_training_dataset.csv", index=False)

conn.close()






# conn = sqlite3.connect('C:/Users/angel/CondaProjects/drive/xgboost-model-analyzer/prog/backend/fundamentals/Fundamental_database.sqlite')
# final_df.to_csv("C:/Users/angel/CondaProjects/drive/XgBoost/Raw Data/tables/final_training_dataset.csv", index=False)