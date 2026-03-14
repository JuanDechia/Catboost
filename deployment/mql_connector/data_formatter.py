import pandas as pd
import sqlite3
from decimal import Decimal, ROUND_HALF_UP
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def format_dataframe(conn):
    # Ensure DateTime column is indexed for faster queries
    def ensure_index(table_name, column_name):
        try:
            index_query = f"CREATE INDEX IF NOT EXISTS idx_{table_name}_{column_name} ON {table_name}({column_name})"
            conn.execute(index_query)
            #logging.info(f"Index on {table_name}({column_name}) ensured.")
        except sqlite3.Error as e:
            logging.error(f"Error ensuring index on {table_name}({column_name}): {e}")

    ensure_index('CandleData', 'DateTime')

    # Function to get the most recent entry from a table
    def get_most_recent_entry(table_name):
        query = f"SELECT * FROM {table_name} ORDER BY date DESC, time DESC LIMIT 1"
        try:
            df = pd.read_sql_query(query, conn)
            #logging.info(f"Most recent entry fetched for table {table_name}.")
            return df
        except sqlite3.Error as e:
            logging.error(f"Error fetching most recent entry from table {table_name}: {e}")
            return pd.DataFrame()

    # Function to calculate the change feature
    def calculate_change_feature(table_name, decay_rate=0.01):
        recent_entry_df = get_most_recent_entry(table_name)
        if recent_entry_df.empty:
            return pd.DataFrame(), 0.0

        recent_entry_df['datetime'] = pd.to_datetime(recent_entry_df['date'].astype(str) + ' ' + recent_entry_df['time'].astype(str))
        last_release_datetime = recent_entry_df['datetime'].iloc[0]

        query_count_periods = f"""
        SELECT COUNT(*)
        FROM CandleData
        WHERE datetime(
            REPLACE(SUBSTR(DateTime, 1, 10), '.', '-') || SUBSTR(DateTime, 11)
        ) > '{last_release_datetime}'
        """

        try:
            cursor = conn.cursor()
            cursor.execute(query_count_periods)
            periods_since_release = cursor.fetchone()[0]
            #logging.info(f"Periods since last release for {table_name}: {periods_since_release}")
        except sqlite3.Error as e:
            logging.error(f"Error counting periods since last release for {table_name}: {e}")
            periods_since_release = 0

        initial_value = 1.0
        change_feature_value = initial_value - decay_rate * periods_since_release

        recent_entry_df.rename(columns={'date': f'{table_name}_date', 'time': f'{table_name}_time'}, inplace=True)
        return recent_entry_df, change_feature_value

    # List of fundamental tables with new names
    fundamental_tables = {
        'usd_interest_rates': 'usd_interest_rates_changed',
        'jpy_interest_rates': 'jpy_interest_rates_changed',
        'usd_cpi': 'usd_cpi_changed',
        'usd_unemployment_rate': 'usd_unemplo_changed'
    }

    # Initialize the final DataFrame
    final_df = pd.DataFrame()

    for table, change_col in fundamental_tables.items():
        recent_entry_df, change_feature_value = calculate_change_feature(table)
        if not recent_entry_df.empty:
            final_df[f'{table}'] = recent_entry_df['value']
            final_df[f'{table}_date'] = recent_entry_df[f'{table}_date']
            final_df[f'{table}_time'] = recent_entry_df[f'{table}_time']
            final_df[change_col] = change_feature_value

    try:
        candle_data_df = pd.read_sql_query("SELECT * FROM CandleData ORDER BY DateTime DESC LIMIT 1", conn)
        candle_data_df['date'] = pd.to_datetime(candle_data_df['DateTime'].str.replace('.', '-')).dt.date
        candle_data_df['time'] = pd.to_datetime(candle_data_df['DateTime'].str.replace('.', '-')).dt.time

        final_df['date'] = candle_data_df['date']
        final_df['time'] = candle_data_df['time']
        final_df['OPEN'] = candle_data_df['Open']
        final_df['HIGH'] = candle_data_df['High']
        final_df['LOW'] = candle_data_df['Low']
        final_df['CLOSE'] = candle_data_df['Close']
        final_df['TickVolume'] = candle_data_df['TickVolume']
        #logging.info("Most recent candle data added to final DataFrame.")

        # Create additional features in one block
        final_df['DAY'] = final_df['date'].apply(lambda x: x.weekday() + 2)
        final_df['TIME'] = final_df['time'].apply(lambda x: '{:02d}'.format(x.hour))
        final_df['VOLUME'] = final_df['TickVolume'].apply(lambda x: int(Decimal(x / 10).quantize(Decimal('1'), rounding=ROUND_HALF_UP)))
        final_df['CURRENT'] = (final_df['CLOSE'] > final_df['OPEN']).astype(int)
        final_df['BODY'] = final_df.apply(lambda row: int(Decimal((row['CLOSE'] - row['OPEN']) * 10000 if row['CURRENT'] == 1 else (row['OPEN'] - row['CLOSE']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
        final_df['UPWIG'] = final_df.apply(lambda row: int(Decimal((row['HIGH'] - row['CLOSE']) * 10000 if row['CURRENT'] == 1 else (row['HIGH'] - row['OPEN']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
        final_df['LOWWIG'] = final_df.apply(lambda row: int(Decimal((row['CLOSE'] - row['LOW']) * 10000 if row['CURRENT'] == 0 else (row['OPEN'] - row['LOW']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
        final_df['UPPOTENCIAL'] = final_df.apply(lambda row: int(Decimal((row['HIGH'] - row['OPEN']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
        final_df['DOWNPOTENCIAL'] = final_df.apply(lambda row: int(Decimal((row['OPEN'] - row['LOW']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
        #logging.info("Additional features created and added to final DataFrame.")
    except Exception as e:
        logging.error(f"Error fetching or processing most recent candle data: {e}")

    # Drop the unnecessary columns
    columns_to_drop = [
        'usd_interest_rates_date', 'jpy_interest_rates_date', 'usd_cpi_date', 'usd_unemployment_rate_date',
        'usd_interest_rates_time', 'jpy_interest_rates_time', 'usd_cpi_time', 'usd_unemployment_rate_time'
    ]
    final_df.drop(columns=columns_to_drop, inplace=True)
    final_df.rename(columns={'usd_unemployment_rate': 'usd_unemplo'}, inplace=True)
    # Reorder columns
    final_columns = [
        'usd_interest_rates', 'usd_interest_rates_changed', 'jpy_interest_rates', 'jpy_interest_rates_changed',
        'usd_cpi', 'usd_cpi_changed', 'usd_unemplo', 'usd_unemplo_changed',
        'OPEN', 'HIGH', 'LOW', 'CLOSE',
        'DAY', 'TIME', 'VOLUME', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL', 'CURRENT'
    ]
    final_df = final_df[final_columns]
    final_df.to_csv("C:/Users/angel/CondaProjects/drive/XgBoost/Raw Data/Raw data for database/final.csv")
    
    return final_df








