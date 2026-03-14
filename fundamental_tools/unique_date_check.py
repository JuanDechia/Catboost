import sqlite3
import pandas as pd
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Database connection
DB_PATH = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Fundamental Data/USDJPY_DAILY_database.sqlite'

def connect_to_db():
    try:
        conn = sqlite3.connect(DB_PATH)
        logging.info(f"Successfully connected to the database: {DB_PATH}")
        return conn
    except sqlite3.Error as e:
        logging.error(f"Error connecting to the database: {e}")
        return None

def get_table_names(conn):
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    return [table[0] for table in cursor.fetchall()]

def check_for_duplicates(conn, table_name, date_column):
    query = f"""
    SELECT {date_column}, COUNT(*) as count
    FROM {table_name}
    GROUP BY {date_column}
    HAVING COUNT(*) > 1
    """
    df = pd.read_sql_query(query, conn)
    if not df.empty:
        logging.warning(f"Duplicates found in {table_name} for column {date_column}:")
        logging.warning(df)
    else:
        logging.info(f"No duplicates found in {table_name} for column {date_column}")

def get_date_range(conn, table_name, date_column):
    query = f"""
    SELECT MIN({date_column}) as min_date, MAX({date_column}) as max_date
    FROM {table_name}
    """
    df = pd.read_sql_query(query, conn)
    min_date, max_date = df.iloc[0]
    logging.info(f"Date range for {table_name}: from {min_date} to {max_date}")

def get_sample_data(conn, table_name, limit=5):
    query = f"SELECT * FROM {table_name} LIMIT {limit}"
    df = pd.read_sql_query(query, conn)
    logging.info(f"Sample data from {table_name}:")
    logging.info(df)

def check_data_types(conn, table_name):
    query = f"PRAGMA table_info({table_name})"
    df = pd.read_sql_query(query, conn)
    logging.info(f"Column data types for {table_name}:")
    logging.info(df[['name', 'type']])

def main():
    conn = connect_to_db()
    if not conn:
        return

    tables = get_table_names(conn)
    logging.info(f"Tables found in the database: {tables}")

    for table in tables:
        logging.info(f"\nAnalyzing table: {table}")
        
        # Determine the date column (adjust this logic if needed)
        date_column = 'DateTime' if table == 'CandleData' else 'date'
        
        check_for_duplicates(conn, table, date_column)
        get_date_range(conn, table, date_column)
        get_sample_data(conn, table)
        check_data_types(conn, table)

    conn.close()
    logging.info("Database connection closed.")

if __name__ == "__main__":
    main()