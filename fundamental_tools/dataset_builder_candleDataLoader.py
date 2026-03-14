import pandas as pd
import sqlite3
from datetime import datetime

# Function to load data from CSV and insert into the SQLite database
def preload_candle_data(csv_file_path, db_file_path):
    # Read CSV file
    df = pd.read_csv(csv_file_path)
    
    # Concatenate 'DATE' and 'TIME' columns to create 'DateTime'
    df['DateTime'] = df.apply(lambda row: datetime.strptime(f"{row['<DATE>']} {row['<TIME>']}", '%Y.%m.%d %H:%M:%S'), axis=1)
    
    # Convert 'DateTime' to string format for SQLite
    df['DateTime'] = df['DateTime'].apply(lambda x: x.strftime('%Y.%m.%d %H:%M:%S'))
    
    # Select and reorder columns as needed
    df = df[['DateTime', '<OPEN>', '<HIGH>', '<LOW>', '<CLOSE>', '<TICKVOL>']]

    # Connect to the SQLite database
    conn = sqlite3.connect(db_file_path)
    cursor = conn.cursor()

    # Create CandleData table if it doesn't exist
    create_table_query = """
    CREATE TABLE IF NOT EXISTS CandleData (
        DateTime DATETIME PRIMARY KEY NOT NULL,
        Open REAL NOT NULL,
        High REAL NOT NULL,
        Low REAL NOT NULL,
        Close REAL NOT NULL,
        TickVolume INTEGER NOT NULL
    )
    """
    cursor.execute(create_table_query)

    # Prepare data for bulk insertion
    data_to_insert = df.to_records(index=False).tolist()

    # Insert data into CandleData table in bulk
    insert_query = """
    INSERT OR IGNORE INTO CandleData (DateTime, Open, High, Low, Close, TickVolume)
    VALUES (?, ?, ?, ?, ?, ?)
    """
    cursor.executemany(insert_query, data_to_insert)

    # Commit changes and close the connection
    conn.commit()
    conn.close()

# Example usage
csv_file_path = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Candle Data/GBPUSD_Daily_Jun_30.csv'  # Replace with your actual CSV file path
db_file_path = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Fundamental Data/GBPUSD_DAILY_database.sqlite'  # Replace with your actual database file path
preload_candle_data(csv_file_path, db_file_path)
