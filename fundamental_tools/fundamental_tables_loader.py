import pandas as pd
import sqlite3

# Function to load data from CSV and insert into the SQLite database
def update_usd_interest_rates_bulk(csv_file_path, db_file_path):
    # Read CSV file
    df = pd.read_csv(csv_file_path)

    # Connect to the SQLite database
    conn = sqlite3.connect(db_file_path)
    cursor = conn.cursor()

   

    # Prepare data for bulk insertion
    data_to_insert = df.to_records(index=False).tolist()

    # Insert data into usd_interest_rates table in bulk
    insert_query = """
    INSERT OR IGNORE INTO jpy_interest_rates (date, time, value)
    VALUES (?, ?, ?)
    """
    cursor.executemany(insert_query, data_to_insert)

    # Commit changes and close the connection
    conn.commit()
    conn.close()

# Example usage
csv_file_path = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Fundamental Data/jpy_interest_rates_for_preload.csv'  # Replace with your actual CSV file path   
db_file_path = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Fundamental Data/USDJPY_DAILY_database.sqlite'  # Replace with your actual database file path
update_usd_interest_rates_bulk(csv_file_path, db_file_path)
