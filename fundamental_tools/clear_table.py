import sqlite3

def clear_usd_interest_rates_table(db_file_path):
    # Connect to the SQLite database
    conn = sqlite3.connect(db_file_path)
    cursor = conn.cursor()

    # Delete all data from the usd_interest_rates table
    delete_query = "DELETE FROM jpy_interest_rates"
    cursor.execute(delete_query)

    # Commit changes and close the connection
    conn.commit()
    conn.close()

# Example usage
db_file_path = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Fundamental Data/USDJPY_DAILY_database.sqlite'  # Replace with your actual database file path
clear_usd_interest_rates_table(db_file_path)
