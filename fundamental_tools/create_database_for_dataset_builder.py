import sqlite3

def create_database(db_path):
    # Connect to the SQLite database (creates a new database if it doesn't exist)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Create tables for forex fundamental data releases
    fundamental_table_names = ['usd_interest_rates', 'gbp_interest_rates', 'usd_cpi', 'usd_unemployment_rate']
    for table_name in fundamental_table_names:
        cursor.execute(f'''
        CREATE TABLE IF NOT EXISTS {table_name} (
            date TEXT,
            time TEXT,
            value REAL
        )
        ''')

    # Create table for candle data
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS CandleData (
        DateTime DATETIME PRIMARY KEY NOT NULL, 
        Open REAL NOT NULL, 
        High REAL NOT NULL, 
        Low REAL NOT NULL, 
        Close REAL NOT NULL, 
        TickVolume INTEGER NOT NULL
    )
    ''')

    # Commit changes and close the connection
    conn.commit()
    conn.close()
    print("Database and tables created successfully.")

# Specify the path to the new database
db_path = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Fundamental Data/USDJPY_DAILY_database.sqlite'

# Create the new database and tables
create_database(db_path)
