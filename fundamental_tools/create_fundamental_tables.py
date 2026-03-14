import sqlite3

# Connect to the SQLite database
conn = sqlite3.connect('C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Fundamental Data/USDJPY_DAILY_database.sqlite')
cursor = conn.cursor()

# Create tables for forex fundamental data releases
fundamental_table_names = ['jpy_interest_rates', 'jpy_cpi', 'jpy_unemployment_rate']
for table_name in fundamental_table_names:
    cursor.execute(f'''
    CREATE TABLE IF NOT EXISTS {table_name} (
        date TEXT,
        time TEXT,
        value REAL
    )
    ''')


# Commit changes and close the connection
conn.commit()
conn.close()
