import pandas as pd
import sqlite3




# Function to save the entire table as a CSV file
def save_table_to_csv(db_file_path, csv_file_path):
    conn = sqlite3.connect(db_file_path)
    df = pd.read_sql_query("SELECT * FROM jpy_interest_rates", conn)
    df.to_csv(csv_file_path, index=False)
    conn.close()
'''
# Function to delete specific rows based on DateTime
def delete_row_by_datetime(db_file_path, datetime_str):
    conn = sqlite3.connect(db_file_path)
    cursor = conn.cursor()
    delete_query = "DELETE FROM usd_unemployment_rate WHERE date = ?"
    cursor.execute(delete_query, (datetime_str,))
    conn.commit()
    conn.close()
'''
# Example usage

#db_file_path = 'C:/Users/angel/CondaProjects/drive/xgboost-model-analyzer/prog/backend/fundamentals/Fundamental_database.sqlite'
db_file_path = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Fundamental Data/USDJPY_DAILY_database.sqlite'
# Delete a specific row
#datetime_to_delete = '2024-03-20'  # Replace with the specific DateTime value to delete
#delete_row_by_datetime(db_file_path, datetime_to_delete)


# Save the table to CSV
save_csv_path = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/DataBases/jpy_interest_rates_table.csv'  # Replace with your desired output path
save_table_to_csv(db_file_path, save_csv_path)