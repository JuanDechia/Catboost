import pandas as pd

# Load the data from the CSV file
file_path = 'C:/Users/angel/CondaProjects/drive/XgBoost/Raw Data/Raw data for database/GBPUSD_H4_for_simulation_preloading.csv'  # Change this to the path of your CSV file
data = pd.read_csv(file_path)

# Convert the date column to datetime format and then format it to 'YYYY-MM-DD'
data['DATE'] = pd.to_datetime(data['DATE']).dt.strftime('%Y.%m.%d')

# Save the formatted data back to a new CSV file
output_file_path = 'C:/Users/angel/CondaProjects/drive/XgBoost/Raw Data/Raw data for database/GBPUSD_H4_for_simulation_preloading_output.csv'  # Change this to your desired output file path
data.to_csv(output_file_path, index=False)

print("Dates have been formatted and saved to:", output_file_path)
