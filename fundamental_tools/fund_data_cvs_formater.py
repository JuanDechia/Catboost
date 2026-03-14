import csv
from datetime import datetime
import os
import re

def parse_date(date_str, time_str):
    # Try the original format first
    try:
        return datetime.strptime(f"{date_str} {time_str}", "%m/%d/%y %I:%M:%S %p")
    except ValueError:
        pass
    
    # Try the new format
    try:
        # Remove the (Jul) part if present
        date_str = re.sub(r'\s*\([A-Za-z]+\)', '', date_str)
        return datetime.strptime(f"{date_str} {time_str}", "%b %d, %Y %I:%M:%S %p")
    except ValueError:
        return None

def convert_csv_format(input_path, output_path):
    data = []
    skipped_rows = 0
    with open(input_path, 'r') as input_file:
        csv_reader = csv.reader(input_file)
        
        for row in csv_reader:
            if len(row) != 3:
                skipped_rows += 1
                continue  # Skip rows that don't have exactly 3 columns
            
            date_str, time_str, percentage = row
            
            # Parse the date and time
            date_time = parse_date(date_str, time_str)
            if date_time is None:
                print(f"Skipping row due to unrecognized date format: {date_str}")
                skipped_rows += 1
                continue
            
            print(f"Parsed datetime: {date_time}")  # Debug print
            
            # Add the parsed datetime and original percentage to the list
            data.append((date_time, percentage))
    
    print(f"Number of rows before sorting: {len(data)}")
    print(f"Number of skipped rows: {skipped_rows}")
    print("First 5 rows before sorting:")
    for item in data[:5]:
        print(item)
    
    # Sort the data by date in ascending order (oldest to newest)
    data.sort(key=lambda x: x[0])
    
    print("\nFirst 5 rows after sorting (oldest first):")
    for item in data[:5]:
        print(item)
    
    print("\nLast 5 rows after sorting (newest last):")
    for item in data[-5:]:
        print(item)
    
    # Write the sorted and formatted data to the output CSV
    with open(output_path, 'w', newline='') as output_file:
        csv_writer = csv.writer(output_file)
        for date_time, percentage in data:
            # Format the date and time strings
            new_date = date_time.strftime("%Y-%m-%d")
            new_time = date_time.strftime("%H:%M")
            
            # Remove the '%' symbol from the percentage
            new_percentage = percentage.rstrip('%')
            
            csv_writer.writerow([new_date, new_time, new_percentage])
    
    print(f"\nNumber of rows written to output: {len(data)}")

def main():
    input_path = input("Enter the path to the input CSV file: ")
    output_path = input("Enter the path for the output CSV file: ")
    
    if not os.path.exists(input_path):
        print(f"Error: The input file '{input_path}' does not exist.")
        return
    
    try:
        convert_csv_format(input_path, output_path)
        print(f"Conversion complete. Output saved to '{output_path}'")
    except Exception as e:
        print(f"An error occurred during conversion: {str(e)}")

if __name__ == "__main__":
    main()