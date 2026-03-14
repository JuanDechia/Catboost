import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from collections import Counter
import math

# --- Setup ---
# Create a directory to save plots if it doesn't exist
if not os.path.exists('plots_raw'):
    os.makedirs('plots_raw')

# --- Data Loading and Initial Preparation ---
# Load the raw OHLCV data
# Assuming the CSV file is named 'GBPUSD_H4.csv' in the same directory
df = pd.read_csv('GBPUSD_H4.csv')

# Sanitize column names: remove '<' and '>' characters
df.columns = [col.replace('<', '').replace('>', '') for col in df.columns]

# Convert DATE and TIME to a single datetime column and set it as the index
df['DATETIME'] = pd.to_datetime(df['DATE'] + ' ' + df['TIME'])
df.set_index('DATETIME', inplace=True)

# --- Data Cleaning and Preprocessing ---
# Clip the 'TICKVOL' feature at the 99th percentile to handle extreme outliers
upper_limit = df['TICKVOL'].quantile(0.99)
df['TICKVOL_CAPPED'] = df['TICKVOL'].clip(upper=upper_limit)

# Create the final, cleaned DataFrame for analysis and export.
# We drop the original date/time columns and the original, un-capped TICKVOL.
df_cleaned = df.drop(columns=['DATE', 'TIME', 'TICKVOL'])

# --- Data Analysis and Visualization on Cleaned Data ---
print("--- Cleaned DataFrame Information ---")
# Display basic information about the cleaned data
print(df_cleaned.info())
print("\nFirst few rows of the cleaned DataFrame:")
print(df_cleaned.head())

# Check for any missing values in the cleaned data
print("\nMissing values per column in cleaned data:")
print(df_cleaned.isnull().sum())

# Display summary statistics for the cleaned data
print("\nSummary statistics of cleaned DataFrame:")
print(df_cleaned.describe())

# Plot distributions for each feature in the cleaned DataFrame
print("\nGenerating and saving distribution plots...")
for feature in df_cleaned.columns:
    plt.figure(figsize=(10, 6))
    sns.histplot(df_cleaned[feature], kde=True)
    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Count')
    plt.tight_layout()
    # Create a safe filename for the plot
    safe_feature = feature.replace('/', '_').replace('\\', '_').replace(' ', '_')
    plt.savefig(f'plots_raw/distribution_{safe_feature}.png')
    plt.close()

# Create and save a box plot for all cleaned features
print("Generating and saving the combined box plot...")
plt.figure(figsize=(12, 6))
df_cleaned.boxplot()
plt.title('Box Plot of Cleaned OHLCV Features')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('plots_raw/boxplot_cleaned_all_features.png')
plt.close()

# Function to detect outliers using the IQR method
def detect_outliers(df, n, features):
    """Detects outliers based on the IQR method."""
    outlier_indices = []
    for col in features:
        Q1 = np.percentile(df[col], 25)
        Q3 = np.percentile(df[col], 75)
        IQR = Q3 - Q1
        outlier_step = 1.5 * IQR
        # Find indices of outliers
        outlier_list_col = df[(df[col] < Q1 - outlier_step) | (df[col] > Q3 + outlier_step)].index
        outlier_indices.extend(outlier_list_col)
    # Count occurrences of each outlier index
    outlier_indices = Counter(outlier_indices)
    # Return indices that are outliers in more than 'n' features
    multiple_outliers = list(k for k, v in outlier_indices.items() if v > n)
    return multiple_outliers

# Detect outliers in the OHLC features (as discussed, these are likely valid market moves)
# We exclude TICKVOL_CAPPED from this specific check as we've already handled its extremes.
ohlc_features = ['OPEN', 'HIGH', 'LOW', 'CLOSE']
outliers_found = detect_outliers(df_cleaned, 0, ohlc_features) # Using n=0 to find any outlier
print(f"\nNumber of timestamps with at least one outlier in OHLC features: {len(outliers_found)}")


# Generate and save individual boxplots for each feature to highlight their own outliers
print("Generating and saving individual box plots...")
for feature in df_cleaned.columns:
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=df_cleaned[feature])
    plt.title(f'Boxplot of {feature}')
    plt.tight_layout()
    safe_feature = feature.replace('/', '_').replace('\\', '_').replace(' ', '_')
    plt.savefig(f'plots_raw/boxplot_{safe_feature}.png')
    plt.close()

# --- Final Output ---
# Save the cleaned DataFrame to a new CSV file for the next stage of your project
df_cleaned.to_csv('cleaned_ohlc_output.csv', index=True)

print("\n----------------------------------------------------")
print("Script finished successfully.")
print("All plots have been saved in the 'plots_raw' directory.")
print("Cleaned data has been saved to 'cleaned_ohlc_output.csv'.")
print("----------------------------------------------------")