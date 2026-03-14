import pandas as pd
from  add_features import apply_all_features
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from collections import Counter
import os
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import math
from statsmodels.tsa.seasonal import seasonal_decompose


# Create a directory to save plots
if not os.path.exists('plots'):
    os.makedirs('plots')

# Load the data
df = pd.read_csv(r"C:\Users\angel\CondaProjects\drive\dataset analizer\GBPUSD_H4.csv")

# Convert 'date' and 'time' columns to datetime
#df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['time'])
#df.set_index('datetime', inplace=True)
#df = apply_all_features(df)
# Remove non-numeric columns
df_numeric = df.select_dtypes(include=[np.number])

# Display basic information about the dataset
print(df_numeric.info())
print("\nFirst few rows of the dataset:")
print(df_numeric.head())

# Check for missing values
print("\nMissing values:")
print(df_numeric.isnull().sum())

# Display summary statistics
print("\nSummary statistics:")
print(df_numeric.describe())

# Analyze the 'CURRENT' column
print("\nUnique values in CURRENT column:")
print(df_numeric['CURRENT'].value_counts())

print("\nDistribution of CURRENT column:")
print(df_numeric['CURRENT'].value_counts(normalize=True))

# Plot the distribution of the CURRENT column
plt.figure(figsize=(10, 6))
sns.countplot(x='CURRENT', data=df_numeric)
plt.title('Distribution of CURRENT Column')
plt.savefig('plots/current_distribution.png')
plt.close()

# Generalize: Plot distribution for each feature
for feature in df_numeric.columns:
    plt.figure(figsize=(10, 6))
    # Use countplot for discrete/categorical, histplot for continuous
    if df_numeric[feature].nunique() < 20 and df_numeric[feature].dtype in [np.int64, np.int32]:
        sns.countplot(x=feature, data=df_numeric)
    else:
        sns.histplot(df_numeric[feature], kde=True)
    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'plots/distribution_{feature}.png')
    plt.close()

# Visualize the price movement and CURRENT
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
ax1.plot(df_numeric.index, df_numeric['Close'])
ax1.set_title('Forex Pair Price Movement')
ax1.set_xlabel('Date')
ax1.set_ylabel('Close Price')
ax1.tick_params(axis='x', rotation=45)

ax2.scatter(df_numeric.index, df_numeric['CURRENT'], c=df_numeric['CURRENT'], cmap='coolwarm')
ax2.set_title('CURRENT Column Over Time')
ax2.set_xlabel('Date')
ax2.set_ylabel('CURRENT')
ax2.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('plots/price_and_current.png')
plt.close()

# Correlation heatmap
def plot_correlation_heatmap(df, output_file='plots/correlation_heatmap.png'):
    """
    Create and save an improved correlation heatmap for numeric columns only.
    
    Parameters:
    df (pandas.DataFrame): The dataframe containing the features
    output_file (str): Path to save the output image
    """
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    
    # Compute the correlation matrix
    corr = numeric_df.corr()

    # Set up the matplotlib figure
    fig, ax = plt.subplots(figsize=(200, 160))  # Increase figure size

    # Create a mask to hide the upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # Generate a custom diverging colormap
    cmap = sns.diverging_palette(230, 20, as_cmap=True)

    # Draw the heatmap
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=.3, vmin=-.3, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .5},
                annot=True, fmt=".2f", annot_kws={"size": 8})  # Reduce annotation font size

    # Rotate the tick labels and set alignment
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    # Adjust layout and title
    plt.tight_layout()
    plt.title("Correlation Heatmap of Numeric Features", fontsize=16, pad=20)

    # Save the figure
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Correlation heatmap saved to {output_file}")

    # Print excluded columns
    excluded_columns = set(df.columns) - set(numeric_df.columns)
    if excluded_columns:
        print("Excluded non-numeric columns:", ", ".join(excluded_columns))
plot_correlation_heatmap(df)

# Box plot for numerical features
plt.figure(figsize=(20, 10))
df_numeric.boxplot(figsize=(20, 10))
plt.title('Box Plot of Numerical Features')
plt.xticks(rotation=90)
plt.savefig('plots/boxplot.png')
plt.close()

# Function to plot histograms




def analyze_volume_range(df):
    # Ensure the dataframe is sorted by date
    df = df.sort_index()
    
    # 1. Scatter plot of Volume vs range
    plt.figure(figsize=(15, 10))
    plt.subplot(3, 1, 1)
    plt.scatter(df['VOLUME'], df['RANGE'], alpha=0.5)
    plt.title('Relationship between VOLUME and RANGE')
    plt.xlabel('VOLUME')
    plt.ylabel('RANGE')
    
    # 2. Time series plot of volume and RANGE
    fig, ax1 = plt.subplots(figsize=(15, 6))
    ax1.set_xlabel('Date')
    ax1.set_ylabel('VOLUME', color='tab:blue')
    ax1.plot(df.index, df['VOLUME'], color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('RANGE', color='tab:orange')
    ax2.plot(df.index, df['RANGE'], color='tab:orange')
    ax2.tick_params(axis='y', labelcolor='tab:orange')
    
    plt.title('VOLUME and RANGE Over Time')
    fig.tight_layout()
    plt.savefig('plots/volume_RANGE_time_series.png')
    plt.close()
    
    # 3. Correlation analysis for different time periods
    periods = [('2000-2005', '2000-01-01', '2005-12-31'),
               ('2006-2011', '2006-01-01', '2011-12-31'),
               ('2012-2017', '2012-01-01', '2017-12-31'),
               ('2018-2024', '2018-01-01', '2024-12-31')]
    
    correlations = {}
    for period_name, start_date, end_date in periods:
        period_df = df.loc[start_date:end_date]
        correlations[period_name] = period_df['VOLUME'].corr(period_df['RANGE'])
    
    print("Correlation between Volume and RANGE for different periods:")
    for period, corr in correlations.items():
        print(f"{period}: {corr:.4f}")
    
    # 4. Moving correlation
    window = 30 * 6  # 30 days * 6 (assuming 6 4-hour candles per day)
    rolling_corr = df['VOLUME'].rolling(window=window).corr(df['RANGE'])
    
    plt.figure(figsize=(15, 6))
    plt.plot(df.index, rolling_corr)
    plt.title(f'{window}-period Rolling Correlation between VOLUME and RANGE')
    plt.xlabel('Date')
    plt.ylabel('Correlation')
    plt.savefig('plots/volume_RANGE_rolling_correlation.png')
    plt.close()
    
    # 5. Volume vs Absolute RANGE Size
    df['ABS_RANGE'] = df['RANGE'].abs()
    plt.figure(figsize=(15, 6))
    plt.scatter(df['VOLUME'], df['ABS_RANGE'], alpha=0.5)
    plt.title('VOLUME vs Absolute RANGE Size')
    plt.xlabel('VOLUME')
    plt.ylabel('Absolute RANGE Size')
    plt.savefig('plots/volume_vs_abs_RANGE.png')
    plt.close()

# Call the function
analyze_volume_range(df)

def plot_histograms(dataframe, columns):
    n_cols = len(columns)
    n_rows = math.ceil(n_cols / 4)  # We'll use 4 columns max
    fig, axes = plt.subplots(n_rows, min(n_cols, 4), figsize=(20, 5*n_rows))
    axes = axes.flatten() if n_cols > 4 else [axes]  # Flatten only if we have multiple rows
    
    for i, col in enumerate(columns):
        sns.histplot(data=dataframe, x=col, ax=axes[i], kde=True)
        axes[i].set_title(f'Distribution of {col}')
        axes[i].tick_params(axis='x', rotation=45)
    
    # Remove any unused subplots
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])
    
    plt.tight_layout()
    plt.savefig('plots/histograms.png')
    plt.close()

# Replace the existing plot_histograms function with this updated version
# Then, call it like this:
plot_histograms(df_numeric, df_numeric.columns)

# Check for outliers using IQR
def detect_outliers(df, n, features):
    outlier_indices = []
    for col in features:
        Q1 = np.percentile(df[col], 25)
        Q3 = np.percentile(df[col], 75)
        IQR = Q3 - Q1
        outlier_step = 1.5 * IQR
        outlier_list_col = df[(df[col] < Q1 - outlier_step) | (df[col] > Q3 + outlier_step)].index
        outlier_indices.extend(outlier_list_col)
    outlier_indices = Counter(outlier_indices)
    multiple_outliers = list(k for k, v in outlier_indices.items() if v > n)
    return multiple_outliers

# Detect outliers
outliers_to_drop = detect_outliers(df_numeric, 2, df_numeric.columns)
print(f"\nNumber of outliers detected: {len(outliers_to_drop)}")

# Remove outliers
df_clean = df_numeric.drop(outliers_to_drop, axis=0).reset_index(drop=True)

from sklearn.impute import SimpleImputer

# Prepare features and target
features = [col for col in df_clean.columns if col != 'CURRENT']
X = df_clean[features]
y = df_clean['CURRENT']

# Check for NaN values
print("\nNaN values in the dataset:")
print(X.isna().sum())

# Impute NaN values
imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(X)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Check class imbalance
print("\nClass distribution:")
print(y.value_counts(normalize=True))

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print("\nClass distribution after SMOTE:")
print(pd.Series(y_train_resampled).value_counts(normalize=True))

# Final dataset shape
print("\nFinal training dataset shape:", X_train_resampled.shape)
print("Final test dataset shape:", X_test_scaled.shape)

# Analyze the relationship between CURRENT and other features
for feature in features:
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=feature, y='CURRENT', data=df_clean)
    plt.title(f'Relationship between {feature} and CURRENT')
    plt.xticks(rotation=45)
    plt.savefig(f'plots/scatter_{feature}_vs_current.png')
    plt.close()

# Time series analysis of CURRENT
plt.figure(figsize=(15, 6))
df_clean['CURRENT'].plot()
plt.title('CURRENT Over Time')
plt.xlabel('Date')
plt.ylabel('CURRENT')
plt.savefig('plots/current_time_series.png')
plt.close()

# Autocorrelation plot of CURRENT
from pandas.plotting import autocorrelation_plot
plt.figure(figsize=(15, 6))
autocorrelation_plot(df_clean['CURRENT'])
plt.title('Autocorrelation Plot of CURRENT')
plt.savefig('plots/current_autocorrelation.png')
plt.close()
df.to_csv('output.csv', index=False)
print("All plots have been saved in the 'plots' directory.")