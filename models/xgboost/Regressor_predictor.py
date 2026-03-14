import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import os
import math
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# File paths
model_path = r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\cat2\gbpusd\DownPotential\mape\test_size\0.3\CMA-ESsampler\TestSplit\1024\top'  # Adjust this to your model directory
out_of_sample_file = r'C:\Users\angel\CondaProjects\drive\XgBoost\Data\Raw Data\Dataset_builder\Datasets_from_builder\GBPUSD\3800_Testing_dataset_02.csv'  # Adjust this to your out-of-sample data file

# Preprocess the data (make sure this matches your training preprocessing)
df = pd.read_csv(out_of_sample_file, delimiter=',')

float_cols = ['Open', 'High', 'Low', 'Close','VOLUME_ROLLING_MEAN', 'VOLUME_ROLLING_STD','RISK-REWARD']
int_cols = ['DAY', 'TIME','VOLUME', 'CURRENT', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL','PROFIT-POTENCIAL','LOSS-POTENCIAL','VOLUME_ROLLING_SUM']
df[float_cols] = df[float_cols].astype(float)
df[int_cols] = df[int_cols].astype(int)

columns_to_drop = ['date','time','usd_interest_rates', 'usd_interest_rates_changed', 'gbp_interest_rates_changed', 'usd_cpi', 'usd_cpi_changed', 'usd_unemplo', 'usd_unemplo_changed', 'gbp_interest_rates', 'CURRENT_LAG_1', 'CURRENT_LAG_2', 'CURRENT_LAG_3']
df = df.drop(columns=columns_to_drop)

# Shift the target

df["TARGET"] = df['DOWNPOTENCIAL'].shift(-1)
df["TARGET"] = df["TARGET"].fillna(method='ffill')  # Forward fill the last NaN
df['TARGET'] = df['TARGET'].astype(float)

# Separate features and target
y_true = df['TARGET'][:-1]  # Exclude the last row as we don't have the next value to compare
X = df.drop(columns=['TARGET'])  # Ensure current DOWNPOTENCIAL is not a feature


# Find the best model (highest trial number)
#model_files = [f for f in os.listdir(model_path) if f.endswith('.pkl')]
#best_model_file = max(model_files, key=lambda x: int(x.split('_')[2].split('.')[0]))
model_file = 'trial_n_99.pkl'
output_file = f'{model_path}/{model_file}3000_out_of_sample_predictions.csv'

# Load the best model
with open(os.path.join(model_path, model_file), 'rb') as f:
    model = pickle.load(f)

# Make predictions
dtest = xgb.DMatrix(X[:-1])  # Exclude the last row
y_pred = model.predict(dtest)

# Round and clip predictions
y_pred_rounded = np.round(y_pred).clip(0, 100).astype(int)

# Calculate errors
errors = y_true - y_pred

# Create output dataframe
output_df = pd.DataFrame({
    'Actual': y_true,
    'Predicted': y_pred,
    #'Error': errors
})

# Save to CSV
output_df.to_csv(output_file, index=False)

# Calculate and print metrics
mae = mean_absolute_error(y_true, y_pred_rounded)
mse = mean_squared_error(y_true, y_pred_rounded)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred_rounded)
accuracy = np.mean(y_pred_rounded == y_true)

print(f"Out-of-sample metrics:")
print(f"MAE: {mae}")
print(f"MSE: {mse}")
print(f"RMSE: {rmse}")
print(f"R-squared: {r2}")
print(f"Accuracy (exact matches): {accuracy}")

# Optional: Plot error distribution
import matplotlib.pyplot as plt

# Calculate the minimum and maximum errors
min_error = math.floor(min(errors))
max_error = math.ceil(max(errors))

# Create bins with integer edges
bins = range(min_error, max_error + 2, 1)

plt.figure(figsize=(10, 6))
plt.hist(errors, bins=bins, align='left', rwidth=0.8)
plt.title('Distribution of Errors (Out-of-sample)')
plt.xlabel('Error (True - Predicted)')
plt.ylabel('Frequency')
plt.savefig(f'{output_file}_out_of_sample_error_distribution_for_{model_file}.png')
plt.close()

print(f"Predictions saved to {output_file}")
print("Error distribution plot saved as out_of_sample_error_distribution.png")