import pandas as pd
import numpy as np
import pickle
import xgboost as xgb
import logging
import os

# -------------------------------
# Step 1: Setup Logging
# -------------------------------
def setup_logging(log_file='csv_generation.log'):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logging.info("Logging is set up.")

# -------------------------------
# Step 2: Define Constants and Parameters
# -------------------------------
# Modify these paths as per your environment
UP_MODEL_PATH = r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\cat2\gbpusd\UPPotential\mape\test_size\0.3\CMA-ESsampler\TestSplit\1024\top\trial_n_99.pkl'
DOWN_MODEL_PATH = r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\cat2\gbpusd\DownPotential\mape\test_size\0.3\CMA-ESsampler\TestSplit\1024\top\trial_n_99.pkl'
DATASET_PATH = r'C:\Users\angel\CondaProjects\drive\XgBoost\Data\Raw Data\Dataset_builder\Datasets_from_builder\GBPUSD\7000_Testing_dataset_02.csv'
OUTPUT_CSV_PATH = r'C:\Users\angel\CondaProjects\drive\XgBoost\Data\datsets for mt5/mt5_predictions.csv'


# Date and Time formats for MetaTrader 5
DATE_FORMAT = '%Y.%m.%d'  # e.g., 2024.04.27
TIME_FORMAT = '%H:%M'     # e.g., 14:30

# -------------------------------
# Step 3: Load Trained Models
# -------------------------------
def load_models(up_model_path, down_model_path):
    logging.info("Loading models...")
    if not os.path.exists(up_model_path):
        logging.error(f"UPPOTENCIAL model file not found at {up_model_path}")
        raise FileNotFoundError(f"UPPOTENCIAL model file not found at {up_model_path}")
    if not os.path.exists(down_model_path):
        logging.error(f"DOWNPOTENCIAL model file not found at {down_model_path}")
        raise FileNotFoundError(f"DOWNPOTENCIAL model file not found at {down_model_path}")
    
    with open(up_model_path, 'rb') as f:
        uppotential_model = pickle.load(f)
    logging.info("UPPOTENCIAL model loaded successfully.")
    
    with open(down_model_path, 'rb') as f:
        downpotential_model = pickle.load(f)
    logging.info("DOWNPOTENCIAL model loaded successfully.")
    
    return uppotential_model, downpotential_model

# -------------------------------
# Step 4: Load and Preprocess Dataset
# -------------------------------
def load_and_preprocess_dataset(dataset_path):
    logging.info("Loading dataset...")
    if not os.path.exists(dataset_path):
        logging.error(f"Dataset file not found at {dataset_path}")
        raise FileNotFoundError(f"Dataset file not found at {dataset_path}")
    
    df = pd.read_csv(dataset_path, delimiter=',')
    logging.info(f"Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns.")
    
    # Ensure 'date' and 'time' columns are present
    if 'date' not in df.columns or 'time' not in df.columns:
        logging.error("Dataset must contain 'date' and 'time' columns.")
        raise KeyError("Dataset must contain 'date' and 'time' columns.")
    
    # Define columns and their types
    float_cols = ['Open', 'High', 'Low', 'Close', 'VOLUME_ROLLING_MEAN', 'VOLUME_ROLLING_STD', 'RISK-REWARD']
    int_cols = ['DAY', 'TIME', 'VOLUME', 'CURRENT', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL', 
                'PROFIT-POTENCIAL', 'LOSS-POTENCIAL', 'VOLUME_ROLLING_SUM']
    
    # Convert data types
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)
        else:
            logging.warning(f"Expected float column '{col}' not found in dataset.")
    
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)
        else:
            logging.warning(f"Expected int column '{col}' not found in dataset.")
    
    # Drop unnecessary columns (excluding 'date' and 'time')
    columns_to_drop = ['usd_interest_rates', 'usd_interest_rates_changed', 
                       'gbp_interest_rates_changed', 'usd_cpi', 'usd_cpi_changed', 
                       'usd_unemplo', 'usd_unemplo_changed', 'gbp_interest_rates', 
                       'CURRENT_LAG_1', 'CURRENT_LAG_2', 'CURRENT_LAG_3']
    existing_columns_to_drop = [col for col in columns_to_drop if col in df.columns]
    df = df.drop(columns=existing_columns_to_drop)
    logging.info(f"Dropped columns: {existing_columns_to_drop}")
    
    # Reorder columns to match the training data order (excluding 'date' and 'time')
    expected_columns = ['Open', 'High', 'Low', 'Close', 'DAY', 'TIME', 'VOLUME', 'BODY', 
                        'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL', 'CURRENT', 
                        'VOLUME_ROLLING_MEAN', 'VOLUME_ROLLING_SUM', 'VOLUME_ROLLING_STD', 
                        'PROFIT-POTENCIAL', 'LOSS-POTENCIAL', 'RISK-REWARD']
    existing_expected_columns = [col for col in expected_columns if col in df.columns]
    # Ensure 'date' and 'time' are retained
    df = df[existing_expected_columns + ['date', 'time']]
    logging.info(f"Reordered columns to: {existing_expected_columns + ['date', 'time']}")
    
    return df

# -------------------------------
# Step 5: Generate Predictions
# -------------------------------
def generate_predictions(df, uppotential_model, downpotential_model):
    logging.info("Generating predictions using both models...")
    
    # Prepare feature matrix (exclude 'date' and 'time')
    feature_columns = df.columns.tolist()
    # Exclude 'date' and 'time'
    exclude_columns = ['date', 'time']
    feature_columns = [col for col in feature_columns if col not in exclude_columns]
    
    X = df[feature_columns]
    
    # Create DMatrix for XGBoost
    dmatrix = xgb.DMatrix(X, feature_names=feature_columns)
    logging.info("Created DMatrix for prediction.")
    
    # Predict using both models
    up_predictions = uppotential_model.predict(dmatrix)
    down_predictions = downpotential_model.predict(dmatrix)
    
    # Add predictions to the DataFrame
    df['Up'] = up_predictions
    df['Down'] = down_predictions
    
    logging.info("Predictions generated and added to the DataFrame.")
    
    return df

# -------------------------------
# Step 6: Format Date and Time Columns
# -------------------------------
def format_datetime(df):
    logging.info("Formatting 'date' and 'time' to 'Date' and 'Time' columns as per MetaTrader 5 requirements.")
    
    # Convert 'date' from 'YYYY-MM-DD' to 'YYYY.MM.DD'
    try:
        df['Formatted_Date'] = pd.to_datetime(df['date'], format='%Y-%m-%d').dt.strftime(DATE_FORMAT)
        logging.info("Formatted 'date' successfully.")
    except Exception as e:
        logging.error(f"Error formatting 'date': {e}")
        raise e
    
    # Handle 'time' as string in 'HH:MM:SS' format
    try:
        # Define a helper function to format time
        def format_time(time_str):
            # Convert string to datetime object
            time_obj = pd.to_datetime(time_str, format='%H:%M:%S')
            # Format to 'HH:MM'
            return time_obj.strftime(TIME_FORMAT)
        
        df['Formatted_Time'] = df['time'].apply(format_time)
        logging.info("Formatted 'time' successfully.")
    except Exception as e:
        logging.error(f"Error formatting 'time': {e}")
        raise e
    
    # Drop original 'date' and 'time' columns
    df = df.drop(columns=['date', 'time'])
    
    return df

# -------------------------------
# Step 7: Create and Export CSV
# -------------------------------
def create_and_export_csv(df, output_csv_path):
    logging.info(f"Creating output CSV at {output_csv_path}...")
    
    # Select only the required columns
    required_columns = ['Formatted_Date', 'Formatted_Time', 'Up', 'Down']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        logging.error(f"Missing required columns for CSV: {missing_columns}")
        raise KeyError(f"Missing required columns for CSV: {missing_columns}")
    
    output_df = df[required_columns].rename(columns={
        'Formatted_Date': 'Date',
        'Formatted_Time': 'Time'
    })
    
    # Export to CSV without the index
    try:
        output_df.to_csv(output_csv_path, index=False)
        logging.info(f"CSV file created successfully at {output_csv_path}.")
    except Exception as e:
        logging.error(f"Failed to export CSV: {e}")
        raise e
    
    return output_df

# -------------------------------
# Step 8: Validate the Generated CSV
# -------------------------------
def validate_csv(output_csv_path):
    logging.info("Validating the generated CSV file...")
    
    if not os.path.exists(output_csv_path):
        logging.error(f"CSV file not found at {output_csv_path}")
        raise FileNotFoundError(f"CSV file not found at {output_csv_path}")
    
    df = pd.read_csv(output_csv_path)
    logging.info(f"CSV contains {df.shape[0]} rows and {df.shape[1]} columns.")
    
    # Basic validation
    if df.isnull().values.any():
        logging.warning("CSV contains missing values. Please check the data.")
    else:
        logging.info("No missing values found in the CSV.")
    
    # Check date and time formats for a few samples
    sample = df.head(5)
    logging.info("Sample of the CSV:")
    logging.info(sample)
    
    logging.info("CSV validation completed.")
    return df

# -------------------------------
# Step 9: Main Execution
# -------------------------------
def main():
    try:
        setup_logging()
        logging.info("Starting CSV generation process.")
        
        # Load models
        uppotential_model, downpotential_model = load_models(UP_MODEL_PATH, DOWN_MODEL_PATH)
        
        # Load and preprocess dataset
        df = load_and_preprocess_dataset(DATASET_PATH)
        
        # Generate predictions
        df = generate_predictions(df, uppotential_model, downpotential_model)
        
        # Format Date and Time
        df = format_datetime(df)
        
        # Create and export CSV
        output_df = create_and_export_csv(df, OUTPUT_CSV_PATH)
        
        # Validate CSV
        validated_df = validate_csv(OUTPUT_CSV_PATH)
        
        logging.info("CSV generation process completed successfully.")
        print(f"CSV file generated at: {OUTPUT_CSV_PATH}")
    
    except Exception as e:
        logging.error(f"An error occurred during CSV generation: {e}")
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()



