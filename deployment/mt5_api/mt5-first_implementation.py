import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime
import pytz
import pickle
from decimal import Decimal, ROUND_HALF_UP
import xgboost as xgb  # Import xgboost for DMatrix

# Feature Calculation Methods
def calculate_body_wigs(df):
    df['CURRENT'] = (df['Close'] > df['Open']).astype(int)
    df['BODY'] = df.apply(lambda row: int(Decimal((row['Close'] - row['Open']) * 10000 if row['CURRENT'] == 1 else (row['Open'] - row['Close']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    df['UPWIG'] = df.apply(lambda row: int(Decimal((row['High'] - row['Close']) * 10000 if row['CURRENT'] == 1 else (row['High'] - row['Open']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    df['LOWWIG'] = df.apply(lambda row: int(Decimal((row['Close'] - row['Low']) * 10000 if row['CURRENT'] == 0 else (row['Open'] - row['Low']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    df['UPPOTENCIAL'] = df.apply(lambda row: int(Decimal((row['High'] - row['Open']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    df['DOWNPOTENCIAL'] = df.apply(lambda row: int(Decimal((row['Open'] - row['Low']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    return df

def add_rolling_volume_features(df, volume_window):
    df['VOLUME_ROLLING_MEAN'] = df['VOLUME'].rolling(window=volume_window).mean()
    df['VOLUME_ROLLING_SUM'] = df['VOLUME'].rolling(window=volume_window).sum()
    df['VOLUME_ROLLING_STD'] = df['VOLUME'].rolling(window=volume_window).std()
    return df

def calculate_profit_loss_potential(df):
    df['PROFIT-POTENCIAL'] = df.apply(lambda row: row['UPPOTENCIAL'] if row['CURRENT'] == 1 else row['DOWNPOTENCIAL'], axis=1)
    df['LOSS-POTENCIAL'] = df.apply(lambda row: row['DOWNPOTENCIAL'] if row['CURRENT'] == 1 else row['UPPOTENCIAL'], axis=1)
    return df

def calculate_risk_reward(df):
    df['RISK-REWARD'] = (df['PROFIT-POTENCIAL'] + 1e-8) / (df['LOSS-POTENCIAL'] + 1e-8)
    return df

def calculate_day_time(df):
    df['DAY'] = df['datetime'].apply(lambda x: x.weekday() + 2)  # Adjusting to match your original code
    df['TIME'] = df['datetime'].apply(lambda x: '{:02d}'.format(x.hour))
    return df

# Load Models
def load_models(up_model_path, down_model_path):
    with open(up_model_path, 'rb') as f:
        uppotential_model = pickle.load(f)
    with open(down_model_path, 'rb') as f:
        downpotential_model = pickle.load(f)
    return uppotential_model, downpotential_model

# Main function
def main():
    # Replace these with your actual login credentials
    LOGIN = 52004654         # Your account number
    PASSWORD = "$fjdU7jFFNTgph"
    SERVER = "ICMarketsSC-Demo"  # Your broker's server name

    # Initialize connection to MetaTrader 5
    if not mt5.initialize(login=LOGIN, password=PASSWORD, server=SERVER):
        print("initialize() failed, error code =", mt5.last_error())
        quit()

    # Set up trading parameters
    symbol = "BTCUSD"  # Change to your desired symbol
    timeframe = mt5.TIMEFRAME_M5  # Adjust timeframe if needed
    bars_needed = 10  # Number of bars required for calculations

    # Ensure the symbol is available in Market Watch
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        print(f"{symbol} not found, cannot proceed")
        mt5.shutdown()
        quit()
    if not symbol_info.visible:
        if not mt5.symbol_select(symbol, True):
            print(f"Failed to select {symbol}, exit")
            mt5.shutdown()
            quit()

    # Set timezone to UTC
    timezone = pytz.timezone("Etc/UTC")

    # Retrieve OHLCV data starting from the last closed bar (index 1)
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 1, bars_needed)
    if rates is None or len(rates) < bars_needed:
        print("Failed to retrieve enough bars for calculations")
        mt5.shutdown()
        quit()

    # Convert to DataFrame
    df = pd.DataFrame(rates)
    df['datetime'] = pd.to_datetime(df['time'], unit='s')

    # Rename columns to match feature calculation functions
    df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'tick_volume': 'VOLUME'}, inplace=True)

    # Calculate features
    df = calculate_body_wigs(df)
    df = calculate_day_time(df)
    df = add_rolling_volume_features(df, volume_window=5)
    df = calculate_profit_loss_potential(df)
    df = calculate_risk_reward(df)

    # Set the feature order as used during training
    feature_order = [
        'Open', 'High', 'Low', 'Close', 'DAY', 'TIME', 'VOLUME', 'BODY', 'UPWIG', 'LOWWIG',
        'UPPOTENCIAL', 'DOWNPOTENCIAL', 'CURRENT', 'VOLUME_ROLLING_MEAN',
        'VOLUME_ROLLING_SUM', 'VOLUME_ROLLING_STD', 'PROFIT-POTENCIAL', 'LOSS-POTENCIAL', 'RISK-REWARD'
    ]

    # Ensure that all required features are present
    missing_features = set(feature_order) - set(df.columns)
    if missing_features:
        print(f"Missing features: {missing_features}")
        mt5.shutdown()
        quit()

    # Select the last row for prediction
    input_data = df.iloc[-1:][feature_order]
    print(input_data)

    # Convert 'DAY' and 'TIME' to appropriate types if necessary
    input_data['DAY'] = input_data['DAY'].astype(int)
    input_data['TIME'] = input_data['TIME'].astype(int)

    # Load models
    up_model_path = r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\gbpusd\UPPotential\mape\test_size\0.3\CMA-ESsampler\TestSplit\1024\top\trial_n_191.pkl'
    down_model_path = r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\gbpusd\DownPotential\Search\test_size\0.2\CMA-ESsampler\TestSplit\top\trial_n_185.pkl'
    uppotential_model, downpotential_model = load_models(up_model_path, down_model_path)

    # Prepare data for prediction
    X = input_data.values
    print(X)
    feature_names = input_data.columns.tolist()

    # Create DMatrix
    dmatrix = xgb.DMatrix(X, feature_names=feature_names)

    # Make predictions
    up_prediction = uppotential_model.predict(dmatrix)
    down_prediction = downpotential_model.predict(dmatrix)

    # Since the predictions are arrays, get the first element
    up_prediction = up_prediction[0]
    down_prediction = down_prediction[0]

    # Print predictions
    print(f"Up Potential Prediction: {up_prediction}")
    print(f"Down Potential Prediction: {down_prediction}")

    # Shutdown connection to MetaTrader 5
    mt5.shutdown()

if __name__ == "__main__":
    main()
