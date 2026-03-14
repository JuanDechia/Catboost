import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
import pytz
import pickle
from decimal import Decimal, ROUND_HALF_UP
import xgboost as xgb
import time
import os
from dotenv import load_dotenv
import json
import math
import traceback
import logging
import threading

# Configure Logging
logging.basicConfig(
    filename='trading_bot.log',  # Log file path
    level=logging.INFO,          # Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# Feature Calculation Methods (unchanged)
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
    df['DAY'] = df['datetime'].apply(lambda x: x.weekday() + 1)  # Adjusting to match your original code
    df['TIME'] = df['datetime'].apply(lambda x: '{:02d}'.format(x.hour))
    return df

def load_models(up_model_path, down_model_path):
    with open(up_model_path, 'rb') as f:
        uppotential_model = pickle.load(f)
    with open(down_model_path, 'rb') as f:
        downpotential_model = pickle.load(f)
    return uppotential_model, downpotential_model

def is_market_open(symbol):
    """Check if the market is open for the given symbol."""
    tick = mt5.symbol_info_tick(symbol)
    return tick is not None

def save_pending_order(order_data):
    """Save pending order data to a file."""
    with open('pending_order.json', 'w') as f:
        json.dump(order_data, f)

def load_pending_order():
    """Load pending order data from a file."""
    if os.path.exists('pending_order.json'):
        with open('pending_order.json', 'r') as f:
            return json.load(f)
    return None

def remove_pending_order():
    """Remove the pending order file."""
    if os.path.exists('pending_order.json'):
        os.remove('pending_order.json')

def heartbeat(interval=300):
    """Logs a heartbeat message at specified intervals."""
    while True:
        logging.info("Heartbeat: Script is running smoothly.")
        time.sleep(interval)

def main():
    # Start Heartbeat Thread
    heartbeat_thread = threading.Thread(target=heartbeat, args=(300,), daemon=True)
    heartbeat_thread.start()

    # Load environment variables from .env file
    load_dotenv()

    # Retrieve and validate environment variables
    try:
        login_str = os.getenv("MT5_LOGIN")
        if login_str is None:
            raise ValueError("MT5_LOGIN is not set")
        LOGIN = int(login_str)

        PASSWORD = os.getenv("MT5_PASSWORD")
        if PASSWORD is None:
            raise ValueError("MT5_PASSWORD is not set")

        SERVER = os.getenv("MT5_SERVER")
        if SERVER is None:
            raise ValueError("MT5_SERVER is not set")

        UP_MODEL_PATH = os.getenv("UP_MODEL_PATH")
        DOWN_MODEL_PATH = os.getenv("DOWN_MODEL_PATH")
        if not UP_MODEL_PATH or not DOWN_MODEL_PATH:
            raise ValueError("Model paths are not set in the environment variables.")

    except (TypeError, ValueError) as e:
        logging.error(f"Error loading environment variables: {e}")
        return

    # Initialize connection to MetaTrader 5
    if not mt5.initialize(login=LOGIN, password=PASSWORD, server=SERVER):
        error_code, description = mt5.last_error()
        logging.error(f"initialize() failed, error code = {error_code}, description = {description}")
        return

    logging.info("Successfully initialized connection to MetaTrader 5.")

    # Set up trading parameters
    symbol = "GBPUSD"  # Change to your desired symbol
    timeframe = mt5.TIMEFRAME_M5  # Adjust timeframe if needed
    bars_needed = 10  # Number of bars required for calculations
    volume_window = 5  # Window size for rolling volume features
    RISK_REWARD_RATIO = 1  # Minimum acceptable risk-reward ratio
    RISK_PER_TRADE_PERCENTAGE = 0.1  # Risk per trade as a percentage of account balance
    MIN_STOPLOSS_RANGE_PIPS = 4  # Minimum range in pips from open price to stop loss
    magic = 777
    st_buffer = 1  # Stop loss buffer in pips

    # Ensure the symbol is available in Market Watch
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        logging.error(f"{symbol} not found, cannot proceed")
        mt5.shutdown()
        return
    if not symbol_info.visible:
        if not mt5.symbol_select(symbol, True):
            logging.error(f"Failed to select {symbol}, exit")
            mt5.shutdown()
            return
    logging.info(f"Symbol {symbol} is available and selected.")

    # Load models
    try:
        uppotential_model, downpotential_model = load_models(UP_MODEL_PATH, DOWN_MODEL_PATH)
        logging.info("Successfully loaded XGBoost models.")
    except Exception as e:
        logging.error(f"Failed to load models: {e}", exc_info=True)
        mt5.shutdown()
        return

    # Set the feature order as used during training
    feature_order = [
        'Open', 'High', 'Low', 'Close', 'DAY', 'TIME', 'VOLUME', 'BODY', 'UPWIG', 'LOWWIG',
        'UPPOTENCIAL', 'DOWNPOTENCIAL', 'CURRENT', 'VOLUME_ROLLING_MEAN',
        'VOLUME_ROLLING_SUM', 'VOLUME_ROLLING_STD', 'PROFIT-POTENCIAL', 'LOSS-POTENCIAL', 'RISK-REWARD'
    ]

    # Initialize last_bar_time to None
    last_bar_time = None

    try:
        while True:
            # Check for pending orders
            pending_order = load_pending_order()
            if pending_order:
                logging.info("Found pending order from previous run. Attempting to send...")
                if not is_market_open(symbol):
                    logging.warning("Market is closed. Will retry later.")
                else:
                    result = mt5.order_send(pending_order)
                    if result.retcode == mt5.TRADE_RETCODE_DONE:
                        logging.info(f"Pending order sent successfully, order ID: {result.order}")
                        remove_pending_order()
                    elif result.retcode == mt5.TRADE_RETCODE_MARKET_CLOSED:
                        logging.warning("Market is closed. Will retry later.")
                    else:
                        logging.error(f"Failed to send pending order, retcode={result.retcode}")
                        remove_pending_order()

            # Get the latest closed bar (index 1)
            rates = mt5.copy_rates_from_pos(symbol, timeframe, 1, 1)
            #logging.info(f"rates: {rates}")
            if rates is None or len(rates) == 0:
                logging.warning("Failed to retrieve bar data")
                time.sleep(1)
                continue

            current_bar_time = rates[0]['time']

            if last_bar_time is None or current_bar_time > last_bar_time:
                # A new bar has closed
                new_bar_datetime = datetime.utcfromtimestamp(current_bar_time)
                logging.info(f"New bar detected at {new_bar_datetime}")
                last_bar_time = current_bar_time

                # Close any existing positions on the symbol at the close of the bar
                positions = mt5.positions_get(symbol=symbol)
                if positions:
                    logging.info("Closing existing positions at bar close...")
                    for position in positions:
                        position_id = position.ticket
                        volume = position.volume
                        if position.type == mt5.ORDER_TYPE_BUY:
                            close_order_type = mt5.ORDER_TYPE_SELL
                            price = mt5.symbol_info_tick(symbol).bid
                        else:
                            close_order_type = mt5.ORDER_TYPE_BUY
                            price = mt5.symbol_info_tick(symbol).ask

                        close_request = {
                            "action": mt5.TRADE_ACTION_DEAL,
                            "symbol": symbol,
                            "volume": volume,
                            "type": close_order_type,
                            "position": position_id,
                            "price": price,
                            "deviation": 10,
                            "magic": magic,
                            "comment": "Close position at bar close",
                            "type_time": mt5.ORDER_TIME_GTC,
                            "type_filling": mt5.ORDER_FILLING_IOC,
                        }

                        # Send the close position request
                        result = mt5.order_send(close_request)
                        if result.retcode != mt5.TRADE_RETCODE_DONE:
                            logging.error(f"Failed to close position #{position_id}, retcode={result.retcode}")
                        else:
                            logging.info(f"Position #{position_id} closed successfully")
                else:
                    logging.info("No positions to close at bar close")

                # Retrieve OHLCV data needed for calculations
                rates = mt5.copy_rates_from_pos(symbol, timeframe, 1, bars_needed)
                if rates is None or len(rates) < bars_needed:
                    logging.warning("Failed to retrieve enough bars for calculations")
                    time.sleep(1)
                    continue

                # Convert to DataFrame
                df = pd.DataFrame(rates)
                df['datetime'] = pd.to_datetime(df['time'], unit='s')

                # Rename columns to match feature calculation functions
                df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'tick_volume': 'VOLUME'}, inplace=True)

                # Calculate features
                df = calculate_body_wigs(df)
                df = calculate_day_time(df)
                df = add_rolling_volume_features(df, volume_window=volume_window)
                df = calculate_profit_loss_potential(df)
                df = calculate_risk_reward(df)

                # Ensure that all required features are present
                missing_features = set(feature_order) - set(df.columns)
                if missing_features:
                    logging.warning(f"Missing features: {missing_features}")
                    time.sleep(1)
                    continue

                # Select the last row for prediction
                input_data = df.iloc[-1:][feature_order]

                # Convert 'DAY' and 'TIME' to appropriate types if necessary
                input_data['DAY'] = input_data['DAY'].astype(int)
                input_data['TIME'] = input_data['TIME'].astype(int)

                # Prepare data for prediction
                X = input_data.values
                feature_names = input_data.columns.tolist()

                # Create DMatrix
                dmatrix = xgb.DMatrix(X, feature_names=feature_names)

                # Make predictions
                up_prediction = uppotential_model.predict(dmatrix)[0]
                down_prediction = downpotential_model.predict(dmatrix)[0]

                # Log predictions
                logging.info(f"Up Potential Prediction (pips): {up_prediction}")
                logging.info(f"Down Potential Prediction (pips): {down_prediction}")

                # Retrieve the Open price of the current bar (index 0)
                current_rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 1)
                if current_rates is None or len(current_rates) == 0:
                    logging.warning("Failed to retrieve current bar data")
                    time.sleep(1)
                    continue
                open_price = current_rates[0]['open']
                logging.info(f"Current bar Open price: {open_price}")

                # Calculate predicted High and Low prices
                predicted_high = open_price + (up_prediction / 10000)
                predicted_low = open_price - (down_prediction / 10000)
                logging.info(f"Predicted High price: {predicted_high}")
                logging.info(f"Predicted Low price: {predicted_low}")

                # Calculate potential profit and loss for LONG trade
                potential_profit_long = predicted_high - open_price
                potential_loss_long = open_price - (predicted_low - (st_buffer / 10000))

                # Calculate potential profit and loss for SHORT trade
                potential_profit_short = open_price - predicted_low
                potential_loss_short = (predicted_high + (st_buffer / 10000)) - open_price

                # Ensure potential losses are positive and non-zero
                if potential_loss_long > 0:
                    risk_reward_long = potential_profit_long / potential_loss_long
                else:
                    risk_reward_long = 0
                    logging.warning("Potential loss for LONG is zero or negative, setting risk-reward to 0")

                if potential_loss_short > 0:
                    risk_reward_short = potential_profit_short / potential_loss_short
                else:
                    risk_reward_short = 0
                    logging.warning("Potential loss for SHORT is zero or negative, setting risk-reward to 0")

                logging.info(f"Risk-Reward Ratio LONG: {risk_reward_long}")
                logging.info(f"Risk-Reward Ratio SHORT: {risk_reward_short}")

                # Decide whether to trade
                trade_direction = None
                take_profit = None
                stop_loss = None

                if up_prediction > down_prediction and risk_reward_long >= RISK_REWARD_RATIO:
                    # Check minimum stop loss range
                    stop_loss_pips = (open_price - (predicted_low - (st_buffer / 10000))) * 10000
                    if stop_loss_pips >= MIN_STOPLOSS_RANGE_PIPS:
                        trade_direction = 'buy'
                        take_profit = predicted_high
                        stop_loss = predicted_low - (st_buffer / 10000)
                        logging.info("Decision: Enter LONG trade")
                    else:
                        logging.info(f"Long trade rejected due to stop loss range ({stop_loss_pips} pips) less than minimum ({MIN_STOPLOSS_RANGE_PIPS} pips)")
                elif down_prediction > up_prediction and risk_reward_short >= RISK_REWARD_RATIO:
                    # Check minimum stop loss range
                    stop_loss_pips = ((predicted_high + (st_buffer / 10000)) - open_price) * 10000
                    if stop_loss_pips >= MIN_STOPLOSS_RANGE_PIPS:
                        trade_direction = 'sell'
                        take_profit = predicted_low
                        stop_loss = predicted_high + (st_buffer / 10000)
                        logging.info("Decision: Enter SHORT trade")
                    else:
                        logging.info(f"Short trade rejected due to stop loss range ({stop_loss_pips} pips) less than minimum ({MIN_STOPLOSS_RANGE_PIPS} pips)")
                else:
                    logging.info("Decision: No trade (conditions not met)")

                # Calculate lot size based on risk per trade
                if trade_direction in ["buy", "sell"]:
                    # Get account information
                    account_info = mt5.account_info()
                    if account_info is None:
                        logging.error("Failed to get account information")
                        continue
                    balance = account_info.balance

                    # Calculate risk amount in account currency
                    risk_amount = balance * (RISK_PER_TRADE_PERCENTAGE / 100)

                    # Calculate stop loss distance in points
                    if trade_direction == 'buy':
                        sl_distance = open_price - stop_loss
                    else:
                        sl_distance = stop_loss - open_price

                    # Ensure sl_distance is positive
                    sl_distance = abs(sl_distance)

                    # Calculate lot size
                    if sl_distance == 0:
                        logging.error("Stop loss distance is zero, cannot calculate lot size")
                        continue

                    # Calculate lot size using the symbol's contract size and tick value
                    tick_value = symbol_info.trade_tick_value
                    tick_size = symbol_info.trade_tick_size

                    # Handle possible zero division error
                    if tick_size == 0:
                        logging.error("Tick size is zero, cannot calculate lot size")
                        continue

                    # Calculate the value per point
                    value_per_point = tick_value / tick_size

                    # Calculate the volume (lot size)
                    volume = risk_amount / (sl_distance * value_per_point)

                    # Ensure volume is within allowed limits and conforms to volume_step
                    volume_min = symbol_info.volume_min
                    volume_max = symbol_info.volume_max
                    volume_step = symbol_info.volume_step

                    # Adjust volume to allowed range
                    volume = max(volume_min, min(volume_max, volume))

                    # Adjust volume to conform to volume_step
                    volume_steps = round(volume / volume_step)
                    volume = volume_steps * volume_step

                    # Round volume to the allowed number of decimal places
                    decimals = int(-math.log10(volume_step)) if volume_step < 1 else 0
                    volume = round(volume, decimals)

                    logging.info(f"Calculated volume: {volume}")

                    # Prepare the order request with TP and SL
                    request = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": symbol,
                        "volume": volume,
                        "type": mt5.ORDER_TYPE_BUY if trade_direction == 'buy' else mt5.ORDER_TYPE_SELL,
                        "price": mt5.symbol_info_tick(symbol).ask if trade_direction == 'buy' else mt5.symbol_info_tick(symbol).bid,
                        "sl": stop_loss,
                        "tp": take_profit,
                        "deviation": 10,
                        "magic": magic,
                        "comment": "Python script open",
                        "type_time": mt5.ORDER_TIME_GTC,
                        "type_filling": mt5.ORDER_FILLING_IOC,
                    }

                    # Attempt to send the order
                    if not is_market_open(symbol):
                        logging.warning("Market is closed. Saving order for later execution.")
                        save_pending_order(request)
                    else:
                        result = mt5.order_send(request)
                        if result.retcode == mt5.TRADE_RETCODE_DONE:
                            logging.info(f"Order sent successfully, order ID: {result.order}")
                        elif result.retcode == mt5.TRADE_RETCODE_MARKET_CLOSED:
                            logging.warning("Market is closed. Saving order for later execution.")
                            save_pending_order(request)
                        else:
                            logging.error(f"Failed to send order, retcode={result.retcode}")
                            # Handle other errors as appropriate
                else:
                    logging.info("No trade executed")

            else:
                # No new bar yet
                time.sleep(1)  # Wait for 1 second before checking again

    except KeyboardInterrupt:
        logging.info("Script interrupted by user")

    except Exception as e:
        logging.error("An unexpected error occurred:", exc_info=True)

    finally:
        # Shutdown connection to MetaTrader 5
        mt5.shutdown()
        logging.info("Connection to MetaTrader 5 closed")

if __name__ == "__main__":
    main()
