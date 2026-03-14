import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta, time as dt_time
import pytz
import pickle
import time
import os
from dotenv import load_dotenv
import math
import logging
import threading
import xgboost as xgb
from decimal import Decimal, ROUND_HALF_UP
import glob

# Logging configuration
logger = logging.getLogger()
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
ch.setFormatter(formatter)
logger.addHandler(ch)

def heartbeat(interval=300):
    while True:
        logger.info("Heartbeat: Running...")
        time.sleep(interval)

def get_server_time(symbol, server_timezone):
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return None
    server_time = datetime.utcfromtimestamp(tick.time).replace(tzinfo=pytz.utc).astimezone(server_timezone)
    return server_time

def is_market_open(symbol, server_timezone, trade_on_weekends=False):
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        logger.error(f"Symbol info for {symbol} not found.")
        return False
    if not symbol_info.visible or symbol_info.trade_mode != mt5.SYMBOL_TRADE_MODE_FULL:
        logger.info(f"Symbol {symbol} is not tradable.")
        return False

    if trade_on_weekends:
        # Skip weekend checks
        return True

    now_server_time = get_server_time(symbol, server_timezone)
    if now_server_time is None:
        logger.error("Failed to get server time.")
        return False
    current_weekday = now_server_time.weekday()  # Monday=0, Sunday=6
    current_time = now_server_time.time()

    # Trading schedule
    if current_weekday <= 3:  # Monday-Thursday
        trading_start = dt_time(0, 1)
        trading_end = dt_time(23, 59)
    elif current_weekday == 4:  # Friday
        trading_start = dt_time(0, 1)
        trading_end = dt_time(23, 57)
    else:
        logger.info("Market is closed (Weekend).")
        return False
    return trading_start <= current_time <= trading_end

def is_friday_closing_time(symbol, server_timezone, offset_minutes=15):
    now_server_time = get_server_time(symbol, server_timezone)
    if now_server_time is None:
        return False
    current_weekday = now_server_time.weekday()
    current_time = now_server_time.time()
    if current_weekday == 4:  # Friday
        market_close_time = dt_time(23, 57)
        market_close_datetime = now_server_time.replace(hour=market_close_time.hour, minute=market_close_time.minute, second=0, microsecond=0)
        closing_start_datetime = market_close_datetime - timedelta(minutes=offset_minutes)
        return closing_start_datetime.time() <= current_time <= market_close_time
    return False

def calculate_body_wigs(df):
    df['CURRENT'] = (df['Close'] > df['Open']).astype(int)
    df['BODY'] = df.apply(lambda row: int(Decimal((row['Close'] - row['Open']) * 10000 if row['CURRENT'] == 1 else (row['Open'] - row['Close']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    df['UPWIG'] = df.apply(lambda row: int(Decimal((row['High'] - (row['Close'] if row['CURRENT'] == 1 else row['Open'])) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    df['LOWWIG'] = df.apply(lambda row: int(Decimal(((row['Close'] if row['CURRENT'] == 0 else row['Open']) - row['Low']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    df['UPPOTENCIAL'] = df.apply(lambda row: int(Decimal((row['High'] - row['Open']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    df['DOWNPOTENCIAL'] = df.apply(lambda row: int(Decimal((row['Open'] - row['Low']) * 10000).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), axis=1)
    return df

def add_rolling_volume_features(df, volume_window):
    df['VOLUME_ROLLING_MEAN'] = df['VOLUME'].rolling(window=volume_window).mean()
    df['VOLUME_ROLLING_SUM'] = df['VOLUME'].rolling(window=volume_window).sum()
    df['VOLUME_ROLLING_STD'] = df['VOLUME'].rolling(window=volume_window).std()
    return df

def calculate_day_time(df):
    df['DAY'] = df['datetime'].dt.weekday + 1
    df['TIME'] = df['datetime'].dt.hour
    return df

def calculate_risk_reward(row):
    if row['LOSS-POTENCIAL'] == 0:
        return row['PROFIT-POTENCIAL']
    elif row['PROFIT-POTENCIAL'] == 0:
        return 0
    else:
        return row['PROFIT-POTENCIAL'] / row['LOSS-POTENCIAL']

def get_ensemble_decision(models_info, dmatrix, ensemble_method):
    signals = []
    for (model, threshold) in models_info:
        pred_prob = model.predict(dmatrix)[0]
        print(pred_prob)
        signals.append(pred_prob > threshold)
    if ensemble_method == 'majority':
        required = len(models_info)//2 + 1
        return sum(signals) >= required
    else: # default to 'any'
        return any(signals)

def parse_threshold_from_filename(filename):
    # Expected format: "NN_...?.pkl" or "NN.pkl" 
    # Where NN is an integer representing threshold*100
    # e.g., "54_modelA.pkl" -> split by '_', first part = "54" -> threshold = 0.54
    # e.g., "50.pkl" -> no underscore, just "50" -> threshold = 0.50

    base = os.path.basename(filename)
    if not base.endswith(".pkl"):
        logger.error(f"File {base} does not end with .pkl, skipping.")
        return None

    name_no_ext = base.replace(".pkl", "")
    parts = name_no_ext.split("_")
    threshold_part = parts[0]  # the first part before underscore

    try:
        threshold_int = int(threshold_part)
    except ValueError:
        logger.error(f"Could not parse threshold from {base}, expected an integer at start of filename.")
        return None

    threshold = threshold_int / 100.0
    return threshold

def load_models_from_folder(models_folder):
    model_files = glob.glob(os.path.join(models_folder, "*.pkl"))
    if len(model_files) == 0:
        logger.error("No model files found in the models folder.")
        return []

    models_info = []
    for mfile in model_files:
        threshold = parse_threshold_from_filename(mfile)
        if threshold is None:
            # Invalid file format, skip
            continue
        # Load model
        try:
            with open(mfile, 'rb') as f:
                model = pickle.load(f)
            models_info.append((model, threshold))
            logger.info(f"Loaded model {os.path.basename(mfile)} with threshold {threshold}")
        except Exception as e:
            logger.error(f"Failed to load model {mfile}: {e}")

    return models_info

def main():
    # Start a heartbeat thread
    hb_thread = threading.Thread(target=heartbeat, args=(300,), daemon=True)
    hb_thread.start()

    # Load environment variables
    load_dotenv()

    try:
        LOGIN = int(os.getenv("MT5_LOGIN", ""))
        PASSWORD = os.getenv("MT5_PASSWORD", "")
        SERVER = os.getenv("MT5_SERVER", "")
        MODELS_FOLDER = os.getenv("MODELS_FOLDER", "./models")
        ENSEMBLE_METHOD = os.getenv("ENSEMBLE_METHOD", "any").lower()
        TRADE_ON_WEEKENDS = os.getenv("TRADE_ON_WEEKENDS", "False").lower() == "true"
        CLASSIFIER_THRESHOLD = 0.5 # Not needed now, since threshold comes from filenames, keep a default if needed
        FIXED_LOT = float(os.getenv("FIXED_LOT", "0.1"))
    except ValueError as e:
        logger.error(f"Error loading environment variables: {e}")
        return

    # Broker server timezone
    server_timezone = pytz.timezone('Europe/Athens')

    # Initialize MT5
    if not mt5.initialize(login=LOGIN, password=PASSWORD, server=SERVER):
        logger.error(f"initialize() failed, error code = {mt5.last_error()}")
        return
    logger.info("Connected to MetaTrader 5")

    symbol = "BTCUSD"
    timeframe = mt5.TIMEFRAME_M5
    bars_needed = 10
    volume_window = 5
    MAX_BAR_AGE_SECONDS = 30
    magic = 111

    # Load models from folder
    models_info = load_models_from_folder(MODELS_FOLDER)
    if len(models_info) == 0:
        logger.error("No valid models loaded. Exiting.")
        mt5.shutdown()
        return

    # Ensure symbol visibility
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        logger.error(f"{symbol} not found")
        mt5.shutdown()
        return
    if not symbol_info.visible:
        if not mt5.symbol_select(symbol, True):
            logger.error(f"Failed to select {symbol}")
            mt5.shutdown()
            return

    logger.info("Symbol is ready")

    last_bar_time = None

    try:
        while True:
            if is_friday_closing_time(symbol, server_timezone, offset_minutes=15):
                logger.info("Friday closing time detected. Closing all open positions.")
                positions = mt5.positions_get()
                if positions:
                    for position in positions:
                        symbol_pos = position.symbol
                        volume = position.volume
                        position_ticket = position.ticket
                        # close buy by selling
                        price = mt5.symbol_info_tick(symbol_pos).bid
                        close_request = {
                            "action": mt5.TRADE_ACTION_DEAL,
                            "symbol": symbol_pos,
                            "volume": volume,
                            "type": mt5.ORDER_TYPE_SELL,
                            "position": position_ticket,
                            "price": price,
                            "deviation": 20,
                            "magic": magic,
                            "comment": "Closing before weekend",
                            "type_time": mt5.ORDER_TIME_GTC,
                            "type_filling": mt5.ORDER_FILLING_RETURN,
                        }
                        result = mt5.order_send(close_request)
                        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
                            logger.error(f"Failed to close position #{position_ticket} on {symbol_pos}")
                        else:
                            logger.info(f"Position #{position_ticket} on {symbol_pos} closed successfully.")

                time.sleep(60)
                continue

            # Check if market is open (or if we trade on weekends)
            if not is_market_open(symbol, server_timezone, trade_on_weekends=TRADE_ON_WEEKENDS):
                time.sleep(60)
                continue

            # Get latest closed bar (index 1)
            rates = mt5.copy_rates_from_pos(symbol, timeframe, 1, 1)
            if rates is None or len(rates) == 0:
                logger.warning("Failed to retrieve bar data")
                time.sleep(1)
                continue

            current_bar_time = rates[0]['time']
            if last_bar_time is None or current_bar_time > last_bar_time:
                # New bar detected
                new_bar_datetime = datetime.utcfromtimestamp(current_bar_time).replace(tzinfo=pytz.utc).astimezone(server_timezone)
                logger.info(f"New bar detected at {new_bar_datetime}")

                new_bar_open_time = new_bar_datetime + timedelta(seconds=5*60) # since timeframe=5m
                current_server_time = get_server_time(symbol, server_timezone)
                if current_server_time is None:
                    logger.error("Failed to get server time.")
                    time.sleep(60)
                    continue

                bar_age = (current_server_time - new_bar_open_time).total_seconds()
                logger.info(f"Bar age: {bar_age} seconds")

                if bar_age > MAX_BAR_AGE_SECONDS:
                    logger.warning(f"Bar too old ({bar_age} s), skipping trade execution")
                    last_bar_time = current_bar_time
                    continue

                # Close any open positions from previous bar
                positions = mt5.positions_get(symbol=symbol)
                if positions:
                    for position in positions:
                        position_id = position.ticket
                        vol = position.volume
                        # close buy by selling
                        price = mt5.symbol_info_tick(symbol).bid
                        close_request = {
                            "action": mt5.TRADE_ACTION_DEAL,
                            "symbol": symbol,
                            "volume": vol,
                            "type": mt5.ORDER_TYPE_SELL,
                            "position": position_id,
                            "price": price,
                            "deviation": 10,
                            "magic": magic,
                            "comment": "Close at bar close",
                            "type_time": mt5.ORDER_TIME_GTC,
                            "type_filling": mt5.ORDER_FILLING_IOC,
                        }
                        result = mt5.order_send(close_request)
                        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
                            logger.error(f"Failed to close position #{position_id}")
                        else:
                            logger.info(f"Position #{position_id} closed successfully")

                # Retrieve data for features
                rates_data = mt5.copy_rates_from_pos(symbol, timeframe, 1, bars_needed)
                if rates_data is None or len(rates_data) < bars_needed:
                    logger.warning("Not enough bars for feature calculation")
                    last_bar_time = current_bar_time
                    time.sleep(1)
                    continue

                df = pd.DataFrame(rates_data)
                df['datetime'] = pd.to_datetime(df['time'], unit='s', utc=True).dt.tz_convert(server_timezone)
                df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'tick_volume': 'VOLUME'}, inplace=True)

                # Calculate features
                df = calculate_body_wigs(df)
                df = calculate_day_time(df)
                df['VOLUME'] = df['VOLUME'].apply(lambda x: int(Decimal(x).quantize(Decimal('1'), rounding=ROUND_HALF_UP)))
                df = add_rolling_volume_features(df, volume_window=volume_window)

                df['PROFIT-POTENCIAL'] = df.apply(lambda row: row['UPPOTENCIAL'] if row['CURRENT'] == 1 else row['DOWNPOTENCIAL'], axis=1)
                df['LOSS-POTENCIAL'] = df.apply(lambda row: row['DOWNPOTENCIAL'] if row['CURRENT'] == 1 else row['UPPOTENCIAL'], axis=1)
                df['RISK-REWARD'] = df.apply(calculate_risk_reward, axis=1)

                df['CURRENT_LAG_1'] = df['CURRENT'].shift(1)
                df['CURRENT_LAG_2'] = df['CURRENT'].shift(2)
                df['CURRENT_LAG_3'] = df['CURRENT'].shift(3)

                # The model expects specific features. The user previously gave a list of features.
                # We'll assume we have them all here. If needed, reorder or ensure no missing features.
                # Just ensure no missing required features.

                # Prepare the single row for prediction
                # The exact feature order should match the trained model.
                # Since all models share the same features, we can rely on the same order used in training.

                # Example feature order (adjust if needed):
                feature_order = ['DAY', 'TIME', 'VOLUME', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL', 
                                 'CURRENT', 'VOLUME_ROLLING_MEAN', 'VOLUME_ROLLING_SUM', 'VOLUME_ROLLING_STD', 'CURRENT_LAG_1', 
                                 'CURRENT_LAG_2', 'CURRENT_LAG_3', 'PROFIT-POTENCIAL', 'LOSS-POTENCIAL', 'RISK-REWARD'
                                ]

                missing_features = set(feature_order) - set(df.columns)
                if missing_features:
                    logger.warning(f"Missing features: {missing_features}")
                    last_bar_time = current_bar_time
                    time.sleep(1)
                    continue

                input_data = df.iloc[-1:][feature_order].copy()

                # Ensure int columns are actually int
                # Based on user requirements, these should already be int by construction.
                # Just a safeguard:
                int_cols = ['DAY', 'TIME','VOLUME', 'CURRENT', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL',
                            'DOWNPOTENCIAL','PROFIT-POTENCIAL','LOSS-POTENCIAL','VOLUME_ROLLING_SUM',
                            'CURRENT_LAG_1','CURRENT_LAG_2','CURRENT_LAG_3']
                for col in int_cols:
                    input_data[col] = input_data[col].fillna(0).astype(int)

                X = input_data.values
                dmatrix = xgb.DMatrix(X, feature_names=feature_order)

                # Get ensemble decision
                trade_decision = get_ensemble_decision(models_info, dmatrix, ENSEMBLE_METHOD)
                if trade_decision:
                    price = mt5.symbol_info_tick(symbol).ask
                    request = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": symbol,
                        "volume": FIXED_LOT,
                        "type": mt5.ORDER_TYPE_BUY,
                        "price": price,
                        "deviation": 10,
                        "magic": magic,
                        "comment": "Open long",
                        "type_time": mt5.ORDER_TIME_GTC,
                        "type_filling": mt5.ORDER_FILLING_IOC,
                    }
                    result = mt5.order_send(request)
                    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
                        logger.error("Failed to open buy order")
                    else:
                        logger.info(f"Buy order opened, order id: {result.order}")
                else:
                    logger.info("No trade signal for this bar")

                last_bar_time = current_bar_time
            else:
                # No new bar yet
                time.sleep(1)

    except KeyboardInterrupt:
        logger.info("Script interrupted by user")

    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)

    finally:
        mt5.shutdown()
        logger.info("Disconnected from MetaTrader 5")

if __name__ == "__main__":
    main()
