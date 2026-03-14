import MetaTrader5 as mt5
from datetime import datetime, timedelta
import pandas as pd
import time
import pytz

# Initialize the connection to MetaTrader 5
if not mt5.initialize():
    print("initialize() failed, error code =", mt5.last_error())
    quit()

# Set up the trading parameters
symbol = "BTCUSD"                    # Symbol to trade
timeframe = mt5.TIMEFRAME_M5         # Timeframe for the bars (1-minute)
lot = 0.1                            # Lot size for orders

# Ensure the symbol is available in Market Watch
symbol_info = mt5.symbol_info(symbol)
if symbol_info is None:
    print(f"{symbol} not found, cannot proceed")
    mt5.shutdown()
    quit()
if not symbol_info.visible:
    print(f"{symbol} is not visible, trying to add it")
    if not mt5.symbol_select(symbol, True):
        print(f"Failed to select {symbol}")
        mt5.shutdown()
        quit()

# Retrieve the last closed bar's OHLCV data
rates = mt5.copy_rates_from_pos(symbol, timeframe, 1, 1)
if rates is None or len(rates) == 0:
    print("Failed to get rates")
    mt5.shutdown()
    quit()

last_bar = rates[0]
open_price = last_bar['open']
close_price = last_bar['close']

# Determine the direction based on the last bar
if close_price > open_price:
    direction = "buy"
elif close_price < open_price:
    direction = "sell"
else:
    direction = "neutral"  # Do nothing if the bar is a doji

print(f"Last bar close at {close_price}, open at {open_price}, direction: {direction}")

# Close any existing positions on the symbol
positions = mt5.positions_get(symbol=symbol)
if positions:
    print("Closing existing positions...")
    for position in positions:
        position_id = position.ticket
        volume = position.volume
        if position.type == mt5.ORDER_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price = mt5.symbol_info_tick(symbol).bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = mt5.symbol_info_tick(symbol).ask

        close_request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "position": position_id,
            "price": price,
            "deviation": 10,
            "magic": 123456,
            "comment": "Close position",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        # Send the close position request
        result = mt5.order_send(close_request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Failed to close position #{position_id}, retcode={result.retcode}")
        else:
            print(f"Position #{position_id} closed successfully")
else:
    print("No positions to close")

# Place a new order based on the last bar's direction
if direction == "buy":
    order_type = mt5.ORDER_TYPE_BUY
    price = mt5.symbol_info_tick(symbol).ask
elif direction == "sell":
    order_type = mt5.ORDER_TYPE_SELL
    price = mt5.symbol_info_tick(symbol).bid
else:
    print("Doji bar, no action taken")
    mt5.shutdown()
    quit()

# Prepare the order request
request = {
    "action": mt5.TRADE_ACTION_DEAL,
    "symbol": symbol,
    "volume": lot,
    "type": order_type,
    "price": price,
    "deviation": 10,
    "magic": 123456,
    "comment": "Python script open",
    "type_time": mt5.ORDER_TIME_GTC,
    "type_filling": mt5.ORDER_FILLING_IOC,
}

# Send the trading request
result = mt5.order_send(request)
if result.retcode != mt5.TRADE_RETCODE_DONE:
    print(f"Failed to send order, retcode={result.retcode}")
else:
    print(f"Order sent successfully, order ID: {result.order}")

# Shut down the connection to MetaTrader 5
mt5.shutdown()
