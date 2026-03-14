import sqlite3
import datetime
import time
import pandas as pd
from fundamentals.data_formatter import format_dataframe
from Native_pickle_loader import predict_signal

# Configuration for the candle period and close times
ENVIRONMENT = 'production'  # Change to 'production' for 4-hour candles

if ENVIRONMENT == 'testing':
    CANDLE_PERIOD = 1  # Use 1 for minute candles
    CLOSE_TIMES = list(range(60))  # Close times every minute
    print(f"close times: {CLOSE_TIMES}")
else:
    CANDLE_PERIOD = 240  # Use 240 for 4-hour candles
    CLOSE_TIMES = [0, 4, 8, 12, 16, 20]  # Fixed close times for 4-hour candles

SERVER_TIME_OFFSET = 3  # MetaTrader server time offset (e.g., UTC-3)
BUFFER_SECONDS = 0  # Buffer time to allow for database updates

def get_next_candle_close_time(current_time, close_times):
    # Extract the current hour, minute, and second from the adjusted current time
    current_hour = current_time.hour
    current_minute = current_time.minute
    current_second = current_time.second
    current_microsecond = current_time.microsecond

    print(f"Current time: {current_time}")
    
    if ENVIRONMENT == 'testing':
        for close_minute in close_times:
            if current_minute < close_minute or (current_minute == close_minute and current_second == 0 and current_microsecond == 0):
                next_close = current_time.replace(minute=close_minute, second=0, microsecond=0)
                if next_close > current_time:
                    print(f"Next candle close time (testing): {next_close}")
                    return next_close + datetime.timedelta(seconds=BUFFER_SECONDS)
        next_close = current_time.replace(minute=close_times[0], second=0, microsecond=0) + datetime.timedelta(hours=1)
        print(f"Next candle close time (testing wrap-around): {next_close}")
    else:
        for close_hour in close_times:
            if current_hour < close_hour or (current_hour == close_hour and current_minute == 0 and current_second == 0 and current_microsecond == 0):
                next_close = current_time.replace(hour=close_hour, minute=0, second=0, microsecond=0)
                if next_close > current_time:
                    print(f"Next candle close time (production): {next_close}")
                    return next_close + datetime.timedelta(seconds=BUFFER_SECONDS)
        next_close = current_time.replace(hour=close_times[0], minute=0, second=0, microsecond=0) + datetime.timedelta(days=1)
        print(f"Next candle close time (production wrap-around): {next_close}")

    return next_close

def round_time_to_minute(dt):
    return dt.replace(second=0, microsecond=0)

def check_and_add_processed_column(conn):
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(ResponseData);")
    columns = [column[1] for column in cursor.fetchall()]
    
    if 'processed' not in columns:
        print("Adding 'processed' column to ResponseData table.")
        cursor.execute("ALTER TABLE ResponseData ADD COLUMN processed INTEGER DEFAULT 0;")
        conn.commit()

def poll_database(conn, next_candle_close):
    cursor = conn.cursor()

    while True:
        cursor.execute("SELECT * FROM CandleData WHERE processed = 0 ORDER BY DateTime DESC LIMIT 1")
        data = cursor.fetchone()

        if data:
            current_data_time = datetime.datetime.strptime(data[0], '%Y.%m.%d %H:%M:%S')
            current_data_time = current_data_time.replace(tzinfo=None) + datetime.timedelta(hours=0)
            current_data_time = round_time_to_minute(current_data_time)
            next_candle_close_rounded = round_time_to_minute(next_candle_close)


            if current_data_time == next_candle_close_rounded:
                print("New data found, processing...")
                df = format_dataframe(conn)
                signal, confidence = predict_signal(df)
                write_response_to_db(conn, signal, confidence)
                mark_data_as_processed(conn, data[0])
                print(f"Processed data for candle close at: {next_candle_close}")
                return  # Exit the loop and move to the next candle close time
            elif current_data_time > next_candle_close_rounded:
                print("Moving to next candle close time.")
                return  # Exit the loop and move to the next candle close time

        time.sleep(0.001)  # Poll every millisecond if data isn't ready

def mark_data_as_processed(conn, datetime_str):
    cursor = conn.cursor()
    cursor.execute("UPDATE CandleData SET processed = 1 WHERE DateTime = ?", (datetime_str,))
    conn.commit()
    print(f"Marked data as processed for DateTime: {datetime_str}")

def write_response_to_db(conn, signal, confidence):
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS ResponseData (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            signal TEXT,
            confidence REAL,
            timestamp TEXT,
            processed INTEGER DEFAULT 0
        )
    ''')

    response_time = datetime.datetime.utcnow() + datetime.timedelta(hours=SERVER_TIME_OFFSET)
    response_time_str = response_time.strftime('%Y.%m.%d %H:%M')

    c.execute('INSERT INTO ResponseData (signal, confidence, timestamp, processed) VALUES (?, ?, ?, ?)',
              (signal, float(confidence), response_time_str, 0))
    conn.commit()

    print(f"Committed to database - Signal: {signal}, Confidence: {confidence}, Timestamp: {response_time_str}")

def main():
    conn = sqlite3.connect('C:/Users/angel/AppData/Roaming/MetaQuotes/Terminal/1640F6577B1C4EC659BF41EA9F6C38ED/MQL5/Files/MarketData.sqlite')
    
    check_and_add_processed_column(conn)  # Check and add the processed column if it doesn't exist
    
    while True:
        current_utc_time = datetime.datetime.utcnow()
        adjusted_current_time = current_utc_time + datetime.timedelta(hours=SERVER_TIME_OFFSET)
        
        next_candle_close = get_next_candle_close_time(adjusted_current_time, CLOSE_TIMES)
        print(f"Next candle close time in while: {next_candle_close}")
        print(f"Adjusted time : {adjusted_current_time}")

        time_to_start_polling = (next_candle_close - datetime.timedelta(seconds=10) - adjusted_current_time).total_seconds()
        if time_to_start_polling > 0:
            print(f"Waiting {time_to_start_polling} seconds to start polling for the next candle.")
            time.sleep(time_to_start_polling)

        poll_database(conn, next_candle_close)

if __name__ == "__main__":
    main()
