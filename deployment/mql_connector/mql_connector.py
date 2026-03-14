# mql_connector.py

import sqlite3
import datetime
import time
import logging
import settings
from data_formatter import main as data_formatter_main

# Configuration settings
ENVIRONMENT = settings.ENVIRONMENT  # Set 'testing' or 'production'
SERVER_TIME_OFFSET = settings.SERVER_TIME_OFFSET  # e.g., UTC-3
CLOSE_TIMES = settings.CLOSE_TIMES
BUFFER_SECONDS = settings.BUFFER_SECONDS

def get_next_candle_close_time(current_time, close_times):
    # Extract the current hour, minute, and second from the adjusted current time
    current_hour = current_time.hour
    current_minute = current_time.minute
    current_second = current_time.second
    current_microsecond = current_time.microsecond

    if ENVIRONMENT == 'testing':
        for close_minute in close_times:
            if current_minute < close_minute or (current_minute == close_minute and current_second == 0 and current_microsecond == 0):
                next_close = current_time.replace(minute=close_minute, second=0, microsecond=0)
                if next_close > current_time:
                    return next_close + datetime.timedelta(seconds=BUFFER_SECONDS)
        next_close = current_time.replace(minute=close_times[0], second=0, microsecond=0) + datetime.timedelta(hours=1)
    else:
        for close_hour in close_times:
            if current_hour < close_hour or (current_hour == close_hour and current_minute == 0 and current_second == 0 and current_microsecond == 0):
                next_close = current_time.replace(hour=close_hour, minute=0, second=0, microsecond=0)
                if next_close > current_time:
                    return next_close + datetime.timedelta(seconds=BUFFER_SECONDS)
        next_close = current_time.replace(hour=close_times[0], minute=0, second=0, microsecond=0) + datetime.timedelta(days=1)

    return next_close

def round_time_to_minute(dt):
    return dt.replace(second=0, microsecond=0)

def check_and_add_processed_column(conn):
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(ResponseData);")
    columns = [column[1] for column in cursor.fetchall()]
    
    if 'processed' not in columns:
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
                logging.info("New data found, processing...")
                data_formatter_main()  # Use the data formatter for processing
                mark_data_as_processed(conn, data[0])
                logging.info(f"Processed data for candle close at: {next_candle_close}")
                return  # Exit the loop and move to the next candle close time
            elif current_data_time > next_candle_close_rounded:
                logging.info("Moving to next candle close time.")
                return  # Exit the loop and move to the next candle close time

        time.sleep(0.001)  # Poll every millisecond if data isn't ready

def mark_data_as_processed(conn, datetime_str):
    cursor = conn.cursor()
    cursor.execute("UPDATE CandleData SET processed = 1 WHERE DateTime = ?", (datetime_str,))
    conn.commit()
    logging.info(f"Marked data as processed for DateTime: {datetime_str}")

def main():
    # Initialize logging
    logging.basicConfig(level=getattr(logging, settings.LOGGING_LEVEL),
                        format='%(asctime)s - %(levelname)s - %(message)s')

    conn = sqlite3.connect(settings.DATABASE_PATH_INFERENCE)
    check_and_add_processed_column(conn)  # Ensure 'processed' column exists
    
    while True:
        current_utc_time = datetime.datetime.utcnow()
        adjusted_current_time = current_utc_time + datetime.timedelta(hours=SERVER_TIME_OFFSET)
        
        next_candle_close = get_next_candle_close_time(adjusted_current_time, CLOSE_TIMES)
        logging.info(f"Next candle close time: {next_candle_close}")
        logging.info(f"Adjusted time: {adjusted_current_time}")

        time_to_start_polling = (next_candle_close - datetime.timedelta(seconds=10) - adjusted_current_time).total_seconds()
        if time_to_start_polling > 0:
            logging.info(f"Waiting {time_to_start_polling} seconds to start polling for the next candle.")
            time.sleep(time_to_start_polling)

        poll_database(conn, next_candle_close)

if __name__ == "__main__":
    main()
