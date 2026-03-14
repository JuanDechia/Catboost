import sqlite3
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from config import DATABASE_URL
from prog.backend.models import Base, Performance, Threshold

def create_connection(db_file):
    try:
        engine = create_engine(db_file)
        Base.metadata.bind = engine
        DBSession = sessionmaker(bind=engine)
        return DBSession()
    except sqlite3.Error as e:
        print(e)
        return None

# Specify the path to your SQLite database file
database_file = DATABASE_URL
session = create_connection(database_file)

performances = session.query(Performance).all()

if not performances:
    print("No data found in the database.")
else:
    for performance in performances:
        for threshold in performance.thresholds:
            plot_path = threshold.plot.plot_file_path if threshold.plot else 'No plot available'
            print(f"File Name: {performance.file_name}, Threshold: {threshold.threshold_value}, Number of Trades: {threshold.num_trades}, Accuracy: {threshold.accuracy}, Recall: {threshold.recall}, Plot Path: {plot_path}")

        print("---")

session.close()
