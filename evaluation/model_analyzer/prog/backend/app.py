import os
import glob
import pickle
import time
import shutil
import xgboost as xgb
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import optuna
from sqlalchemy.exc import IntegrityError
from optuna.storages import RDBStorage
from sqlalchemy import create_engine, inspect, MetaData, Table, Column, Integer, String, text
import logging
import matplotlib.pyplot as plt
from config import DATA_FILE_PATH, MODEL_DIR_PATH, DATABASE_URL, STUDY_DATABASE_PATH
from models import Performance, Plot, Threshold
from database import get_session, create_tables, engine
from utils import (
    get_model_info, read_model_params, save_plot, remove_readonly,
    get_binary_pred, calculate_metrics, generate_plot_data,
    column_exists, calculate_correlation
)
plt.set_loglevel('info')
logging.basicConfig(level=logging.disable)
logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

class XGBoostModelAnalyzer:
    def __init__(self, data_file_path, model_dir_path, study_database_path, num_threads=None):
        self.data_file_path = data_file_path
        self.model_dir_path = model_dir_path
        self.study_database_path = study_database_path
        self.df = self.load_data()
        self.num_threads = num_threads or multiprocessing.cpu_count()
        self.study_name = self.extract_study_name()
        create_tables()
    '''    
    def load_data(self):
        df = pd.read_csv(self.data_file_path)
        int_cols = []
        float_cols = []
        other_cols = []

        for col in df.columns:
            # Check if the column contains only integers
            if df[col].dtype in ['int64', 'int32']:
                int_cols.append(col)
            # Check if the column contains floats
            elif df[col].dtype in ['float64', 'float32']:
                # Check if all non-null values are actually integers
                if df[col].dropna().apply(lambda x: x.is_integer()).all():
                    int_cols.append(col)
                else:
                    float_cols.append(col)
            else:
                other_cols.append(col)

        # Assign types
        df[int_cols] = df[int_cols].astype(int)
        df[float_cols] = df[float_cols].astype(float)
        df = df.drop(columns=other_cols)
        columns_to_drop = ["Seasonal_Trend", "Seasonal_Seasonal", "Seasonal_Residual", "SMA_5", "SMA_10", "SMA_20", "SMA_50", "EMA_5", "EMA_10", "EMA_20", "EMA_50", "BULL_COUNT_5", "BULL_COUNT_10", "BULL_COUNT_20", "BULL_COUNT_50", "TREND_STRENGTH_5", "TREND_STRENGTH_10", "TREND_STRENGTH_20", "TREND_STRENGTH_50", "BULL_COUNT_ROC_5", "BULL_COUNT_ROC_10", "BULL_COUNT_ROC_20", "BULL_COUNT_ROC_50", "ATR_5", "ATR_PCT_5", "ATR_UPPER_5", "ATR_LOWER_5", "ATR_10", "ATR_PCT_10", "ATR_UPPER_10", "ATR_LOWER_10", "ATR_20", "ATR_PCT_20", "ATR_UPPER_20", "ATR_LOWER_20", "ATR_50", "ATR_PCT_50", "ATR_UPPER_50", "ATR_LOWER_50", "UP_POTENTIAL_MA_5", "DOWN_POTENTIAL_MA_5", "POTENTIAL_RATIO_5", "TOTAL_POTENTIAL_MA_5", "UP_POTENTIAL_MA_10", "DOWN_POTENTIAL_MA_10", "POTENTIAL_RATIO_10", "TOTAL_POTENTIAL_MA_10", "UP_POTENTIAL_MA_20", "DOWN_POTENTIAL_MA_20", "POTENTIAL_RATIO_20", "TOTAL_POTENTIAL_MA_20", "UP_POTENTIAL_MA_50", "DOWN_POTENTIAL_MA_50", "POTENTIAL_RATIO_50", "TOTAL_POTENTIAL_MA_50", "BULL_UPPOTENTIAL", "BULL_DOWNPOTENTIAL", "RANGE_TO_VOLUME_RATIO", "RANGE_DEVIATION", "VOLUME_ABOVE_1000", "RANGE_AT_VOLUME_ABOVE_1000", "VOLUME_ABOVE_5000", "RANGE_AT_VOLUME_ABOVE_5000", "VOLUME_ABOVE_10000", "RANGE_AT_VOLUME_ABOVE_10000", "RANGE_VOLATILITY", "VOLUME_WEIGHTED_RANGE_VOLATILITY"]
        df = df.drop(columns=columns_to_drop)
        return df
    
        '''
    def load_data(self):
        df = pd.read_csv(self.data_file_path)  
        float_cols = ['VOLUME_ROLLING_MEAN', 'VOLUME_ROLLING_STD','RISK-REWARD']
        int_cols = ['DAY', 'TIME','VOLUME', 'CURRENT', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL','PROFIT-POTENCIAL','LOSS-POTENCIAL','VOLUME_ROLLING_SUM', 'CURRENT_LAG_1', 'CURRENT_LAG_2', 'CURRENT_LAG_3']
        df[float_cols] = df[float_cols].astype(float)
        df[int_cols] = df[int_cols].astype(int)

        columns_to_drop = ['Open', 'High', 'Low', 'Close','date','time','usd_interest_rates', 'usd_interest_rates_changed', 'gbp_interest_rates_changed', 'usd_cpi', 'usd_cpi_changed', 'usd_unemplo', 'usd_unemplo_changed', 'gbp_interest_rates']
        df = df.drop(columns=columns_to_drop)
       
        return df
        
    def extract_study_name(self):
        db_path = os.path.join(self.study_database_path, 'optuna.db')
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"Optuna database not found at {db_path}")

        storage = RDBStorage(url=f'sqlite:///{db_path}')
        study_summaries = optuna.study.get_all_study_summaries(storage)

        if len(study_summaries) == 0:
            raise ValueError("No studies found in the database")
        elif len(study_summaries) > 1:
            raise ValueError("Multiple studies found in the database. Expected only one.")

        return study_summaries[0].study_name

    def process_models(self):
        model_files = glob.glob(os.path.join(self.model_dir_path, '*.model'))
        
        print(f"Processing {len(model_files)} models using {self.num_threads} threads")
        
        with ProcessPoolExecutor(max_workers=self.num_threads) as executor:
            futures = [executor.submit(self.process_single_model, model_file_path) 
                       for model_file_path in model_files]
            
            for future in futures:
                future.result()

    def process_single_model(self, model_file_path):
        try:
            #logger.info(f"Starting to process model: {model_file_path}")
            file_name, file_dir, param_file_path, output_dir_path = get_model_info(model_file_path)
           # logger.info(f"Model info: file_name={file_name}, file_dir={file_dir}, param_file_path={param_file_path}, output_dir_path={output_dir_path}")
            
            model_dir = os.path.join(file_dir, file_name)
            os.makedirs(model_dir, exist_ok=True)
            shutil.copy2(model_file_path, os.path.join(model_dir, file_name + '.model'))
            shutil.copy2(param_file_path, os.path.join(model_dir, file_name + '.txt'))

            model_file_path = os.path.join(model_dir, os.path.basename(model_dir) + '.model')
            param_file_path = os.path.join(model_dir, os.path.basename(model_dir) + '.txt')
           # model_params = read_model_params(param_file_path)

            model_name_without_extension = os.path.splitext(file_name)[0]
            unique_identifier = f"{self.study_name}_{model_name_without_extension}"

            #with open(model_file_path, 'rb') as f:
             #   model = pickle.load(f)
          
            # Initialize a Booster object
            model = xgb.Booster()
            # Load the model
            model.load_model(model_file_path)
          

            # Perform prediction
            dTest = xgb.DMatrix(self.df)
            predictions = model.predict(dTest)   
            df_out = pd.DataFrame()
            df_out['TARGET'] = self.df['CURRENT'].shift(-1)
            df_out['TARGET'] = df_out['TARGET'].fillna(0)
            df_out['TARGET'] = df_out['TARGET'].astype(int)
            targetcol = df_out['TARGET']
            predictDf = pd.DataFrame({'prediction': predictions, 'CURRENT': targetcol})

           # logger.info(f"Analyzing bullish for model: {unique_identifier}")
            plots_generated = self.analyze_bullish(model, predictDf, model_dir, model_file_path, param_file_path, unique_identifier)

            if not plots_generated:
            #    logger.warning(f"Model {file_name} did not produce any plots. Deleting directory and skipping database commit.")
                shutil.rmtree(model_dir, onerror=remove_readonly)
                return

            #logger.info(f"Successfully processed model: {unique_identifier}")

        except Exception as e:
            print(f"Error processing model {model_file_path}: {e}")

    def analyze_bullish(self, model, predictDf, output_dir, model_file_path, param_file_path, unique_identifier):
        file_name, file_dir, _, _ = get_model_info(model_file_path)
        plots_generated = self.analyze_direction(model, predictDf, Path(output_dir), param_file_path, unique_identifier)
        return plots_generated

    def analyze_direction(self, model, predictDf, output_dir, param_file_path, unique_identifier):
        df = predictDf.copy()

        accuracy_list = [0.55, 0.56, 0.57, 0.58, 0.59, 0.6, 0.61, 0.62]
        start = 0.5
        end = 1.0
        step = 0.01
        epsilon = 1e-10
        potential_thresholds = np.arange(start, end, step)
        any_plots_generated = False
        db_operations = []

        accuracy_to_min_recall = {
           0.55:0.5,0.56:0.5, 0.57: 0.5, 0.58: 0.5, 0.59: 0.3, 0.6: 0.1
        }

        for acc in accuracy_list:
            acc_dict = {}
            min_recall = accuracy_to_min_recall.get(acc, 0)                            
            for threshold in potential_thresholds:
                df['binary_pred'] = get_binary_pred(df, threshold)
                correct_predictions, incorrect_predictions, num_trades, accuracy, recall = calculate_metrics(df, epsilon)
                if accuracy >= acc and accuracy < (acc + 0.01) and recall > min_recall:
                    any_plots_generated = True
                    df['cum_performance'] = (df['correct_performance'] + df['incorrect_performance']).cumsum()
                    df.to_csv(os.path.join(output_dir, f'{threshold}_.csv'))

                    file_name, file_dir, _, _ = get_model_info(param_file_path)
                    '''
                    try:
                        self.commit_model_to_database(
                            unique_identifier,
                            str(output_dir),
                            param_file_path,
                            param_file_path,
                            df['prediction'],
                            df['CURRENT'],
                            threshold
                        )
                    except Exception as e:
                        logger.error(f"Error committing model to database: {e}")
                        # Continue execution even if database commit fails
                    '''
                    if accuracy not in acc_dict:
                        acc_dict[accuracy] = []

                    acc_dict[accuracy].append({
                        'threshold': threshold,
                        'num_trades': num_trades,
                        'recall': recall
                    })

            if any_plots_generated:
                for accuracy, threshold_data in acc_dict.items():
                    plot_data = generate_plot_data(df, accuracy, threshold_data)
                    fig_path = self.save_plot(plot_data, accuracy, output_dir, param_file_path)
                    file_name, file_dir, _, _ = get_model_info(param_file_path)
                    db_operations.append({
                        'operation': 'add_plot',
                        'data': {
                            'file_name': file_name,
                            'file_path': file_dir,
                            'param_file_path': param_file_path,
                            'plot_file_path': str(fig_path),
                            'threshold': accuracy,
                        }
                    })

        try:
            #self.perform_db_operations(db_operations)
            pass
        except Exception as e:
            pass
            #logger.error(f"Error performing database operations: {e}")
            # Continue execution even if database operations fail

        return any_plots_generated

    def save_plot(self, plot_data, threshold, output_dir, param_file_path):
        fig_name = f'Bullish_{threshold}.png'
        fig_path = os.path.join(output_dir, fig_name)
        try:
            save_plot(plot_data, fig_path)
            #logger.info(f"Plot saved successfully: {fig_path}")
        except Exception as e:
            print(f"Error saving plot: {e}")
        return fig_path
"""
    def perform_db_operations(self, operations):
        session = get_session()
        try:
            for op in operations:
                if op['operation'] == 'add_performance':
                    performance = Performance(
                        file_name=op['data']['file_name'],
                        file_path=op['data']['file_path'],
                        param_file_path=op['data']['param_file_path'],
                        study_name=op['data']['study_name'],
                        trial_number=op['data']['trial_number'],
                        unique_identifier=op['data']['unique_identifier']
                    )
                    session.add(performance)
                    session.flush()  # To get the ID of the newly added performance

                    threshold = Threshold(
                        performance_id=performance.id,
                        num_trades=op['data']['num_trades'],
                        threshold_value=op['data']['threshold_value'],
                        accuracy=op['data']['accuracy'],
                        recall=op['data']['recall']
                    )
                    session.add(threshold)
                    
                elif op['operation'] == 'add_plot':
                    plot = Plot(
                        file_name=op['data']['file_name'],
                        file_path=op['data']['file_path'],
                        param_file_path=op['data']['param_file_path'],
                        plot_file_path=op['data']['plot_file_path'],
                        threshold=op['data']['threshold'],
                    )
                    session.add(plot)
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Error in database operations: {e}")
        finally:
            session.close()

    def create_model_performances_table(self):
        if not inspect(engine).has_table("ModelPerformances"):
            metadata = MetaData()
            ModelPerformances = Table('ModelPerformances', metadata,
                Column('row_id', Integer, primary_key=True),
                Column('actual_value', Integer)
            )
            metadata.create_all(engine)

    def update_model_performances(self, performance_id, threshold, predictions, actual_values):
        column_name = f"model_{performance_id}_t{threshold:.2f}".replace('.', '_')
        
        session = get_session()
        try:
            if not column_exists(session, 'ModelPerformances', column_name):
                session.execute(text(f"ALTER TABLE ModelPerformances ADD COLUMN {column_name} TEXT"))
            
            for row_id, (pred, actual) in enumerate(zip(predictions, actual_values), start=1):
                value = '0' if pred < threshold else ('2' if pred == actual else '1')
                # YOU MIGHT NEED TO PUT ONE MORE DOUBLE COUTES HERE THAT I HAD TO REMOVE AFTER UNCOMMENTING THIS PART OF THE CODE (session.execute(text(f 3 DOUBLE QUOTES)
                session.execute(text(f""
                    INSERT INTO ModelPerformances (row_id, actual_value, {column_name})
                    VALUES (:row_id, :actual, :value)
                    ON CONFLICT(row_id) DO UPDATE SET
                    actual_value = :actual, {column_name} = :value
                ""), {"row_id": row_id, "actual": actual, "value": value})
            
            session.commit()
        finally:
            session.close()

    def commit_model_to_database(self, unique_identifier, model_dir, model_file_path, param_file_path, predictions, actual_values, threshold):
        model_info = get_model_info(model_file_path)
        file_name, file_dir = model_info[0], model_info[1]
        
        df = pd.DataFrame({'prediction': predictions, 'CURRENT': actual_values})
        
        df['binary_pred'] = get_binary_pred(df, threshold)
        correct_predictions, incorrect_predictions, num_trades, accuracy, recall = calculate_metrics(df, 1e-10)
        
        session = get_session()
        try:
            existing_performance = session.query(Performance).filter_by(unique_identifier=unique_identifier).first()
            
            if existing_performance:
                logger.info(f"Updating existing performance record for {unique_identifier}")
                existing_performance.file_name = file_name
                existing_performance.file_path = file_dir
                existing_performance.param_file_path = param_file_path
                existing_performance.study_name = self.study_name
                existing_performance.trial_number = file_name
                
                existing_threshold = session.query(Threshold).filter_by(
                    performance_id=existing_performance.id,
                    threshold_value=threshold
                ).first()
                
                if existing_threshold:
                    existing_threshold.num_trades = num_trades
                    existing_threshold.accuracy = accuracy
                    existing_threshold.recall = recall
                else:
                    new_threshold = Threshold(
                        performance_id=existing_performance.id,
                        num_trades=num_trades,
                        threshold_value=threshold,
                        accuracy=accuracy,
                        recall=recall
                    )
                    session.add(new_threshold)
            else:
                logger.info(f"Creating new performance record for {unique_identifier}")
                new_performance = Performance(
                    file_name=file_name,
                    file_path=file_dir,
                    param_file_path=param_file_path,study_name=self.study_name,
                    trial_number=file_name,
                    unique_identifier=unique_identifier
                )
                session.add(new_performance)
                session.flush()  # This will populate the id of new_performance
                
                new_threshold = Threshold(
                    performance_id=new_performance.id,
                    num_trades=num_trades,
                    threshold_value=threshold,
                    accuracy=accuracy,
                    recall=recall
                )
                session.add(new_threshold)
            
            session.commit()
            logger.info(f"Successfully committed performance and threshold records for {unique_identifier} with threshold {threshold}")
            
            # Update ModelPerformances table
            performance = session.query(Performance).filter_by(unique_identifier=unique_identifier).first()
            if performance:
                self.update_model_performances(performance.id, threshold, predictions, actual_values)
        
        except IntegrityError as e:
            session.rollback()
            logger.error(f"IntegrityError for {unique_identifier} with threshold {threshold}: {str(e)}")
            # Here you might want to implement a retry mechanism or additional error handling
        except Exception as e:
            session.rollback()
            logger.error(f"Error committing performance record for {unique_identifier} with threshold {threshold}: {str(e)}")
            raise
        finally:
            session.close()
"""
if __name__ == "__main__":
    data_file_path = DATA_FILE_PATH
    model_dir_path = MODEL_DIR_PATH
    study_database_path = STUDY_DATABASE_PATH
    
    num_threads = 6  # or any other number you prefer
    
    create_tables()
    analyzer = XGBoostModelAnalyzer(data_file_path, model_dir_path, study_database_path, num_threads)
   # analyzer.create_model_performances_table()  # Create ModelPerformances table
    analyzer.process_models()