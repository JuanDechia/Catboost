import xgboost as xgb
import pickle
import pandas as pd
from pathlib import Path

# Function to load the model and perform inference
def predict_signal(df):
    # Ensure the DataFrame columns are of the correct type
    df['usd_interest_rates'] = df['usd_interest_rates'].astype(float)
    df['usd_interest_rates_changed'] = df['usd_interest_rates_changed'].astype(float)
    df['gbp_interest_rates'] = df['gbp_interest_rates'].astype(float)
    df['gbp_interest_rates_changed'] = df['gbp_interest_rates_changed'].astype(float)
    df['usd_cpi'] = df['usd_cpi'].astype(float)
    df['usd_cpi_changed'] = df['usd_cpi_changed'].astype(float)
    df['usd_unemplo'] = df['usd_unemplo'].astype(float)
    df['usd_unemplo_changed'] = df['usd_unemplo_changed'].astype(float)

    df['DAY'] = df['DAY'].astype(int)
    df['TIME'] = df['TIME'].astype(int)
    df['VOLUME'] = df['VOLUME'].astype(int)
    df['CURRENT'] = df['CURRENT'].astype(int)
    df['BODY'] = df['BODY'].astype(int)
    df['UPWIG'] = df['UPWIG'].astype(int)
    df['LOWWIG'] = df['LOWWIG'].astype(int)
    df['UPPOTENCIAL'] = df['UPPOTENCIAL'].astype(int)
    df['DOWNPOTENCIAL'] = df['DOWNPOTENCIAL'].astype(int)

    columns_to_drop = ['OPEN', 'HIGH', 'LOW', 'CLOSE']
    df = df.drop(columns=columns_to_drop)

    # Model directory and file name
    directory = Path('C:/Users/angel/CondaProjects/drive/XgBoost/Experiment1479/experiment1479_124/trial_n_1560/')
    file = 'trial_n_1560'
    file_path = directory.joinpath(f'{file}.pkl')

    # Load the pickled model
    with open(file_path, 'rb') as f:
        model = pickle.load(f)

    # Perform prediction
    dTest = xgb.DMatrix(df)
    predictions = model.predict(dTest)

    # Determine signal and confidence
    confidence = predictions[0]
    signal = 'buy' if confidence > 0.5 else 'sell'

    return signal, confidence
