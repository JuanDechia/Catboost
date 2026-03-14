
import xgboost as xgb
import json
from pathlib import Path
import pickle
import pandas as pd

df = pd.read_csv('C:/Users/angel/CondaProjects/drive/XgBoost/Data/TestOnly_5000.csv')
df['usd_interest_rates'] = df['usd_interest_rates'].astype(float)
df['usd_interest_rates_changed'] = df['usd_interest_rates_changed'].astype(float)
df['gbp_interest_rates'] = df['gbp_interest_rates'].astype(float)
df['gbp_interest_rates_changed'] = df['gbp_interest_rates_changed'].astype(float)
df['usd_cpi'] = df['usd_cpi'].astype(float)
df['usd_cpi_changed'] = df['usd_cpi_changed'].astype(float)
df['usd_unemplo'] = df['usd_unemplo'].astype(float)
df['usd_unemplo_changed'] = df['usd_unemplo_changed'].astype(float)
#df['OPEN'] = df['OPEN'].astype(float)
#df['HIGH'] = df['HIGH'].astype(float)
#df['LOW'] = df['LOW'].astype(float)
#df['CLOSE'] = df['CLOSE'].astype(float)

########################## INT ##############################################
df['DAY'] = df['DAY'].astype(int)
df['TIME'] = df['TIME'].astype(int)
df['VOLUME'] = df['VOLUME'].astype(int)
df['CURRENT'] = df['CURRENT'].astype(int)
df['BODY'] = df['BODY'].astype(int)
df['UPWIG'] = df['UPWIG'].astype(int)
df['LOWWIG'] = df['LOWWIG'].astype(int)
df['UPPOTENCIAL'] = df['UPPOTENCIAL'].astype(int)
df['DOWNPOTENCIAL'] = df['DOWNPOTENCIAL'].astype(int)
######################### PREDICTIONS #####################################​

columns_to_drop = ['OPEN', 'HIGH','LOW','CLOSE']
df = df.drop(columns = columns_to_drop)
# Model directory
directory = Path('C:/Users/angel/CondaProjects/drive/XgBoost/Experiment1479/experiment1479_124/trial_n_1560/')
# Model name
file = 'trial_n_1560'
file_path = directory.joinpath(f'{file}.pkl')
# Load the pickled model
with open(file_path, 'rb') as f:
    model = pickle.load(f)
# Use the loaded model for predictions or other operations
dTest = xgb.DMatrix(df)    
predictions = model.predict(dTest)
df['TARGET'] = df['CURRENT'].shift(-1)
df['TARGET'] = df['TARGET'].fillna(0)
df['TARGET'] = df['TARGET'].astype(int)
targetcol = df['TARGET']
#df.drop(df.tail(3).index, inplace=True)
predicDf = pd.DataFrame({'prediction':predictions, 'CURRENT': targetcol})
predicDf.index.name ='Time'
predicDf.to_csv(f'{directory}/{file}_test-5000_letsGooo.csv')