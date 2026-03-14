

import os
import xgboost as xgb
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.metrics import accuracy_score , mean_squared_error, make_scorer
#import shap
import pandas as pd
import optuna
import pickle
############################
study_number = 662
############################
num_rounds = 20000
early_stopping=100
  #COMMENT HERE 
db_name = "Kaggle_Results/models/experiment1479_94/gpu_binary_auc_wide_accuracy_220_DataBase_01.db"


url="sqlite:///" + db_name
pool_size_db = 1000000
tieme_out_db = 600
storage_m = optuna.storages.RDBStorage(
   url ,
    engine_kwargs={"pool_size": pool_size_db, "connect_args": {"timeout": tieme_out_db}},
)

study_loaded = optuna.load_study(study_name=f'cpu_binary_auc_sense_accuracy_94', storage=url)
best_trial_is = study_loaded.best_trial
print(best_trial_is)


trial_id = 845  # Example trial ID
trial = study_loaded.get_trials(states=[optuna.trial.TrialState.COMPLETE])[trial_id]
best_params = trial.params
#best_params = {
 #   'objective': 'binary:logistic', 
  #  'eval_metric': 'auc'
    
#}
print(best_params)

#COMMENT HERE
# Get the parameters of the best trial


 #best_trial.params





input_file = 'Data\GBPUSD_H4_32000.csv'

df = pd.read_csv(input_file, delimiter=',')

 


############################# FLOAT ##########################################

float_cols = ['usd_interest_rates', 'usd_interest_rates_changed', 'gbp_interest_rates', 'gbp_interest_rates_changed', 'usd_cpi', 'usd_cpi_changed', 'usd_unemplo', 'usd_unemplo_changed']
int_cols = ['DAY', 'TIME', 'VOLUME', 'CURRENT', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL']
df[float_cols] = df[float_cols].astype(float)
df[int_cols] = df[int_cols].astype(int)
columns_to_drop = [ 'Open', 'High','Low','Close', 'date', 'time']
df = df.drop(columns = columns_to_drop)
current = "CURRENT"
df[current].fillna(0, inplace=True)
df["TARGET"] = df[current].shift(-1)
# Replace missing values with a default value (e.g., 0)
df['TARGET'].fillna(0, inplace=True)
df['TARGET'] = df['TARGET'].astype(int)

X = df.drop(columns="TARGET")
y = df["TARGET"]

X_train, X_valid , y_train, y_valid = train_test_split(X, y,test_size=0.2, random_state=126)
dtrain = xgb.DMatrix(X_train, label=y_train)
dvalid = xgb.DMatrix(X_valid, label= y_valid)


watchlist = [(dtrain, 'train'), (dvalid, 'valid')]

final_model = xgb.train(best_params, dtrain, num_rounds, evals=watchlist,
             verbose_eval=True)
os.mkdir(f're-fit/models/model_{study_number}')
final_model.save_model(f're-fit/models/model_{study_number}/kaggle_maximize_exp_{study_number}.json')



