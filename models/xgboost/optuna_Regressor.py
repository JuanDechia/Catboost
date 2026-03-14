import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score , mean_squared_error, make_scorer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import QuantileTransformer
import sklearn
from xgboost import  XGBRegressor,DMatrix
import xgboost as xgb
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.model_selection import KFold
import pandas as pd

input_file = 'pipe/GBPUSD_H4_32000.csv'


df = pd.read_csv(input_file, delimiter=',')
df = df.iloc[14400:]     


############################# FLOAT ##########################################
df['usd_interest_rates'] = df['usd_interest_rates'].astype(float)
df['usd_interest_rates_changed'] = df['usd_interest_rates_changed'].astype(float)
df['gbp_interest_rates'] = df['gbp_interest_rates'].astype(float)
df['gbp_interest_rates_changed'] = df['gbp_interest_rates_changed'].astype(float)
df['usd_cpi'] = df['usd_cpi'].astype(float)
df['usd_cpi_changed'] = df['usd_cpi_changed'].astype(float)
df['usd_unemplo'] = df['usd_unemplo'].astype(float)
df['usd_unemplo_changed'] = df['usd_unemplo_changed'].astype(float)
df['OPEN'] = df['OPEN'].astype(float)
df['HIGH'] = df['HIGH'].astype(float)
df['LOW'] = df['LOW'].astype(float)
df['CLOSE'] = df['CLOSE'].astype(float)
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
######################### PREDICTIONS #####################################

#df['VolumePreds'] = df['VolumePreds'].astype(int)
#df['VolumePreds'].fillna(0, inplace=True)
#df['UPWPREDS'] = df['UPWPREDS'].astype(int)
#df['LOWWPREDS'] = df['LOWWPREDS'].astype(int)
#df['UPPOTPREDS'] = df['UPPOTPREDS'].astype(int)
#df['DOWNPOTPREDS'] = df['DOWNPOTPREDS'].astype(int) 
#df['HIGHPREDS'] = df['HIGHPREDS'].astype(float)
#df['LOWPREDS'] = df['LOWPREDS'].astype(float)

# Replace missing values with a default value (e.g., 0)
target = "VOLUME"
df[target].fillna(0, inplace=True)
df["TARGET"] = df[target].shift(-1)
# Replace missing values with a default value (e.g., 0)
df['TARGET'].fillna(0, inplace=True)
df['TARGET'] = df['TARGET'].astype(int)

max_depth_upper = 9
max_depth_lower = 6
learning_rate_upper = 0.1
learning_rate_lower = 0.001
learning_step = 0.01
subsample_upper = 0.9
subsample_lower = 0.5
colsample_bytree_upper = 0.8
colsample_bytree_lower =  0.6
colsample_bylevel_upper = 1.0
colsample_bylevel_lower = 0.2
colsample_bynode_upper = 1.0
colsample_bynode_lower = 0.2
reg_alpha_upper = 0.6
reg_alpha_lower = 0.2
reg_lambda_upper = 6
reg_lambda_lower = 0.2
gamma_upper = 6
gamma_lower = 0.2
step_rate = 0.1
#########################
#c_v = 3
n_iterc = 100
estimators = 1000
n_paralled_trees = 1
early_stopping = 100
state_random = 127
#############################
pool_size_db = 100000000
tieme_out_db = 200

db_name = "DataBases/optuna_DataBase_01.db"
storage_m = optuna.storages.RDBStorage(
    url="sqlite:///" + db_name,
    engine_kwargs={"pool_size": pool_size_db, "connect_args": {"timeout": tieme_out_db}},
)


state_random = 42  
X = df.drop(columns="TARGET")
y = df["TARGET"]


with open('model_number.txt','r') as f:
    roudN = int(f.read())

    name = (f'study_{roudN}')
   
    my_study_name = name    
        


def objective(trial):
    

   
    param = {
        
        "objective": "reg:squarederror",
        "verbosity": 0,
        "eval_metric": "rmse",
        "max_bin": 1024,
        "tree_method": "hist",
        "device": "cuda",
        "sampling_method": "gradient_based", 
        # depth
        "max_depth" : trial.suggest_int("max_depth",max_depth_lower,max_depth_upper),
        # learning rate
        "learning_rate": trial.suggest_float("learning_rate",learning_rate_lower,learning_rate_upper,  log=True),
        # L2 regularization weight.
        "lambda": trial.suggest_float("lambda", reg_lambda_lower, reg_lambda_upper, log=True),
        # L1 regularization weight.
        "alpha": trial.suggest_float("alpha", reg_alpha_lower, reg_alpha_upper, log=True),
        # sampling ratio for training data.
        "subsample": trial.suggest_float("subsample", subsample_lower, subsample_upper),
       # "num_rounds": trial.suggest_categorical("num_rounds", [1000, 2000, 4000]),
        # sampling according to each tree.
        "colsample_bytree": trial.suggest_float("colsample_bytree",  0.6, 0.8, step=0.005),
         # sampling 
        "colsample_bynode": trial.suggest_float("colsample_bynode",  0.8, 1.0, step=0.005),
         # sampling 
        "colsample_bylevel": trial.suggest_float("colsample_bylevel",0.1, 1.0 ,step=0.01),
         # gamma
        "gamma": trial.suggest_float("gamma", gamma_lower, gamma_upper)

    }
  
    X_train, X_valid , y_train, y_valid = train_test_split(X, y,test_size=0.2, random_state=state_random)
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dvalid = xgb.DMatrix(X_valid, label= y_valid)

    num_rounds = 1000
    watchlist = [(dtrain, 'train'), (dvalid, 'valid')]

    model = xgb.train(param, dtrain, num_rounds, evals=watchlist, 
                    early_stopping_rounds=100, verbose_eval=False)

    preds = model.predict(dvalid)
    pred_labels = np.rint(preds)

    rmse = mean_squared_error(y_valid, pred_labels,squared=False)

    return rmse


study = optuna.create_study(storage=storage_m,study_name=my_study_name,direction='minimize',load_if_exists=True)
study.optimize(objective,n_trials=n_iterc)



















