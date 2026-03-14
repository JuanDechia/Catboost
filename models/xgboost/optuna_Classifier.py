import pandas as pd
import numpy as np
import joblib
import os
import pickle
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
import xgboost as xgb
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
import time
import pandas as pd
input_file = 'Data/GBPUSD_H4_32000.csv'


df = pd.read_csv(input_file, delimiter=',')
current_filename = 'optuna_Classifier'    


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
target = "CURRENT"
df[target].fillna(0, inplace=True)
df["TARGET"] = df[target].shift(-1)
# Replace missing values with a default value (e.g., 0)
df['TARGET'].fillna(0, inplace=True)
df['TARGET'] = df['TARGET'].astype(int)

max_depth_upper = 10
max_depth_lower = 1
learning_rate_upper = 0.5
learning_rate_lower = 0.001
#learning_step = 0.001
subsample_upper = 1.0
subsample_lower = 0.005
colsample_bytree_upper = 1.0
colsample_bytree_lower =  0.005
colsample_bylevel_upper = 1.0
colsample_bylevel_lower = 0.005
colsample_bynode_upper = 1.0
colsample_bynode_lower = 0.005
reg_alpha_upper = 10
reg_alpha_lower = 0.005
reg_lambda_upper = 10
reg_lambda_lower = 0.05
gamma_upper = 10
gamma_lower = 0.05
#########################

n_iterc = 200
num_rounds = 2000
n_paralled_trees = 1
#early_stopping = 50
state_random = 126

#############################
pool_size_db = 100000000
tieme_out_db = 200

db_name = "DataBases/optuna_DataBase_01.db"
storage_m = optuna.storages.RDBStorage(
    url="sqlite:///" + db_name,
    engine_kwargs={"pool_size": pool_size_db, "connect_args": {"timeout": tieme_out_db}},
)

X = df.drop(columns="TARGET")
y = df["TARGET"]

X_train, X_valid , y_train, y_valid = train_test_split(X, y,test_size=0.2, random_state=state_random)

dtrain = xgb.DMatrix(X_train, label=y_train)
dvalid = xgb.DMatrix(X_valid, label= y_valid)
#Normalization
from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np

#################
roudN = 308
################
name = (f'tts_time-test_auc_{roudN}')

my_study_name = name    
        
def objective(trial):
    
    param = {
        
        "objective": "binary:logistic",
        "verbosity": 0,
        #"scale_pos_weight":ratio,
        "eval_metric": 'auc',
        "max_bin": 64,
      #  "tree_method": "hist",
       ## "updater": "grow_gpu_hist",
        #"predictor": "gpu_predictor",
        #"device": "cuda",
      #  "sampling_method": "gradient_based", 
       #"num_parallel_trees": "12",
        # depth
        "max_depth" : trial.suggest_int("max_depth",max_depth_lower,max_depth_upper),
        # learning rate
        "learning_rate": trial.suggest_float("learning_rate",learning_rate_lower,learning_rate_upper,  log=True),
        # L2 regularization weight.
        "lambda": trial.suggest_float("lambda", reg_lambda_lower, reg_lambda_upper),
        # L1 regularization weight.
        "alpha": trial.suggest_float("alpha", reg_alpha_lower, reg_alpha_upper ),
        # sampling ratio for training data.
        "subsample": trial.suggest_float("subsample", subsample_lower, subsample_upper),
        # sampling according to each tree.
        "colsample_bytree": trial.suggest_float("colsample_bytree",  colsample_bytree_lower, colsample_bytree_upper),
         # sampling 
        "colsample_bynode": trial.suggest_float("colsample_bynode",  colsample_bynode_lower, colsample_bynode_upper),
         # sampling 
        "colsample_bylevel": trial.suggest_float("colsample_bylevel",colsample_bylevel_lower, colsample_bylevel_upper ),
         # gamma
        "gamma": trial.suggest_float("gamma", gamma_lower, gamma_upper),
        "min_child_weight": trial.suggest_int("min_child_weight",max_depth_lower, max_depth_upper)
    }
  
    
    watchlist = [(dtrain, 'train'), (dvalid, 'valid')]

    model = xgb.train(param, dtrain, num_boost_round=num_rounds,  evals=watchlist, maximize=True, verbose_eval=False)

    preds = model.predict(dvalid)
    pred_labels = np.rint(preds)

    auc = roc_auc_score(y_valid, pred_labels)
    if trial.number > 100 and auc > trial.study.best_trial.value:
        with open(f'C:/Users/angel/CondaProjects/drive/XgBoost/PKL Files/trial_n_{trial.number}_{current_filename}_{roudN}.pkl', "wb") as f:
            pickle.dump(model, f)
    
    return auc

start_time = time.time()
study = optuna.create_study(storage=storage_m,study_name=my_study_name,direction='maximize',load_if_exists=True)
study.optimize(objective,n_trials=n_iterc)

end_time = time.time()
total_time = end_time - start_time
print(f'total time: {total_time}')
















