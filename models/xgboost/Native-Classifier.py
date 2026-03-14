import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import train_test_split
import pickle
from pathlib import Path
from math import ceil
import os
import shutil

# Use Path for all path operations
script_path = Path(__file__).resolve()
script_name = script_path.name
script_dir = script_path.parent

# Define input and output paths
input_file = Path('C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/datasets_from_builder/full_training_dataset_02.csv')
path_main = Path('C:/Users/angel/CondaProjects/drive/XgBoost/Native-Scripts/Native-Classifier-Script/')


# Read only needed columns with specified dtypes

df = pd.read_csv(input_file, delimiter=',')
# Define column types

float_cols = ['Open', 'High', 'Low', 'Close','usd_interest_rates', 'usd_interest_rates_changed', 'usd_cpi', 'usd_cpi_changed', 'usd_unemployment_rate', 'usd_unemployment_rate_changed', 'jpy_interest_rates', 'jpy_interest_rates_changed', 'jpy_cpi', 'jpy_cpi_changed', 'jpy_unemployment_rate', 'jpy_unemployment_rate_changed']
int_cols = ['DAY', 'TIME', 'VOLUME', 'CURRENT', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL']
df[float_cols] = df[float_cols].astype(float)
df[int_cols] = df[int_cols].astype(int)

# Define columns to drop

columns_to_drop = [ 'date','time' ]
df.drop(columns=columns_to_drop, inplace=True)

# Version control
with open(path_main / 'version.txt', 'r') as f:
    version = int(f.read())

output_path = path_main / str(version)
output_path.mkdir(exist_ok=True)

# Target preparation
target = "CURRENT"
df["TARGET"] = df[target].shift(-1).fillna(0).astype(int)
X = df.drop(columns='TARGET')
y = df['TARGET']

# Database setup
db_name = output_path / 'DataBase_01.db'
url = f"sqlite:///{db_name}"
storage_m = optuna.storages.RDBStorage(
    url,
    engine_kwargs={"pool_size": 100000000, "connect_args": {"timeout": 200}},
)
test_size = 0.4
lenth_df = len(df.index)
num_rows_intest = test_size * lenth_df
# Train-test split
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=test_size, random_state=126)
dtrain = xgb.DMatrix(X_train, label=y_train)
dvalid = xgb.DMatrix(X_valid, label=y_valid)

########### TARGET #############
target = "CURRENT"

df["TARGET"] = df[target].shift(-1)
df.fillna({'TARGET':0},inplace=True)
df['TARGET'] = df['TARGET'].astype(int)
X = df.drop(columns= 'TARGET')
y = df['TARGET']

############ PARAMETERS ###################

# Tree-related parameters
max_depth_upper = 20
max_depth_lower = 1

# Learning rate
learning_rate_upper = 0.03
learning_rate_lower = 0.001

# Sampling parameters
subsample_upper = 1.0
subsample_lower = 0.5
colsample_bytree_upper = 1.0
colsample_bytree_lower = 0.5
colsample_bylevel_upper = 1.0
colsample_bylevel_lower = 0.5
colsample_bynode_upper = 1.0
colsample_bynode_lower = 0.5

# Regularization parameters
min_child_weight_upper = 10
min_child_weight_lower = 0
reg_alpha_upper = 10.0
reg_alpha_lower = 0.0
reg_lambda_upper = 10.0
reg_lambda_lower = 0.0
gamma_upper = 5.0
gamma_lower = 0.0
#########################

n_iterc = 200
num_rounds = 2000

##########################
n_paralled_trees = 1
state_random = 562
##########################
pool_size_db = 100000000
tieme_out_db = 200
##########################

my_study_name = (f'custom_accuracy_{version}')

db_name = f'{output_path}/DataBase_01.db'
url="sqlite:///" + db_name
storage_m = optuna.storages.RDBStorage(
    url,
    engine_kwargs={"pool_size": pool_size_db, "connect_args": {"timeout": tieme_out_db}},
)

def custom_bull_scoring_function(y_true, y_pred):
    start = 0.5 # starts at 0.5 means that the potencial threshold is not going to include bearish search
    end = 1.0
    step = 0.01  # Reduced the step size for faster computation
    epsilon = 1e-10
    
    accuracy_list = np.arange(start, end, step) #changed this line in version 4 to try and make it standard
    potential_thresholds = np.arange(start, end, step)
    best_accuracy = 0.0
    min_recall = 0.5 # Minimum number of trades required
  
    for acc in accuracy_list:
        for threshold in potential_thresholds:
            y_binary_pred = (y_pred > threshold).astype(int)
            correct_predictions = np.sum(((y_binary_pred == 1) & (y_true == 1)))
            incorrect_predictions = np.sum(((y_binary_pred == 1) & (y_true == 0)))
           

            num_trades = correct_predictions + incorrect_predictions
            recall = (num_trades / num_rows_intest) * 100
            
            if recall >= min_recall:
                accuracy = correct_predictions / (correct_predictions + incorrect_predictions + epsilon)
                if acc - 0.01 <= accuracy < acc + 0.01 and accuracy > best_accuracy:
                    best_accuracy = accuracy
                 
    return best_accuracy
'''

def custom_bull_scoring_function(y_true, y_pred):
    accuracy_list = np.array([0.66, 0.67, 0.68, 0.69, 0.7, 0.71, 0.72, 0.73, 0.74 , 0.75])
    start = 0
    end = 1.0
    step = 0.001
    epsilon = 1e-10
    potential_thresholds = np.arange(start, end, step)
    min_trades = 120

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    best_accuracy = 0.0
    for acc in accuracy_list:
        y_binary_pred = (y_pred > potential_thresholds[:, None]).astype(int)
        correct_predictions = np.sum((y_binary_pred == 1) & (y_true == 1), axis=1)
        incorrect_predictions = np.sum((y_binary_pred == 1) & (y_true == 0), axis=1)

        num_trades = correct_predictions + incorrect_predictions
        accuracy = correct_predictions / (correct_predictions + incorrect_predictions + epsilon)
        accuracy_mask = (acc - 0.01 <= accuracy) & (accuracy < acc + 0.01) & (num_trades >= min_trades)
        if np.any(accuracy_mask):
            best_accuracy = np.max(accuracy[accuracy_mask])

    return best_accuracy

'''
def objective(trial):
    best_accuracy = 0.0
    param = {
        
        "objective": "binary:logistic",
        "verbosity": 0,
        "eval_metric": "auc",
        "max_bin": 512,
        "tree_method": "hist",
        "device": "cuda",
        "n_gpus" : -1,
        "sampling_method": "gradient_based",
        "predictior": "gpu_predictor",
        "max_depth" : trial.suggest_int("max_depth",max_depth_lower,max_depth_upper),
        "learning_rate": trial.suggest_float("learning_rate",learning_rate_lower,learning_rate_upper,  log=True),
        "lambda": trial.suggest_float("lambda", reg_lambda_lower, reg_lambda_upper),
        "alpha": trial.suggest_float("alpha", reg_alpha_lower, reg_alpha_upper),
        "subsample": trial.suggest_float("subsample", subsample_lower, subsample_upper),
        "colsample_bytree": trial.suggest_float("colsample_bytree",  colsample_bytree_lower, colsample_bytree_upper),
        "colsample_bynode": trial.suggest_float("colsample_bynode",  colsample_bynode_lower, colsample_bynode_upper),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel",colsample_bylevel_lower, colsample_bylevel_upper ),
        "gamma": trial.suggest_float("gamma", gamma_lower, gamma_upper),
       #"min_child_weight": trial.suggest_int("min_child_weight",min_child_weight_lower, min_child_weight_upper)
    }
    
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dvalid = xgb.DMatrix(X_valid, label=y_valid)

    watchlist = [(dtrain, 'train'), (dvalid, 'valid')]
    model = xgb.train(param, dtrain, num_rounds, evals=watchlist, verbose_eval=False)
    pred = model.predict(dvalid)
    # Use the custom scoring function instead of rounding
    custom_accuracy = custom_bull_scoring_function(y_valid, pred)
    # check trials
       
    return custom_accuracy 

study = optuna.create_study(storage=storage_m,study_name=my_study_name,direction='maximize',load_if_exists=True)
study.optimize(objective,n_trials=n_iterc,n_jobs=1 )

############ Version Control ###################

with open(f'{path_main}/version.txt','r') as f:
    version = int(f.read())

version += 1

with open(f'{path_main}/version.txt','w') as f:
    f.write(str(version))

shutil.copy2(script_path, output_path)

