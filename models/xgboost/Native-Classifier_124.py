import pandas as pd
import numpy as np
#import joblib
import os
import shutil
#import matplotlib.pyplot as pltmean_squere_error
from sklearn.metrics import mean_squared_error, log_loss, accuracy_score
import xgboost as xgb
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import train_test_split
import pandas as pd
import pickle

script_name = os.path.basename(__file__)
current_script_path = os.path.realpath(__file__)

input_file = 'Data/Raw Data/Dataset_builder/Datasets_from_builder/30000_Training_dataset_02.csv'
df = pd.read_csv(input_file, delimiter=',')
float_cols = ['usd_interest_rates', 'usd_interest_rates_changed', 'gbp_interest_rates_changed', 'usd_cpi', 'usd_cpi_changed', 'RISK-REWARD', 'usd_unemplo','VOLUME_ROLLING_MEAN', 'VOLUME_ROLLING_STD', 'usd_unemplo_changed',  'gbp_interest_rates']
int_cols = ['DAY', 'TIME', 'VOLUME', 'CURRENT', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL','PROFIT-POTENCIAL','LOSS-POTENCIAL','VOLUME_ROLLING_SUM','CURRENT_LAG_1','CURRENT_LAG_2','CURRENT_LAG_3']
df[float_cols] = df[float_cols].astype(float)
df[int_cols] = df[int_cols].astype(int)

columns_to_drop = ['Open', 'High','Low','Close', 'date','time']
df = df.drop(columns = columns_to_drop)

version = 128

os.makedirs(f'Experiment1479/experiment1479_{version}', exist_ok=True)
model_path = f'Experiment1479/experiment1479_{version}/'
target = "CURRENT"

df["TARGET"] = df[target].shift(-1)
df.fillna({'TARGET':0},inplace=True)
df['TARGET'] = df['TARGET'].astype(int)
X = df.drop(columns= 'TARGET')
y = df['TARGET']

max_depth_upper = 15
max_depth_lower = 10
learning_rate_upper = 0.03
learning_rate_lower = 0.001
subsample_upper = 1.0
subsample_lower = 0.5
colsample_bytree_upper = 1.0
colsample_bytree_lower = 0.5
colsample_bylevel_upper = 1.0
colsample_bylevel_lower = 0.5
#colsample_bynode_upper = 1.0
#colsample_bynode_lower = 0.5
min_child_weight_upper = 5
min_child_weight_lower = 0
reg_alpha_upper = 1.0
reg_alpha_lower = 0.0
reg_lambda_upper = 1.0
reg_lambda_lower = 0.0
gamma_upper = 10
gamma_lower = 0
#########################

n_iterc = 50
num_rounds = 2000

##########################
n_paralled_trees = 1
state_random = 126
##########################
pool_size_db = 100000000
tieme_out_db = 200
##########################

my_study_name = (f'custom_accuracy_deep_{version}')

db_name = f'{model_path}/DataBase_deep_01.db'
url="sqlite:///" + db_name
storage_m = optuna.storages.RDBStorage(
    url,
    engine_kwargs={"pool_size": pool_size_db, "connect_args": {"timeout": tieme_out_db}},
)
X_train, X_valid , y_train, y_valid = train_test_split(X, y,test_size=0.4, random_state=state_random)
dtrain = xgb.DMatrix(X_train, label=y_train)
dvalid = xgb.DMatrix(X_valid, label= y_valid)



def custom_bull_scoring_function(y_true, y_pred):
    accuracy_list = [ 0.6, 0.61, 0.62, 0.63, 0.64, 0.65, 0.69, 0.7, 0.71, 0.72, 0.73, 0.74 , 0.75]
    start = 0
    end = 1.0
    step = 0.01  # Reduced the step size for faster computation
    epsilon = 1e-10
    potential_thresholds = np.arange(start, end, step)
    best_accuracy = 0.0
    min_trades = 100 # Minimum number of trades required

    for acc in accuracy_list:
        for threshold in potential_thresholds:
            y_binary_pred = (y_pred > threshold).astype(int)
            correct_predictions = np.sum(((y_binary_pred == 1) & (y_true == 1)))
            incorrect_predictions = np.sum(((y_binary_pred == 1) & (y_true == 0)))
           

            num_trades = correct_predictions + incorrect_predictions
            
            if num_trades >= min_trades:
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
    
    param = {
        
        "objective": "binary:logistic",
        "verbosity": 0,
        "eval_metric": "auc",
        "max_bin": 512,
        "max_depth" : trial.suggest_int("max_depth",max_depth_lower,max_depth_upper),
        "learning_rate": trial.suggest_float("learning_rate",learning_rate_lower,learning_rate_upper,  log=True),
       # "lambda": trial.suggest_float("lambda", reg_lambda_lower, reg_lambda_upper),
        "alpha": trial.suggest_float("alpha", reg_alpha_lower, reg_alpha_upper),
        "subsample": trial.suggest_float("subsample", subsample_lower, subsample_upper),
        "colsample_bytree": trial.suggest_float("colsample_bytree",  colsample_bytree_lower, colsample_bytree_upper),
       # "colsample_bynode": trial.suggest_float("colsample_bynode",  colsample_bynode_lower, colsample_bynode_upper),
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
    # create the directory if it doesn't exist
    if not os.path.exists(model_path):
        os.makedirs(model_path)
    trial_numb = trial.number    
    if trial_numb > 5 and custom_accuracy > 0.67:
        trial_params = trial.params #how do I get the params from the current trial_numb?
       # print(f'the parameters for {trial_numb} is {trial_params}')
        with open(f'{model_path}/trial_n_{trial_numb}.txt', "w") as f:
            f.write(str(trial_params))
        with open(f'{model_path}/trial_n_{trial_numb}.pkl', "wb") as f:
            pickle.dump(model, f)
    return custom_accuracy 

study = optuna.create_study(storage=storage_m,study_name=my_study_name,direction='maximize',load_if_exists=True)
study.optimize(objective,n_trials=n_iterc,n_jobs=6 )
shutil.copy2(current_script_path, model_path)