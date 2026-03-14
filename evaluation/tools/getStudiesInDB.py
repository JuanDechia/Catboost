import os
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import accuracy_score , mean_squared_error, make_scorer
#import shap
import pandas as pd
import optuna

db_name = "C:/Users/angel/CondaProjects/drive/XgBoost/tools/optuna.db"
url="sqlite:///" + db_name
pool_size_db = 1000000
tieme_out_db = 600
storage_m = optuna.storages.RDBStorage(
   url ,
    engine_kwargs={"pool_size": pool_size_db, "connect_args": {"timeout": tieme_out_db}},
)

# Get all study summaries
study_summaries = optuna.study.get_all_study_summaries(url)


# Print the names of all studies
for study_summary in study_summaries:
    print(study_summary.study_name)