import pandas as pd
import numpy as np
import os
import shutil
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import optuna
from optuna.samplers import CmaEsSampler
from sklearn.model_selection import train_test_split
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from optuna.visualization import plot_optimization_history, plot_parallel_coordinate, plot_slice, plot_param_importances
from sklearn.model_selection import TimeSeriesSplit

script_name = os.path.basename(__file__)
current_script_path = os.path.realpath(__file__)

# Load and preprocess data
input_file = 'C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Datasets_from_builder/GBPUSD/30000_Training_dataset_02.csv'
df = pd.read_csv(input_file, delimiter=',')

float_cols = ['Open', 'High', 'Low', 'Close','VOLUME_ROLLING_MEAN', 'VOLUME_ROLLING_STD','RISK-REWARD']
int_cols = ['DAY', 'TIME','VOLUME', 'CURRENT', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL','PROFIT-POTENCIAL','LOSS-POTENCIAL','VOLUME_ROLLING_SUM']
df[float_cols] = df[float_cols].astype(float)
df[int_cols] = df[int_cols].astype(int)

columns_to_drop = ['date','time','usd_interest_rates', 'usd_interest_rates_changed', 'gbp_interest_rates_changed', 'usd_cpi', 'usd_cpi_changed', 'usd_unemplo', 'usd_unemplo_changed', 'gbp_interest_rates', 'CURRENT_LAG_1', 'CURRENT_LAG_2', 'CURRENT_LAG_3']
df = df.drop(columns=columns_to_drop)

version = 201  # Incremented from 242

os.makedirs(r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\cat5\gbpusd\DownPotential_100\mape\test_size\0.3\CMA-ESsampler\TestSplit\1024', exist_ok=True)
model_path = r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\cat5\gbpusd\DownPotential_100\mape\test_size\0.3\CMA-ESsampler\TestSplit\1024'

# Categorize DOWNPOTENCIAL into different levels
boundaries = df['DOWNPOTENCIAL'].quantile([0.95])
df['DOWNPOTENCIAL_CATEGORY'] = df['DOWNPOTENCIAL'].apply(lambda x: sum([x > b for b in boundaries]))
print("Boundaries for categories:", boundaries.values.tolist())

# Filter data for the current category to be optimized
category_to_optimize = 0  # Set this to the desired category for optimization
df_category = df[df['DOWNPOTENCIAL_CATEGORY'] == category_to_optimize].copy()

# Prepare data for training
df_category['TARGET'] = df_category['DOWNPOTENCIAL'].shift(-1)
df_category.fillna({'TARGET': 0}, inplace=True)  # Replace NaNs in target column
X = df_category.drop(columns=['TARGET', 'DOWNPOTENCIAL_CATEGORY'])
y = df_category['TARGET']

print(f'the lenth of cat {category_to_optimize} is {len(df_category)}')
n_iterc = 200
n_paralled_trees = 1
state_random = 128
pool_size_db = 100000000
tieme_out_db = 201

my_study_name = f'cat_1_{version}'

db_name = f'{model_path}/optuna.db'
url = "sqlite:///" + db_name
storage_m = optuna.storages.RDBStorage(
    url,
    engine_kwargs={"pool_size": pool_size_db, "connect_args": {"timeout": tieme_out_db}},
)

test_size = 0.3
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=test_size, random_state=state_random)

dtrain = xgb.DMatrix(X_train, label=y_train)
dvalid = xgb.DMatrix(X_valid, label=y_valid)

def objective(trial):
    param = {
        "objective": "reg:squarederror",
        "verbosity": 0,
        "max_bin": 1024,
        "eval_metric": 'mape',#trial.suggest_categorical("eval_metric", ["mae", "rmse", "mape", "mphe"]),
        "max_depth": trial.suggest_int("max_depth", 1, 15),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.5, log=True),
       # "alpha": trial.suggest_float("alpha", 1e-8, 1.0, log=True),
        #"lambda": trial.suggest_float("lambda", 1e-8, 1.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.2, 1.0),
        "gamma": trial.suggest_float("gamma", 2, 10.0, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.1, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.1, 1.0),
        "colsample_bynode": trial.suggest_float("colsample_bynode", 0.1, 1.0)
    }

    watchlist = [(dtrain, 'train'), (dvalid, 'valid')]
    evals_result = {}
    model = xgb.train(
        param,
        dtrain,
        num_boost_round=trial.suggest_int("num_rounds", 50, 1050, step=50),  # Set directly here boundaries at 107.0
        evals=watchlist,
        evals_result=evals_result,
        early_stopping_rounds=None,
        verbose_eval=False
    )

    pred = model.predict(dvalid)
    mae = mean_absolute_error(y_valid, pred)
    
    if not os.path.exists(model_path):
        os.makedirs(model_path)
    
    trial_numb = trial.number    
    if trial_numb > 5 and mae < 45.3:
        trial_params = trial.params
        with open(f'{model_path}/trial_n_{trial_numb}.txt', "w") as f:
            f.write(str(trial_params))
        with open(f'{model_path}/trial_n_{trial_numb}.pkl', "wb") as f:
            pickle.dump(model, f)
        with open(f'{model_path}/evals_result_trial_{trial_numb}.pkl', "wb") as f:
            pickle.dump(evals_result, f)
    return mae

def save_optuna_plots(study, save_path):
    fig = plot_optimization_history(study)
    fig.write_html(f"{save_path}/optimization_history_interactive.html")

    fig = plot_parallel_coordinate(study)
    fig.write_html(f"{save_path}/parallel_coordinate_interactive.html")

    fig = plot_slice(study)
    fig.write_html(f"{save_path}/slice_plot_interactive.html")

    fig = plot_param_importances(study)
    fig.write_html(f"{save_path}/param_importances_interactive.html")

    print("Interactive Optuna plots have been saved in the model directory.")
def save_parallel_coordinate_plots(study, save_path):
    # 1. Static PNG version
    fig_static = plot_parallel_coordinate(study)
    fig_static.write_image(f"{save_path}/parallel_coordinate_static.png")
    
    # 2. Plotly interactive version
    fig_plotly = go.Figure(data=go.Parcoords(
        line = dict(color = 'coral',
                    colorscale = 'viridis',
                    showscale = True),
        dimensions = [{
            'label': param,
            'values': [t.params[param] for t in study.trials if param in t.params]
        } for param in study.best_trial.params.keys()]
    ))
    fig_plotly.update_layout(
        title="Parallel Coordinates Plot",
        font=dict(size=10),
    )
    fig_plotly.write_html(f"{save_path}/parallel_coordinate_plotly.html")

    print("Parallel coordinate plots saved as static PNG and interactive Plotly HTML.")
def analyze_eval_results_interactive(model_path):
    # Implement your custom analysis for regression results here
    # This function should be adapted to work with regression metrics
    pass

if __name__ == "__main__":
    sampler = CmaEsSampler(warn_independent_sampling=False)
    study = optuna.create_study(storage=storage_m, study_name=my_study_name, sampler=sampler, direction='minimize', load_if_exists=False)
    study.optimize(objective, n_trials=n_iterc, n_jobs=-1)

    save_optuna_plots(study, model_path)

    analyze_eval_results_interactive(model_path)
    shutil.copy2(current_script_path, model_path)

    print("Optimization and analysis complete. Check the model directory for results and visualizations.")

    # Print best trial information
    print("Best trial:")
    trial = study.best_trial
    print("  Value (MAE): ", trial.value)
    print("  Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))

    # Load the best model and make predictions
    with open(f'{model_path}/trial_n_{trial.number}.pkl', "rb") as f:
        best_model = pickle.load(f)

    final_predictions = best_model.predict(xgb.DMatrix(X_valid))
    
    # Calculate and print additional metrics
    mse = mean_squared_error(y_valid, final_predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_valid, final_predictions)
    
    print(f"Additional Metrics for Best Model:")
    print(f"  MSE: {mse}")
    print(f"  RMSE: {rmse}")
    print(f"  R-squared: {r2}")

    # Optional: Plot actual vs predicted values
    plt.figure(figsize=(10, 6))
    plt.scatter(y_valid, final_predictions, alpha=0.5)
    plt.plot([y_valid.min(), y_valid.max()], [y_valid.min(), y_valid.max()], 'r--', lw=2)
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title("Actual vs Predicted Values for DOWNPOTENCIAL")
    plt.savefig(f'{model_path}/actual_vs_predicted.png')
    plt.close()
    save_parallel_coordinate_plots(study, model_path)
    print("Analysis complete. Check the model directory for additional results and visualizations.")