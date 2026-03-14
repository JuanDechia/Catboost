import optuna
import os
import shutil
from math import ceil
import pickle
import glob
from optuna.storages import RDBStorage
def extract_study_name(database_path):
        db_path = database_path
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"Optuna database not found at {db_path}")

        storage = RDBStorage(url=f'sqlite:///{db_path}')
        study_summaries = optuna.study.get_all_study_summaries(storage)

        if len(study_summaries) == 0:
            raise ValueError("No studies found in the database")
        elif len(study_summaries) > 1:
            raise ValueError("Multiple studies found in the database. Expected only one.")

        return study_summaries[0].study_name
def copy_unique_top_models( database_path, destination_dir, top_percent = 10):
    source_dir = os.path.dirname(database_path)
    storage_url = f"sqlite:///{database_path}"
    study_name = extract_study_name(database_path)
    print(study_name)
    study = optuna.load_study(study_name=study_name, storage=storage_url)
    
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    
    # Sort trials by value (assuming higher is better) and keep only unique values
    sorted_trials = sorted(completed_trials, key=lambda t: t.value, reverse=True)
    unique_sorted_trials = []
    seen_values = set()
    for trial in sorted_trials:
        if trial.value not in seen_values:
            unique_sorted_trials.append(trial)
            seen_values.add(trial.value)
    
    num_top_models = top_percent #ceil(len(completed_trials) * (top_percent / 100))
    
    print(f"Total completed trials: {len(completed_trials)}")
    print(f"Unique performance values: {len(unique_sorted_trials)}")
    print(f"Copying up to {num_top_models} unique top models")
    
    os.makedirs(destination_dir, exist_ok=True)
   
    copied_models = 0
    for trial in unique_sorted_trials:
        if copied_models >= num_top_models:
            break
        
        model_file = f"trial_n_{trial.number}.model"
        txt_file = f"trial_n_{trial.number}.txt"
        comparison_file = f"train_validation_comparison_trial_{trial.number}.png"
        
        model_source = os.path.join(source_dir, model_file)
        txt_source = os.path.join(source_dir, txt_file)
        png_source = os.path.join(source_dir, comparison_file)
        
        model_dest = os.path.join(destination_dir, model_file)
        txt_dest = os.path.join(destination_dir, txt_file)
        png_dest = os.path.join(destination_dir, comparison_file)
        
        if os.path.exists(model_source):
            shutil.copy2(model_source, model_dest)
            print(f"Copied model {model_file} to {destination_dir}")
        else:
            print(f"Warning: Model file {model_file} not found")
        
        if os.path.exists(txt_source):
            shutil.move(txt_source, txt_dest)
            print(f"Copied txt file {txt_file} to {destination_dir}")
        else:
            print(f"Warning: Txt file {txt_file} not found")
        if os.path.exists(png_source):
            shutil.move(png_source, png_dest)
            print(f"Copied png file {comparison_file} to {destination_dir}")
        else:
            print(f"Warning: png file {comparison_file} not found")    
        
        print(f"Trial {trial.number} - Value: {trial.value}")
        
        copied_models += 1

    print(f"Finished copying {copied_models} unique top models and their txt files")
##################################
 


# Usage

database_path =   r"C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Classifiers\nocat\gbpusd\mixes\experiment1479_301\optuna.db"
study_name = extract_study_name(database_path)
destination_dir = r"C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Classifiers\nocat\gbpusd\mixes\experiment1479_301\top"

copy_unique_top_models(database_path, destination_dir)
