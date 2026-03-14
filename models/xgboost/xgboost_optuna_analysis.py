import numpy as np
import matplotlib.pyplot as plt
import os
import pickle

def save_learning_curve(evals_result, trial_number, save_path):
    train_auc = evals_result['train']['auc']
    valid_auc = evals_result['valid']['auc']
    epochs = range(1, len(train_auc) + 1)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, train_auc, label='Train AUC')
    ax.plot(epochs, valid_auc, label='Validation AUC')
    
    # Highlight the best iteration
    best_iteration = len(valid_auc)  # The last iteration in evals_result is the best one due to early stopping
    ax.axvline(x=best_iteration, color='r', linestyle='--', label='Best Iteration')
    
    ax.set_title(f'Learning Curve - Trial {trial_number}')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('AUC')
    ax.legend()
    fig.savefig(f'{save_path}/learning_curve_trial_{trial_number}.png')
    plt.close(fig)

def save_all_learning_curves(model_path):
    for filename in os.listdir(model_path):
        if filename.startswith("evals_result_trial_") and filename.endswith(".pkl"):
            trial_number = filename.split("_")[-1].split(".")[0]
            with open(os.path.join(model_path, filename), "rb") as f:
                evals_result = pickle.load(f)
            save_learning_curve(evals_result, trial_number, model_path)

def analyze_eval_results(model_path):
    all_train_auc = []
    all_valid_auc = []
    learning_rates = []
    trial_numbers = []
    best_iterations = []
    
    for filename in os.listdir(model_path):
        if filename.startswith("trial_n_") and filename.endswith(".txt"):
            trial_number = int(filename.split("_")[2].split(".")[0])
            with open(os.path.join(model_path, filename), "r") as f:
                params = eval(f.read())
                learning_rates.append(params['learning_rate'])
                trial_numbers.append(trial_number)
                best_iterations.append(params.get('best_iteration', 0))  # Get best_iteration if available
        
        if filename.startswith("evals_result_trial_") and filename.endswith(".pkl"):
            with open(os.path.join(model_path, filename), "rb") as f:
                evals_result = pickle.load(f)
            
            train_auc = evals_result['train']['auc']
            valid_auc = evals_result['valid']['auc']
            
            all_train_auc.append(train_auc)
            all_valid_auc.append(valid_auc)
    
    # Convert to numpy arrays for easier manipulation
    learning_rates = np.array(learning_rates)
    trial_numbers = np.array(trial_numbers)
    best_iterations = np.array(best_iterations)
    
    # Check if we have any data
    if len(all_train_auc) == 0 or len(all_valid_auc) == 0:
        print("No data found for analysis. Please check if the optimization process generated any results.")
        return

    # 1. Aggregate Performance Analysis
    max_length = max(len(auc) for auc in all_train_auc)
    padded_train_auc = np.array([np.pad(auc, (0, max_length - len(auc)), 'constant', constant_values=np.nan) for auc in all_train_auc])
    padded_valid_auc = np.array([np.pad(auc, (0, max_length - len(auc)), 'constant', constant_values=np.nan) for auc in all_valid_auc])
    
    avg_train_auc = np.nanmean(padded_train_auc, axis=0)
    avg_valid_auc = np.nanmean(padded_valid_auc, axis=0)
    
    plt.figure(figsize=(10, 6))
    plt.plot(avg_train_auc, label='Average Train AUC')
    plt.plot(avg_valid_auc, label='Average Valid AUC')
    plt.title('Average AUC across all trials')
    plt.xlabel('Epochs')
    plt.ylabel('AUC')
    plt.legend()
    plt.savefig(f'{model_path}/average_auc_across_trials.png')
    plt.close()
    
    # 2. Overfitting Detection
    final_train_auc = np.array([auc[-1] for auc in all_train_auc])
    final_valid_auc = np.array([auc[-1] for auc in all_valid_auc])
    auc_diff = final_train_auc - final_valid_auc
    
    plt.figure(figsize=(10, 6))
    plt.scatter(trial_numbers, auc_diff)
    plt.title('Difference between Final Train and Valid AUC')
    plt.xlabel('Trial Number')
    plt.ylabel('Train AUC - Valid AUC')
    plt.savefig(f'{model_path}/overfitting_detection.png')
    plt.close()
    
    # 3. Learning Rate Analysis
    plt.figure(figsize=(10, 6))
    plt.scatter(learning_rates, final_valid_auc)
    plt.xscale('log')
    plt.title('Learning Rate vs Final Validation AUC')
    plt.xlabel('Learning Rate (log scale)')
    plt.ylabel('Final Validation AUC')
    plt.savefig(f'{model_path}/learning_rate_analysis.png')
    plt.close()

    # 4. Best Iteration Analysis
    plt.figure(figsize=(10, 6))
    plt.scatter(best_iterations, final_valid_auc)
    plt.title('Best Iteration vs Final Validation AUC')
    plt.xlabel('Best Iteration')
    plt.ylabel('Final Validation AUC')
    plt.savefig(f'{model_path}/best_iteration_analysis.png')
    plt.close()

    print("\nAnalysis complete. Please check the generated plots in the model directory.")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
        save_all_learning_curves(model_path)
        analyze_eval_results(model_path)
    else:
        print("Please provide the model path as an argument when running this script independently.")