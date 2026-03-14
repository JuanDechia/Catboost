import numpy as np
import os
import pickle
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

def analyze_eval_results_interactive(model_path):
    all_train_metrics = []
    all_valid_metrics = []
    learning_rates = []
    trial_numbers = []
    best_iterations = []
    used_metrics = []
    
    for filename in os.listdir(model_path):
        if filename.startswith("trial_n_") and filename.endswith(".txt"):
            trial_number = int(filename.split("_")[2].split(".")[0])
            with open(os.path.join(model_path, filename), "r") as f:
                params = eval(f.read())
                learning_rates.append(params['learning_rate'])
                trial_numbers.append(trial_number)
                best_iterations.append(params.get('best_iteration', 0))
                used_metrics.append(params.get('eval_metric', 'unknown'))
        
        if filename.startswith("evals_result_trial_") and filename.endswith(".pkl"):
            with open(os.path.join(model_path, filename), "rb") as f:
                evals_result = pickle.load(f)
            
            available_metrics = list(evals_result['train'].keys())
            if not available_metrics:
                print(f"Warning: No metrics found for {filename}")
                continue

            metric = available_metrics[0]  # Use the first available metric
            
            train_metric = evals_result['train'][metric]
            valid_metric = evals_result['valid'][metric]
            
            all_train_metrics.append(train_metric)
            all_valid_metrics.append(valid_metric)
    
    learning_rates = np.array(learning_rates)
    trial_numbers = np.array(trial_numbers)
    best_iterations = np.array(best_iterations)
    
    if len(all_train_metrics) == 0 or len(all_valid_metrics) == 0:
        print("No data found for analysis. Please check if the optimization process generated any results.")
        return

    # 1. Aggregate Performance Analysis
    max_length = max(len(metric) for metric in all_train_metrics)
    padded_train_metrics = np.array([np.pad(metric, (0, max_length - len(metric)), 'constant', constant_values=np.nan) for metric in all_train_metrics])
    padded_valid_metrics = np.array([np.pad(metric, (0, max_length - len(metric)), 'constant', constant_values=np.nan) for metric in all_valid_metrics])
    
    avg_train_metric = np.nanmean(padded_train_metrics, axis=0)
    avg_valid_metric = np.nanmean(padded_valid_metrics, axis=0)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=avg_train_metric, mode='lines', name='Average Train Metric'))
    fig.add_trace(go.Scatter(y=avg_valid_metric, mode='lines', name='Average Valid Metric'))
    fig.update_layout(title=f'Average {used_metrics[0]} across all trials',
                      xaxis_title='Epochs',
                      yaxis_title=used_metrics[0])
    fig.write_html(f'{model_path}/average_metric_across_trials_interactive.html')

    # 2. Underfitting and Overfitting Detection
    final_train_metric = np.array([metric[-1] for metric in all_train_metrics])
    final_valid_metric = np.array([metric[-1] for metric in all_valid_metrics])
    
    fig = px.scatter(x=final_train_metric, y=final_valid_metric, 
                     hover_data={'Trial': trial_numbers, 'Learning Rate': learning_rates, 'Best Iteration': best_iterations, 'Metric': used_metrics})
    fig.add_trace(go.Scatter(x=[min(final_train_metric), max(final_train_metric)], 
                             y=[min(final_train_metric), max(final_train_metric)], 
                             mode='lines', name='y=x'))
    fig.update_layout(title=f'Final Train {used_metrics[0]} vs Final Valid {used_metrics[0]}',
                      xaxis_title=f'Final Train {used_metrics[0]}',
                      yaxis_title=f'Final Valid {used_metrics[0]}')
    fig.write_html(f'{model_path}/underfitting_overfitting_detection_interactive.html')

    # 3. Overfitting Analysis
    metric_diff = final_train_metric - final_valid_metric
    
    fig = px.scatter(x=trial_numbers, y=metric_diff,
                     hover_data={'Learning Rate': learning_rates, 'Best Iteration': best_iterations, 'Metric': used_metrics})
    fig.update_layout(title=f'Difference between Final Train and Valid {used_metrics[0]}',
                      xaxis_title='Trial Number',
                      yaxis_title=f'Train {used_metrics[0]} - Valid {used_metrics[0]}')
    fig.write_html(f'{model_path}/overfitting_analysis_interactive.html')

    # 4. Learning Rate Analysis
    fig = px.scatter(x=learning_rates, y=final_valid_metric, 
                     hover_data={'Trial': trial_numbers, 'Best Iteration': best_iterations, 'Metric': used_metrics},
                     log_x=True)
    fig.update_layout(title=f'Learning Rate vs Final Validation {used_metrics[0]}',
                      xaxis_title='Learning Rate (log scale)',
                      yaxis_title=f'Final Validation {used_metrics[0]}')
    fig.write_html(f'{model_path}/learning_rate_analysis_interactive.html')

    # 5. Best Iteration Analysis
    fig = px.scatter(x=best_iterations, y=final_valid_metric, 
                     hover_data={'Trial': trial_numbers, 'Learning Rate': learning_rates, 'Metric': used_metrics})
    fig.update_layout(title=f'Best Iteration vs Final Validation {used_metrics[0]}',
                      xaxis_title='Best Iteration',
                      yaxis_title=f'Final Validation {used_metrics[0]}')
    fig.write_html(f'{model_path}/best_iteration_analysis_interactive.html')

    # 6. Learning Curves for Top Performers
    top_n = 15  # Number of top performers to show
    top_indices = np.argsort(final_valid_metric)[-top_n:]
    
    fig = make_subplots(rows=top_n, cols=1, subplot_titles=[f'Trial {trial_numbers[i]} (Best Iteration: {best_iterations[i]}, Metric: {used_metrics[i]})' for i in top_indices])
    
    for i, idx in enumerate(top_indices, 1):
        epochs = list(range(1, len(all_train_metrics[idx]) + 1))
        fig.add_trace(go.Scatter(x=epochs, y=all_train_metrics[idx], name=f'Train {used_metrics[idx]} (Trial {trial_numbers[idx]})'), row=i, col=1)
        fig.add_trace(go.Scatter(x=epochs, y=all_valid_metrics[idx], name=f'Valid {used_metrics[idx]} (Trial {trial_numbers[idx]})'), row=i, col=1)
        fig.add_trace(go.Scatter(x=[best_iterations[idx], best_iterations[idx]], 
                                 y=[min(all_train_metrics[idx]), max(all_valid_metrics[idx])], 
                                 mode='lines', name='Best Iteration', 
                                 line=dict(color='red', dash='dash')), row=i, col=1)
    
    fig.update_layout(height=300*top_n, title_text="Learning Curves for Top Performers")
    fig.write_html(f'{model_path}/top_performers_learning_curves_interactive.html')

    print("\nInteractive analysis complete. Please check the generated HTML files in the model directory for interactive visualizations.")
    # Clean up evaluation result files
   # [os.remove(os.path.join(model_path, f)) for f in os.listdir(model_path) if f.startswith("evals_result_trial_") and f.endswith(".pkl")]
    #print("Cleaned up temporary evaluation result files.")
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
        analyze_eval_results_interactive(model_path)
    else:
        print("Please provide the model path as an argument when running this script independently.")