import os
import stat
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from sqlalchemy import create_engine, inspect
from sqlalchemy import text

def remove_readonly(func, path, _):
    os.chmod(path, stat.S_IWRITE)
    func(path)

def get_model_info(model_file_path):
    model_file = Path(model_file_path)
    file_name = model_file.stem  # Get the file name without extension
    file_dir = str(model_file.parent)  # Get the parent directory path as a string
    param_file_path = os.path.join(file_dir, f"{file_name}.txt")
    output_dir_path = os.path.join(file_dir, file_name)

    return file_name, file_dir, param_file_path, output_dir_path
def read_model_params(param_file_path):
    with open(param_file_path, 'r') as f:
        params = eval(f.read())
    return params

def save_plot(plot_data, file_path):
    fig, ax = plt.subplots(figsize=(18, 10))
    for y_data in plot_data['y_data']:
        ax.plot(plot_data['x'], y_data['y'], label=y_data['label'])
    ax.set_title(plot_data['title'])
    ax.set_xlabel(plot_data['xlabel'])
    ax.set_ylabel(plot_data['ylabel'])
    ax.legend()
    fig.savefig(file_path)
    plt.close(fig)

def get_binary_pred(df, threshold):
    
    return (df['prediction'] > threshold).astype(int)

def calculate_metrics(df, epsilon):
    df['correct_performance'] = (((df['binary_pred'] == 1) & (df['CURRENT'] == 1))).astype(int)
    correct_predictions = df['correct_performance'].sum()
    df['incorrect_performance'] = (((df['binary_pred'] == 1) & (df['CURRENT'] == 0))).astype(int)
    incorrect_predictions = df['incorrect_performance'].sum()
    
    num_trades = int(correct_predictions + incorrect_predictions)
    accuracy = round((correct_predictions / (num_trades + epsilon)), 2)
    recall = ((num_trades / len(df.index)) * 100)
    df['incorrect_performance'] = df['incorrect_performance'].replace(1, -1)
    return correct_predictions, incorrect_predictions, num_trades, accuracy, recall

def generate_plot_data(df, accuracy, threshold_data):
    plot_data = {
        'x': df.index,
        'y_data': [],
        'title': f'Bullish Performance for Accuracy: {accuracy}',
        'xlabel': 'Time',
        'ylabel': 'Cumulative Performance',
        'accuracy': accuracy,
        'threshold_data': threshold_data
    }

    for threshold_info in threshold_data:
        threshold = threshold_info['threshold']
        df['binary_pred'] = (df['prediction'] > threshold).astype(int)
        df['correct_performance'] = (((df['binary_pred'] == 1) & (df['CURRENT'] == 1))).astype(int)
        df['incorrect_performance'] = (((df['binary_pred'] == 1) & (df['CURRENT'] == 0))).astype(int)
        df[f'incorrect_performance'] = df['incorrect_performance'].replace(1, -1)
        df[f'cum_performance'] = (df['correct_performance'] + df['incorrect_performance']).cumsum()
        plot_data['y_data'].append({
            'y': df[f'cum_performance'],
            'label': f'Threshold: {threshold}, Trades: {threshold_info["num_trades"]}, Recall: {threshold_info["recall"]}%'
        })

    return plot_data



def column_exists(session, table_name, column_name):
    result = session.execute(text(f"PRAGMA table_info({table_name})")).fetchall()
    return column_name in [c['name'] for c in result]

def calculate_correlation(session, model_id1, model_id2, threshold1, threshold2):
    column1 = f"model_{model_id1}_t{threshold1:.2f}".replace('.', '_')
    column2 = f"model_{model_id2}_t{threshold2:.2f}".replace('.', '_')
    
    results = session.execute(f"""
        SELECT {column1}, {column2} 
        FROM ModelPerformances 
        WHERE {column1} != '0' OR {column2} != '0'
    """).fetchall()
    
    agreements = sum(1 for r in results if r[0] == r[1] and r[0] != '0')
    total = len(results)
    
    return agreements / total if total > 0 else 0