import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_predictions_and_errors(file_path):
    # Read the CSV file
    df = pd.read_csv(file_path)
    
    # Function to categorize based on quartiles
    def categorize(series, labels):
        Q1, Q2, Q3 = series.quantile([0.25, 0.5, 0.75])
        def cat(x):
            if x <= Q1:
                return labels[0]
            elif x <= Q2:
                return labels[1]
            elif x <= Q3:
                return labels[2]
            else:
                return labels[3]
        return series.apply(cat)
    
    # Add categories
    df['PredictionCategory'] = categorize(df['NormalizedPredicted'], ['Low', 'Medium', 'High', 'Very High'])
    df['ErrorCategory'] = categorize(df['NormalizedABSError'], ['Low', 'Medium', 'High', 'Very High'])
    df['ErrorDirection'] = categorize(df['NormalizedError'], ['Large Undershoot', 'Small Undershoot', 'Small Overshoot', 'Large Overshoot'])
    
    # Define category orders
    category_order = ['Low', 'Medium', 'High', 'Very High']
    direction_order = ['Large Undershoot', 'Small Undershoot', 'Small Overshoot', 'Large Overshoot']
    
    # Create correlation matrices
    abs_error_matrix = pd.crosstab(df['PredictionCategory'], df['ErrorCategory'])
    abs_error_matrix = abs_error_matrix.reindex(index=category_order, columns=category_order)
    abs_error_norm = abs_error_matrix.div(abs_error_matrix.sum(axis=1), axis=0)
    
    dir_error_matrix = pd.crosstab(df['PredictionCategory'], df['ErrorDirection'])
    dir_error_matrix = dir_error_matrix.reindex(index=category_order, columns=direction_order)
    dir_error_norm = dir_error_matrix.div(dir_error_matrix.sum(axis=1), axis=0)
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(20, 20))
    
    # Absolute Error heatmaps
    sns.heatmap(abs_error_matrix, annot=True, fmt='d', cmap='YlGnBu', ax=axes[0, 0])
    axes[0, 0].set_title('Prediction vs Absolute Error Categories (Counts)')
    axes[0, 0].set_xlabel('Error Category')
    axes[0, 0].set_ylabel('Prediction Category')
    
    sns.heatmap(abs_error_norm, annot=True, fmt='.2f', cmap='YlGnBu', ax=axes[0, 1])
    axes[0, 1].set_title('Prediction vs Absolute Error Categories (Normalized)')
    axes[0, 1].set_xlabel('Error Category')
    axes[0, 1].set_ylabel('Prediction Category')
    
    # Error Direction heatmaps
    sns.heatmap(dir_error_matrix, annot=True, fmt='d', cmap='YlGnBu', ax=axes[1, 0])
    axes[1, 0].set_title('Prediction vs Error Direction (Counts)')
    axes[1, 0].set_xlabel('Error Direction')
    axes[1, 0].set_ylabel('Prediction Category')
    
    sns.heatmap(dir_error_norm, annot=True, fmt='.2f', cmap='YlGnBu', ax=axes[1, 1])
    axes[1, 1].set_title('Prediction vs Error Direction (Normalized)')
    axes[1, 1].set_xlabel('Error Direction')
    axes[1, 1].set_ylabel('Prediction Category')
    
    plt.tight_layout()
    plt.savefig(r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\gbpusd\DownPotential\Search\test_size\0.2\CMA-ESsampler\TestSplit\top\full_NormalizedCalibratedcomprehensive_error_analysis.png')
    
    # Print results and analysis
    print("Absolute Error Correlation Matrix (Counts):")
    print(abs_error_matrix)
    print("\nAbsolute Error Correlation Matrix (Normalized):")
    print(abs_error_norm)
    
    print("\nError Direction Correlation Matrix (Counts):")
    print(dir_error_matrix)
    print("\nError Direction Correlation Matrix (Normalized):")
    print(dir_error_norm)
    
    print("\nAbsolute Error Analysis:")
    for pred_cat in category_order:
        max_error = abs_error_norm.loc[pred_cat].idxmax()
        print(f"For {pred_cat} predictions, the most common error magnitude is {max_error} ({abs_error_norm.loc[pred_cat, max_error]:.2%})")
    
    print("\nError Direction Analysis:")
    for pred_cat in category_order:
        max_direction = dir_error_norm.loc[pred_cat].idxmax()
        print(f"For {pred_cat} predictions, the most common error direction is {max_direction} ({dir_error_norm.loc[pred_cat, max_direction]:.2%})")
    
    # Save the updated DataFrame
    output_file = file_path.rsplit('.', 1)[0] + '_comprehensive_analysis.csv'
    df.to_csv(output_file, index=False)
    print(f"\nUpdated CSV with all categories saved as '{output_file}'")
    print("\nComprehensive correlation heatmaps saved as 'comprehensive_error_analysis.png'")



# Usage
analyze_predictions_and_errors(r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\gbpusd\DownPotential\Search\test_size\0.2\CMA-ESsampler\TestSplit\top\FullNormalized_trial_n_185.pkl_out_of_sample_predictions.csv')

