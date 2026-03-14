import pandas as pd
import numpy as np
import pickle
import xgboost as xgb
import logging

# Step 1: Import Necessary Libraries and Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

MINIMUM_RANGE = 12  # Minimum range in pips for take profit to enter a trade
PIP_COST = 2  # Transaction cost in pips per trade (entry + exit)
RISK_PERCENTAGE_PER_TADE = 0.03  # 3%
RISK_REWARD_RATIO = 1.5  # 1:2 risk to reward
stop_buffer = 20
# Step 2: Load Models and Dataset
def load_models(up_model_path, down_model_path):
    with open(up_model_path, 'rb') as f:
        uppotential_model = pickle.load(f)
    with open(down_model_path, 'rb') as f:
        downpotential_model = pickle.load(f) 
    return uppotential_model, downpotential_model

def load_dataset(dataset_path):
    df = pd.read_csv(dataset_path, delimiter=',')
    
    float_cols = ['Open', 'High', 'Low', 'Close', 'VOLUME_ROLLING_MEAN', 'VOLUME_ROLLING_STD', 'RISK-REWARD']
    int_cols = ['DAY', 'TIME', 'VOLUME', 'CURRENT', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL', 'PROFIT-POTENCIAL', 'LOSS-POTENCIAL', 'VOLUME_ROLLING_SUM']
    df[float_cols] = df[float_cols].astype(float)
    df[int_cols] = df[int_cols].astype(int)

    columns_to_drop = ['date', 'time', 'usd_interest_rates', 'usd_interest_rates_changed', 'gbp_interest_rates_changed', 'usd_cpi', 'usd_cpi_changed', 'usd_unemplo', 'usd_unemplo_changed', 'gbp_interest_rates', 'CURRENT_LAG_1', 'CURRENT_LAG_2', 'CURRENT_LAG_3']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

    # Shift the target
    df["TARGET"] = df['DOWNPOTENCIAL'].shift(-1)
    df["TARGET"] = df["TARGET"].fillna(method='ffill')  # Forward fill the last NaN
    df['TARGET'] = df['TARGET'].astype(float)

    # Reorder columns to match the training data order
    expected_columns = ['Open', 'High', 'Low', 'Close', 'DAY', 'TIME', 'VOLUME', 'BODY', 'UPWIG', 'LOWWIG', 'UPPOTENCIAL', 'DOWNPOTENCIAL', 'CURRENT', 'VOLUME_ROLLING_MEAN', 'VOLUME_ROLLING_SUM', 'VOLUME_ROLLING_STD', 'PROFIT-POTENCIAL', 'LOSS-POTENCIAL', 'RISK-REWARD']
    df = df[expected_columns]

    # Log the columns for verification
    logging.info(f"Columns in the dataset after reordering: {df.columns.tolist()}")

    return df

# Step 3: Prediction Loop with Minimum Stop Loss Condition
def predict_price_movements(df, uppotential_model, downpotential_model):
    trade_log = []
    feature_names = df.columns.tolist()
    logging.info(f"Feature names expected by the model: {feature_names}")
    
    for idx in range(len(df) - 1):
        row = df.iloc[idx]
        open_price = row['Open']
        
        # Prepare row for prediction
        row_values = row.values.reshape(1, -1)
        dmatrix = xgb.DMatrix(row_values, feature_names=feature_names)
        
        # Predict price ranges
        try:
            up_prediction = uppotential_model.predict(dmatrix)[0]  # UPPOTENCIAL prediction in pips
            down_prediction = downpotential_model.predict(dmatrix)[0]  # DOWNPOTENCIAL prediction in pips
        except ValueError as e:
            logging.error(f"ValueError at index {idx}: {e}")
            continue
        
        # Calculate potential take profit and stop loss levels
        take_profit_up = (up_prediction / 10000) + open_price  # For long trades
        stop_loss_down = open_price - (down_prediction / 10000)  # For long trades
        
        # Step 1: Check if the predicted ranges meet the risk-reward ratio
        # Step 2: Check if the stop loss (DOWNPOTENCIAL or UPPOTENCIAL) meets the minimum range (MINIMUM_RANGE)
        
        if up_prediction > down_prediction and (up_prediction / down_prediction) >= RISK_REWARD_RATIO:
            # Long trade condition: Compare stop loss (down_prediction) to minimum range
            if down_prediction >= MINIMUM_RANGE:
                trade_direction = 'LONG'
                take_profit = take_profit_up
                stop_loss = stop_loss_down - (stop_buffer/10000)
            else:
                trade_direction = None  # Don't trade if the minimum stop loss isn't met
        elif down_prediction > up_prediction and (down_prediction / up_prediction) >= RISK_REWARD_RATIO:
            # Short trade condition: Compare stop loss (up_prediction) to minimum range
            if up_prediction >= MINIMUM_RANGE:
                trade_direction = 'SHORT'
                take_profit = stop_loss_down
                stop_loss = take_profit_up +(stop_buffer/10000)
            else:
                trade_direction = None  # Don't trade if the minimum stop loss isn't met
        else:
            trade_direction = None  # No trade meets the criteria

        # Track the trade
        if trade_direction:
            trade_log.append({
                'index': idx,
                'trade_direction': trade_direction,
                'entry_price': open_price,
                'take_profit': take_profit,
                'stop_loss': stop_loss
            })
            logging.info(f"Trade {trade_direction} opened at index {idx} with entry price {open_price}, take profit {take_profit}, and stop loss {stop_loss}.")

    return trade_log

# Step 4: Trade Execution and Tracking
def execute_trades(df, trade_log):
    results = []
    total_transaction_cost = 0
    ambiguous_scenarios = 0
    for trade in trade_log:
        idx = trade['index']
        trade_direction = trade['trade_direction']
        entry_price = trade['entry_price']
        take_profit = trade['take_profit']
        stop_loss = trade['stop_loss']
        high_price = df.iloc[idx]['High']
        low_price = df.iloc[idx]['Low']
        close_price = df.iloc[idx]['Close']
        
        # Debugging logs to understand ambiguous scenarios
        logging.debug(f"Index {idx}: High Price = {high_price}, Low Price = {low_price}, Take Profit = {take_profit}, Stop Loss = {stop_loss}")
        
        # Calculate transaction cost in monetary value
        transaction_cost = (PIP_COST / 10000) * entry_price * 2  # 2 pips for entry and exit
        total_transaction_cost += transaction_cost
        
        # Check if both take profit and stop loss levels were hit based on trade direction
        if trade_direction == 'LONG':
            if high_price >= take_profit and low_price <= stop_loss:
                ambiguous_scenarios += 1
                logging.info(f"Ambiguous scenario at index {idx} (LONG): Both take profit and stop loss were hit. High: {high_price}, Low: {low_price}, Take Profit: {take_profit}, Stop Loss: {stop_loss}")
                continue
        elif trade_direction == 'SHORT':
            if low_price <= take_profit and high_price >= stop_loss:
                ambiguous_scenarios += 1
                logging.info(f"Ambiguous scenario at index {idx} (SHORT): Both take profit and stop loss were hit. High: {high_price}, Low: {low_price}, Take Profit: {take_profit}, Stop Loss: {stop_loss}")
                continue
        
        # Determine outcome of the trade
        if trade_direction == 'LONG':
            if high_price >= take_profit:
                outcome = 'PROFIT'
                profit_loss = RISK_PERCENTAGE_PER_TADE * RISK_REWARD_RATIO - transaction_cost
            elif low_price <= stop_loss:
                outcome = 'LOSS'
                profit_loss = -RISK_PERCENTAGE_PER_TADE - transaction_cost
            else:
                outcome = 'CLOSE'
                profit_loss = ((close_price - entry_price) / entry_price) - transaction_cost
        elif trade_direction == 'SHORT':
            if low_price <= take_profit:
                outcome = 'PROFIT'
                profit_loss = RISK_PERCENTAGE_PER_TADE * RISK_REWARD_RATIO - transaction_cost
            elif high_price >= stop_loss:
                outcome = 'LOSS'
                profit_loss = -RISK_PERCENTAGE_PER_TADE - transaction_cost
            else:
                outcome = 'CLOSE'
                profit_loss = ((entry_price - close_price) / entry_price) - transaction_cost
        else:
            continue

        results.append({
            'index': idx,
            'trade_direction': trade_direction,
            'outcome': outcome,
            'profit_loss': profit_loss
        })
        logging.info(f"Trade outcome at index {idx}: {outcome} with profit/loss: {profit_loss}")
    return results, total_transaction_cost, ambiguous_scenarios

# Step 5: Analyze Trading Performance
def analyze_performance(results, total_transaction_cost, ambiguous_scenarios):
    total_profit = sum([res['profit_loss'] for res in results])
    total_trades = len(results)
    win_trades = len([res for res in results if res['outcome'] == 'PROFIT'])
    loss_trades = len([res for res in results if res['outcome'] == 'LOSS'])
    win_rate = win_trades / total_trades if total_trades > 0 else 0
    
    logging.info(f"Total Profit: {total_profit}")
    logging.info(f"Total Trades: {total_trades}")
    logging.info(f"Win Rate: {win_rate}")
    logging.info(f"Total Transaction Cost: {total_transaction_cost}")
    logging.info(f"Ambiguous Scenarios: {ambiguous_scenarios}")
    return {
        'total_profit': total_profit,
        'total_trades': total_trades,
        'win_rate': win_rate,
        'total_transaction_cost': total_transaction_cost,
        'ambiguous_scenarios': ambiguous_scenarios
    }

# Main Execution
if __name__ == "__main__":
    # Load models and dataset
    up_model =   r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\gbpusd\UPPotential\mape\test_size\0.3\CMA-ESsampler\TestSplit\1024\top\trial_n_191.pkl'
    down_model = r'C:\Users\angel\CondaProjects\drive\XgBoost\Experiment1479\Regressors\gbpusd\DownPotential\Search\test_size\0.2\CMA-ESsampler\TestSplit\top\trial_n_185.pkl'
    uppotential_model, downpotential_model = load_models(up_model, down_model)
    df = load_dataset('C:/Users/angel/CondaProjects/drive/XgBoost/Data/Raw Data/Dataset_builder/Datasets_from_builder/GBPUSD/7000_Testing_dataset_02.csv')
   # Predict price movements and log trades
    trade_log = predict_price_movements(df, uppotential_model, downpotential_model)

    # Execute trades based on the log
    results, total_transaction_cost, ambiguous_scenarios = execute_trades(df, trade_log)

    # Analyze overall performance
    performance_summary = analyze_performance(results, total_transaction_cost, ambiguous_scenarios)
    print(performance_summary)