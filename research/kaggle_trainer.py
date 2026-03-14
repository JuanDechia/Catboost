# --- IMPORTS AND SETUP ---
import os
import logging
import shutil
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.layers import Layer, Dense, LayerNormalization, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras import Input
import matplotlib.pyplot as plt
import optuna

# --- CONFIGURATION DICTIONARY ---
CONFIG = {
    'kaggle_dataset_path': '/kaggle/input/gbpusd-datasets',
    'train_val_file': 'training_dataset.csv',
    'test_file': 'out-of-sample_dataset.csv',
    'feature_columns':
    [
    "DATE",
    "TIME",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "CURRENT",
    "BODY",
    "UPWIG",
    "LOWWIG",
    "RANGE",
    "UPPOTENTIAL",
    "DOWNPOTENTIAL",
    "SMA_HIGH_5",
    "SMA_LOW_5",
    "SMA_HIGH_50",
    "SMA_LOW_50",
    "BULL_COUNT_5",
    "TREND_STRENGTH_5",
    "BULL_COUNT_50",
    "TREND_STRENGTH_50",
    "ATR_5",
    "ATR_PCT_5",
    "ATR_50",
    "ATR_PCT_50",
    "Seasonal_Trend",
    "Seasonal_Seasonal",
    "VOLUME_ROLLING_MEAN",
    "VOLUME_ROLLING_SUM",
    "VOLUME_ROLLING_STD",
    "PROFIT-POTENTIAL",
    "LOSS-POTENTIAL",
    "RISK-REWARD",
    "RANGE_TO_VOLUME_RATIO",
    "RANGE_DEVIATION",
    "RANGE_VOLATILITY",
    "VOLUME_WEIGHTED_RANGE_VOLATILITY",
    "BB_UPPER",
    "BB_LOWER",
    "BB_WIDTH",
    "DC_UPPER",
    "DC_LOWER",
    "DC_WIDTH",
    "STD_CLOSE_20",
    "SESSION_London",
    "SESSION_London_NewYork_Overlap",
    "SESSION_NewYork",
    "SESSION_Tokyo",
    "DOW_0",
    "DOW_1",
    "DOW_2",
    "DOW_3",
    "DOW_4",
    "MOY_1",
    "MOY_2",
    "MOY_3",
    "MOY_4",
    "MOY_5",
    "MOY_6",
    "MOY_7",
    "MOY_8",
    "MOY_9",
    "MOY_10",
    "MOY_11",
    "MOY_12",
  #  "TARGET_UP",
   # "TARGET_DOWN"
    ],
    'target_column': 'UPPOTENTIAL',
    'sequence_length': 10,
    'train_split_ratio': 0.85,
    'epochs': 10,
    'early_stopping_patience': 10,
    'session_timeout_hours': 0.10
}
# These lines automatically update based on the list above, so no changes are needed here.
CONFIG['target_column_index'] = CONFIG['feature_columns'].index(CONFIG['target_column'])
CONFIG['num_features'] = len(CONFIG['feature_columns'])
# --- 1. TPU / GPU DETECTION ---
def get_strategy():
    """Detect and initialize TPU/GPU strategy."""
    try:
        tpu = tf.distribute.cluster_resolver.TPUClusterResolver(tpu="local")
        tf.config.experimental_connect_to_cluster(tpu)
        tf.tpu.experimental.initialize_tpu_system(tpu)
        strategy = tf.distribute.TPUStrategy(tpu)
        print("✅ TPU strategy selected.")
    except Exception as e:
        print(f"❌ TPU initialization failed: {e}. Falling back to default strategy.")
        strategy = tf.distribute.get_strategy()
    print("REPLICAS:", strategy.num_replicas_in_sync)
    return strategy

# --- 2. TRANSFORMER MODEL COMPONENTS ---
class MultiHeadSelfAttention(Layer):
    def __init__(self, embed_dim, num_heads=8):
        super(MultiHeadSelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.projection_dim = embed_dim // num_heads
        self.query_dense = Dense(embed_dim); self.key_dense = Dense(embed_dim); self.value_dense = Dense(embed_dim)
        self.combine_heads = Dense(embed_dim)
    def attention(self, query, key, value):
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)
        weights = tf.nn.softmax(scaled_score, axis=-1)
        output = tf.matmul(weights, value)
        return output, weights
    def split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.projection_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        query = self.query_dense(inputs); key = self.key_dense(inputs); value = self.value_dense(inputs)
        query = self.split_heads(query, batch_size); key = self.split_heads(key, batch_size); value = self.split_heads(value, batch_size)
        attention_output, _ = self.attention(query, key, value)
        attention_output = tf.transpose(attention_output, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(attention_output, (batch_size, -1, self.embed_dim))
        return self.combine_heads(concat_attention)

class TransformerBlock(Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = MultiHeadSelfAttention(embed_dim, num_heads)
        self.ffn = tf.keras.Sequential([Dense(ff_dim, activation="relu"), Dense(embed_dim)])
        self.layernorm1 = LayerNormalization(epsilon=1e-6); self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate); self.dropout2 = Dropout(rate)
    def call(self, inputs, training=None):
        attn_output = self.att(inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

# --- 3. HELPER FUNCTIONS ---
def create_multivariate_sequences(data, sequence_length, target_column_index):
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i:(i + sequence_length)])
        y.append(data[i + sequence_length, target_column_index])
    return np.array(X), np.array(y)

def build_transformer_model(params, input_shape):
    inputs = Input(shape=input_shape)
    x = Dense(params['embed_dim'])(inputs)
    for _ in range(params['num_blocks']):
        x = TransformerBlock(
            embed_dim=params['embed_dim'], num_heads=params['num_heads'],
            ff_dim=params['ff_dim'], rate=params['dropout_rate']
        )(x)
    x = x[:, -1, :]
    x = Dense(20, activation="relu")(x)
    outputs = Dense(1)(x)
    return Model(inputs=inputs, outputs=outputs)

def evaluate_final_model(model, config, scaler, strategy, session_suffix=""):
    print(f"\n--- Evaluating Model (Milestone: {session_suffix}) ---")
    train_val_df = pd.read_csv(os.path.join(config['kaggle_dataset_path'], config['train_val_file']), index_col='DATE', parse_dates=True)
    test_df = pd.read_csv(os.path.join(config['kaggle_dataset_path'], config['test_file']), index_col='DATE', parse_dates=True)
    
    last_sequence_from_train = train_val_df[-config['sequence_length']:]
    combined_for_test = pd.concat([last_sequence_from_train, test_df])
    test_data_scaled = scaler.transform(combined_for_test[config['feature_columns']])
    X_test, _ = create_multivariate_sequences(test_data_scaled, config['sequence_length'], config['target_column_index'])
    
    best_batch_size = model.history.params.get('batch_size', 32) # Heuristic to get a batch size
    test_ds = tf.data.Dataset.from_tensor_slices(X_test).batch(best_batch_size)
    predictions_scaled = model.predict(test_ds).flatten()

    dummy_preds = np.zeros((len(predictions_scaled), config['num_features']))
    dummy_preds[:, config['target_column_index']] = predictions_scaled
    predictions_unscaled = scaler.inverse_transform(dummy_preds)[:, config['target_column_index']]
    y_test_true_unscaled = test_df[config['target_column']].values

    rmse = np.sqrt(mean_squared_error(y_test_true_unscaled, predictions_unscaled))
    mae = mean_absolute_error(y_test_true_unscaled, predictions_unscaled)
    print(f"Out-of-Sample RMSE: {rmse:.4f}")
    print(f"Out-of-Sample MAE:  {mae:.4f}")

    plt.style.use('seaborn-v0_8-whitegrid')
    # Save plots with unique names
    plt.figure(figsize=(15, 7))
    plt.plot(test_df.index, y_test_true_unscaled, label='Actual Values', color='navy')
    plt.plot(test_df.index, predictions_unscaled, label='Predicted Values', color='crimson', alpha=0.8)
    plt.title(f"Model Predictions vs Actuals (Milestone: {session_suffix})", fontsize=16)
    plt.savefig(f"predictions_vs_actuals_{session_suffix}.png")
    plt.show()

# --- 4. OPTUNA OBJECTIVE FUNCTION ---
def objective(trial, strategy, config, train_df, validation_df, scaler):
    tf.keras.backend.clear_session()
    params = {
        'embed_dim': trial.suggest_categorical('embed_dim', [64, 128, 256]),
        'num_heads': trial.suggest_categorical('num_heads', [4, 8]),
        'num_blocks': trial.suggest_int('num_blocks', 2, 6),
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
        'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
        'ff_dim': trial.suggest_categorical('ff_dim', [128, 256, 512]),
        'batch_size_per_replica': trial.suggest_categorical('batch_size_per_replica', [32, 64, 128])
    }

    if params['embed_dim'] % params['num_heads'] != 0: raise optuna.exceptions.TrialPruned()

    scaled_train = scaler.transform(train_df[config['feature_columns']])
    scaled_val = scaler.transform(validation_df[config['feature_columns']])
    X_train, y_train = create_multivariate_sequences(scaled_train, config['sequence_length'], config['target_column_index'])
    X_val, y_val = create_multivariate_sequences(scaled_val, config['sequence_length'], config['target_column_index'])

    global_batch_size = params['batch_size_per_replica'] * strategy.num_replicas_in_sync
    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(global_batch_size).repeat().prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(global_batch_size).repeat().prefetch(tf.data.AUTOTUNE)
    steps_per_epoch = max(1, len(X_train) // global_batch_size)
    val_steps = max(1, len(X_val) // global_batch_size)

    with strategy.scope():
        model = build_transformer_model(params, input_shape=(config['sequence_length'], config['num_features']))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=params['learning_rate']), loss="mean_squared_error")
    
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=config['early_stopping_patience'], restore_best_weights=True)
    history = model.fit(train_ds, epochs=config['epochs'], validation_data=val_ds, steps_per_epoch=steps_per_epoch, validation_steps=val_steps, callbacks=[early_stopping], verbose=0)
    return min(history.history['val_loss'])

# --- 5. MAIN EXECUTION BLOCK ---
if __name__ == "__main__":
    # --- PERSISTENCE SETUP ---
    INPUT_DB_PATH = "/kaggle/input/optuna-transformer-study/study.db"
    OUTPUT_DB_PATH = "/kaggle/working/study.db"
    STUDY_NAME = "transformer_stock_prediction_persistent"

    if os.path.exists(INPUT_DB_PATH):
        print(f"Resuming study from existing database: {INPUT_DB_PATH}")
        shutil.copyfile(INPUT_DB_PATH, OUTPUT_DB_PATH)
        storage_name = f"sqlite:///{OUTPUT_DB_PATH}"
    else:
        print("Starting a new study. No existing database found.")
        storage_name = f"sqlite:///{OUTPUT_DB_PATH}"

    study = optuna.create_study(direction="minimize", study_name=STUDY_NAME, storage=storage_name, load_if_exists=True)

    # --- SETUP FOR THE SESSION ---
    strategy = get_strategy()
    df = pd.read_csv(os.path.join(CONFIG['kaggle_dataset_path'], CONFIG['train_val_file']), index_col='DATE', parse_dates=True)
    training_data_len = int(len(df) * CONFIG['train_split_ratio'])
    train_df = df.iloc[:training_data_len]
    validation_df = df.iloc[training_data_len:]
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_df[CONFIG['feature_columns']])
    objective_with_args = lambda trial: objective(trial, strategy, CONFIG, train_df, validation_df, scaler)

    # --- GUARANTEED EXECUTION WITH try...finally ---
    try:
        print(f"\n--- Starting/Resuming Optimization ---")
        print(f"Current number of trials in study: {len(study.trials)}")
        TIMEOUT_SECONDS = CONFIG['session_timeout_hours'] * 60 * 60
        study.optimize(objective_with_args, n_trials=10000, timeout=TIMEOUT_SECONDS)
    finally:
        print("\n--- Optimization Finished or Timed Out: Starting Post-Run Analysis ---")
        if not study.trials:
            print("No trials were completed in this session. Exiting.")
        else:
            current_trials = len(study.trials)
            print(f"Total trials in study now: {current_trials}")
            print(f"Database saved to: {OUTPUT_DB_PATH}")

            print("\n--- Visualizing and Saving Optimization Results ---")
            if optuna.visualization.is_available():
                fig = optuna.visualization.plot_optimization_history(study)
                fig.write_html(f"optuna_history_{current_trials}_trials.html")
                fig = optuna.visualization.plot_param_importances(study)
                fig.write_html(f"optuna_importances_{current_trials}_trials.html")

            print("\n--- Training and Evaluating Milestone Model ---")
            best_params = study.best_params
            print("Best parameters found so far:", best_params)
            
            with strategy.scope():
                milestone_model = build_transformer_model(best_params, input_shape=(CONFIG['sequence_length'], CONFIG['num_features']))
                milestone_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=best_params['learning_rate']), loss="mean_squared_error")
            
            # Re-create datasets with the best batch size to train the final model
            best_batch_size = best_params.get('batch_size_per_replica', 64)
            global_batch_size = best_batch_size * strategy.num_replicas_in_sync
            scaled_train_data = scaler.transform(train_df[CONFIG['feature_columns']])
            X_train, y_train = create_multivariate_sequences(scaled_train_data, CONFIG['sequence_length'], CONFIG['target_column_index'])
            train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(global_batch_size).prefetch(tf.data.AUTOTUNE)

            # Train the final model for this session
            milestone_model.fit(train_ds, epochs=80, verbose=1) # Train on training data for a fixed number of epochs
            
            evaluate_final_model(milestone_model, CONFIG, scaler, strategy, session_suffix=f"{current_trials}_trials")