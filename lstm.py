import pandas as pd
import numpy as np
import os
import warnings
from prophet.serialize import model_from_json
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, save_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# Suppress minor warnings
warnings.filterwarnings('ignore')

# --- Configuration (Must match your environment) ---
FILE_PATH = 'agricultural_raw_material.csv'
PROPHET_MODEL_FILE = 'prophet_rubber_price_model.json'
COST_COL = 'Rubber Price'
TIME_STEPS = 12  # Lookback sequence length (1 year of monthly data)
EPOCHS = 80
BATCH_SIZE = 32

# Output files
LSTM_MODEL_FILE = 'lstm_residual_model.h5'
SCALER_FILE = 'residual_scaler.npy'


# --- End Configuration ---

def create_sequences(data, time_steps):
    """Converts the time series data into sequences for LSTM training."""
    X, y = [], []
    for i in range(len(data) - time_steps):
        # Current and past time steps (X)
        X.append(data[i:(i + time_steps), 0])
        # Next time step (y)
        y.append(data[i + time_steps, 0])
    return np.array(X), np.array(y)


def calculate_residuals(file_path, model_filename, cost_col):
    """Loads Prophet model and calculates the historical residual series."""
    if not os.path.exists(model_filename):
        raise FileNotFoundError(f"Prophet model '{model_filename}' not found. Run the initial training script first.")

    try:
        with open(model_filename, 'r') as f:
            prophet_model = model_from_json(f.read())
    except Exception as e:
        raise RuntimeError(f"Error loading Prophet model: {e}")

    df = pd.read_csv(file_path)
    df_prophet = df[['Month', cost_col]].rename(columns={'Month': 'ds', cost_col: 'y'})
    df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], format='%b-%y')

    # Data Cleaning (same logic as before to handle commas)
    if df_prophet['y'].dtype == object:
        df_prophet['y'] = df_prophet['y'].astype(str).str.replace(',', '', regex=False)
        df_prophet['y'] = pd.to_numeric(df_prophet['y'], errors='coerce')
    df_prophet.dropna(subset=['y'], inplace=True)

    # Predict historical values with Prophet
    historical_forecast = prophet_model.predict(df_prophet[['ds']])

    # Calculate Residual: Actual Price - Prophet's Fitted Price
    residual_series = df_prophet['y'].values - historical_forecast['yhat'].values

    return residual_series.reshape(-1, 1), df_prophet['ds'].values


def train_lstm_model():
    """Main function to perform scaling, sequence creation, and LSTM training."""
    print("1. Calculating residuals using Prophet model...")
    try:
        residuals, dates = calculate_residuals(FILE_PATH, PROPHET_MODEL_FILE, COST_COL)
    except Exception as e:
        print(f"\nFATAL: Failed to get residual data. {e}")
        return

    print("2. Preprocessing and scaling residual data...")
    # Initialize Scaler
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_residuals = scaler.fit_transform(residuals)

    # Save the scaler (ESSENTIAL for inverse transformation later)
    np.save(SCALER_FILE, np.array([scaler], dtype=object))

    # Create sequences for LSTM
    X, y = create_sequences(scaled_residuals, TIME_STEPS)

    # Reshape X for LSTM input: [samples, time_steps, features]
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    # Split data (using last year's data for validation)
    train_size = int(len(X) * 0.8)
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    print(f"Dataset size: {len(residuals)} points. Training size: {len(X_train)} samples.")
    print(f"LSTM input shape: {X.shape}")

    print("\n3. Defining and training LSTM model...")

    # Define the LSTM Architecture
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))  # Output layer predicts one next residual value

    # Compile the model
    model.compile(optimizer='adam', loss='mean_squared_error')

    # Define early stopping to prevent overfitting
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    # Train the model
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping],
        verbose=1
    )

    print("\n4. Saving the trained model...")
    # Save the final trained model
    save_model(model, LSTM_MODEL_FILE)

    print("====================================================")
    print("✅ LSTM Training Complete!")
    print(f"Model saved to: {LSTM_MODEL_FILE}")
    print(f"Scaler saved to: {SCALER_FILE}")
    print("====================================================")

    # Optional: Plot training history
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('LSTM Model Loss History')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.savefig('lstm_training_loss.png')
    plt.show()


if __name__ == "__main__":
    train_lstm_model()
