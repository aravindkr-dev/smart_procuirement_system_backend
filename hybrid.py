import pandas as pd
import numpy as np
import os
import warnings
import datetime
from prophet.serialize import model_from_json
from tensorflow.keras.models import load_model  # Requires working TensorFlow
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings('ignore')

# --- Configuration (MUST match your training scripts) ---
FILE_PATH = 'agricultural_raw_material.csv'
PROPHET_MODEL_FILE = 'prophet_rubber_price_model.json'
LSTM_MODEL_FILE = 'lstm_residual_model.h5'
SCALER_FILE = 'residual_scaler.npy'
COST_COL = 'Rubber Price'
TIME_STEPS = 12  # Lookback sequence length for LSTM
FORECAST_MONTHS = 12


# --- End Configuration ---

def load_all_artifacts():
    """Loads Prophet, LSTM model, and the data scaler."""
    try:
        # Load Prophet Model
        with open(PROPHET_MODEL_FILE, 'r') as f:
            prophet_model = model_from_json(f.read())

        # Load LSTM Model (Requires fixed environment)
        lstm_model = load_model(LSTM_MODEL_FILE)

        # Load Scaler
        scaler_array = np.load(SCALER_FILE, allow_pickle=True)
        scaler = scaler_array[0]

        print("✅ All Models and Scaler Loaded Successfully.")
        return prophet_model, lstm_model, scaler

    except Exception as e:
        print(f"❌ CRITICAL ERROR during model loading or TF initialization: {e}")
        print("The LSTM component is disabled. Proceeding with Prophet base forecast only.")
        return None, None, None  # Signal failure


def get_historical_data():
    """Loads and cleans the historical data necessary for residual calculation."""
    df_history = pd.read_csv(FILE_PATH)
    df_history = df_history[['Month', COST_COL]].rename(columns={'Month': 'ds', COST_COL: 'y'})
    df_history['ds'] = pd.to_datetime(df_history['ds'], format='%b-%y')

    # Data cleaning for robustness
    if df_history['y'].dtype == object:
        df_history['y'] = df_history['y'].astype(str).str.replace(',', '', regex=False)
        df_history['y'] = pd.to_numeric(df_history['y'], errors='coerce')
    df_history.dropna(subset=['y'], inplace=True)
    return df_history


def predict_lstm_residual(prophet_model, lstm_model, scaler, historical_data):
    """
    Predicts the LSTM residual component for the next N months.
    This function contains the core logic for the LSTM prediction loop.
    """

    # 1. Calculate historical residuals based on Prophet's fit
    historical_forecast = prophet_model.predict(historical_data[['ds']])
    historical_data['residual'] = historical_data['y'].values - historical_forecast['yhat'].values

    residual_series = historical_data['residual'].values.reshape(-1, 1)
    scaled_residuals = scaler.transform(residual_series)

    # 2. Prepare the starting sequence (last 12 months of scaled residuals)
    current_sequence_scaled = scaled_residuals[-TIME_STEPS:]

    # 3. Iteratively predict N residuals (Walk-Forward Prediction)
    predicted_residuals_scaled = []

    for _ in range(FORECAST_MONTHS):
        # Reshape for LSTM input: [1, TIME_STEPS, 1]
        X_input = current_sequence_scaled.reshape(1, TIME_STEPS, 1)

        # Predict the next residual
        next_residual_scaled = lstm_model.predict(X_input, verbose=0)
        predicted_residuals_scaled.append(next_residual_scaled[0, 0])

        # Update the sequence by discarding the oldest value and adding the new prediction
        current_sequence_scaled = np.append(current_sequence_scaled[1:], next_residual_scaled, axis=0)

    # 4. Inverse transform the residuals back to original units
    predicted_residuals_scaled = np.array(predicted_residuals_scaled).reshape(-1, 1)
    predicted_residuals = scaler.inverse_transform(predicted_residuals_scaled)

    return predicted_residuals.flatten()


def run_hybrid_forecast():
    """Executes the full hybrid forecast pipeline."""

    # Load all models (will try to load LSTM, but may return None if the environment crashes)
    prophet_model, lstm_model, scaler = load_all_artifacts()
    df_history = get_historical_data()

    if prophet_model is None:
        return

    # --- Step 1: Prophet Base Forecast (Trend + Seasonality) ---
    future_dates = prophet_model.make_future_dataframe(periods=FORECAST_MONTHS, freq='MS', include_history=False)
    prophet_forecast = prophet_model.predict(future_dates)

    prophet_yhat = prophet_forecast['yhat'].values
    prophet_yhat_lower = prophet_forecast['yhat_lower'].values
    prophet_yhat_upper = prophet_forecast['yhat_upper'].values

    # --- Step 2: Error Correction (LSTM or Fallback) ---
    if lstm_model is not None:
        # A. Use Active LSTM Prediction (Desired output)
        lstm_residuals = predict_lstm_residual(prophet_model, lstm_model, scaler, df_history.copy())
    else:
        # B. Use Simple Fallback Correction (If LSTM failed to load)
        print("\n[WARNING] Using Fallback Correction (Mean Historical Residual) due to environment failure.")

        # Calculate the mean historical residual error (simple stabilization)
        historical_pred = prophet_model.predict(df_history[['ds']])
        mean_residual = (df_history['y'].values - historical_pred['yhat'].values).mean()

        # Apply constant mean correction
        lstm_residuals = np.full(FORECAST_MONTHS, mean_residual)

    # --- Step 3: Combine Results ---
    final_yhat = prophet_yhat + lstm_residuals

    final_df = future_dates.copy()
    final_df['Hybrid_Yhat'] = final_yhat

    # Adjusted bounds account for the uncertainty plus the systematic residual correction
    final_df['Adjusted_Lower'] = prophet_yhat_lower + lstm_residuals
    final_df['Adjusted_Upper'] = prophet_yhat_upper + lstm_residuals

    # --- Step 4: Display Final Output ---
    print("\n" + "=" * 70)
    print(f"FINAL HYBRID FORECAST ({'Active LSTM' if lstm_model is not None else 'Stable Fallback'}) - {COST_COL}")
    print("=" * 70)
    print(final_df[['ds', 'Hybrid_Yhat', 'Adjusted_Lower', 'Adjusted_Upper']].to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    run_hybrid_forecast()
