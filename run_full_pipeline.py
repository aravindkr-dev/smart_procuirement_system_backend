import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt
from prophet import Prophet
from prophet.serialize import model_to_json, model_from_json
from tensorflow.keras.models import Sequential, save_model, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
import os

warnings.filterwarnings('ignore')

# --- Configuration (Dynamic values will be overwritten) ---
FILE_PATH = 'agricultural_raw_material.csv'
DATE_COL = 'Month'
# Default values, overwritten by user input:
COST_COL = 'Rubber Price'
PROPHET_MODEL_FILE = 'prophet_rubber_price_model.json'
LSTM_MODEL_FILE = 'lstm_residual_model.h5'
SCALER_FILE = 'residual_scaler.npy'
TIME_STEPS = 12
EPOCHS = 80
BATCH_SIZE = 32
FORECAST_PERIODS = 12


# --- End Configuration ---

# --- Helper Functions ---

def load_data_and_clean(cost_column_name):
    """Loads, cleans, and converts data for Prophet and Residual calculation."""
    df = pd.read_csv(FILE_PATH)

    # Check if the requested column exists
    if cost_column_name not in df.columns:
        raise ValueError(f"Column '{cost_column_name}' not found in {FILE_PATH}.")

    df_prophet = df[[DATE_COL, cost_column_name]].rename(columns={DATE_COL: 'ds', cost_column_name: 'y'})
    df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], format='%b-%y')

    # Data cleaning (handling commas and NaNs)
    if df_prophet['y'].dtype == object:
        df_prophet['y'] = df_prophet['y'].astype(str).str.replace(',', '', regex=False)
        df_prophet['y'] = pd.to_numeric(df_prophet['y'], errors='coerce')
    df_prophet.dropna(subset=['y'], inplace=True)
    return df_prophet


def create_sequences(data, time_steps):
    """Converts the time series data into sequences for LSTM training."""
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:(i + time_steps), 0])
        y.append(data[i + time_steps, 0])
    return np.array(X), np.array(y)


def get_material_selection():
    """Asks the user to select a material price column."""
    try:
        df_temp = pd.read_csv(FILE_PATH)
    except FileNotFoundError:
        print(f"Error: Data file '{FILE_PATH}' not found.")
        return None

    # Identify columns likely containing price data (exclude the first 'Month' and all '% Change' columns)
    price_cols = [col for col in df_temp.columns if 'Price' in col and not '% Change' in col]

    if not price_cols:
        print("Error: No valid price columns found in the dataset.")
        return None

    print("\n=======================================================")
    print("  RAW MATERIALS FORECASTING: SELECT TARGET")
    print("=======================================================")
    for i, col in enumerate(price_cols):
        print(f"  {i + 1}: {col}")
    print("=======================================================")

    while True:
        try:
            choice = input(f"Enter the number (1-{len(price_cols)}) to select the material: ")
            choice_index = int(choice) - 1
            if 0 <= choice_index < len(price_cols):
                selected_col = price_cols[choice_index]
                # Dynamically set filenames based on the selection
                base_name = selected_col.replace(" ", "_")
                global COST_COL, PROPHET_MODEL_FILE, LSTM_MODEL_FILE, SCALER_FILE

                COST_COL = selected_col
                PROPHET_MODEL_FILE = f'prophet_{base_name}_model.json'
                LSTM_MODEL_FILE = f'lstm_{base_name}_model.h5'
                SCALER_FILE = f'scaler_{base_name}.npy'

                print(f"Selected: {COST_COL}")
                return selected_col
            else:
                print("Invalid number. Please try again.")
        except ValueError:
            print("Invalid input. Please enter a number.")


# --- Stage 1: Prophet Training/Loading ---

def load_or_train_prophet(df_prophet):
    """Loads Prophet if file exists, otherwise trains and saves it."""
    if os.path.exists(PROPHET_MODEL_FILE):
        print(f"1. ✅ Loading existing Prophet model for {COST_COL}...")
        with open(PROPHET_MODEL_FILE, 'r') as f:
            model = model_from_json(f.read())
    else:
        print(f"1. ⚙️ Training Prophet model for {COST_COL} (File not found)...")
        model = Prophet(yearly_seasonality=True, seasonality_mode='multiplicative')
        model.fit(df_prophet)
        with open(PROPHET_MODEL_FILE, 'w') as f:
            f.write(model_to_json(model))
        print(f"   Model saved to {PROPHET_MODEL_FILE}")
    return model


# --- Stage 2 & 3: Residuals and LSTM Training/Loading ---

def load_or_train_lstm(prophet_model, df_prophet):
    """Loads LSTM/Scaler if files exist, otherwise trains and saves them."""

    # Check if all 3 LSTM artifacts exist
    if os.path.exists(LSTM_MODEL_FILE) and os.path.exists(SCALER_FILE):
        print("2. ✅ Loading existing LSTM model and scaler...")
        try:
            lstm_model = load_model(LSTM_MODEL_FILE)
            scaler_array = np.load(SCALER_FILE, allow_pickle=True)
            scaler = scaler_array[0]
            print(f"   Loaded: {LSTM_MODEL_FILE} and {SCALER_FILE}")
            return lstm_model, scaler
        except Exception as e:
            # Catch file corruption or TF version issues
            print(f"   ❌ Failed to load existing LSTM model (Error: {e}). Retraining...")
            # Note: We skip deleting files here to allow the user to manually fix the environment later
            pass  # Fall through to training block

    # --- Training Block ---
    print("2. ⚙️ Training LSTM model (File not found)...")

    # Calculate Residuals (Must happen every time we train/retrain)
    historical_forecast = prophet_model.predict(df_prophet[['ds']])
    residual_series = df_prophet['y'].values - historical_forecast['yhat'].values
    residuals = residual_series.reshape(-1, 1)

    # Scale and Prepare Data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_residuals = scaler.fit_transform(residuals)
    np.save(SCALER_FILE, np.array([scaler], dtype=object))
    X, y = create_sequences(scaled_residuals, TIME_STEPS)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    train_size = int(len(X) * 0.8)
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    # Define and Train LSTM Model
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
              validation_data=(X_val, y_val), callbacks=[early_stopping], verbose=0)

    save_model(model, LSTM_MODEL_FILE)
    print(f"   LSTM Model trained and saved to {LSTM_MODEL_FILE}")

    return model, scaler


# --- Stage 4: Hybrid Forecast Execution ---

def predict_lstm_residual(prophet_model, lstm_model, scaler, df_prophet):
    """Predicts the LSTM residual component for the next N months."""

    # Calculate historical residuals needed for the starting sequence
    historical_forecast = prophet_model.predict(df_prophet[['ds']])
    residual_series = df_prophet['y'].values - historical_forecast['yhat'].values
    residual_series = residual_series.reshape(-1, 1)

    # Scale and prepare the last sequence
    scaled_residuals = scaler.transform(residual_series)
    current_sequence_scaled = scaled_residuals[-TIME_STEPS:]

    # Iteratively predict N residuals (Walk-Forward Prediction)
    predicted_residuals_scaled = []

    for _ in range(FORECAST_PERIODS):
        X_input = current_sequence_scaled.reshape(1, TIME_STEPS, 1)
        # Predict the next residual
        next_residual_scaled = lstm_model.predict(X_input, verbose=0)
        predicted_residuals_scaled.append(next_residual_scaled[0, 0])

        # Update the sequence by discarding the oldest value and adding the new prediction
        current_sequence_scaled = np.append(current_sequence_scaled[1:], next_residual_scaled, axis=0)

    # Inverse transform the residuals back to original units
    predicted_residuals_scaled = np.array(predicted_residuals_scaled).reshape(-1, 1)
    predicted_residuals = scaler.inverse_transform(predicted_residuals_scaled)

    return predicted_residuals.flatten()


def run_integrated_pipeline():
    """Chains all steps, prioritizing loading over training."""

    # Ask user for target material
    selected_material = get_material_selection()
    if selected_material is None:
        return

    # 0. Load and Clean Data (Done once)
    df_prophet = load_data_and_clean(selected_material)

    # 1. Prophet Model (Load or Train)
    prophet_model = load_or_train_prophet(df_prophet)

    # 2/3. LSTM Model and Scaler (Load or Train)
    lstm_model, scaler = load_or_train_lstm(prophet_model, df_prophet)

    if lstm_model is None:
        print("\n❌ CRITICAL FAILURE: Cannot generate hybrid forecast without a working LSTM model.")
        return

    # 4. Hybrid Forecast Execution
    print("\n3. 🚀 Running Final Hybrid Forecast...")

    # Prophet Base Forecast
    future_dates = prophet_model.make_future_dataframe(periods=FORECAST_PERIODS, freq='MS', include_history=False)
    prophet_forecast = prophet_model.predict(future_dates)

    prophet_yhat = prophet_forecast['yhat'].values
    prophet_yhat_lower = prophet_forecast['yhat_lower'].values
    prophet_yhat_upper = prophet_forecast['yhat_upper'].values

    # LSTM Correction
    lstm_residuals = predict_lstm_residual(prophet_model, lstm_model, scaler, df_prophet)

    # Combine Results
    final_yhat = prophet_yhat + lstm_residuals
    final_df = future_dates.copy()
    final_df['Hybrid_Yhat'] = final_yhat
    final_df['Adjusted_Lower'] = prophet_yhat_lower + lstm_residuals
    final_df['Adjusted_Upper'] = prophet_yhat_upper + lstm_residuals

    # Display Final Output
    print("\n" + "=" * 70)
    print(f"FINAL PERSISTENT HYBRID FORECAST - {COST_COL}")
    print("=" * 70)
    print(final_df[['ds', 'Hybrid_Yhat', 'Adjusted_Lower', 'Adjusted_Upper']].to_string(index=False))
    print("=" * 70)

    # --- New Plotting Section ---

    # 0. Get Historical Data for plotting context
    df_historical_for_plot = load_data_and_clean(COST_COL)

    # 1. Prepare dataframes for plotting
    plot_data_history = df_historical_for_plot.rename(columns={'y': 'Historical Price'})
    plot_data_forecast = final_df.rename(columns={'Hybrid_Yhat': 'Forecast Price'})

    # 2. Create the Figure
    plt.figure(figsize=(14, 7))
    plt.style.use('seaborn-v0_8-whitegrid')

    # 3. Plot Historical Price (Black Dots)
    plt.plot(plot_data_history['ds'], plot_data_history['Historical Price'],
             label='Historical Price', color='#333333', linewidth=2)

    # 4. Plot Hybrid Forecast (Blue Line)
    plt.plot(plot_data_forecast['ds'], plot_data_forecast['Forecast Price'],
             label='Hybrid Forecast (Prophet + LSTM)', color='#1f77b4', linewidth=2.5, linestyle='--')

    # 5. Plot Uncertainty Bounds (Shaded Area)
    plt.fill_between(plot_data_forecast['ds'],
                     plot_data_forecast['Adjusted_Lower'],
                     plot_data_forecast['Adjusted_Upper'],
                     color='#1f77b4', alpha=0.2,
                     label='80% Confidence Interval')

    # 6. Add Titles and Labels
    plt.title(f'Historical and Forecasted Price for {COST_COL}', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel(f'Price ({COST_COL.split()[0]} Units)', fontsize=12)

    # Add a marker where the forecast begins
    forecast_start_date = plot_data_forecast['ds'].iloc[0]
    plt.axvline(x=forecast_start_date, color='red', linestyle=':', label='Forecast Start')

    plt.legend(loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    # 7. Save and Show
    plot_filename = f'hybrid_forecast_graph_{COST_COL.replace(" ", "_")}.png'
    plt.savefig(plot_filename)
    print(f"\n[GRAPH SAVED] Plot saved as {plot_filename}")
    plt.show()


if __name__ == "__main__":
    run_integrated_pipeline()
