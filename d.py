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
# FIX: Ensure this file is in the same directory as the Python script.
# If not, use the full absolute path, e.g.:
# FILE_PATH = 'C:/Users/YourName/Data/Capacity_Utilisation_in_Crude_Steel_Production_0.csv'
FILE_PATH = 'Capacity_Utilisation_in_Crude_Steel_Production_0.csv'
DATE_COL = 'Year'  # Placeholder for the new melted column name
# Default values, overwritten by user input:
COST_COL = 'Capacity Utilisation by Public Sector (in %)'  # Default series
PROPHET_MODEL_FILE = 'prophet_steel_model.json'
LSTM_MODEL_FILE = 'lstm_steel_model.h5'
SCALER_FILE = 'scaler_steel.npy'
TIME_STEPS = 2  # Adjusted for ANNUAL data (2 years lookback)
EPOCHS = 80
BATCH_SIZE = 1  # Must be 1 for very small datasets
FORECAST_PERIODS = 5  # Forecasting 5 years into the future (Annual periods)


# --- End Configuration ---

# --- Helper Functions ---

def transform_steel_data(file_path, cost_column_name):
    """Loads, cleans, and converts WIDE fiscal-year data to LONG format for Prophet."""
    # 1. Load the data and rename the first column
    df = pd.read_csv(file_path)
    df.rename(columns={df.columns[0]: 'Series'}, inplace=True)

    # 2. Melt the DataFrame from Wide (Years as columns) to Long (Years as rows)
    df_long = df.melt(
        id_vars='Series',
        var_name='ds_raw',
        value_name='y_raw'
    )

    # 3. Filter for the selected series
    df_series = df_long[df_long['Series'] == cost_column_name].copy()

    # 4. Date Conversion (Fiscal Year 'YYYY-YY' to Datetime)
    # e.g., '2013-14' -> '2014' (end year) -> '2014-04-01' (start of the fiscal year)
    df_series['year_end'] = df_series['ds_raw'].str.split('-').str[1].astype(int)
    df_series['year_end'] = df_series['year_end'].apply(lambda x: 2000 + x if x < 50 else 1900 + x)
    df_series['ds'] = pd.to_datetime(df_series['year_end'].astype(str) + '-04-01')

    # 5. Clean and Convert 'y' (value) column
    df_series.rename(columns={'y_raw': 'y'}, inplace=True)

    df_series['y'] = df_series['y'].astype(str).str.replace(',', '', regex=False)
    # Errors='coerce' converts non-numeric strings (like '-' or '..') to NaN
    df_series['y'] = pd.to_numeric(df_series['y'], errors='coerce')

    # Final cleanup and selection
    df_prophet = df_series[['ds', 'y']].sort_values('ds').dropna()

    return df_prophet


def load_data_and_clean(cost_column_name):
    """Router function to handle the new dataset format."""
    return transform_steel_data(FILE_PATH, cost_column_name)


def create_sequences(data, time_steps):
    """Converts the time series data into sequences for LSTM training."""
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:(i + time_steps), 0])
        y.append(data[i + time_steps, 0])
    return np.array(X), np.array(y)


def get_material_selection():
    """Asks the user to select a material price column (Series)."""
    try:
        df_temp = pd.read_csv(FILE_PATH)
    except FileNotFoundError:
        print(f"Error: Data file '{FILE_PATH}' not found.")
        return None

    # Get unique series names from the first column of the new CSV
    series_cols = df_temp.iloc[:, 0].unique().tolist()

    if not series_cols:
        print("Error: No valid series descriptions found in the dataset.")
        return None

    print("\n=======================================================")
    print("  CRUDE STEEL FORECASTING: SELECT TARGET SERIES")
    print("=======================================================")
    for i, col in enumerate(series_cols):
        print(f"  {i + 1}: {col}")
    print("=======================================================")

    while True:
        try:
            choice = input(f"Enter the number (1-{len(series_cols)}) to select the series: ")
            choice_index = int(choice) - 1
            if 0 <= choice_index < len(series_cols):
                selected_col = series_cols[choice_index]
                # Dynamically set filenames based on the selection
                base_name = selected_col.replace(" ", "_").replace("(", "").replace(")", "").replace("%", "")
                global COST_COL, PROPHET_MODEL_FILE, LSTM_MODEL_FILE, SCALER_FILE

                COST_COL = selected_col
                PROPHET_MODEL_FILE = f'prophet_{base_name}_model.json'
                LSTM_MODEL_FILE = f'lstm_{base_name}_model.h5'
                SCALER_FILE = f'scaler_{base_name}.npy'

                print(f"Selected: {COST_COL}")

                # Check for insufficient data (Data points are annual, so there are only 6 points)
                df_check = load_data_and_clean(selected_col)
                if len(df_check) < TIME_STEPS + 1:
                    print(f"\nWarning: The selected series only has {len(df_check)} data points.")
                    print(f"Training with TIME_STEPS={TIME_STEPS} is highly unstable.")

                return selected_col
            else:
                print("Invalid number. Please try again.")
        except ValueError:
            print("Invalid input. Please enter a number.")
        except Exception as e:
            print(f"An error occurred during selection: {e}")
            return None


# --- Stage 1: Prophet Training/Loading ---

def load_or_train_prophet(df_prophet):
    """Loads Prophet if file exists, otherwise trains and saves it."""
    if os.path.exists(PROPHET_MODEL_FILE):
        print(f"1. ✅ Loading existing Prophet model for {COST_COL}...")
        with open(PROPHET_MODEL_FILE, 'r') as f:
            model = model_from_json(f.read())
    else:
        print(f"1. ⚙️ Training Prophet model for {COST_COL} (File not found)...")
        # NOTE: Annual data usually has NO seasonality, so we disable it
        model = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False,
                        seasonality_mode='additive')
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
            # We use load_model and need the environment to be clean (NumPy fix)
            lstm_model = load_model(LSTM_MODEL_FILE)
            scaler_array = np.load(SCALER_FILE, allow_pickle=True)
            scaler = scaler_array[0]
            print(f"   Loaded: {LSTM_MODEL_FILE} and {SCALER_FILE}")
            return lstm_model, scaler
        except Exception as e:
            # Catch file corruption or TF version issues
            print(f"   ❌ Failed to load existing LSTM model (Error: {e}). Retraining...")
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

    # Since the dataset is extremely small (6 annual points), use all data for training (no separate validation set)
    X, y = create_sequences(scaled_residuals, TIME_STEPS)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    # Split for validation (required by EarlyStopping, but small size makes it unstable)
    # Using a 2-point validation set for technical viability (Total points: 6 -> 4 sequences)
    train_size = int(len(X) * 0.5) if len(X) >= 4 else len(X)
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    print(f"   Dataset size: {len(df_prophet)} points. LSTM training samples: {len(X_train)}.")

    # Define and Train LSTM Model (Simplified architecture for tiny dataset)
    model = Sequential()
    model.add(LSTM(units=10, input_shape=(X_train.shape[1], 1)))  # Simplified unit count
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    early_stopping = EarlyStopping(monitor='val_loss', patience=5,
                                   restore_best_weights=True)  # Reduced patience for tiny data

    # NOTE: Training on this small amount of data will be highly unstable!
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
    future_dates = prophet_model.make_future_dataframe(periods=FORECAST_PERIODS,
                                                       freq='YS')  # Changed to YEAR START frequency
    prophet_forecast = prophet_model.predict(future_dates)

    prophet_yhat = prophet_forecast['yhat'].values
    prophet_yhat_lower = prophet_forecast['yhat_lower'].values
    prophet_yhat_upper = prophet_forecast['yhat_upper'].values

    # LSTM Correction
    lstm_residuals = predict_lstm_residual(prophet_model, lstm_model, scaler, df_prophet)

    # Combine Results
    final_yhat = prophet_yhat[-FORECAST_PERIODS:] + lstm_residuals

    final_df = future_dates.copy().iloc[-FORECAST_PERIODS:]
    final_df['Hybrid_Yhat'] = final_yhat
    final_df['Adjusted_Lower'] = prophet_yhat_lower[-FORECAST_PERIODS:] + lstm_residuals
    final_df['Adjusted_Upper'] = prophet_yhat_upper[-FORECAST_PERIODS:] + lstm_residuals

    # Display Final Output
    print("\n" + "=" * 70)
    print(f"FINAL PERSISTENT HYBRID FORECAST - {COST_COL} (ANNUAL)")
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
             label='Historical Price', color='#333333', linewidth=2, marker='o')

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
    plt.xlabel('Fiscal Year Start Date', fontsize=12)
    plt.ylabel(f'Value (in % or k Tonnes)', fontsize=12)

    # Add a marker where the forecast begins
    forecast_start_date = plot_data_forecast['ds'].iloc[0]
    plt.axvline(x=forecast_start_date, color='red', linestyle=':', label='Forecast Start')

    plt.legend(loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    # 7. Save and Show
    plot_filename = f'hybrid_forecast_graph_{COST_COL.replace(" ", "_").replace("(", "").replace(")", "").replace("%", "")}.png'
    plt.savefig(plot_filename)
    print(f"\n[GRAPH SAVED] Plot saved as {plot_filename}")
    plt.show()


if __name__ == "__main__":
    run_integrated_pipeline()
