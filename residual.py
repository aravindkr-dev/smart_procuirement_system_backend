import pandas as pd
from prophet.serialize import model_from_json
import numpy as np

# --- Configuration (Must match your saved files) ---
FILE_PATH = 'agricultural_raw_material.csv'
DATE_COL = 'Month'
COST_COL = 'Rubber Price'
MODEL_FILENAME = 'prophet_rubber_price_model.json'


# --- End Configuration ---

def calculate_prophet_residuals(file_path, date_col, cost_col, model_filename):
    """
    Loads historical data, loads the fitted Prophet model,
    calculates the historical fit residuals, and returns the residual series.
    """

    # 1. Load Data
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return None

    # Prepare DataFrame for Prophet (ds and y)
    df_prophet = df[[date_col, cost_col]].rename(columns={date_col: 'ds', cost_col: 'y'})
    df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], format='%b-%y')

    # Data Cleaning (Removing commas for robustness)
    if df_prophet['y'].dtype == object:
        df_prophet['y'] = df_prophet['y'].astype(str).str.replace(',', '', regex=False)
        df_prophet['y'] = pd.to_numeric(df_prophet['y'], errors='coerce')

    df_prophet.dropna(subset=['y'], inplace=True)

    # 2. Load Fitted Prophet Model
    try:
        with open(model_filename, 'r') as f:
            m = model_from_json(f.read())
        print(f"Prophet model '{model_filename}' loaded successfully.")
    except Exception as e:
        print(f"Error loading model {model_filename}: {e}")
        print("Please ensure the Prophet model was saved correctly.")
        return None

    # 3. Predict Historical Values (Fitted Values)
    # We use the historical 'ds' column to get the model's estimate for the history
    historical_forecast = m.predict(df_prophet[['ds']])

    # 4. Calculate the Residual Series (The "Residual Function")
    # Residual = Actual Price (Y) - Prophet's Fitted Price (Yhat)
    residual_df = df_prophet.merge(
        historical_forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']],
        on='ds',
        how='inner'
    )

    # Calculate the residual: the difference between the actual value and Prophet's trend/seasonality estimate
    residual_df['residual'] = residual_df['y'] - residual_df['yhat']

    # Optional: Save the residuals for inspection
    residual_df[['ds', 'residual']].to_csv('prophet_residuals_for_lstm.csv', index=False)

    print("\nResiduals calculated and saved to 'prophet_residuals_for_lstm.csv'.")
    return residual_df[['ds', 'residual']]


# --- Execute the Residual Calculation ---
if __name__ == "__main__":
    # Call the main function
    residuals = calculate_prophet_residuals(FILE_PATH, DATE_COL, COST_COL, MODEL_FILENAME)

    if residuals is not None:
        print("\nFirst 5 Residual Values (The Time Series for LSTM):")
        print(residuals.head())