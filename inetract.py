import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json, model_from_json
import matplotlib.pyplot as plt
import warnings
import os
import datetime

warnings.filterwarnings('ignore')

# --- Configuration (Example set to Copra Price for demonstration) ---
FILE_PATH = 'agricultural_raw_material.csv'
DATE_COL = 'Month'
COST_COL = 'Fine wool Price'  # Target material
MODEL_FILENAME = 'prophet_copra_price_model.json'
FORECAST_PERIODS = 12


# --- End Configuration ---


def run_forecasting_pipeline():
    """Performs data preparation, training, forecasting, and saves the model."""

    print(f"1. Loading and Preparing Data for: {COST_COL}...")
    try:
        df = pd.read_csv(FILE_PATH)
    except FileNotFoundError:
        print(f"ERROR: File '{FILE_PATH}' not found. Please place it in the same directory.")
        return

    # Select and rename columns: 'Month' -> 'ds' and 'COST_COL' -> 'y'
    df_prophet = df[[DATE_COL, COST_COL]].rename(columns={DATE_COL: 'ds', COST_COL: 'y'})

    # Convert the 'ds' column to datetime, assuming 'Mon-YY' format
    df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], format='%b-%y')

    # >>>>>>>>>>>>>>>>>>>> FIX IS HERE <<<<<<<<<<<<<<<<<<<<
    # 1. Convert the 'y' column to string type to use .str accessor
    df_prophet['y'] = df_prophet['y'].astype(str)

    # 2. Remove commas (',') which are causing the ValueError
    df_prophet['y'] = df_prophet['y'].str.replace(',', '', regex=False)

    # 3. Handle remaining non-numeric values (like NaNs which are now 'nan')
    #    Prophet's .fit() method will convert the 'y' column to numeric later.
    #    For now, we drop explicit missing values just in case.
    df_prophet.replace('nan', pd.NA, inplace=True)
    df_prophet.dropna(subset=['y'], inplace=True)
    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

    print(f"Data prepared. Training on {len(df_prophet)} historical data points.")

    # --- 2. Model Training ---
    print("\n2. Training the Prophet Model...")

    # Prophet handles the final conversion to numeric inside .fit()
    model = Prophet(
        yearly_seasonality=True,
        seasonality_mode='multiplicative'
    )
    # The error occurred here, but with the cleaning step, it should now work.
    model.fit(df_prophet)
    print("Model training complete.")

    # ... (Rest of the script continues for Forecasting, Saving, and Plotting) ...
    # This part remains the same, assuming the error is resolved.

    # --- 3. Forecasting ---
    print(f"\n3. Generating Future Dates and Forecast for {FORECAST_PERIODS} months...")
    future = model.make_future_dataframe(periods=FORECAST_PERIODS, freq='MS')
    forecast = model.predict(future)

    print(f"\n--- NEW FORECAST RESULTS for {COST_COL} ---")
    print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(FORECAST_PERIODS).to_string(index=False))
    print("------------------------------------------")

    # --- 4. Saving the Model ---
    print(f"\n4. Saving the Model to {MODEL_FILENAME}...")
    try:
        with open(MODEL_FILENAME, 'w') as f:
            f.write(model_to_json(model))
        print(f"✅ Model successfully saved to {MODEL_FILENAME}.")
    except Exception as e:
        print(f"❌ ERROR saving model: {e}")

    # --- 5. Visualization ---
    try:
        print("\n5. Generating and saving plots...")
        plot_name = COST_COL.replace(" ", "_")

        fig1 = model.plot(forecast)
        fig1.suptitle(f'{COST_COL} Forecast', fontsize=16)
        plt.savefig(f'{plot_name}_forecast_plot.png')

        fig2 = model.plot_components(forecast)
        fig2.suptitle(f'{COST_COL} Forecast Components', fontsize=16)
        plt.savefig(f'{plot_name}_components_plot.png')

        print(f"Plots saved with prefix '{plot_name}'.")
    except Exception as e:
        print(f"\nPlotting failed. Error: {e}")


# --- Main Execution Block ---
if __name__ == "__main__":
    run_forecasting_pipeline()