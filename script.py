import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json, model_from_json
import matplotlib.pyplot as plt
import warnings

# Suppress Prophet warnings (optional, for cleaner output)
warnings.filterwarnings('ignore')

# --- Configuration ---
FILE_PATH = 'agricultural_raw_material.csv'
DATE_COL = 'Month'  # Your actual date column
COST_COL = 'Rubber Price'  # Your actual target price column
FORECAST_PERIODS = 12  # Number of months to forecast
MODEL_FILENAME = 'prophet_rubber_price_model.json'
# --- End Configuration ---


# --- 1. Data Loading and Preparation (Confirmed Correct in Previous Step) ---
print("1. Loading and Preparing Data...")
df = pd.read_csv(FILE_PATH)

# Select and rename columns: 'Month' -> 'ds' and 'Rubber Price' -> 'y'
df_prophet = df[[DATE_COL, COST_COL]].rename(columns={DATE_COL: 'ds', COST_COL: 'y'})

# Convert the 'ds' column to datetime.
# The format is 'Mon-YY' (e.g., Apr-90), so we use '%b-%y'.
df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], format='%b-%y')

# Drop any rows where the target value is missing
df_prophet.dropna(subset=['y'], inplace=True)

print(f"Data prepared. Training on {len(df_prophet)} historical data points.")

# --- 2. Model Training ---
print("\n2. Training the Prophet Model...")

# Initialize Prophet model. Multiplicative seasonality is often suitable for commodity prices.
model = Prophet(
    yearly_seasonality=True,
    seasonality_mode='multiplicative'
)

# Fit the model
model.fit(df_prophet)
print("Model training complete.")

# --- 3. Forecasting ---
print(f"\n3. Generating Future Dates and Forecast for {FORECAST_PERIODS} months...")

# Create a DataFrame for future dates (monthly start frequency 'MS')
future = model.make_future_dataframe(periods=FORECAST_PERIODS, freq='MS')

# Make predictions
forecast = model.predict(future)

# Display the forecast (predicted values)
print("Forecast Results (Predicted values for next 12 months):")
print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(FORECAST_PERIODS))

# --- 4. Saving the Model (Required Step) ---
print(f"\n4. Saving the Model to {MODEL_FILENAME}...")

# Prophet recommends saving using JSON serialization
with open(MODEL_FILENAME, 'w') as f:
    f.write(model_to_json(model))

print(f"Model successfully saved to {MODEL_FILENAME}.")

# --- 5. Loading the Model (Demonstration) ---
print(f"\n5. Loading the Model from {MODEL_FILENAME} for future use...")

# Load the model back into a Python object
with open(MODEL_FILENAME, 'r') as f:
    loaded_model = model_from_json(f.read())

print("Model successfully loaded and ready for new predictions.")

# --- 6. Visualization ---
# Save plots to your working directory
try:
    print("\n6. Generating and saving plots...")

    # Plot of the full forecast
    fig1 = model.plot(forecast)
    fig1.suptitle(f'{COST_COL} Forecast', fontsize=16)
    plt.savefig('full_forecast_plot.png')

    # Plot of the trend and seasonality components
    fig2 = model.plot_components(forecast)
    fig2.suptitle('Forecast Components', fontsize=16)
    plt.savefig('forecast_components_plot.png')

    print("Plots saved as 'full_forecast_plot.png' and 'forecast_components_plot.png'.")
except Exception as e:
    print(f"\nPlotting failed. Ensure you have matplotlib installed. Error: {e}")