from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
import os
import warnings
import base64
import io
import matplotlib.pyplot as plt
from datetime import datetime
import json

warnings.filterwarnings('ignore')

# Import functions from existing modules
try:
    from run_full_pipeline import (
        load_data_and_clean,
        load_or_train_prophet,
        load_or_train_lstm,
        predict_lstm_residual,
        FILE_PATH,
        DATE_COL,
        FORECAST_PERIODS
    )
except ImportError as e:
    print(f"Warning: Could not import from run_full_pipeline: {e}")

try:
    from sntiment import (
        scrape_metalbook_news,
        analyze_sentiment,
        sid
    )
except ImportError as e:
    print(f"Warning: Could not import from sntiment: {e}")

app = FastAPI(
    title="Smart Procurement System - Hybrid Forecasting & Sentiment Analysis",
    description="API for commodity price forecasting and market sentiment analysis",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Models ---
class MaterialInfo(BaseModel):
    name: str
    latest_price: Optional[float] = None
    last_updated: Optional[str] = None

class ForecastRequest(BaseModel):
    material: str
    periods: Optional[int] = 12

class ForecastResponse(BaseModel):
    material: str
    dates: List[str]
    predictions: List[float]
    lower_bounds: List[float]
    upper_bounds: List[float]
    graph_base64: Optional[str] = None

class SentimentRequest(BaseModel):
    material: str

class SentimentResponse(BaseModel):
    material: str
    compound_score: float
    sentiment: str
    positive_score: float
    negative_score: float
    neutral_score: float
    impact: str
    snippets_count: int

# --- Helper Functions ---
def get_available_materials():
    """Get list of available materials from the CSV file."""
    try:
        df = pd.read_csv(FILE_PATH)
        # Get columns that contain 'Price' but not '% Change' or 'change'
        price_cols = []
        for col in df.columns:
            col_str = str(col).strip()
            if ('Price' in col_str and 
                '% Change' not in col_str and 
                'change' not in col_str.lower()):
                price_cols.append(col_str)
        
        # Filter out any empty or problematic columns
        valid_price_cols = []
        for col in price_cols:
            try:
                # Test if we can access the column
                test_data = df[col].head()
                valid_price_cols.append(col)
            except:
                continue
        
        if not valid_price_cols:
            # Fallback - return some default materials if none found
            return ["Rubber Price", "Cotton Price", "Coarse wool Price"]
        
        return valid_price_cols
    except Exception as e:
        print(f"Error reading data file: {e}")
        # Return some default materials as fallback
        return ["Rubber Price", "Cotton Price", "Coarse wool Price"]

def create_forecast_chart(historical_data, forecast_data, material_name):
    """Generate base64 encoded forecast chart."""
    try:
        plt.figure(figsize=(12, 6))
        plt.style.use('default')
        
        # Plot historical data
        plt.plot(historical_data['ds'], historical_data['y'], 
                label='Historical Price', color='blue', linewidth=1)
        
        # Plot forecast
        plt.plot(forecast_data['ds'], forecast_data['Hybrid_Yhat'],
                label='Hybrid Forecast', color='red', linewidth=2, linestyle='--')
        
        # Plot confidence bounds
        plt.fill_between(forecast_data['ds'],
                        forecast_data['Adjusted_Lower'],
                        forecast_data['Adjusted_Upper'],
                        color='red', alpha=0.2, label='Confidence Interval')
        
        plt.title(f'Price Forecast for {material_name}')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Convert to base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close()
        buf.seek(0)
        chart_base64 = base64.b64encode(buf.getvalue()).decode()
        return chart_base64
    except Exception as e:
        print(f"Error creating chart: {e}")
        return None

# --- API Endpoints ---

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Smart Procurement System API",
        "version": "1.0.0",
        "description": "Hybrid forecasting and sentiment analysis for commodity prices",
        "endpoints": [
            "/materials - Get available materials",
            "/forecast - Generate price forecast",
            "/sentiment - Analyze market sentiment"
        ]
    }

@app.get("/materials", response_model=List[MaterialInfo])
async def list_materials():
    """Get list of available materials for forecasting."""
    try:
        materials = get_available_materials()
        material_info = []
        
        # Simply return material names without prices to avoid float issues
        for material in materials:
            material_info.append(MaterialInfo(
                name=material,
                latest_price=None,
                last_updated=None
            ))
        
        return material_info
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/forecast", response_model=ForecastResponse)
async def generate_forecast(request: ForecastRequest):
    """Generate hybrid forecast for specified material."""
    try:
        # Validate material
        available_materials = get_available_materials()
        if request.material not in available_materials:
            raise HTTPException(
                status_code=400, 
                detail=f"Material '{request.material}' not available. Available materials: {available_materials}"
            )
        
        # Set global variables for the pipeline
        import run_full_pipeline
        run_full_pipeline.COST_COL = request.material
        run_full_pipeline.FORECAST_PERIODS = request.periods
        base_name = request.material.replace(" ", "_")
        run_full_pipeline.PROPHET_MODEL_FILE = f'prophet_{base_name}_model.json'
        run_full_pipeline.LSTM_MODEL_FILE = f'lstm_{base_name}_model.h5'
        run_full_pipeline.SCALER_FILE = f'scaler_{base_name}.npy'
        
        # Load and process data
        df_prophet = load_data_and_clean(request.material)
        
        # Train or load models
        prophet_model = load_or_train_prophet(df_prophet)
        lstm_model, scaler = load_or_train_lstm(prophet_model, df_prophet)
        
        if lstm_model is None:
            raise HTTPException(status_code=500, detail="Failed to initialize LSTM model")
        
        # Generate forecast
        from prophet import Prophet
        future_dates = prophet_model.make_future_dataframe(
            periods=request.periods, 
            freq='MS', 
            include_history=False
        )
        prophet_forecast = prophet_model.predict(future_dates)
        
        # Get LSTM residuals
        lstm_residuals = predict_lstm_residual(prophet_model, lstm_model, scaler, df_prophet)
        
        # Combine forecasts
        final_df = future_dates.copy()
        final_df['Hybrid_Yhat'] = prophet_forecast['yhat'].values + lstm_residuals
        final_df['Adjusted_Lower'] = prophet_forecast['yhat_lower'].values + lstm_residuals
        final_df['Adjusted_Upper'] = prophet_forecast['yhat_upper'].values + lstm_residuals
        
        # Generate chart
        chart_base64 = create_forecast_chart(df_prophet, final_df, request.material)
        
        # Clean the data to avoid JSON serialization issues
        predictions = final_df['Hybrid_Yhat'].fillna(0).replace([np.inf, -np.inf], 0).round(2).tolist()
        lower_bounds = final_df['Adjusted_Lower'].fillna(0).replace([np.inf, -np.inf], 0).round(2).tolist()
        upper_bounds = final_df['Adjusted_Upper'].fillna(0).replace([np.inf, -np.inf], 0).round(2).tolist()
        
        return ForecastResponse(
            material=request.material,
            dates=final_df['ds'].dt.strftime('%Y-%m-%d').tolist(),
            predictions=predictions,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            graph_base64=chart_base64
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast generation failed: {str(e)}")

@app.post("/sentiment", response_model=SentimentResponse)
async def analyze_market_sentiment(request: SentimentRequest):
    """Analyze market sentiment for specified material."""
    try:
        # Scrape news data
        news_snippets = scrape_metalbook_news()
        if not news_snippets:
            raise HTTPException(status_code=500, detail="Failed to fetch news data")
        
        # Filter relevant snippets
        target_material_lower = request.material.lower()
        relevant_snippets = [
            snippet for snippet in news_snippets
            if target_material_lower in snippet.lower()
        ]
        
        # Analyze sentiment
        if relevant_snippets:
            analysis_text = " ".join(relevant_snippets)
            snippets_count = len(relevant_snippets)
        else:
            analysis_text = " ".join(news_snippets)
            snippets_count = 0
        
        scores = sid.polarity_scores(analysis_text)
        
        # Determine sentiment and impact
        compound = scores['compound']
        if compound >= 0.05:
            sentiment = "POSITIVE"
            impact = "BULLISH (Price UP) 📈"
        elif compound <= -0.05:
            sentiment = "NEGATIVE"
            impact = "BEARISH (Price DOWN) 📉"
        else:
            sentiment = "NEUTRAL"
            impact = "NEUTRAL ↔️"
        
        return SentimentResponse(
            material=request.material,
            compound_score=round(compound, 3),
            sentiment=sentiment,
            positive_score=round(scores['pos'], 3),
            negative_score=round(scores['neg'], 3),
            neutral_score=round(scores['neu'], 3),
            impact=impact,
            snippets_count=snippets_count
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sentiment analysis failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)