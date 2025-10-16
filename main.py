from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
import os
import warnings
import base64
from datetime import datetime, timedelta
import io
import matplotlib.pyplot as plt
from enum import Enum
from prophet import Prophet
from prophet.serialize import model_to_json, model_from_json
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense

# Import authentication modules
from database import (
    get_db, SessionLocal, engine, Base, User,
    get_password_hash, verify_password, create_access_token,
    get_current_user, require_role, ACCESS_TOKEN_EXPIRE_MINUTES
)

# Import functions from existing modules
from run_full_pipeline import (
    load_data_and_clean,
    load_or_train_prophet,
    load_or_train_lstm,
    predict_lstm_residual,
    get_material_selection,
    FILE_PATH,
    DATE_COL,
    FORECAST_PERIODS
)

from sntiment import (
    scrape_metalbook_news,
    analyze_sentiment,
    sid
)

warnings.filterwarnings('ignore')

app = FastAPI(
    title="Smart Procurement System",
    description="API for commodity price forecasting with hybrid models and market sentiment analysis",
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

# Create necessary directories
os.makedirs("static", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Serve static files (for graphs)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Setup security
security = HTTPBearer()

# Create database tables on startup
@app.on_event("startup")
def startup_event():
    Base.metadata.create_all(bind=engine)

# --- Configuration ---
FILE_PATH = 'agricultural_raw_material.csv'
DATE_COL = 'Month'
TIME_STEPS = 12
EPOCHS = 80
BATCH_SIZE = 32
FORECAST_PERIODS = 12

# --- Pydantic Models ---
# User role enum
class UserRole(str, Enum):
    ADMIN = "admin"
    VENDOR = "vendor"
    BUYER = "buyer"

# Authentication schemas
class UserRegister(BaseModel):
    username: str
    email: EmailStr
    password: str
    full_name: str
    role: UserRole

class UserLogin(BaseModel):
    username: str
    password: str

class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime
    
    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str
    user: UserResponse

# Material schemas
class MaterialInfo(BaseModel):
    name: str
    latest_price: float
    last_updated: str

class ForecastRequest(BaseModel):
    material: str
    periods: Optional[int] = 12

class ForecastResponse(BaseModel):
    material: str
    dates: List[str]
    predictions: List[float]
    lower_bounds: List[float]
    upper_bounds: List[float]
    graph_url: Optional[str]

class SentimentRequest(BaseModel):
    material: str
    include_snippets: Optional[bool] = False

class SentimentResponse(BaseModel):
    material: str
    compound_score: float
    sentiment: str
    details: Dict[str, float]
    news_snippets: Optional[List[str]]

class TrainingStatus(BaseModel):
    status: str
    progress: float
    message: str

# --- Helper Functions ---
def load_data_and_clean(material: str) -> pd.DataFrame:
    """Load and preprocess data for a specific material."""
    try:
        df = pd.read_csv(FILE_PATH)
        if material not in df.columns:
            raise ValueError(f"Material '{material}' not found in dataset")

        df_prophet = df[[DATE_COL, material]].rename(columns={DATE_COL: 'ds', material: 'y'})
        df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], format='%b-%y')
        
        if df_prophet['y'].dtype == object:
            df_prophet['y'] = df_prophet['y'].str.replace(',', '').astype(float)
            
        df_prophet.dropna(inplace=True)
        return df_prophet
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing data: {str(e)}")

def create_and_save_forecast_plot(historical_data: pd.DataFrame, forecast_data: pd.DataFrame, 
                                material: str) -> str:
    """Generate and save forecast visualization."""
    plt.figure(figsize=(12, 6))
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # Plot historical data
    plt.plot(historical_data['ds'], historical_data['y'], 
             label='Historical', color='black', linewidth=1)
    
    # Plot forecast
    plt.plot(forecast_data['ds'], forecast_data['yhat'], 
             label='Forecast', color='blue', linewidth=1.5, linestyle='--')
    
    # Plot confidence intervals
    plt.fill_between(forecast_data['ds'], 
                     forecast_data['yhat_lower'], 
                     forecast_data['yhat_upper'],
                     color='blue', alpha=0.2, label='Confidence Interval')
    
    plt.title(f'Price Forecast for {material}')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    
    # Save plot
    filename = f"static/forecast_{material.lower().replace(' ', '_')}.png"
    plt.savefig(filename)
    plt.close()
    
    return filename

async def train_models_background(material: str, background_tasks: BackgroundTasks):
    """Background task for model training."""
    try:
        df = load_data_and_clean(material)
        
        # Train Prophet
        prophet_model = Prophet(yearly_seasonality=True, seasonality_mode='multiplicative')
        prophet_model.fit(df)
        
        # Save Prophet model
        with open(f'models/prophet_{material.lower().replace(" ", "_")}.json', 'w') as f:
            f.write(model_to_json(prophet_model))
        
        # Calculate residuals for LSTM
        forecast = prophet_model.predict(df[['ds']])
        residuals = df['y'].values - forecast['yhat'].values
        
        # Prepare LSTM data
        scaler = MinMaxScaler()
        scaled_residuals = scaler.fit_transform(residuals.reshape(-1, 1))
        
        # Create sequences
        X, y = [], []
        for i in range(len(scaled_residuals) - TIME_STEPS):
            X.append(scaled_residuals[i:(i + TIME_STEPS), 0])
            y.append(scaled_residuals[i + TIME_STEPS, 0])
        X, y = np.array(X), np.array(y)
        
        # Train LSTM
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(TIME_STEPS, 1)),
            LSTM(50),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
        
        # Save LSTM model and scaler
        model.save(f'models/lstm_{material.lower().replace(" ", "_")}.h5')
        np.save(f'models/scaler_{material.lower().replace(" ", "_")}.npy', scaler)
        
        return True
    except Exception as e:
        print(f"Training error: {str(e)}")
        return False

# --- API Endpoints ---

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Smart Procurement System API",
        "version": "1.0.0",
        "documentation": "/docs"
    }

@app.get("/materials", response_model=List[MaterialInfo])
async def list_materials(current_user: User = Depends(get_current_user)):
    """Get list of available materials with their latest prices."""
    try:
        df = pd.read_csv(FILE_PATH)
        materials = []
        for col in df.columns:
            if 'Price' in col and not '% Change' in col:
                latest_price = float(df[col].iloc[-1])
                last_date = df[DATE_COL].iloc[-1]
                materials.append(MaterialInfo(
                    name=col,
                    latest_price=latest_price,
                    last_updated=last_date
                ))
        return materials
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train_models(material: str, background_tasks: BackgroundTasks, current_user: User = Depends(require_role("admin"))):
    """Initialize model training for a specific material. Requires admin role."""
    try:
        background_tasks.add_task(train_models_background, material)
        return {"message": f"Training started for {material}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/forecast", response_model=ForecastResponse)
async def get_forecast(request: ForecastRequest, current_user: User = Depends(get_current_user)):
    """Generate price forecast for specified material."""
    try:
        # Load data
        df = load_data_and_clean(request.material)
        
        # Load or train models
        prophet_file = f'models/prophet_{request.material.lower().replace(" ", "_")}.json'
        lstm_file = f'models/lstm_{request.material.lower().replace(" ", "_")}.h5'
        scaler_file = f'models/scaler_{request.material.lower().replace(" ", "_")}.npy'
        
        if not all(os.path.exists(f) for f in [prophet_file, lstm_file, scaler_file]):
            raise HTTPException(status_code=400, 
                              detail="Models not trained. Please train models first.")
        
        # Load models
        with open(prophet_file, 'r') as f:
            prophet_model = model_from_json(f.read())
        lstm_model = load_model(lstm_file)
        scaler = np.load(scaler_file, allow_pickle=True)[0]
        
        # Generate forecast
        future = prophet_model.make_future_dataframe(periods=request.periods, freq='MS')
        forecast = prophet_model.predict(future)
        
        # Generate plot
        plot_path = create_and_save_forecast_plot(df, forecast, request.material)
        
        return ForecastResponse(
            material=request.material,
            dates=forecast['ds'].dt.strftime('%Y-%m-%d').tolist()[-request.periods:],
            predictions=forecast['yhat'].tolist()[-request.periods:],
            lower_bounds=forecast['yhat_lower'].tolist()[-request.periods:],
            upper_bounds=forecast['yhat_upper'].tolist()[-request.periods:],
            graph_url=f"/static/{os.path.basename(plot_path)}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/sentiment", response_model=SentimentResponse)
async def analyze_market_sentiment(request: SentimentRequest, current_user: User = Depends(get_current_user)):
    """Analyze market sentiment for specific material."""
    try:
        # Get news data
        news_snippets = scrape_metalbook_news()
        if not news_snippets:
            raise HTTPException(status_code=500, detail="Failed to fetch news data")
        
        # Filter relevant snippets
        relevant_snippets = [s for s in news_snippets 
                           if request.material.lower() in s.lower()]
        
        # Analyze sentiment
        text = " ".join(relevant_snippets) if relevant_snippets else " ".join(news_snippets)
        scores = sid.polarity_scores(text)
        
        # Determine sentiment
        if scores['compound'] >= 0.05:
            sentiment = "BULLISH"
        elif scores['compound'] <= -0.05:
            sentiment = "BEARISH"
        else:
            sentiment = "NEUTRAL"
        
        return SentimentResponse(
            material=request.material,
            compound_score=scores['compound'],
            sentiment=sentiment,
            details={
                "positive": scores['pos'],
                "negative": scores['neg'],
                "neutral": scores['neu']
            },
            news_snippets=relevant_snippets if request.include_snippets else None
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Authentication endpoints
@app.post("/auth/register", response_model=UserResponse)
async def register(user_data: UserRegister, db: Session = Depends(get_db)):
    """Register a new user."""
    # Check if username already exists
    if db.query(User).filter(User.username == user_data.username).first():
        raise HTTPException(
            status_code=400,
            detail="Username already registered"
        )
    
    # Check if email already exists
    if db.query(User).filter(User.email == user_data.email).first():
        raise HTTPException(
            status_code=400,
            detail="Email already registered"
        )
    
    # Create new user
    hashed_password = get_password_hash(user_data.password)
    db_user = User(
        username=user_data.username,
        email=user_data.email,
        hashed_password=hashed_password,
        full_name=user_data.full_name,
        role=user_data.role.value
    )
    
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    
    return db_user

@app.post("/auth/login", response_model=Token)
async def login(user_credentials: UserLogin, db: Session = Depends(get_db)):
    """Login and get access token."""
    user = db.query(User).filter(User.username == user_credentials.username).first()
    
    if not user or not verify_password(user_credentials.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account is inactive"
        )
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": user
    }

@app.get("/auth/me", response_model=UserResponse)
async def get_current_user_info(current_user: User = Depends(get_current_user)):
    """Get current user information."""
    return current_user

# Create required directories
os.makedirs('static', exist_ok=True)
os.makedirs('models', exist_ok=True)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)