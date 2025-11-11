from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, status, Response, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
import pandas as pd
import numpy as np
import os
import warnings
import base64
from datetime import datetime, timedelta
import io
import json
import math
import matplotlib.pyplot as plt
from enum import Enum
from phi_model import PHIModel

class CustomJSONEncoder(json.JSONEncoder):
    """
    Custom JSON encoder that handles special floating point values (NaN, Infinity, -Infinity).
    - NaN values are converted to null
    - Infinity is converted to a very large number (1e308)
    - -Infinity is converted to a very small number (-1e308)
    """
    def default(self, obj: Any) -> Any:
        if isinstance(obj, float):
            if math.isnan(obj):
                return None
            if math.isinf(obj):
                return 1e308 if obj > 0 else -1e308
        return super().default(obj)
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

# Use custom JSON encoder for the FastAPI application
app.json_encoder = CustomJSONEncoder

# Enable CORS - Simplified for debugging
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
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
    latest_price: Optional[float]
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

class PurchaseRecommendation(BaseModel):
    material: str
    action: str  # "BUY", "HOLD", "WAIT"
    confidence: float
    optimal_timing: str
    price_prediction: float
    reasoning: str
    alternative_materials: Optional[List[str]] = None

class ProcurementDashboard(BaseModel):
    recommendations: List[PurchaseRecommendation]
    market_summary: Dict[str, Any]
    budget_impact: Dict[str, Any]
    procurement_calendar: Dict[str, List[Dict[str, Any]]]
    risk_assessment: Dict[str, Any]

# --- Helper Functions ---
def load_data_and_clean(material: str) -> pd.DataFrame:
    """Load and preprocess data for a specific material."""
    try:
        df = pd.read_csv(FILE_PATH)
        
        # Check if the material exists in the dataset
        available_materials = [col for col in df.columns if 'Price' in col and not '% Change' in col]
        if material not in df.columns:
            raise ValueError(f"Material '{material}' not found in dataset. Available materials: {', '.join(available_materials[:5])}...")

        df_prophet = df[[DATE_COL, material]].rename(columns={DATE_COL: 'ds', material: 'y'})
        df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], format='%b-%y')
        
        if df_prophet['y'].dtype == object:
            df_prophet['y'] = df_prophet['y'].str.replace(',', '').astype(float)
            
        df_prophet.dropna(inplace=True)
        return df_prophet
    except ValueError as ve:
        # Specific handling for "material not found" errors
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        # Generic handling for other errors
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
        # Ensure the models directory exists
        os.makedirs('models', exist_ok=True)
        
        # Check if the model files already exist and are valid
        prophet_file = f'models/prophet_{material.lower().replace(" ", "_")}.json'
        lstm_file = f'models/lstm_{material.lower().replace(" ", "_")}.h5'
        scaler_file = f'models/scaler_{material.lower().replace(" ", "_")}.npy'
        
        # If all model files exist, we can skip training
        if all(os.path.exists(f) for f in [prophet_file, lstm_file, scaler_file]):
            print(f"Models for {material} already exist. Skipping training.")
            return True
            
        # Clean and prepare data
        df = load_data_and_clean(material)
        
        if len(df) < TIME_STEPS + 10:
            raise ValueError(f"Not enough data points for {material} to train a model. Need at least {TIME_STEPS + 10} data points.")
            
        # Train Prophet
        print(f"Training Prophet model for {material}...")
        prophet_model = Prophet(yearly_seasonality=True, seasonality_mode='multiplicative')
        prophet_model.fit(df)
        
        # Save Prophet model
        with open(prophet_file, 'w') as f:
            f.write(model_to_json(prophet_model))
        print(f"Prophet model for {material} saved to {prophet_file}")
        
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
        
        # Check if we have enough data for LSTM
        if len(X) < BATCH_SIZE:
            print(f"Warning: Limited data for {material}. Reducing batch size.")
            batch_size = max(1, len(X) // 2)
            epochs = min(EPOCHS, 40)  # Reduce epochs for small datasets
        else:
            batch_size = BATCH_SIZE
            epochs = EPOCHS
            
        # Reshape for LSTM [samples, timesteps, features]
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        # Train LSTM
        print(f"Training LSTM model for {material}...")
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(TIME_STEPS, 1)),
            LSTM(50),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=0)
        
        # Save LSTM model and scaler
        model.save(lstm_file)
        np.save(scaler_file, [scaler])
        print(f"LSTM model for {material} saved to {lstm_file}")
        print(f"Training complete for {material}")
        
        return True
    except ValueError as ve:
        print(f"Validation error during training: {str(ve)}")
        return False
    except Exception as e:
        print(f"Unexpected error during training: {str(e)}")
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

# Handle OPTIONS requests explicitly for better CORS support
@app.options("/{full_path:path}")
async def options_handler(full_path: str):
    """Handle all OPTIONS requests for CORS preflight."""
    from fastapi import Response
    return Response(
        content="",
        status_code=200,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
            "Access-Control-Allow-Headers": "*",
        }
    )

@app.get("/materials", response_model=List[MaterialInfo])
async def list_materials(current_user: User = Depends(get_current_user)):
    """Get list of available materials with their latest prices."""
    try:
        df = pd.read_csv(FILE_PATH)
        materials = []
        for col in df.columns:
            if 'Price' in col and not '% Change' in col:
                # Coerce column to numeric and get the last valid price
                series = pd.to_numeric(df[col], errors='coerce')
                last_valid_idx = series.last_valid_index()
                latest_price_val = series.iloc[last_valid_idx] if last_valid_idx is not None else None
                # Convert invalid numbers to None for JSON safety
                if latest_price_val is not None and (isinstance(latest_price_val, float)):
                    if math.isnan(latest_price_val) or math.isinf(latest_price_val):
                        latest_price_val = None
                last_date_val = df[DATE_COL].iloc[-1]
                materials.append(MaterialInfo(
                    name=col,
                    latest_price=latest_price_val,
                    last_updated=str(last_date_val)
                ))
        return materials
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train_models(material: str, background_tasks: BackgroundTasks, current_user: User = Depends(require_role(["admin"]))):
    """Initialize model training for a specific material. Requires admin role."""
    try:
        # Check if material exists in dataset
        df = pd.read_csv(FILE_PATH)
        available_materials = [col for col in df.columns if 'Price' in col and not '% Change' in col]
        
        if material not in available_materials:
            return {
                "error": f"Material '{material}' not found in dataset",
                "available_materials": available_materials
            }
        
        # Start training
        background_tasks.add_task(train_models_background, material, background_tasks)
        return {
            "message": f"Training started for {material}",
            "status": "training",
            "material": material
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# New endpoint to train all models at once
@app.post("/train/all")
async def train_all_models(background_tasks: BackgroundTasks, current_user: User = Depends(require_role(["admin"]))):
    """Train models for all available materials. Requires admin role."""
    try:
        df = pd.read_csv(FILE_PATH)
        available_materials = [col for col in df.columns if 'Price' in col and not '% Change' in col]
        
        trained_count = 0
        for material in available_materials:
            background_tasks.add_task(train_models_background, material, background_tasks)
            trained_count += 1
            
        return {
            "message": f"Training started for {trained_count} materials",
            "materials": available_materials,
            "status": "training"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/forecast", response_model=ForecastResponse)
async def get_forecast(request: ForecastRequest, current_user: User = Depends(get_current_user), background_tasks: BackgroundTasks = None):
    """Generate price forecast for specified material."""
    try:
        # Load data
        df = load_data_and_clean(request.material)
        
        # Load or train models
        prophet_file = f'models/prophet_{request.material.lower().replace(" ", "_")}.json'
        lstm_file = f'models/lstm_{request.material.lower().replace(" ", "_")}.h5'
        scaler_file = f'models/scaler_{request.material.lower().replace(" ", "_")}.npy'
        
        # Check if models exist
        if not all(os.path.exists(f) for f in [prophet_file, lstm_file, scaler_file]):
            # If background_tasks is provided, train in background and inform the user
            if background_tasks is not None:
                background_tasks.add_task(train_models_background, request.material, background_tasks)
                raise HTTPException(
                    status_code=202,
                    detail={
                        "message": f"Models for '{request.material}' are being trained. Please try again in a few moments.",
                        "status": "training",
                        "material": request.material
                    }
                )
            else:
                # Otherwise, give a standard error
                raise HTTPException(status_code=400, 
                                  detail="Models not trained. Please train models first.")
        
        try:
            # Load models with error handling
            with open(prophet_file, 'r') as f:
                prophet_model = model_from_json(f.read())
                
            lstm_model = load_model(lstm_file)
            scaler = np.load(scaler_file, allow_pickle=True)[0]
        except Exception as e:
            # Models exist but are corrupted - retrain
            print(f"Error loading models: {e}. Retraining models for {request.material}.")
            if background_tasks is not None:
                # Remove corrupted model files
                for file_path in [prophet_file, lstm_file, scaler_file]:
                    if os.path.exists(file_path):
                        try:
                            os.remove(file_path)
                            print(f"Removed corrupted model file: {file_path}")
                        except:
                            pass
                            
                background_tasks.add_task(train_models_background, request.material, background_tasks)
                raise HTTPException(
                    status_code=202,
                    detail={
                        "message": f"Models for '{request.material}' were corrupted and are being retrained. Please try again in a few moments.",
                        "status": "retraining",
                        "material": request.material
                    }
                )
            else:
                raise HTTPException(status_code=500, 
                                  detail=f"Error loading models: {str(e)}")
        
        # Generate forecast
        future = prophet_model.make_future_dataframe(periods=request.periods, freq='MS')
        forecast = prophet_model.predict(future)
        
        # Replace NaN values with None for JSON compatibility
        for col in ['yhat', 'yhat_lower', 'yhat_upper']:
            forecast[col] = forecast[col].apply(lambda x: None if pd.isna(x) or math.isinf(x) else x)
        
        # Generate plot
        plot_path = create_and_save_forecast_plot(df, forecast, request.material)
        
        # Helper function to safely convert arrays with possible NaN values
        def nan_to_null(array):
            if isinstance(array, list):
                return [None if pd.isna(x) or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) 
                        else x for x in array]
            return array
            
        # Get the forecast data and ensure no NaN values
        dates = forecast['ds'].dt.strftime('%Y-%m-%d').tolist()[-request.periods:]
        predictions = nan_to_null(forecast['yhat'].tolist()[-request.periods:])
        lower_bounds = nan_to_null(forecast['yhat_lower'].tolist()[-request.periods:])
        upper_bounds = nan_to_null(forecast['yhat_upper'].tolist()[-request.periods:])
            
        return ForecastResponse(
            material=request.material,
            dates=dates,
            predictions=predictions,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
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
@app.options("/auth/login")
async def login_options():
    """Handle OPTIONS for login endpoint."""
    return Response(
        content="",
        status_code=200,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
        }
    )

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
    print(f"Login attempt for username: {user_credentials.username}")
    
    try:
        user = db.query(User).filter(User.username == user_credentials.username).first()
        
        if not user:
            print(f"User not found: {user_credentials.username}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect username or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        
        print(f"User found: {user.username}, checking password...")
        
        if not verify_password(user_credentials.password, user.hashed_password):
            print("Password verification failed")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect username or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        
        if not user.is_active:
            print(f"User account is inactive: {user.username}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Account is inactive"
            )
        
        print(f"Login successful for user: {user.username}, role: {user.role}")
        
        access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = create_access_token(
            data={"sub": user.username}, expires_delta=access_token_expires
        )
        
        # Convert User object to serializable format using UserResponse schema
        user_response = UserResponse(
            id=user.id,
            username=user.username,
            email=user.email,
            full_name=user.full_name,
            role=user.role,
            is_active=user.is_active,
            created_at=user.created_at
        )
        
        # Create the token response
        token_response = Token(
            access_token=access_token,
            token_type="bearer",
            user=user_response
        )
        
        # Create a custom response to set the cookie
        response = Response(
            content=token_response.json(),
            media_type="application/json"
        )
        response.set_cookie(
            key="access_token",
            value=access_token,
            httponly=True,
            secure=False,  # set True if serving over HTTPS
            samesite="Lax",
            max_age=int(ACCESS_TOKEN_EXPIRE_MINUTES * 60)
        )
        
        print(f"Returning successful login response for: {user.username}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected error during login: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during login"
        )

@app.get("/auth/me", response_model=UserResponse)
async def get_current_user_info(current_user: User = Depends(get_current_user)):
    """Get current user information."""
    return current_user

@app.get("/auth/role-check")
async def check_user_role(current_user: User = Depends(get_current_user)):
    """Check current user's role and permissions."""
    return {
        "username": current_user.username,
        "role": current_user.role,
        "can_access_phi": current_user.role in ["buyer", "admin"],
        "can_train_models": current_user.role == "admin",
        "available_endpoints": {
            "/phi/materials": "any authenticated user",
            "/phi/recommend": "buyer or admin role required",
            "/dashboard/procurement": "buyer or admin role required",
            "/train": "admin role required"
        }
    }

@app.get("/debug/users")
async def list_users_debug(db: Session = Depends(get_db)):
    """Debug endpoint to list all users (remove in production)."""
    users = db.query(User).all()
    return {
        "total_users": len(users),
        "users": [
            {
                "id": user.id,
                "username": user.username,
                "email": user.email,
                "role": user.role,
                "is_active": user.is_active
            }
            for user in users
        ]
    }

@app.post("/debug/test-login")
async def test_login_debug(credentials: dict, db: Session = Depends(get_db)):
    """Debug endpoint to test login without complex validation."""
    username = credentials.get("username")
    password = credentials.get("password")
    
    if not username or password:
        return {"error": "Missing username or password"}
    
    user = db.query(User).filter(User.username == username).first()
    
    if not user:
        return {"error": f"User '{username}' not found in database"}
    
    password_check = verify_password(password, user.hashed_password)
    
    return {
        "user_found": True,
        "username": user.username,
        "password_correct": password_check,
        "user_active": user.is_active,
        "user_role": user.role,
        "message": "Login would succeed" if password_check and user.is_active else "Login would fail"
    }

@app.get("/debug/no-auth")
async def test_no_auth():
    """Test endpoint with no authentication required."""
    return {
        "message": "This endpoint works without authentication",
        "timestamp": datetime.now().isoformat(),
        "status": "success"
    }

@app.get("/debug/test-auth")
async def test_auth_debug(request: Request, db: Session = Depends(get_db)):
    """Debug endpoint to test authentication flow."""
    try:
        # Check for Authorization header
        auth_header = request.headers.get("Authorization")
        cookie_token = request.cookies.get("access_token")
        
        result = {
            "headers": dict(request.headers),
            "cookies": dict(request.cookies),
            "auth_header_present": bool(auth_header),
            "cookie_token_present": bool(cookie_token),
            "auth_header_value": auth_header[:20] + "..." if auth_header else None,
            "cookie_token_value": cookie_token[:20] + "..." if cookie_token else None
        }
        
        # Try to extract token
        token = None
        if auth_header and auth_header.startswith("Bearer "):
            token = auth_header.split(" ")[1]
            result["token_source"] = "header"
        elif cookie_token:
            token = cookie_token
            result["token_source"] = "cookie"
        
        if token:
            try:
                # Manually verify token
                from database import jwt, SECRET_KEY, ALGORITHM
                payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
                username = payload.get("sub")
                result["token_valid"] = True
                result["username_from_token"] = username
                
                # Check if user exists
                user = db.query(User).filter(User.username == username).first()
                result["user_exists"] = bool(user)
                if user:
                    result["user_active"] = user.is_active
                    result["user_role"] = user.role
                    
            except Exception as e:
                result["token_valid"] = False
                result["token_error"] = str(e)
        else:
            result["token_found"] = False
            
        return result
        
    except Exception as e:
        return {"error": f"Debug test failed: {str(e)}"}
    
@app.get("/phi/materials")
async def get_phi_materials(current_user: User = Depends(get_current_user)):
    """
    Get a list of all materials available for PHI analysis.
    This endpoint is useful for users to see what materials can be analyzed.
    """
    try:
        df = pd.read_csv(FILE_PATH)
        available_materials = []

        # Find all price columns
        for col in df.columns:
            if 'Price' in col and not '% Change' in col:
                # Coerce to numeric and get last valid numeric price
                series = pd.to_numeric(df[col], errors='coerce')
                last_valid_idx = series.last_valid_index()
                latest_price_val = series.iloc[last_valid_idx] if last_valid_idx is not None else None
                if latest_price_val is not None and (isinstance(latest_price_val, float)):
                    if math.isnan(latest_price_val) or math.isinf(latest_price_val):
                        latest_price_val = None
                last_date_val = df[DATE_COL].iloc[-1]
                data_points_count = int(series.notna().sum())

                available_materials.append({
                    "name": col,
                    "latest_price": latest_price_val,
                    "last_updated": str(last_date_val),
                    "data_points": data_points_count
                })
        
        return {
            "materials": available_materials,
            "count": len(available_materials),
            "dataset_file": FILE_PATH
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving materials: {str(e)}")

# Buyer Dashboard with PHI Integration
@app.get("/dashboard/procurement", response_model=ProcurementDashboard)
async def get_procurement_dashboard(current_user: User = Depends(require_role(["buyer"]))):
    """
    Generate a comprehensive procurement dashboard with PHI recommendations
    for all relevant materials.
    """
    try:
        # Get all available materials
        materials_list = await list_materials(current_user)
        material_names = [m.name for m in materials_list][:3]  # Limit to 3 for performance
        
        # Generate PHI recommendations for each material
        recommendations = []
        for material in material_names:
            request = ForecastRequest(material=material, periods=12)
            try:
                recommendation = await get_purchase_recommendation(request, current_user)
                recommendations.append(recommendation)
            except Exception as e:
                print(f"Error getting recommendation for {material}: {e}")
                continue
        
        # Generate market summary
        market_summary = {
            "overall_trend": "STABLE",
            "high_volatility_materials": [],
            "opportunity_materials": [],
            "risk_materials": []
        }
        
        # Categorize materials
        for rec in recommendations:
            if rec.action == "BUY":
                market_summary["opportunity_materials"].append(rec.material)
            elif rec.action == "WAIT" or rec.action == "HOLD":
                market_summary["risk_materials"].append(rec.material)
        
        # Calculate budget impact (simplified)
        budget_impact = {
            "estimated_savings": sum([r.confidence * 0.1 for r in recommendations if r.action == "BUY"]),
            "risk_exposure": sum([r.confidence * 0.05 for r in recommendations if r.action == "WAIT"]),
            "recommended_budget_allocation": {m: 0.33 for m in material_names}
        }
        
        # Generate procurement calendar
        current_month = datetime.now().strftime("%B %Y")
        next_month = (datetime.now() + timedelta(days=30)).strftime("%B %Y")
        future_month = (datetime.now() + timedelta(days=60)).strftime("%B %Y")
        
        procurement_calendar = {
            current_month: [],
            next_month: [],
            future_month: []
        }
        
        for rec in recommendations:
            target_date = datetime.strptime(rec.optimal_timing, "%Y-%m-%d")
            target_month = target_date.strftime("%B %Y")
            
            if target_month in procurement_calendar:
                procurement_calendar[target_month].append({
                    "material": rec.material,
                    "action": rec.action,
                    "estimated_price": rec.price_prediction,
                    "confidence": rec.confidence
                })
        
        # Risk assessment
        risk_assessment = {
            "supply_chain_risk": "MODERATE",
            "price_volatility_risk": "LOW" if all(r.confidence > 0.7 for r in recommendations) else "MODERATE",
            "market_disruption_probability": 0.15,
            "risk_mitigation_strategies": [
                "Diversify suppliers",
                "Consider long-term contracts for stable materials",
                "Implement just-in-time procurement for volatile materials"
            ]
        }
        
        return ProcurementDashboard(
            recommendations=recommendations,
            market_summary=market_summary,
            budget_impact=budget_impact,
            procurement_calendar=procurement_calendar,
            risk_assessment=risk_assessment
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating procurement dashboard: {str(e)}")

# PHI Model - Advanced Procurement Intelligence
@app.post("/phi/recommend", response_model=PurchaseRecommendation)
async def get_purchase_recommendation(
    request: ForecastRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(require_role(["buyer"]))
):
    """
    PHI (Procurement Heuristic Intelligence) model analyzes forecasts and sentiment
    to provide optimized purchasing recommendations.
    """
    try:
        # First check if the material exists in our dataset
        try:
            df = pd.read_csv(FILE_PATH)
            available_materials = [col for col in df.columns if 'Price' in col and not '% Change' in col]
            
            if request.material not in available_materials:
                # Material not found, suggest alternatives
                similar_materials = []
                material_lower = request.material.lower()
                
                # Find materials with similar names
                for material in available_materials:
                    if any(keyword in material.lower() for keyword in [material_lower, 'metal', 'commodity']):
                        similar_materials.append(material)
                
                # If no similar materials found, suggest the first few available materials
                if not similar_materials and available_materials:
                    similar_materials = available_materials[:3]
                
                raise HTTPException(
                    status_code=404,
                    detail={
                        "message": f"Material '{request.material}' not found in dataset",
                        "available_materials": available_materials,
                        "suggested_alternatives": similar_materials
                    }
                )
                
            # Material exists, proceed with analysis
            df_clean = load_data_and_clean(request.material)
        except Exception as e:
            raise HTTPException(
                status_code=404, 
                detail=f"Error accessing material data: {str(e)}"
            )
            
        # Step 1: Check if models are trained, and train them if not
        prophet_file = f'models/prophet_{request.material.lower().replace(" ", "_")}.json'
        lstm_file = f'models/lstm_{request.material.lower().replace(" ", "_")}.h5'
        scaler_file = f'models/scaler_{request.material.lower().replace(" ", "_")}.npy'
        
        if not all(os.path.exists(f) for f in [prophet_file, lstm_file, scaler_file]):
            # Models not trained yet - train them automatically for better user experience
            print(f"Training models for {request.material} since they don't exist yet")
            background_tasks = BackgroundTasks()
            await train_models_background(request.material, background_tasks)
            
            # Let the user know we're training models
            raise HTTPException(
                status_code=202,
                detail={
                    "message": f"Models for '{request.material}' are being trained. Please try again in a few moments.",
                    "status": "training",
                    "material": request.material
                }
            )
        
        # Step 2: Get price forecast
        forecast_response = await get_forecast(request, current_user)
        
        # Step 3: Get sentiment analysis
        sentiment_request = SentimentRequest(material=request.material, include_snippets=False)
        sentiment_response = await analyze_market_sentiment(sentiment_request, current_user)
        
        # Step 4: Prepare data for PHI model
        forecast_data = {
            "predictions": forecast_response.predictions,
            "dates": forecast_response.dates,
            "lower_bounds": forecast_response.lower_bounds,
            "upper_bounds": forecast_response.upper_bounds
        }
        
        sentiment_data = {
            "sentiment": sentiment_response.sentiment,
            "compound_score": sentiment_response.compound_score,
            "details": sentiment_response.details
        }
        
        # Additional market factors could be added here in the future
        market_factors = {
            "global_economic_indicators": {},
            "supply_chain_factors": {},
            "seasonal_factors": {}
        }
        
        # Step 5: Initialize and run the PHI model
        phi_model = PHIModel()
        recommendation = phi_model.analyze(
            material=request.material,
            forecast_data=forecast_data,
            sentiment_data=sentiment_data,
            historical_data=df_clean,
            market_factors=market_factors
        )
            
        # Return the recommendation as a PurchaseRecommendation object
        return PurchaseRecommendation(
            material=recommendation["material"],
            action=recommendation["action"],
            confidence=recommendation["confidence"],
            optimal_timing=recommendation["optimal_timing"],
            price_prediction=recommendation["price_prediction"],
            reasoning=recommendation["reasoning"],
            alternative_materials=recommendation["alternative_materials"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PHI model error: {str(e)}")

# Create a visualization for PHI recommendations
def create_phi_recommendation_chart(recommendations: List[PurchaseRecommendation]) -> str:
    """Generate a visual dashboard for PHI recommendations"""
    try:
        # Create a figure with 2 subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 1. Bar chart for confidence levels
        materials = [r.material for r in recommendations]
        confidences = [r.confidence * 100 for r in recommendations]
        actions = [r.action for r in recommendations]
        
        # Color map for actions
        colors = {
            'BUY': 'green',
            'SMALL BUY': 'lightgreen',
            'WAIT': 'red',
            'HOLD': 'orange',
            'MAINTAIN': 'blue'
        }
        
        bar_colors = [colors.get(action, 'gray') for action in actions]
        
        ax1.bar(materials, confidences, color=bar_colors)
        ax1.set_title('Procurement Recommendations & Confidence')
        ax1.set_ylabel('Confidence (%)')
        ax1.set_ylim(0, 100)
        ax1.grid(axis='y', alpha=0.3)
        
        # Add action labels to bars
        for i, (material, confidence, action) in enumerate(zip(materials, confidences, actions)):
            ax1.text(i, confidence + 2, action, ha='center', fontweight='bold')
        
        # 2. Price prediction chart
        pred_prices = [r.price_prediction for r in recommendations]
        dates = [r.optimal_timing for r in recommendations]
        
        scatter = ax2.scatter(range(len(materials)), pred_prices, s=200, c=bar_colors, alpha=0.7)
        ax2.set_title('Optimal Purchase Points')
        ax2.set_ylabel('Predicted Price')
        ax2.set_xticks(range(len(materials)))
        ax2.set_xticklabels(materials)
        ax2.grid(True, alpha=0.3)
        
        # Add timing labels
        for i, (price, date) in enumerate(zip(pred_prices, dates)):
            ax2.text(i, price * 1.02, date, ha='center')
            
        # Add legend
        legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                          label=action, markerfacecolor=color, markersize=10)
                  for action, color in colors.items() if action in actions]
        ax2.legend(handles=legend_elements, title='Actions')
        
        plt.tight_layout()
        
        # Save to bytes and convert to base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        plt.close()
        buf.seek(0)
        
        # Save to file and return path
        filename = f"static/phi_dashboard_{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
        with open(filename, 'wb') as f:
            f.write(buf.getvalue())
            
        return filename
        
    except Exception as e:
        print(f"Error creating PHI dashboard visualization: {e}")
        return None

# Create required directories
os.makedirs('static', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Admin User Management Endpoints
@app.get("/admin/users")
async def list_all_users(current_user: User = Depends(require_role(["admin"])), db: Session = Depends(get_db)):
    """Get all users in the system (admin only)."""
    users = db.query(User).all()
    return {
        "total_users": len(users),
        "users": [
            {
                "id": user.id,
                "username": user.username,
                "email": user.email,
                "full_name": user.full_name,
                "role": user.role,
                "is_active": user.is_active,
                "created_at": user.created_at.isoformat() if user.created_at else None
            }
            for user in users
        ]
    }

@app.put("/admin/users/{user_id}")
async def update_user(
    user_id: int, 
    updates: dict, 
    current_user: User = Depends(require_role(["admin"])), 
    db: Session = Depends(get_db)
):
    """Update user details (admin only)."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    # Update allowed fields
    if "full_name" in updates:
        user.full_name = updates["full_name"]
    if "email" in updates:
        user.email = updates["email"]
    if "role" in updates and updates["role"] in ["admin", "vendor", "buyer"]:
        user.role = updates["role"]
    if "is_active" in updates:
        user.is_active = bool(updates["is_active"])
    if "password" in updates:
        user.hashed_password = get_password_hash(updates["password"])
    
    db.commit()
    db.refresh(user)
    
    return {
        "message": f"User {user.username} updated successfully",
        "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "full_name": user.full_name,
            "role": user.role,
            "is_active": user.is_active
        }
    }

@app.delete("/admin/users/{user_id}")
async def delete_user(
    user_id: int, 
    current_user: User = Depends(require_role(["admin"])), 
    db: Session = Depends(get_db)
):
    """Delete a user (admin only)."""
    if user_id == current_user.id:
        raise HTTPException(status_code=400, detail="Cannot delete your own account")
    
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    username = user.username
    db.delete(user)
    db.commit()
    
    return {"message": f"User {username} deleted successfully"}

@app.post("/admin/users")
async def create_user_admin(
    user_data: UserRegister, 
    current_user: User = Depends(require_role(["admin"])), 
    db: Session = Depends(get_db)
):
    """Create a new user (admin only)."""
    # Check if username already exists
    if db.query(User).filter(User.username == user_data.username).first():
        raise HTTPException(status_code=400, detail="Username already registered")
    
    # Check if email already exists
    if db.query(User).filter(User.email == user_data.email).first():
        raise HTTPException(status_code=400, detail="Email already registered")
    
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
    
    return {
        "message": f"User {db_user.username} created successfully",
        "user": {
            "id": db_user.id,
            "username": db_user.username,
            "email": db_user.email,
            "full_name": db_user.full_name,
            "role": db_user.role,
            "is_active": db_user.is_active
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)