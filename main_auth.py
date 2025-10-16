from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer
from sqlalchemy.orm import Session
from typing import List
import pandas as pd
import numpy as np
import os
import warnings
import base64
import io
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Import database and schema modules
from database import (
    get_db, create_tables, User, Material, Forecast, SentimentAnalysis,
    get_password_hash, verify_password, create_access_token, get_current_user,
    require_role, ACCESS_TOKEN_EXPIRE_MINUTES
)

from schemas import (
    UserRegister, UserLogin, UserResponse, Token, MaterialInfo, MaterialCreate,
    ForecastRequest, ForecastResponse, ForecastHistory, SentimentRequest, 
    SentimentResponse, SentimentHistory, DashboardStats, AdminStats, UserRole
)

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
    title="Smart Procurement System - Enterprise Edition",
    description="API for commodity price forecasting, sentiment analysis, and user management",
    version="2.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create database tables on startup
@app.on_event("startup")
def startup_event():
    create_tables()

# Helper functions
def get_available_materials():
    """Get list of available materials from the CSV file."""
    try:
        df = pd.read_csv(FILE_PATH)
        price_cols = []
        for col in df.columns:
            col_str = str(col).strip()
            if ('Price' in col_str and 
                '% Change' not in col_str and 
                'change' not in col_str.lower()):
                price_cols.append(col_str)
        
        valid_price_cols = []
        for col in price_cols:
            try:
                test_data = df[col].head()
                valid_price_cols.append(col)
            except:
                continue
        
        return valid_price_cols if valid_price_cols else ["Rubber Price", "Cotton Price", "Coarse wool Price"]
    except Exception as e:
        print(f"Error reading data file: {e}")
        return ["Rubber Price", "Cotton Price", "Coarse wool Price"]

def create_forecast_chart(historical_data, forecast_data, material_name):
    """Generate base64 encoded forecast chart."""
    try:
        plt.figure(figsize=(12, 6))
        plt.style.use('default')
        
        plt.plot(historical_data['ds'], historical_data['y'], 
                label='Historical Price', color='blue', linewidth=1)
        
        plt.plot(forecast_data['ds'], forecast_data['Hybrid_Yhat'],
                label='Hybrid Forecast', color='red', linewidth=2, linestyle='--')
        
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
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close()
        buf.seek(0)
        chart_base64 = base64.b64encode(buf.getvalue()).decode()
        return chart_base64
    except Exception as e:
        print(f"Error creating chart: {e}")
        return None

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

# Material management endpoints
@app.get("/materials", response_model=List[MaterialInfo])
async def list_materials(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Get list of available materials for forecasting."""
    try:
        # Get materials from database if they exist
        db_materials = db.query(Material).all()
        
        if db_materials:
            material_info = []
            for material in db_materials:
                material_info.append(MaterialInfo(
                    id=material.id,
                    name=material.name,
                    description=material.description,
                    category=material.category,
                    unit=material.unit
                ))
        else:
            # Fallback to CSV materials
            csv_materials = get_available_materials()
            material_info = [MaterialInfo(name=material) for material in csv_materials]
        
        return material_info
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/materials", response_model=MaterialInfo)
async def create_material(
    material_data: MaterialCreate, 
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin"]))
):
    """Create a new material (Admin only)."""
    # Check if material already exists
    if db.query(Material).filter(Material.name == material_data.name).first():
        raise HTTPException(status_code=400, detail="Material already exists")
    
    db_material = Material(**material_data.dict())
    db.add(db_material)
    db.commit()
    db.refresh(db_material)
    
    return MaterialInfo(
        id=db_material.id,
        name=db_material.name,
        description=db_material.description,
        category=db_material.category,
        unit=db_material.unit
    )

# Forecasting endpoints
@app.post("/forecast", response_model=ForecastResponse)
async def generate_forecast(
    request: ForecastRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Generate hybrid forecast for specified material."""
    try:
        # Validate material
        available_materials = get_available_materials()
        if request.material not in available_materials:
            raise HTTPException(
                status_code=400, 
                detail=f"Material '{request.material}' not available"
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
        
        # Clean data
        predictions = final_df['Hybrid_Yhat'].fillna(0).replace([np.inf, -np.inf], 0).round(2).tolist()
        lower_bounds = final_df['Adjusted_Lower'].fillna(0).replace([np.inf, -np.inf], 0).round(2).tolist()
        upper_bounds = final_df['Adjusted_Upper'].fillna(0).replace([np.inf, -np.inf], 0).round(2).tolist()
        dates = final_df['ds'].dt.strftime('%Y-%m-%d').tolist()
        
        # Generate chart
        chart_base64 = create_forecast_chart(df_prophet, final_df, request.material)
        
        # Save forecast to database
        for i, date_str in enumerate(dates):
            forecast_date = datetime.strptime(date_str, '%Y-%m-%d')
            db_forecast = Forecast(
                user_id=current_user.id,
                material_name=request.material,
                forecast_date=forecast_date,
                predicted_price=predictions[i],
                lower_bound=lower_bounds[i],
                upper_bound=upper_bounds[i],
                forecast_periods=request.periods
            )
            db.add(db_forecast)
        
        db.commit()
        
        return ForecastResponse(
            material=request.material,
            dates=dates,
            predictions=predictions,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            graph_base64=chart_base64
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast generation failed: {str(e)}")

@app.get("/forecast/history", response_model=List[ForecastHistory])
async def get_forecast_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    limit: int = 50
):
    """Get user's forecast history."""
    forecasts = db.query(Forecast).filter(
        Forecast.user_id == current_user.id
    ).order_by(Forecast.created_at.desc()).limit(limit).all()
    
    return forecasts

# Sentiment analysis endpoints
@app.post("/sentiment", response_model=SentimentResponse)
async def analyze_market_sentiment(
    request: SentimentRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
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
        
        # Save sentiment analysis to database
        db_sentiment = SentimentAnalysis(
            user_id=current_user.id,
            material_name=request.material,
            compound_score=compound,
            sentiment=sentiment,
            positive_score=scores['pos'],
            negative_score=scores['neg'],
            neutral_score=scores['neu'],
            snippets_count=snippets_count
        )
        db.add(db_sentiment)
        db.commit()
        db.refresh(db_sentiment)
        
        return SentimentResponse(
            id=db_sentiment.id,
            material=request.material,
            compound_score=round(compound, 3),
            sentiment=sentiment,
            positive_score=round(scores['pos'], 3),
            negative_score=round(scores['neg'], 3),
            neutral_score=round(scores['neu'], 3),
            impact=impact,
            snippets_count=snippets_count,
            created_at=db_sentiment.created_at
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sentiment analysis failed: {str(e)}")

@app.get("/sentiment/history", response_model=List[SentimentHistory])
async def get_sentiment_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    limit: int = 50
):
    """Get user's sentiment analysis history."""
    analyses = db.query(SentimentAnalysis).filter(
        SentimentAnalysis.user_id == current_user.id
    ).order_by(SentimentAnalysis.created_at.desc()).limit(limit).all()
    
    return analyses

# Dashboard endpoints
@app.get("/dashboard/stats", response_model=DashboardStats)
async def get_dashboard_stats(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get dashboard statistics for current user."""
    total_forecasts = db.query(Forecast).filter(Forecast.user_id == current_user.id).count()
    total_sentiment = db.query(SentimentAnalysis).filter(SentimentAnalysis.user_id == current_user.id).count()
    
    recent_forecasts = db.query(Forecast).filter(
        Forecast.user_id == current_user.id
    ).order_by(Forecast.created_at.desc()).limit(5).all()
    
    recent_sentiment = db.query(SentimentAnalysis).filter(
        SentimentAnalysis.user_id == current_user.id
    ).order_by(SentimentAnalysis.created_at.desc()).limit(5).all()
    
    available_materials = get_available_materials()
    
    return DashboardStats(
        total_forecasts=total_forecasts,
        total_sentiment_analyses=total_sentiment,
        active_materials=len(available_materials),
        recent_forecasts=recent_forecasts,
        recent_sentiment=recent_sentiment
    )

# Admin endpoints
@app.get("/admin/stats", response_model=AdminStats)
async def get_admin_stats(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin"]))
):
    """Get admin statistics (Admin only)."""
    total_users = db.query(User).count()
    active_users = db.query(User).filter(User.is_active == True).count()
    total_admins = db.query(User).filter(User.role == "admin").count()
    total_vendors = db.query(User).filter(User.role == "vendor").count()
    total_buyers = db.query(User).filter(User.role == "buyer").count()
    total_forecasts = db.query(Forecast).count()
    total_sentiment = db.query(SentimentAnalysis).count()
    
    return AdminStats(
        total_users=total_users,
        active_users=active_users,
        total_admins=total_admins,
        total_vendors=total_vendors,
        total_buyers=total_buyers,
        total_forecasts=total_forecasts,
        total_sentiment_analyses=total_sentiment
    )

@app.get("/admin/users", response_model=List[UserResponse])
async def get_all_users(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin"])),
    skip: int = 0,
    limit: int = 100
):
    """Get all users (Admin only)."""
    users = db.query(User).offset(skip).limit(limit).all()
    return users

@app.put("/admin/users/{user_id}/activate")
async def activate_user(
    user_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["admin"]))
):
    """Activate/deactivate user (Admin only)."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    user.is_active = not user.is_active
    db.commit()
    
    return {"message": f"User {'activated' if user.is_active else 'deactivated'} successfully"}

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Smart Procurement System - Enterprise Edition",
        "version": "2.0.0",
        "description": "Multi-user system with authentication, forecasting, and sentiment analysis",
        "endpoints": {
            "auth": "/auth/register, /auth/login, /auth/me",
            "materials": "/materials",
            "forecasting": "/forecast, /forecast/history",
            "sentiment": "/sentiment, /sentiment/history",
            "dashboard": "/dashboard/stats",
            "admin": "/admin/stats, /admin/users"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)