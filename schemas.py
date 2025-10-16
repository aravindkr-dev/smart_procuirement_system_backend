# Pydantic schemas for API request/response models
from pydantic import BaseModel, EmailStr
from typing import List, Optional
from datetime import datetime
from enum import Enum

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
    id: Optional[int] = None
    name: str
    description: Optional[str] = None
    category: Optional[str] = None
    unit: Optional[str] = None
    latest_price: Optional[float] = None
    last_updated: Optional[str] = None

class MaterialCreate(BaseModel):
    name: str
    description: Optional[str] = None
    category: Optional[str] = None
    unit: Optional[str] = None

# Forecast schemas
class ForecastRequest(BaseModel):
    material: str
    periods: Optional[int] = 12

class ForecastResponse(BaseModel):
    id: Optional[int] = None
    material: str
    dates: List[str]
    predictions: List[float]
    lower_bounds: List[float]
    upper_bounds: List[float]
    graph_base64: Optional[str] = None
    created_at: Optional[datetime] = None

class ForecastHistory(BaseModel):
    id: int
    material_name: str
    forecast_date: datetime
    predicted_price: float
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    created_at: datetime
    
    class Config:
        from_attributes = True

# Sentiment schemas
class SentimentRequest(BaseModel):
    material: str

class SentimentResponse(BaseModel):
    id: Optional[int] = None
    material: str
    compound_score: float
    sentiment: str
    positive_score: float
    negative_score: float
    neutral_score: float
    impact: str
    snippets_count: int
    created_at: Optional[datetime] = None

class SentimentHistory(BaseModel):
    id: int
    material_name: str
    compound_score: float
    sentiment: str
    snippets_count: int
    created_at: datetime
    
    class Config:
        from_attributes = True

# Dashboard schemas
class DashboardStats(BaseModel):
    total_forecasts: int
    total_sentiment_analyses: int
    active_materials: int
    recent_forecasts: List[ForecastHistory]
    recent_sentiment: List[SentimentHistory]

class AdminStats(BaseModel):
    total_users: int
    active_users: int
    total_admins: int
    total_vendors: int
    total_buyers: int
    total_forecasts: int
    total_sentiment_analyses: int