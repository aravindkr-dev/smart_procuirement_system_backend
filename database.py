# Database configuration and models
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session, relationship
from sqlalchemy.sql import func
from datetime import datetime, timedelta
from passlib.context import CryptContext
from jose import JWTError, jwt
from fastapi import Depends, HTTPException, status, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import os
import warnings
import logging
from dotenv import load_dotenv

# Suppress bcrypt version warning by redirecting passlib warnings to Python's logging
warnings.filterwarnings("ignore", ".*error reading bcrypt version.*")

# Suppress other common passlib warnings
logging.getLogger("passlib").setLevel(logging.ERROR)

# Load environment variables
load_dotenv()

# Database URL - Update with your PostgreSQL credentials
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://postgres:password@localhost:5432/procurement")

# Create engine and session
# Make sure we're using psycopg2 for synchronous operations
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Password hashing - Note: We're importing CryptContext for compatibility 
# but using bcrypt directly to avoid passlib's bcrypt version detection issues
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Import bcrypt directly for password hashing
import bcrypt

# JWT settings
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-here-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Make bearer auth optional so we can fall back to cookie when header is absent
security_optional = HTTPBearer(auto_error=False)

# Database Models
class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(100), nullable=False)
    role = Column(String(20), nullable=False)  # admin, vendor, buyer
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

class Material(Base):
    __tablename__ = "materials"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, index=True, nullable=False)
    description = Column(Text)
    category = Column(String(50))
    unit = Column(String(20))
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class Forecast(Base):
    __tablename__ = "forecasts"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    material_name = Column(String(100), nullable=False)
    forecast_date = Column(DateTime, nullable=False)
    predicted_price = Column(Float, nullable=False)
    lower_bound = Column(Float)
    upper_bound = Column(Float)
    forecast_periods = Column(Integer, default=12)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    user = relationship("User", back_populates="forecasts")

class SentimentAnalysis(Base):
    __tablename__ = "sentiment_analyses"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    material_name = Column(String(100), nullable=False)
    compound_score = Column(Float, nullable=False)
    sentiment = Column(String(20), nullable=False)
    positive_score = Column(Float)
    negative_score = Column(Float)
    neutral_score = Column(Float)
    snippets_count = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    user = relationship("User", back_populates="sentiment_analyses")

# Add relationships
User.forecasts = relationship("Forecast", back_populates="user")
User.sentiment_analyses = relationship("SentimentAnalysis", back_populates="user")

# Database utility functions
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def create_tables():
    Base.metadata.create_all(bind=engine)

# Password utilities
import bcrypt

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verify a password against a hash using bcrypt directly.
    This avoids passlib's version detection issues.
    """
    # Ensure password is a string and truncate if too long for bcrypt
    plain_password = str(plain_password)
    if len(plain_password) > 72:
        plain_password = plain_password[:72]
    
    try:
        # Convert password to bytes if it isn't already
        if isinstance(plain_password, str):
            plain_password = plain_password.encode('utf-8')
            
        # Convert hash to bytes if it isn't already
        if isinstance(hashed_password, str):
            hashed_password = hashed_password.encode('utf-8')
            
        return bcrypt.checkpw(plain_password, hashed_password)
    except Exception as e:
        # Log error but don't expose details
        print(f"Password verification error (safe): {type(e).__name__}")
        return False

def get_password_hash(password: str) -> str:
    """
    Hash a password using bcrypt directly.
    This avoids passlib's version detection issues.
    """
    # Ensure password is a string and truncate if too long for bcrypt
    password = str(password)
    if len(password) > 72:
        password = password[:72]
    
    try:
        # Generate a new salt and hash the password
        password_bytes = password.encode('utf-8')
        hashed = bcrypt.hashpw(password_bytes, bcrypt.gensalt(rounds=12))
        return hashed.decode('utf-8')
    except Exception as e:
        print(f"Password hashing error: {e}")
        # Fallback to a different approach if something goes wrong
        raise ValueError("Could not hash password securely")

# JWT utilities
def create_access_token(data: dict, expires_delta: timedelta = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def verify_token(request: Request, credentials: HTTPAuthorizationCredentials = Depends(security_optional)):
    """
    Verify JWT from Authorization header if present; otherwise fall back to 'access_token' cookie.
    This helps frontends that store the token in cookies instead of headers.
    """
    token = None
    if credentials and credentials.credentials:
        token = credentials.credentials
    else:
        token = request.cookies.get("access_token")

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Could not validate credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return username

def get_current_user(db: Session = Depends(get_db), username: str = Depends(verify_token)):
    user = db.query(User).filter(User.username == username).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found"
        )
    return user

def require_role(allowed_roles):
    """
    Role checker that accepts either a single role string or a list of roles.
    """
    # Convert single string to list for consistency
    if isinstance(allowed_roles, str):
        allowed_roles = [allowed_roles]
    
    def role_checker(current_user: User = Depends(get_current_user)):
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required roles: {allowed_roles}, your role: {current_user.role}"
            )
        return current_user
    return role_checker