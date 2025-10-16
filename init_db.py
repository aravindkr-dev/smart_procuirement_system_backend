# Database initialization script
from database import engine, Base, SessionLocal, User, get_password_hash
from sqlalchemy.orm import Session
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

def init_db():
    """Initialize database with tables and default admin user."""
    # Make sure the database exists before creating tables
    try:
        # Connect to PostgreSQL server
        conn = psycopg2.connect(
            dbname="postgres",
            user="postgres",
            password="password",
            host="localhost",
            port="5432"
        )
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cursor = conn.cursor()
        
        # Check if database exists
        cursor.execute("SELECT 1 FROM pg_catalog.pg_database WHERE datname = 'procurement'")
        exists = cursor.fetchone()
        
        if not exists:
            cursor.execute("CREATE DATABASE procurement")
            print("Database 'procurement' created")
        else:
            print("Database 'procurement' already exists")
        
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Error checking/creating database: {e}")
    
    # Create all tables
    Base.metadata.create_all(bind=engine)
    
    # Create default admin user
    db = SessionLocal()
    try:
        # Check if admin already exists
        existing_admin = db.query(User).filter(User.username == "admin").first()
        if not existing_admin:
            admin_user = User(
                username="admin",
                email="admin@smartprocurement.com",
                hashed_password=get_password_hash("admin123"),
                full_name="System Administrator",
                role="admin",
                is_active=True
            )
            db.add(admin_user)
            db.commit()
            print("Default admin user created: username=admin, password=admin123")
        else:
            print("Admin user already exists")
            
        # Create sample users
        sample_users = [
            {
                "username": "vendor1",
                "email": "vendor1@example.com",
                "password": "vendor123",
                "full_name": "Sample Vendor",
                "role": "vendor"
            },
            {
                "username": "buyer1", 
                "email": "buyer1@example.com",
                "password": "buyer123",
                "full_name": "Sample Buyer",
                "role": "buyer"
            }
        ]
        
        for user_data in sample_users:
            existing_user = db.query(User).filter(User.username == user_data["username"]).first()
            if not existing_user:
                user = User(
                    username=user_data["username"],
                    email=user_data["email"],
                    hashed_password=get_password_hash(user_data["password"]),
                    full_name=user_data["full_name"],
                    role=user_data["role"],
                    is_active=True
                )
                db.add(user)
                db.commit()
                print(f"Sample user created: {user_data['username']}")
        
    finally:
        db.close()

if __name__ == "__main__":
    init_db()