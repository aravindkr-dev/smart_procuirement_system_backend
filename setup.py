#!/usr/bin/env python3
"""
Setup script for Smart Procurement System
"""
import subprocess
import sys
import os

def install_requirements():
    """Install required packages."""
    try:
        print("Installing required packages...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False
    return True

def setup_environment():
    """Set up environment file."""
    if not os.path.exists(".env"):
        print("Creating .env file from template...")
        with open(".env.example", "r") as template:
            with open(".env", "w") as env_file:
                env_file.write(template.read())
        print("✅ .env file created! Please update it with your database credentials.")
    else:
        print("✅ .env file already exists")

def initialize_database():
    """Initialize database with tables and default users."""
    try:
        print("Initializing database...")
        import init_db
        init_db.init_db()
        print("✅ Database initialized successfully!")
    except Exception as e:
        print(f"❌ Error initializing database: {e}")
        print("Please ensure PostgreSQL is running and configured correctly.")
        return False
    return True

def main():
    """Main setup function."""
    print("🚀 Setting up Smart Procurement System...")
    print("=" * 50)
    
    # Step 1: Install requirements
    if not install_requirements():
        return
    
    # Step 2: Setup environment
    setup_environment()
    
    # Step 3: Initialize database
    print("\n📊 Database Setup:")
    print("Make sure PostgreSQL is installed and running.")
    print("Update the DATABASE_URL in .env file before proceeding.")
    
    proceed = input("\nProceed with database initialization? (y/n): ").lower().strip()
    if proceed == 'y':
        initialize_database()
    
    print("\n🎉 Setup complete!")
    print("\n📖 Next steps:")
    print("1. Update .env file with your PostgreSQL credentials")
    print("2. Run: python init_db.py (if not done already)")
    print("3. Start the server: uvicorn main_auth:app --reload")
    print("4. Visit: http://localhost:8000/docs")
    print("\n👤 Default login credentials:")
    print("   Admin: admin / admin123")
    print("   Vendor: vendor1 / vendor123") 
    print("   Buyer: buyer1 / buyer123")

if __name__ == "__main__":
    main()