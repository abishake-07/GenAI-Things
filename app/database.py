from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.base import Base
import os
from dotenv import load_dotenv

load_dotenv()

# Database URL - using SQLite for development
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./tudu.db")

engine = create_engine(
    DATABASE_URL, 
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create all tables
def create_tables():
    """Create all database tables"""
    # Import models to register them with Base
    from app.models import User, Task, BudgetCategory, BudgetItem, AIInteraction
    Base.metadata.create_all(bind=engine)
    
    # Create a default user if none exists
    db = SessionLocal()
    try:
        existing_user = db.query(User).filter(User.id == 1).first()
        if not existing_user:
            default_user = User(
                id=1,
                username="demo_user",
                email="demo@tudu.app",
                hashed_password="dummy_hash"  # Not used in simple version
            )
            db.add(default_user)
            db.commit()
    finally:
        db.close()

# Dependency to get database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()