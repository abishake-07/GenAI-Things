from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from app.database import create_tables
from app.routers import tasks_simple as tasks
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Create FastAPI app
app = FastAPI(
    title="Tudu - Smart Task & Budget Manager",
    description="A FastAPI application for task management and budget tracking with AI integration",
    version="1.0.0"
)

# Initialize database tables
create_tables()

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(tasks.router, prefix="/api/tasks", tags=["tasks"])

# Static files and templates - using absolute paths
BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

# Only mount if directories exist
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Basic routes
@app.get("/")
async def read_root(request: Request):
    """Home page - serve simple tasks dashboard"""
    try:
        return templates.TemplateResponse("simple_dashboard.html", {"request": request})
    except Exception as e:
        return {"error": f"Template error: {str(e)}", "message": "Dashboard temporarily unavailable"}

@app.get("/test")
async def test_route():
    """Simple test route"""
    return {"message": "Test route working!", "status": "ok"}

@app.get("/api")
async def api_root():
    """API root with basic message"""
    return {"message": "Welcome to Tudu API!", "status": "running"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Tudu API is running"}