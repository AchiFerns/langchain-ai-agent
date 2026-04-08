import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

# Identify the base directory
BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    # --- Project Metadata ---
    PROJECT_NAME: str = "LangChain AI Assistant"
    DEBUG: bool = True
    
    # --- API Keys ---
    # Only Gemini is required for the "Brain"
    GOOGLE_API_KEY: str
    TAVILY_API_KEY: str = "" # Optional: for web search tool

    # --- Model Configurations ---
    GEMINI_MODEL: str = "gemini-2.5-flash" 
    
    # Local Embedding Model (No API key needed)
    # This model will download automatically on first run
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Vector Store & Storage ---
    VECTOR_STORE_PATH: str = str(BASE_DIR / "data" / "vector_db")
    UPLOAD_DIR: str = str(BASE_DIR / "data" / "uploads")

    # --- Memory Settings ---
    MEMORY_WINDOW_SIZE: int = 5

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore" # Prevents crashing if extra keys are in .env
    )

settings = Settings()

# Ensure directories exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.VECTOR_STORE_PATH, exist_ok=True)