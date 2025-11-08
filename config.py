"""
Configuration module for AutoFlow backend.
Loads environment variables and provides application settings.
"""
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Database Configuration
    DATABASE_URL: str = "postgresql://user:password@localhost:5432/autoflow_db"
    
    # File Storage Configuration
    UPLOAD_DIR: str = "./uploads"
    MAX_FILE_SIZE_MB: int = 10
    
    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    # CORS Configuration
    ALLOWED_ORIGINS: list = [
        "chrome-extension://*",
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8000",
    ]
    
    # OpenAI Configuration
    OPENAI_API_KEY: str = ""
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_TIMEOUT_SECONDS: int = 60  # Increased timeout to 60 seconds
    OPENAI_MAX_RETRIES: int = 0  # No retries
    
    # Qdrant Configuration
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION_NAME: str = "profile_documents"
    
    # Chunking Configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))  # 512 tokens as per requirements
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))  # Small overlap for coherence
    
    # JWT Authentication Configuration
    JWT_SECRET_KEY: str = "your-secret-key-change-in-production"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRATION_HOURS: int = 24
    
    # Cache Configuration
    CACHE_TTL_SECONDS: int = 300
    
    # Vector Search Configuration
    VECTOR_SEARCH_TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.7
    
    # Performance Configuration
    REQUEST_TIMEOUT_SECONDS: int = 15
    
    # FastRouter API Configuration
    FAST_ROUTER_API_KEY: str = os.getenv("FAST_ROUTER_API_KEY", "")
    
    @property
    def MAX_FILE_SIZE_BYTES(self) -> int:
        """Calculate max file size in bytes."""
        return self.MAX_FILE_SIZE_MB * 1024 * 1024
    
    @property
    def upload_dir_path(self) -> Path:
        """Get upload directory as Path object."""
        return Path(self.UPLOAD_DIR)
    
    def ensure_upload_dir(self):
        """Ensure upload directory exists."""
        self.upload_dir_path.mkdir(parents=True, exist_ok=True)
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
settings.ensure_upload_dir()
