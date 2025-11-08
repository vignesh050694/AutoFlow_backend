"""
Main FastAPI application module for AutoFlow backend.
Initializes the FastAPI app with CORS middleware and routing configuration.
"""
import logging
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http import models
from config import settings
from routers import fields, pdf
from services.cache_service import CacheService
from services.vector_search_service import VectorSearchService
from services.llm_service import LLMService

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),  # Console output
    ]
)

logger = logging.getLogger(__name__)

# Initialize Qdrant client
qdrant_client: Optional[QdrantClient] = None
openai_client: Optional[OpenAI] = None
cache_service: Optional[CacheService] = None
vector_search_service: Optional[VectorSearchService] = None
llm_service: Optional[LLMService] = None

try:
    logger.info(f"Connecting to Qdrant at {settings.QDRANT_URL}")
    qdrant_client = QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
        timeout=10
    )
    
    # Test connection by getting collections
    collections = qdrant_client.get_collections()
    logger.info(f"Successfully connected to Qdrant. Collections: {len(collections.collections)}")
    
    # Check if our collection exists, if not we'll create it later when needed
    collection_exists = any(
        col.name == settings.QDRANT_COLLECTION_NAME 
        for col in collections.collections
    )
    
    if collection_exists:
        logger.info(f"Collection '{settings.QDRANT_COLLECTION_NAME}' already exists")
    else:
        logger.info(f"Collection '{settings.QDRANT_COLLECTION_NAME}' will be created on first use")
        
except Exception as e:
    logger.error(f"Failed to connect to Qdrant: {str(e)}")
    logger.warning("Document processing features will be unavailable")
    qdrant_client = None

# Initialize OpenAI client
try:
    if settings.OPENAI_API_KEY:
        logger.info("Initializing OpenAI client")
        openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
        logger.info("Successfully initialized OpenAI client")
    else:
        logger.warning("OPENAI_API_KEY not set. LLM features will be unavailable")
        openai_client = None
except Exception as e:
    logger.error(f"Failed to initialize OpenAI client: {str(e)}")
    logger.warning("LLM features will be unavailable")
    openai_client = None

# Initialize services
try:
    # Initialize cache service
    logger.info(f"Initializing CacheService with TTL={settings.CACHE_TTL_SECONDS}s")
    cache_service = CacheService(ttl_seconds=settings.CACHE_TTL_SECONDS)
    logger.info("Successfully initialized CacheService")
    
    # Initialize vector search service if Qdrant and OpenAI are available
    if qdrant_client and openai_client:
        logger.info("Initializing VectorSearchService")
        vector_search_service = VectorSearchService(
            qdrant_client=qdrant_client,
            openai_client=openai_client,
            cache=cache_service,
            top_k=settings.VECTOR_SEARCH_TOP_K,
            similarity_threshold=settings.SIMILARITY_THRESHOLD
        )
        logger.info("Successfully initialized VectorSearchService")
    else:
        logger.warning("Skipping VectorSearchService initialization (missing dependencies)")
    
    # Initialize LLM service if OpenAI is available
    if openai_client:
        logger.info("Initializing LLMService")
        llm_service = LLMService(
            openai_client=openai_client,
            model=settings.OPENAI_MODEL,
            max_retries=settings.OPENAI_MAX_RETRIES,
            timeout=settings.OPENAI_TIMEOUT_SECONDS
        )
        logger.info("Successfully initialized LLMService")
    else:
        logger.warning("Skipping LLMService initialization (missing OpenAI client)")
        
except Exception as e:
    logger.error(f"Failed to initialize services: {str(e)}")
    logger.warning("Some features may be unavailable")

# Initialize FastAPI application
app = FastAPI(
    title="AutoFlow Backend API",
    description="Backend API for AutoFlow form autofill system",
    version="0.1.0",
)

# Store clients and services in app state for access in routes
app.state.qdrant_client = qdrant_client
app.state.openai_client = openai_client
app.state.cache_service = cache_service
app.state.vector_search_service = vector_search_service
app.state.llm_service = llm_service

# Configure CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(fields.router)
app.include_router(pdf.router)

from routers import knowledge, profiles
app.include_router(knowledge.router)
app.include_router(profiles.router)


@app.get("/")
async def root():
    """Root endpoint for health check."""
    return {
        "message": "AutoFlow Backend API",
        "status": "running",
        "version": "0.1.0"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True
    )
