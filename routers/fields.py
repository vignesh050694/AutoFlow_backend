"""
Fields router for handling form field data submissions.
"""
import logging
import time
from uuid import UUID
from fastapi import APIRouter, HTTPException, status, Depends, Request
from openai import OpenAI
from qdrant_client import QdrantClient
from models.schemas import FieldDataRequest, AutofillResponse, AutofillSuggestion
from services.vector_search_service import VectorSearchService
from services.llm_service import LLMService
from services.cache_service import CacheService
from config import settings

router = APIRouter(
    prefix="/api/fields",
    tags=["fields"]
)

# Configure logger for this module
logger = logging.getLogger(__name__)

# Initialize services (will be created once at module load)
_cache_service = None
_vector_search_service = None
_llm_service = None


def get_services(request: Request):
    """
    Dependency to get or initialize services.
    Services are initialized lazily and reused across requests.
    """
    global _cache_service, _vector_search_service, _llm_service
    
    # Initialize cache service if not already done
    if _cache_service is None:
        _cache_service = CacheService(ttl_seconds=settings.CACHE_TTL_SECONDS)
        logger.info("Initialized CacheService")
    
    # Get Qdrant client from app state
    qdrant_client: QdrantClient = request.app.state.qdrant_client
    
    if qdrant_client is None:
        logger.error("Qdrant client not available in app state")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Search service unavailable"
        )
    
    # Initialize OpenAI client
    openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
    logger.debug("Initialized OpenAI client")
    
    # Initialize vector search service if not already done
    if _vector_search_service is None:
        _vector_search_service = VectorSearchService(
            qdrant_client=qdrant_client,
            openai_client=openai_client,
            cache=_cache_service,
            top_k=settings.VECTOR_SEARCH_TOP_K,
            similarity_threshold=settings.SIMILARITY_THRESHOLD
        )
        logger.info("Initialized VectorSearchService")
    
    # Initialize LLM service if not already done
    if _llm_service is None:
        _llm_service = LLMService(
            openai_client=openai_client,
            model=settings.OPENAI_MODEL,
            max_retries=settings.OPENAI_MAX_RETRIES,
            timeout=settings.OPENAI_TIMEOUT_SECONDS
        )
        logger.info("Initialized LLMService")
    
    return {
        "vector_search": _vector_search_service,
        "llm": _llm_service
    }


@router.post("/", status_code=status.HTTP_200_OK, response_model=AutofillResponse)
async def receive_field_data(
    field_data: FieldDataRequest,
    request: Request,
    services: dict = Depends(get_services)
):
    """
    Receive form field data and generate autofill suggestions.
    
    Uses a single hardcoded user for MVP.
    Uses vector search to find relevant profile information, then uses an LLM 
    to generate appropriate field values.
    
    Args:
        field_data: Form field data including URL and field details
        request: FastAPI request object
        services: Injected services (vector search and LLM)
        
    Returns:
        AutofillResponse with suggestions, message, and processing time
        
    Raises:
        HTTPException 500: If vector search or LLM generation fails
        HTTPException 503: If Qdrant service is unavailable
    """
    start_time = time.time()
    
    # Use hardcoded user ID for single user MVP (matches data storage)
    user_id = UUID("00000000-0000-0000-0000-000000000001")
    
    # Log the incoming request data
    logger.info("=== INCOMING REQUEST DATA ===")
    logger.info(f"URL: {field_data.url}")
    logger.info(f"Fields count: {len(field_data.fields)}")
    logger.info(f"Profile ID: {field_data.profile_id or 'default'}")
    logger.info(f"Raw request body: {field_data.model_dump_json()}")
    logger.info("=== END REQUEST DATA ===")
    
    logger.info(
        f"Received autofill request for URL: {field_data.url} "
        f"with {len(field_data.fields)} fields"
    )
    
    # Log detailed field information
    for i, field in enumerate(field_data.fields, 1):
        logger.info(
            f"Field {i}: type='{field.type}', name='{field.name}', "
            f"id='{field.id}', label='{field.label}', placeholder='{field.placeholder}'"
        )
    
    try:
        vector_search_service: VectorSearchService = services["vector_search"]
        llm_service: LLMService = services["llm"]
        
        # Step 1: Search for relevant profile chunks
        profile_log = field_data.profile_id if field_data.profile_id else "default"
        logger.info(f"Searching for relevant profile chunks for user {user_id}, profile {profile_log}")
        
        try:
            profile_chunks = await vector_search_service.search_relevant_chunks(
                user_id=user_id,
                fields=field_data.fields,
                profile_id=field_data.profile_id
            )
            
            logger.info(f"Found {len(profile_chunks)} relevant profile chunks")
            
            # Log details about found chunks
            if profile_chunks:
                avg_similarity = sum(chunk.similarity_score for chunk in profile_chunks) / len(profile_chunks)
                logger.info(f"Average similarity score: {avg_similarity:.3f}")
                logger.info(f"Total chunks found: {len(profile_chunks)}")
                logger.info(f"Source files: {set(chunk.filename for chunk in profile_chunks)}")
            
        except Exception as e:
            logger.error(f"Vector search failed: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Search service error"
            )
        
        # Step 2: Handle case when no profile documents exist
        # For MVP with single user, proceed with empty chunks (no profile documents required)
        if not profile_chunks:
            logger.info(f"No profile chunks found, proceeding with empty chunks for MVP")
            profile_chunks = []
        
        # Step 3: Generate field values using LLM
        logger.info(f"Generating field values using LLM for {len(field_data.fields)} fields")
        
        try:
            suggestions = await llm_service.generate_field_values(
                fields=field_data.fields,
                profile_chunks=profile_chunks
            )
            
            logger.info(f"Generated {len(suggestions)} autofill suggestions")
            
            # Log details about generated suggestions
            if suggestions:
                avg_confidence = sum(suggestion.confidence for suggestion in suggestions) / len(suggestions)
                logger.debug(f"Average suggestion confidence: {avg_confidence:.3f}")
                logger.debug(f"Suggestions by field: {[(s.field_identifier, f'{s.confidence:.3f}') for s in suggestions[:5]]}")
            
        except Exception as e:
            logger.error(f"LLM generation failed: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Generation service error"
            )
        
        # Step 4: Calculate processing time and return response
        processing_time_ms = int((time.time() - start_time) * 1000)
        
        logger.info(
            f"Successfully generated autofill suggestions for user {user_id} "
            f"in {processing_time_ms}ms"
        )
        
        # Log response summary
        logger.debug(
            f"Response summary: {len(suggestions)} suggestions, "
            f"processing_time={processing_time_ms}ms"
        )
        
        return AutofillResponse(
            suggestions=suggestions,
            message=None,
            processing_time_ms=processing_time_ms
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
        
    except Exception as e:
        # Catch any unexpected errors
        processing_time_ms = int((time.time() - start_time) * 1000)
        logger.error(
            f"Unexpected error processing autofill request for user {user_id}: {str(e)}",
            exc_info=True
        )
        logger.debug(f"Request failed after {processing_time_ms}ms")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing your request"
        )
