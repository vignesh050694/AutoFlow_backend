"""
Knowledge Base router for handling user information storage.
"""
import logging
import os
import tempfile
from uuid import UUID
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request, status, UploadFile, File, Form
from models.schemas import AddStoryRequest, AddStoryResponse

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/knowledge",
    tags=["knowledge-base"]
)


@router.post("/add-story", response_model=AddStoryResponse, status_code=status.HTTP_201_CREATED)
async def add_story_to_knowledge_base(
    request: Request,
    data: AddStoryRequest,
    user_id: str = "00000000-0000-0000-0000-000000000001"  # TODO: Replace with actual auth
):
    """
    Add user information to knowledge base in story format.
    
    This endpoint:
    1. Takes structured information from the user (dict format)
    2. Converts it to a coherent story using GPT (optional)
    3. Generates embeddings
    4. Stores in Qdrant vector database for semantic search
    
    Args:
        request: FastAPI request object to access app state
        data: AddStoryRequest with user information
        user_id: UUID of the user (from auth token in production)
        
    Returns:
        AddStoryResponse with success status, story text, and chunk ID
        
    Raises:
        HTTPException 503: If required services are unavailable
        HTTPException 500: If processing fails
    """
    # Get services from app state
    openai_client = request.app.state.openai_client
    qdrant_client = request.app.state.qdrant_client
    
    if not openai_client or not qdrant_client:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Required services (OpenAI or Qdrant) are not available"
        )
    
    # Import here to avoid circular imports
    from services.story_service import StoryService
    
    try:
        # Initialize story service
        story_service = StoryService(
            openai_client=openai_client,
            qdrant_client=qdrant_client
        )
        
        # Convert user_id to UUID
        try:
            user_uuid = UUID(user_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid user_id format"
            )
        
        # Process and store the information
        result = await story_service.process_and_store(
            user_input=data.data,
            user_id=user_uuid,
            skip_story_generation=data.skip_story_generation,
            profile_id=data.profile_id
        )
        
        profile_log = data.profile_id if data.profile_id else "default"
        logger.info(f"Successfully added story to knowledge base for user {user_id}, profile {profile_log} ({result['chunk_count']} chunks)")
        
        return AddStoryResponse(
            success=True,
            message="Successfully added information to knowledge base",
            story_text=result["story_text"],
            chunk_ids=result["chunk_ids"],
            chunk_count=result["chunk_count"]
        )
        
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error adding story to knowledge base: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to add information to knowledge base: {str(e)}"
        )


@router.post("/upload-pdf", response_model=AddStoryResponse, status_code=status.HTTP_201_CREATED)
async def upload_pdf_to_knowledge_base(
    request: Request,
    file: UploadFile = File(..., description="PDF file to process and store"),
    user_id: str = Form(default="00000000-0000-0000-0000-000000000001"),
    profile_id: str = Form(default=None, description="Profile ID to associate with the PDF")
):
    """
    Upload PDF to knowledge base - extracts text as story using vision model.
    
    This endpoint:
    1. Accepts a PDF file upload
    2. Uses PyPDF2 to extract text + Qwen VL vision model to rewrite as coherent story
    3. Generates embeddings
    4. Stores in Qdrant vector database for semantic search
    
    Args:
        request: FastAPI request object to access app state
        file: PDF file to upload
        user_id: UUID of the user (from auth token in production)
        
    Returns:
        AddStoryResponse with success status, story text, and chunk ID
        
    Raises:
        HTTPException 400: If file is not a PDF
        HTTPException 503: If required services are unavailable
        HTTPException 500: If processing fails
    """
    # Validate file type
    if not file.filename or not file.filename.lower().endswith('.pdf'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported"
        )
    
    # Get services from app state
    openai_client = request.app.state.openai_client
    qdrant_client = request.app.state.qdrant_client
    
    if not openai_client or not qdrant_client:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Required services (OpenAI or Qdrant) are not available"
        )
    
    # Save uploaded file temporarily
    temp_file_path = None
    try:
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
        
        logger.info(f"Saved uploaded PDF temporarily: {temp_file_path}")
        
        # Import here to avoid circular imports
        from services.story_service import StoryService
        
        # Initialize story service
        story_service = StoryService(
            openai_client=openai_client,
            qdrant_client=qdrant_client
        )
        
        # Convert user_id to UUID
        try:
            user_uuid = UUID(user_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid user_id format"
            )
        
        # Process PDF and store
        result = await story_service.process_pdf_and_store(
            file_path=temp_file_path,
            user_id=user_uuid,
            profile_id=profile_id
        )
        
        profile_log = profile_id if profile_id else "default"
        logger.info(f"Successfully added PDF to knowledge base for user {user_id}, profile {profile_log} ({result['chunk_count']} chunks)")
        
        return AddStoryResponse(
            success=True,
            message=f"Successfully processed PDF '{file.filename}' and added to knowledge base",
            story_text=result["story_text"],
            chunk_ids=result["chunk_ids"],
            chunk_count=result["chunk_count"]
        )
        
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error processing PDF: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process PDF: {str(e)}"
        )
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
                logger.info(f"Cleaned up temporary file: {temp_file_path}")
            except Exception as e:
                logger.warning(f"Failed to delete temporary file {temp_file_path}: {str(e)}")
