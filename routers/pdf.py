"""
PDF Router
Handles PDF upload and filling endpoints
"""
import logging
import uuid
from typing import Optional
from pathlib import Path
from io import BytesIO

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from services.pdf_service import pdf_service
from services.image_pdf_service import image_pdf_service
from models.schemas import FormField

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/pdf", tags=["PDF"])

# Temporary storage for uploaded PDFs (in production, use cloud storage)
PDF_STORAGE_DIR = Path("uploads/pdfs")
PDF_STORAGE_DIR.mkdir(parents=True, exist_ok=True)


class PDFUploadResponse(BaseModel):
    """Response model for PDF upload"""
    pdf_id: str
    fields: list[FormField]
    message: str
    field_count: int


class PDFFillRequest(BaseModel):
    """Request model for PDF filling"""
    pdf_id: str
    user_id: str
    prompt: Optional[str] = None


@router.post("/upload", response_model=PDFUploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    user_id: str = Form(...),
    prompt: Optional[str] = Form(None)
):
    """
    Upload PDF and extract form fields
    
    Args:
        file: PDF file to upload
        user_id: User ID for profile matching
        prompt: Optional custom instructions
        
    Returns:
        PDFUploadResponse with extracted fields
    """
    try:
        # Validate file type
        if not file.filename or not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="File must be a PDF")
        
        # Read file content
        content = await file.read()
        pdf_file = BytesIO(content)
        
        # Generate unique PDF ID
        pdf_id = str(uuid.uuid4())
        
        # Save PDF to storage first (needed for vision model)
        pdf_path = PDF_STORAGE_DIR / f"{pdf_id}.pdf"
        with open(pdf_path, 'wb') as f:
            f.write(content)
        
        # Reset file pointer
        pdf_file.seek(0)
        
        # Try to extract fillable form fields first
        is_fillable_pdf = pdf_service.validate_pdf(pdf_file)
        
        if is_fillable_pdf:
            # Regular fillable PDF - use existing approach
            logger.info(f"Processing fillable PDF: {pdf_id}")
            pdf_file.seek(0)
            try:
                fields_data = pdf_service.extract_pdf_fields(pdf_file, pdf_path=pdf_path)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        else:
            # Non-fillable PDF - use image-based approach
            logger.info(f"Processing non-fillable PDF with image-based approach: {pdf_id}")
            
            if not image_pdf_service:
                raise HTTPException(
                    status_code=400,
                    detail="This PDF has no fillable form fields. Image-based PDF processing is not available."
                )
            
            try:
                # Use Qwen VL to detect fields
                detected_fields = image_pdf_service.detect_fields_from_pdf(pdf_path)
                
                # Convert to standard field format
                fields_data = []
                for field in detected_fields:
                    fields_data.append({
                        'name': field['field_name'],
                        'id': field['field_name'],
                        'type': field['field_type'],
                        'label': field['label'],
                        'placeholder': field.get('description', ''),
                        'fieldPattern': 'simple',
                        'interactionHint': 'direct',
                        'addButtonText': None,
                        'value': '',
                        # Store position for later use
                        '_position': field['position'],
                        '_page': field['page']
                    })
                
            except Exception as e:
                logger.error(f"Error detecting fields from non-fillable PDF: {str(e)}")
                raise HTTPException(
                    status_code=400,
                    detail=f"Could not detect form fields in this PDF: {str(e)}"
                )
        
        if not fields_data:
            raise HTTPException(
                status_code=400,
                detail="No text fields found in PDF. Please upload a fillable PDF form."
            )
        
        logger.info(f"PDF uploaded successfully: {pdf_id}, {len(fields_data)} fields")
        
        # Convert to FormField models
        fields = [FormField(**field) for field in fields_data]
        
        return PDFUploadResponse(
            pdf_id=pdf_id,
            fields=fields,
            message=f"Successfully extracted {len(fields)} text fields",
            field_count=len(fields)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading PDF: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")


@router.post("/fill")
async def fill_pdf(request: PDFFillRequest):
    """
    Fill PDF with user profile data
    
    Args:
        request: PDFFillRequest with pdf_id and user_id
        
    Returns:
        Filled PDF as streaming response
    """
    try:
        # Get PDF path
        pdf_path = PDF_STORAGE_DIR / f"{request.pdf_id}.pdf"
        
        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail="PDF not found")
        
        # Check if this is a fillable PDF or needs image-based approach
        with open(pdf_path, 'rb') as f:
            pdf_check = BytesIO(f.read())
        
        is_fillable = pdf_service.validate_pdf(pdf_check)
        
        if is_fillable:
            # Regular fillable PDF - extract fields normally
            logger.info("Processing fillable PDF")
            pdf_check.seek(0)
            fields_data = pdf_service.extract_pdf_fields(pdf_check, pdf_path=pdf_path)
        else:
            # Non-fillable PDF - use image-based detection
            logger.info("Processing non-fillable PDF with vision model")
            
            if not image_pdf_service:
                raise HTTPException(
                    status_code=400,
                    detail="This PDF has no fillable form fields. Image-based processing is not available."
                )
            
            # Detect fields using vision model
            detected_fields = image_pdf_service.detect_fields_from_pdf(pdf_path)
            
            # Convert to standard field format
            fields_data = []
            for field in detected_fields:
                fields_data.append({
                    'name': field['field_name'],
                    'id': field['field_name'],
                    'type': field['field_type'],
                    'label': field['label'],
                    'placeholder': field.get('description', ''),
                    'fieldPattern': 'simple',
                    'interactionHint': 'direct',
                    'addButtonText': None,
                    'value': '',
                    '_position': field['position'],
                    '_page': field['page']
                })
        
        if not fields_data:
            raise HTTPException(status_code=400, detail="No fields found in PDF")
        
        # Get services from app state
        from fastapi import Request as FastAPIRequest
        from starlette.requests import Request as StarletteRequest
        
        # Access app state (we'll need to inject this via dependency)
        # For now, we'll use a simpler approach
        
        # Convert fields to FormField models
        fields = [FormField(**field) for field in fields_data]
        
        # Get profile chunks using vector search
        logger.info(f"Searching profile data for user: {request.user_id}")
        
        # Import here to avoid circular dependency
        from main import app
        vector_search_service = app.state.vector_search_service
        llm_service = app.state.llm_service
        
        if not vector_search_service or not llm_service:
            raise HTTPException(
                status_code=503,
                detail="LLM or Vector Search service unavailable"
            )
        
        # Search for relevant profile data
        profile_chunks = await vector_search_service.search_relevant_chunks(
            user_id=request.user_id,
            fields=fields,
            top_k=10
        )
        
        if not profile_chunks:
            raise HTTPException(
                status_code=404,
                detail="No profile data found for user. Please upload your resume first."
            )
        
        # Use LLM to match fields to user data
        logger.info(f"Generating suggestions for {len(fields)} PDF fields")
        
        # Get suggestions from LLM
        suggestions = await llm_service.generate_field_values(
            fields=fields,
            profile_chunks=profile_chunks
        )
        
        # Build field values dictionary
        field_values = {}
        for suggestion in suggestions:
            if suggestion.suggested_value:
                # Handle different value types (string, list, dict)
                if isinstance(suggestion.suggested_value, list):
                    # For array fields, join with comma
                    field_values[suggestion.field_identifier] = ", ".join(str(v) for v in suggestion.suggested_value)
                elif isinstance(suggestion.suggested_value, dict):
                    # For nested objects, convert to string representation
                    field_values[suggestion.field_identifier] = str(suggestion.suggested_value)
                else:
                    # For simple strings
                    field_values[suggestion.field_identifier] = str(suggestion.suggested_value)
        
        logger.info(f"Filling {len(field_values)} fields in PDF")
        
        # Check if this is a fillable PDF or needs image-based approach
        with open(pdf_path, 'rb') as f:
            pdf_check = BytesIO(f.read())
        
        is_fillable = pdf_service.validate_pdf(pdf_check)
        
        if is_fillable:
            # Use regular PDF filling
            filled_pdf_bytes = pdf_service.fill_pdf_fields(pdf_path, field_values)
        else:
            # Use image-based filling
            if not image_pdf_service:
                raise HTTPException(
                    status_code=500,
                    detail="Image-based PDF service not available"
                )
            
            # Need to re-detect fields to get positions
            detected_fields = image_pdf_service.detect_fields_from_pdf(pdf_path)
            
            filled_pdf_bytes = image_pdf_service.fill_pdf_with_images(
                pdf_path=pdf_path,
                fields=detected_fields,
                field_values=field_values
            )
        
        # Return as streaming response
        return StreamingResponse(
            BytesIO(filled_pdf_bytes),
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename=filled_{request.pdf_id}.pdf"
            }
        )
        
    except HTTPException:
        raise
    except ValueError as e:
        # Handle validation errors with clear message
        logger.error(f"PDF validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error filling PDF: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to fill PDF: {str(e)}")


@router.get("/test")
async def test_pdf_endpoint():
    """Test endpoint to verify PDF router is working"""
    return {
        "status": "ok",
        "message": "PDF endpoints are ready",
        "storage_dir": str(PDF_STORAGE_DIR)
    }
