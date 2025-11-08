"""
File storage service for handling file uploads and validation.
"""
import os
from uuid import uuid4
from pathlib import Path
from typing import List, Tuple
from fastapi import UploadFile, HTTPException, status
from sqlalchemy.orm import Session
from config import settings
from database import ProfileDocument


class FileStorageService:
    """Service for handling file storage operations."""
    
    ALLOWED_MIME_TYPES = ["application/pdf"]
    MAX_FILE_SIZE = settings.MAX_FILE_SIZE_BYTES
    
    def __init__(self, db: Session):
        """Initialize file storage service with database session."""
        self.db = db
        self.upload_dir = settings.upload_dir_path
        
    def validate_file_type(self, file: UploadFile) -> None:
        """
        Validate that the uploaded file is a PDF.
        
        Args:
            file: The uploaded file to validate
            
        Raises:
            HTTPException: If file type is not PDF (HTTP 415)
        """
        if file.content_type not in self.ALLOWED_MIME_TYPES:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported file type. Only PDF files are allowed. Received: {file.content_type}"
            )
    
    def validate_file_size(self, file_size: int) -> None:
        """
        Validate that the file size is within the allowed limit.
        
        Args:
            file_size: Size of the file in bytes
            
        Raises:
            HTTPException: If file exceeds size limit (HTTP 413)
        """
        if file_size > self.MAX_FILE_SIZE:
            max_size_mb = self.MAX_FILE_SIZE / (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File size exceeds the maximum allowed size of {max_size_mb}MB"
            )
    
    def generate_unique_filename(self, original_filename: str) -> str:
        """
        Generate a unique filename to prevent overwrites.
        
        Args:
            original_filename: The original filename from upload
            
        Returns:
            A unique filename with UUID prefix
        """
        file_extension = Path(original_filename).suffix
        unique_id = uuid4()
        return f"{unique_id}{file_extension}"
    
    async def save_file(self, file: UploadFile, user_id: str) -> Tuple[str, str, int]:
        """
        Save uploaded file to disk.
        
        Args:
            file: The uploaded file
            user_id: ID of the user uploading the file
            
        Returns:
            Tuple of (unique_filename, file_path, file_size)
        """
        # Generate unique filename
        unique_filename = self.generate_unique_filename(file.filename)
        
        # Create user-specific directory
        user_dir = self.upload_dir / str(user_id)
        user_dir.mkdir(parents=True, exist_ok=True)
        
        # Full file path
        file_path = user_dir / unique_filename
        
        # Read and save file
        content = await file.read()
        file_size = len(content)
        
        # Validate file size
        self.validate_file_size(file_size)
        
        # Write file to disk
        with open(file_path, "wb") as f:
            f.write(content)
        
        return unique_filename, str(file_path), file_size
    
    def store_file_metadata(
        self,
        user_id: str,
        filename: str,
        file_path: str,
        file_size: int
    ) -> ProfileDocument:
        """
        Store file metadata in database.
        
        Args:
            user_id: ID of the user
            filename: Original filename
            file_path: Path where file is stored
            file_size: Size of file in bytes
            
        Returns:
            Created ProfileDocument instance
        """
        profile_doc = ProfileDocument(
            user_id=user_id,
            filename=filename,
            file_path=file_path,
            file_size=file_size
        )
        
        self.db.add(profile_doc)
        self.db.commit()
        self.db.refresh(profile_doc)
        
        return profile_doc
    
    async def upload_files(
        self,
        files: List[UploadFile],
        user_id: str
    ) -> List[ProfileDocument]:
        """
        Upload multiple files for a user.
        
        Args:
            files: List of files to upload
            user_id: ID of the user uploading files
            
        Returns:
            List of created ProfileDocument instances
        """
        uploaded_documents = []
        
        for file in files:
            # Validate file type
            self.validate_file_type(file)
            
            # Save file to disk
            unique_filename, file_path, file_size = await self.save_file(file, user_id)
            
            # Store metadata in database
            profile_doc = self.store_file_metadata(
                user_id=user_id,
                filename=file.filename,
                file_path=file_path,
                file_size=file_size
            )
            
            uploaded_documents.append(profile_doc)
        
        return uploaded_documents
