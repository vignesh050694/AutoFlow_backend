"""
Document Processing Service for AutoFlow backend.
Handles PDF processing using traditional extraction + vision model rewriting.
"""
import logging
import re
from pathlib import Path
from typing import Optional, List, Dict
from uuid import UUID
from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
from sqlalchemy.orm import Session
from database import DocumentChunk
from config import settings
from services.fastrouter_service import FastRouterService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessingService:
    """Service for processing PDF documents using hybrid approach."""
    
    def __init__(self, db: Optional[Session] = None):
        """
        Initialize the document processing service.
        
        Args:
            db: Optional database session for storing chunks
        """
        self.db = db
        self.chunk_size = settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP
        self.fastrouter_service = FastRouterService()
        
        # Initialize tiktoken encoder for token counting
        self.encoding = tiktoken.get_encoding("cl100k_base")
        
        # Initialize LangChain text splitter with semantic boundaries
        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],  # Split on semantic boundaries
            keep_separator=True
        )
    
    def extract_text_from_pdf(self, file_path: str) -> Optional[str]:
        """
        Process PDF using Qwen VL vision model directly to extract and rewrite as story.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Processed story text, or None if processing fails
            
        Raises:
            FileNotFoundError: If the PDF file does not exist
            ValueError: If processing fails
        """
        pdf_path = Path(file_path)
        
        # Check if file exists
        if not pdf_path.exists():
            logger.error(f"PDF file not found: {file_path}")
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        try:
            logger.info(f"Processing PDF with Qwen VL vision model: {file_path}")
            
            # Use vision model directly to extract and rewrite as story
            story_text = self.fastrouter_service.process_pdf_with_vision_model(file_path)
            
            if not story_text or not story_text.strip():
                logger.warning(f"Vision model failed to extract story from PDF")
                return ""
            
            # Preprocess the story text
            cleaned_story = self._preprocess_text(story_text)
            
            logger.info(f"Successfully processed PDF with vision model: {len(cleaned_story)} characters from {file_path}")
            return cleaned_story
            
        except Exception as e:
            logger.error(f"Unexpected error processing PDF {file_path}: {str(e)}")
            raise ValueError(f"Error processing PDF file: {str(e)}")
    
    def _extract_text_traditional(self, file_path: str) -> Optional[str]:
        """
        Extract text content from a PDF file using PyPDF2.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Extracted text content as a string, or None if extraction fails
        """
        pdf_path = Path(file_path)
        
        try:
            # Open and read the PDF file
            reader = PdfReader(str(pdf_path))
            
            # Check if PDF has pages
            if len(reader.pages) == 0:
                logger.warning(f"PDF file is empty (no pages): {file_path}")
                return ""
            
            # Extract text from all pages
            extracted_text = []
            for page_num, page in enumerate(reader.pages, start=1):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        extracted_text.append(page_text)
                    else:
                        logger.warning(f"No text extracted from page {page_num} of {file_path}")
                except Exception as e:
                    logger.warning(f"Error extracting text from page {page_num} of {file_path}: {str(e)}")
                    continue
            
            # Combine all page text
            full_text = "\n\n".join(extracted_text)
            
            # Check if any text was extracted
            if not full_text.strip():
                logger.warning(f"No text content extracted from PDF: {file_path}")
                return ""
            
            return full_text
            
        except PdfReadError as e:
            logger.error(f"Corrupted or invalid PDF file: {file_path} - {str(e)}")
            raise ValueError(f"Corrupted or invalid PDF file: {str(e)}")
        except Exception as e:
            logger.error(f"Unexpected error extracting text from PDF {file_path}: {str(e)}")
            raise ValueError(f"Error processing PDF file: {str(e)}")
    
    def _preprocess_text(self, text: str) -> str:
        """
        Clean and normalize extracted text content.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned and normalized text
        """
        if not text:
            return ""
        
        # Normalize line breaks (convert all to \n)
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # Remove excessive whitespace while preserving paragraph structure
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Replace more than 2 consecutive newlines with 2 newlines (preserve paragraphs)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove leading/trailing whitespace from each line
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        # Remove leading and trailing whitespace from entire text
        text = text.strip()
        
        return text
    
    def chunk_text(
        self, 
        text: str, 
        document_id: UUID, 
        page_number: Optional[int] = None
    ) -> List[DocumentChunk]:
        """
        Perform semantic chunking on extracted text and create DocumentChunk records.
        
        Args:
            text: The extracted and preprocessed text to chunk
            document_id: UUID of the parent ProfileDocument
            page_number: Optional page number for single-page chunking
            
        Returns:
            List of DocumentChunk objects created and stored in database
            
        Raises:
            ValueError: If text is empty or document_id is invalid
        """
        if not text or not text.strip():
            logger.warning(f"Empty text provided for chunking, document_id: {document_id}")
            return []
        
        if not document_id:
            raise ValueError("document_id is required for chunking")
        
        logger.info(f"Starting semantic chunking for document {document_id}")
        
        # Use LangChain's RecursiveCharacterTextSplitter to split text
        text_chunks = self.text_splitter.split_text(text)
        
        logger.info(f"Created {len(text_chunks)} chunks for document {document_id}")
        
        # Create DocumentChunk records
        chunk_records = []
        for chunk_index, chunk_text in enumerate(text_chunks):
            # Count tokens in this chunk using tiktoken
            token_count = len(self.encoding.encode(chunk_text))
            
            # Create DocumentChunk object
            chunk = DocumentChunk(
                document_id=document_id,
                chunk_index=chunk_index,
                chunk_text=chunk_text,
                page_number=page_number,
                token_count=token_count
            )
            
            chunk_records.append(chunk)
            
            logger.debug(
                f"Created chunk {chunk_index} for document {document_id}: "
                f"{token_count} tokens, {len(chunk_text)} characters"
            )
        
        # Store chunks in database if session is available
        if self.db:
            try:
                self.db.add_all(chunk_records)
                self.db.commit()
                logger.info(f"Successfully stored {len(chunk_records)} chunks in database")
            except Exception as e:
                self.db.rollback()
                logger.error(f"Error storing chunks in database: {str(e)}")
                raise
        else:
            logger.warning("No database session provided, chunks not persisted")
        
        return chunk_records
