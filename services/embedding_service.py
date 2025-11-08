"""
Embedding Service for AutoFlow backend.
Handles vector embedding generation using OpenAI API and storage in Qdrant.
"""
import logging
import time
from typing import List, Dict, Optional, Tuple
from uuid import UUID
from openai import OpenAI, APIError, RateLimitError, APIConnectionError
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from qdrant_client.http.exceptions import UnexpectedResponse
from sqlalchemy.orm import Session
from database import DocumentChunk, EmbeddingRecord
from config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating embeddings and storing them in Qdrant vector database."""
    
    def __init__(self, db: Optional[Session] = None):
        """
        Initialize the embedding service.
        
        Args:
            db: Optional database session for storing embedding records
            
        Raises:
            ValueError: If OpenAI API key is not configured
        """
        self.db = db
        
        # Validate OpenAI API key
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not configured in environment variables")
        
        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.embedding_model = settings.OPENAI_EMBEDDING_MODEL
        
        # Initialize Qdrant client
        self.qdrant_client = QdrantClient(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY
        )
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        
        # Batch processing configuration
        self.max_batch_size = 100
        
        # Retry configuration
        self.max_retries = 3
        self.retry_delays = [1, 2, 4]  # Exponential backoff in seconds
        
        logger.info(f"EmbeddingService initialized with model: {self.embedding_model}")
    
    def generate_embeddings(
        self, 
        chunks: List[DocumentChunk]
    ) -> List[Tuple[DocumentChunk, List[float]]]:
        """
        Generate vector embeddings for a list of document chunks using OpenAI API.
        
        Processes chunks in batches of up to 100 per API call for efficiency.
        Implements retry logic with exponential backoff for handling rate limits and transient errors.
        
        Args:
            chunks: List of DocumentChunk objects to generate embeddings for
            
        Returns:
            List of tuples containing (DocumentChunk, embedding_vector)
            
        Raises:
            ValueError: If chunks list is empty or contains invalid data
            APIError: If OpenAI API returns an error after all retries
        """
        if not chunks:
            logger.warning("Empty chunks list provided to generate_embeddings")
            return []
        
        logger.info(f"Generating embeddings for {len(chunks)} chunks")
        
        results = []
        
        # Process chunks in batches
        for batch_start in range(0, len(chunks), self.max_batch_size):
            batch_end = min(batch_start + self.max_batch_size, len(chunks))
            batch_chunks = chunks[batch_start:batch_end]
            
            logger.info(f"Processing batch {batch_start // self.max_batch_size + 1}: "
                       f"chunks {batch_start} to {batch_end - 1}")
            
            # Extract text from chunks for embedding
            batch_texts = [chunk.chunk_text for chunk in batch_chunks]
            
            # Generate embeddings with retry logic
            batch_embeddings = self._generate_embeddings_with_retry(batch_texts)
            
            # Pair chunks with their embeddings
            for chunk, embedding in zip(batch_chunks, batch_embeddings):
                results.append((chunk, embedding))
        
        logger.info(f"Successfully generated {len(results)} embeddings")
        return results
    
    def _generate_embeddings_with_retry(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings with retry logic and exponential backoff.
        
        Args:
            texts: List of text strings to generate embeddings for
            
        Returns:
            List of embedding vectors
            
        Raises:
            APIError: If all retry attempts fail
        """
        last_error = None
        
        for attempt in range(self.max_retries):
            try:
                # Call OpenAI embeddings API
                response = self.openai_client.embeddings.create(
                    model=self.embedding_model,
                    input=texts
                )
                
                # Extract embeddings from response
                embeddings = [item.embedding for item in response.data]
                
                if attempt > 0:
                    logger.info(f"Successfully generated embeddings after {attempt + 1} attempts")
                
                return embeddings
                
            except RateLimitError as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    delay = self.retry_delays[attempt]
                    logger.warning(
                        f"Rate limit exceeded (attempt {attempt + 1}/{self.max_retries}). "
                        f"Retrying in {delay} seconds..."
                    )
                    time.sleep(delay)
                else:
                    logger.error(f"Rate limit exceeded after {self.max_retries} attempts")
                    
            except APIConnectionError as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    delay = self.retry_delays[attempt]
                    logger.warning(
                        f"API connection error (attempt {attempt + 1}/{self.max_retries}). "
                        f"Retrying in {delay} seconds... Error: {str(e)}"
                    )
                    time.sleep(delay)
                else:
                    logger.error(f"API connection failed after {self.max_retries} attempts")
                    
            except APIError as e:
                last_error = e
                # Check if error is related to invalid API key
                if "invalid" in str(e).lower() and "api" in str(e).lower() and "key" in str(e).lower():
                    logger.error(f"Invalid OpenAI API key: {str(e)}")
                    raise ValueError(f"Invalid OpenAI API key: {str(e)}")
                
                if attempt < self.max_retries - 1:
                    delay = self.retry_delays[attempt]
                    logger.warning(
                        f"API error (attempt {attempt + 1}/{self.max_retries}). "
                        f"Retrying in {delay} seconds... Error: {str(e)}"
                    )
                    time.sleep(delay)
                else:
                    logger.error(f"API error after {self.max_retries} attempts: {str(e)}")
                    
            except Exception as e:
                last_error = e
                logger.error(f"Unexpected error generating embeddings: {str(e)}")
                if attempt < self.max_retries - 1:
                    delay = self.retry_delays[attempt]
                    logger.warning(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
                else:
                    logger.error(f"Failed after {self.max_retries} attempts")
        
        # If we get here, all retries failed
        error_msg = f"Failed to generate embeddings after {self.max_retries} attempts"
        if last_error:
            error_msg += f": {str(last_error)}"
        logger.error(error_msg)
        raise APIError(error_msg)
    
    def create_collection(self, vector_size: int = 1536):
        """
        Create a Qdrant collection for storing embeddings.
        
        Args:
            vector_size: Dimension of the embedding vectors (default: 1536 for text-embedding-3-small)
            
        Raises:
            Exception: If collection creation fails
        """
        try:
            # Check if collection already exists
            collections = self.qdrant_client.get_collections().collections
            collection_names = [col.name for col in collections]
            
            if self.collection_name in collection_names:
                logger.info(f"Collection '{self.collection_name}' already exists")
                return
            
            # Create new collection
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE
                )
            )
            
            logger.info(f"Successfully created collection '{self.collection_name}' "
                       f"with {vector_size} dimensions and cosine similarity")
            
        except Exception as e:
            logger.error(f"Error creating Qdrant collection: {str(e)}")
            raise
    
    def store_embeddings(
        self,
        embeddings_data: List[Tuple[DocumentChunk, List[float]]],
        user_id: UUID,
        filename: str
    ) -> List[EmbeddingRecord]:
        """
        Store embeddings in Qdrant vector database with metadata.
        
        Args:
            embeddings_data: List of tuples containing (DocumentChunk, embedding_vector)
            user_id: UUID of the user who owns the document
            filename: Original filename of the document
            
        Returns:
            List of EmbeddingRecord objects created in the database
            
        Raises:
            Exception: If storage fails after retries
        """
        if not embeddings_data:
            logger.warning("Empty embeddings_data provided to store_embeddings")
            return []
        
        logger.info(f"Storing {len(embeddings_data)} embeddings in Qdrant")
        
        # Ensure collection exists
        self.create_collection()
        
        # Prepare points for Qdrant
        points = []
        embedding_records = []
        
        for chunk, embedding in embeddings_data:
            # Generate unique vector ID
            vector_id = str(chunk.id)
            
            # Prepare payload with metadata
            payload = {
                "user_id": str(user_id),
                "document_id": str(chunk.document_id),
                "chunk_index": chunk.chunk_index,
                "chunk_text": chunk.chunk_text,
                "page_number": chunk.page_number,
                "filename": filename,
                "token_count": chunk.token_count
            }
            
            # Create Qdrant point
            point = PointStruct(
                id=vector_id,
                vector=embedding,
                payload=payload
            )
            points.append(point)
            
            # Create EmbeddingRecord for database
            embedding_record = EmbeddingRecord(
                chunk_id=chunk.id,
                vector_id=vector_id,
                embedding_model=self.embedding_model
            )
            embedding_records.append(embedding_record)
        
        # Store in Qdrant with retry logic
        self._store_in_qdrant_with_retry(points)
        
        # Store embedding records in database if session is available
        if self.db:
            try:
                self.db.add_all(embedding_records)
                self.db.commit()
                logger.info(f"Successfully stored {len(embedding_records)} embedding records in database")
            except Exception as e:
                self.db.rollback()
                logger.error(f"Error storing embedding records in database: {str(e)}")
                raise
        else:
            logger.warning("No database session provided, embedding records not persisted")
        
        return embedding_records
    
    def _store_in_qdrant_with_retry(self, points: List[PointStruct]):
        """
        Store points in Qdrant with retry logic.
        
        Args:
            points: List of PointStruct objects to store
            
        Raises:
            Exception: If all retry attempts fail
        """
        last_error = None
        
        for attempt in range(self.max_retries):
            try:
                # Upsert points to Qdrant
                self.qdrant_client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
                
                if attempt > 0:
                    logger.info(f"Successfully stored points in Qdrant after {attempt + 1} attempts")
                else:
                    logger.info(f"Successfully stored {len(points)} points in Qdrant")
                
                return
                
            except UnexpectedResponse as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    delay = self.retry_delays[attempt]
                    logger.warning(
                        f"Qdrant connection error (attempt {attempt + 1}/{self.max_retries}). "
                        f"Retrying in {delay} seconds... Error: {str(e)}"
                    )
                    time.sleep(delay)
                else:
                    logger.error(f"Qdrant storage failed after {self.max_retries} attempts")
                    
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    delay = self.retry_delays[attempt]
                    logger.warning(
                        f"Error storing in Qdrant (attempt {attempt + 1}/{self.max_retries}). "
                        f"Retrying in {delay} seconds... Error: {str(e)}"
                    )
                    time.sleep(delay)
                else:
                    logger.error(f"Failed to store in Qdrant after {self.max_retries} attempts")
        
        # If we get here, all retries failed
        error_msg = f"Failed to store embeddings in Qdrant after {self.max_retries} attempts"
        if last_error:
            error_msg += f": {str(last_error)}"
        logger.error(error_msg)
        raise Exception(error_msg)
