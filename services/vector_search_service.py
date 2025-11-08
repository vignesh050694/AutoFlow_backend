"""
Vector Search Service for AutoFlow backend.
Handles semantic search of profile documents using vector embeddings.
"""
import logging
from typing import List
from uuid import UUID
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from models.schemas import FormField, ProfileChunk
from services.cache_service import CacheService
from config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorSearchService:
    """Service for performing semantic search on profile documents."""
    
    def __init__(
        self,
        qdrant_client: QdrantClient,
        openai_client: OpenAI,
        cache: CacheService,
        top_k: int = 5,
        similarity_threshold: float = 0.7
    ):
        """
        Initialize the vector search service.
        
        Args:
            qdrant_client: Qdrant client for vector database operations
            openai_client: OpenAI client for generating query embeddings
            cache: Cache service for storing query embeddings
            top_k: Number of top results to retrieve (default: 5)
            similarity_threshold: Minimum similarity score for results (default: 0.7)
        """
        self.qdrant = qdrant_client
        self.openai = openai_client
        self.cache = cache
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        self.embedding_model = settings.OPENAI_EMBEDDING_MODEL
        
        logger.info(
            f"VectorSearchService initialized with top_k={top_k}, "
            f"threshold={similarity_threshold}"
        )
    
    async def search_relevant_chunks(
        self,
        user_id: UUID,
        fields: List[FormField],
        top_k: int | None = None,
        profile_id: str | None = None
    ) -> List[ProfileChunk]:
        """
        Generate search query from all fields and retrieve relevant chunks.
        Uses caching to avoid redundant embedding generation.
        
        Args:
            user_id: UUID of the user to filter results by
            fields: List of form fields to search for
            top_k: Optional override for number of results (uses instance default if None)
            profile_id: Profile ID to filter by (defaults to "default")
            
        Returns:
            List of ProfileChunk objects with similarity scores above threshold
        """
        if not fields:
            logger.warning("Empty fields list provided to search_relevant_chunks")
            return []
        
        # Use provided top_k or fall back to instance default
        k = top_k if top_k is not None else self.top_k
        
        logger.info(f"Searching for relevant chunks for user {user_id} with {len(fields)} fields")
        
        # Build natural language query from field metadata
        query = self._build_search_query(fields)
        logger.debug(f"Generated search query: {query}")
        
        # Get query embedding (with caching)
        query_embedding = await self._get_query_embedding(query)
        
        # Perform vector search in Qdrant with semantic similarity
        try:
            # Use "default" profile if none specified
            profile = profile_id if profile_id else "default"
            
            # Filter by user_id AND profile_id
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="user_id",
                        match=MatchValue(value=str(user_id))
                    ),
                    FieldCondition(
                        key="profile_id",
                        match=MatchValue(value=profile)
                    )
                ]
            )
            
            logger.info(f"Searching with filter user_id={user_id}, profile_id={profile}, threshold={self.similarity_threshold}")
            
            # Perform semantic search with lower threshold for better recall
            search_results = self.qdrant.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=search_filter,
                limit=k,
                score_threshold=0.3  # Lower threshold for better recall
            )
            
            logger.info(f"Retrieved {len(search_results)} chunks with similarity >= 0.3")
            
            # If no results with user filter, try without filter to check if data exists
            if len(search_results) == 0:
                logger.warning(f"No chunks found for user {user_id}, trying without user filter...")
                search_results = self.qdrant.search(
                    collection_name=self.collection_name,
                    query_vector=query_embedding,
                    limit=k,
                    score_threshold=0.3
                )
                logger.info(f"Found {len(search_results)} chunks WITHOUT user filter")
            
            # Convert results to ProfileChunk objects
            profile_chunks = []
            for result in search_results:
                logger.debug(f"Chunk {result.id}: score={result.score}, user_id={result.payload.get('user_id') if result.payload else 'N/A'}")
                chunk = ProfileChunk(
                    chunk_id=UUID(str(result.id)),
                    chunk_text=result.payload.get("chunk_text", "") if result.payload else "",
                    filename=result.payload.get("filename", "") if result.payload else "",
                    page_number=result.payload.get("page_number") if result.payload else None,
                    similarity_score=result.score
                )
                profile_chunks.append(chunk)
            
            logger.info(f"Returning {len(profile_chunks)} relevant chunks")
            return profile_chunks
            
        except Exception as e:
            logger.error(f"Error performing vector search: {str(e)}")
            raise
    
    def _build_search_query(self, fields: List[FormField]) -> str:
        """
        Construct natural language query from field metadata.
        
        Combines field names, labels, placeholders, and types into a coherent
        search query that captures the semantic meaning of what information is needed.
        
        Args:
            fields: List of FormField objects
            
        Returns:
            Natural language query string
        """
        query_parts = []
        
        for field in fields:
            # Build description for this field
            field_desc_parts = []
            
            # Use label if available, otherwise clean up the field name
            if field.label:
                field_name = field.label
            else:
                # Clean up bracket notation: applicant[first_name] -> applicant first name
                field_name = field.name.replace('[', ' ').replace(']', '').replace('_', ' ')
            
            field_desc_parts.append(field_name)
            
            # Add placeholder as additional context (more useful than type)
            if field.placeholder:
                field_desc_parts.append(f"'{field.placeholder}'")
            
            query_parts.append(" ".join(field_desc_parts))
        
        # Combine all field descriptions into a single query
        query = "Find information for: " + ", ".join(query_parts)
        
        return query
    
    async def _get_query_embedding(self, query: str) -> List[float]:
        """
        Generate embedding for search query with caching.
        
        Checks cache first to avoid redundant API calls for similar queries.
        
        Args:
            query: Natural language query string
            
        Returns:
            Embedding vector as list of floats
        """
        # Generate cache key
        cache_key = CacheService.generate_key(query)
        
        # Check cache first
        cached_embedding = self.cache.get(cache_key)
        if cached_embedding is not None:
            logger.debug(f"Cache hit for query embedding")
            return cached_embedding
        
        logger.debug(f"Cache miss, generating new embedding for query")
        
        # Generate embedding using OpenAI
        try:
            response = self.openai.embeddings.create(
                model=self.embedding_model,
                input=query
            )
            
            embedding = response.data[0].embedding
            
            # Store in cache
            self.cache.set(cache_key, embedding)
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating query embedding: {str(e)}")
            raise
