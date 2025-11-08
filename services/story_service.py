"""
Story Service for converting user input into structured story format
and storing in the knowledge base.
"""
import logging
from typing import Dict, Any, List
from uuid import uuid4, UUID
from pathlib import Path
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
from config import settings
from services.document_processing_service import DocumentProcessingService

logger = logging.getLogger(__name__)


class StoryService:
    """Service for converting user input to story format and storing in vector DB."""
    
    def __init__(self, openai_client: OpenAI, qdrant_client: QdrantClient):
        """
        Initialize the story service.
        
        Args:
            openai_client: OpenAI client for LLM operations
            qdrant_client: Qdrant client for vector storage
        """
        self.openai = openai_client
        self.qdrant = qdrant_client
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        self.embedding_model = settings.OPENAI_EMBEDDING_MODEL
        self.llm_model = settings.OPENAI_MODEL
    
    async def convert_to_story(self, user_input: Dict[str, Any]) -> str:
        """
        Convert structured user input into a coherent story format.
        
        Args:
            user_input: Dictionary containing user information (name, email, phone, etc.)
            
        Returns:
            Coherent story text describing the user
        """
        logger.info(f"Converting user input to story format: {len(user_input)} fields")
        
        # Build a prompt for the LLM to create a coherent story
        prompt = self._build_story_prompt(user_input)
        
        try:
            response = self.openai.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a data formatter who converts structured key-value data into simple, factual sentences. "
                            "CRITICAL RULES:\n"
                            "1. Use ONLY the information provided in the input - do not add, infer, or create any details\n"
                            "2. Do not add examples, assumptions, or fictional elements\n"
                            "3. Do not elaborate beyond what is explicitly stated\n"
                            "4. Write in third person using simple, declarative sentences\n"
                            "5. If a field is empty or missing, skip it completely\n"
                            "6. Keep the output concise and factual"
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1,
                max_tokens=500
            )
            
            content = response.choices[0].message.content
            if not content:
                raise ValueError("LLM returned empty content")
            
            story_text = content.strip()
            logger.info(f"Generated story: {len(story_text)} characters")
            
            return story_text
            
        except Exception as e:
            logger.error(f"Error converting to story format: {str(e)}")
            raise
    
    def _build_story_prompt(self, user_input: Dict[str, Any]) -> str:
        """
        Build a prompt for the LLM to create a story.
        
        Args:
            user_input: Dictionary of user information
            
        Returns:
            Formatted prompt string
        """
        # Format the user input nicely
        formatted_data = "\n".join([f"- {key}: {value}" for key, value in user_input.items()])
        
        prompt = f"""
Convert ONLY the following information into simple, factual sentences. 

RULES:
- Use ONLY the data provided below
- Do NOT add any information not explicitly stated
- Do NOT make assumptions or create fictional details
- Do NOT add examples or elaborate beyond what is given
- Write short, factual sentences in third person
- If a value is empty, skip that field

Data to convert:
{formatted_data}

Output only factual sentences based on the data above:
"""
        return prompt
    
    def store_story_in_knowledge_base(
        self,
        story_text: str,
        user_id: UUID,
        metadata: Dict[str, Any] | None = None,
        profile_id: str | None = None
    ) -> List[str]:
        """
        Store the generated story in the knowledge base with embeddings.
        Automatically chunks long text to ensure proper embedding generation
        and better search granularity.
        
        Args:
            story_text: The story text to store
            user_id: User ID for filtering
            metadata: Additional metadata (filename, page numbers, etc.)
            profile_id: Profile ID for context separation (defaults to "default")
            
        Returns:
            List of chunk_ids for all stored chunks
        """
        if not story_text or not story_text.strip():
            logging.warning("Attempted to store empty story text")
            raise ValueError("Story text cannot be empty")
        
        try:
            # Initialize text splitter with tiktoken for accurate token counting
            text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name="cl100k_base",  # GPT-3.5/4 tokenizer
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP
            )
            
            # Split text into chunks
            chunks = text_splitter.split_text(story_text)
            total_chunks = len(chunks)
            
            logging.info(f"Split text into {total_chunks} chunks (size={settings.CHUNK_SIZE}, overlap={settings.CHUNK_OVERLAP})")
            
            chunk_ids = []
            
            # Process each chunk
            for idx, chunk_text in enumerate(chunks):
                # Generate embeddings using OpenAI
                embedding_response = self.openai.embeddings.create(
                    model=self.embedding_model,
                    input=chunk_text
                )
                
                embedding_vector = embedding_response.data[0].embedding
                chunk_id = str(uuid4())
                
                # Use "default" profile if none specified
                profile = profile_id if profile_id else "default"
                
                # Prepare metadata
                point_metadata = {
                    "user_id": str(user_id),
                    "profile_id": profile,
                    "chunk_text": chunk_text,  # Changed from "text" to "chunk_text" for consistency
                    "chunk_index": idx,
                    "total_chunks": total_chunks
                }
                
                if metadata:
                    point_metadata.update(metadata)
                
                # Store in Qdrant
                self.qdrant.upsert(
                    collection_name=self.collection_name,
                    points=[
                        PointStruct(
                            id=chunk_id,
                            vector=embedding_vector,
                            payload=point_metadata
                        )
                    ]
                )
                
                chunk_ids.append(chunk_id)
                logging.info(f"Stored chunk {idx + 1}/{total_chunks} with ID: {chunk_id}")
            
            logging.info(f"Successfully stored {total_chunks} chunks in knowledge base")
            return chunk_ids
            
        except Exception as e:
            logging.error(f"Error storing story in knowledge base: {str(e)}")
            raise
    
    async def process_pdf_and_store(
        self,
        file_path: str,
        user_id: UUID,
        profile_id: str | None = None
    ) -> Dict[str, Any]:
        """
        Process PDF file, extract text as story using vision model, and store in knowledge base.
        
        Args:
            file_path: Path to the uploaded PDF file
            user_id: UUID of the user
            profile_id: Profile ID for context separation (defaults to "default")
            
        Returns:
            Dictionary with story_text, chunk_ids, and chunk_count
        """
        try:
            # Initialize document processing service
            doc_service = DocumentProcessingService()
            
            # Extract text from PDF using hybrid approach (PyPDF2 + Vision model rewriting)
            logger.info(f"Processing PDF: {file_path}")
            story_text = doc_service.extract_text_from_pdf(file_path)
            
            if not story_text or not story_text.strip():
                raise ValueError("Failed to extract text from PDF or PDF is empty")
            
            logger.info(f"Extracted story from PDF: {len(story_text)} characters")
            
            # Store in knowledge base (returns list of chunk IDs)
            chunk_ids = self.store_story_in_knowledge_base(
                story_text,
                user_id,
                metadata={"filename": Path(file_path).name, "source_type": "pdf"},
                profile_id=profile_id
            )
            
            return {
                "story_text": story_text,
                "chunk_ids": chunk_ids,
                "chunk_count": len(chunk_ids)
            }
            
        except Exception as e:
            logger.error(f"Error in process_pdf_and_store: {str(e)}")
            raise
    
    async def process_and_store(
        self,
        user_input: Dict[str, Any],
        user_id: UUID,
        skip_story_generation: bool = False,
        profile_id: str | None = None
    ) -> Dict[str, Any]:
        """
        Complete workflow: convert to story and store in knowledge base.
        
        Args:
            user_input: Dictionary of user information
            user_id: UUID of the user
            skip_story_generation: If True, store input as-is without story conversion
            profile_id: Profile ID for context separation (defaults to "default")
            
        Returns:
            Dictionary with story_text, chunk_ids, and chunk_count
        """
        try:
            if skip_story_generation:
                # Convert dict to plain text format
                story_text = "\n".join([f"{key}: {value}" for key, value in user_input.items()])
                logger.info("Skipping story generation, storing raw input")
            else:
                # Convert to story format
                story_text = await self.convert_to_story(user_input)
            
            # Store in knowledge base (returns list of chunk IDs)
            chunk_ids = self.store_story_in_knowledge_base(story_text, user_id, profile_id=profile_id)
            
            return {
                "story_text": story_text,
                "chunk_ids": chunk_ids,
                "chunk_count": len(chunk_ids)
            }
            
        except Exception as e:
            logger.error(f"Error in process_and_store: {str(e)}")
            raise
