"""
LLM Service for AutoFlow backend.
Handles field value generation using OpenAI's GPT models.
"""
import json
import logging
import re
import time
from typing import List, Tuple
from openai import OpenAI
from openai import APIError, APITimeoutError, RateLimitError
from models.schemas import FormField, ProfileChunk, AutofillSuggestion
from services.intent_classifier_service import FormIntent
from config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMService:
    """Service for generating form field values using LLM."""
    
    def __init__(
        self,
        openai_client: OpenAI,
        model: str = "gpt-4o-mini",
        max_retries: int = 0,
        timeout: int = 60
    ):
        """
        Initialize the LLM service.
        
        Args:
            openai_client: OpenAI client for API calls
            model: OpenAI model to use (default: gpt-4o-mini)
            max_retries: Maximum number of retry attempts (default: 0, no retries)
            timeout: Request timeout in seconds (default: 60)
        """
        self.client = openai_client
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        
        logger.info(
            f"LLMService initialized with model={model}, "
            f"max_retries={max_retries}, timeout={timeout}s"
        )
    
    async def generate_field_values(
        self,
        fields: List[FormField],
        profile_chunks: List[ProfileChunk]
    ) -> List[AutofillSuggestion]:
        """
        Generate values for all fields in a single LLM call.
        
        Args:
            fields: List of form fields to generate values for
            profile_chunks: List of relevant profile chunks from vector search
            
        Returns:
            List of AutofillSuggestion objects with generated values
        """
        if not fields:
            logger.warning("Empty fields list provided to generate_field_values")
            return []
        
        if not profile_chunks:
            logger.info("=== NO PROFILE CHUNKS FOUND ===")
            logger.info("No RAG data available - returning empty suggestions without LLM call")
            empty_suggestions = [
                AutofillSuggestion(
                    field_identifier=field.name,
                    suggested_value="",
                    confidence=0.0,
                    source_chunks=[]
                )
                for field in fields
            ]
            logger.info(f"Generated {len(empty_suggestions)} empty suggestions")
            logger.info("=== END NO PROFILE CHUNKS ===")
            return empty_suggestions
        
        logger.info(f"Generating values for {len(fields)} fields using {len(profile_chunks)} chunks")
        
        # Log the profile chunks being sent to LLM
        logger.info("=== RAG DATA SENT TO LLM START ===")
        if profile_chunks:
            logger.info(f"Sending {len(profile_chunks)} profile chunks to LLM:")
            for i, chunk in enumerate(profile_chunks, 1):
                logger.info(f"Chunk {i}: filename='{chunk.filename}', length={len(chunk.chunk_text)} chars, similarity={chunk.similarity_score:.3f}")
                logger.info(f"Content preview: {chunk.chunk_text[:200]}...")
        else:
            logger.info("No profile chunks available - sending empty context to LLM")
        logger.info("=== RAG DATA SENT TO LLM END ===")
        
        # Construct prompt with field context and profile chunks
        prompt = self._construct_prompt(fields, profile_chunks)
        
        # Log the prompt being sent to LLM
        logger.info("=== LLM PROMPT START ===")
        logger.info(f"Prompt length: {len(prompt)} characters")
        logger.info(f"Prompt content:\n{prompt}")
        logger.info("=== LLM PROMPT END ===")
        
        # Call OpenAI API without retry logic (for testing)
        try:
            logger.info(f"Making LLM API call with model {self.model}")
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an intelligent form autofill assistant. "
                            "Your task is to analyze form fields and match them with user profile information. "
                            "You must intelligently infer what each field is asking for, even if field labels are generic (like 'Text1', 'Field1'). "
                            "Use field names, types, placeholders, and context to understand the intent. "
                            "Extract accurate, relevant information from the user's profile data. "
                            "Return ONLY valid JSON with no additional text."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,  # Lower temperature for more consistent outputs
                timeout=self.timeout
            )
            
            # Extract response content
            response_text = response.choices[0].message.content
            logger.info(f"LLM API call completed successfully")
            
            # Log the response received from LLM
            logger.info("=== LLM RESPONSE RECEIVED ===")
            logger.info(f"Response length: {len(response_text) if response_text else 0} characters")
            logger.info(f"LLM Raw Response: {response_text}")
            logger.info("=== END LLM RESPONSE ===")
            
            if not response_text:
                logger.error("LLM returned empty response")
                return [
                    AutofillSuggestion(
                        field_identifier=field.name,
                        suggested_value="",
                        confidence=0.0,
                        source_chunks=[]
                    )
                    for field in fields
                ]
            
            # Parse response and create AutofillSuggestion objects
            logger.info("Starting to parse LLM response into suggestions")
            suggestions = self._parse_llm_response(response_text, fields, profile_chunks)
            
            # Log the parsed suggestions
            logger.info("=== FINAL SUGGESTIONS GENERATED ===")
            logger.info(f"Generated {len(suggestions)} suggestions from LLM response")
            for i, suggestion in enumerate(suggestions, 1):
                logger.info(f"Suggestion {i}: field='{suggestion.field_identifier}', value='{suggestion.suggested_value}', confidence={suggestion.confidence}, sources={suggestion.source_chunks}")
            logger.info("=== END SUGGESTIONS ===")
            
            logger.info(f"Successfully generated {len(suggestions)} suggestions")
            return suggestions
            
        except Exception as e:
            logger.error(f"Error in generate_field_values: {str(e)}")
            raise
    
    async def generate_field_values_with_intent(
        self,
        fields: List[FormField],
        profile_chunks: List[ProfileChunk],
        intent: FormIntent,
        intent_confidence: float
    ) -> List[AutofillSuggestion]:
        """
        Generate values for all fields with intent-aware prompting.
        
        Args:
            fields: List of form fields to generate values for
            profile_chunks: List of relevant profile chunks from vector search
            intent: Detected form intent
            intent_confidence: Confidence score for the detected intent
            
        Returns:
            List of AutofillSuggestion objects with generated values
            
        Requirements: 6.1, 6.5
        """
        if not fields:
            logger.warning("Empty fields list provided to generate_field_values_with_intent")
            return []
        
        if not profile_chunks:
            logger.info("=== NO PROFILE CHUNKS FOUND ===")
            logger.info("No RAG data available - returning empty suggestions without LLM call")
            empty_suggestions = [
                AutofillSuggestion(
                    field_identifier=field.name,
                    suggested_value="",
                    confidence=0.0,
                    source_chunks=[]
                )
                for field in fields
            ]
            logger.info(f"Generated {len(empty_suggestions)} empty suggestions")
            logger.info("=== END NO PROFILE CHUNKS ===")
            return empty_suggestions
        
        logger.info(f"Generating values for {len(fields)} fields using {len(profile_chunks)} chunks with intent: {intent} (confidence: {intent_confidence})")
        
        # Log the profile chunks being sent to LLM
        logger.info("=== RAG DATA SENT TO LLM START ===")
        logger.info(f"Sending {len(profile_chunks)} profile chunks to LLM:")
        for i, chunk in enumerate(profile_chunks, 1):
            logger.info(f"Chunk {i}: filename='{chunk.filename}', length={len(chunk.chunk_text)} chars, similarity={chunk.similarity_score:.3f}")
            logger.info(f"Content preview: {chunk.chunk_text[:200]}...")
        logger.info("=== RAG DATA SENT TO LLM END ===")
        
        # Construct intent-aware prompt
        prompt = self._construct_prompt_with_intent(fields, profile_chunks, intent, intent_confidence)
        
        # Log the prompt being sent to LLM
        logger.info("=== LLM PROMPT START ===")
        logger.info(f"Prompt length: {len(prompt)} characters")
        logger.info(f"Intent: {intent}, Confidence: {intent_confidence}")
        logger.info(f"Prompt content:\n{prompt}")
        logger.info("=== LLM PROMPT END ===")
        
        # Call OpenAI API
        try:
            logger.info(f"Making LLM API call with model {self.model}")
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a form autofill assistant. Generate accurate field values based on user profile information."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,  # Lower temperature for more consistent outputs
                timeout=self.timeout
            )
            
            # Extract response content
            response_text = response.choices[0].message.content
            logger.info(f"LLM API call completed successfully")
            
            # Log the response received from LLM
            logger.info("=== LLM RESPONSE RECEIVED ===")
            logger.info(f"Response length: {len(response_text) if response_text else 0} characters")
            logger.info(f"LLM Raw Response: {response_text}")
            logger.info("=== END LLM RESPONSE ===")
            
            if not response_text:
                logger.error("LLM returned empty response")
                return [
                    AutofillSuggestion(
                        field_identifier=field.name,
                        suggested_value="",
                        confidence=0.0,
                        source_chunks=[]
                    )
                    for field in fields
                ]
            
            # Parse response and create AutofillSuggestion objects
            logger.info("Starting to parse LLM response into suggestions")
            suggestions = self._parse_llm_response(response_text, fields, profile_chunks)
            
            # Log the parsed suggestions
            logger.info("=== FINAL SUGGESTIONS GENERATED ===")
            logger.info(f"Generated {len(suggestions)} suggestions from LLM response")
            for i, suggestion in enumerate(suggestions, 1):
                logger.info(f"Suggestion {i}: field='{suggestion.field_identifier}', value='{suggestion.suggested_value}', confidence={suggestion.confidence}, sources={suggestion.source_chunks}")
            logger.info("=== END SUGGESTIONS ===")
            
            logger.info(f"Successfully generated {len(suggestions)} suggestions")
            return suggestions
            
        except Exception as e:
            logger.error(f"Error in generate_field_values_with_intent: {str(e)}")
            raise
    
    def _construct_prompt(
        self,
        fields: List[FormField],
        chunks: List[ProfileChunk]
    ) -> str:
        """
        Build prompt with instructions and context.
        
        Formats profile chunks and form fields into a structured prompt
        that guides the LLM to generate appropriate field values.
        
        Args:
            fields: List of form fields
            chunks: List of profile chunks with context
            
        Returns:
            Formatted prompt string
        """
        prompt_parts = []
        
        # Add profile information section
        prompt_parts.append("PROFILE INFORMATION:")
        prompt_parts.append("")
        
        logger.info(f"Adding {len(chunks)} profile chunks to prompt")
        for i, chunk in enumerate(chunks, 1):
            logger.info(f"RAG Chunk {i}: filename='{chunk.filename}', similarity={chunk.similarity_score:.3f}, content_length={len(chunk.chunk_text)}")
            logger.info(f"RAG Content {i}: {chunk.chunk_text}")
            
            prompt_parts.append(f"Chunk {i}:")
            prompt_parts.append(chunk.chunk_text)
            prompt_parts.append(f"Source: {chunk.filename}")
            if chunk.page_number:
                prompt_parts.append(f"Page: {chunk.page_number}")
            prompt_parts.append("")
        
        # Add form fields section
        prompt_parts.append("FORM FIELDS TO FILL:")
        prompt_parts.append("")
        
        for i, field in enumerate(fields, 1):
            # Use name if available, otherwise use id
            field_identifier = field.name if field.name else field.id
            if not field_identifier:
                continue  # Skip fields without identifier
                
            field_desc = f"{i}. Field: \"{field_identifier}\" (type: {field.type}"
            if field.label:
                field_desc += f", label: \"{field.label}\""
            if field.placeholder:
                field_desc += f", placeholder: \"{field.placeholder}\""
            
            # Add pattern information
            if hasattr(field, 'fieldPattern') and field.fieldPattern:
                field_desc += f", pattern: {field.fieldPattern}"
            if hasattr(field, 'interactionHint') and field.interactionHint:
                field_desc += f", interaction: {field.interactionHint}"
            if hasattr(field, 'addButtonText') and field.addButtonText:
                field_desc += f", add_button: \"{field.addButtonText}\""
            
            field_desc += ")"
            prompt_parts.append(field_desc)
        
        prompt_parts.append("")
        
        # Add instructions
        prompt_parts.append("INSTRUCTIONS:")
        prompt_parts.append("- Analyze each field carefully:")
        prompt_parts.append("  * Use the 'label' as the primary indicator of what information is needed")
        prompt_parts.append("  * If label is generic (like 'Text1', 'Field1'), infer meaning from field name and context")
        prompt_parts.append("  * Use placeholder text as additional hints about expected content")
        prompt_parts.append("- Generate concise, accurate values based on the profile information")
        prompt_parts.append("- Match the expected format for each field type:")
        prompt_parts.append("  * For email: provide valid email addresses")
        prompt_parts.append("  * For tel/phone: provide phone numbers in appropriate format")
        prompt_parts.append("  * For number: provide only numeric values")
        prompt_parts.append("  * For date: use appropriate date format (YYYY-MM-DD or MM/DD/YYYY)")
        prompt_parts.append("- For fields with pattern='array': return a JSON array of values (e.g., [\"Java\", \"Python\", \"React\"])")
        prompt_parts.append("- For fields with interaction='type_and_add': return multiple values as array")
        prompt_parts.append("- For simple fields: return a single string value")
        prompt_parts.append("- If information is not available in profile, use empty string \"\" or empty array []")
        prompt_parts.append("- Provide a confidence score (0.0 to 1.0) for each field based on match quality")
        prompt_parts.append("- Return response as valid JSON only, no additional text")
        prompt_parts.append("")
        
        # Add response format
        prompt_parts.append("RESPONSE FORMAT:")
        prompt_parts.append("{")
        
        # Build example response structure
        example_fields = {}
        confidence_fields = {}
        
        for field in fields:
            field_identifier = field.name if field.name else field.id
            if not field_identifier:
                continue
            example_fields[field_identifier] = "<generated_value>"
            confidence_fields[field_identifier] = "<confidence_score>"
        
        prompt_parts.append('  "values": {')
        for i, field_name in enumerate(example_fields.keys()):
            comma = "," if i < len(example_fields) - 1 else ""
            prompt_parts.append(f'    "{field_name}": "<value>"{comma}')
        prompt_parts.append('  },')
        
        prompt_parts.append('  "confidence": {')
        for i, field_name in enumerate(confidence_fields.keys()):
            comma = "," if i < len(confidence_fields) - 1 else ""
            prompt_parts.append(f'    "{field_name}": 0.0{comma}')
        prompt_parts.append('  }')
        
        prompt_parts.append("}")
        
        return "\n".join(prompt_parts)
    
    def _parse_llm_response(
        self,
        response: str,
        fields: List[FormField],
        chunks: List[ProfileChunk]
    ) -> List[AutofillSuggestion]:
        """
        Extract field values from LLM response.
        
        Parses the JSON response from the LLM and creates AutofillSuggestion
        objects with validation.
        
        Args:
            response: Raw response text from LLM
            fields: Original list of form fields
            chunks: Profile chunks used for generation
            
        Returns:
            List of AutofillSuggestion objects
        """
        suggestions = []
        source_filenames = list(set(chunk.filename for chunk in chunks))
        
        try:
            # Extract JSON from response (handle cases where LLM adds extra text)
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if not json_match:
                logger.error("No JSON found in LLM response")
                # Return empty suggestions for all fields
                return [
                    AutofillSuggestion(
                        field_identifier=field.name,
                        suggested_value="",
                        confidence=0.0,
                        source_chunks=[]
                    )
                    for field in fields
                ]
            
            json_str = json_match.group(0)
            logger.info(f"Extracted JSON from LLM response: {json_str}")
            parsed_response = json.loads(json_str)
            
            values = parsed_response.get("values", {})
            confidences = parsed_response.get("confidence", {})
            
            logger.info(f"Parsed values: {values}")
            logger.info(f"Parsed confidences: {confidences}")
            
            # Create suggestions for each field
            for field in fields:
                # Use name if available, otherwise use id
                field_identifier = field.name if field.name else field.id
                
                # Skip fields without identifier
                if not field_identifier:
                    logger.warning(f"Skipping field without name or id: {field}")
                    continue
                
                suggested_value = values.get(field_identifier, "")
                confidence = confidences.get(field_identifier, 0.0)
                
                # Ensure confidence is a float (handle cases where LLM returns list or other types)
                if isinstance(confidence, (list, dict)):
                    logger.warning(f"Invalid confidence type for {field_identifier}: {type(confidence)}, defaulting to 0.0")
                    confidence = 0.0
                elif not isinstance(confidence, (int, float)):
                    try:
                        confidence = float(confidence)
                    except (ValueError, TypeError):
                        logger.warning(f"Could not convert confidence to float for {field_identifier}: {confidence}, defaulting to 0.0")
                        confidence = 0.0
                
                # Get field pattern
                field_pattern = getattr(field, 'fieldPattern', 'simple') or 'simple'
                interaction_hint = getattr(field, 'interactionHint', 'direct') or 'direct'
                
                # Handle array fields - keep as array if LLM returned array
                if field_pattern == 'array' and isinstance(suggested_value, list):
                    logger.info(f"Array field detected: {field_identifier} with {len(suggested_value)} values")
                    # Convert all array elements to strings (Pydantic requires List[str])
                    validated_value = [str(v) if not isinstance(v, str) else v for v in suggested_value]
                    is_valid = True
                elif field_pattern == 'array' and isinstance(suggested_value, str):
                    # Convert string to array by splitting on common delimiters
                    if suggested_value:
                        validated_value = [v.strip() for v in suggested_value.split(',')]
                        logger.info(f"Converted string to array for field {field_identifier}: {validated_value}")
                    else:
                        validated_value = []
                    is_valid = True
                else:
                    # Convert suggested_value to string if it's not already (for simple fields)
                    if not isinstance(suggested_value, str):
                        suggested_value = str(suggested_value) if suggested_value is not None else ""
                        logger.info(f"Converted non-string value to string for field {field_identifier}: {suggested_value}")
                    
                    # Validate the field value
                    is_valid, validated_value = self._validate_field_value(
                        suggested_value,
                        field.type
                    )
                
                # Reduce confidence if validation failed
                if not is_valid:
                    confidence = max(0.0, confidence - 0.3)
                    logger.warning(
                        f"Validation failed for field {field_identifier}, "
                        f"reduced confidence to {confidence}"
                    )
                
                suggestion = AutofillSuggestion(
                    field_identifier=field_identifier,
                    suggested_value=validated_value,
                    confidence=float(confidence),
                    source_chunks=source_filenames,
                    field_pattern=field_pattern,
                    interaction_hint=interaction_hint
                )
                
                suggestions.append(suggestion)
            
            return suggestions
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {str(e)}")
            logger.debug(f"Response was: {response}")
            
            # Return empty suggestions for all fields
            return [
                AutofillSuggestion(
                    field_identifier=field.name,
                    suggested_value="",
                    confidence=0.0,
                    source_chunks=[]
                )
                for field in fields
            ]
        
        except Exception as e:
            logger.error(f"Error parsing LLM response: {str(e)}")
            raise
    
    def _validate_field_value(
        self,
        value: str,
        field_type: str
    ) -> Tuple[bool, str]:
        """
        Validate generated value matches field type.
        
        Performs basic validation for email and numeric field types.
        
        Args:
            value: Generated field value
            field_type: Type of the form field
            
        Returns:
            Tuple of (is_valid, validated_value)
        """
        if not value or value == "N/A":
            return True, ""
        
        # Email validation
        if field_type == "email":
            email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            if re.match(email_pattern, value):
                return True, value
            else:
                logger.warning(f"Invalid email format: {value}")
                return False, ""
        
        # Number validation
        if field_type in ["number", "tel"]:
            # Remove common formatting characters
            cleaned_value = re.sub(r'[^\d.+-]', '', value)
            
            # Check if it's a valid number
            try:
                float(cleaned_value)
                return True, cleaned_value
            except ValueError:
                logger.warning(f"Invalid numeric value: {value}")
                return False, ""
        
        # For other types, accept as-is
        return True, value
