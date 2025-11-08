"""
PDF Processing Service
Handles PDF form field extraction and filling
"""
import logging
import json
import re
from typing import List, Dict, Any, Optional
from io import BytesIO
from pypdf import PdfReader, PdfWriter
from pathlib import Path

logger = logging.getLogger(__name__)


class PDFService:
    """Service for processing PDF forms"""
    
    def __init__(self, fastrouter_service=None):
        """Initialize PDF service with optional vision model"""
        self.fastrouter_service = fastrouter_service

    def extract_pdf_fields(self, pdf_file: BytesIO, pdf_path: Optional[Path] = None) -> List[Dict[str, Any]]:
        """
        Extract text field metadata from PDF form
        
        Args:
            pdf_file: PDF file as BytesIO
            pdf_path: Optional path to PDF file for vision model processing
            
        Returns:
            List of field dictionaries with metadata
        """
        try:
            reader = PdfReader(pdf_file)
            fields = []
            
            logger.info(f"Processing PDF with {len(reader.pages)} pages")
            
            # Check if PDF has form fields
            form_fields = reader.get_fields()
            if form_fields is None or len(form_fields) == 0:
                logger.error("PDF has no fillable form fields (AcroForm)")
                raise ValueError(
                    "This PDF does not contain fillable form fields. "
                    "Please use a PDF with interactive form fields. "
                    "You can create fillable PDFs using Adobe Acrobat, "
                    "Microsoft Word (Save as PDF with form fields), "
                    "or online tools like PDFescape."
                )
            
            # form_fields is already validated above, iterate through it
            for field_name, field_obj in form_fields.items():
                # Only process text fields for MVP
                field_type = field_obj.get('/FT', '')
                
                if field_type == '/Tx':  # Text field
                    # Get tooltip (TU) which usually has the human-readable label
                    tooltip = field_obj.get('/TU', '')
                    
                    # Create a descriptive label combining all available info
                    # Priority: tooltip > field_name
                    if tooltip and tooltip != field_name:
                        # Use tooltip as the primary label
                        label = tooltip
                    else:
                        # Try to make field_name more readable
                        # Convert camelCase/PascalCase/snake_case to readable text
                        import re
                        readable_name = re.sub(r'([a-z])([A-Z])', r'\1 \2', field_name)  # camelCase
                        readable_name = readable_name.replace('_', ' ').replace('-', ' ')  # snake_case
                        readable_name = readable_name.replace('[', ' - ').replace(']', '')  # array notation
                        label = readable_name.strip().title()
                    
                    field_data = {
                        'name': field_name,
                        'id': field_name,  # Use name as id
                        'type': 'text',
                        'label': label,  # Use the enhanced label
                        'placeholder': tooltip if tooltip else '',  # Use tooltip as placeholder hint
                        'fieldPattern': 'simple',
                        'interactionHint': 'direct',
                        'addButtonText': None,
                        'value': field_obj.get('/V', ''),  # Current value if any
                    }
                    fields.append(field_data)
                    logger.debug(f"Extracted text field: {field_name} -> label: '{label}'")
                else:
                    logger.debug(f"Skipping non-text field: {field_name} (type: {field_type})")
            
            logger.info(f"Extracted {len(fields)} text fields from PDF")
            
            # If we have generic field names (Text1, Text2, etc.) and vision model available, enhance with AI
            if fields and pdf_path and self.fastrouter_service:
                has_generic_names = all(
                    field['name'].startswith('Text') and field['name'][4:].isdigit() 
                    for field in fields[:5]  # Check first 5 fields
                )
                
                if has_generic_names:
                    logger.info("Detected generic field names, using Qwen VL to extract semantic labels")
                    enhanced_fields = self._enhance_fields_with_vision(fields, pdf_path)
                    if enhanced_fields:
                        fields = enhanced_fields
            
            return fields
            
        except Exception as e:
            logger.error(f"Error extracting PDF fields: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to extract PDF fields: {str(e)}")

    def _enhance_fields_with_vision(self, fields: List[Dict[str, Any]], pdf_path: Path) -> Optional[List[Dict[str, Any]]]:
        """
        Use Qwen VL to analyze PDF and extract semantic field labels
        
        Args:
            fields: List of extracted fields with generic names
            pdf_path: Path to PDF file
            
        Returns:
            Enhanced fields with semantic labels, or None if extraction fails
        """
        try:
            logger.info(f"Using Qwen VL to analyze PDF form at {pdf_path}")
            
            # Create a prompt for Qwen VL to identify form fields
            prompt = f"""Analyze this PDF form and identify the semantic meaning of each form field.

The PDF has {len(fields)} form fields with these generic names:
{', '.join([f['name'] for f in fields[:10]])}{'...' if len(fields) > 10 else ''}

Please analyze the visual layout and text labels next to each form field, then return a JSON mapping of field names to their semantic meanings.

For each field, provide:
1. The generic field name (e.g., "Text1")
2. The semantic label (what the field is asking for, based on the label text near it in the PDF)
3. A brief description if the purpose isn't clear from the label

Return ONLY valid JSON in this format:
{{
  "Text1": {{"label": "First Name", "description": "Applicant's first name"}},
  "Text2": {{"label": "Last Name", "description": "Applicant's last name"}},
  ...
}}

Be precise and extract the exact label text from the PDF."""

            # Save the prompt for Qwen VL processing
            import base64
            with open(pdf_path, "rb") as pdf_file:
                pdf_data = pdf_file.read()
                pdf_base64 = base64.b64encode(pdf_data).decode('utf-8')
            
            # Call Qwen VL via FastRouter
            import requests
            url = f"{self.fastrouter_service.base_url}/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.fastrouter_service.api_key}"
            }
            
            data = {
                "model": self.fastrouter_service.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:application/pdf;base64,{pdf_base64}"}
                            }
                        ]
                    }
                ],
                "stream": False,
                "max_tokens": 4000
            }
            
            logger.info("Sending PDF to Qwen VL for field label extraction")
            response = requests.post(url, headers=headers, json=data, timeout=120)
            
            if response.status_code != 200:
                logger.error(f"Qwen VL API error: {response.status_code} - {response.text}")
                return None
            
            response_data = response.json()
            if "choices" not in response_data or not response_data["choices"]:
                logger.error("No choices in Qwen VL response")
                return None
            
            content = response_data["choices"][0]["message"]["content"]
            logger.info(f"Received Qwen VL response: {content[:500]}...")
            
            # Extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', content)
            if not json_match:
                logger.warning("No JSON found in Qwen VL response")
                return None
            
            field_mappings = json.loads(json_match.group(0))
            
            # Enhance fields with semantic labels
            enhanced_fields = []
            for field in fields:
                field_name = field['name']
                if field_name in field_mappings:
                    mapping = field_mappings[field_name]
                    field['label'] = mapping.get('label', field['label'])
                    if 'description' in mapping:
                        field['placeholder'] = mapping['description']
                    logger.info(f"Enhanced {field_name} -> label: '{field['label']}'")
                enhanced_fields.append(field)
            
            logger.info(f"Successfully enhanced {len(enhanced_fields)} fields with Qwen VL")
            return enhanced_fields
            
        except Exception as e:
            logger.error(f"Error enhancing fields with vision model: {str(e)}", exc_info=True)
            return None

    @staticmethod
    def fill_pdf_fields(
        pdf_path: Path,
        field_values: Dict[str, str],
        output_path: Optional[Path] = None
    ) -> bytes:
        """
        Fill PDF text fields with provided values
        
        Args:
            pdf_path: Path to original PDF file
            field_values: Dictionary mapping field names to values
            output_path: Optional path to save filled PDF
            
        Returns:
            Filled PDF as bytes
        """
        try:
            reader = PdfReader(pdf_path)
            writer = PdfWriter()
            
            logger.info(f"Filling PDF with {len(field_values)} values")
            
            # Check if PDF has form fields
            form_fields = reader.get_fields()
            if form_fields is None or len(form_fields) == 0:
                raise ValueError(
                    "This PDF does not contain fillable form fields. "
                    "Cannot fill a non-interactive PDF."
                )
            
            # Clone the reader to writer (this preserves the form structure)
            writer.clone_document_from_reader(reader)
            
            # Update form field values
            logger.info(f"Updating {len(field_values)} field values")
            for field_name, value in field_values.items():
                try:
                    writer.update_page_form_field_values(
                        writer.pages[0],  # Update on first page
                        {field_name: value},
                        auto_regenerate=False
                    )
                    logger.debug(f"Filled field '{field_name}' with value: {value[:50] if len(value) > 50 else value}...")
                except Exception as e:
                    logger.warning(f"Failed to fill field '{field_name}': {str(e)}")
            
            # Regenerate appearance streams for all pages
            try:
                for page in writer.pages:
                    writer.update_page_form_field_values(page, {}, auto_regenerate=True)
            except Exception as e:
                logger.warning(f"Warning during appearance regeneration: {str(e)}")
            
            # Write to bytes
            output = BytesIO()
            writer.write(output)
            output.seek(0)
            
            filled_pdf_bytes = output.getvalue()
            
            # Optionally save to file
            if output_path:
                with open(output_path, 'wb') as f:
                    f.write(filled_pdf_bytes)
                logger.info(f"Saved filled PDF to {output_path}")
            
            logger.info("Successfully filled PDF")
            return filled_pdf_bytes
            
        except Exception as e:
            logger.error(f"Error filling PDF: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to fill PDF: {str(e)}")

    @staticmethod
    def validate_pdf(pdf_file: BytesIO) -> bool:
        """
        Validate if file is a valid PDF with form fields
        
        Args:
            pdf_file: PDF file as BytesIO
            
        Returns:
            True if valid PDF with form fields
        """
        try:
            reader = PdfReader(pdf_file)
            
            # Check if it's a valid PDF
            if len(reader.pages) == 0:
                logger.warning("PDF has no pages")
                return False
            
            # Check if it has form fields
            if reader.get_fields() is None:
                logger.warning("PDF has no form fields")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"PDF validation failed: {str(e)}")
            return False


# Import FastRouter service
from services.fastrouter_service import FastRouterService

# Singleton instance with vision model
try:
    fastrouter_service = FastRouterService()
    pdf_service = PDFService(fastrouter_service=fastrouter_service)
    logger.info("PDFService initialized with Qwen VL support")
except Exception as e:
    logger.warning(f"Failed to initialize FastRouter service: {str(e)}, proceeding without vision model")
    pdf_service = PDFService()
