"""
Image-based PDF Processing Service
Handles non-fillable PDFs by converting to images, detecting fields, and overlaying text
"""
import logging
import json
import re
import base64
from typing import List, Dict, Any, Optional, Tuple
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from pdf2image import convert_from_path, convert_from_bytes
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
import tempfile

logger = logging.getLogger(__name__)


class ImagePDFService:
    """Service for processing non-fillable PDFs using image-based approach"""
    
    def __init__(self, fastrouter_service=None):
        """Initialize image PDF service with vision model"""
        self.fastrouter_service = fastrouter_service
        if not fastrouter_service:
            raise ValueError("FastRouter service is required for image-based PDF processing")
    
    def detect_fields_from_pdf(self, pdf_path: Path) -> List[Dict[str, Any]]:
        """
        Use Qwen VL to detect form fields in a non-fillable PDF
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of detected fields with positions and semantic labels
        """
        try:
            logger.info(f"Analyzing PDF with Qwen VL: {pdf_path}")
            
            # Convert first page of PDF to image (vision models work better with images)
            logger.info("Converting PDF first page to image for vision analysis")
            images = convert_from_path(pdf_path, dpi=200, first_page=1, last_page=1)
            
            if not images:
                raise ValueError("Could not convert PDF to image")
            
            # Convert image to base64 PNG
            img_byte_arr = BytesIO()
            images[0].save(img_byte_arr, format='PNG')
            img_byte_arr.seek(0)
            image_base64 = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')
            
            logger.info(f"Converted PDF to PNG image, size: {len(image_base64)} bytes")
            
            # Create prompt for field detection
            prompt = """Analyze this form image and identify all the form fields that need to be filled.

For each field you detect, provide:
1. **field_name**: A semantic identifier (e.g., "first_name", "email", "phone")
2. **label**: The human-readable label text you see near the field (e.g., "First Name:", "Email Address:")
3. **field_type**: The type of data expected ("text", "email", "phone", "date", "number")
4. **description**: What information this field is asking for
5. **page**: Which page number (starting from 1)
6. **position**: Approximate position on the page as percentages from top-left corner
   - x: horizontal position (0-100, where 0 is left edge, 100 is right edge)
   - y: vertical position (0-100, where 0 is top, 100 is bottom)

Return ONLY valid JSON in this format:
{
  "fields": [
    {
      "field_name": "first_name",
      "label": "First Name",
      "field_type": "text",
      "description": "Applicant's first name",
      "page": 1,
      "position": {"x": 30, "y": 25}
    },
    {
      "field_name": "email",
      "label": "Email Address",
      "field_type": "email",
      "description": "Contact email",
      "page": 1,
      "position": {"x": 30, "y": 35}
    }
  ]
}

Look for:
- Underscores or blank lines where text should be entered
- Labels like "Name:", "Address:", "Phone:", etc.
- Boxes or areas where information should be written
- Any form-like structures

Be thorough and detect ALL fields you can see."""

            # Call Qwen VL API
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
                                "image_url": {"url": f"data:image/png;base64,{image_base64}"}
                            }
                        ]
                    }
                ],
                "stream": False,
                "max_tokens": 8000
            }
            
            logger.info("Sending image to Qwen VL for field detection")
            response = requests.post(url, headers=headers, json=data, timeout=180)
            
            if response.status_code != 200:
                error_detail = response.text
                logger.error(f"Qwen VL API error: {response.status_code}")
                logger.error(f"Error details: {error_detail}")
                
                # Try to parse error message
                try:
                    error_json = response.json()
                    if "error" in error_json:
                        error_msg = error_json["error"].get("message", str(error_json["error"]))
                        logger.error(f"API error message: {error_msg}")
                except:
                    pass
                
                raise ValueError(f"Vision API error: {response.status_code}. The PDF might be too complex or large for analysis. Try with a simpler PDF or contact support.")
            
            response_data = response.json()
            if "choices" not in response_data or not response_data["choices"]:
                raise ValueError("No response from vision model")
            
            content = response_data["choices"][0]["message"]["content"]
            logger.info(f"Received Qwen VL response (length: {len(content)})")
            logger.debug(f"Response content: {content[:1000]}...")
            
            # Extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', content)
            if not json_match:
                logger.error("No JSON found in Qwen VL response")
                raise ValueError("Could not parse field detection response")
            
            result = json.loads(json_match.group(0))
            fields = result.get('fields', [])
            
            logger.info(f"Detected {len(fields)} fields from PDF")
            for field in fields:
                logger.info(f"  - {field['field_name']}: {field['label']} at page {field['page']}, pos ({field['position']['x']}, {field['position']['y']})")
            
            return fields
            
        except Exception as e:
            logger.error(f"Error detecting fields from PDF: {str(e)}", exc_info=True)
            raise
    
    def fill_pdf_with_images(
        self,
        pdf_path: Path,
        fields: List[Dict[str, Any]],
        field_values: Dict[str, str],
        output_path: Optional[Path] = None
    ) -> bytes:
        """
        Fill non-fillable PDF by converting to images and overlaying text
        
        Args:
            pdf_path: Path to original PDF
            fields: Detected fields with positions
            field_values: Dictionary mapping field names to values
            output_path: Optional path to save filled PDF
            
        Returns:
            Filled PDF as bytes
        """
        try:
            logger.info(f"Converting PDF to images: {pdf_path}")
            
            # Convert PDF pages to images with high DPI for better quality
            images = convert_from_path(pdf_path, dpi=300)
            logger.info(f"Converted {len(images)} pages to images")
            
            # Group fields by page
            fields_by_page = {}
            for field in fields:
                page_num = field.get('page', 1)
                if page_num not in fields_by_page:
                    fields_by_page[page_num] = []
                fields_by_page[page_num].append(field)
            
            # Process each page
            filled_images = []
            for page_num, image in enumerate(images, 1):
                logger.info(f"Processing page {page_num}")
                
                # Get fields for this page
                page_fields = fields_by_page.get(page_num, [])
                
                # Draw text on image
                filled_image = self._draw_text_on_image(
                    image, 
                    page_fields, 
                    field_values
                )
                filled_images.append(filled_image)
            
            # Convert images back to PDF
            logger.info("Converting filled images back to PDF")
            pdf_bytes = self._images_to_pdf(filled_images)
            
            # Optionally save to file
            if output_path:
                with open(output_path, 'wb') as f:
                    f.write(pdf_bytes)
                logger.info(f"Saved filled PDF to {output_path}")
            
            logger.info("Successfully created filled PDF from images")
            return pdf_bytes
            
        except Exception as e:
            logger.error(f"Error filling PDF with images: {str(e)}", exc_info=True)
            raise
    
    def _draw_text_on_image(
        self,
        image: Image.Image,
        fields: List[Dict[str, Any]],
        field_values: Dict[str, str]
    ) -> Image.Image:
        """
        Draw text values on image at specified positions
        
        Args:
            image: PIL Image
            fields: List of fields with positions
            field_values: Values to fill
            
        Returns:
            Modified image with text
        """
        # Create a copy to modify
        img = image.copy()
        draw = ImageDraw.Draw(img)
        
        # Try to use a nice font, fallback to default
        try:
            # Try different font sizes and common font paths
            font_size = 36  # Base font size for 300 DPI
            font_paths = [
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
            
            font = None
            for font_path in font_paths:
                try:
                    font = ImageFont.truetype(font_path, font_size)
                    logger.info(f"Using font: {font_path}")
                    break
                except:
                    continue
            
            if font is None:
                font = ImageFont.load_default()
                logger.warning("Using default font")
        except Exception as e:
            logger.warning(f"Error loading font: {e}, using default")
            font = ImageFont.load_default()
        
        # Get image dimensions
        img_width, img_height = img.size
        logger.info(f"Image size: {img_width}x{img_height}")
        
        # Draw each field value
        for field in fields:
            field_name = field['field_name']
            
            # Skip if no value provided
            if field_name not in field_values:
                logger.debug(f"No value for field: {field_name}")
                continue
            
            value = field_values[field_name]
            if not value:
                continue
            
            # Get position (convert percentage to pixels)
            position = field['position']
            x = int((position['x'] / 100.0) * img_width)
            y = int((position['y'] / 100.0) * img_height)
            
            # Draw text
            text_color = (0, 0, 0)  # Black
            draw.text((x, y), str(value), fill=text_color, font=font)
            
            logger.info(f"Drew '{value}' at ({x}, {y}) for field '{field_name}'")
        
        return img
    
    def _images_to_pdf(self, images: List[Image.Image]) -> bytes:
        """
        Convert list of PIL images to a PDF
        
        Args:
            images: List of PIL Images
            
        Returns:
            PDF as bytes
        """
        # Create a temporary file for the PDF
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            tmp_path = tmp.name
        
        try:
            # Save first image as PDF, append others
            if images:
                images[0].save(
                    tmp_path,
                    'PDF',
                    save_all=True,
                    append_images=images[1:] if len(images) > 1 else [],
                    resolution=300.0
                )
            
            # Read PDF bytes
            with open(tmp_path, 'rb') as f:
                pdf_bytes = f.read()
            
            return pdf_bytes
            
        finally:
            # Clean up temp file
            try:
                Path(tmp_path).unlink()
            except:
                pass


# Singleton instance
from services.fastrouter_service import FastRouterService

try:
    fastrouter_service = FastRouterService()
    image_pdf_service = ImagePDFService(fastrouter_service=fastrouter_service)
    logger.info("ImagePDFService initialized with Qwen VL support")
except Exception as e:
    logger.error(f"Failed to initialize ImagePDFService: {str(e)}")
    image_pdf_service = None
