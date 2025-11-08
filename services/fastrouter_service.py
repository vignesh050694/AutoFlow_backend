"""
FastRouter Service for AutoFlow backend.
Handles vision model API calls for document processing using Qwen VL.
"""
import logging
import base64
import requests
import tempfile
import os
from pathlib import Path
from typing import Optional, Dict, Any
from pdf2image import convert_from_path
from PIL import Image
from config import settings

# Configure logging
logger = logging.getLogger(__name__)


class FastRouterService:
    """Service for interacting with FastRouter vision models."""

    def __init__(self):
        """Initialize the FastRouter service."""
        self.api_key = settings.FAST_ROUTER_API_KEY
        self.base_url = "https://go.fastrouter.ai/api/v1"
        self.model = "qwen/qwen2.5-vl-32b-instruct"  # Back to Qwen VL

        if not self.api_key:
            raise ValueError("FAST_ROUTER_API_KEY environment variable is required")

    def rewrite_text_as_story(self, text: str) -> Optional[str]:
        """
        Use FastRouter vision model to rewrite extracted text as a coherent story.

        Args:
            text: The extracted text content to rewrite

        Returns:
            Rewritten story text, or None if processing fails
        """
        try:
            logger.info(f"Sending text ({len(text)} chars) to vision model for story rewriting")

            # Prepare the system prompt
            system_prompt = """You are a precise text formatter that converts extracted text into factual sentences.

CRITICAL RULES:
1. Use ONLY the text provided - do not add, infer, or create any information
2. DO NOT add examples, assumptions, or fictional details
3. DO NOT elaborate beyond what is explicitly stated
4. Preserve ALL exact facts, numbers, dates, names, and quotes
5. Convert the text into simple, factual sentences in third person
6. Maintain the original order and meaning
7. Do not summarize or omit any content

Your job is to reformat the provided text into clear sentences without adding anything new.

Output only factual sentences based on the provided text."""

            # Prepare API request
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }

            data = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": f"Convert this text into simple factual sentences. Use ONLY the information provided below:\n\n{text}"
                    }
                ],
                "stream": False,
                "max_tokens": 8000  # Allow for long responses
            }

            logger.info(f"Sending request to FastRouter API for model {self.model}")

            # Make API call
            response = requests.post(url, headers=headers, json=data, timeout=300)  # 5 minute timeout

            if response.status_code != 200:
                logger.error(f"FastRouter API error: {response.status_code} - {response.text}")
                return None

            response_data = response.json()

            if "choices" not in response_data or not response_data["choices"]:
                logger.error("No choices in FastRouter API response")
                return None

            story_text = response_data["choices"][0]["message"]["content"]

            if not story_text or not story_text.strip():
                logger.warning("Empty story text received from vision model")
                return None

            logger.info(f"Successfully rewrote text as story: {len(story_text)} characters")
            return story_text

        except requests.exceptions.Timeout:
            logger.error("FastRouter API request timed out")
            return None
        except requests.exceptions.RequestException as e:
            logger.error(f"FastRouter API request failed: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in story rewriting: {str(e)}")
            return None

    def _encode_pdf_to_base64(self, file_path: str) -> str:
        """
        Encode PDF file to base64 string.

        Args:
            file_path: Path to the PDF file

        Returns:
            Base64 encoded string of the PDF
        """
        pdf_path = Path(file_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        try:
            with open(pdf_path, "rb") as pdf_file:
                pdf_data = pdf_file.read()
                return base64.b64encode(pdf_data).decode('utf-8')
        except Exception as e:
            logger.error(f"Error encoding PDF to base64: {str(e)}")
            raise

    def _convert_pdf_to_pngs(self, file_path: str) -> Optional[list]:
        """
        Convert all pages of PDF to PNG images.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of paths to converted PNG files, or None if conversion fails
        """
        try:
            logger.info(f"Converting PDF to PNGs: {file_path}")
            
            # Convert all pages of PDF to images
            images = convert_from_path(file_path, dpi=200)
            
            if not images:
                logger.error("No images generated from PDF")
                return None
            
            logger.info(f"Converted PDF to {len(images)} pages")
            
            # Save all pages as PNGs
            png_paths = []
            for idx, image in enumerate(images):
                temp_png = tempfile.NamedTemporaryFile(delete=False, suffix=f'_page{idx+1}.png')
                image.save(temp_png.name, 'PNG')
                temp_png.close()
                png_paths.append(temp_png.name)
                logger.info(f"Saved page {idx+1} as {temp_png.name}")
            
            return png_paths
            
        except Exception as e:
            logger.error(f"Error converting PDF to PNGs: {str(e)}")
            return None

    def process_pdf_with_vision_model(self, file_path: str) -> Optional[str]:
        """
        Process PDF using FastRouter vision model to extract and rewrite content as a story.
        Converts all PDF pages to PNGs and processes each page.

        Args:
            file_path: Path to the PDF file

        Returns:
            Processed story text from all pages, or None if processing fails
        """
        png_paths = None
        try:
            logger.info(f"Starting vision model processing for PDF: {file_path}")

            # Convert all PDF pages to PNGs
            png_paths = self._convert_pdf_to_pngs(file_path)
            if not png_paths:
                logger.error("Failed to convert PDF to PNGs")
                return None

            logger.info(f"Processing {len(png_paths)} pages")

            # Prepare the system prompt
            system_prompt = """You are a precise document extractor that converts ALL document content into factual, structured text.

CRITICAL RULES:
1. Extract ALL content from the document including:
   - All text (headings, paragraphs, captions, labels)
   - All data from tables (with column headers and row data)
   - All information from charts and graphs (titles, axis labels, data points, legends)
   - All content from images (descriptions, embedded text, diagrams)
   - All numbers, dates, names, and facts exactly as shown
2. DO NOT add, infer, or create any information not present in the document
3. DO NOT add examples, assumptions, or fictional details
4. DO NOT elaborate or explain - just extract what you see
5. For tables: Extract column headers and all row data
6. For charts/graphs: Extract title, axis labels, data values, and legend items
7. For images: Describe visible content and extract any text within them
8. Convert the extracted content into simple factual sentences in third person
9. Maintain the order of information as it appears in the document

Your job is to be a comprehensive mirror of ALL document content - text, tables, charts, and images.

Output format: Simple, factual sentences capturing ALL information visible in the document."""

            all_pages_text = []

            # Process each page
            for page_num, png_path in enumerate(png_paths, 1):
                logger.info(f"Processing page {page_num}/{len(png_paths)}")
                
                # Encode PNG to base64
                with open(png_path, "rb") as image_file:
                    image_data = image_file.read()
                    image_base64 = base64.b64encode(image_data).decode('utf-8')
                
                # Prepare the user message with PNG image
                user_content = [
                    {
                        "type": "text",
                        "text": f"""Extract ALL content from page {page_num} of this document image:
- Extract all text (headings, paragraphs, labels)
- Extract all data from any tables (including headers and all rows)
- Extract all information from any charts or graphs (titles, axis labels, data points, legends)
- Extract any text or information from images or diagrams
- Convert everything into simple factual sentences
- Use ONLY the information visible in the image
- Do not add any information that is not explicitly shown"""
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        }
                    }
                ]

                # Prepare API request
                url = f"{self.base_url}/chat/completions"
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}"
                }

                data = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": user_content
                        }
                    ],
                    "stream": False,
                    "max_tokens": 4000
                }

                logger.info(f"Sending page {page_num} to FastRouter API")

                # Make API call
                response = requests.post(url, headers=headers, json=data, timeout=300)

                if response.status_code != 200:
                    logger.error(f"FastRouter API error on page {page_num}: {response.status_code} - {response.text}")
                    continue

                response_data = response.json()

                if "choices" not in response_data or not response_data["choices"]:
                    logger.error(f"No choices in response for page {page_num}")
                    continue

                page_text = response_data["choices"][0]["message"]["content"]

                if page_text and page_text.strip():
                    all_pages_text.append(page_text.strip())
                    logger.info(f"Extracted {len(page_text)} characters from page {page_num}")

            if not all_pages_text:
                logger.warning("No text extracted from any page")
                return None

            # Combine all pages
            combined_text = "\n\n".join(all_pages_text)
            logger.info(f"Successfully processed {len(all_pages_text)} pages. Total: {len(combined_text)} characters")
            
            return combined_text

        except requests.exceptions.Timeout:
            logger.error("FastRouter API request timed out")
            return None
        except requests.exceptions.RequestException as e:
            logger.error(f"FastRouter API request failed: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in vision model processing: {str(e)}")
            return None
        finally:
            # Clean up temporary PNG files
            if png_paths:
                for png_path in png_paths:
                    if os.path.exists(png_path):
                        try:
                            os.unlink(png_path)
                            logger.info(f"Cleaned up temporary PNG: {png_path}")
                        except Exception as e:
                            logger.warning(f"Failed to delete temporary PNG {png_path}: {str(e)}")