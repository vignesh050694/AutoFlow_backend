# Image-Based PDF Form Filling Implementation

## Overview

This implementation allows AutoFlow to fill **non-fillable PDFs** (regular PDFs without interactive form fields) by using an image-based approach with AI-powered field detection.

## Problem

Your PDF doesn't have fillable form fields (AcroForm), which means the standard pypdf approach cannot work. Regular PDFs are just static documents without interactive elements.

## Solution

We implemented a 3-step image-based approach:

### 1. **Field Detection with Qwen VL**

- Converts the PDF to analyze its visual layout
- Uses Qwen 2.5-VL-32B vision model to detect:
  - Where form fields are located (x, y coordinates)
  - What each field is asking for (semantic labels)
  - What type of data is expected (text, email, phone, etc.)

### 2. **Data Matching**

- Uses your existing LLM + RAG pipeline to match detected fields with profile data
- Same intelligent matching as web forms and fillable PDFs

### 3. **Image Overlay**

- Converts PDF pages to high-resolution images (300 DPI)
- Draws text values at detected coordinates
- Converts back to PDF

## Architecture

```
Non-fillable PDF Upload
         ↓
[ImagePDFService.detect_fields_from_pdf()]
    • Encodes PDF to base64
    • Sends to Qwen VL with detection prompt
    • Receives JSON with field positions & labels
         ↓
[LLM Service + Vector Search]
    • Matches fields to profile data
    • Generates values (same as before)
         ↓
[ImagePDFService.fill_pdf_with_images()]
    • Converts PDF → Images (pdf2image)
    • Draws text on images at coordinates (PIL)
    • Converts Images → PDF (reportlab)
         ↓
Filled PDF returned
```

## Key Components

### 1. `services/image_pdf_service.py`

**`detect_fields_from_pdf(pdf_path)`**

- Sends PDF to Qwen VL with detailed prompt
- Prompt asks for: field_name, label, type, description, page, position (x, y percentages)
- Returns structured field list

**`fill_pdf_with_images(pdf_path, fields, field_values)`**

- Converts PDF pages to 300 DPI images
- Groups fields by page number
- Calls `_draw_text_on_image()` for each page
- Converts filled images back to PDF

**`_draw_text_on_image(image, fields, field_values)`**

- Uses PIL to draw text at specified coordinates
- Converts percentage positions to pixel coordinates
- Uses system fonts (Helvetica on macOS)

### 2. Updated `routers/pdf.py`

**Upload Endpoint Logic:**

```python
# Try fillable PDF first
if pdf_service.validate_pdf(pdf_file):
    # Use standard pypdf extraction
    fields = pdf_service.extract_pdf_fields(...)
else:
    # Use image-based detection
    fields = image_pdf_service.detect_fields_from_pdf(...)
```

**Fill Endpoint Logic:**

```python
# Check PDF type again
if is_fillable:
    # Use pypdf filling
    filled_pdf = pdf_service.fill_pdf_fields(...)
else:
    # Use image-based filling
    filled_pdf = image_pdf_service.fill_pdf_with_images(...)
```

## Dependencies

```bash
pip install pdf2image pillow reportlab
brew install poppler  # Required for pdf2image on macOS
```

## API Flow

### Upload Non-fillable PDF

```http
POST /api/pdf/upload
Content-Type: multipart/form-data

file: your-form.pdf
user_id: "user123"
prompt: "Fill this application form"
```

**Response:**

```json
{
  "pdf_id": "uuid-here",
  "fields": [
    {
      "name": "first_name",
      "label": "First Name",
      "type": "text",
      "placeholder": "Applicant's first name"
    },
    {
      "name": "email",
      "label": "Email Address",
      "type": "email",
      "placeholder": "Contact email"
    }
  ],
  "message": "Successfully detected 15 fields using vision model",
  "field_count": 15
}
```

### Fill PDF

```http
POST /api/pdf/fill
Content-Type: application/json

{
  "pdf_id": "uuid-here",
  "user_id": "user123",
  "prompt": "Use my latest resume"
}
```

**Response:** Binary PDF file with filled fields

## How Qwen VL Detects Fields

The vision model receives this prompt:

```
Analyze this PDF document and identify all the form fields that need to be filled.

For each field you detect, provide:
1. field_name: A semantic identifier (e.g., "first_name", "email")
2. label: The human-readable label text near the field
3. field_type: The type of data expected
4. description: What information this field is asking for
5. page: Which page number
6. position: x and y as percentages from top-left

Look for:
- Underscores or blank lines where text should be entered
- Labels like "Name:", "Address:", "Phone:"
- Boxes or areas where information should be written
```

Qwen VL returns:

```json
{
  "fields": [
    {
      "field_name": "first_name",
      "label": "First Name",
      "field_type": "text",
      "description": "Applicant's first name",
      "page": 1,
      "position": { "x": 30, "y": 25 }
    }
  ]
}
```

## Advantages

✅ Works with ANY PDF (fillable or not)  
✅ Detects fields visually like a human would  
✅ No need to manually add form fields  
✅ Reuses existing LLM + RAG pipeline  
✅ High-quality output (300 DPI images)

## Limitations

⚠️ **Cost**: Qwen VL calls are more expensive than text-only LLM calls  
⚠️ **Speed**: Image processing takes longer than form field filling  
⚠️ **Accuracy**: Position detection depends on Qwen VL's visual understanding  
⚠️ **Font matching**: May not perfectly match original PDF fonts

## Testing

1. **Start backend:**

   ```bash
   cd AutoFlow_backend
   source .venv/bin/activate
   uvicorn main:app --reload
   ```

2. **Upload non-fillable PDF:**

   ```bash
   curl -X POST http://localhost:8000/api/pdf/upload \
     -F "file=@your-form.pdf" \
     -F "user_id=test_user"
   ```

3. **Check response for detected fields**

4. **Fill PDF:**
   ```bash
   curl -X POST http://localhost:8000/api/pdf/fill \
     -H "Content-Type: application/json" \
     -d '{"pdf_id": "uuid-from-upload", "user_id": "test_user"}' \
     --output filled.pdf
   ```

## Future Improvements

1. **Caching**: Cache Qwen VL field detection results for same PDF
2. **Position refinement**: Fine-tune coordinates with image processing
3. **Font matching**: Extract and match original PDF fonts
4. **Handwriting**: Support handwritten-style text rendering
5. **Checkbox/Radio**: Extend to checkbox and radio button detection
6. **Multi-page optimization**: Batch process pages in parallel

## Cost Estimation

- **Qwen VL call**: ~$0.10-0.30 per PDF (depending on pages)
- **GPT-4o-mini**: ~$0.01 per form fill
- **Total**: ~$0.11-0.31 per non-fillable PDF fill

Compare to fillable PDFs: ~$0.01 (no vision model needed)

## When to Use

**Use image-based approach when:**

- PDF has no form fields (validation fails)
- PDF is a scanned document
- PDF is an image-based form
- Manual field detection is needed

**Use standard pypdf approach when:**

- PDF has fillable form fields
- Faster processing required
- Lower cost needed
- Higher accuracy guaranteed

---

## Summary

You now have a complete solution for both fillable and non-fillable PDFs:

1. **Fillable PDFs**: Fast, accurate, cheap (pypdf)
2. **Non-fillable PDFs**: AI-powered visual detection (Qwen VL + image processing)

The system automatically detects which approach to use based on the PDF structure!
