# Profile-Based RAG System

## Overview

Implemented a profile-based context separation system for the RAG knowledge base. Users can now create multiple profiles (e.g., "Professional", "Founder", "Personal") to keep separate contexts.

## Key Features

### 1. **Profile Creation & Management**

- Create profiles with custom names (e.g., "Professional", "Founder")
- List all profiles with document counts
- Get detailed stats for each profile
- Delete profiles and all associated data
- Default profile used when no profile specified

### 2. **Profile-Aware Storage**

- All documents/chunks stored with `profile_id` field
- Default profile used automatically if none specified
- Profile ID stored in Qdrant metadata alongside user_id

### 3. **Profile-Aware Retrieval**

- Vector search filters by both `user_id` AND `profile_id`
- Ensures complete context separation between profiles
- Falls back to "default" profile if none specified

## API Endpoints

### Profile Management

#### Create Profile

```http
POST /api/profiles/
Content-Type: application/json

{
  "name": "Professional",
  "type": "work"
}
```

#### List Profiles

```http
GET /api/profiles/
```

Response:

```json
{
  "profiles": [
    {
      "profile_id": "uuid",
      "name": "Default",
      "type": "personal",
      "document_count": 5,
      "created_at": "2025-11-09T...",
      "updated_at": "2025-11-09T..."
    },
    {
      "profile_id": "uuid",
      "name": "Professional",
      "type": "work",
      "document_count": 3,
      "created_at": "2025-11-09T...",
      "updated_at": "2025-11-09T..."
    }
  ]
}
```

#### Get Profile Stats

```http
GET /api/profiles/{profile_id}/stats
```

Response:

```json
{
  "profile_id": "uuid",
  "document_count": 3,
  "chunk_count": 15,
  "total_size_bytes": 45000,
  "last_updated": "2025-11-09T..."
}
```

#### Delete Profile

```http
DELETE /api/profiles/{profile_id}
```

### Knowledge Base (with Profile Support)

#### Add Story with Profile

```http
POST /api/knowledge/add-story
Content-Type: application/json

{
  "data": {
    "name": "John Doe",
    "title": "Founder & CEO",
    "company": "TechCorp"
  },
  "profile_id": "founder",
  "skip_story_generation": false
}
```

#### Upload PDF with Profile

```http
POST /api/knowledge/upload-pdf
Content-Type: multipart/form-data

file: <resume.pdf>
profile_id: "professional"
```

### Autofill (with Profile Support)

#### Request Autofill with Profile

```http
POST /api/fields/
Content-Type: application/json

{
  "url": "https://example.com/form",
  "fields": [...],
  "profile_id": "professional"
}
```

## Implementation Details

### Database Schema (Qdrant)

Each chunk stored with metadata:

```python
{
  "user_id": "uuid-string",
  "profile_id": "professional",  # NEW FIELD
  "chunk_text": "...",
  "chunk_index": 0,
  "total_chunks": 5,
  "filename": "resume.pdf",
  "source_type": "pdf"
}
```

### Vector Search Filtering

```python
search_filter = Filter(
    must=[
        FieldCondition(key="user_id", match=MatchValue(value=str(user_id))),
        FieldCondition(key="profile_id", match=MatchValue(value=profile_id))
    ]
)
```

### Default Behavior

- If `profile_id` is `None` or not provided → uses `"default"`
- Maintains backward compatibility
- Existing data without `profile_id` will need migration or re-upload

## Usage Examples

### Example 1: Professional Context

```python
# Upload professional resume
POST /api/knowledge/upload-pdf
{
  "file": "professional_resume.pdf",
  "profile_id": "professional"
}

# Autofill job application form
POST /api/fields/
{
  "fields": [...],
  "profile_id": "professional"
}
# Returns: Professional experience, skills, work email, etc.
```

### Example 2: Founder Context

```python
# Add founder information
POST /api/knowledge/add-story
{
  "data": {
    "role": "Founder & CEO",
    "company": "StartupXYZ",
    "pitch": "...",
    "vision": "..."
  },
  "profile_id": "founder"
}

# Autofill investor pitch form
POST /api/fields/
{
  "fields": [...],
  "profile_id": "founder"
}
# Returns: Founder role, startup details, vision, etc.
```

### Example 3: Personal Context

```python
# Upload personal documents
POST /api/knowledge/upload-pdf
{
  "file": "personal_info.pdf",
  "profile_id": "personal"
}

# Autofill personal form
POST /api/fields/
{
  "fields": [...],
  "profile_id": "personal"
}
# Returns: Personal info, hobbies, personal email, etc.
```

## Files Modified

1. **models/schemas.py**

   - Added `profile_id` field to `AddStoryRequest`
   - Added `profile_id` field to `FieldDataRequest`

2. **services/story_service.py**

   - Added `profile_id` parameter to `store_story_in_knowledge_base()`
   - Added `profile_id` parameter to `process_pdf_and_store()`
   - Added `profile_id` parameter to `process_and_store()`
   - Stores `profile_id` in Qdrant metadata (defaults to "default")

3. **services/vector_search_service.py**

   - Added `profile_id` parameter to `search_relevant_chunks()`
   - Updated search filter to include profile_id condition
   - Defaults to "default" profile if none specified

4. **routers/knowledge.py**

   - Updated `/add-story` to accept and pass `profile_id`
   - Updated `/upload-pdf` to accept and pass `profile_id`

5. **routers/fields.py**

   - Updated field autofill to accept and pass `profile_id` to vector search

6. **routers/profiles.py** (NEW)

   - Profile management endpoints
   - Create, list, get stats, delete profiles

7. **main.py**
   - Registered profiles router

## Benefits

1. **Context Separation**: Professional info separate from personal
2. **Better Accuracy**: Autofill uses relevant context for each situation
3. **Privacy**: Different contexts don't mix
4. **Flexibility**: Create unlimited custom profiles
5. **Scalability**: Easy to add more profile types

## Next Steps (Web UI)

You need to implement profile management in the web application:

1. **Profile Selection Dropdown**

   - Add dropdown in AddInformationForm to select profile
   - Default to "default" profile

2. **Profile Manager UI**

   - Create profile management page
   - List all profiles with stats
   - Create new profiles
   - Delete profiles (with confirmation)

3. **Extension Integration**

   - Store selected profile in Chrome storage
   - Send profile_id with autofill requests

4. **Visual Indicators**
   - Show which profile is active
   - Badge/icon for each profile type
   - Color coding for different profiles
