"""
Pydantic schemas for request/response validation.
"""
from datetime import datetime
from uuid import UUID
from pydantic import BaseModel, EmailStr, Field
from typing import List, Union, Any, Optional


class UserRegistration(BaseModel):
    """Schema for user registration request."""
    email: EmailStr
    password: str


class UserResponse(BaseModel):
    """Schema for user response."""
    id: UUID
    email: str
    created_at: datetime
    
    class Config:
        from_attributes = True


class FileUploadResponse(BaseModel):
    """Schema for file upload response."""
    id: UUID
    filename: str
    file_size: int
    upload_date: datetime
    
    class Config:
        from_attributes = True


class MultipleFileUploadResponse(BaseModel):
    """Schema for multiple file upload response."""
    message: str
    files: List[FileUploadResponse]


class LoginRequest(BaseModel):
    """Schema for login request."""
    email: EmailStr
    password: str


class UserInfo(BaseModel):
    """Schema for user information in login response."""
    id: str
    email: str
    created_at: str


class LoginResponse(BaseModel):
    """Schema for login response."""
    access_token: str
    token_type: str
    user: UserInfo


class FormField(BaseModel):
    """Schema for form field metadata with enhanced pattern detection."""
    name: str
    id: str | None = None
    type: str
    label: str | None = None
    placeholder: str | None = None
    fieldPattern: str | None = "simple"  # "simple", "array", "nested_array"
    interactionHint: str | None = "direct"  # "direct", "type_and_add", "click_trigger_then_fill"
    addButtonText: str | None = None  # Text of nearby Add button if detected


class ProfileChunk(BaseModel):
    """Schema for profile chunk from vector search."""
    chunk_id: UUID
    chunk_text: str
    filename: str
    page_number: int | None = None
    similarity_score: float


class AutofillSuggestion(BaseModel):
    """Schema for autofill suggestion with field pattern support."""
    field_identifier: str
    suggested_value: Union[str, List[str], dict[str, Any]]  # Can be string, array, or nested object
    confidence: float
    source_chunks: List[str]
    field_pattern: str | None = "simple"  # "simple", "array", "nested_array"
    interaction_hint: str | None = "direct"  # "direct", "type_and_add", "click_trigger_then_fill"


class AutofillResponse(BaseModel):
    """Schema for autofill response."""
    suggestions: List[AutofillSuggestion]
    message: str | None = None
    intent: str | None = None
    intent_confidence: float | None = None
    processing_time_ms: int


class FieldDataRequest(BaseModel):
    """Schema for form field data submission."""
    url: str
    fields: List[FormField]
    profile_id: Optional[str] = Field(
        default=None,
        description="Profile ID to use for autofill. If None, uses 'default' profile"
    )


# Profile Management Schemas

class ProfileBase(BaseModel):
    """Base schema for profile with common fields."""
    name: str = Field(..., min_length=1, max_length=50)
    type: str = Field(..., pattern="^(personal|work|custom)$")


class ProfileCreateRequest(ProfileBase):
    """Schema for profile creation request."""
    pass


class ProfileUpdateRequest(ProfileBase):
    """Schema for profile update request."""
    pass


class ProfileResponse(ProfileBase):
    """Schema for profile response."""
    profile_id: UUID
    document_count: int
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True


class ProfileListResponse(BaseModel):
    """Schema for profile list response."""
    profiles: List[ProfileResponse]


class ProfileStatsResponse(BaseModel):
    """Schema for detailed profile statistics."""
    profile_id: UUID
    document_count: int
    chunk_count: int
    total_size_bytes: int
    last_updated: Optional[datetime]
    
    class Config:
        from_attributes = True


# Story/Knowledge Base Schemas

class AddStoryRequest(BaseModel):
    """Schema for adding information to knowledge base in story format."""
    data: dict[str, Any] = Field(
        ...,
        description="Dictionary of information to add (e.g., name, email, skills, etc.)",
        examples=[{
            "name": "John Doe",
            "email": "john@example.com",
            "phone": "+1-234-567-8900",
            "skills": "Python, FastAPI, React",
            "experience": "5 years as a software engineer",
            "education": "BS Computer Science"
        }]
    )
    skip_story_generation: bool = Field(
        default=False,
        description="If True, stores data as-is without converting to story format"
    )
    profile_id: Optional[str] = Field(
        default=None,
        description="Profile ID to associate with this data. If None, uses 'default' profile"
    )


class AddStoryResponse(BaseModel):
    """Schema for add story response with chunking support."""
    success: bool
    message: str
    story_text: str
    chunk_ids: list[str]
    chunk_count: int
