"""
Profiles router for managing user profiles/contexts.
"""
import logging
from uuid import UUID
from datetime import datetime
from fastapi import APIRouter, HTTPException, Request, status, Depends
from sqlalchemy.orm import Session
from database import get_db, Profile as DBProfile
from models.schemas import (
    ProfileCreateRequest,
    ProfileResponse,
    ProfileListResponse,
    ProfileStatsResponse
)
from qdrant_client.models import Filter, FieldCondition, MatchValue

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/profiles",
    tags=["profiles"]
)


@router.post("/", response_model=ProfileResponse, status_code=status.HTTP_201_CREATED)
async def create_profile(
    request: Request,
    data: ProfileCreateRequest,
    db: Session = Depends(get_db),
    user_id: str = "00000000-0000-0000-0000-000000000001"  # TODO: Replace with actual auth
):
    """
    Create a new profile for the user in Postgres.
    
    Profiles allow users to separate their knowledge base into different contexts
    (e.g., "Professional", "Founder", "Personal").
    
    Args:
        request: FastAPI request object
        data: Profile creation data (name, type)
        db: Database session
        user_id: User ID (from auth in production)
        
    Returns:
        ProfileResponse with profile details
    """
    try:
        # Validate user_id
        try:
            user_uuid = UUID(user_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid user_id format"
            )
        
        # Check if profile with this name already exists in Postgres
        existing_profile = db.query(DBProfile).filter(DBProfile.name == data.name).first()
        if existing_profile:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Profile '{data.name}' already exists"
            )
        
        # Create profile in Postgres
        new_profile = DBProfile(
            name=data.name,
            type=data.type,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow()
        )
        db.add(new_profile)
        db.commit()
        db.refresh(new_profile)
        
        logger.info(f"Created profile '{new_profile.name}' (ID: {new_profile.id}) for user {user_id}")
        
        return ProfileResponse(
            profile_id=new_profile.id,
            name=new_profile.name,
            type=new_profile.type,
            document_count=0,
            created_at=new_profile.created_at,
            updated_at=new_profile.updated_at
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating profile: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create profile: {str(e)}"
        )


@router.get("/", response_model=ProfileListResponse)
async def list_profiles(
    request: Request,
    db: Session = Depends(get_db),
    user_id: str = "00000000-0000-0000-0000-000000000001"
):
    """
    List all profiles from Postgres with document counts from Qdrant.
    
    Args:
        request: FastAPI request object
        db: Database session
        user_id: User ID (from auth in production)
        
    Returns:
        ProfileListResponse with list of profiles
    """
    try:
        # Validate user_id
        try:
            user_uuid = UUID(user_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid user_id format"
            )
        
        # Get all profiles from Postgres
        db_profiles = db.query(DBProfile).all()
        
        # Get document counts from Qdrant
        qdrant_client = request.app.state.qdrant_client
        from config import settings
        
        profiles = []
        for db_profile in db_profiles:
            # Generate profile_id string (lowercase with hyphens)
            profile_id_str = db_profile.name.lower().replace(" ", "-")
            
            # Count documents in Qdrant for this profile
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="user_id",
                        match=MatchValue(value=str(user_uuid))
                    ),
                    FieldCondition(
                        key="profile_id",
                        match=MatchValue(value=profile_id_str)
                    )
                ]
            )
            
            # Count documents
            all_docs, _ = qdrant_client.scroll(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                scroll_filter=search_filter,
                limit=1  # We just need to check if any exist
            )
            
            # Get actual count (scroll through all if needed)
            if all_docs:
                count_result, _ = qdrant_client.scroll(
                    collection_name=settings.QDRANT_COLLECTION_NAME,
                    scroll_filter=search_filter,
                    limit=1000
                )
                document_count = len(count_result)
            else:
                document_count = 0
            
            profiles.append(ProfileResponse(
                profile_id=db_profile.id,
                name=db_profile.name,
                type=db_profile.type,
                document_count=document_count,
                created_at=db_profile.created_at,
                updated_at=db_profile.updated_at
            ))
        
        logger.info(f"Found {len(profiles)} profiles in Postgres for user {user_id}")
        return ProfileListResponse(profiles=profiles)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing profiles: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list profiles: {str(e)}"
        )


@router.get("/{profile_id}/stats", response_model=ProfileStatsResponse)
async def get_profile_stats(
    request: Request,
    profile_id: str,
    user_id: str = "00000000-0000-0000-0000-000000000001"
):
    """
    Get detailed statistics for a specific profile.
    
    Args:
        request: FastAPI request object
        profile_id: Profile ID to get stats for
        user_id: User ID (from auth in production)
        
    Returns:
        ProfileStatsResponse with detailed statistics
    """
    try:
        # Validate user_id
        try:
            user_uuid = UUID(user_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid user_id format"
            )
        
        qdrant_client = request.app.state.qdrant_client
        from config import settings
        
        # Get all documents for this profile
        search_filter = Filter(
            must=[
                FieldCondition(
                    key="user_id",
                    match=MatchValue(value=str(user_uuid))
                ),
                FieldCondition(
                    key="profile_id",
                    match=MatchValue(value=profile_id)
                )
            ]
        )
        
        docs, _ = qdrant_client.scroll(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            scroll_filter=search_filter,
            limit=1000
        )
        
        if not docs:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Profile '{profile_id}' not found"
            )
        
        # Calculate stats
        chunk_count = len(docs)
        total_size = sum(len(doc.payload.get("chunk_text", "")) for doc in docs)
        
        # Get unique filenames to count documents
        filenames = set(doc.payload.get("filename") for doc in docs if doc.payload.get("filename"))
        document_count = len(filenames)
        
        from datetime import datetime
        return ProfileStatsResponse(
            profile_id=UUID(user_id),  # Placeholder
            document_count=document_count,
            chunk_count=chunk_count,
            total_size_bytes=total_size,
            last_updated=datetime.now()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting profile stats: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get profile stats: {str(e)}"
        )


@router.delete("/{profile_name}")
async def delete_profile(
    request: Request,
    profile_name: str,
    db: Session = Depends(get_db),
    user_id: str = "00000000-0000-0000-0000-000000000001"
):
    """
    Delete a profile from Postgres (cascade deletes Qdrant data).
    
    WARNING: This permanently deletes all knowledge base data for this profile.
    
    Args:
        request: FastAPI request object
        profile_name: Profile name to delete
        db: Database session
        user_id: User ID (from auth in production)
        
    Returns:
        Success message with count of deleted documents
    """
    try:
        # Validate user_id
        try:
            user_uuid = UUID(user_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid user_id format"
            )
        
        # Prevent deletion of default profile
        if profile_name.lower() == "default":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot delete the default profile"
            )
        
        # Find profile in Postgres
        db_profile = db.query(DBProfile).filter(DBProfile.name == profile_name).first()
        if not db_profile:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Profile '{profile_name}' not found"
            )
        
        # Generate profile_id string for Qdrant
        profile_id_str = profile_name.lower().replace(" ", "-")
        
        # Count documents in Qdrant before deletion
        qdrant_client = request.app.state.qdrant_client
        from config import settings
        
        search_filter = Filter(
            must=[
                FieldCondition(
                    key="user_id",
                    match=MatchValue(value=str(user_uuid))
                ),
                FieldCondition(
                    key="profile_id",
                    match=MatchValue(value=profile_id_str)
                )
            ]
        )
        
        # Get all document IDs
        docs, _ = qdrant_client.scroll(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            scroll_filter=search_filter,
            limit=1000
        )
        
        doc_count = len(docs)
        
        # Delete from Qdrant first
        if docs:
            doc_ids = [str(doc.id) for doc in docs]
            qdrant_client.delete(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                points_selector=doc_ids
            )
        
        # Delete from Postgres (will cascade to related tables)
        db.delete(db_profile)
        db.commit()
        
        logger.info(f"Deleted profile '{profile_name}' (ID: {db_profile.id}) with {doc_count} documents for user {user_id}")
        
        return {
            "success": True,
            "message": f"Profile '{profile_name}' deleted successfully",
            "documents_deleted": doc_count
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting profile: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete profile: {str(e)}"
        )
