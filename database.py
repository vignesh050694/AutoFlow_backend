"""
Database configuration and models for AutoFlow backend.
Provides SQLAlchemy engine, session management, and ORM models.
"""
from datetime import datetime
from uuid import uuid4
from sqlalchemy import create_engine, Column, String, Integer, DateTime, ForeignKey, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from config import settings

# Create SQLAlchemy engine
engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,  # Verify connections before using them
    echo=False  # Set to True for SQL query logging during development
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create declarative base for models
Base = declarative_base()


def get_db():
    """
    Dependency function to get database session.
    Yields a database session and ensures it's closed after use.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class Profile(Base):
    """Profile model for organizing documents into separate contexts (personal, work, etc.)."""
    
    __tablename__ = "profiles"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4, name="profile_id")
    name = Column(String(50), unique=True, nullable=False)
    type = Column(String(20), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    
    # Relationship to profile documents
    profile_documents = relationship("ProfileDocument", back_populates="profile", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Profile(id={self.id}, name={self.name}, type={self.type})>"


class User(Base):
    """User model for storing user account information."""
    
    __tablename__ = "users"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # Relationship to profile documents
    profile_documents = relationship("ProfileDocument", back_populates="user", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<User(id={self.id}, email={self.email})>"


class ProfileDocument(Base):
    """ProfileDocument model for storing uploaded file metadata."""
    
    __tablename__ = "profile_documents"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    profile_id = Column(UUID(as_uuid=True), ForeignKey("profiles.profile_id", ondelete="CASCADE"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(512), nullable=False)
    file_size = Column(Integer, nullable=False)
    upload_date = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # Relationship to user
    user = relationship("User", back_populates="profile_documents")
    
    # Relationship to profile
    profile = relationship("Profile", back_populates="profile_documents")
    
    # Relationship to document chunks
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<ProfileDocument(id={self.id}, filename={self.filename}, user_id={self.user_id}, profile_id={self.profile_id})>"


class DocumentChunk(Base):
    """DocumentChunk model for storing text chunks extracted from profile documents."""
    
    __tablename__ = "document_chunks"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("profile_documents.id", ondelete="CASCADE"), nullable=False, index=True)
    profile_id = Column(UUID(as_uuid=True), ForeignKey("profiles.profile_id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    chunk_text = Column(Text, nullable=False)
    page_number = Column(Integer, nullable=True)
    token_count = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # Relationship to profile document
    document = relationship("ProfileDocument", back_populates="chunks")
    
    # Relationship to embedding records
    embeddings = relationship("EmbeddingRecord", back_populates="chunk", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<DocumentChunk(id={self.id}, document_id={self.document_id}, profile_id={self.profile_id}, chunk_index={self.chunk_index})>"


class EmbeddingRecord(Base):
    """EmbeddingRecord model for storing vector embedding metadata."""
    
    __tablename__ = "embedding_records"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    chunk_id = Column(UUID(as_uuid=True), ForeignKey("document_chunks.id", ondelete="CASCADE"), nullable=False, index=True)
    vector_id = Column(String(255), nullable=False)
    embedding_model = Column(String(100), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # Relationship to document chunk
    chunk = relationship("DocumentChunk", back_populates="embeddings")
    
    def __repr__(self):
        return f"<EmbeddingRecord(id={self.id}, chunk_id={self.chunk_id}, vector_id={self.vector_id})>"


def init_db():
    """
    Initialize database by creating all tables.
    This function should be called once during application setup.
    """
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully")


def drop_db():
    """
    Drop all database tables.
    WARNING: This will delete all data. Use only for development/testing.
    """
    Base.metadata.drop_all(bind=engine)
    print("Database tables dropped successfully")


if __name__ == "__main__":
    # When run directly, initialize the database
    print("Initializing database...")
    init_db()
