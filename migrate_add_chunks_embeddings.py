"""
Database migration script to add document_chunks and embedding_records tables.
This script creates the new tables with proper indexes for the document processing pipeline.
"""
from sqlalchemy import create_engine, text, inspect
from config import settings
from database import Base, DocumentChunk, EmbeddingRecord

def check_table_exists(engine, table_name):
    """Check if a table exists in the database."""
    inspector = inspect(engine)
    return table_name in inspector.get_table_names()

def migrate_add_chunks_embeddings():
    """
    Add document_chunks and embedding_records tables to the database.
    This migration is idempotent - it can be run multiple times safely.
    """
    print("Starting migration: Add document_chunks and embedding_records tables")
    
    # Create engine
    engine = create_engine(settings.DATABASE_URL, echo=True)
    
    # Check if tables already exist
    chunks_exists = check_table_exists(engine, "document_chunks")
    embeddings_exists = check_table_exists(engine, "embedding_records")
    
    if chunks_exists and embeddings_exists:
        print("✓ Tables already exist. Migration not needed.")
        return
    
    # Create tables
    print("Creating new tables...")
    
    # Create only the new tables
    DocumentChunk.__table__.create(engine, checkfirst=True)
    EmbeddingRecord.__table__.create(engine, checkfirst=True)
    
    print("✓ Tables created successfully")
    
    # Verify indexes were created
    with engine.connect() as conn:
        inspector = inspect(engine)
        
        # Check document_chunks indexes
        chunks_indexes = inspector.get_indexes("document_chunks")
        print(f"✓ document_chunks indexes: {[idx['name'] for idx in chunks_indexes]}")
        
        # Check embedding_records indexes
        embeddings_indexes = inspector.get_indexes("embedding_records")
        print(f"✓ embedding_records indexes: {[idx['name'] for idx in embeddings_indexes]}")
    
    print("Migration completed successfully!")

def rollback_migration():
    """
    Rollback the migration by dropping the new tables.
    WARNING: This will delete all data in these tables.
    """
    print("Rolling back migration: Dropping document_chunks and embedding_records tables")
    
    engine = create_engine(settings.DATABASE_URL, echo=True)
    
    # Drop tables in reverse order (due to foreign keys)
    with engine.connect() as conn:
        conn.execute(text("DROP TABLE IF EXISTS embedding_records CASCADE"))
        conn.execute(text("DROP TABLE IF EXISTS document_chunks CASCADE"))
        conn.commit()
    
    print("✓ Rollback completed successfully")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "rollback":
        rollback_migration()
    else:
        migrate_add_chunks_embeddings()
