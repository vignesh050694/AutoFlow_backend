"""
Verification script to check that document_chunks and embedding_records tables exist
and have the correct structure.
"""
from sqlalchemy import inspect
from database import engine, DocumentChunk, EmbeddingRecord, ProfileDocument

def verify_tables():
    """Verify that the new tables exist with correct columns and relationships."""
    inspector = inspect(engine)
    
    print("Verifying database tables...\n")
    
    # Check document_chunks table
    if "document_chunks" in inspector.get_table_names():
        print("✓ document_chunks table exists")
        columns = inspector.get_columns("document_chunks")
        column_names = [col['name'] for col in columns]
        print(f"  Columns: {', '.join(column_names)}")
        
        foreign_keys = inspector.get_foreign_keys("document_chunks")
        print(f"  Foreign keys: {len(foreign_keys)}")
        for fk in foreign_keys:
            print(f"    - {fk['constrained_columns']} -> {fk['referred_table']}.{fk['referred_columns']}")
        
        indexes = inspector.get_indexes("document_chunks")
        print(f"  Indexes: {len(indexes)}")
        for idx in indexes:
            print(f"    - {idx['name']}: {idx['column_names']}")
    else:
        print("✗ document_chunks table NOT found")
    
    print()
    
    # Check embedding_records table
    if "embedding_records" in inspector.get_table_names():
        print("✓ embedding_records table exists")
        columns = inspector.get_columns("embedding_records")
        column_names = [col['name'] for col in columns]
        print(f"  Columns: {', '.join(column_names)}")
        
        foreign_keys = inspector.get_foreign_keys("embedding_records")
        print(f"  Foreign keys: {len(foreign_keys)}")
        for fk in foreign_keys:
            print(f"    - {fk['constrained_columns']} -> {fk['referred_table']}.{fk['referred_columns']}")
        
        indexes = inspector.get_indexes("embedding_records")
        print(f"  Indexes: {len(indexes)}")
        for idx in indexes:
            print(f"    - {idx['name']}: {idx['column_names']}")
    else:
        print("✗ embedding_records table NOT found")
    
    print("\n" + "="*60)
    print("Verification complete!")

if __name__ == "__main__":
    verify_tables()
