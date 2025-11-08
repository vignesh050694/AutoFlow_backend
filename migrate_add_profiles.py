"""
Database migration script to add profiles support.
This script:
1. Creates the profiles table
2. Creates a default "Default" profile
3. Migrates existing profile_documents and document_chunks to associate with default profile
4. Makes profile_id NOT NULL after data migration
"""
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.orm import sessionmaker
from uuid import uuid4
from datetime import datetime
from config import settings
from database import Base, Profile

def check_table_exists(engine, table_name):
    """Check if a table exists in the database."""
    inspector = inspect(engine)
    return table_name in inspector.get_table_names()

def check_column_exists(engine, table_name, column_name):
    """Check if a column exists in a table."""
    inspector = inspect(engine)
    columns = [col['name'] for col in inspector.get_columns(table_name)]
    return column_name in columns

def migrate_add_profiles():
    """
    Add profiles table and migrate existing data.
    This migration is idempotent - it can be run multiple times safely.
    """
    print("Starting migration: Add profiles support")
    
    # Create engine and session
    engine = create_engine(settings.DATABASE_URL, echo=True)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()
    
    try:
        # Step 1: Create profiles table if it doesn't exist
        print("\n[Step 1] Creating profiles table...")
        profiles_exists = check_table_exists(engine, "profiles")
        
        if not profiles_exists:
            Profile.__table__.create(engine, checkfirst=True)
            print("✓ Profiles table created")
        else:
            print("✓ Profiles table already exists")
        
        # Step 2: Create default profile if it doesn't exist
        print("\n[Step 2] Creating default profile...")
        default_profile = db.query(Profile).filter(Profile.name == "Default").first()
        
        if not default_profile:
            default_profile = Profile(
                id=uuid4(),
                name="Default",
                type="personal",
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow()
            )
            db.add(default_profile)
            db.commit()
            db.refresh(default_profile)
            print(f"✓ Default profile created with ID: {default_profile.id}")
        else:
            print(f"✓ Default profile already exists with ID: {default_profile.id}")
        
        default_profile_id = default_profile.id
        
        # Step 3: Add profile_id column to profile_documents if it doesn't exist
        print("\n[Step 3] Checking profile_documents table...")
        if check_table_exists(engine, "profile_documents"):
            if not check_column_exists(engine, "profile_documents", "profile_id"):
                print("Adding profile_id column to profile_documents...")
                with engine.connect() as conn:
                    conn.execute(text(
                        "ALTER TABLE profile_documents "
                        "ADD COLUMN profile_id UUID"
                    ))
                    conn.commit()
                print("✓ profile_id column added to profile_documents")
            else:
                print("✓ profile_id column already exists in profile_documents")
            
            # Migrate existing records to default profile
            print("Migrating existing profile_documents to default profile...")
            with engine.connect() as conn:
                result = conn.execute(text(
                    "UPDATE profile_documents "
                    "SET profile_id = :profile_id "
                    "WHERE profile_id IS NULL"
                ), {"profile_id": str(default_profile_id)})
                conn.commit()
                print(f"✓ Migrated {result.rowcount} profile_documents to default profile")
            
            # Add foreign key constraint
            print("Adding foreign key constraint...")
            with engine.connect() as conn:
                # Check if constraint already exists
                inspector = inspect(engine)
                fks = inspector.get_foreign_keys("profile_documents")
                fk_exists = any(fk['referred_table'] == 'profiles' for fk in fks)
                
                if not fk_exists:
                    conn.execute(text(
                        "ALTER TABLE profile_documents "
                        "ADD CONSTRAINT fk_profile_documents_profile_id "
                        "FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) "
                        "ON DELETE CASCADE"
                    ))
                    conn.commit()
                    print("✓ Foreign key constraint added")
                else:
                    print("✓ Foreign key constraint already exists")
            
            # Make profile_id NOT NULL
            print("Making profile_id NOT NULL...")
            with engine.connect() as conn:
                conn.execute(text(
                    "ALTER TABLE profile_documents "
                    "ALTER COLUMN profile_id SET NOT NULL"
                ))
                conn.commit()
                print("✓ profile_id is now NOT NULL in profile_documents")
            
            # Add index on profile_id if it doesn't exist
            print("Adding index on profile_id...")
            with engine.connect() as conn:
                inspector = inspect(engine)
                indexes = inspector.get_indexes("profile_documents")
                index_exists = any('profile_id' in idx.get('column_names', []) for idx in indexes)
                
                if not index_exists:
                    conn.execute(text(
                        "CREATE INDEX idx_profile_documents_profile_id "
                        "ON profile_documents(profile_id)"
                    ))
                    conn.commit()
                    print("✓ Index created on profile_documents.profile_id")
                else:
                    print("✓ Index already exists on profile_documents.profile_id")
        else:
            print("⚠ profile_documents table does not exist, skipping")
        
        # Step 4: Add profile_id column to document_chunks if it doesn't exist
        print("\n[Step 4] Checking document_chunks table...")
        if check_table_exists(engine, "document_chunks"):
            if not check_column_exists(engine, "document_chunks", "profile_id"):
                print("Adding profile_id column to document_chunks...")
                with engine.connect() as conn:
                    conn.execute(text(
                        "ALTER TABLE document_chunks "
                        "ADD COLUMN profile_id UUID"
                    ))
                    conn.commit()
                print("✓ profile_id column added to document_chunks")
            else:
                print("✓ profile_id column already exists in document_chunks")
            
            # Migrate existing records to default profile
            print("Migrating existing document_chunks to default profile...")
            with engine.connect() as conn:
                result = conn.execute(text(
                    "UPDATE document_chunks "
                    "SET profile_id = :profile_id "
                    "WHERE profile_id IS NULL"
                ), {"profile_id": str(default_profile_id)})
                conn.commit()
                print(f"✓ Migrated {result.rowcount} document_chunks to default profile")
            
            # Add foreign key constraint
            print("Adding foreign key constraint...")
            with engine.connect() as conn:
                # Check if constraint already exists
                inspector = inspect(engine)
                fks = inspector.get_foreign_keys("document_chunks")
                fk_exists = any(fk['referred_table'] == 'profiles' for fk in fks)
                
                if not fk_exists:
                    conn.execute(text(
                        "ALTER TABLE document_chunks "
                        "ADD CONSTRAINT fk_document_chunks_profile_id "
                        "FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) "
                        "ON DELETE CASCADE"
                    ))
                    conn.commit()
                    print("✓ Foreign key constraint added")
                else:
                    print("✓ Foreign key constraint already exists")
            
            # Make profile_id NOT NULL
            print("Making profile_id NOT NULL...")
            with engine.connect() as conn:
                conn.execute(text(
                    "ALTER TABLE document_chunks "
                    "ALTER COLUMN profile_id SET NOT NULL"
                ))
                conn.commit()
                print("✓ profile_id is now NOT NULL in document_chunks")
            
            # Add index on profile_id if it doesn't exist
            print("Adding index on profile_id...")
            with engine.connect() as conn:
                inspector = inspect(engine)
                indexes = inspector.get_indexes("document_chunks")
                index_exists = any('profile_id' in idx.get('column_names', []) for idx in indexes)
                
                if not index_exists:
                    conn.execute(text(
                        "CREATE INDEX idx_document_chunks_profile_id "
                        "ON document_chunks(profile_id)"
                    ))
                    conn.commit()
                    print("✓ Index created on document_chunks.profile_id")
                else:
                    print("✓ Index already exists on document_chunks.profile_id")
        else:
            print("⚠ document_chunks table does not exist, skipping")
        
        print("\n" + "="*60)
        print("Migration completed successfully!")
        print("="*60)
        print(f"Default profile ID: {default_profile_id}")
        print("All existing documents and chunks have been associated with the default profile.")
        
    except Exception as e:
        print(f"\n✗ Migration failed: {str(e)}")
        db.rollback()
        raise
    finally:
        db.close()

def rollback_migration():
    """
    Rollback the migration by removing profile support.
    WARNING: This will delete all profile data and remove profile associations.
    """
    print("Rolling back migration: Removing profiles support")
    
    engine = create_engine(settings.DATABASE_URL, echo=True)
    
    with engine.connect() as conn:
        # Remove NOT NULL constraint and foreign keys from document_chunks
        if check_table_exists(engine, "document_chunks"):
            print("Removing profile_id from document_chunks...")
            conn.execute(text(
                "ALTER TABLE document_chunks "
                "DROP CONSTRAINT IF EXISTS fk_document_chunks_profile_id"
            ))
            conn.execute(text(
                "ALTER TABLE document_chunks "
                "DROP COLUMN IF EXISTS profile_id CASCADE"
            ))
            print("✓ profile_id removed from document_chunks")
        
        # Remove NOT NULL constraint and foreign keys from profile_documents
        if check_table_exists(engine, "profile_documents"):
            print("Removing profile_id from profile_documents...")
            conn.execute(text(
                "ALTER TABLE profile_documents "
                "DROP CONSTRAINT IF EXISTS fk_profile_documents_profile_id"
            ))
            conn.execute(text(
                "ALTER TABLE profile_documents "
                "DROP COLUMN IF EXISTS profile_id CASCADE"
            ))
            print("✓ profile_id removed from profile_documents")
        
        # Drop profiles table
        conn.execute(text("DROP TABLE IF EXISTS profiles CASCADE"))
        conn.commit()
        print("✓ Profiles table dropped")
    
    print("✓ Rollback completed successfully")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "rollback":
        rollback_migration()
    else:
        migrate_add_profiles()
