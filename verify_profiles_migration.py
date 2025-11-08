"""
Verification script to check profiles migration.
"""
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker
from config import settings
from database import Profile

def verify_profiles_migration():
    """Verify that the profiles migration was successful."""
    print("Verifying profiles migration...\n")
    
    engine = create_engine(settings.DATABASE_URL)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()
    inspector = inspect(engine)
    
    try:
        # Check profiles table exists
        if "profiles" in inspector.get_table_names():
            print("✓ profiles table exists")
            
            # Check columns
            columns = [col['name'] for col in inspector.get_columns("profiles")]
            print(f"  Columns: {', '.join(columns)}")
            
            # Check indexes
            indexes = inspector.get_indexes("profiles")
            print(f"  Indexes: {len(indexes)}")
            for idx in indexes:
                print(f"    - {idx['name']}: {idx['column_names']}")
            
            # Check default profile
            default_profile = db.query(Profile).filter(Profile.name == "Default").first()
            if default_profile:
                print(f"\n✓ Default profile exists")
                print(f"  ID: {default_profile.id}")
                print(f"  Name: {default_profile.name}")
                print(f"  Type: {default_profile.type}")
                print(f"  Created: {default_profile.created_at}")
            else:
                print("\n✗ Default profile not found")
        else:
            print("✗ profiles table does not exist")
        
        # Check profile_documents table
        print("\n" + "="*60)
        if "profile_documents" in inspector.get_table_names():
            print("✓ profile_documents table exists")
            
            columns = inspector.get_columns("profile_documents")
            profile_id_col = next((col for col in columns if col['name'] == 'profile_id'), None)
            
            if profile_id_col:
                print(f"  ✓ profile_id column exists")
                print(f"    - Nullable: {profile_id_col['nullable']}")
                print(f"    - Type: {profile_id_col['type']}")
            else:
                print("  ✗ profile_id column not found")
            
            # Check foreign keys
            fks = inspector.get_foreign_keys("profile_documents")
            profile_fk = next((fk for fk in fks if fk['referred_table'] == 'profiles'), None)
            if profile_fk:
                print(f"  ✓ Foreign key to profiles exists")
                print(f"    - Constraint: {profile_fk['name']}")
                print(f"    - On delete: {profile_fk.get('ondelete', 'N/A')}")
            else:
                print("  ✗ Foreign key to profiles not found")
            
            # Check data migration
            with engine.connect() as conn:
                result = conn.execute(text(
                    "SELECT COUNT(*) as total, "
                    "COUNT(profile_id) as with_profile "
                    "FROM profile_documents"
                ))
                row = result.fetchone()
                print(f"\n  Data migration status:")
                print(f"    - Total documents: {row[0]}")
                print(f"    - Documents with profile_id: {row[1]}")
                if row[0] == row[1]:
                    print(f"    ✓ All documents have profile_id")
                else:
                    print(f"    ✗ {row[0] - row[1]} documents missing profile_id")
        
        # Check document_chunks table
        print("\n" + "="*60)
        if "document_chunks" in inspector.get_table_names():
            print("✓ document_chunks table exists")
            
            columns = inspector.get_columns("document_chunks")
            profile_id_col = next((col for col in columns if col['name'] == 'profile_id'), None)
            
            if profile_id_col:
                print(f"  ✓ profile_id column exists")
                print(f"    - Nullable: {profile_id_col['nullable']}")
                print(f"    - Type: {profile_id_col['type']}")
            else:
                print("  ✗ profile_id column not found")
            
            # Check foreign keys
            fks = inspector.get_foreign_keys("document_chunks")
            profile_fk = next((fk for fk in fks if fk['referred_table'] == 'profiles'), None)
            if profile_fk:
                print(f"  ✓ Foreign key to profiles exists")
                print(f"    - Constraint: {profile_fk['name']}")
                print(f"    - On delete: {profile_fk.get('ondelete', 'N/A')}")
            else:
                print("  ✗ Foreign key to profiles not found")
            
            # Check data migration
            with engine.connect() as conn:
                result = conn.execute(text(
                    "SELECT COUNT(*) as total, "
                    "COUNT(profile_id) as with_profile "
                    "FROM document_chunks"
                ))
                row = result.fetchone()
                print(f"\n  Data migration status:")
                print(f"    - Total chunks: {row[0]}")
                print(f"    - Chunks with profile_id: {row[1]}")
                if row[0] == row[1]:
                    print(f"    ✓ All chunks have profile_id")
                else:
                    print(f"    ✗ {row[0] - row[1]} chunks missing profile_id")
        
        print("\n" + "="*60)
        print("Verification complete!")
        
    finally:
        db.close()

if __name__ == "__main__":
    verify_profiles_migration()
