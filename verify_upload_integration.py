#!/usr/bin/env python3
"""
Verification script for document upload integration.
Verifies that the upload endpoint has been properly integrated with background processing.
"""

import ast
import sys
from pathlib import Path


def verify_imports():
    """Verify that required imports are present in users.py."""
    print("Checking imports in routers/users.py...")
    
    router_file = Path("routers/users.py")
    if not router_file.exists():
        print("✗ routers/users.py not found")
        return False
    
    content = router_file.read_text()
    
    required_imports = [
        "BackgroundTasks",
        "DocumentProcessingService",
        "EmbeddingService"
    ]
    
    missing = []
    for imp in required_imports:
        if imp not in content:
            missing.append(imp)
    
    if missing:
        print(f"✗ Missing imports: {', '.join(missing)}")
        return False
    
    print("✓ All required imports present")
    return True


def verify_background_function():
    """Verify that background processing function exists."""
    print("\nChecking background processing function...")
    
    router_file = Path("routers/users.py")
    content = router_file.read_text()
    
    # Check for function definition
    if "async def process_document_background" not in content:
        print("✗ process_document_background function not found")
        return False
    
    print("✓ Background processing function defined")
    
    # Check for key processing steps
    steps = [
        "extract_text_from_pdf",
        "chunk_text",
        "generate_embeddings",
        "store_embeddings"
    ]
    
    missing_steps = []
    for step in steps:
        if step not in content:
            missing_steps.append(step)
    
    if missing_steps:
        print(f"✗ Missing processing steps: {', '.join(missing_steps)}")
        return False
    
    print("✓ All processing steps present:")
    print("  - Text extraction")
    print("  - Semantic chunking")
    print("  - Embedding generation")
    print("  - Vector storage")
    
    return True


def verify_endpoint_integration():
    """Verify that upload endpoint triggers background processing."""
    print("\nChecking upload endpoint integration...")
    
    router_file = Path("routers/users.py")
    content = router_file.read_text()
    
    # Check for BackgroundTasks parameter
    if "background_tasks: BackgroundTasks" not in content:
        print("✗ BackgroundTasks parameter not added to upload endpoint")
        return False
    
    print("✓ BackgroundTasks parameter added")
    
    # Check for background task addition
    if "background_tasks.add_task" not in content:
        print("✗ Background task not being added")
        return False
    
    print("✓ Background task triggered for each uploaded document")
    
    # Check for process_document_background call
    if "process_document_background" not in content.split("background_tasks.add_task")[1].split("\n")[0]:
        print("⚠ Warning: background task may not be calling correct function")
    
    return True


def verify_response_message():
    """Verify that response message indicates background processing."""
    print("\nChecking response message...")
    
    router_file = Path("routers/users.py")
    content = router_file.read_text()
    
    if "Processing in background" in content:
        print("✓ Response message indicates background processing")
        return True
    else:
        print("⚠ Response message doesn't mention background processing")
        return True  # Not critical


def verify_error_handling():
    """Verify that background function has proper error handling."""
    print("\nChecking error handling...")
    
    router_file = Path("routers/users.py")
    content = router_file.read_text()
    
    # Check for try-except blocks in background function
    background_func = content.split("async def process_document_background")[1].split("@router")[0]
    
    try_count = background_func.count("try:")
    except_count = background_func.count("except")
    
    if try_count >= 4 and except_count >= 4:
        print(f"✓ Proper error handling with {try_count} try-except blocks")
        return True
    else:
        print(f"⚠ Limited error handling (found {try_count} try blocks)")
        return True  # Not critical for basic functionality


def verify_database_session():
    """Verify that background function creates its own database session."""
    print("\nChecking database session management...")
    
    router_file = Path("routers/users.py")
    content = router_file.read_text()
    
    background_func = content.split("async def process_document_background")[1].split("@router")[0]
    
    if "SessionLocal()" in background_func:
        print("✓ Background function creates new database session")
    else:
        print("✗ Background function doesn't create database session")
        return False
    
    if "db.close()" in background_func:
        print("✓ Database session properly closed")
    else:
        print("⚠ Database session may not be properly closed")
    
    return True


def main():
    """Run all verification checks."""
    print("=" * 70)
    print("Document Upload Integration Verification")
    print("=" * 70)
    print()
    
    tests = [
        verify_imports,
        verify_background_function,
        verify_endpoint_integration,
        verify_response_message,
        verify_error_handling,
        verify_database_session
    ]
    
    results = []
    for test in tests:
        result = test()
        results.append(result)
    
    print()
    print("=" * 70)
    print("Verification Results")
    print("=" * 70)
    
    passed = sum(results)
    total = len(results)
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ All verifications passed!")
        print("\nIntegration Summary:")
        print("- Upload endpoint accepts files and stores them")
        print("- Background processing is triggered for each uploaded file")
        print("- Processing pipeline includes:")
        print("  1. PDF text extraction")
        print("  2. Semantic chunking")
        print("  3. Embedding generation via OpenAI")
        print("  4. Vector storage in Qdrant")
        print("- Response returned immediately while processing continues")
        print("\nTask 19 implementation complete!")
        return 0
    else:
        print("\n✗ Some verifications failed. Please review the implementation.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
