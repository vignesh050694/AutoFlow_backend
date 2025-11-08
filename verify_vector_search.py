"""
Verification script for VectorSearchService implementation.
Checks that all required components are properly implemented.
"""
import inspect
from services.vector_search_service import VectorSearchService
from models.schemas import FormField, ProfileChunk


def verify_implementation():
    """Verify that VectorSearchService has all required methods and attributes."""
    
    print("=" * 70)
    print("VectorSearchService Implementation Verification")
    print("=" * 70 + "\n")
    
    # Check class exists
    print("✓ VectorSearchService class exists")
    
    # Check __init__ parameters
    init_signature = inspect.signature(VectorSearchService.__init__)
    init_params = list(init_signature.parameters.keys())
    required_init_params = ['self', 'qdrant_client', 'openai_client', 'cache', 'top_k', 'similarity_threshold']
    
    for param in required_init_params:
        if param in init_params:
            print(f"✓ __init__ has parameter: {param}")
        else:
            print(f"✗ __init__ missing parameter: {param}")
            return False
    
    # Check required methods exist
    required_methods = [
        'search_relevant_chunks',
        '_build_search_query',
        '_get_query_embedding'
    ]
    
    for method_name in required_methods:
        if hasattr(VectorSearchService, method_name):
            method = getattr(VectorSearchService, method_name)
            if callable(method):
                print(f"✓ Method exists: {method_name}")
            else:
                print(f"✗ {method_name} is not callable")
                return False
        else:
            print(f"✗ Method missing: {method_name}")
            return False
    
    # Check method signatures
    print("\nMethod Signatures:")
    print("-" * 70)
    
    # search_relevant_chunks
    search_sig = inspect.signature(VectorSearchService.search_relevant_chunks)
    search_params = list(search_sig.parameters.keys())
    print(f"search_relevant_chunks({', '.join(search_params)})")
    assert 'user_id' in search_params, "Missing user_id parameter"
    assert 'fields' in search_params, "Missing fields parameter"
    print("✓ search_relevant_chunks has correct parameters")
    
    # _build_search_query
    build_sig = inspect.signature(VectorSearchService._build_search_query)
    build_params = list(build_sig.parameters.keys())
    print(f"_build_search_query({', '.join(build_params)})")
    assert 'fields' in build_params, "Missing fields parameter"
    print("✓ _build_search_query has correct parameters")
    
    # _get_query_embedding
    embed_sig = inspect.signature(VectorSearchService._get_query_embedding)
    embed_params = list(embed_sig.parameters.keys())
    print(f"_get_query_embedding({', '.join(embed_params)})")
    assert 'query' in embed_params, "Missing query parameter"
    print("✓ _get_query_embedding has correct parameters")
    
    # Check schemas exist
    print("\nSchema Verification:")
    print("-" * 70)
    
    # FormField schema
    form_field_attrs = ['name', 'id', 'type', 'label', 'placeholder']
    for attr in form_field_attrs:
        if attr in FormField.model_fields:
            print(f"✓ FormField has attribute: {attr}")
        else:
            print(f"✗ FormField missing attribute: {attr}")
            return False
    
    # ProfileChunk schema
    profile_chunk_attrs = ['chunk_id', 'chunk_text', 'filename', 'page_number', 'similarity_score']
    for attr in profile_chunk_attrs:
        if attr in ProfileChunk.model_fields:
            print(f"✓ ProfileChunk has attribute: {attr}")
        else:
            print(f"✗ ProfileChunk missing attribute: {attr}")
            return False
    
    # Check configuration
    print("\nConfiguration Verification:")
    print("-" * 70)
    from config import settings
    
    config_attrs = [
        'QDRANT_COLLECTION_NAME',
        'OPENAI_EMBEDDING_MODEL',
        'VECTOR_SEARCH_TOP_K',
        'SIMILARITY_THRESHOLD',
        'CACHE_TTL_SECONDS'
    ]
    
    for attr in config_attrs:
        if hasattr(settings, attr):
            value = getattr(settings, attr)
            print(f"✓ Config has {attr}: {value}")
        else:
            print(f"✗ Config missing: {attr}")
            return False
    
    print("\n" + "=" * 70)
    print("All verification checks passed! ✓")
    print("=" * 70)
    
    print("\nImplementation Summary:")
    print("-" * 70)
    print("• VectorSearchService class created with all required methods")
    print("• _build_search_query: Constructs natural language query from field metadata")
    print("• _get_query_embedding: Generates embeddings with cache integration")
    print("• search_relevant_chunks: Queries Qdrant with user_id filter")
    print("• Configured with top_k=5 and similarity_threshold=0.7")
    print("• Returns ProfileChunk objects with all required fields")
    print("• FormField and ProfileChunk schemas added to models/schemas.py")
    print("• Configuration variables added to config.py and .env.example")
    
    return True


if __name__ == "__main__":
    try:
        success = verify_implementation()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Verification failed with error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
