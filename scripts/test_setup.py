#!/usr/bin/env python3
"""
Test Script for RUMIR Setup

Simple test to validate the setup and components.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, EMBEDDING_CONFIG, CHUNKING_CONFIG
from src.data import BEIRDataLoader, TextChunker
from src.embeddings import GraniteEmbedder
from src.utils import setup_logging


def test_configuration():
    """Test configuration loading."""
    print("Testing configuration...")
    print(f"Available datasets: {list(ALL_DATASETS.keys())}")
    print(f"Embedding model: {EMBEDDING_CONFIG['model_name']}")
    print(f"Chunking config: {CHUNKING_CONFIG}")
    print("✅ Configuration loaded successfully")


def test_data_loading():
    """Test data loading with a small dataset."""
    print("\nTesting data loading...")
    
    # Use scidocs as a small test dataset
    test_dataset = "scidocs"
    
    if test_dataset not in ALL_DATASETS:
        print(f"❌ Test dataset {test_dataset} not found")
        return False
    
    try:
        loader = BEIRDataLoader()
        corpus, queries, qrels = loader.load_dataset(test_dataset)
        
        print(f"✅ Loaded {test_dataset}:")
        print(f"   Documents: {len(corpus)}")
        print(f"   Queries: {len(queries)}")
        print(f"   Qrels: {len(qrels)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return False


def test_chunking():
    """Test text chunking."""
    print("\nTesting text chunking...")
    
    try:
        chunker = TextChunker()
        
        # Test with short text (should not be chunked)
        short_text = "This is a short document for testing."
        short_chunks = chunker.chunk_text(short_text, doc_id="test_doc_short")
        
        # Test with long text (should be chunked)
        long_text = "This is a sample document for testing chunking functionality. " * 100
        long_chunks = chunker.chunk_text(long_text, doc_id="test_doc_long")
        
        print(f"✅ Chunking test:")
        print(f"   Short text ({len(short_text.split())} words): {len(short_chunks)} chunks, chunked={short_chunks[0].get('is_chunked', False)}")
        print(f"   Long text ({len(long_text.split())} words): {len(long_chunks)} chunks, chunked={long_chunks[0].get('is_chunked', False)}")
        print(f"   Conditional chunking working: {len(short_chunks) == 1 and not short_chunks[0].get('is_chunked', False)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in chunking: {e}")
        return False


def test_embedding():
    """Test embedding generation."""
    print("\nTesting embedding generation...")
    
    try:
        # Initialize embedder
        embedder = GraniteEmbedder()
        
        # Test with small sample
        sample_texts = [
            "This is a test document.",
            "Another test document for embedding.",
        ]
        
        embeddings = embedder.embed_texts(sample_texts, show_progress=False)
        
        print(f"✅ Embedding test:")
        print(f"   Model: {embedder.model_name}")
        print(f"   Input texts: {len(sample_texts)}")
        print(f"   Embedding shape: {embeddings.shape}")
        print(f"   Embedding dimension: {embedder.get_embedding_dim()}")
        
        # Validate embedding shape
        if embeddings.shape[0] == len(sample_texts) and embeddings.shape[1] > 0:
            return True
        else:
            print(f"❌ Unexpected embedding shape: {embeddings.shape}")
            return False
        
    except Exception as e:
        print(f"❌ Error in embedding: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    setup_logging("INFO")
    
    print("RUMIR Setup Test")
    print("=" * 40)
    
    tests = [
        test_configuration,
        test_data_loading,
        test_chunking,
        test_embedding,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
    
    print("\n" + "=" * 40)
    print(f"Test Results: {passed}/{total} passed")
    
    if passed == total:
        print("🎉 All tests passed! Setup is working correctly.")
    else:
        print("⚠️ Some tests failed. Check the output above for details.")


if __name__ == "__main__":
    main() 