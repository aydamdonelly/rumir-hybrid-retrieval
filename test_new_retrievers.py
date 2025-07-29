#!/usr/bin/env python3
"""
Simple test script for the new semantic_enriched retrievers
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.retrieval.dual_retrievers import (
    SemanticEnrichedRRFRetriever,
    SemanticEnrichedScoreFusionRetriever
)

def test_retriever_initialization():
    """Test that the new retrievers can be initialized with the correct parameters"""
    print("Testing retriever initialization...")
    
    try:
        # Test SemanticEnrichedRRFRetriever
        rrf_retriever = SemanticEnrichedRRFRetriever(
            dataset_name="test_dataset",
            tokens_to_add=3,
            token_extraction_docs=5,
            use_minilm=False,
            use_bge=True,
            more_overlap=True
        )
        
        assert rrf_retriever.max_tokens == 3
        assert rrf_retriever.max_docs == 5
        assert rrf_retriever.use_minilm == False
        assert rrf_retriever.use_bge == True
        assert rrf_retriever.more_overlap == True
        print("✅ SemanticEnrichedRRFRetriever initialization: PASSED")
        
        # Test SemanticEnrichedScoreFusionRetriever
        score_fusion_retriever = SemanticEnrichedScoreFusionRetriever(
            dataset_name="test_dataset", 
            tokens_to_add=7,
            token_extraction_docs=10,
            use_minilm=True,
            use_bge=False,
            more_overlap=False
        )
        
        assert score_fusion_retriever.max_tokens == 7
        assert score_fusion_retriever.max_docs == 10
        assert score_fusion_retriever.use_minilm == True
        assert score_fusion_retriever.use_bge == False
        assert score_fusion_retriever.more_overlap == False
        print("✅ SemanticEnrichedScoreFusionRetriever initialization: PASSED")
        
        print("🎉 All initialization tests passed!")
        
    except Exception as e:
        print(f"❌ Initialization test failed: {e}")
        return False
    
    return True

def test_retriever_info():
    """Test that retriever info is correctly returned"""
    print("\nTesting retriever info...")
    
    try:
        rrf_retriever = SemanticEnrichedRRFRetriever(
            dataset_name="test_dataset",
            tokens_to_add=3,
            token_extraction_docs=5
        )
        
        info = rrf_retriever.get_retriever_info()
        assert "name" in info
        assert "dataset" in info
        assert "max_tokens" in info
        assert "max_docs" in info
        assert info["max_tokens"] == 3
        assert info["max_docs"] == 5
        print("✅ Retriever info test: PASSED")
        
    except Exception as e:
        print(f"❌ Retriever info test failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    print("🧪 Testing new semantic_enriched retrievers...")
    print("=" * 50)
    
    success = True
    success &= test_retriever_initialization()
    success &= test_retriever_info()
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 All tests passed! The new retrievers are ready to use.")
        print("\nUsage examples:")
        print("python scripts/evaluate_retrieval.py --datasets trec-covid --retrievers semantic_enriched_rrf --tokens-to-add 3 --token-extraction-docs 5 --bge")
        print("python scripts/evaluate_retrieval.py --datasets trec-covid --retrievers semantic_enriched_score_fusion --tokens-to-add 7 --token-extraction-docs 10 --more-overlap")
    else:
        print("❌ Some tests failed. Please check the implementation.")
        sys.exit(1)