#!/usr/bin/env python3
"""
Simple Test Script for Hierarchical BM25 Integration
Tests the basic functionality of the hierarchical search integration.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_import():
    """Test that all hierarchical components can be imported successfully."""
    print("🧪 Testing imports...")
    
    try:
        from src.indexing import HierarchicalBM25Indexer
        print("✅ HierarchicalBM25Indexer imported successfully")
    except Exception as e:
        print(f"❌ Failed to import HierarchicalBM25Indexer: {e}")
        return False
    
    try:
        from src.retrieval import HierarchicalBM25Retriever
        print("✅ HierarchicalBM25Retriever imported successfully")
    except Exception as e:
        print(f"❌ Failed to import HierarchicalBM25Retriever: {e}")
        return False
    
    try:
        from src.retrieval import HierarchicalBM25Component
        print("✅ HierarchicalBM25Component imported successfully")
    except Exception as e:
        print(f"❌ Failed to import HierarchicalBM25Component: {e}")
        return False
    
    return True

def test_configuration():
    """Test that dataset configurations are properly loaded."""
    print("\n🧪 Testing configuration...")
    
    try:
        from src.indexing import HierarchicalBM25Indexer
        
        # Test MS MARCO configuration
        indexer = HierarchicalBM25Indexer(dataset_name="msmarco")
        assert indexer.num_clusters == 1000, f"Expected 1000 clusters, got {indexer.num_clusters}"
        assert indexer.commit_batch == 300000, f"Expected 300000 commit_batch, got {indexer.commit_batch}"
        print("✅ MS MARCO configuration loaded correctly")
        
        # Test NQ configuration  
        indexer_nq = HierarchicalBM25Indexer(dataset_name="nq")
        assert indexer_nq.num_clusters == 500, f"Expected 500 clusters, got {indexer_nq.num_clusters}"
        assert indexer_nq.commit_batch == 100000, f"Expected 100000 commit_batch, got {indexer_nq.commit_batch}"
        print("✅ NQ configuration loaded correctly")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def test_retriever_factory():
    """Test that hierarchical BM25 can be created via factory."""
    print("\n🧪 Testing retriever factory...")
    
    try:
        from src.retrieval import RetrieverFactory
        
        # Check that hierarchical_bm25 is in configurations
        configs = RetrieverFactory.CONFIGURATIONS
        assert "hierarchical_bm25" in configs, "hierarchical_bm25 not found in factory configurations"
        
        config = configs["hierarchical_bm25"]
        assert config["components"] == ["hierarchical_bm25"], "Wrong components in hierarchical_bm25 config"
        print("✅ Hierarchical BM25 found in factory configurations")
        
        # Test that all_lexical includes hierarchical
        all_lexical_config = configs["all_lexical"]
        assert "hierarchical_bm25" in all_lexical_config["components"], "hierarchical_bm25 missing from all_lexical"
        print("✅ Hierarchical BM25 included in all_lexical configuration")
        
        return True
        
    except Exception as e:
        print(f"❌ Factory test failed: {e}")
        return False

def test_registry_integration():
    """Test that hierarchical BM25 is properly registered."""
    print("\n🧪 Testing registry integration...")
    
    try:
        from src.retrieval import simple_registry
        
        # List all available configurations
        retrievers = simple_registry.list_retrievers()
        hierarchical_found = False
        
        for retriever in retrievers:
            if retriever["name"] == "hierarchical_bm25":
                hierarchical_found = True
                assert "hierarchical_bm25" in retriever["components"], "Wrong components in registry"
                print("✅ Hierarchical BM25 found in registry")
                break
        
        if not hierarchical_found:
            print("❌ Hierarchical BM25 not found in registry")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Registry test failed: {e}")
        return False

def test_parameter_auto_configuration():
    """Test that parameters are auto-configured correctly for different datasets."""
    print("\n🧪 Testing parameter auto-configuration...")
    
    try:
        from src.indexing import HierarchicalBM25Indexer
        from src.retrieval import HierarchicalBM25Retriever
        
        # Test different dataset configurations
        datasets_to_test = [
            ("msmarco", 1000, 40),
            ("fever", 1000, 40), 
            ("nq", 500, 20),
            ("unknown_dataset", 500, 20)  # Should use defaults
        ]
        
        for dataset_name, expected_clusters, expected_top_k in datasets_to_test:
            # Test indexer
            indexer = HierarchicalBM25Indexer(dataset_name=dataset_name)
            assert indexer.num_clusters == expected_clusters, \
                f"{dataset_name}: Expected {expected_clusters} clusters, got {indexer.num_clusters}"
            
            print(f"✅ {dataset_name}: Indexer configured correctly ({expected_clusters} clusters)")
        
        return True
        
    except Exception as e:
        print(f"❌ Parameter auto-configuration test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Running Hierarchical BM25 Integration Tests")
    print("=" * 60)
    
    tests = [
        test_import,
        test_configuration,
        test_retriever_factory,
        test_registry_integration,
        test_parameter_auto_configuration
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ Test {test_func.__name__} crashed: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print("📊 TEST RESULTS")
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    print(f"📈 Success Rate: {passed}/{passed + failed} ({100 * passed / (passed + failed):.1f}%)")
    
    if failed == 0:
        print("\n🎉 All tests passed! Hierarchical BM25 integration is ready.")
        print("\n📖 Usage Examples:")
        print("   # Build hierarchical index")
        print("   python scripts/build_indices.py --datasets msmarco --hierarchical-bm25")
        print()
        print("   # Evaluate hierarchical retrieval") 
        print("   python scripts/evaluate_retrieval.py --datasets msmarco --retrievers hierarchical_bm25")
        print()
        print("   # Hybrid with hierarchical component")
        print("   python scripts/evaluate_retrieval.py --datasets msmarco --retrievers all_lexical")
    else:
        print(f"\n⚠️ {failed} test(s) failed. Please check the errors above.")
        
    return failed == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)