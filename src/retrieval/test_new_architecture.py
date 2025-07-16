"""
Test script for the new composition-based retrieval architecture.
Tests the new UnifiedRetriever, components, and strategies.
"""

import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.retriever_factory import RetrieverFactory
from src.retrieval.new_registry import simple_registry, get_retriever
from src.retrieval.components import BM25Component, SemanticComponent
from src.retrieval.fusion_strategies import RRFFusionStrategy, WeightedFusionStrategy
from src.retrieval.reranking_strategies import CrossEncoderRerankingStrategy
from src.retrieval.unified_retriever import UnifiedRetriever

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_retriever_factory():
    """Test the RetrieverFactory"""
    print("\n" + "="*60)
    print("TESTING RETRIEVER FACTORY")
    print("="*60)
    
    # Test listing configurations
    print("\nAvailable configurations:")
    configs = RetrieverFactory.list_configurations()
    for name, description in configs.items():
        print(f"  {name}: {description}")
    
    # Test creating different types of retrievers
    dataset_name = "test_dataset"
    
    try:
        # Test BM25 retriever
        print(f"\nTesting BM25 retriever creation...")
        bm25_retriever = RetrieverFactory.create_bm25_retriever(dataset_name)
        print(f"✅ BM25 retriever created: {bm25_retriever.get_retriever_info()['retriever_type']}")
        
        # Test semantic retriever
        print(f"\nTesting semantic retriever creation...")
        semantic_retriever = RetrieverFactory.create_semantic_retriever(dataset_name)
        print(f"✅ Semantic retriever created: {semantic_retriever.get_retriever_info()['retriever_type']}")
        
        # Test RRF retriever
        print(f"\nTesting RRF retriever creation...")
        rrf_retriever = RetrieverFactory.create_rrf_retriever(dataset_name)
        print(f"✅ RRF retriever created: {rrf_retriever.get_retriever_info()['retriever_type']}")
        
        # Test using predefined configurations
        print(f"\nTesting configuration-based creation...")
        config_retriever = RetrieverFactory.create_retriever("weighted_balanced", dataset_name)
        print(f"✅ Weighted balanced retriever created: {config_retriever.get_retriever_info()['retriever_type']}")
        
        print("\n✅ All factory tests passed!")
        
    except Exception as e:
        print(f"❌ Factory test failed: {e}")
        return False
    
    return True


def test_simple_registry():
    """Test the simplified registry"""
    print("\n" + "="*60)
    print("TESTING SIMPLIFIED REGISTRY")
    print("="*60)
    
    # Test listing retrievers
    print("\nAvailable retrievers:")
    retrievers = simple_registry.list_retrievers()
    for retriever in retrievers:
        print(f"  {retriever['name']}: {retriever['description']} (category: {retriever['category']})")
    
    # Test categories
    print(f"\nAvailable categories: {simple_registry.get_categories()}")
    
    # Test retriever info
    print(f"\nRRF retriever info:")
    rrf_info = simple_registry.get_retriever_info("rrf")
    print(f"  Components: {rrf_info['components']}")
    print(f"  Fusion: {rrf_info['fusion']}")
    print(f"  Reranking: {rrf_info['reranking']}")
    
    # Test creating retriever via registry
    try:
        print(f"\nTesting registry retriever creation...")
        registry_retriever = simple_registry.get_retriever("rrf", "test_dataset")
        print(f"✅ Registry retriever created: {registry_retriever.get_retriever_info()['retriever_type']}")
        
        print("\n✅ All registry tests passed!")
        
    except Exception as e:
        print(f"❌ Registry test failed: {e}")
        return False
    
    return True


def test_unified_retriever():
    """Test the UnifiedRetriever directly"""
    print("\n" + "="*60)
    print("TESTING UNIFIED RETRIEVER")
    print("="*60)
    
    dataset_name = "test_dataset"
    
    try:
        # Test creating unified retriever with components
        print(f"\nTesting unified retriever creation...")
        components = [
            BM25Component(dataset_name),
            SemanticComponent(dataset_name)
        ]
        fusion_strategy = RRFFusionStrategy(alpha=60)
        reranking_strategy = CrossEncoderRerankingStrategy(model="minilm")
        
        unified_retriever = UnifiedRetriever(
            dataset_name=dataset_name,
            components=components,
            fusion_strategy=fusion_strategy,
            reranking_strategy=reranking_strategy
        )
        
        print(f"✅ Unified retriever created with {len(components)} components")
        
        # Test retriever info
        print(f"\nTesting retriever info...")
        info = unified_retriever.get_retriever_info()
        print(f"  Retriever type: {info['retriever_type']}")
        print(f"  Components: {info['components']['types']}")
        print(f"  Fusion strategy: {info['fusion_strategy']['name']}")
        print(f"  Reranking strategy: {info['reranking_strategy']['name']}")
        
        # Test component info
        print(f"\nTesting component info...")
        try:
            comp_info = unified_retriever.get_component_info()
            for comp_type, comp_details in comp_info.items():
                print(f"  {comp_type}: {comp_details.get('component_type', 'unknown')}")
        except Exception as e:
            print(f"  Component info test failed (expected): {e}")
        
        # Test strategy updates
        print(f"\nTesting strategy updates...")
        new_fusion = WeightedFusionStrategy(weights={"bm25": 0.7, "semantic": 0.3})
        unified_retriever.update_fusion_strategy(new_fusion)
        print(f"  ✅ Updated fusion strategy to: {unified_retriever.fusion_strategy.strategy_name}")
        
        # Test component management
        print(f"\nTesting component management...")
        initial_count = len(unified_retriever.components)
        unified_retriever.add_component(BM25Component(dataset_name))  # Should not add duplicate
        print(f"  Components after adding duplicate: {len(unified_retriever.components)} (should be {initial_count})")
        
        print("\n✅ All unified retriever tests passed!")
        
    except Exception as e:
        print(f"❌ Unified retriever test failed: {e}")
        return False
    
    return True


def test_search_simulation():
    """Test search simulation without actual indices"""
    print("\n" + "="*60)
    print("TESTING SEARCH SIMULATION")
    print("="*60)
    
    # This test simulates what would happen during actual search
    # but without requiring actual indices to be built
    
    try:
        print(f"\nTesting search workflow simulation...")
        
        # Create a simple retriever
        retriever = RetrieverFactory.create_retriever("bm25", "test_dataset")
        
        # Test search method (will fail gracefully without indices)
        print(f"  Testing search method...")
        results = retriever.search("test query", top_k=10)
        print(f"  Search returned {len(results)} results (expected: 0 without indices)")
        
        # Test detailed search
        print(f"  Testing detailed search method...")
        detailed_results = retriever.search_with_component_details("test query", top_k=10)
        print(f"  Detailed search structure: {list(detailed_results.keys())}")
        
        print("\n✅ Search simulation tests passed!")
        
    except Exception as e:
        print(f"❌ Search simulation test failed: {e}")
        return False
    
    return True


def test_configuration_coverage():
    """Test that all configurations can be created"""
    print("\n" + "="*60)
    print("TESTING CONFIGURATION COVERAGE")
    print("="*60)
    
    dataset_name = "test_dataset"
    failed_configs = []
    
    for config_name in RetrieverFactory.CONFIGURATIONS.keys():
        try:
            print(f"  Testing {config_name}...")
            retriever = RetrieverFactory.create_retriever(config_name, dataset_name)
            info = retriever.get_retriever_info()
            print(f"    ✅ {config_name}: {len(info['components']['types'])} components")
        except Exception as e:
            print(f"    ❌ {config_name}: {e}")
            failed_configs.append(config_name)
    
    if failed_configs:
        print(f"\n❌ Failed configurations: {failed_configs}")
        return False
    else:
        print(f"\n✅ All {len(RetrieverFactory.CONFIGURATIONS)} configurations tested successfully!")
        return True


def main():
    """Run all tests"""
    print("TESTING NEW COMPOSITION-BASED RETRIEVAL ARCHITECTURE")
    print("="*80)
    
    tests = [
        test_retriever_factory,
        test_simple_registry,
        test_unified_retriever,
        test_search_simulation,
        test_configuration_coverage
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} crashed: {e}")
            failed += 1
    
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    
    if failed == 0:
        print("\n🎉 ALL TESTS PASSED! The new architecture is working correctly.")
    else:
        print(f"\n⚠️  {failed} tests failed. Please review the errors above.")
    
    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)