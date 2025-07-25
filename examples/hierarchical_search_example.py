#!/usr/bin/env python3
"""
Example usage of the hierarchical lexical search component
Demonstrates how to build indexes and perform searches.
"""

import sys
import os
import logging

# Add the src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from retrieval.retriever_factory import RetrieverFactory
from retrieval.hierarchical_lexical_component import HierarchicalLexicalComponent

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_hierarchical_component_usage():
    """Example of using the hierarchical component directly"""
    
    print("=== Hierarchical Lexical Component Example ===")
    
    # Create the component
    component = HierarchicalLexicalComponent(
        dataset_name="msmarco",
        num_clusters=1000,      # As per supervisor recommendation
        top_k_clusters=40,      # Search top 40 clusters
        per_cluster_results=10  # Get 10 results per cluster
    )
    
    # Get component info
    info = component.get_component_info()
    print(f"Component info: {info}")
    
    # Example: Build index (uncomment when you have data ready)
    # data_path = "/path/to/your/msmarco/parquet/files"
    # print(f"Building index from {data_path}...")
    # success = component.build_index(data_path)
    # if success:
    #     print("Index built successfully!")
    # else:
    #     print("Index building failed")
    
    # Example: Search (uncomment when index is built)
    # print("Performing search...")
    # results = component.search("What is machine learning?", top_k=50)
    # print(f"Found {len(results)} results")
    # for i, result in enumerate(results[:5]):
    #     print(f"{i+1}. Score: {result['score']:.3f}, Cluster: {result['cluster_id']}")
    #     print(f"   Text: {result['text'][:100]}...")


def example_factory_usage():
    """Example of using the retriever factory"""
    
    print("\n=== Retriever Factory Example ===")
    
    # 1. Create a hierarchical-only retriever
    print("Creating hierarchical lexical retriever...")
    retriever = RetrieverFactory.create_retriever(
        config_name="hierarchical_lexical",
        dataset_name="fever"
    )
    
    # 2. Create a hybrid retriever (hierarchical + BM25 + semantic)
    print("Creating hybrid hierarchical retriever...")
    hybrid_retriever = RetrieverFactory.create_retriever(
        config_name="hybrid_hierarchical",
        dataset_name="climate_fever"
    )
    
    # 3. Create hierarchical + semantic with cross-encoder
    print("Creating hierarchical RRF + cross-encoder retriever...")
    advanced_retriever = RetrieverFactory.create_retriever(
        config_name="hierarchical_rrf_ce",
        dataset_name="hotpotqa"
    )
    
    # Get retriever info
    info = retriever.get_retriever_info()
    print(f"Retriever info: {info}")
    
    # Example search (uncomment when indexes are built)
    # results = retriever.search("COVID-19 vaccines", top_k=100)
    # print(f"Found {len(results)} results")


def example_custom_configuration():
    """Example of custom configuration"""
    
    print("\n=== Custom Configuration Example ===")
    
    # Create a custom hybrid retriever with specific parameters
    retriever = RetrieverFactory.create_hybrid_hierarchical_retriever(
        dataset_name="nq",
        rrf_alpha=60,           # RRF parameter
        num_clusters=1000,      # Keep at 1000 as recommended
        top_k_clusters=50,      # Search more clusters for better recall
        index_type="LanceDB"    # Semantic index type
    )
    
    print("Custom hybrid retriever created")
    
    # Or create completely custom configuration
    custom_retriever = RetrieverFactory.create_custom_retriever(
        dataset_name="msmarco",
        component_types=["bm25", "hierarchical_lexical"],
        fusion_config={"type": "weighted", "weights": {"bm25": 0.3, "hierarchical_lexical": 0.7}},
        reranking_config={"type": "cross_encoder", "model": "minilm"},
        num_clusters=1000,
        top_k_clusters=40
    )
    
    print("Custom weighted retriever created")


def list_available_configurations():
    """List all available retriever configurations"""
    
    print("\n=== Available Configurations ===")
    
    configs = RetrieverFactory.list_configurations()
    for name, description in configs.items():
        if "hierarchical" in name.lower():
            print(f"✓ {name}: {description}")
        else:
            print(f"  {name}: {description}")
    
    print("\n✓ = Hierarchical configurations")


def main():
    """Run all examples"""
    
    print("Hierarchical Lexical Search Integration Example")
    print("=" * 50)
    
    # List available configurations
    list_available_configurations()
    
    # Component usage example
    example_hierarchical_component_usage()
    
    # Factory usage examples
    example_factory_usage()
    
    # Custom configuration example
    example_custom_configuration()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("\nNext steps:")
    print("1. Prepare your BEIR dataset in parquet format")
    print("2. Build the hierarchical indexes using component.build_index()")
    print("3. Run evaluations to compare with other methods")
    print("4. Experiment with different fusion strategies")


if __name__ == "__main__":
    main()