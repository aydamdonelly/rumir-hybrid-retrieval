#!/usr/bin/env python3
"""
Retrieval Test Script for RUMIR Project

Tests and demonstrates all 4 retrieval methods:
1. Basic BM25 (no enhancements)
2. Enhanced BM25 (stemming + stopwords)  
3. Semantic (IBM Granite + FlatL2)
4. RRF (Reciprocal Rank Fusion)

Usage:
    python scripts/test_retrieval.py --dataset trec-covid --query "covid vaccine effectiveness"
    python scripts/test_retrieval.py --dataset trec-covid --all-methods
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RETRIEVAL_CONFIG
from src.retrieval import (
    BasicBM25Retriever, 
    EnhancedBM25Retriever, 
    SemanticRetriever, 
    RRFRetriever
)
from src.utils import setup_logging


def test_retriever(retriever, retriever_name: str, query: str, top_k: int = 5):
    """Test a single retriever and display results."""
    print(f"\n{'='*60}")
    print(f"🔍 {retriever_name.upper()} RETRIEVAL")
    print(f"{'='*60}")
    print(f"Query: '{query}'")
    
    try:
        start_time = time.time()
        results = retriever.search(query, top_k=top_k)
        elapsed = time.time() - start_time
        
        print(f"Results: {len(results)} chunks ({elapsed:.3f}s)")
        
        if results:
            print(f"\nTop {min(3, len(results))} results:")
            for i, result in enumerate(results[:3], 1):
                score = result.get("normalized_score", result.get("score", 0))
                text_preview = result["text"][:150] + "..." if len(result["text"]) > 150 else result["text"]
                
                print(f"\n{i}. Score: {score:.4f}")
                print(f"   Chunk ID: {result['chunk_id']}")
                print(f"   Text: {text_preview}")
                
                # Show retriever-specific info
                if "fusion_sources" in result:
                    print(f"   Sources: {', '.join(result['fusion_sources'])}")
                if "retriever_type" in result:
                    print(f"   Type: {result['retriever_type']}")
        else:
            print("No results found!")
            
    except Exception as e:
        print(f"❌ Error: {e}")


def compare_methods(dataset_name: str, query: str, top_k: int = 10):
    """Compare all 4 retrieval methods side by side."""
    print(f"\n{'='*80}")
    print(f"🏆 RETRIEVAL METHOD COMPARISON")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"Query: '{query}'")
    print(f"Top-k: {top_k}")
    
    # Initialize all retrievers
    retrievers = {
        "Basic BM25": BasicBM25Retriever(dataset_name),
        "Enhanced BM25": EnhancedBM25Retriever(dataset_name),
        "Semantic": SemanticRetriever(dataset_name),
        "RRF Fusion": RRFRetriever(dataset_name)
    }
    
    # Get results from all methods
    all_results = {}
    timing_results = {}
    
    for name, retriever in retrievers.items():
        try:
            start_time = time.time()
            results = retriever.search(query, top_k=top_k)
            elapsed = time.time() - start_time
            
            all_results[name] = results
            timing_results[name] = elapsed
            
        except Exception as e:
            print(f"❌ {name} failed: {e}")
            all_results[name] = []
            timing_results[name] = 0
    
    # Display comparison summary
    print(f"\n📊 Summary:")
    print(f"{'Method':<15} {'Results':<8} {'Time (s)':<10} {'Top Score':<12}")
    print("-" * 50)
    
    for name in retrievers.keys():
        results = all_results.get(name, [])
        timing = timing_results.get(name, 0)
        top_score = results[0].get("normalized_score", results[0].get("score", 0)) if results else 0
        
        print(f"{name:<15} {len(results):<8} {timing:<10.3f} {top_score:<12.4f}")
    
    # Analyze overlap
    print(f"\n🔄 Result Overlap Analysis:")
    if all_results["Basic BM25"] and all_results["Enhanced BM25"]:
        basic_chunks = set(r["chunk_id"] for r in all_results["Basic BM25"])
        enhanced_chunks = set(r["chunk_id"] for r in all_results["Enhanced BM25"])
        overlap = basic_chunks & enhanced_chunks
        print(f"BM25 Basic ∩ Enhanced: {len(overlap)}/{len(basic_chunks | enhanced_chunks)} chunks")
    
    if all_results["Enhanced BM25"] and all_results["Semantic"]:
        bm25_chunks = set(r["chunk_id"] for r in all_results["Enhanced BM25"])
        semantic_chunks = set(r["chunk_id"] for r in all_results["Semantic"])
        overlap = bm25_chunks & semantic_chunks
        print(f"BM25 Enhanced ∩ Semantic: {len(overlap)}/{len(bm25_chunks | semantic_chunks)} chunks")
    
    # Show top result from each method
    print(f"\n🥇 Top Result from Each Method:")
    for name, results in all_results.items():
        if results:
            top_result = results[0]
            score = top_result.get("normalized_score", top_result.get("score", 0))
            text_preview = top_result["text"][:100] + "..." if len(top_result["text"]) > 100 else top_result["text"]
            print(f"\n{name}: (Score: {score:.4f})")
            print(f"  {text_preview}")


def analyze_rrf(dataset_name: str, query: str):
    """Detailed analysis of RRF fusion behavior."""
    print(f"\n{'='*60}")
    print(f"🔬 RRF FUSION ANALYSIS")
    print(f"{'='*60}")
    
    try:
        rrf_retriever = RRFRetriever(dataset_name)
        analysis = rrf_retriever.analyze_fusion(query, top_k=10)
        
        print(f"Query: '{query}'")
        print(f"\n📈 Component Statistics:")
        stats = analysis["component_stats"]
        print(f"  BM25 results: {stats['bm25_results']}")
        print(f"  Semantic results: {stats['semantic_results']}")
        print(f"  Total unique chunks: {stats['total_unique']}")
        
        print(f"\n🔗 Overlap Analysis:")
        overlap = analysis["overlap_analysis"]
        print(f"  Overlapping chunks: {overlap['overlapping_chunks']}")
        print(f"  BM25-only chunks: {overlap['bm25_only_chunks']}")
        print(f"  Semantic-only chunks: {overlap['semantic_only_chunks']}")
        print(f"  Overlap percentage: {overlap['overlap_percentage']:.1f}%")
        
        print(f"\n🏆 RRF Final Results:")
        rrf_stats = analysis["rrf_stats"]
        print(f"  Final results: {rrf_stats['final_results']}")
        
        dist = rrf_stats["sources_distribution"]
        print(f"  From both sources: {dist['both_sources']}")
        print(f"  From BM25 only: {dist['bm25_only']}")
        print(f"  From semantic only: {dist['semantic_only']}")
        
        print(f"\n⚙️  RRF Configuration:")
        config = analysis["rrf_config"]
        print(f"  Alpha parameter: {config['alpha']}")
        print(f"  Enhanced BM25: {config['enhanced_bm25']}")
        
    except Exception as e:
        print(f"❌ RRF analysis failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Test RUMIR retrieval methods")
    parser.add_argument("--dataset", required=True,
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset to test retrieval on")
    parser.add_argument("--query", default="covid vaccine effectiveness",
                       help="Search query to test")
    parser.add_argument("--top-k", type=int, default=5,
                       help="Number of results to return")
    parser.add_argument("--all-methods", action="store_true",
                       help="Test all retrieval methods")
    parser.add_argument("--compare", action="store_true",
                       help="Compare all methods side by side")
    parser.add_argument("--analyze-rrf", action="store_true",
                       help="Analyze RRF fusion behavior")
    parser.add_argument("--method", choices=["basic-bm25", "enhanced-bm25", "semantic", "rrf"],
                       help="Test specific retrieval method")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    dataset_name = args.dataset
    query = args.query
    top_k = args.top_k
    
    print(f"🔍 RUMIR RETRIEVAL TESTING")
    print(f"Dataset: {dataset_name}")
    print(f"Configuration: {RETRIEVAL_CONFIG}")
    
    try:
        if args.all_methods or args.compare:
            compare_methods(dataset_name, query, top_k)
            
        elif args.analyze_rrf:
            analyze_rrf(dataset_name, query)
            
        elif args.method:
            # Test specific method
            if args.method == "basic-bm25":
                retriever = BasicBM25Retriever(dataset_name)
                test_retriever(retriever, "Basic BM25", query, top_k)
            elif args.method == "enhanced-bm25":
                retriever = EnhancedBM25Retriever(dataset_name)
                test_retriever(retriever, "Enhanced BM25", query, top_k)
            elif args.method == "semantic":
                retriever = SemanticRetriever(dataset_name)
                test_retriever(retriever, "Semantic", query, top_k)
            elif args.method == "rrf":
                retriever = RRFRetriever(dataset_name)
                test_retriever(retriever, "RRF Fusion", query, top_k)
                
        else:
            # Default: test all methods individually
            retrievers = [
                (BasicBM25Retriever(dataset_name), "Basic BM25"),
                (EnhancedBM25Retriever(dataset_name), "Enhanced BM25"),
                (SemanticRetriever(dataset_name), "Semantic"),
                (RRFRetriever(dataset_name), "RRF Fusion")
            ]
            
            for retriever, name in retrievers:
                test_retriever(retriever, name, query, top_k)
    
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure you have built the indices first:")
        print(f"python scripts/build_indices.py --dataset {dataset_name} --all-types")


if __name__ == "__main__":
    main() 