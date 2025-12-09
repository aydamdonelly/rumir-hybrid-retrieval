#!/usr/bin/env python3
"""
Latency Comparison: RRF vs Semantic Enhanced Score Fusion

This script measures per-query latency in milliseconds for:
1. Plain RRF (no cross-encoder scoring)
2. Semantic Enhanced Score Fusion (cross-encoder based)

The hypothesis is that Semantic Enhanced should have similar latency to CE Score Fusion
due to cross-encoder calls, while RRF should be much faster.
"""

import os
import sys
import time
import json
import logging
import argparse
import statistics
from typing import List, Dict, Any, Tuple
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.retrieval.ce_score_fusion_retriever import CEScoreFusionRetriever
from src.retrieval.enriched_retrievers import SemanticEnrichedQueryScoreFusionRetriever
from src.data import BEIRDataLoader

logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_test_queries(dataset_name: str, num_queries: int = 10) -> List[str]:
    """Generate test queries from dataset or use predefined ones."""
    try:
        # Try to load from dataset
        data_loader = BEIRDataLoader()
        corpus, queries, qrels = data_loader.load_dataset(dataset_name)
        if queries and len(queries) >= num_queries:
            query_list = list(queries.values())[:num_queries]
            return [q if isinstance(q, str) else str(q) for q in query_list]
    except Exception as e:
        logger.warning(f"Could not load dataset queries: {e}")
    
    # Fallback to predefined queries
    fallback_queries = [
        "machine learning algorithms for classification",
        "climate change impact on biodiversity",
        "quantum computing applications in cryptography",
        "neural network architectures for computer vision",
        "renewable energy storage solutions",
        "gene therapy treatments for cancer",
        "blockchain technology in supply chain management",
        "artificial intelligence in medical diagnosis",
        "sustainable urban planning strategies",
        "protein folding prediction methods"
    ]
    
    return fallback_queries[:num_queries]

def measure_query_latency(retriever, query: str, top_k: int = 10, warmup: bool = False) -> Tuple[float, List[Dict[str, Any]]]:
    """Measure latency for a single query in milliseconds."""
    start_time = time.perf_counter()
    try:
        results = retriever.search(query, top_k=top_k)
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000  # Convert to milliseconds
        return latency_ms, results
    except Exception as e:
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000
        logger.error(f"Query failed: {e}")
        return latency_ms, []

def run_latency_comparison(dataset_name: str, num_queries: int = 10, top_k: int = 10, 
                          warmup_runs: int = 2) -> Dict[str, Any]:
    """Run comprehensive latency comparison between RRF and Semantic Enhanced Score Fusion."""
    
    print(f"\\n{'='*60}")
    print("FUSION LATENCY COMPARISON")
    print(f"{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"Queries: {num_queries}")
    print(f"Top-K: {top_k}")
    print(f"Warmup runs: {warmup_runs}")
    
    # Generate test queries
    test_queries = generate_test_queries(dataset_name, num_queries)
    print(f"\\nGenerated {len(test_queries)} test queries")
    
    # Initialize retrievers
    print("\\nInitializing retrievers...")
    try:
        rrf_retriever = CEScoreFusionRetriever(dataset_name=dataset_name)
        print("✓ RRF Retriever initialized")
    except Exception as e:
        print(f"✗ RRF Retriever failed: {e}")
        return {"error": f"RRF initialization failed: {e}"}
    
    try:
        semantic_enhanced_retriever = SemanticEnrichedQueryScoreFusionRetriever(
            dataset_name=dataset_name,
            tokens_to_add=5,
            token_extraction_docs=3,
            use_minilm=True,
            use_bge=False
        )
        print("✓ Semantic Enhanced Score Fusion Retriever initialized")
    except Exception as e:
        print(f"✗ Semantic Enhanced Retriever failed: {e}")
        return {"error": f"Semantic Enhanced initialization failed: {e}"}
    
    results = {
        "dataset": dataset_name,
        "num_queries": len(test_queries),
        "top_k": top_k,
        "warmup_runs": warmup_runs,
        "test_queries": test_queries,
        "rrf_latencies": [],
        "semantic_enhanced_latencies": [],
        "query_results": {}
    }
    
    # Warmup runs
    if warmup_runs > 0:
        print(f"\\nPerforming {warmup_runs} warmup runs...")
        warmup_query = test_queries[0]
        for i in range(warmup_runs):
            print(f"  Warmup {i+1}/{warmup_runs}")
            measure_query_latency(rrf_retriever, warmup_query, top_k, warmup=True)
            measure_query_latency(semantic_enhanced_retriever, warmup_query, top_k, warmup=True)
    
    # Main latency testing
    print(f"\\nStarting latency measurements...")
    print(f"{'Query':<5} {'RRF (ms)':<12} {'Semantic (ms)':<15} {'Ratio':<8} {'Query Text':<40}")
    print("-" * 85)
    
    for i, query in enumerate(test_queries, 1):
        # Test RRF
        rrf_latency, rrf_results = measure_query_latency(rrf_retriever, query, top_k)
        results["rrf_latencies"].append(rrf_latency)
        
        # Test Semantic Enhanced
        semantic_latency, semantic_results = measure_query_latency(semantic_enhanced_retriever, query, top_k)
        results["semantic_enhanced_latencies"].append(semantic_latency)
        
        # Calculate ratio
        ratio = semantic_latency / rrf_latency if rrf_latency > 0 else float('inf')
        
        # Store detailed results
        results["query_results"][f"query_{i}"] = {
            "query": query,
            "rrf_latency_ms": rrf_latency,
            "semantic_enhanced_latency_ms": semantic_latency,
            "latency_ratio": ratio,
            "rrf_result_count": len(rrf_results),
            "semantic_enhanced_result_count": len(semantic_results)
        }
        
        # Print progress
        query_short = (query[:35] + "...") if len(query) > 35 else query
        print(f"{i:<5} {rrf_latency:<12.1f} {semantic_latency:<15.1f} {ratio:<8.1f}x {query_short}")
    
    # Calculate statistics
    rrf_stats = {
        "mean": statistics.mean(results["rrf_latencies"]),
        "median": statistics.median(results["rrf_latencies"]),
        "min": min(results["rrf_latencies"]),
        "max": max(results["rrf_latencies"]),
        "stdev": statistics.stdev(results["rrf_latencies"]) if len(results["rrf_latencies"]) > 1 else 0
    }
    
    semantic_stats = {
        "mean": statistics.mean(results["semantic_enhanced_latencies"]),
        "median": statistics.median(results["semantic_enhanced_latencies"]),
        "min": min(results["semantic_enhanced_latencies"]),
        "max": max(results["semantic_enhanced_latencies"]),
        "stdev": statistics.stdev(results["semantic_enhanced_latencies"]) if len(results["semantic_enhanced_latencies"]) > 1 else 0
    }
    
    overall_ratio = semantic_stats["mean"] / rrf_stats["mean"] if rrf_stats["mean"] > 0 else float('inf')
    
    results["statistics"] = {
        "rrf": rrf_stats,
        "semantic_enhanced": semantic_stats,
        "overall_latency_ratio": overall_ratio
    }
    
    # Print summary
    print(f"\\n{'='*60}")
    print("LATENCY ANALYSIS SUMMARY")
    print(f"{'='*60}")
    print(f"RRF (Plain):")
    print(f"  Mean: {rrf_stats['mean']:.1f}ms")
    print(f"  Median: {rrf_stats['median']:.1f}ms")
    print(f"  Range: {rrf_stats['min']:.1f}ms - {rrf_stats['max']:.1f}ms")
    print(f"  StdDev: {rrf_stats['stdev']:.1f}ms")
    
    print(f"\\nSemantic Enhanced Score Fusion:")
    print(f"  Mean: {semantic_stats['mean']:.1f}ms")
    print(f"  Median: {semantic_stats['median']:.1f}ms")
    print(f"  Range: {semantic_stats['min']:.1f}ms - {semantic_stats['max']:.1f}ms")
    print(f"  StdDev: {semantic_stats['stdev']:.1f}ms")
    
    print(f"\\nLatency Comparison:")
    print(f"  Semantic Enhanced is {overall_ratio:.1f}x slower than RRF")
    print(f"  Difference: {semantic_stats['mean'] - rrf_stats['mean']:.1f}ms per query")
    
    # Analysis
    print(f"\\n{'='*60}")
    print("ANALYSIS")
    print(f"{'='*60}")
    
    if overall_ratio < 2:
        print("⚠️  Unexpectedly close latencies! Semantic Enhanced should be much slower due to cross-encoder calls.")
    elif 2 <= overall_ratio <= 5:
        print("✅ Expected moderate difference - cross-encoder overhead is visible but reasonable.")
    elif 5 < overall_ratio <= 15:
        print("✅ Expected significant difference - cross-encoder calls dominate latency as predicted.")
    else:
        print("⚠️  Very high latency ratio - may indicate performance issues or bottlenecks.")
    
    print(f"\\nExpected behavior:")
    print(f"• RRF: Fast (~50-200ms) - only retrieval + mathematical fusion")
    print(f"• Semantic Enhanced: Slower (~500-2000ms) - includes cross-encoder scoring")
    print(f"• Semantic Enhanced retrieves ~200 total passages vs RRF's ~200 passages")
    print(f"• Key difference: Cross-encoder calls in Semantic Enhanced vs none in RRF")
    
    return results

def save_results(results: Dict[str, Any], output_file: str):
    """Save results to JSON file."""
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\\nDetailed results saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Compare latency between RRF and Semantic Enhanced Score Fusion")
    parser.add_argument("--dataset", type=str, default="scifact",
                       help="Dataset name to test with")
    parser.add_argument("--num-queries", type=int, default=10,
                       help="Number of test queries")
    parser.add_argument("--top-k", type=int, default=10,
                       help="Number of results to retrieve per query")
    parser.add_argument("--warmup", type=int, default=2,
                       help="Number of warmup runs")
    parser.add_argument("--output", type=str, default="fusion_latency_comparison.json",
                       help="Output file for detailed results")
    
    args = parser.parse_args()
    
    try:
        results = run_latency_comparison(
            dataset_name=args.dataset,
            num_queries=args.num_queries,
            top_k=args.top_k,
            warmup_runs=args.warmup
        )
        
        if "error" not in results:
            save_results(results, args.output)
        
    except Exception as e:
        logger.error(f"Latency comparison failed: {e}")
        print(f"\\n❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()