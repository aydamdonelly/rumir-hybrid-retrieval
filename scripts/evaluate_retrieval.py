#!/usr/bin/env python3
"""
Comprehensive Retrieval Evaluation Script for RUMIR Project

Evaluates retrieval methods with standard IR metrics and cross-encoder scoring.
Supports multi-dataset evaluation and modular retriever system.
Generates research-quality evaluation reports with detailed analysis.

Usage:
    # Single dataset evaluation
    python scripts/evaluate_retrieval.py --datasets trec-covid --max-queries 100

    # Multi-dataset evaluation
    python scripts/evaluate_retrieval.py --datasets trec-covid scidocs fiqa --max-queries 50

    # Specific retrievers only
    python scripts/evaluate_retrieval.py --datasets trec-covid --retrievers basic_bm25 semantic

    # Single query comparison
    python scripts/evaluate_retrieval.py --datasets trec-covid --query "covid vaccine effectiveness" --compare-only
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS
from src.evaluation import RUMIREvaluator
from src.retrieval import retriever_registry
from src.utils import setup_logging

# NVIDIA API key - you can also set this as environment variable
NVIDIA_API_KEY = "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"


def main():
    parser = argparse.ArgumentParser(description="Comprehensive RUMIR retrieval evaluation")
    parser.add_argument("--datasets", nargs="+", required=True,
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset(s) to evaluate on")
    parser.add_argument("--retrievers", nargs="+", default=None,
                       help="Specific retrievers to evaluate (default: all available)")
    parser.add_argument("--max-queries", type=int, default=None,
                       help="Maximum queries to evaluate per dataset (None = all)")
    parser.add_argument("--top-k", type=int, default=100,
                       help="Number of results to retrieve per query")
    parser.add_argument("--k-values", nargs="+", type=int, 
                       default=[1, 3, 5, 10, 100],
                       help="K values for metrics computation")
    
    # Cross-encoder options
    parser.add_argument("--no-cross-encoders", action="store_true",
                       help="Skip cross-encoder scoring (faster)")
    parser.add_argument("--nvidia-api-key", default=None,
                       help="NVIDIA API key (overrides default)")
    parser.add_argument("--minilm-only", action="store_true",
                       help="Use only MiniLM cross-encoder (no NVIDIA API)")
    
    # Evaluation modes
    parser.add_argument("--query", type=str,
                       help="Single query for comparison analysis")
    parser.add_argument("--compare-only", action="store_true",
                       help="Only run single query comparison (requires --query)")
    parser.add_argument("--dataset-for-query", type=str,
                       help="Specific dataset for single query comparison (default: first dataset)")
    
    # Output options
    parser.add_argument("--output-dir", type=Path,
                       help="Custom output directory for results")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    # Registry options
    parser.add_argument("--list-retrievers", action="store_true",
                       help="List all available retrievers and exit")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    # List available retrievers if requested
    if args.list_retrievers:
        print("📝 Available Retrievers:")
        retrievers = retriever_registry.list_retrievers()
        for retriever in retrievers:
            print(f"  - {retriever['name']}: {retriever['description']} ({retriever['category']})")
            if retriever['dependencies']:
                print(f"    Dependencies: {', '.join(retriever['dependencies'])}")
        return 0
    
    # Validate retriever names if specified
    if args.retrievers:
        available_retrievers = list(retriever_registry._retrievers.keys())
        invalid_retrievers = set(args.retrievers) - set(available_retrievers)
        if invalid_retrievers:
            print(f"❌ Invalid retrievers: {invalid_retrievers}")
            print(f"Available: {available_retrievers}")
            return 1
    
    # Determine API key
    nvidia_api_key = args.nvidia_api_key or os.getenv("NVIDIA_API_KEY") or NVIDIA_API_KEY
    if args.minilm_only:
        nvidia_api_key = None
    
    # Determine cross-encoder usage
    use_cross_encoders = not args.no_cross_encoders
    
    # Validate arguments
    if args.compare_only and not args.query:
        print("Error: --compare-only requires --query")
        return 1
    
    dataset_names = args.datasets
    print(f"🔍 RUMIR COMPREHENSIVE EVALUATION")
    print(f"{'='*60}")
    print(f"Datasets: {', '.join(dataset_names)}")
    if args.retrievers:
        print(f"Retrievers: {', '.join(args.retrievers)}")
    else:
        print("Retrievers: All available")
    print(f"Max queries per dataset: {args.max_queries or 'All'}")
    print(f"Top-k retrieval: {args.top_k}")
    print(f"K values for metrics: {args.k_values}")
    print(f"Cross-encoders: {use_cross_encoders}")
    if use_cross_encoders:
        print(f"  - NVIDIA API: {'✓' if nvidia_api_key else '✗'}")
        print(f"  - MiniLM local: ✓")
    print(f"{'='*60}")
    
    try:
        # Initialize evaluator
        evaluator = RUMIREvaluator(
            dataset_names=dataset_names,
            retriever_names=args.retrievers,
            nvidia_api_key=nvidia_api_key,
            use_cross_encoders=use_cross_encoders,
            output_dir=args.output_dir
        )
        
        if args.compare_only:
            # Single query comparison
            print(f"\n🔍 SINGLE QUERY COMPARISON MODE")
            
            # Determine dataset for comparison
            query_dataset = args.dataset_for_query or dataset_names[0]
            if query_dataset not in dataset_names:
                print(f"❌ Dataset {query_dataset} not in evaluation datasets")
                return 1
            
            comparison_results = evaluator.compare_methods(
                query=args.query,
                dataset_name=query_dataset,
                top_k=args.top_k,
                display_results=True
            )
            
        else:
            # Full evaluation
            print(f"\n📊 COMPREHENSIVE EVALUATION MODE")
            
            if args.query:
                # Show single query comparison first
                query_dataset = args.dataset_for_query or dataset_names[0]
                print(f"\n🔍 Query Analysis: '{args.query}' on {query_dataset}")
                evaluator.compare_methods(
                    query=args.query,
                    dataset_name=query_dataset,
                    top_k=10,  # Smaller for display
                    display_results=True
                )
            
            # Run full evaluation
            print(f"\n🚀 Starting full evaluation...")
            evaluation_results = evaluator.evaluate_all_methods(
                top_k=args.top_k,
                max_queries=args.max_queries,
                k_values=args.k_values
            )
            
            # Summary information
            print(f"\n✅ EVALUATION COMPLETE")
            print(f"{'='*60}")
            print(f"Results saved to: {evaluator.output_dir}")
            
            # Show evaluated methods
            if len(dataset_names) == 1:
                # Single dataset
                dataset_name = dataset_names[0]
                if dataset_name in evaluation_results["per_dataset_results"]:
                    methods = list(evaluation_results["per_dataset_results"][dataset_name]["metrics"].keys())
                    print(f"Evaluated methods: {methods}")
            else:
                # Multi-dataset
                all_methods = set()
                for dataset_results in evaluation_results["per_dataset_results"].values():
                    all_methods.update(dataset_results["metrics"].keys())
                print(f"Evaluated methods: {list(all_methods)}")
            
            if use_cross_encoders:
                print(f"Cross-encoder scores computed for all results (NVIDIA and MiniLM separate)")
            
            # Show file locations
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            print(f"\n📁 Generated files:")
            print(f"  - evaluation_results_{timestamp}.json")
            print(f"  - aggregated_summary_{timestamp}.json") 
            print(f"  - detailed_results_{timestamp}.pkl")
            
            # Best method summary
            if len(dataset_names) == 1:
                # Single dataset
                dataset_name = dataset_names[0]
                if dataset_name in evaluation_results["per_dataset_results"]:
                    metrics = evaluation_results["per_dataset_results"][dataset_name]["metrics"]
                    if metrics:
                        best_method = max(metrics.keys(), key=lambda m: metrics[m].get("NDCG@10", 0))
                        best_ndcg = metrics[best_method].get("NDCG@10", 0)
                        print(f"\n🏆 Best performing method on {dataset_name}: {best_method} (NDCG@10: {best_ndcg:.4f})")
            else:
                # Multi-dataset
                if "aggregated_metrics" in evaluation_results and evaluation_results["aggregated_metrics"]:
                    best_method = max(
                        evaluation_results["aggregated_metrics"].keys(), 
                        key=lambda m: evaluation_results["aggregated_metrics"][m].get("average_across_datasets", {}).get("NDCG@10", 0)
                    )
                    best_ndcg = evaluation_results["aggregated_metrics"][best_method].get("average_across_datasets", {}).get("NDCG@10", 0)
                    print(f"\n🏆 Best performing method (average across datasets): {best_method} (NDCG@10: {best_ndcg:.4f})")
            
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 