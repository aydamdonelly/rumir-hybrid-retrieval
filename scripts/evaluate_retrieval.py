#!/usr/bin/env python3
"""
Comprehensive Retrieval Evaluation Script for RUMIR Project

Evaluates retrieval methods with standard IR metrics and cross-encoder scoring.
Supports multi-dataset evaluation and modular retriever system.
Generates research-quality evaluation reports with detailed analysis.

Available Retrievers:
    - bm25: Enhanced BM25 with stemming and stopword removal
    - semantic_ivfpq: Dense retrieval using IBM Granite embeddings + IVFPQ index
    - rrf: Reciprocal Rank Fusion combining the two signals above
    - ce_score_fusion: Cross-encoder score fusion (100 BM25 + 100 semantic candidates)
    - semantic_enriched_score_fusion: Semantic retrieval → token extraction → BM25 search → CE fusion

All dense retrieval relies on the IVFPQ backend that ships with LanceDB, so
there are no alternative FAISS/FlatL2 toggles to worry about.

Usage:
    # Evaluate all default retrievers on trec-covid (first 100 queries)
    python scripts/evaluate_retrieval.py --datasets trec-covid --max-queries 100

    # Evaluate a subset of retrievers
    python scripts/evaluate_retrieval.py --datasets trec-covid --retrievers bm25 rrf

    # Tune semantic-enriched parameters
    python scripts/evaluate_retrieval.py --datasets trec-covid --retrievers semantic_enriched_score_fusion \
        --tokens-to-add 5 --token-extraction-docs 3 --bge
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS
from src.evaluation import RUMIREvaluator
from src.retrieval import retriever_registry
from src.utils import setup_logging

# Cross-encoder selection flags
# Use --minilm or --bge to select the cross-encoder model





def main():
    parser = argparse.ArgumentParser(description="Comprehensive RUMIR retrieval evaluation")
    parser.add_argument("--datasets", nargs="+", required=True,
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset(s) to evaluate on")
    parser.add_argument("--retrievers", nargs="+", default=None,
                       help="Specific retrievers to evaluate (default: all available)")
    parser.add_argument("--max-queries", type=int, default=None,
                       help="Maximum queries to evaluate per dataset (None = all)")
    parser.add_argument("--top-k", type=int, default=1000,
                       help="Number of results to retrieve per query")
    parser.add_argument("--k-values", nargs="+", type=int, 
                       default=[1, 3, 5, 10, 100],
                       help="K values for metrics computation")
    
    # Cross-encoder options
    parser.add_argument("--no-cross-encoders", action="store_true",
                       help="Skip cross-encoder scoring (faster)")
    parser.add_argument("--minilm", action="store_true",
                       help="Use MiniLM cross-encoder for reranking and query expansion")
    parser.add_argument("--bge", action="store_true",
                       help="Use BGE cross-encoder for reranking and query expansion")
    parser.add_argument("--tokens-to-add", type=int, default=10,
                       help="Number of important tokens to add to queries for semantic_enriched_* retrievers (default: 10)")
    parser.add_argument("--token-extraction-docs", type=int, default=10,
                       help="Number of top documents to use for token extraction for semantic_enriched_* retrievers (default: 10)")
    
    # Overlap analysis options
    parser.add_argument("--more-overlap", action="store_true",
                       help="For semantic_enriched_* retrievers, also analyze overlap with original (unmodified) BM25 query")
    
    
    # FAISS search parameters
    parser.add_argument("--nprobes", type=int, default=None,
                       help="Override IVFPQ nprobe value at search time (e.g. 8–512)")
    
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
    
    # Determine cross-encoder selection
    if args.minilm and args.bge:
        print("❌ Error: Cannot use both --minilm and --bge flags. Choose one.")
        return 1
    
    # Default to MiniLM if no cross-encoder specified
    if not args.minilm and not args.bge:
        args.minilm = True
    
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
        print(f"  - MiniLM local: {'✓' if args.minilm else '✗'}")
        print(f"  - BGE local: {'✓' if args.bge else '✗'}")
    vector_index_type = "IVFPQ"
    print(f"Vector index type: {vector_index_type}")
    if args.nprobes:
        print(f"FAISS nprobe: {args.nprobes}")
    print(f"{'='*60}")
    
    try:
        # Initialize evaluator
        evaluator = RUMIREvaluator(
            dataset_names=dataset_names,
            retriever_names=args.retrievers,
            use_minilm=args.minilm,
            use_bge=args.bge,
            use_cross_encoders=use_cross_encoders,
            faiss_index_type=vector_index_type,
            output_dir=args.output_dir,
            nprobe_override=args.nprobes,
            tokens_to_add=args.tokens_to_add,
            token_extraction_docs=args.token_extraction_docs,
            more_overlap=args.more_overlap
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
                display_results=True,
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
                    display_results=True,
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
            
            # Show file locations
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            print(f"\n📁 Generated files:")
            print(f"  - evaluation_summary_{timestamp}.json")
            print(f"  - evaluation_detailed_{timestamp}.json") 
            
            print(f"\n🎯 Summary format matches your requested structure")
            print(f"🗃️  Detailed file contains per-query results and chunk-level data")
            
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 
