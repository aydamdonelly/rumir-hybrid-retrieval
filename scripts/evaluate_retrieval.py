#!/usr/bin/env python3
"""
Comprehensive Retrieval Evaluation Script for RUMIR Project

Evaluates retrieval methods with standard IR metrics and cross-encoder scoring.
Supports multi-dataset evaluation and modular retriever system.
Generates research-quality evaluation reports with detailed analysis.

Available Retrievers:
    Core Methods:
    - bm25: Enhanced BM25 with stemming and stopword removal
    - semantic: Dense retrieval with IBM Granite embeddings (default index type)
    - semantic_flatl2: Dense retrieval with IBM Granite embeddings (FlatL2 exact search)
    - semantic_ivfpq: Dense retrieval with IBM Granite embeddings (IVFPQ approximate search)
    
    Hybrid Methods:
    - rrf: Reciprocal Rank Fusion (combines BM25 + semantic)
    - weighted_fusion_balanced: 0.5/0.5 weights with min-max normalization
    - weighted_fusion_bm25_heavy: 0.7/0.3 weights (favors BM25) with min-max normalization
    - weighted_fusion_semantic_heavy: 0.3/0.7 weights (favors semantic) with min-max normalization
    
    Cross-Encoder Reranking Methods:
    - bm25_reranked: BM25 results reranked by cross-encoder (retrieves 2*k before reranking)
    - semantic_reranked: Semantic results reranked by cross-encoder
    - rrf_reranked: RRF results reranked by cross-encoder
    
    Cross-Encoder Fusion Methods:
    - ce_score_fusion: Take highest CE scores from BM25 + semantic (100/100)
    - ce_score_fusion_bm25_heavy: Take highest CE scores (1000 BM25 / 100 semantic)
    - ce_score_fusion_semantic_heavy: Take highest CE scores (100 BM25 / 1000 semantic)
    
    Advanced RRF + Cross-Encoder Methods:
    - rrf_after_reranking: CE rerank both, then apply RRF (100/100)
    - rrf_after_reranking_bm25_heavy: CE rerank both, then RRF (1000 BM25 / 100 semantic)
    - rrf_after_reranking_semantic_heavy: CE rerank both, then RRF (100 BM25 / 1000 semantic)
    
    Dual Token-Based Methods:
    - dual_bm25: BM25 retrieval with token extraction and re-search
    - dual_semantic_ivfpq: Semantic IVFPQ retrieval with token extraction and re-search
    - dual_bm25_reranked: BM25 reranked retrieval with token extraction and re-search
    - dual_semantic_ivfpq_reranked: Semantic IVFPQ reranked retrieval with token extraction and re-search
    - semantic_enriched_bm25: Sequential semantic->token extraction->BM25 search
    - semantic_enriched_rrf: Semantic reranked->token extraction->BM25->RRF fusion
    - semantic_enriched_score_fusion: Semantic reranked->token extraction->BM25 reranked->CE score fusion

Vector Index Types:
    - FlatL2: FAISS exact search, suitable for smaller datasets
    - IVFPQ: FAISS approximate search (inverted file + PQ) for large scale
    - LanceDB: LanceDB ANN index (cosine), shared backend with BM25 tables
    
Dual Evaluation Mode (--show-tokens):
    When --show-tokens is enabled, reranked methods (bm25_reranked, semantic_reranked, etc.) 
    are evaluated twice for each query:
    
    1. Original Query Evaluation: Standard retrieval with the original query
    2. Token-Enhanced Evaluation: Extracts important tokens (with importance > 0.1) from cross-encoder 
       attention analysis of multiple top results (rank-weighted aggregation) and adds them to the query
    
    The system then compares metrics between original and enhanced queries, showing:
    - Original metrics
    - Enhanced metrics  
    - Delta (Δ) metrics (Enhanced - Original)
    - Percentage improvements/degradations
    - Query enhancement statistics (success rate, tokens added, examples)
    
    This helps analyze whether query expansion using cross-encoder token importance 
    can improve retrieval performance.

Default Behavior:
    - Semantic methods: Use default index type from config (can specify semantic_flatl2/semantic_ivfpq explicitly)
    - Cross-encoder methods: Use MiniLM by default (can specify --minilm or --bge flags)
    - Can override with --faiss-index-type to force specific index type for all FAISS-based methods

Usage:
    # Single dataset evaluation with all methods (semantic runs with both FlatL2 and IVFPQ)
    python scripts/evaluate_retrieval.py --datasets trec-covid --max-queries 100

    # Multi-dataset evaluation
    python scripts/evaluate_retrieval.py --datasets trec-covid scidocs fiqa --max-queries 50

    # Specific retrievers only  
    python scripts/evaluate_retrieval.py --datasets trec-covid --retrievers bm25 semantic_ivfpq rrf ce_score_fusion
    
    # Dual token-based retrievers with custom parameters
    python scripts/evaluate_retrieval.py --datasets trec-covid --retrievers dual_bm25 dual_semantic_ivfpq --dual-max-tokens 7 --dual-max-docs 5
    
    # Semantic enriched retrievers with token expansion parameters
    python scripts/evaluate_retrieval.py --datasets trec-covid --retrievers semantic_enriched_rrf semantic_enriched_score_fusion semantic_enriched_bm25 --tokens-to-add 3 --token-extraction-docs 5 --bge

    # Cross-encoder methods with MiniLM
    python scripts/evaluate_retrieval.py --datasets trec-covid --max-queries 50 --minilm
    
    # Cross-encoder methods with BGE
    python scripts/evaluate_retrieval.py --datasets trec-covid --max-queries 50 --bge

    # Single query comparison
    python scripts/evaluate_retrieval.py --datasets trec-covid --query "covid vaccine effectiveness" --compare-only
    
    # Dual evaluation with token-enhanced queries (compares original vs enhanced)
    python scripts/evaluate_retrieval.py --datasets scidocs --retrievers bm25_reranked semantic_reranked --max-queries 10 --show-tokens --minilm --tokens-to-add 15 --token-extraction-docs 5
    
    # Dual evaluation with BGE cross-encoder
    python scripts/evaluate_retrieval.py --datasets scidocs --retrievers bm25_reranked semantic_reranked --max-queries 10 --show-tokens --bge --tokens-to-add 15 --token-extraction-docs 5
    
    # Force all methods to use specific index type
    python scripts/evaluate_retrieval.py --datasets scifact --max-queries 50 --index-type LanceDB
    
    # Example with top-k 100 and metrics at k=20
    python scripts/evaluate_retrieval.py --datasets scifact --max-queries 50 --top-k 100 --k-values 20
"""

import argparse
import sys
import os
from pathlib import Path
from typing import Dict, List, Any

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS
from src.evaluation import RUMIREvaluator
from src.retrieval import retriever_registry
from src.utils import setup_logging

# Manually register reranked retrievers to ensure they are available to the script
# This bypasses any potential import caching or environment issues.
from src.retrieval import (
    RerankedRetriever,
    BM25RerankedRetriever,
    BM25Retriever,
    SemanticRetriever,
    RRFRetriever,
)

# Import new dual retrievers
from src.retrieval.dual_retrievers import (
    DualBM25Retriever,
    DualSemanticIVFPQRetriever,
    DualBM25RerankedRetriever,
    DualSemanticIVFPQRerankedRetriever,
    SemanticEnrichedBM25Retriever,
    SemanticEnrichedRRFRetriever,
    SemanticEnrichedScoreFusionRetriever,
)

if "bm25_reranked" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="bm25_reranked",
        retriever_class=lambda dataset_name, **kwargs: BM25RerankedRetriever(
            base_retriever=BM25Retriever(dataset_name), **kwargs
        ),
        description="BM25 results reranked by cross-encoder (retrieves 2*k for reranking)",
        category="neural",
        dependencies=["bm25_index"],
    )

if "semantic_reranked" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="semantic_reranked",
        retriever_class=lambda dataset_name, **kwargs: RerankedRetriever(
            base_retriever=SemanticRetriever(
                dataset_name, index_type=kwargs.get("index_type", "LanceDB")
            ),
            **kwargs,
        ),
        description="Semantic results reranked by cross-encoder",
        category="neural",
        dependencies=["vector_index"],
    )

if "rrf_reranked" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="rrf_reranked",
        retriever_class=lambda dataset_name, **kwargs: RerankedRetriever(
            base_retriever=RRFRetriever(
                dataset_name, index_type=kwargs.get("index_type", "LanceDB")
            ),
            **kwargs,
        ),
        description="RRF results reranked by cross-encoder",
        category="neural",
        dependencies=["bm25_index", "vector_index"],
    )

# Register dual retrievers
if "dual_bm25" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="dual_bm25",
        retriever_class=DualBM25Retriever,
        description="Dual BM25: extract tokens from initial results and re-search",
        category="hybrid",
        dependencies=["bm25_index"],
    )

if "dual_semantic_ivfpq" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="dual_semantic_ivfpq",
        retriever_class=DualSemanticIVFPQRetriever,
        description="Dual Semantic IVFPQ: extract tokens from initial semantic results and re-search",
        category="hybrid",
        dependencies=["vector_index"],
    )

if "dual_bm25_reranked" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="dual_bm25_reranked",
        retriever_class=DualBM25RerankedRetriever,
        description="Dual BM25 reranked: extract tokens from initial reranked results and re-search",
        category="hybrid",
        dependencies=["bm25_index"],
    )

if "dual_semantic_ivfpq_reranked" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="dual_semantic_ivfpq_reranked",
        retriever_class=DualSemanticIVFPQRerankedRetriever,
        description="Dual Semantic IVFPQ reranked: extract tokens from initial reranked results and re-search",
        category="hybrid",
        dependencies=["vector_index"],
    )

if "semantic_enriched_bm25" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="semantic_enriched_bm25",
        retriever_class=SemanticEnrichedBM25Retriever,
        description="Semantic-enriched BM25: semantic retrieval -> token extraction -> BM25 search",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"],
    )

if "semantic_enriched_rrf" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="semantic_enriched_rrf",
        retriever_class=SemanticEnrichedRRFRetriever,
        description="Semantic-enriched RRF: semantic reranked -> token extraction -> BM25 -> RRF fusion",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"],
    )

if "semantic_enriched_score_fusion" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="semantic_enriched_score_fusion",
        retriever_class=SemanticEnrichedScoreFusionRetriever,
        description="Semantic-enriched score fusion: semantic reranked -> token extraction -> BM25 reranked -> CE score fusion",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"],
    )
    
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
    parser.add_argument("--show-tokens", action="store_true",
                       help="Enable dual evaluation: run each reranked method twice (original query vs query enhanced with cross-encoder important tokens), compare metrics and show deltas")
    parser.add_argument("--tokens-to-add", type=int, default=10,
                       help="Number of important tokens to add to queries for semantic_enriched_* retrievers (default: 10)")
    parser.add_argument("--token-extraction-docs", type=int, default=10,
                       help="Number of top documents to use for token extraction for semantic_enriched_* retrievers (default: 10)")
    
    # Dual retriever options (for dual_* retrievers only)
    parser.add_argument("--dual-max-tokens", type=int, default=5,
                       help="Maximum number of tokens to select for dual_* retrievers (i parameter, default: 5)")
    parser.add_argument("--dual-max-docs", type=int, default=3,
                       help="Maximum number of documents to extract tokens from for dual_* retrievers (j parameter, default: 3)")
    
    # Overlap analysis options
    parser.add_argument("--more-overlap", action="store_true",
                       help="For semantic_enriched_* retrievers, also analyze overlap with original (unmodified) BM25 query")
    
    # FAISS index options
    parser.add_argument("--index-type", type=str,
                       choices=["FlatL2", "IVFPQ", "LanceDB"],
                       default=None,
                       help="Vector index type for semantic retrieval (FlatL2, IVFPQ, LanceDB)")
    parser.add_argument("--lancedb-only", action="store_true",
                       help="Use LanceDB for all semantic retrieval (no FAISS)")
    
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
    
    # Validate show-tokens requirements
    if args.show_tokens:
        if args.no_cross_encoders:
            print("❌ Error: --show-tokens requires cross-encoders (cannot use with --no-cross-encoders)")
            return 1
        
        # Check if any reranked methods are being evaluated
        reranked_methods = ["bm25_reranked", "semantic_reranked", "rrf_reranked"]
        if args.retrievers:
            has_reranked = any(method in args.retrievers for method in reranked_methods)
            if not has_reranked:
                print("⚠️  Warning: --show-tokens only affects reranked methods (bm25_reranked, semantic_reranked, rrf_reranked)")
                print("    Consider adding one of these methods for dual evaluation.")
        
        print("🔄 Dual evaluation mode enabled: Each reranked method will be tested with original AND token-enhanced queries")
    
    # Handle LanceDB-only mode
    if args.lancedb_only:
        args.index_type = "LanceDB"
        print(f"LanceDB-only mode: Using LanceDB for all semantic retrieval")
    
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
        if args.show_tokens:
            print(f"  - Dual evaluation: ✓ (Original vs Token-Enhanced queries)")
    if args.index_type:
        print(f"Vector index type: {args.index_type}")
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
            faiss_index_type=args.index_type,
            output_dir=args.output_dir,
            nprobe_override=args.nprobes,
            show_tokens=args.show_tokens,
            tokens_to_add=args.tokens_to_add,
            token_extraction_docs=args.token_extraction_docs,
            dual_max_tokens=args.dual_max_tokens,
            dual_max_docs=args.dual_max_docs,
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
                show_tokens=args.show_tokens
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
                    show_tokens=args.show_tokens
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