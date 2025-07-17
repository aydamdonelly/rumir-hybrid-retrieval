#!/usr/bin/env python3
"""
Advanced Test Suite for ConsensusRetriever
Comprehensive analysis including overlap vs. full cross-encoder comparison.
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
import time
from typing import List, Dict, Any, Optional
from src.retrieval.consensus_retriever import ConsensusRetriever
from src.retrieval.basic_bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever
from src.evaluation.cross_encoders import CrossEncoderEvaluator
from src.config import ALL_DATASETS
from src.data import BEIRDataLoader

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
DEFAULT_CONFIG = {
    'datasets': ['scidocs'],
    'max_queries': 200,
    'top_k': 100,
    'component_k': 100
}


def evaluate_consensus_retriever(dataset_name: str, 
                               max_queries: int = 200,
                               component_k: int = 100,
                               final_k: int = 100) -> Dict[str, Any]:
    """
    Evaluate ConsensusRetriever on actual dataset queries with proper metrics.
    
    Measures:
    1. Query processing time for each query
    2. Overlap statistics 
    3. Recall@100, nDCG@100, Precision@100 using qrels
    """
    print(f"\n{'='*80}")
    print(f"📊 CONSENSUS RETRIEVER EVALUATION")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"Max queries: {max_queries}")
    print(f"Component K: {component_k} (BM25 + Semantic each)")
    print(f"Final K: {final_k}")
    print(f"{'='*80}")
    
    # Load dataset data (queries and qrels)
    print("📂 Loading dataset...")
    data_loader = BEIRDataLoader()
    try:
        corpus, queries, qrels = data_loader.load_dataset(dataset_name)
        print(f"✅ Loaded {dataset_name}: {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels")
    except Exception as e:
        print(f"❌ Failed to load dataset: {e}")
        return {"error": str(e)}
    
    # Sample queries if needed
    query_ids = list(queries.keys())
    if max_queries and len(query_ids) > max_queries:
        import random
        random.seed(42)  # For reproducibility
        query_ids = random.sample(query_ids, max_queries)
        print(f"📝 Sampled {max_queries} queries from {len(queries)} total")
    
    eval_queries = {qid: queries[qid] for qid in query_ids}
    
    # Initialize consensus retriever
    print("🔧 Initializing ConsensusRetriever...")
    try:
        cross_encoder_evaluator = CrossEncoderEvaluator(
            nvidia_api_key=None,
            use_nvidia=False,
            use_minilm=True
        )
        
        consensus_retriever = ConsensusRetriever(
            dataset_name=dataset_name,
            cross_encoder_evaluator=cross_encoder_evaluator,
            index_type="IVFPQ"
        )
        print("✅ ConsensusRetriever initialized with cross-encoder")
    except Exception as e:
        print(f"❌ Retriever initialization failed: {e}")
        return {"error": str(e)}
    
    # Process queries and collect results
    print(f"\n🔍 Processing {len(eval_queries)} queries...")
    
    query_times = []
    overlap_counts = []
    all_results = {}
    
    for i, (query_id, query_text) in enumerate(eval_queries.items(), 1):
        if i % 50 == 0 or i <= 10:
            print(f"  📊 Query {i}/{len(eval_queries)}: '{query_text[:50]}...'")
        
        # Time the consensus retriever
        start_time = time.time()
        results = consensus_retriever.search(query_text, top_k=final_k, component_k=component_k)
        query_time = time.time() - start_time
        
        query_times.append(query_time)
        all_results[query_id] = results
        
        # Count overlap chunks
        overlap_count = sum(1 for r in results if r.get("source") == "consensus")
        overlap_counts.append(overlap_count)
        
        if i % 50 == 0 or i <= 10:
            print(f"    ⏱️  Time: {query_time:.3f}s | Overlap: {overlap_count}/{len(results)} | Total: {len(results)}")
    
    # Calculate timing statistics
    avg_time = sum(query_times) / len(query_times)
    min_time = min(query_times)
    max_time = max(query_times)
    
    # Calculate overlap statistics  
    avg_overlap = sum(overlap_counts) / len(overlap_counts)
    min_overlap = min(overlap_counts)
    max_overlap = max(overlap_counts)
    
    print(f"\n⏱️  TIMING RESULTS:")
    print(f"{'='*50}")
    print(f"Average time per query: {avg_time:.3f}s")
    print(f"Min time: {min_time:.3f}s")
    print(f"Max time: {max_time:.3f}s")
    print(f"Total time: {sum(query_times):.2f}s")
    print(f"Queries per second: {len(query_times) / sum(query_times):.2f}")
    
    print(f"\n📊 OVERLAP STATISTICS:")
    print(f"{'='*50}")
    print(f"Average overlap chunks per query: {avg_overlap:.1f}")
    print(f"Min overlap: {min_overlap}")
    print(f"Max overlap: {max_overlap}")
    print(f"Overlap percentage: {avg_overlap / final_k * 100:.1f}%")
    
    # Calculate IR metrics
    print(f"\n📈 CALCULATING IR METRICS...")
    from src.evaluation.metrics import IRMetrics
    
    # Compute standard IR metrics
    metrics = IRMetrics.compute_all_metrics(qrels, all_results, k_values=[100])
    
    print(f"\n🎯 EVALUATION RESULTS:")
    print(f"{'='*50}")
    print(f"Recall@100:    {metrics.get('Recall@100', 0):.4f}")
    print(f"nDCG@100:      {metrics.get('NDCG@100', 0):.4f}")
    print(f"Precision@100: {metrics.get('Precision@100', 0):.4f}")
    print(f"MRR@100:       {metrics.get('MRR@100', 0):.4f}")
    
    # Also show document-level metrics if available
    if 'Recall_Doc@100' in metrics:
        print(f"\n📄 DOCUMENT-LEVEL METRICS:")
        print(f"Doc Recall@100:    {metrics.get('Recall_Doc@100', 0):.4f}")
        print(f"Doc Precision@100: {metrics.get('Precision_Doc@100', 0):.4f}")
    
    # Prepare results summary
    results_summary = {
        "dataset": dataset_name,
        "queries_processed": len(eval_queries),
        "component_k": component_k,
        "final_k": final_k,
        "timing": {
            "avg_time_per_query": avg_time,
            "min_time": min_time,
            "max_time": max_time,
            "total_time": sum(query_times),
            "queries_per_second": len(query_times) / sum(query_times),
            "individual_times": query_times
        },
        "overlap_stats": {
            "avg_overlap": avg_overlap,
            "min_overlap": min_overlap,
            "max_overlap": max_overlap,
            "overlap_percentage": avg_overlap / final_k * 100,
            "individual_overlaps": overlap_counts
        },
        "ir_metrics": {
            "recall_100": metrics.get('Recall@100', 0),
            "ndcg_100": metrics.get('NDCG@100', 0),
            "precision_100": metrics.get('Precision@100', 0),
            "mrr_100": metrics.get('MRR@100', 0)
        }
    }
    
    # Add document-level metrics if available
    if 'Recall_Doc@100' in metrics:
        results_summary["ir_metrics"]["doc_recall_100"] = metrics.get('Recall_Doc@100', 0)
        results_summary["ir_metrics"]["doc_precision_100"] = metrics.get('Precision_Doc@100', 0)
    
    return results_summary


def test_consensus_retriever(dataset_name: str = "scidocs", query: str = "machine learning algorithms"):
    """Test the consensus retriever on a specific dataset and query."""
    
    print(f"\n{'='*80}")
    print(f"TESTING CONSENSUS RETRIEVER")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"Query: '{query}'")
    print(f"{'='*80}")
    
    try:
        # Check if dataset is available
        if dataset_name not in ALL_DATASETS:
            print(f"❌ Dataset '{dataset_name}' not found. Available: {list(ALL_DATASETS.keys())}")
            return
        
        # Initialize cross-encoder (optional - works without it too)
        print("🔧 Initializing cross-encoder evaluator...")
        try:
            cross_encoder_evaluator = CrossEncoderEvaluator(
                nvidia_api_key=None,  # No NVIDIA API key for testing
                use_nvidia=False,
                use_minilm=True
            )
            print("✅ Cross-encoder evaluator ready (MiniLM only)")
        except Exception as e:
            print(f"⚠️  Cross-encoder init failed: {e}")
            cross_encoder_evaluator = None
        
        # Initialize consensus retriever
        print(f"🔧 Initializing ConsensusRetriever for {dataset_name}...")
        consensus_retriever = ConsensusRetriever(
            dataset_name=dataset_name,
            cross_encoder_evaluator=cross_encoder_evaluator,
            index_type="IVFPQ"  # Use IVFPQ since that's what you have
        )
        print("✅ ConsensusRetriever initialized successfully")
        
        # Test basic search
        print(f"\n🔍 Testing basic consensus search (top_k=20)...")
        results = consensus_retriever.search(query, top_k=20)
        
        print(f"📊 CONSENSUS SEARCH RESULTS:")
        print(f"  Total results: {len(results)}")
        
        # Count consensus vs non-consensus
        consensus_count = sum(1 for r in results if r.get("source") == "consensus")
        non_consensus_count = len(results) - consensus_count
        
        print(f"  Consensus chunks: {consensus_count}")
        print(f"  Non-consensus chunks: {non_consensus_count}")
        
        # Show top 5 results
        print(f"\n📋 TOP 5 RESULTS:")
        for i, result in enumerate(results[:5], 1):
            source = result.get("source", "unknown")
            score = result.get("consensus_score", result.get("score", 0))
            text_preview = result["text"][:100] + "..." if len(result["text"]) > 100 else result["text"]
            
            consensus_info = result.get("consensus_retriever", {})
            is_consensus = consensus_info.get("is_consensus", False)
            status = "🟢 CONSENSUS" if is_consensus else "🔵 RANKED"
            
            print(f"{i}. {status} | Score: {score:.4f}")
            print(f"   Source: {source}")
            if "bm25_score" in result and "semantic_score" in result:
                print(f"   BM25: {result['bm25_score']:.4f} | Semantic: {result['semantic_score']:.4f}")
            print(f"   Text: {text_preview}")
            print()
        
        # Analyze consensus behavior
        print(f"🔍 ANALYZING CONSENSUS BEHAVIOR...")
        analysis = consensus_retriever.analyze_consensus(query, top_k=100)
        
        consensus_analysis = analysis["consensus_analysis"]
        print(f"📊 CONSENSUS ANALYSIS (top-100 from each component):")
        print(f"  Consensus chunks: {consensus_analysis['consensus_count']}")
        print(f"  Consensus percentage: {consensus_analysis['consensus_percentage']:.1f}%")
        print(f"  BM25-only chunks: {consensus_analysis['bm25_only_count']}")
        print(f"  Semantic-only chunks: {consensus_analysis['semantic_only_count']}")
        print(f"  Total unique chunks: {consensus_analysis['total_unique_chunks']}")
        
        # Test different component_k values
        print(f"\n🧪 TESTING DIFFERENT COMPONENT SEARCH SIZES:")
        for component_k in [50, 100, 200]:
            test_results = consensus_retriever.search(query, top_k=50, component_k=component_k)
            test_consensus_count = sum(1 for r in test_results if r.get("source") == "consensus")
            
            print(f"  component_k={component_k}: {test_consensus_count} consensus chunks out of 50 results")
        
        # Show retriever info
        print(f"\n📋 RETRIEVER INFORMATION:")
        info = consensus_retriever.get_retriever_info()
        print(f"  Retriever type: {info['retriever_type']}")
        print(f"  Algorithm: {info['algorithm']}")
        print(f"  Cross-encoder enabled: {info['cross_encoder']['enabled']}")
        print(f"  Features: {list(info['features'].keys())}")
        
        print(f"\n✅ CONSENSUS RETRIEVER TEST COMPLETED SUCCESSFULLY!")
        return results
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def compare_consensus_vs_rrf(dataset_name: str = "scidocs", query: str = "deep learning"):
    """Compare consensus retriever with traditional RRF."""
    
    print(f"\n{'='*80}")
    print(f"CONSENSUS vs RRF COMPARISON")
    print(f"{'='*80}")
    
    try:
        # Initialize consensus retriever
        consensus_retriever = ConsensusRetriever(
            dataset_name=dataset_name,
            cross_encoder_evaluator=None,  # Disable CE for fair comparison
            index_type="IVFPQ"
        )
        
        # Initialize RRF retriever for comparison
        from src.retrieval.fusion_retriever import RRFRetriever
        rrf_retriever = RRFRetriever(dataset_name=dataset_name, index_type="IVFPQ")
        
        # Get results from both
        consensus_results = consensus_retriever.search(query, top_k=20)
        rrf_results = rrf_retriever.search(query, top_k=20)
        
        print(f"🔍 Query: '{query}'")
        print(f"📊 COMPARISON RESULTS:")
        print(f"  Consensus retriever: {len(consensus_results)} results")
        print(f"  RRF retriever: {len(rrf_results)} results")
        
        # Analyze overlap between the two methods
        consensus_chunk_ids = {r["chunk_id"] for r in consensus_results}
        rrf_chunk_ids = {r["chunk_id"] for r in rrf_results}
        overlap = consensus_chunk_ids & rrf_chunk_ids
        
        print(f"\n🔗 METHOD OVERLAP ANALYSIS:")
        print(f"  Consensus ∩ RRF: {len(overlap)}/{len(consensus_chunk_ids | rrf_chunk_ids)} chunks")
        print(f"  Overlap percentage: {len(overlap) / len(consensus_chunk_ids | rrf_chunk_ids) * 100:.1f}%")
        print(f"  Consensus-only: {len(consensus_chunk_ids - rrf_chunk_ids)}")
        print(f"  RRF-only: {len(rrf_chunk_ids - consensus_chunk_ids)}")
        
        # Show top 3 from each method
        print(f"\n📋 TOP 3 CONSENSUS RESULTS:")
        for i, result in enumerate(consensus_results[:3], 1):
            source = result.get("source", "unknown")
            score = result.get("consensus_score", result.get("score", 0))
            text_preview = result["text"][:80] + "..." if len(result["text"]) > 80 else result["text"]
            print(f"  {i}. [{source}] Score: {score:.4f}")
            print(f"     {text_preview}")
        
        print(f"\n📋 TOP 3 RRF RESULTS:")
        for i, result in enumerate(rrf_results[:3], 1):
            score = result.get("rrf_score", result.get("score", 0))
            text_preview = result["text"][:80] + "..." if len(result["text"]) > 80 else result["text"]
            print(f"  {i}. Score: {score:.4f}")
            print(f"     {text_preview}")
        
        print(f"\n✅ COMPARISON COMPLETED!")
        
    except Exception as e:
        print(f"❌ Comparison failed: {e}")
        import traceback
        traceback.print_exc()


def run_comprehensive_analysis(config: Dict[str, Any]):
    """Run comprehensive analysis with configurable parameters."""
    
    print(f"\n🚀 COMPREHENSIVE CONSENSUS RETRIEVER ANALYSIS")
    print(f"{'='*80}")
    print(f"Configuration:")
    print(f"  Datasets: {config['datasets']}")
    print(f"  Max queries per dataset: {config['max_queries']}")
    print(f"  Top-K: {config['top_k']}")
    print(f"  Component-K: {config['component_k']}")
    print(f"{'='*80}")
    
    all_results = {}
    
    for dataset_name in config['datasets']:
        if dataset_name not in ALL_DATASETS:
            print(f"❌ Dataset '{dataset_name}' not available. Skipping...")
            continue
            
        print(f"\n🔍 ANALYZING DATASET: {dataset_name.upper()}")
        print(f"{'='*60}")
        
        # Run consensus retriever evaluation
        try:
            analysis_result = evaluate_consensus_retriever(
                dataset_name=dataset_name,
                max_queries=config['max_queries'],
                component_k=config['component_k'],
                final_k=config['top_k']
            )
            
            all_results[dataset_name] = analysis_result
            
        except Exception as e:
            print(f"❌ Analysis failed for {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Cross-dataset summary
    if len(all_results) > 1:
        print(f"\n📊 CROSS-DATASET SUMMARY")
        print(f"{'='*80}")
        
        for dataset_name, results in all_results.items():
            if "error" not in results:
                print(f"\n📁 {dataset_name.upper()}:")
                print(f"  Queries processed: {results['queries_processed']}")
                print(f"  Avg time per query: {results['timing']['avg_time_per_query']:.3f}s")
                print(f"  Avg overlap chunks: {results['overlap_stats']['avg_overlap']:.1f}")
                print(f"  Recall@100: {results['ir_metrics']['recall_100']:.4f}")
                print(f"  nDCG@100: {results['ir_metrics']['ndcg_100']:.4f}")
                print(f"  Precision@100: {results['ir_metrics']['precision_100']:.4f}")
    
    return all_results


def setup_argument_parser():
    """Setup command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Advanced ConsensusRetriever Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
                 epilog="""
🎯 PURPOSE: Evaluate ConsensusRetriever Performance & Effectiveness
This tool measures query processing time and retrieval effectiveness using actual dataset qrels.

🚀 Examples:
  # Quick default test
  python test_consensus_retriever.py
  
  # Full evaluation on multiple datasets with 200 queries each
  python test_consensus_retriever.py --analysis --datasets scidocs fiqa trec-covid --max-queries 200
  
  # Custom evaluation configuration  
  python test_consensus_retriever.py --analysis --top-k 100 --component-k 100 --max-queries 200
  
  # Basic functionality tests only
  python test_consensus_retriever.py --basic-test --datasets scidocs --query "machine learning"

📊 What you get:
  - Processing time per query (individual + average)
  - Overlap statistics (consensus vs non-consensus chunks)
  - IR metrics: Recall@100, nDCG@100, Precision@100, MRR@100
  - Document-level metrics when available
        """
    )
    
    parser.add_argument(
        '--analysis', 
        action='store_true',
        help='Run comprehensive overlap vs full CE analysis'
    )
    
    parser.add_argument(
        '--datasets', 
        nargs='+', 
        default=['scidocs'],
        help='Datasets to analyze (default: scidocs)'
    )
    
    parser.add_argument(
        '--max-queries', 
        type=int, 
        default=5,
        help='Maximum queries per dataset (default: 5)'
    )
    
    parser.add_argument(
        '--top-k', 
        type=int, 
        default=100,
        help='Final top-K results (default: 100)'
    )
    
    parser.add_argument(
        '--component-k', 
        type=int, 
        default=200,
        help='Component top-K (BM25 + Semantic each) (default: 200)'
    )
    

    
    parser.add_argument(
        '--basic-test', 
        action='store_true',
        help='Run basic functionality tests only'
    )
    
    parser.add_argument(
        '--query', 
        type=str,
        default="neural networks for text classification",
        help='Custom query for basic test'
    )
    
    return parser


def main():
    """Main function with configurable parameters."""
    parser = setup_argument_parser()
    args = parser.parse_args()
    
    # Check datasets availability
    available_datasets = [ds for ds in args.datasets if ds in ALL_DATASETS]
    if not available_datasets:
        print(f"❌ No valid datasets provided. Available: {list(ALL_DATASETS.keys())}")
        return
    
    if len(available_datasets) != len(args.datasets):
        missing = set(args.datasets) - set(available_datasets)
        print(f"⚠️  Some datasets not available: {missing}")
        print(f"✅ Using available datasets: {available_datasets}")
    
    if args.analysis:
        # Comprehensive analysis
        config = {
            'datasets': available_datasets,
            'max_queries': args.max_queries,
            'top_k': args.top_k,
            'component_k': args.component_k
        }
        
        results = run_comprehensive_analysis(config)
        
        print(f"\n🎉 ANALYSIS COMPLETED!")
        print(f"Analyzed {len(results)} datasets with {args.max_queries} queries each")
        
    elif args.basic_test:
        # Basic functionality tests
        print(f"🧪 BASIC CONSENSUS RETRIEVER TESTS")
        print(f"{'='*50}")
        
        for dataset_name in available_datasets:
            print(f"\n📁 Testing {dataset_name}:")
            test_consensus_retriever(dataset_name=dataset_name, query=args.query)
            
            if len(available_datasets) > 1:
                print(f"\n📊 Comparison with RRF on {dataset_name}:")
                compare_consensus_vs_rrf(dataset_name=dataset_name, query=args.query)
        
        print(f"\n✅ BASIC TESTS COMPLETED!")
        
    else:
        # Default: run both basic tests and analysis on first dataset
        dataset_name = available_datasets[0]
        
        print(f"🧪 DEFAULT CONSENSUS RETRIEVER TEST SUITE")
        print(f"{'='*50}")
        
        # Basic test
        print(f"\n1️⃣  BASIC FUNCTIONALITY TEST")
        test_consensus_retriever(dataset_name=dataset_name, query=args.query)
        
        # RRF comparison  
        print(f"\n2️⃣  CONSENSUS vs RRF COMPARISON")
        compare_consensus_vs_rrf(dataset_name=dataset_name, query="information retrieval evaluation")
        
        # Quick evaluation
        print(f"\n3️⃣  CONSENSUS RETRIEVER EVALUATION (Quick)")
        config = {
            'datasets': [dataset_name],
            'max_queries': 10,  # Quick test with 10 queries
            'top_k': 100,
            'component_k': 100
        }
        
        run_comprehensive_analysis(config)
        
        print(f"\n🎉 ALL TESTS COMPLETED!")
        print(f"\n💡 For full evaluation with 200 queries, use: python {sys.argv[0]} --analysis --max-queries 200")


if __name__ == "__main__":
    main() 