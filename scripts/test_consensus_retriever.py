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
    'queries': [
        "neural networks for text classification",
        "information retrieval evaluation metrics", 
        "machine learning algorithms",
        "deep learning architectures",
        "natural language processing techniques"
    ],
    'max_queries': 5,
    'top_k': 100,
    'component_k': 200,
    'ce_analysis_ranges': [10, 30, 50, 100]
}


def analyze_overlap_vs_fullce(dataset_name: str, 
                            queries: List[str], 
                            component_k: int = 200,
                            final_k: int = 100,
                            ce_analysis_ranges: List[int] = [10, 30, 50, 100]) -> Dict[str, Any]:
    """
    Comprehensive analysis: Overlap-based vs Full Cross-Encoder approach.
    
    Compares:
    1. Consensus approach (overlap first, then CE for rest)
    2. Full CE approach (combine all BM25+Semantic, rank all with CE)
    
    Answers: How many overlap chunks would appear in top-K of full CE ranking?
    """
    print(f"\n{'='*80}")
    print(f"🔬 OVERLAP vs FULL CROSS-ENCODER ANALYSIS")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"Queries: {len(queries)}")
    print(f"Component K: {component_k} (BM25 + Semantic each)")
    print(f"Final K: {final_k}")
    print(f"CE Analysis Ranges: {ce_analysis_ranges}")
    print(f"{'='*80}")
    
    # Initialize components
    print("🔧 Initializing retrievers and cross-encoder...")
    bm25_retriever = BM25Retriever(dataset_name=dataset_name)
    semantic_retriever = SemanticRetriever(dataset_name=dataset_name, index_type="IVFPQ")
    
    try:
        cross_encoder_evaluator = CrossEncoderEvaluator(
            nvidia_api_key=None,
            use_nvidia=False,
            use_minilm=True
        )
        print("✅ Cross-encoder ready (MiniLM)")
    except Exception as e:
        print(f"❌ Cross-encoder failed: {e}")
        return {"error": str(e)}
    
    # Results storage
    analysis_results = {
        "dataset": dataset_name,
        "total_queries": len(queries),
        "component_k": component_k,
        "final_k": final_k,
        "query_results": {},
        "aggregate_stats": {}
    }
    
    overlap_in_fullce_stats = {range_k: [] for range_k in ce_analysis_ranges}
    consensus_overlap_counts = []
    total_unique_chunks_counts = []
    processing_times = {"consensus": [], "fullce": []}
    
    for i, query in enumerate(queries, 1):
        print(f"\n📊 Query {i}/{len(queries)}: '{query}'")
        
        # CONSENSUS APPROACH: Full pipeline timing
        consensus_start_time = time.time()
        
        # Step 1: Get component results
        print("  🔍 Getting BM25 and Semantic results...")
        bm25_results = bm25_retriever.search(query, top_k=component_k)
        semantic_results = semantic_retriever.search(query, top_k=component_k)
        
        print(f"    BM25: {len(bm25_results)} results")
        print(f"    Semantic: {len(semantic_results)} results")
        
        # Step 2: Find overlaps (consensus approach)
        bm25_chunks = {result["chunk_id"]: result for result in bm25_results}
        semantic_chunks = {result["chunk_id"]: result for result in semantic_results}
        
        overlap_chunk_ids = set(bm25_chunks.keys()) & set(semantic_chunks.keys())
        consensus_overlap_count = len(overlap_chunk_ids)
        consensus_overlap_counts.append(consensus_overlap_count)
        
        # Create overlap results
        overlap_results = []
        for chunk_id in overlap_chunk_ids:
            bm25_result = bm25_chunks[chunk_id]
            semantic_result = semantic_chunks[chunk_id]
            
            merged_result = bm25_result.copy()
            merged_result.update({
                "bm25_score": bm25_result.get("score", 0),
                "semantic_score": semantic_result.get("score", 0),
                "consensus_score": (bm25_result.get("score", 0) + semantic_result.get("score", 0)) / 2,
                "source": "overlap"
            })
            overlap_results.append(merged_result)
        
        # Step 3: Get non-consensus chunks and rank with CE (if we need more than just overlap)
        all_chunk_ids = set(bm25_chunks.keys()) | set(semantic_chunks.keys())
        non_consensus_chunk_ids = all_chunk_ids - overlap_chunk_ids
        
        # Create non-consensus results
        non_consensus_results = []
        for chunk_id in non_consensus_chunk_ids:
            if chunk_id in bm25_chunks:
                result = bm25_chunks[chunk_id].copy()
                result.update({"source": "bm25_only"})
            else:
                result = semantic_chunks[chunk_id].copy()
                result.update({"source": "semantic_only"})
            non_consensus_results.append(result)
        
        # Rank non-consensus with CE (this is what consensus approach would do)
        if non_consensus_results and len(overlap_results) < final_k:
            scored_non_consensus = cross_encoder_evaluator.score_all_results(query, non_consensus_results)
            # Sort by CE score
            for result in scored_non_consensus:
                if "minilm_ce_score" in result:
                    result["ranking_score"] = result["minilm_ce_score"]
                else:
                    result["ranking_score"] = result.get("score", 0)
            scored_non_consensus.sort(key=lambda x: x["ranking_score"], reverse=True)
        
        # Total consensus approach time (BM25 + Semantic + overlap finding + CE for non-consensus)
        consensus_time = time.time() - consensus_start_time
        processing_times["consensus"].append(consensus_time)
        
        print(f"    ✅ Found {consensus_overlap_count} overlap chunks")
        
        # FULL CE APPROACH: Full pipeline timing (would start from scratch)
        fullce_start_time = time.time()
        
        # Note: In real scenario, Full CE would re-do BM25 + Semantic, but for comparison
        # we reuse the results since we already have them (makes comparison fair)
        
        # Step 3: Full CE approach - combine all unique chunks
        all_chunk_ids = set(bm25_chunks.keys()) | set(semantic_chunks.keys())
        total_unique_chunks = len(all_chunk_ids)
        total_unique_chunks_counts.append(total_unique_chunks)
        
        # Create combined results (all unique chunks)
        all_combined_results = []
        for chunk_id in all_chunk_ids:
            if chunk_id in bm25_chunks and chunk_id in semantic_chunks:
                # In both - use merged version
                result = bm25_chunks[chunk_id].copy()
                result.update({
                    "bm25_score": bm25_chunks[chunk_id].get("score", 0),
                    "semantic_score": semantic_chunks[chunk_id].get("score", 0),
                    "source": "both"
                })
            elif chunk_id in bm25_chunks:
                # BM25 only
                result = bm25_chunks[chunk_id].copy()
                result.update({"source": "bm25_only", "semantic_score": 0})
            else:
                # Semantic only
                result = semantic_chunks[chunk_id].copy()
                result.update({"source": "semantic_only", "bm25_score": 0})
            
            all_combined_results.append(result)
        
        print(f"    📊 Total unique chunks: {total_unique_chunks}")
        
        # Step 4: Rank ALL chunks with Cross-Encoder
        print("  🧠 Ranking all chunks with Cross-Encoder...")
        fullce_ranked_results = cross_encoder_evaluator.score_all_results(query, all_combined_results)
        
        # Sort by MiniLM CE score
        for result in fullce_ranked_results:
            if "minilm_ce_score" in result:
                result["ranking_score"] = result["minilm_ce_score"]
            else:
                result["ranking_score"] = result.get("score", 0)
        
        fullce_ranked_results.sort(key=lambda x: x["ranking_score"], reverse=True)
        
        # Total full CE approach time
        fullce_time = time.time() - fullce_start_time
        processing_times["fullce"].append(fullce_time)
        
        print(f"    ✅ Ranked {len(fullce_ranked_results)} chunks with CE")
        
        # Step 5: Analyze overlap chunks in full CE ranking
        fullce_chunk_ids = [r["chunk_id"] for r in fullce_ranked_results]
        
        overlap_positions = []
        for chunk_id in overlap_chunk_ids:
            if chunk_id in fullce_chunk_ids:
                position = fullce_chunk_ids.index(chunk_id) + 1  # 1-indexed
                overlap_positions.append(position)
        
        # Calculate percentages for different ranges
        query_overlap_stats = {}
        for range_k in ce_analysis_ranges:
            overlap_in_topk = sum(1 for pos in overlap_positions if pos <= range_k)
            percentage = (overlap_in_topk / consensus_overlap_count * 100) if consensus_overlap_count > 0 else 0
            query_overlap_stats[range_k] = {
                "overlap_in_topk": overlap_in_topk,
                "total_overlap": consensus_overlap_count,
                "percentage": percentage
            }
            overlap_in_fullce_stats[range_k].append(percentage)
        
        # Store query results
        analysis_results["query_results"][query] = {
            "consensus_overlap_count": consensus_overlap_count,
            "total_unique_chunks": total_unique_chunks,
            "overlap_in_fullce": query_overlap_stats,
            "processing_time": {
                "consensus": consensus_time,
                "fullce": fullce_time
            }
        }
        
        # Print query summary
        print(f"  📈 Query Results:")
        print(f"    Overlap chunks: {consensus_overlap_count}")
        print(f"    Total unique: {total_unique_chunks}")
        for range_k in ce_analysis_ranges:
            stats = query_overlap_stats[range_k]
            print(f"    Overlap in CE top-{range_k}: {stats['overlap_in_topk']}/{stats['total_overlap']} ({stats['percentage']:.1f}%)")
    
    # Step 6: Calculate aggregate statistics
    print(f"\n📊 AGGREGATE ANALYSIS:")
    print(f"{'='*50}")
    
    avg_consensus_overlap = sum(consensus_overlap_counts) / len(consensus_overlap_counts)
    avg_total_unique = sum(total_unique_chunks_counts) / len(total_unique_chunks_counts)
    avg_consensus_time = sum(processing_times["consensus"]) / len(processing_times["consensus"])
    avg_fullce_time = sum(processing_times["fullce"]) / len(processing_times["fullce"])
    
    print(f"Average overlap chunks per query: {avg_consensus_overlap:.1f}")
    print(f"Average total unique chunks per query: {avg_total_unique:.1f}")
    print(f"Average query time - Consensus approach: {avg_consensus_time:.3f}s")
    print(f"Average query time - Full CE approach: {avg_fullce_time:.3f}s")
    
    # Realistic time comparison
    time_difference = avg_fullce_time - avg_consensus_time
    if avg_consensus_time > 0.01:  # If consensus time is measurable (>10ms)
        time_factor = avg_fullce_time / avg_consensus_time
        print(f"Time difference: {time_difference:.3f}s ({time_factor:.1f}x slower)")
    else:
        print(f"Time difference: {time_difference:.3f}s")
    
    print(f"\n🎯 OVERLAP RECOVERY IN FULL CE RANKING:")
    aggregate_overlap_stats = {}
    for range_k in ce_analysis_ranges:
        avg_percentage = sum(overlap_in_fullce_stats[range_k]) / len(overlap_in_fullce_stats[range_k])
        min_percentage = min(overlap_in_fullce_stats[range_k])
        max_percentage = max(overlap_in_fullce_stats[range_k])
        
        aggregate_overlap_stats[range_k] = {
            "avg_percentage": avg_percentage,
            "min_percentage": min_percentage,
            "max_percentage": max_percentage
        }
        
        print(f"  Top-{range_k}: {avg_percentage:.1f}% avg ({min_percentage:.1f}%-{max_percentage:.1f}% range)")
    
    analysis_results["aggregate_stats"] = {
        "avg_consensus_overlap": avg_consensus_overlap,
        "avg_total_unique": avg_total_unique,
        "avg_processing_time": {
            "consensus": avg_consensus_time,
            "fullce": avg_fullce_time,
            "difference": avg_fullce_time - avg_consensus_time
        },
        "overlap_recovery": aggregate_overlap_stats
    }
    
    # Step 7: Recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    print(f"{'='*50}")
    
    # Analyze if overlap approach is worth it
    top100_recovery = aggregate_overlap_stats.get(100, {}).get("avg_percentage", 0)
    top50_recovery = aggregate_overlap_stats.get(50, {}).get("avg_percentage", 0)
    top30_recovery = aggregate_overlap_stats.get(30, {}).get("avg_percentage", 0)
    
    if top30_recovery > 80:
        print("✅ HIGH overlap recovery in top-30 CE ranking")
        print("   → Overlap approach may be less critical")
        print("   → Consider full CE ranking for better precision")
    elif top50_recovery > 70:
        print("⚠️  MODERATE overlap recovery in top-50 CE ranking")
        print("   → Overlap approach provides some benefit")
        print("   → Consider hybrid: overlap + more CE ranking")
    else:
        print("🎯 LOW overlap recovery in CE ranking")
        print("   → Overlap approach is valuable!")
        print("   → Keep consensus-first strategy")
    
    # Realistic performance assessment
    if avg_fullce_time > 1.0:
        print(f"⏱️  Full CE approach: {avg_fullce_time:.2f}s vs Consensus: {avg_consensus_time:.2f}s")
        print("   → Performance cost is significant")
    elif avg_fullce_time > 0.5:
        print(f"⏱️  Full CE approach: {avg_fullce_time:.2f}s vs Consensus: {avg_consensus_time:.2f}s")
        print("   → Performance cost is moderate")
    else:
        print(f"⏱️  Full CE approach: {avg_fullce_time:.2f}s vs Consensus: {avg_consensus_time:.2f}s")
        print("   → Performance cost is manageable")
    
    return analysis_results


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
    print(f"  CE Analysis Ranges: {config['ce_analysis_ranges']}")
    print(f"{'='*80}")
    
    all_results = {}
    
    for dataset_name in config['datasets']:
        if dataset_name not in ALL_DATASETS:
            print(f"❌ Dataset '{dataset_name}' not available. Skipping...")
            continue
            
        print(f"\n🔍 ANALYZING DATASET: {dataset_name.upper()}")
        print(f"{'='*60}")
        
        # Select queries
        queries_to_use = config['queries'][:config['max_queries']]
        
        # Run overlap vs full CE analysis
        try:
            analysis_result = analyze_overlap_vs_fullce(
                dataset_name=dataset_name,
                queries=queries_to_use,
                component_k=config['component_k'],
                final_k=config['top_k'],
                ce_analysis_ranges=config['ce_analysis_ranges']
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
            if "aggregate_stats" in results:
                stats = results["aggregate_stats"]
                print(f"\n📁 {dataset_name.upper()}:")
                print(f"  Avg overlap chunks: {stats['avg_consensus_overlap']:.1f}")
                print(f"  Avg unique chunks: {stats['avg_total_unique']:.1f}")
                
                recovery_stats = stats.get("overlap_recovery", {})
                for range_k in config['ce_analysis_ranges']:
                    if range_k in recovery_stats:
                        avg_pct = recovery_stats[range_k]["avg_percentage"]
                        print(f"  Overlap in CE top-{range_k}: {avg_pct:.1f}%")
    
    return all_results


def setup_argument_parser():
    """Setup command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Advanced ConsensusRetriever Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
                 epilog="""
🎯 KEY ANALYSIS: Overlap vs Full Cross-Encoder
This tool answers: "Should we prioritize overlap chunks, or just rank everything with CE?"

🚀 Examples:
  # Quick default test (basic + quick analysis)
  python test_consensus_retriever.py
  
  # Full overlap vs CE analysis on multiple datasets  
  python test_consensus_retriever.py --analysis --datasets scidocs fiqa trec-covid --max-queries 10
  
  # Custom analysis configuration
  python test_consensus_retriever.py --analysis --top-k 50 --component-k 150 --ce-ranges 10 20 50
  
  # Basic functionality tests only
  python test_consensus_retriever.py --basic-test --datasets scidocs --query "machine learning"

📊 What the analysis shows:
  - How many overlap chunks appear in top-K of full CE ranking?
  - Is overlap-first approach better than full CE ranking?
  - Processing time comparison
  - Cross-dataset performance comparison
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
        '--ce-ranges', 
        nargs='+', 
        type=int, 
        default=[10, 30, 50, 100],
        help='CE analysis ranges (default: 10 30 50 100)'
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
            'queries': DEFAULT_CONFIG['queries'],
            'max_queries': args.max_queries,
            'top_k': args.top_k,
            'component_k': args.component_k,
            'ce_analysis_ranges': args.ce_ranges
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
        
        # Quick analysis
        print(f"\n3️⃣  OVERLAP vs FULL CE ANALYSIS (Quick)")
        config = {
            'datasets': [dataset_name],
            'queries': DEFAULT_CONFIG['queries'][:3],  # Quick test with 3 queries
            'max_queries': 3,
            'top_k': 50,
            'component_k': 100,
            'ce_analysis_ranges': [10, 30, 50]
        }
        
        run_comprehensive_analysis(config)
        
        print(f"\n🎉 ALL TESTS COMPLETED!")
        print(f"\n💡 For full analysis, use: python {sys.argv[0]} --analysis")


if __name__ == "__main__":
    main() 