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
    'component_k': 100,
    'ce_analysis_ranges': [10, 30, 50, 100]
}


def analyze_overlap_vs_fullce(dataset_name: str, 
                            max_queries: int = 200,
                            component_k: int = 100,
                            final_k: int = 100,
                            ce_analysis_ranges: List[int] = [10, 30, 50, 100]) -> Dict[str, Any]:
    """
    CORE ANALYSIS: Overlap-first vs Full Cross-Encoder approach.
    
    Answers: "How many overlap chunks would appear in top-K if we just ranked everything with CE?"
    
    Key insight: Should we prioritize overlap chunks, or just rank all with cross-encoder?
    """
    print(f"\n{'='*80}")
    print(f"🔬 OVERLAP vs FULL CROSS-ENCODER ANALYSIS")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"Max queries: {max_queries}")
    print(f"Component K: {component_k} (BM25 + LanceDB Semantic each)")
    print(f"Final K: {final_k}")
    print(f"CE Analysis Ranges: {ce_analysis_ranges}")
    print(f"{'='*80}")
    
    # Load dataset data 
    print("📂 Loading dataset...")
    data_loader = BEIRDataLoader()
    try:
        # Use dev split for MSMARCO (has more queries than test), test split for others
        split = "dev" if dataset_name == "msmarco" else "test"
        corpus, queries, qrels = data_loader.load_dataset(dataset_name, split=split)
        print(f"✅ Loaded {dataset_name}: {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels (split: {split})")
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
    
    # Initialize components
    print("🔧 Initializing retrievers...")
    try:
        bm25_retriever = BM25Retriever(dataset_name=dataset_name)
        semantic_retriever = SemanticRetriever(dataset_name=dataset_name, index_type="LanceDB")
        cross_encoder_evaluator = CrossEncoderEvaluator(
            nvidia_api_key=None,
            use_nvidia=False,
            use_minilm=True
        )
        print("✅ All components initialized")
    except Exception as e:
        print(f"❌ Component initialization failed: {e}")
        return {"error": str(e)}
    
    # Process queries and collect analysis data
    print(f"\n🔍 Processing {len(eval_queries)} queries...")
    
    consensus_query_times = []
    overlap_counts = []
    total_unique_chunks_counts = []
    overlap_recovery_stats = {k: [] for k in ce_analysis_ranges}
    
    consensus_results_all = {}
    
    for i, (query_id, query_text) in enumerate(eval_queries.items(), 1):
        if i % 50 == 0 or i <= 10:
            print(f"  📊 Query {i}/{len(eval_queries)}: '{query_text[:50]}...'")
        
        # Step 1: Get BM25 and Semantic results
        bm25_results = bm25_retriever.search(query_text, top_k=component_k)
        semantic_results = semantic_retriever.search(query_text, top_k=component_k)
        
        # Step 2: Consensus Approach (TIMED - only the overlap finding + ranking)
        start_time = time.time()
        
        # Find overlap chunks (consensus)
        bm25_chunks = {result["chunk_id"]: result for result in bm25_results}
        semantic_chunks = {result["chunk_id"]: result for result in semantic_results}
        overlap_chunk_ids = set(bm25_chunks.keys()) & set(semantic_chunks.keys())
        overlap_count = len(overlap_chunk_ids)
        
        # Create consensus results (overlap first, then fill rest)
        consensus_chunks = []
        
        # Add overlap chunks first
        for chunk_id in overlap_chunk_ids:
            chunk = bm25_chunks[chunk_id].copy()
            chunk["source"] = "consensus"
            chunk["bm25_score"] = bm25_chunks[chunk_id].get("score", 0)
            chunk["semantic_score"] = semantic_chunks[chunk_id].get("score", 0)
            consensus_chunks.append(chunk)
        
        # Add non-overlap chunks (just collect, don't CE rank yet for timing)
        non_overlap_chunks = []
        all_chunk_ids = set(bm25_chunks.keys()) | set(semantic_chunks.keys())
        non_overlap_ids = all_chunk_ids - overlap_chunk_ids
        
        for chunk_id in non_overlap_ids:
            if chunk_id in bm25_chunks:
                chunk = bm25_chunks[chunk_id].copy()
                chunk["source"] = "bm25_only"
            else:
                chunk = semantic_chunks[chunk_id].copy()
                chunk["source"] = "semantic_only"
            non_overlap_chunks.append(chunk)
        
        # NOW time ends here for "consensus approach" - just the finding and organizing
        consensus_time = time.time() - start_time
        consensus_query_times.append(consensus_time)
        
        # Complete the consensus approach (CE rank non-overlap chunks and combine)
        if non_overlap_chunks:
            # Cross-encoder rank the non-overlap chunks
            ce_ranked_non_overlap = cross_encoder_evaluator.score_all_results(query_text, non_overlap_chunks)
            ce_ranked_non_overlap.sort(key=lambda x: x.get("minilm_ce_score", 0), reverse=True)
        else:
            ce_ranked_non_overlap = []
        
        # Combine: overlap first + top CE non-overlap to reach final_k
        final_consensus_results = consensus_chunks.copy()
        needed = final_k - len(consensus_chunks)
        if needed > 0:
            final_consensus_results.extend(ce_ranked_non_overlap[:needed])
        
        consensus_results_all[query_id] = final_consensus_results[:final_k]
        
        # Step 3: Full CE Analysis (NOT TIMED - this is just for comparison)
        # Combine ALL unique chunks and rank with CE
        all_unique_chunks = []
        for chunk_id in all_chunk_ids:
            if chunk_id in bm25_chunks and chunk_id in semantic_chunks:
                # In both - use merged version
                chunk = bm25_chunks[chunk_id].copy()
                chunk.update({
                    "bm25_score": bm25_chunks[chunk_id].get("score", 0),
                    "semantic_score": semantic_chunks[chunk_id].get("score", 0),
                    "source": "both"
                })
            elif chunk_id in bm25_chunks:
                chunk = bm25_chunks[chunk_id].copy()
                chunk["source"] = "bm25_only"
            else:
                chunk = semantic_chunks[chunk_id].copy()
                chunk["source"] = "semantic_only"
            all_unique_chunks.append(chunk)
        
        # Rank ALL chunks with cross-encoder
        all_ce_ranked = cross_encoder_evaluator.score_all_results(query_text, all_unique_chunks)
        all_ce_ranked.sort(key=lambda x: x.get("minilm_ce_score", 0), reverse=True)
        
        # Analyze overlap recovery in different CE top-K ranges
        overlap_chunk_ids_set = set(overlap_chunk_ids)
        for k in ce_analysis_ranges:
            if k <= len(all_ce_ranked):
                top_k_ce_chunk_ids = {chunk["chunk_id"] for chunk in all_ce_ranked[:k]}
                recovered_overlap = len(overlap_chunk_ids_set & top_k_ce_chunk_ids)
                recovery_percentage = (recovered_overlap / len(overlap_chunk_ids_set)) * 100 if overlap_chunk_ids_set else 0
                overlap_recovery_stats[k].append(recovery_percentage)
        
        # Store stats
        overlap_counts.append(overlap_count)
        total_unique_chunks_counts.append(len(all_unique_chunks))
        
        if i % 50 == 0 or i <= 10:
            print(f"    ⏱️  Consensus time: {consensus_time:.3f}s | Overlap: {overlap_count} | Total unique: {len(all_unique_chunks)}")
    
    # Calculate statistics
    avg_consensus_time = sum(consensus_query_times) / len(consensus_query_times)
    avg_overlap = sum(overlap_counts) / len(overlap_counts)
    avg_total_unique = sum(total_unique_chunks_counts) / len(total_unique_chunks_counts)
    
    print(f"\n📊 ANALYSIS RESULTS:")
    print(f"{'='*50}")
    print(f"Average overlap chunks per query: {avg_overlap:.1f}")
    print(f"Average total unique chunks per query: {avg_total_unique:.1f}")
    print(f"Average consensus processing time: {avg_consensus_time:.3f}s")
    
    # Show overlap recovery analysis
    print(f"\n🎯 OVERLAP RECOVERY IN FULL CE RANKING:")
    print(f"{'='*50}")
    for k in ce_analysis_ranges:
        if overlap_recovery_stats[k]:
            avg_recovery = sum(overlap_recovery_stats[k]) / len(overlap_recovery_stats[k])
            print(f"Top-{k:>3}: {avg_recovery:>5.1f}% → Only ~{avg_recovery * avg_overlap / 100:.0f} of {avg_overlap:.0f} overlap chunks in CE top-{k}")
    
    # Performance assessment
    print(f"\n💡 KEY INSIGHTS:")
    print(f"{'='*50}")
    total_query_time = sum(consensus_query_times)
    queries_per_second = len(consensus_query_times) / total_query_time if total_query_time > 0 else 0
    print(f"Consensus approach: {avg_consensus_time:.3f}s avg per query ({total_query_time:.2f}s total, {queries_per_second:.1f} queries/sec)")
    print(f"Overlap prioritization value:")
    for k in [10, 50, 100]:
        if k in overlap_recovery_stats and overlap_recovery_stats[k]:
            avg_recovery = sum(overlap_recovery_stats[k]) / len(overlap_recovery_stats[k])
            if avg_recovery < 70:
                print(f"  Top-{k}: {avg_recovery:.1f}% recovery → Overlap prioritization IS valuable!")
            else:
                print(f"  Top-{k}: {avg_recovery:.1f}% recovery → Could skip overlap, use full CE")
    
    # Calculate IR metrics for consensus approach
    print(f"\n📈 CONSENSUS APPROACH IR METRICS:")
    from src.evaluation.metrics import IRMetrics
    metrics = IRMetrics.compute_all_metrics(qrels, consensus_results_all, k_values=[final_k])
    
    print(f"Recall@{final_k}:    {metrics.get(f'Recall@{final_k}', 0):.4f}")
    print(f"nDCG@{final_k}:      {metrics.get(f'NDCG@{final_k}', 0):.4f}")
    print(f"Precision@{final_k}: {metrics.get(f'Precision@{final_k}', 0):.4f}")
    print(f"MRR@{final_k}:       {metrics.get(f'MRR@{final_k}', 0):.4f}")
    
    return {
        "dataset": dataset_name,
        "queries_processed": len(eval_queries),
        "component_k": component_k,
        "final_k": final_k,
        "timing": {
            "avg_consensus_time": avg_consensus_time,
            "total_time": total_query_time,
            "queries_per_second": len(consensus_query_times) / total_query_time,
            "individual_times": consensus_query_times
        },
        "overlap_analysis": {
            "avg_overlap": avg_overlap,
            "avg_total_unique": avg_total_unique,
            "overlap_recovery": {str(k): sum(overlap_recovery_stats[k]) / len(overlap_recovery_stats[k]) 
                               if overlap_recovery_stats[k] else 0 
                               for k in ce_analysis_ranges}
        },
        "ir_metrics": {
            f"recall_{final_k}": metrics.get(f'Recall@{final_k}', 0),
            f"ndcg_{final_k}": metrics.get(f'NDCG@{final_k}', 0),
            f"precision_{final_k}": metrics.get(f'Precision@{final_k}', 0),
            f"mrr_{final_k}": metrics.get(f'MRR@{final_k}', 0)
        }
    }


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
            index_type="LanceDB"  # Use LanceDB vector indexing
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


def compare_rrf_k_values(dataset_name: str = "scidocs", 
                       max_queries: int = 100,
                       top_k: int = 100,
                       k_values: List[int] = [10, 30, 60, 120, 150, 180]) -> Dict[str, Any]:
    """
    Compare RRF performance with different k values to analyze overlap reward.
    
    Args:
        dataset_name: Dataset to test on
        max_queries: Maximum queries to evaluate 
        top_k: Number of results to retrieve
        k_values: Different k values to test
        
    Returns:
        Performance comparison results
    """
    print(f"\n{'='*80}")
    print(f"🔬 RRF K-VALUE COMPARISON (Overlap Reward Analysis)")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"Max queries: {max_queries}")
    print(f"Top-K: {top_k}")
    print(f"K values: {k_values}")
    print(f"{'='*80}")
    
    # Load dataset data 
    print("📂 Loading dataset...")
    data_loader = BEIRDataLoader()
    try:
        # Use dev split for MSMARCO (has more queries than test), test split for others
        split = "dev" if dataset_name == "msmarco" else "test"
        corpus, queries, qrels = data_loader.load_dataset(dataset_name, split=split)
        print(f"✅ Loaded {dataset_name}: {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels (split: {split})")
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
    
    # Initialize RRF retrievers with different k values
    print("🔧 Initializing RRF retrievers with different k values...")
    retrievers = {}
    
    for k in k_values:
        try:
            from src.retrieval.fusion_retriever import RRFRetriever
            retrievers[f"rrf_k{k}"] = RRFRetriever(
                dataset_name=dataset_name,
                rrf_alpha=k,
                index_type="LanceDB"
            )
            print(f"✅ RRF k={k} retriever initialized")
        except Exception as e:
            print(f"❌ RRF k={k} init failed: {e}")
            
    if not retrievers:
        print("❌ No RRF retrievers initialized")
        return {"error": "No retrievers initialized"}
    
    # Run comparison
    print(f"\n🔍 Running RRF k-value comparison on {len(eval_queries)} queries...")
    
    results = {}
    timing_stats = {}
    overlap_stats = {}
    
    for method_name, retriever in retrievers.items():
        print(f"\n📊 Testing {method_name}...")
        
        method_results = {}
        query_times = []
        overlap_counts = []
        total_unique_counts = []
        
        # Process queries and time each one
        for i, (query_id, query_text) in enumerate(eval_queries.items(), 1):
            if i % 50 == 0 or i <= 5:
                print(f"  Query {i}/{len(eval_queries)}: {method_name}")
            
            # Time the query
            start_time = time.time()
            try:
                query_results = retriever.search(query_text, top_k=top_k)
                query_time = time.time() - start_time
                query_times.append(query_time)
                method_results[query_id] = query_results
                
                # Analyze overlap for this query
                component_results = retriever.get_component_results(query_text, top_k=200)  # Get more for analysis
                bm25_chunk_ids = {r["chunk_id"] for r in component_results["bm25"]}
                semantic_chunk_ids = {r["chunk_id"] for r in component_results["semantic"]}
                overlap_chunk_ids = bm25_chunk_ids & semantic_chunk_ids
                total_unique = len(bm25_chunk_ids | semantic_chunk_ids)
                
                overlap_counts.append(len(overlap_chunk_ids))
                total_unique_counts.append(total_unique)
                
            except Exception as e:
                print(f"    ❌ Query failed: {e}")
                query_time = 0
                query_times.append(query_time)
                method_results[query_id] = []
                overlap_counts.append(0)
                total_unique_counts.append(0)
        
        results[method_name] = method_results
        
        # Calculate timing statistics
        total_time = sum(query_times)
        avg_time_per_query = total_time / len(query_times) if query_times else 0
        queries_per_second = len(query_times) / total_time if total_time > 0 else 0
        
        timing_stats[method_name] = {
            "total_time": total_time,
            "avg_time_per_query": avg_time_per_query,
            "queries_per_second": queries_per_second,
            "individual_times": query_times
        }
        
        # Calculate overlap statistics
        avg_overlap = sum(overlap_counts) / len(overlap_counts) if overlap_counts else 0
        avg_total_unique = sum(total_unique_counts) / len(total_unique_counts) if total_unique_counts else 0
        overlap_percentage = (avg_overlap / avg_total_unique * 100) if avg_total_unique > 0 else 0
        
        overlap_stats[method_name] = {
            "avg_overlap": avg_overlap,
            "avg_total_unique": avg_total_unique,
            "overlap_percentage": overlap_percentage,
            "overlap_counts": overlap_counts,
            "total_unique_counts": total_unique_counts
        }
        
        k_value = int(method_name.split('k')[1])
        print(f"  ✅ {method_name}: {avg_time_per_query:.3f}s/query, {queries_per_second:.1f} q/s")
        print(f"     Avg overlap: {avg_overlap:.1f} chunks ({overlap_percentage:.1f}% of unique)")
    
    # Calculate IR metrics for each method
    print(f"\n📈 Calculating IR metrics...")
    
    ir_metrics = {}
    k_values_for_metrics = [top_k]  # Focus on the target top_k
    
    for method_name, method_results in results.items():
        if method_results:
            from src.evaluation.metrics import IRMetrics
            metrics = IRMetrics.compute_all_metrics(qrels, method_results, k_values=k_values_for_metrics)
            ir_metrics[method_name] = metrics
            print(f"  ✅ {method_name} metrics calculated")
    
    # Display comparison table
    print(f"\n📊 RRF K-VALUE COMPARISON TABLE")
    print(f"{'='*120}")
    
    # Table headers
    headers = ["K Value", f"Recall@{top_k}", f"nDCG@{top_k}", f"Precision@{top_k}", f"MRR@{top_k}", "Avg Time (ms)", "Avg Overlap", "Overlap %"]
    col_widths = [8, 12, 12, 15, 12, 12, 11, 10]
    
    # Print header
    header_line = "  ".join(f"{header:<{width}}" for header, width in zip(headers, col_widths))
    print(header_line)
    print("-" * len(header_line))
    
    # Print data for each k value
    for k in k_values:
        method_name = f"rrf_k{k}"
        if method_name in results:
            metrics = ir_metrics.get(method_name, {})
            timing = timing_stats.get(method_name, {})
            overlap = overlap_stats.get(method_name, {})
            
            row_data = [
                f"k={k}",
                f"{metrics.get(f'Recall@{top_k}', 0):.4f}",
                f"{metrics.get(f'NDCG@{top_k}', 0):.4f}",
                f"{metrics.get(f'Precision@{top_k}', 0):.4f}",
                f"{metrics.get(f'MRR@{top_k}', 0):.4f}",
                f"{timing.get('avg_time_per_query', 0) * 1000:.1f}",
                f"{overlap.get('avg_overlap', 0):.1f}",
                f"{overlap.get('overlap_percentage', 0):.1f}%"
            ]
            
            row_line = "  ".join(f"{data:<{width}}" for data, width in zip(row_data, col_widths))
            print(row_line)
    
    # Analysis insights
    print(f"\n💡 RRF K-VALUE INSIGHTS")
    print(f"{'='*60}")
    
    # Find best performers for each metric
    if ir_metrics:
        for metric in [f"Recall@{top_k}", f"NDCG@{top_k}", f"Precision@{top_k}", f"MRR@{top_k}"]:
            method_scores = [(name, metrics.get(metric, 0)) for name, metrics in ir_metrics.items()]
            method_scores.sort(key=lambda x: x[1], reverse=True)
            
            if method_scores:
                best_method, best_score = method_scores[0]
                k_val = best_method.split('k')[1]
                print(f"🏆 Best {metric}: k={k_val} ({best_score:.4f})")
    
    # Show overlap reward effect
    print(f"\n🔗 OVERLAP REWARD ANALYSIS:")
    overlap_by_k = [(k, overlap_stats.get(f"rrf_k{k}", {}).get("avg_overlap", 0)) for k in k_values if f"rrf_k{k}" in overlap_stats]
    if overlap_by_k:
        print(f"Lower k = higher overlap reward:")
        for k, avg_overlap in overlap_by_k:
            reward_level = "Very High" if k <= 20 else "High" if k <= 40 else "Medium" if k <= 80 else "Low" if k <= 120 else "Very Low"
            print(f"  k={k:3d}: {avg_overlap:.1f} avg overlap chunks ({reward_level} reward)")
    
    # Timing comparison
    if timing_stats:
        fastest_k = min(k_values, key=lambda k: timing_stats.get(f"rrf_k{k}", {}).get("avg_time_per_query", float('inf')))
        slowest_k = max(k_values, key=lambda k: timing_stats.get(f"rrf_k{k}", {}).get("avg_time_per_query", 0))
        print(f"\n⚡ TIMING:")
        print(f"Fastest: k={fastest_k} ({timing_stats.get(f'rrf_k{fastest_k}', {}).get('avg_time_per_query', 0)*1000:.1f}ms/query)")
        print(f"Slowest: k={slowest_k} ({timing_stats.get(f'rrf_k{slowest_k}', {}).get('avg_time_per_query', 0)*1000:.1f}ms/query)")
    
    print(f"\n🎯 RECOMMENDATION:")
    print(f"• Lower k values (10-30) give higher reward to overlapping chunks")
    print(f"• Higher k values (120-180) treat all ranks more equally")
    print(f"• Choose k based on whether you trust overlap as a quality signal")
    
    return {
        "dataset": dataset_name,
        "queries_processed": len(eval_queries),
        "top_k": top_k,
        "k_values_tested": k_values,
        "timing_stats": timing_stats,
        "overlap_stats": overlap_stats,
        "ir_metrics": ir_metrics,
        "results": results
    }


def compare_retrieval_methods(dataset_name: str = "scidocs", 
                            max_queries: int = 100,
                            top_k: int = 100) -> Dict[str, Any]:
    """
    Compare consensus/overlap method against other advanced retrievers.
    
    Compares:
    - Consensus (overlap prioritization)
    - Semantic + Reranked  
    - RRF + Reranked
    - CE Score Fusion
    
    Returns performance metrics and timing for each method.
    """
    print(f"\n{'='*80}")
    print(f"🚀 RETRIEVAL METHODS COMPARISON")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"Max queries: {max_queries}")
    print(f"Top-K: {top_k}")
    print(f"{'='*80}")
    
    # Load dataset data 
    print("📂 Loading dataset...")
    data_loader = BEIRDataLoader()
    try:
        # Use dev split for MSMARCO (has more queries than test), test split for others
        split = "dev" if dataset_name == "msmarco" else "test"
        corpus, queries, qrels = data_loader.load_dataset(dataset_name, split=split)
        print(f"✅ Loaded {dataset_name}: {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels (split: {split})")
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
    
    # Initialize cross-encoder evaluator (only for methods that need it)
    print("🔧 Initializing cross-encoder evaluator...")
    try:
        cross_encoder_evaluator = CrossEncoderEvaluator(
            nvidia_api_key=None,
            use_nvidia=False,
            use_minilm=True
        )
        print("✅ Cross-encoder evaluator ready")
    except Exception as e:
        print(f"❌ Cross-encoder init failed: {e}")
        return {"error": f"Cross-encoder initialization failed: {e}"}
    
    # Initialize all retrievers
    print("🔧 Initializing retrievers...")
    retrievers = {}
    
    try:
        # 1. Consensus (overlap prioritization) - HAS cross-encoder (improves non-consensus ranking)
        retrievers["consensus"] = ConsensusRetriever(
            dataset_name=dataset_name,
            cross_encoder_evaluator=cross_encoder_evaluator,
            index_type="LanceDB"
        )
        print("✅ Consensus retriever initialized (CE enabled for non-consensus ranking)")
        
        # 2. Semantic + Reranked - HAS cross-encoder (that's the point)
        from src.retrieval.reranked_retriever import RerankedRetriever
        from src.retrieval.semantic_retriever import SemanticRetriever
        base_semantic = SemanticRetriever(dataset_name=dataset_name, index_type="LanceDB")
        retrievers["semantic_reranked"] = RerankedRetriever(
            base_retriever=base_semantic,
            cross_encoder_evaluator=cross_encoder_evaluator,
            ce_model="minilm"
        )
        print("✅ Semantic + Reranked retriever initialized (CE enabled)")
        
        # 3. RRF + Reranked - HAS cross-encoder (that's the point)
        from src.retrieval.fusion_retriever import RRFRetriever
        base_rrf = RRFRetriever(dataset_name=dataset_name, index_type="LanceDB")
        retrievers["rrf_reranked"] = RerankedRetriever(
            base_retriever=base_rrf,
            cross_encoder_evaluator=cross_encoder_evaluator,
            ce_model="minilm"
        )
        print("✅ RRF + Reranked retriever initialized (CE enabled)")
        
        # 4. CE Score Fusion - HAS cross-encoder (that's the point)
        from src.retrieval.ce_score_fusion_retriever import CEScoreFusionRetriever
        retrievers["ce_score_fusion"] = CEScoreFusionRetriever(
            dataset_name=dataset_name,
            cross_encoder_evaluator=cross_encoder_evaluator,
            bm25_k=100,
            semantic_k=100,
            index_type="LanceDB"
        )
        print("✅ CE Score Fusion retriever initialized (CE enabled)")
        
    except Exception as e:
        print(f"❌ Retriever initialization failed: {e}")
        return {"error": f"Retriever initialization failed: {e}"}
    
    # Run comparison
    print(f"\n🔍 Running comparison on {len(eval_queries)} queries...")
    
    results = {}
    timing_stats = {}
    
    for method_name, retriever in retrievers.items():
        print(f"\n📊 Testing {method_name}...")
        
        method_results = {}
        query_times = []
        
        # Process queries and time each one
        for i, (query_id, query_text) in enumerate(eval_queries.items(), 1):
            if i % 50 == 0 or i <= 5:
                print(f"  Query {i}/{len(eval_queries)}: {method_name}")
            
            # Time the query
            start_time = time.time()
            try:
                # For semantic_reranked, retrieve top_k * 2 initially, then rerank to top_k
                if method_name == "semantic_reranked":
                    query_results = retriever.search(query_text, top_k=top_k, rerank_k=top_k * 2)
                else:
                    query_results = retriever.search(query_text, top_k=top_k)
                query_time = time.time() - start_time
                query_times.append(query_time)
                method_results[query_id] = query_results
                
            except Exception as e:
                print(f"    ❌ Query failed: {e}")
                query_time = 0
                query_times.append(query_time)
                method_results[query_id] = []
        
        results[method_name] = method_results
        
        # Calculate timing statistics
        total_time = sum(query_times)
        avg_time_per_query = total_time / len(query_times) if query_times else 0
        queries_per_second = len(query_times) / total_time if total_time > 0 else 0
        
        timing_stats[method_name] = {
            "total_time": total_time,
            "avg_time_per_query": avg_time_per_query,
            "queries_per_second": queries_per_second,
            "individual_times": query_times
        }
        
        print(f"  ✅ {method_name}: {avg_time_per_query:.3f}s/query, {queries_per_second:.1f} q/s")
    
    # Calculate IR metrics for each method
    print(f"\n📈 Calculating IR metrics...")
    
    ir_metrics = {}
    k_values = [top_k]  # Focus on the target top_k
    
    for method_name, method_results in results.items():
        if method_results:
            from src.evaluation.metrics import IRMetrics
            metrics = IRMetrics.compute_all_metrics(qrels, method_results, k_values=k_values)
            ir_metrics[method_name] = metrics
            print(f"  ✅ {method_name} metrics calculated")
    
    # Display comparison table
    print(f"\n📊 PERFORMANCE COMPARISON TABLE")
    print(f"{'='*100}")
    
    # Table headers
    headers = ["Method", f"Recall@{top_k}", f"nDCG@{top_k}", f"Precision@{top_k}", f"MRR@{top_k}", "Avg Time (ms)", "Queries/sec"]
    col_widths = [20, 12, 12, 15, 12, 12, 11]
    
    # Print header
    header_line = "  ".join(f"{header:<{width}}" for header, width in zip(headers, col_widths))
    print(header_line)
    print("-" * len(header_line))
    
    # Print data for each method
    for method_name in ["consensus", "semantic_reranked", "rrf_reranked", "ce_score_fusion"]:
        if method_name in results:
            metrics = ir_metrics.get(method_name, {})
            timing = timing_stats.get(method_name, {})
            
            row_data = [
                method_name,
                f"{metrics.get(f'Recall@{top_k}', 0):.4f}",
                f"{metrics.get(f'NDCG@{top_k}', 0):.4f}",
                f"{metrics.get(f'Precision@{top_k}', 0):.4f}",
                f"{metrics.get(f'MRR@{top_k}', 0):.4f}",
                f"{timing.get('avg_time_per_query', 0) * 1000:.1f}",
                f"{timing.get('queries_per_second', 0):.1f}"
            ]
            
            row_line = "  ".join(f"{data:<{width}}" for data, width in zip(row_data, col_widths))
            print(row_line)
    
    # Performance insights
    print(f"\n💡 PERFORMANCE INSIGHTS")
    print(f"{'='*50}")
    
    # Find fastest and slowest
    if timing_stats:
        method_times = [(name, stats["avg_time_per_query"]) for name, stats in timing_stats.items()]
        method_times.sort(key=lambda x: x[1])
        
        fastest_method, fastest_time = method_times[0]
        slowest_method, slowest_time = method_times[-1]
        
        print(f"🏃 Fastest: {fastest_method} ({fastest_time*1000:.1f}ms/query)")
        print(f"🐌 Slowest: {slowest_method} ({slowest_time*1000:.1f}ms/query)")
        
        if fastest_time > 0:
            speedup = slowest_time / fastest_time
            print(f"⚡ Speed difference: {speedup:.1f}x")
    
    # Find best performers for each metric
    if ir_metrics:
        for metric in [f"Recall@{top_k}", f"NDCG@{top_k}", f"Precision@{top_k}", f"MRR@{top_k}"]:
            method_scores = [(name, metrics.get(metric, 0)) for name, metrics in ir_metrics.items()]
            method_scores.sort(key=lambda x: x[1], reverse=True)
            
            if method_scores:
                best_method, best_score = method_scores[0]
                print(f"🏆 Best {metric}: {best_method} ({best_score:.4f})")
    
    return {
        "dataset": dataset_name,
        "queries_processed": len(eval_queries),
        "top_k": top_k,
        "timing_stats": timing_stats,
        "ir_metrics": ir_metrics,
        "results": results
    }


def compare_consensus_vs_rrf(dataset_name: str = "scidocs", query: str = "deep learning"):
    """Compare consensus retriever with traditional RRF (single query test)."""
    
    print(f"\n{'='*80}")
    print(f"CONSENSUS vs RRF COMPARISON (Single Query)")
    print(f"{'='*80}")
    
    try:
        # Initialize consensus retriever
        consensus_retriever = ConsensusRetriever(
            dataset_name=dataset_name,
            cross_encoder_evaluator=None,  # Disable CE for fair comparison
            index_type="LanceDB"
        )
        
        # Initialize RRF retriever for comparison
        from src.retrieval.fusion_retriever import RRFRetriever
        rrf_retriever = RRFRetriever(dataset_name=dataset_name, index_type="LanceDB")
        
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
        
        # Run overlap vs full CE analysis
        try:
            analysis_result = analyze_overlap_vs_fullce(
                dataset_name=dataset_name,
                max_queries=config['max_queries'],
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
            if "error" not in results:
                print(f"\n📁 {dataset_name.upper()}:")
                print(f"  Queries processed: {results['queries_processed']}")
                print(f"  Avg consensus time: {results['timing']['avg_consensus_time']:.3f}s")
                print(f"  Avg overlap chunks: {results['overlap_analysis']['avg_overlap']:.1f}")
                final_k = results['final_k']
                print(f"  Recall@{final_k}: {results['ir_metrics'][f'recall_{final_k}']:.4f}")
                print(f"  nDCG@{final_k}: {results['ir_metrics'][f'ndcg_{final_k}']:.4f}")
                print(f"  Precision@{final_k}: {results['ir_metrics'][f'precision_{final_k}']:.4f}")
                # Show key overlap recovery insights
                overlap_recovery = results['overlap_analysis']['overlap_recovery']
                print(f"  Overlap recovery @ Top-100: {overlap_recovery.get('100', 0):.1f}%")
    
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
  
  # Compare consensus vs other advanced methods (100 queries)
  python test_consensus_retriever.py --compare-methods --datasets scidocs --max-queries 100
  
  # Compare RRF with different k values (overlap reward analysis)
  python test_consensus_retriever.py --compare-rrf-k --datasets scidocs --max-queries 100
  
  # Custom RRF k values
  python test_consensus_retriever.py --compare-rrf-k --rrf-k-values 5 15 30 60 100 200 --max-queries 50
  
  # Full overlap analysis on multiple datasets with 200 queries each
  python test_consensus_retriever.py --analysis --datasets scidocs fiqa trec-covid --max-queries 200
  
  # Custom evaluation configuration  
  python test_consensus_retriever.py --analysis --top-k 100 --component-k 100 --max-queries 200
  
  # Basic functionality tests only
  python test_consensus_retriever.py --basic-test --datasets scidocs --query "machine learning"

📊 What you get:
  - Processing time per query (individual + average + queries/sec)
  - Overlap statistics (consensus vs non-consensus chunks)
  - IR metrics: Recall@100, nDCG@100, Precision@100, MRR@100
  - Method comparison: consensus vs semantic_reranked vs rrf_reranked vs ce_score_fusion
  - RRF k-value analysis: How different k values affect overlap reward and performance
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
        '--compare-methods', 
        action='store_true',
        help='Compare consensus vs semantic_reranked, rrf_reranked, ce_score_fusion'
    )
    
    parser.add_argument(
        '--compare-rrf-k', 
        action='store_true',
        help='Compare RRF with different k values to analyze overlap reward'
    )
    
    parser.add_argument(
        '--rrf-k-values', 
        nargs='+', 
        type=int, 
        default=[10, 30, 60, 120, 150, 180],
        help='K values to test for RRF comparison (default: 10 30 60 120 150 180)'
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
            'component_k': args.component_k,
            'ce_analysis_ranges': args.ce_ranges
        }
        
        results = run_comprehensive_analysis(config)
        
        print(f"\n🎉 ANALYSIS COMPLETED!")
        print(f"Analyzed {len(results)} datasets with {args.max_queries} queries each")
        
    elif args.compare_methods:
        # Compare retrieval methods
        print(f"🚀 RETRIEVAL METHODS COMPARISON")
        print(f"{'='*50}")
        
        for dataset_name in available_datasets:
            print(f"\n📁 Comparing methods on {dataset_name}:")
            comparison_results = compare_retrieval_methods(
                dataset_name=dataset_name,
                max_queries=args.max_queries,
                top_k=args.top_k
            )
            
            if "error" not in comparison_results:
                print(f"✅ Comparison completed for {dataset_name}")
            else:
                print(f"❌ Comparison failed for {dataset_name}: {comparison_results['error']}")
        
        print(f"\n🎉 METHODS COMPARISON COMPLETED!")
        
    elif args.compare_rrf_k:
        # Compare RRF k values
        print(f"🔬 RRF K-VALUE COMPARISON")
        print(f"{'='*50}")
        
        for dataset_name in available_datasets:
            print(f"\n📁 Comparing RRF k values on {dataset_name}:")
            k_comparison_results = compare_rrf_k_values(
                dataset_name=dataset_name,
                max_queries=args.max_queries,
                top_k=args.top_k,
                k_values=args.rrf_k_values
            )
            
            if "error" not in k_comparison_results:
                print(f"✅ RRF k-value comparison completed for {dataset_name}")
            else:
                print(f"❌ RRF k-value comparison failed for {dataset_name}: {k_comparison_results['error']}")
        
        print(f"\n🎉 RRF K-VALUE COMPARISON COMPLETED!")
        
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
            'component_k': 100,
            'ce_analysis_ranges': [10, 30, 50, 100]
        }
        
        run_comprehensive_analysis(config)
        
        print(f"\n🎉 ALL TESTS COMPLETED!")
        print(f"\n💡 For full evaluation with 200 queries, use: python {sys.argv[0]} --analysis --max-queries 200")


if __name__ == "__main__":
    main() 