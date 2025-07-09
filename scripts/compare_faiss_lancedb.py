#!/usr/bin/env python3
"""
Compare FAISS IVFPQ and LanceDB Search Results

This script verifies that LanceDB with IVF_PQ produces similar results to FAISS IVFPQ.
"""

import argparse
import sys
from pathlib import Path
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval import SemanticRetriever
from src.config import ALL_DATASETS
from src.utils import setup_logging, load_data


def compare_search_results(dataset_name: str, query: str, top_k: int = 10):
    """Compare search results between FAISS IVFPQ and LanceDB."""
    
    print(f"\n{'='*80}")
    print(f"COMPARING FAISS IVFPQ vs LanceDB for '{query}'")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*80}")
    
    # Initialize retrievers
    print("\n🔍 Initializing retrievers...")
    
    try:
        faiss_retriever = SemanticRetriever(dataset_name=dataset_name, index_type="IVFPQ")
        print("✅ FAISS IVFPQ retriever initialized")
    except Exception as e:
        print(f"❌ FAISS IVFPQ not available: {e}")
        faiss_retriever = None
    
    try:
        lancedb_retriever = SemanticRetriever(dataset_name=dataset_name, index_type="LanceDB")
        print("✅ LanceDB retriever initialized")
    except Exception as e:
        print(f"❌ LanceDB not available: {e}")
        lancedb_retriever = None
    
    if not faiss_retriever or not lancedb_retriever:
        print("\n⚠️  Cannot compare - one or both indices missing")
        return
    
    # Get embedding for the query
    print(f"\n🔍 Embedding query...")
    query_embedding = faiss_retriever.get_query_embedding(query)
    print(f"Query embedding shape: {query_embedding.shape}")
    print(f"L2 norm: {np.linalg.norm(query_embedding):.6f} (should be ~1.0)")
    
    # Search with both retrievers
    print(f"\n🔍 Searching with top_k={top_k}...")
    
    faiss_results = faiss_retriever.search(query, top_k=top_k)
    lancedb_results = lancedb_retriever.search(query, top_k=top_k)
    
    # Compare results
    print(f"\n📊 RESULTS COMPARISON")
    print(f"{'='*80}")
    print(f"{'Rank':<6} {'FAISS IVFPQ':<40} {'LanceDB':<40}")
    print(f"{'='*80}")
    
    # Create lookup for easy comparison
    faiss_lookup = {r["chunk_id"]: r for r in faiss_results}
    lancedb_lookup = {r["chunk_id"]: r for r in lancedb_results}
    
    # Track overlaps
    overlapping_chunks = []
    
    for i in range(max(len(faiss_results), len(lancedb_results))):
        faiss_info = "---"
        lancedb_info = "---"
        
        if i < len(faiss_results):
            fr = faiss_results[i]
            faiss_info = f"{fr['chunk_id'][:30]:30} | {fr['score']:.4f}"
            
        if i < len(lancedb_results):
            lr = lancedb_results[i]
            lancedb_info = f"{lr['chunk_id'][:30]:30} | {lr['score']:.4f}"
            
            # Check if this chunk appears in FAISS results
            if lr["chunk_id"] in faiss_lookup:
                overlapping_chunks.append(lr["chunk_id"])
                lancedb_info += " ✓"
        
        print(f"{i+1:<6} {faiss_info:<40} {lancedb_info:<40}")
    
    # Calculate overlap statistics
    print(f"\n📊 OVERLAP STATISTICS")
    print(f"{'='*60}")
    
    faiss_chunks = set(r["chunk_id"] for r in faiss_results)
    lancedb_chunks = set(r["chunk_id"] for r in lancedb_results)
    overlap = faiss_chunks & lancedb_chunks
    
    print(f"FAISS IVFPQ unique chunks: {len(faiss_chunks)}")
    print(f"LanceDB unique chunks: {len(lancedb_chunks)}")
    print(f"Overlapping chunks: {len(overlap)} ({len(overlap)/top_k*100:.1f}%)")
    
    # Check rank correlation for overlapping chunks
    if overlap:
        print(f"\n📊 RANK CORRELATION (for overlapping chunks)")
        print(f"{'='*60}")
        
        rank_diffs = []
        for chunk_id in overlap:
            faiss_rank = next(i for i, r in enumerate(faiss_results) if r["chunk_id"] == chunk_id) + 1
            lancedb_rank = next(i for i, r in enumerate(lancedb_results) if r["chunk_id"] == chunk_id) + 1
            rank_diff = abs(faiss_rank - lancedb_rank)
            rank_diffs.append(rank_diff)
            
            if rank_diff > 2:  # Show significant differences
                print(f"{chunk_id[:40]:40} | FAISS: {faiss_rank:3d} | LanceDB: {lancedb_rank:3d} | Diff: {rank_diff}")
        
        avg_rank_diff = np.mean(rank_diffs)
        print(f"\nAverage rank difference: {avg_rank_diff:.2f}")
        print(f"Max rank difference: {max(rank_diffs)}")
    
    # Show top result details
    print(f"\n📄 TOP RESULT DETAILS")
    print(f"{'='*80}")
    
    if faiss_results:
        fr = faiss_results[0]
        print(f"\nFAISS IVFPQ Top Result:")
        print(f"  Chunk ID: {fr['chunk_id']}")
        print(f"  Score: {fr['score']:.6f}")
        print(f"  L2 Distance: {fr.get('l2_distance', 'N/A')}")
        print(f"  Text preview: {fr['text'][:100]}...")
    
    if lancedb_results:
        lr = lancedb_results[0]
        print(f"\nLanceDB Top Result:")
        print(f"  Chunk ID: {lr['chunk_id']}")
        print(f"  Score: {lr['score']:.6f}")
        print(f"  Cosine Distance: {lr.get('cosine_distance', 'N/A')}")
        print(f"  L2 Distance (computed): {lr.get('l2_distance', 'N/A')}")
        print(f"  Text preview: {lr['text'][:100]}...")
    
    # Compare index configurations
    print(f"\n⚙️  INDEX CONFIGURATIONS")
    print(f"{'='*60}")
    
    faiss_info = faiss_retriever.get_retriever_info()
    lancedb_info = lancedb_retriever.get_retriever_info()
    
    print(f"\nFAISS IVFPQ:")
    if "index_info" in faiss_info:
        print(f"  {faiss_info['index_info']}")
    
    print(f"\nLanceDB:")
    if "index_info" in lancedb_info:
        print(f"  {lancedb_info['index_info']}")


def main():
    parser = argparse.ArgumentParser(description="Compare FAISS IVFPQ and LanceDB results")
    parser.add_argument("--dataset", required=True,
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset to test")
    parser.add_argument("--query", default="covid vaccine effectiveness",
                       help="Test query")
    parser.add_argument("--top-k", type=int, default=20,
                       help="Number of results to retrieve")
    parser.add_argument("--queries-file", type=Path,
                       help="File with multiple queries to test (one per line)")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    if args.queries_file:
        # Test multiple queries
        with open(args.queries_file, "r") as f:
            queries = [line.strip() for line in f if line.strip()]
        
        print(f"Testing {len(queries)} queries from {args.queries_file}")
        
        for query in queries:
            compare_search_results(args.dataset, query, args.top_k)
    else:
        # Test single query
        compare_search_results(args.dataset, args.query, args.top_k)
    
    print(f"\n{'='*80}")
    print("COMPARISON COMPLETE")
    print(f"{'='*80}")
    print("\n💡 Note: Small differences are expected due to:")
    print("  - Different quantization implementations")
    print("  - Floating point precision differences")
    print("  - Tie-breaking in approximate search")
    print("\nThe key metric is overlap percentage - high overlap (>70%) indicates good agreement.")


if __name__ == "__main__":
    main() 