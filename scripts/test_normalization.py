#!/usr/bin/env python3
"""
Test and demonstrate different normalization methods for weighted fusion.
Shows how different methods handle the "consistently good BM25" problem.

Usage:
    python scripts/test_normalization.py --dataset trec-covid --query "covid vaccine effectiveness"
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS
from src.retrieval import BM25Retriever, SemanticRetriever, WeightedFusionRetriever
from src.retrieval.normalization_utils import ScoreNormalizer
from src.utils import setup_logging


def visualize_normalization_effects(bm25_scores, semantic_scores, save_plot=False):
    """Visualize how different normalization methods affect scores."""
    
    normalizer = ScoreNormalizer()
    methods = {
        "min_max": normalizer.min_max_normalize,
        "z_score": lambda s: normalizer.z_score_normalize(s, clip_range=(-2.5, 2.5)),
        "robust": lambda s: normalizer.robust_min_max_normalize(s, 10, 90),
        "rank": normalizer.rank_based_normalize,
        "softmax": lambda s: normalizer.softmax_normalize(s, temperature=2.0),
        "reciprocal": lambda s: normalizer.reciprocal_rank_normalize(s, k=60)
    }
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (method_name, method_func) in enumerate(methods.items()):
        ax = axes[idx]
        
        # Normalize scores
        bm25_norm = method_func(bm25_scores)
        semantic_norm = method_func(semantic_scores)
        
        # Plot original vs normalized
        x = np.arange(len(bm25_scores))
        width = 0.35
        
        # Create bar chart
        ax.bar(x - width/2, bm25_norm, width, label='BM25 (normalized)', alpha=0.8, color='blue')
        ax.bar(x + width/2, semantic_norm, width, label='Semantic (normalized)', alpha=0.8, color='green')
        
        # Add original score ranges as text
        ax.text(0.02, 0.98, f'BM25 orig: [{min(bm25_scores):.3f}, {max(bm25_scores):.3f}]',
                transform=ax.transAxes, verticalalignment='top', fontsize=8)
        ax.text(0.02, 0.92, f'Sem orig: [{min(semantic_scores):.3f}, {max(semantic_scores):.3f}]',
                transform=ax.transAxes, verticalalignment='top', fontsize=8)
        
        ax.set_title(f'{method_name.replace("_", " ").title()} Normalization')
        ax.set_xlabel('Result Rank')
        ax.set_ylabel('Normalized Score')
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Normalization Methods Comparison: Effect on BM25 and Semantic Scores', fontsize=14)
    plt.tight_layout()
    
    if save_plot:
        plt.savefig('normalization_comparison.png', dpi=150, bbox_inches='tight')
        print("Plot saved as: normalization_comparison.png")
    else:
        plt.show()


def test_weighted_fusion_normalization(dataset_name: str, query: str, top_k: int = 10):
    """Test weighted fusion with different normalization methods."""
    
    print(f"\n{'='*80}")
    print(f"TESTING NORMALIZATION METHODS FOR WEIGHTED FUSION")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"Query: '{query}'")
    
    # First, get raw scores from each retriever
    print("\n1. Getting raw scores from retrievers...")
    
    bm25_retriever = BM25Retriever(dataset_name)
    semantic_retriever = SemanticRetriever(dataset_name)
    
    bm25_results = bm25_retriever.search(query, top_k=top_k)
    semantic_results = semantic_retriever.search(query, top_k=top_k)
    
    # Extract scores
    bm25_scores = [r["score"] for r in bm25_results]
    semantic_scores = [r["score"] for r in semantic_results]
    
    print(f"\n📊 Score distributions:")
    print(f"BM25:     min={min(bm25_scores):.4f}, max={max(bm25_scores):.4f}, "
          f"mean={np.mean(bm25_scores):.4f}, std={np.std(bm25_scores):.4f}")
    print(f"Semantic: min={min(semantic_scores):.4f}, max={max(semantic_scores):.4f}, "
          f"mean={np.mean(semantic_scores):.4f}, std={np.std(semantic_scores):.4f}")
    
    # Check if BM25 has consistently high scores
    if min(bm25_scores) > 0.7:
        print("\n⚠️  BM25 has consistently high scores - min-max normalization will penalize it!")
    
    # Test different normalization methods
    print("\n2. Testing different normalization methods...")
    
    normalization_methods = [
        ("min_max", {}),
        ("robust", {"lower_percentile": 10, "upper_percentile": 90}),
        ("z_score", {"clip_range": (-2.5, 2.5)}),
        ("rank", {}),
        ("softmax", {"temperature": 2.0}),
        ("reciprocal", {"k": 60})
    ]
    
    results_by_method = {}
    
    for method_name, method_params in normalization_methods:
        print(f"\n{'='*60}")
        print(f"Testing: {method_name.upper()} normalization")
        
        try:
            # Create weighted fusion retriever with specific normalization
            fusion_retriever = WeightedFusionRetriever(
                dataset_name=dataset_name,
                config_name="balanced",  # 0.5/0.5 weights
                normalization_method=method_name,
                **method_params
            )
            
            # Get fused results
            fused_results = fusion_retriever.search(query, top_k=top_k)
            results_by_method[method_name] = fused_results
            
            # Analyze results
            print(f"\n✅ {method_name} Results:")
            
            # Count contributions from each source
            bm25_chunks = set(r["chunk_id"] for r in bm25_results)
            semantic_chunks = set(r["chunk_id"] for r in semantic_results)
            
            bm25_in_fusion = 0
            semantic_in_fusion = 0
            both_in_fusion = 0
            
            for result in fused_results:
                chunk_id = result["chunk_id"]
                if chunk_id in bm25_chunks and chunk_id in semantic_chunks:
                    both_in_fusion += 1
                elif chunk_id in bm25_chunks:
                    bm25_in_fusion += 1
                elif chunk_id in semantic_chunks:
                    semantic_in_fusion += 1
            
            print(f"  From BM25 only: {bm25_in_fusion}")
            print(f"  From Semantic only: {semantic_in_fusion}")
            print(f"  From both: {both_in_fusion}")
            
            # Show top 3 results
            print(f"\n  Top 3 results:")
            for i, result in enumerate(fused_results[:3], 1):
                sources = result.get("fusion_sources", [])
                score = result["score"]
                text_preview = result["text"][:80] + "..." if len(result["text"]) > 80 else result["text"]
                print(f"  {i}. Score: {score:.4f} | Sources: {sources}")
                print(f"     {text_preview}")
                
        except Exception as e:
            print(f"❌ Error with {method_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Compare top results across methods
    print(f"\n{'='*80}")
    print("COMPARISON: Top result from each normalization method")
    print(f"{'='*80}")
    
    for method_name, results in results_by_method.items():
        if results:
            top_result = results[0]
            chunk_id = top_result["chunk_id"]
            score = top_result["score"]
            sources = top_result.get("fusion_sources", [])
            
            # Find original ranks
            bm25_rank = next((i+1 for i, r in enumerate(bm25_results) if r["chunk_id"] == chunk_id), "N/A")
            sem_rank = next((i+1 for i, r in enumerate(semantic_results) if r["chunk_id"] == chunk_id), "N/A")
            
            print(f"\n{method_name:12} | Score: {score:.4f} | Sources: {sources} | "
                  f"BM25 rank: {bm25_rank}, Semantic rank: {sem_rank}")
            print(f"{'':12} | Text: {top_result['text'][:60]}...")
    
    # Visualize normalization effects
    if len(bm25_scores) > 0 and len(semantic_scores) > 0:
        print("\n\n📊 Generating normalization visualization...")
        visualize_normalization_effects(bm25_scores[:5], semantic_scores[:5], save_plot=True)
    
    return results_by_method


def main():
    parser = argparse.ArgumentParser(description="Test normalization methods for weighted fusion")
    parser.add_argument("--dataset", required=True,
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset to test on")
    parser.add_argument("--query", default="covid vaccine effectiveness",
                       help="Search query")
    parser.add_argument("--top-k", type=int, default=10,
                       help="Number of results to retrieve")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    try:
        results = test_weighted_fusion_normalization(
            dataset_name=args.dataset,
            query=args.query,
            top_k=args.top_k
        )
        
        print("\n\n✅ Normalization test complete!")
        print("\nKey Insights:")
        print("1. Min-max normalization can penalize consistently good scorers")
        print("2. Robust normalization (using percentiles) is more forgiving")
        print("3. Rank-based normalization ignores score magnitudes entirely")
        print("4. Z-score normalization preserves relative distances")
        print("5. Softmax emphasizes differences at the top of the ranking")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 