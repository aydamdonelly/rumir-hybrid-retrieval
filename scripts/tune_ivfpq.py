#!/usr/bin/env python3
"""
IVFPQ Parameter Tuning Script for RUMIR Project

This script helps tune IVFPQ parameters to improve performance vs FlatL2.
Supports both pre-index building parameter optimization and post-index nprobe tuning.

Usage:
    # Get parameter recommendations for a dataset
    python scripts/tune_ivfpq.py --dataset trec-covid --recommend

    # Test different nprobe values on existing index
    python scripts/tune_ivfpq.py --dataset trec-covid --tune-nprobe --test-queries 50

    # Rebuild index with new parameters
    python scripts/tune_ivfpq.py --dataset trec-covid --rebuild --nlist 256 --nprobe 50

    # Compare FlatL2 vs IVFPQ performance
    python scripts/tune_ivfpq.py --dataset trec-covid --compare --test-queries 100
"""

import argparse
import sys
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, INDEXING_CONFIG, RESULTS_DIR
from src.indexing import FAISSIndexer
from src.embeddings import GraniteEmbedder
from src.utils import setup_logging, load_data


class IVFPQTuner:
    """IVFPQ parameter tuning and optimization."""
    
    def __init__(self, dataset_name: str):
        """Initialize tuner for a specific dataset."""
        self.dataset_name = dataset_name
        self.faiss_indexer = FAISSIndexer()
        self.embedder = GraniteEmbedder()
        
        # Load dataset info
        dataset_dir = RESULTS_DIR / dataset_name
        if not dataset_dir.exists():
            raise FileNotFoundError(f"Dataset {dataset_name} not found. Run prepare_datasets.py first.")
        
        # Load chunks and embeddings
        self.chunks = load_data(dataset_dir / "chunks.pkl")
        self.chunk_embeddings = load_data(dataset_dir / "chunk_embeddings.pkl")
        self.queries = load_data(dataset_dir / "queries.pkl")
        self.query_embeddings = load_data(dataset_dir / "query_embeddings.pkl")
        
        self.n_vectors = len(self.chunks)
        print(f"Dataset: {dataset_name}")
        print(f"Vectors: {self.n_vectors:,}")
        print(f"Embedding dim: {self.chunk_embeddings.shape[1]}")
    
    def get_parameter_recommendations(self) -> Dict[str, Any]:
        """Get IVFPQ parameter recommendations based on dataset size."""
        n = self.n_vectors
        
        # nlist: sqrt(N) to 4*sqrt(N), but reasonable bounds
        sqrt_n = int(np.sqrt(n))
        nlist_min = max(64, sqrt_n)
        nlist_max = min(4096, 4 * sqrt_n)
        nlist_recommended = min(1024, 2 * sqrt_n)
        
        # nprobe: 10-20% of nlist for good recall vs speed tradeoff
        nprobe_min = max(8, nlist_recommended // 10)
        nprobe_recommended = nlist_recommended // 5  # 20%
        nprobe_max = nlist_recommended // 2
        
        # m: should divide embedding dimension evenly
        embedding_dim = self.chunk_embeddings.shape[1]
        possible_m = [i for i in [4, 8, 16, 32, 64] if embedding_dim % i == 0]
        m_recommended = 8 if 8 in possible_m else possible_m[0] if possible_m else 8
        
        recommendations = {
            "dataset_size": n,
            "current_config": {
                "nlist": INDEXING_CONFIG["faiss_ivfpq_nlist"],
                "nprobe": INDEXING_CONFIG["faiss_ivfpq_nprobe"],
                "m": INDEXING_CONFIG["faiss_ivfpq_m"],
                "nbits": INDEXING_CONFIG["faiss_ivfpq_nbits"]
            },
            "recommended": {
                "nlist": nlist_recommended,
                "nprobe": nprobe_recommended,
                "m": m_recommended,
                "nbits": 8  # Usually fine
            },
            "ranges": {
                "nlist": {"min": nlist_min, "max": nlist_max},
                "nprobe": {"min": nprobe_min, "max": nprobe_max},
                "m": {"options": possible_m}
            },
            "embedding_dim": embedding_dim
        }
        
        return recommendations
    
    def tune_nprobe(self, test_queries: int = 50, nprobe_values: List[int] = None) -> Dict[str, Any]:
        """
        Tune nprobe parameter on existing IVFPQ index.
        This can be done without rebuilding the index.
        """
        # Load existing IVFPQ index
        try:
            index, chunks, metadata = self.faiss_indexer.load_index(self.dataset_name, "IVFPQ")
        except FileNotFoundError:
            raise FileNotFoundError(f"IVFPQ index not found for {self.dataset_name}. Build it first.")
        
        current_nlist = getattr(index, 'nlist', 'unknown')
        print(f"Loaded IVFPQ index with nlist={current_nlist}")
        
        # Default nprobe values to test
        if nprobe_values is None:
            nprobe_values = [16, 32, 64, 128, 256, 512]
            # Filter to reasonable range
            max_nprobe = min(512, current_nlist // 2) if current_nlist != 'unknown' else 512
            nprobe_values = [n for n in nprobe_values if n <= max_nprobe]
        
        # Sample test queries
        query_ids = list(self.queries.keys())[:test_queries]
        test_query_embeddings = np.array([self.query_embeddings[qid] for qid in query_ids])
        
        print(f"Testing {len(nprobe_values)} nprobe values on {len(query_ids)} queries...")
        
        results = {}
        
        for nprobe in nprobe_values:
            print(f"Testing nprobe={nprobe}...")
            
            # Set nprobe
            index.nprobe = nprobe
            
            # Time the search
            start_time = time.time()
            distances, indices = self.faiss_indexer.search_with_cached_index(
                test_query_embeddings, index, k=100
            )
            elapsed = time.time() - start_time
            
            # Calculate recall@100 vs FlatL2 (if available)
            recall_vs_flatl2 = self._calculate_recall_vs_flatl2(
                test_query_embeddings, indices, query_ids
            )
            
            results[nprobe] = {
                "search_time": elapsed,
                "avg_time_per_query": elapsed / len(query_ids),
                "queries_per_second": len(query_ids) / elapsed,
                "recall_vs_flatl2": recall_vs_flatl2
            }
            
            print(f"  Time: {elapsed:.3f}s, Recall vs FlatL2: {recall_vs_flatl2:.3f}")
        
        return {
            "dataset": self.dataset_name,
            "nlist": current_nlist,
            "test_queries": len(query_ids),
            "results": results,
            "recommendations": self._analyze_nprobe_results(results)
        }
    
    def _calculate_recall_vs_flatl2(self, query_embeddings: np.ndarray, 
                                   ivfpq_indices: np.ndarray, query_ids: List[str]) -> float:
        """Calculate recall@100 of IVFPQ vs FlatL2."""
        try:
            # Load FlatL2 index
            flatl2_index, _, _ = self.faiss_indexer.load_index(self.dataset_name, "FlatL2")
            
            # Get FlatL2 results
            _, flatl2_indices = self.faiss_indexer.search_with_cached_index(
                query_embeddings, flatl2_index, k=100
            )
            
            # Calculate recall
            total_recall = 0.0
            for i in range(len(query_ids)):
                ivfpq_set = set(ivfpq_indices[i])
                flatl2_set = set(flatl2_indices[i])
                recall = len(ivfpq_set & flatl2_set) / len(flatl2_set)
                total_recall += recall
            
            return total_recall / len(query_ids)
            
        except Exception as e:
            print(f"Could not calculate recall vs FlatL2: {e}")
            return 0.0
    
    def _analyze_nprobe_results(self, results: Dict[int, Dict]) -> Dict[str, Any]:
        """Analyze nprobe tuning results and make recommendations."""
        # Find best recall
        best_recall = max(results.values(), key=lambda x: x["recall_vs_flatl2"])
        best_recall_nprobe = next(k for k, v in results.items() if v == best_recall)
        
        # Find best speed (lowest time)
        best_speed = min(results.values(), key=lambda x: x["search_time"])
        best_speed_nprobe = next(k for k, v in results.items() if v == best_speed)
        
        # Find balanced option (recall > 0.9, best speed)
        good_recall_results = {k: v for k, v in results.items() if v["recall_vs_flatl2"] >= 0.9}
        if good_recall_results:
            balanced = min(good_recall_results.values(), key=lambda x: x["search_time"])
            balanced_nprobe = next(k for k, v in good_recall_results.items() if v == balanced)
        else:
            # Fallback to best recall if no good recall found
            balanced_nprobe = best_recall_nprobe
        
        return {
            "best_recall": {
                "nprobe": best_recall_nprobe,
                "recall": best_recall["recall_vs_flatl2"],
                "time": best_recall["search_time"]
            },
            "best_speed": {
                "nprobe": best_speed_nprobe,
                "recall": best_speed["recall_vs_flatl2"],
                "time": best_speed["search_time"]
            },
            "balanced": {
                "nprobe": balanced_nprobe,
                "recall": results[balanced_nprobe]["recall_vs_flatl2"],
                "time": results[balanced_nprobe]["search_time"]
            },
            "recommendation": f"Use nprobe={balanced_nprobe} for balanced performance"
        }
    
    def rebuild_index(self, nlist: int = None, nprobe: int = None, 
                     m: int = None, nbits: int = None) -> str:
        """Rebuild IVFPQ index with new parameters."""
        # Use provided parameters or recommendations
        if not any([nlist, nprobe, m, nbits]):
            recommendations = self.get_parameter_recommendations()
            recommended = recommendations["recommended"]
            nlist = recommended["nlist"]
            nprobe = recommended["nprobe"]
            m = recommended["m"]
            nbits = recommended["nbits"]
        else:
            # Fill in missing parameters with current config
            nlist = nlist or INDEXING_CONFIG["faiss_ivfpq_nlist"]
            nprobe = nprobe or INDEXING_CONFIG["faiss_ivfpq_nprobe"]
            m = m or INDEXING_CONFIG["faiss_ivfpq_m"]
            nbits = nbits or INDEXING_CONFIG["faiss_ivfpq_nbits"]
        
        print(f"Rebuilding IVFPQ index with parameters:")
        print(f"  nlist: {nlist}")
        print(f"  nprobe: {nprobe}")
        print(f"  m: {m}")
        print(f"  nbits: {nbits}")
        
        # Temporarily modify config
        original_config = {
            "nlist": INDEXING_CONFIG["faiss_ivfpq_nlist"],
            "nprobe": INDEXING_CONFIG["faiss_ivfpq_nprobe"],
            "m": INDEXING_CONFIG["faiss_ivfpq_m"],
            "nbits": INDEXING_CONFIG["faiss_ivfpq_nbits"]
        }
        
        INDEXING_CONFIG["faiss_ivfpq_nlist"] = nlist
        INDEXING_CONFIG["faiss_ivfpq_nprobe"] = nprobe
        INDEXING_CONFIG["faiss_ivfpq_m"] = m
        INDEXING_CONFIG["faiss_ivfpq_nbits"] = nbits
        
        try:
            # Build index
            index_path = self.faiss_indexer.build_index(
                self.chunk_embeddings, self.chunks, self.dataset_name, 
                index_type="IVFPQ", replace=True
            )
            print(f"✅ Index rebuilt: {index_path}")
            return index_path
        finally:
            # Restore original config
            INDEXING_CONFIG.update(original_config)
    
    def compare_performance(self, test_queries: int = 100) -> Dict[str, Any]:
        """Compare FlatL2 vs IVFPQ performance."""
        query_ids = list(self.queries.keys())[:test_queries]
        test_query_embeddings = np.array([self.query_embeddings[qid] for qid in query_ids])
        
        results = {}
        
        # Test FlatL2
        try:
            print("Testing FlatL2 performance...")
            flatl2_index, _, _ = self.faiss_indexer.load_index(self.dataset_name, "FlatL2")
            
            start_time = time.time()
            flatl2_distances, flatl2_indices = self.faiss_indexer.search_with_cached_index(
                test_query_embeddings, flatl2_index, k=100
            )
            flatl2_time = time.time() - start_time
            
            results["FlatL2"] = {
                "search_time": flatl2_time,
                "avg_time_per_query": flatl2_time / len(query_ids),
                "queries_per_second": len(query_ids) / flatl2_time,
                "recall_vs_flatl2": 1.0  # By definition
            }
            print(f"  FlatL2: {flatl2_time:.3f}s ({flatl2_time/len(query_ids)*1000:.1f}ms/query)")
            
        except Exception as e:
            print(f"Could not test FlatL2: {e}")
            results["FlatL2"] = None
        
        # Test IVFPQ
        try:
            print("Testing IVFPQ performance...")
            ivfpq_index, _, _ = self.faiss_indexer.load_index(self.dataset_name, "IVFPQ")
            
            start_time = time.time()
            ivfpq_distances, ivfpq_indices = self.faiss_indexer.search_with_cached_index(
                test_query_embeddings, ivfpq_index, k=100
            )
            ivfpq_time = time.time() - start_time
            
            # Calculate recall vs FlatL2
            if results["FlatL2"]:
                recall = self._calculate_recall_vs_flatl2(test_query_embeddings, ivfpq_indices, query_ids)
            else:
                recall = 0.0
            
            results["IVFPQ"] = {
                "search_time": ivfpq_time,
                "avg_time_per_query": ivfpq_time / len(query_ids),
                "queries_per_second": len(query_ids) / ivfpq_time,
                "recall_vs_flatl2": recall,
                "nlist": getattr(ivfpq_index, 'nlist', 'unknown'),
                "nprobe": getattr(ivfpq_index, 'nprobe', 'unknown')
            }
            print(f"  IVFPQ: {ivfpq_time:.3f}s ({ivfpq_time/len(query_ids)*1000:.1f}ms/query)")
            print(f"  Recall vs FlatL2: {recall:.3f}")
            
        except Exception as e:
            print(f"Could not test IVFPQ: {e}")
            results["IVFPQ"] = None
        
        return {
            "dataset": self.dataset_name,
            "test_queries": len(query_ids),
            "results": results
        }


def main():
    parser = argparse.ArgumentParser(description="IVFPQ Parameter Tuning for RUMIR")
    parser.add_argument("--dataset", required=True,
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset to tune IVFPQ parameters for")
    
    # Actions
    parser.add_argument("--recommend", action="store_true",
                       help="Get parameter recommendations")
    parser.add_argument("--tune-nprobe", action="store_true",
                       help="Tune nprobe parameter on existing index")
    parser.add_argument("--rebuild", action="store_true",
                       help="Rebuild index with new parameters")
    parser.add_argument("--compare", action="store_true",
                       help="Compare FlatL2 vs IVFPQ performance")
    
    # Parameters
    parser.add_argument("--nlist", type=int, help="Number of clusters")
    parser.add_argument("--nprobe", type=int, help="Number of clusters to search")
    parser.add_argument("--m", type=int, help="Number of subquantizers")
    parser.add_argument("--nbits", type=int, help="Bits per subquantizer")
    parser.add_argument("--test-queries", type=int, default=50,
                       help="Number of queries for testing")
    
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    setup_logging(args.log_level)
    
    try:
        tuner = IVFPQTuner(args.dataset)
        
        if args.recommend:
            print(f"\n📊 IVFPQ PARAMETER RECOMMENDATIONS")
            print(f"{'='*50}")
            recommendations = tuner.get_parameter_recommendations()
            
            print(f"Dataset size: {recommendations['dataset_size']:,} vectors")
            print(f"Embedding dimension: {recommendations['embedding_dim']}")
            
            print(f"\nCurrent config:")
            current = recommendations["current_config"]
            for param, value in current.items():
                print(f"  {param}: {value}")
            
            print(f"\n🎯 Recommended config:")
            recommended = recommendations["recommended"]
            for param, value in recommended.items():
                print(f"  {param}: {value}")
            
            print(f"\n📈 Parameter ranges:")
            ranges = recommendations["ranges"]
            print(f"  nlist: {ranges['nlist']['min']} - {ranges['nlist']['max']}")
            print(f"  nprobe: {ranges['nprobe']['min']} - {ranges['nprobe']['max']}")
            print(f"  m options: {ranges['m']['options']}")
        
        if args.tune_nprobe:
            print(f"\n🔧 TUNING NPROBE PARAMETER")
            print(f"{'='*50}")
            nprobe_results = tuner.tune_nprobe(test_queries=args.test_queries)
            
            print(f"\nResults:")
            for nprobe, stats in nprobe_results["results"].items():
                print(f"  nprobe={nprobe:3d}: {stats['search_time']:.3f}s, "
                      f"recall={stats['recall_vs_flatl2']:.3f}")
            
            print(f"\n🎯 Recommendations:")
            rec = nprobe_results["recommendations"]
            print(f"  Best recall: nprobe={rec['best_recall']['nprobe']} "
                  f"(recall={rec['best_recall']['recall']:.3f})")
            print(f"  Best speed: nprobe={rec['best_speed']['nprobe']} "
                  f"(time={rec['best_speed']['time']:.3f}s)")
            print(f"  Balanced: nprobe={rec['balanced']['nprobe']} "
                  f"(recall={rec['balanced']['recall']:.3f}, time={rec['balanced']['time']:.3f}s)")
        
        if args.rebuild:
            print(f"\n🔨 REBUILDING INDEX")
            print(f"{'='*50}")
            index_path = tuner.rebuild_index(
                nlist=args.nlist, nprobe=args.nprobe, 
                m=args.m, nbits=args.nbits
            )
            print(f"Index rebuilt: {index_path}")
        
        if args.compare:
            print(f"\n⚖️  PERFORMANCE COMPARISON")
            print(f"{'='*50}")
            comparison = tuner.compare_performance(test_queries=args.test_queries)
            
            for method, stats in comparison["results"].items():
                if stats:
                    print(f"\n{method}:")
                    print(f"  Search time: {stats['search_time']:.3f}s")
                    print(f"  Avg time per query: {stats['avg_time_per_query']*1000:.1f}ms")
                    print(f"  Queries per second: {stats['queries_per_second']:.1f}")
                    print(f"  Recall vs FlatL2: {stats['recall_vs_flatl2']:.3f}")
                    if method == "IVFPQ":
                        print(f"  nlist: {stats.get('nlist', 'unknown')}")
                        print(f"  nprobe: {stats.get('nprobe', 'unknown')}")
        
        if not any([args.recommend, args.tune_nprobe, args.rebuild, args.compare]):
            print("No action specified. Use --recommend, --tune-nprobe, --rebuild, or --compare")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 