#!/usr/bin/env python3
"""
Script to capture theoretical score boundaries for TM2C2 normalization.

This script samples 1000 queries from MS MARCO dataset and captures the 
highest and lowest scores from both BM25 and semantic retrievers to establish
theoretical boundaries for TM2C2 (Theoretical Min-Max Convex Combination).
"""

import argparse
import json
import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR
from src.retrieval import BM25Retriever, SemanticRetriever
from src.utils import setup_logging, load_data

logger = logging.getLogger(__name__)


class ScoreBoundaryCapture:
    """Captures theoretical score boundaries for retrieval methods."""
    
    def __init__(self, dataset_name: str = "msmarco", index_type: str = "IVFPQ"):
        """
        Initialize boundary capture for specified dataset.
        
        Args:
            dataset_name: Name of the dataset to use for boundary capture
            index_type: Type of semantic index to use
        """
        self.dataset_name = dataset_name
        self.index_type = index_type
        
        # Validate dataset
        if dataset_name not in ALL_DATASETS:
            raise ValueError(f"Dataset {dataset_name} not available. Available: {list(ALL_DATASETS.keys())}")
        
        # Load dataset
        logger.info(f"Loading dataset: {dataset_name}")
        dataset_dir = RESULTS_DIR / dataset_name
        
        if not dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {dataset_dir}. "
                f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}"
            )
        
        self.queries = load_data(dataset_dir / "queries.pkl")
        logger.info(f"Loaded {len(self.queries)} queries from {dataset_name}")
        
        # Initialize retrievers
        logger.info(f"Initializing retrievers for {dataset_name}")
        self.bm25_retriever = BM25Retriever(dataset_name=dataset_name)
        self.semantic_retriever = SemanticRetriever(dataset_name=dataset_name, index_type=index_type)
        
        logger.info(f"ScoreBoundaryCapture initialized for {dataset_name} with {index_type} semantic index")
    
    def sample_queries(self, n_queries: int = 1000, random_state: int = 42) -> Dict[str, str]:
        """
        Sample n queries randomly from the dataset.
        
        Args:
            n_queries: Number of queries to sample
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary of sampled query_id -> query_text
        """
        np.random.seed(random_state)
        
        query_ids = list(self.queries.keys())
        if len(query_ids) <= n_queries:
            logger.warning(f"Dataset has only {len(query_ids)} queries, using all of them")
            return self.queries
        
        sampled_ids = np.random.choice(query_ids, size=n_queries, replace=False)
        sampled_queries = {qid: self.queries[qid] for qid in sampled_ids}
        
        logger.info(f"Sampled {len(sampled_queries)} queries from {len(self.queries)} total")
        return sampled_queries
    
    def capture_bm25_boundaries(self, queries: Dict[str, str], top_k: int = 100) -> Dict[str, float]:
        """
        Capture BM25 score boundaries across all sampled queries.
        
        Args:
            queries: Dictionary of query_id -> query_text
            top_k: Number of results to retrieve per query
            
        Returns:
            Dictionary with min_score and max_score
        """
        logger.info(f"Capturing BM25 score boundaries across {len(queries)} queries (top_k={top_k})")
        
        all_scores = []
        processed = 0
        
        for query_id, query_text in queries.items():
            try:
                results = self.bm25_retriever.search(query_text, top_k=top_k)
                scores = [r["score"] for r in results if "score" in r]
                all_scores.extend(scores)
                
                processed += 1
                if processed % 100 == 0:
                    logger.info(f"Processed {processed}/{len(queries)} queries for BM25 boundaries")
                    
            except Exception as e:
                logger.warning(f"Failed to process query {query_id}: {e}")
                continue
        
        if not all_scores:
            raise RuntimeError("No scores captured from BM25 retriever")
        
        min_score = float(np.min(all_scores))
        max_score = float(np.max(all_scores))
        
        boundaries = {
            "min_score": min_score,
            "max_score": max_score,
            "total_scores": len(all_scores),
            "queries_processed": processed
        }
        
        logger.info(f"BM25 boundaries: min={min_score:.6f}, max={max_score:.6f} (from {len(all_scores)} scores)")
        return boundaries
    
    def capture_semantic_boundaries(self, queries: Dict[str, str], top_k: int = 100) -> Dict[str, float]:
        """
        Capture semantic score boundaries across all sampled queries.
        
        Args:
            queries: Dictionary of query_id -> query_text
            top_k: Number of results to retrieve per query
            
        Returns:
            Dictionary with min_score and max_score
        """
        logger.info(f"Capturing semantic score boundaries across {len(queries)} queries (top_k={top_k})")
        
        all_scores = []
        processed = 0
        
        for query_id, query_text in queries.items():
            try:
                results = self.semantic_retriever.search(query_text, top_k=top_k)
                scores = [r["score"] for r in results if "score" in r]
                all_scores.extend(scores)
                
                processed += 1
                if processed % 100 == 0:
                    logger.info(f"Processed {processed}/{len(queries)} queries for semantic boundaries")
                    
            except Exception as e:
                logger.warning(f"Failed to process query {query_id}: {e}")
                continue
        
        if not all_scores:
            raise RuntimeError("No scores captured from semantic retriever")
        
        min_score = float(np.min(all_scores))
        max_score = float(np.max(all_scores))
        
        boundaries = {
            "min_score": min_score,
            "max_score": max_score,
            "total_scores": len(all_scores),
            "queries_processed": processed
        }
        
        logger.info(f"Semantic boundaries: min={min_score:.6f}, max={max_score:.6f} (from {len(all_scores)} scores)")
        return boundaries
    
    def capture_all_boundaries(self, n_queries: int = 1000, top_k: int = 100, 
                              random_state: int = 42) -> Dict[str, Any]:
        """
        Capture boundaries for both BM25 and semantic retrievers.
        
        Args:
            n_queries: Number of queries to sample
            top_k: Number of results to retrieve per query per method
            random_state: Random seed for reproducibility
            
        Returns:
            Complete boundary information for both methods
        """
        logger.info(f"Starting boundary capture with {n_queries} queries, top_k={top_k}")
        
        # Sample queries
        sampled_queries = self.sample_queries(n_queries, random_state)
        
        # Capture boundaries
        bm25_boundaries = self.capture_bm25_boundaries(sampled_queries, top_k)
        semantic_boundaries = self.capture_semantic_boundaries(sampled_queries, top_k)
        
        # Compile results
        results = {
            "metadata": {
                "dataset": self.dataset_name,
                "dataset_beir_name": ALL_DATASETS[self.dataset_name],
                "semantic_index_type": self.index_type,
                "n_queries_sampled": len(sampled_queries),
                "n_queries_requested": n_queries,
                "top_k": top_k,
                "random_state": random_state,
                "capture_date": datetime.now().isoformat(),
                "total_queries_in_dataset": len(self.queries)
            },
            "bm25": bm25_boundaries,
            "semantic": semantic_boundaries,
            "sampled_query_ids": list(sampled_queries.keys())
        }
        
        # Add some summary statistics
        results["summary"] = {
            "bm25_range": bm25_boundaries["max_score"] - bm25_boundaries["min_score"],
            "semantic_range": semantic_boundaries["max_score"] - semantic_boundaries["min_score"],
            "total_scores_captured": bm25_boundaries["total_scores"] + semantic_boundaries["total_scores"]
        }
        
        logger.info("Boundary capture complete!")
        logger.info(f"BM25 range: [{bm25_boundaries['min_score']:.6f}, {bm25_boundaries['max_score']:.6f}]")
        logger.info(f"Semantic range: [{semantic_boundaries['min_score']:.6f}, {semantic_boundaries['max_score']:.6f}]")
        
        return results
    
    def save_boundaries(self, boundaries: Dict[str, Any], output_path: Path = None) -> Path:
        """
        Save captured boundaries to JSON file.
        
        Args:
            boundaries: Boundary data to save
            output_path: Optional custom output path
            
        Returns:
            Path where boundaries were saved
        """
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"score_boundaries_{self.dataset_name}_{self.index_type}_{timestamp}.json"
            output_path = RESULTS_DIR / "score_boundaries" / filename
        
        # Ensure directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save boundaries
        with open(output_path, "w") as f:
            json.dump(boundaries, f, indent=2, default=str)
        
        logger.info(f"Score boundaries saved to: {output_path}")
        return output_path


def main():
    """Main entry point for boundary capture script."""
    parser = argparse.ArgumentParser(description="Capture theoretical score boundaries for TM2C2 normalization")
    
    parser.add_argument("--dataset", type=str, default="msmarco",
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset to use for boundary capture")
    
    parser.add_argument("--n-queries", type=int, default=1000,
                       help="Number of queries to sample")
    
    parser.add_argument("--top-k", type=int, default=100,
                       help="Number of results to retrieve per query per method")
    
    parser.add_argument("--index-type", type=str, default="IVFPQ",
                       choices=["FlatL2", "IVFPQ", "LanceDB"],
                       help="Type of semantic index to use")
    
    parser.add_argument("--random-state", type=int, default=42,
                       help="Random seed for query sampling")
    
    parser.add_argument("--output", type=Path, default=None,
                       help="Custom output path for boundaries file")
    
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    logger.info("Starting TM2C2 score boundary capture")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Queries to sample: {args.n_queries}")
    logger.info(f"Top-k per method: {args.top_k}")
    logger.info(f"Semantic index type: {args.index_type}")
    logger.info(f"Random state: {args.random_state}")
    
    try:
        # Initialize boundary capture
        boundary_capture = ScoreBoundaryCapture(
            dataset_name=args.dataset,
            index_type=args.index_type
        )
        
        # Capture boundaries
        boundaries = boundary_capture.capture_all_boundaries(
            n_queries=args.n_queries,
            top_k=args.top_k,
            random_state=args.random_state
        )
        
        # Save results
        output_path = boundary_capture.save_boundaries(boundaries, args.output)
        
        # Display summary
        print(f"\n{'='*80}")
        print(f"TM2C2 SCORE BOUNDARY CAPTURE COMPLETE")
        print(f"{'='*80}")
        print(f"Dataset: {args.dataset} ({ALL_DATASETS[args.dataset]})")
        print(f"Queries sampled: {boundaries['metadata']['n_queries_sampled']}")
        print(f"Semantic index: {args.index_type}")
        print(f"\nBM25 Boundaries:")
        print(f"  Min: {boundaries['bm25']['min_score']:.8f}")
        print(f"  Max: {boundaries['bm25']['max_score']:.8f}")
        print(f"  Range: {boundaries['summary']['bm25_range']:.8f}")
        print(f"  Scores captured: {boundaries['bm25']['total_scores']:,}")
        print(f"\nSemantic Boundaries:")
        print(f"  Min: {boundaries['semantic']['min_score']:.8f}")
        print(f"  Max: {boundaries['semantic']['max_score']:.8f}")
        print(f"  Range: {boundaries['summary']['semantic_range']:.8f}")
        print(f"  Scores captured: {boundaries['semantic']['total_scores']:,}")
        print(f"\nResults saved to: {output_path}")
        print(f"{'='*80}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Boundary capture failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())