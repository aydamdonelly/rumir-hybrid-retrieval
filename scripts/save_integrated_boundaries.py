#!/usr/bin/env python3
"""
Save the integrated MS MARCO boundaries as a JSON file for TM2C2 usage.
"""

import json
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import RESULTS_DIR

def save_integrated_boundaries():
    """Save the integrated MS MARCO boundaries to JSON file."""
    
    boundaries = {
        "metadata": {
            "dataset": "msmarco",
            "dataset_beir_name": "msmarco",
            "semantic_index_type": "IVFPQ",
            "n_queries_sampled": 1000,
            "n_queries_requested": 1000,
            "top_k": 100,
            "random_state": 42,
            "capture_date": "2025-01-05T00:00:00",  # Approximate date
            "total_queries_in_dataset": "Unknown",
            "integration_note": "Boundaries integrated directly from provided results"
        },
        "bm25": {
            "min_score": 6.09183741,
            "max_score": 97.34327698,
            "total_scores": 100000,
            "queries_processed": 1000
        },
        "semantic": {
            "min_score": 0.47054469,
            "max_score": 0.66138862,
            "total_scores": 100000,
            "queries_processed": 1000
        },
        "summary": {
            "bm25_range": 91.25143957,
            "semantic_range": 0.19084393,
            "total_scores_captured": 200000
        }
    }
    
    # Create output directory
    output_dir = RESULTS_DIR / "score_boundaries"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save boundaries
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"score_boundaries_msmarco_IVFPQ_integrated_{timestamp}.json"
    
    with open(output_path, "w") as f:
        json.dump(boundaries, f, indent=2)
    
    print(f"✅ Integrated MS MARCO boundaries saved to: {output_path}")
    print(f"\n📊 Boundary Summary:")
    print(f"BM25 Range: [{boundaries['bm25']['min_score']:.8f}, {boundaries['bm25']['max_score']:.8f}]")
    print(f"Semantic Range: [{boundaries['semantic']['min_score']:.8f}, {boundaries['semantic']['max_score']:.8f}]")
    print(f"Total Scores: {boundaries['summary']['total_scores_captured']:,}")
    
    return output_path

if __name__ == "__main__":
    save_integrated_boundaries()