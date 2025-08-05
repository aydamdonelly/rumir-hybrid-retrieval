import logging
import json
from typing import List, Dict, Any, Optional
from collections import defaultdict
from pathlib import Path

from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from ..config import RETRIEVAL_CONFIG, RESULTS_DIR

logger = logging.getLogger(__name__)


class TM2C2Retriever(BaseRetriever):
    """
    TM2C2 (Theoretical Min-Max Convex Combination) retriever.
    
    Combines BM25 and semantic results using:
    1. Theoretical min-max normalization (using pre-computed theoretical boundaries)
    2. Convex combination (weighted average)
    
    This approach uses theoretical boundaries instead of empirical min/max from 
    the current result set, providing more stable normalization across queries.
    """
    
    def __init__(self, 
                 dataset_name: str,
                 alpha: float = 0.5,
                 index_type: str = None,
                 boundaries_file: str = None,
                 **kwargs):
        """
        Initialize TM2C2 retriever.
        
        Args:
            dataset_name: Name of the dataset
            alpha: Weight for lexical (BM25) scores. Semantic weight = 1-alpha
            index_type: Type of semantic index to use
            boundaries_file: Path to file containing theoretical score boundaries
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        self.alpha = alpha
        self.semantic_weight = 1.0 - alpha
        self.index_type = index_type or "IVFPQ"
        
        # Initialize component retrievers
        self.bm25_retriever = BM25Retriever(dataset_name=dataset_name)
        self.semantic_retriever = SemanticRetriever(dataset_name=dataset_name, index_type=self.index_type)
        
        # Load theoretical boundaries
        self.boundaries = self._load_theoretical_boundaries(boundaries_file)
        
        logger.info(f"TM2C2Retriever initialized for: {dataset_name}")
        logger.info(f"Weights - BM25: {self.alpha:.2f}, Semantic: {self.semantic_weight:.2f}")
        logger.info(f"Using theoretical boundaries from: {self.boundaries.get('source', 'default')}")
        logger.info(f"BM25 boundaries: [{self.boundaries['bm25']['min_score']:.6f}, {self.boundaries['bm25']['max_score']:.6f}] (range: {self.boundaries['bm25']['max_score'] - self.boundaries['bm25']['min_score']:.6f})")
        logger.info(f"Semantic boundaries: [{self.boundaries['semantic']['min_score']:.6f}, {self.boundaries['semantic']['max_score']:.6f}] (range: {self.boundaries['semantic']['max_score'] - self.boundaries['semantic']['min_score']:.6f})")
        
        if self.boundaries.get('source') == 'integrated_msmarco_boundaries':
            logger.info("🎯 Using integrated MS MARCO boundaries from 1000-query analysis (100K scores each)")
    
    def _load_theoretical_boundaries(self, boundaries_file: str = None) -> Dict[str, Any]:
        """
        Load theoretical score boundaries for normalization.
        
        Args:
            boundaries_file: Optional path to boundaries file
            
        Returns:
            Dictionary containing theoretical boundaries for both retrievers
        """
        if boundaries_file:
            boundaries_path = Path(boundaries_file)
        else:
            # Look for default boundaries file for this dataset
            boundaries_dir = RESULTS_DIR / "score_boundaries"
            pattern = f"score_boundaries_{self.dataset_name}_{self.index_type}_*.json"
            
            if boundaries_dir.exists():
                boundary_files = list(boundaries_dir.glob(pattern))
                if boundary_files:
                    # Use the most recent file
                    boundaries_path = max(boundary_files, key=lambda p: p.stat().st_mtime)
                    logger.info(f"Using most recent boundaries file: {boundaries_path}")
                else:
                    boundaries_path = None
            else:
                boundaries_path = None
        
        if boundaries_path and boundaries_path.exists():
            try:
                with open(boundaries_path, 'r') as f:
                    boundaries = json.load(f)
                
                # Validate boundaries structure
                required_keys = ['bm25', 'semantic']
                for key in required_keys:
                    if key not in boundaries:
                        raise ValueError(f"Missing '{key}' boundaries")
                    if 'min_score' not in boundaries[key] or 'max_score' not in boundaries[key]:
                        raise ValueError(f"Missing min_score/max_score in '{key}' boundaries")
                
                boundaries['source'] = str(boundaries_path)
                logger.info(f"Loaded theoretical boundaries from: {boundaries_path}")
                return boundaries
                
            except Exception as e:
                logger.warning(f"Failed to load boundaries from {boundaries_path}: {e}")
        
        # Use actual captured boundaries from MS MARCO as defaults
        logger.info(f"Using integrated theoretical boundaries from MS MARCO analysis")
        default_boundaries = {
            "bm25": {
                "min_score": 6.09183741,
                "max_score": 97.34327698,
            },
            "semantic": {
                "min_score": 0.47054469,
                "max_score": 0.66138862,
            },
            "metadata": {
                "dataset": "msmarco_integrated",
                "note": "Integrated boundaries from MS MARCO 1000-query analysis",
                "scores_captured": {
                    "bm25": 100000,
                    "semantic": 100000
                },
                "ranges": {
                    "bm25": 91.25143957,
                    "semantic": 0.19084393
                }
            },
            "source": "integrated_msmarco_boundaries"
        }
        
        return default_boundaries
    
    def search(self, 
               query: str, 
               top_k: int = 10,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using TM2C2 fusion of BM25 and semantic results.
        
        Args:
            query: Query string
            top_k: Number of results to retrieve from each method and return
            **kwargs: Additional search parameters
            
        Returns:
            List of results with TM2C2 fusion scores
        """
        try:
            logger.info(f"TM2C2: Retrieving top-{top_k} from BM25 and top-{top_k} from Semantic")
            
            # Get top_k from both retrievers
            bm25_results = self.bm25_retriever.search(
                query=query,
                top_k=top_k,
                **kwargs
            )
            
            semantic_results = self.semantic_retriever.search(
                query=query,
                top_k=top_k,
                **kwargs
            )
            
            # Apply TM2C2 fusion
            fused_results = self._tm2c2_fusion(
                bm25_results=bm25_results,
                semantic_results=semantic_results,
                alpha=self.alpha
            )
            
            # Take top-k from fused results
            final_results = fused_results[:top_k]
            
            formatted_results = self._format_results(
                final_results,
                normalize_scores=False,  # Scores are already normalized in fusion
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"TM2C2 search returned {len(formatted_results)} results for: '{query}'")
            logger.info(f"  BM25 contributed: {len([r for r in final_results if 'bm25' in r.get('fusion_sources', [])])}")
            logger.info(f"  Semantic contributed: {len([r for r in final_results if 'semantic' in r.get('fusion_sources', [])])}")
            logger.info(f"  Both contributed: {len([r for r in final_results if len(r.get('fusion_sources', [])) > 1])}")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"TM2C2 search failed for query '{query}': {e}")
            return []
    
    def _tm2c2_fusion(self, 
                      bm25_results: List[Dict[str, Any]],
                      semantic_results: List[Dict[str, Any]],
                      alpha: float) -> List[Dict[str, Any]]:
        """
        Apply TM2C2 fusion to combine BM25 and semantic results.
        
        Args:
            bm25_results: Results from BM25 retriever
            semantic_results: Results from semantic retriever
            alpha: Weight for BM25 scores (semantic weight = 1-alpha)
            
        Returns:
            List of fused results sorted by TM2C2 score
        """
        # Apply theoretical min-max normalization
        bm25_normalized = self._theoretical_normalize(bm25_results, "bm25")
        semantic_normalized = self._theoretical_normalize(semantic_results, "semantic")
        
        # Collect all chunks and their scores
        chunk_scores = defaultdict(dict)
        chunk_data = {}
        
        # Process BM25 results
        for result in bm25_normalized:
            chunk_id = result.get("chunk_id", f"{result['doc_id']}_0")
            chunk_scores[chunk_id]["bm25"] = {
                "theoretical_normalized_score": result["theoretical_normalized_score"],
                "original_score": result["score"]
            }
            chunk_data[chunk_id] = result.copy()
        
        # Process semantic results
        for result in semantic_normalized:
            chunk_id = result.get("chunk_id", f"{result['doc_id']}_0")
            chunk_scores[chunk_id]["semantic"] = {
                "theoretical_normalized_score": result["theoretical_normalized_score"],
                "original_score": result["score"]
            }
            
            # If chunk not seen in BM25, add it to chunk_data
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = result.copy()
        
        # Compute TM2C2 scores (convex combination)
        fused_results = []
        for chunk_id, scores in chunk_scores.items():
            bm25_score = scores.get("bm25", {}).get("theoretical_normalized_score", 0.0)
            semantic_score = scores.get("semantic", {}).get("theoretical_normalized_score", 0.0)
            
            # Convex combination: alpha * bm25 + (1-alpha) * semantic
            tm2c2_score = alpha * bm25_score + (1.0 - alpha) * semantic_score
            
            # Track which sources contributed
            fusion_sources = []
            fusion_details = {}
            
            if "bm25" in scores:
                fusion_sources.append("bm25")
                fusion_details["bm25"] = scores["bm25"]
            
            if "semantic" in scores:
                fusion_sources.append("semantic")
                fusion_details["semantic"] = scores["semantic"]
            
            result = chunk_data[chunk_id].copy()
            result.update({
                "score": tm2c2_score,
                "fusion_sources": fusion_sources,
                "fusion_details": fusion_details,
                "retriever_type": "tm2c2",
                "alpha": alpha,
                "semantic_weight": 1.0 - alpha,
                "num_sources": len(fusion_sources),
                "bm25_contribution": alpha * bm25_score,
                "semantic_contribution": (1.0 - alpha) * semantic_score,
                "normalization_type": "theoretical_min_max"
            })
            
            fused_results.append(result)
        
        # Sort by TM2C2 score (descending)
        fused_results.sort(key=lambda x: x["score"], reverse=True)
        
        return fused_results
    
    def _theoretical_normalize(self, results: List[Dict[str, Any]], method: str) -> List[Dict[str, Any]]:
        """
        Apply theoretical min-max normalization using pre-computed boundaries.
        
        Args:
            results: List of results with "score" field
            method: Method name ("bm25" or "semantic") to get correct boundaries
            
        Returns:
            List of results with "theoretical_normalized_score" field added
        """
        if not results:
            return results
        
        # Create a copy to avoid modifying original results
        normalized_results = [r.copy() for r in results]
        
        # Get theoretical boundaries for this method
        boundaries = self.boundaries[method]
        theoretical_min = boundaries["min_score"]
        theoretical_max = boundaries["max_score"]
        
        # Check for degenerate case
        if theoretical_max == theoretical_min:
            logger.warning(f"Theoretical min equals max for {method}: {theoretical_min}")
            for result in normalized_results:
                result["theoretical_normalized_score"] = 1.0
            return normalized_results
        
        # Apply theoretical min-max normalization
        for result in normalized_results:
            score = result["score"]
            
            # Clamp score to theoretical boundaries (in case we see scores outside the range)
            clamped_score = max(theoretical_min, min(theoretical_max, score))
            
            # Normalize: (score - theoretical_min) / (theoretical_max - theoretical_min)
            normalized = (clamped_score - theoretical_min) / (theoretical_max - theoretical_min)
            result["theoretical_normalized_score"] = normalized
            
            # Track if clamping occurred
            if score != clamped_score:
                result["score_clamped"] = True
                result["original_unclamped_score"] = score
        
        return normalized_results
    
    def get_component_results(self, 
                             query: str,
                             top_k: int = 10) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get results from individual component retrievers.
        
        Args:
            query: Query string
            top_k: Number of results to retrieve from each component
            
        Returns:
            Dictionary with BM25 and semantic results
        """
        return {
            "bm25": self.bm25_retriever.search(query, top_k=top_k),
            "semantic": self.semantic_retriever.search(query, top_k=top_k)
        }
    
    def analyze_fusion(self, 
                      query: str,
                      top_k: int = 10) -> Dict[str, Any]:
        """
        Analyze the TM2C2 fusion process for a given query.
        
        Args:
            query: Query string
            top_k: Number of results to analyze
            
        Returns:
            Analysis of TM2C2 fusion process including normalization and score distributions
        """
        # Get component results
        component_results = self.get_component_results(query, top_k=top_k)
        bm25_results = component_results["bm25"]
        semantic_results = component_results["semantic"]
        
        # Get fusion results
        fusion_results = self.search(query, top_k=top_k)
        
        # Analyze normalization effects
        bm25_scores = [r["score"] for r in bm25_results]
        semantic_scores = [r["score"] for r in semantic_results]
        
        bm25_normalized = self._theoretical_normalize(bm25_results, "bm25")
        semantic_normalized = self._theoretical_normalize(semantic_results, "semantic")
        
        bm25_norm_scores = [r["theoretical_normalized_score"] for r in bm25_normalized]
        semantic_norm_scores = [r["theoretical_normalized_score"] for r in semantic_normalized]
        
        # Analyze overlap
        bm25_chunks = set(r.get("chunk_id", f"{r['doc_id']}_0") for r in bm25_results)
        semantic_chunks = set(r.get("chunk_id", f"{r['doc_id']}_0") for r in semantic_results)
        fusion_chunks = set(r.get("chunk_id", f"{r['doc_id']}_0") for r in fusion_results)
        
        overlap = bm25_chunks & semantic_chunks
        bm25_only = bm25_chunks - semantic_chunks
        semantic_only = semantic_chunks - bm25_chunks
        
        return {
            "query": query,
            "fusion_config": {
                "alpha": self.alpha,
                "semantic_weight": self.semantic_weight,
                "fusion_type": "tm2c2",
                "normalization": "theoretical_min_max"
            },
            "theoretical_boundaries": self.boundaries,
            "component_stats": {
                "bm25_results": len(bm25_results),
                "semantic_results": len(semantic_results),
                "total_unique": len(bm25_chunks | semantic_chunks)
            },
            "score_analysis": {
                "bm25_original_range": [min(bm25_scores), max(bm25_scores)] if bm25_scores else [0, 0],
                "bm25_normalized_range": [min(bm25_norm_scores), max(bm25_norm_scores)] if bm25_norm_scores else [0, 0],
                "semantic_original_range": [min(semantic_scores), max(semantic_scores)] if semantic_scores else [0, 0],
                "semantic_normalized_range": [min(semantic_norm_scores), max(semantic_norm_scores)] if semantic_norm_scores else [0, 0],
            },
            "overlap_analysis": {
                "overlapping_chunks": len(overlap),
                "bm25_only_chunks": len(bm25_only),
                "semantic_only_chunks": len(semantic_only),
                "overlap_percentage": len(overlap) / len(bm25_chunks | semantic_chunks) * 100 if (bm25_chunks | semantic_chunks) else 0
            },
            "fusion_stats": {
                "final_results": len(fusion_results),
                "sources_distribution": {
                    "both_sources": len([r for r in fusion_results if len(r.get("fusion_sources", [])) > 1]),
                    "bm25_only": len([r for r in fusion_results if r.get("fusion_sources") == ["bm25"]]),
                    "semantic_only": len([r for r in fusion_results if r.get("fusion_sources") == ["semantic"]])
                }
            }
        }
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about this retriever."""
        return {
            "retriever_type": "TM2C2",
            "dataset_name": self.dataset_name,
            "alpha": self.alpha,
            "semantic_weight": self.semantic_weight,
            "index_type": self.index_type,
            "boundaries_source": self.boundaries.get("source", "unknown"),
            "components": {
                "bm25": self.bm25_retriever.get_retriever_info(),
                "semantic": self.semantic_retriever.get_retriever_info()
            },
            "features": {
                "fusion_algorithm": "Theoretical Min-Max Convex Combination",
                "normalization": "Theoretical Min-Max",
                "combines_lexical_semantic": True,
                "configurable_weights": True,
                "uses_theoretical_boundaries": True,
                "analysis_tools": True
            }
        }


# Specific TM2C2 implementations
class BalancedTM2C2Retriever(TM2C2Retriever):
    """Balanced TM2C2 with equal weights (0.5/0.5)."""
    
    def __init__(self, dataset_name: str, index_type: str = None, boundaries_file: str = None, **kwargs):
        super().__init__(dataset_name, alpha=0.5, index_type=index_type, boundaries_file=boundaries_file, **kwargs)


class SemanticHeavyTM2C2Retriever(TM2C2Retriever):
    """Semantic-heavy TM2C2 (0.3 BM25 / 0.7 Semantic)."""
    
    def __init__(self, dataset_name: str, index_type: str = None, boundaries_file: str = None, **kwargs):
        super().__init__(dataset_name, alpha=0.3, index_type=index_type, boundaries_file=boundaries_file, **kwargs)


class BM25HeavyTM2C2Retriever(TM2C2Retriever):
    """BM25-heavy TM2C2 (0.7 BM25 / 0.3 Semantic)."""
    
    def __init__(self, dataset_name: str, index_type: str = None, boundaries_file: str = None, **kwargs):
        super().__init__(dataset_name, alpha=0.7, index_type=index_type, boundaries_file=boundaries_file, **kwargs)