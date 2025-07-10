"""
Weighted Fusion Retriever
Combines BM25 and semantic scores with configurable weights and min-max normalization.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from collections import defaultdict

from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .normalization_utils import min_max_normalize
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class WeightedFusionRetriever(BaseRetriever):
    """
    Weighted fusion retriever combining BM25 and semantic search with min-max normalization.
    """
    
    def __init__(self, 
                 dataset_name: str,
                 bm25_weight: float = None,
                 semantic_weight: float = None,
                 config_name: str = None,
                 index_type: str = None,
                 **kwargs):
        """
        Initialize weighted fusion retriever.
        
        Args:
            dataset_name: Name of the dataset
            bm25_weight: Weight for BM25 scores (overrides config)
            semantic_weight: Weight for semantic scores (overrides config)
            config_name: Name of predefined config (e.g., "balanced", "bm25_heavy")
            index_type: Type of FAISS index to use for semantic retriever
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        # Determine weights
        if bm25_weight is not None and semantic_weight is not None:
            self.bm25_weight = bm25_weight
            self.semantic_weight = semantic_weight
        else:
            # Use predefined config
            config_name = config_name or RETRIEVAL_CONFIG["weighted_fusion_default"]
            if config_name in RETRIEVAL_CONFIG["weighted_fusion_configs"]:
                config = RETRIEVAL_CONFIG["weighted_fusion_configs"][config_name]
                self.bm25_weight = config["bm25_weight"]
                self.semantic_weight = config["semantic_weight"]
            else:
                # Default to balanced
                self.bm25_weight = 0.5
                self.semantic_weight = 0.5
        
        # Normalize weights
        total_weight = self.bm25_weight + self.semantic_weight
        self.bm25_weight /= total_weight
        self.semantic_weight /= total_weight
        
        # Initialize component retrievers
        self.bm25_retriever = BM25Retriever(dataset_name=dataset_name)
        self.semantic_retriever = SemanticRetriever(dataset_name=dataset_name, index_type=index_type)
        
        logger.info(f"WeightedFusionRetriever initialized for: {dataset_name}")
        logger.info(f"Weights: BM25={self.bm25_weight:.2f}, Semantic={self.semantic_weight:.2f}")
        logger.info("Using min-max normalization")
    
    def search(self, 
               query: str, 
               top_k: int = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using weighted fusion of BM25 and semantic scores.
        
        Args:
            query: Search query
            top_k: Final number of results (default from config)
            **kwargs: Additional parameters
            
        Returns:
            List of fused search results
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG["weighted_fusion_top_k"]
        
        try:
            # Get top_k from both retrievers as requested
            logger.info(f"Weighted fusion: Retrieving top-{top_k} from BM25 and top-{top_k} from Semantic")
            
            bm25_results = self.bm25_retriever.search(query, top_k=top_k, **kwargs)
            semantic_results = self.semantic_retriever.search(query, top_k=top_k, **kwargs)
            
            # Apply weighted fusion with simple min-max normalization
            fused_results = self._weighted_fusion(
                bm25_results=bm25_results,
                semantic_results=semantic_results,
                bm25_weight=self.bm25_weight,
                semantic_weight=self.semantic_weight
            )
            
            # Take top-k from fused results
            final_results = fused_results[:top_k]
            
            # Format results (no additional normalization needed)
            formatted_results = self._format_results(
                final_results,
                normalize_scores=False,  # Already normalized in fusion
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"Weighted fusion returned {len(formatted_results)} results for: '{query}'")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Weighted fusion failed for query '{query}': {e}")
            return []
    
    def _weighted_fusion(self,
                        bm25_results: List[Dict[str, Any]],
                        semantic_results: List[Dict[str, Any]],
                        bm25_weight: float,
                        semantic_weight: float) -> List[Dict[str, Any]]:
        """
        Apply weighted fusion with simple min-max normalization.
        
        Args:
            bm25_results: Results from BM25 search
            semantic_results: Results from semantic search
            bm25_weight: Weight for BM25 scores
            semantic_weight: Weight for semantic scores
            
        Returns:
            Fused and ranked results
        """
        # Extract and normalize scores
        bm25_scores = [r.get("score", 0.0) for r in bm25_results]
        semantic_scores = [r.get("score", 0.0) for r in semantic_results]
        
        bm25_normalized = min_max_normalize(bm25_scores)
        semantic_normalized = min_max_normalize(semantic_scores)
        
        # Update results with normalized scores
        for result, norm_score in zip(bm25_results, bm25_normalized):
            result["normalized_score"] = norm_score
        
        for result, norm_score in zip(semantic_results, semantic_normalized):
            result["normalized_score"] = norm_score
        
        # Create lookup dictionaries
        bm25_lookup = {r["chunk_id"]: r for r in bm25_results}
        semantic_lookup = {r["chunk_id"]: r for r in semantic_results}
        
        # Collect all unique chunks
        all_chunk_ids = set(bm25_lookup.keys()) | set(semantic_lookup.keys())
        
        # Calculate weighted scores
        fused_results = []
        
        for chunk_id in all_chunk_ids:
            # Get normalized scores from both methods (0 if not found)
            bm25_score = 0.0
            semantic_score = 0.0
            
            chunk_data = None
            fusion_sources = []
            
            if chunk_id in bm25_lookup:
                bm25_result = bm25_lookup[chunk_id]
                bm25_score = bm25_result.get("normalized_score", 0.0)
                chunk_data = bm25_result.copy()
                fusion_sources.append("bm25")
            
            if chunk_id in semantic_lookup:
                semantic_result = semantic_lookup[chunk_id]
                semantic_score = semantic_result.get("normalized_score", 0.0)
                if chunk_data is None:
                    chunk_data = semantic_result.copy()
                fusion_sources.append("semantic")
            
            # Calculate weighted fusion score
            weighted_score = (bm25_weight * bm25_score) + (semantic_weight * semantic_score)
            
            # Create fused result
            result = chunk_data.copy()
            result.update({
                "score": weighted_score,
                "fusion_sources": fusion_sources,
                "retriever_type": "weighted_fusion",
                "num_sources": len(fusion_sources)
            })
            
            fused_results.append(result)
        
        # Sort by weighted score (descending)
        fused_results.sort(key=lambda x: x["score"], reverse=True)
        
        return fused_results
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """
        Get information about this weighted fusion retriever.
        
        Returns:
            Retriever metadata
        """
        return {
            "retriever_type": "WeightedFusion",
            "dataset_name": self.dataset_name,
            "weights": {
                "bm25": self.bm25_weight,
                "semantic": self.semantic_weight
            },
            "normalization": "min_max",
            "components": {
                "bm25": self.bm25_retriever.get_retriever_info(),
                "semantic": self.semantic_retriever.get_retriever_info()
            },
            "features": {
                "score_normalization": True,
                "configurable_weights": True,
                "combines_lexical_semantic": True
            }
        } 