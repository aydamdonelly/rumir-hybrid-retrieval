"""
Threshold Replacement Retriever
Uses cross-encoder score percentiles to replace weak semantic results with strong BM25 results.
"""

import logging
from typing import List, Dict, Any, Optional
import numpy as np

from .base import BaseRetriever
from .bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class ThresholdReplacementRetriever(BaseRetriever):
    """
    Threshold-based replacement retriever.
    Replaces weak semantic results with BM25 results that exceed a CE score percentile.
    """
    
    def __init__(self, 
                 dataset_name: str,
                 percentile: int = None,
                 cross_encoder_evaluator = None,
                 ce_model: str = None,
                 nvidia_api_key: str = None,
                 **kwargs):
        """
        Initialize threshold replacement retriever.
        
        Args:
            dataset_name: Name of the dataset
            percentile: Percentile threshold (e.g., 50, 75, 90)
            cross_encoder_evaluator: Pre-initialized CE evaluator (optional)
            ce_model: Which CE model to use ("minilm" or "nvidia")
            nvidia_api_key: NVIDIA API key for CE scoring
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        self.percentile = percentile or RETRIEVAL_CONFIG["threshold_default_percentile"]
        self.ce_model = ce_model or RETRIEVAL_CONFIG.get("reranking_ce_model", "minilm")
        
        # Initialize component retrievers
        self.bm25_retriever = BM25Retriever(dataset_name=dataset_name)
        self.semantic_retriever = SemanticRetriever(dataset_name=dataset_name)
        
        # Initialize cross-encoder evaluator if not provided
        if cross_encoder_evaluator is None:
            # Import here to avoid circular import
            from ..evaluation.cross_encoders import CrossEncoderEvaluator
            
            use_nvidia = self.ce_model == "nvidia" and nvidia_api_key is not None
            use_minilm = self.ce_model == "minilm"
            
            self.ce_evaluator = CrossEncoderEvaluator(
                nvidia_api_key=nvidia_api_key,
                use_nvidia=use_nvidia,
                use_minilm=use_minilm
            )
        else:
            self.ce_evaluator = cross_encoder_evaluator
        
        logger.info(f"ThresholdReplacementRetriever initialized for: {dataset_name}")
        logger.info(f"Percentile: {self.percentile}th, CE Model: {self.ce_model}")
    
    def search(self, 
               query: str, 
               top_k: int = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using threshold-based replacement strategy.
        
        Args:
            query: Search query
            top_k: Final number of results (default from config)
            **kwargs: Additional parameters
            
        Returns:
            List of search results with threshold replacement applied
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG["threshold_top_k"]
        
        try:
            # Get results from both retrievers - use specified top_k
            logger.info(f"Threshold replacement: Retrieving top-{top_k} from each method")
            
            semantic_results = self.semantic_retriever.search(query, top_k=top_k, **kwargs)
            bm25_results = self.bm25_retriever.search(query, top_k=top_k, **kwargs)
            
            # Add cross-encoder scores
            logger.debug("Adding cross-encoder scores to results...")
            semantic_results = self.ce_evaluator.score_all_results(query, semantic_results)
            bm25_results = self.ce_evaluator.score_all_results(query, bm25_results)
            
            # Apply threshold replacement
            replaced_results = self._threshold_replacement(
                semantic_results=semantic_results,
                bm25_pool=bm25_results,
                percentile=self.percentile,
                ce_model=self.ce_model
            )
            
            # Take top-k from replaced results
            final_results = replaced_results[:top_k]
            
            # Format results (no additional normalization needed)
            formatted_results = self._format_results(
                final_results,
                normalize_scores=False,  # No normalization for threshold replacement
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"Threshold replacement returned {len(formatted_results)} results for: '{query}'")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Threshold replacement failed for query '{query}': {e}")
            return []
    
    def _threshold_replacement(self,
                              semantic_results: List[Dict[str, Any]],
                              bm25_pool: List[Dict[str, Any]],
                              percentile: int,
                              ce_model: str) -> List[Dict[str, Any]]:
        """
        Apply threshold-based replacement strategy.
        
        Args:
            semantic_results: Initial semantic results (to be potentially replaced)
            bm25_pool: Pool of BM25 results for replacement
            percentile: Percentile threshold (e.g., 75)
            ce_model: Which CE model scores to use
            
        Returns:
            Results after threshold replacement
        """
        # Determine which CE score field to use
        ce_score_field = f"{ce_model}_ce_score"
        
        # Extract CE scores from semantic results
        semantic_ce_scores = []
        for result in semantic_results:
            if ce_score_field in result:
                semantic_ce_scores.append(result[ce_score_field])
        
        if not semantic_ce_scores:
            logger.warning(f"No {ce_model} CE scores found in semantic results, returning original")
            return semantic_results
        
        # Calculate percentile threshold
        threshold = np.percentile(semantic_ce_scores, percentile)
        logger.debug(f"{percentile}th percentile CE score threshold: {threshold:.3f}")
        
        # Find semantic results below threshold
        weak_indices = []
        for i, result in enumerate(semantic_results):
            ce_score = result.get(ce_score_field, float('inf'))
            if ce_score < threshold:
                weak_indices.append(i)
        
        logger.debug(f"Found {len(weak_indices)} semantic results below threshold")
        
        # Find BM25 results above threshold (not already in semantic results)
        semantic_chunk_ids = {r["chunk_id"] for r in semantic_results}
        strong_bm25_candidates = []
        
        for bm25_result in bm25_pool:
            ce_score = bm25_result.get(ce_score_field, -float('inf'))
            if (ce_score >= threshold and 
                bm25_result["chunk_id"] not in semantic_chunk_ids):
                strong_bm25_candidates.append(bm25_result)
        
        # Sort BM25 candidates by CE score (descending)
        strong_bm25_candidates.sort(key=lambda x: x.get(ce_score_field, 0), reverse=True)
        
        logger.debug(f"Found {len(strong_bm25_candidates)} BM25 candidates above threshold")
        
        # Perform replacements
        replaced_results = semantic_results.copy()
        num_replacements = min(len(weak_indices), len(strong_bm25_candidates))
        
        for i in range(num_replacements):
            weak_idx = weak_indices[i]
            replacement = strong_bm25_candidates[i].copy()
            
            # Mark as replaced
            replacement["replacement_info"] = {
                "replaced": True,
                "original_method": "semantic",
                "original_ce_score": replaced_results[weak_idx].get(ce_score_field, 0),
                "threshold": threshold,
                "percentile": percentile
            }
            
            replaced_results[weak_idx] = replacement
        
        # Re-sort by CE scores after replacement
        replaced_results.sort(key=lambda x: x.get(ce_score_field, 0), reverse=True)
        
        # Update metadata
        for result in replaced_results:
            result["retriever_type"] = "threshold_replacement"
            result["threshold_config"] = {
                "percentile": percentile,
                "threshold": threshold,
                "ce_model": ce_model
            }
        
        logger.info(f"Performed {num_replacements} replacements using {percentile}th percentile threshold")
        
        return replaced_results
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """
        Get information about this threshold replacement retriever.
        
        Returns:
            Retriever metadata
        """
        return {
            "retriever_type": "ThresholdReplacement",
            "dataset_name": self.dataset_name,
            "percentile": self.percentile,
            "ce_model": self.ce_model,
            "components": {
                "primary": "semantic",
                "replacement_pool": "bm25"
            },
            "features": {
                "cross_encoder_based": True,
                "percentile_threshold": True,
                "dynamic_replacement": True
            }
        } 