"""
Reranked Retriever Wrapper
Applies cross-encoder reranking to any base retriever's results.
"""

import logging
from typing import List, Dict, Any, Optional, Union
import numpy as np

from .base import BaseRetriever
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class RerankedRetriever(BaseRetriever):
    """
    Wrapper that adds cross-encoder reranking to any base retriever.
    """
    
    def __init__(self, 
                 base_retriever: BaseRetriever,
                 cross_encoder_evaluator = None,
                 ce_model: str = None,
                 nvidia_api_key: str = None,
                 **kwargs):
        """
        Initialize reranked retriever wrapper.
        
        Args:
            base_retriever: The base retriever to wrap
            cross_encoder_evaluator: Pre-initialized CE evaluator (optional)
            ce_model: Which CE model to use ("minilm" or "nvidia")
            nvidia_api_key: NVIDIA API key for CE scoring
            **kwargs: Additional configuration passed to base class
        """
        # Extract dataset name from base retriever
        dataset_name = base_retriever.dataset_name
        super().__init__(dataset_name, **kwargs)
        
        self.base_retriever = base_retriever
        self.ce_model = ce_model or RETRIEVAL_CONFIG.get("reranking_ce_model", "minilm")
        
        # Get base retriever type for naming
        base_info = base_retriever.get_retriever_info()
        self.base_retriever_type = base_info.get("retriever_type", "Unknown").lower()
        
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
        
        logger.info(f"RerankedRetriever initialized wrapping: {self.base_retriever_type}")
        logger.info(f"CE Model for reranking: {self.ce_model}")
    
    def search(self, 
               query: str, 
               top_k: int = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using base retriever then rerank with cross-encoder.
        
        Args:
            query: Search query
            top_k: Final number of results after reranking
            **kwargs: Additional parameters passed to base retriever
            
        Returns:
            List of reranked search results
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG.get("default_top_k", 10)
        
        try:
            # Get results from base retriever - use specified top_k by default
            rerank_k = kwargs.pop("rerank_k", top_k)  # Default: same as top_k
            include_token_importances = kwargs.pop("include_token_importances", False)
            
            logger.info(f"Reranking: Getting top-{rerank_k} from {self.base_retriever_type}, returning top-{top_k}")
            
            # Get results from base retriever
            base_results = self.base_retriever.search(query, top_k=rerank_k, **kwargs)
            
            if not base_results:
                return []
            
            # Add cross-encoder scores
            logger.debug("Adding cross-encoder scores for reranking...")
            scored_results = self.ce_evaluator.score_all_results(
                query, base_results, include_token_importances=include_token_importances
            )
            
            # Rerank by cross-encoder scores
            reranked_results = self._rerank_by_ce_scores(scored_results, self.ce_model)
            
            # Take top-k after reranking
            final_results = reranked_results[:top_k]
            
            # Update metadata
            for i, result in enumerate(final_results):
                result["reranked"] = True
                result["reranked_position"] = i + 1
                result["original_retriever"] = self.base_retriever_type
                result["reranking_model"] = self.ce_model
                result["retriever_type"] = f"{self.base_retriever_type}_reranked"
            
            # Format results (no additional normalization needed)
            formatted_results = self._format_results(
                final_results,
                normalize_scores=False,  # No normalization for reranked results
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"Reranked {self.base_retriever_type} returned {len(formatted_results)} results")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Reranking failed for {self.base_retriever_type}: {e}")
            # Fall back to base retriever results
            return self.base_retriever.search(query, top_k=top_k, **kwargs)
    
    def _rerank_by_ce_scores(self, 
                            results: List[Dict[str, Any]], 
                            ce_model: str) -> List[Dict[str, Any]]:
        """
        Rerank results by cross-encoder scores.
        
        Args:
            results: Results with CE scores added
            ce_model: Which CE model scores to use for reranking
            
        Returns:
            Reranked results
        """
        ce_score_field = f"{ce_model}_ce_score"
        
        # Create a copy to avoid modifying original
        reranked = results.copy()
        
        # Sort by CE score (descending)
        reranked.sort(key=lambda x: x.get(ce_score_field, -float('inf')), reverse=True)
        
        # Log reranking statistics
        ce_scores = [r.get(ce_score_field, 0) for r in reranked if ce_score_field in r]
        if ce_scores:
            logger.debug(f"CE score range: {min(ce_scores):.3f} - {max(ce_scores):.3f}")
            logger.debug(f"CE score mean: {np.mean(ce_scores):.3f}")
        
        return reranked
    
    def batch_search(self, 
                    queries: List[str], 
                    top_k: int = 10,
                    **kwargs) -> List[List[Dict[str, Any]]]:
        """
        Batch search with reranking.
        
        Args:
            queries: List of query strings
            top_k: Number of results per query
            **kwargs: Additional parameters
            
        Returns:
            List of result lists, one per query
        """
        results = []
        for query in queries:
            query_results = self.search(query, top_k=top_k, **kwargs)
            results.append(query_results)
        return results
    
    def search_from_dict(self, 
                        queries: Dict[str, str], 
                        top_k: int = 10,
                        **kwargs) -> Dict[str, List[Dict[str, Any]]]:
        """
        Search from BEIR-style query dictionary with reranking.
        
        Args:
            queries: Dict mapping query_id to query_text
            top_k: Number of results per query
            **kwargs: Additional parameters
            
        Returns:
            Dict mapping query_id to reranked result list
        """
        results = {}
        for query_id, query_text in queries.items():
            query_results = self.search(query_text, top_k=top_k, **kwargs)
            results[query_id] = query_results
        return results
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """
        Get information about this reranked retriever.
        
        Returns:
            Retriever metadata
        """
        base_info = self.base_retriever.get_retriever_info()
        
        return {
            "retriever_type": f"{self.base_retriever_type}_reranked",
            "dataset_name": self.dataset_name,
            "ce_model": self.ce_model,
            "base_retriever": base_info,
            "features": {
                "cross_encoder_reranking": True,
                "reranking_model": self.ce_model,
                "preserves_base_features": True
            }
        }


class BM25RerankedRetriever(RerankedRetriever):
    """
    BM25 reranked retriever that automatically retrieves 2*k documents before reranking.
    """
    
    def search(self, 
               query: str, 
               top_k: int = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using BM25 retriever with 2*k retrieval before reranking.
        
        Args:
            query: Search query
            top_k: Final number of results after reranking
            **kwargs: Additional parameters passed to base retriever
            
        Returns:
            List of reranked search results
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG.get("default_top_k", 10)
        
        # Automatically set rerank_k to 2*top_k if not explicitly provided
        if "rerank_k" not in kwargs:
            kwargs["rerank_k"] = top_k * 2
            logger.info(f"BM25 Reranked: Auto-setting rerank_k to {kwargs['rerank_k']} (2*{top_k})")
        
        # Call parent search method
        return super().search(query, top_k=top_k, **kwargs)
    
    def search_from_dict(self, 
                        queries: Dict[str, str], 
                        top_k: int = 10,
                        **kwargs) -> Dict[str, List[Dict[str, Any]]]:
        """
        Search from BEIR-style query dictionary with reranking and 2*k retrieval.
        
        Args:
            queries: Dict mapping query_id to query_text
            top_k: Number of results per query
            **kwargs: Additional parameters
            
        Returns:
            Dict mapping query_id to reranked result list
        """
        # Automatically set rerank_k to 2*top_k if not explicitly provided
        if "rerank_k" not in kwargs:
            kwargs["rerank_k"] = top_k * 2
            logger.info(f"BM25 Reranked (batch): Auto-setting rerank_k to {kwargs['rerank_k']} (2*{top_k})")
        
        # Call parent method
        return super().search_from_dict(queries, top_k=top_k, **kwargs)
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """
        Get information about this BM25 reranked retriever.
        
        Returns:
            Retriever metadata
        """
        base_info = super().get_retriever_info()
        base_info["features"]["auto_2x_retrieval"] = True
        base_info["description"] = "BM25 with cross-encoder reranking (automatically retrieves 2*k documents)"
        return base_info 