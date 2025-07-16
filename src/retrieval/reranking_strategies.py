"""
Reranking Strategies for Post-Processing Retrieval Results
Different methods for reranking and refining retrieval results.
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)


class RerankingStrategy(ABC):
    """Base strategy for reranking retrieval results"""
    
    def __init__(self, **kwargs):
        """Initialize the reranking strategy with configuration"""
        self.config = kwargs
        self.strategy_name = self.__class__.__name__.replace("Strategy", "").lower()
    
    @abstractmethod
    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank a list of retrieval results.
        
        Args:
            query: The original search query
            results: List of retrieval results to rerank
            
        Returns:
            List of reranked results
        """
        pass
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this reranking strategy"""
        return {
            "strategy_name": self.strategy_name,
            "config": self.config
        }


class CrossEncoderRerankingStrategy(RerankingStrategy):
    """Cross-encoder reranking strategy using transformer models"""
    
    def __init__(self, model: str = "minilm", cross_encoder_evaluator=None, **kwargs):
        """
        Initialize cross-encoder reranking strategy.
        
        Args:
            model: Cross-encoder model to use ("minilm" or "nvidia")
            cross_encoder_evaluator: Pre-initialized evaluator
            **kwargs: Additional configuration
        """
        super().__init__(model=model, **kwargs)
        self.model = model
        self.evaluator = cross_encoder_evaluator
        
    def _ensure_evaluator(self):
        """Lazy initialization of cross-encoder evaluator"""
        if self.evaluator is None:
            from ..evaluation.cross_encoders import CrossEncoderEvaluator
            self.evaluator = CrossEncoderEvaluator(
                nvidia_api_key=None,
                use_nvidia=(self.model == "nvidia"),
                use_minilm=(self.model == "minilm")
            )
    
    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank results using cross-encoder model.
        
        Args:
            query: The original search query
            results: List of retrieval results to rerank
            
        Returns:
            List of reranked results sorted by cross-encoder score
        """
        if not results:
            return results
        
        self._ensure_evaluator()
        
        try:
            # Score all results with cross-encoder
            scored_results = self.evaluator.score_all_results(query, results)
            
            # Get the appropriate CE score field
            ce_score_field = f"{self.model}_ce_score"
            
            # Sort by cross-encoder score (descending)
            scored_results.sort(key=lambda x: x.get(ce_score_field, -float('inf')), reverse=True)
            
            # Add reranking metadata
            for i, result in enumerate(scored_results):
                result["reranking_strategy"] = "cross_encoder"
                result["reranking_model"] = self.model
                result["reranked_rank"] = i + 1
                result["original_rank"] = result.get("rank", i + 1)
            
            logger.debug(f"Cross-encoder reranking ({self.model}): processed {len(scored_results)} results")
            return scored_results
            
        except Exception as e:
            logger.error(f"Cross-encoder reranking failed: {e}")
            return results  # Return original results if reranking fails
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this cross-encoder reranking strategy"""
        return {
            "strategy_name": "cross_encoder",
            "algorithm": "Cross-Encoder Transformer Reranking",
            "model": self.model,
            "description": "Reranks results using cross-encoder relevance scores",
            "features": {
                "neural_reranking": True,
                "query_document_interaction": True,
                "transformer_based": True,
                "high_accuracy": True
            }
        }


class ScoreBasedRerankingStrategy(RerankingStrategy):
    """Simple score-based reranking strategy"""
    
    def __init__(self, score_field: str = "score", reverse: bool = True, **kwargs):
        """
        Initialize score-based reranking strategy.
        
        Args:
            score_field: Field to use for sorting
            reverse: Whether to sort in descending order
            **kwargs: Additional configuration
        """
        super().__init__(score_field=score_field, reverse=reverse, **kwargs)
        self.score_field = score_field
        self.reverse = reverse
    
    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank results by a specific score field.
        
        Args:
            query: The original search query (not used in this strategy)
            results: List of retrieval results to rerank
            
        Returns:
            List of reranked results sorted by score field
        """
        if not results:
            return results
        
        try:
            # Sort by the specified score field
            sorted_results = sorted(
                results, 
                key=lambda x: x.get(self.score_field, 0.0), 
                reverse=self.reverse
            )
            
            # Add reranking metadata
            for i, result in enumerate(sorted_results):
                result["reranking_strategy"] = "score_based"
                result["reranking_field"] = self.score_field
                result["reranked_rank"] = i + 1
                result["original_rank"] = result.get("rank", i + 1)
            
            logger.debug(f"Score-based reranking: sorted {len(sorted_results)} results by {self.score_field}")
            return sorted_results
            
        except Exception as e:
            logger.error(f"Score-based reranking failed: {e}")
            return results
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this score-based reranking strategy"""
        return {
            "strategy_name": "score_based",
            "algorithm": "Score Field Sorting",
            "score_field": self.score_field,
            "reverse": self.reverse,
            "description": f"Reranks results by {self.score_field} field",
            "features": {
                "simple": True,
                "fast": True,
                "configurable_field": True
            }
        }


class QueryLengthRerankingStrategy(RerankingStrategy):
    """Reranking strategy that considers query length for scoring"""
    
    def __init__(self, length_weight: float = 0.1, **kwargs):
        """
        Initialize query length reranking strategy.
        
        Args:
            length_weight: Weight for query length penalty/bonus
            **kwargs: Additional configuration
        """
        super().__init__(length_weight=length_weight, **kwargs)
        self.length_weight = length_weight
    
    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank results considering query length.
        
        Args:
            query: The original search query
            results: List of retrieval results to rerank
            
        Returns:
            List of reranked results with query length adjustment
        """
        if not results:
            return results
        
        try:
            query_length = len(query.split())
            
            # Adjust scores based on query length
            adjusted_results = []
            for result in results:
                adjusted_result = result.copy()
                original_score = result.get("score", 0.0)
                
                # Simple length adjustment: longer queries get slight boost
                length_adjustment = self.length_weight * (query_length - 3)  # Assume 3 is average
                adjusted_score = original_score + length_adjustment
                
                adjusted_result["score"] = max(0.0, adjusted_score)  # Ensure non-negative
                adjusted_result["original_score"] = original_score
                adjusted_result["length_adjustment"] = length_adjustment
                adjusted_result["query_length"] = query_length
                
                adjusted_results.append(adjusted_result)
            
            # Sort by adjusted score
            adjusted_results.sort(key=lambda x: x["score"], reverse=True)
            
            # Add reranking metadata
            for i, result in enumerate(adjusted_results):
                result["reranking_strategy"] = "query_length"
                result["reranked_rank"] = i + 1
                result["original_rank"] = result.get("rank", i + 1)
            
            logger.debug(f"Query length reranking: adjusted {len(adjusted_results)} results (query length: {query_length})")
            return adjusted_results
            
        except Exception as e:
            logger.error(f"Query length reranking failed: {e}")
            return results
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this query length reranking strategy"""
        return {
            "strategy_name": "query_length",
            "algorithm": "Query Length Adjustment",
            "length_weight": self.length_weight,
            "description": "Adjusts scores based on query length",
            "features": {
                "query_aware": True,
                "length_sensitive": True,
                "score_adjustment": True
            }
        }


class DiversityRerankingStrategy(RerankingStrategy):
    """Reranking strategy that promotes diversity in results"""
    
    def __init__(self, diversity_weight: float = 0.5, similarity_threshold: float = 0.8, **kwargs):
        """
        Initialize diversity reranking strategy.
        
        Args:
            diversity_weight: Weight for diversity bonus
            similarity_threshold: Threshold for considering documents similar
            **kwargs: Additional configuration
        """
        super().__init__(diversity_weight=diversity_weight, similarity_threshold=similarity_threshold, **kwargs)
        self.diversity_weight = diversity_weight
        self.similarity_threshold = similarity_threshold
    
    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank results to promote diversity.
        
        Args:
            query: The original search query
            results: List of retrieval results to rerank
            
        Returns:
            List of reranked results with diversity consideration
        """
        if not results:
            return results
        
        try:
            # Simple diversity based on document IDs and text similarity
            diversified_results = []
            seen_doc_ids = set()
            
            # Sort by original score first
            sorted_results = sorted(results, key=lambda x: x.get("score", 0.0), reverse=True)
            
            for result in sorted_results:
                doc_id = result.get("doc_id", "")
                
                # Promote documents from new doc_ids
                diversity_bonus = 0.0
                if doc_id not in seen_doc_ids:
                    diversity_bonus = self.diversity_weight
                    seen_doc_ids.add(doc_id)
                
                # Create diversified result
                diversified_result = result.copy()
                original_score = result.get("score", 0.0)
                diversified_result["score"] = original_score + diversity_bonus
                diversified_result["original_score"] = original_score
                diversified_result["diversity_bonus"] = diversity_bonus
                
                diversified_results.append(diversified_result)
            
            # Sort by diversified score
            diversified_results.sort(key=lambda x: x["score"], reverse=True)
            
            # Add reranking metadata
            for i, result in enumerate(diversified_results):
                result["reranking_strategy"] = "diversity"
                result["reranked_rank"] = i + 1
                result["original_rank"] = result.get("rank", i + 1)
            
            logger.debug(f"Diversity reranking: processed {len(diversified_results)} results, {len(seen_doc_ids)} unique documents")
            return diversified_results
            
        except Exception as e:
            logger.error(f"Diversity reranking failed: {e}")
            return results
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this diversity reranking strategy"""
        return {
            "strategy_name": "diversity",
            "algorithm": "Diversity Promotion",
            "diversity_weight": self.diversity_weight,
            "similarity_threshold": self.similarity_threshold,
            "description": "Promotes diversity by boosting documents from different sources",
            "features": {
                "diversity_aware": True,
                "document_level": True,
                "score_adjustment": True
            }
        }


class NoOpRerankingStrategy(RerankingStrategy):
    """No-operation reranking strategy (returns results unchanged)"""
    
    def __init__(self, **kwargs):
        """Initialize no-op reranking strategy"""
        super().__init__(**kwargs)
    
    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Return results unchanged.
        
        Args:
            query: The original search query (not used)
            results: List of retrieval results
            
        Returns:
            Original results unchanged
        """
        # Add minimal metadata to indicate no reranking was applied
        for result in results:
            result["reranking_strategy"] = "none"
            result["reranked_rank"] = result.get("rank", 0)
            result["original_rank"] = result.get("rank", 0)
        
        logger.debug(f"No-op reranking: returned {len(results)} results unchanged")
        return results
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this no-op reranking strategy"""
        return {
            "strategy_name": "none",
            "algorithm": "No Reranking",
            "description": "Returns results unchanged",
            "features": {
                "no_processing": True,
                "identity": True,
                "fast": True
            }
        }