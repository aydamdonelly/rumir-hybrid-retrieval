"""
RRF After Reranking Retriever
First reranks BM25 and semantic results with cross-encoder, then applies RRF.
"""

import logging
from typing import List, Dict, Any, Optional
from collections import defaultdict

from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class RRFAfterRerankingRetriever(BaseRetriever):
    """
    Retriever that first reranks BM25 and semantic results separately with CE,
    then applies RRF fusion on the reranked results.
    """
    
    def __init__(self,
                 dataset_name: str,
                 cross_encoder_evaluator = None,
                 ce_model: str = None,
                 rrf_alpha: int = None,
                 bm25_k: int = 100,
                 semantic_k: int = 100,
                 index_type: str = None,
                 **kwargs):
        """
        Initialize RRF after reranking retriever.
        
        Args:
            dataset_name: Name of the dataset
            cross_encoder_evaluator: Pre-initialized CE evaluator
            ce_model: Which CE model to use ("minilm" or "nvidia")
            rrf_alpha: RRF parameter (default from config)
            bm25_k: How many to retrieve from BM25 before reranking
            semantic_k: How many to retrieve from semantic before reranking
            index_type: Type of FAISS index to use for semantic retriever
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        self.ce_model = ce_model or RETRIEVAL_CONFIG.get("reranking_ce_model", "minilm")
        self.rrf_alpha = rrf_alpha or RETRIEVAL_CONFIG["rrf_alpha"]
        self.bm25_k = bm25_k
        self.semantic_k = semantic_k
        
        # Initialize component retrievers
        self.bm25_retriever = BM25Retriever(dataset_name=dataset_name)
        self.semantic_retriever = SemanticRetriever(dataset_name=dataset_name, index_type=index_type)
        
        # Initialize cross-encoder evaluator if not provided
        if cross_encoder_evaluator is None:
            from ..evaluation.cross_encoders import CrossEncoderEvaluator
            self.ce_evaluator = CrossEncoderEvaluator(
                nvidia_api_key=None,
                use_nvidia=False,
                use_minilm=True
            )
        else:
            self.ce_evaluator = cross_encoder_evaluator
            
        logger.info(f"RRFAfterRerankingRetriever initialized for: {dataset_name}")
        logger.info(f"BM25 retrieval: {bm25_k}, Semantic retrieval: {semantic_k}")
        logger.info(f"CE Model: {self.ce_model}, RRF alpha: {self.rrf_alpha}")
    
    def search(self,
               query: str,
               top_k: int = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search by first reranking both result sets, then applying RRF.
        
        Args:
            query: Search query
            top_k: Final number of results
            **kwargs: Additional parameters
            
        Returns:
            List of fused search results
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG["default_top_k"]
            
        try:
            # Get results from both retrievers
            logger.info(f"RRF after reranking: Getting {self.bm25_k} from BM25 and {self.semantic_k} from Semantic")
            
            bm25_results = self.bm25_retriever.search(query, top_k=self.bm25_k, **kwargs)
            semantic_results = self.semantic_retriever.search(query, top_k=self.semantic_k, **kwargs)
            
            # Add cross-encoder scores and rerank each list
            logger.debug("Reranking BM25 results with cross-encoder...")
            bm25_reranked = self._rerank_results(query, bm25_results)
            
            logger.debug("Reranking semantic results with cross-encoder...")
            semantic_reranked = self._rerank_results(query, semantic_results)
            
            # Apply RRF fusion on reranked results
            fused_results = self._reciprocal_rank_fusion(
                bm25_results=bm25_reranked,
                semantic_results=semantic_reranked,
                alpha=self.rrf_alpha
            )
            
            # Take top-k from fused results
            final_results = fused_results[:top_k]
            
            # Update metadata
            for result in final_results:
                result["retriever_type"] = "rrf_after_reranking"
                result["reranking_config"] = {
                    "bm25_k": self.bm25_k,
                    "semantic_k": self.semantic_k,
                    "ce_model": self.ce_model
                }
            
            # Format results
            formatted_results = self._format_results(
                final_results,
                normalize_scores=False,
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"RRF after reranking returned {len(formatted_results)} results")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"RRF after reranking failed for query '{query}': {e}")
            return []
    
    def _rerank_results(self,
                       query: str,
                       results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank results using cross-encoder.
        
        Args:
            query: Search query
            results: Results to rerank
            
        Returns:
            Reranked results
        """
        if not results:
            return results
            
        # Add cross-encoder scores
        scored_results = self.ce_evaluator.score_all_results(query, results)
        
        # Sort by CE score
        ce_score_field = f"{self.ce_model}_ce_score"
        scored_results.sort(key=lambda x: x.get(ce_score_field, -float('inf')), reverse=True)
        
        return scored_results
    
    def _reciprocal_rank_fusion(self,
                               bm25_results: List[Dict[str, Any]],
                               semantic_results: List[Dict[str, Any]],
                               alpha: int = 60) -> List[Dict[str, Any]]:
        """
        Apply RRF on the reranked results.
        
        Args:
            bm25_results: Reranked BM25 results
            semantic_results: Reranked semantic results
            alpha: RRF parameter
            
        Returns:
            Fused results
        """
        # Collect all unique chunks
        chunk_scores = defaultdict(dict)
        chunk_data = {}
        
        # Process reranked BM25 results
        for rank, result in enumerate(bm25_results, 1):
            chunk_id = result["chunk_id"]
            rrf_score = 1.0 / (alpha + rank)
            
            chunk_scores[chunk_id]["bm25_reranked"] = {
                "rrf_score": rrf_score,
                "ce_score": result.get(f"{self.ce_model}_ce_score", 0),
                "rank": rank
            }
            chunk_data[chunk_id] = result.copy()
            
        # Process reranked semantic results
        for rank, result in enumerate(semantic_results, 1):
            chunk_id = result["chunk_id"]
            rrf_score = 1.0 / (alpha + rank)
            
            chunk_scores[chunk_id]["semantic_reranked"] = {
                "rrf_score": rrf_score,
                "ce_score": result.get(f"{self.ce_model}_ce_score", 0),
                "rank": rank
            }
            
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = result.copy()
        
        # Calculate combined RRF scores
        fused_results = []
        for chunk_id, scores in chunk_scores.items():
            total_rrf_score = 0.0
            fusion_sources = []
            
            if "bm25_reranked" in scores:
                total_rrf_score += scores["bm25_reranked"]["rrf_score"]
                fusion_sources.append("bm25_reranked")
                
            if "semantic_reranked" in scores:
                total_rrf_score += scores["semantic_reranked"]["rrf_score"]
                fusion_sources.append("semantic_reranked")
            
            # Create fused result
            result = chunk_data[chunk_id].copy()
            result.update({
                "score": total_rrf_score,
                "fusion_sources": fusion_sources,
                "fusion_details": scores,
                "num_sources": len(fusion_sources)
            })
            
            fused_results.append(result)
        
        # Sort by RRF score (descending)
        fused_results.sort(key=lambda x: x["score"], reverse=True)
        
        return fused_results
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about this retriever."""
        return {
            "retriever_type": "RRFAfterReranking",
            "dataset_name": self.dataset_name,
            "bm25_k": self.bm25_k,
            "semantic_k": self.semantic_k,
            "ce_model": self.ce_model,
            "rrf_alpha": self.rrf_alpha,
            "features": {
                "cross_encoder_reranking": True,
                "rrf_fusion": True,
                "configurable_retrieval_sizes": True
            }
        } 