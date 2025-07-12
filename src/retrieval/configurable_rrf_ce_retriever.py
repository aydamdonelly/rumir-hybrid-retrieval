"""
Configurable RRF with Cross-Encoder Reranking Retriever
First applies RRF on many candidates, then reranks the final k with cross-encoder.
"""

import logging
from typing import List, Dict, Any, Optional
from collections import defaultdict

from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class ConfigurableRRFCERetriever(BaseRetriever):
    """
    Configurable RRF retriever that:
    1. Gets many candidates from both BM25 and Semantic (configurable)
    2. Applies RRF to get intermediate results
    3. Applies cross-encoder reranking to final k candidates
    """
    
    def __init__(self,
                 dataset_name: str,
                 cross_encoder_evaluator = None,
                 ce_model: str = None,
                 rrf_alpha: int = None,
                 bm25_candidates: int = 1000,
                 semantic_candidates: int = 1000,
                 final_k: int = 100,
                 index_type: str = None,
                 **kwargs):
        """
        Initialize configurable RRF+CE retriever.
        
        Args:
            dataset_name: Name of the dataset
            cross_encoder_evaluator: Pre-initialized CE evaluator
            ce_model: Which CE model to use ("minilm" or "nvidia")
            rrf_alpha: RRF parameter (default from config)
            bm25_candidates: How many candidates to retrieve from BM25
            semantic_candidates: How many candidates to retrieve from semantic
            final_k: How many candidates to rerank with cross-encoder
            index_type: Type of index to use for semantic retriever
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        self.ce_model = ce_model or RETRIEVAL_CONFIG.get("reranking_ce_model", "minilm")
        self.rrf_alpha = rrf_alpha or RETRIEVAL_CONFIG["rrf_alpha"]
        self.bm25_candidates = bm25_candidates
        self.semantic_candidates = semantic_candidates
        self.final_k = final_k
        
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
            
        logger.info(f"ConfigurableRRFCERetriever initialized for: {dataset_name}")
        logger.info(f"Candidates: BM25={bm25_candidates}, Semantic={semantic_candidates}")
        logger.info(f"Final reranking: top-{final_k}, CE Model: {self.ce_model}")
        logger.info(f"RRF alpha: {self.rrf_alpha}")
    
    def search(self,
               query: str,
               top_k: int = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using configurable RRF + cross-encoder reranking.
        
        Args:
            query: Search query
            top_k: Final number of results (defaults to final_k)
            **kwargs: Additional parameters
            
        Returns:
            List of reranked search results
        """
        if top_k is None:
            top_k = self.final_k
            
        try:
            # Get many candidates from both retrievers
            logger.info(f"ConfigurableRRF+CE: Getting {self.bm25_candidates} from BM25 and {self.semantic_candidates} from Semantic")
            
            bm25_results = self.bm25_retriever.search(query, top_k=self.bm25_candidates, **kwargs)
            semantic_results = self.semantic_retriever.search(query, top_k=self.semantic_candidates, **kwargs)
            
            # Apply RRF fusion
            rrf_results = self._reciprocal_rank_fusion(
                bm25_results=bm25_results,
                semantic_results=semantic_results,
                alpha=self.rrf_alpha
            )
            
            # Take top final_k candidates for cross-encoder reranking
            candidates_for_reranking = rrf_results[:self.final_k]
            
            logger.debug(f"Reranking top-{len(candidates_for_reranking)} RRF candidates with cross-encoder...")
            
            # Apply cross-encoder reranking
            reranked_results = self._rerank_results(query, candidates_for_reranking)
            
            # Take final top-k
            final_results = reranked_results[:top_k]
            
            # Update metadata
            for result in final_results:
                result["retriever_type"] = "configurable_rrf_ce"
                result["reranking_config"] = {
                    "bm25_candidates": self.bm25_candidates,
                    "semantic_candidates": self.semantic_candidates,
                    "final_k": self.final_k,
                    "ce_model": self.ce_model
                }
            
            # Format results
            formatted_results = self._format_results(
                final_results,
                normalize_scores=False,
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"ConfigurableRRF+CE returned {len(formatted_results)} results")
            logger.info(f"  RRF processed {len(rrf_results)} unique candidates")
            logger.info(f"  CE reranked top-{len(candidates_for_reranking)} candidates")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"ConfigurableRRF+CE search failed for query '{query}': {e}")
            return []
    
    def _reciprocal_rank_fusion(self,
                               bm25_results: List[Dict[str, Any]],
                               semantic_results: List[Dict[str, Any]],
                               alpha: int = 60) -> List[Dict[str, Any]]:
        """
        Apply Reciprocal Rank Fusion algorithm.
        
        Args:
            bm25_results: Results from BM25 search
            semantic_results: Results from semantic search
            alpha: RRF parameter
            
        Returns:
            Fused and ranked results
        """
        # Collect all unique chunks
        chunk_scores = defaultdict(dict)
        chunk_data = {}
        
        # Process BM25 results
        for rank, result in enumerate(bm25_results, 1):
            chunk_id = result["chunk_id"]
            rrf_score = 1.0 / (alpha + rank)
            
            chunk_scores[chunk_id]["bm25"] = {
                "rrf_score": rrf_score,
                "original_score": result["score"],
                "rank": rank
            }
            chunk_data[chunk_id] = result.copy()
            
        # Process semantic results
        for rank, result in enumerate(semantic_results, 1):
            chunk_id = result["chunk_id"]
            rrf_score = 1.0 / (alpha + rank)
            
            chunk_scores[chunk_id]["semantic"] = {
                "rrf_score": rrf_score,
                "original_score": result["score"],
                "rank": rank
            }
            
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = result.copy()
        
        # Calculate combined RRF scores
        fused_results = []
        for chunk_id, scores in chunk_scores.items():
            total_rrf_score = 0.0
            fusion_sources = []
            
            if "bm25" in scores:
                total_rrf_score += scores["bm25"]["rrf_score"]
                fusion_sources.append("bm25")
                
            if "semantic" in scores:
                total_rrf_score += scores["semantic"]["rrf_score"]
                fusion_sources.append("semantic")
            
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
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about this retriever."""
        return {
            "retriever_type": "ConfigurableRRFCE",
            "dataset_name": self.dataset_name,
            "bm25_candidates": self.bm25_candidates,
            "semantic_candidates": self.semantic_candidates,
            "final_k": self.final_k,
            "ce_model": self.ce_model,
            "rrf_alpha": self.rrf_alpha,
            "features": {
                "configurable_candidates": True,
                "rrf_fusion": True,
                "cross_encoder_reranking": True,
                "two_stage_pipeline": True
            }
        }