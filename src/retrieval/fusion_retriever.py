"""
Reciprocal Rank Fusion (RRF) Retriever
Combines BM25 and semantic search using RRF algorithm.
"""

import logging
from typing import List, Dict, Any, Optional, Set
from collections import defaultdict

from .base import BaseRetriever
from .bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class RRFRetriever(BaseRetriever):
    """
    Reciprocal Rank Fusion retriever combining BM25 and semantic search.
    """
    
    def __init__(self, 
                 dataset_name: str,
                 use_enhanced_bm25: bool = True,
                 rrf_alpha: int = None,
                 **kwargs):
        """
        Initialize RRF retriever.
        
        Args:
            dataset_name: Name of the dataset
            use_enhanced_bm25: Whether to use enhanced BM25 (with stemming/stopwords)
            rrf_alpha: RRF parameter (default from config)
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        self.use_enhanced_bm25 = use_enhanced_bm25
        self.rrf_alpha = rrf_alpha or RETRIEVAL_CONFIG["rrf_alpha"]
        
        # Initialize component retrievers
        self.bm25_retriever = BM25Retriever(
            dataset_name=dataset_name,
            use_enhanced=use_enhanced_bm25
        )
        
        self.semantic_retriever = SemanticRetriever(
            dataset_name=dataset_name
        )
        
        logger.info(f"RRFRetriever initialized for: {dataset_name}")
        logger.info(f"Enhanced BM25: {use_enhanced_bm25}")
        logger.info(f"RRF alpha: {self.rrf_alpha}")
    
    def search(self, 
               query: str, 
               top_k: int = None,
               bm25_top_k: int = None,
               semantic_top_k: int = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using Reciprocal Rank Fusion.
        
        Args:
            query: Search query
            top_k: Final number of results (default from config)
            bm25_top_k: Top-k for BM25 retrieval (default from config)
            semantic_top_k: Top-k for semantic retrieval (default from config)
            **kwargs: Additional parameters
            
        Returns:
            List of fused search results
        """
        # Set defaults from config
        if top_k is None:
            top_k = RETRIEVAL_CONFIG["rrf_final_top_k"]
        if bm25_top_k is None:
            bm25_top_k = RETRIEVAL_CONFIG["rrf_bm25_top_k"]
        if semantic_top_k is None:
            semantic_top_k = RETRIEVAL_CONFIG["rrf_semantic_top_k"]
            
        try:
            # Get results from both retrievers
            logger.info(f"RRF: Searching with BM25 (top-{bm25_top_k}) and Semantic (top-{semantic_top_k})")
            
            bm25_results = self.bm25_retriever.search(
                query=query,
                top_k=bm25_top_k,
                **kwargs
            )
            
            semantic_results = self.semantic_retriever.search(
                query=query,
                top_k=semantic_top_k,
                **kwargs
            )
            
            # Apply RRF fusion
            fused_results = self._reciprocal_rank_fusion(
                bm25_results=bm25_results,
                semantic_results=semantic_results,
                alpha=self.rrf_alpha
            )
            
            # Take top-k from fused results
            final_results = fused_results[:top_k]
            
            # Format results
            formatted_results = self._format_results(
                final_results,
                normalize_scores=RETRIEVAL_CONFIG.get("normalize_scores", True),
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"RRF search returned {len(formatted_results)} results for: '{query}'")
            logger.info(f"  BM25 contributed: {len([r for r in final_results if 'bm25' in r.get('fusion_sources', [])])}")
            logger.info(f"  Semantic contributed: {len([r for r in final_results if 'semantic' in r.get('fusion_sources', [])])}")
            logger.info(f"  Both contributed: {len([r for r in final_results if len(r.get('fusion_sources', [])) > 1])}")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"RRF search failed for query '{query}': {e}")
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
            alpha: RRF parameter (higher = more conservative)
            
        Returns:
            Fused and ranked results
        """
        # Collect all unique chunks
        chunk_scores = defaultdict(dict)
        chunk_data = {}  # Store chunk information
        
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
            
            # If not already stored, store chunk data
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = result.copy()
        
        # Calculate combined RRF scores
        fused_results = []
        for chunk_id, scores in chunk_scores.items():
            # Sum RRF scores from both methods
            total_rrf_score = 0.0
            fusion_sources = []
            fusion_details = {}
            
            if "bm25" in scores:
                total_rrf_score += scores["bm25"]["rrf_score"]
                fusion_sources.append("bm25")
                fusion_details["bm25"] = scores["bm25"]
                
            if "semantic" in scores:
                total_rrf_score += scores["semantic"]["rrf_score"]
                fusion_sources.append("semantic")
                fusion_details["semantic"] = scores["semantic"]
            
            # Create fused result
            result = chunk_data[chunk_id].copy()
            result.update({
                "score": total_rrf_score,  # RRF score becomes the main score
                "fusion_sources": fusion_sources,
                "fusion_details": fusion_details,
                "retriever_type": "rrf",
                "rrf_alpha": alpha,
                "num_sources": len(fusion_sources)
            })
            
            fused_results.append(result)
        
        # Sort by RRF score (descending)
        fused_results.sort(key=lambda x: x["score"], reverse=True)
        
        return fused_results
    
    def get_component_results(self, 
                             query: str,
                             bm25_top_k: int = None,
                             semantic_top_k: int = None) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get individual results from component retrievers (useful for analysis).
        
        Args:
            query: Search query
            bm25_top_k: Top-k for BM25
            semantic_top_k: Top-k for semantic
            
        Returns:
            Dict with separate results from each component
        """
        if bm25_top_k is None:
            bm25_top_k = RETRIEVAL_CONFIG["rrf_bm25_top_k"]
        if semantic_top_k is None:
            semantic_top_k = RETRIEVAL_CONFIG["rrf_semantic_top_k"]
            
        return {
            "bm25": self.bm25_retriever.search(query, top_k=bm25_top_k),
            "semantic": self.semantic_retriever.search(query, top_k=semantic_top_k)
        }
    
    def analyze_fusion(self, 
                      query: str,
                      top_k: int = 10) -> Dict[str, Any]:
        """
        Analyze how RRF fusion combines results (useful for research).
        
        Args:
            query: Search query
            top_k: Number of results to analyze
            
        Returns:
            Analysis of fusion behavior
        """
        # Get component results
        component_results = self.get_component_results(query)
        bm25_results = component_results["bm25"]
        semantic_results = component_results["semantic"]
        
        # Get RRF results
        rrf_results = self.search(query, top_k=top_k)
        
        # Analyze overlap and differences
        bm25_chunks = set(r["chunk_id"] for r in bm25_results)
        semantic_chunks = set(r["chunk_id"] for r in semantic_results)
        rrf_chunks = set(r["chunk_id"] for r in rrf_results)
        
        overlap = bm25_chunks & semantic_chunks
        bm25_only = bm25_chunks - semantic_chunks
        semantic_only = semantic_chunks - bm25_chunks
        
        return {
            "query": query,
            "component_stats": {
                "bm25_results": len(bm25_results),
                "semantic_results": len(semantic_results),
                "total_unique": len(bm25_chunks | semantic_chunks)
            },
            "overlap_analysis": {
                "overlapping_chunks": len(overlap),
                "bm25_only_chunks": len(bm25_only),
                "semantic_only_chunks": len(semantic_only),
                "overlap_percentage": len(overlap) / len(bm25_chunks | semantic_chunks) * 100
            },
            "rrf_stats": {
                "final_results": len(rrf_results),
                "sources_distribution": {
                    "both_sources": len([r for r in rrf_results if len(r.get("fusion_sources", [])) > 1]),
                    "bm25_only": len([r for r in rrf_results if r.get("fusion_sources") == ["bm25"]]),
                    "semantic_only": len([r for r in rrf_results if r.get("fusion_sources") == ["semantic"]])
                }
            },
            "rrf_config": {
                "alpha": self.rrf_alpha,
                "enhanced_bm25": self.use_enhanced_bm25
            }
        }
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """
        Get information about this RRF retriever.
        
        Returns:
            Retriever metadata
        """
        return {
            "retriever_type": "RRF",
            "dataset_name": self.dataset_name,
            "rrf_alpha": self.rrf_alpha,
            "enhanced_bm25": self.use_enhanced_bm25,
            "components": {
                "bm25": self.bm25_retriever.get_retriever_info(),
                "semantic": self.semantic_retriever.get_retriever_info()
            },
            "features": {
                "fusion_algorithm": "Reciprocal Rank Fusion",
                "combines_lexical_semantic": True,
                "configurable_alpha": True,
                "analysis_tools": True
            }
        } 