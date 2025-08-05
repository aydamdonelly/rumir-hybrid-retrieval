import logging
from typing import List, Dict, Any, Optional
from collections import defaultdict

from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class WeightedFusionRetriever(BaseRetriever):
    """
    Weighted fusion retriever that combines BM25 and semantic results using linear combination.
    Takes top-k results from both retrievers, normalizes scores using min-max normalization,
    and computes final score as: alpha * lexical_score + (1-alpha) * semantic_score
    """
    
    def __init__(self, 
                 dataset_name: str,
                 alpha: float = 0.5,
                 index_type: str = None,
                 **kwargs):
        """
        Initialize weighted fusion retriever.
        
        Args:
            dataset_name: Name of the dataset
            alpha: Weight for lexical (BM25) scores. Semantic weight = 1-alpha
            index_type: Type of semantic index to use
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        self.alpha = alpha
        self.semantic_weight = 1.0 - alpha
        
        # Initialize component retrievers
        self.bm25_retriever = BM25Retriever(dataset_name=dataset_name)
        self.semantic_retriever = SemanticRetriever(dataset_name=dataset_name, index_type=index_type)
        
        logger.info(f"WeightedFusionRetriever initialized for: {dataset_name}")
        logger.info(f"Weights - BM25: {self.alpha:.2f}, Semantic: {self.semantic_weight:.2f}")
    
    def search(self, 
               query: str, 
               top_k: int = 10,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using weighted fusion of BM25 and semantic results.
        
        Args:
            query: Query string
            top_k: Number of results to retrieve from each method and return
            **kwargs: Additional search parameters
            
        Returns:
            List of results with weighted fusion scores
        """
        try:
            logger.info(f"WeightedFusion: Retrieving top-{top_k} from BM25 and top-{top_k} from Semantic")
            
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
            
            # Apply weighted fusion
            fused_results = self._weighted_fusion(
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
            
            logger.info(f"WeightedFusion search returned {len(formatted_results)} results for: '{query}'")
            logger.info(f"  BM25 contributed: {len([r for r in final_results if 'bm25' in r.get('fusion_sources', [])])}")
            logger.info(f"  Semantic contributed: {len([r for r in final_results if 'semantic' in r.get('fusion_sources', [])])}")
            logger.info(f"  Both contributed: {len([r for r in final_results if len(r.get('fusion_sources', [])) > 1])}")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"WeightedFusion search failed for query '{query}': {e}")
            return []
    
    def _weighted_fusion(self, 
                        bm25_results: List[Dict[str, Any]],
                        semantic_results: List[Dict[str, Any]],
                        alpha: float) -> List[Dict[str, Any]]:
        """
        Apply weighted fusion to combine BM25 and semantic results.
        
        Args:
            bm25_results: Results from BM25 retriever
            semantic_results: Results from semantic retriever
            alpha: Weight for BM25 scores (semantic weight = 1-alpha)
            
        Returns:
            List of fused results sorted by weighted score
        """
        # Normalize scores for each result set using min-max normalization
        bm25_normalized = self._min_max_normalize(bm25_results)
        semantic_normalized = self._min_max_normalize(semantic_results)
        
        # Collect all chunks and their scores
        chunk_scores = defaultdict(dict)
        chunk_data = {}
        
        # Process BM25 results
        for result in bm25_normalized:
            chunk_id = result.get("chunk_id", f"{result['doc_id']}_0")
            chunk_scores[chunk_id]["bm25"] = {
                "normalized_score": result["normalized_score"],
                "original_score": result["score"]
            }
            chunk_data[chunk_id] = result.copy()
        
        # Process semantic results
        for result in semantic_normalized:
            chunk_id = result.get("chunk_id", f"{result['doc_id']}_0")
            chunk_scores[chunk_id]["semantic"] = {
                "normalized_score": result["normalized_score"],
                "original_score": result["score"]
            }
            
            # If chunk not seen in BM25, add it to chunk_data
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = result.copy()
        
        # Compute weighted fusion scores
        fused_results = []
        for chunk_id, scores in chunk_scores.items():
            bm25_score = scores.get("bm25", {}).get("normalized_score", 0.0)
            semantic_score = scores.get("semantic", {}).get("normalized_score", 0.0)
            
            # Weighted combination: alpha * bm25 + (1-alpha) * semantic
            weighted_score = alpha * bm25_score + (1.0 - alpha) * semantic_score
            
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
                "score": weighted_score,
                "fusion_sources": fusion_sources,
                "fusion_details": fusion_details,
                "retriever_type": "weighted_fusion",
                "alpha": alpha,
                "semantic_weight": 1.0 - alpha,
                "num_sources": len(fusion_sources),
                "bm25_contribution": alpha * bm25_score,
                "semantic_contribution": (1.0 - alpha) * semantic_score
            })
            
            fused_results.append(result)
        
        # Sort by weighted score (descending)
        fused_results.sort(key=lambda x: x["score"], reverse=True)
        
        return fused_results
    
    def _min_max_normalize(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Apply min-max normalization to a list of results.
        
        Args:
            results: List of results with "score" field
            
        Returns:
            List of results with "normalized_score" field added
        """
        if not results:
            return results
        
        # Create a copy to avoid modifying original results
        normalized_results = [r.copy() for r in results]
        
        scores = [r["score"] for r in normalized_results]
        min_score, max_score = min(scores), max(scores)
        
        if max_score == min_score:
            # All scores are the same, set normalized score to 1.0
            for result in normalized_results:
                result["normalized_score"] = 1.0
        else:
            # Apply min-max normalization: (score - min) / (max - min)
            for result in normalized_results:
                normalized = (result["score"] - min_score) / (max_score - min_score)
                result["normalized_score"] = normalized
        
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
        Analyze the fusion process for a given query.
        
        Args:
            query: Query string
            top_k: Number of results to analyze
            
        Returns:
            Analysis of fusion process including overlap and score distributions
        """
        # Get component results
        component_results = self.get_component_results(query, top_k=top_k)
        bm25_results = component_results["bm25"]
        semantic_results = component_results["semantic"]
        
        # Get fusion results
        fusion_results = self.search(query, top_k=top_k)
        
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
                "fusion_type": "weighted_linear"
            },
            "component_stats": {
                "bm25_results": len(bm25_results),
                "semantic_results": len(semantic_results),
                "total_unique": len(bm25_chunks | semantic_chunks)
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
            "retriever_type": "WeightedFusion",
            "dataset_name": self.dataset_name,
            "alpha": self.alpha,
            "semantic_weight": self.semantic_weight,
            "components": {
                "bm25": self.bm25_retriever.get_retriever_info(),
                "semantic": self.semantic_retriever.get_retriever_info()
            },
            "features": {
                "fusion_algorithm": "Weighted Linear Combination",
                "normalization": "Min-Max",
                "combines_lexical_semantic": True,
                "configurable_weights": True,
                "analysis_tools": True
            }
        }


# Specific weighted fusion implementations
class BalancedWeightedFusionRetriever(WeightedFusionRetriever):
    """Balanced weighted fusion with equal weights (0.5/0.5)."""
    
    def __init__(self, dataset_name: str, index_type: str = None, **kwargs):
        super().__init__(dataset_name, alpha=0.5, index_type=index_type, **kwargs)


class SemanticHeavyWeightedFusionRetriever(WeightedFusionRetriever):
    """Semantic-heavy weighted fusion (0.3 BM25 / 0.7 Semantic)."""
    
    def __init__(self, dataset_name: str, index_type: str = None, **kwargs):
        super().__init__(dataset_name, alpha=0.3, index_type=index_type, **kwargs)


class BM25HeavyWeightedFusionRetriever(WeightedFusionRetriever):
    """BM25-heavy weighted fusion (0.7 BM25 / 0.3 Semantic)."""
    
    def __init__(self, dataset_name: str, index_type: str = None, **kwargs):
        super().__init__(dataset_name, alpha=0.7, index_type=index_type, **kwargs)