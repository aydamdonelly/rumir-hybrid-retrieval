"""
Base Retriever Class
Following BEIR's BaseSearch pattern for consistency and extensibility.
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
import numpy as np

logger = logging.getLogger(__name__)


class BaseRetriever(ABC):
    """
    Abstract base class for all retrievers.
    Follows BEIR's BaseSearch interface for consistency.
    """
    
    def __init__(self, dataset_name: str, **kwargs):
        """
        Initialize the retriever.
        
        Args:
            dataset_name: Name of the dataset to retrieve from
            **kwargs: Additional configuration parameters
        """
        self.dataset_name = dataset_name
        self.config = kwargs
        
    @abstractmethod
    def search(self, 
               query: str, 
               top_k: int = 10, 
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search for relevant documents given a query.
        
        Args:
            query: Search query string
            top_k: Number of top results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of dictionaries containing:
            - chunk_id: Unique chunk identifier
            - doc_id: Original document identifier
            - text: Chunk text content
            - score: Relevance score
            - rank: Rank in results (1-indexed)
            - metadata: Additional chunk information
        """
        pass
    
    def batch_search(self, 
                    queries: List[str], 
                    top_k: int = 10,
                    **kwargs) -> List[List[Dict[str, Any]]]:
        """
        Search for multiple queries in batch.
        
        Args:
            queries: List of query strings
            top_k: Number of top results per query
            **kwargs: Additional search parameters
            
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
        Search using BEIR-style query dictionary.
        
        Args:
            queries: Dict mapping query_id to query_text
            top_k: Number of top results per query
            **kwargs: Additional search parameters
            
        Returns:
            Dict mapping query_id to result list
        """
        results = {}
        for query_id, query_text in queries.items():
            query_results = self.search(query_text, top_k=top_k, **kwargs)
            results[query_id] = query_results
        return results
    
    def _normalize_scores(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Normalize scores to 0-1 range.
        
        Args:
            results: List of search results
            
        Returns:
            Results with normalized scores
        """
        if not results:
            return results
            
        scores = [r["score"] for r in results]
        min_score, max_score = min(scores), max(scores)
        
        if max_score == min_score:
            # All scores are the same
            for result in results:
                result["normalized_score"] = 1.0
        else:
            for result in results:
                normalized = (result["score"] - min_score) / (max_score - min_score)
                result["normalized_score"] = normalized
                
        return results
    
    def _add_ranks(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Add rank information to results.
        
        Args:
            results: List of search results
            
        Returns:
            Results with rank information added
        """
        for i, result in enumerate(results):
            result["rank"] = i + 1
        return results
    
    def _format_results(self, 
                       results: List[Dict[str, Any]], 
                       normalize_scores: bool = True,
                       add_metadata: bool = True) -> List[Dict[str, Any]]:
        """
        Format and standardize search results.
        
        Args:
            results: Raw search results
            normalize_scores: Whether to normalize scores
            add_metadata: Whether to include metadata
            
        Returns:
            Formatted results
        """
        if not results:
            return []
            
        # Add ranks
        results = self._add_ranks(results)
        
        # Normalize scores if requested
        if normalize_scores:
            results = self._normalize_scores(results)
            
        # Filter metadata if not requested
        if not add_metadata:
            filtered_results = []
            for result in results:
                filtered_result = {
                    "chunk_id": result["chunk_id"],
                    "doc_id": result["doc_id"], 
                    "text": result["text"],
                    "score": result["score"],
                    "rank": result["rank"]
                }
                if "normalized_score" in result:
                    filtered_result["normalized_score"] = result["normalized_score"]
                filtered_results.append(filtered_result)
            results = filtered_results
            
        return results
    
    @abstractmethod
    def get_retriever_info(self) -> Dict[str, Any]:
        """
        Get information about this retriever.
        
        Returns:
            Dictionary with retriever metadata
        """
        pass 