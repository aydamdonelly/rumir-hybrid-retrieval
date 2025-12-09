import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
import numpy as np

logger = logging.getLogger(__name__)


class BaseRetriever(ABC):
    def __init__(self, dataset_name: str, **kwargs):

        self.dataset_name = dataset_name
        self.config = kwargs
        
    @abstractmethod
    def search(self, 
               query: str, 
               top_k: int = 10, 
               **kwargs) -> List[Dict[str, Any]]:

        pass
    
    def batch_search(self, 
                    queries: List[str], 
                    top_k: int = 10,
                    **kwargs) -> List[List[Dict[str, Any]]]:

        results = []
        for query in queries:
            query_results = self.search(query, top_k=top_k, **kwargs)
            results.append(query_results)
        return results
    
    def search_from_dict(self, 
                        queries: Dict[str, str], 
                        top_k: int = 10,
                        **kwargs) -> Dict[str, List[Dict[str, Any]]]:
        results = {}
        for query_id, query_text in queries.items():
            query_results = self.search(query_text, top_k=top_k, **kwargs)
            results[query_id] = query_results
        return results
    
    def _normalize_scores(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:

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

        for i, result in enumerate(results):
            result["rank"] = i + 1
        return results
    
    def _format_results(self, 
                       results: List[Dict[str, Any]], 
                       normalize_scores: bool = True,
                       add_metadata: bool = True) -> List[Dict[str, Any]]:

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
                    "chunk_id": result.get("chunk_id", f"{result['doc_id']}_0"),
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
        pass 