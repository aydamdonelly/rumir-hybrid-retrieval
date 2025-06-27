"""
BM25 Retriever
Handles both basic and enhanced BM25 search using LanceDB/Tantivy indices.
"""

import logging
from typing import List, Dict, Any, Optional

from .base import BaseRetriever
from ..indexing import BM25Indexer
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class BM25Retriever(BaseRetriever):
    """
    BM25 retriever supporting both basic and enhanced text analysis.
    """
    
    def __init__(self, 
                 dataset_name: str,
                 use_enhanced: bool = False,
                 **kwargs):
        """
        Initialize BM25 retriever.
        
        Args:
            dataset_name: Name of the dataset
            use_enhanced: Whether to use enhanced analyzer (stemming, stopwords)
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        self.use_enhanced = use_enhanced
        self.indexer = BM25Indexer(use_custom_analyzer=use_enhanced)
        
        # Determine table name
        self.table_name = f"{dataset_name}_bm25"
        if use_enhanced:
            self.table_name += "_custom"
            
        logger.info(f"BM25Retriever initialized: {self.table_name}")
        logger.info(f"Enhanced analysis: {use_enhanced}")
        
        # Verify index exists
        if self.table_name not in self.indexer.list_tables():
            available_tables = self.indexer.list_tables()
            raise ValueError(
                f"BM25 index '{self.table_name}' not found. "
                f"Available tables: {available_tables}. "
                f"Please run: python scripts/build_indices.py --dataset {dataset_name}"
            )
    
    def search(self, 
               query: str, 
               top_k: int = None,
               phrase_search: bool = False,
               filters: Dict[str, Any] = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using BM25.
        
        Args:
            query: Search query
            top_k: Number of results (default from config)
            phrase_search: Whether to use phrase search
            filters: Optional filters for search
            **kwargs: Additional parameters
            
        Returns:
            List of search results
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG["bm25_top_k"]
            
        try:
            # Perform search
            if phrase_search:
                raw_results = self.indexer.phrase_search(
                    query=query,
                    table_name=self.table_name,
                    limit=top_k
                )
            else:
                raw_results = self.indexer.search(
                    query=query,
                    table_name=self.table_name,
                    limit=top_k,
                    filters=filters
                )
            
            # Convert to standard format
            results = self._convert_bm25_results(raw_results)
            
            # Format results
            formatted_results = self._format_results(
                results,
                normalize_scores=RETRIEVAL_CONFIG.get("normalize_scores", True),
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"BM25 search returned {len(formatted_results)} results for: '{query}'")
            return formatted_results
            
        except Exception as e:
            logger.error(f"BM25 search failed for query '{query}': {e}")
            return []
    
    def _convert_bm25_results(self, raw_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert raw BM25 results to standard format.
        
        Args:
            raw_results: Raw results from BM25Indexer
            
        Returns:
            Standardized results
        """
        results = []
        
        for result in raw_results:
            standardized = {
                "chunk_id": result["chunk_id"],
                "doc_id": result["doc_id"],
                "text": result["text"],
                "score": result.get("_score", 0.0),  # LanceDB FTS score
                
                # Metadata
                "num_words": result.get("num_words", 0),
                "start_word": result.get("start_word", 0),
                "end_word": result.get("end_word", 0),
                "original_title": result.get("original_title", ""),
                "original_text": result.get("original_text", ""),
                
                # Retriever info
                "retriever_type": "bm25_enhanced" if self.use_enhanced else "bm25_basic",
                "table_name": self.table_name
            }
            results.append(standardized)
            
        return results
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """
        Get information about this BM25 retriever.
        
        Returns:
            Retriever metadata
        """
        try:
            table_info = self.indexer.get_table_info(self.table_name)
        except:
            table_info = {"error": "Could not load table info"}
            
        return {
            "retriever_type": "BM25",
            "dataset_name": self.dataset_name,
            "use_enhanced": self.use_enhanced,
            "analyzer_type": "enhanced" if self.use_enhanced else "basic",
            "table_name": self.table_name,
            "table_info": table_info,
            "features": {
                "stemming": self.use_enhanced,
                "stopwords": self.use_enhanced,
                "lowercasing": True,  # Always enabled in Tantivy
                "phrase_search": True,
                "filters": True
            }
        }


class BasicBM25Retriever(BM25Retriever):
    """
    Basic BM25 retriever without text enhancements.
    Convenience class for basic BM25 search.
    """
    
    def __init__(self, dataset_name: str, **kwargs):
        super().__init__(dataset_name, use_enhanced=False, **kwargs)


class EnhancedBM25Retriever(BM25Retriever):
    """
    Enhanced BM25 retriever with stemming and stopword removal.
    Convenience class for enhanced BM25 search.
    """
    
    def __init__(self, dataset_name: str, **kwargs):
        super().__init__(dataset_name, use_enhanced=True, **kwargs) 