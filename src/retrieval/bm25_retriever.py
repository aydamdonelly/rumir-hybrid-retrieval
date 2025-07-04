"""
BM25 Retriever
Enhanced BM25 search using LanceDB/Tantivy with stemming and stopword removal.
"""

import logging
import re
from typing import List, Dict, Any, Optional

from .base import BaseRetriever
from ..indexing import BM25Indexer
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class BM25Retriever(BaseRetriever):
    """
    BM25 retriever with enhanced text analysis (stemming and stopword removal).
    """
    
    def __init__(self, dataset_name: str, **kwargs):
        """
        Initialize BM25 retriever.
        
        Args:
            dataset_name: Name of the dataset
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        self.indexer = BM25Indexer()
        
        # Determine table name
        self.table_name = f"{dataset_name}_bm25"
            
        logger.info(f"BM25Retriever initialized: {self.table_name}")
        logger.info("Using enhanced analyzer with stemming and stopword removal")
        
        # Verify index exists
        if self.table_name not in self.indexer.list_tables():
            available_tables = self.indexer.list_tables()
            raise ValueError(
                f"BM25 index '{self.table_name}' not found. "
                f"Available tables: {available_tables}. "
                f"Please run: python scripts/build_indices.py --dataset {dataset_name}"
            )
    
    def _preprocess_query(self, query: str) -> str:
        """
        Preprocess query to handle special characters that might break BM25 search.
        
        Args:
            query: Raw query string
            
        Returns:
            Preprocessed query string safe for BM25 search
        """
        if not query:
            return query
        
        # Replace smart quotes with regular quotes
        query = query.replace('"', '"').replace('"', '"').replace(''', "'").replace(''', "'")
        
        # Handle unbalanced quotes
        quote_count = query.count('"')
        if quote_count % 2 != 0:
            query = query.replace('"', '')
        
        # Remove problematic characters but preserve:
        # - Alphanumeric characters
        # - Spaces
        # - Apostrophes in contractions (e.g., "it's", "don't", "company's")
        # - Hyphens in compound words
        # - Periods (but not at start/end of words)
        
        # First, protect apostrophes in contractions by temporarily replacing them
        # Common contraction patterns
        contraction_patterns = [
            (r"\b(\w+)'(s|t|re|ve|ll|d|m)\b", r"\1APOSTROPHE\2"),  # it's, don't, we're, I've, I'll, I'd, I'm
            (r"\b(\w+)s'(\s|$)", r"\1sAPOSTROPHE\2"),  # possessive plurals: companies'
            (r"\b(\w+)'(\s|$)", r"\1APOSTROPHE\2"),  # possessive singulars: company'
        ]
        
        for pattern, replacement in contraction_patterns:
            query = re.sub(pattern, replacement, query, flags=re.IGNORECASE)
        
        # Remove problematic punctuation (but keep protected apostrophes)
        # Keep: letters, numbers, spaces, hyphens, periods, and our protected apostrophes
        query = re.sub(r'[^\w\s\-\.APOSTROPHE]', ' ', query)
        
        # Restore protected apostrophes
        query = query.replace('APOSTROPHE', "'")
        
        # Clean up multiple spaces
        query = ' '.join(query.split())
        
        # Remove leading/trailing periods
        query = query.strip(' .')
        
        return query.strip()
    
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
            
        # Preprocess query to handle special characters
        processed_query = self._preprocess_query(query)
        
        if not processed_query:
            logger.warning(f"Query became empty after preprocessing: '{query}'")
            return []
            
        logger.debug(f"Preprocessed query: '{query}' -> '{processed_query}'")
            
        try:
            # Perform search
            if phrase_search:
                raw_results = self.indexer.phrase_search(
                    query=processed_query,
                    table_name=self.table_name,
                    limit=top_k
                )
            else:
                raw_results = self.indexer.search(
                    query=processed_query,
                    table_name=self.table_name,
                    limit=top_k,
                    filters=filters
                )
            
            # Convert to standard format
            results = self._convert_bm25_results(raw_results)
            
            # Format results (no normalization needed for BM25)
            formatted_results = self._format_results(
                results,
                normalize_scores=False,  # No normalization for individual retrievers
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"BM25 search returned {len(formatted_results)} results for: '{query}'")
            return formatted_results
            
        except Exception as e:
            logger.error(f"BM25 search failed for query '{query}' (processed: '{processed_query}'): {e}")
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
                "retriever_type": "bm25",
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
            "analyzer_type": "enhanced",
            "table_name": self.table_name,
            "table_info": table_info,
            "features": {
                "stemming": True,
                "stopwords": True,
                "lowercasing": True,
                "phrase_search": True,
                "filters": True,
                "query_preprocessing": True
            }
        } 