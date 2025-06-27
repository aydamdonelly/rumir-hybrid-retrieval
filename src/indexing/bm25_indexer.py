"""
BM25 Indexer using LanceDB with Tantivy Full-Text Search
Supports both default and custom analyzer versions.
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

import lancedb
import tantivy

from ..config import INDEXING_CONFIG

logger = logging.getLogger(__name__)


class BM25Indexer:
    """
    BM25 indexer using LanceDB with Tantivy FTS backend.
    Supports both default and custom text analyzers.
    """
    
    def __init__(self, 
                 db_uri: str = None,
                 use_custom_analyzer: bool = False):
        """
        Initialize BM25 indexer.
        
        Args:
            db_uri: LanceDB URI (defaults to config)
            use_custom_analyzer: Whether to use custom analyzer with stopwords/stemming
        """
        self.db_uri = db_uri or INDEXING_CONFIG["lancedb_uri"]
        self.use_custom_analyzer = use_custom_analyzer
        
        # Connect to LanceDB
        self.db = lancedb.connect(self.db_uri)
        
        logger.info(f"BM25Indexer initialized: {self.db_uri}")
        logger.info(f"Custom analyzer: {self.use_custom_analyzer}")
    
    def build_index(self, 
                   chunks: List[Dict[str, Any]], 
                   dataset_name: str,
                   replace: bool = True) -> str:
        """
        Build BM25 index from text chunks.
        
        Args:
            chunks: List of chunk dictionaries with text and metadata
            dataset_name: Name of dataset (used for table name)
            replace: Whether to replace existing index
            
        Returns:
            Table name in LanceDB
        """
        table_name = f"{dataset_name}_bm25"
        if self.use_custom_analyzer:
            table_name += "_custom"
            
        logger.info(f"Building BM25 index: {table_name}")
        
        # Prepare data for LanceDB
        data = []
        for i, chunk in enumerate(chunks):
            data.append({
                "id": i,
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "text": chunk["text"],
                "num_words": chunk["num_words"],
                "start_word": chunk["start_word"],
                "end_word": chunk["end_word"],
                "original_title": chunk.get("original_title", ""),
                "original_text": chunk.get("original_text", ""),
                "vector": [0.0] * 10  # Dummy vector for LanceDB compatibility
            })
        
        # Create or replace table
        if replace and table_name in self.db.table_names():
            self.db.drop_table(table_name)
            
        table = self.db.create_table(table_name, data=data)
        
        # Create FTS index
        if self.use_custom_analyzer:
            self._create_custom_fts_index(table)
        else:
            self._create_default_fts_index(table)
            
        logger.info(f"Built BM25 index: {table_name} with {len(chunks)} chunks")
        return table_name
    
    def _create_default_fts_index(self, table):
        """Create FTS index with default Tantivy settings."""
        table.create_fts_index(
            ["text", "original_title"],
            use_tantivy=INDEXING_CONFIG["use_tantivy"],
            tokenizer_name=INDEXING_CONFIG["tokenizer_name"],
            writer_heap_size=INDEXING_CONFIG["writer_heap_size"],
            replace=True
        )
        logger.info("Created default FTS index")
    
    def _create_custom_fts_index(self, table):
        """Create FTS index with custom analyzer (stopwords, stemming)."""
        # Create custom analyzer
        custom_analyzer = (
            tantivy.TextAnalyzerBuilder(tokenizer=tantivy.Tokenizer.simple())
            .filter(tantivy.Filter.lowercase())
            .filter(tantivy.Filter.stopword("english"))
            .filter(tantivy.Filter.stemmer("english"))
            .build()
        )
        
        # Note: LanceDB doesn't directly support custom analyzers via API
        # This is a limitation of the current LanceDB/Tantivy integration
        # For now, we'll use the enhanced tokenizer approach
        table.create_fts_index(
            ["text", "original_title"],
            use_tantivy=INDEXING_CONFIG["use_tantivy"],
            tokenizer_name="en_stem",  # Best available option
            writer_heap_size=INDEXING_CONFIG["writer_heap_size"],
            replace=True
        )
        logger.info("Created custom FTS index with stemming")
    
    def search(self, 
              query: str, 
              table_name: str,
              limit: int = 10,
              filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Search the BM25 index.
        
        Args:
            query: Search query
            table_name: Name of the table to search
            limit: Maximum number of results
            filters: Optional filters (e.g., {"doc_id": "some_id"})
            
        Returns:
            List of search results with scores
        """
        if table_name not in self.db.table_names():
            raise ValueError(f"Table {table_name} not found")
            
        table = self.db.open_table(table_name)
        
        # Build FTS search query (not vector search)
        search_query = table.search(query, query_type="fts").limit(limit)
        
        # Apply filters if provided
        if filters:
            for key, value in filters.items():
                search_query = search_query.where(f"{key}='{value}'")
        
        # Execute search and return results
        results = search_query.to_list()
        
        logger.info(f"BM25 search returned {len(results)} results for: {query}")
        return results
    
    def phrase_search(self,
                     query: str,
                     table_name: str,
                     limit: int = 10) -> List[Dict[str, Any]]:
        """
        Perform phrase search (exact phrase matching).
        
        Args:
            query: Phrase query
            table_name: Name of the table to search
            limit: Maximum number of results
            
        Returns:
            List of search results
        """
        if table_name not in self.db.table_names():
            raise ValueError(f"Table {table_name} not found")
            
        table = self.db.open_table(table_name)
        
        # Use phrase query syntax with explicit FTS
        phrase_query = f'"{query}"'
        results = table.search(phrase_query, query_type="fts").limit(limit).to_list()
        
        logger.info(f"Phrase search returned {len(results)} results for: {query}")
        return results
    
    def get_table_info(self, table_name: str) -> Dict[str, Any]:
        """
        Get information about a BM25 index table.
        
        Args:
            table_name: Name of the table
            
        Returns:
            Dictionary with table statistics
        """
        if table_name not in self.db.table_names():
            raise ValueError(f"Table {table_name} not found")
            
        table = self.db.open_table(table_name)
        
        # Get basic statistics without pandas
        all_data = table.to_list()
        
        if not all_data:
            return {
                "table_name": table_name,
                "num_chunks": 0,
                "unique_documents": 0,
                "avg_chunk_words": 0,
                "total_words": 0,
                "index_type": "BM25_Custom" if self.use_custom_analyzer else "BM25_Default"
            }
        
        num_chunks = len(all_data)
        doc_ids = set(row["doc_id"] for row in all_data)
        word_counts = [row["num_words"] for row in all_data]
        
        return {
            "table_name": table_name,
            "num_chunks": num_chunks,
            "unique_documents": len(doc_ids),
            "avg_chunk_words": sum(word_counts) / len(word_counts),
            "total_words": sum(word_counts),
            "index_type": "BM25_Custom" if self.use_custom_analyzer else "BM25_Default"
        }
    
    def list_tables(self) -> List[str]:
        """
        List all available BM25 tables.
        
        Returns:
            List of table names
        """
        return [name for name in self.db.table_names() if "_bm25" in name] 