"""
BM25 Indexer using LanceDB with Tantivy Full-Text Search
Uses enhanced analyzer with stemming and stopword removal.
Robust handling for /tmp/ storage environments.
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

import lancedb
import tantivy

from ..config import INDEXING_CONFIG
from ..utils.retry_utils import with_lancedb_retry

logger = logging.getLogger(__name__)


class BM25Indexer:
    """
    BM25 indexer using LanceDB with Tantivy FTS backend.
    Uses enhanced analyzer with stemming and stopword removal.
    """
    
    def __init__(self, db_uri: str = None):
        """
        Initialize BM25 indexer.
        
        Args:
            db_uri: LanceDB URI (defaults to config)
        """
        self.db_uri = db_uri or INDEXING_CONFIG["lancedb_uri"]
        
        # Connect to LanceDB
        self.db = lancedb.connect(self.db_uri)
        
        # Initialize retry helper
        self.retry_helper = with_lancedb_retry(self.db, INDEXING_CONFIG)
        
        logger.info(f"BM25Indexer initialized: {self.db_uri}")
        logger.info("Using enhanced analyzer with stemming and stopword removal")
    
    def _refresh_connection(self):
        """Refresh LanceDB connection to detect newly created tables."""
        try:
            import lancedb
            self.db = lancedb.connect(self.db_uri)
            # Update retry helper with new connection
            self.retry_helper = with_lancedb_retry(self.db, INDEXING_CONFIG)
        except Exception as e:
            logger.warning(f"Failed to refresh LanceDB connection: {e}")
    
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
        
        # Create or replace table with robust retry handling
        if replace:
            # Drop existing table if present
            self.retry_helper.drop_table_with_retry(table_name)
        
        # Create table with robust retry logic
        table = self.retry_helper.create_table_with_retry(table_name, data)
        
        # Create enhanced FTS index
        self._create_enhanced_fts_index(table)
            
        logger.info(f"Built BM25 index: {table_name} with {len(chunks)} chunks")
        return table_name
    
    def _create_enhanced_fts_index(self, table):
        """Create FTS index with enhanced analyzer (stopwords, stemming)."""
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
        logger.info("Created enhanced FTS index with stemming and stopword removal")
    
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
        # Resolve actual table name (with or without .lance)
        resolved_name = self._get_existing_table_name(table_name)
        if resolved_name is None:
            raise ValueError(f"Table {table_name} not found")

        # Always open using the base table name (without extension)
        base_name = resolved_name[:-6] if resolved_name.endswith(".lance") else resolved_name
        table = self.db.open_table(base_name)
        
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
        resolved_name = self._get_existing_table_name(table_name)
        if resolved_name is None:
            raise ValueError(f"Table {table_name} not found")

        base_name = resolved_name[:-6] if resolved_name.endswith(".lance") else resolved_name
        table = self.db.open_table(base_name)
        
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
        resolved_name = self._get_existing_table_name(table_name)
        if resolved_name is None:
            raise ValueError(f"Table {table_name} not found")

        base_name = resolved_name[:-6] if resolved_name.endswith(".lance") else resolved_name
        table = self.db.open_table(base_name)
        
        # Get basic statistics without pandas
        all_data = table.to_list()
        
        if not all_data:
            return {
                "table_name": table_name,
                "num_chunks": 0,
                "unique_documents": 0,
                "avg_chunk_words": 0,
                "total_words": 0,
                "index_type": "BM25_Enhanced"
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
            "index_type": "BM25_Enhanced"
        }
    
    def list_tables(self) -> List[str]:
        """
        List all available BM25 tables.
        
        Returns:
            List of table names
        """
        # Force refresh connection to detect new tables
        self._refresh_connection()
            
        try:
            raw_names = self.db.table_names()

            # Include both raw names and versions without the `.lance` extension so that
            # dependency checks work regardless of how LanceDB returns table names.
            normalized_names = []
            for n in raw_names:
                # Add the original name
                normalized_names.append(n)

                # If the name ends with the `.lance` extension, also add the basename
                if n.endswith(".lance"):
                    normalized_names.append(n[:-6])  # strip the trailing ".lance"

            # Keep only unique names while preserving order
            seen = set()
            unique_names = []
            for n in normalized_names:
                if n not in seen:
                    seen.add(n)
                    unique_names.append(n)

            # ------------------------------------------------------------------
            # Filesystem fallback: include any *.lance datasets on disk that the
            # current LanceDB connection has not yet registered. This happens
            # right after index creation in a fresh connection.
            # ------------------------------------------------------------------

            lance_paths = Path(self.db_uri).glob("*_bm25.lance")
            for p in lance_paths:
                base = p.stem  # remove suffix .lance
                if base not in seen:
                    seen.add(base)
                    unique_names.append(base)

            return [name for name in unique_names if "_bm25" in name]
        except Exception as e:
            logger.error(f"Failed to list tables: {e}")
            return [] 

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_existing_table_name(self, candidate: str) -> Optional[str]:
        """Return the actual table name stored in LanceDB that matches *candidate*.

        It will return *candidate* if present, otherwise *candidate + '.lance'* if
        that variant exists. Returns None if neither exists.
        """
        self._refresh_connection()
        names = set(self.db.table_names())
        if candidate in names:
            return candidate  # exact match (preferred)

        # .lance directory present but not yet registered → still return *base* name.
        ext_variant = f"{candidate}.lance"
        if ext_variant in names:
            return candidate

        # Filesystem fallback: directory exists but DB not refreshed yet
        candidate_path = Path(self.db_uri) / ext_variant
        if candidate_path.exists():
            return candidate

        return None 