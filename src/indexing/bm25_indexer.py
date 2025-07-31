import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

import lancedb
import tantivy

from ..config import INDEXING_CONFIG
from ..utils.retry_utils import with_lancedb_retry

logger = logging.getLogger(__name__)


class BM25Indexer:
    
    def __init__(self, db_uri: str = None):

        self.db_uri = db_uri or INDEXING_CONFIG["lancedb_uri"]
        
        self.db = lancedb.connect(self.db_uri)
        
        self.retry_helper = with_lancedb_retry(self.db, INDEXING_CONFIG)
        
        logger.info(f"BM25Indexer initialized: {self.db_uri}")
        logger.info("Using enhanced analyzer with stemming and stopword removal")
    
    def _refresh_connection(self):
        try:
            import lancedb
            self.db = lancedb.connect(self.db_uri)
            self.retry_helper = with_lancedb_retry(self.db, INDEXING_CONFIG)
        except Exception as e:
            logger.warning(f"Failed to refresh LanceDB connection: {e}")
    
    def build_index(self, 
                   chunks: List[Dict[str, Any]], 
                   dataset_name: str,
                   replace: bool = True) -> str:
        table_name = f"{dataset_name}_bm25"
            
        logger.info(f"Building BM25 index: {table_name}")
        
        # Prepare data for LanceDB
        data = []
        for i, chunk in enumerate(chunks):
            data.append({
                "id": i,
                "chunk_id": chunk.get("chunk_id", f"{chunk['doc_id']}_0"),
                "doc_id": chunk["doc_id"],
                "text": chunk["text"],
                "num_words": chunk["num_words"],
                "start_word": chunk.get("start_word", 0),
                "end_word": chunk.get("end_word", chunk["num_words"]),
                "original_title": chunk.get("title", ""),
                "original_text": chunk.get("text", ""),
                "vector": [0.0] * 10
            })
        
        if replace:
            self.retry_helper.drop_table_with_retry(table_name)
        
        table = self.retry_helper.create_table_with_retry(table_name, data)
        
        self._create_enhanced_fts_index(table)
            
        logger.info(f"Built BM25 index: {table_name} with {len(chunks)} chunks")
        return table_name
    
    def _create_enhanced_fts_index(self, table):
        custom_analyzer = (
            tantivy.TextAnalyzerBuilder(tokenizer=tantivy.Tokenizer.simple())
            .filter(tantivy.Filter.lowercase())
            .filter(tantivy.Filter.stopword("english"))
            .filter(tantivy.Filter.stemmer("english"))
            .build()
        )
        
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

        resolved_name = self._get_existing_table_name(table_name)
        if resolved_name is None:
            raise ValueError(f"Table {table_name} not found")

        base_name = resolved_name[:-6] if resolved_name.endswith(".lance") else resolved_name
        table = self.db.open_table(base_name)
        
        search_query = table.search(query, query_type="fts").limit(limit)
        
        if filters:
            for key, value in filters.items():
                search_query = search_query.where(f"{key}='{value}'")
        
        results = search_query.to_list()
        
        logger.info(f"BM25 search returned {len(results)} results for: {query}")
        return results
    
    def phrase_search(self,
                     query: str,
                     table_name: str,
                     limit: int = 10) -> List[Dict[str, Any]]:

        resolved_name = self._get_existing_table_name(table_name)
        if resolved_name is None:
            raise ValueError(f"Table {table_name} not found")

        base_name = resolved_name[:-6] if resolved_name.endswith(".lance") else resolved_name
        table = self.db.open_table(base_name)
        
        phrase_query = f'"{query}"'
        results = table.search(phrase_query, query_type="fts").limit(limit).to_list()
        
        logger.info(f"Phrase search returned {len(results)} results for: {query}")
        return results
    
    def get_table_info(self, table_name: str) -> Dict[str, Any]:

        resolved_name = self._get_existing_table_name(table_name)
        if resolved_name is None:
            raise ValueError(f"Table {table_name} not found")

        base_name = resolved_name[:-6] if resolved_name.endswith(".lance") else resolved_name
        table = self.db.open_table(base_name)
        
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
        self._refresh_connection()
            
        try:
            raw_names = self.db.table_names()

            normalized_names = []
            for n in raw_names:
                normalized_names.append(n)

                if n.endswith(".lance"):
                    normalized_names.append(n[:-6])

            seen = set()
            unique_names = []
            for n in normalized_names:
                if n not in seen:
                    seen.add(n)
                    unique_names.append(n)

            lance_paths = Path(self.db_uri).glob("*_bm25.lance")
            for p in lance_paths:
                base = p.stem
                if base not in seen:
                    seen.add(base)
                    unique_names.append(base)

            return [name for name in unique_names if "_bm25" in name]
        except Exception as e:
            logger.error(f"Failed to list tables: {e}")
            return [] 

    def _get_existing_table_name(self, candidate: str) -> Optional[str]:

        self._refresh_connection()
        names = set(self.db.table_names())
        if candidate in names:
            return candidate 

        # .lance directory present but not yet registered → still return *base* name.
        ext_variant = f"{candidate}.lance"
        if ext_variant in names:
            return candidate

        candidate_path = Path(self.db_uri) / ext_variant
        if candidate_path.exists():
            return candidate

        return None 