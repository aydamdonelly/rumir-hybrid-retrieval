"""
Semantic Retriever
Dense vector search using IBM Granite embeddings and an IVFPQ (LanceDB) index.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple, ClassVar
import numpy as np

from .base import BaseRetriever
from ..indexing import LanceDBVectorIndexer
from ..embeddings import GraniteEmbedder
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class SemanticRetriever(BaseRetriever):
    """
    Semantic retriever using dense embeddings and LanceDB vector search.
    Uses class-level caching to share indices across instances.
    """
    
    # Class-level cache for sharing indices across instances
    _index_cache: ClassVar[Dict[str, Tuple[Any, List[Dict], Dict]]] = {}
    
    def __init__(self, 
                 dataset_name: str,
                 index_type: str = None,
                 **kwargs):
        """
        Initialize semantic retriever.
        
        Args:
            dataset_name: Name of the dataset
            index_type: Type of index to use ("LanceDB" - this is the only supported type)
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        requested_index = (index_type or "IVFPQ").upper()
        if requested_index != "IVFPQ":
            raise ValueError(
                f"SemanticRetriever now only supports IVFPQ. Requested: {requested_index}"
            )
        self.index_type = "IVFPQ"
        
        # Initialize components
        self.embedder = GraniteEmbedder()
        self.vector_indexer = LanceDBVectorIndexer()
        
        logger.info(f"SemanticRetriever initialized for: {dataset_name}")
        logger.info(f"Index type: {self.index_type} (LanceDB IVF-PQ backend)")
        logger.info(f"Embedding model: {self.embedder.model_name}")
        logger.info(f"Embedding dimension: {self.embedder.get_embedding_dim()}")
        
        # Verify LanceDB table exists
        table_name = f"{dataset_name}_vector"
        available_tables = self.vector_indexer.list_tables()
        if table_name not in available_tables:
            raise ValueError(
                f"IVFPQ/LanceDB vector table '{table_name}' not found for {dataset_name}. "
                f"Please run: python scripts/build_indices.py --datasets {dataset_name}"
            )
        
        cache_key = f"{dataset_name}_LanceDB"
        if cache_key not in self._index_cache:
            logger.info(f"Caching LanceDB vector table for {dataset_name} (first time)...")
            table = self.vector_indexer.open_table(dataset_name)
            # NOTE: To keep memory light, load chunk metadata lazily when converting results.
            self._index_cache[cache_key] = (table, None, {})
        else:
            logger.info(f"Using cached LanceDB vector table for {dataset_name}")
        
        self.table, self.chunks, self.metadata = self._index_cache[cache_key]

    
    @classmethod
    def clear_cache(cls):
        """Clear the class-level index cache to free memory."""
        cls._index_cache.clear()
        logger.info("Cleared SemanticRetriever index cache")
    
    
    def search(self, 
               query: str, 
               top_k: int = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using semantic similarity.
        
        Args:
            query: Search query
            top_k: Number of results (default from config)
            **kwargs: Additional parameters
            
        Returns:
            List of search results
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG["semantic_top_k"]
            
        try:
            # Embed the query
            query_embedding = self.embedder.embed_texts([query], show_progress=False)
            
            # LanceDB search returns list of dicts with _distance
            # Pass nprobe if configured for IVFPQ-like behavior
            nprobe = kwargs.get("nprobe", None)
            records = self.vector_indexer.search(query_embedding, self.dataset_name, k=top_k, nprobe=nprobe)

            # Convert LanceDB results to standard format
            results = []
            for rank, rec in enumerate(records, 1):
                cosine_distance = rec.get("_distance", 0.0)
                # For L2-normalized embeddings:
                # cosine_distance = 1 - cosine_similarity
                # L2_distance^2 = 2(1 - cosine_similarity) = 2 * cosine_distance
                # L2_distance = sqrt(2 * cosine_distance)
                # To match FAISS's similarity score calculation:
                l2_distance = np.sqrt(2 * cosine_distance)
                similarity_score = 1.0 / (1.0 + l2_distance)

                results.append(
                    {
                        "chunk_id": rec["chunk_id"],
                        "doc_id": rec["doc_id"],
                        "text": rec.get("text", ""),
                        "score": similarity_score,
                        "cosine_distance": cosine_distance,
                        "l2_distance": l2_distance,
                        "rank": rank,
                        "retriever_type": "semantic",
                        "index_type": "LanceDB",
                    }
                )

            formatted_results = self._format_results(
                results,
                normalize_scores=False,
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True),
            )
            return formatted_results
            
        except Exception as e:
            logger.error(f"Semantic search failed for query '{query}': {e}")
            return []
    
    def batch_search(self, 
                    queries: List[str], 
                    top_k: int = None,
                    **kwargs) -> List[List[Dict[str, Any]]]:
        """
        Optimized batch search for multiple queries.
        
        Args:
            queries: List of query strings
            top_k: Number of results per query
            **kwargs: Additional parameters
            
        Returns:
            List of result lists, one per query
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG["semantic_top_k"]
            
        try:
            # For LanceDB, we'll search each query individually
            # This could be optimized in the future with true batch search
            all_results = []
            for query in queries:
                result = self.search(query, top_k, **kwargs)
                all_results.append(result)
            
            logger.info(f"Semantic batch search completed for {len(queries)} queries")
            return all_results
            
        except Exception as e:
            logger.error(f"Semantic batch search failed: {e}")
            return [[] for _ in queries]
    
    
    def get_query_embedding(self, query: str) -> np.ndarray:
        """
        Get embedding for a query (useful for analysis).
        
        Args:
            query: Query string
            
        Returns:
            Query embedding vector
        """
        return self.embedder.embed_texts([query], show_progress=False)[0]
    
    def compute_similarity(self, query: str, text: str) -> float:
        """
        Compute direct similarity between query and text.
        
        Args:
            query: Query string
            text: Text to compare
            
        Returns:
            Similarity score
        """
        embeddings = self.embedder.embed_texts([query, text], show_progress=False)
        query_emb, text_emb = embeddings[0], embeddings[1]
        
        # Cosine similarity (embeddings are L2 normalized)
        similarity = np.dot(query_emb, text_emb)
        return float(similarity)
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """
        Get information about this semantic retriever.
        
        Returns:
            Retriever metadata
        """
        try:
            index_info = self.vector_indexer.get_table_info(self.dataset_name)
        except:
            index_info = {"error": "Could not load LanceDB table info"}
        
        return {
            "retriever_type": "Semantic",
            "dataset_name": self.dataset_name,
            "embedding_model": self.embedder.model_name,
            "embedding_dimension": self.embedder.get_embedding_dim(),
            "index_type": self.index_type,
            "index_info": index_info,
            "features": {
                "dense_retrieval": True,
                "semantic_similarity": True,
                "batch_search": True,
                "gpu_acceleration": False,  # LanceDB doesn't use GPU
                "normalized_embeddings": True,
                "shared_index_cache": True,
                "lancedb_backend": True
            }
        } 
