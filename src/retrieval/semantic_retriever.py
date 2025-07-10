"""
Semantic Retriever
Dense vector search using IBM Granite embeddings and FAISS FlatL2 index.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple, ClassVar
import numpy as np

from .base import BaseRetriever
from ..indexing import FAISSIndexer
from ..indexing import LanceDBVectorIndexer
from ..embeddings import GraniteEmbedder
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class SemanticRetriever(BaseRetriever):
    """
    Semantic retriever using dense embeddings and FAISS search.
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
            index_type: Type of index to use ("FlatL2", "IVFPQ", or "LanceDB", default auto-detect)
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        # Auto-detect index type if not specified
        if index_type is None:
            index_type = self._auto_detect_index_type(dataset_name)
        
        # Determine index type (support LanceDB as alternative to FAISS)
        raw_index_type = index_type or RETRIEVAL_CONFIG["faiss_default_index_type"]
        
        # Normalize index_type values properly
        if raw_index_type.lower() == "lancedb":
            self.index_type = "LanceDB"
        elif raw_index_type.lower() == "flatl2":
            self.index_type = "FlatL2"
        elif raw_index_type.lower() == "ivfpq":
            self.index_type = "IVFPQ"
        else:
            # Keep original case for unknown types
            self.index_type = raw_index_type
        
        # Initialize components
        self.embedder = GraniteEmbedder()
        
        if self.index_type == "LanceDB":
            self.vector_indexer = LanceDBVectorIndexer()
        else:
            self.faiss_indexer = FAISSIndexer()
        
        logger.info(f"SemanticRetriever initialized for: {dataset_name}")
        logger.info(f"Index type: {self.index_type}")
        logger.info(f"Embedding model: {self.embedder.model_name}")
        logger.info(f"Embedding dimension: {self.embedder.get_embedding_dim()}")
        
        if self.index_type == "LanceDB":
            # Verify LanceDB table exists
            table_name = f"{dataset_name}_vector"
            available_tables = self.vector_indexer.list_tables()
            if table_name not in available_tables:
                raise ValueError(
                    f"LanceDB vector table '{table_name}' not found for {dataset_name}. "
                    f"Please run: python scripts/build_indices.py --datasets {dataset_name} --lancedb-semantic"
                )

            cache_key = f"{dataset_name}_LanceDB"
            if cache_key not in self._index_cache:
                logger.info(f"Caching LanceDB vector table for {dataset_name} (first time)...")
                table = self.vector_indexer.open_table(dataset_name)
                # Retrieve chunk metadata from table
                # NOTE: To keep memory light, load chunk metadata lazily when converting results.
                self._index_cache[cache_key] = (table, None, {})
            else:
                logger.info(f"Using cached LanceDB vector table for {dataset_name}")

            self.table, self.chunks, self.metadata = self._index_cache[cache_key]
        else:
            # FAISS path - with fallback to LanceDB if FAISS not available
            faiss_success = False
            try:
                available_indices = self.faiss_indexer.list_indices(dataset_name)
                expected_index = f"{dataset_name}_{self.index_type}"
                
                if expected_index in available_indices:
                    # FAISS index exists, proceed with FAISS
                    cache_key = f"{dataset_name}_{self.index_type}"
                    if cache_key not in self._index_cache:
                        logger.info(f"Loading FAISS {self.index_type} index for {dataset_name} (first time)...")
                        index, chunks, metadata = self.faiss_indexer.load_index(dataset_name, self.index_type)
                        self._index_cache[cache_key] = (index, chunks, metadata)
                        logger.info(f"Cached FAISS index with {len(chunks)} vectors")
                    else:
                        logger.info(f"Using cached FAISS {self.index_type} index for {dataset_name}")
                    
                    self.index, self.chunks, self.metadata = self._index_cache[cache_key]
                    faiss_success = True
                else:
                    # FAISS index not found, will fallback to LanceDB
                    logger.warning(f"FAISS {self.index_type} index not found for {dataset_name}, trying LanceDB fallback")
            except Exception as e:
                logger.warning(f"FAISS initialization failed for {dataset_name}: {e}")
            
            # If FAISS failed, try LanceDB fallback
            if not faiss_success:
                logger.info(f"Falling back to LanceDB for {dataset_name}")
                try:
                    # Initialize LanceDB components
                    if not hasattr(self, 'vector_indexer'):
                        self.vector_indexer = LanceDBVectorIndexer()
                    
                    table_name = f"{dataset_name}_vector"
                    available_tables = self.vector_indexer.list_tables()
                    if table_name not in available_tables:
                        raise ValueError(
                            f"Neither FAISS nor LanceDB indices found for {dataset_name}. "
                            f"Available LanceDB tables: {available_tables}. "
                            f"Please run: python scripts/build_indices.py --datasets {dataset_name}"
                        )
                    
                    # Switch to LanceDB mode
                    self.index_type = "LanceDB"
                    cache_key = f"{dataset_name}_LanceDB"
                    if cache_key not in self._index_cache:
                        logger.info(f"Caching LanceDB vector table for {dataset_name} (fallback)...")
                        table = self.vector_indexer.open_table(dataset_name)
                        self._index_cache[cache_key] = (table, None, {})
                    else:
                        logger.info(f"Using cached LanceDB vector table for {dataset_name}")
                    
                    self.table, self.chunks, self.metadata = self._index_cache[cache_key]
                    logger.info(f"Successfully fell back to LanceDB for {dataset_name}")
                    return  # Exit early, LanceDB setup complete
                    
                except Exception as e2:
                    raise ValueError(
                        f"Both FAISS and LanceDB failed for {dataset_name}: LanceDB({e2}). "
                        f"Please run: python scripts/build_indices.py --datasets {dataset_name}"
                    )

    
    @classmethod
    def clear_cache(cls):
        """Clear the class-level index cache to free memory."""
        cls._index_cache.clear()
        logger.info("Cleared SemanticRetriever index cache")
    
    def _auto_detect_index_type(self, dataset_name: str) -> str:
        """
        Auto-detect the best available index type for the dataset.
        
        Args:
            dataset_name: Name of the dataset
            
        Returns:
            Index type to use ("LanceDB", "IVFPQ", or "FlatL2")
        """
        # First check for LanceDB vector indices
        try:
            from ..indexing import LanceDBVectorIndexer
            vector_indexer = LanceDBVectorIndexer()
            vector_tables = vector_indexer.list_tables()
            expected_vector_table = f"{dataset_name}_vector"
            if expected_vector_table in vector_tables:
                logger.info(f"Auto-detected LanceDB vector index for {dataset_name}")
                return "LanceDB"
        except Exception as e:
            logger.debug(f"LanceDB check failed: {e}")
        
        # Then check for FAISS indices
        try:
            faiss_indexer = FAISSIndexer()
            available_types = faiss_indexer.get_available_index_types(dataset_name)
            if "IVFPQ" in available_types:
                logger.info(f"Auto-detected FAISS IVFPQ index for {dataset_name}")
                return "IVFPQ"
            elif "FlatL2" in available_types:
                logger.info(f"Auto-detected FAISS FlatL2 index for {dataset_name}")
                return "FlatL2"
        except Exception as e:
            logger.debug(f"FAISS check failed: {e}")
        
        # Default fallback
        logger.warning(f"No vector indices found for {dataset_name}, defaulting to IVFPQ")
        return "IVFPQ"
    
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
            
            if self.index_type == "LanceDB":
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

            else:
                # FAISS path
                distances, indices = self._search_cached_index(query_embedding, top_k)
                
                if distances.ndim > 1:
                    distances = distances[0]
                if indices.ndim > 1:
                    indices = indices[0]
                
                retrieved_chunks = self._get_chunks_from_indices(indices, distances)
                results = self._convert_semantic_results(retrieved_chunks, distances)
                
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
            # Embed all queries at once (more efficient)
            query_embeddings = self.embedder.embed_texts(queries, show_progress=True)
            
            # Use cached index for batch search
            distances, indices = self._search_cached_index(query_embeddings, top_k)
            
            # Convert results for each query
            all_results = []
            for i in range(len(queries)):
                # Get results for this query
                if distances.ndim > 1:
                    query_distances = distances[i]
                    query_indices = indices[i]
                else:
                    query_distances = distances
                    query_indices = indices
                
                # Retrieve chunks for this query
                retrieved_chunks = self._get_chunks_from_indices(query_indices, query_distances)
                
                # Convert to standard format
                results = self._convert_semantic_results(retrieved_chunks, query_distances)
                
                formatted_results = self._format_results(
                    results,
                    normalize_scores=False,  # No normalization for individual retrievers
                    add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
                )
                all_results.append(formatted_results)
            
            logger.info(f"Semantic batch search completed for {len(queries)} queries")
            return all_results
            
        except Exception as e:
            logger.error(f"Semantic batch search failed: {e}")
            return [[] for _ in queries]
    
    def _search_cached_index(self, query_embeddings: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search the cached FAISS index.
        
        Args:
            query_embeddings: Query embeddings (n_queries, embedding_dim)
            k: Number of nearest neighbors to retrieve
            
        Returns:
            Tuple of (distances, indices)
        """
        # Use the FAISS indexer's cached search method
        return self.faiss_indexer.search_with_cached_index(query_embeddings, self.index, k)
    
    def _get_chunks_from_indices(self, indices: np.ndarray, distances: np.ndarray) -> List[Dict[str, Any]]:
        """
        Retrieve chunks from cached metadata using indices.
        
        Args:
            indices: FAISS indices for a single query
            distances: FAISS distances for a single query
            
        Returns:
            List of chunk dictionaries
        """
        retrieved_chunks = []
        
        # Ensure indices and distances are 1D arrays
        if indices.ndim > 1:
            indices = indices.flatten()
        if distances.ndim > 1:
            distances = distances.flatten()
        
        for i, chunk_idx in enumerate(indices):
            # Convert to scalar if it's an array
            chunk_idx_scalar = int(chunk_idx) if hasattr(chunk_idx, 'item') else int(chunk_idx)
            
            if chunk_idx_scalar != -1:  # Valid result
                if chunk_idx_scalar < len(self.chunks):  # Bounds check
                    chunk = self.chunks[chunk_idx_scalar].copy()
                    chunk["distance"] = float(distances[i])
                    chunk["rank"] = i + 1
                    retrieved_chunks.append(chunk)
                else:
                    logger.warning(f"Invalid chunk index {chunk_idx_scalar}, skipping")
        
        return retrieved_chunks
    
    def _convert_semantic_results(self, 
                                 retrieved_chunks: List[Dict[str, Any]], 
                                 distances: np.ndarray) -> List[Dict[str, Any]]:
        """
        Convert semantic search results to standard format.
        
        Args:
            retrieved_chunks: Chunks retrieved from FAISS
            distances: L2 distances from FAISS
            
        Returns:
            Standardized results
        """
        results = []
        
        for i, chunk in enumerate(retrieved_chunks):
            # Convert L2 distance to similarity score (lower distance = higher similarity)
            l2_distance = float(distances[i]) if i < len(distances) else 0.0
            similarity_score = 1.0 / (1.0 + l2_distance)  # Convert to similarity
            
            standardized = {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "text": chunk["text"],
                "score": similarity_score,
                
                # Metadata
                "num_words": chunk.get("num_words", 0),
                "start_word": chunk.get("start_word", 0),
                "end_word": chunk.get("end_word", 0),
                "original_title": chunk.get("original_title", ""),
                "original_text": chunk.get("original_text", ""),
                
                # Semantic-specific metadata
                "l2_distance": l2_distance,
                "faiss_rank": i + 1,
                
                # Retriever info
                "retriever_type": "semantic",
                "embedding_model": self.embedder.model_name,
                "index_type": self.index_type
            }
            results.append(standardized)
            
        return results
    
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
        if self.index_type == "LanceDB":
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
        else:
            try:
                index_info = self.faiss_indexer.get_index_info(self.dataset_name, self.index_type)
            except:
                index_info = {"error": "Could not load FAISS index info"}
                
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
                    "gpu_acceleration": self.faiss_indexer.use_gpu,
                    "normalized_embeddings": True,
                    "shared_index_cache": True
                }
            } 