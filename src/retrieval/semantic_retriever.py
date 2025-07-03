"""
Semantic Retriever
Dense vector search using IBM Granite embeddings and FAISS FlatL2 index.
"""

import logging
from typing import List, Dict, Any, Optional
import numpy as np

from .base import BaseRetriever
from ..indexing import FAISSIndexer
from ..embeddings import GraniteEmbedder
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class SemanticRetriever(BaseRetriever):
    """
    Semantic retriever using dense embeddings and FAISS search.
    """
    
    def __init__(self, 
                 dataset_name: str,
                 index_type: str = None,
                 **kwargs):
        """
        Initialize semantic retriever.
        
        Args:
            dataset_name: Name of the dataset
            index_type: Type of FAISS index to use ("FlatL2" or "IVFPQ", default from config)
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        # Determine index type
        self.index_type = index_type or RETRIEVAL_CONFIG["faiss_default_index_type"]
        
        # Initialize components
        self.faiss_indexer = FAISSIndexer()
        self.embedder = GraniteEmbedder()
        
        logger.info(f"SemanticRetriever initialized for: {dataset_name}")
        logger.info(f"Index type: {self.index_type}")
        logger.info(f"Embedding model: {self.embedder.model_name}")
        logger.info(f"Embedding dimension: {self.embedder.get_embedding_dim()}")
        
        # Verify index exists
        available_indices = self.faiss_indexer.list_indices(dataset_name)
        expected_index = f"{dataset_name}_{self.index_type}"
        
        if expected_index not in available_indices:
            # Check what indices are available
            available_types = self.faiss_indexer.get_available_index_types(dataset_name)
            if available_types:
                raise ValueError(
                    f"FAISS {self.index_type} index not found for {dataset_name}. "
                    f"Available index types: {available_types}. "
                    f"Please run: python scripts/build_indices.py --dataset {dataset_name} --faiss-index-types {self.index_type}"
                )
            else:
                raise ValueError(
                    f"No FAISS indices found for {dataset_name}. "
                    f"Please run: python scripts/build_indices.py --dataset {dataset_name} --faiss-all-types"
                )
    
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
            
            # Search FAISS index
            distances, indices, retrieved_chunks = self.faiss_indexer.search(
                query_embeddings=query_embedding,
                dataset_name=self.dataset_name,
                k=top_k,
                index_type=self.index_type
            )
            
            # Convert to standard format
            results = self._convert_semantic_results(retrieved_chunks, distances)
            
            # Format results (no normalization needed for semantic)
            formatted_results = self._format_results(
                results,
                normalize_scores=False,  # No normalization for individual retrievers
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"Semantic search returned {len(formatted_results)} results for: '{query}'")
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
            
            # Search FAISS index with all queries
            distances, indices, retrieved_chunks = self.faiss_indexer.search(
                query_embeddings=query_embeddings,
                dataset_name=self.dataset_name,
                k=top_k,
                index_type=self.index_type
            )
            
            # Convert results for each query
            all_results = []
            for i, query_chunks in enumerate(retrieved_chunks):
                query_distances = distances[i] if distances.ndim > 1 else distances
                results = self._convert_semantic_results(query_chunks, query_distances)
                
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
        try:
            index_info = self.faiss_indexer.get_index_info(self.dataset_name, self.index_type)
        except:
            index_info = {"error": "Could not load index info"}
            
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
                "normalized_embeddings": True
            }
        } 