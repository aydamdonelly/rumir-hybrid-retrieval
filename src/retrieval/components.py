"""
Retrieval Components for Composition-Based Architecture
Base classes and concrete implementations for different retrieval methods.
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)

# Import the new hierarchical lexical component
from .hierarchical_lexical_component import HierarchicalLexicalComponent


class RetrievalComponent(ABC):
    """Base component for retrieval operations"""
    
    def __init__(self, dataset_name: str):
        """
        Initialize the retrieval component.
        
        Args:
            dataset_name: Name of the dataset to retrieve from
        """
        self.dataset_name = dataset_name
        self.component_type = self.__class__.__name__.replace("Component", "").lower()
    
    @abstractmethod
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of search results with score, chunk_id, doc_id, text, etc.
        """
        pass
    
    @abstractmethod
    def get_component_info(self) -> Dict[str, Any]:
        """
        Get information about this component.
        
        Returns:
            Component metadata
        """
        pass


class BM25Component(RetrievalComponent):
    """BM25 retrieval component using LanceDB with Tantivy FTS"""
    
    def __init__(self, dataset_name: str):
        super().__init__(dataset_name)
        self.indexer = None
        self.table_name = f"{dataset_name}_bm25"
        
    def _ensure_indexer(self):
        """Lazy initialization of BM25 indexer"""
        if self.indexer is None:
            from ..indexing import BM25Indexer
            self.indexer = BM25Indexer()
    
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Search using BM25 with enhanced analyzer.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            **kwargs: Additional search parameters (filters, etc.)
            
        Returns:
            List of BM25 search results
        """
        self._ensure_indexer()
        
        try:
            # Extract filters from kwargs
            filters = kwargs.get("filters", None)
            
            # Perform BM25 search
            results = self.indexer.search(
                query=query,
                table_name=self.table_name,
                limit=top_k,
                filters=filters
            )
            
            # Standardize result format
            standardized_results = []
            for i, result in enumerate(results):
                standardized_result = {
                    "chunk_id": result["chunk_id"],
                    "doc_id": result["doc_id"],
                    "text": result["text"],
                    "score": result.get("_score", 0.0),  # LanceDB FTS score
                    "rank": i + 1,
                    "component_type": "bm25",
                    "original_title": result.get("original_title", ""),
                    "num_words": result.get("num_words", 0),
                    "start_word": result.get("start_word", 0),
                    "end_word": result.get("end_word", 0)
                }
                standardized_results.append(standardized_result)
            
            logger.debug(f"BM25 component returned {len(standardized_results)} results for query: {query}")
            return standardized_results
            
        except Exception as e:
            logger.error(f"BM25 component search failed for query '{query}': {e}")
            return []
    
    def get_component_info(self) -> Dict[str, Any]:
        """Get information about this BM25 component"""
        self._ensure_indexer()
        
        try:
            table_info = self.indexer.get_table_info(self.table_name)
            return {
                "component_type": "bm25",
                "dataset_name": self.dataset_name,
                "table_name": self.table_name,
                "index_type": "BM25_Enhanced",
                "analyzer": "stemming + stopwords + enhanced",
                "backend": "LanceDB + Tantivy",
                "num_chunks": table_info.get("num_chunks", 0),
                "unique_documents": table_info.get("unique_documents", 0),
                "features": {
                    "stemming": True,
                    "stopword_removal": True,
                    "phrase_search": True,
                    "filtering": True
                }
            }
        except Exception as e:
            logger.warning(f"Could not get BM25 component info: {e}")
            return {
                "component_type": "bm25",
                "dataset_name": self.dataset_name,
                "table_name": self.table_name,
                "status": "error",
                "error": str(e)
            }


class SemanticComponent(RetrievalComponent):
    """Semantic retrieval component using dense embeddings"""
    
    def __init__(self, dataset_name: str, index_type: str = "LanceDB"):
        super().__init__(dataset_name)
        self.index_type = index_type
        self.indexer = None
        self.embedder = None
        
    def _ensure_indexer(self):
        """Lazy initialization of semantic indexer"""
        if self.indexer is None:
            if self.index_type == "LanceDB":
                from ..indexing import LanceDBVectorIndexer
                self.indexer = LanceDBVectorIndexer()
            elif self.index_type in ["FlatL2", "IVFPQ"]:
                from ..indexing import FAISSIndexer
                self.indexer = FAISSIndexer()
            else:
                raise ValueError(f"Unsupported index type: {self.index_type}")
    
    def _ensure_embedder(self):
        """Lazy initialization of embedder"""
        if self.embedder is None:
            from ..embeddings import GraniteEmbedder
            self.embedder = GraniteEmbedder()
    
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Search using semantic similarity.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of semantic search results
        """
        self._ensure_indexer()
        self._ensure_embedder()
        
        try:
            # Generate query embedding
            query_embedding = self.embedder.embed_texts([query])[0]
            
            # Search based on index type
            if self.index_type == "LanceDB":
                # LanceDB vector search
                results = self.indexer.search(
                    query_embedding=query_embedding,
                    dataset_name=self.dataset_name,
                    k=top_k,
                    nprobe=kwargs.get("nprobe", None)
                )
                
                # Convert LanceDB results to standard format
                standardized_results = []
                for i, result in enumerate(results):
                    standardized_result = {
                        "chunk_id": result["chunk_id"],
                        "doc_id": result["doc_id"],
                        "text": result["text"],
                        "score": 1.0 - result.get("_distance", 0.0),  # Convert distance to similarity
                        "distance": result.get("_distance", 0.0),
                        "rank": i + 1,
                        "component_type": "semantic",
                        "index_type": self.index_type
                    }
                    standardized_results.append(standardized_result)
                
            else:
                # FAISS search
                query_embedding = query_embedding.reshape(1, -1)
                distances, indices, retrieved_chunks = self.indexer.search(
                    query_embeddings=query_embedding,
                    dataset_name=self.dataset_name,
                    k=top_k,
                    index_type=self.index_type
                )
                
                # Convert FAISS results to standard format
                standardized_results = []
                for i, chunk in enumerate(retrieved_chunks):
                    standardized_result = {
                        "chunk_id": chunk["chunk_id"],
                        "doc_id": chunk["doc_id"],
                        "text": chunk["text"],
                        "score": 1.0 / (1.0 + distances[i]),  # Convert distance to similarity
                        "distance": distances[i],
                        "rank": i + 1,
                        "component_type": "semantic",
                        "index_type": self.index_type
                    }
                    standardized_results.append(standardized_result)
            
            logger.debug(f"Semantic component ({self.index_type}) returned {len(standardized_results)} results for query: {query}")
            return standardized_results
            
        except Exception as e:
            logger.error(f"Semantic component search failed for query '{query}': {e}")
            return []
    
    def get_component_info(self) -> Dict[str, Any]:
        """Get information about this semantic component"""
        self._ensure_indexer()
        self._ensure_embedder()
        
        try:
            if self.index_type == "LanceDB":
                table_info = self.indexer.get_table_info(self.dataset_name)
                return {
                    "component_type": "semantic",
                    "dataset_name": self.dataset_name,
                    "index_type": self.index_type,
                    "backend": "LanceDB",
                    "embedding_model": self.embedder.model_name,
                    "embedding_dim": self.embedder.get_embedding_dim(),
                    "table_name": f"{self.dataset_name}_vector",
                    "num_vectors": table_info.get("num_rows", 0),
                    "index_params": table_info.get("index_params", {}),
                    "features": {
                        "approximate_search": True,
                        "cosine_similarity": True,
                        "ivf_pq_index": True
                    }
                }
            else:
                index_info = self.indexer.get_index_info(self.dataset_name, self.index_type)
                return {
                    "component_type": "semantic",
                    "dataset_name": self.dataset_name,
                    "index_type": self.index_type,
                    "backend": "FAISS",
                    "embedding_model": self.embedder.model_name,
                    "embedding_dim": index_info.get("embedding_dim", 0),
                    "num_vectors": index_info.get("num_vectors", 0),
                    "use_gpu": index_info.get("use_gpu", False),
                    "features": {
                        "approximate_search": self.index_type != "FlatL2",
                        "exact_search": self.index_type == "FlatL2",
                        "gpu_acceleration": index_info.get("use_gpu", False)
                    }
                }
        except Exception as e:
            logger.warning(f"Could not get semantic component info: {e}")
            return {
                "component_type": "semantic",
                "dataset_name": self.dataset_name,
                "index_type": self.index_type,
                "status": "error",
                "error": str(e)
            }


class HierarchicalBM25Component(RetrievalComponent):
    """Hierarchical BM25 component using external lexical system"""
    
    def __init__(self, dataset_name: str):
        super().__init__(dataset_name)
        self.retriever = None
        
    def _ensure_retriever(self):
        """Lazy initialization of hierarchical BM25 retriever"""
        if self.retriever is None:
            from .hierarchical_bm25_retriever import HierarchicalBM25Retriever
            self.retriever = HierarchicalBM25Retriever(dataset_name=self.dataset_name)
    
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Search using hierarchical BM25.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of hierarchical BM25 search results
        """
        self._ensure_retriever()
        
        try:
            results = self.retriever.search(query, top_k=top_k, **kwargs)
            
            # Standardize result format
            standardized_results = []
            for i, result in enumerate(results):
                standardized_result = {
                    "chunk_id": result["chunk_id"],
                    "doc_id": result["doc_id"],
                    "text": result["text"],
                    "score": result.get("score", 0.0),
                    "rank": i + 1,
                    "component_type": "hierarchical_bm25",
                    "cluster_info": result.get("cluster_info", {})
                }
                standardized_results.append(standardized_result)
            
            logger.debug(f"Hierarchical BM25 component returned {len(standardized_results)} results for query: {query}")
            return standardized_results
            
        except Exception as e:
            logger.error(f"Hierarchical BM25 component search failed for query '{query}': {e}")
            return []
    
    def get_component_info(self) -> Dict[str, Any]:
        """Get information about this hierarchical BM25 component"""
        self._ensure_retriever()
        
        try:
            retriever_info = self.retriever.get_retriever_info()
            return {
                "component_type": "hierarchical_bm25",
                "dataset_name": self.dataset_name,
                "backend": "External Lexical System",
                "features": {
                    "hierarchical_clustering": True,
                    "tfidf_based": True,
                    "external_system": True
                },
                "retriever_info": retriever_info
            }
        except Exception as e:
            logger.warning(f"Could not get hierarchical BM25 component info: {e}")
            return {
                "component_type": "hierarchical_bm25",
                "dataset_name": self.dataset_name,
                "status": "error",
                "error": str(e)
            }