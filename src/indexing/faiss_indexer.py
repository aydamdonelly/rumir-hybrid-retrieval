"""
FAISS Indexer for Dense Vector Search
Simple FlatL2 implementation with GPU acceleration.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import pickle
import numpy as np

import faiss

from ..config import INDEXING_CONFIG

logger = logging.getLogger(__name__)


class FAISSIndexer:
    """
    FAISS indexer for dense vector search using FlatL2 (simple and fast).
    """
    
    def __init__(self,
                 index_dir: Path = None,
                 use_gpu: bool = None):
        """
        Initialize FAISS indexer.
        
        Args:
            index_dir: Directory to store FAISS indices
            use_gpu: Whether to use GPU acceleration
        """
        self.index_dir = Path(index_dir or INDEXING_CONFIG["faiss_index_dir"])
        self.use_gpu = use_gpu if use_gpu is not None else INDEXING_CONFIG["faiss_use_gpu"]
        
        # Create index directory
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        # Check GPU availability
        try:
            self.gpu_available = faiss.get_num_gpus() > 0
            if self.use_gpu and not self.gpu_available:
                logger.warning("GPU requested but not available (no CUDA devices found), falling back to CPU")
                logger.info("To use GPU: 1) Install CUDA, 2) Use faiss-gpu instead of faiss-cpu")
                self.use_gpu = False
        except Exception as e:
            logger.warning(f"GPU detection failed ({e}), falling back to CPU")
            self.gpu_available = False
            self.use_gpu = False
            
        logger.info(f"FAISSIndexer initialized: FlatL2")
        logger.info(f"Index directory: {self.index_dir}")
        logger.info(f"GPU acceleration: {self.use_gpu} (available: {self.gpu_available})")
    
    def build_index(self,
                   embeddings: np.ndarray,
                   chunks: List[Dict[str, Any]],
                   dataset_name: str,
                   replace: bool = True) -> str:
        """
        Build FAISS index from embeddings.
        
        Args:
            embeddings: Numpy array of embeddings (n_samples, embedding_dim)
            chunks: List of chunk dictionaries (for metadata)
            dataset_name: Name of dataset
            replace: Whether to replace existing index
            
        Returns:
            Path to saved index
        """
        if len(embeddings) != len(chunks):
            raise ValueError(f"Embeddings ({len(embeddings)}) and chunks ({len(chunks)}) length mismatch")
            
        # Ensure embeddings are float32 (required by FAISS)
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
            
        embedding_dim = embeddings.shape[1]
        
        logger.info(f"Building FAISS index: {dataset_name}_FlatL2")
        logger.info(f"Embeddings shape: {embeddings.shape}")
        
        # Create FlatL2 index (simple and fast)
        index = faiss.IndexFlatL2(embedding_dim)
            
        # Add embeddings to index
        logger.info("Adding embeddings to index...")
        index.add(embeddings)
        
        # Move to GPU if requested and available
        if self.use_gpu and self.gpu_available:
            logger.info("Moving index to GPU...")
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        
        # Save index and metadata
        index_path = self._save_index(index, chunks, dataset_name)
        
        logger.info(f"Built FAISS index with {len(embeddings)} vectors: {index_path}")
        return str(index_path)
    

    
    def _save_index(self, index, chunks: List[Dict], dataset_name: str) -> Path:
        """
        Save FAISS index and metadata to disk.
        
        Args:
            index: FAISS index object
            chunks: List of chunk dictionaries
            dataset_name: Name of dataset
            
        Returns:
            Path to saved index directory
        """
        index_name = f"{dataset_name}_FlatL2"
        index_path = self.index_dir / index_name
        index_path.mkdir(exist_ok=True)
        
        # Save FAISS index (move to CPU first if on GPU)
        faiss_index_file = index_path / "index.faiss"
        if self.use_gpu and hasattr(index, 'index'):
            # GPU index, move to CPU for saving
            cpu_index = faiss.index_gpu_to_cpu(index)
            faiss.write_index(cpu_index, str(faiss_index_file))
        elif hasattr(index, 'ntotal'):
            # CPU index
            faiss.write_index(index, str(faiss_index_file))
        
        # Save metadata
        metadata = {
            "dataset_name": dataset_name,
            "index_type": "FlatL2",
            "embedding_dim": index.d if hasattr(index, 'd') else None,
            "num_vectors": index.ntotal if hasattr(index, 'ntotal') else len(chunks),
            "chunks": chunks,
            "use_gpu": self.use_gpu
        }
        
        metadata_file = index_path / "metadata.pkl"
        with open(metadata_file, "wb") as f:
            pickle.dump(metadata, f)
            
        # Save configuration
        config = {
            "index_type": "FlatL2",
            "use_gpu": self.use_gpu,
            "embedding_dim": metadata["embedding_dim"],
            "num_vectors": metadata["num_vectors"]
        }
        
        config_file = index_path / "config.json"
        import json
        with open(config_file, "w") as f:
            json.dump(config, f, indent=2)
            
        return index_path
    
    def load_index(self, dataset_name: str) -> Tuple[faiss.Index, List[Dict], Dict]:
        """
        Load FAISS index and metadata from disk.
        
        Args:
            dataset_name: Name of dataset
            
        Returns:
            Tuple of (index, chunks, metadata)
        """
        index_name = f"{dataset_name}_FlatL2"
        index_path = self.index_dir / index_name
        
        if not index_path.exists():
            raise FileNotFoundError(f"Index not found: {index_path}")
            
        # Load metadata
        metadata_file = index_path / "metadata.pkl"
        with open(metadata_file, "rb") as f:
            metadata = pickle.load(f)
            
        # Load FAISS index
        faiss_index_file = index_path / "index.faiss"
        index = faiss.read_index(str(faiss_index_file))
        
        # Move to GPU if requested
        if self.use_gpu and self.gpu_available:
            logger.info("Moving loaded index to GPU...")
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
            
        chunks = metadata["chunks"]
        
        logger.info(f"Loaded FAISS index: {index_name} with {len(chunks)} vectors")
        return index, chunks, metadata
    
    def search(self,
               query_embeddings: np.ndarray,
               dataset_name: str,
               k: int = 10) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        Search the FAISS index.
        
        Args:
            query_embeddings: Query embeddings (n_queries, embedding_dim)
            dataset_name: Name of dataset
            k: Number of nearest neighbors to retrieve
            
        Returns:
            Tuple of (distances, indices, retrieved_chunks)
        """
        # Load index if not already loaded
        index, chunks, metadata = self.load_index(dataset_name)
        
        # Ensure query embeddings are float32
        if query_embeddings.dtype != np.float32:
            query_embeddings = query_embeddings.astype(np.float32)
            
        # Ensure 2D array
        if query_embeddings.ndim == 1:
            query_embeddings = query_embeddings.reshape(1, -1)
            
        # Search
        distances, indices = index.search(query_embeddings, k)
        
        # Retrieve corresponding chunks
        retrieved_chunks = []
        for query_idx in range(len(query_embeddings)):
            query_results = []
            for i, chunk_idx in enumerate(indices[query_idx]):
                if chunk_idx != -1:  # Valid result
                    chunk = chunks[chunk_idx].copy()
                    chunk["distance"] = float(distances[query_idx][i])
                    chunk["rank"] = i + 1
                    query_results.append(chunk)
            retrieved_chunks.append(query_results)
            
        logger.info(f"FAISS search returned {k} results per query for {len(query_embeddings)} queries")
        
        # If single query, return single result list
        if len(query_embeddings) == 1:
            return distances[0], indices[0], retrieved_chunks[0]
        else:
            return distances, indices, retrieved_chunks
    
    def get_index_info(self, dataset_name: str) -> Dict[str, Any]:
        """
        Get information about a FAISS index.
        
        Args:
            dataset_name: Name of dataset
            
        Returns:
            Dictionary with index statistics
        """
        index_name = f"{dataset_name}_FlatL2"
        index_path = self.index_dir / index_name
        
        if not index_path.exists():
            raise FileNotFoundError(f"Index not found: {index_path}")
            
        # Load config
        config_file = index_path / "config.json"
        import json
        with open(config_file, "r") as f:
            config = json.load(f)
            
        return {
            "index_name": index_name,
            "dataset_name": dataset_name,
            "index_type": config["index_type"],
            "embedding_dim": config["embedding_dim"],
            "num_vectors": config["num_vectors"],
            "use_gpu": config["use_gpu"],
            "index_path": str(index_path)
        }
    
    def list_indices(self) -> List[str]:
        """
        List all available FAISS indices.
        
        Returns:
            List of index names
        """
        indices = []
        for index_path in self.index_dir.iterdir():
            if index_path.is_dir() and (index_path / "index.faiss").exists():
                indices.append(index_path.name)
        return indices 