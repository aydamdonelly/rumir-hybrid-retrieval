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
            
        # The index type is not yet known at construction time.
        # Log a neutral message to avoid confusion in downstream logs.
        logger.info("FAISSIndexer initialized (no index loaded yet)")
        logger.info(f"Index directory: {self.index_dir}")
        logger.info(f"GPU acceleration: {self.use_gpu} (available: {self.gpu_available})")
    
    def build_index(self,
                   embeddings: np.ndarray,
                   chunks: List[Dict[str, Any]],
                   dataset_name: str,
                   index_type: str = None,
                   replace: bool = True) -> str:
        """
        Build FAISS index from embeddings.
        
        Args:
            embeddings: Numpy array of embeddings (n_samples, embedding_dim)
            chunks: List of chunk dictionaries (for metadata)
            dataset_name: Name of dataset
            index_type: Type of index ("FlatL2" or "IVFPQ", default from config)
            replace: Whether to replace existing index
            
        Returns:
            Path to saved index
        """
        if len(embeddings) != len(chunks):
            raise ValueError(f"Embeddings ({len(embeddings)}) and chunks ({len(chunks)}) length mismatch")
            
        # Ensure embeddings are float32 (required by FAISS)
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
            
        # Determine index type
        if index_type is None:
            index_type = INDEXING_CONFIG.get("faiss_default_index_type", "FlatL2")
            
        embedding_dim = embeddings.shape[1]
        n_samples = len(embeddings)
        
        logger.info(f"Building FAISS index: {dataset_name}_{index_type}")
        logger.info(f"Embeddings shape: {embeddings.shape}")
        logger.info(f"Index type: {index_type}")
        
        # Create appropriate index
        if index_type == "FlatL2":
            # Simple FlatL2 index (exact search)
            index = faiss.IndexFlatL2(embedding_dim)
        elif index_type == "IVFPQ":
            # Use fixed IVFPQ parameters from config
            nlist = INDEXING_CONFIG["faiss_ivfpq_nlist"]
            m = INDEXING_CONFIG["faiss_ivfpq_m"]
            nbits = INDEXING_CONFIG["faiss_ivfpq_nbits"]
            nprobe = INDEXING_CONFIG["faiss_ivfpq_nprobe"]
            
            logger.info(f"Creating IVFPQ index with parameters:")
            logger.info(f"  nlist={nlist}, m={m}, nbits={nbits}, nprobe={nprobe}")
            logger.info(f"  (dataset size: {n_samples:,} vectors)")
            
            # Create quantizer
            quantizer = faiss.IndexFlatL2(embedding_dim)
            
            # Create IVFPQ index
            index = faiss.IndexIVFPQ(quantizer, embedding_dim, nlist, m, nbits)
            
            # Train the index
            logger.info("Training IVFPQ index...")
            index.train(embeddings)
            
            # Set nprobe for search
            index.nprobe = nprobe
        else:
            raise ValueError(f"Unsupported index type: {index_type}. Use 'FlatL2' or 'IVFPQ'")
            
        # Add embeddings to index
        logger.info("Adding embeddings to index...")
        index.add(embeddings)
        
        # Move to GPU if requested and available (only for FlatL2)
        if self.use_gpu and self.gpu_available and index_type == "FlatL2":
            logger.info("Moving index to GPU...")
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        elif self.use_gpu and index_type == "IVFPQ":
            logger.info("Note: IVFPQ index will remain on CPU (GPU support limited)")
        
        # Save index and metadata
        index_path = self._save_index(index, chunks, dataset_name, index_type)
        
        logger.info(f"Built FAISS {index_type} index with {len(embeddings)} vectors: {index_path}")
        return str(index_path)
    

    
    def _save_index(self, index, chunks: List[Dict], dataset_name: str, index_type: str) -> Path:
        """
        Save FAISS index and metadata to disk.
        
        Args:
            index: FAISS index object
            chunks: List of chunk dictionaries
            dataset_name: Name of dataset
            index_type: Type of index
            
        Returns:
            Path to saved index directory
        """
        index_name = f"{dataset_name}_{index_type}"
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
            "index_type": index_type,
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
            "index_type": index_type,
            "use_gpu": self.use_gpu,
            "embedding_dim": metadata["embedding_dim"],
            "num_vectors": metadata["num_vectors"]
        }
        
        config_file = index_path / "config.json"
        import json
        with open(config_file, "w") as f:
            json.dump(config, f, indent=2)
            
        return index_path
    
    def load_index(self, dataset_name: str, index_type: str = None) -> Tuple[faiss.Index, List[Dict], Dict]:
        """
        Load FAISS index and metadata from disk.
        
        Args:
            dataset_name: Name of dataset
            index_type: Type of index to load (default from config)
            
        Returns:
            Tuple of (index, chunks, metadata)
        """
        if index_type is None:
            index_type = INDEXING_CONFIG.get("faiss_default_index_type", "FlatL2")
            
        index_name = f"{dataset_name}_{index_type}"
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
        
        # Set nprobe for IVFPQ index
        if index_type == "IVFPQ" and hasattr(index, 'nprobe'):
            index.nprobe = INDEXING_CONFIG["faiss_ivfpq_nprobe"]
            logger.info(f"Set nprobe={index.nprobe} for IVFPQ index")
        
        # Move to GPU if requested (only for FlatL2)
        if self.use_gpu and self.gpu_available and index_type == "FlatL2":
            logger.info("Moving loaded index to GPU...")
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
            
        chunks = metadata["chunks"]
        
        logger.info(f"Loaded FAISS {index_type} index: {index_name} with {len(chunks)} vectors")
        return index, chunks, metadata
    
    def search(self,
               query_embeddings: np.ndarray,
               dataset_name: str,
               k: int = 10,
               index_type: str = None) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        Search the FAISS index (loads index from disk each time).
        
        Note: For better performance, consider using SemanticRetriever which caches the index,
        or use search_with_cached_index if you have a pre-loaded index.
        
        Args:
            query_embeddings: Query embeddings (n_queries, embedding_dim)
            dataset_name: Name of dataset
            k: Number of nearest neighbors to retrieve
            index_type: Type of index to use (default from config)
            
        Returns:
            Tuple of (distances, indices, retrieved_chunks)
        """
        # Load index if not already loaded
        index, chunks, metadata = self.load_index(dataset_name, index_type)
            
        # Use the cached search method
        distances, indices = self.search_with_cached_index(query_embeddings, index, k)
        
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
            
        logger.info(f"FAISS {metadata.get('index_type', 'Unknown')} search returned {k} results per query for {len(query_embeddings)} queries")
        
        # If single query, return single result list
        if len(query_embeddings) == 1:
            return distances[0], indices[0], retrieved_chunks[0]
        else:
            return distances, indices, retrieved_chunks
    
    def search_with_cached_index(self,
                                query_embeddings: np.ndarray,
                                index,
                                k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search using a pre-loaded FAISS index (more efficient for multiple searches).
        
        Args:
            query_embeddings: Query embeddings (n_queries, embedding_dim)
            index: Pre-loaded FAISS index
            k: Number of nearest neighbors to retrieve
            
        Returns:
            Tuple of (distances, indices)
        """
        # Ensure query embeddings are float32
        if query_embeddings.dtype != np.float32:
            query_embeddings = query_embeddings.astype(np.float32)
            
        # Ensure 2D array
        if query_embeddings.ndim == 1:
            query_embeddings = query_embeddings.reshape(1, -1)
            
        # Search
        distances, indices = index.search(query_embeddings, k)
        
        return distances, indices
    
    def get_index_info(self, dataset_name: str, index_type: str = None) -> Dict[str, Any]:
        """
        Get information about a FAISS index.
        
        Args:
            dataset_name: Name of dataset
            index_type: Type of index (default from config)
            
        Returns:
            Dictionary with index statistics
        """
        if index_type is None:
            index_type = INDEXING_CONFIG.get("faiss_default_index_type", "FlatL2")
            
        index_name = f"{dataset_name}_{index_type}"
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
    
    def list_indices(self, dataset_name: str = None) -> List[str]:
        """
        List all available FAISS indices.
        
        Args:
            dataset_name: Optional dataset filter
        
        Returns:
            List of index names
        """
        indices = []
        for index_path in self.index_dir.iterdir():
            if index_path.is_dir() and (index_path / "index.faiss").exists():
                if dataset_name is None or dataset_name in index_path.name:
                    indices.append(index_path.name)
        return indices
    
    def get_available_index_types(self, dataset_name: str) -> List[str]:
        """
        Get available index types for a dataset.
        
        Args:
            dataset_name: Name of dataset
            
        Returns:
            List of available index types
        """
        available_types = []
        for index_type in ["FlatL2", "IVFPQ"]:
            index_name = f"{dataset_name}_{index_type}"
            index_path = self.index_dir / index_name
            if index_path.exists() and (index_path / "index.faiss").exists():
                available_types.append(index_type)
        return available_types 