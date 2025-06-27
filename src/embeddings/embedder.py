"""
Granite Embedder
Handles embedding generation using IBM Granite models with caching support.
"""

import logging
import pickle
import hashlib
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
from tqdm import tqdm

from sentence_transformers import SentenceTransformer
import torch

from ..config import EMBEDDING_CONFIG, CACHE_CONFIG

logger = logging.getLogger(__name__)


class GraniteEmbedder:
    """
    Handles embedding generation using IBM Granite embedding models.
    """
    
    def __init__(self,
                 model_name: str = None,
                 batch_size: int = None,
                 max_seq_length: int = None,
                 device: str = None,
                 cache_dir: Path = None):
        """
        Initialize the Granite embedder.
        
        Args:
            model_name: Name of the embedding model
            batch_size: Batch size for encoding
            max_seq_length: Maximum sequence length
            device: Device to use ('cpu', 'cuda', or 'auto')
            cache_dir: Directory for caching embeddings
        """
        self.model_name = model_name or EMBEDDING_CONFIG["model_name"]
        self.batch_size = batch_size or EMBEDDING_CONFIG["batch_size"]
        self.max_seq_length = max_seq_length or EMBEDDING_CONFIG["max_seq_length"]
        self.cache_dir = Path(cache_dir or CACHE_CONFIG["embedding_cache_dir"])
        
        # Set device
        if device == "auto" or device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        # Create cache directory
        self.cache_dir.mkdir(exist_ok=True)
        
        # Initialize model
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        
        # Set max sequence length if specified
        if self.max_seq_length:
            self.model.max_seq_length = self.max_seq_length
            
        logger.info(f"GraniteEmbedder initialized: {self.model_name} on {self.device}")
        logger.info(f"Model max sequence length: {self.model.max_seq_length}")
    
    def embed_texts(self, texts: List[str], 
                   cache_key: str = None,
                   show_progress: bool = True) -> np.ndarray:
        """
        Embed a list of texts.
        
        Args:
            texts: List of text strings to embed
            cache_key: Optional cache key for storing/loading embeddings
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings with shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([])
            
        # Check cache if key provided
        if cache_key and CACHE_CONFIG["cache_embeddings"]:
            embeddings = self._load_from_cache(cache_key, len(texts))
            if embeddings is not None and not CACHE_CONFIG["force_recompute"]:
                logger.info(f"Loaded embeddings from cache: {cache_key}")
                return embeddings
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} texts...")
        
        # Use sentence-transformers encode method with progress bar
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 normalization for better retrieval
        )
        
        # Cache embeddings if key provided
        if cache_key and CACHE_CONFIG["cache_embeddings"]:
            self._save_to_cache(embeddings, cache_key)
            
        logger.info(f"Generated embeddings: shape {embeddings.shape}")
        return embeddings
    
    def embed_chunks(self, chunks: List[Dict[str, Any]], 
                    cache_key: str = None) -> np.ndarray:
        """
        Embed text chunks.
        
        Args:
            chunks: List of chunk dictionaries with 'text' key
            cache_key: Optional cache key for caching
            
        Returns:
            Numpy array of embeddings
        """
        texts = [chunk["text"] for chunk in chunks]
        return self.embed_texts(texts, cache_key=cache_key)
    
    def embed_queries(self, queries: Dict[str, str], 
                     cache_key: str = None) -> Dict[str, np.ndarray]:
        """
        Embed queries from BEIR format.
        
        Args:
            queries: Dict mapping query_id to query_text
            cache_key: Optional cache key for caching
            
        Returns:
            Dict mapping query_id to embedding array
        """
        query_ids = list(queries.keys())
        query_texts = list(queries.values())
        
        embeddings = self.embed_texts(query_texts, cache_key=cache_key)
        
        # Return as dictionary
        return {qid: emb for qid, emb in zip(query_ids, embeddings)}
    
    def get_embedding_dim(self) -> int:
        """
        Get the dimensionality of embeddings.
        
        Returns:
            Embedding dimensionality
        """
        return self.model.get_sentence_embedding_dimension()
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """
        Get the cache file path for a given key.
        
        Args:
            cache_key: Cache key
            
        Returns:
            Path to cache file
        """
        # Create a hash of the cache key for the filename
        key_hash = hashlib.md5(cache_key.encode()).hexdigest()
        return self.cache_dir / f"embeddings_{key_hash}.pkl"
    
    def _save_to_cache(self, embeddings: np.ndarray, cache_key: str):
        """
        Save embeddings to cache.
        
        Args:
            embeddings: Embeddings to cache
            cache_key: Cache key
        """
        try:
            cache_path = self._get_cache_path(cache_key)
            cache_data = {
                "embeddings": embeddings,
                "cache_key": cache_key,
                "model_name": self.model_name,
                "shape": embeddings.shape
            }
            
            with open(cache_path, "wb") as f:
                pickle.dump(cache_data, f)
                
            logger.info(f"Saved embeddings to cache: {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to save embeddings to cache: {e}")
    
    def _load_from_cache(self, cache_key: str, expected_size: int = None) -> Optional[np.ndarray]:
        """
        Load embeddings from cache.
        
        Args:
            cache_key: Cache key
            expected_size: Expected number of embeddings
            
        Returns:
            Embeddings if found and valid, None otherwise
        """
        try:
            cache_path = self._get_cache_path(cache_key)
            
            if not cache_path.exists():
                return None
                
            with open(cache_path, "rb") as f:
                cache_data = pickle.load(f)
            
            # Validate cache
            if cache_data.get("model_name") != self.model_name:
                logger.warning(f"Cache model mismatch: {cache_data.get('model_name')} != {self.model_name}")
                return None
                
            embeddings = cache_data["embeddings"]
            
            if expected_size and len(embeddings) != expected_size:
                logger.warning(f"Cache size mismatch: {len(embeddings)} != {expected_size}")
                return None
                
            return embeddings
            
        except Exception as e:
            logger.warning(f"Failed to load embeddings from cache: {e}")
            return None
    
    def clear_cache(self, cache_key: str = None):
        """
        Clear cached embeddings.
        
        Args:
            cache_key: Specific cache key to clear, or None to clear all
        """
        if cache_key:
            cache_path = self._get_cache_path(cache_key)
            if cache_path.exists():
                cache_path.unlink()
                logger.info(f"Cleared cache: {cache_key}")
        else:
            # Clear all cache files
            for cache_file in self.cache_dir.glob("embeddings_*.pkl"):
                cache_file.unlink()
            logger.info("Cleared all embedding cache files") 