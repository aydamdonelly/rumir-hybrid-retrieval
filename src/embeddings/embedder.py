"""
Granite Embedder (New Implementation)
Clean embedder using dedicated cache management with clear separation of concerns.
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
from tqdm import tqdm

from sentence_transformers import SentenceTransformer
import torch

from ..config import get_config
from .embedding_cache import EmbeddingCache, CacheManager, CacheKeyGenerator, CachePolicy
from ..utils.error_handling import ErrorReporter, ErrorCategory, RecoverableError

logger = logging.getLogger(__name__)


class GraniteEmbedder:
    """
    Clean embedder using IBM Granite models with dedicated cache management.
    Separates embedding generation from cache management for better maintainability.
    """
    
    def __init__(self,
                 model_name: str = None,
                 batch_size: int = None,
                 max_seq_length: int = None,
                 device: str = None,
                 cache_manager: Optional[CacheManager] = None,
                 cache_type: str = "persistent",
                 enable_cache: bool = True):
        """
        Initialize the Granite embedder with dedicated cache management.
        
        Args:
            model_name: Name of the embedding model
            batch_size: Batch size for encoding
            max_seq_length: Maximum sequence length
            device: Device to use ('cpu', 'cuda', or 'auto')
            cache_manager: Cache manager instance
            cache_type: Type of cache to use (persistent, temporary, size_based, disabled)
            enable_cache: Whether to enable caching
        """
        config = get_config()
        
        # Model configuration
        self.model_name = model_name or config.embeddings.model.get("name", "BAAI/bge-small-en-v1.5")
        self.batch_size = batch_size or config.embeddings.batch_size
        self.max_seq_length = max_seq_length or config.embeddings.model.get("max_sequence_length", 512)
        
        # Set device
        if device == "auto" or device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        # Cache management
        self.cache_manager = cache_manager or CacheManager()
        self.cache_type = cache_type if enable_cache else "disabled"
        self.cache = self.cache_manager.get_cache(self.cache_type)
        self.key_generator = CacheKeyGenerator()
        
        # Error handling
        self.error_reporter = ErrorReporter(f"GraniteEmbedder-{self.model_name}")
        
        # Initialize model
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        
        # Set max sequence length if specified
        if self.max_seq_length:
            self.model.max_seq_length = self.max_seq_length
        
        # Get model version for cache validation
        self.model_version = getattr(self.model, 'model_version', '1.0')
        
        logger.info(f"GraniteEmbedder initialized:")
        logger.info(f"  Model: {self.model_name} on {self.device}")
        logger.info(f"  Max sequence length: {self.model.max_seq_length}")
        logger.info(f"  Cache type: {self.cache_type}")
        logger.info(f"  Embedding dimension: {self.get_embedding_dim()}")
    
    def embed_texts(self, 
                   texts: List[str], 
                   cache_key: str = None,
                   show_progress: bool = True,
                   use_cache: bool = True) -> np.ndarray:
        """
        Embed a list of texts with clean cache management.
        
        Args:
            texts: List of text strings to embed
            cache_key: Optional cache key for storing/loading embeddings
            show_progress: Whether to show progress bar
            use_cache: Whether to use cache for this operation
            
        Returns:
            Numpy array of embeddings with shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([])
        
        # Generate cache key if not provided
        if use_cache and cache_key is None:
            cache_key = self.key_generator.generate_key(
                texts=texts,
                model_name=self.model_name,
                model_version=self.model_version
            )
        
        # Try to load from cache
        if use_cache and cache_key:
            cached_embeddings = self.cache.get(
                cache_key=cache_key,
                model_name=self.model_name,
                model_version=self.model_version,
                embedding_dim=self.get_embedding_dim(),
                expected_size=len(texts)
            )
            
            if cached_embeddings is not None:
                logger.info(f"Loaded embeddings from cache: {cache_key}")
                return cached_embeddings
        
        # Generate embeddings
        try:
            logger.info(f"Generating embeddings for {len(texts)} texts...")
            
            # Use sentence-transformers encode method
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True  # L2 normalization for better retrieval
            )
            
            # Cache embeddings if enabled
            if use_cache and cache_key:
                success = self.cache.put(
                    cache_key=cache_key,
                    embeddings=embeddings,
                    model_name=self.model_name,
                    model_version=self.model_version,
                    texts=texts
                )
                
                if success:
                    logger.debug(f"Cached embeddings: {cache_key}")
                else:
                    logger.warning(f"Failed to cache embeddings: {cache_key}")
            
            logger.info(f"Generated embeddings: shape {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            error = RecoverableError(
                f"Failed to generate embeddings: {str(e)}",
                ErrorCategory.EMBEDDING
            )
            self.error_reporter.report_error(error, should_raise=True)
    
    def embed_chunks(self, 
                    chunks: List[Dict[str, Any]], 
                    cache_key: str = None,
                    use_cache: bool = True) -> np.ndarray:
        """
        Embed text chunks with automatic cache key generation.
        
        Args:
            chunks: List of chunk dictionaries with 'text' key
            cache_key: Optional cache key for caching
            use_cache: Whether to use cache
            
        Returns:
            Numpy array of embeddings
        """
        if not chunks:
            return np.array([])
        
        texts = [chunk["text"] for chunk in chunks]
        
        # Generate cache key if not provided
        if use_cache and cache_key is None:
            cache_key = self.key_generator.generate_chunk_key(
                chunks=chunks,
                model_name=self.model_name,
                model_version=self.model_version
            )
        
        return self.embed_texts(texts, cache_key=cache_key, use_cache=use_cache)
    
    def embed_queries(self, 
                     queries: Dict[str, str], 
                     cache_key: str = None,
                     use_cache: bool = True) -> Dict[str, np.ndarray]:
        """
        Embed queries from BEIR format with automatic cache key generation.
        
        Args:
            queries: Dict mapping query_id to query_text
            cache_key: Optional cache key for caching
            use_cache: Whether to use cache
            
        Returns:
            Dict mapping query_id to embedding array
        """
        if not queries:
            return {}
        
        query_ids = list(queries.keys())
        query_texts = list(queries.values())
        
        # Generate cache key if not provided
        if use_cache and cache_key is None:
            cache_key = self.key_generator.generate_query_key(
                queries=queries,
                model_name=self.model_name,
                model_version=self.model_version
            )
        
        embeddings = self.embed_texts(query_texts, cache_key=cache_key, use_cache=use_cache)
        
        # Return as dictionary
        return {qid: emb for qid, emb in zip(query_ids, embeddings)}
    
    def get_embedding_dim(self) -> int:
        """
        Get the dimensionality of embeddings.
        
        Returns:
            Embedding dimensionality
        """
        return self.model.get_sentence_embedding_dimension()
    
    def clear_cache(self, cache_key: str = None, pattern: str = None):
        """
        Clear cached embeddings.
        
        Args:
            cache_key: Specific cache key to clear
            pattern: Pattern to match cache keys, or None to clear all
        """
        if cache_key:
            invalidated = self.cache.invalidate(cache_key=cache_key)
            logger.info(f"Cleared cache for key: {cache_key}")
        elif pattern:
            invalidated = self.cache.invalidate(pattern=pattern)
            logger.info(f"Cleared {invalidated} cache entries matching pattern: {pattern}")
        else:
            invalidated = self.cache.invalidate()
            logger.info(f"Cleared all {invalidated} cache entries")
    
    def cleanup_expired_cache(self):
        """Clean up expired cache entries"""
        removed = self.cache.cleanup_expired()
        if removed > 0:
            logger.info(f"Cleaned up {removed} expired cache entries")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """
        Get cache information and statistics.
        
        Returns:
            Dictionary with cache information
        """
        return self.cache.get_cache_info()
    
    def configure_cache(self, cache_type: str):
        """
        Reconfigure cache type.
        
        Args:
            cache_type: New cache type to use
        """
        self.cache_type = cache_type
        self.cache = self.cache_manager.get_cache(cache_type)
        logger.info(f"Cache reconfigured to: {cache_type}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "device": self.device,
            "batch_size": self.batch_size,
            "max_seq_length": self.max_seq_length,
            "embedding_dim": self.get_embedding_dim(),
            "cache_type": self.cache_type,
            "cache_enabled": self.cache_type != "disabled"
        }
    
    @classmethod
    def create_with_cache_policy(cls, 
                                cache_policy: CachePolicy,
                                ttl_seconds: Optional[int] = None,
                                max_cache_size_mb: int = 1024,
                                **kwargs) -> 'GraniteEmbedder':
        """
        Create embedder with specific cache policy.
        
        Args:
            cache_policy: Cache policy to use
            ttl_seconds: Time-to-live for cache entries
            max_cache_size_mb: Maximum cache size in MB
            **kwargs: Additional embedder arguments
            
        Returns:
            GraniteEmbedder instance with custom cache
        """
        # Create custom cache
        cache = EmbeddingCache(
            policy=cache_policy,
            ttl_seconds=ttl_seconds,
            max_cache_size_mb=max_cache_size_mb
        )
        
        # Create cache manager with custom cache
        cache_manager = CacheManager()
        cache_manager.persistent_cache = cache
        
        return cls(cache_manager=cache_manager, **kwargs)
    
    @classmethod
    def create_for_evaluation(cls, **kwargs) -> 'GraniteEmbedder':
        """
        Create embedder optimized for evaluation (no caching).
        
        Args:
            **kwargs: Additional embedder arguments
            
        Returns:
            GraniteEmbedder instance optimized for evaluation
        """
        return cls(cache_type="disabled", **kwargs)
    
    @classmethod
    def create_for_production(cls, **kwargs) -> 'GraniteEmbedder':
        """
        Create embedder optimized for production (persistent caching).
        
        Args:
            **kwargs: Additional embedder arguments
            
        Returns:
            GraniteEmbedder instance optimized for production
        """
        return cls(cache_type="persistent", **kwargs)