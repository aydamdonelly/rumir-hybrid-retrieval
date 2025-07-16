"""
Embedding Cache Management
Dedicated caching system for embeddings with clear policies and validation.
"""

import logging
import pickle
import hashlib
import json
import time
from typing import Dict, List, Any, Optional, Union, Tuple
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from enum import Enum
import numpy as np

from ..config import get_config
from ..utils.error_handling import ErrorReporter, ErrorCategory, RecoverableError

logger = logging.getLogger(__name__)


class CachePolicy(Enum):
    """Cache policy types"""
    ALWAYS = "always"           # Always cache
    NEVER = "never"             # Never cache
    SIZE_BASED = "size_based"   # Cache based on size thresholds
    TIME_BASED = "time_based"   # Cache based on time-to-live


@dataclass
class CacheMetadata:
    """Metadata for cached embeddings"""
    cache_key: str
    model_name: str
    model_version: str
    embedding_dim: int
    num_embeddings: int
    created_at: str
    last_accessed: str
    cache_version: str = "1.0"
    content_hash: str = ""
    size_bytes: int = 0
    ttl_seconds: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CacheMetadata':
        """Create from dictionary"""
        return cls(**data)
    
    def is_expired(self) -> bool:
        """Check if cache entry is expired"""
        if not self.ttl_seconds:
            return False
        
        created_time = datetime.fromisoformat(self.created_at)
        return datetime.now() - created_time > timedelta(seconds=self.ttl_seconds)
    
    def is_compatible(self, model_name: str, model_version: str, embedding_dim: int) -> bool:
        """Check if cache is compatible with current model"""
        return (
            self.model_name == model_name and
            self.model_version == model_version and
            self.embedding_dim == embedding_dim
        )


class CacheKeyGenerator:
    """Generates consistent cache keys for embeddings"""
    
    def __init__(self, include_model_info: bool = True):
        """
        Initialize cache key generator.
        
        Args:
            include_model_info: Whether to include model info in keys
        """
        self.include_model_info = include_model_info
        
    def generate_key(self, 
                    texts: List[str], 
                    model_name: str = None,
                    model_version: str = None,
                    prefix: str = None,
                    custom_data: Dict[str, Any] = None) -> str:
        """
        Generate a consistent cache key.
        
        Args:
            texts: List of texts to embed
            model_name: Model name
            model_version: Model version
            prefix: Optional prefix for the key
            custom_data: Additional data to include in key
            
        Returns:
            Generated cache key
        """
        key_components = []
        
        # Add prefix if provided
        if prefix:
            key_components.append(f"prefix:{prefix}")
        
        # Add model information if enabled
        if self.include_model_info:
            if model_name:
                key_components.append(f"model:{model_name}")
            if model_version:
                key_components.append(f"version:{model_version}")
        
        # Add custom data
        if custom_data:
            sorted_data = sorted(custom_data.items())
            for key, value in sorted_data:
                key_components.append(f"{key}:{value}")
        
        # Add text count
        key_components.append(f"count:{len(texts)}")
        
        # Add content hash
        content_hash = self._generate_content_hash(texts)
        key_components.append(f"content:{content_hash}")
        
        # Combine all components
        full_key = "|".join(key_components)
        
        # Generate final hash
        key_hash = hashlib.sha256(full_key.encode()).hexdigest()[:16]
        
        return f"{prefix or 'embedding'}_{key_hash}"
    
    def _generate_content_hash(self, texts: List[str]) -> str:
        """Generate hash of text content"""
        # Sort texts to ensure consistent hashing regardless of order
        sorted_texts = sorted(texts)
        content = "\n".join(sorted_texts)
        return hashlib.md5(content.encode()).hexdigest()[:12]
    
    def generate_query_key(self, queries: Dict[str, str], **kwargs) -> str:
        """Generate cache key for query embeddings"""
        # Convert to sorted list for consistent hashing
        texts = [queries[qid] for qid in sorted(queries.keys())]
        return self.generate_key(texts, prefix="queries", **kwargs)
    
    def generate_chunk_key(self, chunks: List[Dict[str, Any]], **kwargs) -> str:
        """Generate cache key for chunk embeddings"""
        texts = [chunk["text"] for chunk in chunks]
        return self.generate_key(texts, prefix="chunks", **kwargs)


class EmbeddingCache:
    """Dedicated caching system for embeddings"""
    
    def __init__(self, 
                 cache_dir: Path = None,
                 policy: CachePolicy = CachePolicy.ALWAYS,
                 ttl_seconds: Optional[int] = None,
                 max_cache_size_mb: int = 1024,
                 key_generator: Optional[CacheKeyGenerator] = None):
        """
        Initialize embedding cache.
        
        Args:
            cache_dir: Directory for cache files
            policy: Cache policy
            ttl_seconds: Time-to-live for cache entries
            max_cache_size_mb: Maximum cache size in MB
            key_generator: Cache key generator
        """
        config = get_config()
        
        self.cache_dir = cache_dir or config.directories.cache_dir / "embeddings"
        self.policy = policy
        self.ttl_seconds = ttl_seconds
        self.max_cache_size_mb = max_cache_size_mb
        self.key_generator = key_generator or CacheKeyGenerator()
        
        # Create cache directory
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Error reporter for cache operations
        self.error_reporter = ErrorReporter("EmbeddingCache")
        
        # Cache statistics
        self.stats = {
            "hits": 0,
            "misses": 0,
            "writes": 0,
            "invalidations": 0,
            "errors": 0
        }
        
        logger.info(f"EmbeddingCache initialized: {self.cache_dir}")
        logger.info(f"Policy: {self.policy.value}, TTL: {self.ttl_seconds}s, Max size: {self.max_cache_size_mb}MB")
    
    def get(self, 
           cache_key: str,
           model_name: str,
           model_version: str,
           embedding_dim: int,
           expected_size: Optional[int] = None) -> Optional[np.ndarray]:
        """
        Get embeddings from cache.
        
        Args:
            cache_key: Cache key
            model_name: Model name for validation
            model_version: Model version for validation
            embedding_dim: Expected embedding dimension
            expected_size: Expected number of embeddings
            
        Returns:
            Cached embeddings if valid, None otherwise
        """
        if self.policy == CachePolicy.NEVER:
            return None
        
        try:
            cache_path = self._get_cache_path(cache_key)
            
            if not cache_path.exists():
                self.stats["misses"] += 1
                return None
            
            # Load cache data
            cache_data = self._load_cache_data(cache_path)
            if cache_data is None:
                self.stats["misses"] += 1
                return None
            
            metadata = cache_data["metadata"]
            embeddings = cache_data["embeddings"]
            
            # Validate cache
            if not self._validate_cache(metadata, model_name, model_version, embedding_dim, expected_size):
                self.stats["misses"] += 1
                return None
            
            # Update last accessed time
            metadata.last_accessed = datetime.now().isoformat()
            self._save_metadata(cache_path, metadata)
            
            self.stats["hits"] += 1
            logger.debug(f"Cache hit: {cache_key}")
            
            return embeddings
            
        except Exception as e:
            self.stats["errors"] += 1
            error = RecoverableError(
                f"Failed to load from cache: {str(e)}",
                ErrorCategory.STORAGE
            )
            self.error_reporter.report_error(error, should_raise=False)
            return None
    
    def put(self, 
           cache_key: str,
           embeddings: np.ndarray,
           model_name: str,
           model_version: str,
           texts: List[str] = None) -> bool:
        """
        Store embeddings in cache.
        
        Args:
            cache_key: Cache key
            embeddings: Embeddings to cache
            model_name: Model name
            model_version: Model version
            texts: Original texts (for content hash)
            
        Returns:
            True if successfully cached, False otherwise
        """
        if self.policy == CachePolicy.NEVER:
            return False
        
        try:
            # Check size policy
            if self.policy == CachePolicy.SIZE_BASED:
                size_mb = embeddings.nbytes / (1024 * 1024)
                if size_mb > self.max_cache_size_mb:
                    logger.info(f"Skipping cache: size {size_mb:.1f}MB exceeds limit {self.max_cache_size_mb}MB")
                    return False
            
            # Create metadata
            metadata = CacheMetadata(
                cache_key=cache_key,
                model_name=model_name,
                model_version=model_version,
                embedding_dim=embeddings.shape[1] if embeddings.ndim > 1 else 1,
                num_embeddings=len(embeddings),
                created_at=datetime.now().isoformat(),
                last_accessed=datetime.now().isoformat(),
                content_hash=self.key_generator._generate_content_hash(texts) if texts else "",
                size_bytes=embeddings.nbytes,
                ttl_seconds=self.ttl_seconds
            )
            
            # Save to cache
            cache_path = self._get_cache_path(cache_key)
            cache_data = {
                "metadata": metadata,
                "embeddings": embeddings
            }
            
            self._save_cache_data(cache_path, cache_data)
            
            self.stats["writes"] += 1
            logger.debug(f"Cache write: {cache_key} ({embeddings.shape})")
            
            return True
            
        except Exception as e:
            self.stats["errors"] += 1
            error = RecoverableError(
                f"Failed to save to cache: {str(e)}",
                ErrorCategory.STORAGE
            )
            self.error_reporter.report_error(error, should_raise=False)
            return False
    
    def invalidate(self, cache_key: str = None, pattern: str = None) -> int:
        """
        Invalidate cache entries.
        
        Args:
            cache_key: Specific cache key to invalidate
            pattern: Pattern to match cache keys
            
        Returns:
            Number of entries invalidated
        """
        invalidated = 0
        
        try:
            if cache_key:
                # Invalidate specific key
                cache_path = self._get_cache_path(cache_key)
                if cache_path.exists():
                    cache_path.unlink()
                    invalidated = 1
                    logger.info(f"Invalidated cache: {cache_key}")
            
            elif pattern:
                # Invalidate by pattern
                for cache_file in self.cache_dir.glob(f"*{pattern}*"):
                    if cache_file.suffix == ".pkl":
                        cache_file.unlink()
                        invalidated += 1
                
                logger.info(f"Invalidated {invalidated} cache entries matching pattern: {pattern}")
            
            else:
                # Invalidate all
                for cache_file in self.cache_dir.glob("*.pkl"):
                    cache_file.unlink()
                    invalidated += 1
                
                logger.info(f"Invalidated all {invalidated} cache entries")
            
            self.stats["invalidations"] += invalidated
            
        except Exception as e:
            error = RecoverableError(
                f"Failed to invalidate cache: {str(e)}",
                ErrorCategory.STORAGE
            )
            self.error_reporter.report_error(error, should_raise=False)
        
        return invalidated
    
    def cleanup_expired(self) -> int:
        """
        Remove expired cache entries.
        
        Returns:
            Number of expired entries removed
        """
        removed = 0
        
        try:
            for cache_file in self.cache_dir.glob("*.pkl"):
                try:
                    cache_data = self._load_cache_data(cache_file)
                    if cache_data and cache_data["metadata"].is_expired():
                        cache_file.unlink()
                        removed += 1
                        logger.debug(f"Removed expired cache: {cache_file.name}")
                except Exception as e:
                    logger.warning(f"Error checking cache file {cache_file}: {e}")
                    continue
            
            if removed > 0:
                logger.info(f"Cleaned up {removed} expired cache entries")
            
        except Exception as e:
            error = RecoverableError(
                f"Failed to cleanup expired cache: {str(e)}",
                ErrorCategory.STORAGE
            )
            self.error_reporter.report_error(error, should_raise=False)
        
        return removed
    
    def get_cache_info(self) -> Dict[str, Any]:
        """
        Get cache information and statistics.
        
        Returns:
            Dictionary with cache information
        """
        try:
            # Count cache files
            cache_files = list(self.cache_dir.glob("*.pkl"))
            total_files = len(cache_files)
            
            # Calculate total size
            total_size_bytes = sum(f.stat().st_size for f in cache_files)
            total_size_mb = total_size_bytes / (1024 * 1024)
            
            # Get oldest and newest files
            if cache_files:
                oldest_file = min(cache_files, key=lambda f: f.stat().st_mtime)
                newest_file = max(cache_files, key=lambda f: f.stat().st_mtime)
                
                oldest_time = datetime.fromtimestamp(oldest_file.stat().st_mtime)
                newest_time = datetime.fromtimestamp(newest_file.stat().st_mtime)
            else:
                oldest_time = newest_time = None
            
            # Calculate hit rate
            total_requests = self.stats["hits"] + self.stats["misses"]
            hit_rate = (self.stats["hits"] / total_requests * 100) if total_requests > 0 else 0
            
            return {
                "cache_dir": str(self.cache_dir),
                "policy": self.policy.value,
                "ttl_seconds": self.ttl_seconds,
                "max_cache_size_mb": self.max_cache_size_mb,
                "total_files": total_files,
                "total_size_mb": round(total_size_mb, 2),
                "oldest_entry": oldest_time.isoformat() if oldest_time else None,
                "newest_entry": newest_time.isoformat() if newest_time else None,
                "statistics": {
                    "hits": self.stats["hits"],
                    "misses": self.stats["misses"],
                    "writes": self.stats["writes"],
                    "invalidations": self.stats["invalidations"],
                    "errors": self.stats["errors"],
                    "hit_rate_percent": round(hit_rate, 1)
                }
            }
            
        except Exception as e:
            error = RecoverableError(
                f"Failed to get cache info: {str(e)}",
                ErrorCategory.STORAGE
            )
            self.error_reporter.report_error(error, should_raise=False)
            return {"error": str(e)}
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Get cache file path for a key"""
        return self.cache_dir / f"{cache_key}.pkl"
    
    def _load_cache_data(self, cache_path: Path) -> Optional[Dict[str, Any]]:
        """Load cache data from file"""
        try:
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            logger.warning(f"Failed to load cache data from {cache_path}: {e}")
            return None
    
    def _save_cache_data(self, cache_path: Path, cache_data: Dict[str, Any]):
        """Save cache data to file"""
        with open(cache_path, "wb") as f:
            pickle.dump(cache_data, f)
    
    def _save_metadata(self, cache_path: Path, metadata: CacheMetadata):
        """Update metadata in cache file"""
        try:
            cache_data = self._load_cache_data(cache_path)
            if cache_data:
                cache_data["metadata"] = metadata
                self._save_cache_data(cache_path, cache_data)
        except Exception as e:
            logger.warning(f"Failed to update metadata: {e}")
    
    def _validate_cache(self, 
                       metadata: CacheMetadata,
                       model_name: str,
                       model_version: str,
                       embedding_dim: int,
                       expected_size: Optional[int] = None) -> bool:
        """Validate cache entry"""
        
        # Check expiration
        if metadata.is_expired():
            logger.debug(f"Cache expired: {metadata.cache_key}")
            return False
        
        # Check model compatibility
        if not metadata.is_compatible(model_name, model_version, embedding_dim):
            logger.debug(f"Cache incompatible: {metadata.cache_key}")
            return False
        
        # Check size if specified
        if expected_size and metadata.num_embeddings != expected_size:
            logger.debug(f"Cache size mismatch: {metadata.num_embeddings} != {expected_size}")
            return False
        
        return True


class CacheManager:
    """High-level cache manager with multiple cache policies"""
    
    def __init__(self, cache_dir: Path = None):
        """
        Initialize cache manager.
        
        Args:
            cache_dir: Base cache directory
        """
        config = get_config()
        base_cache_dir = cache_dir or config.directories.cache_dir / "embeddings"
        
        # Create different cache instances for different policies
        self.persistent_cache = EmbeddingCache(
            cache_dir=base_cache_dir / "persistent",
            policy=CachePolicy.ALWAYS,
            ttl_seconds=None  # Never expires
        )
        
        self.temporary_cache = EmbeddingCache(
            cache_dir=base_cache_dir / "temporary", 
            policy=CachePolicy.TIME_BASED,
            ttl_seconds=3600  # 1 hour
        )
        
        self.size_based_cache = EmbeddingCache(
            cache_dir=base_cache_dir / "size_based",
            policy=CachePolicy.SIZE_BASED,
            max_cache_size_mb=512
        )
        
        self.disabled_cache = EmbeddingCache(
            cache_dir=base_cache_dir / "disabled",
            policy=CachePolicy.NEVER
        )
        
        logger.info("CacheManager initialized with multiple cache policies")
    
    def get_cache(self, cache_type: str = "persistent") -> EmbeddingCache:
        """
        Get cache instance by type.
        
        Args:
            cache_type: Type of cache to get
            
        Returns:
            Cache instance
        """
        cache_mapping = {
            "persistent": self.persistent_cache,
            "temporary": self.temporary_cache,
            "size_based": self.size_based_cache,
            "disabled": self.disabled_cache
        }
        
        return cache_mapping.get(cache_type, self.persistent_cache)
    
    def cleanup_all(self) -> Dict[str, int]:
        """
        Cleanup all cache instances.
        
        Returns:
            Dictionary with cleanup results
        """
        results = {}
        
        for cache_type in ["persistent", "temporary", "size_based"]:
            cache = self.get_cache(cache_type)
            results[cache_type] = cache.cleanup_expired()
        
        return results
    
    def get_all_cache_info(self) -> Dict[str, Dict[str, Any]]:
        """
        Get information about all caches.
        
        Returns:
            Dictionary with all cache information
        """
        return {
            "persistent": self.persistent_cache.get_cache_info(),
            "temporary": self.temporary_cache.get_cache_info(),
            "size_based": self.size_based_cache.get_cache_info(),
            "disabled": self.disabled_cache.get_cache_info()
        }