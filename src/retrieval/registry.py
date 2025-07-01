"""
Retriever Registry System
Makes it easy to add and manage retrieval methods.
"""

import logging
from typing import Dict, Type, List, Any, Callable
from .base import BaseRetriever

logger = logging.getLogger(__name__)


class RetrieverRegistry:
    """
    Registry for retrieval methods. Makes it easy to add new retrievers.
    """
    
    def __init__(self):
        self._retrievers: Dict[str, Dict[str, Any]] = {}
        
    def register(self, 
                name: str, 
                retriever_class: Type[BaseRetriever],
                description: str = "",
                category: str = "general",
                dependencies: List[str] = None):
        """
        Register a new retriever.
        
        Args:
            name: Unique name for the retriever
            retriever_class: The retriever class
            description: Human-readable description
            category: Category (e.g., "lexical", "semantic", "hybrid")
            dependencies: List of required dependencies/indices
        """
        if name in self._retrievers:
            logger.warning(f"Retriever '{name}' already registered, overwriting")
            
        self._retrievers[name] = {
            "class": retriever_class,
            "description": description,
            "category": category,
            "dependencies": dependencies or [],
            "name": name
        }
        
        logger.info(f"Registered retriever: {name} ({category})")
    
    def get_retriever(self, name: str, dataset_name: str, **kwargs) -> BaseRetriever:
        """
        Get an instance of a registered retriever.
        
        Args:
            name: Name of the retriever
            dataset_name: Dataset to initialize for
            **kwargs: Additional arguments for retriever
            
        Returns:
            Initialized retriever instance
        """
        if name not in self._retrievers:
            raise ValueError(f"Retriever '{name}' not registered. Available: {list(self._retrievers.keys())}")
            
        retriever_info = self._retrievers[name]
        retriever_class = retriever_info["class"]
        
        try:
            return retriever_class(dataset_name=dataset_name, **kwargs)
        except Exception as e:
            logger.error(f"Failed to initialize retriever '{name}': {e}")
            raise
    
    def list_retrievers(self, category: str = None) -> List[Dict[str, Any]]:
        """
        List all registered retrievers.
        
        Args:
            category: Optional category filter
            
        Returns:
            List of retriever information
        """
        retrievers = []
        for name, info in self._retrievers.items():
            if category is None or info["category"] == category:
                retrievers.append({
                    "name": name,
                    "description": info["description"],
                    "category": info["category"],
                    "dependencies": info["dependencies"]
                })
        return retrievers
    
    def get_categories(self) -> List[str]:
        """Get all available categories."""
        return list(set(info["category"] for info in self._retrievers.values()))
    
    def check_dependencies(self, name: str, dataset_name: str) -> Dict[str, bool]:
        """
        Check if dependencies are available for a retriever.
        
        Args:
            name: Retriever name
            dataset_name: Dataset name
            
        Returns:
            Dict mapping dependency to availability status
        """
        if name not in self._retrievers:
            raise ValueError(f"Retriever '{name}' not registered")
            
        dependencies = self._retrievers[name]["dependencies"]
        status = {}
        
        for dep in dependencies:
            # Check if dependency exists (simplified check)
            if "bm25" in dep.lower():
                # Check BM25 indices
                try:
                    from ..indexing import BM25Indexer
                    indexer = BM25Indexer()
                    tables = indexer.list_tables()
                    status[dep] = any(dataset_name in table for table in tables)
                except:
                    status[dep] = False
            elif "faiss" in dep.lower():
                # Check FAISS indices
                try:
                    from ..indexing import FAISSIndexer
                    indexer = FAISSIndexer()
                    indices = indexer.list_indices()
                    status[dep] = any(dataset_name in index for index in indices)
                except:
                    status[dep] = False
            else:
                status[dep] = True  # Unknown dependency, assume available
                
        return status


# Global registry instance
retriever_registry = RetrieverRegistry()


def register_retriever(name: str, 
                      description: str = "",
                      category: str = "general",
                      dependencies: List[str] = None):
    """
    Decorator to register a retriever class.
    
    Args:
        name: Unique name for the retriever
        description: Human-readable description
        category: Category (e.g., "lexical", "semantic", "hybrid")
        dependencies: List of required dependencies
    """
    def decorator(retriever_class: Type[BaseRetriever]):
        retriever_registry.register(
            name=name,
            retriever_class=retriever_class,
            description=description,
            category=category,
            dependencies=dependencies
        )
        return retriever_class
    return decorator


# Register default retrievers
def register_default_retrievers():
    """Register the default retrieval methods."""
    from .bm25_retriever import BM25Retriever
    from .semantic_retriever import SemanticRetriever
    from .fusion_retriever import RRFRetriever
    from .weighted_fusion_retriever import WeightedFusionRetriever
    from .threshold_replacement_retriever import ThresholdReplacementRetriever
    from .reranked_retriever import RerankedRetriever
    
    retriever_registry.register(
        name="bm25",
        retriever_class=BM25Retriever,
        description="BM25 with enhanced analyzer (stemming + stopword removal)",
        category="lexical",
        dependencies=["bm25_index"]
    )
    
    retriever_registry.register(
        name="semantic",
        retriever_class=SemanticRetriever,
        description="Dense retrieval using IBM Granite embeddings + FAISS FlatL2",
        category="semantic", 
        dependencies=["faiss_index", "embeddings"]
    )
    
    retriever_registry.register(
        name="rrf",
        retriever_class=RRFRetriever,
        description="Reciprocal Rank Fusion combining BM25 and semantic search",
        category="hybrid",
        dependencies=["bm25_index", "faiss_index", "embeddings"]
    )
    
    # Register weighted fusion variants with default robust normalization
    retriever_registry.register(
        name="weighted_fusion_balanced",
        retriever_class=lambda dataset_name, **kwargs: WeightedFusionRetriever(
            dataset_name, config_name="balanced", normalization_method="robust", 
            lower_percentile=10, upper_percentile=90, **kwargs
        ),
        description="Weighted fusion (0.5/0.5) with robust normalization",
        category="hybrid",
        dependencies=["bm25_index", "faiss_index", "embeddings"]
    )
    
    retriever_registry.register(
        name="weighted_fusion_bm25_heavy",
        retriever_class=lambda dataset_name, **kwargs: WeightedFusionRetriever(
            dataset_name, config_name="bm25_heavy", normalization_method="robust",
            lower_percentile=10, upper_percentile=90, **kwargs
        ),
        description="Weighted fusion favoring BM25 (0.7/0.3) with robust normalization",
        category="hybrid",
        dependencies=["bm25_index", "faiss_index", "embeddings"]
    )
    
    retriever_registry.register(
        name="weighted_fusion_semantic_heavy",
        retriever_class=lambda dataset_name, **kwargs: WeightedFusionRetriever(
            dataset_name, config_name="semantic_heavy", normalization_method="robust",
            lower_percentile=10, upper_percentile=90, **kwargs
        ),
        description="Weighted fusion favoring semantic (0.3/0.7) with robust normalization",
        category="hybrid",
        dependencies=["bm25_index", "faiss_index", "embeddings"]
    )
    
    # Register additional normalization variants
    retriever_registry.register(
        name="weighted_fusion_zscore",
        retriever_class=lambda dataset_name, **kwargs: WeightedFusionRetriever(
            dataset_name, config_name="balanced", normalization_method="z_score",
            clip_range=(-2.5, 2.5), **kwargs
        ),
        description="Weighted fusion (0.5/0.5) with z-score normalization",
        category="hybrid",
        dependencies=["bm25_index", "faiss_index", "embeddings"]
    )
    
    retriever_registry.register(
        name="weighted_fusion_rank",
        retriever_class=lambda dataset_name, **kwargs: WeightedFusionRetriever(
            dataset_name, config_name="balanced", normalization_method="rank", **kwargs
        ),
        description="Weighted fusion (0.5/0.5) with rank-based normalization",
        category="hybrid",
        dependencies=["bm25_index", "faiss_index", "embeddings"]
    )
    
    # Register threshold replacement variants (will be initialized with CE evaluator during eval)
    retriever_registry.register(
        name="threshold_replacement_p50",
        retriever_class=lambda dataset_name, **kwargs: ThresholdReplacementRetriever(
            dataset_name, percentile=50, **kwargs
        ),
        description="Threshold replacement at 50th percentile CE score",
        category="hybrid",
        dependencies=["bm25_index", "faiss_index", "embeddings", "cross_encoder"]
    )
    
    retriever_registry.register(
        name="threshold_replacement_p75",
        retriever_class=lambda dataset_name, **kwargs: ThresholdReplacementRetriever(
            dataset_name, percentile=75, **kwargs
        ),
        description="Threshold replacement at 75th percentile CE score",
        category="hybrid",
        dependencies=["bm25_index", "faiss_index", "embeddings", "cross_encoder"]
    )
    
    retriever_registry.register(
        name="threshold_replacement_p90",
        retriever_class=lambda dataset_name, **kwargs: ThresholdReplacementRetriever(
            dataset_name, percentile=90, **kwargs
        ),
        description="Threshold replacement at 90th percentile CE score",
        category="hybrid",
        dependencies=["bm25_index", "faiss_index", "embeddings", "cross_encoder"]
    )
    
    # Note: Reranked variants will be registered dynamically based on cross-encoder availability
    
    logger.info("Registered default retrievers with new hybrid methods")


# Initialize default retrievers
register_default_retrievers() 