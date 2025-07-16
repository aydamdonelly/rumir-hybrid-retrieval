"""
Simplified Retriever Registry using Factory Pattern
Much simpler registry that leverages the new composition-based architecture.
"""

import logging
from typing import Dict, List, Any, Optional
from .retriever_factory import RetrieverFactory
from .unified_retriever import UnifiedRetriever

logger = logging.getLogger(__name__)


class SimpleRetrieverRegistry:
    """
    Simplified registry for retrieval methods using the factory pattern.
    Much cleaner than the old registry with complex dependency checking.
    """
    
    def __init__(self):
        # Registry is now just a reference to factory configurations
        self.configurations = RetrieverFactory.CONFIGURATIONS
        
    def get_retriever(self, name: str, dataset_name: str, **kwargs) -> UnifiedRetriever:
        """
        Get a retriever instance by name.
        
        Args:
            name: Name of the retriever configuration
            dataset_name: Dataset to initialize for
            **kwargs: Additional arguments passed to factory
            
        Returns:
            Configured UnifiedRetriever instance
        """
        try:
            return RetrieverFactory.create_retriever(name, dataset_name, **kwargs)
        except Exception as e:
            logger.error(f"Failed to create retriever '{name}': {e}")
            raise
    
    def list_retrievers(self, category: str = None) -> List[Dict[str, Any]]:
        """
        List all available retrievers.
        
        Args:
            category: Optional category filter (not used in simplified version)
            
        Returns:
            List of retriever information
        """
        retrievers = []
        for name, config in self.configurations.items():
            retriever_info = {
                "name": name,
                "description": config["description"],
                "components": config["components"],
                "fusion": config.get("fusion"),
                "reranking": config.get("reranking"),
                "category": self._infer_category(config)
            }
            retrievers.append(retriever_info)
        
        return retrievers
    
    def _infer_category(self, config: Dict[str, Any]) -> str:
        """Infer category from configuration"""
        components = config.get("components", [])
        
        if len(components) == 1:
            if "bm25" in components:
                return "lexical"
            elif "semantic" in components:
                return "semantic"
            elif "hierarchical_bm25" in components:
                return "lexical"
        else:
            # Multiple components
            has_reranking = config.get("reranking") is not None
            if has_reranking:
                return "neural"
            else:
                return "hybrid"
        
        return "general"
    
    def get_categories(self) -> List[str]:
        """Get all available categories"""
        categories = set()
        for config in self.configurations.values():
            categories.add(self._infer_category(config))
        return sorted(categories)
    
    def check_dependencies(self, name: str, dataset_name: str) -> Dict[str, bool]:
        """
        Check if dependencies are available for a retriever.
        Simplified version that only checks basic requirements.
        
        Args:
            name: Retriever name
            dataset_name: Dataset name
            
        Returns:
            Dict mapping dependency to availability status
        """
        if name not in self.configurations:
            raise ValueError(f"Retriever '{name}' not found")
        
        config = self.configurations[name]
        components = config.get("components", [])
        
        status = {}
        
        # Check component dependencies
        for component in components:
            if component == "bm25":
                status["bm25_index"] = self._check_bm25_dependency(dataset_name)
            elif component == "semantic":
                status["semantic_index"] = self._check_semantic_dependency(dataset_name)
            elif component == "hierarchical_bm25":
                status["hierarchical_bm25"] = self._check_hierarchical_bm25_dependency(dataset_name)
        
        # Check reranking dependencies
        if config.get("reranking"):
            status["cross_encoder"] = True  # Always available
        
        return status
    
    def _check_bm25_dependency(self, dataset_name: str) -> bool:
        """Check if BM25 index is available"""
        try:
            from ..indexing import BM25Indexer
            indexer = BM25Indexer()
            indexer._refresh_connection()
            tables = indexer.list_tables()
            expected_table = f"{dataset_name}_bm25"
            return expected_table in tables
        except Exception as e:
            logger.debug(f"BM25 dependency check failed: {e}")
            return False
    
    def _check_semantic_dependency(self, dataset_name: str) -> bool:
        """Check if semantic index is available"""
        # Check LanceDB vector index first
        try:
            from ..indexing import LanceDBVectorIndexer
            indexer = LanceDBVectorIndexer()
            indexer._refresh_connection()
            tables = indexer.list_tables()
            expected_table = f"{dataset_name}_vector"
            if expected_table in tables:
                return True
        except Exception as e:
            logger.debug(f"LanceDB vector dependency check failed: {e}")
        
        # Check FAISS as fallback
        try:
            from ..indexing import FAISSIndexer
            indexer = FAISSIndexer()
            indices = indexer.list_indices()
            return any(dataset_name in index for index in indices)
        except Exception as e:
            logger.debug(f"FAISS dependency check failed: {e}")
        
        return False
    
    def _check_hierarchical_bm25_dependency(self, dataset_name: str) -> bool:
        """Check if hierarchical BM25 is available"""
        # This is a simplified check - in reality, this would check the external system
        return True  # Assume available for now
    
    def get_available_retrievers(self, dataset_name: str) -> List[str]:
        """
        Get list of retrievers that have all dependencies satisfied.
        
        Args:
            dataset_name: Dataset name to check dependencies for
            
        Returns:
            List of available retriever names
        """
        available = []
        
        for name in self.configurations.keys():
            try:
                dependencies = self.check_dependencies(name, dataset_name)
                if all(dependencies.values()):
                    available.append(name)
            except Exception as e:
                logger.debug(f"Dependency check failed for {name}: {e}")
                continue
        
        return available
    
    def get_retriever_info(self, name: str) -> Dict[str, Any]:
        """
        Get detailed information about a retriever.
        
        Args:
            name: Retriever name
            
        Returns:
            Detailed retriever information
        """
        if name not in self.configurations:
            raise ValueError(f"Retriever '{name}' not found")
        
        config = self.configurations[name].copy()
        config["category"] = self._infer_category(config)
        
        return config
    
    def create_custom_retriever(self, 
                               dataset_name: str,
                               components: List[str],
                               fusion_config: Optional[Dict[str, Any]] = None,
                               reranking_config: Optional[Dict[str, Any]] = None,
                               **kwargs) -> UnifiedRetriever:
        """
        Create a custom retriever configuration.
        
        Args:
            dataset_name: Dataset name
            components: List of component types
            fusion_config: Fusion configuration
            reranking_config: Reranking configuration
            **kwargs: Additional configuration
            
        Returns:
            Custom UnifiedRetriever instance
        """
        return RetrieverFactory.create_custom_retriever(
            dataset_name=dataset_name,
            component_types=components,
            fusion_config=fusion_config,
            reranking_config=reranking_config,
            **kwargs
        )


# Global registry instance
simple_registry = SimpleRetrieverRegistry()


def get_retriever(name: str, dataset_name: str, **kwargs) -> UnifiedRetriever:
    """
    Convenience function to get a retriever from the global registry.
    
    Args:
        name: Retriever name
        dataset_name: Dataset name
        **kwargs: Additional configuration
        
    Returns:
        Configured UnifiedRetriever instance
    """
    return simple_registry.get_retriever(name, dataset_name, **kwargs)


def list_available_retrievers(dataset_name: str = None) -> List[str]:
    """
    Convenience function to list available retrievers.
    
    Args:
        dataset_name: Optional dataset name for dependency checking
        
    Returns:
        List of available retriever names
    """
    if dataset_name:
        return simple_registry.get_available_retrievers(dataset_name)
    else:
        return list(simple_registry.configurations.keys())


def get_retriever_info(name: str) -> Dict[str, Any]:
    """
    Convenience function to get retriever information.
    
    Args:
        name: Retriever name
        
    Returns:
        Retriever information
    """
    return simple_registry.get_retriever_info(name)


# Compatibility layer for old registry interface
class RetrieverRegistry:
    """
    Compatibility layer for old registry interface.
    Delegates to the new simplified registry.
    """
    
    def __init__(self):
        self.simple_registry = simple_registry
        logger.warning("RetrieverRegistry is deprecated. Use SimpleRetrieverRegistry or factory functions instead.")
    
    def get_retriever(self, name: str, dataset_name: str, **kwargs) -> UnifiedRetriever:
        """Get retriever (compatibility method)"""
        return self.simple_registry.get_retriever(name, dataset_name, **kwargs)
    
    def list_retrievers(self, category: str = None) -> List[Dict[str, Any]]:
        """List retrievers (compatibility method)"""
        return self.simple_registry.list_retrievers(category)
    
    def check_dependencies(self, name: str, dataset_name: str) -> Dict[str, bool]:
        """Check dependencies (compatibility method)"""
        return self.simple_registry.check_dependencies(name, dataset_name)
    
    def get_categories(self) -> List[str]:
        """Get categories (compatibility method)"""
        return self.simple_registry.get_categories()


# Create global instances for backward compatibility
retriever_registry = RetrieverRegistry()


def register_retriever(name: str, 
                      description: str = "",
                      category: str = "general",
                      dependencies: List[str] = None):
    """
    Decorator for backward compatibility.
    In the new system, retrievers are registered via factory configurations.
    """
    def decorator(retriever_class):
        logger.warning(f"@register_retriever decorator is deprecated. "
                      f"Add '{name}' to RetrieverFactory.CONFIGURATIONS instead.")
        return retriever_class
    return decorator


def register_default_retrievers():
    """
    Backward compatibility function.
    In the new system, configurations are predefined in the factory.
    """
    logger.info("Default retrievers are pre-registered in RetrieverFactory.CONFIGURATIONS")
    logger.info(f"Available configurations: {list(RetrieverFactory.CONFIGURATIONS.keys())}")


# Auto-register for backward compatibility
register_default_retrievers()