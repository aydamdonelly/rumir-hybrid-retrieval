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
                # Check BM25 indices (LanceDB tables)
                try:
                    from ..indexing import BM25Indexer
                    indexer = BM25Indexer()
                    # Force refresh connection to detect new tables
                    try:
                        import lancedb
                        indexer.db = lancedb.connect(indexer.db_uri)
                    except:
                        pass
                    tables = indexer.list_tables()
                    expected_table = f"{dataset_name}_bm25"
                    status[dep] = expected_table in tables
                    logger.debug(f"BM25 dependency check for {dataset_name}: {expected_table in tables} (available tables: {tables})")
                except Exception as e:
                    logger.debug(f"BM25 dependency check failed: {e}")
                    status[dep] = False
            elif "vector_index" in dep.lower():
                # Generic vector index - check both FAISS and LanceDB
                has_vector_index = False
                
                # Check LanceDB first (since that's what user has)
                try:
                    from ..indexing import LanceDBVectorIndexer
                    vector_indexer = LanceDBVectorIndexer()
                    # Force refresh connection to detect new tables
                    try:
                        import lancedb
                        vector_indexer.db = lancedb.connect(vector_indexer.db_uri)
                    except:
                        pass
                    vector_tables = vector_indexer.list_tables()
                    expected_vector_table = f"{dataset_name}_vector"
                    if expected_vector_table in vector_tables:
                        has_vector_index = True
                        logger.debug(f"LanceDB vector dependency found for {dataset_name}")
                    else:
                        logger.debug(f"LanceDB vector table {expected_vector_table} not found in: {vector_tables}")
                except Exception as e:
                    logger.debug(f"LanceDB vector check failed: {e}")
                
                # Check FAISS if LanceDB not found
                if not has_vector_index:
                    try:
                        from ..indexing import FAISSIndexer
                        indexer = FAISSIndexer()
                        indices = indexer.list_indices()
                        has_vector_index = any(dataset_name in index for index in indices)
                        if has_vector_index:
                            logger.debug(f"FAISS vector dependency found for {dataset_name}")
                        else:
                            logger.debug(f"No FAISS indices found for {dataset_name}")
                    except Exception as e:
                        logger.debug(f"FAISS check failed: {e}")
                
                status[dep] = has_vector_index
            elif "faiss" in dep.lower():
                # Check FAISS indices - but also check for LanceDB vector indices as alternative
                try:
                    # First try FAISS
                    from ..indexing import FAISSIndexer
                    indexer = FAISSIndexer()
                    indices = indexer.list_indices()
                    has_faiss = any(dataset_name in index for index in indices)
                    
                    if has_faiss:
                        status[dep] = True
                    else:
                        # Fallback: check for LanceDB vector indices
                        try:
                            from ..indexing import LanceDBVectorIndexer
                            vector_indexer = LanceDBVectorIndexer()
                            # Force refresh connection
                            try:
                                import lancedb
                                vector_indexer.db = lancedb.connect(vector_indexer.db_uri)
                            except:
                                pass
                            vector_tables = vector_indexer.list_tables()
                            expected_vector_table = f"{dataset_name}_vector"
                            status[dep] = expected_vector_table in vector_tables
                        except:
                            status[dep] = False
                except:
                    # If FAISS check fails, try LanceDB vector indices
                    try:
                        from ..indexing import LanceDBVectorIndexer
                        vector_indexer = LanceDBVectorIndexer()
                        # Force refresh connection
                        try:
                            import lancedb
                            vector_indexer.db = lancedb.connect(vector_indexer.db_uri)
                        except:
                            pass
                        vector_tables = vector_indexer.list_tables()
                        expected_vector_table = f"{dataset_name}_vector"
                        status[dep] = expected_vector_table in vector_tables
                    except:
                        status[dep] = False
            elif "lancedb_vector" in dep.lower():
                # Check LanceDB vector indices
                try:
                    from ..indexing import LanceDBVectorIndexer
                    vector_indexer = LanceDBVectorIndexer()
                    # Force refresh connection
                    try:
                        import lancedb
                        vector_indexer.db = lancedb.connect(vector_indexer.db_uri)
                    except:
                        pass
                    vector_tables = vector_indexer.list_tables()
                    expected_vector_table = f"{dataset_name}_vector"
                    status[dep] = expected_vector_table in vector_tables
                except:
                    status[dep] = False
            elif "embeddings" in dep.lower():
                # Check if embeddings exist (either as files or LanceDB vector table)
                try:
                    # Check for embedding files first
                    from ..config import RESULTS_DIR
                    embedding_file = RESULTS_DIR / dataset_name / "chunk_embeddings.pkl"
                    has_embedding_files = embedding_file.exists()
                    
                    if has_embedding_files:
                        status[dep] = True
                    else:
                        # Fallback: check for LanceDB vector table (contains embeddings)
                        try:
                            from ..indexing import LanceDBVectorIndexer
                            vector_indexer = LanceDBVectorIndexer()
                            # Force refresh connection
                            try:
                                import lancedb
                                vector_indexer.db = lancedb.connect(vector_indexer.db_uri)
                            except:
                                pass
                            vector_tables = vector_indexer.list_tables()
                            expected_vector_table = f"{dataset_name}_vector"
                            status[dep] = expected_vector_table in vector_tables
                        except:
                            status[dep] = False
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
    from .basic_bm25_retriever import BM25Retriever
    from .semantic_retriever import SemanticRetriever
    from .fusion_retriever import RRFRetriever
    from .weighted_fusion_retriever import WeightedFusionRetriever
    from .reranked_retriever import RerankedRetriever
    from .ce_score_fusion_retriever import CEScoreFusionRetriever
    from .rrf_after_reranking_retriever import RRFAfterRerankingRetriever
    from .hierarchical_bm25_retriever import HierarchicalBM25Retriever
    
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
        description="Dense retrieval using IBM Granite embeddings (auto-detects FAISS or LanceDB)",
        category="semantic", 
        dependencies=["vector_index"]
    )
    
    # Semantic variants with specific index types (with fallback to auto-detection)
    def create_semantic_with_fallback(preferred_index_type):
        def semantic_factory(dataset_name, **kwargs):
            try:
                return SemanticRetriever(dataset_name, index_type=preferred_index_type, **kwargs)
            except Exception as e:
                logger.warning(f"Failed to create {preferred_index_type} semantic retriever: {e}")
                logger.info(f"Falling back to auto-detection for {dataset_name}")
                return SemanticRetriever(dataset_name, index_type=None, **kwargs)  # Auto-detect
        return semantic_factory
    
    retriever_registry.register(
        name="semantic_flatl2",
        retriever_class=create_semantic_with_fallback("FlatL2"),
        description="Dense retrieval using IBM Granite embeddings + FAISS FlatL2 (exact search, fallback to auto-detect)",
        category="semantic",
        dependencies=["vector_index"]  # Generic dependency that accepts FAISS or LanceDB
    )
    
    retriever_registry.register(
        name="semantic_ivfpq",
        retriever_class=create_semantic_with_fallback("IVFPQ"),
        description="Dense retrieval using IBM Granite embeddings + FAISS IVFPQ (approximate search, fallback to auto-detect)",
        category="semantic",
        dependencies=["vector_index"]  # Generic dependency that accepts FAISS or LanceDB
    )
    
    # Semantic variant using LanceDB vector index
    retriever_registry.register(
        name="semantic_lancedb",
        retriever_class=lambda dataset_name, **kwargs: SemanticRetriever(
            dataset_name, index_type="LanceDB", **kwargs
        ),
        description="Dense retrieval using IBM Granite embeddings + LanceDB vector index",
        category="semantic",
        dependencies=["lancedb_vector", "embeddings"]
    )
    
    retriever_registry.register(
        name="rrf",
        retriever_class=RRFRetriever,
        description="Reciprocal Rank Fusion combining BM25 and semantic search",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    # Register weighted fusion variants with min-max normalization  
    retriever_registry.register(
        name="weighted_fusion_balanced",
        retriever_class=lambda dataset_name, **kwargs: WeightedFusionRetriever(
            dataset_name, config_name="balanced", **kwargs
        ),
        description="Weighted fusion (0.5/0.5) with min-max normalization",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="weighted_fusion_bm25_heavy",
        retriever_class=lambda dataset_name, **kwargs: WeightedFusionRetriever(
            dataset_name, config_name="bm25_heavy", **kwargs
        ),
        description="Weighted fusion favoring BM25 (0.7/0.3) with min-max normalization",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="weighted_fusion_semantic_heavy",
        retriever_class=lambda dataset_name, **kwargs: WeightedFusionRetriever(
            dataset_name, config_name="semantic_heavy", **kwargs
        ),
        description="Weighted fusion favoring semantic (0.3/0.7) with min-max normalization",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    # Cross-Encoder Fusion Methods
    retriever_registry.register(
        name="ce_score_fusion",
        retriever_class=lambda dataset_name, **kwargs: CEScoreFusionRetriever(
            dataset_name, bm25_k=100, semantic_k=100, **kwargs
        ),
        description="Cross-encoder score fusion (highest CE scores from BM25 + semantic, 100/100)",
        category="neural",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="ce_score_fusion_bm25_heavy",
        retriever_class=lambda dataset_name, **kwargs: CEScoreFusionRetriever(
            dataset_name, bm25_k=1000, semantic_k=100, **kwargs
        ),
        description="Cross-encoder score fusion favoring BM25 (1000 BM25 / 100 semantic)",
        category="neural",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="ce_score_fusion_semantic_heavy",
        retriever_class=lambda dataset_name, **kwargs: CEScoreFusionRetriever(
            dataset_name, bm25_k=100, semantic_k=1000, **kwargs
        ),
        description="Cross-encoder score fusion favoring semantic (100 BM25 / 1000 semantic)",
        category="neural",
        dependencies=["bm25_index", "vector_index"]
    )
    
    # RRF After Reranking Methods
    retriever_registry.register(
        name="rrf_after_reranking",
        retriever_class=lambda dataset_name, **kwargs: RRFAfterRerankingRetriever(
            dataset_name, bm25_k=100, semantic_k=100, **kwargs
        ),
        description="RRF fusion after cross-encoder reranking (100/100)",
        category="neural",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="rrf_after_reranking_bm25_heavy",
        retriever_class=lambda dataset_name, **kwargs: RRFAfterRerankingRetriever(
            dataset_name, bm25_k=1000, semantic_k=100, **kwargs
        ),
        description="RRF fusion after reranking, BM25-heavy (1000 BM25 / 100 semantic)",
        category="neural",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="rrf_after_reranking_semantic_heavy",
        retriever_class=lambda dataset_name, **kwargs: RRFAfterRerankingRetriever(
            dataset_name, bm25_k=100, semantic_k=1000, **kwargs
        ),
        description="RRF fusion after reranking, semantic-heavy (100 BM25 / 1000 semantic)",
        category="neural",
        dependencies=["bm25_index", "vector_index"]
    )
    
    # Reranked variants (basic reranking on top of base methods)
    retriever_registry.register(
        name="bm25_reranked",
        retriever_class=lambda dataset_name, **kwargs: RerankedRetriever(
            BM25Retriever(dataset_name), **kwargs
        ),
        description="BM25 results reranked by cross-encoder",
        category="neural",
        dependencies=["bm25_index"]
    )
    
    retriever_registry.register(
        name="semantic_reranked",
        retriever_class=lambda dataset_name, **kwargs: RerankedRetriever(
            SemanticRetriever(dataset_name), **kwargs
        ),
        description="Semantic results reranked by cross-encoder",
        category="neural",
        dependencies=["vector_index"]
    )
    
    retriever_registry.register(
        name="rrf_reranked",
        retriever_class=lambda dataset_name, **kwargs: RerankedRetriever(
            RRFRetriever(dataset_name), **kwargs
        ),
        description="RRF results reranked by cross-encoder",
        category="neural",
        dependencies=["bm25_index", "vector_index"]
    )

    retriever_registry.register(
        name="hbm25",
        retriever_class=HierarchicalBM25Retriever,
        description="Hierarchical BM25 using the external lexical search system",
        category="lexical",
        dependencies=["hbm25_index"] # This is a logical dependency
    )
    
    logger.info("Registered default retrievers with cross-encoder and hybrid methods")


# Initialize default retrievers
register_default_retrievers() 