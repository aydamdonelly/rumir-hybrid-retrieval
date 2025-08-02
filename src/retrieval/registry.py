import logging
from typing import Dict, Type, List, Any, Callable
from .base import BaseRetriever

logger = logging.getLogger(__name__)


class RetrieverRegistry:
    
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
        return list(set(info["category"] for info in self._retrievers.values()))
    
    def check_dependencies(self, name: str, dataset_name: str) -> Dict[str, bool]:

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
                    # Use the proper refresh method for dependency checking
                    indexer._refresh_connection()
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
                    # Use the proper refresh method for dependency checking
                    vector_indexer._refresh_connection()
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
                            # Use the proper refresh method
                            vector_indexer._refresh_connection()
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
                        # Use the proper refresh method
                        vector_indexer._refresh_connection()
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
                    # Use the proper refresh method
                    vector_indexer._refresh_connection()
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
                            # Use the proper refresh method
                            vector_indexer._refresh_connection()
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
    from .basic_bm25_retriever import BM25Retriever
    from .semantic_retriever import SemanticRetriever
    from .fusion_retriever import RRFRetriever
    from .reranked_retriever import RerankedRetriever, BM25RerankedRetriever
    from .ce_score_fusion_retriever import CEScoreFusionRetriever
    from .consensus_retriever import ConsensusRetriever
    from .dual_retrievers import SemanticEnrichedBM25Retriever, SemanticEnrichedRRFRetriever, SemanticEnrichedScoreFusionRetriever
    from .enriched_retrievers import ConcatEnrichedRetriever, SemanticEnrichedQueryScoreFusionRetriever
    
    retriever_registry.register(
        name="bm25",
        retriever_class=BM25Retriever,
        description="BM25 with enhanced analyzer (stemming + stopword removal)",
        category="lexical",
        dependencies=["bm25_index"]
    )
    
    
    retriever_registry.register(
        name="semantic_ivfpq",
        retriever_class=lambda dataset_name, **kwargs: SemanticRetriever(
            dataset_name, index_type="LanceDB", **kwargs
        ),
        description="Dense retrieval using IBM Granite embeddings + LanceDB vector index (IVF_PQ)",
        category="semantic",
        dependencies=["lancedb_vector", "embeddings"]
    )
    
    
    retriever_registry.register(
        name="rrf",
        retriever_class=RRFRetriever,
        description="Reciprocal Rank Fusion combining BM25 and semantic search (k=60, default)",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    # RRF variants with different k values (controls overlap reward)
    retriever_registry.register(
        name="rrf_k10",
        retriever_class=lambda dataset_name, **kwargs: RRFRetriever(
            dataset_name, rrf_alpha=10, **kwargs
        ),
        description="RRF with k=10 (high overlap reward, aggressive ranking)",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="rrf_k30",
        retriever_class=lambda dataset_name, **kwargs: RRFRetriever(
            dataset_name, rrf_alpha=30, **kwargs
        ),
        description="RRF with k=30 (medium-high overlap reward)",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="rrf_k60",
        retriever_class=lambda dataset_name, **kwargs: RRFRetriever(
            dataset_name, rrf_alpha=60, **kwargs
        ),
        description="RRF with k=60 (default overlap reward)",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="rrf_k120",
        retriever_class=lambda dataset_name, **kwargs: RRFRetriever(
            dataset_name, rrf_alpha=120, **kwargs
        ),
        description="RRF with k=120 (medium-low overlap reward)",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="rrf_k150",
        retriever_class=lambda dataset_name, **kwargs: RRFRetriever(
            dataset_name, rrf_alpha=150, **kwargs
        ),
        description="RRF with k=150 (low overlap reward)",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="rrf_k180",
        retriever_class=lambda dataset_name, **kwargs: RRFRetriever(
            dataset_name, rrf_alpha=180, **kwargs
        ),
        description="RRF with k=180 (very low overlap reward, gentle ranking)",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    # Cross-Encoder Reranked Methods
    retriever_registry.register(
        name="bm25_reranked",
        retriever_class=lambda dataset_name, **kwargs: BM25RerankedRetriever(
            base_retriever=BM25Retriever(dataset_name), **kwargs
        ),
        description="BM25 results reranked by cross-encoder (retrieves 2*k for reranking)",
        category="neural",
        dependencies=["bm25_index"]
    )

    retriever_registry.register(
        name="semantic_reranked",
        retriever_class=lambda dataset_name, **kwargs: RerankedRetriever(
            base_retriever=SemanticRetriever(dataset_name, index_type="LanceDB"), **kwargs
        ),
        description="Semantic results reranked by cross-encoder",
        category="neural",
        dependencies=["vector_index"]
    )

    retriever_registry.register(
        name="rrf_reranked",
        retriever_class=lambda dataset_name, **kwargs: RerankedRetriever(
            base_retriever=RRFRetriever(dataset_name, index_type="LanceDB"), **kwargs
        ),
        description="RRF results reranked by cross-encoder",
        category="neural",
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
        dependencies=[]
    )
    
    
    
    # Consensus Retriever - prioritizes overlapping chunks
    retriever_registry.register(
        name="consensus",
        retriever_class=lambda dataset_name, **kwargs: ConsensusRetriever(
            dataset_name, **kwargs
        ),
        description="Consensus retriever: BM25 + Semantic overlap prioritization with cross-encoder ranking",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    # Semantic Enriched Methods  
    retriever_registry.register(
        name="semantic_enriched_bm25",
        retriever_class=lambda dataset_name, **kwargs: SemanticEnrichedBM25Retriever(
            dataset_name, **kwargs
        ),
        description="Semantic-enriched BM25: Extract tokens from semantic results, append to BM25 query",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="semantic_enriched_rrf",
        retriever_class=lambda dataset_name, **kwargs: SemanticEnrichedRRFRetriever(
            dataset_name, **kwargs
        ),
        description="Semantic-enriched RRF: Extract tokens from semantic, append to BM25, then RRF",
        category="hybrid", 
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="semantic_enriched_score_fusion",
        retriever_class=lambda dataset_name, **kwargs: SemanticEnrichedScoreFusionRetriever(
            dataset_name, **kwargs
        ),
        description="Semantic-enriched score fusion: Extract tokens, enhance BM25, score fusion with original query",
        category="neural",
        dependencies=["bm25_index", "vector_index"]
    )
    
    # New Enriched Methods
    retriever_registry.register(
        name="concat_enriched",
        retriever_class=lambda dataset_name, **kwargs: ConcatEnrichedRetriever(
            dataset_name, **kwargs
        ),
        description="Concat enriched: 50 semantic_enriched_bm25 + 50 semantic_ivfpq with deduplication",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    retriever_registry.register(
        name="semantic_enriched_query_score_fusion", 
        retriever_class=lambda dataset_name, **kwargs: SemanticEnrichedQueryScoreFusionRetriever(
            dataset_name, **kwargs
        ),
        description="Semantic-enriched query score fusion: Like score fusion but cross-encoder uses enhanced query",
        category="neural",
        dependencies=["bm25_index", "vector_index"]
    )
    
    logger.info("Registered default retrievers with cross-encoder, hybrid methods, consensus retriever, and enriched methods")


register_default_retrievers() 