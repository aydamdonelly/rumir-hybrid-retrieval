# New composition-based architecture (recommended)
from .unified_retriever import UnifiedRetriever
from .retriever_factory import RetrieverFactory
from .new_registry import simple_registry, get_retriever, list_available_retrievers
from .components import BM25Component, SemanticComponent, HierarchicalBM25Component
from .fusion_strategies import (
    RRFFusionStrategy, 
    WeightedFusionStrategy,
    SimpleMaxFusionStrategy,
    CombSumFusionStrategy
)
from .reranking_strategies import (
    CrossEncoderRerankingStrategy,
    ScoreBasedRerankingStrategy,
    DiversityRerankingStrategy,
    NoOpRerankingStrategy
)

# Legacy imports for backward compatibility (deprecated)
from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever  
from .fusion_retriever import RRFRetriever
from .weighted_fusion_retriever import WeightedFusionRetriever
from .reranked_retriever import RerankedRetriever
from .ce_score_fusion_retriever import CEScoreFusionRetriever
from .hierarchical_bm25_retriever import HierarchicalBM25Retriever
from .configurable_rrf_ce_retriever import ConfigurableRRFCERetriever
from .consensus_retriever import ConsensusRetriever
from .registry import retriever_registry, register_retriever
from .normalization_utils import min_max_normalize

# Export the new architecture as the primary interface
__all__ = [
    # New architecture (primary)
    'UnifiedRetriever',
    'RetrieverFactory', 
    'simple_registry',
    'get_retriever',
    'list_available_retrievers',
    'BM25Component',
    'SemanticComponent', 
    'HierarchicalBM25Component',
    'RRFFusionStrategy',
    'WeightedFusionStrategy',
    'SimpleMaxFusionStrategy',
    'CombSumFusionStrategy',
    'CrossEncoderRerankingStrategy',
    'ScoreBasedRerankingStrategy',
    'DiversityRerankingStrategy',
    'NoOpRerankingStrategy',
    
    # Legacy (deprecated)
    'BaseRetriever',
    'BM25Retriever',
    'SemanticRetriever',
    'RRFRetriever', 
    'WeightedFusionRetriever',
    'RerankedRetriever',
    'CEScoreFusionRetriever',
    'HierarchicalBM25Retriever',
    'ConfigurableRRFCERetriever',
    'ConsensusRetriever',
    'retriever_registry',
    'register_retriever',
    'min_max_normalize'
] 