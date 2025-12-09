# Core retrieval imports

# Legacy imports for backward compatibility (deprecated)
from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever  
from .fusion_retriever import RRFRetriever
from .reranked_retriever import RerankedRetriever, BM25RerankedRetriever
from .ce_score_fusion_retriever import CEScoreFusionRetriever
from .consensus_retriever import ConsensusRetriever
from .registry import retriever_registry, register_retriever

# Weighted fusion retrievers
from .weighted_fusion_retriever import (
    WeightedFusionRetriever,
    BalancedWeightedFusionRetriever,
    SemanticHeavyWeightedFusionRetriever,
    BM25HeavyWeightedFusionRetriever,
)

# TM2C2 retrievers
from .tm2c2_retriever import (
    TM2C2Retriever,
    BalancedTM2C2Retriever,
    SemanticHeavyTM2C2Retriever,
    BM25HeavyTM2C2Retriever,
)

# New dual retrievers
from .dual_retrievers import (
    DualBM25Retriever,
    DualSemanticIVFPQRetriever,
    DualBM25RerankedRetriever,
    DualSemanticIVFPQRerankedRetriever,
    SemanticEnrichedBM25Retriever,
    SemanticEnrichedRRFRetriever,
    SemanticEnrichedScoreFusionRetriever,
)

# Entropy-based adaptive parameters (Claim 3)
from .entropy_utils import (
    compute_attention_entropy,
    compute_mass_coverage_n,
    get_adaptive_params,
    AdaptiveParameters,
)

# Adaptive retriever (Patent Claim 3 implementation)
from .adaptive_retriever import AdaptiveSemanticEnrichedScoreFusionRetriever

__all__ = [
    # Core retrievers
    'BaseRetriever',
    'BM25Retriever',
    'SemanticRetriever',
    'RRFRetriever', 
    'RerankedRetriever',
    'BM25RerankedRetriever',
    'CEScoreFusionRetriever',
    'ConsensusRetriever',
    'retriever_registry',
    'register_retriever',
    
    # Weighted fusion retrievers
    'WeightedFusionRetriever',
    'BalancedWeightedFusionRetriever',
    'SemanticHeavyWeightedFusionRetriever',
    'BM25HeavyWeightedFusionRetriever',
    
    # TM2C2 retrievers
    'TM2C2Retriever',
    'BalancedTM2C2Retriever',
    'SemanticHeavyTM2C2Retriever',
    'BM25HeavyTM2C2Retriever',
    
    # Dual retrievers
    'DualBM25Retriever',
    'DualSemanticIVFPQRetriever',
    'DualBM25RerankedRetriever',
    'DualSemanticIVFPQRerankedRetriever',
    'SemanticEnrichedBM25Retriever',
    'SemanticEnrichedRRFRetriever',
    'SemanticEnrichedScoreFusionRetriever',
    
    # Entropy-based adaptive parameters (Claim 3)
    'compute_attention_entropy',
    'compute_mass_coverage_n',
    'get_adaptive_params',
    'AdaptiveParameters',
    
    # Adaptive retriever (Patent Claim 3 implementation)
    'AdaptiveSemanticEnrichedScoreFusionRetriever',
] 