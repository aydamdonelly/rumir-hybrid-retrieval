"""
Adaptive Semantic-Enriched Score Fusion Retriever

This module implements Claim 3 of the patent: Adaptive Parameter Setting from Attention Entropy.

The retriever dynamically adjusts m (passages for extraction), n (tokens to add), and θ (threshold)
based on the entropy of token importance distribution from the Cross-Encoder attention.

Usage:
    from src.retrieval import AdaptiveSemanticEnrichedScoreFusionRetriever
    
    retriever = AdaptiveSemanticEnrichedScoreFusionRetriever(
        dataset_name="msmarco",
        use_minilm=True
    )
    results = retriever.search("What is machine learning?", top_k=10)
"""

import logging
from typing import List, Dict, Any, Optional

from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .reranked_retriever import RerankedRetriever
from .dual_retrievers import SemanticEnrichedScoreFusionRetriever
from .entropy_utils import AdaptiveParameters, compute_attention_entropy
from ..evaluation.cross_encoders import CrossEncoderEvaluator

logger = logging.getLogger(__name__)


class AdaptiveSemanticEnrichedScoreFusionRetriever(BaseRetriever):
    """
    Adaptive version of SemanticEnrichedScoreFusionRetriever that uses entropy-based
    parameter adjustment (Claim 3 of the patent).
    
    The retriever:
    1. Performs a pilot semantic retrieval with CE reranking
    2. Extracts token importances and computes entropy
    3. Adjusts m, n, θ based on entropy (confidence level)
    4. Runs the full pipeline with adaptive parameters
    5. Falls back to semantic-only when entropy is too high (uncertain)
    
    Parameters are adjusted as follows:
    - Low entropy (confident/peaked): larger m, smaller θ, n by mass coverage
    - High entropy (uncertain/flat): cap m, raise θ, shrink n or skip expansion
    """
    
    def __init__(
        self,
        dataset_name: str,
        use_minilm: bool = True,
        use_bge: bool = False,
        # Default parameter ranges for adaptive adjustment
        m_range: tuple = (6, 16),
        n_range: tuple = (1, 12),
        threshold_range: tuple = (0.1, 0.4),
        # Entropy thresholds
        low_entropy_threshold: float = 0.4,
        high_entropy_threshold: float = 0.75,
        skip_entropy_threshold: float = 0.9,
        # Mass coverage for n selection
        coverage_threshold: float = 0.8,
        # Pilot retrieval settings
        pilot_top_k: int = 10,
        pilot_docs_for_entropy: int = 5,
        # Logging
        verbose: bool = True,
        **kwargs
    ):
        """
        Initialize adaptive semantic-enriched score fusion retriever.
        
        Args:
            dataset_name: Name of the dataset
            use_minilm: Use MiniLM cross-encoder
            use_bge: Use BGE cross-encoder
            m_range: (min, max) for passages to inspect for token extraction
            n_range: (min, max) for expansion tokens
            threshold_range: (min, max) for salience cutoff
            low_entropy_threshold: Below this = high confidence
            high_entropy_threshold: Above this = low confidence
            skip_entropy_threshold: Above this = skip expansion entirely
            coverage_threshold: ρ for mass coverage n selection
            pilot_top_k: Number of results for pilot retrieval
            pilot_docs_for_entropy: Number of docs to use for entropy calculation
            verbose: Whether to print adaptive parameter decisions
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        self.use_minilm = use_minilm
        self.use_bge = use_bge
        self.m_range = m_range
        self.n_range = n_range
        self.threshold_range = threshold_range
        self.low_entropy_threshold = low_entropy_threshold
        self.high_entropy_threshold = high_entropy_threshold
        self.skip_entropy_threshold = skip_entropy_threshold
        self.coverage_threshold = coverage_threshold
        self.pilot_top_k = pilot_top_k
        self.pilot_docs_for_entropy = pilot_docs_for_entropy
        self.verbose = verbose
        self.kwargs = kwargs
        
        # Initialize components for pilot retrieval
        index_type = kwargs.get("index_type", "IVFPQ")
        self.semantic_retriever = SemanticRetriever(dataset_name, index_type=index_type, **kwargs)
        self.reranked_semantic = RerankedRetriever(
            base_retriever=self.semantic_retriever,
            ce_model="minilm" if use_minilm else "bge",
            **kwargs
        )
        
        # Cross-encoder for token extraction
        self.cross_encoder = CrossEncoderEvaluator(
            use_minilm=use_minilm,
            use_bge=use_bge
        )
        
        # Track last used parameters for analysis
        self.last_adaptive_params = None
        self.last_entropy = None
        
        logger.info(f"AdaptiveSemanticEnrichedScoreFusionRetriever initialized for {dataset_name}")
        logger.info(f"Parameter ranges: m={m_range}, n={n_range}, θ={threshold_range}")
        logger.info(f"Entropy thresholds: low={low_entropy_threshold}, high={high_entropy_threshold}, skip={skip_entropy_threshold}")
    
    def _extract_importances_from_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
        max_docs: int
    ) -> List[float]:
        """Extract all token importances from top results for entropy calculation."""
        all_importances = []
        
        encoder = self.cross_encoder.minilm_encoder if self.use_minilm else self.cross_encoder.bge_encoder
        if not encoder:
            logger.warning("No encoder available for importance extraction")
            return []
        
        for result in results[:max_docs]:
            text = result.get('text', '')
            if not text:
                continue
            
            try:
                token_data = encoder.compute_token_importances_for_passage(query, text)
                importances = token_data.get('importances_text', [])
                all_importances.extend(importances)
            except Exception as e:
                logger.warning(f"Failed to extract importances: {e}")
                continue
        
        return all_importances
    
    def _compute_adaptive_parameters(self, importances: List[float]) -> AdaptiveParameters:
        """Compute adaptive parameters based on token importance entropy."""
        return AdaptiveParameters.from_importances(
            importances=importances,
            m_range=self.m_range,
            n_range=self.n_range,
            threshold_range=self.threshold_range,
            low_entropy_threshold=self.low_entropy_threshold,
            high_entropy_threshold=self.high_entropy_threshold,
            skip_entropy_threshold=self.skip_entropy_threshold,
            coverage_threshold=self.coverage_threshold
        )
    
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Perform adaptive semantic-enriched score fusion retrieval.
        
        The method:
        1. Runs pilot semantic retrieval with CE reranking
        2. Extracts token importances and computes entropy
        3. Decides on parameters m, n, θ based on entropy
        4. Either runs full pipeline or falls back to semantic-only
        
        Args:
            query: Search query
            top_k: Number of results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of retrieval results with adaptive metadata
        """
        # Step 1: Pilot retrieval for entropy estimation
        logger.debug(f"Running pilot retrieval for query: '{query[:50]}...'")
        pilot_results = self.reranked_semantic.search(query, top_k=self.pilot_top_k, **kwargs)
        
        if not pilot_results:
            logger.warning("Pilot retrieval returned no results, falling back to semantic-only")
            return self.semantic_retriever.search(query, top_k=top_k, **kwargs)
        
        # Step 2: Extract token importances for entropy calculation
        importances = self._extract_importances_from_results(
            query, pilot_results, self.pilot_docs_for_entropy
        )
        
        if not importances:
            logger.warning("No importances extracted, using default parameters")
            # Use middle-of-range defaults
            adaptive_params = AdaptiveParameters(
                m=sum(self.m_range) // 2,
                n=sum(self.n_range) // 2,
                threshold=sum(self.threshold_range) / 2,
                entropy=0.5,
                confidence='unknown',
                skip_expansion=False
            )
        else:
            # Step 3: Compute adaptive parameters
            adaptive_params = self._compute_adaptive_parameters(importances)
        
        # Store for analysis
        self.last_adaptive_params = adaptive_params
        self.last_entropy = adaptive_params.entropy
        
        if self.verbose:
            print(f"\n[Adaptive] Query: '{query[:60]}{'...' if len(query) > 60 else ''}'")
            print(f"[Adaptive] Entropy: {adaptive_params.entropy:.3f} -> {adaptive_params.confidence} confidence")
            if adaptive_params.skip_expansion:
                print(f"[Adaptive] Decision: SKIP EXPANSION (entropy too high)")
            else:
                print(f"[Adaptive] Parameters: m={adaptive_params.m}, n={adaptive_params.n}, θ={adaptive_params.threshold}")
        
        # Step 4: Execute based on adaptive decision
        if adaptive_params.skip_expansion:
            # High entropy = uncertain, fall back to semantic-only with CE reranking
            logger.info("Skipping expansion due to high entropy, using semantic reranked only")
            final_results = self.reranked_semantic.search(query, top_k=top_k, **kwargs)
            
            # Add adaptive metadata
            for result in final_results:
                result['adaptive'] = True
                result['adaptive_decision'] = 'skip_expansion'
                result['adaptive_entropy'] = adaptive_params.entropy
                result['adaptive_confidence'] = adaptive_params.confidence
        else:
            # Create retriever with adaptive parameters
            adaptive_retriever = SemanticEnrichedScoreFusionRetriever(
                dataset_name=self.dataset_name,
                tokens_to_add=adaptive_params.n,
                token_extraction_docs=adaptive_params.m,
                use_minilm=self.use_minilm,
                use_bge=self.use_bge,
                more_overlap=False,  # Don't print overlap analysis
                **self.kwargs
            )
            
            # Run with adaptive parameters
            final_results = adaptive_retriever.search(query, top_k=top_k, **kwargs)
            
            # Add adaptive metadata
            for result in final_results:
                result['adaptive'] = True
                result['adaptive_decision'] = 'expand'
                result['adaptive_entropy'] = adaptive_params.entropy
                result['adaptive_confidence'] = adaptive_params.confidence
                result['adaptive_m'] = adaptive_params.m
                result['adaptive_n'] = adaptive_params.n
                result['adaptive_threshold'] = adaptive_params.threshold
        
        return final_results
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about this retriever."""
        return {
            "name": "AdaptiveSemanticEnrichedScoreFusionRetriever",
            "dataset": self.dataset_name,
            "category": "novel_adaptive",
            "description": "Semantic-enriched score fusion with entropy-based adaptive parameters (Patent Claim 3)",
            "parameter_ranges": {
                "m_range": self.m_range,
                "n_range": self.n_range,
                "threshold_range": self.threshold_range
            },
            "entropy_thresholds": {
                "low": self.low_entropy_threshold,
                "high": self.high_entropy_threshold,
                "skip": self.skip_entropy_threshold
            },
            "last_params": self.last_adaptive_params.to_dict() if self.last_adaptive_params else None,
            "components": [
                "SemanticRetriever (IVFPQ)",
                "RerankedRetriever (CE)",
                "EntropyUtils",
                "SemanticEnrichedScoreFusionRetriever"
            ]
        }
    
    def analyze_entropy_for_query(self, query: str) -> Dict[str, Any]:
        """
        Analyze entropy for a query without performing full retrieval.
        Useful for research and debugging.
        
        Args:
            query: Search query
            
        Returns:
            Dictionary with entropy analysis
        """
        # Get pilot results
        pilot_results = self.reranked_semantic.search(query, top_k=self.pilot_top_k)
        
        if not pilot_results:
            return {'error': 'No pilot results'}
        
        # Extract importances
        importances = self._extract_importances_from_results(
            query, pilot_results, self.pilot_docs_for_entropy
        )
        
        if not importances:
            return {'error': 'No importances extracted'}
        
        # Compute entropy and adaptive params
        entropy = compute_attention_entropy(importances)
        params = self._compute_adaptive_parameters(importances)
        
        return {
            'query': query,
            'num_importances': len(importances),
            'entropy': entropy,
            'adaptive_params': params.to_dict(),
            'top_importances': sorted(importances, reverse=True)[:10],
            'would_skip_expansion': params.skip_expansion
        }

