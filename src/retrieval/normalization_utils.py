"""
Normalization utilities for retrieval fusion.
Provides various normalization methods to handle different score distributions.
"""

import numpy as np
from typing import List, Dict, Any, Literal
from scipy import stats
from sklearn.preprocessing import QuantileTransformer
import logging

logger = logging.getLogger(__name__)


class ScoreNormalizer:
    """
    Provides various score normalization methods for retrieval fusion.
    """
    
    @staticmethod
    def min_max_normalize(scores: List[float]) -> List[float]:
        """
        Standard min-max normalization to [0, 1] range.
        
        Issues:
        - Penalizes consistently good scorers
        - Sensitive to outliers
        """
        if not scores:
            return []
        
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            return [1.0] * len(scores)
        
        return [(s - min_score) / (max_score - min_score) for s in scores]
    
    @staticmethod
    def z_score_normalize(scores: List[float], clip_range: tuple = (-3, 3)) -> List[float]:
        """
        Z-score standardization with optional clipping.
        
        Benefits:
        - Preserves relative distances
        - Handles different distributions well
        - Less affected by consistently good scores
        """
        if not scores:
            return []
        
        mean = np.mean(scores)
        std = np.std(scores)
        
        if std == 0:
            return [0.5] * len(scores)  # All same score -> middle value
        
        # Z-score normalization
        z_scores = [(s - mean) / std for s in scores]
        
        # Clip to reasonable range
        z_scores = np.clip(z_scores, clip_range[0], clip_range[1])
        
        # Convert to [0, 1] range
        z_min, z_max = clip_range
        normalized = [(z - z_min) / (z_max - z_min) for z in z_scores]
        
        return normalized
    
    @staticmethod
    def rank_based_normalize(scores: List[float]) -> List[float]:
        """
        Rank-based normalization.
        
        Benefits:
        - Not affected by score distributions
        - Fair when retrievers use different scales
        - Preserves only relative ordering
        """
        if not scores:
            return []
        
        # Get ranks (highest score = rank 1)
        sorted_indices = np.argsort(scores)[::-1]
        ranks = np.empty_like(sorted_indices)
        ranks[sorted_indices] = np.arange(len(scores)) + 1
        
        # Normalize ranks to [0, 1]
        # Best rank (1) -> 1.0, worst rank (n) -> 0.0
        n = len(scores)
        normalized = [1.0 - (rank - 1) / (n - 1) if n > 1 else 1.0 for rank in ranks]
        
        return normalized
    
    @staticmethod
    def quantile_normalize(scores: List[float], n_quantiles: int = 100) -> List[float]:
        """
        Quantile normalization to uniform distribution.
        
        Benefits:
        - Robust to outliers
        - Maps to uniform distribution
        - Preserves rank order
        """
        if not scores or len(scores) < 2:
            return [0.5] * len(scores) if scores else []
        
        scores_array = np.array(scores).reshape(-1, 1)
        
        # Use quantile transformer
        qt = QuantileTransformer(n_quantiles=min(n_quantiles, len(scores)), 
                                output_distribution='uniform')
        normalized = qt.fit_transform(scores_array).flatten()
        
        return normalized.tolist()
    
    @staticmethod
    def softmax_normalize(scores: List[float], temperature: float = 1.0) -> List[float]:
        """
        Softmax normalization (converts to probabilities).
        
        Benefits:
        - Natural probability interpretation
        - Temperature controls sharpness
        - Emphasizes top scores
        """
        if not scores:
            return []
        
        # Apply temperature scaling
        scores_array = np.array(scores) / temperature
        
        # Subtract max for numerical stability
        scores_array = scores_array - np.max(scores_array)
        
        # Compute softmax
        exp_scores = np.exp(scores_array)
        softmax_scores = exp_scores / np.sum(exp_scores)
        
        return softmax_scores.tolist()
    
    @staticmethod
    def robust_min_max_normalize(scores: List[float], 
                                lower_percentile: float = 5, 
                                upper_percentile: float = 95) -> List[float]:
        """
        Robust min-max using percentiles instead of absolute min/max.
        
        Benefits:
        - Less sensitive to outliers
        - Better for consistently good scorers
        - Configurable robustness
        """
        if not scores:
            return []
        
        # Calculate percentiles
        lower = np.percentile(scores, lower_percentile)
        upper = np.percentile(scores, upper_percentile)
        
        if upper == lower:
            return [0.5] * len(scores)
        
        # Normalize with clipping
        normalized = []
        for score in scores:
            if score <= lower:
                norm_score = 0.0
            elif score >= upper:
                norm_score = 1.0
            else:
                norm_score = (score - lower) / (upper - lower)
            normalized.append(norm_score)
        
        return normalized
    
    @staticmethod
    def sigmoid_normalize(scores: List[float], 
                         midpoint: float = None, 
                         steepness: float = 1.0) -> List[float]:
        """
        Sigmoid normalization for smooth mapping to [0, 1].
        
        Benefits:
        - Smooth transformation
        - Configurable midpoint and steepness
        - Natural for probability interpretation
        """
        if not scores:
            return []
        
        # Auto-determine midpoint if not provided
        if midpoint is None:
            midpoint = np.median(scores)
        
        # Apply sigmoid transformation
        normalized = []
        for score in scores:
            norm_score = 1 / (1 + np.exp(-steepness * (score - midpoint)))
            normalized.append(norm_score)
        
        return normalized
    
    @staticmethod
    def reciprocal_rank_normalize(scores: List[float], k: int = 60) -> List[float]:
        """
        Normalize using reciprocal rank formula (similar to RRF).
        
        Benefits:
        - Proven effective in RRF
        - Naturally handles different scales
        - Emphasizes top results
        """
        if not scores:
            return []
        
        # Get ranks (highest score = rank 1)
        sorted_indices = np.argsort(scores)[::-1]
        ranks = np.empty_like(sorted_indices)
        ranks[sorted_indices] = np.arange(len(scores)) + 1
        
        # Apply reciprocal rank formula
        normalized = [1.0 / (k + rank) for rank in ranks]
        
        # Scale to [0, 1] for consistency
        max_rr = 1.0 / (k + 1)
        min_rr = 1.0 / (k + len(scores))
        
        if max_rr > min_rr:
            normalized = [(rr - min_rr) / (max_rr - min_rr) for rr in normalized]
        
        return normalized


def normalize_retrieval_scores(results: List[Dict[str, Any]], 
                              method: Literal["min_max", "z_score", "rank", "quantile", 
                                            "softmax", "robust", "sigmoid", "reciprocal"] = "min_max",
                              **kwargs) -> List[Dict[str, Any]]:
    """
    Normalize scores in retrieval results using specified method.
    
    Args:
        results: List of retrieval results with 'score' field
        method: Normalization method to use
        **kwargs: Additional parameters for specific methods
        
    Returns:
        Results with 'normalized_score' field added
    """
    if not results:
        return results
    
    # Extract scores
    scores = [r.get("score", 0.0) for r in results]
    
    # Apply normalization
    normalizer = ScoreNormalizer()
    
    if method == "min_max":
        normalized_scores = normalizer.min_max_normalize(scores)
    elif method == "z_score":
        clip_range = kwargs.get("clip_range", (-3, 3))
        normalized_scores = normalizer.z_score_normalize(scores, clip_range)
    elif method == "rank":
        normalized_scores = normalizer.rank_based_normalize(scores)
    elif method == "quantile":
        n_quantiles = kwargs.get("n_quantiles", 100)
        normalized_scores = normalizer.quantile_normalize(scores, n_quantiles)
    elif method == "softmax":
        temperature = kwargs.get("temperature", 1.0)
        normalized_scores = normalizer.softmax_normalize(scores, temperature)
    elif method == "robust":
        lower = kwargs.get("lower_percentile", 5)
        upper = kwargs.get("upper_percentile", 95)
        normalized_scores = normalizer.robust_min_max_normalize(scores, lower, upper)
    elif method == "sigmoid":
        midpoint = kwargs.get("midpoint", None)
        steepness = kwargs.get("steepness", 1.0)
        normalized_scores = normalizer.sigmoid_normalize(scores, midpoint, steepness)
    elif method == "reciprocal":
        k = kwargs.get("k", 60)
        normalized_scores = normalizer.reciprocal_rank_normalize(scores, k)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    # Add normalized scores to results
    normalized_results = []
    for result, norm_score in zip(results, normalized_scores):
        norm_result = result.copy()
        norm_result["normalized_score"] = norm_score
        norm_result["normalization_method"] = method
        normalized_results.append(norm_result)
    
    return normalized_results 