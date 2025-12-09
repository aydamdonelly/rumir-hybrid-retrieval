"""
Entropy-based adaptive parameter utilities for Cross-Encoder guided query expansion.

This module implements Claim 3 of the patent: Adaptive Parameter Setting from Attention Entropy.

Usage:
    from src.retrieval.entropy_utils import AdaptiveParameters, compute_attention_entropy
    
    # Get adaptive parameters based on token importances
    params = AdaptiveParameters.from_importances(importances)
    print(f"Recommended: m={params.m}, n={params.n}, threshold={params.threshold}")
"""

import math
from dataclasses import dataclass
from typing import List, Tuple


def compute_attention_entropy(importances: List[float]) -> float:
    """
    Compute normalized entropy from token importance distribution.
    
    Formula: H = -∑ p_i log(p_i) / log(N)
    
    Args:
        importances: List of token importance scores (non-negative)
        
    Returns:
        Normalized entropy in [0, 1] where:
        - 0 = all mass on one token (perfectly confident/peaked)
        - 1 = uniform distribution (maximum uncertainty/flat)
    
    Example:
        >>> compute_attention_entropy([0.9, 0.05, 0.05])  # Peaked
        0.35  # Low entropy = confident
        >>> compute_attention_entropy([0.33, 0.33, 0.34])  # Flat
        0.99  # High entropy = uncertain
    """
    if not importances or len(importances) < 2:
        return 0.0
    
    # Normalize to probability distribution
    total = sum(importances)
    if total <= 0:
        return 1.0  # No signal = maximum uncertainty
    
    probs = [imp / total for imp in importances]
    
    # Compute raw entropy: H = -∑ p_i log(p_i)
    entropy = 0.0
    for p in probs:
        if p > 0:
            entropy -= p * math.log(p)
    
    # Normalize by log(N) to get value in [0, 1]
    max_entropy = math.log(len(probs))
    if max_entropy > 0:
        return entropy / max_entropy
    return 0.0


def compute_mass_coverage_n(
    sorted_importances: List[float], 
    coverage_threshold: float = 0.8
) -> int:
    """
    Find the smallest n tokens that cover ρ fraction of total importance mass.
    
    This implements: smallest k with ∑_{i≤k} p_(i) ≥ ρ
    
    Args:
        sorted_importances: Importance scores sorted descending (highest first)
        coverage_threshold: ρ - fraction of mass to cover (default 0.8 = 80%)
        
    Returns:
        Number of tokens needed to cover the threshold
        
    Example:
        >>> compute_mass_coverage_n([0.5, 0.3, 0.1, 0.05, 0.05], coverage_threshold=0.8)
        2  # First 2 tokens cover 0.5 + 0.3 = 0.8 (80%)
    """
    if not sorted_importances:
        return 0
    
    total = sum(sorted_importances)
    if total <= 0:
        return len(sorted_importances)
    
    target = total * coverage_threshold
    cumulative = 0.0
    
    for i, importance in enumerate(sorted_importances):
        cumulative += importance
        if cumulative >= target:
            return i + 1  # 1-indexed count
    
    return len(sorted_importances)


@dataclass
class AdaptiveParameters:
    """
    Adaptive retrieval parameters based on attention entropy.
    
    Attributes:
        m: Number of passages to inspect for token extraction
        n: Number of expansion tokens to select
        threshold: Salience cutoff (θ) for token eligibility
        entropy: The computed entropy value that determined these parameters
        confidence: Human-readable confidence level ('high', 'medium', 'low')
        skip_expansion: Whether to skip expansion entirely (very high entropy)
    """
    m: int
    n: int
    threshold: float
    entropy: float
    confidence: str
    skip_expansion: bool = False
    
    @classmethod
    def from_importances(
        cls,
        importances: List[float],
        # Default parameter ranges
        m_range: Tuple[int, int] = (6, 16),
        n_range: Tuple[int, int] = (1, 12),
        threshold_range: Tuple[float, float] = (0.1, 0.4),
        # Entropy thresholds for confidence levels
        low_entropy_threshold: float = 0.4,
        high_entropy_threshold: float = 0.75,
        skip_entropy_threshold: float = 0.9,
        # Mass coverage for n selection
        coverage_threshold: float = 0.8
    ) -> 'AdaptiveParameters':
        """
        Create adaptive parameters based on token importance distribution.
        
        Args:
            importances: Token importance scores from CE attention
            m_range: (min, max) for passages to inspect
            n_range: (min, max) for expansion tokens
            threshold_range: (min, max) for salience cutoff
            low_entropy_threshold: Below this = high confidence
            high_entropy_threshold: Above this = low confidence  
            skip_entropy_threshold: Above this = skip expansion
            coverage_threshold: ρ for mass coverage n selection
            
        Returns:
            AdaptiveParameters with recommended values
            
        Example:
            >>> importances = [0.8, 0.1, 0.05, 0.03, 0.02]  # Peaked distribution
            >>> params = AdaptiveParameters.from_importances(importances)
            >>> print(params)
            AdaptiveParameters(m=16, n=2, threshold=0.1, entropy=0.52, confidence='high')
        """
        entropy = compute_attention_entropy(importances)
        
        # Check if we should skip expansion entirely
        if entropy >= skip_entropy_threshold:
            return cls(
                m=m_range[0],
                n=0,
                threshold=threshold_range[1],
                entropy=entropy,
                confidence='very_low',
                skip_expansion=True
            )
        
        # Determine confidence level and parameters
        if entropy < low_entropy_threshold:
            # LOW ENTROPY = HIGH CONFIDENCE (peaked distribution)
            # → Allow larger m, smaller θ, set n by mass coverage
            confidence = 'high'
            
            # Use upper bound for m (inspect more passages, signal is reliable)
            m = m_range[1]
            
            # Use lower threshold (more tokens are trustworthy)
            threshold = threshold_range[0]
            
            # Set n by mass coverage (fewer tokens needed when peaked)
            sorted_imps = sorted(importances, reverse=True)
            n = compute_mass_coverage_n(sorted_imps, coverage_threshold)
            n = max(n_range[0], min(n, n_range[1]))  # Clamp to range
            
        elif entropy > high_entropy_threshold:
            # HIGH ENTROPY = LOW CONFIDENCE (flat distribution)
            # → Cap m, raise θ, shrink n
            confidence = 'low'
            
            # Use lower bound for m (limit noisy extraction)
            m = m_range[0]
            
            # Use higher threshold (only very salient tokens)
            threshold = threshold_range[1]
            
            # Use minimum n (conservative expansion)
            n = n_range[0]
            
        else:
            # MEDIUM ENTROPY = MEDIUM CONFIDENCE
            # → Interpolate parameters linearly
            confidence = 'medium'
            
            # Interpolation factor: 0 at low_threshold, 1 at high_threshold
            t = (entropy - low_entropy_threshold) / (high_entropy_threshold - low_entropy_threshold)
            
            # m decreases as entropy increases
            m = round(m_range[1] - t * (m_range[1] - m_range[0]))
            
            # threshold increases as entropy increases
            threshold = threshold_range[0] + t * (threshold_range[1] - threshold_range[0])
            
            # n decreases as entropy increases
            n = round(n_range[1] - t * (n_range[1] - n_range[0]))
        
        return cls(
            m=m,
            n=n,
            threshold=round(threshold, 3),
            entropy=round(entropy, 3),
            confidence=confidence,
            skip_expansion=False
        )
    
    def __str__(self) -> str:
        if self.skip_expansion:
            return f"AdaptiveParameters(SKIP EXPANSION - entropy={self.entropy:.2f} too high)"
        return (f"AdaptiveParameters(m={self.m}, n={self.n}, θ={self.threshold}, "
                f"H={self.entropy:.2f}, confidence={self.confidence})")
    
    def to_dict(self) -> dict:
        """Convert to dictionary for easy unpacking."""
        return {
            'm': self.m,
            'n': self.n,
            'threshold': self.threshold,
            'entropy': self.entropy,
            'confidence': self.confidence,
            'skip_expansion': self.skip_expansion
        }


def get_adaptive_params(importances: List[float], **kwargs) -> dict:
    """
    Get adaptive parameters as a simple dictionary.
    
    Args:
        importances: Token importance scores
        **kwargs: Override default ranges (m_range, n_range, etc.)
        
    Returns:
        Dict with keys: m, n, threshold, entropy, confidence, skip_expansion
        
    Example:
        >>> params = get_adaptive_params([0.8, 0.1, 0.05, 0.03, 0.02])
        >>> retriever.search(query, 
        ...     token_extraction_docs=params['m'],
        ...     tokens_to_add=params['n'])
    """
    adaptive = AdaptiveParameters.from_importances(importances, **kwargs)
    return adaptive.to_dict()


def analyze_entropy_distribution(
    importances: List[float],
    top_k: int = 10
) -> dict:
    """
    Detailed analysis of an importance distribution for debugging/research.
    
    Args:
        importances: Token importance scores
        top_k: Number of top tokens to include in analysis
        
    Returns:
        Dictionary with detailed entropy analysis
    """
    if not importances:
        return {'error': 'No importances provided'}
    
    sorted_imps = sorted(importances, reverse=True)
    total = sum(importances)
    
    # Normalize
    probs = [imp / total for imp in sorted_imps] if total > 0 else sorted_imps
    
    # Compute cumulative mass
    cumulative = []
    running = 0.0
    for p in probs:
        running += p
        cumulative.append(running)
    
    # Find coverage points
    coverage_50 = next((i + 1 for i, c in enumerate(cumulative) if c >= 0.5), len(probs))
    coverage_80 = next((i + 1 for i, c in enumerate(cumulative) if c >= 0.8), len(probs))
    coverage_90 = next((i + 1 for i, c in enumerate(cumulative) if c >= 0.9), len(probs))
    
    entropy = compute_attention_entropy(importances)
    params = AdaptiveParameters.from_importances(importances)
    
    return {
        'num_tokens': len(importances),
        'entropy': entropy,
        'entropy_interpretation': (
            'very_low (skip expansion)' if entropy >= 0.9 else
            'low (conservative)' if entropy >= 0.75 else
            'medium (balanced)' if entropy >= 0.4 else
            'high (aggressive expansion)'
        ),
        'top_k_probs': probs[:top_k],
        'mass_concentration': {
            'tokens_for_50%': coverage_50,
            'tokens_for_80%': coverage_80,
            'tokens_for_90%': coverage_90,
        },
        'recommended_params': params.to_dict(),
        'gini_coefficient': _compute_gini(sorted_imps) if len(sorted_imps) > 1 else 0.0
    }


def _compute_gini(sorted_values: List[float]) -> float:
    """Compute Gini coefficient (0=equality, 1=inequality) for distribution analysis."""
    n = len(sorted_values)
    if n < 2 or sum(sorted_values) == 0:
        return 0.0
    
    cumsum = 0.0
    for i, val in enumerate(sorted_values):
        cumsum += (n - i) * val
    
    total = sum(sorted_values)
    return (2.0 * cumsum) / (n * total) - (n + 1) / n


# Module-level test when run directly
if __name__ == "__main__":
    print("=== Entropy Utils Test ===\n")
    
    # Test cases
    peaked = [0.8, 0.1, 0.05, 0.03, 0.02]
    medium = [0.4, 0.25, 0.15, 0.1, 0.1]
    flat = [0.2, 0.2, 0.2, 0.2, 0.2]
    very_flat = [0.1] * 10
    
    test_cases = [
        ("Peaked (clear winner)", peaked),
        ("Medium (some structure)", medium),
        ("Flat (uniform)", flat),
        ("Very flat (10 equal)", very_flat),
    ]
    
    for name, importances in test_cases:
        print(f"--- {name} ---")
        print(f"Distribution: {importances[:5]}{'...' if len(importances) > 5 else ''}")
        
        entropy = compute_attention_entropy(importances)
        params = AdaptiveParameters.from_importances(importances)
        
        print(f"Entropy: {entropy:.3f}")
        print(f"Params: {params}")
        print()
    
    print("=== Detailed Analysis Example ===")
    analysis = analyze_entropy_distribution(peaked)
    for key, value in analysis.items():
        print(f"  {key}: {value}")

