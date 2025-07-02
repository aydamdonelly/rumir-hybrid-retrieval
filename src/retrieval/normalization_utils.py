"""
Simple min-max normalization for weighted fusion.
"""

from typing import List


def min_max_normalize(scores: List[float]) -> List[float]:
    """
    Simple min-max normalization to [0, 1] range.
    
    Args:
        scores: List of scores to normalize
        
    Returns:
        List of normalized scores in [0, 1] range
    """
    if not scores:
        return []
    
    min_score = min(scores)
    max_score = max(scores)
    
    if max_score == min_score:
        return [1.0] * len(scores)
    
    return [(s - min_score) / (max_score - min_score) for s in scores] 