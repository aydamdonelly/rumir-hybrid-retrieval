"""
Fusion Strategies for Combining Retrieval Results
Different algorithms for combining results from multiple retrieval components.
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from collections import defaultdict, OrderedDict
import numpy as np

logger = logging.getLogger(__name__)


class FusionStrategy(ABC):
    """Base strategy for combining retrieval results"""
    
    def __init__(self, **kwargs):
        """Initialize the fusion strategy with configuration"""
        self.config = kwargs
        self.strategy_name = self.__class__.__name__.replace("Strategy", "").lower()
    
    @abstractmethod
    def fuse(self, results: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Combine results from multiple retrieval components.
        
        Args:
            results: Dict mapping component_type to list of results
            
        Returns:
            List of fused results sorted by relevance
        """
        pass
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this fusion strategy"""
        return {
            "strategy_name": self.strategy_name,
            "config": self.config
        }


class RRFFusionStrategy(FusionStrategy):
    """Reciprocal Rank Fusion strategy"""
    
    def __init__(self, alpha: int = 60, **kwargs):
        """
        Initialize RRF fusion strategy.
        
        Args:
            alpha: RRF parameter (higher = more conservative)
            **kwargs: Additional configuration
        """
        super().__init__(alpha=alpha, **kwargs)
        self.alpha = alpha
    
    def fuse(self, results: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Apply Reciprocal Rank Fusion algorithm.
        
        Args:
            results: Dict mapping component_type to list of results
            
        Returns:
            List of fused results sorted by RRF score
        """
        if not results:
            return []
        
        # Collect all unique chunks
        chunk_scores = defaultdict(dict)
        chunk_data = {}
        
        # Process results from each component
        for component_type, component_results in results.items():
            for rank, result in enumerate(component_results, 1):
                chunk_id = result["chunk_id"]
                rrf_score = 1.0 / (self.alpha + rank)
                
                chunk_scores[chunk_id][component_type] = {
                    "rrf_score": rrf_score,
                    "original_score": result.get("score", 0.0),
                    "rank": rank
                }
                
                # Store chunk data (use first occurrence)
                if chunk_id not in chunk_data:
                    chunk_data[chunk_id] = result.copy()
        
        # Calculate combined RRF scores
        fused_results = []
        for chunk_id, component_scores in chunk_scores.items():
            total_rrf_score = 0.0
            fusion_sources = []
            fusion_details = {}
            
            for component_type, score_info in component_scores.items():
                total_rrf_score += score_info["rrf_score"]
                fusion_sources.append(component_type)
                fusion_details[component_type] = score_info
            
            # Create fused result
            result = chunk_data[chunk_id].copy()
            result.update({
                "score": total_rrf_score,
                "fusion_strategy": "rrf",
                "fusion_sources": fusion_sources,
                "fusion_details": fusion_details,
                "rrf_alpha": self.alpha,
                "num_sources": len(fusion_sources)
            })
            
            fused_results.append(result)
        
        # Sort by RRF score (descending)
        fused_results.sort(key=lambda x: x["score"], reverse=True)
        
        logger.debug(f"RRF fusion: {len(fused_results)} unique results from {len(results)} components")
        return fused_results
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this RRF fusion strategy"""
        return {
            "strategy_name": "rrf",
            "algorithm": "Reciprocal Rank Fusion",
            "alpha": self.alpha,
            "description": "Combines results using reciprocal rank scores (1/(alpha + rank))",
            "features": {
                "rank_based": True,
                "parameter_tunable": True,
                "handles_multiple_sources": True
            }
        }


class WeightedFusionStrategy(FusionStrategy):
    """Weighted fusion strategy with score normalization"""
    
    def __init__(self, weights: Dict[str, float] = None, normalization: str = "min_max", **kwargs):
        """
        Initialize weighted fusion strategy.
        
        Args:
            weights: Dict mapping component_type to weight (default: equal weights)
            normalization: Normalization method ("min_max", "z_score", "none")
            **kwargs: Additional configuration
        """
        super().__init__(weights=weights, normalization=normalization, **kwargs)
        self.weights = weights or {}
        self.normalization = normalization
    
    def fuse(self, results: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Apply weighted fusion with score normalization.
        
        Args:
            results: Dict mapping component_type to list of results
            
        Returns:
            List of fused results sorted by weighted score
        """
        if not results:
            return []
        
        # Calculate weights if not provided
        if not self.weights:
            num_components = len(results)
            self.weights = {comp_type: 1.0/num_components for comp_type in results.keys()}
        
        # Normalize scores for each component
        normalized_results = {}
        for component_type, component_results in results.items():
            normalized_results[component_type] = self._normalize_scores(component_results)
        
        # Collect all unique chunks
        chunk_scores = defaultdict(dict)
        chunk_data = {}
        
        # Process normalized results
        for component_type, component_results in normalized_results.items():
            weight = self.weights.get(component_type, 1.0)
            
            for result in component_results:
                chunk_id = result["chunk_id"]
                normalized_score = result.get("normalized_score", result.get("score", 0.0))
                
                chunk_scores[chunk_id][component_type] = {
                    "weighted_score": normalized_score * weight,
                    "original_score": result.get("score", 0.0),
                    "normalized_score": normalized_score,
                    "weight": weight
                }
                
                # Store chunk data (use first occurrence)
                if chunk_id not in chunk_data:
                    chunk_data[chunk_id] = result.copy()
        
        # Calculate combined weighted scores
        fused_results = []
        for chunk_id, component_scores in chunk_scores.items():
            total_weighted_score = 0.0
            fusion_sources = []
            fusion_details = {}
            
            for component_type, score_info in component_scores.items():
                total_weighted_score += score_info["weighted_score"]
                fusion_sources.append(component_type)
                fusion_details[component_type] = score_info
            
            # Create fused result
            result = chunk_data[chunk_id].copy()
            result.update({
                "score": total_weighted_score,
                "fusion_strategy": "weighted",
                "fusion_sources": fusion_sources,
                "fusion_details": fusion_details,
                "weights": self.weights,
                "normalization": self.normalization,
                "num_sources": len(fusion_sources)
            })
            
            fused_results.append(result)
        
        # Sort by weighted score (descending)
        fused_results.sort(key=lambda x: x["score"], reverse=True)
        
        logger.debug(f"Weighted fusion: {len(fused_results)} unique results from {len(results)} components")
        return fused_results
    
    def _normalize_scores(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Normalize scores within a component's results.
        
        Args:
            results: List of results from a single component
            
        Returns:
            Results with normalized scores
        """
        if not results:
            return results
        
        scores = [r.get("score", 0.0) for r in results]
        
        if self.normalization == "min_max":
            min_score, max_score = min(scores), max(scores)
            if max_score == min_score:
                normalized_scores = [1.0] * len(scores)
            else:
                normalized_scores = [(s - min_score) / (max_score - min_score) for s in scores]
        elif self.normalization == "z_score":
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            if std_score == 0:
                normalized_scores = [0.0] * len(scores)
            else:
                normalized_scores = [(s - mean_score) / std_score for s in scores]
        else:  # no normalization
            normalized_scores = scores
        
        # Add normalized scores to results
        for result, norm_score in zip(results, normalized_scores):
            result["normalized_score"] = norm_score
        
        return results
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this weighted fusion strategy"""
        return {
            "strategy_name": "weighted",
            "algorithm": "Weighted Score Fusion",
            "weights": self.weights,
            "normalization": self.normalization,
            "description": "Combines results using weighted normalized scores",
            "features": {
                "score_based": True,
                "configurable_weights": True,
                "score_normalization": True,
                "handles_multiple_sources": True
            }
        }


class SimpleMaxFusionStrategy(FusionStrategy):
    """Simple fusion strategy that takes highest score for each unique chunk"""
    
    def __init__(self, **kwargs):
        """Initialize simple max fusion strategy"""
        super().__init__(**kwargs)
    
    def fuse(self, results: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Take the highest score for each unique chunk across all components.
        
        Args:
            results: Dict mapping component_type to list of results
            
        Returns:
            List of fused results with highest scores
        """
        if not results:
            return []
        
        # Use OrderedDict to maintain order while deduplicating
        unique_results = OrderedDict()
        
        # Combine all results
        all_results = []
        for component_type, component_results in results.items():
            for result in component_results:
                result = result.copy()
                result["source_component"] = component_type
                all_results.append(result)
        
        # Sort by score (descending) to get highest scores first
        all_results.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        
        # Take unique chunks with highest scores
        for result in all_results:
            chunk_id = result["chunk_id"]
            
            if chunk_id not in unique_results:
                # Add fusion metadata
                result["fusion_strategy"] = "simple_max"
                result["fusion_sources"] = [result["source_component"]]
                result["num_sources"] = 1
                unique_results[chunk_id] = result
            else:
                # Update fusion sources if same chunk appears from different source
                existing = unique_results[chunk_id]
                if result["source_component"] not in existing["fusion_sources"]:
                    existing["fusion_sources"].append(result["source_component"])
                    existing["num_sources"] = len(existing["fusion_sources"])
        
        fused_results = list(unique_results.values())
        
        logger.debug(f"Simple max fusion: {len(fused_results)} unique results from {len(results)} components")
        return fused_results
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this simple max fusion strategy"""
        return {
            "strategy_name": "simple_max",
            "algorithm": "Highest Score Selection",
            "description": "Takes the highest score for each unique chunk",
            "features": {
                "score_based": True,
                "simple": True,
                "deduplication": True,
                "preserves_best_scores": True
            }
        }


class CombSumFusionStrategy(FusionStrategy):
    """CombSum fusion strategy - simply sums normalized scores"""
    
    def __init__(self, normalization: str = "min_max", **kwargs):
        """
        Initialize CombSum fusion strategy.
        
        Args:
            normalization: Normalization method ("min_max", "z_score", "none")
            **kwargs: Additional configuration
        """
        super().__init__(normalization=normalization, **kwargs)
        self.normalization = normalization
    
    def fuse(self, results: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Apply CombSum fusion (sum of normalized scores).
        
        Args:
            results: Dict mapping component_type to list of results
            
        Returns:
            List of fused results sorted by sum of scores
        """
        if not results:
            return []
        
        # Normalize scores for each component
        normalized_results = {}
        for component_type, component_results in results.items():
            normalized_results[component_type] = self._normalize_scores(component_results)
        
        # Collect all unique chunks
        chunk_scores = defaultdict(dict)
        chunk_data = {}
        
        # Process normalized results
        for component_type, component_results in normalized_results.items():
            for result in component_results:
                chunk_id = result["chunk_id"]
                normalized_score = result.get("normalized_score", result.get("score", 0.0))
                
                chunk_scores[chunk_id][component_type] = {
                    "normalized_score": normalized_score,
                    "original_score": result.get("score", 0.0)
                }
                
                # Store chunk data (use first occurrence)
                if chunk_id not in chunk_data:
                    chunk_data[chunk_id] = result.copy()
        
        # Calculate combined scores (sum)
        fused_results = []
        for chunk_id, component_scores in chunk_scores.items():
            total_score = sum(score_info["normalized_score"] for score_info in component_scores.values())
            fusion_sources = list(component_scores.keys())
            
            # Create fused result
            result = chunk_data[chunk_id].copy()
            result.update({
                "score": total_score,
                "fusion_strategy": "combsum",
                "fusion_sources": fusion_sources,
                "fusion_details": component_scores,
                "normalization": self.normalization,
                "num_sources": len(fusion_sources)
            })
            
            fused_results.append(result)
        
        # Sort by combined score (descending)
        fused_results.sort(key=lambda x: x["score"], reverse=True)
        
        logger.debug(f"CombSum fusion: {len(fused_results)} unique results from {len(results)} components")
        return fused_results
    
    def _normalize_scores(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalize scores (same as WeightedFusionStrategy)"""
        if not results:
            return results
        
        scores = [r.get("score", 0.0) for r in results]
        
        if self.normalization == "min_max":
            min_score, max_score = min(scores), max(scores)
            if max_score == min_score:
                normalized_scores = [1.0] * len(scores)
            else:
                normalized_scores = [(s - min_score) / (max_score - min_score) for s in scores]
        elif self.normalization == "z_score":
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            if std_score == 0:
                normalized_scores = [0.0] * len(scores)
            else:
                normalized_scores = [(s - mean_score) / std_score for s in scores]
        else:  # no normalization
            normalized_scores = scores
        
        # Add normalized scores to results
        for result, norm_score in zip(results, normalized_scores):
            result["normalized_score"] = norm_score
        
        return results
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get information about this CombSum fusion strategy"""
        return {
            "strategy_name": "combsum",
            "algorithm": "CombSum (Sum of Normalized Scores)",
            "normalization": self.normalization,
            "description": "Sums normalized scores from all components",
            "features": {
                "score_based": True,
                "score_normalization": True,
                "simple_combination": True,
                "handles_multiple_sources": True
            }
        }