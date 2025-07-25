"""
Retriever Factory for Easy Creation of Retrievers
Factory methods for creating retrievers with composition using common configurations.
"""

import logging
from typing import Dict, List, Any, Optional, Union
from .unified_retriever import UnifiedRetriever
from .components import BM25Component, SemanticComponent
from .hierarchical_lexical_component import HierarchicalLexicalComponent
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
from ..config import get_config

logger = logging.getLogger(__name__)


class RetrieverFactory:
    """Factory for creating retrievers with composition using common configurations"""
    
    # Predefined retriever configurations
    CONFIGURATIONS = {
        "bm25": {
            "components": ["bm25"],
            "fusion": None,
            "reranking": None,
            "description": "BM25 with enhanced analyzer (stemming + stopwords)"
        },
        "semantic": {
            "components": ["semantic"],
            "fusion": None,
            "reranking": None,
            "description": "Dense semantic retrieval using embeddings"
        },
        "rrf": {
            "components": ["bm25", "semantic"],
            "fusion": {"type": "rrf", "alpha": 60},
            "reranking": None,
            "description": "Reciprocal Rank Fusion of BM25 and semantic"
        },
        "rrf_ce": {
            "components": ["bm25", "semantic"],
            "fusion": {"type": "rrf", "alpha": 60},
            "reranking": {"type": "cross_encoder", "model": "minilm"},
            "description": "RRF with cross-encoder reranking"
        },
        "weighted_balanced": {
            "components": ["bm25", "semantic"],
            "fusion": {"type": "weighted", "weights": {"bm25": 0.5, "semantic": 0.5}},
            "reranking": None,
            "description": "Balanced weighted fusion (50/50)"
        },
        "weighted_lexical": {
            "components": ["bm25", "semantic"],
            "fusion": {"type": "weighted", "weights": {"bm25": 0.7, "semantic": 0.3}},
            "reranking": None,
            "description": "Lexical-biased weighted fusion (70/30)"
        },
        "weighted_semantic": {
            "components": ["bm25", "semantic"],
            "fusion": {"type": "weighted", "weights": {"bm25": 0.3, "semantic": 0.7}},
            "reranking": None,
            "description": "Semantic-biased weighted fusion (30/70)"
        },
        "max_fusion": {
            "components": ["bm25", "semantic"],
            "fusion": {"type": "simple_max"},
            "reranking": None,
            "description": "Simple max score fusion"
        },
        "combsum": {
            "components": ["bm25", "semantic"],
            "fusion": {"type": "combsum"},
            "reranking": None,
            "description": "CombSum fusion (sum of normalized scores)"
        },
        "all_lexical": {
            "components": ["bm25"],
            "fusion": {"type": "rrf", "alpha": 60},
            "reranking": None,
            "description": "Fusion of all lexical methods"
        },
        "configurable_rrf_ce": {
            "components": ["bm25", "semantic"],
            "fusion": {"type": "rrf", "alpha": 60},
            "reranking": {"type": "cross_encoder", "model": "minilm"},
            "description": "Configurable RRF with cross-encoder reranking",
            "component_config": {
                "bm25": {"top_k": 500},
                "semantic": {"top_k": 500}
            }
        },
        "hierarchical_lexical": {
            "components": ["hierarchical_lexical"],
            "fusion": None,
            "reranking": None,
            "description": "Hierarchical lexical search using clustering"
        },
        "hybrid_hierarchical": {
            "components": ["bm25", "semantic", "hierarchical_lexical"],
            "fusion": {"type": "rrf", "alpha": 60},
            "reranking": None,
            "description": "Hybrid retrieval with hierarchical lexical, BM25, and semantic"
        },
        "hierarchical_rrf_ce": {
            "components": ["hierarchical_lexical", "semantic"],
            "fusion": {"type": "rrf", "alpha": 60},
            "reranking": {"type": "cross_encoder", "model": "minilm"},
            "description": "Hierarchical lexical + semantic with RRF and cross-encoder"
        }
    }
    
    @staticmethod
    def create_retriever(config_name: str, dataset_name: str, **kwargs) -> UnifiedRetriever:
        """
        Create a retriever using a predefined configuration.
        
        Args:
            config_name: Name of the configuration to use
            dataset_name: Dataset name for the retriever
            **kwargs: Additional configuration overrides
            
        Returns:
            Configured UnifiedRetriever instance
        """
        if config_name not in RetrieverFactory.CONFIGURATIONS:
            available_configs = list(RetrieverFactory.CONFIGURATIONS.keys())
            raise ValueError(f"Unknown configuration '{config_name}'. Available: {available_configs}")
        
        config = RetrieverFactory.CONFIGURATIONS[config_name].copy()
        
        # Override configuration with kwargs
        for key, value in kwargs.items():
            if key in ["components", "fusion", "reranking", "component_config"]:
                config[key] = value
            else:
                # Add to component_config for component-specific parameters
                if "component_config" not in config:
                    config["component_config"] = {}
                config["component_config"][key] = value
        
        return RetrieverFactory._build_retriever_from_config(config, dataset_name)
    
    @staticmethod
    def create_bm25_retriever(dataset_name: str, **kwargs) -> UnifiedRetriever:
        """Create a BM25-only retriever"""
        components = [BM25Component(dataset_name)]
        return UnifiedRetriever(
            dataset_name=dataset_name,
            components=components,
            fusion_strategy=None,
            reranking_strategy=None,
            **kwargs
        )
    
    @staticmethod
    def create_semantic_retriever(dataset_name: str, 
                                 index_type: str = "LanceDB",
                                 **kwargs) -> UnifiedRetriever:
        """Create a semantic-only retriever"""
        components = [SemanticComponent(dataset_name, index_type=index_type)]
        return UnifiedRetriever(
            dataset_name=dataset_name,
            components=components,
            fusion_strategy=None,
            reranking_strategy=None,
            **kwargs
        )
    
    @staticmethod
    def create_rrf_retriever(dataset_name: str, 
                           rrf_alpha: int = 60,
                           index_type: str = "LanceDB",
                           **kwargs) -> UnifiedRetriever:
        """Create an RRF retriever"""
        components = [
            BM25Component(dataset_name),
            SemanticComponent(dataset_name, index_type=index_type)
        ]
        fusion_strategy = RRFFusionStrategy(alpha=rrf_alpha)
        
        return UnifiedRetriever(
            dataset_name=dataset_name,
            components=components,
            fusion_strategy=fusion_strategy,
            reranking_strategy=None,
            **kwargs
        )
    
    @staticmethod
    def create_rrf_ce_retriever(dataset_name: str,
                               rrf_alpha: int = 60,
                               ce_model: str = "minilm",
                               index_type: str = "LanceDB",
                               **kwargs) -> UnifiedRetriever:
        """Create an RRF retriever with cross-encoder reranking"""
        components = [
            BM25Component(dataset_name),
            SemanticComponent(dataset_name, index_type=index_type)
        ]
        fusion_strategy = RRFFusionStrategy(alpha=rrf_alpha)
        reranking_strategy = CrossEncoderRerankingStrategy(model=ce_model)
        
        return UnifiedRetriever(
            dataset_name=dataset_name,
            components=components,
            fusion_strategy=fusion_strategy,
            reranking_strategy=reranking_strategy,
            **kwargs
        )
    
    @staticmethod
    def create_weighted_retriever(dataset_name: str,
                                 weights: Dict[str, float] = None,
                                 normalization: str = "min_max",
                                 index_type: str = "LanceDB",
                                 **kwargs) -> UnifiedRetriever:
        """Create a weighted fusion retriever"""
        components = [
            BM25Component(dataset_name),
            SemanticComponent(dataset_name, index_type=index_type)
        ]
        
        # Default balanced weights
        if weights is None:
            weights = {"bm25": 0.5, "semantic": 0.5}
        
        fusion_strategy = WeightedFusionStrategy(weights=weights, normalization=normalization)
        
        return UnifiedRetriever(
            dataset_name=dataset_name,
            components=components,
            fusion_strategy=fusion_strategy,
            reranking_strategy=None,
            **kwargs
        )
    
    @staticmethod
    def create_custom_retriever(dataset_name: str,
                               component_types: List[str],
                               fusion_config: Optional[Dict[str, Any]] = None,
                               reranking_config: Optional[Dict[str, Any]] = None,
                               **kwargs) -> UnifiedRetriever:
        """
        Create a custom retriever with specified components and strategies.
        
        Args:
            dataset_name: Dataset name
            component_types: List of component types to use
            fusion_config: Fusion strategy configuration
            reranking_config: Reranking strategy configuration
            **kwargs: Additional configuration
            
        Returns:
            Custom UnifiedRetriever instance
        """
        # Create components
        components = []
        for comp_type in component_types:
            if comp_type == "bm25":
                components.append(BM25Component(dataset_name))
            elif comp_type == "semantic":
                index_type = kwargs.get("index_type", "LanceDB")
                components.append(SemanticComponent(dataset_name, index_type=index_type))
            elif comp_type == "hierarchical_lexical":
                # Extract hierarchical-specific parameters
                num_clusters = kwargs.get("num_clusters", 1000)
                top_k_clusters = kwargs.get("top_k_clusters", 40)
                per_cluster_results = kwargs.get("per_cluster_results", 10)
                index_base_path = kwargs.get("index_base_path", None)
                components.append(HierarchicalLexicalComponent(
                    dataset_name=dataset_name,
                    num_clusters=num_clusters,
                    top_k_clusters=top_k_clusters,
                    per_cluster_results=per_cluster_results,
                    index_base_path=index_base_path
                ))
            else:
                raise ValueError(f"Unknown component type: {comp_type}")
        
        # Create fusion strategy
        fusion_strategy = None
        if fusion_config:
            fusion_strategy = RetrieverFactory._create_fusion_strategy(fusion_config)
        
        # Create reranking strategy
        reranking_strategy = None
        if reranking_config:
            reranking_strategy = RetrieverFactory._create_reranking_strategy(reranking_config)
        
        return UnifiedRetriever(
            dataset_name=dataset_name,
            components=components,
            fusion_strategy=fusion_strategy,
            reranking_strategy=reranking_strategy,
            **kwargs
        )
    
    @staticmethod
    def _build_retriever_from_config(config: Dict[str, Any], dataset_name: str) -> UnifiedRetriever:
        """Build a retriever from configuration dictionary"""
        
        # Create components
        components = []
        component_config = config.get("component_config", {})
        
        for comp_type in config["components"]:
            comp_kwargs = component_config.get(comp_type, {})
            
            if comp_type == "bm25":
                components.append(BM25Component(dataset_name))
            elif comp_type == "semantic":
                index_type = comp_kwargs.get("index_type", "LanceDB")
                components.append(SemanticComponent(dataset_name, index_type=index_type))
            elif comp_type == "hierarchical_lexical":
                # Extract hierarchical-specific parameters
                num_clusters = comp_kwargs.get("num_clusters", 1000)
                top_k_clusters = comp_kwargs.get("top_k_clusters", 40)
                per_cluster_results = comp_kwargs.get("per_cluster_results", 10)
                index_base_path = comp_kwargs.get("index_base_path", None)
                components.append(HierarchicalLexicalComponent(
                    dataset_name=dataset_name,
                    num_clusters=num_clusters,
                    top_k_clusters=top_k_clusters,
                    per_cluster_results=per_cluster_results,
                    index_base_path=index_base_path
                ))
            else:
                raise ValueError(f"Unknown component type: {comp_type}")
        
        # Create fusion strategy
        fusion_strategy = None
        if config.get("fusion"):
            fusion_strategy = RetrieverFactory._create_fusion_strategy(config["fusion"])
        
        # Create reranking strategy
        reranking_strategy = None
        if config.get("reranking"):
            reranking_strategy = RetrieverFactory._create_reranking_strategy(config["reranking"])
        
        return UnifiedRetriever(
            dataset_name=dataset_name,
            components=components,
            fusion_strategy=fusion_strategy,
            reranking_strategy=reranking_strategy
        )
    
    @staticmethod
    def _create_fusion_strategy(fusion_config: Dict[str, Any]):
        """Create fusion strategy from configuration"""
        fusion_type = fusion_config.get("type")
        
        if fusion_type == "rrf":
            alpha = fusion_config.get("alpha", 60)
            return RRFFusionStrategy(alpha=alpha)
        elif fusion_type == "weighted":
            weights = fusion_config.get("weights", {})
            normalization = fusion_config.get("normalization", "min_max")
            return WeightedFusionStrategy(weights=weights, normalization=normalization)
        elif fusion_type == "simple_max":
            return SimpleMaxFusionStrategy()
        elif fusion_type == "combsum":
            normalization = fusion_config.get("normalization", "min_max")
            return CombSumFusionStrategy(normalization=normalization)
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
    
    @staticmethod
    def _create_reranking_strategy(reranking_config: Dict[str, Any]):
        """Create reranking strategy from configuration"""
        reranking_type = reranking_config.get("type")
        
        if reranking_type == "cross_encoder":
            model = reranking_config.get("model", "minilm")
            return CrossEncoderRerankingStrategy(model=model)
        elif reranking_type == "score_based":
            score_field = reranking_config.get("score_field", "score")
            reverse = reranking_config.get("reverse", True)
            return ScoreBasedRerankingStrategy(score_field=score_field, reverse=reverse)
        elif reranking_type == "diversity":
            diversity_weight = reranking_config.get("diversity_weight", 0.5)
            similarity_threshold = reranking_config.get("similarity_threshold", 0.8)
            return DiversityRerankingStrategy(
                diversity_weight=diversity_weight,
                similarity_threshold=similarity_threshold
            )
        elif reranking_type == "none":
            return NoOpRerankingStrategy()
        else:
            raise ValueError(f"Unknown reranking type: {reranking_type}")
    
    @staticmethod
    def list_configurations() -> Dict[str, str]:
        """List available retriever configurations"""
        return {name: config["description"] for name, config in RetrieverFactory.CONFIGURATIONS.items()}
    
    @staticmethod
    def get_configuration_details(config_name: str) -> Dict[str, Any]:
        """Get detailed information about a configuration"""
        if config_name not in RetrieverFactory.CONFIGURATIONS:
            raise ValueError(f"Unknown configuration '{config_name}'")
        
        return RetrieverFactory.CONFIGURATIONS[config_name].copy()
    
    @staticmethod
    def create_from_registry_config(registry_config: Dict[str, Any], dataset_name: str) -> UnifiedRetriever:
        """
        Create retriever from registry-style configuration.
        
        Args:
            registry_config: Configuration from registry
            dataset_name: Dataset name
            
        Returns:
            Configured UnifiedRetriever instance
        """
        components = registry_config.get("components", [])
        fusion_config = registry_config.get("fusion")
        reranking_config = registry_config.get("reranking")
        
        return RetrieverFactory.create_custom_retriever(
            dataset_name=dataset_name,
            component_types=components,
            fusion_config=fusion_config,
            reranking_config=reranking_config
        )
    
    @staticmethod
    def create_hierarchical_lexical_retriever(dataset_name: str,
                                             num_clusters: int = 1000,
                                             top_k_clusters: int = 40,
                                             per_cluster_results: int = 10,
                                             **kwargs) -> UnifiedRetriever:
        """Create a hierarchical lexical retriever"""
        components = [HierarchicalLexicalComponent(
            dataset_name=dataset_name,
            num_clusters=num_clusters,
            top_k_clusters=top_k_clusters,
            per_cluster_results=per_cluster_results
        )]
        return UnifiedRetriever(
            dataset_name=dataset_name,
            components=components,
            fusion_strategy=None,
            reranking_strategy=None,
            **kwargs
        )
    
    @staticmethod
    def create_hybrid_hierarchical_retriever(dataset_name: str,
                                            rrf_alpha: int = 60,
                                            num_clusters: int = 1000,
                                            top_k_clusters: int = 40,
                                            index_type: str = "LanceDB",
                                            **kwargs) -> UnifiedRetriever:
        """Create a hybrid retriever with hierarchical lexical, BM25, and semantic"""
        components = [
            BM25Component(dataset_name),
            SemanticComponent(dataset_name, index_type=index_type),
            HierarchicalLexicalComponent(
                dataset_name=dataset_name,
                num_clusters=num_clusters,
                top_k_clusters=top_k_clusters
            )
        ]
        fusion_strategy = RRFFusionStrategy(alpha=rrf_alpha)
        
        return UnifiedRetriever(
            dataset_name=dataset_name,
            components=components,
            fusion_strategy=fusion_strategy,
            reranking_strategy=None,
            **kwargs
        )