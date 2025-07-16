"""
Unified Retriever using Composition-Based Architecture
Single retriever class that uses composition for all functionality.
"""

import logging
from typing import List, Dict, Any, Optional, Union
from .base import BaseRetriever
from .components import RetrievalComponent
from .fusion_strategies import FusionStrategy, NoOpFusionStrategy
from .reranking_strategies import RerankingStrategy, NoOpRerankingStrategy
from ..config import get_config

logger = logging.getLogger(__name__)


class NoOpFusionStrategy(FusionStrategy):
    """No-operation fusion strategy for single component retrievers"""
    
    def fuse(self, results: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Return results from the single component"""
        if not results:
            return []
        
        # Get results from the single component
        component_results = list(results.values())[0]
        
        # Add minimal fusion metadata
        for result in component_results:
            result["fusion_strategy"] = "none"
            result["fusion_sources"] = [list(results.keys())[0]]
            result["num_sources"] = 1
        
        return component_results


class UnifiedRetriever(BaseRetriever):
    """
    Unified retriever that uses composition for all functionality.
    Combines multiple retrieval components with configurable fusion and reranking.
    """
    
    def __init__(self, 
                 dataset_name: str,
                 components: List[RetrievalComponent],
                 fusion_strategy: Optional[FusionStrategy] = None,
                 reranking_strategy: Optional[RerankingStrategy] = None,
                 **kwargs):
        """
        Initialize unified retriever.
        
        Args:
            dataset_name: Name of the dataset
            components: List of retrieval components to use
            fusion_strategy: Strategy for combining results (optional for single component)
            reranking_strategy: Strategy for reranking results (optional)
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        
        if not components:
            raise ValueError("At least one retrieval component is required")
        
        self.components = components
        self.fusion_strategy = fusion_strategy
        self.reranking_strategy = reranking_strategy
        
        # Set default fusion strategy if not provided
        if self.fusion_strategy is None:
            if len(self.components) == 1:
                self.fusion_strategy = NoOpFusionStrategy()
            else:
                # Default to RRF for multiple components
                from .fusion_strategies import RRFFusionStrategy
                self.fusion_strategy = RRFFusionStrategy()
        
        # Set default reranking strategy if not provided
        if self.reranking_strategy is None:
            from .reranking_strategies import NoOpRerankingStrategy
            self.reranking_strategy = NoOpRerankingStrategy()
        
        # Extract component types for logging
        component_types = [comp.component_type for comp in self.components]
        
        logger.info(f"UnifiedRetriever initialized for: {dataset_name}")
        logger.info(f"Components: {component_types}")
        logger.info(f"Fusion strategy: {self.fusion_strategy.strategy_name}")
        logger.info(f"Reranking strategy: {self.reranking_strategy.strategy_name}")
    
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Search using all components, then fuse and rerank results.
        
        Args:
            query: Search query string
            top_k: Number of final results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of search results from unified retrieval pipeline
        """
        if not query.strip():
            logger.warning("Empty query provided")
            return []
        
        try:
            # Step 1: Get results from all components
            component_results = {}
            component_top_k = kwargs.get("component_top_k", top_k * 2)  # Get more candidates
            
            for component in self.components:
                try:
                    logger.debug(f"Searching with {component.component_type} component...")
                    results = component.search(query, top_k=component_top_k, **kwargs)
                    component_results[component.component_type] = results
                    logger.debug(f"{component.component_type} returned {len(results)} results")
                except Exception as e:
                    logger.error(f"Component {component.component_type} search failed: {e}")
                    component_results[component.component_type] = []
            
            # Check if we have any results
            total_results = sum(len(results) for results in component_results.values())
            if total_results == 0:
                logger.warning(f"No results found for query: {query}")
                return []
            
            # Step 2: Fuse results from multiple components
            logger.debug(f"Fusing results using {self.fusion_strategy.strategy_name} strategy...")
            fused_results = self.fusion_strategy.fuse(component_results)
            
            # Step 3: Apply reranking if strategy is not no-op
            if self.reranking_strategy.strategy_name != "none":
                logger.debug(f"Reranking results using {self.reranking_strategy.strategy_name} strategy...")
                reranked_results = self.reranking_strategy.rerank(query, fused_results)
            else:
                reranked_results = fused_results
            
            # Step 4: Take top-k results
            final_results = reranked_results[:top_k]
            
            # Step 5: Format and add metadata
            formatted_results = self._format_results(
                final_results,
                normalize_scores=kwargs.get("normalize_scores", False),
                add_metadata=kwargs.get("add_metadata", get_config().retrieval.return_metadata)
            )
            
            # Add unified retriever metadata
            for result in formatted_results:
                result["unified_retriever"] = {
                    "components": [comp.component_type for comp in self.components],
                    "fusion_strategy": self.fusion_strategy.strategy_name,
                    "reranking_strategy": self.reranking_strategy.strategy_name,
                    "total_component_results": total_results,
                    "fused_results": len(fused_results),
                    "final_results": len(formatted_results)
                }
            
            logger.info(f"Unified retrieval for '{query}': {len(formatted_results)} results")
            logger.info(f"  Component results: {total_results}, Fused: {len(fused_results)}, Final: {len(formatted_results)}")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Unified retrieval failed for query '{query}': {e}")
            return []
    
    def search_with_component_details(self, query: str, top_k: int = 10, **kwargs) -> Dict[str, Any]:
        """
        Search with detailed component information (useful for debugging).
        
        Args:
            query: Search query string
            top_k: Number of final results to return
            **kwargs: Additional search parameters
            
        Returns:
            Dict containing final results and component details
        """
        if not query.strip():
            return {"final_results": [], "component_results": {}, "fusion_info": {}, "reranking_info": {}}
        
        try:
            # Get results from all components
            component_results = {}
            component_top_k = kwargs.get("component_top_k", top_k * 2)
            
            for component in self.components:
                try:
                    results = component.search(query, top_k=component_top_k, **kwargs)
                    component_results[component.component_type] = results
                except Exception as e:
                    logger.error(f"Component {component.component_type} search failed: {e}")
                    component_results[component.component_type] = []
            
            # Fuse results
            fused_results = self.fusion_strategy.fuse(component_results)
            
            # Apply reranking
            if self.reranking_strategy.strategy_name != "none":
                reranked_results = self.reranking_strategy.rerank(query, fused_results)
            else:
                reranked_results = fused_results
            
            # Take top-k results
            final_results = reranked_results[:top_k]
            
            # Format results
            formatted_results = self._format_results(
                final_results,
                normalize_scores=kwargs.get("normalize_scores", False),
                add_metadata=kwargs.get("add_metadata", True)
            )
            
            return {
                "final_results": formatted_results,
                "component_results": component_results,
                "fusion_info": {
                    "strategy": self.fusion_strategy.strategy_name,
                    "fused_count": len(fused_results),
                    "strategy_info": self.fusion_strategy.get_strategy_info()
                },
                "reranking_info": {
                    "strategy": self.reranking_strategy.strategy_name,
                    "reranked_count": len(reranked_results),
                    "strategy_info": self.reranking_strategy.get_strategy_info()
                },
                "query": query,
                "top_k": top_k
            }
            
        except Exception as e:
            logger.error(f"Detailed unified retrieval failed for query '{query}': {e}")
            return {"final_results": [], "component_results": {}, "fusion_info": {}, "reranking_info": {}}
    
    def get_component_info(self, component_type: str = None) -> Dict[str, Any]:
        """
        Get information about components.
        
        Args:
            component_type: Specific component type to get info for (optional)
            
        Returns:
            Component information
        """
        if component_type:
            # Get info for specific component
            for component in self.components:
                if component.component_type == component_type:
                    return component.get_component_info()
            raise ValueError(f"Component type '{component_type}' not found")
        else:
            # Get info for all components
            component_info = {}
            for component in self.components:
                component_info[component.component_type] = component.get_component_info()
            return component_info
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get comprehensive information about this unified retriever"""
        
        # Get component information
        component_info = {}
        for component in self.components:
            try:
                component_info[component.component_type] = component.get_component_info()
            except Exception as e:
                component_info[component.component_type] = {"error": str(e)}
        
        return {
            "retriever_type": "unified",
            "dataset_name": self.dataset_name,
            "components": {
                "types": [comp.component_type for comp in self.components],
                "count": len(self.components),
                "details": component_info
            },
            "fusion_strategy": {
                "name": self.fusion_strategy.strategy_name,
                "info": self.fusion_strategy.get_strategy_info()
            },
            "reranking_strategy": {
                "name": self.reranking_strategy.strategy_name,
                "info": self.reranking_strategy.get_strategy_info()
            },
            "features": {
                "composition_based": True,
                "configurable_fusion": True,
                "configurable_reranking": True,
                "multi_component": len(self.components) > 1,
                "detailed_debugging": True
            },
            "config": self.config
        }
    
    def update_fusion_strategy(self, new_strategy: FusionStrategy):
        """
        Update the fusion strategy.
        
        Args:
            new_strategy: New fusion strategy to use
        """
        old_strategy = self.fusion_strategy.strategy_name
        self.fusion_strategy = new_strategy
        logger.info(f"Updated fusion strategy: {old_strategy} → {new_strategy.strategy_name}")
    
    def update_reranking_strategy(self, new_strategy: RerankingStrategy):
        """
        Update the reranking strategy.
        
        Args:
            new_strategy: New reranking strategy to use
        """
        old_strategy = self.reranking_strategy.strategy_name
        self.reranking_strategy = new_strategy
        logger.info(f"Updated reranking strategy: {old_strategy} → {new_strategy.strategy_name}")
    
    def add_component(self, component: RetrievalComponent):
        """
        Add a new retrieval component.
        
        Args:
            component: Component to add
        """
        if component.component_type not in [c.component_type for c in self.components]:
            self.components.append(component)
            logger.info(f"Added component: {component.component_type}")
            
            # If we now have multiple components and using NoOpFusionStrategy, upgrade to RRF
            if len(self.components) > 1 and isinstance(self.fusion_strategy, NoOpFusionStrategy):
                from .fusion_strategies import RRFFusionStrategy
                self.fusion_strategy = RRFFusionStrategy()
                logger.info("Upgraded fusion strategy to RRF for multiple components")
        else:
            logger.warning(f"Component type {component.component_type} already exists")
    
    def remove_component(self, component_type: str):
        """
        Remove a retrieval component.
        
        Args:
            component_type: Type of component to remove
        """
        initial_count = len(self.components)
        self.components = [c for c in self.components if c.component_type != component_type]
        
        if len(self.components) < initial_count:
            logger.info(f"Removed component: {component_type}")
            
            # If we now have only one component, can downgrade to NoOpFusionStrategy
            if len(self.components) == 1 and not isinstance(self.fusion_strategy, NoOpFusionStrategy):
                logger.info("Can downgrade fusion strategy to NoOp for single component")
        else:
            logger.warning(f"Component type {component_type} not found")
        
        if not self.components:
            raise ValueError("Cannot remove all components - at least one is required")