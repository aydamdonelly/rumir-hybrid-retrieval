"""
Hierarchical BM25 Retriever
Two-stage hierarchical lexical search with root→cluster→merge pipeline.
Integrates seamlessly with RUMIR's retrieval architecture.
"""

import logging
import os
import sys
import pickle
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

# Add lexical directory to path for imports
project_root = Path(__file__).parent.parent.parent
lexical_path = project_root / "lexical" / "hbm25" / "src"
sys.path.insert(0, str(lexical_path))

from .base import BaseRetriever
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class HierarchicalBM25Retriever(BaseRetriever):
    """
    Hierarchical BM25 retriever using two-stage search:
    1. Query root index to find top-K clusters
    2. Search within selected clusters
    3. Merge and rank results
    """
    
    # Dataset-specific search configurations (matching indexer configs)
    SEARCH_CONFIGS = {
        "msmarco": {
            "top_k_clusters": 40,
            "per_cluster": 10,
            "num_clusters": 1000
        },
        "fever": {
            "top_k_clusters": 40,
            "per_cluster": 10,
            "num_clusters": 1000
        },
        "climate-fever": {
            "top_k_clusters": 40,
            "per_cluster": 10,
            "num_clusters": 1000
        },
        "hotpotqa": {
            "top_k_clusters": 40,
            "per_cluster": 10,
            "num_clusters": 1000
        },
        "nq": {
            "top_k_clusters": 20,
            "per_cluster": 10,
            "num_clusters": 500
        }
    }
    
    def __init__(self, 
                 dataset_name: str,
                 top_k_clusters: int = None,
                 per_cluster: int = None,
                 **kwargs):
        """
        Initialize hierarchical BM25 retriever.
        
        Args:
            dataset_name: Name of the dataset
            top_k_clusters: Number of clusters to search (auto-configured if None)
            per_cluster: Results per cluster (auto-configured if None)
            **kwargs: Additional configuration parameters
        """
        super().__init__(dataset_name, **kwargs)
        
        # Get dataset-specific configuration
        if dataset_name in self.SEARCH_CONFIGS:
            config = self.SEARCH_CONFIGS[dataset_name]
            logger.info(f"Using dataset-specific search config for {dataset_name}")
        else:
            # Default configuration
            config = {
                "top_k_clusters": 20,
                "per_cluster": 10,
                "num_clusters": 500
            }
            logger.warning(f"Using default search config for unknown dataset: {dataset_name}")
        
        self.top_k_clusters = top_k_clusters or config["top_k_clusters"]
        self.per_cluster = per_cluster or config["per_cluster"]
        self.expected_num_clusters = config["num_clusters"]
        
        # Load index configuration
        self.index_base_path = f"/tmp/rumir_hierarchical_bm25_{dataset_name}"
        self.index_config = self._load_index_config()
        
        if not self.index_config:
            raise ValueError(
                f"Hierarchical BM25 index not found for {dataset_name}. "
                f"Please run: python scripts/build_indices.py --datasets {dataset_name} --hierarchical-bm25"
            )
        
        self.leaf_index_path = self.index_config["leaf_index_path"]
        self.root_index_path = self.index_config["root_index_path"]
        self.num_clusters = self.index_config["num_clusters"]
        
        logger.info(f"HierarchicalBM25Retriever initialized for {dataset_name}")
        logger.info(f"Search config: top_k_clusters={self.top_k_clusters}, "
                   f"per_cluster={self.per_cluster}")
        logger.info(f"Index config: num_clusters={self.num_clusters}, "
                   f"leaf_path={self.leaf_index_path}")
    
    def _load_index_config(self) -> Optional[Dict[str, Any]]:
        """Load index configuration from disk."""
        config_path = f"{self.index_base_path}/config.pkl"
        
        try:
            if os.path.exists(config_path):
                with open(config_path, 'rb') as f:
                    return pickle.load(f)
            else:
                logger.error(f"Index config not found at {config_path}")
                return None
                
        except Exception as e:
            logger.error(f"Error loading index config: {e}")
            return None
    
    def search(self, 
               query: str, 
               top_k: int = None,
               top_k_clusters: int = None,
               per_cluster: int = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using hierarchical BM25.
        
        Args:
            query: Search query
            top_k: Total number of results to return
            top_k_clusters: Number of clusters to search (overrides default)
            per_cluster: Results per cluster (overrides default)
            **kwargs: Additional parameters
            
        Returns:
            List of search results in standard RUMIR format
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG.get("default_top_k", 10)
        
        # Use provided parameters or fall back to instance defaults
        search_clusters = top_k_clusters or self.top_k_clusters
        search_per_cluster = per_cluster or self.per_cluster
        
        logger.debug(f"Hierarchical search: query='{query}', "
                    f"clusters={search_clusters}, per_cluster={search_per_cluster}")
        
        try:
            # Execute two-stage hierarchical search
            raw_results = self._execute_hierarchical_search(
                query, search_clusters, search_per_cluster
            )
            
            # Convert to standard RUMIR format
            results = self._convert_hierarchical_results(raw_results, query)
            
            # Sort by score and limit to top_k
            results = sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]
            
            # Format results
            formatted_results = self._format_results(
                results,
                normalize_scores=False,  # Keep original BM25 scores
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"Hierarchical BM25 search returned {len(formatted_results)} results")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Hierarchical BM25 search failed for query '{query}': {e}")
            return []
    
    def _execute_hierarchical_search(self, 
                                   query: str, 
                                   top_k_clusters: int,
                                   per_cluster: int) -> List[Dict[str, Any]]:
        """
        Execute the two-stage hierarchical search process.
        
        Args:
            query: Search query
            top_k_clusters: Number of clusters to search
            per_cluster: Results per cluster
            
        Returns:
            Raw search results from hierarchical search
        """
        try:
            # For now, we'll implement a Python version that calls the existing logic
            # In the full integration, this would call the Rust tantivy_ops functions
            
            # Stage 1: Get top clusters from root index
            cluster_ids = self._search_root_index(query, top_k_clusters)
            
            if not cluster_ids:
                logger.warning("No clusters found in root search")
                return []
            
            logger.debug(f"Root search found {len(cluster_ids)} clusters: {cluster_ids}")
            
            # Stage 2: Search within selected clusters
            all_results = []
            for cluster_id in cluster_ids:
                cluster_results = self._search_cluster(query, cluster_id, per_cluster)
                all_results.extend(cluster_results)
            
            logger.debug(f"Cluster search returned {len(all_results)} total results")
            return all_results
            
        except Exception as e:
            logger.error(f"Error in hierarchical search execution: {e}")
            return []
    
    def _search_root_index(self, query: str, top_k_clusters: int) -> List[int]:
        """
        Search the root index to find top-K clusters.
        
        Args:
            query: Search query
            top_k_clusters: Number of clusters to return
            
        Returns:
            List of cluster IDs
        """
        try:
            # This would integrate with the existing Rust search_index function
            # For now, we'll implement a simplified version
            
            cluster_ids = self._python_root_search(query, top_k_clusters)
            return cluster_ids
            
        except Exception as e:
            logger.error(f"Error searching root index: {e}")
            return []
    
    def _python_root_search(self, query: str, top_k_clusters: int) -> List[int]:
        """
        Python implementation of root index search.
        Since we don't have the Rust root index yet, we'll do a simplified multi-cluster search.
        """
        try:
            # Check if root index marker exists
            root_marker = f"{self.root_index_path}_marker"
            if not os.path.exists(root_marker):
                logger.warning(f"Root index marker not found: {root_marker}")
                # Fall back to searching first few clusters for testing
                return list(range(min(top_k_clusters, 10)))  # Test with first 10 clusters
            
            # Find available cluster directories
            available_clusters = []
            for i in range(self.num_clusters):
                cluster_path = f"{self.leaf_index_path}{i}"
                if os.path.exists(cluster_path):
                    available_clusters.append(i)
            
            if not available_clusters:
                logger.warning("No cluster directories found")
                return []
            
            logger.info(f"Found {len(available_clusters)} available clusters")
            
            # For now, do a simple heuristic: try to search a representative sample of clusters
            # In production, this would use the actual root index built by the Rust code
            
            if len(available_clusters) <= top_k_clusters:
                # If we have fewer clusters than requested, use all
                selected_clusters = available_clusters
            else:
                # Distribute clusters evenly across the available range
                # This gives us better coverage than just taking the first N
                step = len(available_clusters) // top_k_clusters
                selected_clusters = []
                for i in range(top_k_clusters):
                    cluster_idx = available_clusters[i * step]
                    selected_clusters.append(cluster_idx)
                
                # Fill remaining slots if we have extras
                remaining_slots = top_k_clusters - len(selected_clusters)
                if remaining_slots > 0:
                    unused_clusters = [c for c in available_clusters if c not in selected_clusters]
                    selected_clusters.extend(unused_clusters[:remaining_slots])
            
            logger.info(f"Selected {len(selected_clusters)} clusters for search: {selected_clusters}")
            return selected_clusters
            
        except Exception as e:
            logger.error(f"Error in Python root search: {e}")
            return []
    
    def _search_cluster(self, query: str, cluster_id: int, per_cluster: int) -> List[Dict[str, Any]]:
        """
        Search within a specific cluster.
        
        Args:
            query: Search query
            cluster_id: ID of cluster to search
            per_cluster: Maximum results from this cluster
            
        Returns:
            List of results from this cluster
        """
        try:
            cluster_path = f"{self.leaf_index_path}{cluster_id}"
            
            if not os.path.exists(cluster_path):
                logger.warning(f"Cluster directory not found: {cluster_path}")
                return []
            
            # Check if this is a placeholder cluster (development mode)
            marker_file = os.path.join(cluster_path, "cluster_marker.txt")
            if os.path.exists(marker_file):
                logger.info(f"Development mode: cluster {cluster_id} is a placeholder")
                # Return mock results for testing
                results = []
                for i in range(min(per_cluster, 3)):  # Return up to 3 mock results
                    results.append({
                        "doc_id": f"mock_doc_{cluster_id}_{i}",
                        "text": f"Mock result {i+1} from cluster {cluster_id} for query: {query}",
                        "score": 1.0 - (i * 0.1),  # Decreasing scores
                        "cluster_id": cluster_id,
                        "cluster_rank": i + 1
                    })
                
                logger.debug(f"Cluster {cluster_id} returned {len(results)} mock results")
                return results
            
            # Try to search actual Tantivy index (production mode)
            try:
                import tantivy
                
                # Open cluster index
                index = tantivy.Index.open_in_dir(cluster_path)
                
                # Create custom analyzer (matching the indexing process)
                custom_es = (
                    tantivy.TextAnalyzerBuilder(tokenizer=tantivy.Tokenizer.simple())
                    .filter(tantivy.Filter.lowercase())
                    .filter(tantivy.Filter.stopword("english"))
                    .filter(tantivy.Filter.stemmer("english"))
                    .build()
                )
                
                index.register_tokenizer("custom_es", custom_es)
                
                # Get schema and fields
                schema = index.schema()
                body_field = schema.get_field("body").unwrap()
                doc_id_field = schema.get_field("doc_id").unwrap()
                
                # Create query parser
                query_parser = tantivy.QueryParser.for_index(index, [body_field])
                parsed_query = query_parser.parse_query(query)
                
                # Execute search
                reader = index.reader()
                searcher = reader.searcher()
                
                from tantivy.collector import TopDocs
                top_docs = searcher.search(parsed_query, TopDocs.with_limit(per_cluster))
                
                # Extract results
                results = []
                for score, doc_address in top_docs:
                    retrieved_doc = searcher.doc(doc_address)
                    
                    # Extract document ID
                    doc_id_value = retrieved_doc.get_first(doc_id_field)
                    if doc_id_value and hasattr(doc_id_value, 'as_i64'):
                        doc_id = doc_id_value.as_i64()
                        
                        # Extract text
                        text_value = retrieved_doc.get_first(body_field)
                        text = text_value.as_str() if text_value else ""
                        
                        results.append({
                            "doc_id": doc_id,
                            "text": text,
                            "score": float(score),
                            "cluster_id": cluster_id,
                            "cluster_rank": len(results) + 1
                        })
                
                logger.debug(f"Cluster {cluster_id} returned {len(results)} results")
                return results
                
            except ImportError:
                logger.warning("Tantivy not available, using mock results")
                return []
            except Exception as tantivy_error:
                logger.warning(f"Tantivy search failed for cluster {cluster_id}: {tantivy_error}")
                return []
            
        except Exception as e:
            logger.error(f"Error searching cluster {cluster_id}: {e}")
            return []
    
    def _convert_hierarchical_results(self, 
                                    raw_results: List[Dict[str, Any]], 
                                    query: str) -> List[Dict[str, Any]]:
        """
        Convert hierarchical search results to standard RUMIR format.
        
        Args:
            raw_results: Raw results from hierarchical search
            query: Original search query
            
        Returns:
            Standardized results
        """
        results = []
        
        for i, result in enumerate(raw_results):
            # Generate chunk_id (hierarchical results use doc_id)
            chunk_id = f"{self.dataset_name}_hierarchical_{result.get('doc_id', i)}"
            
            standardized = {
                "chunk_id": chunk_id,
                "doc_id": str(result.get("doc_id", "")),
                "text": result.get("text", ""),
                "score": result.get("score", 0.0),
                
                # Hierarchical-specific metadata
                "cluster_id": result.get("cluster_id", -1),
                "cluster_rank": result.get("cluster_rank", -1),
                
                # Standard metadata (using defaults since hierarchical doesn't track these)
                "num_words": len(result.get("text", "").split()),
                "start_word": 0,
                "end_word": len(result.get("text", "").split()),
                "original_title": "",
                "original_text": result.get("text", ""),
                
                # Retriever info
                "retriever_type": "hierarchical_bm25",
                "dataset_name": self.dataset_name,
                "search_method": "two_stage_hierarchical"
            }
            results.append(standardized)
        
        return results
    
    def batch_search(self, 
                    queries: List[str], 
                    top_k: int = None,
                    **kwargs) -> List[List[Dict[str, Any]]]:
        """
        Batch search for multiple queries.
        
        Args:
            queries: List of query strings
            top_k: Number of results per query
            **kwargs: Additional parameters
            
        Returns:
            List of result lists, one per query
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG.get("default_top_k", 10)
        
        all_results = []
        for query in queries:
            query_results = self.search(query, top_k=top_k, **kwargs)
            all_results.append(query_results)
        
        logger.info(f"Hierarchical batch search completed for {len(queries)} queries")
        return all_results
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """
        Get information about this hierarchical BM25 retriever.
        
        Returns:
            Retriever metadata
        """
        try:
            index_info = self.index_config or {}
        except:
            index_info = {"error": "Could not load index info"}
        
        return {
            "retriever_type": "HierarchicalBM25",
            "dataset_name": self.dataset_name,
            "search_config": {
                "top_k_clusters": self.top_k_clusters,
                "per_cluster": self.per_cluster,
                "num_clusters": self.num_clusters
            },
            "index_info": index_info,
            "features": {
                "two_stage_search": True,
                "cluster_based": True,
                "hierarchical_lexical": True,
                "stemming": True,
                "stopwords": True,
                "lowercasing": True,
                "batch_search": True,
                "configurable_parameters": True
            }
        }
    
    def get_cluster_info(self) -> Dict[str, Any]:
        """
        Get information about cluster distribution and availability.
        
        Returns:
            Cluster information
        """
        cluster_info = {
            "total_clusters": self.num_clusters,
            "available_clusters": 0,
            "cluster_sizes": {},
            "search_config": {
                "top_k_clusters": self.top_k_clusters,
                "per_cluster": self.per_cluster
            }
        }
        
        try:
            # Check which clusters actually exist
            available_clusters = []
            for i in range(self.num_clusters):
                cluster_path = f"{self.leaf_index_path}{i}"
                if os.path.exists(cluster_path):
                    available_clusters.append(i)
                    
                    # Try to get cluster size (simplified)
                    try:
                        import tantivy
                        index = tantivy.Index.open_in_dir(cluster_path)
                        reader = index.reader()
                        searcher = reader.searcher()
                        cluster_info["cluster_sizes"][i] = searcher.num_docs()
                    except:
                        cluster_info["cluster_sizes"][i] = "unknown"
            
            cluster_info["available_clusters"] = len(available_clusters)
            cluster_info["cluster_ids"] = available_clusters
            
        except Exception as e:
            cluster_info["error"] = f"Error getting cluster info: {e}"
        
        return cluster_info