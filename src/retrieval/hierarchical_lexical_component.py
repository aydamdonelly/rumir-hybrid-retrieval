"""
Hierarchical Lexical Retrieval Component
Implements hierarchical BM25 search using clustering for improved efficiency.
"""

import logging
import os
import sys
import subprocess
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class RetrievalComponent(ABC):
    """Base component for retrieval operations"""
    
    def __init__(self, dataset_name: str):
        """
        Initialize the retrieval component.
        
        Args:
            dataset_name: Name of the dataset to retrieve from
        """
        self.dataset_name = dataset_name
        self.component_type = self.__class__.__name__.replace("Component", "").lower()
    
    @abstractmethod
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of search results with score, chunk_id, doc_id, text, etc.
        """
        pass
    
    @abstractmethod
    def get_component_info(self) -> Dict[str, Any]:
        """
        Get information about this component.
        
        Returns:
            Component metadata
        """
        pass


class HierarchicalLexicalComponent(RetrievalComponent):
    """Hierarchical lexical retrieval component using clustering-based indexing"""
    
    def __init__(self, 
                 dataset_name: str,
                 num_clusters: int = 1000,
                 top_k_clusters: int = 40,
                 per_cluster_results: int = 10,
                 index_base_path: Optional[str] = None):
        """
        Initialize hierarchical lexical component.
        
        Args:
            dataset_name: Name of the dataset
            num_clusters: Number of clusters to create (default: 1000 as per supervisor)
            top_k_clusters: Number of clusters to search (default: 40)
            per_cluster_results: Results per cluster (default: 10)
            index_base_path: Base path for indexes (will use default if None)
        """
        super().__init__(dataset_name)
        self.num_clusters = num_clusters
        self.top_k_clusters = top_k_clusters
        self.per_cluster_results = per_cluster_results
        
        # Set up index paths
        if index_base_path is None:
            from ..config import get_config
            config = get_config()
            data_dir = config.get("data_directory", "/tmp/rumir_data")
            self.index_base_path = os.path.join(data_dir, "hierarchical_indexes", dataset_name)
        else:
            self.index_base_path = index_base_path
            
        self.root_index_path = os.path.join(self.index_base_path, "root_index")
        self.leaf_index_prefix = os.path.join(self.index_base_path, "leaf_index_")
        
        # Configuration for BEIR datasets (adjust for MS MARCO's 8.84M)
        self.max_chunks = 10_000_000 if dataset_name.lower() == "msmarco" else 5_000_000
        self.commit_batch = 1_000_000 if dataset_name.lower() == "msmarco" else 500_000
        
        self._is_indexed = False
        
        logger.info(f"HierarchicalLexicalComponent initialized for {dataset_name}")
        logger.info(f"Clusters: {num_clusters}, Index path: {self.index_base_path}")
    
    def _check_if_indexed(self) -> bool:
        """Check if the hierarchical index exists"""
        if self._is_indexed:
            return True
            
        # Check if root index and at least some leaf indexes exist
        root_exists = os.path.exists(self.root_index_path)
        leaf_sample_exists = os.path.exists(f"{self.leaf_index_prefix}0")
        
        self._is_indexed = root_exists and leaf_sample_exists
        return self._is_indexed
    
    def build_index(self, data_path: str, force_rebuild: bool = False) -> bool:
        """
        Build the hierarchical index from parquet data.
        
        Args:
            data_path: Path to the parquet data directory
            force_rebuild: Whether to rebuild even if index exists
            
        Returns:
            True if successful, False otherwise
        """
        if self._check_if_indexed() and not force_rebuild:
            logger.info(f"Hierarchical index already exists for {self.dataset_name}")
            return True
            
        if not os.path.exists(data_path):
            logger.error(f"Data path does not exist: {data_path}")
            return False
            
        logger.info(f"Building hierarchical index for {self.dataset_name}...")
        
        try:
            # Create output directory  
            os.makedirs(self.index_base_path, exist_ok=True)
            
            # Use the existing cached_ingest script directly
            lexical_dir = os.path.join(os.path.dirname(__file__), "../../..", "lexical", "hbm25", "src")
            script_path = os.path.join(lexical_dir, "cached_ingest.py")
            
            if not os.path.exists(script_path):
                raise RuntimeError(f"cached_ingest.py not found at {script_path}")
            
            # Prepare environment and run the indexing script
            env = os.environ.copy()
            env.update({
                'LEAF_INDEX_PATH': self.leaf_index_prefix,
                'PARQUET_DIRECTORY': data_path,
                'NUM_CLUSTERS': str(self.num_clusters),
                'MAX_CHUNKS': str(self.max_chunks),
                'COMMIT_BATCH': str(self.commit_batch)
            })
            
            # Run the indexing process
            result = subprocess.run([
                'python', script_path
            ], env=env, capture_output=True, text=True, cwd=lexical_dir)
            
            if result.returncode != 0:
                logger.error(f"Index building failed: {result.stderr}")
                return False
            
            logger.info("Leaf indexes built successfully")
            
            # Build root index
            if not self._build_root_index():
                return False
            
            self._is_indexed = True
            logger.info(f"Successfully built hierarchical index for {self.dataset_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to build hierarchical index: {e}")
            return False
    
    def _build_root_index(self) -> bool:
        """Build the root index using Python wrapper"""
        try:
            # Import the Python wrapper
            sys.path.append(os.path.join(os.path.dirname(__file__), "../../..", "lexical", "hbm25", "src"))
            from python_search_wrapper import create_root_index_standalone
            
            # Create root index
            success = create_root_index_standalone(
                leaf_index_prefix=self.leaf_index_prefix,
                root_index_path=self.root_index_path,
                num_clusters=self.num_clusters,
                per_cluster_terms=200000  # Default as per supervisor's code
            )
            
            if success:
                logger.info("Root index built successfully")
                return True
            else:
                logger.error("Root index build failed")
                return False
                
        except Exception as e:
            logger.error(f"Failed to build root index: {e}")
            return False
    
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Search using hierarchical lexical retrieval.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of search results
        """
        if not self._check_if_indexed():
            logger.error(f"Hierarchical index not found for {self.dataset_name}. Please build index first.")
            return []
        
        try:
            # Import the Python wrapper
            import sys
            sys.path.append(os.path.join(os.path.dirname(__file__), "../../..", "lexical", "hbm25", "src"))
            from python_search_wrapper import search_standalone
            
            # Perform search using Python wrapper
            search_results = search_standalone(
                root_index_path=self.root_index_path,
                leaf_index_prefix=self.leaf_index_prefix,
                query=query,
                top_k_clusters=self.top_k_clusters,
                per_cluster_results=self.per_cluster_results,
                num_clusters=self.num_clusters
            )
            
            # Convert to standard format
            standardized_results = []
            for i, result_item in enumerate(search_results[:top_k]):
                standardized_result = {
                    "chunk_id": result_item.get("chunk_id", f"chunk_{result_item.get('doc_id', i)}"),
                    "doc_id": result_item.get("doc_id", i),
                    "text": result_item.get("text", ""),
                    "score": float(result_item.get("score", 0.0)),
                    "rank": i + 1,
                    "component_type": "hierarchical_lexical",
                    "cluster_id": result_item.get("cluster_id", -1),
                    "cluster_score": float(result_item.get("cluster_score", 0.0))
                }
                standardized_results.append(standardized_result)
            
            logger.debug(f"Hierarchical lexical search returned {len(standardized_results)} results")
            return standardized_results
                    
        except Exception as e:
            logger.error(f"Hierarchical lexical search failed for query '{query}': {e}")
            return []
    
    def get_component_info(self) -> Dict[str, Any]:
        """Get information about this hierarchical lexical component"""
        try:
            index_exists = self._check_if_indexed()
            
            info = {
                "component_type": "hierarchical_lexical",
                "dataset_name": self.dataset_name,
                "num_clusters": self.num_clusters,
                "top_k_clusters": self.top_k_clusters,
                "per_cluster_results": self.per_cluster_results,
                "index_base_path": self.index_base_path,
                "root_index_path": self.root_index_path,
                "leaf_index_prefix": self.leaf_index_prefix,
                "max_chunks": self.max_chunks,
                "commit_batch": self.commit_batch,
                "index_exists": index_exists,
                "backend": "Tantivy + Rust",
                "features": {
                    "hierarchical_clustering": True,
                    "parallel_search": True,
                    "stemming": True,
                    "stopword_removal": True,
                    "lda_clustering": True
                }
            }
            
            if index_exists:
                # Add cluster information if available
                try:
                    cluster_info = self._get_cluster_info()
                    info.update(cluster_info)
                except Exception as e:
                    logger.warning(f"Could not get cluster info: {e}")
            
            return info
            
        except Exception as e:
            logger.warning(f"Could not get hierarchical component info: {e}")
            return {
                "component_type": "hierarchical_lexical",
                "dataset_name": self.dataset_name,
                "status": "error",
                "error": str(e)
            }
    
    def _get_cluster_info(self) -> Dict[str, Any]:
        """Get information about cluster distribution"""
        cluster_info = {
            "total_clusters": self.num_clusters,
            "existing_clusters": 0,
            "cluster_sizes": []
        }
        
        # Count existing leaf indexes
        for i in range(self.num_clusters):
            leaf_path = f"{self.leaf_index_prefix}{i}"
            if os.path.exists(leaf_path):
                cluster_info["existing_clusters"] += 1
        
        return cluster_info