"""
Python wrapper for hierarchical search operations
Provides a Python interface to the Rust-based hierarchical search system.
"""

import os
import sys
import json
import subprocess
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class HierarchicalSearchWrapper:
    """Python wrapper for hierarchical search operations"""
    
    def __init__(self, 
                 root_index_path: str,
                 leaf_index_prefix: str,
                 num_clusters: int = 1000):
        """
        Initialize the hierarchical search wrapper.
        
        Args:
            root_index_path: Path to the root index
            leaf_index_prefix: Prefix for leaf indexes
            num_clusters: Number of clusters
        """
        self.root_index_path = root_index_path
        self.leaf_index_prefix = leaf_index_prefix
        self.num_clusters = num_clusters
        
        # Get the Rust binary path
        self.rust_binary_path = self._find_rust_binary()
        
    def _find_rust_binary(self) -> str:
        """Find the compiled Rust binary"""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(current_dir)
        
        # Check release build first
        release_path = os.path.join(parent_dir, "target", "release", "hbm25")
        if os.path.exists(release_path):
            return release_path
            
        # Check debug build
        debug_path = os.path.join(parent_dir, "target", "debug", "hbm25")
        if os.path.exists(debug_path):
            return debug_path
            
        # Try to build if neither exists
        logger.warning("Rust binary not found, attempting to build...")
        try:
            subprocess.run(["cargo", "build", "--release"], 
                         cwd=parent_dir, check=True)
            if os.path.exists(release_path):
                return release_path
        except subprocess.CalledProcessError:
            logger.warning("Release build failed, trying debug build...")
            try:
                subprocess.run(["cargo", "build"], 
                             cwd=parent_dir, check=True)
                if os.path.exists(debug_path):
                    return debug_path
            except subprocess.CalledProcessError:
                pass
        
        raise RuntimeError("Could not find or build Rust binary for hierarchical search")
    
    def create_root_index(self, per_cluster_terms: int = 200000) -> bool:
        """
        Create the root index from leaf indexes.
        
        Args:
            per_cluster_terms: Terms per cluster for root index
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Use the Rust binary to create root index
            cmd = [
                self.rust_binary_path,
                "--create-root",
                "--leaf-prefix", self.leaf_index_prefix,
                "--root-path", self.root_index_path,
                "--num-clusters", str(self.num_clusters),
                "--per-cluster-terms", str(per_cluster_terms)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                logger.info("Root index created successfully")
                return True
            else:
                logger.error(f"Root index creation failed: {result.stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Exception during root index creation: {e}")
            return False
    
    def search(self, 
               query: str, 
               top_k_clusters: int = 40, 
               per_cluster_results: int = 10) -> List[Dict[str, Any]]:
        """
        Perform hierarchical search.
        
        Args:
            query: Search query
            top_k_clusters: Number of clusters to search
            per_cluster_results: Results per cluster
            
        Returns:
            List of search results
        """
        try:
            # Prepare search command
            cmd = [
                self.rust_binary_path,
                "--search",
                "--root-path", self.root_index_path,
                "--leaf-prefix", self.leaf_index_prefix,
                "--query", query,
                "--top-k-clusters", str(top_k_clusters),
                "--per-cluster", str(per_cluster_results),
                "--num-clusters", str(self.num_clusters)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                logger.error(f"Search failed: {result.stderr}")
                return []
            
            # Parse JSON output
            try:
                search_results = json.loads(result.stdout)
                return search_results
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse search results: {e}")
                return []
                
        except Exception as e:
            logger.error(f"Exception during search: {e}")
            return []
    
    def get_cluster_info(self) -> Dict[str, Any]:
        """Get information about the clusters"""
        cluster_info = {
            "num_clusters": self.num_clusters,
            "root_index_path": self.root_index_path,
            "leaf_index_prefix": self.leaf_index_prefix,
            "existing_clusters": 0,
            "root_index_exists": os.path.exists(self.root_index_path)
        }
        
        # Count existing leaf indexes
        for i in range(self.num_clusters):
            leaf_path = f"{self.leaf_index_prefix}{i}"
            if os.path.exists(leaf_path):
                cluster_info["existing_clusters"] += 1
        
        return cluster_info


def create_root_index_standalone(leaf_index_prefix: str, 
                                root_index_path: str,
                                num_clusters: int = 1000,
                                per_cluster_terms: int = 200000) -> bool:
    """
    Standalone function to create root index.
    
    Args:
        leaf_index_prefix: Prefix for leaf indexes
        root_index_path: Path where root index will be created
        num_clusters: Number of clusters
        per_cluster_terms: Terms per cluster
        
    Returns:
        True if successful, False otherwise
    """
    wrapper = HierarchicalSearchWrapper(
        root_index_path=root_index_path,
        leaf_index_prefix=leaf_index_prefix,
        num_clusters=num_clusters
    )
    
    return wrapper.create_root_index(per_cluster_terms)


def search_standalone(root_index_path: str,
                     leaf_index_prefix: str,
                     query: str,
                     top_k_clusters: int = 40,
                     per_cluster_results: int = 10,
                     num_clusters: int = 1000) -> List[Dict[str, Any]]:
    """
    Standalone function to perform search.
    
    Args:
        root_index_path: Path to root index
        leaf_index_prefix: Prefix for leaf indexes  
        query: Search query
        top_k_clusters: Number of clusters to search
        per_cluster_results: Results per cluster
        num_clusters: Number of clusters
        
    Returns:
        List of search results
    """
    wrapper = HierarchicalSearchWrapper(
        root_index_path=root_index_path,
        leaf_index_prefix=leaf_index_prefix,
        num_clusters=num_clusters
    )
    
    return wrapper.search(query, top_k_clusters, per_cluster_results)


if __name__ == "__main__":
    # Simple CLI interface for testing
    import argparse
    
    parser = argparse.ArgumentParser(description="Hierarchical Search CLI")
    parser.add_argument("--create-root", action="store_true", 
                       help="Create root index")
    parser.add_argument("--search", type=str, 
                       help="Search query")
    parser.add_argument("--root-path", type=str, required=True,
                       help="Root index path")
    parser.add_argument("--leaf-prefix", type=str, required=True,
                       help="Leaf index prefix")
    parser.add_argument("--num-clusters", type=int, default=1000,
                       help="Number of clusters")
    parser.add_argument("--top-k-clusters", type=int, default=40,
                       help="Number of clusters to search")
    parser.add_argument("--per-cluster", type=int, default=10,
                       help="Results per cluster")
    
    args = parser.parse_args()
    
    if args.create_root:
        success = create_root_index_standalone(
            leaf_index_prefix=args.leaf_prefix,
            root_index_path=args.root_path,
            num_clusters=args.num_clusters
        )
        print(f"Root index creation: {'SUCCESS' if success else 'FAILED'}")
        
    elif args.search:
        results = search_standalone(
            root_index_path=args.root_path,
            leaf_index_prefix=args.leaf_prefix,
            query=args.search,
            top_k_clusters=args.top_k_clusters,
            per_cluster_results=args.per_cluster,
            num_clusters=args.num_clusters
        )
        
        print(json.dumps(results, indent=2))
        
    else:
        parser.print_help()