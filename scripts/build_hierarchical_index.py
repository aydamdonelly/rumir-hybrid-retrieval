#!/usr/bin/env python3
"""
Build Hierarchical Index Script
Builds hierarchical lexical indexes for specified datasets.
"""

import sys
import os
import time
import argparse
import logging
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from retrieval.hierarchical_lexical_component import HierarchicalLexicalComponent

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def build_index_for_dataset(dataset_name, data_path, force_rebuild=False):
    """Build hierarchical index for a dataset"""
    
    logger.info(f"Starting hierarchical index build for {dataset_name}")
    logger.info(f"Data path: {data_path}")
    
    # Create component with optimized settings
    component = HierarchicalLexicalComponent(
        dataset_name=dataset_name,
        num_clusters=1000,      # Supervisor's recommendation
        top_k_clusters=40,      # Good default for search
        per_cluster_results=10  # Results per cluster
    )
    
    # Get component info
    info = component.get_component_info()
    logger.info(f"Component configuration:")
    logger.info(f"  - Clusters: {info['num_clusters']}")
    logger.info(f"  - Max chunks: {info['max_chunks']:,}")
    logger.info(f"  - Commit batch: {info['commit_batch']:,}")
    logger.info(f"  - Index path: {info['index_base_path']}")
    
    # Build the index
    logger.info("Building hierarchical index (this may take 1-2 hours for MS MARCO)...")
    start_time = time.time()
    
    try:
        success = component.build_index(data_path, force_rebuild=force_rebuild)
        
        build_time = time.time() - start_time
        
        if success:
            logger.info(f"✅ Index built successfully in {build_time:.1f} seconds ({build_time/60:.1f} minutes)")
            
            # Get final index info
            final_info = component.get_component_info()
            logger.info(f"Index statistics:")
            logger.info(f"  - Existing clusters: {final_info.get('existing_clusters', 'Unknown')}")
            logger.info(f"  - Root index exists: {final_info.get('root_index_exists', False)}")
            
            return True
        else:
            logger.error(f"❌ Index build failed after {build_time:.1f} seconds")
            return False
            
    except Exception as e:
        build_time = time.time() - start_time
        logger.error(f"❌ Exception during index build after {build_time:.1f} seconds: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Build hierarchical lexical indexes")
    parser.add_argument("dataset", help="Dataset name (e.g., msmarco)")
    parser.add_argument("data_path", help="Path to parquet data directory")
    parser.add_argument("--force", action="store_true", 
                       help="Force rebuild even if index exists")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging (shows detailed progress during indexing)")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Validate paths
    if not os.path.exists(args.data_path):
        logger.error(f"Data path does not exist: {args.data_path}")
        sys.exit(1)
    
    # Check if it's a single parquet file or directory
    data_path = Path(args.data_path)
    
    if data_path.is_file() and data_path.suffix == '.parquet':
        # Single parquet file - create a temporary directory structure
        import tempfile
        import shutil
        
        logger.info(f"Single parquet file detected: {data_path}")
        temp_dir = tempfile.mkdtemp(prefix="hierarchical_")
        temp_file = os.path.join(temp_dir, "chunk_0.parquet")
        shutil.copy2(data_path, temp_file)
        
        logger.info(f"Copied to temporary directory: {temp_dir}")
        args.data_path = temp_dir
        parquet_files = [temp_file]
        
    elif data_path.is_dir():
        # Directory with parquet files
        parquet_files = list(data_path.glob("*.parquet"))
        if not parquet_files:
            logger.error(f"No parquet files found in directory {args.data_path}")
            sys.exit(1)
    else:
        logger.error(f"Data path must be either a parquet file or directory: {args.data_path}")
        sys.exit(1)
    
    logger.info(f"Found {len(parquet_files)} parquet files")
    
    # Build the index
    success = build_index_for_dataset(
        dataset_name=args.dataset,
        data_path=args.data_path,
        force_rebuild=args.force
    )
    
    if success:
        logger.info("🎉 Hierarchical index building completed successfully!")
        logger.info("You can now run evaluations and comparisons.")
        sys.exit(0)
    else:
        logger.error("💥 Hierarchical index building failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()