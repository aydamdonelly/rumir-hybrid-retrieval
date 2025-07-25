#!/usr/bin/env python3
"""
Simple standalone hierarchical index builder - no complex imports
"""

import os
import sys
import subprocess
import argparse
import logging
import tempfile
import shutil
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def build_hierarchical_index(dataset_name, parquet_path, verbose=False):
    """Build hierarchical index using the existing lexical code directly"""
    
    # Find the lexical directory
    script_dir = Path(__file__).parent
    lexical_dir = script_dir / "lexical" / "hbm25" / "src"
    
    if not lexical_dir.exists():
        logger.error(f"Lexical directory not found: {lexical_dir}")
        return False
    
    # Handle single parquet file vs directory
    data_path = Path(parquet_path)
    temp_dir = None
    
    if data_path.is_file() and data_path.suffix == '.parquet':
        logger.info(f"Single parquet file detected: {data_path}")
        temp_dir = tempfile.mkdtemp(prefix="hierarchical_")
        temp_file = os.path.join(temp_dir, "chunk_0.parquet")
        shutil.copy2(data_path, temp_file)
        logger.info(f"Copied to temporary directory: {temp_dir}")
        data_path = temp_dir
    elif not data_path.is_dir():
        logger.error(f"Data path must be parquet file or directory: {parquet_path}")
        return False
    
    # Set up paths
    index_base = f"/tmp/rumir_data/hierarchical_indexes/{dataset_name}"
    leaf_prefix = f"{index_base}/leaf_index_"
    root_path = f"{index_base}/root_index"
    
    # Create directories
    os.makedirs(index_base, exist_ok=True)
    
    # Configuration for MS MARCO (8.84M docs)
    config = {
        'LEAF_INDEX_PATH': leaf_prefix,
        'PARQUET_DIRECTORY': str(data_path),
        'NUM_CLUSTERS': '1000',
        'MAX_CHUNKS': '10000000',
        'COMMIT_BATCH': '1000000'
    }
    
    logger.info("Building hierarchical index with configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
    
    # Run the indexing
    logger.info("Starting leaf index building (this will take 1-2 hours)...")
    
    env = os.environ.copy()
    env.update(config)
    
    cached_ingest_script = lexical_dir / "cached_ingest.py"
    
    try:
        result = subprocess.run([
            sys.executable, str(cached_ingest_script)
        ], env=env, capture_output=True, text=True, cwd=str(lexical_dir))
        
        if result.returncode != 0:
            logger.error(f"Leaf index building failed: {result.stderr}")
            return False
        
        if verbose:
            logger.info("Leaf index output:")
            logger.info(result.stdout)
        
        logger.info("✅ Leaf indexes built successfully")
        
    except Exception as e:
        logger.error(f"Failed to run cached_ingest.py: {e}")
        return False
    
    # Build root index
    logger.info("Building root index...")
    
    try:
        # Import the search wrapper
        sys.path.insert(0, str(lexical_dir))
        from python_search_wrapper import create_root_index_standalone
        
        success = create_root_index_standalone(
            leaf_index_prefix=leaf_prefix,
            root_index_path=root_path,
            num_clusters=1000,
            per_cluster_terms=200000
        )
        
        if success:
            logger.info("✅ Root index built successfully")
        else:
            logger.error("❌ Root index building failed")
            return False
            
    except Exception as e:
        logger.error(f"Failed to build root index: {e}")
        return False
    
    # Clean up temp directory
    if temp_dir:
        shutil.rmtree(temp_dir)
        logger.info("Cleaned up temporary directory")
    
    logger.info(f"🎉 Hierarchical index completed for {dataset_name}")
    logger.info(f"Index location: {index_base}")
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Build hierarchical lexical index")
    parser.add_argument("dataset", help="Dataset name (e.g., msmarco)")
    parser.add_argument("parquet_path", help="Path to parquet file or directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if not os.path.exists(args.parquet_path):
        logger.error(f"Parquet path does not exist: {args.parquet_path}")
        sys.exit(1)
    
    success = build_hierarchical_index(args.dataset, args.parquet_path, args.verbose)
    
    if success:
        logger.info("✅ SUCCESS: Hierarchical index built")
        sys.exit(0)
    else:
        logger.error("❌ FAILED: Hierarchical index build failed")
        sys.exit(1)


if __name__ == "__main__":
    main()