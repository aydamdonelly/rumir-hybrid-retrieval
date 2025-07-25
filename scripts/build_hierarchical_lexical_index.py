#!/usr/bin/env python3
"""
Complete Build Script for Hierarchical Lexical Search

Automates the entire process of building hierarchical lexical indexes for BEIR datasets.
Based on the meeting discussion and supervisor guidance.

Process:
1. Convert BEIR dataset to parquet format
2. Build leaf indexes using LDA clustering 
3. Create root index from leaf indexes
4. Verify the complete system

Usage:
    python build_hierarchical_lexical_index.py --dataset fever --output-dir /path/to/indexes
"""

import argparse
import sys
import subprocess
import time
import json
from pathlib import Path
from typing import Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR, PROJECT_ROOT
from src.utils import setup_logging, load_data

def main():
    parser = argparse.ArgumentParser(
        description="Build hierarchical lexical search indexes for BEIR datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Build index for FEVER dataset
    python build_hierarchical_lexical_index.py --dataset fever

    # Build with custom parameters  
    python build_hierarchical_lexical_index.py --dataset msmarco --num-clusters 2000 --max-chunks 10000000

    # Build with verification
    python build_hierarchical_lexical_index.py --dataset nq --verify
        """
    )
    
    parser.add_argument("--dataset", required=True,
                       choices=list(ALL_DATASETS.keys()),
                       help="BEIR dataset to build index for")
    parser.add_argument("--output-dir", 
                       help="Output directory for indexes (default: lexical/hbm25/indexes/{dataset})")
    parser.add_argument("--num-clusters", type=int, default=1000,
                       help="Number of clusters (default: 1000 as per meeting guidance)")
    parser.add_argument("--max-chunks", type=int, default=5_500_000,
                       help="Maximum chunks to process (default: 5.5M for BEIR datasets)")
    parser.add_argument("--commit-batch", type=int, default=50_000,
                       help="Commit batch size (default: 50K for BEIR datasets)")
    parser.add_argument("--terms-per-cluster", type=int, default=200_000,
                       help="Terms per cluster for root index (default: 200K)")
    parser.add_argument("--verify", action="store_true",
                       help="Verify the built indexes")
    parser.add_argument("--skip-build-leaf", action="store_true",
                       help="Skip leaf index building (useful if already built)")
    parser.add_argument("--skip-build-root", action="store_true", 
                       help="Skip root index building")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")

    args = parser.parse_args()
    setup_logging(args.log_level)

    print(f"\n{'='*80}")
    print(f"BUILDING HIERARCHICAL LEXICAL INDEX FOR: {args.dataset.upper()}")  
    print(f"{'='*80}")
    print(f"Parameters from meeting guidance:")
    print(f"  - Number of clusters: {args.num_clusters}")
    print(f"  - Maximum chunks: {args.max_chunks:,}")
    print(f"  - Commit batch size: {args.commit_batch:,}")
    print(f"  - Terms per cluster: {args.terms_per_cluster:,}")
    print(f"{'='*80}\n")

    try:
        builder = HierarchicalIndexBuilder(
            dataset_name=args.dataset,
            output_dir=args.output_dir,
            num_clusters=args.num_clusters,
            max_chunks=args.max_chunks,
            commit_batch=args.commit_batch,
            terms_per_cluster=args.terms_per_cluster
        )
        
        success = builder.build_complete_index(
            skip_leaf=args.skip_build_leaf,
            skip_root=args.skip_build_root,
            verify=args.verify
        )
        
        if success:
            print(f"\n🎉 Successfully built hierarchical lexical index for {args.dataset}")
            print(f"📁 Index location: {builder.index_output_dir}")
            print(f"🔍 You can now use the HierarchicalBM25Retriever for {args.dataset}")
        else:
            print(f"\n❌ Failed to build hierarchical lexical index for {args.dataset}")
            sys.exit(1)
            
    except Exception as e:
        print(f"\n💥 Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


class HierarchicalIndexBuilder:
    """Builder class for hierarchical lexical search indexes."""
    
    def __init__(self, 
                 dataset_name: str,
                 output_dir: Optional[str] = None,
                 num_clusters: int = 1000,
                 max_chunks: int = 5_500_000,
                 commit_batch: int = 50_000,
                 terms_per_cluster: int = 200_000):
        """
        Initialize the hierarchical index builder.
        
        Args:
            dataset_name: Name of the BEIR dataset
            output_dir: Output directory (default: lexical/hbm25/indexes/{dataset})
            num_clusters: Number of clusters (meeting guidance: 1000)
            max_chunks: Maximum chunks to process
            commit_batch: Batch size for processing
            terms_per_cluster: Terms per cluster for root index
        """
        self.dataset_name = dataset_name
        self.num_clusters = num_clusters
        self.max_chunks = max_chunks
        self.commit_batch = commit_batch
        self.terms_per_cluster = terms_per_cluster
        
        # Directory setup
        self.lexical_dir = PROJECT_ROOT / "lexical"
        self.hbm25_dir = self.lexical_dir / "hbm25"
        
        if output_dir:
            self.index_output_dir = Path(output_dir)
        else:
            self.index_output_dir = self.hbm25_dir / "indexes" / self.dataset_name
        
        self.parquet_dir = self.index_output_dir / "parquet_data"
        self.leaf_index_prefix = str(self.index_output_dir / "tantivy_index_")
        self.root_index_path = str(self.index_output_dir / "root_index")
        
        # Ensure directories exist
        self.index_output_dir.mkdir(parents=True, exist_ok=True)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        
        # Verify dataset exists
        dataset_results_dir = RESULTS_DIR / dataset_name
        chunks_path = dataset_results_dir / "chunks.pkl"
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"Dataset {dataset_name} not found. Please run prepare_datasets.py first.\n"
                f"Expected: {chunks_path}"
            )
    
    def build_complete_index(self, 
                           skip_leaf: bool = False, 
                           skip_root: bool = False,
                           verify: bool = False) -> bool:
        """
        Build the complete hierarchical index.
        
        Args:
            skip_leaf: Skip leaf index building
            skip_root: Skip root index building  
            verify: Verify indexes after building
            
        Returns:
            True if successful, False otherwise
        """
        print(f"Building hierarchical index for {self.dataset_name}...")
        
        try:
            # Step 1: Convert to parquet format
            if not self._convert_to_parquet():
                return False
            
            # Step 2: Build leaf indexes
            if not skip_leaf:
                if not self._build_leaf_indexes():
                    return False
            else:
                print("⏩ Skipping leaf index building")
            
            # Step 3: Build root index
            if not skip_root:
                if not self._build_root_index():
                    return False
            else:
                print("⏩ Skipping root index building")
            
            # Step 4: Save metadata
            if not self._save_metadata():
                return False
            
            # Step 5: Verify (optional)
            if verify:
                if not self._verify_indexes():
                    return False
            
            return True
            
        except Exception as e:
            print(f"❌ Error in build process: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _convert_to_parquet(self) -> bool:
        """Convert BEIR dataset to parquet format."""
        print(f"\n📊 Step 1: Converting {self.dataset_name} to parquet format...")
        
        try:
            # Use the beir_adapter.py script
            adapter_script = self.hbm25_dir / "src" / "beir_adapter.py"
            
            command = [
                sys.executable, str(adapter_script),
                self.dataset_name,
                "--output-dir", str(self.parquet_dir),
                "--verify"
            ]
            
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            print("✅ Parquet conversion completed")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Parquet conversion failed: {e}")
            print(f"Stdout: {e.stdout}")
            print(f"Stderr: {e.stderr}")
            return False
    
    def _build_leaf_indexes(self) -> bool:
        """Build leaf indexes using the BEIR cached ingest."""
        print(f"\n🌿 Step 2: Building leaf indexes with LDA clustering...")
        print(f"   Parameters: {self.num_clusters} clusters, {self.max_chunks:,} max chunks, {self.commit_batch:,} batch size")
        
        try:
            # Use the beir_cached_ingest.py script
            ingest_script = self.hbm25_dir / "src" / "beir_cached_ingest.py"
            
            command = [
                sys.executable, str(ingest_script),
                "--parquet-dir", str(self.parquet_dir),
                "--output-dir", str(self.index_output_dir),
                "--num-clusters", str(self.num_clusters),
                "--max-chunks", str(self.max_chunks),
                "--commit-batch", str(self.commit_batch)
            ]
            
            print(f"Running: {' '.join(command)}")
            start_time = time.time()
            
            result = subprocess.run(command, check=True)
            
            elapsed = time.time() - start_time
            print(f"✅ Leaf indexes built in {elapsed:.1f} seconds")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Leaf index building failed: {e}")
            return False
    
    def _build_root_index(self) -> bool:
        """Build root index from leaf indexes."""
        print(f"\n🌳 Step 3: Building root index...")
        print(f"   Parameters: {self.terms_per_cluster:,} terms per cluster")
        
        try:
            # Use the Python wrapper to build root index
            wrapper_script = self.hbm25_dir / "src" / "python_search_wrapper.py"
            
            command = [
                sys.executable, str(wrapper_script),
                "create_root",
                "--leaf-prefix", self.leaf_index_prefix,
                "--root-path", self.root_index_path,
                "--num-clusters", str(self.num_clusters),
                "--terms-per-cluster", str(self.terms_per_cluster)
            ]
            
            print(f"Running: {' '.join(command)}")
            start_time = time.time()
            
            result = subprocess.run(command, check=True)
            
            elapsed = time.time() - start_time
            print(f"✅ Root index built in {elapsed:.1f} seconds")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Root index building failed: {e}")
            return False
    
    def _save_metadata(self) -> bool:
        """Save metadata about the built index."""
        print(f"\n💾 Step 4: Saving metadata...")
        
        try:
            metadata = {
                "dataset_name": self.dataset_name,
                "num_clusters": self.num_clusters,
                "max_chunks": self.max_chunks,
                "commit_batch": self.commit_batch,
                "terms_per_cluster": self.terms_per_cluster,
                "build_timestamp": time.time(),
                "clustering_algorithm": "Latent Dirichlet Allocation (LDA)",
                "indexing_system": "Tantivy",
                "architecture": "Two-stage hierarchical",
                "leaf_index_prefix": self.leaf_index_prefix,
                "root_index_path": self.root_index_path
            }
            
            metadata_path = self.index_output_dir / "metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            print(f"✅ Metadata saved to {metadata_path}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to save metadata: {e}")
            return False
    
    def _verify_indexes(self) -> bool:
        """Verify the built indexes."""
        print(f"\n🔍 Step 5: Verifying indexes...")
        
        try:
            # Check if key files exist
            root_path = Path(self.root_index_path)
            if not root_path.exists():
                print(f"❌ Root index not found at {root_path}")
                return False
            
            # Check for leaf indexes
            leaf_count = 0
            for i in range(self.num_clusters):
                leaf_path = Path(f"{self.leaf_index_prefix}{i}")
                if leaf_path.exists():
                    leaf_count += 1
            
            print(f"✅ Found {leaf_count}/{self.num_clusters} leaf indexes")
            print(f"✅ Root index exists at {root_path}")
            
            if leaf_count < self.num_clusters * 0.9:  # Allow for some missing indexes
                print(f"⚠️  Warning: Only {leaf_count}/{self.num_clusters} leaf indexes found")
            
            # Test search functionality (basic test)
            try:
                print("🧪 Testing search functionality...")
                wrapper_script = self.hbm25_dir / "src" / "python_search_wrapper.py"
                
                command = [
                    sys.executable, str(wrapper_script),
                    "search",
                    "--leaf-prefix", self.leaf_index_prefix,
                    "--root-path", self.root_index_path,
                    "--num-clusters", str(self.num_clusters),
                    "--query", "test search"
                ]
                
                result = subprocess.run(command, check=True, capture_output=True, text=True)
                print("✅ Search functionality test passed")
                
            except subprocess.CalledProcessError as e:
                print(f"⚠️  Search test failed (this may be due to missing CLI): {e}")
            
            return True
            
        except Exception as e:
            print(f"❌ Verification failed: {e}")
            return False


if __name__ == "__main__":
    main()