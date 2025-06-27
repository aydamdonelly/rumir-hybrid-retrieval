#!/usr/bin/env python3
"""
Index Building Script for RUMIR Project

Builds BM25 (LanceDB/Tantivy) and FAISS indices from processed datasets.

Usage:
    python scripts/build_indices.py --dataset trec-covid --all-types
    python scripts/build_indices.py --dataset trec-covid --bm25-only
    python scripts/build_indices.py --dataset trec-covid --faiss-only
"""

import argparse
import sys
from pathlib import Path
import time

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR
from src.indexing import BM25Indexer, FAISSIndexer
from src.utils import setup_logging, load_data

def main():
    parser = argparse.ArgumentParser(description="Build indices for RUMIR datasets")
    parser.add_argument("--dataset", required=True,
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset to build indices for")
    parser.add_argument("--all-types", action="store_true",
                       help="Build all index types (BM25 default, BM25 custom, FAISS)")
    parser.add_argument("--bm25-only", action="store_true",
                       help="Build only BM25 indices")
    parser.add_argument("--faiss-only", action="store_true",
                       help="Build only FAISS index")
    parser.add_argument("--custom-analyzer", action="store_true",
                       help="Include custom BM25 analyzer")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    # Determine what to build
    if args.all_types:
        build_bm25_default = True
        build_bm25_custom = True
        build_faiss = True
    elif args.bm25_only:
        build_bm25_default = True
        build_bm25_custom = args.custom_analyzer
        build_faiss = False
    elif args.faiss_only:
        build_bm25_default = False
        build_bm25_custom = False
        build_faiss = True
    else:
        # Default: build BM25 default and FAISS
        build_bm25_default = True
        build_bm25_custom = args.custom_analyzer
        build_faiss = True
    
    dataset_name = args.dataset
    print(f"Building indices for dataset: {dataset_name}")
    print(f"BM25 Default: {build_bm25_default}")
    print(f"BM25 Custom: {build_bm25_custom}")
    print(f"FAISS: {build_faiss}")
    
    # Check if processed data exists
    dataset_dir = RESULTS_DIR / dataset_name
    if not dataset_dir.exists():
        print(f"❌ Dataset directory not found: {dataset_dir}")
        print(f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}")
        return
    
    # Load processed data
    try:
        print("\n📂 Loading processed data...")
        
        chunks_file = dataset_dir / "chunks.pkl"
        if not chunks_file.exists():
            print(f"❌ Chunks file not found: {chunks_file}")
            return
        chunks = load_data(chunks_file)
        print(f"✅ Loaded {len(chunks)} chunks")
        
        # Load embeddings if building FAISS index
        embeddings = None
        if build_faiss:
            embeddings_file = dataset_dir / "chunk_embeddings.pkl"
            if not embeddings_file.exists():
                print(f"❌ Embeddings file not found: {embeddings_file}")
                print(f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}")
                return
            embeddings = load_data(embeddings_file)
            print(f"✅ Loaded embeddings: {embeddings.shape}")
            
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return
    
    # Build indices
    results = {}
    
    # Build BM25 indices
    if build_bm25_default or build_bm25_custom:
        print(f"\n🔍 Building BM25 indices...")
        
        if build_bm25_default:
            try:
                print("Building BM25 Default index...")
                start_time = time.time()
                
                bm25_indexer = BM25Indexer(use_custom_analyzer=False)
                table_name = bm25_indexer.build_index(chunks, dataset_name)
                
                elapsed = time.time() - start_time
                print(f"✅ Built BM25 Default: {table_name} ({elapsed:.2f}s)")
                results["bm25_default"] = table_name
                
            except Exception as e:
                print(f"❌ Error building BM25 Default: {e}")
        
        if build_bm25_custom:
            try:
                print("Building BM25 Custom index...")
                start_time = time.time()
                
                bm25_custom_indexer = BM25Indexer(use_custom_analyzer=True)
                table_name = bm25_custom_indexer.build_index(chunks, dataset_name)
                
                elapsed = time.time() - start_time
                print(f"✅ Built BM25 Custom: {table_name} ({elapsed:.2f}s)")
                results["bm25_custom"] = table_name
                
            except Exception as e:
                print(f"❌ Error building BM25 Custom: {e}")
    
    # Build FAISS index
    if build_faiss:
        try:
            print(f"\n🚀 Building FAISS index...")
            start_time = time.time()
            
            faiss_indexer = FAISSIndexer()
            index_path = faiss_indexer.build_index(embeddings, chunks, dataset_name)
            
            elapsed = time.time() - start_time
            print(f"✅ Built FAISS index: {index_path} ({elapsed:.2f}s)")
            results["faiss"] = index_path
            
        except Exception as e:
            print(f"❌ Error building FAISS index: {e}")
    
    # Summary
    print(f"\n{'='*60}")
    print("INDEX BUILDING COMPLETE")
    print(f"{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"Chunks processed: {len(chunks)}")
    
    if results:
        print("\n✅ Successfully built:")
        for index_type, result in results.items():
            print(f"  - {index_type}: {result}")
    else:
        print("\n❌ No indices were built successfully")
    
    # Test indices
    print(f"\n🧪 Testing indices...")
    test_query = "covid vaccine effectiveness"
    
    # Test BM25 indices
    if "bm25_default" in results:
        try:
            bm25_indexer = BM25Indexer(use_custom_analyzer=False)
            bm25_results = bm25_indexer.search(test_query, results["bm25_default"], limit=3)
            print(f"✅ BM25 Default test: {len(bm25_results)} results")
        except Exception as e:
            print(f"❌ BM25 Default test failed: {e}")
    
    if "bm25_custom" in results:
        try:
            bm25_custom_indexer = BM25Indexer(use_custom_analyzer=True)
            bm25_custom_results = bm25_custom_indexer.search(test_query, results["bm25_custom"], limit=3)
            print(f"✅ BM25 Custom test: {len(bm25_custom_results)} results")
        except Exception as e:
            print(f"❌ BM25 Custom test failed: {e}")
    
    # Test FAISS index
    if "faiss" in results:
        try:
            # For FAISS test, we need a query embedding
            # This is just a simple test - in practice you'd embed the query properly
            faiss_indexer = FAISSIndexer()
            
            # Load a sample embedding as test query
            test_embedding = embeddings[0:1]  # Use first embedding as test
            distances, indices, chunks_retrieved = faiss_indexer.search(
                test_embedding, dataset_name, k=3
            )
            print(f"✅ FAISS test: {len(chunks_retrieved)} results")
        except Exception as e:
            print(f"❌ FAISS test failed: {e}")


if __name__ == "__main__":
    main() 