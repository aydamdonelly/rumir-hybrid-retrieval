#!/usr/bin/env python3
"""
Index Building Script for RUMIR Project

Builds BM25 (LanceDB/Tantivy) and FAISS indices from processed datasets.
Default: Builds BM25 + IVFPQ indices (optimized for large-scale performance).

Usage:
    python scripts/build_indices.py --dataset trec-covid              # BM25 + IVFPQ (default)
    python scripts/build_indices.py --dataset trec-covid --all-types  # BM25 + FlatL2 + IVFPQ  
    python scripts/build_indices.py --dataset trec-covid --bm25-only  # BM25 only
    python scripts/build_indices.py --dataset trec-covid --faiss-only # IVFPQ only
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
                       help="Build all index types (BM25, FAISS)")
    parser.add_argument("--bm25-only", action="store_true",
                       help="Build only BM25 index")
    parser.add_argument("--faiss-only", action="store_true",
                       help="Build only FAISS index")
    parser.add_argument("--faiss-index-types", nargs="+", 
                       choices=["FlatL2", "IVFPQ"],
                       default=["FlatL2"],
                       help="FAISS index types to build (default: IVFPQ only)")
    parser.add_argument("--faiss-all-types", action="store_true",
                       help="Build all FAISS index types (FlatL2 and IVFPQ)")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    # Determine what to build
    if args.all_types:
        build_bm25 = True
        build_faiss = True
    elif args.bm25_only:
        build_bm25 = True
        build_faiss = False
    elif args.faiss_only:
        build_bm25 = False
        build_faiss = True
    else:
        # Default: build BM25 and IVFPQ only (optimized for large-scale)
        build_bm25 = True
        build_faiss = True
    
    # Determine FAISS index types
    if args.faiss_all_types:
        faiss_index_types = ["FlatL2", "IVFPQ"]
    elif args.faiss_index_types != ["FlatL2"]:  # User explicitly specified types
        faiss_index_types = args.faiss_index_types
    else:
        # Default case: build only IVFPQ (better for large-scale performance)
        faiss_index_types = ["IVFPQ"]
    
    dataset_name = args.dataset
    print(f"Building indices for dataset: {dataset_name}")
    print(f"BM25 (Enhanced): {build_bm25}")
    print(f"FAISS: {build_faiss}")
    if build_faiss:
        print(f"FAISS index types: {faiss_index_types}")
        if faiss_index_types == ["IVFPQ"]:
            print(f"Note: Building IVFPQ only (optimized for large-scale performance)")
    print(f"Note: Using conditional chunking (only when >512 tokens)")
    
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
    
    # Build BM25 index
    if build_bm25:
        print(f"\n🔍 Building BM25 index (enhanced analyzer)...")
        
        try:
            start_time = time.time()
            
            bm25_indexer = BM25Indexer()
            table_name = bm25_indexer.build_index(chunks, dataset_name)
            
            elapsed = time.time() - start_time
            print(f"✅ Built BM25 index: {table_name} ({elapsed:.2f}s)")
            results["bm25"] = table_name
            
        except Exception as e:
            print(f"❌ Error building BM25 index: {e}")
    
    # Build FAISS indices
    if build_faiss:
        faiss_indexer = FAISSIndexer()
        
        for index_type in faiss_index_types:
            try:
                print(f"\n🚀 Building FAISS {index_type} index...")
                start_time = time.time()
                
                index_path = faiss_indexer.build_index(embeddings, chunks, dataset_name, index_type=index_type)
                
                elapsed = time.time() - start_time
                print(f"✅ Built FAISS {index_type} index: {index_path} ({elapsed:.2f}s)")
                results[f"faiss_{index_type}"] = index_path
                
            except Exception as e:
                print(f"❌ Error building FAISS {index_type} index: {e}")
    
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
    
    # Test BM25 index
    if "bm25" in results:
        try:
            bm25_indexer = BM25Indexer()
            bm25_results = bm25_indexer.search(test_query, results["bm25"], limit=3)
            print(f"✅ BM25 test: {len(bm25_results)} results")
        except Exception as e:
            print(f"❌ BM25 test failed: {e}")
    
    # Test FAISS indices
    if build_faiss:
        try:
            # For FAISS test, we need a query embedding
            # This is just a simple test - in practice you'd embed the query properly
            faiss_indexer = FAISSIndexer()
            
            # Load a sample embedding as test query
            test_embedding = embeddings[0:1]  # Use first embedding as test
            
            for index_type in faiss_index_types:
                if f"faiss_{index_type}" in results:
                    try:
                        distances, indices, chunks_retrieved = faiss_indexer.search(
                            test_embedding, dataset_name, k=3, index_type=index_type
                        )
                        print(f"✅ FAISS {index_type} test: {len(chunks_retrieved)} results")
                    except Exception as e:
                        print(f"❌ FAISS {index_type} test failed: {e}")
        except Exception as e:
            print(f"❌ FAISS test failed: {e}")


if __name__ == "__main__":
    main() 