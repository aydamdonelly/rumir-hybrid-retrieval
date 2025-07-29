#!/usr/bin/env python3
"""
Index Building Script for RUMIR Project

Builds BM25 (LanceDB/Tantivy) and FAISS indices from processed datasets.
Default: Builds BM25 + IVFPQ indices (optimized for large-scale performance).

Usage:
    python scripts/build_indices.py --datasets trec-covid                    # BM25 + IVFPQ (default)
    python scripts/build_indices.py --datasets trec-covid nq scidocs         # Multiple datasets
    python scripts/build_indices.py --datasets trec-covid --all-types        # BM25 + FlatL2 + IVFPQ  
    python scripts/build_indices.py --datasets trec-covid --bm25-only        # BM25 only
    python scripts/build_indices.py --datasets trec-covid --faiss-only       # IVFPQ only
"""

import argparse
import sys
from pathlib import Path
import time

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR
from src.indexing import BM25Indexer, LanceDBVectorIndexer, HierarchicalBM25Indexer
from src.utils import setup_logging, load_data

def main():
    parser = argparse.ArgumentParser(description="Build indices for RUMIR datasets")
    parser.add_argument("--datasets", nargs="+", 
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset(s) to build indices for")
    parser.add_argument("--dataset", 
                       choices=list(ALL_DATASETS.keys()),
                       help="Single dataset (deprecated, use --datasets)")
    parser.add_argument("--all-types", action="store_true",
                       help="Build all index types (BM25, FAISS)")
    parser.add_argument("--bm25-only", action="store_true",
                       help="Build only BM25 index")
    parser.add_argument("--faiss-only", action="store_true",
                       help="Build only FAISS index")
    parser.add_argument("--no-faiss", action="store_true",
                       help="Skip FAISS indices entirely (BM25 and/or LanceDB only)")
    parser.add_argument("--faiss-index-types", nargs="+", 
                       choices=["FlatL2", "IVFPQ"],
                       default=["FlatL2"],
                       help="FAISS index types to build (default: IVFPQ only)")
    parser.add_argument("--faiss-all-types", action="store_true",
                       help="Build all FAISS index types (FlatL2 and IVFPQ)")
    parser.add_argument("--lancedb-semantic", action="store_true",
                       help="Build LanceDB vector index for semantic retrieval (dense embeddings)")
    parser.add_argument("--lancedb-only", action="store_true",
                       help="Use LanceDB for all indices (BM25 + semantic), no FAISS")
    parser.add_argument("--hierarchical-bm25", action="store_true",
                       help="Build hierarchical BM25 index")
    parser.add_argument("--hierarchical-only", action="store_true",
                       help="Build only hierarchical BM25 index")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    # Determine what to build
    if args.hierarchical_only:
        # Hierarchical BM25 only
        build_bm25 = False
        build_faiss = False
        build_lancedb = False
        build_hierarchical_bm25 = True
    elif args.lancedb_only:
        # LanceDB-only mode: BM25 + LanceDB semantic, no FAISS
        build_bm25 = True
        build_faiss = False
        build_lancedb = True
        build_hierarchical_bm25 = args.hierarchical_bm25
    elif args.no_faiss:
        build_faiss = False
        build_bm25 = not args.faiss_only  # bm25 unless user explicitly asked faiss-only
        build_lancedb = args.lancedb_semantic
        build_hierarchical_bm25 = args.hierarchical_bm25
    elif args.all_types:
        build_bm25 = True
        build_faiss = True
        build_lancedb = args.lancedb_semantic
        build_hierarchical_bm25 = args.hierarchical_bm25
    elif args.bm25_only:
        build_bm25 = True
        build_faiss = False
        build_lancedb = False
        build_hierarchical_bm25 = args.hierarchical_bm25
    elif args.faiss_only:
        build_bm25 = False
        build_faiss = True
        build_lancedb = False
        build_hierarchical_bm25 = args.hierarchical_bm25
    else:
        # Default: build BM25 and IVFPQ only (optimized for large-scale)
        build_bm25 = True
        build_faiss = not args.no_faiss
        build_lancedb = args.lancedb_semantic
        build_hierarchical_bm25 = args.hierarchical_bm25
    
    # Determine FAISS index types
    if args.faiss_all_types:
        faiss_index_types = ["FlatL2", "IVFPQ"]
    elif args.faiss_index_types != ["FlatL2"]:  # User explicitly specified types
        faiss_index_types = args.faiss_index_types
    else:
        # Default case: build only IVFPQ (better for large-scale performance)
        faiss_index_types = ["IVFPQ"]
    
    # Handle both --dataset and --datasets for backward compatibility
    if args.datasets:
        dataset_names = args.datasets
    elif args.dataset:
        dataset_names = [args.dataset]
        print("⚠️  Note: --dataset is deprecated, use --datasets instead")
    else:
        print("❌ Error: Please specify dataset(s) with --datasets")
        print("Example: python scripts/build_indices.py --datasets trec-covid nq")
        return
    print(f"Building indices for dataset(s): {', '.join(dataset_names)}")
    print(f"BM25 (Enhanced): {build_bm25}")
    print(f"FAISS: {build_faiss}")
    print(f"LanceDB Semantic: {build_lancedb}")
    print(f"Hierarchical BM25: {build_hierarchical_bm25}")
    if build_faiss:
        print(f"FAISS index types: {faiss_index_types}")
        if faiss_index_types == ["IVFPQ"]:
            print(f"Note: Building IVFPQ only (optimized for large-scale performance)")
    print(f"Note: Using conditional chunking (only when >512 tokens)")
    print(f"{'='*60}")
    
    # Process each dataset
    overall_results = {}
    failed_datasets = []
    
    for dataset_name in dataset_names:
        print(f"\n🔄 PROCESSING DATASET: {dataset_name.upper()}")
        print(f"{'='*60}")
        
        # Check if processed data exists
        dataset_dir = RESULTS_DIR / dataset_name
        if not dataset_dir.exists():
            print(f"❌ Dataset directory not found: {dataset_dir}")
            print(f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}")
            failed_datasets.append(dataset_name)
            continue
    
        # Load processed data
        try:
            print("\n📂 Loading processed data...")
            
            chunks_file = dataset_dir / "chunks.pkl"
            if not chunks_file.exists():
                print(f"❌ Chunks file not found: {chunks_file}")
                failed_datasets.append(dataset_name)
                continue
            chunks = load_data(chunks_file)
            print(f"✅ Loaded {len(chunks)} chunks")
            
            # Load embeddings if building FAISS or LanceDB index
            embeddings = None
            if build_faiss or build_lancedb:
                embeddings_file = dataset_dir / "chunk_embeddings.pkl"
                if not embeddings_file.exists():
                    print(f"❌ Embeddings file not found: {embeddings_file}")
                    print(f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}")
                    failed_datasets.append(dataset_name)
                    continue
                embeddings = load_data(embeddings_file)
                print(f"✅ Loaded embeddings: {embeddings.shape}")
                
        except Exception as e:
            print(f"❌ Error loading data for {dataset_name}: {e}")
            failed_datasets.append(dataset_name)
            continue
    
        # Build indices for this dataset
        dataset_results = {}
        
        # Build BM25 index
        if build_bm25:
            print(f"\n🔍 Building BM25 index (enhanced analyzer)...")
            
            try:
                start_time = time.time()
                
                bm25_indexer = BM25Indexer()
                table_name = bm25_indexer.build_index(chunks, dataset_name)
                
                elapsed = time.time() - start_time
                print(f"✅ Built BM25 index: {table_name} ({elapsed:.2f}s)")
                dataset_results["bm25"] = table_name
                
            except Exception as e:
                print(f"❌ Error building BM25 index for {dataset_name}: {e}")
        
        # Build Hierarchical BM25 index
        if build_hierarchical_bm25:
            print(f"\n🔍 Building Hierarchical BM25 index...")
            
            try:
                start_time = time.time()
                
                hierarchical_indexer = HierarchicalBM25Indexer(dataset_name=dataset_name)
                index_info = hierarchical_indexer.build_index(chunks, dataset_name)
                
                elapsed = time.time() - start_time
                print(f"✅ Built Hierarchical BM25 index: {index_info['index_base_path']} ({elapsed:.2f}s)")
                print(f"   Clusters: {index_info['num_clusters']}, Chunks: {index_info['num_chunks']}")
                dataset_results["hierarchical_bm25"] = index_info["index_base_path"]
                
            except Exception as e:
                print(f"❌ Error building Hierarchical BM25 index for {dataset_name}: {e}")
        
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
                    dataset_results[f"faiss_{index_type}"] = index_path
                    
                except Exception as e:
                    print(f"❌ Error building FAISS {index_type} index for {dataset_name}: {e}")
        
        # Build LanceDB vector index
        if build_lancedb:
            try:
                print(f"\n🚀 Building LanceDB vector index...")
                from src.indexing import LanceDBVectorIndexer
                vect_indexer = LanceDBVectorIndexer()
                start_time = time.time()
                table_name = vect_indexer.build_index(embeddings, chunks, dataset_name)
                elapsed = time.time() - start_time
                print(f"✅ Built LanceDB vector index: {table_name} ({elapsed:.2f}s)")
                dataset_results["lancedb_vector"] = table_name
            except Exception as e:
                print(f"❌ Error building LanceDB vector index for {dataset_name}: {e}")
        
        # Store results for this dataset
        if dataset_results:
            overall_results[dataset_name] = dataset_results
            print(f"\n✅ Completed {dataset_name}: {len(dataset_results)} indices built")
        else:
            print(f"\n❌ Failed to build any indices for {dataset_name}")
            failed_datasets.append(dataset_name)
    
    # Overall Summary
    print(f"\n{'='*80}")
    print("INDEX BUILDING COMPLETE")
    print(f"{'='*80}")
    print(f"Processed datasets: {len(dataset_names)}")
    print(f"Successful: {len(overall_results)}")
    print(f"Failed: {len(failed_datasets)}")
    
    if overall_results:
        print("\n✅ Successfully built indices:")
        for dataset, results in overall_results.items():
            print(f"\n  📁 {dataset}:")
            for index_type, result in results.items():
                print(f"    - {index_type}: {result}")
    
    if failed_datasets:
        print(f"\n❌ Failed datasets: {', '.join(failed_datasets)}")
    
    if not overall_results:
        print("\n❌ No indices were built successfully for any dataset")
    
    # Test indices (using first successful dataset)
    if overall_results:
        first_dataset = list(overall_results.keys())[0]
        first_results = overall_results[first_dataset]
        
        print(f"\n🧪 Testing indices (using {first_dataset})...")
        test_query = "covid vaccine effectiveness"
        
        # Test BM25 index
        if "bm25" in first_results:
            try:
                bm25_indexer = BM25Indexer()
                # Use the proper refresh method
                bm25_indexer._refresh_connection()
                bm25_results = bm25_indexer.search(test_query, first_results["bm25"], limit=3)
                print(f"✅ BM25 test: {len(bm25_results)} results")
            except Exception as e:
                print(f"❌ BM25 test failed: {e}")
        
        # Test FAISS indices
        faiss_indices = [k for k in first_results.keys() if k.startswith("faiss_")]
        if faiss_indices:
            try:
                faiss_indexer = FAISSIndexer()
                
                for faiss_key in faiss_indices:
                    index_type = faiss_key.replace("faiss_", "")
                    try:
                        # Load a sample embedding for testing
                        dataset_dir = RESULTS_DIR / first_dataset
                        embeddings_file = dataset_dir / "chunk_embeddings.pkl"
                        if embeddings_file.exists():
                            embeddings = load_data(embeddings_file)
                            test_embedding = embeddings[0:1]  # Use first embedding as test
                            
                            distances, indices, chunks_retrieved = faiss_indexer.search(
                                test_embedding, first_dataset, k=3, index_type=index_type
                            )
                            print(f"✅ FAISS {index_type} test: {len(chunks_retrieved)} results")
                        else:
                            print(f"⚠️ FAISS {index_type} test skipped: no embeddings file")
                    except Exception as e:
                        print(f"❌ FAISS {index_type} test failed: {e}")
            except Exception as e:
                print(f"❌ FAISS test setup failed: {e}")

        # Test LanceDB semantic index
        if "lancedb_vector" in first_results:
            try:
                from src.indexing import LanceDBVectorIndexer
                vect_indexer = LanceDBVectorIndexer()
                # Use the proper refresh method
                vect_indexer._refresh_connection()
                dataset_dir = RESULTS_DIR / first_dataset
                embeddings_file = dataset_dir / "chunk_embeddings.pkl"
                if embeddings_file.exists():
                    embeddings = load_data(embeddings_file)
                    test_embedding = embeddings[0:1]
                    results = vect_indexer.search(test_embedding, first_dataset, k=3)
                    print(f"✅ LanceDB vector test: {len(results)} results")
            except Exception as e:
                print(f"❌ LanceDB vector test failed: {e}")
        
        # Test Hierarchical BM25 index
        if "hierarchical_bm25" in first_results:
            try:
                from src.retrieval import HierarchicalBM25Retriever
                hierarchical_retriever = HierarchicalBM25Retriever(dataset_name=first_dataset)
                hierarchical_results = hierarchical_retriever.search(test_query, top_k=3)
                print(f"✅ Hierarchical BM25 test: {len(hierarchical_results)} results")
            except Exception as e:
                print(f"❌ Hierarchical BM25 test failed: {e}")
    else:
        print(f"\n⚠️ No indices to test")


if __name__ == "__main__":
    main() 