import argparse
import sys
from pathlib import Path
import time

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR
from src.indexing import BM25Indexer, LanceDBVectorIndexer
from src.utils import setup_logging, load_data

def main():
    parser = argparse.ArgumentParser(description="Build indices for RUMIR datasets")
    parser.add_argument("--datasets", nargs="+", 
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset(s) to build indices for")
    parser.add_argument("--dataset", 
                       choices=list(ALL_DATASETS.keys()),
                       help="Single dataset (deprecated, use --datasets)")
    parser.add_argument("--bm25-only", action="store_true",
                       help="Build only BM25 index")
    parser.add_argument("--lancedb-only", action="store_true",
                       help="Build only LanceDB vector index")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    # Determine what to build
    if args.bm25_only:
        build_bm25 = True
        build_lancedb = False
    elif args.lancedb_only:
        build_bm25 = False
        build_lancedb = True
    else:
        # Default: build both
        build_bm25 = True
        build_lancedb = True
    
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
    print(f"LanceDB Vector: {build_lancedb}")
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
            
            # Try new format first, fallback to old format
            documents_file = dataset_dir / "documents.pkl"
            chunks_file = dataset_dir / "chunks.pkl"
            
            if documents_file.exists():
                documents = load_data(documents_file)
                print(f"✅ Loaded {len(documents)} documents")
            elif chunks_file.exists():
                documents = load_data(chunks_file)  # Backward compatibility
                print(f"✅ Loaded {len(documents)} documents (from chunks file)")
            else:
                print(f"❌ No documents/chunks file found")
                failed_datasets.append(dataset_name)
                continue
            
            # Load embeddings if building LanceDB index
            embeddings = None
            if build_lancedb:
                # Try new format first, fallback to old format
                doc_embeddings_file = dataset_dir / "document_embeddings.pkl"
                chunk_embeddings_file = dataset_dir / "chunk_embeddings.pkl"
                
                if doc_embeddings_file.exists():
                    embeddings = load_data(doc_embeddings_file)
                    print(f"✅ Loaded embeddings: {embeddings.shape}")
                elif chunk_embeddings_file.exists():
                    embeddings = load_data(chunk_embeddings_file)  # Backward compatibility
                    print(f"✅ Loaded embeddings: {embeddings.shape} (from chunks file)")
                else:
                    print(f"❌ No embeddings file found")
                    print(f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}")
                    failed_datasets.append(dataset_name)
                    continue
                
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
                table_name = bm25_indexer.build_index(documents, dataset_name)
                
                elapsed = time.time() - start_time
                print(f"✅ Built BM25 index: {table_name} ({elapsed:.2f}s)")
                dataset_results["bm25"] = table_name
                
            except Exception as e:
                print(f"❌ Error building BM25 index for {dataset_name}: {e}")
        
        # Build LanceDB vector index
        if build_lancedb:
            try:
                print(f"\n🚀 Building LanceDB vector index...")
                vect_indexer = LanceDBVectorIndexer()
                start_time = time.time()
                table_name = vect_indexer.build_index(embeddings, documents, dataset_name)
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

        # Test LanceDB vector index
        if "lancedb_vector" in first_results:
            try:
                vect_indexer = LanceDBVectorIndexer()
                # Use the proper refresh method
                vect_indexer._refresh_connection()
                dataset_dir = RESULTS_DIR / first_dataset
                # Try new format first, fallback to old format
                doc_embeddings_file = dataset_dir / "document_embeddings.pkl"
                chunk_embeddings_file = dataset_dir / "chunk_embeddings.pkl"
                
                if doc_embeddings_file.exists():
                    embeddings = load_data(doc_embeddings_file)
                elif chunk_embeddings_file.exists():
                    embeddings = load_data(chunk_embeddings_file)
                else:
                    embeddings = None
                
                if embeddings is not None:
                    test_embedding = embeddings[0:1]
                    results = vect_indexer.search(test_embedding, first_dataset, k=3)
                    print(f"✅ LanceDB vector test: {len(results)} results")
            except Exception as e:
                print(f"❌ LanceDB vector test failed: {e}")
    else:
        print(f"\n⚠️ No indices to test")


if __name__ == "__main__":
    main()