#!/usr/bin/env python3
"""
Dataset Preparation Script for RUMIR Project

This script handles the complete dataset preparation pipeline:
1. Load BEIR datasets
2. Chunk documents
3. Generate embeddings
4. Save processed data

Usage:
    python scripts/prepare_datasets.py --datasets scidocs fiqa --embed
    python scripts/prepare_datasets.py --all --no-embed  # Skip embedding
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR
from src.data import BEIRDataLoader, TextChunker
from src.embeddings import GraniteEmbedder
from src.utils import setup_logging, save_data, print_dataset_stats, chunks_to_dataframe
from src.utils.error_handling import (
    ErrorReporter, ErrorCategory, FatalError, CriticalError, RecoverableError,
    handle_errors, safe_operation
)
from src.utils.error_recovery import ErrorRecoveryContext


class DatasetProcessingError(Exception):
    """Custom exception for dataset processing errors"""
    pass


def process_single_dataset(dataset_name: str, 
                          loader: BEIRDataLoader,
                          chunker: TextChunker,
                          embedder: Optional[GraniteEmbedder],
                          embed_flag: bool) -> Dict[str, Any]:
    """
    Process a single dataset with proper error handling.
    
    Args:
        dataset_name: Name of the dataset to process
        loader: Dataset loader instance
        chunker: Text chunker instance
        embedder: Embedding model instance (optional)
        embed_flag: Whether to generate embeddings
        
    Returns:
        Dictionary with processing results
        
    Raises:
        FatalError: For unrecoverable errors
        CriticalError: For major errors that should stop processing
        RecoverableError: For errors that can be recovered from
    """
    reporter = ErrorReporter(f"DatasetProcessor-{dataset_name}")
    
    try:
        print(f"\n{'='*60}")
        print(f"PROCESSING DATASET: {dataset_name.upper()}")
        print(f"{'='*60}")
        
        # Step 1: Load dataset with error handling
        print("Step 1: Loading BEIR dataset...")
        with ErrorRecoveryContext("load_dataset", f"DatasetLoader-{dataset_name}", ErrorCategory.DATA_LOADING):
            # Use dev split for MSMARCO (has more queries than test), test split for others
            split = "dev" if dataset_name == "msmarco" else "test"
            print(f"Using '{split}' split for {dataset_name}")
            corpus, queries, qrels = loader.load_dataset(dataset_name, split=split)
        
        if not corpus or not queries:
            raise CriticalError(
                f"Dataset {dataset_name} loaded but is empty (corpus: {len(corpus)}, queries: {len(queries)})",
                ErrorCategory.DATA_LOADING
            )
        
        # Step 2: Process documents with error handling
        print("Step 2: Processing documents (chunking only when necessary for >512 tokens)...")
        with ErrorRecoveryContext("chunk_corpus", f"TextChunker-{dataset_name}", ErrorCategory.DATA_LOADING):
            chunks = chunker.chunk_corpus(corpus)
            chunk_stats = chunker.get_chunk_stats(chunks)
        
        if not chunks:
            raise CriticalError(
                f"Chunking failed for dataset {dataset_name} - no chunks generated",
                ErrorCategory.DATA_LOADING
            )
        
        print(f"Chunking statistics:")
        print(f"  - Documents requiring chunking: {chunk_stats.get('chunked_vs_total', 'N/A')}")
        print(f"  - Chunking rate: {chunk_stats.get('chunking_rate', 0):.1f}%")
        
        # Print statistics
        print_dataset_stats(dataset_name, corpus, queries, qrels, chunks)
        
        # Step 3: Generate embeddings (if requested)
        chunk_embeddings = None
        query_embeddings = None
        
        if embed_flag and embedder:
            print("Step 3: Generating embeddings...")
            
            # Embed chunks with error handling
            with ErrorRecoveryContext("embed_chunks", f"GraniteEmbedder-{dataset_name}", ErrorCategory.EMBEDDING, recovery_attempts=2):
                cache_key = f"{dataset_name}_chunks_{chunker.chunk_size}_{chunker.overlap}"
                chunk_embeddings = embedder.embed_chunks(chunks, cache_key=cache_key)
                
                if chunk_embeddings is None or len(chunk_embeddings) == 0:
                    raise RecoverableError(
                        f"Chunk embedding failed for dataset {dataset_name}",
                        ErrorCategory.EMBEDDING
                    )
            
            # Embed queries with error handling
            with ErrorRecoveryContext("embed_queries", f"GraniteEmbedder-{dataset_name}", ErrorCategory.EMBEDDING, recovery_attempts=2):
                query_cache_key = f"{dataset_name}_queries"
                query_embeddings = embedder.embed_queries(queries, cache_key=query_cache_key)
                
                if query_embeddings is None or len(query_embeddings) == 0:
                    raise RecoverableError(
                        f"Query embedding failed for dataset {dataset_name}",
                        ErrorCategory.EMBEDDING
                    )
            
            print(f"Generated chunk embeddings: {chunk_embeddings.shape}")
            print(f"Generated query embeddings: {len(query_embeddings)} queries")
        
        # Step 4: Save processed data with error handling
        print("Step 4: Saving processed data...")
        
        # Create dataset directory
        dataset_dir = RESULTS_DIR / dataset_name
        with ErrorRecoveryContext("create_directory", f"FileSystem-{dataset_name}", ErrorCategory.STORAGE):
            dataset_dir.mkdir(parents=True, exist_ok=True)
        
        # Save data with error handling
        save_operations = [
            ("chunks.pkl", chunks, "pickle"),
            ("chunks.parquet", chunks_to_dataframe(chunks), "parquet"),
            ("corpus.pkl", corpus, "pickle"),
            ("queries.pkl", queries, "pickle"),
            ("qrels.pkl", qrels, "pickle")
        ]
        
        if embed_flag and chunk_embeddings is not None and query_embeddings is not None:
            save_operations.extend([
                ("chunk_embeddings.pkl", chunk_embeddings, "pickle"),
                ("query_embeddings.pkl", query_embeddings, "pickle")
            ])
        
        for filename, data, format_type in save_operations:
            file_path = dataset_dir / filename
            with ErrorRecoveryContext(f"save_{filename}", f"FileSystem-{dataset_name}", ErrorCategory.STORAGE):
                save_data(data, file_path, format=format_type)
        
        # Save statistics
        stats = {
            "dataset_name": dataset_name,
            "beir_name": ALL_DATASETS[dataset_name],
            "corpus_stats": {
                "num_documents": len(corpus),
                "num_queries": len(queries),
                "num_qrels": len(qrels)
            },
            "chunk_stats": chunk_stats,
            "embedding_stats": {
                "generated": embed_flag,
                "embedding_dim": embedder.get_embedding_dim() if embed_flag and embedder else None,
                "chunk_embeddings_shape": chunk_embeddings.shape if embed_flag and chunk_embeddings is not None else None,
                "num_query_embeddings": len(query_embeddings) if embed_flag and query_embeddings is not None else None
            }
        }
        
        with ErrorRecoveryContext("save_stats", f"FileSystem-{dataset_name}", ErrorCategory.STORAGE):
            save_data(stats, dataset_dir / "stats.json", format="json")
        
        print(f"✅ Successfully processed {dataset_name}")
        print(f"   Saved to: {dataset_dir}")
        
        return {
            "status": "success",
            "dataset_name": dataset_name,
            "stats": stats,
            "error_summary": reporter.get_error_summary()
        }
        
    except FatalError as e:
        reporter.report_error(e, should_raise=False)
        print(f"💀 FATAL ERROR processing {dataset_name}: {e.message}")
        print("   Stopping all processing due to fatal error")
        raise  # Re-raise fatal errors to stop processing
        
    except CriticalError as e:
        reporter.report_error(e, should_raise=False)
        print(f"❌ CRITICAL ERROR processing {dataset_name}: {e.message}")
        print("   Skipping this dataset and continuing with others")
        return {
            "status": "critical_error",
            "dataset_name": dataset_name,
            "error": str(e),
            "error_summary": reporter.get_error_summary()
        }
        
    except RecoverableError as e:
        reporter.report_error(e, should_raise=False)
        print(f"⚠️ RECOVERABLE ERROR processing {dataset_name}: {e.message}")
        print("   Continuing with partial results")
        return {
            "status": "recoverable_error",
            "dataset_name": dataset_name,
            "error": str(e),
            "error_summary": reporter.get_error_summary()
        }
        
    except Exception as e:
        # Unexpected error - treat as critical
        error = CriticalError(
            f"Unexpected error processing {dataset_name}: {str(e)}",
            ErrorCategory.DATA_LOADING
        )
        reporter.report_error(error, should_raise=False)
        print(f"❌ UNEXPECTED ERROR processing {dataset_name}: {str(e)}")
        print("   Skipping this dataset and continuing with others")
        return {
            "status": "unexpected_error",
            "dataset_name": dataset_name,
            "error": str(e),
            "error_summary": reporter.get_error_summary()
        }


def main():
    parser = argparse.ArgumentParser(description="Prepare BEIR datasets for information retrieval")
    parser.add_argument("--datasets", nargs="+", 
                       choices=list(ALL_DATASETS.keys()),
                       help="Datasets to process")
    parser.add_argument("--all", action="store_true",
                       help="Process all configured datasets")
    parser.add_argument("--embed", action="store_true", default=True,
                       help="Generate embeddings (default: True)")
    parser.add_argument("--no-embed", action="store_true",
                       help="Skip embedding generation")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    parser.add_argument("--chunk-size", type=int, default=None,
                       help="Override chunk size (words)")
    parser.add_argument("--overlap", type=int, default=None,
                       help="Override chunk overlap (words)")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    # Determine datasets to process
    if args.all:
        datasets_to_process = list(ALL_DATASETS.keys())
    elif args.datasets:
        datasets_to_process = args.datasets
    else:
        print("Please specify datasets to process with --datasets or use --all")
        return
    
    # Override embedding flag
    if args.no_embed:
        args.embed = False
    
    print(f"Processing datasets: {datasets_to_process}")
    print(f"Generate embeddings: {args.embed}")
    
    # Initialize components
    loader = BEIRDataLoader()
    chunker = TextChunker(
        chunk_size=args.chunk_size,
        overlap=args.overlap
    )
    
    if args.embed:
        embedder = GraniteEmbedder()
        print(f"Embedding model: {embedder.model_name}")
        print(f"Embedding dimension: {embedder.get_embedding_dim()}")
    
    # Process each dataset with proper error handling
    results = []
    critical_errors = 0
    
    for dataset_name in datasets_to_process:
        try:
            result = process_single_dataset(
                dataset_name=dataset_name,
                loader=loader,
                chunker=chunker,
                embedder=embedder if args.embed else None,
                embed_flag=args.embed
            )
            results.append(result)
            
            if result["status"] == "critical_error":
                critical_errors += 1
                
        except FatalError as e:
            print(f"\n💀 FATAL ERROR: {e.message}")
            print("Stopping all processing due to fatal error.")
            results.append({
                "status": "fatal_error",
                "dataset_name": dataset_name,
                "error": str(e)
            })
            break  # Stop processing on fatal errors
            
        except KeyboardInterrupt:
            print("\n⚠️ Processing interrupted by user")
            results.append({
                "status": "interrupted",
                "dataset_name": dataset_name,
                "error": "User interrupted"
            })
            break
    
    # Print final summary
    print(f"\n{'='*60}")
    print("DATASET PREPARATION COMPLETE")
    print(f"{'='*60}")
    
    # Analyze results
    successful = sum(1 for r in results if r["status"] == "success")
    critical_errors = sum(1 for r in results if r["status"] == "critical_error")
    recoverable_errors = sum(1 for r in results if r["status"] == "recoverable_error")
    fatal_errors = sum(1 for r in results if r["status"] == "fatal_error")
    interrupted = sum(1 for r in results if r["status"] == "interrupted")
    
    print(f"Processing Summary:")
    print(f"  ✅ Successful: {successful}")
    print(f"  ⚠️ Recoverable errors: {recoverable_errors}")
    print(f"  ❌ Critical errors: {critical_errors}")
    print(f"  💀 Fatal errors: {fatal_errors}")
    print(f"  ⏹️ Interrupted: {interrupted}")
    print(f"  📊 Total processed: {len(results)}")
    
    if fatal_errors > 0:
        print(f"\n💀 Fatal errors occurred - some datasets may not have been processed.")
        return 1
    elif critical_errors > 0:
        print(f"\n⚠️ Critical errors occurred - some datasets failed but processing continued.")
        return 2 if critical_errors > successful else 0
    elif recoverable_errors > 0:
        print(f"\n⚠️ Some recoverable errors occurred but all datasets were processed.")
    else:
        print(f"\n🎉 All datasets processed successfully!")
    
    print(f"\nResults saved to: {RESULTS_DIR}")
    
    # Save processing summary
    summary_file = RESULTS_DIR / "processing_summary.json"
    with safe_operation("save_processing_summary", "DatasetProcessor", ErrorCategory.STORAGE):
        save_data({
            "total_datasets": len(datasets_to_process),
            "successful": successful,
            "critical_errors": critical_errors,
            "recoverable_errors": recoverable_errors,
            "fatal_errors": fatal_errors,
            "interrupted": interrupted,
            "results": results
        }, summary_file, format="json")
    
    return 0 if successful == len(datasets_to_process) else 1


if __name__ == "__main__":
    import sys
    sys.exit(main()) 