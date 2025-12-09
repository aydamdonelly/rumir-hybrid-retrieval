import argparse
import sys
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR
from src.data import BEIRDataLoader, TextTruncator
from src.embeddings import GraniteEmbedder
from src.utils import setup_logging, save_data, print_dataset_stats, chunks_to_dataframe
from src.utils.error_handling import (
    ErrorReporter, ErrorCategory, FatalError, CriticalError, RecoverableError,
    handle_errors, safe_operation
)
from src.utils.error_recovery import ErrorRecoveryContext


class DatasetProcessingError(Exception):
    pass


def process_single_dataset(dataset_name: str, 
                          loader: BEIRDataLoader,
                          truncator: TextTruncator,
                          embedder: Optional[GraniteEmbedder],
                          embed_flag: bool) -> Dict[str, Any]:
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
        print("Step 2: Processing documents (truncating when necessary for >512 tokens)...")
        with ErrorRecoveryContext("truncate_corpus", f"TextTruncator-{dataset_name}", ErrorCategory.DATA_LOADING):
            documents = truncator.truncate_corpus(corpus)
            truncation_stats = truncator.get_truncation_stats(documents)
        
        if not documents:
            raise CriticalError(
                f"Truncation failed for dataset {dataset_name} - no documents processed",
                ErrorCategory.DATA_LOADING
            )
        
        print(f"Truncation statistics:")
        print(f"  - Documents requiring truncation: {truncation_stats.get('truncated_vs_total', 'N/A')}")
        print(f"  - Truncation rate: {truncation_stats.get('truncation_rate', 0):.1f}%")
        
        # Print statistics
        print_dataset_stats(dataset_name, corpus, queries, qrels, documents)
        
        # Step 3: Generate embeddings (if requested)
        chunk_embeddings = None
        query_embeddings = None
        
        if embed_flag and embedder:
            print("Step 3: Generating embeddings...")
            
            # Embed documents with error handling
            with ErrorRecoveryContext("embed_documents", f"GraniteEmbedder-{dataset_name}", ErrorCategory.EMBEDDING, recovery_attempts=2):
                cache_key = f"{dataset_name}_documents_{truncator.max_tokens}"
                document_embeddings = embedder.embed_documents(documents, cache_key=cache_key)
                
                if document_embeddings is None or len(document_embeddings) == 0:
                    raise RecoverableError(
                        f"Document embedding failed for dataset {dataset_name}",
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
            
            print(f"Generated document embeddings: {document_embeddings.shape}")
            print(f"Generated query embeddings: {len(query_embeddings)} queries")
        
        # Step 4: Save processed data with error handling
        print("Step 4: Saving processed data...")
        
        # Create dataset directory
        dataset_dir = RESULTS_DIR / dataset_name
        with ErrorRecoveryContext("create_directory", f"FileSystem-{dataset_name}", ErrorCategory.STORAGE):
            dataset_dir.mkdir(parents=True, exist_ok=True)
        
        # Save data with error handling
        save_operations = [
            ("documents.pkl", documents, "pickle"),
            ("documents.parquet", chunks_to_dataframe(documents), "parquet"),  # Keep old name for compatibility
            ("corpus.pkl", corpus, "pickle"),
            ("queries.pkl", queries, "pickle"),
            ("qrels.pkl", qrels, "pickle")
        ]
        
        if embed_flag and document_embeddings is not None and query_embeddings is not None:
            save_operations.extend([
                ("document_embeddings.pkl", document_embeddings, "pickle"),
                ("chunk_embeddings.pkl", document_embeddings, "pickle"),  # Backward compatibility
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
            "truncation_stats": truncation_stats,
            "embedding_stats": {
                "generated": embed_flag,
                "embedding_dim": embedder.get_embedding_dim() if embed_flag and embedder else None,
                "document_embeddings_shape": document_embeddings.shape if embed_flag and document_embeddings is not None else None,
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
    truncator = TextTruncator(max_tokens=512)  # BEIR standard: 512 token cutoff
    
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
                truncator=truncator,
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