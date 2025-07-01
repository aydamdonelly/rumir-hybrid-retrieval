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

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR
from src.data import BEIRDataLoader, TextChunker
from src.embeddings import GraniteEmbedder
from src.utils import setup_logging, save_data, print_dataset_stats, chunks_to_dataframe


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
    
    # Process each dataset
    for dataset_name in datasets_to_process:
        print(f"\n{'='*60}")
        print(f"PROCESSING DATASET: {dataset_name.upper()}")
        print(f"{'='*60}")
        
        try:
            # 1. Load dataset
            print("Step 1: Loading BEIR dataset...")
            corpus, queries, qrels = loader.load_dataset(dataset_name)
            
            # 2. Process documents (chunk only when necessary)
            print("Step 2: Processing documents (chunking only when necessary for >512 tokens)...")
            chunks = chunker.chunk_corpus(corpus)
            chunk_stats = chunker.get_chunk_stats(chunks)
            
            print(f"Chunking statistics:")
            print(f"  - Documents requiring chunking: {chunk_stats.get('chunked_vs_total', 'N/A')}")
            print(f"  - Chunking rate: {chunk_stats.get('chunking_rate', 0):.1f}%")
            
            # Print statistics
            print_dataset_stats(dataset_name, corpus, queries, qrels, chunks)
            
            # 3. Generate embeddings (if requested)
            if args.embed:
                print("Step 3: Generating embeddings...")
                
                # Embed chunks
                cache_key = f"{dataset_name}_chunks_{chunker.chunk_size}_{chunker.overlap}"
                chunk_embeddings = embedder.embed_chunks(chunks, cache_key=cache_key)
                
                # Embed queries
                query_cache_key = f"{dataset_name}_queries"
                query_embeddings = embedder.embed_queries(queries, cache_key=query_cache_key)
                
                print(f"Generated chunk embeddings: {chunk_embeddings.shape}")
                print(f"Generated query embeddings: {len(query_embeddings)} queries")
            else:
                chunk_embeddings = None
                query_embeddings = None
            
            # 4. Save processed data
            print("Step 4: Saving processed data...")
            
            # Create dataset directory
            dataset_dir = RESULTS_DIR / dataset_name
            dataset_dir.mkdir(exist_ok=True)
            
            # Save chunks as both pickle and parquet
            chunks_df = chunks_to_dataframe(chunks)
            save_data(chunks, dataset_dir / "chunks.pkl", format="pickle")
            save_data(chunks_df, dataset_dir / "chunks.parquet", format="parquet")
            
            # Save original BEIR data
            save_data(corpus, dataset_dir / "corpus.pkl", format="pickle")
            save_data(queries, dataset_dir / "queries.pkl", format="pickle")
            save_data(qrels, dataset_dir / "qrels.pkl", format="pickle")
            
            # Save embeddings if generated
            if args.embed:
                save_data(chunk_embeddings, dataset_dir / "chunk_embeddings.pkl", format="pickle")
                save_data(query_embeddings, dataset_dir / "query_embeddings.pkl", format="pickle")
            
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
                    "generated": args.embed,
                    "embedding_dim": embedder.get_embedding_dim() if args.embed else None,
                    "chunk_embeddings_shape": chunk_embeddings.shape if args.embed else None,
                    "num_query_embeddings": len(query_embeddings) if args.embed else None
                }
            }
            save_data(stats, dataset_dir / "stats.json", format="json")
            
            print(f"✅ Successfully processed {dataset_name}")
            print(f"   Saved to: {dataset_dir}")
            
        except Exception as e:
            print(f"❌ Error processing {dataset_name}: {e}")
            continue
    
    print(f"\n{'='*60}")
    print("DATASET PREPARATION COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main() 