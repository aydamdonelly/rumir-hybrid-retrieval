#!/usr/bin/env python3
"""
Prepare MS MARCO data for hierarchical indexing
Converts raw MS MARCO data to chunked parquet format.
"""

import sys
import os
import pandas as pd
import pyarrow.parquet as pq
import argparse
import logging
from pathlib import Path

# Add the src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from beir.datasets.data_loader import GenericDataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def prepare_msmarco_chunks(input_path: str, output_path: str, chunks_per_file: int = 100000):
    """
    Convert MS MARCO corpus to chunked parquet files.
    
    Args:
        input_path: Path to MS MARCO dataset (BEIR format)
        output_path: Output directory for parquet chunks
        chunks_per_file: Number of chunks per parquet file
    """
    
    logger.info(f"Loading MS MARCO corpus from {input_path}")
    
    # Load the corpus using BEIR
    corpus, queries, qrels = GenericDataLoader(data_folder=input_path).load(split="test")
    
    logger.info(f"Loaded {len(corpus)} documents")
    
    # Create output directory
    os.makedirs(output_path, exist_ok=True)
    
    # Convert corpus to list of chunks
    chunks_data = []
    for doc_id, doc_data in corpus.items():
        # Get text content (title + text)
        title = doc_data.get("title", "")
        text = doc_data.get("text", "")
        full_text = f"{title} {text}".strip()
        
        chunks_data.append({
            "chunk": full_text,
            "doc_id": doc_id,
            "title": title
        })
    
    logger.info(f"Created {len(chunks_data)} chunks")
    
    # Save chunks to parquet files
    file_count = 0
    for i in range(0, len(chunks_data), chunks_per_file):
        chunk_batch = chunks_data[i:i + chunks_per_file]
        
        df = pd.DataFrame(chunk_batch)
        output_file = os.path.join(output_path, f"chunk_{file_count}.parquet")
        
        df.to_parquet(output_file, index=False)
        logger.info(f"Saved {len(chunk_batch)} chunks to {output_file}")
        
        file_count += 1
    
    logger.info(f"✅ Created {file_count} parquet files in {output_path}")
    logger.info(f"Total chunks: {len(chunks_data)}")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Prepare MS MARCO data for hierarchical indexing")
    parser.add_argument("input_path", help="Path to MS MARCO dataset (BEIR format)")
    parser.add_argument("output_path", help="Output directory for parquet chunks")
    parser.add_argument("--chunks-per-file", type=int, default=100000,
                       help="Number of chunks per parquet file (default: 100000)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_path):
        logger.error(f"Input path does not exist: {args.input_path}")
        sys.exit(1)
    
    try:
        output_path = prepare_msmarco_chunks(
            input_path=args.input_path,
            output_path=args.output_path,
            chunks_per_file=args.chunks_per_file
        )
        
        logger.info(f"🎉 MS MARCO chunks prepared successfully!")
        logger.info(f"Next step: python scripts/build_hierarchical_index.py msmarco {output_path}")
        
    except Exception as e:
        logger.error(f"💥 Failed to prepare chunks: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()