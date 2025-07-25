#!/usr/bin/env python3
"""
BEIR Dataset Adapter for Hierarchical Lexical Search

Converts BEIR datasets to the parquet format expected by cached_ingest.py.
Based on the meeting discussion and existing code structure.
"""

import os
import sys
import argparse
import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Generator

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils import load_data

def convert_beir_to_parquet(dataset_name: str, output_dir: str) -> None:
    """
    Convert BEIR dataset chunks to parquet format expected by cached_ingest.py.
    
    Args:
        dataset_name: Name of the BEIR dataset (e.g., 'msmarco', 'fever')
        output_dir: Directory to save the parquet files
    """
    print(f"Converting BEIR dataset: {dataset_name}")
    
    # Load chunks from RUMIR processed data
    chunks_path = project_root / "results" / dataset_name / "chunks.pkl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks not found for {dataset_name}. Run prepare_datasets.py first.")
    
    chunks = load_data(chunks_path)
    print(f"Loaded {len(chunks)} chunks for {dataset_name}")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Convert to the format expected by cached_ingest.py
    # Based on read_chunks_from_parquet function, we need 'chunk' column
    chunk_data = []
    for chunk in chunks:
        chunk_data.append({
            'chunk': chunk['text'],
            # Store additional metadata that might be useful
            'chunk_id': chunk['chunk_id'],
            'doc_id': chunk['doc_id']
        })
    
    # Create DataFrame and save as parquet
    df = pd.DataFrame(chunk_data)
    
    # Split into multiple files if dataset is large (cached_ingest.py processes files sequentially)
    batch_size = 100000  # 100K chunks per file
    num_batches = (len(df) + batch_size - 1) // batch_size
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(df))
        batch_df = df.iloc[start_idx:end_idx]
        
        # Save as parquet file
        output_file = output_path / f"{dataset_name}_batch_{batch_idx:04d}.parquet"
        table = pa.table(batch_df)
        pq.write_table(table, output_file)
        
        print(f"Saved batch {batch_idx + 1}/{num_batches}: {len(batch_df)} chunks to {output_file}")
    
    # Create metadata file for the conversion
    metadata = {
        'dataset_name': dataset_name,
        'total_chunks': len(chunks),
        'num_files': num_batches,
        'chunks_per_file': batch_size
    }
    
    metadata_file = output_path / "conversion_metadata.json"
    import json
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Conversion complete. {len(chunks)} chunks saved to {num_batches} parquet files")
    print(f"📁 Output directory: {output_path}")
    print(f"📋 Metadata saved to: {metadata_file}")

def verify_parquet_files(parquet_dir: str) -> None:
    """Verify the created parquet files can be read by cached_ingest.py functions."""
    print(f"\nVerifying parquet files in {parquet_dir}")
    
    parquet_path = Path(parquet_dir)
    parquet_files = list(parquet_path.glob("*.parquet"))
    
    if not parquet_files:
        print("❌ No parquet files found")
        return
    
    total_chunks = 0
    for pq_file in parquet_files:
        try:
            table = pq.read_table(pq_file, columns=["chunk"])
            num_chunks = table.num_rows
            total_chunks += num_chunks
            print(f"✅ {pq_file.name}: {num_chunks} chunks")
            
            # Test reading first chunk
            if num_chunks > 0:
                first_chunk = table.column("chunk")[0].as_py()
                print(f"   Sample: {first_chunk[:100]}...")
                
        except Exception as e:
            print(f"❌ Error reading {pq_file.name}: {e}")
    
    print(f"✅ Total verified chunks: {total_chunks}")

def main():
    parser = argparse.ArgumentParser(description="Convert BEIR datasets to hierarchical lexical search format")
    parser.add_argument("dataset", help="BEIR dataset name (e.g., msmarco, fever)")
    parser.add_argument("--output-dir", required=True, help="Output directory for parquet files")
    parser.add_argument("--verify", action="store_true", help="Verify the created parquet files")
    
    args = parser.parse_args()
    
    try:
        convert_beir_to_parquet(args.dataset, args.output_dir)
        
        if args.verify:
            verify_parquet_files(args.output_dir)
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())