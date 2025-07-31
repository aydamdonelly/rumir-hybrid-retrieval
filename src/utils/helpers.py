"""
Utility functions for the RUMIR project.
"""

import logging
import pickle
import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd


def setup_logging(level: str = "INFO") -> None:
    """
    Set up logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
        ]
    )


def save_data(data: Any, filepath: Path, format: str = "pickle") -> None:
    """
    Save data to file in specified format.
    
    Args:
        data: Data to save
        filepath: Path to save file
        format: Format to use ('pickle', 'json', 'parquet')
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if format == "pickle":
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
    elif format == "json":
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
    elif format == "parquet":
        # Assume data is a DataFrame or can be converted to one
        if isinstance(data, pd.DataFrame):
            data.to_parquet(filepath)
        else:
            pd.DataFrame(data).to_parquet(filepath)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    logging.info(f"Saved data to: {filepath}")


def load_data(filepath: Path, format: str = "pickle") -> Any:
    """
    Load data from file.
    
    Args:
        filepath: Path to load from
        format: Format to use ('pickle', 'json', 'parquet')
        
    Returns:
        Loaded data
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    if format == "pickle":
        with open(filepath, "rb") as f:
            return pickle.load(f)
    elif format == "json":
        with open(filepath, "r") as f:
            return json.load(f)
    elif format == "parquet":
        return pd.read_parquet(filepath)
    else:
        raise ValueError(f"Unsupported format: {format}")


def chunks_to_dataframe(chunks: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Convert chunks list to pandas DataFrame.
    
    Args:
        chunks: List of chunk dictionaries
        
    Returns:
        DataFrame with chunk data
    """
    # Fix empty metadata for Parquet compatibility
    processed_chunks = []
    for chunk in chunks:
        chunk_copy = chunk.copy()
        if 'metadata' in chunk_copy and not chunk_copy['metadata']:
            # Add dummy field to empty metadata to make Parquet happy
            chunk_copy['metadata'] = {'_dummy': True}
        processed_chunks.append(chunk_copy)
    
    return pd.DataFrame(processed_chunks)


def print_dataset_stats(dataset_name: str, corpus: Dict, queries: Dict, qrels: Dict, chunks: List[Dict] = None):
    """
    Print statistics about a dataset.
    
    Args:
        dataset_name: Name of the dataset
        corpus: BEIR corpus
        queries: BEIR queries
        qrels: BEIR qrels
        chunks: Optional chunks list
    """
    print(f"\n=== {dataset_name.upper()} DATASET STATISTICS ===")
    print(f"Documents: {len(corpus):,}")
    print(f"Queries: {len(queries):,}")
    print(f"Qrels: {len(qrels):,}")
    
    if chunks:
        print(f"Chunks: {len(chunks):,}")
        chunk_sizes = [chunk["num_words"] for chunk in chunks]
        print(f"Avg chunk size: {sum(chunk_sizes) / len(chunk_sizes):.1f} words")
        print(f"Total words in chunks: {sum(chunk_sizes):,}")
    
    # Sample document
    sample_doc_id = list(corpus.keys())[0]
    sample_doc = corpus[sample_doc_id]
    doc_text = (sample_doc.get("title", "") + " " + sample_doc.get("text", "")).strip()
    print(f"Sample document length: {len(doc_text.split())} words")
    print(f"Sample document: {doc_text[:200]}...")
    
    # Sample query
    sample_query_id = list(queries.keys())[0]
    sample_query = queries[sample_query_id]
    print(f"Sample query: {sample_query}")
    print("=" * 50) 