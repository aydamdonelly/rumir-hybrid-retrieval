"""
Configuration settings for the RUMIR project.
Contains dataset definitions, chunking parameters, and model settings.
"""

from pathlib import Path
from typing import Dict, List

# Base directories
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings" 
RESULTS_DIR = PROJECT_ROOT / "results"

# Ensure directories exist
for dir_path in [DATASETS_DIR, EMBEDDINGS_DIR, RESULTS_DIR]:
    dir_path.mkdir(exist_ok=True)

# Dataset configurations
DATASETS = {
    # Out-of-domain (OOD) datasets
    "ood": {
        "msmarco": "msmarco",
        "trec-covid": "trec-covid", 
        "fiqa": "fiqa",
        "quora": "quora",
        "scidocs": "scidocs"
    },
    # In-domain (ID) datasets
    "id": {
        "nq": "nq",
        "hotpotqa": "hotpotqa", 
        "fever": "fever"
    }
}

# All datasets flattened
ALL_DATASETS = {**DATASETS["ood"], **DATASETS["id"]}

# Chunking parameters
CHUNKING_CONFIG = {
    "chunk_size": 256,      # words per chunk
    "overlap": 50,          # word overlap between chunks
    "min_chunk_size": 50,   # minimum words in a chunk
}

# Embedding model configuration
EMBEDDING_CONFIG = {
    "model_name": "ibm-granite/granite-embedding-30m-english",
    "batch_size": 32,
    "max_seq_length": 512,
    "device": "auto",  # auto-detect GPU/CPU
}

# Cache settings
CACHE_CONFIG = {
    "cache_embeddings": True,
    "embedding_cache_dir": EMBEDDINGS_DIR,
    "force_recompute": False,  # Set to True to recompute all embeddings
} 