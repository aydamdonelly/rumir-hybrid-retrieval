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

# All available BEIR datasets (comprehensive list)
DATASETS = {
    # Out-of-domain (OOD) datasets
    "ood": {
        "msmarco": "msmarco",
        "trec-covid": "trec-covid", 
        "fiqa": "fiqa",
        "quora": "quora",
        "scidocs": "scidocs",
        "webis-touche2020": "webis-touche2020",
        "cqadupstack": "cqadupstack",
        "climate-fever": "climate-fever",
        "scifact": "scifact",
        "arguana": "arguana",
        "nfcorpus": "nfcorpus",
        "robust04": "robust04",
        "signal1m": "signal1m",
        "trec-news": "trec-news",
        "bioasq": "bioasq"
    },
    # In-domain (ID) datasets
    "id": {
        "nq": "nq",
        "hotpotqa": "hotpotqa", 
        "fever": "fever",
        "dbpedia-entity": "dbpedia-entity"
    }
}

# All datasets flattened
ALL_DATASETS = {**DATASETS["ood"], **DATASETS["id"]}

# Chunking parameters - only chunk when sequence length > 512
CHUNKING_CONFIG = {
    "max_sequence_length": 512,    # Maximum sequence length for embeddings
    "chunk_size": 400,             # words per chunk (conservative to stay under 512 tokens)
    "overlap": 50,                 # word overlap between chunks
    "min_chunk_size": 50,          # minimum words in a chunk
    "only_when_necessary": True,   # Only chunk when text exceeds max_sequence_length
    "estimate_tokens_per_word": 1.3  # Rough estimate for token counting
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

# Indexing configuration
INDEXING_CONFIG = {
    # BM25/LanceDB settings
    "bm25_index_dir": Path("/tmp/rumir_bm25_indices"),
    "lancedb_uri": "/tmp/rumir_lancedb",
    "use_tantivy": True,
    "tokenizer_name": "en_stem",  # English stemming tokenizer
    "writer_heap_size": 1024 * 1024 * 512,  # 512MB heap for indexing
    
    # FAISS settings (FlatL2 only - simple and fast)
    "faiss_index_dir": RESULTS_DIR / "faiss_indices",
    "faiss_use_gpu": True,  # Use GPU if available
}

# Retrieval configuration
RETRIEVAL_CONFIG = {
    # General retrieval settings
    "default_top_k": 10,
    
    # BM25 retrieval settings
    "bm25_top_k": 10,
    
    # Semantic retrieval settings  
    "semantic_top_k": 10,
    
    # Reciprocal Rank Fusion (RRF) settings
    "rrf_bm25_top_k": 1000,      # Top-k for BM25 in fusion
    "rrf_semantic_top_k": 1000,   # Top-k for semantic in fusion
    "rrf_final_top_k": 1000,      # Final top-k after fusion
    "rrf_alpha": 60,            # RRF parameter (higher = more conservative)
    
    # Weighted Fusion settings
    "weighted_fusion_configs": {
        "balanced": {"bm25_weight": 0.5, "semantic_weight": 0.5},
        "bm25_heavy": {"bm25_weight": 0.7, "semantic_weight": 0.3},
        "semantic_heavy": {"bm25_weight": 0.3, "semantic_weight": 0.7}
    },
    "weighted_fusion_default": "balanced",
    "weighted_fusion_top_k": 100,
    
    # Normalization settings for fusion
    "fusion_normalization": {
        "default_method": "robust",  # Changed from min_max to robust
        "method_configs": {
            "robust": {"lower_percentile": 10, "upper_percentile": 90},
            "z_score": {"clip_range": (-2.5, 2.5)},
            "softmax": {"temperature": 2.0},
            "sigmoid": {"steepness": 1.0},
            "reciprocal": {"k": 60}
        }
    },
    
    # Cross-Encoder Threshold Replacement settings
    "threshold_percentiles": [50, 75, 90],  # Percentiles to test
    "threshold_default_percentile": 75,     # Default percentile
    "threshold_top_k": 100,
    
    # Cross-Encoder Reranking settings
    "reranking_enabled": True,           # Enable CE reranking variants
    "reranking_top_k": 1000,            # How many to retrieve before reranking
    "reranking_ce_model": "minilm",     # Which CE model to use for reranking (minilm/nvidia)
    
    # Query processing
    "normalize_scores": True,    # Normalize scores between 0-1
    "return_metadata": True,     # Include chunk metadata in results
}

# Ensure indexing directories exist
for dir_path in [INDEXING_CONFIG["bm25_index_dir"], INDEXING_CONFIG["faiss_index_dir"]]:
    dir_path.mkdir(parents=True, exist_ok=True) 