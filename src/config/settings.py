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
    
    # FAISS IVFPQ settings for large-scale datasets
    "faiss_ivfpq_enabled": True,  # Enable IVFPQ index building
    "faiss_ivfpq_nlist": 1024,  # Number of Voronoi cells (clusters) - WILL BE OVERRIDDEN
    "faiss_ivfpq_m": 8,  # Number of subquantizers
    "faiss_ivfpq_nbits": 8,  # Number of bits per subquantizer
    "faiss_ivfpq_nprobe": 64,  # Number of cells to search at query time - WILL BE OVERRIDDEN
    "faiss_default_index_type": "FlatL2",  # Default index type (FlatL2 or IVFPQ)
    
    # Adaptive IVFPQ parameters (will override above based on dataset size)
    "faiss_ivfpq_adaptive": True,  # Use adaptive parameters based on dataset size
}

# Retrieval configuration
RETRIEVAL_CONFIG = {
    # General retrieval settings
    "default_top_k": 10,
    
    # FAISS index type settings
    "faiss_default_index_type": "FlatL2",  # Default for individual semantic retriever
    
    # BM25 retrieval settings
    "bm25_top_k": 10,
    
    # Semantic retrieval settings  
    "semantic_top_k": 10,
    
    # Reciprocal Rank Fusion (RRF) settings
    "rrf_final_top_k": 10,          # Final top-k after fusion
    "rrf_alpha": 60,                # RRF parameter (higher = more conservative)
    
    # Weighted Fusion settings
    "weighted_fusion_configs": {
        "balanced": {"bm25_weight": 0.5, "semantic_weight": 0.5},
        "bm25_heavy": {"bm25_weight": 0.7, "semantic_weight": 0.3},
        "semantic_heavy": {"bm25_weight": 0.3, "semantic_weight": 0.7}
    },
    "weighted_fusion_default": "balanced",
    "weighted_fusion_top_k": 10,
    
    # Cross-Encoder Reranking settings
    "reranking_enabled": True,           # Enable CE reranking variants
    "reranking_ce_model": "minilm",     # Which CE model to use for reranking (minilm/nvidia)
    
    # Query processing
    "return_metadata": True,     # Include chunk metadata in results
}

# Ensure indexing directories exist
for dir_path in [INDEXING_CONFIG["bm25_index_dir"], INDEXING_CONFIG["faiss_index_dir"]]:
    dir_path.mkdir(parents=True, exist_ok=True)

def get_adaptive_ivfpq_params(n_vectors: int, embedding_dim: int = 384) -> Dict[str, int]:
    """
    Get adaptive IVFPQ parameters based on dataset size.
    
    Args:
        n_vectors: Number of vectors in the dataset
        embedding_dim: Embedding dimension (for m parameter)
        
    Returns:
        Dictionary with optimized IVFPQ parameters
    """
    import math
    
    if not INDEXING_CONFIG.get("faiss_ivfpq_adaptive", True):
        # Return fixed parameters if adaptive is disabled
        return {
            "nlist": INDEXING_CONFIG["faiss_ivfpq_nlist"],
            "nprobe": INDEXING_CONFIG["faiss_ivfpq_nprobe"],
            "m": INDEXING_CONFIG["faiss_ivfpq_m"],
            "nbits": INDEXING_CONFIG["faiss_ivfpq_nbits"]
        }
    
    # Calculate nlist: 2 * sqrt(N), with reasonable bounds
    sqrt_n = int(math.sqrt(n_vectors))
    nlist = max(64, min(4096, 2 * sqrt_n))
    
    # Calculate nprobe: 15% of nlist for good recall/speed balance
    nprobe = max(16, min(512, nlist // 7))  # ~15%
    
    # Calculate m: should divide embedding_dim evenly
    possible_m = [i for i in [4, 8, 16, 32, 64] if embedding_dim % i == 0]
    m = 8 if 8 in possible_m else (possible_m[0] if possible_m else 8)
    
    # nbits: 8 is usually fine
    nbits = 8
    
    return {
        "nlist": nlist,
        "nprobe": nprobe,
        "m": m,
        "nbits": nbits
    } 