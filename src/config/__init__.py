"""
Unified Configuration System for RUMIR Project
Single source of truth for all configuration parameters.
"""

from .config_loader import (
    get_config,
    reload_config,
    get_environment,
    get_project_root,
    get_datasets_dir,
    get_embeddings_dir,
    get_results_dir,
    get_all_datasets,
    get_chunking_config,
    get_embedding_config,
    get_indexing_config,
    get_retrieval_config,
    get_evaluation_config,
    RumirConfig,
    DirectoryConfig,
    DatasetConfig,
    ChunkingConfig,
    EmbeddingConfig,
    IndexingConfig,
    RetrievalConfig,
    EvaluationConfig,
    ClusteringConfig,
    LoggingConfig,
    PerformanceConfig,
    DevelopmentConfig,
    ConfigLoader
)

# Load configuration on import
config = get_config()

# Export commonly used values for backward compatibility
PROJECT_ROOT = config.directories.project_root
DATASETS_DIR = config.directories.datasets
EMBEDDINGS_DIR = config.directories.embeddings
RESULTS_DIR = config.directories.results
CACHE_DIR = config.directories.cache
TEMP_DIR = config.directories.temp

# Dataset configurations
ALL_DATASETS = config.datasets.get_all_datasets()
DATASETS = config.datasets.available

# Legacy configuration dictionaries for backward compatibility
CHUNKING_CONFIG = {
    "max_sequence_length": config.chunking.max_sequence_length,
    "chunk_size": config.chunking.chunk_size,
    "overlap": config.chunking.overlap,
    "min_chunk_size": config.chunking.min_chunk_size,
    "only_when_necessary": config.chunking.strategy == "conditional",
    "estimate_tokens_per_word": config.chunking.tokens_per_word
}

EMBEDDING_CONFIG = {
    "model_name": config.embeddings.model.get("name"),
    "batch_size": config.embeddings.batch_size,
    "max_seq_length": config.embeddings.model.get("max_sequence_length"),
    "device": config.embeddings.device
}

CACHE_CONFIG = {
    "cache_embeddings": config.embeddings.cache.get("enabled", True),
    "embedding_cache_dir": config.directories.embeddings,
    "force_recompute": config.embeddings.cache.get("force_recompute", False)
}

INDEXING_CONFIG = {
    # BM25/LanceDB settings
    "bm25_index_dir": config.directories.cache / "bm25_indices",
    "lancedb_uri": config.indexing.bm25.get("uri"),
    "use_tantivy": config.indexing.bm25.get("use_tantivy", True),
    "tokenizer_name": config.indexing.bm25.get("tokenizer", "en_stem"),
    "writer_heap_size": config.indexing.bm25.get("writer_heap_size"),
    
    # LanceDB reliability settings
    "lancedb_connection_retries": config.indexing.bm25.get("connection_retries", 3),
    "lancedb_operation_retries": config.indexing.bm25.get("operation_retries", 3),
    "lancedb_retry_delay": config.indexing.bm25.get("retry_delay", 1.0),
    
    # FAISS settings
    "faiss_index_dir": config.directories.results / "faiss_indices",
    "faiss_use_gpu": config.indexing.vector.get("faiss", {}).get("use_gpu", True),
    "faiss_default_index_type": config.indexing.vector.get("faiss", {}).get("default_type", "IVFPQ"),
    
    # FAISS IVFPQ settings
    "faiss_ivfpq_nlist": config.indexing.vector.get("faiss", {}).get("ivfpq", {}).get("nlist", 4096),
    "faiss_ivfpq_m": config.indexing.vector.get("faiss", {}).get("ivfpq", {}).get("m", 32),
    "faiss_ivfpq_nbits": config.indexing.vector.get("faiss", {}).get("ivfpq", {}).get("nbits", 8),
    "faiss_ivfpq_nprobe": config.indexing.vector.get("faiss", {}).get("ivfpq", {}).get("nprobe", 128)
}

CLUSTERING_CONFIG = {
    "n_clusters": config.clustering.kmeans.get("n_clusters", 100),
    "batch_size": config.clustering.kmeans.get("batch_size", 4096),
    "random_state": config.clustering.kmeans.get("random_state", 42),
    "model_dir_name": config.clustering.output.get("model_directory", "clustering")
}

RETRIEVAL_CONFIG = {
    # General retrieval settings
    "default_top_k": config.retrieval.default_top_k,
    "return_metadata": config.retrieval.return_metadata,
    
    # Component settings
    "bm25_top_k": config.retrieval.components.get("bm25", {}).get("default_top_k", 10),
    "semantic_top_k": config.retrieval.components.get("semantic", {}).get("default_top_k", 10),
    "faiss_default_index_type": config.retrieval.components.get("semantic", {}).get("index_type", "LanceDB"),
    
    # Fusion settings
    "rrf_final_top_k": config.retrieval.fusion.get("rrf", {}).get("final_top_k", 100),
    "rrf_alpha": config.retrieval.fusion.get("rrf", {}).get("alpha", 60),
    
    # Weighted fusion
    "weighted_fusion_configs": config.retrieval.fusion.get("weighted", {}).get("presets", {}),
    "weighted_fusion_default": config.retrieval.fusion.get("weighted", {}).get("default_preset", "balanced"),
    "weighted_fusion_top_k": config.retrieval.default_top_k,
    
    # Reranking settings
    "reranking_enabled": config.retrieval.reranking.get("cross_encoder", {}).get("enabled", True),
    "reranking_ce_model": config.retrieval.reranking.get("cross_encoder", {}).get("default_model", "minilm")
}

# Ensure directories exist
for dir_path in [DATASETS_DIR, EMBEDDINGS_DIR, RESULTS_DIR, CACHE_DIR, TEMP_DIR]:
    if hasattr(dir_path, 'mkdir'):
        dir_path.mkdir(parents=True, exist_ok=True)

# Create indexing directories
for dir_path in [INDEXING_CONFIG["bm25_index_dir"], INDEXING_CONFIG["faiss_index_dir"]]:
    if hasattr(dir_path, 'mkdir'):
        dir_path.mkdir(parents=True, exist_ok=True)

# Export all for backward compatibility
__all__ = [
    # New configuration system
    'get_config',
    'reload_config',
    'get_environment',
    'get_project_root',
    'get_datasets_dir',
    'get_embeddings_dir',
    'get_results_dir',
    'get_all_datasets',
    'get_chunking_config',
    'get_embedding_config',
    'get_indexing_config',
    'get_retrieval_config',
    'get_evaluation_config',
    'RumirConfig',
    'DirectoryConfig',
    'DatasetConfig',
    'ChunkingConfig',
    'EmbeddingConfig',
    'IndexingConfig',
    'RetrievalConfig',
    'EvaluationConfig',
    'ClusteringConfig',
    'LoggingConfig',
    'PerformanceConfig',
    'DevelopmentConfig',
    'ConfigLoader',
    'config',
    
    # Backward compatibility
    'PROJECT_ROOT',
    'DATASETS_DIR',
    'EMBEDDINGS_DIR',
    'RESULTS_DIR',
    'CACHE_DIR',
    'TEMP_DIR',
    'ALL_DATASETS',
    'DATASETS',
    'CHUNKING_CONFIG',
    'EMBEDDING_CONFIG',
    'CACHE_CONFIG',
    'INDEXING_CONFIG',
    'CLUSTERING_CONFIG',
    'RETRIEVAL_CONFIG'
]