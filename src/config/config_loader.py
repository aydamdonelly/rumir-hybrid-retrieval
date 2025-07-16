"""
Unified Configuration Loader for RUMIR Project
Loads and validates configuration from a single YAML file with environment-specific overrides.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class DirectoryConfig:
    """Directory configuration"""
    project_root: Path
    datasets: Path
    embeddings: Path
    results: Path
    cache: Path
    temp: Path


@dataclass
class DatasetConfig:
    """Dataset configuration"""
    available: Dict[str, Dict[str, str]]
    processing: Dict[str, Any]
    
    def get_all_datasets(self) -> Dict[str, str]:
        """Get all available datasets as a flat dictionary"""
        all_datasets = {}
        for category, datasets in self.available.items():
            all_datasets.update(datasets)
        return all_datasets


@dataclass
class ChunkingConfig:
    """Text chunking configuration"""
    strategy: str
    max_sequence_length: int
    chunk_size: int
    overlap: int
    min_chunk_size: int
    tokens_per_word: float
    preserve_sentences: bool
    preserve_paragraphs: bool


@dataclass
class EmbeddingConfig:
    """Embedding configuration"""
    model: Dict[str, Any]
    batch_size: int
    device: str
    cache: Dict[str, Any]
    normalize: bool


@dataclass
class IndexingConfig:
    """Indexing configuration"""
    bm25: Dict[str, Any]
    vector: Dict[str, Any]


@dataclass
class RetrievalConfig:
    """Retrieval configuration"""
    default_top_k: int
    return_metadata: bool
    max_query_length: int
    components: Dict[str, Any]
    fusion: Dict[str, Any]
    reranking: Dict[str, Any]


@dataclass
class EvaluationConfig:
    """Evaluation configuration"""
    metrics: list
    settings: Dict[str, Any]
    cross_encoder: Dict[str, Any]


@dataclass
class ClusteringConfig:
    """Clustering configuration"""
    kmeans: Dict[str, Any]
    tfidf: Dict[str, Any]
    output: Dict[str, Any]


@dataclass
class LoggingConfig:
    """Logging configuration"""
    level: str
    format: str
    file: Dict[str, Any]
    console: Dict[str, Any]
    modules: Dict[str, str]


@dataclass
class PerformanceConfig:
    """Performance configuration"""
    memory: Dict[str, Any]
    parallel: Dict[str, Any]
    cache: Dict[str, Any]


@dataclass
class DevelopmentConfig:
    """Development configuration"""
    debug: Dict[str, Any]
    testing: Dict[str, Any]
    profiling: Dict[str, Any]


@dataclass
class RumirConfig:
    """Main configuration class"""
    project: Dict[str, Any]
    directories: DirectoryConfig
    datasets: DatasetConfig
    chunking: ChunkingConfig
    embeddings: EmbeddingConfig
    indexing: IndexingConfig
    retrieval: RetrievalConfig
    evaluation: EvaluationConfig
    clustering: ClusteringConfig
    logging: LoggingConfig
    performance: PerformanceConfig
    development: DevelopmentConfig
    
    # Raw config for backward compatibility
    _raw_config: Dict[str, Any] = field(default_factory=dict)
    
    def get_raw_config(self) -> Dict[str, Any]:
        """Get raw configuration dictionary for backward compatibility"""
        return self._raw_config


class ConfigLoader:
    """Configuration loader with environment-specific overrides"""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None, environment: Optional[str] = None):
        """
        Initialize configuration loader.
        
        Args:
            config_path: Path to config file (defaults to project root/config.yaml)
            environment: Environment name for overrides (auto-detected if None)
        """
        self.config_path = self._resolve_config_path(config_path)
        self.environment = environment or self._detect_environment()
        self._config = None
        
    def _resolve_config_path(self, config_path: Optional[Union[str, Path]]) -> Path:
        """Resolve configuration file path"""
        if config_path:
            return Path(config_path).resolve()
        
        # Try to find config.yaml in project root
        current_dir = Path(__file__).resolve()
        for parent in [current_dir] + list(current_dir.parents):
            config_file = parent / "config.yaml"
            if config_file.exists():
                return config_file
        
        # Default to project root
        project_root = Path(__file__).parent.parent.parent
        return project_root / "config.yaml"
    
    def _detect_environment(self) -> str:
        """Auto-detect environment from environment variables"""
        # Check for OpenShift/Kubernetes
        if os.getenv("KUBERNETES_SERVICE_HOST"):
            return "openshift"
        
        # Check for production indicators
        if os.getenv("PRODUCTION") or os.getenv("PROD"):
            return "production"
        
        # Default to local development
        return "local"
    
    def load(self) -> RumirConfig:
        """Load and validate configuration"""
        if self._config is None:
            self._config = self._load_config()
        return self._config
    
    def _load_config(self) -> RumirConfig:
        """Load configuration from YAML file"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        try:
            with open(self.config_path, 'r') as f:
                raw_config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML configuration: {e}")
        
        # Apply environment-specific overrides
        if "environments" in raw_config and self.environment in raw_config["environments"]:
            env_overrides = raw_config["environments"][self.environment]
            raw_config = self._merge_configs(raw_config, env_overrides)
        
        # Resolve directory paths
        raw_config = self._resolve_paths(raw_config)
        
        # Create structured configuration
        config = self._create_structured_config(raw_config)
        
        # Store raw config for backward compatibility
        config._raw_config = raw_config
        
        return config
    
    def _merge_configs(self, base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively merge configuration dictionaries"""
        result = base.copy()
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_configs(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def _resolve_paths(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve relative paths to absolute paths"""
        if "directories" not in config:
            return config
        
        # Get project root
        project_root = Path(config["directories"].get("project_root", ".")).resolve()
        
        # Resolve directory paths
        dirs = config["directories"]
        resolved_dirs = {
            "project_root": project_root,
            "datasets": self._resolve_path(dirs.get("datasets", "datasets"), project_root),
            "embeddings": self._resolve_path(dirs.get("embeddings", "embeddings"), project_root),
            "results": self._resolve_path(dirs.get("results", "results"), project_root),
            "cache": self._resolve_path(dirs.get("cache", "/tmp/rumir_cache"), project_root),
            "temp": self._resolve_path(dirs.get("temp", "/tmp/rumir_temp"), project_root)
        }
        
        config["directories"] = resolved_dirs
        
        # Create directories if they don't exist
        for dir_path in resolved_dirs.values():
            if isinstance(dir_path, Path):
                dir_path.mkdir(parents=True, exist_ok=True)
        
        return config
    
    def _resolve_path(self, path: str, project_root: Path) -> Path:
        """Resolve a single path relative to project root"""
        path_obj = Path(path)
        if path_obj.is_absolute():
            return path_obj
        else:
            return (project_root / path_obj).resolve()
    
    def _create_structured_config(self, raw_config: Dict[str, Any]) -> RumirConfig:
        """Create structured configuration from raw dictionary"""
        
        # Create directory config
        dirs = raw_config.get("directories", {})
        directory_config = DirectoryConfig(
            project_root=dirs.get("project_root", Path(".")),
            datasets=dirs.get("datasets", Path("datasets")),
            embeddings=dirs.get("embeddings", Path("embeddings")),
            results=dirs.get("results", Path("results")),
            cache=dirs.get("cache", Path("/tmp/rumir_cache")),
            temp=dirs.get("temp", Path("/tmp/rumir_temp"))
        )
        
        # Create dataset config
        datasets_raw = raw_config.get("datasets", {})
        dataset_config = DatasetConfig(
            available=datasets_raw.get("available", {}),
            processing=datasets_raw.get("processing", {})
        )
        
        # Create chunking config
        chunking_raw = raw_config.get("chunking", {})
        chunking_config = ChunkingConfig(
            strategy=chunking_raw.get("strategy", "conditional"),
            max_sequence_length=chunking_raw.get("max_sequence_length", 512),
            chunk_size=chunking_raw.get("chunk_size", 400),
            overlap=chunking_raw.get("overlap", 50),
            min_chunk_size=chunking_raw.get("min_chunk_size", 50),
            tokens_per_word=chunking_raw.get("tokens_per_word", 1.3),
            preserve_sentences=chunking_raw.get("preserve_sentences", True),
            preserve_paragraphs=chunking_raw.get("preserve_paragraphs", True)
        )
        
        # Create embedding config
        embeddings_raw = raw_config.get("embeddings", {})
        embedding_config = EmbeddingConfig(
            model=embeddings_raw.get("model", {}),
            batch_size=embeddings_raw.get("batch_size", 32),
            device=embeddings_raw.get("device", "auto"),
            cache=embeddings_raw.get("cache", {}),
            normalize=embeddings_raw.get("normalize", True)
        )
        
        # Create indexing config
        indexing_raw = raw_config.get("indexing", {})
        indexing_config = IndexingConfig(
            bm25=indexing_raw.get("bm25", {}),
            vector=indexing_raw.get("vector", {})
        )
        
        # Create retrieval config
        retrieval_raw = raw_config.get("retrieval", {})
        retrieval_config = RetrievalConfig(
            default_top_k=retrieval_raw.get("default_top_k", 10),
            return_metadata=retrieval_raw.get("return_metadata", True),
            max_query_length=retrieval_raw.get("max_query_length", 1000),
            components=retrieval_raw.get("components", {}),
            fusion=retrieval_raw.get("fusion", {}),
            reranking=retrieval_raw.get("reranking", {})
        )
        
        # Create evaluation config
        evaluation_raw = raw_config.get("evaluation", {})
        evaluation_config = EvaluationConfig(
            metrics=evaluation_raw.get("metrics", []),
            settings=evaluation_raw.get("settings", {}),
            cross_encoder=evaluation_raw.get("cross_encoder", {})
        )
        
        # Create clustering config
        clustering_raw = raw_config.get("clustering", {})
        clustering_config = ClusteringConfig(
            kmeans=clustering_raw.get("kmeans", {}),
            tfidf=clustering_raw.get("tfidf", {}),
            output=clustering_raw.get("output", {})
        )
        
        # Create logging config
        logging_raw = raw_config.get("logging", {})
        logging_config = LoggingConfig(
            level=logging_raw.get("level", "INFO"),
            format=logging_raw.get("format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"),
            file=logging_raw.get("file", {}),
            console=logging_raw.get("console", {}),
            modules=logging_raw.get("modules", {})
        )
        
        # Create performance config
        performance_raw = raw_config.get("performance", {})
        performance_config = PerformanceConfig(
            memory=performance_raw.get("memory", {}),
            parallel=performance_raw.get("parallel", {}),
            cache=performance_raw.get("cache", {})
        )
        
        # Create development config
        development_raw = raw_config.get("development", {})
        development_config = DevelopmentConfig(
            debug=development_raw.get("debug", {}),
            testing=development_raw.get("testing", {}),
            profiling=development_raw.get("profiling", {})
        )
        
        return RumirConfig(
            project=raw_config.get("project", {}),
            directories=directory_config,
            datasets=dataset_config,
            chunking=chunking_config,
            embeddings=embedding_config,
            indexing=indexing_config,
            retrieval=retrieval_config,
            evaluation=evaluation_config,
            clustering=clustering_config,
            logging=logging_config,
            performance=performance_config,
            development=development_config
        )
    
    def reload(self) -> RumirConfig:
        """Reload configuration from file"""
        self._config = None
        return self.load()
    
    def get_environment(self) -> str:
        """Get current environment"""
        return self.environment
    
    def get_config_path(self) -> Path:
        """Get configuration file path"""
        return self.config_path


# Global configuration instance
_config_loader = None
_config = None


def get_config(config_path: Optional[Union[str, Path]] = None, 
               environment: Optional[str] = None,
               force_reload: bool = False) -> RumirConfig:
    """
    Get global configuration instance.
    
    Args:
        config_path: Path to config file (only used on first load)
        environment: Environment name (only used on first load)
        force_reload: Force reload from file
        
    Returns:
        Configured RumirConfig instance
    """
    global _config_loader, _config
    
    if _config_loader is None or force_reload:
        _config_loader = ConfigLoader(config_path, environment)
        _config = _config_loader.load()
    
    return _config


def reload_config() -> RumirConfig:
    """Reload configuration from file"""
    global _config_loader, _config
    
    if _config_loader is None:
        raise RuntimeError("Configuration not loaded yet. Call get_config() first.")
    
    _config = _config_loader.reload()
    return _config


def get_environment() -> str:
    """Get current environment"""
    config = get_config()
    return _config_loader.get_environment()


# Backward compatibility functions
def get_project_root() -> Path:
    """Get project root directory"""
    return get_config().directories.project_root


def get_datasets_dir() -> Path:
    """Get datasets directory"""
    return get_config().directories.datasets


def get_embeddings_dir() -> Path:
    """Get embeddings directory"""
    return get_config().directories.embeddings


def get_results_dir() -> Path:
    """Get results directory"""
    return get_config().directories.results


def get_all_datasets() -> Dict[str, str]:
    """Get all available datasets"""
    return get_config().datasets.get_all_datasets()


def get_chunking_config() -> ChunkingConfig:
    """Get chunking configuration"""
    return get_config().chunking


def get_embedding_config() -> EmbeddingConfig:
    """Get embedding configuration"""
    return get_config().embeddings


def get_indexing_config() -> IndexingConfig:
    """Get indexing configuration"""
    return get_config().indexing


def get_retrieval_config() -> RetrievalConfig:
    """Get retrieval configuration"""
    return get_config().retrieval


def get_evaluation_config() -> EvaluationConfig:
    """Get evaluation configuration"""
    return get_config().evaluation