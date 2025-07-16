"""
Data Loading Module
Provides unified interface for BEIR dataset loading with separate responsibilities.
"""

from .dataset_downloader import DatasetDownloader
from .dataset_validator import DatasetValidator
from .dataset_loader import DatasetLoader
from .text_chunker import TextChunker

# Import new chunking components for advanced users
from .token_estimator import (
    TokenEstimator, SimpleTokenEstimator, PreciseTokenEstimator, 
    AdaptiveTokenEstimator, TokenEstimatorFactory, ChunkingDecisionMaker
)
from .chunking_strategy import (
    ChunkingStrategy, OverlapChunkingStrategy, SentenceAwareChunkingStrategy,
    SemanticChunkingStrategy, FixedSizeChunkingStrategy, AdaptiveChunkingStrategy,
    ChunkingStrategyFactory, ChunkingContext
)
from .chunk_metadata import (
    ChunkInfo, ChunkMetadataManager, ChunkingStatistics, ChunkingReport,
    ChunkMetadataFactory
)

# Backward compatibility - provide the old interface through composition
class BEIRDataLoader:
    """
    Backward compatibility wrapper for the old BEIRDataLoader class.
    This class delegates to the new separate classes while maintaining the same interface.
    """
    
    def __init__(self, data_dir=None):
        """
        Initialize the BEIR data loader with backward compatibility.
        
        Args:
            data_dir: Directory to store downloaded datasets
        """
        self.downloader = DatasetDownloader(data_dir)
        self.validator = DatasetValidator()
        self.loader = DatasetLoader(self.downloader, self.validator, auto_validate=True)
    
    def load_dataset(self, dataset_name: str, split: str = "test"):
        """Load a BEIR dataset (backward compatibility method)."""
        return self.loader.load_dataset(dataset_name, split)
    
    def get_dataset_info(self, dataset_name: str):
        """Get dataset information (backward compatibility method)."""
        return self.loader.get_dataset_info(dataset_name)
    
    def load_all_datasets(self):
        """Load all datasets (backward compatibility method)."""
        return self.loader.load_all_datasets()
    
    def list_available_datasets(self):
        """List available datasets (backward compatibility method)."""
        return self.loader.list_available_datasets()
    
    def validate_qrels_completeness(self, dataset_name: str):
        """Validate qrels completeness (backward compatibility method)."""
        return self.loader.validate_dataset_completeness(dataset_name)


# Export both new and old interfaces
__all__ = [
    'DatasetDownloader',
    'DatasetValidator', 
    'DatasetLoader',
    'BEIRDataLoader',  # Backward compatibility
    'TextChunker',
    # New chunking components
    'TokenEstimator', 'SimpleTokenEstimator', 'PreciseTokenEstimator', 
    'AdaptiveTokenEstimator', 'TokenEstimatorFactory', 'ChunkingDecisionMaker',
    'ChunkingStrategy', 'OverlapChunkingStrategy', 'SentenceAwareChunkingStrategy',
    'SemanticChunkingStrategy', 'FixedSizeChunkingStrategy', 'AdaptiveChunkingStrategy',
    'ChunkingStrategyFactory', 'ChunkingContext',
    'ChunkInfo', 'ChunkMetadataManager', 'ChunkingStatistics', 'ChunkingReport',
    'ChunkMetadataFactory'
] 