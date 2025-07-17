"""
Chunking Strategies for Text Processing
Implements different strategies for splitting text into chunks.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod

from ..config import get_config
from .token_estimator import TokenEstimator

logger = logging.getLogger(__name__)


class ChunkingStrategy(ABC):
    """Abstract base class for chunking strategies"""
    
    @abstractmethod
    def chunk_text(self, text: str, tokens: List[str]) -> List[Tuple[int, int]]:
        """
        Chunk text into segments.
        
        Args:
            text: Original text
            tokens: List of tokens from the text
            
        Returns:
            List of (start_index, end_index) tuples for each chunk
        """
        pass
    
    @abstractmethod
    def get_strategy_name(self) -> str:
        """Get the name of this strategy"""
        pass


class OverlapChunkingStrategy(ChunkingStrategy):
    """Standard overlapping chunking strategy"""
    
    def __init__(self, 
                 chunk_size: int = None,
                 overlap: int = None,
                 min_chunk_size: int = None):
        """
        Initialize overlapping chunking strategy.
        
        Args:
            chunk_size: Number of tokens per chunk
            overlap: Number of tokens to overlap between chunks
            min_chunk_size: Minimum tokens in a chunk
        """
        config = get_config()
        self.chunk_size = chunk_size or config.chunking.chunk_size
        self.overlap = overlap or config.chunking.overlap
        self.min_chunk_size = min_chunk_size or config.chunking.min_chunk_size
        
        logger.debug(f"OverlapChunkingStrategy initialized: chunk_size={self.chunk_size}, "
                    f"overlap={self.overlap}, min_chunk_size={self.min_chunk_size}")
    
    def chunk_text(self, text: str, tokens: List[str]) -> List[Tuple[int, int]]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Original text
            tokens: List of tokens
            
        Returns:
            List of (start_index, end_index) tuples
        """
        if not tokens:
            return []
        
        if len(tokens) <= self.chunk_size:
            return [(0, len(tokens))]
        
        chunks = []
        start_idx = 0
        
        while start_idx < len(tokens):
            # Calculate end index for this chunk
            end_idx = min(start_idx + self.chunk_size, len(tokens))
            
            # Check if chunk meets minimum size requirement
            chunk_size = end_idx - start_idx
            if chunk_size >= self.min_chunk_size or end_idx >= len(tokens):
                chunks.append((start_idx, end_idx))
            
            # Move to next chunk with overlap
            start_idx += self.chunk_size - self.overlap
            
            # Break if we've reached the end
            if end_idx >= len(tokens):
                break
        
        return chunks
    
    def get_strategy_name(self) -> str:
        """Get strategy name"""
        return "overlap"


class SentenceAwareChunkingStrategy(ChunkingStrategy):
    """Chunking strategy that respects sentence boundaries"""
    
    def __init__(self, 
                 chunk_size: int = None,
                 overlap: int = None,
                 min_chunk_size: int = None):
        """
        Initialize sentence-aware chunking strategy.
        
        Args:
            chunk_size: Target number of tokens per chunk
            overlap: Number of tokens to overlap between chunks
            min_chunk_size: Minimum tokens in a chunk
        """
        config = get_config()
        self.chunk_size = chunk_size or config.chunking.chunk_size
        self.overlap = overlap or config.chunking.overlap
        self.min_chunk_size = min_chunk_size or config.chunking.min_chunk_size
        
        logger.debug(f"SentenceAwareChunkingStrategy initialized: chunk_size={self.chunk_size}")
    
    def chunk_text(self, text: str, tokens: List[str]) -> List[Tuple[int, int]]:
        """
        Split text respecting sentence boundaries.
        
        Args:
            text: Original text
            tokens: List of tokens
            
        Returns:
            List of (start_index, end_index) tuples
        """
        if not tokens:
            return []
        
        if len(tokens) <= self.chunk_size:
            return [(0, len(tokens))]
        
        # Find sentence boundaries in token list
        sentence_boundaries = self._find_sentence_boundaries(tokens)
        
        chunks = []
        start_idx = 0
        
        while start_idx < len(tokens):
            # Find the best end point near the target chunk size
            target_end = min(start_idx + self.chunk_size, len(tokens))
            
            # Look for sentence boundary near target end
            best_end = self._find_best_sentence_boundary(
                sentence_boundaries, start_idx, target_end
            )
            
            # Ensure minimum chunk size
            if best_end - start_idx >= self.min_chunk_size or best_end >= len(tokens):
                chunks.append((start_idx, best_end))
            
            # Move to next chunk with overlap
            overlap_start = max(start_idx, best_end - self.overlap)
            start_idx = self._find_next_sentence_start(sentence_boundaries, overlap_start)
            
            # Break if we've reached the end
            if best_end >= len(tokens):
                break
        
        return chunks
    
    def _find_sentence_boundaries(self, tokens: List[str]) -> List[int]:
        """Find sentence boundaries in token list"""
        boundaries = []
        
        for i, token in enumerate(tokens):
            if token.endswith('.') or token.endswith('!') or token.endswith('?'):
                boundaries.append(i + 1)  # Boundary after the punctuation
        
        return boundaries
    
    def _find_best_sentence_boundary(self, boundaries: List[int], start: int, target: int) -> int:
        """Find the best sentence boundary near target position"""
        # Find boundaries within acceptable range
        acceptable_boundaries = [
            b for b in boundaries 
            if start < b <= target + (self.chunk_size // 4)  # Allow some flexibility
        ]
        
        if not acceptable_boundaries:
            return target  # No good boundary found, use target
        
        # Choose the boundary closest to target
        return min(acceptable_boundaries, key=lambda b: abs(b - target))
    
    def _find_next_sentence_start(self, boundaries: List[int], pos: int) -> int:
        """Find the next sentence start position"""
        # Find first boundary at or after position
        for boundary in boundaries:
            if boundary >= pos:
                return boundary
        
        return pos  # No boundary found, use current position
    
    def get_strategy_name(self) -> str:
        """Get strategy name"""
        return "sentence_aware"


class SemanticChunkingStrategy(ChunkingStrategy):
    """Chunking strategy that considers semantic similarity"""
    
    def __init__(self, 
                 chunk_size: int = None,
                 overlap: int = None,
                 min_chunk_size: int = None,
                 similarity_threshold: float = 0.5):
        """
        Initialize semantic chunking strategy.
        
        Args:
            chunk_size: Target number of tokens per chunk
            overlap: Number of tokens to overlap between chunks
            min_chunk_size: Minimum tokens in a chunk
            similarity_threshold: Threshold for semantic similarity
        """
        config = get_config()
        self.chunk_size = chunk_size or config.chunking.chunk_size
        self.overlap = overlap or config.chunking.overlap
        self.min_chunk_size = min_chunk_size or config.chunking.min_chunk_size
        self.similarity_threshold = similarity_threshold
        
        logger.debug(f"SemanticChunkingStrategy initialized: chunk_size={self.chunk_size}")
    
    def chunk_text(self, text: str, tokens: List[str]) -> List[Tuple[int, int]]:
        """
        Split text based on semantic similarity.
        
        Args:
            text: Original text
            tokens: List of tokens
            
        Returns:
            List of (start_index, end_index) tuples
        """
        if not tokens:
            return []
        
        if len(tokens) <= self.chunk_size:
            return [(0, len(tokens))]
        
        # For now, fall back to overlap chunking
        # TODO: Implement actual semantic similarity analysis
        overlap_strategy = OverlapChunkingStrategy(
            self.chunk_size, self.overlap, self.min_chunk_size
        )
        
        return overlap_strategy.chunk_text(text, tokens)
    
    def get_strategy_name(self) -> str:
        """Get strategy name"""
        return "semantic"


class FixedSizeChunkingStrategy(ChunkingStrategy):
    """Simple fixed-size chunking without overlap"""
    
    def __init__(self, chunk_size: int = None):
        """
        Initialize fixed-size chunking strategy.
        
        Args:
            chunk_size: Number of tokens per chunk
        """
        config = get_config()
        self.chunk_size = chunk_size or config.chunking.chunk_size
        
        logger.debug(f"FixedSizeChunkingStrategy initialized: chunk_size={self.chunk_size}")
    
    def chunk_text(self, text: str, tokens: List[str]) -> List[Tuple[int, int]]:
        """
        Split text into fixed-size chunks.
        
        Args:
            text: Original text
            tokens: List of tokens
            
        Returns:
            List of (start_index, end_index) tuples
        """
        if not tokens:
            return []
        
        chunks = []
        start_idx = 0
        
        while start_idx < len(tokens):
            end_idx = min(start_idx + self.chunk_size, len(tokens))
            chunks.append((start_idx, end_idx))
            start_idx = end_idx
        
        return chunks
    
    def get_strategy_name(self) -> str:
        """Get strategy name"""
        return "fixed_size"


class AdaptiveChunkingStrategy(ChunkingStrategy):
    """Adaptive chunking that adjusts based on content complexity"""
    
    def __init__(self, 
                 base_chunk_size: int = None,
                 min_chunk_size: int = None,
                 max_chunk_size: int = None,
                 overlap: int = None):
        """
        Initialize adaptive chunking strategy.
        
        Args:
            base_chunk_size: Base chunk size
            min_chunk_size: Minimum chunk size
            max_chunk_size: Maximum chunk size
            overlap: Overlap between chunks
        """
        config = get_config()
        self.base_chunk_size = base_chunk_size or config.chunking.chunk_size
        self.min_chunk_size = min_chunk_size or config.chunking.min_chunk_size
        self.max_chunk_size = max_chunk_size or (self.base_chunk_size * 2)
        self.overlap = overlap or config.chunking.overlap
        
        logger.debug(f"AdaptiveChunkingStrategy initialized: base_size={self.base_chunk_size}")
    
    def chunk_text(self, text: str, tokens: List[str]) -> List[Tuple[int, int]]:
        """
        Split text with adaptive sizing.
        
        Args:
            text: Original text
            tokens: List of tokens
            
        Returns:
            List of (start_index, end_index) tuples
        """
        if not tokens:
            return []
        
        if len(tokens) <= self.base_chunk_size:
            return [(0, len(tokens))]
        
        chunks = []
        start_idx = 0
        
        while start_idx < len(tokens):
            # Adaptive chunk size based on content complexity
            complexity_factor = self._calculate_complexity_factor(tokens, start_idx)
            adaptive_size = int(self.base_chunk_size * complexity_factor)
            adaptive_size = max(self.min_chunk_size, min(adaptive_size, self.max_chunk_size))
            
            end_idx = min(start_idx + adaptive_size, len(tokens))
            chunks.append((start_idx, end_idx))
            
            # Move to next chunk with overlap
            start_idx += adaptive_size - self.overlap
            
            if end_idx >= len(tokens):
                break
        
        return chunks
    
    def _calculate_complexity_factor(self, tokens: List[str], start_idx: int) -> float:
        """Calculate complexity factor for adaptive sizing"""
        # Simple heuristic: shorter words = more complex
        window_size = min(50, len(tokens) - start_idx)
        if window_size == 0:
            return 1.0
        
        window_tokens = tokens[start_idx:start_idx + window_size]
        avg_word_length = sum(len(token) for token in window_tokens) / len(window_tokens)
        
        # Shorter average word length = higher complexity = smaller chunks
        if avg_word_length < 4:
            return 0.8  # Smaller chunks for complex content
        elif avg_word_length > 6:
            return 1.2  # Larger chunks for simple content
        else:
            return 1.0  # Normal chunk size
    
    def get_strategy_name(self) -> str:
        """Get strategy name"""
        return "adaptive"


class ChunkingStrategyFactory:
    """Factory for creating chunking strategies"""
    
    STRATEGIES = {
        "overlap": OverlapChunkingStrategy,
        "sentence_aware": SentenceAwareChunkingStrategy,
        "semantic": SemanticChunkingStrategy,
        "fixed_size": FixedSizeChunkingStrategy,
        "adaptive": AdaptiveChunkingStrategy
    }
    
    @staticmethod
    def create_strategy(strategy_type: str = "overlap", **kwargs) -> ChunkingStrategy:
        """
        Create a chunking strategy of the specified type.
        
        Args:
            strategy_type: Type of strategy to create
            **kwargs: Additional arguments for the strategy
            
        Returns:
            ChunkingStrategy instance
        """
        if strategy_type not in ChunkingStrategyFactory.STRATEGIES:
            raise ValueError(f"Unknown strategy type: {strategy_type}. Available: {list(ChunkingStrategyFactory.STRATEGIES.keys())}")
        
        strategy_class = ChunkingStrategyFactory.STRATEGIES[strategy_type]
        return strategy_class(**kwargs)
    
    @staticmethod
    def get_default_strategy() -> ChunkingStrategy:
        """Get the default chunking strategy"""
        # Always use overlap as the default chunking strategy
        # Note: config.chunking.strategy is about WHEN to chunk (conditional vs always),
        # not WHICH strategy to use (overlap, sentence_aware, etc.)
        return ChunkingStrategyFactory.create_strategy("overlap")
    
    @staticmethod
    def list_strategies() -> List[str]:
        """List all available strategy types"""
        return list(ChunkingStrategyFactory.STRATEGIES.keys())


class ChunkingContext:
    """Context for chunking operations"""
    
    def __init__(self, 
                 text: str,
                 doc_id: str = None,
                 strategy: ChunkingStrategy = None,
                 token_estimator: TokenEstimator = None):
        """
        Initialize chunking context.
        
        Args:
            text: Text to chunk
            doc_id: Document ID
            strategy: Chunking strategy to use
            token_estimator: Token estimator to use
        """
        self.text = text
        self.doc_id = doc_id
        self.strategy = strategy or ChunkingStrategyFactory.get_default_strategy()
        self.token_estimator = token_estimator
        
        # Pre-compute tokens
        self.tokens = self.token_estimator.tokenize(text) if self.token_estimator else text.split()
        
    def get_chunks(self) -> List[Tuple[int, int]]:
        """Get chunk boundaries"""
        return self.strategy.chunk_text(self.text, self.tokens)
    
    def get_chunk_text(self, start_idx: int, end_idx: int) -> str:
        """Get text for a specific chunk"""
        if not self.tokens:
            return ""
        
        chunk_tokens = self.tokens[start_idx:end_idx]
        return " ".join(chunk_tokens)
    
    def get_info(self) -> Dict[str, Any]:
        """Get information about the chunking context"""
        return {
            "text_length": len(self.text),
            "token_count": len(self.tokens),
            "doc_id": self.doc_id,
            "strategy": self.strategy.get_strategy_name(),
            "estimated_chunks": len(self.get_chunks())
        }