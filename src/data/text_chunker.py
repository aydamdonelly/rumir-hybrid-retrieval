"""
Text Chunker (New Implementation)
Clean, composable text processing that now keeps exactly one chunk per document.
If a document exceeds the embedder's maximum sequence length it is truncated
instead of being split into overlapping chunks.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple

from ..config import get_config
from .token_estimator import TokenEstimator, TokenEstimatorFactory, ChunkingDecisionMaker
from .chunking_strategy import ChunkingStrategy, ChunkingStrategyFactory, ChunkingContext
from .chunk_metadata import (
    ChunkMetadataManager, ChunkingStatistics, ChunkingReport, 
    ChunkInfo, ChunkMetadataFactory
)

logger = logging.getLogger(__name__)


class TextChunker:
    """
    Clean, composable text chunker using separate components.
    Chunking is disabled – documents are truncated to the configured token
    budget and stored as single chunks.
    """
    
    def __init__(self, 
                 token_estimator: Optional[TokenEstimator] = None,
                 chunking_strategy: Optional[ChunkingStrategy] = None,
                 metadata_manager: Optional[ChunkMetadataManager] = None,
                 decision_maker: Optional[ChunkingDecisionMaker] = None,
                 # Legacy parameters for backward compatibility
                 chunk_size: int = None,
                 overlap: int = None,
                 min_chunk_size: int = None,
                 max_sequence_length: int = None,
                 only_when_necessary: bool = None):
        """
        Initialize the text chunker with composable components.
        
        Args:
            token_estimator: Token estimator for counting tokens
            chunking_strategy: Strategy for chunking text
            metadata_manager: Manager for chunk metadata
            decision_maker: Decision maker for chunking necessity
            # Legacy parameters (will be used to configure components if provided)
            chunk_size: Number of words per chunk
            overlap: Number of words to overlap between chunks
            min_chunk_size: Minimum words in a chunk
            max_sequence_length: Maximum sequence length before chunking
            only_when_necessary: Only chunk when text exceeds max length
        """
        # Initialize components
        self.token_estimator = token_estimator or TokenEstimatorFactory.get_default_estimator()
        
        # Create chunking strategy with legacy parameters if provided
        strategy_kwargs = {}
        if chunk_size is not None:
            strategy_kwargs['chunk_size'] = chunk_size
        if overlap is not None:
            strategy_kwargs['overlap'] = overlap
        if min_chunk_size is not None:
            strategy_kwargs['min_chunk_size'] = min_chunk_size
        
        self.chunking_strategy = chunking_strategy or ChunkingStrategyFactory.create_strategy("overlap", **strategy_kwargs)
        
        self.metadata_manager = metadata_manager or ChunkMetadataFactory.create_metadata_manager()
        
        # Create decision maker with legacy parameters if provided
        decision_kwargs = {}
        if max_sequence_length is not None:
            decision_kwargs['max_sequence_length'] = max_sequence_length
        if only_when_necessary is not None:
            decision_kwargs['only_when_necessary'] = only_when_necessary
        
        self.decision_maker = decision_maker or ChunkingDecisionMaker(
            self.token_estimator, **decision_kwargs
        )

        # Store the effective token budget for truncation (defaults to embedder limit)
        self.max_tokens = getattr(self.decision_maker, "max_sequence_length", 512)
        
        # Statistics tracking
        self.statistics = ChunkMetadataFactory.create_statistics()
        
        # Extract configuration for logging
        config = get_config()
        chunk_size_val = getattr(self.chunking_strategy, 'chunk_size', config.chunking.chunk_size)
        overlap_val = getattr(self.chunking_strategy, 'overlap', config.chunking.overlap)
        
        logger.info(f"TextChunker initialized with components:")
        logger.info(f"  Token estimator: {type(self.token_estimator).__name__}")
        logger.info(f"  Chunking strategy: {self.chunking_strategy.get_strategy_name()}")
        logger.info(f"  Chunk size: {chunk_size_val}, Overlap: {overlap_val}")
        logger.info(f"  Only when necessary: {self.decision_maker.only_when_necessary}")
        logger.info(f"  Max sequence length: {self.decision_maker.max_sequence_length}")
    
    def chunk_text(self, text: str, doc_id: str = None) -> List[Dict[str, Any]]:
        """Return a single truncated chunk for the provided text."""
        if not text or not text.strip():
            logger.warning(f"Empty text for document: {doc_id}")
            return []

        cleaned_text = text.strip()
        truncated_text, metadata = self._truncate_text(cleaned_text)
        chunk_info = self.metadata_manager.create_single_chunk(
            text=truncated_text,
            doc_id=doc_id,
            num_words=metadata["truncated_num_tokens"],
            original_text=cleaned_text,
            additional_metadata=metadata,
        )

        self.statistics.add_chunk(chunk_info)
        return [chunk_info.to_dict()]
    
    def chunk_corpus(self, corpus: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
        """
        Chunk an entire corpus of documents, only chunking when necessary.
        
        Args:
            corpus: BEIR corpus format - Dict[doc_id, {"title": str, "text": str}]
            
        Returns:
            List of all chunks from all documents
        """
        if not corpus:
            logger.warning("Empty corpus provided")
            return []
        
        # Reset statistics for new corpus
        self.statistics.reset()
        
        all_chunks = []
        total_docs = len(corpus)
        
        for doc_id, doc_data in corpus.items():
            # Combine title and text
            title = doc_data.get("title", "")
            text = doc_data.get("text", "")
            
            # Create full document text
            full_text = self._combine_title_and_text(title, text)
            
            if not full_text:
                logger.warning(f"Empty document: {doc_id}")
                continue
            
            # Chunk the document
            doc_chunks = self.chunk_text(full_text, doc_id)
            
            # Add original document info to all chunks
            for chunk in doc_chunks:
                chunk["original_title"] = title
                chunk["original_text"] = text
            
            all_chunks.extend(doc_chunks)
        
        # Log summary
        stats = self.statistics.get_statistics()
        logger.info(f"Processed corpus: {total_docs} documents -> {len(all_chunks)} chunks")
        truncated_docs = sum(1 for chunk in all_chunks if chunk.get("was_truncated"))
        logger.info(f"Documents truncated to {self.max_tokens} tokens: {truncated_docs}/{total_docs}")
        
        return all_chunks
    
    def _combine_title_and_text(self, title: str, text: str) -> str:
        """
        Combine title and text into full document text.
        
        Args:
            title: Document title
            text: Document text
            
        Returns:
            Combined text
        """
        full_text = ""
        
        if title:
            full_text += title
        if title and text:
            full_text += " "
        if text:
            full_text += text
        
        return full_text.strip()

    def _truncate_text(self, text: str) -> Tuple[str, Dict[str, Any]]:
        """Truncate text to the configured max token budget."""
        tokens = text.split()
        original_count = len(tokens)
        if original_count <= self.max_tokens:
            return text, {
                "was_truncated": False,
                "original_num_tokens": original_count,
                "truncated_num_tokens": original_count,
                "truncation_limit": self.max_tokens,
            }
        truncated_tokens = tokens[: self.max_tokens]
        truncated_text = " ".join(truncated_tokens)
        return truncated_text, {
            "was_truncated": True,
            "original_num_tokens": original_count,
            "truncated_num_tokens": len(truncated_tokens),
            "truncation_limit": self.max_tokens,
        }
    
    def get_chunk_stats(self, chunks: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Get statistics about the chunks.
        
        Args:
            chunks: Optional list of chunks (will use internal statistics if None)
            
        Returns:
            Dictionary of statistics
        """
        if chunks is not None:
            # Create temporary statistics for provided chunks
            temp_stats = ChunkMetadataFactory.create_statistics()
            
            for chunk_dict in chunks:
                chunk_info = ChunkInfo.from_dict(chunk_dict)
                temp_stats.add_chunk(chunk_info)
            
            return temp_stats.get_statistics()
        
        # Use internal statistics
        return self.statistics.get_statistics()
    
    def get_chunking_report(self, detailed: bool = False) -> Dict[str, Any]:
        """
        Get a comprehensive chunking report.
        
        Args:
            detailed: Whether to include detailed information
            
        Returns:
            Report dictionary
        """
        report = ChunkingReport(self.statistics)
        
        if detailed:
            return report.generate_detailed_report()
        else:
            return report.generate_summary_report()
    
    def print_chunking_report(self, detailed: bool = False):
        """
        Print a formatted chunking report.
        
        Args:
            detailed: Whether to print detailed report
        """
        report = ChunkingReport(self.statistics)
        report.print_report(detailed)
    
    def get_chunking_info(self, text: str) -> Dict[str, Any]:
        """
        Get information about how text would be chunked.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with chunking information
        """
        decision_info = self.decision_maker.get_chunking_info(text)
        
        if decision_info["needs_chunking"]:
            context = ChunkingContext(
                text=text,
                strategy=self.chunking_strategy,
                token_estimator=self.token_estimator
            )
            
            chunks = context.get_chunks()
            context_info = context.get_info()
            
            return {
                **decision_info,
                "estimated_chunks": len(chunks),
                "strategy": self.chunking_strategy.get_strategy_name(),
                "context_info": context_info
            }
        
        return decision_info
    
    def configure_components(self, 
                           token_estimator: Optional[TokenEstimator] = None,
                           chunking_strategy: Optional[ChunkingStrategy] = None,
                           metadata_manager: Optional[ChunkMetadataManager] = None,
                           decision_maker: Optional[ChunkingDecisionMaker] = None):
        """
        Reconfigure components for different chunking behavior.
        
        Args:
            token_estimator: New token estimator
            chunking_strategy: New chunking strategy
            metadata_manager: New metadata manager
            decision_maker: New decision maker
        """
        if token_estimator is not None:
            self.token_estimator = token_estimator
        
        if chunking_strategy is not None:
            self.chunking_strategy = chunking_strategy
        
        if metadata_manager is not None:
            self.metadata_manager = metadata_manager
        
        if decision_maker is not None:
            self.decision_maker = decision_maker
        
        logger.info("TextChunker components reconfigured")
    
    def reset_statistics(self):
        """Reset chunking statistics"""
        self.statistics.reset()
        logger.debug("Chunking statistics reset")
    
    @classmethod
    def create_with_strategy(cls, strategy_name: str, **kwargs) -> 'TextChunker':
        """
        Create TextChunker with a specific strategy.
        
        Args:
            strategy_name: Name of the chunking strategy
            **kwargs: Additional arguments for configuration
            
        Returns:
            Configured TextChunker instance
        """
        token_estimator = TokenEstimatorFactory.get_default_estimator()
        chunking_strategy = ChunkingStrategyFactory.create_strategy(strategy_name, **kwargs)
        
        return cls(
            token_estimator=token_estimator,
            chunking_strategy=chunking_strategy
        )
    
    @classmethod
    def create_for_evaluation(cls, **kwargs) -> 'TextChunker':
        """
        Create TextChunker optimized for evaluation tasks.
        
        Args:
            **kwargs: Additional configuration arguments
            
        Returns:
            TextChunker configured for evaluation
        """
        # Use precise token estimation for evaluation
        token_estimator = TokenEstimatorFactory.create_estimator("precise")
        
        # Use sentence-aware chunking for better evaluation
        chunking_strategy = ChunkingStrategyFactory.create_strategy("sentence_aware", **kwargs)
        
        # Include timestamps for evaluation tracking
        metadata_manager = ChunkMetadataFactory.create_metadata_manager(include_timestamps=True)
        
        return cls(
            token_estimator=token_estimator,
            chunking_strategy=chunking_strategy,
            metadata_manager=metadata_manager
        )
    
    # Legacy property access for backward compatibility
    @property
    def chunk_size(self) -> int:
        """Get chunk size (backward compatibility)"""
        return getattr(self.chunking_strategy, 'chunk_size', None)
    
    @property
    def overlap(self) -> int:
        """Get overlap (backward compatibility)"""
        return getattr(self.chunking_strategy, 'overlap', None)
    
    @property
    def min_chunk_size(self) -> int:
        """Get min chunk size (backward compatibility)"""
        return getattr(self.chunking_strategy, 'min_chunk_size', None)
    
    @property
    def max_sequence_length(self) -> int:
        """Get max sequence length (backward compatibility)"""
        return self.decision_maker.max_sequence_length
    
    @property
    def only_when_necessary(self) -> bool:
        """Get only when necessary flag (backward compatibility)"""
        return self.decision_maker.only_when_necessary
