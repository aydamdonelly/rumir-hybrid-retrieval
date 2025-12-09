"""
Simple Token Estimator for Text Chunking
Handles basic token counting for chunking decisions.
"""

import logging

logger = logging.getLogger(__name__)


class SimpleTokenEstimator:
    """
    Simple token estimator using a fixed tokens-per-word ratio.
    Fast and sufficient for chunking decisions.
    """
    
    def __init__(self, tokens_per_word: float = 1.3):
        """
        Initialize the simple token estimator.
        
        Args:
            tokens_per_word: Average tokens per word (default: 1.3 based on empirical data)
        """
        self.tokens_per_word = tokens_per_word
        logger.debug(f"SimpleTokenEstimator initialized with tokens_per_word={self.tokens_per_word}")
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count using word count * tokens_per_word ratio.
        
        Args:
            text: Text to estimate tokens for
            
        Returns:
            Estimated token count
        """
        if not text:
            return 0
        
        # Simple word count (split on whitespace)
        word_count = len(text.split())
        estimated_tokens = int(word_count * self.tokens_per_word)
        
        logger.debug(f"Estimated {estimated_tokens} tokens for {word_count} words")
        return estimated_tokens


class ChunkingDecisionMaker:
    """Makes decisions about whether text needs chunking"""
    
    def __init__(self, token_estimator: SimpleTokenEstimator, 
                 max_sequence_length: int = 512, 
                 only_when_necessary: bool = True):
        """
        Initialize decision maker.
        
        Args:
            token_estimator: Token estimator to use
            max_sequence_length: Maximum tokens before chunking
            only_when_necessary: Only chunk when exceeding limit
        """
        self.token_estimator = token_estimator
        self.max_sequence_length = max_sequence_length
        self.only_when_necessary = only_when_necessary
        
        logger.debug(f"ChunkingDecisionMaker initialized: max_length={max_sequence_length}, only_when_necessary={only_when_necessary}")
    
    def should_chunk(self, text: str) -> bool:
        """
        Decide if text should be chunked.
        
        Args:
            text: Text to evaluate
            
        Returns:
            True if text should be chunked, False otherwise
        """
        if not self.only_when_necessary:
            return True
        
        estimated_tokens = self.token_estimator.estimate_tokens(text)
        should_chunk = estimated_tokens > self.max_sequence_length
        
        logger.debug(f"Text with {estimated_tokens} estimated tokens: should_chunk={should_chunk}")
        return should_chunk