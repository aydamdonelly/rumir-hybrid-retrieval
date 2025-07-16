"""
Token Estimator for Text Chunking
Handles token counting and estimation for different text processing needs.
"""

import logging
import re
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod

from ..config import get_config

logger = logging.getLogger(__name__)


class TokenEstimator(ABC):
    """Abstract base class for token estimation strategies"""
    
    @abstractmethod
    def estimate_tokens(self, text: str) -> int:
        """Estimate the number of tokens in text"""
        pass
    
    @abstractmethod
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words/tokens"""
        pass


class SimpleTokenEstimator(TokenEstimator):
    """Simple token estimator using word counting with multiplier"""
    
    def __init__(self, tokens_per_word: float = None):
        """
        Initialize simple token estimator.
        
        Args:
            tokens_per_word: Average tokens per word ratio (default from config)
        """
        config = get_config()
        self.tokens_per_word = tokens_per_word or config.chunking.estimate_tokens_per_word
        
        logger.debug(f"SimpleTokenEstimator initialized with tokens_per_word={self.tokens_per_word}")
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count using word count approximation.
        
        Args:
            text: Text to estimate tokens for
            
        Returns:
            Estimated token count
        """
        if not text:
            return 0
        
        word_count = len(text.split())
        return int(word_count * self.tokens_per_word)
    
    def tokenize(self, text: str) -> List[str]:
        """
        Simple word tokenization using regex.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of words
        """
        if not text:
            return []
        
        # Basic tokenization - split on whitespace and punctuation
        words = re.findall(r'\b\w+\b', text.lower())
        return words
    
    def get_word_count(self, text: str) -> int:
        """
        Get actual word count in text.
        
        Args:
            text: Text to count words in
            
        Returns:
            Word count
        """
        return len(self.tokenize(text))


class PreciseTokenEstimator(TokenEstimator):
    """More precise token estimator using character-based heuristics"""
    
    def __init__(self, 
                 chars_per_token: float = 4.0,
                 punctuation_weight: float = 0.5,
                 whitespace_weight: float = 0.1):
        """
        Initialize precise token estimator.
        
        Args:
            chars_per_token: Average characters per token
            punctuation_weight: Weight for punctuation tokens
            whitespace_weight: Weight for whitespace tokens
        """
        self.chars_per_token = chars_per_token
        self.punctuation_weight = punctuation_weight
        self.whitespace_weight = whitespace_weight
        
        logger.debug(f"PreciseTokenEstimator initialized with chars_per_token={chars_per_token}")
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count using character-based analysis.
        
        Args:
            text: Text to estimate tokens for
            
        Returns:
            Estimated token count
        """
        if not text:
            return 0
        
        # Count different types of characters
        char_count = len(text)
        punct_count = len(re.findall(r'[^\w\s]', text))
        space_count = len(re.findall(r'\s', text))
        
        # Estimate based on character composition
        base_tokens = char_count / self.chars_per_token
        punct_tokens = punct_count * self.punctuation_weight
        space_tokens = space_count * self.whitespace_weight
        
        return int(base_tokens + punct_tokens + space_tokens)
    
    def tokenize(self, text: str) -> List[str]:
        """
        Enhanced tokenization preserving more text structure.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        if not text:
            return []
        
        # More sophisticated tokenization
        # Split on whitespace but preserve punctuation
        tokens = re.findall(r'\b\w+\b|[^\w\s]', text.lower())
        return tokens


class AdaptiveTokenEstimator(TokenEstimator):
    """Adaptive token estimator that learns from text patterns"""
    
    def __init__(self):
        """Initialize adaptive token estimator"""
        self.simple_estimator = SimpleTokenEstimator()
        self.precise_estimator = PreciseTokenEstimator()
        self.samples = []
        self.max_samples = 100
        
        logger.debug("AdaptiveTokenEstimator initialized")
    
    def add_sample(self, text: str, actual_tokens: int):
        """
        Add a sample for improving estimation accuracy.
        
        Args:
            text: Sample text
            actual_tokens: Actual token count for this text
        """
        if len(self.samples) >= self.max_samples:
            self.samples.pop(0)  # Remove oldest sample
        
        self.samples.append({
            'text': text,
            'actual_tokens': actual_tokens,
            'word_count': len(text.split()),
            'char_count': len(text)
        })
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate tokens using adaptive approach.
        
        Args:
            text: Text to estimate tokens for
            
        Returns:
            Estimated token count
        """
        if not text:
            return 0
        
        # If we have samples, use them to improve estimation
        if self.samples:
            # Calculate average tokens per word from samples
            total_tokens = sum(sample['actual_tokens'] for sample in self.samples)
            total_words = sum(sample['word_count'] for sample in self.samples)
            
            if total_words > 0:
                avg_tokens_per_word = total_tokens / total_words
                word_count = len(text.split())
                return int(word_count * avg_tokens_per_word)
        
        # Fallback to simple estimation
        return self.simple_estimator.estimate_tokens(text)
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize using the simple tokenizer.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        return self.simple_estimator.tokenize(text)
    
    def get_estimation_stats(self) -> Dict[str, Any]:
        """
        Get statistics about estimation accuracy.
        
        Returns:
            Dictionary with estimation statistics
        """
        if not self.samples:
            return {"samples": 0, "accuracy": "unknown"}
        
        # Calculate accuracy metrics
        total_error = 0
        for sample in self.samples:
            estimated = self.estimate_tokens(sample['text'])
            actual = sample['actual_tokens']
            error = abs(estimated - actual) / actual if actual > 0 else 0
            total_error += error
        
        avg_error = total_error / len(self.samples)
        accuracy = max(0, 1 - avg_error)
        
        return {
            "samples": len(self.samples),
            "accuracy": f"{accuracy:.2%}",
            "avg_error": f"{avg_error:.2%}"
        }


class TokenEstimatorFactory:
    """Factory for creating token estimators"""
    
    @staticmethod
    def create_estimator(estimator_type: str = "simple", **kwargs) -> TokenEstimator:
        """
        Create a token estimator of the specified type.
        
        Args:
            estimator_type: Type of estimator to create
            **kwargs: Additional arguments for the estimator
            
        Returns:
            TokenEstimator instance
        """
        if estimator_type == "simple":
            return SimpleTokenEstimator(**kwargs)
        elif estimator_type == "precise":
            return PreciseTokenEstimator(**kwargs)
        elif estimator_type == "adaptive":
            return AdaptiveTokenEstimator()
        else:
            raise ValueError(f"Unknown estimator type: {estimator_type}")
    
    @staticmethod
    def get_default_estimator() -> TokenEstimator:
        """Get the default token estimator from config"""
        config = get_config()
        estimator_type = getattr(config.chunking, 'token_estimator', 'simple')
        return TokenEstimatorFactory.create_estimator(estimator_type)


class ChunkingDecisionMaker:
    """Makes decisions about whether text needs chunking"""
    
    def __init__(self, 
                 token_estimator: TokenEstimator,
                 max_sequence_length: int = None,
                 only_when_necessary: bool = None):
        """
        Initialize chunking decision maker.
        
        Args:
            token_estimator: Token estimator to use
            max_sequence_length: Maximum sequence length before chunking
            only_when_necessary: Only chunk when text exceeds max length
        """
        self.token_estimator = token_estimator
        
        config = get_config()
        self.max_sequence_length = max_sequence_length or config.chunking.max_sequence_length
        self.only_when_necessary = only_when_necessary if only_when_necessary is not None else config.chunking.only_when_necessary
        
        logger.debug(f"ChunkingDecisionMaker initialized: max_seq_len={self.max_sequence_length}, "
                    f"only_when_necessary={self.only_when_necessary}")
    
    def needs_chunking(self, text: str) -> bool:
        """
        Determine if text needs chunking.
        
        Args:
            text: Text to check
            
        Returns:
            True if text needs chunking
        """
        if not text:
            return False
        
        if not self.only_when_necessary:
            return True  # Always chunk if config says so
        
        estimated_tokens = self.token_estimator.estimate_tokens(text)
        return estimated_tokens > self.max_sequence_length
    
    def get_chunking_info(self, text: str) -> Dict[str, Any]:
        """
        Get detailed information about chunking decision.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with chunking information
        """
        if not text:
            return {
                "needs_chunking": False,
                "reason": "empty_text",
                "estimated_tokens": 0,
                "word_count": 0
            }
        
        estimated_tokens = self.token_estimator.estimate_tokens(text)
        word_count = self.token_estimator.get_word_count(text) if hasattr(self.token_estimator, 'get_word_count') else len(text.split())
        needs_chunking = self.needs_chunking(text)
        
        if not self.only_when_necessary:
            reason = "always_chunk_enabled"
        elif estimated_tokens > self.max_sequence_length:
            reason = "exceeds_max_length"
        else:
            reason = "within_limits"
        
        return {
            "needs_chunking": needs_chunking,
            "reason": reason,
            "estimated_tokens": estimated_tokens,
            "word_count": word_count,
            "max_sequence_length": self.max_sequence_length,
            "only_when_necessary": self.only_when_necessary
        }