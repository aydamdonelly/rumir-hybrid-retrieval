"""
Text Chunker
Handles splitting documents into overlapping chunks ONLY when they exceed 512 tokens.
Preserves original document structure when possible.
"""

import logging
from typing import Dict, List, Tuple, Any
import re

from ..config import CHUNKING_CONFIG, EMBEDDING_CONFIG

logger = logging.getLogger(__name__)


class TextChunker:
    """
    Handles chunking of documents into overlapping text segments.
    Only chunks when text exceeds the maximum sequence length.
    """
    
    def __init__(self, 
                 chunk_size: int = None,
                 overlap: int = None, 
                 min_chunk_size: int = None,
                 max_sequence_length: int = None,
                 only_when_necessary: bool = None):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Number of words per chunk (default from config)
            overlap: Number of words to overlap between chunks (default from config)
            min_chunk_size: Minimum words in a chunk (default from config)
            max_sequence_length: Maximum sequence length before chunking (default from config)
            only_when_necessary: Only chunk when text exceeds max length (default from config)
        """
        self.chunk_size = chunk_size or CHUNKING_CONFIG["chunk_size"]
        self.overlap = overlap or CHUNKING_CONFIG["overlap"]  
        self.min_chunk_size = min_chunk_size or CHUNKING_CONFIG["min_chunk_size"]
        self.max_sequence_length = max_sequence_length or CHUNKING_CONFIG["max_sequence_length"]
        self.only_when_necessary = only_when_necessary if only_when_necessary is not None else CHUNKING_CONFIG["only_when_necessary"]
        self.tokens_per_word = CHUNKING_CONFIG["estimate_tokens_per_word"]
        
        logger.info(f"TextChunker initialized: chunk_size={self.chunk_size}, "
                   f"overlap={self.overlap}, min_chunk_size={self.min_chunk_size}")
        logger.info(f"Only chunk when necessary: {self.only_when_necessary}, max_seq_len={self.max_sequence_length}")
    
    def _estimate_token_count(self, text: str) -> int:
        """
        Estimate token count without full tokenization.
        
        Args:
            text: Text to estimate tokens for
            
        Returns:
            Estimated token count
        """
        word_count = len(text.split())
        return int(word_count * self.tokens_per_word)
    
    def _needs_chunking(self, text: str) -> bool:
        """
        Check if text needs chunking based on estimated token count.
        
        Args:
            text: Text to check
            
        Returns:
            True if text exceeds max sequence length
        """
        if not self.only_when_necessary:
            return True  # Always chunk if config says so
            
        estimated_tokens = self._estimate_token_count(text)
        return estimated_tokens > self.max_sequence_length
    
    def chunk_text(self, text: str, doc_id: str = None) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks only if necessary.
        
        Args:
            text: Text to chunk
            doc_id: Document ID for tracking
            
        Returns:
            List of chunk dictionaries with keys: text, doc_id, chunk_id, start_word, end_word, is_chunked
        """
        # Check if chunking is needed
        if not self._needs_chunking(text):
            # Return single "chunk" that is the entire document
            words = self._tokenize(text)
            return [{
                "text": text.strip(),
                "doc_id": doc_id,
                "chunk_id": doc_id,  # Same as doc_id for unchunked documents
                "start_word": 0,
                "end_word": len(words),
                "num_words": len(words),
                "is_chunked": False,  # Mark as not chunked
                "chunk_index": 0,
                "total_chunks": 1
            }]
        
        # Text is too long, need to chunk
        logger.debug(f"Chunking document {doc_id} ({self._estimate_token_count(text)} est. tokens)")
        
        # Clean and tokenize text
        words = self._tokenize(text)
        
        if len(words) <= self.chunk_size:
            # Document is smaller than chunk size after tokenization, return as single chunk
            return [{
                "text": text.strip(),
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}_chunk_0" if doc_id else "chunk_0",
                "start_word": 0,
                "end_word": len(words),
                "num_words": len(words),
                "is_chunked": True,  # Mark as chunked (even though it's just one chunk)
                "chunk_index": 0,
                "total_chunks": 1
            }]
        
        chunks = []
        chunk_idx = 0
        start_idx = 0
        
        # Calculate total chunks for metadata
        total_chunks = 0
        temp_start = 0
        while temp_start < len(words):
            temp_end = min(temp_start + self.chunk_size, len(words))
            temp_words = words[temp_start:temp_end]
            if len(temp_words) >= self.min_chunk_size or temp_end >= len(words):
                total_chunks += 1
            temp_start += self.chunk_size - self.overlap
            if temp_end >= len(words):
                break
        
        while start_idx < len(words):
            # Calculate end index for this chunk
            end_idx = min(start_idx + self.chunk_size, len(words))
            
            # Extract chunk words
            chunk_words = words[start_idx:end_idx]
            
            # Skip if chunk is too small (unless it's the last chunk)
            if len(chunk_words) < self.min_chunk_size and end_idx < len(words):
                start_idx += self.chunk_size - self.overlap
                continue
            
            # Reconstruct text (basic rejoining - could be improved)
            chunk_text = " ".join(chunk_words)
            
            chunks.append({
                "text": chunk_text.strip(),
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}_chunk_{chunk_idx}" if doc_id else f"chunk_{chunk_idx}",
                "start_word": start_idx,
                "end_word": end_idx,
                "num_words": len(chunk_words),
                "is_chunked": True,
                "chunk_index": chunk_idx,
                "total_chunks": total_chunks
            })
            
            chunk_idx += 1
            
            # Move to next chunk with overlap
            start_idx += self.chunk_size - self.overlap
            
            # Break if we've reached the end
            if end_idx >= len(words):
                break
        
        return chunks
    
    def chunk_corpus(self, corpus: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
        """
        Chunk an entire corpus of documents, only chunking when necessary.
        
        Args:
            corpus: BEIR corpus format - Dict[doc_id, {"title": str, "text": str}]
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        chunked_docs = 0
        total_docs = len(corpus)
        
        for doc_id, doc_data in corpus.items():
            # Combine title and text
            title = doc_data.get("title", "")
            text = doc_data.get("text", "")
            
            # Create full document text
            full_text = ""
            if title:
                full_text += title
            if title and text:
                full_text += " "
            if text:
                full_text += text
            
            if not full_text.strip():
                logger.warning(f"Empty document: {doc_id}")
                continue
                
            # Chunk the document (or return as single chunk if short enough)
            doc_chunks = self.chunk_text(full_text, doc_id)
            
            # Track if document was chunked
            if len(doc_chunks) > 1 or (len(doc_chunks) == 1 and doc_chunks[0]["is_chunked"]):
                chunked_docs += 1
            
            # Add original document info to all chunks
            for chunk in doc_chunks:
                chunk["original_title"] = title
                chunk["original_text"] = text
                
            all_chunks.extend(doc_chunks)
        
        logger.info(f"Processed corpus: {total_docs} documents -> {len(all_chunks)} chunks")
        logger.info(f"Documents requiring chunking: {chunked_docs}/{total_docs} ({chunked_docs/total_docs*100:.1f}%)")
        
        return all_chunks
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Simple word tokenization.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of words
        """
        # Basic tokenization - split on whitespace and punctuation
        # This is simple but should work reasonably well
        words = re.findall(r'\b\w+\b', text.lower())
        return words
    
    def get_chunk_stats(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about the chunks.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Dictionary of statistics
        """
        if not chunks:
            return {"num_chunks": 0}
            
        # Separate chunked and non-chunked documents
        chunked = [c for c in chunks if c.get("is_chunked", False)]
        non_chunked = [c for c in chunks if not c.get("is_chunked", False)]
        
        chunk_sizes = [chunk["num_words"] for chunk in chunks]
        unique_docs = len(set(chunk["doc_id"] for chunk in chunks if chunk["doc_id"]))
        
        return {
            "num_chunks": len(chunks),
            "num_chunked_documents": len(set(c["doc_id"] for c in chunked)),
            "num_non_chunked_documents": len(non_chunked),
            "chunked_vs_total": f"{len(set(c['doc_id'] for c in chunked))}/{unique_docs}",
            "avg_chunk_size": sum(chunk_sizes) / len(chunk_sizes),
            "min_chunk_size": min(chunk_sizes),
            "max_chunk_size": max(chunk_sizes),
            "total_words": sum(chunk_sizes),
            "unique_documents": unique_docs,
            "chunking_rate": len(set(c["doc_id"] for c in chunked)) / unique_docs * 100 if unique_docs > 0 else 0
        } 