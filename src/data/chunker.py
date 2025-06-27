"""
Text Chunker
Handles splitting documents into overlapping chunks for better retrieval granularity.
"""

import logging
from typing import Dict, List, Tuple, Any
import re

from ..config import CHUNKING_CONFIG

logger = logging.getLogger(__name__)


class TextChunker:
    """
    Handles chunking of documents into overlapping text segments.
    """
    
    def __init__(self, 
                 chunk_size: int = None,
                 overlap: int = None, 
                 min_chunk_size: int = None):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Number of words per chunk (default from config)
            overlap: Number of words to overlap between chunks (default from config)
            min_chunk_size: Minimum words in a chunk (default from config)
        """
        self.chunk_size = chunk_size or CHUNKING_CONFIG["chunk_size"]
        self.overlap = overlap or CHUNKING_CONFIG["overlap"]  
        self.min_chunk_size = min_chunk_size or CHUNKING_CONFIG["min_chunk_size"]
        
        logger.info(f"TextChunker initialized: chunk_size={self.chunk_size}, "
                   f"overlap={self.overlap}, min_chunk_size={self.min_chunk_size}")
    
    def chunk_text(self, text: str, doc_id: str = None) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            doc_id: Document ID for tracking
            
        Returns:
            List of chunk dictionaries with keys: text, doc_id, chunk_id, start_word, end_word
        """
        # Clean and tokenize text
        words = self._tokenize(text)
        
        if len(words) <= self.chunk_size:
            # Document is smaller than chunk size, return as single chunk
            return [{
                "text": text.strip(),
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}_0" if doc_id else "0",
                "start_word": 0,
                "end_word": len(words),
                "num_words": len(words)
            }]
        
        chunks = []
        chunk_idx = 0
        start_idx = 0
        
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
                "chunk_id": f"{doc_id}_{chunk_idx}" if doc_id else str(chunk_idx),
                "start_word": start_idx,
                "end_word": end_idx,
                "num_words": len(chunk_words)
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
        Chunk an entire corpus of documents.
        
        Args:
            corpus: BEIR corpus format - Dict[doc_id, {"title": str, "text": str}]
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        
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
                
            # Chunk the document
            doc_chunks = self.chunk_text(full_text, doc_id)
            
            # Add original document info
            for chunk in doc_chunks:
                chunk["original_title"] = title
                chunk["original_text"] = text
                
            all_chunks.extend(doc_chunks)
        
        logger.info(f"Chunked corpus: {len(corpus)} documents -> {len(all_chunks)} chunks")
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
            
        chunk_sizes = [chunk["num_words"] for chunk in chunks]
        
        return {
            "num_chunks": len(chunks),
            "avg_chunk_size": sum(chunk_sizes) / len(chunk_sizes),
            "min_chunk_size": min(chunk_sizes),
            "max_chunk_size": max(chunk_sizes),
            "total_words": sum(chunk_sizes),
            "unique_documents": len(set(chunk["doc_id"] for chunk in chunks if chunk["doc_id"]))
        } 