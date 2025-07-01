"""
IBM Granite Embedder
Handles text embedding using IBM Granite model with intelligent length handling.
Only chunks when text exceeds the 512 token limit.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModel
from pathlib import Path

from ..config import EMBEDDING_CONFIG, CHUNKING_CONFIG

logger = logging.getLogger(__name__)


class GraniteEmbedder:
    """
    IBM Granite embedder with intelligent text length handling.
    Avoids chunking unless absolutely necessary.
    """
    
    def __init__(self,
                 model_name: str = None,
                 device: str = None,
                 batch_size: int = None,
                 cache_dir: Path = None):
        """
        Initialize the Granite embedder.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use (auto, cpu, cuda)
            batch_size: Batch size for encoding
            cache_dir: Directory for model caching
        """
        self.model_name = model_name or EMBEDDING_CONFIG["model_name"]
        self.batch_size = batch_size or EMBEDDING_CONFIG["batch_size"]
        self.max_seq_length = EMBEDDING_CONFIG["max_seq_length"]
        
        # Auto-detect device
        if device == "auto" or device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Initializing Granite embedder: {self.model_name}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Max sequence length: {self.max_seq_length}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=cache_dir
        )
        
        self.model = AutoModel.from_pretrained(
            self.model_name,
            cache_dir=cache_dir
        )
        
        self.model.to(self.device)
        self.model.eval()
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        logger.info("Granite embedder initialized successfully")
    
    def get_embedding_dim(self) -> int:
        """Get the embedding dimension."""
        return self.model.config.hidden_size
    
    def _estimate_token_count(self, text: str) -> int:
        """
        Estimate token count without full tokenization (for efficiency).
        
        Args:
            text: Text to estimate
            
        Returns:
            Estimated token count
        """
        # Rough estimate: 1.3 tokens per word on average
        word_count = len(text.split())
        return int(word_count * CHUNKING_CONFIG["estimate_tokens_per_word"])
    
    def _needs_chunking(self, text: str) -> bool:
        """
        Check if text needs chunking based on token length.
        
        Args:
            text: Text to check
            
        Returns:
            True if chunking is needed
        """
        if not CHUNKING_CONFIG["only_when_necessary"]:
            return True  # Always chunk if config says so
            
        estimated_tokens = self._estimate_token_count(text)
        return estimated_tokens > self.max_seq_length
    
    def _chunk_long_text(self, text: str, doc_id: str = None) -> List[Dict[str, Any]]:
        """
        Chunk text that exceeds max sequence length.
        
        Args:
            text: Text to chunk
            doc_id: Document ID for tracking
            
        Returns:
            List of chunks with metadata
        """
        from ..data.chunker import TextChunker
        
        chunker = TextChunker(
            chunk_size=CHUNKING_CONFIG["chunk_size"],
            overlap=CHUNKING_CONFIG["overlap"],
            min_chunk_size=CHUNKING_CONFIG["min_chunk_size"]
        )
        
        chunks = chunker.chunk_text(text, doc_id)
        
        logger.info(f"Chunked long text ({self._estimate_token_count(text)} est. tokens) into {len(chunks)} chunks")
        return chunks
    
    def _embed_single_text(self, text: str) -> np.ndarray:
        """
        Embed a single text that fits within max sequence length.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt"
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
            
            # Use CLS token embedding (first token)
            embeddings = outputs.last_hidden_state[:, 0, :]
            
            # L2 normalize
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            
        return embeddings.cpu().numpy()[0]
    
    def embed_texts(self, 
                   texts: List[str], 
                   show_progress: bool = True,
                   handle_long_texts: bool = True) -> np.ndarray:
        """
        Embed a list of texts with intelligent length handling.
        
        Args:
            texts: List of texts to embed
            show_progress: Whether to show progress
            handle_long_texts: Whether to handle texts > 512 tokens
            
        Returns:
            Numpy array of embeddings
        """
        if not texts:
            return np.array([])
        
        embeddings = []
        chunked_texts_info = {}  # Track which texts were chunked
        
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(texts, desc="Embedding texts")
            except ImportError:
                iterator = texts
                if len(texts) > 10:
                    logger.info(f"Embedding {len(texts)} texts...")
        else:
            iterator = texts
        
        for i, text in enumerate(iterator):
            if handle_long_texts and self._needs_chunking(text):
                # Text is too long, need to chunk and average embeddings
                chunks = self._chunk_long_text(text, doc_id=f"text_{i}")
                
                chunk_embeddings = []
                for chunk in chunks:
                    chunk_embedding = self._embed_single_text(chunk["text"])
                    chunk_embeddings.append(chunk_embedding)
                
                # Average chunk embeddings
                if chunk_embeddings:
                    avg_embedding = np.mean(chunk_embeddings, axis=0)
                    # Re-normalize after averaging
                    avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
                    embeddings.append(avg_embedding)
                    chunked_texts_info[i] = len(chunks)
                else:
                    # Fallback: embed truncated text
                    embeddings.append(self._embed_single_text(text))
            else:
                # Text fits within limits, embed directly
                embeddings.append(self._embed_single_text(text))
        
        if chunked_texts_info:
            logger.info(f"Chunked {len(chunked_texts_info)} texts due to length > {self.max_seq_length} tokens")
            for text_idx, num_chunks in chunked_texts_info.items():
                logger.debug(f"  Text {text_idx}: {num_chunks} chunks")
        
        return np.array(embeddings)
    
    def embed_chunks(self, 
                    chunks: List[Dict[str, Any]], 
                    cache_key: str = None,
                    show_progress: bool = True) -> np.ndarray:
        """
        Embed pre-processed chunks.
        
        Args:
            chunks: List of chunk dictionaries with 'text' field
            cache_key: Key for caching (not implemented yet)
            show_progress: Whether to show progress
            
        Returns:
            Numpy array of embeddings
        """
        texts = [chunk["text"] for chunk in chunks]
        return self.embed_texts(texts, show_progress=show_progress, handle_long_texts=False)
    
    def embed_queries(self, 
                     queries: Dict[str, str], 
                     cache_key: str = None,
                     show_progress: bool = True) -> Dict[str, np.ndarray]:
        """
        Embed queries from BEIR format.
        
        Args:
            queries: Dict mapping query_id to query_text
            cache_key: Key for caching
            show_progress: Whether to show progress
            
        Returns:
            Dict mapping query_id to embedding
        """
        query_texts = list(queries.values())
        query_ids = list(queries.keys())
        
        embeddings = self.embed_texts(query_texts, show_progress=show_progress)
        
        return {qid: emb for qid, emb in zip(query_ids, embeddings)} 