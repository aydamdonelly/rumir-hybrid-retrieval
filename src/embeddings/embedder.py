import logging
from typing import List, Dict, Any, Optional
import numpy as np
from tqdm import tqdm

from sentence_transformers import SentenceTransformer
import torch

from ..config import get_config

logger = logging.getLogger(__name__)


class GraniteEmbedder:
    def __init__(self,
                 model_name: str = None,
                 batch_size: int = None,
                 max_seq_length: int = None,
                 device: str = None):
        config = get_config()
        
        self.model_name = model_name or "ibm-granite/granite-embedding-30m-english"
        self.batch_size = batch_size or 32
        self.max_seq_length = max_seq_length or 512
        
        if device == "auto" or device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"  
            else:
                device = "cpu"
        self.device = device
        
        # Model loading (lazy)
        self._model = None
        
        logger.info(f"GraniteEmbedder initialized:")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Batch size: {self.batch_size}")
    
    @property
    def model(self):
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._model.max_seq_length = self.max_seq_length
            logger.info(f"Model loaded successfully on {self.device}")
        return self._model
    
    def get_embedding_dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([])
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} texts")
        
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            
            logger.info(f"Generated embeddings: {embeddings.shape}")
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def embed_documents(self, documents: List[Dict[str, Any]], cache_key: str = None) -> np.ndarray:
        texts = [doc['text'] for doc in documents if 'text' in doc]
        
        if not texts:
            logger.warning("No texts found in documents")
            return np.array([])
        
        return self.embed_texts(texts)
    
    # Backward compatibility method
    def embed_chunks(self, chunks: List[Dict[str, Any]], cache_key: str = None) -> np.ndarray:
        return self.embed_documents(chunks, cache_key)
    
    def embed_queries(self, queries: Dict[str, str], cache_key: str = None) -> Dict[str, np.ndarray]:
        if not queries:
            return {}
        
        query_ids = list(queries.keys())
        query_texts = [queries[qid] for qid in query_ids]
        
        # Generate embeddings
        embeddings = self.embed_texts(query_texts)
        
        # Map back to query IDs
        return {qid: emb for qid, emb in zip(query_ids, embeddings)}