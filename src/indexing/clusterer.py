"""
Corpus Clustering Module
Handles clustering of documents/chunks using TF-IDF and MiniBatchKMeans.
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans
import numpy as np

from ..config import CLUSTERING_CONFIG, RESULTS_DIR

logger = logging.getLogger(__name__)


class CorpusClusterer:
    """
    Handles clustering of text chunks.
    - Creates TF-IDF vectors from text.
    - Uses MiniBatchKMeans for scalable clustering.
    - Saves trained models for reuse.
    """
    
    def __init__(self, 
                 dataset_name: str,
                 n_clusters: int = None,
                 batch_size: int = None,
                 random_state: int = None):
        """
        Initialize the CorpusClusterer.
        
        Args:
            dataset_name: Name of the dataset being processed.
            n_clusters: Number of clusters to create.
            batch_size: Batch size for MiniBatchKMeans.
            random_state: Random state for reproducibility.
        """
        self.dataset_name = dataset_name
        self.n_clusters = n_clusters or CLUSTERING_CONFIG["n_clusters"]
        self.batch_size = batch_size or CLUSTERING_CONFIG["batch_size"]
        self.random_state = random_state or CLUSTERING_CONFIG["random_state"]
        
        # Setup model directory
        self.model_dir = RESULTS_DIR / self.dataset_name / CLUSTERING_CONFIG["model_dir_name"]
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # File paths for saved models
        self.vectorizer_path = self.model_dir / "tfidf_vectorizer.pkl"
        self.kmeans_path = self.model_dir / "kmeans_model.pkl"
        
        logger.info(f"CorpusClusterer initialized for '{dataset_name}'")
        logger.info(f"  - Clusters: {self.n_clusters}")
        logger.info(f"  - Model save directory: {self.model_dir}")
    
    def cluster_chunks(self, chunks: List[Dict[str, Any]], force_retrain: bool = False) -> List[Dict[str, Any]]:
        """
        Cluster a list of text chunks and assign a cluster_id to each.
        
        Args:
            chunks: A list of chunk dictionaries, each with a "text" key.
            force_retrain: If True, retrain models even if they exist.
            
        Returns:
            The same list of chunks, with a "cluster_id" key added to each dictionary.
        """
        if not chunks:
            logger.warning("Chunk list is empty, skipping clustering.")
            return []
            
        texts = [chunk["text"] for chunk in chunks]
        
        # Vectorize text
        logger.info("Vectorizing text with TF-IDF...")
        vectorizer = TfidfVectorizer(stop_words='english')
        X = vectorizer.fit_transform(texts)
        
        logger.info(f"TF-IDF matrix created with shape: {X.shape}")
        
        # Save the vectorizer
        with open(self.vectorizer_path, 'wb') as f:
            pickle.dump(vectorizer, f)
        logger.info(f"Saved TF-IDF vectorizer to {self.vectorizer_path}")
        
        # Perform clustering
        logger.info("Performing MiniBatchKMeans clustering...")
        kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            init='k-means++',
            batch_size=self.batch_size,
            random_state=self.random_state,
            reassignment_ratio=0.01,
            max_iter=300
        )
        
        kmeans.fit(X)
        logger.info("Clustering complete.")
        
        # Save the KMeans model
        with open(self.kmeans_path, 'wb') as f:
            pickle.dump(kmeans, f)
        logger.info(f"Saved KMeans model to {self.kmeans_path}")
        
        # Assign cluster IDs to chunks
        labels = kmeans.labels_
        for i, chunk in enumerate(chunks):
            chunk['cluster_id'] = int(labels[i])
            
        self._log_cluster_distribution(labels)
        
        return chunks
        
    def _log_cluster_distribution(self, labels: np.ndarray):
        """Log statistics about cluster sizes."""
        if labels is None or len(labels) == 0:
            return
            
        unique, counts = np.unique(labels, return_counts=True)
        distribution = dict(zip(unique, counts))
        
        logger.info("Cluster distribution:")
        logger.info(f"  - Total clusters: {len(distribution)}")
        logger.info(f"  - Avg docs per cluster: {np.mean(counts):.2f}")
        logger.info(f"  - Min docs in a cluster: {np.min(counts)}")
        logger.info(f"  - Max docs in a cluster: {np.max(counts)}")
        
    def load_models(self):
        """
        Load the trained vectorizer and KMeans model from disk.
        
        Returns:
            A tuple of (vectorizer, kmeans_model), or (None, None) if not found.
        """
        try:
            with open(self.vectorizer_path, 'rb') as f:
                vectorizer = pickle.load(f)
            
            with open(self.kmeans_path, 'rb') as f:
                kmeans_model = pickle.load(f)
                
            logger.info("Loaded clustering models from disk.")
            return vectorizer, kmeans_model
        except FileNotFoundError:
            logger.warning("Clustering models not found.")
            return None, None
            
    def predict_cluster(self, text: str, vectorizer, kmeans_model) -> int:
        """
        Predict the cluster for a single new text document.
        
        Args:
            text: The text to classify.
            vectorizer: A loaded TfidfVectorizer.
            kmeans_model: A loaded MiniBatchKMeans model.
            
        Returns:
            The predicted cluster ID.
        """
        if not vectorizer or not kmeans_model:
            raise ValueError("Vectorizer and KMeans model must be loaded or trained first.")
            
        vectorized_text = vectorizer.transform([text])
        predicted_cluster = kmeans_model.predict(vectorized_text)[0]
        return int(predicted_cluster) 