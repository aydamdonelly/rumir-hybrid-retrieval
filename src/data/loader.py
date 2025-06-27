"""
BEIR Dataset Loader
Handles downloading and loading BEIR datasets with consistent interface.
"""

import os
import logging
from typing import Dict, Tuple, Any
from pathlib import Path

from beir import util
from beir.datasets.data_loader import GenericDataLoader

from ..config import DATASETS_DIR, ALL_DATASETS

logger = logging.getLogger(__name__)


class BEIRDataLoader:
    """
    Handles loading BEIR datasets with automatic downloading and caching.
    """
    
    def __init__(self, data_dir: Path = DATASETS_DIR):
        """
        Initialize the BEIR data loader.
        
        Args:
            data_dir: Directory to store downloaded datasets
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
    def load_dataset(self, dataset_name: str) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, Dict[str, int]]]:
        """
        Load a BEIR dataset. Downloads if not already cached.
        
        Args:
            dataset_name: Name of the BEIR dataset (e.g., 'msmarco', 'nq')
            
        Returns:
            Tuple of (corpus, queries, qrels):
            - corpus: Dict[doc_id, {"title": str, "text": str}]
            - queries: Dict[query_id, query_text]
            - qrels: Dict[query_id, Dict[doc_id, relevance_score]]
        """
        if dataset_name not in ALL_DATASETS:
            raise ValueError(f"Dataset '{dataset_name}' not found. Available: {list(ALL_DATASETS.keys())}")
            
        # Use the BEIR dataset name
        beir_name = ALL_DATASETS[dataset_name]
        dataset_path = self.data_dir / beir_name
        
        # Download dataset if not exists
        if not dataset_path.exists():
            logger.info(f"Downloading dataset: {beir_name}")
            try:
                dataset_url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{beir_name}.zip"
                data_path = util.download_and_unzip(dataset_url, str(self.data_dir))
                logger.info(f"Downloaded to: {data_path}")
            except Exception as e:
                logger.error(f"Failed to download {beir_name}: {e}")
                raise
        
        # Load the dataset
        logger.info(f"Loading dataset: {beir_name} from {dataset_path}")
        corpus, queries, qrels = GenericDataLoader(data_folder=str(dataset_path)).load(split="test")
        
        logger.info(f"Loaded {beir_name}: {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels")
        return corpus, queries, qrels
    
    def get_dataset_info(self, dataset_name: str) -> Dict[str, Any]:
        """
        Get basic information about a dataset without loading the full data.
        
        Args:
            dataset_name: Name of the BEIR dataset
            
        Returns:
            Dict with dataset statistics
        """
        corpus, queries, qrels = self.load_dataset(dataset_name)
        
        # Calculate some basic statistics
        total_relevance = sum(sum(rel_scores.values()) for rel_scores in qrels.values())
        avg_query_len = sum(len(q.split()) for q in queries.values()) / len(queries)
        avg_doc_len = sum(len((doc.get("title", "") + " " + doc.get("text", "")).split()) 
                         for doc in corpus.values()) / len(corpus)
        
        return {
            "dataset_name": dataset_name,
            "beir_name": ALL_DATASETS[dataset_name],
            "num_documents": len(corpus),
            "num_queries": len(queries),
            "num_qrels": len(qrels),
            "total_relevance_scores": total_relevance,
            "avg_query_length_words": round(avg_query_len, 2),
            "avg_document_length_words": round(avg_doc_len, 2),
        }
    
    def load_all_datasets(self) -> Dict[str, Tuple[Dict, Dict, Dict]]:
        """
        Load all configured datasets.
        
        Returns:
            Dict mapping dataset_name to (corpus, queries, qrels) tuples
        """
        datasets = {}
        for name in ALL_DATASETS.keys():
            logger.info(f"Loading dataset: {name}")
            datasets[name] = self.load_dataset(name) 
        return datasets 