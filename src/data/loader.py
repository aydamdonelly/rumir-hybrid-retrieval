"""
BEIR Dataset Loader
Handles downloading and loading BEIR datasets with consistent interface.
Supports ALL available BEIR datasets and loads ALL qrels.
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
    Supports all available BEIR datasets and loads ALL qrels.
    """
    
    def __init__(self, data_dir: Path = DATASETS_DIR):
        """
        Initialize the BEIR data loader.
        
        Args:
            data_dir: Directory to store downloaded datasets
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        logger.info(f"BEIRDataLoader initialized with {len(ALL_DATASETS)} available datasets")
        
    def load_dataset(self, dataset_name: str, split: str = "test") -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, Dict[str, int]]]:
        """
        Load a BEIR dataset. Downloads if not already cached.
        Loads ALL qrels to ensure complete evaluation.
        
        Args:
            dataset_name: Name of the BEIR dataset (e.g., 'msmarco', 'nq')
            split: Dataset split to load (default: 'test')
            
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
                # Try alternative download methods for some datasets
                if self._try_alternative_download(beir_name, dataset_path):
                    logger.info(f"Successfully downloaded {beir_name} via alternative method")
                else:
                    raise
        
        # Load the dataset
        logger.info(f"Loading dataset: {beir_name} from {dataset_path}")
        
        try:
            # Load with specified split
            corpus, queries, qrels = GenericDataLoader(data_folder=str(dataset_path)).load(split=split)
        except Exception as e:
            logger.warning(f"Failed to load split '{split}' for {beir_name}: {e}")
            # Try loading with different splits if 'test' fails
            if split == "test":
                logger.info("Trying alternative splits...")
                for alt_split in ["dev", "train", "validation"]:
                    try:
                        corpus, queries, qrels = GenericDataLoader(data_folder=str(dataset_path)).load(split=alt_split)
                        logger.info(f"Successfully loaded {beir_name} with '{alt_split}' split")
                        break
                    except:
                        continue
                else:
                    # If all splits fail, try loading without specifying split
                    try:
                        loader = GenericDataLoader(data_folder=str(dataset_path))
                        corpus, queries, qrels = loader.load()
                        logger.info(f"Successfully loaded {beir_name} with default split")
                    except Exception as final_e:
                        logger.error(f"Failed to load {beir_name} with any split: {final_e}")
                        raise
            else:
                raise
        
        # Ensure we have ALL qrels - sometimes datasets have incomplete qrels
        logger.info(f"Loaded {beir_name}: {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels")
        
        # Validate qrels completeness
        total_relevance_judgments = sum(len(query_rels) for query_rels in qrels.values())
        logger.info(f"Total relevance judgments: {total_relevance_judgments}")
        
        # Warn if qrels seem incomplete
        if len(qrels) < len(queries):
            logger.warning(f"Qrels incomplete: {len(qrels)} qrels for {len(queries)} queries")
            logger.warning("Some queries may not have relevance judgments")
        
        return corpus, queries, qrels
    
    def _try_alternative_download(self, beir_name: str, dataset_path: Path) -> bool:
        """
        Try alternative download methods for datasets that might not be available via standard BEIR download.
        
        Args:
            beir_name: BEIR dataset name
            dataset_path: Target path for dataset
            
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"Attempting alternative download for {beir_name}")
        
        # For some datasets, we might need to use different download methods
        alternative_urls = {
            "bioasq": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/bioasq.zip",
            "signal1m": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/signal1m.zip",
            # Add more alternative URLs as needed
        }
        
        if beir_name in alternative_urls:
            try:
                data_path = util.download_and_unzip(alternative_urls[beir_name], str(self.data_dir))
                return True
            except Exception as e:
                logger.error(f"Alternative download failed for {beir_name}: {e}")
        
        return False
    
    def get_dataset_info(self, dataset_name: str) -> Dict[str, Any]:
        """
        Get basic information about a dataset without loading the full data.
        
        Args:
            dataset_name: Name of the BEIR dataset
            
        Returns:
            Dict with dataset statistics
        """
        corpus, queries, qrels = self.load_dataset(dataset_name)
        
        # Calculate comprehensive statistics
        total_relevance = sum(sum(rel_scores.values()) for rel_scores in qrels.values())
        avg_query_len = sum(len(q.split()) for q in queries.values()) / len(queries) if queries else 0
        avg_doc_len = sum(len((doc.get("title", "") + " " + doc.get("text", "")).split()) 
                         for doc in corpus.values()) / len(corpus) if corpus else 0
        
        # Analyze qrels distribution
        qrel_stats = self._analyze_qrels(qrels)
        
        return {
            "dataset_name": dataset_name,
            "beir_name": ALL_DATASETS[dataset_name],
            "num_documents": len(corpus),
            "num_queries": len(queries),
            "num_qrels": len(qrels),
            "total_relevance_scores": total_relevance,
            "avg_query_length_words": round(avg_query_len, 2),
            "avg_document_length_words": round(avg_doc_len, 2),
            "qrel_statistics": qrel_stats,
            "qrels_completeness": len(qrels) / len(queries) if queries else 0
        }
    
    def _analyze_qrels(self, qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
        """
        Analyze qrels distribution and statistics.
        
        Args:
            qrels: Qrels dictionary
            
        Returns:
            Statistics about qrels
        """
        if not qrels:
            return {"total_judgments": 0}
        
        # Count judgments by relevance level
        relevance_counts = {}
        total_judgments = 0
        
        for query_id, query_rels in qrels.items():
            for doc_id, relevance in query_rels.items():
                relevance_counts[relevance] = relevance_counts.get(relevance, 0) + 1
                total_judgments += 1
        
        # Calculate average relevant documents per query
        relevant_per_query = [len(query_rels) for query_rels in qrels.values()]
        avg_relevant_per_query = sum(relevant_per_query) / len(relevant_per_query) if relevant_per_query else 0
        
        return {
            "total_judgments": total_judgments,
            "relevance_level_distribution": relevance_counts,
            "avg_relevant_docs_per_query": round(avg_relevant_per_query, 2),
            "min_relevant_docs_per_query": min(relevant_per_query) if relevant_per_query else 0,
            "max_relevant_docs_per_query": max(relevant_per_query) if relevant_per_query else 0,
            "queries_with_judgments": len(qrels)
        }
    
    def load_all_datasets(self) -> Dict[str, Tuple[Dict, Dict, Dict]]:
        """
        Load all configured datasets.
        
        Returns:
            Dict mapping dataset_name to (corpus, queries, qrels) tuples
        """
        datasets = {}
        failed_datasets = []
        
        for name in ALL_DATASETS.keys():
            logger.info(f"Loading dataset: {name}")
            try:
                datasets[name] = self.load_dataset(name)
                logger.info(f"✅ Successfully loaded {name}")
            except Exception as e:
                logger.error(f"❌ Failed to load {name}: {e}")
                failed_datasets.append(name)
                continue
        
        if failed_datasets:
            logger.warning(f"Failed to load datasets: {failed_datasets}")
        
        logger.info(f"Successfully loaded {len(datasets)}/{len(ALL_DATASETS)} datasets")
        return datasets
    
    def list_available_datasets(self) -> Dict[str, str]:
        """
        List all available BEIR datasets.
        
        Returns:
            Dictionary mapping dataset name to BEIR name
        """
        return ALL_DATASETS.copy()
    
    def validate_qrels_completeness(self, dataset_name: str) -> Dict[str, Any]:
        """
        Validate that all qrels are properly loaded for a dataset.
        
        Args:
            dataset_name: Name of dataset to validate
            
        Returns:
            Validation report
        """
        corpus, queries, qrels = self.load_dataset(dataset_name)
        
        # Check for queries without qrels
        queries_without_qrels = set(queries.keys()) - set(qrels.keys())
        
        # Check for qrels pointing to non-existent documents
        invalid_doc_refs = set()
        for query_id, query_rels in qrels.items():
            for doc_id in query_rels.keys():
                if doc_id not in corpus:
                    invalid_doc_refs.add(doc_id)
        
        return {
            "dataset_name": dataset_name,
            "total_queries": len(queries),
            "queries_with_qrels": len(qrels),
            "queries_without_qrels": list(queries_without_qrels),
            "qrels_completeness_ratio": len(qrels) / len(queries) if queries else 0,
            "invalid_document_references": list(invalid_doc_refs),
            "qrels_valid": len(invalid_doc_refs) == 0,
            "all_qrels_loaded": len(queries_without_qrels) == 0
        } 