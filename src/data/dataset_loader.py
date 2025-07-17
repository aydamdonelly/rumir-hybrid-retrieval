"""
Dataset Loader for BEIR Datasets
Handles loading of BEIR datasets with fallback mechanisms and robust error handling.
"""

import logging
from typing import Dict, Tuple, Any, List, Optional
from pathlib import Path

from beir.datasets.data_loader import GenericDataLoader

from ..config import get_config
from .dataset_downloader import DatasetDownloader
from .dataset_validator import DatasetValidator
from ..utils.error_handling import (
    ErrorReporter, ErrorCategory, FatalError, CriticalError, RecoverableError,
    handle_errors, create_error_context
)

logger = logging.getLogger(__name__)


class DatasetLoader:
    """
    Handles loading of BEIR datasets with automatic downloading and validation.
    Provides robust loading with fallback mechanisms for different dataset splits.
    """
    
    def __init__(self, 
                 downloader: Optional[DatasetDownloader] = None,
                 validator: Optional[DatasetValidator] = None,
                 auto_validate: bool = True):
        """
        Initialize the dataset loader.
        
        Args:
            downloader: Dataset downloader instance (creates new if None)
            validator: Dataset validator instance (creates new if None)
            auto_validate: Whether to automatically validate loaded datasets
        """
        self.downloader = downloader or DatasetDownloader()
        self.validator = validator or DatasetValidator()
        self.auto_validate = auto_validate
        
        # Load dataset configuration
        config = get_config()
        self.all_datasets = config.datasets.get_all_datasets()
        
        logger.info(f"DatasetLoader initialized with {len(self.all_datasets)} available datasets")
        logger.info(f"Auto-validation: {self.auto_validate}")
    
    def load_dataset(self, 
                    dataset_name: str, 
                    split: str = "test",
                    force_redownload: bool = False,
                    validate: Optional[bool] = None) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, Dict[str, int]]]:
        """
        Load a BEIR dataset with robust error handling and fallback mechanisms.
        
        Args:
            dataset_name: Name of the BEIR dataset (e.g., 'msmarco', 'nq')
            split: Dataset split to load (default: 'test')
            force_redownload: Force redownload even if dataset exists
            validate: Override auto_validate setting for this load
            
        Returns:
            Tuple of (corpus, queries, qrels):
            - corpus: Dict[doc_id, {"title": str, "text": str}]
            - queries: Dict[query_id, query_text]
            - qrels: Dict[query_id, Dict[doc_id, relevance_score]]
        """
        if dataset_name not in self.all_datasets:
            raise ValueError(f"Dataset '{dataset_name}' not found. Available: {list(self.all_datasets.keys())}")
        
        # Use the BEIR dataset name
        beir_name = self.all_datasets[dataset_name]
        
        # Download dataset if needed
        dataset_path = self.downloader.download_dataset(beir_name, force_redownload)
        logger.info(f"Dataset path: {dataset_path}")
        
        # Load the dataset with fallback mechanisms
        corpus, queries, qrels = self._load_with_fallback(dataset_path, split, beir_name)
        
        # Log loading results
        logger.info(f"Loaded {beir_name}: {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels")
        
        # Validate if requested
        should_validate = validate if validate is not None else self.auto_validate
        if should_validate:
            validation_result = self.validator.validate_dataset(corpus, queries, qrels, dataset_name)
            if validation_result["overall_status"] != "valid":
                logger.warning(f"Dataset {dataset_name} validation failed: {validation_result['overall_status']}")
                self._log_validation_issues(validation_result)
            else:
                logger.info(f"Dataset {dataset_name} validation passed")
        
        return corpus, queries, qrels
    
    def _load_with_fallback(self, 
                           dataset_path: Path, 
                           split: str, 
                           beir_name: str) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, Dict[str, int]]]:
        """
        Load dataset with fallback mechanisms for different splits.
        
        Args:
            dataset_path: Path to dataset directory
            split: Requested split
            beir_name: BEIR dataset name
            
        Returns:
            Tuple of (corpus, queries, qrels)
        """
        reporter = ErrorReporter(f"DatasetLoader-{beir_name}")
        
        # Try requested split first
        try:
            corpus, queries, qrels = GenericDataLoader(data_folder=str(dataset_path)).load(split=split)
            logger.info(f"Successfully loaded {beir_name} with '{split}' split")
            return corpus, queries, qrels
        except Exception as e:
            context = create_error_context(
                operation="load_primary_split",
                component=f"DatasetLoader-{beir_name}",
                parameters={"split": split, "dataset_path": str(dataset_path)}
            )
            error = RecoverableError(
                f"Failed to load split '{split}' for {beir_name}: {str(e)}",
                ErrorCategory.DATA_LOADING,
                context,
                e
            )
            reporter.report_error(error, should_raise=False)
            logger.warning(f"Failed to load split '{split}' for {beir_name}: {e}")
        
        # Try alternative splits if requested split fails
        if split == "test":
            alternative_splits = ["dev", "validation", "train"]
        elif split == "dev":
            alternative_splits = ["test", "validation", "train"]
        elif split == "train":
            alternative_splits = ["test", "dev", "validation"]
        else:
            alternative_splits = ["test", "dev", "train", "validation"]
        
        # Try each alternative split
        for alt_split in alternative_splits:
            try:
                corpus, queries, qrels = GenericDataLoader(data_folder=str(dataset_path)).load(split=alt_split)
                logger.info(f"Successfully loaded {beir_name} with '{alt_split}' split (fallback)")
                return corpus, queries, qrels
            except Exception as e:
                logger.debug(f"Failed to load split '{alt_split}' for {beir_name}: {e}")
                continue
        
        # Try loading without specifying split (use default)
        try:
            loader = GenericDataLoader(data_folder=str(dataset_path))
            corpus, queries, qrels = loader.load()
            logger.info(f"Successfully loaded {beir_name} with default split (fallback)")
            return corpus, queries, qrels
        except Exception as e:
            context = create_error_context(
                operation="load_default_split",
                component=f"DatasetLoader-{beir_name}",
                parameters={"dataset_path": str(dataset_path)}
            )
            error = CriticalError(
                f"Failed to load {beir_name} with default split: {str(e)}",
                ErrorCategory.DATA_LOADING,
                context,
                e
            )
            reporter.report_error(error, should_raise=False)
            logger.error(f"Failed to load {beir_name} with default split: {e}")
        
        # If all attempts fail, raise critical error
        context = create_error_context(
            operation="load_all_splits",
            component=f"DatasetLoader-{beir_name}",
            parameters={"attempted_splits": [split] + alternative_splits, "dataset_path": str(dataset_path)}
        )
        error = CriticalError(
            f"Failed to load {beir_name} with any available split",
            ErrorCategory.DATA_LOADING,
            context
        )
        reporter.report_error(error, should_raise=True)
    
    def _log_validation_issues(self, validation_result: Dict[str, Any]):
        """
        Log validation issues in a structured way.
        
        Args:
            validation_result: Validation result from DatasetValidator
        """
        for component_name, component_result in validation_result.items():
            if component_name.endswith("_validation") and isinstance(component_result, dict):
                if not component_result.get("is_valid", True):
                    issues = component_result.get("issues", [])
                    for issue in issues:
                        logger.warning(f"{component_name}: {issue}")
    
    def load_all_datasets(self, 
                         split: str = "test",
                         force_redownload: bool = False,
                         validate: Optional[bool] = None) -> Dict[str, Tuple[Dict, Dict, Dict]]:
        """
        Load all configured datasets.
        
        Args:
            split: Dataset split to load
            force_redownload: Force redownload for all datasets
            validate: Override auto_validate setting
            
        Returns:
            Dict mapping dataset_name to (corpus, queries, qrels) tuples
        """
        datasets = {}
        failed_datasets = []
        
        for dataset_name in self.all_datasets.keys():
            logger.info(f"Loading dataset: {dataset_name}")
            try:
                datasets[dataset_name] = self.load_dataset(
                    dataset_name, 
                    split=split, 
                    force_redownload=force_redownload,
                    validate=validate
                )
                logger.info(f"✅ Successfully loaded {dataset_name}")
            except Exception as e:
                logger.error(f"❌ Failed to load {dataset_name}: {e}")
                failed_datasets.append(dataset_name)
                continue
        
        if failed_datasets:
            logger.warning(f"Failed to load datasets: {failed_datasets}")
        
        logger.info(f"Successfully loaded {len(datasets)}/{len(self.all_datasets)} datasets")
        return datasets
    
    def get_dataset_info(self, dataset_name: str) -> Dict[str, Any]:
        """
        Get comprehensive information about a dataset.
        
        Args:
            dataset_name: Name of the BEIR dataset
            
        Returns:
            Dict with dataset statistics and information
        """
        if dataset_name not in self.all_datasets:
            raise ValueError(f"Dataset '{dataset_name}' not found. Available: {list(self.all_datasets.keys())}")
        
        beir_name = self.all_datasets[dataset_name]
        
        # Get download information
        download_info = self.downloader.get_download_info(beir_name)
        
        # If dataset is not downloaded, return basic info
        if not download_info["is_downloaded"]:
            return {
                "dataset_name": dataset_name,
                "beir_name": beir_name,
                "is_downloaded": False,
                "download_info": download_info
            }
        
        # Load and analyze dataset
        corpus, queries, qrels = self.load_dataset(dataset_name, validate=False)
        
        # Get validation report
        validation_result = self.validator.validate_dataset(corpus, queries, qrels, dataset_name)
        
        # Calculate comprehensive statistics
        total_relevance = sum(sum(rel_scores.values()) for rel_scores in qrels.values())
        
        return {
            "dataset_name": dataset_name,
            "beir_name": beir_name,
            "is_downloaded": True,
            "download_info": download_info,
            "num_documents": len(corpus),
            "num_queries": len(queries),
            "num_qrels": len(qrels),
            "total_relevance_scores": total_relevance,
            "qrels_completeness_ratio": len(qrels) / len(queries) if queries else 0,
            "validation_result": validation_result,
            "summary": validation_result.get("summary", {})
        }
    
    def list_available_datasets(self) -> Dict[str, str]:
        """
        List all available BEIR datasets.
        
        Returns:
            Dictionary mapping dataset name to BEIR name
        """
        return self.all_datasets.copy()
    
    def list_downloaded_datasets(self) -> List[str]:
        """
        List all downloaded datasets.
        
        Returns:
            List of downloaded dataset names
        """
        downloaded_beir_names = set(self.downloader.list_downloaded_datasets())
        
        # Map back to our dataset names
        downloaded_datasets = []
        for dataset_name, beir_name in self.all_datasets.items():
            if beir_name in downloaded_beir_names:
                downloaded_datasets.append(dataset_name)
        
        return downloaded_datasets
    
    def validate_dataset_completeness(self, dataset_name: str) -> Dict[str, Any]:
        """
        Validate completeness of a specific dataset (backward compatibility method).
        
        Args:
            dataset_name: Name of dataset to validate
            
        Returns:
            Validation report focused on completeness
        """
        corpus, queries, qrels = self.load_dataset(dataset_name, validate=False)
        return self.validator.validate_qrels_completeness(corpus, queries, qrels)
    
    def preload_datasets(self, dataset_names: List[str], split: str = "test") -> Dict[str, bool]:
        """
        Preload (download) datasets without loading them into memory.
        
        Args:
            dataset_names: List of dataset names to preload
            split: Split to verify (not used for downloading)
            
        Returns:
            Dict mapping dataset_name to success status
        """
        results = {}
        
        for dataset_name in dataset_names:
            if dataset_name not in self.all_datasets:
                logger.error(f"Dataset '{dataset_name}' not found")
                results[dataset_name] = False
                continue
            
            beir_name = self.all_datasets[dataset_name]
            
            try:
                self.downloader.download_dataset(beir_name)
                results[dataset_name] = True
                logger.info(f"✅ Successfully preloaded {dataset_name}")
            except Exception as e:
                logger.error(f"❌ Failed to preload {dataset_name}: {e}")
                results[dataset_name] = False
        
        return results