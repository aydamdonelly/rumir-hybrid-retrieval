"""
RUMIR Evaluator
Main evaluation orchestrator for comprehensive IR evaluation with cross-encoders.
Supports multi-dataset evaluation and modular retriever system.
"""

import logging
import json
import time
import psutil
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Union
import numpy as np

from .metrics import IRMetrics
from .cross_encoders import CrossEncoderEvaluator
from ..config import RESULTS_DIR, RETRIEVAL_CONFIG, ALL_DATASETS
from ..utils import save_data, load_data

logger = logging.getLogger(__name__)


class RUMIREvaluator:
    """
    Comprehensive evaluation system for RUMIR retrieval methods.
    Supports multiple datasets and modular retriever system.
    """
    
    def __init__(self, 
                 dataset_names: Union[str, List[str]],
                 retriever_names: List[str] = None,
                 nvidia_api_key: str = None,
                 use_cross_encoders: bool = True,
                 faiss_index_type: str = None,
                 output_dir: Path = None,
                 nprobe_override: int = None):
        """
        Initialize RUMIR evaluator.
        
        Args:
            dataset_names: Single dataset name or list of dataset names
            retriever_names: List of retriever names to evaluate (default: all available)
            nvidia_api_key: NVIDIA API key for cross-encoder
            use_cross_encoders: Whether to use cross-encoders for scoring
            faiss_index_type: Type of FAISS index to use ("FlatL2" or "IVFPQ", default from config)
            output_dir: Directory to save evaluation results
            nprobe_override: Optional runtime override for IVFPQ nprobe
        """
        # Handle single dataset vs multiple datasets
        if isinstance(dataset_names, str):
            self.dataset_names = [dataset_names]
        else:
            self.dataset_names = dataset_names
            
        self.use_cross_encoders = use_cross_encoders
        self.faiss_index_type = faiss_index_type
        
        # Apply runtime override for IVFPQ nprobe if provided
        if nprobe_override is not None:
            try:
                from ..config import INDEXING_CONFIG
                old_val = INDEXING_CONFIG.get("faiss_ivfpq_nprobe", "unset")
                INDEXING_CONFIG["faiss_ivfpq_nprobe"] = nprobe_override
                logger.info(f"Overriding FAISS IVFPQ nprobe: {old_val} -> {nprobe_override}")
            except Exception as e:
                logger.warning(f"Could not apply nprobe override ({e})")
        self.nprobe_override = nprobe_override
        
        # Setup output directory
        if len(self.dataset_names) == 1:
            self.output_dir = output_dir or (RESULTS_DIR / "evaluations" / self.dataset_names[0])
        else:
            self.output_dir = output_dir or (RESULTS_DIR / "evaluations" / "multi_dataset")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Import here to avoid circular import
        from ..retrieval import retriever_registry
        
        # Determine which retrievers to use
        available_retrievers = list(retriever_registry._retrievers.keys())
        if retriever_names is None:
            self.retriever_names = available_retrievers
            self._include_auto_variants = True  # Allow automatic variants (reranked etc.)
        else:
            # Validate retriever names
            invalid_retrievers = set(retriever_names) - set(available_retrievers)
            if invalid_retrievers:
                raise ValueError(f"Invalid retrievers: {invalid_retrievers}. Available: {available_retrievers}")
            self.retriever_names = retriever_names
            self._include_auto_variants = False  # User wants explicit control
            
        # Load data for all datasets
        self.datasets_data = {}
        self._load_all_datasets()
        
        # Initialize cross-encoders
        self.cross_encoder_evaluator = None
        if use_cross_encoders:
            self.cross_encoder_evaluator = CrossEncoderEvaluator(
                nvidia_api_key=nvidia_api_key,
                use_nvidia=False,  # Disable NVIDIA, use only MiniLM
                use_minilm=True
            )
            
        logger.info(f"RUMIREvaluator initialized")
        logger.info(f"Datasets: {self.dataset_names}")
        logger.info(f"Retrievers: {self.retriever_names}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Cross-encoders enabled: {use_cross_encoders}")
        
        # Log initial memory usage
        self._log_memory_usage("Evaluator initialization")
    
    def _method_needs_cross_encoder(self, method_name: str) -> bool:
        """
        Check if a method requires cross-encoder scoring for its core functionality.
        
        Args:
            method_name: Name of the retrieval method
            
        Returns:
            True if method needs cross-encoder scoring, False otherwise
        """
        ce_dependent_methods = {
            "consensus",  # Uses CE to rank non-consensus chunks (has fallback but CE improves performance)
            "semantic_reranked", "bm25_reranked", "rrf_reranked", 
            "ce_score_fusion", "ce_score_fusion_bm25_heavy", "ce_score_fusion_semantic_heavy",
            "rrf_after_reranking", "rrf_after_reranking_bm25_heavy", "rrf_after_reranking_semantic_heavy",
            "configurable_rrf_ce"
        }
        return method_name in ce_dependent_methods
    
    def _load_all_datasets(self):
        """Load BEIR data for all datasets."""
        for dataset_name in self.dataset_names:
            logger.info(f"Loading dataset: {dataset_name}")
            dataset_dir = RESULTS_DIR / dataset_name
            
            if not dataset_dir.exists():
                raise FileNotFoundError(
                    f"Dataset directory not found: {dataset_dir}. "
                    f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}"
                )
            
            # Load BEIR data
            corpus = load_data(dataset_dir / "corpus.pkl")
            queries = load_data(dataset_dir / "queries.pkl")
            qrels = load_data(dataset_dir / "qrels.pkl")
            
            self.datasets_data[dataset_name] = {
                "corpus": corpus,
                "queries": queries,
                "qrels": qrels
            }
            
            logger.info(f"Loaded {dataset_name}: {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels")
    
    def _initialize_retrievers(self, dataset_name: str) -> Dict[str, Any]:
        """Initialize retrievers for a specific dataset."""
        # Import here to avoid circular import
        from ..retrieval import retriever_registry
        
        retrievers = {}
        
        # Set default index type for hybrid methods if not specified
        hybrid_index_type = self.faiss_index_type or "IVFPQ"
        
        for retriever_name in self.retriever_names:
            try:
                # Check dependencies
                dependencies = retriever_registry.check_dependencies(retriever_name, dataset_name)
                
                missing_deps = [dep for dep, available in dependencies.items() if not available]
                
                if missing_deps:
                    logger.warning(f"Skipping {retriever_name} for {dataset_name}: missing dependencies {missing_deps}")
                    continue
                
                # Get retriever with cross-encoder support for methods that need it
                retriever_kwargs = {}
                
                # Pass cross-encoder evaluator to methods that need it
                if (self.use_cross_encoders and self.cross_encoder_evaluator and 
                    self._method_needs_cross_encoder(retriever_name)):
                    retriever_kwargs["cross_encoder_evaluator"] = self.cross_encoder_evaluator
                    logger.info(f"Passing cross-encoder evaluator to {retriever_name}")
                
                # Check if this is a semantic-based retriever that needs index_type
                # Retrievers that internally depend on a SemanticRetriever and therefore need to
                # know which FAISS index type (FlatL2 vs. IVFPQ) to use. If the user specifies one
                # of these retrievers explicitly we still want to propagate the chosen index_type –
                # otherwise they will default to FlatL2 and fail when only IVFPQ indices exist.
                semantic_based_retrievers = [
                    # Direct semantic variants
                    "semantic",
                    # Classic fusion relying on semantic results
                    "rrf",
                    # Weighted fusion variants
                    "weighted_fusion_balanced",
                    "weighted_fusion_bm25_heavy",
                    "weighted_fusion_semantic_heavy",
                    # Cross-encoder score-fusion variants
                    "ce_score_fusion",
                    "ce_score_fusion_bm25_heavy",
                    "ce_score_fusion_semantic_heavy",
                    # RRF-after-reranking variants
                    "rrf_after_reranking",
                    "rrf_after_reranking_bm25_heavy",
                    "rrf_after_reranking_semantic_heavy",
                    # Consensus retriever (uses semantic internally)
                    "consensus",
                ]
                
                if retriever_name == "semantic":
                    # Special handling for 'semantic': dynamically add both FlatL2 and IVFPQ variants
                    from ..indexing import FAISSIndexer
                    faiss_indexer = FAISSIndexer()
                    available_types = faiss_indexer.get_available_index_types(dataset_name)

                    for index_type in ["FlatL2", "IVFPQ"]:
                        if index_type in available_types:
                            variant_name = f"semantic_{index_type.lower()}"
                            semantic_retriever = retriever_registry.get_retriever(
                                "semantic", dataset_name, index_type=index_type, **retriever_kwargs
                            )
                            retrievers[variant_name] = semantic_retriever
                            logger.info(f"Initialized {variant_name} for {dataset_name}")
                        else:
                            logger.warning(f"Skipping semantic_{index_type.lower()}: {index_type} index not available")
                elif retriever_name in semantic_based_retrievers:
                    # Hybrid methods use IVFPQ by default and need cross-encoder for consensus
                    retriever_kwargs["index_type"] = hybrid_index_type
                    retriever = retriever_registry.get_retriever(
                        retriever_name, dataset_name, **retriever_kwargs
                    )
                    retrievers[retriever_name] = retriever
                    logger.info(f"Initialized {retriever_name} for {dataset_name} (using {hybrid_index_type})")
                else:
                    retriever = retriever_registry.get_retriever(retriever_name, dataset_name, **retriever_kwargs)
                    retrievers[retriever_name] = retriever
                    logger.info(f"Initialized {retriever_name} for {dataset_name}")
                
            except Exception as e:
                logger.error(f"Failed to initialize {retriever_name} for {dataset_name}: {e}")
                continue
 
        # Add reranked variants if cross-encoders are enabled AND auto variants are allowed
        if self.use_cross_encoders and self.cross_encoder_evaluator and self._include_auto_variants:
            base_retrievers_to_rerank = ["bm25", "semantic", "rrf"]
            
            for base_name in base_retrievers_to_rerank:
                if base_name in retrievers:
                    reranked_name = f"{base_name}_reranked"
                    if reranked_name not in retrievers:  # Don't double-add
                        try:
                            from ..retrieval.reranked_retriever import RerankedRetriever
                            reranked = RerankedRetriever(
                                base_retriever=retrievers[base_name],
                                cross_encoder_evaluator=self.cross_encoder_evaluator
                            )
                            retrievers[reranked_name] = reranked
                            logger.info(f"Added reranked variant: {reranked_name}")
                        except Exception as e:
                            logger.error(f"Failed to create reranked variant {reranked_name}: {e}")
            
            # Add advanced fusion methods ONLY when auto variants are enabled
            try:
                # RRF after reranking (balanced)
                from ..retrieval.rrf_after_reranking_retriever import RRFAfterRerankingRetriever
                rrf_after_rerank = RRFAfterRerankingRetriever(
                    dataset_name=dataset_name,
                    cross_encoder_evaluator=self.cross_encoder_evaluator,
                    bm25_k=100,
                    semantic_k=100,
                    index_type=hybrid_index_type
                )
                retrievers["rrf_after_reranking"] = rrf_after_rerank
                logger.info("Added RRF after reranking (100/100)")
                
                # RRF after reranking (BM25 heavy - 1000/100)
                rrf_after_rerank_bm25_heavy = RRFAfterRerankingRetriever(
                    dataset_name=dataset_name,
                    cross_encoder_evaluator=self.cross_encoder_evaluator,
                    bm25_k=1000,
                    semantic_k=100,
                    index_type=hybrid_index_type
                )
                retrievers["rrf_after_reranking_bm25_heavy"] = rrf_after_rerank_bm25_heavy
                logger.info("Added RRF after reranking (1000 BM25 / 100 Semantic)")
                
                # RRF after reranking (Semantic heavy - 100/1000)
                rrf_after_rerank_semantic_heavy = RRFAfterRerankingRetriever(
                    dataset_name=dataset_name,
                    cross_encoder_evaluator=self.cross_encoder_evaluator,
                    bm25_k=100,
                    semantic_k=1000,
                    index_type=hybrid_index_type
                )
                retrievers["rrf_after_reranking_semantic_heavy"] = rrf_after_rerank_semantic_heavy
                logger.info("Added RRF after reranking (100 BM25 / 1000 Semantic)")
                
            except Exception as e:
                logger.error(f"Failed to create RRF after reranking variants: {e}")
            
            try:
                # CE score fusion (balanced - 100/100)
                from ..retrieval.ce_score_fusion_retriever import CEScoreFusionRetriever
                ce_fusion = CEScoreFusionRetriever(
                    dataset_name=dataset_name,
                    cross_encoder_evaluator=self.cross_encoder_evaluator,
                    bm25_k=100,
                    semantic_k=100,
                    index_type=hybrid_index_type
                )
                retrievers["ce_score_fusion"] = ce_fusion
                logger.info("Added CE score fusion (100/100)")
                
                # CE score fusion (BM25 heavy - 1000/100)
                ce_fusion_bm25_heavy = CEScoreFusionRetriever(
                    dataset_name=dataset_name,
                    cross_encoder_evaluator=self.cross_encoder_evaluator,
                    bm25_k=1000,
                    semantic_k=100,
                    index_type=hybrid_index_type
                )
                retrievers["ce_score_fusion_bm25_heavy"] = ce_fusion_bm25_heavy
                logger.info("Added CE score fusion (1000 BM25 / 100 Semantic)")
                
                # CE score fusion (Semantic heavy - 100/1000)
                ce_fusion_semantic_heavy = CEScoreFusionRetriever(
                    dataset_name=dataset_name,
                    cross_encoder_evaluator=self.cross_encoder_evaluator,
                    bm25_k=100,
                    semantic_k=1000,
                    index_type=hybrid_index_type
                )
                retrievers["ce_score_fusion_semantic_heavy"] = ce_fusion_semantic_heavy
                logger.info("Added CE score fusion (100 BM25 / 1000 Semantic)")
                
            except Exception as e:
                logger.error(f"Failed to create CE score fusion variants: {e}")
        else:
            # When auto variants are disabled, log what we're doing
            if self.use_cross_encoders and self.cross_encoder_evaluator:
                logger.info("Auto variants disabled - using only explicitly specified retrievers")
            elif not self.use_cross_encoders:
                logger.info("Cross-encoders disabled - skipping auto variants")
            elif not self.cross_encoder_evaluator:
                logger.info("Cross-encoder evaluator not available - skipping auto variants")

        if not retrievers:
            raise RuntimeError(f"No retrievers could be initialized for {dataset_name}")
            
        return retrievers
    
    def evaluate_all_methods(self, 
                           top_k: int = 1000,
                           max_queries: int = None,
                           k_values: List[int] = [1, 3, 5, 10, 100]) -> Dict[str, Any]:
        """
        Evaluate all retrieval methods across all datasets.
        
        Args:
            top_k: Number of results to retrieve per query
            max_queries: Maximum queries to evaluate per dataset (None = all)
            k_values: List of k values for metrics
            
        Returns:
            Comprehensive evaluation results
        """
        logger.info("Starting comprehensive multi-dataset evaluation...")
        
        # Reset cross-encoder timing stats at the start
        if self.use_cross_encoders and self.cross_encoder_evaluator:
            self.cross_encoder_evaluator.reset_timing_stats()
        
        all_results = {}
        
        # Evaluate each dataset
        for i, dataset_name in enumerate(self.dataset_names):
            logger.info(f"\n{'='*80}")
            logger.info(f"EVALUATING DATASET: {dataset_name.upper()}")
            logger.info(f"{'='*80}")
            
            # Log memory usage before dataset
            self._log_memory_usage(f"before {dataset_name}")
            
            # Clear semantic retriever cache before each dataset to prevent memory issues
            if i > 0:  # Don't clear on first dataset
                try:
                    from ..retrieval.semantic_retriever import SemanticRetriever
                    SemanticRetriever.clear_cache()
                    logger.info(f"Cleared semantic retriever cache before {dataset_name}")
                    self._log_memory_usage(f"after cache clear before {dataset_name}")
                except Exception as e:
                    logger.warning(f"Could not clear semantic retriever cache: {e}")
            
            dataset_results = self._evaluate_single_dataset(
                dataset_name=dataset_name,
                top_k=top_k,
                max_queries=max_queries,
                k_values=k_values
            )
            
            all_results[dataset_name] = dataset_results
            
            # Log memory usage after dataset
            self._log_memory_usage(f"after {dataset_name}")
            
            # Clear cache after each large dataset to free memory
            if len(self.datasets_data[dataset_name]["corpus"]) > 1000000:  # > 1M docs
                try:
                    from ..retrieval.semantic_retriever import SemanticRetriever
                    SemanticRetriever.clear_cache()
                    logger.info(f"Cleared semantic retriever cache after large dataset {dataset_name}")
                    self._log_memory_usage(f"after cache clear after {dataset_name}")
                except Exception as e:
                    logger.warning(f"Could not clear semantic retriever cache: {e}")
        
        # Clear cache one final time after all evaluations
        try:
            from ..retrieval.semantic_retriever import SemanticRetriever
            SemanticRetriever.clear_cache()
            logger.info("Final cache clear after all evaluations")
        except Exception as e:
            logger.warning(f"Could not clear semantic retriever cache: {e}")
        
        # Collect cross-encoder timing statistics
        ce_timing_stats = {}
        if self.use_cross_encoders and self.cross_encoder_evaluator:
            ce_timing_stats = self.cross_encoder_evaluator.get_timing_stats()
        
        # Create clean output format
        evaluation_results = self._create_clean_output(all_results, k_values)
        
        # Add timing stats to results
        evaluation_results["cross_encoder_timing"] = ce_timing_stats
        
        # Save results
        self._save_clean_results(evaluation_results, k_values)
        
        # Display summary with timing
        self._display_clean_summary(evaluation_results, k_values, ce_timing_stats)
        
        return evaluation_results
    
    def _evaluate_single_dataset(self,
                                dataset_name: str,
                                top_k: int,
                                max_queries: int,
                                k_values: List[int]) -> Dict[str, Any]:
        """Evaluate all methods on a single dataset."""
        # Get dataset data
        dataset_data = self.datasets_data[dataset_name]
        corpus = dataset_data["corpus"]
        queries = dataset_data["queries"]
        qrels = dataset_data["qrels"]
        
        # Sample queries if max_queries specified
        query_ids = list(queries.keys())
        if max_queries and len(query_ids) > max_queries:
            np.random.seed(42)  # For reproducibility
            query_ids = np.random.choice(query_ids, size=max_queries, replace=False).tolist()
            logger.info(f"Sampling {max_queries} queries from {len(queries)} total for {dataset_name}")
        
        evaluation_queries = {qid: queries[qid] for qid in query_ids}
        
        # Initialize retrievers for this dataset
        retrievers = self._initialize_retrievers(dataset_name)
        
        # Evaluate each method
        method_results = {}
        method_metrics = {}
        cross_encoder_stats = {}
        
        for method_name, retriever in retrievers.items():
            logger.info(f"Evaluating {method_name} on {dataset_name}...")
            
            # Get retrieval results
            results, timing_stats = self._evaluate_method(
                retriever, evaluation_queries, top_k, method_name=method_name
            )
            
            # Only add cross-encoder scores to methods that actually need them
            if (self.use_cross_encoders and self.cross_encoder_evaluator and 
                self._method_needs_cross_encoder(method_name)):
                logger.info(f"Adding cross-encoder scores for {method_name} (CE-dependent method)...")
                results = self._add_cross_encoder_scores(
                    evaluation_queries, results
                )
                
                # Compute separate cross-encoder statistics
                cross_encoder_stats[method_name] = self.cross_encoder_evaluator.compute_separate_scores(results)
            elif not self._method_needs_cross_encoder(method_name):
                logger.info(f"Skipping cross-encoder for {method_name} (not CE-dependent, eval speed boost)")
            
            # Compute IR metrics
            metrics = IRMetrics.compute_all_metrics(qrels, results, k_values)
            metrics.update(timing_stats)
            
            method_results[method_name] = results
            method_metrics[method_name] = metrics
            
            logger.info(f"Completed {method_name} on {dataset_name}: {metrics.get('total_time', 0):.2f}s")
        
        return {
            "dataset": dataset_name,
            "beir_name": ALL_DATASETS[dataset_name],
            "total_queries": len(evaluation_queries),
            "top_k": top_k,
            "k_values": k_values,
            "metrics": method_metrics,
            "cross_encoder_stats": cross_encoder_stats,
            "detailed_results": method_results,
            "query_metadata": {
                "query_ids": query_ids,
                "queries": evaluation_queries
            }
        }
    
    def _evaluate_method(self, 
                        retriever: Any, 
                        queries: Dict[str, str], 
                        top_k: int,
                        method_name: str) -> tuple:
        """
        Evaluate a single retrieval method.
        
        Args:
            retriever: Retrieval method instance
            queries: Dictionary of query_id -> query_text
            top_k: Number of results to retrieve
            method_name: Name of the retrieval method
            
        Returns:
            Tuple of (results_dict, timing_stats)
        """
        start_time = time.time()
        
        # Special handling for semantic_reranked: retrieve 2*top_k initially, then rerank to top_k
        search_kwargs = {}
        if method_name == "semantic_reranked":
            search_kwargs["rerank_k"] = top_k * 2
            logger.info(f"Using rerank_k={top_k * 2} for {method_name} (retrieving {top_k * 2}, reranking to {top_k})")
        
        # Get all results
        results = retriever.search_from_dict(queries, top_k=top_k, **search_kwargs)
        
        total_time = time.time() - start_time
        avg_time_per_query = total_time / len(queries)
        
        timing_stats = {
            "total_time": total_time,
            "avg_time_per_query": avg_time_per_query,
            "queries_per_second": len(queries) / total_time
        }
        
        logger.debug(f"Retrieval completed: {len(queries)} queries in {total_time:.2f}s")
        
        return results, timing_stats
    
    def _add_cross_encoder_scores(self, 
                                 queries: Dict[str, str], 
                                 results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Add cross-encoder scores to all results.
        
        Args:
            queries: Dictionary of query_id -> query_text
            results: Dictionary of query_id -> results
            
        Returns:
            Results with cross-encoder scores added
        """
        scored_results = {}
        total_queries = len(results)
        
        for i, (query_id, query_results) in enumerate(results.items(), 1):
            if i % 10 == 0:
                logger.info(f"Cross-encoder scoring progress: {i}/{total_queries}")
            
            query_text = queries[query_id]
            scored_query_results = self.cross_encoder_evaluator.score_all_results(
                query_text, query_results
            )
            scored_results[query_id] = scored_query_results
        
        return scored_results
    
    def _create_clean_output(self, all_results: Dict[str, Any], k_values: List[int]) -> Dict[str, Any]:
        """Create clean output format matching user requirements."""
        # Method name mapping for cleaner display
        method_name_mapping = {
            "bm25": "BM25",
            "semantic": "Semantic", 
            "semantic_flatl2": "Semantic (FlatL2)",
            "semantic_ivfpq": "Semantic (IVFPQ)",
            "rrf": "Hybrid (RRF)",
            "weighted_fusion_balanced": "Weighted Fusion (0.5/0.5)",
            "weighted_fusion_bm25_heavy": "Weighted Fusion (0.7/0.3)",
            "weighted_fusion_semantic_heavy": "Weighted Fusion (0.3/0.7)",
            "bm25_reranked": "BM25 + CE Reranked",
            "semantic_reranked": "Semantic + CE Reranked",
            "rrf_reranked": "RRF + CE Reranked",
            "rrf_after_reranking": "CE→RRF (100/100)",
            "rrf_after_reranking_bm25_heavy": "CE→RRF (1000/100)",
            "rrf_after_reranking_semantic_heavy": "CE→RRF (100/1000)",
            "ce_score_fusion": "CE Score Fusion (100/100)",
            "ce_score_fusion_bm25_heavy": "CE Score Fusion (1000/100)",
            "ce_score_fusion_semantic_heavy": "CE Score Fusion (100/1000)"
        }
        
        summary_data = []
        detailed_data = {}
        
        # For each dataset
        for dataset_name, dataset_results in all_results.items():
            detailed_data[dataset_name] = {
                "dataset_info": {
                    "dataset": dataset_name,
                    "beir_name": dataset_results["beir_name"],
                    "total_queries": dataset_results["total_queries"],
                    "top_k": dataset_results["top_k"],
                    "k_values": k_values
                },
                "methods": {}
            }
            
            # For each method
            for method_name, metrics in dataset_results["metrics"].items():
                clean_method_name = method_name_mapping.get(method_name, method_name.title())
                
                # Create summary entry
                summary_entry = {"Method": clean_method_name}
                
                # Add IR metrics for the primary k value (use first k value specified by user)
                primary_k = k_values[0]  # Use the first k value the user specified
                for metric_type in ["Precision", "Recall", "MRR", "NDCG"]:
                    metric_key = f"{metric_type}@{primary_k}"
                    if metric_key in metrics:
                        summary_entry[metric_key] = f"{metrics[metric_key]:.4f}"
                    else:
                        summary_entry[metric_key] = "0.0000"
                
                # Add dual recall metrics if available
                recall_doc_key = f"Recall_Doc@{primary_k}"
                recall_chunk_key = f"Recall_Chunk@{primary_k}"
                if recall_doc_key in metrics:
                    summary_entry[recall_doc_key] = f"{metrics[recall_doc_key]:.4f}"
                if recall_chunk_key in metrics:
                    summary_entry[recall_chunk_key] = f"{metrics[recall_chunk_key]:.4f}"
                
                # Add timing
                summary_entry["Avg. Time (ms)"] = f"{metrics.get('avg_time_per_query', 0) * 1000:.2f}"
                
                # Add cross-encoder scores
                summary_entry["Judge Score"] = "0.0000"  # Placeholder for human judge scores
                
                ce_stats = dataset_results["cross_encoder_stats"].get(method_name, {})
                
                # MiniLM CE scores (what user calls "CE Score")
                if "minilm" in ce_stats and "overall" in ce_stats["minilm"]:
                    minilm_avg = ce_stats["minilm"]["overall"].get("avg_score", 0)
                    minilm_std = ce_stats["minilm"]["overall"].get("std_score", 0)
                    summary_entry["CE Score"] = f"{minilm_avg:.4f} ± {minilm_std:.4f}"
                else:
                    summary_entry["CE Score"] = "0.0000 ± 0.0000"
                
                # NVIDIA CE scores
                if "nvidia" in ce_stats and "overall" in ce_stats["nvidia"]:
                    nvidia_avg = ce_stats["nvidia"]["overall"].get("avg_score", 0)
                    nvidia_std = ce_stats["nvidia"]["overall"].get("std_score", 0)
                    summary_entry["NVIDIA Score"] = f"{nvidia_avg:.4f} ± {nvidia_std:.4f}"
                else:
                    summary_entry["NVIDIA Score"] = "0.0000 ± 0.0000"
                
                summary_data.append(summary_entry)
                
                # Create detailed entry (without cross-encoder stats to reduce file size)
                detailed_method = {
                    "method_name": clean_method_name,
                    "metrics": {metric: f"{score:.4f}" for metric, score in metrics.items() 
                               if any(f"@{k_val}" in metric for k_val in k_values)},
                    "timing": {
                        "total_time": metrics.get("total_time", 0),
                        "avg_time_per_query": metrics.get("avg_time_per_query", 0),
                        "queries_per_second": metrics.get("queries_per_second", 0)
                    }
                }
                
                detailed_data[dataset_name]["methods"][method_name] = detailed_method
            
            # Skip per-query details and cross-encoder stats to reduce file size - only keep metrics @ k values
            # Cross-encoder scores are still available in the summary format
        
        return {
            "evaluation_date": datetime.now().isoformat(),
            "summary": summary_data,
            "detailed": detailed_data
        }
    
    def _save_clean_results(self, results: Dict[str, Any], k_values: List[int]):
        """Save clean evaluation results."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Custom JSON encoder for numpy types
        def json_encoder(obj):
            if isinstance(obj, np.float32):
                return float(obj)
            elif isinstance(obj, np.int64):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            raise TypeError(f"Object {obj} is not JSON serializable")
        
        # Save summary results (clean format like user's example)
        summary_file = self.output_dir / f"evaluation_summary_{timestamp}.json"
        with open(summary_file, "w") as f:
            json.dump(results["summary"], f, indent=2, default=json_encoder)
        
        # Save detailed results with per-query information
        detailed_file = self.output_dir / f"evaluation_detailed_{timestamp}.json"
        with open(detailed_file, "w") as f:
            json.dump({
                "evaluation_date": results["evaluation_date"],
                "detailed_results": results["detailed"]
            }, f, indent=2, default=json_encoder)
        
        logger.info(f"Evaluation results saved:")
        logger.info(f"  Summary: {summary_file}")
        logger.info(f"  Detailed: {detailed_file}")
    
    def _display_clean_summary(self, results: Dict[str, Any], k_values: List[int], ce_timing_stats: Dict[str, Any]):
        """Display clean evaluation summary."""
        print(f"\n{'='*80}")
        print(f"RUMIR EVALUATION RESULTS")
        print(f"{'='*80}")
        
        summary_data = results["summary"]
        
        if summary_data:
            # Display table header
            headers = list(summary_data[0].keys())
            print(f"\n📊 EVALUATION SUMMARY (k={k_values})")
            print(f"{'-'*100}")
            
            # Create table format
            col_widths = {header: max(len(header), max(len(str(row.get(header, ""))) for row in summary_data)) 
                         for header in headers}
            
            # Print header
            header_line = "  ".join(f"{header:<{col_widths[header]}}" for header in headers)
            print(header_line)
            print("-" * len(header_line))
            
            # Print data
            for row in summary_data:
                data_line = "  ".join(f"{str(row.get(header, '')):<{col_widths[header]}}" for header in headers)
                print(data_line)
        
        print(f"\n✅ Evaluation complete!")
        print(f"Files saved to: {self.output_dir}")
        
        # Add comprehensive timing comparison section
        if summary_data:
            self._display_timing_comparison(results)
        
        if ce_timing_stats:
            print(f"\n📊 CROSS-ENCODER TIMING STATS")
            print(f"{'-'*100}")
            
            for method_name, stats in ce_timing_stats.items():
                print(f"\n🔍 {method_name.upper()} Cross-Encoder")
                print(f"Average time per 100 chunks: {stats['avg_time_per_100_passages']:.3f}s")
                print(f"Total time: {stats['total_time']:.3f}s")
                print(f"Total passages processed: {stats['total_passages']:,}")
                print(f"Average time per passage: {stats['avg_time_per_passage']:.4f}s")
    
    def _display_timing_comparison(self, results: Dict[str, Any]):
        """Display comprehensive timing comparison for all methods."""
        print(f"\n⏱️  RETRIEVAL TIMING COMPARISON")
        print(f"{'='*80}")
        
        # Extract timing data from detailed results
        timing_data = []
        
        for dataset_name, dataset_results in results["detailed"].items():
            for method_name, method_data in dataset_results["methods"].items():
                timing_info = method_data.get("timing", {})
                
                timing_data.append({
                    "Method": method_data["method_name"],
                    "Dataset": dataset_name,
                    "Total Time (s)": timing_info.get("total_time", 0),
                    "Avg per Query (ms)": timing_info.get("avg_time_per_query", 0) * 1000,
                    "Queries/sec": timing_info.get("queries_per_second", 0)
                })
        
        if not timing_data:
            print("No timing data available.")
            return
        
        # Group by method for comparison
        methods_timing = {}
        for item in timing_data:
            method = item["Method"]
            if method not in methods_timing:
                methods_timing[method] = []
            methods_timing[method].append(item)
        
        # Display timing table
        print(f"\n📊 PER-METHOD TIMING BREAKDOWN")
        print(f"{'-'*80}")
        print(f"{'Method':<25} {'Avg/Query (ms)':<15} {'Queries/sec':<12} {'Total Time (s)':<15}")
        print(f"{'-'*80}")
        
        # Sort methods by average query time for easy comparison
        method_avg_times = []
        for method, method_timings in methods_timing.items():
            avg_query_time = sum(t["Avg per Query (ms)"] for t in method_timings) / len(method_timings)
            method_avg_times.append((method, avg_query_time, method_timings))
        
        method_avg_times.sort(key=lambda x: x[1])  # Sort by average query time
        
        for method, avg_time, method_timings in method_avg_times:
            total_time = sum(t["Total Time (s)"] for t in method_timings)
            avg_qps = sum(t["Queries/sec"] for t in method_timings) / len(method_timings)
            
            print(f"{method:<25} {avg_time:<15.2f} {avg_qps:<12.2f} {total_time:<15.2f}")
        
        # Find fastest and slowest methods
        if len(method_avg_times) > 1:
            fastest_method, fastest_time, _ = method_avg_times[0]
            slowest_method, slowest_time, _ = method_avg_times[-1]
            speedup = slowest_time / fastest_time if fastest_time > 0 else 0
            
            print(f"\n🏃 SPEED COMPARISON")
            print(f"{'-'*50}")
            print(f"Fastest method: {fastest_method} ({fastest_time:.2f}ms per query)")
            print(f"Slowest method: {slowest_method} ({slowest_time:.2f}ms per query)")
            print(f"Speed difference: {speedup:.1f}x faster")
        
        # Display per-dataset breakdown if multiple datasets
        unique_datasets = set(item["Dataset"] for item in timing_data)
        if len(unique_datasets) > 1:
            print(f"\n📊 PER-DATASET TIMING BREAKDOWN")
            print(f"{'-'*80}")
            
            for dataset in sorted(unique_datasets):
                print(f"\n📁 Dataset: {dataset}")
                dataset_items = [item for item in timing_data if item["Dataset"] == dataset]
                dataset_items.sort(key=lambda x: x["Avg per Query (ms)"])
                
                for item in dataset_items:
                    print(f"  {item['Method']:<20} {item['Avg per Query (ms)']:<10.2f}ms  "
                          f"{item['Queries/sec']:<8.2f}q/s  {item['Total Time (s)']:<8.2f}s")
        
        # Performance insights
        print(f"\n💡 PERFORMANCE INSIGHTS")
        print(f"{'-'*50}")
        
        # Categorize methods by type
        lexical_methods = [m for m, _, _ in method_avg_times if any(term in m.lower() for term in ['bm25', 'hbm25'])]
        semantic_methods = [m for m, _, _ in method_avg_times if 'semantic' in m.lower()]
        hybrid_methods = [m for m, _, _ in method_avg_times if any(term in m.lower() for term in ['rrf', 'fusion', 'hybrid'])]
        neural_methods = [m for m, _, _ in method_avg_times if any(term in m.lower() for term in ['rerank', 'ce', 'neural'])]
        
        if lexical_methods:
            lexical_avg = sum(t for m, t, _ in method_avg_times if m in lexical_methods) / len(lexical_methods)
            print(f"Lexical methods (BM25): {lexical_avg:.2f}ms average")
        
        if semantic_methods:
            semantic_avg = sum(t for m, t, _ in method_avg_times if m in semantic_methods) / len(semantic_methods)
            print(f"Semantic methods: {semantic_avg:.2f}ms average")
        
        if hybrid_methods:
            hybrid_avg = sum(t for m, t, _ in method_avg_times if m in hybrid_methods) / len(hybrid_methods)
            print(f"Hybrid methods: {hybrid_avg:.2f}ms average")
        
        if neural_methods:
            neural_avg = sum(t for m, t, _ in method_avg_times if m in neural_methods) / len(neural_methods)
            print(f"Neural methods (with CE): {neural_avg:.2f}ms average")
        
        print(f"\nNote: Times include cross-encoder scoring where applicable.")
    
    def compare_methods(self, 
                       query: str, 
                       dataset_name: str = None,
                       top_k: int = 10,
                       display_results: bool = True) -> Dict[str, Any]:
        """
        Compare all methods on a single query (useful for analysis).
        
        Args:
            query: Query text to compare
            dataset_name: Dataset to use (if None, uses first dataset)
            top_k: Number of results to retrieve
            display_results: Whether to display results
            
        Returns:
            Comparison results
        """
        if dataset_name is None:
            dataset_name = self.dataset_names[0]
            
        if dataset_name not in self.dataset_names:
            raise ValueError(f"Dataset {dataset_name} not available. Available: {self.dataset_names}")
            
        logger.info(f"Comparing methods on query: '{query}' for dataset: {dataset_name}")
        
        # Initialize retrievers for this dataset
        retrievers = self._initialize_retrievers(dataset_name)
        
        comparison_results = {
            "query": query,
            "dataset": dataset_name,
            "results": {},
            "timing": {},
            "cross_encoder_scores": {}
        }
        
        for method_name, retriever in retrievers.items():
            start_time = time.time()
            
            # Special handling for semantic_reranked: retrieve 2*top_k initially, then rerank to top_k
            search_kwargs = {}
            if method_name == "semantic_reranked":
                search_kwargs["rerank_k"] = top_k * 2
                logger.info(f"Using rerank_k={top_k * 2} for {method_name} in comparison (retrieving {top_k * 2}, reranking to {top_k})")
            elif method_name == "bm25_reranked":
                search_kwargs["rerank_k"] = top_k * 2
                logger.info(f"Using rerank_k={top_k * 2} for {method_name} in comparison (retrieving {top_k * 2}, reranking to {top_k})")
            
            results = retriever.search(query, top_k=top_k, **search_kwargs)
            elapsed = time.time() - start_time
            
            # Only add cross-encoder scores to methods that actually need them
            if (self.use_cross_encoders and self.cross_encoder_evaluator and 
                self._method_needs_cross_encoder(method_name)):
                results = self.cross_encoder_evaluator.score_all_results(query, results)
                
                # Extract cross-encoder scores
                nvidia_scores = [r.get("nvidia_ce_score", 0) for r in results if "nvidia_ce_score" in r]
                minilm_scores = [r.get("minilm_ce_score", 0) for r in results if "minilm_ce_score" in r]
                
                comparison_results["cross_encoder_scores"][method_name] = {
                    "nvidia": {
                        "avg": np.mean(nvidia_scores) if nvidia_scores else 0,
                        "scores": nvidia_scores
                    },
                    "minilm": {
                        "avg": np.mean(minilm_scores) if minilm_scores else 0,
                        "scores": minilm_scores
                    }
                }
            
            comparison_results["results"][method_name] = results
            comparison_results["timing"][method_name] = elapsed
        
        if display_results:
            self._display_comparison_results(comparison_results)
        
        return comparison_results
    
    def _display_comparison_results(self, comparison: Dict[str, Any]):
        """Display single query comparison results."""
        query = comparison["query"]
        dataset = comparison["dataset"]
        results = comparison["results"]
        timing = comparison["timing"]
        ce_scores = comparison.get("cross_encoder_scores", {})
        
        print(f"\n{'='*80}")
        print(f"QUERY COMPARISON: '{query}' on {dataset}")
        print(f"{'='*80}")
        
        for method_name, method_results in results.items():
            print(f"\n🔍 {method_name.upper()}")
            print(f"Time: {timing[method_name]:.3f}s | Results: {len(method_results)}")
            
            if method_name in ce_scores:
                ce = ce_scores[method_name]
                if ce["nvidia"]["scores"]:
                    print(f"NVIDIA CE avg: {ce['nvidia']['avg']:.3f}")
                if ce["minilm"]["scores"]:
                    print(f"MiniLM CE avg: {ce['minilm']['avg']:.3f}")
            
            print("-" * 40)
            
            for i, result in enumerate(method_results[:3], 1):
                score = result.get("normalized_score", result.get("score", 0))
                text_preview = result["text"][:100] + "..." if len(result["text"]) > 100 else result["text"]
                
                print(f"{i}. Score: {score:.4f}")
                print(f"   {text_preview}")
                
                # Show cross-encoder scores if available
                ce_info = []
                if "nvidia_ce_score" in result:
                    ce_info.append(f"NVIDIA: {result['nvidia_ce_score']:.3f}")
                if "minilm_ce_score" in result:
                    ce_info.append(f"MiniLM: {result['minilm_ce_score']:.3f}")
                if ce_info:
                    print(f"   CE Scores: {', '.join(ce_info)}")
                print()
        
        print(f"{'='*80}") 
    
    def _log_memory_usage(self, context: str = ""):
        """Log current memory usage."""
        try:
            process = psutil.Process(os.getpid())
            memory_info = process.memory_info()
            memory_mb = memory_info.rss / 1024 / 1024  # Convert to MB
            logger.info(f"Memory usage {context}: {memory_mb:.1f} MB")
        except Exception as e:
            logger.debug(f"Could not log memory usage: {e}") 