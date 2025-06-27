"""
RUMIR Evaluator
Main evaluation orchestrator for comprehensive IR evaluation with cross-encoders.
Supports multi-dataset evaluation and modular retriever system.
"""

import logging
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Union
import numpy as np

from .metrics import IRMetrics
from .cross_encoders import CrossEncoderEvaluator
from ..retrieval import retriever_registry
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
                 output_dir: Path = None):
        """
        Initialize RUMIR evaluator.
        
        Args:
            dataset_names: Single dataset name or list of dataset names
            retriever_names: List of retriever names to evaluate (default: all available)
            nvidia_api_key: NVIDIA API key for cross-encoder
            use_cross_encoders: Whether to use cross-encoders for scoring
            output_dir: Directory to save evaluation results
        """
        # Handle single dataset vs multiple datasets
        if isinstance(dataset_names, str):
            self.dataset_names = [dataset_names]
        else:
            self.dataset_names = dataset_names
            
        self.use_cross_encoders = use_cross_encoders
        
        # Setup output directory
        if len(self.dataset_names) == 1:
            self.output_dir = output_dir or (RESULTS_DIR / "evaluations" / self.dataset_names[0])
        else:
            self.output_dir = output_dir or (RESULTS_DIR / "evaluations" / "multi_dataset")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine which retrievers to use
        available_retrievers = list(retriever_registry._retrievers.keys())
        if retriever_names is None:
            self.retriever_names = available_retrievers
        else:
            # Validate retriever names
            invalid_retrievers = set(retriever_names) - set(available_retrievers)
            if invalid_retrievers:
                raise ValueError(f"Invalid retrievers: {invalid_retrievers}. Available: {available_retrievers}")
            self.retriever_names = retriever_names
        
        # Load data for all datasets
        self.datasets_data = {}
        self._load_all_datasets()
        
        # Initialize cross-encoders
        self.cross_encoder_evaluator = None
        if use_cross_encoders:
            self.cross_encoder_evaluator = CrossEncoderEvaluator(
                nvidia_api_key=nvidia_api_key,
                use_nvidia=nvidia_api_key is not None,
                use_minilm=True
            )
        
        logger.info(f"RUMIREvaluator initialized")
        logger.info(f"Datasets: {self.dataset_names}")
        logger.info(f"Retrievers: {self.retriever_names}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Cross-encoders enabled: {use_cross_encoders}")
    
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
        retrievers = {}
        
        for retriever_name in self.retriever_names:
            try:
                # Check dependencies
                dependencies = retriever_registry.check_dependencies(retriever_name, dataset_name)
                missing_deps = [dep for dep, available in dependencies.items() if not available]
                
                if missing_deps:
                    logger.warning(f"Skipping {retriever_name} for {dataset_name}: missing dependencies {missing_deps}")
                    continue
                
                retriever = retriever_registry.get_retriever(retriever_name, dataset_name)
                retrievers[retriever_name] = retriever
                logger.info(f"Initialized {retriever_name} for {dataset_name}")
                
            except Exception as e:
                logger.error(f"Failed to initialize {retriever_name} for {dataset_name}: {e}")
                continue
        
        if not retrievers:
            raise RuntimeError(f"No retrievers could be initialized for {dataset_name}")
            
        return retrievers
    
    def evaluate_all_methods(self, 
                           top_k: int = 100,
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
        
        all_results = {}
        
        # Evaluate each dataset
        for dataset_name in self.dataset_names:
            logger.info(f"\n{'='*80}")
            logger.info(f"EVALUATING DATASET: {dataset_name.upper()}")
            logger.info(f"{'='*80}")
            
            dataset_results = self._evaluate_single_dataset(
                dataset_name=dataset_name,
                top_k=top_k,
                max_queries=max_queries,
                k_values=k_values
            )
            
            all_results[dataset_name] = dataset_results
        
        # Compile multi-dataset results
        multi_dataset_results = self._compile_multi_dataset_results(all_results, k_values)
        
        # Save results
        self._save_evaluation_results(multi_dataset_results)
        
        # Display summary
        self._display_multi_dataset_summary(multi_dataset_results)
        
        return multi_dataset_results
    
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
        
        # Create evaluation configuration
        eval_config = {
            "dataset": dataset_name,
            "beir_name": ALL_DATASETS[dataset_name],
            "evaluation_date": datetime.now().isoformat(),
            "total_queries": len(evaluation_queries),
            "top_k": top_k,
            "k_values": k_values,
            "use_cross_encoders": self.use_cross_encoders,
            "retrieval_config": RETRIEVAL_CONFIG.copy(),
            "retriever_info": {name: retriever.get_retriever_info() 
                              for name, retriever in retrievers.items()}
        }
        
        # Evaluate each method
        method_results = {}
        method_metrics = {}
        cross_encoder_stats = {}
        
        for method_name, retriever in retrievers.items():
            logger.info(f"Evaluating {method_name} on {dataset_name}...")
            
            # Get retrieval results
            results, timing_stats = self._evaluate_method(
                retriever, evaluation_queries, top_k
            )
            
            # Add cross-encoder scores
            if self.use_cross_encoders and self.cross_encoder_evaluator:
                logger.info(f"Adding cross-encoder scores for {method_name}...")
                results = self._add_cross_encoder_scores(
                    evaluation_queries, results
                )
                
                # Compute separate cross-encoder statistics
                cross_encoder_stats[method_name] = self.cross_encoder_evaluator.compute_separate_scores(results)
            
            # Compute IR metrics
            metrics = IRMetrics.compute_all_metrics(qrels, results, k_values)
            metrics.update(timing_stats)
            
            method_results[method_name] = results
            method_metrics[method_name] = metrics
            
            logger.info(f"Completed {method_name} on {dataset_name}: {metrics.get('total_time', 0):.2f}s")
        
        return {
            "config": eval_config,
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
                        top_k: int) -> tuple:
        """
        Evaluate a single retrieval method.
        
        Args:
            retriever: Retrieval method instance
            queries: Dictionary of query_id -> query_text
            top_k: Number of results to retrieve
            
        Returns:
            Tuple of (results_dict, timing_stats)
        """
        start_time = time.time()
        
        # Get all results
        results = retriever.search_from_dict(queries, top_k=top_k)
        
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
    
    def _compile_multi_dataset_results(self, all_results: Dict[str, Any], k_values: List[int]) -> Dict[str, Any]:
        """Compile results across multiple datasets."""
        # Aggregate metrics across datasets
        aggregated_metrics = {}
        all_cross_encoder_stats = {}
        
        # Get all unique method names
        all_methods = set()
        for dataset_results in all_results.values():
            all_methods.update(dataset_results["metrics"].keys())
        
        # Aggregate metrics for each method
        for method_name in all_methods:
            method_metrics_per_dataset = {}
            method_cross_encoder_per_dataset = {}
            
            for dataset_name, dataset_results in all_results.items():
                if method_name in dataset_results["metrics"]:
                    method_metrics_per_dataset[dataset_name] = dataset_results["metrics"][method_name]
                if method_name in dataset_results["cross_encoder_stats"]:
                    method_cross_encoder_per_dataset[dataset_name] = dataset_results["cross_encoder_stats"][method_name]
            
            # Compute average metrics across datasets
            if method_metrics_per_dataset:
                avg_metrics = {}
                for metric_name in ["NDCG@10", "MRR@10", "Precision@10", "Recall@100"]:
                    dataset_scores = [metrics.get(metric_name, 0) for metrics in method_metrics_per_dataset.values()]
                    if dataset_scores:
                        avg_metrics[metric_name] = np.mean(dataset_scores)
                        avg_metrics[f"{metric_name}_std"] = np.std(dataset_scores)
                
                aggregated_metrics[method_name] = {
                    "average_across_datasets": avg_metrics,
                    "per_dataset": method_metrics_per_dataset
                }
            
            # Aggregate cross-encoder stats
            if method_cross_encoder_per_dataset:
                all_cross_encoder_stats[method_name] = {
                    "per_dataset": method_cross_encoder_per_dataset
                }
        
        return {
            "multi_dataset_summary": {
                "datasets": self.dataset_names,
                "methods": list(all_methods),
                "evaluation_date": datetime.now().isoformat(),
                "total_datasets": len(self.dataset_names)
            },
            "aggregated_metrics": aggregated_metrics,
            "cross_encoder_stats": all_cross_encoder_stats,
            "per_dataset_results": all_results
        }
    
    def _save_evaluation_results(self, results: Dict[str, Any]):
        """Save evaluation results to files."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save complete results
        results_file = self.output_dir / f"evaluation_results_{timestamp}.json"
        with open(results_file, "w") as f:
            # Custom JSON encoder for numpy types
            def json_encoder(obj):
                if isinstance(obj, np.float32):
                    return float(obj)
                elif isinstance(obj, np.int64):
                    return int(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                raise TypeError(f"Object {obj} is not JSON serializable")
            
            json.dump(results, f, indent=2, default=json_encoder)
        
        # Save aggregated summary
        summary = {
            "summary": results["multi_dataset_summary"],
            "aggregated_metrics": results["aggregated_metrics"],
            "cross_encoder_summary": results["cross_encoder_stats"]
        }
        
        summary_file = self.output_dir / f"aggregated_summary_{timestamp}.json"
        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2, default=json_encoder)
        
        # Save detailed results separately (can be large)
        detailed_file = self.output_dir / f"detailed_results_{timestamp}.pkl"
        save_data(results["per_dataset_results"], detailed_file, format="pickle")
        
        logger.info(f"Evaluation results saved:")
        logger.info(f"  Complete results: {results_file}")
        logger.info(f"  Aggregated summary: {summary_file}")
        logger.info(f"  Detailed results: {detailed_file}")
    
    def _display_multi_dataset_summary(self, results: Dict[str, Any]):
        """Display multi-dataset evaluation summary."""
        print(f"\n{'='*80}")
        print(f"RUMIR MULTI-DATASET EVALUATION RESULTS")
        print(f"{'='*80}")
        
        summary = results["multi_dataset_summary"]
        print(f"Datasets: {', '.join(summary['datasets'])}")
        print(f"Methods: {', '.join(summary['methods'])}")
        print(f"Evaluation date: {summary['evaluation_date']}")
        
        # Display aggregated metrics
        print(f"\n📊 AGGREGATED METRICS (AVERAGE ACROSS DATASETS)")
        print(f"{'-'*60}")
        
        # Table header
        methods = list(results["aggregated_metrics"].keys())
        print(f"{'Method':<15} {'NDCG@10':<12} {'MRR@10':<12} {'P@10':<12} {'R@100':<12}")
        print("-" * 75)
        
        for method in methods:
            if "average_across_datasets" in results["aggregated_metrics"][method]:
                avg_metrics = results["aggregated_metrics"][method]["average_across_datasets"]
                ndcg10 = avg_metrics.get("NDCG@10", 0)
                mrr10 = avg_metrics.get("MRR@10", 0)
                p10 = avg_metrics.get("Precision@10", 0)
                r100 = avg_metrics.get("Recall@100", 0)
                
                print(f"{method:<15} {ndcg10:<12.4f} {mrr10:<12.4f} {p10:<12.4f} {r100:<12.4f}")
        
        # Display cross-encoder summary
        if results["cross_encoder_stats"]:
            print(f"\n🎯 CROSS-ENCODER SCORES (SEPARATE)")
            print(f"{'-'*60}")
            
            for method in methods:
                if method in results["cross_encoder_stats"]:
                    print(f"\n{method.upper()}:")
                    
                    for dataset_name in summary["datasets"]:
                        if dataset_name in results["cross_encoder_stats"][method]["per_dataset"]:
                            ce_stats = results["cross_encoder_stats"][method]["per_dataset"][dataset_name]
                            
                            # NVIDIA stats
                            if "nvidia" in ce_stats and "overall" in ce_stats["nvidia"]:
                                nvidia_avg = ce_stats["nvidia"]["overall"].get("avg_score", 0)
                                print(f"  {dataset_name} - NVIDIA avg: {nvidia_avg:.4f}")
                            
                            # MiniLM stats
                            if "minilm" in ce_stats and "overall" in ce_stats["minilm"]:
                                minilm_avg = ce_stats["minilm"]["overall"].get("avg_score", 0)
                                print(f"  {dataset_name} - MiniLM avg: {minilm_avg:.4f}")
        
        # Best performing method
        if methods:
            best_method = max(methods, key=lambda m: results["aggregated_metrics"][m].get("average_across_datasets", {}).get("NDCG@10", 0))
            best_ndcg = results["aggregated_metrics"][best_method].get("average_across_datasets", {}).get("NDCG@10", 0)
            
            print(f"\n🏆 BEST PERFORMING METHOD (AVERAGE ACROSS DATASETS)")
            print(f"{'-'*40}")
            print(f"Method: {best_method}")
            print(f"Average NDCG@10: {best_ndcg:.4f}")
        
        print(f"\n{'='*80}")
    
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
            results = retriever.search(query, top_k=top_k)
            elapsed = time.time() - start_time
            
            # Add cross-encoder scores
            if self.use_cross_encoders and self.cross_encoder_evaluator:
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