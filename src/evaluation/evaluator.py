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
from ..retrieval.token_processing import _extract_and_stem_tokens

logger = logging.getLogger(__name__)


class RUMIREvaluator:
    
    def __init__(self, 
                 dataset_names: Union[str, List[str]],
                 retriever_names: List[str] = None,
                 use_minilm: bool = True,
                 use_bge: bool = False,
                 use_nvidia: bool = False,
                 nvidia_api_key: str = None,
                 use_cross_encoders: bool = True,
                 faiss_index_type: str = None,
                 output_dir: Path = None,
                 nprobe_override: int = None,
                 show_tokens: bool = False,
                 tokens_to_add: int = 3,
                 token_extraction_docs: int = 1,
                 dual_max_tokens: int = 5,
                 dual_max_docs: int = 3,
                 more_overlap: bool = False):
        """
        Initialize RUMIR evaluator.
        
        Args:
            dataset_names: Single dataset name or list of dataset names
            retriever_names: List of retriever names to evaluate (default: all available)
            use_minilm: Whether to use MiniLM cross-encoder
            use_bge: Whether to use BGE cross-encoder
            use_cross_encoders: Whether to use cross-encoders for scoring
            faiss_index_type: Type of FAISS index to use ("FlatL2" or "IVFPQ", default from config)
            output_dir: Directory to save evaluation results
            nprobe_override: Optional runtime override for IVFPQ nprobe
            tokens_to_add: Number of important tokens to add in dual evaluation mode
            token_extraction_docs: Number of top documents to use for token extraction
            more_overlap: Whether to analyze overlap with original BM25 query for semantic_enriched_* retrievers
        """
        if isinstance(dataset_names, str):
            self.dataset_names = [dataset_names]
        else:
            self.dataset_names = dataset_names
            
        self.use_minilm = use_minilm
        self.use_bge = use_bge
        self.use_nvidia = use_nvidia
        self.nvidia_api_key = nvidia_api_key
        self.use_cross_encoders = use_cross_encoders
        self.faiss_index_type = faiss_index_type
        self.show_tokens = show_tokens
        self.tokens_to_add = tokens_to_add
        self.token_extraction_docs = token_extraction_docs
        self.dual_max_tokens = dual_max_tokens
        self.dual_max_docs = dual_max_docs
        self.more_overlap = more_overlap
        
        if nprobe_override is not None:
            try:
                from ..config import INDEXING_CONFIG
                old_val = INDEXING_CONFIG.get("faiss_ivfpq_nprobe", "unset")
                INDEXING_CONFIG["faiss_ivfpq_nprobe"] = nprobe_override
                logger.info(f"Overriding FAISS IVFPQ nprobe: {old_val} -> {nprobe_override}")
            except Exception as e:
                logger.warning(f"Could not apply nprobe override ({e})")
        self.nprobe_override = nprobe_override
        
        if len(self.dataset_names) == 1:
            self.output_dir = output_dir or (RESULTS_DIR / "evaluations" / self.dataset_names[0])
        else:
            self.output_dir = output_dir or (RESULTS_DIR / "evaluations" / "multi_dataset")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        #fixed circular import here
        from ..retrieval import retriever_registry
        
        available_retrievers = list(retriever_registry._retrievers.keys())
        if retriever_names is None:
            self.retriever_names = available_retrievers
            self._include_auto_variants = True
        else:
            # Validate retriever names
            invalid_retrievers = set(retriever_names) - set(available_retrievers)
            if invalid_retrievers:
                raise ValueError(f"Invalid retrievers: {invalid_retrievers}. Available: {available_retrievers}")
            self.retriever_names = retriever_names
            self._include_auto_variants = False
            
        self.datasets_data = {}
        self._load_all_datasets()
        
        self.cross_encoder_evaluator = None
        if use_cross_encoders:
            self.cross_encoder_evaluator = CrossEncoderEvaluator(
                use_minilm=self.use_minilm,
                use_bge=self.use_bge,
                use_nvidia=self.use_nvidia,
                nvidia_api_key=self.nvidia_api_key
            )
            
        logger.info(f"RUMIREvaluator initialized")
        logger.info(f"Datasets: {self.dataset_names}")
        logger.info(f"Retrievers: {self.retriever_names}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Cross-encoders enabled: {use_cross_encoders}")
        if self.show_tokens:
            logger.info(f"Token importance enabled: will include token analysis in JSON results for reranked methods")
        
        self._log_memory_usage("Evaluator initialization")
    
    def _method_needs_cross_encoder(self, method_name: str) -> bool:

        ce_dependent_methods = {
            "consensus", "semantic_enriched_score_fusion", "semantic_enriched_rrf",
            "semantic_reranked", "bm25_reranked", "rrf_reranked", 
            "ce_score_fusion", "ce_score_fusion_bm25_heavy", "ce_score_fusion_semantic_heavy",
            "rrf_after_reranking", "rrf_after_reranking_bm25_heavy", "rrf_after_reranking_semantic_heavy"
        }
        return method_name in ce_dependent_methods
    
    def _load_all_datasets(self):
        for dataset_name in self.dataset_names:
            logger.info(f"Loading dataset: {dataset_name}")
            dataset_dir = RESULTS_DIR / dataset_name
            
            if not dataset_dir.exists():
                raise FileNotFoundError(
                    f"Dataset directory not found: {dataset_dir}. "
                    f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}"
                )
            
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
        from ..retrieval import retriever_registry
        
        retrievers = {}
        
        hybrid_index_type = self.faiss_index_type or "IVFPQ"
        
        for retriever_name in self.retriever_names:
            try:
                dependencies = retriever_registry.check_dependencies(retriever_name, dataset_name)
                
                missing_deps = [dep for dep, available in dependencies.items() if not available]
                
                if missing_deps:
                    logger.warning(f"Skipping {retriever_name} for {dataset_name}: missing dependencies {missing_deps}")
                    continue
                
                retriever_kwargs = {}
                
                if retriever_name.startswith('dual_'):
                    retriever_kwargs["dual_max_tokens"] = self.dual_max_tokens
                    retriever_kwargs["dual_max_docs"] = self.dual_max_docs
                    retriever_kwargs["use_minilm"] = self.use_minilm
                    retriever_kwargs["use_bge"] = self.use_bge
                    retriever_kwargs["use_nvidia"] = self.use_nvidia
                    retriever_kwargs["nvidia_api_key"] = self.nvidia_api_key
                    logger.info(f"Passing dual parameters to {retriever_name}: max_tokens={self.dual_max_tokens}, max_docs={self.dual_max_docs}, minilm={self.use_minilm}, bge={self.use_bge}, nvidia={self.use_nvidia}")
                
                if retriever_name.startswith('semantic_enriched'):
                    retriever_kwargs["tokens_to_add"] = self.tokens_to_add
                    retriever_kwargs["token_extraction_docs"] = self.token_extraction_docs
                    retriever_kwargs["use_minilm"] = self.use_minilm
                    retriever_kwargs["use_bge"] = self.use_bge
                    retriever_kwargs["use_nvidia"] = self.use_nvidia
                    retriever_kwargs["nvidia_api_key"] = self.nvidia_api_key
                    retriever_kwargs["more_overlap"] = self.more_overlap
                    logger.info(f"Passing token parameters to {retriever_name}: tokens_to_add={self.tokens_to_add}, token_extraction_docs={self.token_extraction_docs}, minilm={self.use_minilm}, bge={self.use_bge}, nvidia={self.use_nvidia}, more_overlap={self.more_overlap}")
                
                
                # Add NVIDIA support for reranked retrievers
                if retriever_name.endswith('_reranked') or retriever_name == 'ce_score_fusion':
                    if self.use_nvidia:
                        retriever_kwargs["ce_model"] = "nvidia"
                        retriever_kwargs["nvidia_api_key"] = self.nvidia_api_key
                    elif self.use_bge:
                        retriever_kwargs["ce_model"] = "bge"
                    else:
                        retriever_kwargs["ce_model"] = "minilm"
                
                if (self.use_cross_encoders and self.cross_encoder_evaluator and 
                    self._method_needs_cross_encoder(retriever_name)):
                    retriever_kwargs["cross_encoder_evaluator"] = self.cross_encoder_evaluator
                    logger.info(f"Passing cross-encoder evaluator to {retriever_name}")
                
                semantic_based_retrievers = [
                    "semantic",
                    "rrf",
                    "ce_score_fusion",
                    "rrf_after_reranking",
                    "consensus"
                ]
                
                if retriever_name == "semantic":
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
            
            try:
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
        logger.info("Starting comprehensive multi-dataset evaluation...")
        
        if self.use_cross_encoders and self.cross_encoder_evaluator:
            self.cross_encoder_evaluator.reset_timing_stats()
        
        all_results = {}
        
        for i, dataset_name in enumerate(self.dataset_names):
            logger.info(f"\n{'='*80}")
            logger.info(f"EVALUATING DATASET: {dataset_name.upper()}")
            logger.info(f"{'='*80}")
            
            self._log_memory_usage(f"before {dataset_name}")
            
            if i > 0:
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
            
            self._log_memory_usage(f"after {dataset_name}")
            
            if len(self.datasets_data[dataset_name]["corpus"]) > 1000000:
                try:
                    from ..retrieval.semantic_retriever import SemanticRetriever
                    SemanticRetriever.clear_cache()
                    logger.info(f"Cleared semantic retriever cache after large dataset {dataset_name}")
                    self._log_memory_usage(f"after cache clear after {dataset_name}")
                except Exception as e:
                    logger.warning(f"Could not clear semantic retriever cache: {e}")
        
        try:
            from ..retrieval.semantic_retriever import SemanticRetriever
            SemanticRetriever.clear_cache()
            logger.info("Final cache clear after all evaluations")
        except Exception as e:
            logger.warning(f"Could not clear semantic retriever cache: {e}")
        
        ce_timing_stats = {}
        if self.use_cross_encoders and self.cross_encoder_evaluator:
            ce_timing_stats = self.cross_encoder_evaluator.get_timing_stats()
        
        evaluation_results = self._create_clean_output(all_results, k_values)
        
        evaluation_results["cross_encoder_timing"] = ce_timing_stats
        
        self._save_clean_results(evaluation_results, k_values)
        
        self._display_clean_summary(evaluation_results, k_values, ce_timing_stats)
        
        return evaluation_results
    
    def _evaluate_single_dataset(self,
                                dataset_name: str,
                                top_k: int,
                                max_queries: int,
                                k_values: List[int]) -> Dict[str, Any]:
        dataset_data = self.datasets_data[dataset_name]
        corpus = dataset_data["corpus"]
        queries = dataset_data["queries"]
        qrels = dataset_data["qrels"]
        
        query_ids = list(queries.keys())
        if max_queries and len(query_ids) > max_queries:
            np.random.seed(42)
            query_ids = np.random.choice(query_ids, size=max_queries, replace=False).tolist()
            logger.info(f"Sampling {max_queries} queries from {len(queries)} total for {dataset_name}")
        
        evaluation_queries = {qid: queries[qid] for qid in query_ids}
        
        retrievers = self._initialize_retrievers(dataset_name)
        
        method_results = {}
        method_metrics = {}
        cross_encoder_stats = {}
        
        for method_name, retriever in retrievers.items():
            logger.info(f"Evaluating {method_name} on {dataset_name}...")
            
            if self.show_tokens and ("reranked" in method_name or "ce" in method_name):
                logger.info(f"Running dual evaluation (original vs token-enhanced) for {method_name}")
                dual_results = self._evaluate_method_with_token_enhancement(
                    retriever, evaluation_queries, top_k, method_name=method_name
                )
                
                # Store both original and enhanced results
                method_results[f"{method_name}_original"] = dual_results["original_results"]
                method_results[f"{method_name}_enhanced"] = dual_results["enhanced_results"]
                
                # Compute metrics for both
                original_metrics = IRMetrics.compute_all_metrics(qrels, dual_results["original_results"], k_values)
                enhanced_metrics = IRMetrics.compute_all_metrics(qrels, dual_results["enhanced_results"], k_values)
                
                # Add timing stats
                original_metrics.update(dual_results["original_timing"])
                enhanced_metrics.update(dual_results["enhanced_timing"])
                
                # Compute delta metrics
                delta_metrics = self._compute_delta_metrics(original_metrics, enhanced_metrics, k_values)
                
                method_metrics[f"{method_name}_original"] = original_metrics
                method_metrics[f"{method_name}_enhanced"] = enhanced_metrics
                method_metrics[f"{method_name}_delta"] = delta_metrics
                
                # Add enhancement statistics
                method_metrics[f"{method_name}_enhancement_stats"] = dual_results["enhancement_stats"]
                
                logger.info(f"Completed dual evaluation for {method_name}")
                logger.info(f"  Original: {original_metrics.get('total_time', 0):.2f}s")
                logger.info(f"  Enhanced: {enhanced_metrics.get('total_time', 0):.2f}s")
                logger.info(f"  Enhanced queries: {dual_results['enhancement_stats']['successful_enhancements']}/{len(evaluation_queries)}")
                
            else:
                # Standard single evaluation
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
    
    def _evaluate_method_with_token_enhancement(self, 
                                           retriever: Any, 
                                           queries: Dict[str, str], 
                                           top_k: int,
                                           method_name: str) -> Dict[str, Any]:
        """
        Evaluate a method twice: once with original queries, once with token-enhanced queries.
        
        Args:
            retriever: Retrieval method instance
            queries: Dictionary of query_id -> query_text
            top_k: Number of results to retrieve
            method_name: Name of the retrieval method
            
        Returns:
            Dictionary with original results, enhanced results, timing, and enhancement stats
        """
        logger.info(f"Starting dual evaluation for {method_name}")
        
        # Step 1: Run original queries with token importance analysis
        logger.info(f"Step 1: Running original queries with token importance analysis...")
        
        # First run original queries WITHOUT token importance for fair timing comparison
        start_time = time.time()
        search_kwargs_no_tokens = {}
        if method_name == "semantic_reranked":
            search_kwargs_no_tokens["rerank_k"] = top_k * 2
        elif method_name == "bm25_reranked":
            search_kwargs_no_tokens["rerank_k"] = top_k * 2
            
        original_results_for_timing = retriever.search_from_dict(queries, top_k=top_k, **search_kwargs_no_tokens)
        original_time = time.time() - start_time
        
        # Then run WITH token importance for token extraction (timing not counted)
        search_kwargs_with_tokens = search_kwargs_no_tokens.copy()
        search_kwargs_with_tokens["include_token_importances"] = True
        original_results = retriever.search_from_dict(queries, top_k=top_k, **search_kwargs_with_tokens)
        
        # Step 2: Extract important tokens and create enhanced queries
        logger.info(f"Step 2: Extracting important tokens and creating enhanced queries...")
        enhanced_queries, enhancement_stats = self._create_enhanced_queries(queries, original_results)
        
        # Step 3: Run enhanced queries
        logger.info(f"Step 3: Running enhanced queries...")
        start_time = time.time()
        
        # Use same search kwargs but without token importance (we don't need it twice)
        enhanced_search_kwargs = {k: v for k, v in search_kwargs_no_tokens.items() if k != "include_token_importances"}
        enhanced_results = retriever.search_from_dict(enhanced_queries, top_k=top_k, **enhanced_search_kwargs)
        enhanced_time = time.time() - start_time
        
        return {
            "original_results": original_results_for_timing,  # Use timing-fair results for metrics
            "enhanced_results": enhanced_results,
            "original_timing": {
                "total_time": original_time,
                "avg_time_per_query": original_time / len(queries),
                "queries_per_second": len(queries) / original_time
            },
            "enhanced_timing": {
                "total_time": enhanced_time,
                "avg_time_per_query": enhanced_time / len(queries),  # Fixed: use original query count
                "queries_per_second": len(queries) / enhanced_time   # Fixed: use original query count
            },
            "enhancement_stats": enhancement_stats,
            "enhanced_queries": enhanced_queries,
            "token_extraction_results": original_results  # Keep token-enhanced results for analysis
        }
    
    def _create_enhanced_queries(self, 
                                original_queries: Dict[str, str], 
                                results: Dict[str, List[Dict[str, Any]]]) -> tuple:
        """
        Create enhanced queries by adding most important tokens from cross-encoder analysis.
        
        Multi-Document Token Selection Process:
        1. Extract token importance data from TOP-N results (self.token_extraction_docs)
        2. Weight tokens by document rank (inverse rank weighting: 1/rank)
        3. Aggregate token scores across all documents
        4. Filter tokens that:
           - Have importance score > 0.1 (threshold to avoid low-relevance tokens)
           - Are longer than 1 character
           - Don't start with '[' (special tokens)
           - Aren't already present in the original query
        5. Sort by aggregated weighted importance scores
        6. Select up to self.tokens_to_add unique tokens with highest scores
        7. Append selected tokens to original query: "original_query token1 token2 ..."
        
        Args:
            original_queries: Original query dictionary
            results: Results with token importance data from cross-encoder attention analysis
            
        Returns:
            Tuple of (enhanced_queries_dict, enhancement_stats)
        """
        enhanced_queries = {}
        enhancement_stats = {
            "total_queries": len(original_queries),
            "successful_enhancements": 0,
            "failed_enhancements": 0,
            "average_tokens_added": 0,
            "enhancement_examples": []
        }
        
        total_tokens_added = 0
        
        for query_id, original_query in original_queries.items():
            try:
                # Get the top result's token importance data
                query_results = results.get(query_id, [])
                if not query_results:
                    enhanced_queries[query_id] = original_query
                    enhancement_stats["failed_enhancements"] += 1
                    continue
                
                # Use the new helper to extract, clean, and stem tokens
                important_tokens = _extract_and_stem_tokens(
                    query=original_query,
                    results=query_results,
                    cross_encoder=self.cross_encoder_evaluator,
                    max_docs=self.token_extraction_docs,
                    max_tokens=self.tokens_to_add,
                    use_minilm=self.use_minilm,
                    use_bge=self.use_bge
                )
                
                if important_tokens:
                    # Create enhanced query by adding the important tokens
                    enhanced_query = f"{original_query} {' '.join(important_tokens)}"
                    enhanced_queries[query_id] = enhanced_query
                    enhancement_stats["successful_enhancements"] += 1
                    total_tokens_added += len(important_tokens)
                    
                    # Store example for reporting (limit to first 5)
                    if len(enhancement_stats["enhancement_examples"]) < 5:
                        enhancement_stats["enhancement_examples"].append({
                            "query_id": query_id,
                            "original_query": original_query,
                            "enhanced_query": enhanced_query,
                            "added_tokens": important_tokens,
                            "docs_used": min(len(query_results), self.token_extraction_docs)
                        })
                else:
                    enhanced_queries[query_id] = original_query
                    enhancement_stats["failed_enhancements"] += 1
                    
            except Exception as e:
                logger.warning(f"Failed to enhance query {query_id}: {e}")
                enhanced_queries[query_id] = original_query
                enhancement_stats["failed_enhancements"] += 1
        
        # Calculate average tokens added
        if enhancement_stats["successful_enhancements"] > 0:
            enhancement_stats["average_tokens_added"] = total_tokens_added / enhancement_stats["successful_enhancements"]
        
        logger.info(f"Query enhancement complete (using top-{self.token_extraction_docs} docs for token extraction):")
        logger.info(f"  Successful: {enhancement_stats['successful_enhancements']}/{enhancement_stats['total_queries']}")
        logger.info(f"  Average tokens added: {enhancement_stats['average_tokens_added']:.1f}")
        
        return enhanced_queries, enhancement_stats
    
    def _compute_delta_metrics(self, 
                             original_metrics: Dict[str, float], 
                             enhanced_metrics: Dict[str, float], 
                             k_values: List[int]) -> Dict[str, float]:
        """
        Compute delta (difference) between enhanced and original metrics.
        
        Args:
            original_metrics: Metrics from original queries
            enhanced_metrics: Metrics from enhanced queries
            k_values: K values for metrics
            
        Returns:
            Dictionary of delta metrics (enhanced - original)
        """
        delta_metrics = {}
        
        # Calculate deltas for standard IR metrics
        for metric_type in ["Precision", "Recall", "MRR", "NDCG"]:
            for k in k_values:
                metric_key = f"{metric_type}@{k}"
                if metric_key in original_metrics and metric_key in enhanced_metrics:
                    delta = enhanced_metrics[metric_key] - original_metrics[metric_key]
                    delta_metrics[f"Δ{metric_key}"] = delta
        
        # Calculate deltas for dual recall metrics if available
        for k in k_values:
            for recall_type in ["Recall_Doc", "Recall_Chunk"]:
                metric_key = f"{recall_type}@{k}"
                if metric_key in original_metrics and metric_key in enhanced_metrics:
                    delta = enhanced_metrics[metric_key] - original_metrics[metric_key]
                    delta_metrics[f"Δ{metric_key}"] = delta
        
        # Calculate timing deltas
        if "total_time" in original_metrics and "total_time" in enhanced_metrics:
            delta_metrics["Δtotal_time"] = enhanced_metrics["total_time"] - original_metrics["total_time"]
        
        if "avg_time_per_query" in original_metrics and "avg_time_per_query" in enhanced_metrics:
            delta_metrics["Δavg_time_per_query"] = enhanced_metrics["avg_time_per_query"] - original_metrics["avg_time_per_query"]
        
        return delta_metrics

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
        
        # Add token importance if requested (only works with reranked methods that use cross-encoders)
        if self.show_tokens and ("reranked" in method_name or "ce" in method_name):
            search_kwargs["include_token_importances"] = True
            logger.info(f"Including token importance data for {method_name}")
        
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
            "tm2c2_balanced": "TM2C2 (0.5/0.5)",
            "tm2c2_bm25_heavy": "TM2C2 (0.7/0.3)",
            "tm2c2_semantic_heavy": "TM2C2 (0.3/0.7)",
            "bm25_reranked": "BM25 + CE Reranked",
            "semantic_reranked": "Semantic + CE Reranked",
            "rrf_reranked": "RRF + CE Reranked",
            "rrf_after_reranking": "CE→RRF (100/100)",
            "rrf_after_reranking_bm25_heavy": "CE→RRF (1000/100)",
            "rrf_after_reranking_semantic_heavy": "CE→RRF (100/1000)",
            "ce_score_fusion": "CE Score Fusion (100/100)",
            "ce_score_fusion_bm25_heavy": "CE Score Fusion (1000/100)",
            "ce_score_fusion_semantic_heavy": "CE Score Fusion (100/1000)",
            # New dual evaluation variants
            "bm25_reranked_original": "BM25 + CE (Original)",
            "bm25_reranked_enhanced": "BM25 + CE (Enhanced)",
            "bm25_reranked_delta": "BM25 + CE (Δ)",
            "semantic_reranked_original": "Semantic + CE (Original)",
            "semantic_reranked_enhanced": "Semantic + CE (Enhanced)",
            "semantic_reranked_delta": "Semantic + CE (Δ)",
            "rrf_reranked_original": "RRF + CE (Original)", 
            "rrf_reranked_enhanced": "RRF + CE (Enhanced)",
            "rrf_reranked_delta": "RRF + CE (Δ)"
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
                "methods": {},
                "dual_evaluation_enabled": self.show_tokens
            }
            
            # Add enhancement statistics if available
            enhancement_stats_methods = {k: v for k, v in dataset_results["metrics"].items() 
                                       if k.endswith("_enhancement_stats")}
            if enhancement_stats_methods:
                detailed_data[dataset_name]["enhancement_statistics"] = enhancement_stats_methods
            
            # For each method
            for method_name, metrics in dataset_results["metrics"].items():
                # Skip enhancement stats (handled separately)
                if method_name.endswith("_enhancement_stats"):
                    continue
                    
                clean_method_name = method_name_mapping.get(method_name, method_name.title())
                
                # Create summary entry
                summary_entry = {"Method": clean_method_name}
                
                # Add IR metrics for the primary k value (use first k value specified by user)
                primary_k = k_values[0]  # Use the first k value the user specified
                
                # Handle delta metrics differently
                if method_name.endswith("_delta"):
                    # For delta metrics, show the deltas directly
                    for metric_type in ["Precision", "Recall", "MRR", "NDCG"]:
                        delta_key = f"Δ{metric_type}@{primary_k}"
                        if delta_key in metrics:
                            delta_value = metrics[delta_key]
                            # Format with + or - sign and color coding concept
                            sign = "+" if delta_value >= 0 else ""
                            summary_entry[f"Δ{metric_type}@{primary_k}"] = f"{sign}{delta_value:.4f}"
                        else:
                            summary_entry[f"Δ{metric_type}@{primary_k}"] = "0.0000"
                    
                    # Add timing delta
                    delta_time_key = "Δavg_time_per_query"
                    if delta_time_key in metrics:
                        delta_time = metrics[delta_time_key] * 1000  # Convert to ms
                        sign = "+" if delta_time >= 0 else ""
                        summary_entry["Δ Avg. Time (ms)"] = f"{sign}{delta_time:.2f}"
                    else:
                        summary_entry["Δ Avg. Time (ms)"] = "+0.00"
                else:
                    # Regular metrics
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
                    
                    # Add cross-encoder scores placeholder
                    summary_entry["Judge Score"] = "0.0000"  # Placeholder for human judge scores
                    summary_entry["CE Score"] = "0.0000 ± 0.0000"  # Placeholder
                    summary_entry["NVIDIA Score"] = "0.0000 ± 0.0000"  # Placeholder
                
                summary_data.append(summary_entry)
                
                # Create detailed entry
                detailed_method = {
                    "method_name": clean_method_name,
                    "metrics": {metric: f"{score:.4f}" for metric, score in metrics.items() 
                               if any(f"@{k_val}" in metric or f"Δ" in metric for k_val in k_values)},
                    "timing": {
                        "total_time": metrics.get("total_time", 0),
                        "avg_time_per_query": metrics.get("avg_time_per_query", 0),
                        "queries_per_second": metrics.get("queries_per_second", 0)
                    }
                }
                
                # Add enhancement info for enhanced variants
                if method_name.endswith("_enhanced"):
                    base_method = method_name.replace("_enhanced", "")
                    enhancement_stats_key = f"{base_method}_enhancement_stats"
                    if enhancement_stats_key in dataset_results["metrics"]:
                        detailed_method["enhancement_info"] = dataset_results["metrics"][enhancement_stats_key]
                
                detailed_data[dataset_name]["methods"][method_name] = detailed_method
        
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
        if self.show_tokens:
            logger.info(f"  Token importance data included in detailed results for reranked methods")
    
    def _display_clean_summary(self, results: Dict[str, Any], k_values: List[int], ce_timing_stats: Dict[str, Any]):
        """Display clean evaluation summary."""
        print(f"\n{'='*80}")
        if self.show_tokens:
            print(f"RUMIR DUAL EVALUATION RESULTS (Original vs Token-Enhanced Queries)")
        else:
            print(f"RUMIR EVALUATION RESULTS")
        print(f"{'='*80}")
        
        # Group results by dataset for better organization
        dataset_grouped_results = {}
        for dataset_name, dataset_data in results["detailed"].items():
            dataset_grouped_results[dataset_name] = []
            
            for method_name, method_data in dataset_data["methods"].items():
                # Create summary entry for this method on this dataset
                summary_entry = {
                    "Method": method_data["method_name"],
                    "Dataset": dataset_name
                }
                
                # Add nDCG and Recall for k=10 and k=100 (if they exist)
                metrics = method_data.get("metrics", {})
                
                # Handle delta metrics differently
                if method_name.endswith("_delta"):
                    # For delta metrics, show the deltas directly
                    for k in [10, 100]:
                        for metric_type in ["NDCG", "Recall"]:
                            delta_key = f"Δ{metric_type}@{k}"
                            if delta_key in metrics:
                                delta_value = float(metrics[delta_key])
                                sign = "+" if delta_value >= 0 else ""
                                summary_entry[f"Δ{metric_type}@{k}"] = f"{sign}{delta_value:.4f}"
                            else:
                                summary_entry[f"Δ{metric_type}@{k}"] = "N/A"
                else:
                    # Regular metrics - show nDCG and Recall for k=10 and k=100
                    for k in [10, 100]:
                        for metric_type in ["NDCG", "Recall"]:
                            metric_key = f"{metric_type}@{k}"
                            if metric_key in metrics:
                                summary_entry[f"{metric_type}@{k}"] = f"{float(metrics[metric_key]):.4f}"
                            else:
                                summary_entry[f"{metric_type}@{k}"] = "N/A"
                
                # Add timing
                timing = method_data.get("timing", {})
                summary_entry["Avg. Time (ms)"] = f"{timing.get('avg_time_per_query', 0) * 1000:.2f}"
                
                dataset_grouped_results[dataset_name].append(summary_entry)
        
        # Display results grouped by dataset
        if dataset_grouped_results:
            if self.show_tokens:
                self._display_dual_evaluation_summary_by_dataset(dataset_grouped_results, k_values)
            else:
                # Display each dataset separately
                for dataset_name, dataset_results in dataset_grouped_results.items():
                    print(f"\n📊 DATASET: {dataset_name.upper()}")
                    print(f"{'-'*100}")
                    
                    if dataset_results:
                        # Create table format
                        headers = list(dataset_results[0].keys())
                        col_widths = {header: max(len(header), max(len(str(row.get(header, ""))) for row in dataset_results)) 
                                     for header in headers}
                        
                        # Print header
                        header_line = "  ".join(f"{header:<{col_widths[header]}}" for header in headers)
                        print(header_line)
                        print("-" * len(header_line))
                        
                        # Print data
                        for row in dataset_results:
                            data_line = "  ".join(f"{str(row.get(header, '')):<{col_widths[header]}}" for header in headers)
                            print(data_line)
        
        print(f"\n✅ Evaluation complete!")
        print(f"Files saved to: {self.output_dir}")
        
        # Add comprehensive timing comparison section
        if summary_data:
            self._display_timing_comparison(results)
        
        # Display enhancement statistics if dual evaluation was run
        if self.show_tokens:
            self._display_enhancement_statistics(results)
        
        if ce_timing_stats:
            print(f"\n📊 CROSS-ENCODER TIMING STATS")
            print(f"{'-'*100}")
            
            for method_name, stats in ce_timing_stats.items():
                print(f"\n🔍 {method_name.upper()} Cross-Encoder")
                print(f"Average time per 100 chunks: {stats.get('avg_time_per_100_passages', 0):.3f}s")
                if 'total_time' in stats:
                    print(f"Total time: {stats['total_time']:.3f}s")
                print(f"Total passages processed: {stats.get('total_passages', 0):,}")
                print(f"Average time per passage: {stats.get('avg_time_per_passage', 0):.4f}s")
    
    def _display_dual_evaluation_summary_by_dataset(self, dataset_grouped_results: Dict[str, List[Dict]], k_values: List[int]):
        """Display dual evaluation results grouped by dataset."""
        print(f"\n🔄 DUAL EVALUATION RESULTS (Original vs Token-Enhanced)")
        print(f"{'='*120}")
        
        for dataset_name, dataset_results in dataset_grouped_results.items():
            print(f"\n📊 DATASET: {dataset_name.upper()}")
            print(f"{'-'*100}")
            
            # Group results by base method for this dataset
            method_groups = {}
            for row in dataset_results:
                method_name = row["Method"]
                
                if "(Original)" in method_name:
                    base_name = method_name.replace(" (Original)", "")
                    if base_name not in method_groups:
                        method_groups[base_name] = {}
                    method_groups[base_name]["original"] = row
                elif "(Enhanced)" in method_name:
                    base_name = method_name.replace(" (Enhanced)", "")
                    if base_name not in method_groups:
                        method_groups[base_name] = {}
                    method_groups[base_name]["enhanced"] = row
                elif "(Δ)" in method_name:
                    base_name = method_name.replace(" (Δ)", "")
                    if base_name not in method_groups:
                        method_groups[base_name] = {}
                    method_groups[base_name]["delta"] = row
            
            # Display grouped results for this dataset
            for base_method, method_data in method_groups.items():
                print(f"\n🔍 {base_method}")
                print(f"{'-'*60}")
                
                if "original" in method_data and "enhanced" in method_data and "delta" in method_data:
                    orig = method_data["original"]
                    enh = method_data["enhanced"] 
                    delta = method_data["delta"]
                    
                    # Create comparison table for k=10 and k=100 metrics
                    print(f"{'Metric':<15} {'Original':<12} {'Enhanced':<12} {'Delta':<12} {'% Change'}")
                    print(f"{'-'*60}")
                    
                    for k in [10, 100]:
                        for metric_type in ["NDCG", "Recall"]:
                            metric_key = f"{metric_type}@{k}"
                            if metric_key in orig and metric_key in enh:
                                orig_val = float(orig[metric_key])
                                enh_val = float(enh[metric_key])
                                delta_key = f"Δ{metric_key}"
                                delta_val = float(delta.get(delta_key, "0").replace("+", ""))
                                
                                # Calculate percentage change
                                pct_change = ((enh_val - orig_val) / orig_val * 100) if orig_val > 0 else 0
                                pct_sign = "+" if pct_change >= 0 else ""
                                
                                # Color-coding concept (using symbols)
                                improvement_indicator = "↑" if delta_val > 0 else "↓" if delta_val < 0 else "→"
                                
                                print(f"{metric_key:<15} {orig_val:<12.4f} {enh_val:<12.4f} {delta_val:+8.4f} {improvement_indicator} {pct_sign}{pct_change:6.1f}%")
                    
                    # Show timing comparison
                    if "Avg. Time (ms)" in orig and "Avg. Time (ms)" in enh:
                        orig_time = float(orig["Avg. Time (ms)"])
                        enh_time = float(enh["Avg. Time (ms)"])
                        delta_time_str = delta.get("Δ Avg. Time (ms)", "+0.00")
                        delta_time = float(delta_time_str.replace("+", ""))
                        
                        print(f"{'Time (ms)':<15} {orig_time:<12.2f} {enh_time:<12.2f} {delta_time:+8.2f}")

    def _display_dual_evaluation_summary(self, summary_data: List[Dict], k_values: List[int]):
        """Display dual evaluation results with original, enhanced, and delta comparison."""
        print(f"\n🔄 DUAL EVALUATION RESULTS (Original vs Token-Enhanced)")
        print(f"{'='*120}")
        
        # Group results by base method
        method_groups = {}
        for row in summary_data:
            method_name = row["Method"]
            
            if "(Original)" in method_name:
                base_name = method_name.replace(" (Original)", "")
                if base_name not in method_groups:
                    method_groups[base_name] = {}
                method_groups[base_name]["original"] = row
            elif "(Enhanced)" in method_name:
                base_name = method_name.replace(" (Enhanced)", "")
                if base_name not in method_groups:
                    method_groups[base_name] = {}
                method_groups[base_name]["enhanced"] = row
            elif "(Δ)" in method_name:
                base_name = method_name.replace(" (Δ)", "")
                if base_name not in method_groups:
                    method_groups[base_name] = {}
                method_groups[base_name]["delta"] = row
        
        # Display grouped results
        primary_k = k_values[0]
        for base_method, method_data in method_groups.items():
            print(f"\n📊 {base_method}")
            print(f"{'-'*60}")
            
            if "original" in method_data and "enhanced" in method_data and "delta" in method_data:
                orig = method_data["original"]
                enh = method_data["enhanced"] 
                delta = method_data["delta"]
                
                # Create comparison table
                print(f"{'Metric':<15} {'Original':<12} {'Enhanced':<12} {'Delta':<12} {'% Change'}")
                print(f"{'-'*60}")
                
                for metric in [f"Precision@{primary_k}", f"Recall@{primary_k}", f"MRR@{primary_k}", f"NDCG@{primary_k}"]:
                    if metric in orig and metric in enh:
                        orig_val = float(orig[metric])
                        enh_val = float(enh[metric])
                        delta_key = f"Δ{metric}"
                        delta_val = float(delta.get(delta_key, "0").replace("+", ""))
                        
                        # Calculate percentage change
                        pct_change = ((enh_val - orig_val) / orig_val * 100) if orig_val > 0 else 0
                        pct_sign = "+" if pct_change >= 0 else ""
                        
                        # Color-coding concept (using symbols)
                        improvement_indicator = "↑" if delta_val > 0 else "↓" if delta_val < 0 else "→"
                        
                        print(f"{metric:<15} {orig_val:<12.4f} {enh_val:<12.4f} {delta_val:+8.4f} {improvement_indicator} {pct_sign}{pct_change:6.1f}%")
                
                # Show timing comparison
                if "Avg. Time (ms)" in orig and "Avg. Time (ms)" in enh:
                    orig_time = float(orig["Avg. Time (ms)"])
                    enh_time = float(enh["Avg. Time (ms)"])
                    delta_time_str = delta.get("Δ Avg. Time (ms)", "+0.00")
                    delta_time = float(delta_time_str.replace("+", ""))
                    
                    print(f"{'Time (ms)':<15} {orig_time:<12.2f} {enh_time:<12.2f} {delta_time:+8.2f}")
    
    def _display_enhancement_statistics(self, results: Dict[str, Any]):
        """Display query enhancement statistics."""
        print(f"\n🔍 QUERY ENHANCEMENT STATISTICS")
        print(f"{'='*80}")
        
        for dataset_name, dataset_data in results["detailed"].items():
            if "enhancement_statistics" in dataset_data:
                print(f"\n📁 Dataset: {dataset_name}")
                print(f"{'-'*40}")
                
                for method_key, stats in dataset_data["enhancement_statistics"].items():
                    method_name = method_key.replace("_enhancement_stats", "")
                    print(f"\n🔧 {method_name.upper()}:")
                    print(f"  Total queries: {stats['total_queries']}")
                    print(f"  Successfully enhanced: {stats['successful_enhancements']}")
                    print(f"  Failed enhancements: {stats['failed_enhancements']}")
                    print(f"  Success rate: {stats['successful_enhancements']/stats['total_queries']*100:.1f}%")
                    print(f"  Average tokens added: {stats['average_tokens_added']:.1f}")
                    
                    # Show examples
                    if stats.get("enhancement_examples"):
                        print(f"\n  📝 Enhancement Examples:")
                        for i, example in enumerate(stats["enhancement_examples"][:3], 1):
                            print(f"    {i}. Original: '{example['original_query']}'")
                            print(f"       Enhanced: '{example['enhanced_query']}'")
                            print(f"       Added tokens: {example['added_tokens']}")
                            print()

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
                       display_results: bool = True,
                       show_tokens: bool = False) -> Dict[str, Any]:
        """
        Compare all methods on a single query (useful for analysis).
        
        Args:
            query: Query text to compare
            dataset_name: Dataset to use (if None, uses first dataset)
            top_k: Number of results to retrieve
            display_results: Whether to display results
            show_tokens: Whether to show token importance from cross-encoders
            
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
            
            # Add token importance if requested (only works with reranked methods that use cross-encoders)
            if show_tokens and ("reranked" in method_name or "ce" in method_name):
                search_kwargs["include_token_importances"] = True
            
            results = retriever.search(query, top_k=top_k, **search_kwargs)
            elapsed = time.time() - start_time
            
            # Only add cross-encoder scores to methods that actually need them
            if (self.use_cross_encoders and self.cross_encoder_evaluator and 
                self._method_needs_cross_encoder(method_name)):
                results = self.cross_encoder_evaluator.score_all_results(query, results)
                
                # Extract cross-encoder scores
                bge_scores = [r.get("bge_ce_score", 0) for r in results if "bge_ce_score" in r]
                minilm_scores = [r.get("minilm_ce_score", 0) for r in results if "minilm_ce_score" in r]
                
                comparison_results["cross_encoder_scores"][method_name] = {
                    "bge": {
                        "avg": np.mean(bge_scores) if bge_scores else 0,
                        "scores": bge_scores
                    },
                    "minilm": {
                        "avg": np.mean(minilm_scores) if minilm_scores else 0,
                        "scores": minilm_scores
                    }
                }
            
            comparison_results["results"][method_name] = results
            comparison_results["timing"][method_name] = elapsed
        
        if display_results:
            self._display_comparison_results(comparison_results, show_tokens=show_tokens)
        
        return comparison_results
    
    def _display_comparison_results(self, comparison: Dict[str, Any], show_tokens: bool = False):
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
                if ce["bge"]["scores"]:
                    print(f"BGE CE avg: {ce['bge']['avg']:.3f}")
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
                if "bge_ce_score" in result:
                    ce_info.append(f"BGE: {result['bge_ce_score']:.3f}")
                if "minilm_ce_score" in result:
                    ce_info.append(f"MiniLM: {result['minilm_ce_score']:.3f}")
                if ce_info:
                    print(f"   CE Scores: {', '.join(ce_info)}")
                
                # Show token importance if available and requested
                if show_tokens and "minilm_token_importance" in result:
                    self._display_token_importance(result, query, max_tokens=10)
                
                print()
        
        print(f"{'='*80}") 
    
    def _extract_token_importance_summary(self, method_results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Extract token importance summary from method results."""
        token_summary = {
            "total_queries_with_tokens": 0,
            "sample_queries": {}
        }
        
        sample_count = 0
        max_samples = 5  # Limit samples to keep JSON size reasonable
        
        for query_id, results in method_results.items():
            has_token_data = False
            
            for result in results:
                if "minilm_token_importance" in result:
                    token_data = result["minilm_token_importance"]
                    if token_data.get("tokens_text") and token_data.get("tokens_query"):
                        has_token_data = True
                        break
            
            if has_token_data:
                token_summary["total_queries_with_tokens"] += 1
                
                # Add to samples if we haven't reached the limit
                if sample_count < max_samples:
                    # Get the top result's token importance
                    first_result = results[0] if results else {}
                    if "minilm_token_importance" in first_result:
                        token_data = first_result["minilm_token_importance"]
                        
                        # Take top 10 most important tokens from each
                        top_query_tokens = []
                        top_text_tokens = []
                        
                        if token_data.get("tokens_query") and token_data.get("importances_query"):
                            query_pairs = list(zip(token_data["tokens_query"], token_data["importances_query"]))
                            # Sort by importance (descending)
                            query_pairs.sort(key=lambda x: x[1], reverse=True)
                            top_query_tokens = [{"token": token, "importance": float(importance)} 
                                               for token, importance in query_pairs[:10]]
                        
                        if token_data.get("tokens_text") and token_data.get("importances_text"):
                            text_pairs = list(zip(token_data["tokens_text"], token_data["importances_text"]))
                            # Sort by importance (descending)
                            text_pairs.sort(key=lambda x: x[1], reverse=True)
                            top_text_tokens = [{"token": token, "importance": float(importance)} 
                                              for token, importance in text_pairs[:10]]
                        
                        token_summary["sample_queries"][query_id] = {
                            "top_query_tokens": top_query_tokens,
                            "top_text_tokens": top_text_tokens,
                            "chunk_preview": first_result.get("text", "")[:200] + "..." if len(first_result.get("text", "")) > 200 else first_result.get("text", "")
                        }
                        
                        sample_count += 1
        
        return token_summary
    
    def _display_token_importance(self, result: Dict[str, Any], query: str, max_tokens: int = 10):
        """Display token importance data in a readable format."""
        if "minilm_token_importance" not in result:
            return
        
        token_data = result["minilm_token_importance"]
        
        if not token_data.get("tokens_text") or not token_data.get("tokens_query"):
            return
        
        print(f"   🔍 Token Importance Analysis:")
        
        # Display query token importance
        query_tokens = token_data["tokens_query"][:max_tokens]
        query_importances = token_data["importances_query"][:max_tokens]
        
        if query_tokens:
            print(f"   📝 Query tokens (top {len(query_tokens)}):")
            for token, importance in zip(query_tokens, query_importances):
                # Create a simple visual indicator based on importance
                bar_length = int(importance * 10)  # Scale to 0-10 characters
                bar = "█" * bar_length + "░" * (10 - bar_length)
                print(f"     {token:12} |{bar}| {importance:.3f}")
        
        # Display text token importance
        text_tokens = token_data["tokens_text"][:max_tokens]
        text_importances = token_data["importances_text"][:max_tokens]
        
        if text_tokens:
            print(f"   📄 Text tokens (top {len(text_tokens)}):")
            for token, importance in zip(text_tokens, text_importances):
                # Create a simple visual indicator based on importance
                bar_length = int(importance * 10)  # Scale to 0-10 characters
                bar = "█" * bar_length + "░" * (10 - bar_length)
                print(f"     {token:12} |{bar}| {importance:.3f}")
    
    def _log_memory_usage(self, context: str = ""):
        """Log current memory usage."""
        try:
            process = psutil.Process(os.getpid())
            memory_info = process.memory_info()
            memory_mb = memory_info.rss / 1024 / 1024  # Convert to MB
            logger.info(f"Memory usage {context}: {memory_mb:.1f} MB")
        except Exception as e:
            logger.debug(f"Could not log memory usage: {e}") 