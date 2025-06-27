"""
Information Retrieval Metrics
Implements standard IR evaluation metrics: MRR, NDCG, Precision, Recall
"""

import logging
import numpy as np
from typing import Dict, List, Set, Any, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)


class IRMetrics:
    """
    Information Retrieval metrics implementation.
    Compatible with BEIR evaluation format.
    """
    
    @staticmethod
    def compute_mrr(qrels: Dict[str, Dict[str, int]], 
                   results: Dict[str, List[Dict[str, Any]]],
                   k_values: List[int] = [10]) -> Dict[str, float]:
        """
        Compute Mean Reciprocal Rank (MRR).
        
        Args:
            qrels: Ground truth relevance judgments {query_id: {doc_id: relevance}}
            results: Search results {query_id: [result_dicts]}
            k_values: List of k values to compute MRR@k
            
        Returns:
            Dictionary of MRR@k scores
        """
        mrr_scores = {f"MRR@{k}": [] for k in k_values}
        
        for query_id, query_results in results.items():
            if query_id not in qrels:
                continue
                
            relevant_docs = set(qrels[query_id].keys())
            
            for k in k_values:
                rr = 0.0
                for rank, result in enumerate(query_results[:k], 1):
                    doc_id = result.get("doc_id", "")
                    if doc_id in relevant_docs:
                        rr = 1.0 / rank
                        break
                mrr_scores[f"MRR@{k}"].append(rr)
        
        # Compute mean across queries
        final_scores = {}
        for metric, scores in mrr_scores.items():
            final_scores[metric] = np.mean(scores) if scores else 0.0
            
        return final_scores
    
    @staticmethod
    def compute_ndcg(qrels: Dict[str, Dict[str, int]], 
                    results: Dict[str, List[Dict[str, Any]]],
                    k_values: List[int] = [1, 3, 5, 10, 100]) -> Dict[str, float]:
        """
        Compute Normalized Discounted Cumulative Gain (NDCG).
        
        Args:
            qrels: Ground truth relevance judgments
            results: Search results
            k_values: List of k values to compute NDCG@k
            
        Returns:
            Dictionary of NDCG@k scores
        """
        ndcg_scores = {f"NDCG@{k}": [] for k in k_values}
        
        for query_id, query_results in results.items():
            if query_id not in qrels:
                continue
                
            relevance_scores = qrels[query_id]
            
            for k in k_values:
                # Compute DCG@k
                dcg = 0.0
                for rank, result in enumerate(query_results[:k], 1):
                    doc_id = result.get("doc_id", "")
                    relevance = relevance_scores.get(doc_id, 0)
                    if relevance > 0:
                        dcg += relevance / np.log2(rank + 1)
                
                # Compute IDCG@k (ideal DCG)
                ideal_relevances = sorted(relevance_scores.values(), reverse=True)
                idcg = 0.0
                for rank, relevance in enumerate(ideal_relevances[:k], 1):
                    if relevance > 0:
                        idcg += relevance / np.log2(rank + 1)
                
                # Compute NDCG@k
                ndcg = dcg / idcg if idcg > 0 else 0.0
                ndcg_scores[f"NDCG@{k}"].append(ndcg)
        
        # Compute mean across queries
        final_scores = {}
        for metric, scores in ndcg_scores.items():
            final_scores[metric] = np.mean(scores) if scores else 0.0
            
        return final_scores
    
    @staticmethod
    def compute_precision(qrels: Dict[str, Dict[str, int]], 
                         results: Dict[str, List[Dict[str, Any]]],
                         k_values: List[int] = [1, 3, 5, 10, 100]) -> Dict[str, float]:
        """
        Compute Precision@k.
        
        Args:
            qrels: Ground truth relevance judgments
            results: Search results
            k_values: List of k values to compute Precision@k
            
        Returns:
            Dictionary of Precision@k scores
        """
        precision_scores = {f"Precision@{k}": [] for k in k_values}
        
        for query_id, query_results in results.items():
            if query_id not in qrels:
                continue
                
            relevant_docs = set(qrels[query_id].keys())
            
            for k in k_values:
                if k == 0:
                    continue
                    
                retrieved_docs = [result.get("doc_id", "") for result in query_results[:k]]
                relevant_retrieved = len([doc for doc in retrieved_docs if doc in relevant_docs])
                
                precision = relevant_retrieved / k
                precision_scores[f"Precision@{k}"].append(precision)
        
        # Compute mean across queries
        final_scores = {}
        for metric, scores in precision_scores.items():
            final_scores[metric] = np.mean(scores) if scores else 0.0
            
        return final_scores
    
    @staticmethod
    def compute_recall(qrels: Dict[str, Dict[str, int]], 
                      results: Dict[str, List[Dict[str, Any]]],
                      k_values: List[int] = [1, 3, 5, 10, 100]) -> Dict[str, float]:
        """
        Compute Recall@k.
        
        Args:
            qrels: Ground truth relevance judgments
            results: Search results
            k_values: List of k values to compute Recall@k
            
        Returns:
            Dictionary of Recall@k scores
        """
        recall_scores = {f"Recall@{k}": [] for k in k_values}
        
        for query_id, query_results in results.items():
            if query_id not in qrels:
                continue
                
            relevant_docs = set(qrels[query_id].keys())
            total_relevant = len(relevant_docs)
            
            if total_relevant == 0:
                continue
                
            for k in k_values:
                retrieved_docs = [result.get("doc_id", "") for result in query_results[:k]]
                relevant_retrieved = len([doc for doc in retrieved_docs if doc in relevant_docs])
                
                recall = relevant_retrieved / total_relevant
                recall_scores[f"Recall@{k}"].append(recall)
        
        # Compute mean across queries
        final_scores = {}
        for metric, scores in recall_scores.items():
            final_scores[metric] = np.mean(scores) if scores else 0.0
            
        return final_scores
    
    @staticmethod
    def compute_all_metrics(qrels: Dict[str, Dict[str, int]], 
                           results: Dict[str, List[Dict[str, Any]]],
                           k_values: List[int] = [1, 3, 5, 10, 100]) -> Dict[str, float]:
        """
        Compute all IR metrics at once.
        
        Args:
            qrels: Ground truth relevance judgments
            results: Search results
            k_values: List of k values to compute metrics
            
        Returns:
            Dictionary of all metric scores
        """
        all_metrics = {}
        
        # Compute each metric
        all_metrics.update(IRMetrics.compute_mrr(qrels, results, k_values))
        all_metrics.update(IRMetrics.compute_ndcg(qrels, results, k_values))
        all_metrics.update(IRMetrics.compute_precision(qrels, results, k_values))
        all_metrics.update(IRMetrics.compute_recall(qrels, results, k_values))
        
        return all_metrics
    
    @staticmethod
    def format_results(metrics: Dict[str, float], 
                      method_name: str = "",
                      decimal_places: int = 4) -> str:
        """
        Format metrics results for display.
        
        Args:
            metrics: Dictionary of metric scores
            method_name: Name of the method (for display)
            decimal_places: Number of decimal places to show
            
        Returns:
            Formatted string
        """
        lines = []
        if method_name:
            lines.append(f"=== {method_name} ===")
        
        # Group by metric type
        metric_groups = defaultdict(list)
        for metric_name, score in metrics.items():
            metric_type = metric_name.split("@")[0]
            metric_groups[metric_type].append((metric_name, score))
        
        # Sort and display
        for metric_type in ["MRR", "NDCG", "Precision", "Recall"]:
            if metric_type in metric_groups:
                metric_line = f"{metric_type:>9}: "
                metric_scores = sorted(metric_groups[metric_type], 
                                     key=lambda x: int(x[0].split("@")[1]))
                score_strs = [f"{score:.{decimal_places}f}" for _, score in metric_scores]
                metric_line += " ".join(f"{score:>8s}" for score in score_strs)
                lines.append(metric_line)
        
        return "\n".join(lines) 