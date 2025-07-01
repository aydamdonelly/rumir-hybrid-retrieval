"""
Information Retrieval Metrics
Implements standard IR evaluation metrics: MRR, NDCG, Precision, Recall
Supports dual recall calculation for chunked documents.
"""

import logging
import numpy as np
from typing import Dict, List, Set, Any, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)


class IRMetrics:
    """
    Information Retrieval metrics implementation.
    Compatible with BEIR evaluation format with enhanced chunking support.
    """
    
    @staticmethod
    def _get_document_id(chunk_or_doc_id: str) -> str:
        """
        Extract document ID from chunk ID or return as-is if it's already a document ID.
        
        Args:
            chunk_or_doc_id: Chunk ID (e.g., "doc_123_chunk_0") or document ID (e.g., "doc_123")
            
        Returns:
            Document ID
        """
        if "_chunk_" in chunk_or_doc_id:
            return chunk_or_doc_id.split("_chunk_")[0]
        return chunk_or_doc_id
    
    @staticmethod
    def _is_chunked_result(result: Dict[str, Any]) -> bool:
        """
        Check if a result comes from a chunked document.
        
        Args:
            result: Search result dictionary
            
        Returns:
            True if result is from a chunked document
        """
        return (result.get("is_chunked", False) or 
                "_chunk_" in result.get("chunk_id", "") or
                result.get("total_chunks", 1) > 1)
    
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
                    # Extract document ID from chunk ID if necessary
                    doc_id = IRMetrics._get_document_id(result.get("doc_id", ""))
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
                    # Extract document ID from chunk ID if necessary
                    doc_id = IRMetrics._get_document_id(result.get("doc_id", ""))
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
                    
                # Count unique relevant documents found
                found_docs = set()
                for result in query_results[:k]:
                    doc_id = IRMetrics._get_document_id(result.get("doc_id", ""))
                    if doc_id in relevant_docs:
                        found_docs.add(doc_id)
                
                precision = len(found_docs) / k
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
        Compute Recall@k with dual calculation for chunked documents.
        
        Returns both document-level recall and chunk-level recall when applicable.
        
        Args:
            qrels: Ground truth relevance judgments
            results: Search results
            k_values: List of k values to compute Recall@k
            
        Returns:
            Dictionary of Recall@k scores (includes both doc-level and chunk-level if applicable)
        """
        recall_scores = {f"Recall@{k}": [] for k in k_values}
        recall_scores_doc = {f"Recall_Doc@{k}": [] for k in k_values}  # Document-level recall
        recall_scores_chunk = {f"Recall_Chunk@{k}": [] for k in k_values}  # Chunk-level recall
        
        for query_id, query_results in results.items():
            if query_id not in qrels:
                continue
                
            relevant_docs = set(qrels[query_id].keys())
            total_relevant = len(relevant_docs)
            
            if total_relevant == 0:
                continue
            
            # Check if any results are from chunked documents
            has_chunked_results = any(IRMetrics._is_chunked_result(result) for result in query_results)
            
            for k in k_values:
                # Standard recall (document-level for backward compatibility)
                found_docs = set()
                for result in query_results[:k]:
                    doc_id = IRMetrics._get_document_id(result.get("doc_id", ""))
                    if doc_id in relevant_docs:
                        found_docs.add(doc_id)
                
                doc_recall = len(found_docs) / total_relevant
                recall_scores[f"Recall@{k}"].append(doc_recall)
                recall_scores_doc[f"Recall_Doc@{k}"].append(doc_recall)
                
                if has_chunked_results:
                    # Chunk-level recall: for each relevant document, we need ALL its chunks to be found
                    chunk_recall_per_doc = []
                    
                    for relevant_doc in relevant_docs:
                        # Find all chunks for this document in the results
                        doc_chunks_in_results = []
                        doc_total_chunks = None
                        
                        for result in query_results[:k]:
                            result_doc_id = IRMetrics._get_document_id(result.get("doc_id", ""))
                            if result_doc_id == relevant_doc:
                                doc_chunks_in_results.append(result)
                                if IRMetrics._is_chunked_result(result):
                                    doc_total_chunks = result.get("total_chunks", 1)
                        
                        if doc_total_chunks is not None and doc_total_chunks > 1:
                            # Document was chunked, check if all chunks are found
                            unique_chunks = set(r.get("chunk_id", "") for r in doc_chunks_in_results)
                            chunk_recall_for_doc = len(unique_chunks) / doc_total_chunks
                        else:
                            # Document was not chunked, standard recall applies
                            chunk_recall_for_doc = 1.0 if doc_chunks_in_results else 0.0
                            
                        chunk_recall_per_doc.append(chunk_recall_for_doc)
                    
                    # Average chunk recall across all relevant documents
                    chunk_recall = np.mean(chunk_recall_per_doc) if chunk_recall_per_doc else 0.0
                    recall_scores_chunk[f"Recall_Chunk@{k}"].append(chunk_recall)
                else:
                    # No chunked results, chunk recall = document recall
                    recall_scores_chunk[f"Recall_Chunk@{k}"].append(doc_recall)
        
        # Compute mean across queries
        final_scores = {}
        
        # Standard recall (document-level)
        for metric, scores in recall_scores.items():
            final_scores[metric] = np.mean(scores) if scores else 0.0
        
        # Document-level recall (explicit)
        for metric, scores in recall_scores_doc.items():
            final_scores[metric] = np.mean(scores) if scores else 0.0
            
        # Chunk-level recall (when chunking is involved)
        for metric, scores in recall_scores_chunk.items():
            final_scores[metric] = np.mean(scores) if scores else 0.0
            
        return final_scores
    
    @staticmethod
    def compute_all_metrics(qrels: Dict[str, Dict[str, int]], 
                           results: Dict[str, List[Dict[str, Any]]],
                           k_values: List[int] = [1, 3, 5, 10, 100]) -> Dict[str, float]:
        """
        Compute all IR metrics at once, including dual recall for chunked documents.
        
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
            if "_Doc@" in metric_name:
                metric_type = "Recall_Doc"
            elif "_Chunk@" in metric_name:
                metric_type = "Recall_Chunk"
            else:
                metric_type = metric_name.split("@")[0]
            metric_groups[metric_type].append((metric_name, score))
        
        # Sort and display
        for metric_type in ["MRR", "NDCG", "Precision", "Recall", "Recall_Doc", "Recall_Chunk"]:
            if metric_type in metric_groups:
                metric_line = f"{metric_type:>12}: "
                metric_scores = sorted(metric_groups[metric_type], 
                                     key=lambda x: int(x[0].split("@")[1]))
                score_strs = [f"{score:.{decimal_places}f}" for _, score in metric_scores]
                metric_line += " ".join(f"{score:>8s}" for score in score_strs)
                lines.append(metric_line)
        
        return "\n".join(lines)
    
    @staticmethod
    def analyze_chunking_impact(qrels: Dict[str, Dict[str, int]], 
                               results: Dict[str, List[Dict[str, Any]]],
                               k_values: List[int] = [10]) -> Dict[str, Any]:
        """
        Analyze the impact of chunking on evaluation metrics.
        
        Args:
            qrels: Ground truth relevance judgments
            results: Search results
            k_values: K values to analyze
            
        Returns:
            Analysis of chunking impact
        """
        analysis = {
            "queries_analyzed": 0,
            "queries_with_chunked_results": 0,
            "chunking_statistics": {},
            "recall_comparison": {}
        }
        
        for query_id, query_results in results.items():
            if query_id not in qrels:
                continue
                
            analysis["queries_analyzed"] += 1
            
            # Check if this query has chunked results
            chunked_results = [r for r in query_results if IRMetrics._is_chunked_result(r)]
            if chunked_results:
                analysis["queries_with_chunked_results"] += 1
        
        # Compute recall metrics for comparison
        recall_metrics = IRMetrics.compute_recall(qrels, results, k_values)
        
        for k in k_values:
            doc_recall = recall_metrics.get(f"Recall_Doc@{k}", 0)
            chunk_recall = recall_metrics.get(f"Recall_Chunk@{k}", 0)
            
            analysis["recall_comparison"][f"k={k}"] = {
                "document_level_recall": doc_recall,
                "chunk_level_recall": chunk_recall,
                "difference": doc_recall - chunk_recall
            }
        
        analysis["chunking_rate"] = (analysis["queries_with_chunked_results"] / 
                                   analysis["queries_analyzed"] * 100 
                                   if analysis["queries_analyzed"] > 0 else 0)
        
        return analysis 