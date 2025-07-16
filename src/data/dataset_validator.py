"""
Dataset Validator for BEIR Datasets
Handles validation of dataset integrity, qrels completeness, and data quality checks.
"""

import logging
from typing import Dict, List, Any, Set, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class DatasetValidator:
    """
    Validates BEIR datasets for completeness, integrity, and quality.
    Performs comprehensive checks on corpus, queries, and qrels.
    """
    
    def __init__(self):
        """Initialize the dataset validator."""
        logger.info("DatasetValidator initialized")
    
    def validate_dataset(self, 
                        corpus: Dict[str, Any], 
                        queries: Dict[str, str], 
                        qrels: Dict[str, Dict[str, int]], 
                        dataset_name: str) -> Dict[str, Any]:
        """
        Perform comprehensive validation of a dataset.
        
        Args:
            corpus: Dict[doc_id, {"title": str, "text": str}]
            queries: Dict[query_id, query_text]
            qrels: Dict[query_id, Dict[doc_id, relevance_score]]
            dataset_name: Name of the dataset
            
        Returns:
            Comprehensive validation report
        """
        logger.info(f"Validating dataset: {dataset_name}")
        
        # Perform individual validation checks
        corpus_validation = self._validate_corpus(corpus)
        queries_validation = self._validate_queries(queries)
        qrels_validation = self._validate_qrels(qrels, corpus, queries)
        consistency_validation = self._validate_consistency(corpus, queries, qrels)
        completeness_validation = self._validate_completeness(corpus, queries, qrels)
        
        # Combine all validations
        validation_report = {
            "dataset_name": dataset_name,
            "validation_timestamp": self._get_timestamp(),
            "overall_status": "valid",
            "corpus_validation": corpus_validation,
            "queries_validation": queries_validation,
            "qrels_validation": qrels_validation,
            "consistency_validation": consistency_validation,
            "completeness_validation": completeness_validation,
            "summary": self._generate_summary(corpus, queries, qrels)
        }
        
        # Determine overall status
        if any(not validation["is_valid"] for validation in [
            corpus_validation, queries_validation, qrels_validation, 
            consistency_validation, completeness_validation
        ]):
            validation_report["overall_status"] = "invalid"
        
        logger.info(f"Dataset {dataset_name} validation: {validation_report['overall_status']}")
        return validation_report
    
    def _validate_corpus(self, corpus: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate corpus structure and content.
        
        Args:
            corpus: Corpus dictionary
            
        Returns:
            Corpus validation report
        """
        issues = []
        
        if not corpus:
            issues.append("Corpus is empty")
            return {"is_valid": False, "issues": issues, "stats": {}}
        
        # Check document structure
        empty_docs = 0
        missing_title = 0
        missing_text = 0
        
        for doc_id, doc_data in corpus.items():
            if not isinstance(doc_data, dict):
                issues.append(f"Document {doc_id} is not a dictionary")
                continue
            
            # Check for required fields
            if "title" not in doc_data:
                missing_title += 1
            if "text" not in doc_data:
                missing_text += 1
            
            # Check for empty content
            title = doc_data.get("title", "")
            text = doc_data.get("text", "")
            if not title and not text:
                empty_docs += 1
        
        # Generate warnings for common issues
        if missing_title > 0:
            issues.append(f"{missing_title} documents missing 'title' field")
        if missing_text > 0:
            issues.append(f"{missing_text} documents missing 'text' field")
        if empty_docs > 0:
            issues.append(f"{empty_docs} documents have empty title and text")
        
        stats = {
            "total_documents": len(corpus),
            "empty_documents": empty_docs,
            "missing_title": missing_title,
            "missing_text": missing_text
        }
        
        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "stats": stats
        }
    
    def _validate_queries(self, queries: Dict[str, str]) -> Dict[str, Any]:
        """
        Validate queries structure and content.
        
        Args:
            queries: Queries dictionary
            
        Returns:
            Queries validation report
        """
        issues = []
        
        if not queries:
            issues.append("Queries are empty")
            return {"is_valid": False, "issues": issues, "stats": {}}
        
        empty_queries = 0
        for query_id, query_text in queries.items():
            if not query_text or not query_text.strip():
                empty_queries += 1
        
        if empty_queries > 0:
            issues.append(f"{empty_queries} queries are empty")
        
        stats = {
            "total_queries": len(queries),
            "empty_queries": empty_queries,
            "avg_query_length": sum(len(q.split()) for q in queries.values()) / len(queries) if queries else 0
        }
        
        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "stats": stats
        }
    
    def _validate_qrels(self, 
                       qrels: Dict[str, Dict[str, int]], 
                       corpus: Dict[str, Any], 
                       queries: Dict[str, str]) -> Dict[str, Any]:
        """
        Validate qrels structure and content.
        
        Args:
            qrels: Qrels dictionary
            corpus: Corpus dictionary
            queries: Queries dictionary
            
        Returns:
            Qrels validation report
        """
        issues = []
        
        if not qrels:
            issues.append("Qrels are empty")
            return {"is_valid": False, "issues": issues, "stats": {}}
        
        # Check for orphaned query IDs (qrels without corresponding queries)
        orphaned_queries = set(qrels.keys()) - set(queries.keys())
        if orphaned_queries:
            issues.append(f"{len(orphaned_queries)} qrels reference non-existent queries")
        
        # Check for orphaned document IDs (qrels pointing to non-existent docs)
        orphaned_docs = set()
        invalid_relevance_scores = 0
        
        for query_id, query_rels in qrels.items():
            for doc_id, relevance in query_rels.items():
                if doc_id not in corpus:
                    orphaned_docs.add(doc_id)
                
                # Check relevance score validity (should be non-negative integer)
                if not isinstance(relevance, int) or relevance < 0:
                    invalid_relevance_scores += 1
        
        if orphaned_docs:
            issues.append(f"{len(orphaned_docs)} qrels reference non-existent documents")
        
        if invalid_relevance_scores > 0:
            issues.append(f"{invalid_relevance_scores} invalid relevance scores (should be non-negative integers)")
        
        # Calculate qrels statistics
        stats = self._calculate_qrels_stats(qrels)
        
        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "stats": stats,
            "orphaned_queries": list(orphaned_queries),
            "orphaned_documents": list(orphaned_docs)
        }
    
    def _validate_consistency(self, 
                            corpus: Dict[str, Any], 
                            queries: Dict[str, str], 
                            qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
        """
        Validate consistency between corpus, queries, and qrels.
        
        Args:
            corpus: Corpus dictionary
            queries: Queries dictionary
            qrels: Qrels dictionary
            
        Returns:
            Consistency validation report
        """
        issues = []
        
        # Check ID consistency
        corpus_ids = set(corpus.keys())
        query_ids = set(queries.keys())
        qrel_query_ids = set(qrels.keys())
        
        # Find referenced document IDs in qrels
        qrel_doc_ids = set()
        for query_rels in qrels.values():
            qrel_doc_ids.update(query_rels.keys())
        
        # Check for consistency issues
        unreferenced_docs = corpus_ids - qrel_doc_ids
        missing_doc_refs = qrel_doc_ids - corpus_ids
        queries_without_qrels = query_ids - qrel_query_ids
        qrels_without_queries = qrel_query_ids - query_ids
        
        if missing_doc_refs:
            issues.append(f"{len(missing_doc_refs)} documents referenced in qrels but not in corpus")
        
        if qrels_without_queries:
            issues.append(f"{len(qrels_without_queries)} qrels for queries not in query set")
        
        stats = {
            "total_corpus_documents": len(corpus_ids),
            "total_queries": len(query_ids),
            "total_qrel_queries": len(qrel_query_ids),
            "unreferenced_documents": len(unreferenced_docs),
            "missing_document_references": len(missing_doc_refs),
            "queries_without_qrels": len(queries_without_qrels),
            "qrels_without_queries": len(qrels_without_queries)
        }
        
        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "stats": stats
        }
    
    def _validate_completeness(self, 
                             corpus: Dict[str, Any], 
                             queries: Dict[str, str], 
                             qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
        """
        Validate completeness of dataset components.
        
        Args:
            corpus: Corpus dictionary
            queries: Queries dictionary
            qrels: Qrels dictionary
            
        Returns:
            Completeness validation report
        """
        issues = []
        
        # Check completeness ratios
        queries_with_qrels = len(qrels)
        total_queries = len(queries)
        qrels_completeness = queries_with_qrels / total_queries if total_queries > 0 else 0
        
        # Warning thresholds
        if qrels_completeness < 0.5:
            issues.append(f"Low qrels completeness: {qrels_completeness:.2%} of queries have relevance judgments")
        elif qrels_completeness < 0.8:
            issues.append(f"Moderate qrels completeness: {qrels_completeness:.2%} of queries have relevance judgments")
        
        # Check for reasonable dataset sizes
        if len(corpus) < 100:
            issues.append(f"Very small corpus: only {len(corpus)} documents")
        if len(queries) < 10:
            issues.append(f"Very small query set: only {len(queries)} queries")
        
        stats = {
            "qrels_completeness_ratio": qrels_completeness,
            "queries_with_qrels": queries_with_qrels,
            "total_queries": total_queries,
            "corpus_size": len(corpus),
            "avg_relevance_judgments_per_query": sum(len(qrel) for qrel in qrels.values()) / len(qrels) if qrels else 0
        }
        
        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "stats": stats
        }
    
    def _calculate_qrels_stats(self, qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
        """
        Calculate detailed statistics for qrels.
        
        Args:
            qrels: Qrels dictionary
            
        Returns:
            Qrels statistics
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
        
        # Calculate statistics
        relevant_per_query = [len(query_rels) for query_rels in qrels.values()]
        
        return {
            "total_judgments": total_judgments,
            "relevance_level_distribution": relevance_counts,
            "avg_relevant_docs_per_query": sum(relevant_per_query) / len(relevant_per_query) if relevant_per_query else 0,
            "min_relevant_docs_per_query": min(relevant_per_query) if relevant_per_query else 0,
            "max_relevant_docs_per_query": max(relevant_per_query) if relevant_per_query else 0,
            "queries_with_judgments": len(qrels)
        }
    
    def _generate_summary(self, 
                         corpus: Dict[str, Any], 
                         queries: Dict[str, str], 
                         qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
        """
        Generate a summary of dataset characteristics.
        
        Args:
            corpus: Corpus dictionary
            queries: Queries dictionary
            qrels: Qrels dictionary
            
        Returns:
            Dataset summary
        """
        # Calculate document statistics
        doc_lengths = []
        for doc_data in corpus.values():
            title = doc_data.get("title", "")
            text = doc_data.get("text", "")
            combined_text = f"{title} {text}".strip()
            doc_lengths.append(len(combined_text.split()))
        
        # Calculate query statistics
        query_lengths = [len(q.split()) for q in queries.values()]
        
        # Calculate qrels statistics
        total_relevance = sum(sum(rel_scores.values()) for rel_scores in qrels.values())
        
        return {
            "num_documents": len(corpus),
            "num_queries": len(queries),
            "num_qrels": len(qrels),
            "avg_document_length_words": sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0,
            "avg_query_length_words": sum(query_lengths) / len(query_lengths) if query_lengths else 0,
            "total_relevance_scores": total_relevance,
            "qrels_completeness_ratio": len(qrels) / len(queries) if queries else 0
        }
    
    def _get_timestamp(self) -> str:
        """Get current timestamp for validation report."""
        import datetime
        return datetime.datetime.now().isoformat()
    
    def validate_qrels_completeness(self, 
                                  corpus: Dict[str, Any], 
                                  queries: Dict[str, str], 
                                  qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
        """
        Focused validation of qrels completeness (backward compatibility method).
        
        Args:
            corpus: Corpus dictionary
            queries: Queries dictionary
            qrels: Qrels dictionary
            
        Returns:
            Qrels completeness validation report
        """
        # Check for queries without qrels
        queries_without_qrels = set(queries.keys()) - set(qrels.keys())
        
        # Check for qrels pointing to non-existent documents
        invalid_doc_refs = set()
        for query_id, query_rels in qrels.items():
            for doc_id in query_rels.keys():
                if doc_id not in corpus:
                    invalid_doc_refs.add(doc_id)
        
        return {
            "total_queries": len(queries),
            "queries_with_qrels": len(qrels),
            "queries_without_qrels": list(queries_without_qrels),
            "qrels_completeness_ratio": len(qrels) / len(queries) if queries else 0,
            "invalid_document_references": list(invalid_doc_refs),
            "qrels_valid": len(invalid_doc_refs) == 0,
            "all_qrels_loaded": len(queries_without_qrels) == 0
        }