#!/usr/bin/env python3
"""
Fusion Comparison Testing Script

This script compares two fusion methods to demonstrate why semantic enrichment helps:
1. Semantic Enriched Score Fusion - extracts tokens from semantic results to enhance BM25
2. CE Score Fusion - direct fusion of semantic and BM25 without token enhancement

The goal is to show how semantic enrichment enables BM25 to find relevant documents
that pure semantic search misses by expanding the token space.
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Any
from tqdm import tqdm

from src.retrieval.dual_retrievers import SemanticEnrichedScoreFusionRetriever
from src.retrieval.ce_score_fusion_retriever import CEScoreFusionRetriever
from src.data.dataset_loader import DatasetLoader
from src.evaluation.metrics import IRMetrics

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FusionComparisonAnalyzer:
    """Analyzes the differences between fusion methods to understand semantic enrichment benefits."""
    
    def __init__(self, dataset_name: str, max_queries: int = 250):
        self.dataset_name = dataset_name
        self.max_queries = max_queries
        
        logger.info(f"Initializing fusion comparison analyzer for {dataset_name}")
        logger.info(f"Max queries: {max_queries}")
        
        try:
            # Initialize retrievers with error handling
            logger.info("Initializing Semantic Enriched Score Fusion Retriever...")
            self.semantic_enriched = SemanticEnrichedScoreFusionRetriever(
                dataset_name=dataset_name,
                tokens_to_add=30,  # Standard parameter
                token_extraction_docs=10,  # Standard parameter
                use_minilm=True,
                use_bge=False,
                more_overlap=False
            )
            logger.info("Semantic Enriched Score Fusion Retriever initialized successfully")
            
            logger.info("Initializing CE Score Fusion Retriever...")
            self.ce_fusion = CEScoreFusionRetriever(
                dataset_name=dataset_name,
                ce_model="minilm",
                bm25_k=100,
                semantic_k=100
            )
            logger.info("CE Score Fusion Retriever initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize retrievers: {e}")
            logger.error("This might be due to missing vector indices or incorrect dataset name")
            logger.error(f"Expected dataset name format: '{dataset_name}' (case-sensitive)")
            raise
        
        # Initialize metrics calculator
        self.ir_metrics = IRMetrics()
        
        # Load dataset
        self.dataset_loader = DatasetLoader()
        self.queries, self.qrels = self._load_dataset()
        
    def _load_dataset(self):
        """Load dataset queries and relevance judgments."""
        try:
            # Use the DatasetLoader to load the full dataset
            corpus, queries, qrels = self.dataset_loader.load_dataset(self.dataset_name)
            
            # Limit to max_queries
            if len(queries) > self.max_queries:
                # Use consistent random seed for reproducible results
                random.seed(42)
                query_ids = list(queries.keys())
                selected_ids = random.sample(query_ids, self.max_queries)
                queries = {qid: queries[qid] for qid in selected_ids}
                qrels = {qid: qrels[qid] for qid in selected_ids if qid in qrels}
            
            logger.info(f"Loaded {len(queries)} queries for {self.dataset_name}")
            return queries, qrels
            
        except Exception as e:
            logger.error(f"Failed to load dataset {self.dataset_name}: {e}")
            raise
    
    def _analyze_token_enhancement_benefit(self, query_id: str, query_text: str, 
                                         semantic_enriched_results: List[Dict],
                                         ce_fusion_results: List[Dict]) -> Dict[str, Any]:
        """
        Analyze how semantic enrichment helped BM25 find relevant documents.
        
        This is the core analysis to show WHY semantic enrichment works.
        """
        analysis = {
            "query_id": query_id,
            "query_text": query_text,
            "semantic_enriched_unique": 0,
            "ce_fusion_unique": 0,
            "overlap_count": 0,
            "semantic_enriched_better_relevance": 0,
            "token_enhancement_examples": []
        }
        
        # Extract document IDs from both result sets
        semantic_enriched_docs = {r.get('id', r.get('doc_id')): r for r in semantic_enriched_results[:10]}
        ce_fusion_docs = {r.get('id', r.get('doc_id')): r for r in ce_fusion_results[:10]}
        
        # Calculate overlaps and unique documents
        semantic_enriched_ids = set(semantic_enriched_docs.keys())
        ce_fusion_ids = set(ce_fusion_docs.keys())
        
        overlap_ids = semantic_enriched_ids & ce_fusion_ids
        semantic_enriched_unique_ids = semantic_enriched_ids - ce_fusion_ids
        ce_fusion_unique_ids = ce_fusion_ids - semantic_enriched_ids
        
        analysis["overlap_count"] = len(overlap_ids)
        analysis["semantic_enriched_unique"] = len(semantic_enriched_unique_ids)
        analysis["ce_fusion_unique"] = len(ce_fusion_unique_ids)
        
        # Check relevance of unique documents (if we have qrels)
        relevant_docs = set()
        if query_id in self.qrels:
            relevant_docs = {doc_id for doc_id, rel in self.qrels[query_id].items() if rel > 0}
        
        # Count how many unique documents from semantic enriched are actually relevant
        semantic_enriched_unique_relevant = semantic_enriched_unique_ids & relevant_docs
        ce_fusion_unique_relevant = ce_fusion_unique_ids & relevant_docs
        
        analysis["semantic_enriched_unique_relevant"] = len(semantic_enriched_unique_relevant)
        analysis["ce_fusion_unique_relevant"] = len(ce_fusion_unique_relevant)
        
        # Extract token enhancement examples from semantic enriched results
        for result in semantic_enriched_results[:3]:  # Top 3 examples
            if 'extracted_tokens' in result and result['extracted_tokens']:
                doc_id = result.get('id', result.get('doc_id'))
                analysis["token_enhancement_examples"].append({
                    "doc_id": doc_id,
                    "original_query": result.get('original_query', query_text),
                    "enhanced_query": result.get('enhanced_query', ''),
                    "extracted_tokens": result.get('extracted_tokens', []),
                    "is_unique_to_semantic_enriched": doc_id in semantic_enriched_unique_ids,
                    "is_relevant": doc_id in relevant_docs
                })
        
        return analysis
    
    def run_comparison(self, top_k: int = 10) -> Dict[str, Any]:
        """
        Run the fusion comparison analysis.
        
        Args:
            top_k: Number of results to retrieve and evaluate
            
        Returns:
            Comprehensive comparison results
        """
        logger.info(f"Starting fusion comparison for {self.dataset_name} with {len(self.queries)} queries")
        
        results = {
            "dataset": self.dataset_name,
            "total_queries": len(self.queries),
            "top_k": top_k,
            "semantic_enriched_metrics": {},
            "ce_fusion_metrics": {},
            "query_analyses": [],
            "summary_statistics": {}
        }
        
        semantic_enriched_all_results = []
        ce_fusion_all_results = []
        detailed_analyses = []
        
        # Process each query
        for query_id, query_text in tqdm(self.queries.items(), desc="Processing queries"):
            try:
                # Get results from both methods
                semantic_enriched_results = self.semantic_enriched.search(query_text, top_k=top_k)
                ce_fusion_results = self.ce_fusion.search(query_text, top_k=top_k)
                
                # Store results for overall evaluation
                semantic_enriched_all_results.append({
                    "query_id": query_id,
                    "results": semantic_enriched_results
                })
                ce_fusion_all_results.append({
                    "query_id": query_id,
                    "results": ce_fusion_results
                })
                
                # Perform detailed analysis
                query_analysis = self._analyze_token_enhancement_benefit(
                    query_id, query_text, semantic_enriched_results, ce_fusion_results
                )
                detailed_analyses.append(query_analysis)
                
            except Exception as e:
                logger.error(f"Error processing query {query_id}: {e}")
                continue
        
        # Calculate overall metrics
        if semantic_enriched_all_results and ce_fusion_all_results:
            # Convert results to the format expected by IRMetrics
            semantic_enriched_results_dict = {}
            ce_fusion_results_dict = {}
            
            for result_data in semantic_enriched_all_results:
                query_id = result_data["query_id"]
                # Make sure each result has the required fields
                processed_results = []
                for r in result_data["results"]:
                    processed_result = r.copy()
                    # Ensure doc_id is present
                    if "doc_id" not in processed_result and "id" in processed_result:
                        processed_result["doc_id"] = processed_result["id"]
                    processed_results.append(processed_result)
                semantic_enriched_results_dict[query_id] = processed_results
            
            for result_data in ce_fusion_all_results:
                query_id = result_data["query_id"]
                processed_results = []
                for r in result_data["results"]:
                    processed_result = r.copy()
                    if "doc_id" not in processed_result and "id" in processed_result:
                        processed_result["doc_id"] = processed_result["id"]
                    processed_results.append(processed_result)
                ce_fusion_results_dict[query_id] = processed_results
            
            # Calculate metrics using IRMetrics
            semantic_enriched_metrics = self.ir_metrics.compute_all_metrics(
                self.qrels, semantic_enriched_results_dict, k_values=[top_k]
            )
            ce_fusion_metrics = self.ir_metrics.compute_all_metrics(
                self.qrels, ce_fusion_results_dict, k_values=[top_k]
            )
            
            results["semantic_enriched_metrics"] = semantic_enriched_metrics
            results["ce_fusion_metrics"] = ce_fusion_metrics
        
        # Calculate summary statistics
        total_semantic_unique = sum(a["semantic_enriched_unique"] for a in detailed_analyses)
        total_ce_fusion_unique = sum(a["ce_fusion_unique"] for a in detailed_analyses)
        total_semantic_unique_relevant = sum(a["semantic_enriched_unique_relevant"] for a in detailed_analyses)
        total_ce_fusion_unique_relevant = sum(a["ce_fusion_unique_relevant"] for a in detailed_analyses)
        total_overlap = sum(a["overlap_count"] for a in detailed_analyses)
        
        # Count queries where semantic enrichment found additional relevant docs
        queries_with_semantic_benefit = sum(1 for a in detailed_analyses if a["semantic_enriched_unique_relevant"] > 0)
        queries_with_ce_benefit = sum(1 for a in detailed_analyses if a["ce_fusion_unique_relevant"] > 0)
        
        # Extract token usage statistics
        total_token_examples = sum(len(a["token_enhancement_examples"]) for a in detailed_analyses)
        unique_tokens_found = set()
        for analysis in detailed_analyses:
            for example in analysis["token_enhancement_examples"]:
                unique_tokens_found.update(example["extracted_tokens"])
        
        results["summary_statistics"] = {
            "total_semantic_enriched_unique_docs": total_semantic_unique,
            "total_ce_fusion_unique_docs": total_ce_fusion_unique,
            "total_semantic_enriched_unique_relevant": total_semantic_unique_relevant,
            "total_ce_fusion_unique_relevant": total_ce_fusion_unique_relevant,
            "total_overlap_docs": total_overlap,
            "queries_benefiting_from_semantic_enrichment": queries_with_semantic_benefit,
            "queries_benefiting_from_ce_fusion": queries_with_ce_benefit,
            "semantic_enrichment_benefit_rate": queries_with_semantic_benefit / len(detailed_analyses),
            "ce_fusion_benefit_rate": queries_with_ce_benefit / len(detailed_analyses),
            "total_token_enhancement_examples": total_token_examples,
            "unique_extracted_tokens_count": len(unique_tokens_found),
            "average_overlap_percentage": (total_overlap / (len(detailed_analyses) * top_k)) * 100
        }
        
        results["query_analyses"] = detailed_analyses
        
        return results
    
    def print_summary(self, results: Dict[str, Any]):
        """Print a human-readable summary of the comparison results."""
        stats = results["summary_statistics"]
        
        print("\n" + "="*80)
        print(f"FUSION COMPARISON SUMMARY: {results['dataset']}")
        print("="*80)
        print(f"Dataset: {results['dataset']}")
        print(f"Total Queries Analyzed: {results['total_queries']}")
        print(f"Top-K Retrieved: {results['top_k']}")
        
        print("\nUNIQUE DOCUMENT RETRIEVAL:")
        print(f"  Semantic Enriched Unique Documents: {stats['total_semantic_enriched_unique_docs']}")
        print(f"  CE Fusion Unique Documents: {stats['total_ce_fusion_unique_docs']}")
        print(f"  Average Overlap: {stats['average_overlap_percentage']:.1f}%")
        
        print("\nRELEVANCE ANALYSIS:")
        print(f"  Semantic Enriched Unique + Relevant: {stats['total_semantic_enriched_unique_relevant']}")
        print(f"  CE Fusion Unique + Relevant: {stats['total_ce_fusion_unique_relevant']}")
        
        print(f"\nQUERY-LEVEL BENEFITS:")
        print(f"  Queries benefiting from Semantic Enrichment: {stats['queries_benefiting_from_semantic_enrichment']} ({stats['semantic_enrichment_benefit_rate']:.1%})")
        print(f"  Queries benefiting from CE Fusion: {stats['queries_benefiting_from_ce_fusion']} ({stats['ce_fusion_benefit_rate']:.1%})")
        
        print(f"\nTOKEN ENHANCEMENT ANALYSIS:")
        print(f"  Total Token Enhancement Examples: {stats['total_token_enhancement_examples']}")
        print(f"  Unique Extracted Tokens: {stats['unique_extracted_tokens_count']}")
        
        # Print some example token enhancements
        print(f"\nSAMPLE TOKEN ENHANCEMENTS:")
        example_count = 0
        for query_analysis in results["query_analyses"][:5]:  # Show first 5 queries
            if query_analysis["token_enhancement_examples"]:
                print(f"\nQuery: {query_analysis['query_text']}")
                for example in query_analysis["token_enhancement_examples"][:1]:  # First example per query
                    print(f"  Original: '{example['original_query']}'")
                    print(f"  Enhanced: '{example['enhanced_query']}'")
                    print(f"  Extracted Tokens: {example['extracted_tokens']}")
                    print(f"  Unique to Semantic Enriched: {example['is_unique_to_semantic_enriched']}")
                    print(f"  Relevant Document: {example['is_relevant']}")
                example_count += 1
                if example_count >= 3:
                    break
        
        print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(description="Compare Semantic Enriched Score Fusion vs CE Score Fusion")
    parser.add_argument("--dataset", "--datasets", type=str, default="hotpotqa", 
                       help="Dataset to test on (hotpotqa, msmarco, fever, etc.)")
    parser.add_argument("--max-queries", type=int, default=250,
                       help="Maximum number of queries to test")
    parser.add_argument("--top-k", type=int, default=10,
                       help="Number of results to retrieve per query")
    parser.add_argument("--output-file", type=str, 
                       help="JSON file to save detailed results")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Map dataset name to proper format
    dataset_mapping = {
        "hotpotqa": "HotpotQA",
        "msmarco": "MSMARCO", 
        "fever": "FEVER",
        "nq": "NQ",
        "fiqa": "FiQA",
        "trec-covid": "TREC-Covid",
        "climate-fever": "Climate-FEVER"
    }
    
    dataset_name = dataset_mapping.get(args.dataset.lower(), args.dataset)
    
    print(f"Starting fusion comparison analysis...")
    print(f"Dataset: {dataset_name}")
    print(f"Max queries: {args.max_queries}")
    print(f"Top-K: {args.top_k}")
    
    # Run the comparison
    analyzer = FusionComparisonAnalyzer(dataset_name, args.max_queries)
    results = analyzer.run_comparison(args.top_k)
    
    # Print summary
    analyzer.print_summary(results)
    
    # Save detailed results if requested
    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\nDetailed results saved to: {args.output_file}")


if __name__ == "__main__":
    main()