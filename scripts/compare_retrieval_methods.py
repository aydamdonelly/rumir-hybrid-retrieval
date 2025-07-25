#!/usr/bin/env python3
"""
Compare Retrieval Methods Script
Compares hierarchical lexical search with regular BM25 for performance and accuracy.
"""

import sys
import os
import time
import json
import argparse
import logging
from typing import Dict, List, Any
from pathlib import Path
import pandas as pd

# Add the src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from retrieval.retriever_factory import RetrieverFactory
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RetrievalComparison:
    """Compare different retrieval methods"""
    
    def __init__(self, dataset_name: str, data_path: str):
        self.dataset_name = dataset_name
        self.data_path = data_path
        self.results = {}
        
        # Load BEIR dataset for evaluation
        logger.info(f"Loading BEIR dataset: {dataset_name}")
        self.corpus, self.queries, self.qrels = GenericDataLoader(
            data_folder=data_path
        ).load(split="test")
        
        logger.info(f"Dataset loaded: {len(self.corpus)} docs, {len(self.queries)} queries")
    
    def create_retrievers(self) -> Dict[str, Any]:
        """Create different retrievers for comparison"""
        
        retrievers = {}
        
        logger.info("Creating retrievers...")
        
        # 1. Regular BM25
        try:
            retrievers["bm25"] = RetrieverFactory.create_retriever(
                config_name="bm25",
                dataset_name=self.dataset_name
            )
            logger.info("✅ BM25 retriever created")
        except Exception as e:
            logger.error(f"❌ Failed to create BM25 retriever: {e}")
        
        # 2. Hierarchical Lexical
        try:
            retrievers["hierarchical_lexical"] = RetrieverFactory.create_retriever(
                config_name="hierarchical_lexical", 
                dataset_name=self.dataset_name
            )
            logger.info("✅ Hierarchical lexical retriever created")
        except Exception as e:
            logger.error(f"❌ Failed to create hierarchical retriever: {e}")
        
        # 3. Semantic (for comparison)
        try:
            retrievers["semantic"] = RetrieverFactory.create_retriever(
                config_name="semantic",
                dataset_name=self.dataset_name
            )
            logger.info("✅ Semantic retriever created")
        except Exception as e:
            logger.error(f"❌ Failed to create semantic retriever: {e}")
        
        # 4. Hybrid (Hierarchical + BM25 + Semantic)
        try:
            retrievers["hybrid_hierarchical"] = RetrieverFactory.create_retriever(
                config_name="hybrid_hierarchical",
                dataset_name=self.dataset_name
            )
            logger.info("✅ Hybrid hierarchical retriever created")
        except Exception as e:
            logger.error(f"❌ Failed to create hybrid retriever: {e}")
        
        return retrievers
    
    def evaluate_retriever(self, retriever_name: str, retriever, 
                          max_queries: int = None, top_k: int = 100) -> Dict[str, Any]:
        """Evaluate a single retriever"""
        
        logger.info(f"Evaluating {retriever_name}...")
        
        # Limit queries for testing
        test_queries = dict(list(self.queries.items())[:max_queries]) if max_queries else self.queries
        
        results_dict = {}
        total_time = 0
        query_times = []
        
        logger.info(f"Running {len(test_queries)} queries...")
        
        for i, (qid, query_text) in enumerate(test_queries.items()):
            if (i + 1) % 10 == 0:
                logger.info(f"  Processed {i+1}/{len(test_queries)} queries")
            
            # Time the search
            start_time = time.time()
            
            try:
                # Perform search
                search_results = retriever.search(query_text, top_k=top_k)
                
                # Convert to BEIR format
                results_dict[qid] = {}
                for result in search_results:
                    doc_id = str(result.get('doc_id', result.get('chunk_id', '')))
                    score = float(result.get('score', 0.0))
                    results_dict[qid][doc_id] = score
                
                # Record timing
                query_time = time.time() - start_time
                query_times.append(query_time)
                total_time += query_time
                
            except Exception as e:
                logger.warning(f"Query {qid} failed: {e}")
                results_dict[qid] = {}
                query_times.append(0)
        
        # Calculate metrics using BEIR
        logger.info(f"Calculating metrics for {retriever_name}...")
        
        evaluator = EvaluateRetrieval()
        
        # Standard metrics
        ndcg, map_score, recall, precision = evaluator.evaluate(
            qrels=self.qrels,
            results=results_dict,
            k_values=[10, 100]
        )
        
        # Performance metrics
        avg_query_time = total_time / len(test_queries) if test_queries else 0
        queries_per_second = len(test_queries) / total_time if total_time > 0 else 0
        
        evaluation_results = {
            "retriever": retriever_name,
            "metrics": {
                "ndcg@10": ndcg["NDCG@10"],
                "ndcg@100": ndcg["NDCG@100"],
                "map@10": map_score["MAP@10"],
                "map@100": map_score["MAP@100"],
                "recall@10": recall["Recall@10"],
                "recall@100": recall["Recall@100"],
                "precision@10": precision["P@10"],
                "precision@100": precision["P@100"]
            },
            "performance": {
                "total_queries": len(test_queries),
                "total_time_seconds": total_time,
                "avg_query_time_ms": avg_query_time * 1000,
                "queries_per_second": queries_per_second,
                "min_query_time_ms": min(query_times) * 1000 if query_times else 0,
                "max_query_time_ms": max(query_times) * 1000 if query_times else 0
            }
        }
        
        logger.info(f"✅ {retriever_name} evaluation completed")
        logger.info(f"   NDCG@10: {ndcg['NDCG@10']:.4f}")
        logger.info(f"   Recall@100: {recall['Recall@100']:.4f}")
        logger.info(f"   Avg query time: {avg_query_time*1000:.1f}ms")
        
        return evaluation_results
    
    def run_comparison(self, max_queries: int = None, top_k: int = 100) -> Dict[str, Any]:
        """Run full comparison between methods"""
        
        logger.info("="*60)
        logger.info("STARTING RETRIEVAL METHOD COMPARISON")
        logger.info("="*60)
        
        # Create retrievers
        retrievers = self.create_retrievers()
        
        if not retrievers:
            logger.error("No retrievers created successfully!")
            return {}
        
        # Run evaluations
        comparison_results = {
            "dataset": self.dataset_name,
            "total_documents": len(self.corpus),
            "total_queries": len(self.queries),
            "test_queries": max_queries or len(self.queries),
            "top_k": top_k,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "results": {}
        }
        
        for retriever_name, retriever in retrievers.items():
            try:
                result = self.evaluate_retriever(
                    retriever_name, retriever, 
                    max_queries=max_queries, 
                    top_k=top_k
                )
                comparison_results["results"][retriever_name] = result
                
            except Exception as e:
                logger.error(f"Failed to evaluate {retriever_name}: {e}")
                comparison_results["results"][retriever_name] = {
                    "error": str(e)
                }
        
        return comparison_results
    
    def print_comparison_table(self, results: Dict[str, Any]):
        """Print a nice comparison table"""
        
        logger.info("\n" + "="*80)
        logger.info("RETRIEVAL METHOD COMPARISON RESULTS")
        logger.info("="*80)
        
        if not results.get("results"):
            logger.error("No results to display!")
            return
        
        # Extract data for table
        methods = []
        for method_name, method_results in results["results"].items():
            if "error" in method_results:
                continue
                
            methods.append({
                "Method": method_name,
                "NDCG@10": method_results["metrics"]["ndcg@10"],
                "NDCG@100": method_results["metrics"]["ndcg@100"],
                "Recall@10": method_results["metrics"]["recall@10"],
                "Recall@100": method_results["metrics"]["recall@100"],
                "Avg Query Time (ms)": method_results["performance"]["avg_query_time_ms"],
                "Queries/sec": method_results["performance"]["queries_per_second"]
            })
        
        if not methods:
            logger.error("No successful evaluations to display!")
            return
        
        # Create DataFrame for nice formatting
        df = pd.DataFrame(methods)
        df = df.round(4)
        
        print("\n" + str(df.to_string(index=False)))
        
        # Find best performers
        if len(methods) > 1:
            print("\n" + "="*40)
            print("BEST PERFORMERS:")
            print("="*40)
            
            best_ndcg10 = df.loc[df['NDCG@10'].idxmax(), 'Method']
            best_recall100 = df.loc[df['Recall@100'].idxmax(), 'Method']
            fastest = df.loc[df['Avg Query Time (ms)'].idxmin(), 'Method']
            
            print(f"🏆 Best NDCG@10: {best_ndcg10} ({df['NDCG@10'].max():.4f})")
            print(f"🎯 Best Recall@100: {best_recall100} ({df['Recall@100'].max():.4f})")
            print(f"⚡ Fastest: {fastest} ({df['Avg Query Time (ms)'].min():.1f}ms)")
        
        print("\n")


def main():
    parser = argparse.ArgumentParser(description="Compare retrieval methods")
    parser.add_argument("dataset", help="Dataset name (e.g., msmarco)")
    parser.add_argument("data_path", help="Path to BEIR dataset directory")
    parser.add_argument("--max-queries", type=int, default=100,
                       help="Maximum number of queries to test (default: 100)")
    parser.add_argument("--top-k", type=int, default=100,
                       help="Number of results to retrieve per query (default: 100)")
    parser.add_argument("--output", help="Output file for results (JSON)")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Validate paths
    if not os.path.exists(args.data_path):
        logger.error(f"Data path does not exist: {args.data_path}")
        sys.exit(1)
    
    try:
        # Run comparison
        comparison = RetrievalComparison(args.dataset, args.data_path)
        results = comparison.run_comparison(
            max_queries=args.max_queries,
            top_k=args.top_k
        )
        
        # Display results
        comparison.print_comparison_table(results)
        
        # Save results if requested
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            logger.info(f"Results saved to {args.output}")
        
        logger.info("🎉 Comparison completed successfully!")
        
    except Exception as e:
        logger.error(f"💥 Comparison failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()