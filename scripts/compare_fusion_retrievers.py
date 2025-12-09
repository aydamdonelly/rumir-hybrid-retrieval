#!/usr/bin/env python3
"""
Fusion Retriever Comparison Script

Compares SemanticEnrichedScoreFusionRetriever and CEScoreFusionRetriever to identify:
1. Chunks that semantic enriched score fusion found (that are relevant) but CE score fusion didn't
2. Extracted tokens that led to semantic enriched score fusion finding these chunks

Usage:
    python scripts/compare_fusion_retrievers.py --dataset msmarco --top_k 20 --max_queries 100
"""

import argparse
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Set, Tuple
from collections import defaultdict

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS
from src.data.dataset_loader import DatasetLoader
from src.retrieval.dual_retrievers import SemanticEnrichedScoreFusionRetriever
from src.retrieval.ce_score_fusion_retriever import CEScoreFusionRetriever
from src.utils.helpers import setup_logging

logger = logging.getLogger(__name__)


class FusionRetrieverComparator:
    """Compares two fusion retriever approaches and analyzes differences."""
    
    def __init__(self, dataset_name: str, top_k: int = 20):
        """
        Initialize the comparator.
        
        Args:
            dataset_name: Name of the dataset to evaluate on
            top_k: Number of top results to retrieve and compare
        """
        self.dataset_name = dataset_name
        self.top_k = top_k
        
        # Initialize retrievers with same cross-encoder settings for fair comparison
        self.semantic_enriched_retriever = SemanticEnrichedScoreFusionRetriever(
            dataset_name=dataset_name,
            tokens_to_add=5,  # Default token extraction settings
            token_extraction_docs=3,
            use_minilm=True,
            use_bge=False
        )
        
        self.ce_fusion_retriever = CEScoreFusionRetriever(
            dataset_name=dataset_name,
            ce_model="minilm",
            bm25_k=100,
            semantic_k=100
        )
        
        # Load dataset
        self.dataset_loader = DatasetLoader()
        self.corpus, self.queries, self.qrels = self.dataset_loader.load_dataset(dataset_name)
        
        logger.info(f"Initialized comparator for {dataset_name}")
        logger.info(f"Corpus size: {len(self.corpus)}")
        logger.info(f"Queries count: {len(self.queries)}")
        
    def _get_relevant_chunks(self, query_id: str) -> Set[str]:
        """Get relevant document/chunk IDs for a query."""
        relevant_docs = set()
        if query_id in self.qrels:
            for doc_id, relevance in self.qrels[query_id].items():
                if relevance > 0:  # Assuming relevance > 0 means relevant
                    relevant_docs.add(doc_id)
        return relevant_docs
    
    def _extract_doc_ids(self, results: List[Dict[str, Any]]) -> Set[str]:
        """Extract document IDs from retrieval results to match with qrels."""
        doc_ids = set()
        for result in results:
            # Use doc_id directly since qrels contains document IDs, not chunk IDs
            doc_id = result.get('doc_id', '')
            if doc_id:
                doc_ids.add(doc_id)
        return doc_ids
    
    def compare_single_query(self, query_id: str, query_text: str) -> Dict[str, Any]:
        """
        Compare retrievers on a single query.
        
        Args:
            query_id: Query identifier
            query_text: Query text
            
        Returns:
            Dictionary containing comparison results
        """
        logger.debug(f"Comparing query {query_id}: {query_text}")
        
        # Get results from both retrievers
        semantic_enriched_results = self.semantic_enriched_retriever.search(query_text, top_k=self.top_k)
        ce_fusion_results = self.ce_fusion_retriever.search(query_text, top_k=self.top_k)
        
        # Extract document IDs
        semantic_enriched_docs = self._extract_doc_ids(semantic_enriched_results)
        ce_fusion_docs = self._extract_doc_ids(ce_fusion_results)
        
        # Get relevant documents for this query
        relevant_docs = self._get_relevant_chunks(query_id)
        
        # Find documents that semantic enriched found but CE didn't
        unique_to_semantic = semantic_enriched_docs - ce_fusion_docs
        
        # Filter for only relevant documents
        relevant_unique_to_semantic = unique_to_semantic & relevant_docs
        
        # Extract tokens from semantic enriched results
        extracted_tokens = []
        if semantic_enriched_results:
            # Get tokens from the first result (they should all have the same tokens)
            first_result = semantic_enriched_results[0]
            extracted_tokens = first_result.get('extracted_tokens', [])
        
        # Collect top 5 results from both retrievers
        top_5_semantic_enriched = []
        for i, result in enumerate(semantic_enriched_results[:5], 1):
            top_5_semantic_enriched.append({
                'retriever': 'semantic_enriched',
                'rank': i,
                'doc_id': result.get('doc_id', ''),
                'chunk_id': result.get('chunk_id', ''),
                'text': result.get('text', ''),  # Full text, no truncation
                'score': result.get('minilm_ce_score', result.get('bge_ce_score', 0)),
                'source': result.get('source', 'unknown')
            })
        
        top_5_ce_fusion = []
        for i, result in enumerate(ce_fusion_results[:5], 1):
            top_5_ce_fusion.append({
                'retriever': 'ce_fusion',
                'rank': i,
                'doc_id': result.get('doc_id', ''),
                'chunk_id': result.get('chunk_id', ''),
                'text': result.get('text', ''),  # Full text, no truncation
                'score': result.get('minilm_ce_score', result.get('bge_ce_score', 0)),
                'source': result.get('source', 'unknown')
            })

        # Collect details about unique relevant documents
        unique_relevant_details = []
        for doc_id in relevant_unique_to_semantic:
            # Find the full result for this document
            for result in semantic_enriched_results:
                result_doc_id = result.get('doc_id', '')
                if result_doc_id == doc_id:
                    unique_relevant_details.append({
                        'doc_id': doc_id,
                        'chunk_id': result.get('chunk_id', ''),
                        'text': result.get('text', ''),  # Full text, no truncation
                        'score': result.get('minilm_ce_score', result.get('bge_ce_score', 0)),
                        'rank': result.get('final_rank', 0),
                        'source': result.get('source', 'unknown')
                    })
                    break
        
        return {
            'query_id': query_id,
            'query_text': query_text,
            'semantic_enriched_count': len(semantic_enriched_docs),
            'ce_fusion_count': len(ce_fusion_docs),
            'overlap_count': len(semantic_enriched_docs & ce_fusion_docs),
            'unique_to_semantic_count': len(unique_to_semantic),
            'relevant_unique_to_semantic_count': len(relevant_unique_to_semantic),
            'relevant_docs_total': len(relevant_docs),
            'extracted_tokens': extracted_tokens,
            'top_5_semantic_enriched': top_5_semantic_enriched,
            'top_5_ce_fusion': top_5_ce_fusion,
            'unique_relevant_docs': unique_relevant_details
        }
    
    def compare_multiple_queries(self, max_queries: int = None) -> Dict[str, Any]:
        """
        Compare retrievers on multiple queries.
        
        Args:
            max_queries: Maximum number of queries to process
            
        Returns:
            Dictionary containing aggregated comparison results
        """
        query_items = list(self.queries.items())
        if max_queries:
            query_items = query_items[:max_queries]
        
        logger.info(f"Comparing {len(query_items)} queries")
        
        results = []
        total_unique_relevant = 0
        all_extracted_tokens = defaultdict(int)
        queries_with_unique_relevant = 0
        
        for i, (query_id, query_text) in enumerate(query_items):
            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i + 1}/{len(query_items)} queries")
            
            try:
                query_result = self.compare_single_query(query_id, query_text)
                results.append(query_result)
                
                # Aggregate statistics
                unique_relevant_count = query_result['relevant_unique_to_semantic_count']
                if unique_relevant_count > 0:
                    queries_with_unique_relevant += 1
                    total_unique_relevant += unique_relevant_count
                    
                    # Count extracted tokens
                    for token in query_result['extracted_tokens']:
                        all_extracted_tokens[token] += 1
                        
            except Exception as e:
                logger.error(f"Error processing query {query_id}: {e}")
                continue
        
        # Calculate aggregate statistics
        total_queries = len(results)
        avg_semantic_count = sum(r['semantic_enriched_count'] for r in results) / total_queries if total_queries > 0 else 0
        avg_ce_count = sum(r['ce_fusion_count'] for r in results) / total_queries if total_queries > 0 else 0
        avg_overlap = sum(r['overlap_count'] for r in results) / total_queries if total_queries > 0 else 0
        avg_unique_to_semantic = sum(r['unique_to_semantic_count'] for r in results) / total_queries if total_queries > 0 else 0
        
        # Most common extracted tokens
        most_common_tokens = sorted(all_extracted_tokens.items(), key=lambda x: x[1], reverse=True)[:20]
        
        return {
            'dataset': self.dataset_name,
            'top_k': self.top_k,
            'total_queries_processed': total_queries,
            'queries_with_unique_relevant': queries_with_unique_relevant,
            'total_unique_relevant_docs': total_unique_relevant,
            'avg_semantic_enriched_count': round(avg_semantic_count, 2),
            'avg_ce_fusion_count': round(avg_ce_count, 2),
            'avg_overlap_count': round(avg_overlap, 2),
            'avg_unique_to_semantic_count': round(avg_unique_to_semantic, 2),
            'most_common_extracted_tokens': most_common_tokens,
            'query_results': results
        }


def main():
    parser = argparse.ArgumentParser(description='Compare Semantic Enriched Score Fusion vs CE Score Fusion retrievers')
    parser.add_argument('--dataset', type=str, required=True, 
                       choices=list(ALL_DATASETS.keys()),
                       help='Dataset to evaluate on')
    parser.add_argument('--top_k', type=int, default=20,
                       help='Number of top results to retrieve (default: 20)')
    parser.add_argument('--max_queries', type=int, default=100,
                       help='Maximum number of queries to process (default: 100)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output JSON file path (default: comparison_results_{dataset}.json)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(level=log_level)
    
    # Set output file
    if args.output is None:
        args.output = f"comparison_results_{args.dataset}.json"
    
    logger.info("=" * 60)
    logger.info("FUSION RETRIEVER COMPARISON")
    logger.info("=" * 60)
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Top-k: {args.top_k}")
    logger.info(f"Max queries: {args.max_queries}")
    logger.info(f"Output file: {args.output}")
    
    try:
        # Initialize comparator
        comparator = FusionRetrieverComparator(args.dataset, args.top_k)
        
        # Run comparison
        results = comparator.compare_multiple_queries(args.max_queries)
        
        # Display summary
        print("\n" + "=" * 60)
        print("COMPARISON SUMMARY")
        print("=" * 60)
        print(f"Dataset: {results['dataset']}")
        print(f"Queries processed: {results['total_queries_processed']}")
        print(f"Queries with unique relevant docs: {results['queries_with_unique_relevant']}")
        print(f"Total unique relevant docs found by Semantic Enriched: {results['total_unique_relevant_docs']}")
        print(f"Average results per query:")
        print(f"  - Semantic Enriched Score Fusion: {results['avg_semantic_enriched_count']}")
        print(f"  - CE Score Fusion: {results['avg_ce_fusion_count']}")
        print(f"  - Overlap: {results['avg_overlap_count']}")
        print(f"  - Unique to Semantic Enriched: {results['avg_unique_to_semantic_count']}")
        
        print(f"\nMost common extracted tokens:")
        for token, count in results['most_common_extracted_tokens'][:10]:
            print(f"  - '{token}': {count} queries")
        
        # Show detailed results for queries with unique relevant docs
        queries_with_unique = [q for q in results['query_results'] if q['unique_relevant_docs']]
        
        if queries_with_unique:
            print(f"\n" + "="*80)
            print("DETAILED ANALYSIS - QUERIES WITH UNIQUE RELEVANT DOCUMENTS")
            print("="*80)
            
            for query_result in queries_with_unique[:3]:  # Show first 3 queries with unique docs
                print(f"\nQuery ID: {query_result['query_id']}")
                print(f"Query: {query_result['query_text']}")
                print(f"Extracted tokens: {query_result['extracted_tokens']}")
                print(f"Relevant docs found uniquely by Semantic Enriched: {len(query_result['unique_relevant_docs'])}")
                
                print(f"\n--- TOP 5 SEMANTIC ENRICHED RESULTS ---")
                for result in query_result['top_5_semantic_enriched']:
                    print(f"Rank {result['rank']}: Score={result['score']:.4f} | Source={result['source']}")
                    print(f"Doc ID: {result['doc_id']}")
                    print(f"Text: {result['text'][:200]}...")
                    print()
                
                print(f"--- TOP 5 CE FUSION RESULTS ---")
                for result in query_result['top_5_ce_fusion']:
                    print(f"Rank {result['rank']}: Score={result['score']:.4f} | Source={result['source']}")
                    print(f"Doc ID: {result['doc_id']}")
                    print(f"Text: {result['text'][:200]}...")
                    print()
                
                if query_result['unique_relevant_docs']:
                    print(f"--- UNIQUE RELEVANT DOCUMENTS (Semantic Enriched Only) ---")
                    for doc in query_result['unique_relevant_docs']:
                        print(f"UNIQUE DOC - Rank {doc['rank']}: Score={doc['score']:.4f} | Source={doc['source']}")
                        print(f"Doc ID: {doc['doc_id']}")
                        print(f"Full Text: {doc['text']}")
                        print()
                
                print("-" * 80)
        
        # Save results to JSON
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"Detailed results saved to: {args.output}")
        
    except Exception as e:
        logger.error(f"Comparison failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()