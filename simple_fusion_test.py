#!/usr/bin/env python3
"""
Simple Fusion Comparison Test

A lightweight version that focuses on core functionality to test the fusion comparison
without complex dataset loading dependencies.
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Any
from tqdm import tqdm

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimpleFusionTester:
    """Simple fusion tester that uses sample queries."""
    
    def __init__(self, dataset_name: str = "hotpotqa", max_queries: int = 10):
        self.dataset_name = dataset_name
        self.max_queries = max_queries
        
        # Sample queries for testing (you can replace with real ones)
        self.sample_queries = {
            "hotpotqa": [
                "What is the capital of France?",
                "Who invented the telephone?",
                "What year did World War II end?",
                "What is the largest planet in our solar system?", 
                "Who wrote Romeo and Juliet?",
                "What is the chemical symbol for gold?",
                "What is the speed of light?",
                "Who painted the Mona Lisa?",
                "What is the tallest mountain in the world?",
                "What year was the internet invented?"
            ]
        }
        
    def get_sample_queries(self) -> Dict[str, str]:
        """Get sample queries for testing."""
        queries = self.sample_queries.get(self.dataset_name.lower(), self.sample_queries["hotpotqa"])
        query_dict = {}
        
        for i, query in enumerate(queries[:self.max_queries]):
            query_dict[f"q_{i+1}"] = query
            
        return query_dict
        
    def test_retrievers(self) -> Dict[str, Any]:
        """Test both retriever types with sample queries."""
        
        logger.info(f"Testing retrievers with {self.max_queries} sample queries")
        
        try:
            from src.retrieval.dual_retrievers import SemanticEnrichedScoreFusionRetriever
            from src.retrieval.ce_score_fusion_retriever import CEScoreFusionRetriever
            
            # Initialize retrievers
            semantic_enriched = SemanticEnrichedScoreFusionRetriever(
                dataset_name=self.dataset_name,
                tokens_to_add=30,
                token_extraction_docs=10,
                use_minilm=True,
                use_bge=False,
                more_overlap=False
            )
            
            ce_fusion = CEScoreFusionRetriever(
                dataset_name=self.dataset_name,
                ce_model="minilm",
                bm25_k=100,
                semantic_k=100
            )
            
            logger.info("Retrievers initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize retrievers: {e}")
            return {"error": f"Retriever initialization failed: {e}"}
        
        # Get sample queries
        queries = self.get_sample_queries()
        results = {
            "dataset": self.dataset_name,
            "total_queries": len(queries),
            "semantic_enriched_results": [],
            "ce_fusion_results": [],
            "comparisons": []
        }
        
        # Test each query
        for query_id, query_text in tqdm(queries.items(), desc="Testing queries"):
            try:
                logger.info(f"Testing query: {query_text}")
                
                # Get results from both methods
                semantic_enriched_results = semantic_enriched.search(query_text, top_k=10)
                ce_fusion_results = ce_fusion.search(query_text, top_k=10)
                
                # Store results
                results["semantic_enriched_results"].append({
                    "query_id": query_id,
                    "query_text": query_text,
                    "results": semantic_enriched_results[:5],  # Store top 5 for analysis
                    "total_results": len(semantic_enriched_results)
                })
                
                results["ce_fusion_results"].append({
                    "query_id": query_id,
                    "query_text": query_text,
                    "results": ce_fusion_results[:5],
                    "total_results": len(ce_fusion_results)
                })
                
                # Analyze differences
                comparison = self._analyze_results(
                    query_id, query_text, semantic_enriched_results, ce_fusion_results
                )
                results["comparisons"].append(comparison)
                
                logger.info(f"Query {query_id} completed successfully")
                
            except Exception as e:
                logger.error(f"Error processing query {query_id}: {e}")
                results["comparisons"].append({
                    "query_id": query_id,
                    "query_text": query_text,
                    "error": str(e)
                })
        
        return results
    
    def _analyze_results(self, query_id: str, query_text: str,
                        semantic_enriched_results: List[Dict],
                        ce_fusion_results: List[Dict]) -> Dict[str, Any]:
        """Analyze differences between the two result sets."""
        
        # Extract document IDs
        semantic_enriched_ids = {self._get_doc_id(r) for r in semantic_enriched_results[:10]}
        ce_fusion_ids = {self._get_doc_id(r) for r in ce_fusion_results[:10]}
        
        # Calculate overlap and unique documents
        overlap = semantic_enriched_ids & ce_fusion_ids
        semantic_unique = semantic_enriched_ids - ce_fusion_ids
        ce_unique = ce_fusion_ids - semantic_enriched_ids
        
        # Extract token enhancement info if available
        token_examples = []
        for result in semantic_enriched_results[:3]:
            if 'extracted_tokens' in result and result['extracted_tokens']:
                token_examples.append({
                    "doc_id": self._get_doc_id(result),
                    "original_query": result.get('original_query', query_text),
                    "enhanced_query": result.get('enhanced_query', ''),
                    "extracted_tokens": result.get('extracted_tokens', [])
                })
        
        return {
            "query_id": query_id,
            "query_text": query_text,
            "overlap_count": len(overlap),
            "semantic_enriched_unique": len(semantic_unique),
            "ce_fusion_unique": len(ce_unique),
            "semantic_enriched_total": len(semantic_enriched_results),
            "ce_fusion_total": len(ce_fusion_results),
            "overlap_percentage": (len(overlap) / 10) * 100,  # Out of top 10
            "token_examples": token_examples
        }
    
    def _get_doc_id(self, result: Dict[str, Any]) -> str:
        """Extract document ID from result."""
        return result.get('id', result.get('doc_id', result.get('chunk_id', 'unknown')))
        
    def print_summary(self, results: Dict[str, Any]):
        """Print a summary of the test results."""
        
        if "error" in results:
            print(f"❌ Test failed: {results['error']}")
            return
            
        comparisons = results.get("comparisons", [])
        
        print("\n" + "="*80)
        print("FUSION COMPARISON TEST SUMMARY")
        print("="*80)
        print(f"Dataset: {results['dataset']}")
        print(f"Total Queries: {results['total_queries']}")
        
        if comparisons:
            # Calculate overall statistics
            total_overlap = sum(c.get("overlap_count", 0) for c in comparisons if "error" not in c)
            total_semantic_unique = sum(c.get("semantic_enriched_unique", 0) for c in comparisons if "error" not in c)
            total_ce_unique = sum(c.get("ce_fusion_unique", 0) for c in comparisons if "error" not in c)
            avg_overlap_pct = sum(c.get("overlap_percentage", 0) for c in comparisons if "error" not in c) / len([c for c in comparisons if "error" not in c])
            
            print(f"\nOVERALL STATISTICS:")
            print(f"  Total Overlap Documents: {total_overlap}")
            print(f"  Semantic Enriched Unique Documents: {total_semantic_unique}")
            print(f"  CE Fusion Unique Documents: {total_ce_unique}")
            print(f"  Average Overlap Percentage: {avg_overlap_pct:.1f}%")
            
            # Show token enhancement examples
            print(f"\nTOKEN ENHANCEMENT EXAMPLES:")
            example_count = 0
            for comparison in comparisons:
                if "token_examples" in comparison and comparison["token_examples"]:
                    print(f"\nQuery: {comparison['query_text']}")
                    for example in comparison["token_examples"][:1]:  # Show first example
                        if example["extracted_tokens"]:
                            print(f"  Original: '{example['original_query']}'")
                            print(f"  Enhanced: '{example['enhanced_query']}'")
                            print(f"  Tokens Added: {example['extracted_tokens']}")
                            example_count += 1
                            break
                    if example_count >= 3:
                        break
        
        # Show errors if any
        errors = [c for c in comparisons if "error" in c]
        if errors:
            print(f"\nERRORS ({len(errors)} queries failed):")
            for error in errors[:3]:  # Show first 3 errors
                print(f"  Query: {error.get('query_text', 'unknown')}")
                print(f"  Error: {error['error']}")
        
        print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(description="Simple Fusion Comparison Test")
    parser.add_argument("--dataset", type=str, default="HotpotQA", 
                       help="Dataset name")
    parser.add_argument("--max-queries", type=int, default=5,
                       help="Maximum number of sample queries to test")
    parser.add_argument("--output-file", type=str,
                       help="JSON file to save results")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    print(f"Starting simple fusion comparison test...")
    print(f"Dataset: {args.dataset}")
    print(f"Max queries: {args.max_queries}")
    
    # Run the test
    tester = SimpleFusionTester(args.dataset, args.max_queries)
    results = tester.test_retrievers()
    
    # Print summary
    tester.print_summary(results)
    
    # Save results if requested
    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\nDetailed results saved to: {args.output_file}")


if __name__ == "__main__":
    main()