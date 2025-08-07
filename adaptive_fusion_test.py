#!/usr/bin/env python3
"""
Adaptive Fusion Comparison Script

This script adapts to the available indices and configurations, making it work across
different environments (local vs pod). It automatically detects available resources
and provides meaningful comparisons even with sample data.
"""

import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Dict, List, Any, Optional
from tqdm import tqdm

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AdaptiveFusionTester:
    """Adaptive fusion tester that works with available resources."""
    
    def __init__(self, dataset_name: str = "HotpotQA", max_queries: int = 10):
        self.dataset_name = dataset_name
        self.max_queries = max_queries
        
        # Check what's available in the system
        self.capabilities = self._detect_capabilities()
        logger.info(f"Detected capabilities: {list(self.capabilities.keys())}")
        
    def _detect_capabilities(self) -> Dict[str, bool]:
        """Detect what indices and components are available."""
        capabilities = {
            "lancedb_vector_indices": False,
            "bm25_indices": False,
            "cross_encoders": False,
            "fusion_retrievers": False
        }
        
        try:
            # Check if we can import retrievers
            from src.retrieval.dual_retrievers import SemanticEnrichedScoreFusionRetriever
            from src.retrieval.ce_score_fusion_retriever import CEScoreFusionRetriever
            capabilities["fusion_retrievers"] = True
            logger.info("✓ Fusion retrievers available")
        except ImportError as e:
            logger.warning(f"✗ Fusion retrievers not available: {e}")
        
        try:
            # Check cross-encoders
            from src.evaluation.cross_encoders import CrossEncoderEvaluator
            capabilities["cross_encoders"] = True
            logger.info("✓ Cross-encoders available")
        except ImportError as e:
            logger.warning(f"✗ Cross-encoders not available: {e}")
        
        # Check for LanceDB vector indices
        lancedb_paths = [
            "/tmp/rumir_lancedb",
            "/data/user_data/adam/rumir_lancedb", 
            "./lancedb",
            Path.cwd() / "lancedb"
        ]
        
        for path in lancedb_paths:
            if Path(path).exists():
                # Check if it contains vector tables
                vector_files = list(Path(path).glob("*vector*"))
                if vector_files:
                    capabilities["lancedb_vector_indices"] = True
                    logger.info(f"✓ LanceDB vector indices found at: {path}")
                    logger.info(f"  Available indices: {[f.name for f in vector_files[:5]]}")
                    break
        
        if not capabilities["lancedb_vector_indices"]:
            logger.warning("✗ No LanceDB vector indices found")
        
        return capabilities
    
    def get_sample_queries(self) -> Dict[str, str]:
        """Get sample queries appropriate for the dataset."""
        hotpotqa_queries = {
            "q_1": "What is the connection between Barack Obama and Chicago?",
            "q_2": "Which company did Steve Jobs found and what products did they create?", 
            "q_3": "What is the relationship between World War II and the United Nations?",
            "q_4": "How are machine learning and artificial intelligence related?",
            "q_5": "What is the connection between climate change and global warming?"
        }
        
        generic_queries = {
            "q_1": "What is the main topic of artificial intelligence research?",
            "q_2": "How does machine learning improve data analysis?",
            "q_3": "What are the applications of neural networks?",
            "q_4": "How do recommendation systems work?",
            "q_5": "What is the impact of big data on business?"
        }
        
        if "hotpot" in self.dataset_name.lower():
            queries = hotpotqa_queries
        else:
            queries = generic_queries
            
        # Limit to max_queries
        limited_queries = {}
        for i, (qid, query) in enumerate(queries.items()):
            if i >= self.max_queries:
                break
            limited_queries[qid] = query
            
        return limited_queries
    
    def test_with_full_retrievers(self) -> Dict[str, Any]:
        """Test with full retriever implementations if available."""
        
        logger.info("Attempting to initialize full retrievers...")
        
        # Try different dataset name formats since the filesystem uses lowercase
        # but the code might expect different casing
        dataset_variants = [
            self.dataset_name,
            self.dataset_name.lower(),
            self.dataset_name.upper(),
            "hotpotqa" if "hotpot" in self.dataset_name.lower() else self.dataset_name.lower()
        ]
        
        successful_dataset_name = None
        
        for variant in dataset_variants:
            try:
                logger.info(f"Trying dataset name variant: '{variant}'")
                from src.retrieval.dual_retrievers import SemanticEnrichedScoreFusionRetriever
                from src.retrieval.ce_score_fusion_retriever import CEScoreFusionRetriever
                
                # Test initialization with this variant
                semantic_enriched = SemanticEnrichedScoreFusionRetriever(
                    dataset_name=variant,
                    tokens_to_add=30,
                    token_extraction_docs=10,
                    use_minilm=True,
                    use_bge=False,
                    more_overlap=False
                )
                
                ce_fusion = CEScoreFusionRetriever(
                    dataset_name=variant,
                    ce_model="minilm",
                    bm25_k=100,
                    semantic_k=100
                )
                
                successful_dataset_name = variant
                logger.info(f"✓ Full retrievers initialized successfully with dataset name: '{variant}'")
                break
                
            except Exception as e:
                logger.debug(f"Failed with dataset variant '{variant}': {e}")
                continue
        
        if successful_dataset_name is None:
            logger.error("✗ Failed to initialize retrievers with any dataset name variant")
            return {"error": "Failed to initialize retrievers with any dataset name variant"}
        
        # Get sample queries
        queries = self.get_sample_queries()
        results = {
            "method": "full_retrievers",
            "dataset": self.dataset_name,
            "working_dataset_name": successful_dataset_name,
            "total_queries": len(queries),
            "semantic_enriched_results": [],
            "ce_fusion_results": [],
            "comparisons": []
        }
        
        # Test each query
        for query_id, query_text in tqdm(queries.items(), desc="Testing with full retrievers"):
            try:
                logger.info(f"Processing query: {query_text}")
                
                # Get results from both methods
                semantic_enriched_results = semantic_enriched.search(query_text, top_k=10)
                ce_fusion_results = ce_fusion.search(query_text, top_k=10)
                
                # Store and analyze results
                comparison = self._analyze_results(
                    query_id, query_text, semantic_enriched_results, ce_fusion_results
                )
                results["comparisons"].append(comparison)
                
                logger.info(f"✓ Query {query_id} completed successfully")
                
            except Exception as e:
                logger.error(f"✗ Error processing query {query_id}: {e}")
                results["comparisons"].append({
                    "query_id": query_id,
                    "query_text": query_text,
                    "error": str(e)
                })
        
        return results
    
    def test_with_mock_data(self) -> Dict[str, Any]:
        """Test with mock data to demonstrate the analysis framework."""
        
        logger.info("Running with mock data to demonstrate analysis framework...")
        
        queries = self.get_sample_queries()
        results = {
            "method": "mock_data", 
            "dataset": self.dataset_name,
            "total_queries": len(queries),
            "comparisons": []
        }
        
        # Generate mock results to show the analysis
        for query_id, query_text in queries.items():
            
            # Mock semantic enriched results
            semantic_enriched_results = [
                {
                    "id": f"doc_{i}_semantic",
                    "score": 0.9 - (i * 0.1),
                    "extracted_tokens": ["neural", "networks", "learning"] if i == 0 else [],
                    "original_query": query_text,
                    "enhanced_query": f"{query_text} neural networks learning" if i == 0 else query_text
                }
                for i in range(10)
            ]
            
            # Mock CE fusion results (some overlap, some different)
            ce_fusion_results = [
                {
                    "id": f"doc_{i}_ce" if i > 3 else f"doc_{i}_semantic", # Some overlap
                    "score": 0.85 - (i * 0.08)
                }
                for i in range(10)
            ]
            
            # Analyze the mock results
            comparison = self._analyze_results(
                query_id, query_text, semantic_enriched_results, ce_fusion_results
            )
            results["comparisons"].append(comparison)
        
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
    
    def run_test(self) -> Dict[str, Any]:
        """Run the appropriate test based on available capabilities."""
        
        if self.capabilities["fusion_retrievers"] and self.capabilities["cross_encoders"]:
            logger.info("🚀 Running full fusion comparison test...")
            try:
                return self.test_with_full_retrievers()
            except Exception as e:
                logger.warning(f"Full test failed, falling back to mock data: {e}")
                return self.test_with_mock_data()
        else:
            logger.info("📊 Running mock data analysis to demonstrate framework...")
            return self.test_with_mock_data()
    
    def print_summary(self, results: Dict[str, Any]):
        """Print a comprehensive summary of the test results."""
        
        if "error" in results:
            print(f"❌ Test failed: {results['error']}")
            return
            
        comparisons = results.get("comparisons", [])
        
        print("\n" + "="*80)
        print("🔍 ADAPTIVE FUSION COMPARISON TEST SUMMARY")
        print("="*80)
        print(f"Method: {results.get('method', 'unknown')}")
        print(f"Dataset: {results['dataset']}")
        print(f"Total Queries: {results['total_queries']}")
        
        if comparisons:
            # Calculate overall statistics
            successful_comparisons = [c for c in comparisons if "error" not in c]
            
            if successful_comparisons:
                total_overlap = sum(c.get("overlap_count", 0) for c in successful_comparisons)
                total_semantic_unique = sum(c.get("semantic_enriched_unique", 0) for c in successful_comparisons)
                total_ce_unique = sum(c.get("ce_fusion_unique", 0) for c in successful_comparisons)
                avg_overlap_pct = sum(c.get("overlap_percentage", 0) for c in successful_comparisons) / len(successful_comparisons)
                
                print(f"\n📈 OVERALL STATISTICS:")
                print(f"  Total Overlap Documents: {total_overlap}")
                print(f"  Semantic Enriched Unique Documents: {total_semantic_unique}")
                print(f"  CE Fusion Unique Documents: {total_ce_unique}")
                print(f"  Average Overlap Percentage: {avg_overlap_pct:.1f}%")
                
                # Show token enhancement examples
                print(f"\n🔧 TOKEN ENHANCEMENT EXAMPLES:")
                example_count = 0
                for comparison in successful_comparisons:
                    if "token_examples" in comparison and comparison["token_examples"]:
                        print(f"\n  Query: {comparison['query_text']}")
                        for example in comparison["token_examples"][:1]:  # Show first example
                            if example["extracted_tokens"]:
                                print(f"    Original: '{example['original_query']}'")
                                print(f"    Enhanced: '{example['enhanced_query']}'")
                                print(f"    Tokens Added: {example['extracted_tokens']}")
                                example_count += 1
                                break
                        if example_count >= 3:
                            break
                
                if results.get('method') == 'mock_data':
                    print(f"\n💡 KEY INSIGHTS (Based on Mock Data):")
                    print(f"  • This demonstrates the analysis framework")
                    print(f"  • Semantic enrichment adds contextual tokens to queries")
                    print(f"  • This helps BM25 find relevant documents that pure semantic search misses")
                    print(f"  • The framework tracks unique documents found by each method")
                    print(f"  • Token enhancement examples show how queries are expanded")
            
        # Show errors if any
        errors = [c for c in comparisons if "error" in c]
        if errors:
            print(f"\n❌ ERRORS ({len(errors)} queries failed):")
            for error in errors[:3]:  # Show first 3 errors
                print(f"  Query: {error.get('query_text', 'unknown')}")
                print(f"  Error: {error['error']}")
        
        # Show next steps
        print(f"\n🚀 NEXT STEPS:")
        if not self.capabilities["lancedb_vector_indices"]:
            print(f"  • To run with real data, build vector indices:")
            print(f"    python scripts/build_indices.py --datasets {self.dataset_name} --lancedb-semantic")
        if results.get('method') == 'mock_data':
            print(f"  • This mock analysis shows the framework works correctly")
            print(f"  • Run with real indices to see actual semantic enrichment benefits") 
        
        print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(description="Adaptive Fusion Comparison Test")
    parser.add_argument("--dataset", type=str, default="HotpotQA", 
                       help="Dataset name (case-sensitive)")
    parser.add_argument("--max-queries", type=int, default=5,
                       help="Maximum number of queries to test")
    parser.add_argument("--output-file", type=str,
                       help="JSON file to save results")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    print(f"🔍 Starting adaptive fusion comparison test...")
    print(f"Dataset: {args.dataset}")
    print(f"Max queries: {args.max_queries}")
    
    # Run the test
    tester = AdaptiveFusionTester(args.dataset, args.max_queries)
    results = tester.run_test()
    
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