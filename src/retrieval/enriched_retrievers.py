import logging
from typing import List, Dict, Any, Optional, Set
import numpy as np

from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .reranked_retriever import RerankedRetriever
from .dual_retrievers import SemanticEnrichedBM25Retriever
from ..evaluation.cross_encoders import CrossEncoderEvaluator
from .token_processing import _extract_and_stem_tokens, STOPWORDS

logger = logging.getLogger(__name__)


class ConcatEnrichedRetriever(BaseRetriever):
    """
    Concatenated enriched retriever:
    1. Get 100 results from semantic_ivfpq with cross-encoder reranking
    2. Extract tokens from top documents and use for semantic_enriched_bm25
    3. Take top 50 from semantic_enriched_bm25 and top 50 from semantic_ivfpq (reranked)
    4. Combine with deduplication to get unique results
    """
    
    def __init__(self, dataset_name: str, tokens_to_add: int = 10, token_extraction_docs: int = 10, 
                 use_minilm: bool = True, use_bge: bool = False, **kwargs):
        """
        Initialize concat enriched retriever.
        
        Args:
            dataset_name: Name of the dataset
            tokens_to_add: Maximum number of tokens to add to query
            token_extraction_docs: Maximum number of documents to extract tokens from
            use_minilm: Whether to use MiniLM cross-encoder
            use_bge: Whether to use BGE cross-encoder
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        self.max_tokens = tokens_to_add
        self.max_docs = token_extraction_docs
        self.use_minilm = use_minilm
        self.use_bge = use_bge
        
        # Initialize semantic enriched BM25 retriever (disable overlap analysis to avoid confusion)
        self.semantic_enriched_bm25 = SemanticEnrichedBM25Retriever(
            dataset_name=dataset_name,
            tokens_to_add=tokens_to_add,
            token_extraction_docs=token_extraction_docs,
            use_minilm=use_minilm,
            use_bge=use_bge,
            more_overlap=False,  # Disable internal overlap analysis
            **kwargs
        )
        
        # Initialize semantic IVFPQ retriever with reranking
        semantic_retriever = SemanticRetriever(dataset_name, index_type="LanceDB", **kwargs)
        self.semantic_reranked = RerankedRetriever(
            base_retriever=semantic_retriever,
            use_minilm=use_minilm,
            use_bge=use_bge,
            **kwargs
        )
        
        # Initialize cross-encoder for token extraction
        self.cross_encoder = CrossEncoderEvaluator(
            use_minilm=use_minilm,
            use_bge=use_bge
        )
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about this retriever."""
        return {
            "name": self.__class__.__name__,
            "dataset": self.dataset_name,
            "max_tokens": self.max_tokens,
            "max_docs": self.max_docs,
            "components": ["SemanticEnrichedBM25Retriever", "SemanticRetriever", "RerankedRetriever"]
        }
    
    def _deduplicate_results(self, semantic_enriched_results: List[Dict[str, Any]], 
                           semantic_ivfpq_results: List[Dict[str, Any]], 
                           target_count: int = 100) -> List[Dict[str, Any]]:
        """
        Combine and deduplicate results from both retrievers.
        
        Args:
            semantic_enriched_results: Results from semantic enriched BM25
            semantic_ivfpq_results: Results from semantic IVFPQ reranked
            target_count: Target number of unique results
            
        Returns:
            Deduplicated combined results
        """
        seen_ids = set()
        combined_results = []
        
        # First, add all results from semantic enriched BM25 (up to 50)
        for result in semantic_enriched_results[:50]:
            doc_id = result.get('id', result.get('doc_id', ''))
            if doc_id and doc_id not in seen_ids:
                result_copy = result.copy()
                result_copy['source'] = 'semantic_enriched_bm25'
                combined_results.append(result_copy)
                seen_ids.add(doc_id)
                
                if len(combined_results) >= target_count:
                    break
        
        # Then, add results from semantic IVFPQ reranked (up to 50, excluding duplicates)
        for result in semantic_ivfpq_results[:50]:
            doc_id = result.get('id', result.get('doc_id', ''))
            if doc_id and doc_id not in seen_ids:
                result_copy = result.copy()
                result_copy['source'] = 'semantic_ivfpq_reranked'
                combined_results.append(result_copy)
                seen_ids.add(doc_id)
                
                if len(combined_results) >= target_count:
                    break
        
        # If we still need more results, continue adding from both sources alternately
        remaining_semantic_enriched = semantic_enriched_results[50:]
        remaining_semantic_ivfpq = semantic_ivfpq_results[50:]
        
        max_remaining = max(len(remaining_semantic_enriched), len(remaining_semantic_ivfpq))
        for i in range(max_remaining):
            if len(combined_results) >= target_count:
                break
                
            # Try semantic enriched first
            if i < len(remaining_semantic_enriched):
                result = remaining_semantic_enriched[i]
                doc_id = result.get('id', result.get('doc_id', ''))
                if doc_id and doc_id not in seen_ids:
                    result_copy = result.copy()
                    result_copy['source'] = 'semantic_enriched_bm25'
                    combined_results.append(result_copy)
                    seen_ids.add(doc_id)
                    
                    if len(combined_results) >= target_count:
                        break
            
            # Try semantic IVFPQ second
            if i < len(remaining_semantic_ivfpq):
                result = remaining_semantic_ivfpq[i]
                doc_id = result.get('id', result.get('doc_id', ''))
                if doc_id and doc_id not in seen_ids:
                    result_copy = result.copy()
                    result_copy['source'] = 'semantic_ivfpq_reranked'
                    combined_results.append(result_copy)
                    seen_ids.add(doc_id)
                    
                    if len(combined_results) >= target_count:
                        break
        
        return combined_results
    
    def _calculate_overlap(self, set1: List[Dict[str, Any]], set2: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate overlap between two result sets."""
        ids1 = {result.get('id', result.get('doc_id', '')) for result in set1}
        ids2 = {result.get('id', result.get('doc_id', '')) for result in set2}
        
        overlap_count = len(ids1 & ids2)
        total_unique = len(ids1 | ids2)
        
        return {
            "overlap_count": overlap_count,
            "set1_count": len(ids1),
            "set2_count": len(ids2),
            "total_unique": total_unique,
            "overlap_percentage": (overlap_count / max(len(ids1), len(ids2))) * 100 if max(len(ids1), len(ids2)) > 0 else 0,
            "jaccard_index": overlap_count / total_unique if total_unique > 0 else 0
        }
    
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Perform concat enriched retrieval.
        
        Args:
            query: Search query
            top_k: Number of results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of retrieval results
        """
        try:
            # Step 1: Get 100 results from semantic IVFPQ with reranking
            semantic_ivfpq_results = self.semantic_reranked.search(query, top_k=100, **kwargs)
            
            if not semantic_ivfpq_results:
                logger.warning(f"No results from semantic IVFPQ for query: {query}")
                return []
            
            # Step 2: Get results from semantic enriched BM25 (this includes token extraction)
            semantic_enriched_results = self.semantic_enriched_bm25.search(query, top_k=100, **kwargs)
            
            if not semantic_enriched_results:
                logger.warning(f"No results from semantic enriched BM25 for query: {query}")
                return semantic_ivfpq_results[:top_k]
            
            # Step 3: Combine and deduplicate (50 from each, ensuring uniqueness)
            combined_results = self._deduplicate_results(
                semantic_enriched_results, 
                semantic_ivfpq_results, 
                target_count=100
            )
            
            # Step 4: Take top_k from combined results
            final_results = combined_results[:top_k]
            
            # Add metadata
            for i, result in enumerate(final_results):
                result['concat_enriched'] = True
                result['final_rank'] = i + 1
                
            # Calculate overlap between the two source result sets (before deduplication)
            overlap_info = self._calculate_overlap(semantic_enriched_results[:50], semantic_ivfpq_results[:50])
            
            # Log statistics
            source_counts = {"semantic_enriched_bm25": 0, "semantic_ivfpq_reranked": 0}
            for result in final_results:
                source = result.get('source', 'unknown')
                if source in source_counts:
                    source_counts[source] += 1
            
            print(f"\n=== CONCAT ENRICHED ANALYSIS ===")
            print(f"Query: {query}")
            print(f"Semantic enriched BM25 (top 50) vs Semantic IVFPQ reranked (top 50): {overlap_info['overlap_count']}/50 ({overlap_info['overlap_percentage']:.1f}%)")
            print(f"Final result sources - Semantic enriched BM25: {source_counts['semantic_enriched_bm25']}, Semantic IVFPQ reranked: {source_counts['semantic_ivfpq_reranked']}")
            print(f"Total unique results returned: {len(final_results)} (requested: {top_k})")
            print(f"================================\n")
            
            logger.debug(f"Concat enriched results - Semantic enriched BM25: {source_counts['semantic_enriched_bm25']}, "
                        f"Semantic IVFPQ reranked: {source_counts['semantic_ivfpq_reranked']}")
            
            return final_results
            
        except Exception as e:
            logger.error(f"Concat enriched retrieval failed for query '{query}': {e}")
            return []


class SemanticEnrichedQueryScoreFusionRetriever(BaseRetriever):
    """
    Semantic-enriched query score fusion retriever:
    Similar to SemanticEnrichedScoreFusionRetriever but uses enhanced query 
    (with extracted tokens) for final cross-encoder scoring instead of original query.
    """
    
    def __init__(self, dataset_name: str, tokens_to_add: int = 5, token_extraction_docs: int = 3, 
                 use_minilm: bool = True, use_bge: bool = False, more_overlap: bool = False, **kwargs):
        """
        Initialize semantic-enriched query score fusion retriever.
        
        Args:
            dataset_name: Name of the dataset
            tokens_to_add: Maximum number of tokens to add to query (i parameter)
            token_extraction_docs: Maximum number of documents to extract tokens from (n parameter)
            use_minilm: Whether to use MiniLM cross-encoder
            use_bge: Whether to use BGE cross-encoder
            more_overlap: Whether to analyze overlap with original BM25 query
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        self.max_tokens = tokens_to_add
        self.max_docs = token_extraction_docs
        self.use_minilm = use_minilm
        self.use_bge = use_bge
        self.more_overlap = more_overlap
        
        # Initialize retrievers - respect user's index type preference
        index_type = kwargs.get("index_type", "LanceDB")  # Default to LanceDB for compatibility
        self.semantic_retriever = SemanticRetriever(dataset_name, index_type=index_type, **kwargs)
        self.reranked_semantic = RerankedRetriever(
            base_retriever=self.semantic_retriever, 
            use_minilm=use_minilm, 
            use_bge=use_bge, 
            **kwargs
        )
        self.bm25_retriever = BM25Retriever(dataset_name, **kwargs)
        
        # Initialize cross-encoder for token extraction and reranking
        self.cross_encoder = CrossEncoderEvaluator(
            use_minilm=use_minilm,
            use_bge=use_bge
        )
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about this retriever."""
        return {
            "name": self.__class__.__name__,
            "dataset": self.dataset_name,
            "max_tokens": self.max_tokens,
            "max_docs": self.max_docs,
            "more_overlap": self.more_overlap,
            "components": ["SemanticRetriever", "RerankedRetriever", "BM25Retriever", "CrossEncoderQueryFusion"]
        }
    
    def _extract_top_tokens_from_results(self, query: str, results: List[Dict[str, Any]]) -> List[str]:
        """
        Extracts, cleans, stems, and deduplicates important tokens from results.
        """
        return _extract_and_stem_tokens(
            query=query,
            results=results,
            cross_encoder=self.cross_encoder,
            max_docs=self.max_docs,
            max_tokens=self.max_tokens,
            use_minilm=self.use_minilm,
            use_bge=self.use_bge
        )
    
    def _calculate_overlap(self, set1: List[Dict[str, Any]], set2: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate overlap between two result sets."""
        ids1 = {result.get('id', result.get('doc_id', '')) for result in set1}
        ids2 = {result.get('id', result.get('doc_id', '')) for result in set2}
        
        overlap_count = len(ids1 & ids2)
        total_unique = len(ids1 | ids2)
        
        return {
            "overlap_count": overlap_count,
            "set1_count": len(ids1),
            "set2_count": len(ids2),
            "total_unique": total_unique,
            "overlap_percentage": (overlap_count / max(len(ids1), len(ids2))) * 100 if max(len(ids1), len(ids2)) > 0 else 0,
            "jaccard_index": overlap_count / total_unique if total_unique > 0 else 0
        }
    
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Perform semantic-enriched query score fusion retrieval.
        
        Args:
            query: Search query
            top_k: Number of results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of retrieval results
        """
        # Step 1: Perform semantic retrieval with reranking
        semantic_results = self.reranked_semantic.search(query, top_k=max(self.max_docs, top_k), **kwargs)
        
        if not semantic_results:
            return self.bm25_retriever.search(query, top_k=top_k, **kwargs)
        
        # Step 2: Extract important tokens from top semantic results
        important_tokens = self._extract_top_tokens_from_results(query, semantic_results)
        
        # Step 3: Create enhanced query with important tokens
        if important_tokens:
            enhanced_query = f"{query} {' '.join(important_tokens)}"
            logger.debug(f"Enhanced query: '{query}' -> '{enhanced_query}'")
        else:
            enhanced_query = query
            logger.debug(f"No tokens extracted, using original query: '{query}'")
        
        # Step 4: Perform BM25 retrieval with enhanced query
        bm25_results = self.bm25_retriever.search(enhanced_query, top_k=top_k, **kwargs)
        
        # Step 5: KEY DIFFERENCE - Rerank BM25 results with ENHANCED query (not original)
        bm25_reranked = self.cross_encoder.score_all_results(enhanced_query, bm25_results)
        
        # Step 6: KEY DIFFERENCE - Re-score semantic results with ENHANCED query (not original)
        semantic_rescored = self.cross_encoder.score_all_results(enhanced_query, semantic_results[:top_k])
        
        # Step 7: Combine and sort by cross-encoder scores (using enhanced query scores)
        all_results = {}
        
        # Get the appropriate CE score field
        ce_score_field = "minilm_ce_score" if self.use_minilm else "bge_ce_score"
        
        # Add semantic results (scored with enhanced query)
        for result in semantic_rescored:
            doc_id = result.get('id', result.get('doc_id', ''))
            if doc_id:
                result['source'] = 'semantic'
                all_results[doc_id] = result
        
        # Add BM25 results (scored with enhanced query)
        for result in bm25_reranked:
            doc_id = result.get('id', result.get('doc_id', ''))
            if doc_id:
                if doc_id in all_results:
                    existing_score = all_results[doc_id].get(ce_score_field, -float('inf'))
                    new_score = result.get(ce_score_field, -float('inf'))
                    # If the new BM25 result is better, update the score and source
                    if new_score > existing_score:
                        all_results[doc_id]['source'] = 'both_bm25_better'
                        all_results[doc_id][ce_score_field] = new_score
                    else:
                        all_results[doc_id]['source'] = 'both_semantic_better'
                else:
                    result['source'] = 'bm25_only'
                    all_results[doc_id] = result
        
        # Sort by cross-encoder score
        final_results = sorted(
            all_results.values(), 
            key=lambda x: x.get(ce_score_field, -float('inf')), 
            reverse=True
        )[:top_k]
        
        # Add metadata
        for i, result in enumerate(final_results):
            result['semantic_enriched_query_score_fusion'] = True
            result['extracted_tokens'] = important_tokens
            result['original_query'] = query
            result['enhanced_query'] = enhanced_query
            result['final_rank'] = i + 1
        
        # Overlap analysis
        if self.more_overlap:
            # Also get original BM25 results for comparison
            original_bm25_results = self.bm25_retriever.search(query, top_k=top_k, **kwargs)
            
            # Calculate overlaps
            semantic_vs_modified_bm25 = self._calculate_overlap(semantic_results[:top_k], bm25_results)
            semantic_vs_original_bm25 = self._calculate_overlap(semantic_results[:top_k], original_bm25_results)
            
            print(f"\n=== OVERLAP ANALYSIS ===")
            print(f"Query: {query}")
            print(f"Semantic (reranked) vs Modified BM25: {semantic_vs_modified_bm25['overlap_count']}/{semantic_vs_modified_bm25['set1_count']} ({semantic_vs_modified_bm25['overlap_percentage']:.1f}%)")
            print(f"Semantic (reranked) vs Original BM25: {semantic_vs_original_bm25['overlap_count']}/{semantic_vs_original_bm25['set1_count']} ({semantic_vs_original_bm25['overlap_percentage']:.1f}%)")
            print(f"Extracted tokens: {important_tokens}")
            print(f"========================\n")
        else:
            # Basic overlap analysis
            overlap_info = self._calculate_overlap(semantic_results[:top_k], bm25_results)
            print(f"\n=== OVERLAP ANALYSIS ===")
            print(f"Query: {query}")
            print(f"Semantic (reranked) vs Modified BM25: {overlap_info['overlap_count']}/{overlap_info['set1_count']} ({overlap_info['overlap_percentage']:.1f}%)")
            print(f"Extracted tokens: {important_tokens}")
            print(f"========================\n")
        
        return final_results