"""
Consensus Retriever
Combines BM25 and Semantic retrieval by prioritizing overlapping chunks (consensus set)
and filling the rest with highest cross-encoder scores.
"""

import logging
from typing import List, Dict, Any, Set, Optional
from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever

logger = logging.getLogger(__name__)


class ConsensusRetriever(BaseRetriever):
    """
    Consensus retriever that combines BM25 and semantic search results.
    
    Algorithm:
    1. Get top-k results from BM25
    2. Get top-k results from Semantic (IVFPQ) 
    3. Find overlapping chunks (consensus set) - prioritize these
    4. Fill remaining slots with highest cross-encoder scored chunks
    """
    
    def __init__(self, 
                 dataset_name: str,
                 cross_encoder_evaluator = None,
                 index_type: str = None,
                 **kwargs):
        """
        Initialize consensus retriever.
        
        Args:
            dataset_name: Dataset name
            cross_encoder_evaluator: Cross-encoder for scoring non-consensus chunks
            index_type: Type of semantic index to use (auto-detect if None)
        """
        super().__init__(dataset_name, **kwargs)
        
        # Initialize component retrievers
        self.bm25_retriever = BM25Retriever(dataset_name, **kwargs)
        self.semantic_retriever = SemanticRetriever(dataset_name, index_type=index_type, **kwargs)
        
        # Cross-encoder for ranking non-consensus chunks
        self.cross_encoder_evaluator = cross_encoder_evaluator
        if cross_encoder_evaluator is None:
            logger.warning("No cross-encoder evaluator provided - will use retrieval scores for ranking")
        
        self.index_type = index_type
        
        logger.info(f"ConsensusRetriever initialized for {dataset_name}")
        logger.info(f"  BM25 + Semantic ({index_type}) with consensus prioritization")
        logger.info(f"  Cross-encoder: {'Enabled' if cross_encoder_evaluator else 'Disabled'}")
    
    def search(self, 
               query: str, 
               top_k: int = 100,
               component_k: Optional[int] = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search using consensus algorithm.
        
        Args:
            query: Search query
            top_k: Final number of results to return
            component_k: Number of results to get from each component (default: same as top_k)
            
        Returns:
            List of consensus-ranked results
        """
        if not query.strip():
            logger.warning("Empty query provided")
            return []
        
        # Use component_k if provided, otherwise use top_k for each component
        search_k = component_k if component_k is not None else top_k
        
        logger.debug(f"Consensus search: '{query}' (top_k={top_k}, component_k={search_k})")
        
        try:
            # Step 1: Get results from both retrievers
            logger.debug("Getting BM25 results...")
            bm25_results = self.bm25_retriever.search(query, top_k=search_k, **kwargs)
            
            logger.debug("Getting semantic results...")
            semantic_results = self.semantic_retriever.search(query, top_k=search_k, **kwargs)
            
            if not bm25_results and not semantic_results:
                logger.warning(f"No results from either retriever for query: {query}")
                return []
            
            # Step 2: Find consensus (overlapping chunks)
            consensus_results, non_consensus_results = self._find_consensus(
                bm25_results, semantic_results
            )
            
            logger.debug(f"Found {len(consensus_results)} consensus chunks, "
                        f"{len(non_consensus_results)} non-consensus chunks")
            
            # Step 3: Rank non-consensus chunks using cross-encoder
            if self.cross_encoder_evaluator and non_consensus_results:
                logger.debug("Ranking non-consensus chunks with cross-encoder...")
                ranked_non_consensus = self._rank_with_cross_encoder(
                    query, non_consensus_results
                )
            else:
                # Fallback: use existing retrieval scores
                ranked_non_consensus = sorted(
                    non_consensus_results, 
                    key=lambda x: x.get("score", 0), 
                    reverse=True
                )
            
            # Step 4: Combine results - consensus first, then best ranked non-consensus
            final_results = []
            
            # Add all consensus results first
            final_results.extend(consensus_results)
            
            # Add best non-consensus results to fill up to top_k
            remaining_slots = top_k - len(consensus_results)
            if remaining_slots > 0:
                final_results.extend(ranked_non_consensus[:remaining_slots])
            
            # Step 5: Add consensus metadata
            for i, result in enumerate(final_results):
                result["rank"] = i + 1
                result["consensus_retriever"] = {
                    "is_consensus": i < len(consensus_results),
                    "consensus_count": len(consensus_results),
                    "non_consensus_count": len(ranked_non_consensus),
                    "total_candidates": len(consensus_results) + len(ranked_non_consensus)
                }
            
            logger.info(f"Consensus retrieval: {len(final_results)} results "
                       f"({len(consensus_results)} consensus + {len(final_results) - len(consensus_results)} ranked)")
            
            return final_results
            
        except Exception as e:
            logger.error(f"Consensus retrieval failed for query '{query}': {e}")
            return []
    
    def _find_consensus(self, 
                       bm25_results: List[Dict[str, Any]], 
                       semantic_results: List[Dict[str, Any]]) -> tuple:
        """
        Find overlapping chunks between BM25 and semantic results.
        
        Args:
            bm25_results: Results from BM25 retriever
            semantic_results: Results from semantic retriever
            
        Returns:
            Tuple of (consensus_results, non_consensus_results)
        """
        # Create lookup sets for chunk IDs
        bm25_chunks = {result["chunk_id"]: result for result in bm25_results}
        semantic_chunks = {result["chunk_id"]: result for result in semantic_results}
        
        # Find overlapping chunk IDs
        consensus_chunk_ids = set(bm25_chunks.keys()) & set(semantic_chunks.keys())
        
        # Create consensus results by merging info from both retrievers
        consensus_results = []
        for chunk_id in consensus_chunk_ids:
            bm25_result = bm25_chunks[chunk_id]
            semantic_result = semantic_chunks[chunk_id]
            
            # Create merged result with both scores
            consensus_result = bm25_result.copy()  # Start with BM25 result
            consensus_result.update({
                "bm25_score": bm25_result.get("score", 0),
                "semantic_score": semantic_result.get("score", 0),
                "bm25_rank": bm25_result.get("rank", 999),
                "semantic_rank": semantic_result.get("rank", 999),
                "consensus_score": (bm25_result.get("score", 0) + semantic_result.get("score", 0)) / 2,
                "source": "consensus"
            })
            consensus_results.append(consensus_result)
        
        # Sort consensus results by combined score
        consensus_results.sort(key=lambda x: x["consensus_score"], reverse=True)
        
        # Collect non-consensus results (unique to each retriever)
        non_consensus_results = []
        
        # Add BM25-only results
        bm25_only_ids = set(bm25_chunks.keys()) - consensus_chunk_ids
        for chunk_id in bm25_only_ids:
            result = bm25_chunks[chunk_id].copy()
            result.update({
                "source": "bm25_only",
                "retrieval_method": "BM25"
            })
            non_consensus_results.append(result)
        
        # Add semantic-only results  
        semantic_only_ids = set(semantic_chunks.keys()) - consensus_chunk_ids
        for chunk_id in semantic_only_ids:
            result = semantic_chunks[chunk_id].copy()
            result.update({
                "source": "semantic_only", 
                "retrieval_method": "Semantic"
            })
            non_consensus_results.append(result)
        
        logger.debug(f"Consensus analysis: {len(consensus_chunk_ids)} overlap, "
                    f"{len(bm25_only_ids)} BM25-only, {len(semantic_only_ids)} semantic-only")
        
        return consensus_results, non_consensus_results
    
    def _rank_with_cross_encoder(self, 
                                query: str, 
                                results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rank results using cross-encoder scores.
        
        Args:
            query: Search query
            results: Results to rank
            
        Returns:
            Results ranked by cross-encoder scores
        """
        if not self.cross_encoder_evaluator or not results:
            return results
        
        try:
            # Add cross-encoder scores to all results
            scored_results = self.cross_encoder_evaluator.score_all_results(query, results)
            
            # Choose best cross-encoder score for ranking
            for result in scored_results:
                # Prioritize MiniLM, fallback to NVIDIA, then original score
                if "minilm_ce_score" in result:
                    result["ranking_score"] = result["minilm_ce_score"]
                    result["ranking_method"] = "minilm_ce"
                elif "nvidia_ce_score" in result:
                    result["ranking_score"] = result["nvidia_ce_score"] 
                    result["ranking_method"] = "nvidia_ce"
                else:
                    result["ranking_score"] = result.get("score", 0)
                    result["ranking_method"] = "retrieval_score"
            
            # Sort by ranking score
            ranked_results = sorted(
                scored_results, 
                key=lambda x: x["ranking_score"], 
                reverse=True
            )
            
            return ranked_results
            
        except Exception as e:
            logger.error(f"Cross-encoder ranking failed: {e}")
            # Fallback to original score ranking
            return sorted(results, key=lambda x: x.get("score", 0), reverse=True)
    
    def analyze_consensus(self, query: str, top_k: int = 100) -> Dict[str, Any]:
        """
        Analyze consensus behavior for debugging.
        
        Args:
            query: Search query
            top_k: Number of results to analyze
            
        Returns:
            Analysis results
        """
        # Get component results
        bm25_results = self.bm25_retriever.search(query, top_k=top_k)
        semantic_results = self.semantic_retriever.search(query, top_k=top_k)
        
        # Find consensus
        consensus_results, non_consensus_results = self._find_consensus(
            bm25_results, semantic_results
        )
        
        # Analyze overlap
        bm25_chunk_ids = {r.get("chunk_id", f"{r['doc_id']}_0") for r in bm25_results}
        semantic_chunk_ids = {r.get("chunk_id", f"{r['doc_id']}_0") for r in semantic_results}
        consensus_chunk_ids = {r.get("chunk_id", f"{r['doc_id']}_0") for r in consensus_results}
        
        return {
            "query": query,
            "component_results": {
                "bm25_count": len(bm25_results),
                "semantic_count": len(semantic_results)
            },
            "consensus_analysis": {
                "consensus_count": len(consensus_results),
                "consensus_percentage": len(consensus_results) / max(len(bm25_results), len(semantic_results)) * 100,
                "bm25_only_count": len(bm25_chunk_ids - consensus_chunk_ids),
                "semantic_only_count": len(semantic_chunk_ids - consensus_chunk_ids),
                "total_unique_chunks": len(bm25_chunk_ids | semantic_chunk_ids)
            },
            "consensus_chunks": [r.get("chunk_id", f"{r['doc_id']}_0") for r in consensus_results[:10]],
            "final_result_composition": {
                "consensus_results": len(consensus_results),
                "non_consensus_results": len(non_consensus_results),
                "would_return": min(top_k, len(consensus_results) + len(non_consensus_results))
            }
        }
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about this consensus retriever"""
        return {
            "retriever_type": "consensus",
            "dataset_name": self.dataset_name,
            "algorithm": "consensus_with_ce_ranking",
            "components": {
                "bm25": self.bm25_retriever.get_retriever_info(),
                "semantic": self.semantic_retriever.get_retriever_info()
            },
            "cross_encoder": {
                "enabled": self.cross_encoder_evaluator is not None,
                "evaluator_type": type(self.cross_encoder_evaluator).__name__ if self.cross_encoder_evaluator else None
            },
            "features": {
                "consensus_prioritization": True,
                "cross_encoder_ranking": self.cross_encoder_evaluator is not None,
                "bm25_semantic_fusion": True,
                "overlap_analysis": True
            },
            "config": self.config
        } 