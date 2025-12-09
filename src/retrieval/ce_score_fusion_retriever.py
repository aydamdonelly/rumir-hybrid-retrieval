import logging
from typing import List, Dict, Any, Optional
from collections import OrderedDict

from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from ..config import RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)


class CEScoreFusionRetriever(BaseRetriever):
    
    def __init__(self,
                 dataset_name: str,
                 cross_encoder_evaluator = None,
                 ce_model: str = None,
                 bm25_k: int = 100,
                 semantic_k: int = 100,
                 index_type: str = None,
                 nvidia_api_key: str = None,
                 **kwargs):
        super().__init__(dataset_name, **kwargs)
        
        if cross_encoder_evaluator:
            if cross_encoder_evaluator.use_minilm:
                self.ce_model = "minilm"
            elif cross_encoder_evaluator.use_bge:
                self.ce_model = "bge"
            elif cross_encoder_evaluator.use_nvidia:
                self.ce_model = "nvidia"
            else:
                self.ce_model = "minilm" # Default fallback
        else:
            self.ce_model = ce_model or RETRIEVAL_CONFIG.get("reranking_ce_model", "minilm")
        self.bm25_k = bm25_k
        self.semantic_k = semantic_k
        
        self.bm25_retriever = BM25Retriever(dataset_name=dataset_name)
        self.semantic_retriever = SemanticRetriever(dataset_name=dataset_name, index_type="LanceDB")
        
        if cross_encoder_evaluator is None:
            from ..evaluation.cross_encoders import CrossEncoderEvaluator
            use_nvidia = self.ce_model == "nvidia" and nvidia_api_key is not None
            use_minilm = self.ce_model == "minilm"
            use_bge = self.ce_model == "bge"
            
            self.ce_evaluator = CrossEncoderEvaluator(
                nvidia_api_key=nvidia_api_key,
                use_nvidia=use_nvidia,
                use_minilm=use_minilm,
                use_bge=use_bge
            )
        else:
            self.ce_evaluator = cross_encoder_evaluator
            
        logger.info(f"CEScoreFusionRetriever initialized for: {dataset_name}")
        logger.info(f"BM25 retrieval: {bm25_k}, Semantic retrieval: {semantic_k}")
        logger.info(f"CE Model: {self.ce_model}")
    
    def search(self,
               query: str,
               top_k: int = None,
               **kwargs) -> List[Dict[str, Any]]:
        """
        Search by taking highest CE scores from both result sets.
        
        Args:
            query: Search query
            top_k: Final number of results
            **kwargs: Additional parameters
            
        Returns:
            List of results with highest CE scores
        """
        if top_k is None:
            top_k = RETRIEVAL_CONFIG["default_top_k"]
            
        try:
            # Get results from both retrievers
            logger.info(f"CE score fusion: Getting {self.bm25_k} from BM25 and {self.semantic_k} from Semantic")
            
            bm25_results = self.bm25_retriever.search(query, top_k=self.bm25_k, **kwargs)
            semantic_results = self.semantic_retriever.search(query, top_k=self.semantic_k, **kwargs)
            
            # Add cross-encoder scores
            logger.debug("Scoring BM25 results with cross-encoder...")
            bm25_scored = self.ce_evaluator.score_all_results(query, bm25_results)
            
            # Add 1-second pause between scoring batches when using NVIDIA
            if self.ce_model == "nvidia":
                import time
                time.sleep(1.0)
            
            logger.debug("Scoring semantic results with cross-encoder...")
            semantic_scored = self.ce_evaluator.score_all_results(query, semantic_results)
            
            # Add 1-second pause after scoring when using NVIDIA
            if self.ce_model == "nvidia":
                import time
                time.sleep(1.0)
            
            # Fuse by taking highest CE scores
            fused_results = self._fuse_by_ce_scores(
                bm25_results=bm25_scored,
                semantic_results=semantic_scored,
                ce_model=self.ce_model,
                top_k=top_k
            )
            
            # Update metadata
            for i, result in enumerate(fused_results):
                result["retriever_type"] = "ce_score_fusion"
                result["fusion_rank"] = i + 1
                result["fusion_config"] = {
                    "bm25_k": self.bm25_k,
                    "semantic_k": self.semantic_k,
                    "ce_model": self.ce_model
                }
            
            # Format results
            formatted_results = self._format_results(
                fused_results,
                normalize_scores=False,
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"CE score fusion returned {len(formatted_results)} results")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"CE score fusion failed for query '{query}': {e}")
            return []
    
    def _fuse_by_ce_scores(self,
                          bm25_results: List[Dict[str, Any]],
                          semantic_results: List[Dict[str, Any]],
                          ce_model: str,
                          top_k: int) -> List[Dict[str, Any]]:
        """
        Fuse results by taking highest CE scores.
        
        Args:
            bm25_results: BM25 results with CE scores
            semantic_results: Semantic results with CE scores
            ce_model: Which CE model scores to use
            top_k: How many results to return
            
        Returns:
            Fused results sorted by CE score
        """
        ce_score_field = f"{ce_model}_ce_score"
        
        # Use OrderedDict to maintain order while deduplicating
        unique_results = OrderedDict()
        
        # Combine all results
        all_results = []
        
        for result in bm25_results:
            result = result.copy()
            result["source"] = "bm25"
            all_results.append(result)
            
        for result in semantic_results:
            result = result.copy()
            result["source"] = "semantic"
            all_results.append(result)
        
        # Sort by CE score (descending)
        all_results.sort(key=lambda x: x.get(ce_score_field, -float('inf')), reverse=True)
        
        # Take unique chunks with highest scores
        for result in all_results:
            chunk_id = result.get("chunk_id", f"{result['doc_id']}_0")
            
            if chunk_id not in unique_results:
                unique_results[chunk_id] = result
                
                # Add fusion metadata
                if "fusion_sources" not in result:
                    result["fusion_sources"] = []
                result["fusion_sources"].append(result["source"])
                
                # Stop when we have enough
                if len(unique_results) >= top_k:
                    break
            else:
                # Update fusion sources if same chunk appears from different source
                existing = unique_results[chunk_id]
                if result["source"] not in existing.get("fusion_sources", []):
                    existing["fusion_sources"].append(result["source"])
        
        # Convert to list
        fused_results = list(unique_results.values())
        
        # Log fusion statistics
        sources_count = {"bm25": 0, "semantic": 0, "both": 0}
        for result in fused_results:
            sources = result.get("fusion_sources", [])
            if len(sources) > 1:
                sources_count["both"] += 1
            elif "bm25" in sources:
                sources_count["bm25"] += 1
            elif "semantic" in sources:
                sources_count["semantic"] += 1
                
        logger.info(f"CE score fusion sources: BM25-only: {sources_count['bm25']}, "
                   f"Semantic-only: {sources_count['semantic']}, Both: {sources_count['both']}")
        
        return fused_results
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about this retriever."""
        return {
            "retriever_type": "CEScoreFusion",
            "dataset_name": self.dataset_name,
            "bm25_k": self.bm25_k,
            "semantic_k": self.semantic_k,
            "ce_model": self.ce_model,
            "features": {
                "cross_encoder_scoring": True,
                "highest_score_fusion": True,
                "deduplication": True,
                "configurable_retrieval_sizes": True
            }
        } 