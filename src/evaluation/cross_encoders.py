"""
Cross-Encoder implementations for reranking evaluation.
Includes NVIDIA API and local HuggingFace models.
"""

import logging
import requests
import time
import torch
from typing import List, Dict, Any, Optional, Tuple
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

logger = logging.getLogger(__name__)


class NVIDIACrossEncoder:
    """
    NVIDIA Cross-Encoder using their API for reranking.
    """
    
    def __init__(self, api_key: str, model_name: str = "nvidia/nv-rerankqa-mistral-4b-v3"):
        """
        Initialize NVIDIA Cross-Encoder.
        
        Args:
            api_key: NVIDIA API key
            model_name: Model name for reranking
        """
        self.api_key = api_key
        self.model_name = model_name
        self.invoke_url = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nv-rerankqa-mistral-4b-v3/reranking"
        
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        }
        
        # Session for connection reuse
        self.session = requests.Session()
        
        # Timing statistics
        self.timing_stats = {
            "total_time": 0.0,
            "total_passages": 0,
            "batch_times": []
        }
        
        logger.info(f"NVIDIACrossEncoder initialized: {model_name}")
    
    def score_passages(self, query: str, passages: List[str], batch_size: int = 10) -> List[float]:
        """
        Score passages against a query using NVIDIA API.
        
        Args:
            query: Query text
            passages: List of passage texts
            batch_size: Maximum passages per API call
            
        Returns:
            List of relevance scores
        """
        if not passages:
            return []
        
        all_scores = []
        query_start_time = time.time()
        
        # Process in batches to avoid API limits
        for i in range(0, len(passages), batch_size):
            batch_passages = passages[i:i + batch_size]
            batch_start_time = time.time()
            
            batch_scores = self._score_batch(query, batch_passages)
            all_scores.extend(batch_scores)
            
            batch_time = time.time() - batch_start_time
            self.timing_stats["batch_times"].append({
                "batch_size": len(batch_passages),
                "time": batch_time,
                "time_per_passage": batch_time / len(batch_passages)
            })
            
            # Small delay to be respectful to API
            if i + batch_size < len(passages):
                time.sleep(0.1)
        
        query_total_time = time.time() - query_start_time
        self.timing_stats["total_time"] += query_total_time
        self.timing_stats["total_passages"] += len(passages)
        
        return all_scores
    
    def _score_batch(self, query: str, passages: List[str]) -> List[float]:
        """
        Score a batch of passages.
        
        Args:
            query: Query text
            passages: List of passage texts
            
        Returns:
            List of scores for the batch
        """
        payload = {
            "model": self.model_name,
            "query": {"text": query},
            "passages": [{"text": passage} for passage in passages]
        }
        
        try:
            response = self.session.post(self.invoke_url, headers=self.headers, json=payload)
            response.raise_for_status()
            response_body = response.json()
            
            # Extract scores from response
            rankings = response_body.get("rankings", [])
            scores = [ranking.get("logit", 0.0) for ranking in rankings]
            
            # Ensure we have scores for all passages
            while len(scores) < len(passages):
                scores.append(0.0)
                
            return scores
            
        except Exception as e:
            logger.error(f"NVIDIA API error: {e}")
            # Return zero scores on error
            return [0.0] * len(passages)
    
    def get_timing_stats(self) -> Dict[str, Any]:
        """Get timing statistics."""
        if self.timing_stats["total_passages"] == 0:
            return {"avg_time_per_100_passages": 0.0, "total_queries": 0}
        
        avg_time_per_passage = self.timing_stats["total_time"] / self.timing_stats["total_passages"]
        avg_time_per_100 = avg_time_per_passage * 100
        
        return {
            "avg_time_per_100_passages": avg_time_per_100,
            "total_time": self.timing_stats["total_time"],
            "total_passages": self.timing_stats["total_passages"],
            "avg_time_per_passage": avg_time_per_passage
        }
    
    def reset_timing_stats(self):
        """Reset timing statistics."""
        self.timing_stats = {
            "total_time": 0.0,
            "total_passages": 0,
            "batch_times": []
        }
    
    def score_query_results(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Add NVIDIA cross-encoder scores to query results.
        
        Args:
            query: Query text
            results: List of retrieval results
            
        Returns:
            Results with added nvidia_ce_score field
        """
        if not results:
            return results
        
        # Extract passages
        passages = [result["text"] for result in results]
        
        # Get scores
        scores = self.score_passages(query, passages)
        
        # Add scores to results
        scored_results = []
        for result, score in zip(results, scores):
            scored_result = result.copy()
            scored_result["nvidia_ce_score"] = score
            scored_results.append(scored_result)
        
        return scored_results


class MiniLMCrossEncoder:
    """
    Local HuggingFace Cross-Encoder using ms-marco-MiniLM-L12-v2.
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L12-v2", device: str = "auto"):
        """
        Initialize MiniLM Cross-Encoder.
        
        Args:
            model_name: HuggingFace model name
            device: Device to run on (auto, cpu, cuda)
        """
        self.model_name = model_name
        
        # Auto-detect device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Loading MiniLM Cross-Encoder: {model_name}")
        logger.info(f"Device: {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # Timing statistics
        self.timing_stats = {
            "total_time": 0.0,
            "total_passages": 0,
            "batch_times": []
        }
        
        logger.info("MiniLM Cross-Encoder loaded successfully")
    
    def score_passages(self, query: str, passages: List[str], batch_size: int = 16) -> List[float]:
        """
        Score passages against a query using local model.
        
        Args:
            query: Query text
            passages: List of passage texts
            batch_size: Batch size for processing
            
        Returns:
            List of relevance scores
        """
        if not passages:
            return []
        
        all_scores = []
        query_start_time = time.time()
        
        # Process in batches
        for i in range(0, len(passages), batch_size):
            batch_passages = passages[i:i + batch_size]
            batch_start_time = time.time()
            
            batch_scores = self._score_batch(query, batch_passages)
            all_scores.extend(batch_scores)
            
            batch_time = time.time() - batch_start_time
            self.timing_stats["batch_times"].append({
                "batch_size": len(batch_passages),
                "time": batch_time,
                "time_per_passage": batch_time / len(batch_passages)
            })
        
        query_total_time = time.time() - query_start_time
        self.timing_stats["total_time"] += query_total_time
        self.timing_stats["total_passages"] += len(passages)
        
        return all_scores
    
    def _score_batch(self, query: str, passages: List[str]) -> List[float]:
        """
        Score a batch of passages.
        
        Args:
            query: Query text
            passages: List of passage texts
            
        Returns:
            List of scores for the batch
        """
        try:
            # Prepare input pairs
            queries = [query] * len(passages)
            
            # Tokenize
            features = self.tokenizer(
                queries, 
                passages, 
                padding=True, 
                truncation=True, 
                return_tensors="pt",
                max_length=512
            )
            
            # Move to device
            features = {k: v.to(self.device) for k, v in features.items()}
            
            # Get scores
            with torch.no_grad():
                logits = self.model(**features).logits
                scores = logits.squeeze(-1)  # Remove last dimension if present
                
                # Handle single item case
                if scores.dim() == 0:
                    scores = scores.unsqueeze(0)
                
                # Convert to list
                scores = scores.cpu().numpy().tolist()
                
                # Ensure it's a list
                if not isinstance(scores, list):
                    scores = [scores]
            
            return scores
            
        except Exception as e:
            logger.error(f"MiniLM scoring error: {e}")
            # Return zero scores on error
            return [0.0] * len(passages)
    
    def get_timing_stats(self) -> Dict[str, Any]:
        """Get timing statistics."""
        if self.timing_stats["total_passages"] == 0:
            return {"avg_time_per_100_passages": 0.0, "total_queries": 0}
        
        avg_time_per_passage = self.timing_stats["total_time"] / self.timing_stats["total_passages"]
        avg_time_per_100 = avg_time_per_passage * 100
        
        return {
            "avg_time_per_100_passages": avg_time_per_100,
            "total_time": self.timing_stats["total_time"],
            "total_passages": self.timing_stats["total_passages"],
            "avg_time_per_passage": avg_time_per_passage
        }
    
    def reset_timing_stats(self):
        """Reset timing statistics."""
        self.timing_stats = {
            "total_time": 0.0,
            "total_passages": 0,
            "batch_times": []
        }
    
    def score_query_results(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Add MiniLM cross-encoder scores to query results.
        
        Args:
            query: Query text
            results: List of retrieval results
            
        Returns:
            Results with added minilm_ce_score field
        """
        if not results:
            return results
        
        # Extract passages
        passages = [result["text"] for result in results]
        
        # Get scores
        scores = self.score_passages(query, passages)
        
        # Add scores to results
        scored_results = []
        for result, score in zip(results, scores):
            scored_result = result.copy()
            scored_result["minilm_ce_score"] = score
            scored_results.append(scored_result)
        
        return scored_results


class CrossEncoderEvaluator:
    """
    Utility class for evaluating with cross-encoders separately.
    """
    
    def __init__(self, nvidia_api_key: str = None, use_nvidia: bool = True, use_minilm: bool = True):
        """
        Initialize cross-encoder evaluator.
        
        Args:
            nvidia_api_key: NVIDIA API key (required if use_nvidia=True)
            use_nvidia: Whether to use NVIDIA cross-encoder
            use_minilm: Whether to use MiniLM cross-encoder
        """
        self.use_nvidia = use_nvidia and nvidia_api_key is not None
        self.use_minilm = use_minilm
        
        self.nvidia_encoder = None
        self.minilm_encoder = None
        
        if self.use_nvidia:
            self.nvidia_encoder = NVIDIACrossEncoder(nvidia_api_key)
            
        if self.use_minilm:
            self.minilm_encoder = MiniLMCrossEncoder()
        
        logger.info(f"CrossEncoderEvaluator initialized: NVIDIA={self.use_nvidia}, MiniLM={self.use_minilm}")
    
    def score_all_results(self, 
                         query: str, 
                         results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Score results with all available cross-encoders.
        
        Args:
            query: Query text
            results: List of retrieval results
            
        Returns:
            Results with cross-encoder scores added
        """
        scored_results = results.copy()
        
        if self.use_nvidia and self.nvidia_encoder:
            try:
                scored_results = self.nvidia_encoder.score_query_results(query, scored_results)
                logger.debug(f"Added NVIDIA cross-encoder scores for {len(scored_results)} results")
            except Exception as e:
                logger.error(f"NVIDIA scoring failed: {e}")
        
        if self.use_minilm and self.minilm_encoder:
            try:
                scored_results = self.minilm_encoder.score_query_results(query, scored_results)
                logger.debug(f"Added MiniLM cross-encoder scores for {len(scored_results)} results")
            except Exception as e:
                logger.error(f"MiniLM scoring failed: {e}")
        
        return scored_results
    
    def get_timing_stats(self) -> Dict[str, Any]:
        """Get timing statistics from all cross-encoders."""
        timing_stats = {}
        
        if self.use_nvidia and self.nvidia_encoder:
            timing_stats["nvidia"] = self.nvidia_encoder.get_timing_stats()
        
        if self.use_minilm and self.minilm_encoder:
            timing_stats["minilm"] = self.minilm_encoder.get_timing_stats()
        
        return timing_stats
    
    def reset_timing_stats(self):
        """Reset timing statistics for all cross-encoders."""
        if self.use_nvidia and self.nvidia_encoder:
            self.nvidia_encoder.reset_timing_stats()
        
        if self.use_minilm and self.minilm_encoder:
            self.minilm_encoder.reset_timing_stats()
    
    def compute_separate_scores(self, results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """
        Compute separate cross-encoder score statistics (NVIDIA and MiniLM kept separate).
        
        Args:
            results: Dictionary of query_id -> results
            
        Returns:
            Dictionary with separate score statistics
        """
        score_stats = {
            "nvidia": {
                "per_query": {},
                "overall": {}
            },
            "minilm": {
                "per_query": {},
                "overall": {}
            }
        }
        
        all_nvidia_scores = []
        all_minilm_scores = []
        
        # Per-query statistics (kept separate)
        for query_id, query_results in results.items():
            query_nvidia_scores = []
            query_minilm_scores = []
            
            for result in query_results:
                if "nvidia_ce_score" in result:
                    query_nvidia_scores.append(result["nvidia_ce_score"])
                if "minilm_ce_score" in result:
                    query_minilm_scores.append(result["minilm_ce_score"])
            
            # NVIDIA stats for this query
            if query_nvidia_scores:
                score_stats["nvidia"]["per_query"][query_id] = {
                    "avg_score": float(np.mean(query_nvidia_scores)),
                    "std_score": float(np.std(query_nvidia_scores)),
                    "min_score": float(np.min(query_nvidia_scores)),
                    "max_score": float(np.max(query_nvidia_scores)),
                    "num_scores": len(query_nvidia_scores)
                }
                all_nvidia_scores.extend(query_nvidia_scores)
            
            # MiniLM stats for this query  
            if query_minilm_scores:
                score_stats["minilm"]["per_query"][query_id] = {
                    "avg_score": float(np.mean(query_minilm_scores)),
                    "std_score": float(np.std(query_minilm_scores)),
                    "min_score": float(np.min(query_minilm_scores)),
                    "max_score": float(np.max(query_minilm_scores)),
                    "num_scores": len(query_minilm_scores)
                }
                all_minilm_scores.extend(query_minilm_scores)
        
        # Overall statistics (separate)
        if all_nvidia_scores:
            score_stats["nvidia"]["overall"] = {
                "avg_score": float(np.mean(all_nvidia_scores)),
                "std_score": float(np.std(all_nvidia_scores)),
                "min_score": float(np.min(all_nvidia_scores)),
                "max_score": float(np.max(all_nvidia_scores)),
                "total_scores": len(all_nvidia_scores),
                "total_queries": len([q for q in score_stats["nvidia"]["per_query"] if score_stats["nvidia"]["per_query"][q]])
            }
        
        if all_minilm_scores:
            score_stats["minilm"]["overall"] = {
                "avg_score": float(np.mean(all_minilm_scores)),
                "std_score": float(np.std(all_minilm_scores)),
                "min_score": float(np.min(all_minilm_scores)),
                "max_score": float(np.max(all_minilm_scores)),
                "total_scores": len(all_minilm_scores),
                "total_queries": len([q for q in score_stats["minilm"]["per_query"] if score_stats["minilm"]["per_query"][q]])
            }
        
        return score_stats 