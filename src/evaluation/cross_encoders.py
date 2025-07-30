"""
Cross-Encoder implementations for reranking evaluation.
Includes local HuggingFace models: MiniLM and BGE.
"""

import logging
import time
import torch
from typing import List, Dict, Any, Optional, Tuple
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

logger = logging.getLogger(__name__)


def _normalize_scores(values: List[float]) -> List[float]:
    """
    Simple min-max normalization for a list of float values.
    Returns a new list with each value scaled to [0..1].
    """
    if not values:
        return []
    min_val = min(values)
    max_val = max(values)
    if max_val > min_val:
        return [(v - min_val) / (max_val - min_val) for v in values]
    else:
        # all values the same
        return [0.5] * len(values)


def merge_subwords(tokens: List[str], importances: List[float], subword_prefix: str = "##") -> Tuple[List[str], List[float]]:
    """
    Merge subword tokens (with their importance) back into whole words.
    Handles different tokenizer types: BERT (##), SentencePiece ( ), and others.
    Also cleans up punctuation and ensures consistent formatting.
    """
    import re
    import string
    
    if not tokens or not importances:
        return [], []
    
    # Common English words that end in 's' (not possessive)
    WORDS_ENDING_IN_S = {
        'was', 'his', 'is', 'this', 'its', 'has', 'does', 'yes', 'less', 'plus',
        'thus', 'perhaps', 'always', 'sometimes', 'things', 'means', 'seems',
        'others', 'thanks', 'across', 'towards', 'besides', 'unless', 'whereas',
        'news', 'series', 'species', 'analysis', 'basis', 'crisis', 'emphasis',
        'hypothesis', 'diagnosis', 'synopsis', 'thesis', 'synthesis', 'process',
        'press', 'address', 'business', 'witness', 'congress', 'progress',
        'success', 'access', 'class', 'glass', 'grass', 'mass', 'pass'
    }
    
    def clean_and_validate_token(token_text: str) -> str:
        """Clean a token and validate it's a real word."""
        if not token_text:
            return ""
        
        cleaned = token_text.strip()
        
        # Handle common unicode encoding problems
        unicode_fixes = {
            'â\x80\x9c': '"',   # left double quote
            'â\x80\x9d': '"',   # right double quote
            'â\x80\x98': "'",   # left single quote 
            'â\x80\x99': "'",   # right single quote
            'â\x80\x93': '-',   # en dash
            'â\x80\x94': '-',   # em dash
            'â\x80¢': '•',      # bullet point
            'ï\x82°': '°',      # degree symbol
        }
        
        for bad_encoding, good_char in unicode_fixes.items():
            cleaned = cleaned.replace(bad_encoding, good_char)
        
        # Remove leading/trailing punctuation
        original = cleaned
        cleaned = cleaned.strip(string.punctuation)
        
        # If nothing left, it was all punctuation
        if not cleaned:
            return ""
        
        # Convert to lowercase for processing
        cleaned_lower = cleaned.lower()
        
        # Don't remove 's' if it's part of a common word
        if cleaned_lower in WORDS_ENDING_IN_S:
            return cleaned_lower
        
        # Only remove 's' if it's clearly possessive
        # (ends with 's and the root isn't a common word)
        if cleaned_lower.endswith('s') and len(cleaned_lower) > 2:
            root = cleaned_lower[:-1]
            # Check if removing 's' gives us a more common word
            # But be conservative - only for clear cases
            if root in ['woman', 'man', 'child', 'person', 'people', 
                       'country', 'city', 'state', 'company', 'florida',
                       'california', 'shakespeare', 'jame', 'charle']:
                cleaned = root
            else:
                cleaned = cleaned_lower  # Keep the 's'
        else:
            cleaned = cleaned_lower
        
        # Remove numbers mixed with text (but keep pure numbers for now)
        cleaned = re.sub(r'\d+', '', cleaned) if any(c.isalpha() for c in cleaned) else cleaned
        
        # Final validation
        if len(cleaned) <= 1 or not any(c.isalpha() for c in cleaned):
            return ""
            
        return cleaned
    
    # Detect tokenizer type
    has_sentencepiece = any(token.startswith(' ') for token in tokens[:min(10, len(tokens))])
    has_bert_subwords = any(token.startswith('##') for token in tokens[:min(10, len(tokens))])
    
    merged_tokens = []
    merged_importances = []
    
    if has_sentencepiece:
        # SentencePiece tokenization
        current_word = ""
        current_scores = []
        
        for tok, score in zip(tokens, importances):
            if tok.startswith(' '):
                # New word boundary
                if current_word:
                    clean_word = clean_and_validate_token(current_word)
                    if clean_word and not clean_word.startswith('['):
                        merged_tokens.append(clean_word)
                        merged_importances.append(sum(current_scores) / len(current_scores))
                
                current_word = tok[1:]  # Remove leading space
                current_scores = [score]
            else:
                # Continue current word
                current_word += tok
                current_scores.append(score)
        
        # Don't forget last word
        if current_word:
            clean_word = clean_and_validate_token(current_word)
            if clean_word and not clean_word.startswith('['):
                merged_tokens.append(clean_word)
                merged_importances.append(sum(current_scores) / len(current_scores))
                
    elif has_bert_subwords:
        # BERT tokenization
        current_word = ""
        current_scores = []
        
        for tok, score in zip(tokens, importances):
            if tok.startswith('##'):
                # Continuation of current word
                current_word += tok[2:]
                current_scores.append(score)
            else:
                # New word
                if current_word:
                    clean_word = clean_and_validate_token(current_word)
                    if clean_word and not clean_word.startswith('['):
                        merged_tokens.append(clean_word)
                        merged_importances.append(sum(current_scores) / len(current_scores))
                
                current_word = tok
                current_scores = [score]
        
        # Don't forget last word
        if current_word:
            clean_word = clean_and_validate_token(current_word)
            if clean_word and not clean_word.startswith('['):
                merged_tokens.append(clean_word)
                merged_importances.append(sum(current_scores) / len(current_scores))
    else:
        # Unknown tokenization - process token by token
        for tok, score in zip(tokens, importances):
            clean_word = clean_and_validate_token(tok)
            if clean_word and not clean_word.startswith('[') and not clean_word.startswith('<'):
                merged_tokens.append(clean_word)
                merged_importances.append(score)
    
    # Post-processing: detect and split concatenated words
    final_tokens = []
    final_importances = []
    
    for token, importance in zip(merged_tokens, merged_importances):
        # Check for obvious concatenations (repeated words, state+name, etc.)
        split_tokens = []
        
        # Pattern 1: Repeated word (montanamontana -> montana)
        half_len = len(token) // 2
        if len(token) >= 4 and token[:half_len] == token[half_len:]:
            split_tokens = [token[:half_len]]
        
        # Pattern 2: Known concatenations (stateidaho -> state, idaho)
        # This is harder - would need a dictionary approach
        # For now, just split on camelCase boundaries
        elif re.search(r'[a-z][A-Z]', token):
            # Split on lowercase-uppercase boundary
            parts = re.split(r'(?<=[a-z])(?=[A-Z])', token)
            split_tokens = [p.lower() for p in parts if p]
        
        # Pattern 3: Check if token contains common word boundaries
        # Look for compound words without separators
        elif len(token) > 10:  # Long tokens might be concatenated
            # Try to find word boundaries (this is a heuristic)
            # Check if it starts with a common prefix
            for prefix in ['state', 'canadian', 'american', 'british', 'french', 
                          'german', 'italian', 'spanish', 'chinese', 'japanese']:
                if token.startswith(prefix) and len(token) > len(prefix) + 3:
                    rest = token[len(prefix):]
                    if rest and rest[0].isalpha():
                        split_tokens = [prefix, rest]
                        break
        
        # Pattern 4: Split hyphenated words
        if not split_tokens and '-' in token:
            split_tokens = [part for part in token.split('-') if part]
        
        # Use split tokens or original
        if split_tokens:
            for part in split_tokens:
                clean_part = clean_and_validate_token(part)
                if clean_part and len(clean_part) > 1:
                    final_tokens.append(clean_part)
                    final_importances.append(importance / len(split_tokens))
        else:
            # No splitting needed
            if token and len(token) > 1:
                final_tokens.append(token)
                final_importances.append(importance)
    
    return final_tokens, final_importances


def compute_token_importances(
    query: str,
    text: str,
    model,
    tokenizer,
    layer: int = -1
) -> Tuple[List[str], List[float], List[str], List[float]]:
    """
    Compute rough 'importance' scores for both the text tokens and
    the query tokens by looking at final-layer attention in both directions.
    
    Args:
        query: The query string.
        text: The candidate text.
        model: A HuggingFace model that supports attention output
        tokenizer: The corresponding tokenizer
        layer: Which layer's attention to use (default: last layer).
    
    Returns:
        tokens_text: List of text tokens (subwords) from the candidate text portion.
        importances_text: List of floats (same length as tokens_text), normalized to [0..1].
        tokens_query: List of query tokens (subwords).
        importances_query: List of floats (same length as tokens_query), normalized to [0..1].
    """
    try:
        # 1) Tokenize and ensure we get attentions
        inputs = tokenizer(
            query,
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512
        )
        
        # Move inputs to same device as model
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
        
        # Check if we have attentions
        if not hasattr(outputs, 'attentions') or outputs.attentions is None:
            logger.error(f"Model outputs do not contain attentions!")
            logger.error(f"Available keys: {list(outputs.keys())}")
            return [], [], [], []
        
        # 2) Final layer attention => shape: (1, n_heads, seq_len, seq_len)
        all_attentions = outputs.attentions
        final_layer_attn = all_attentions[layer][0]  # remove batch dim => (n_heads, seq_len, seq_len)
        
        # 3) Identify [SEP] boundaries
        input_ids = inputs["input_ids"][0].cpu().tolist()
        sep_token_id = tokenizer.sep_token_id
        
        # Find all SEP positions
        sep_positions = [i for i, token_id in enumerate(input_ids) if token_id == sep_token_id]
        
        if len(sep_positions) >= 2:
            # For BGE: <s> query </s> </s> passage </s>
            # Check if we have consecutive SEPs (BGE pattern)
            if len(sep_positions) >= 3 and sep_positions[1] == sep_positions[0] + 1:
                # BGE format: <s> query </s> </s> passage </s>
                first_sep = sep_positions[0]    # End of query
                second_sep = sep_positions[1]   # Double SEP separator  
                final_sep = sep_positions[2]    # End of passage
                
                query_token_indices = list(range(1, first_sep))  # Skip <s>
                text_token_indices = list(range(second_sep + 1, final_sep))
            else:
                # Standard BERT format: [CLS] query [SEP] passage [SEP]
                first_sep = sep_positions[0]
                second_sep = sep_positions[1]
                
                query_token_indices = list(range(1, first_sep))  # Skip [CLS]
                text_token_indices = list(range(first_sep + 1, second_sep))
        elif len(sep_positions) == 1:
            # Only one SEP, assume everything after is text until end
            sep_index = sep_positions[0]
            query_token_indices = list(range(1, sep_index))  # Skip [CLS]
            text_token_indices = list(range(sep_index + 1, len(input_ids) - 1))  # Skip final token if it's SEP/EOS
        else:
            logger.warning(f"No SEP token found! Using fallback boundaries")
            # fallback if we don't find them
            mid_point = len(input_ids) // 2
            query_token_indices = list(range(1, mid_point))
            text_token_indices = list(range(mid_point, len(input_ids) - 1))
        
        if len(query_token_indices) == 0:
            logger.error(f"No query tokens found!")
            return [], [], [], []
        
        if len(text_token_indices) == 0:
            logger.error(f"No text tokens found!")
            return [], [], [], []

        # 4) Average across all heads => shape: (seq_len, seq_len)
        attn_avg = final_layer_attn.mean(dim=0).cpu()

        # 5A) text importances = sum( query->text )
        importances_text = []
        for t_idx in text_token_indices:
            if query_token_indices:
                att_sum = sum(attn_avg[q_idx, t_idx].item() for q_idx in query_token_indices)
                importances_text.append(att_sum / len(query_token_indices))
            else:
                importances_text.append(0.0)
        
        importances_text = _normalize_scores(importances_text)

        # 5B) query importances = sum( text->query )
        importances_query = []
        for q_idx in query_token_indices:
            if text_token_indices:
                att_sum = sum(attn_avg[t_idx, q_idx].item() for t_idx in text_token_indices)
                importances_query.append(att_sum / len(text_token_indices))
            else:
                importances_query.append(0.0)
        
        importances_query = _normalize_scores(importances_query)

        # 6) Convert IDs to tokens
        text_ids = [input_ids[idx] for idx in text_token_indices]
        tokens_text = tokenizer.convert_ids_to_tokens(text_ids)
        query_ids = [input_ids[idx] for idx in query_token_indices]
        tokens_query = tokenizer.convert_ids_to_tokens(query_ids)

        return tokens_text, importances_text, tokens_query, importances_query
        
    except Exception as e:
        logger.error(f"Exception in compute_token_importances: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return [], [], [], []




class MiniLMCrossEncoder:
    """
    Local HuggingFace Cross-Encoder using ms-marco-MiniLM-L12-v2.
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L12-v2", device: str = "auto"):
        """
        Initialize MiniLM Cross-Encoder.
        
        Args:
            model_name: HuggingFace model name
            device: Device to run on (auto, cpu, cuda, mps)
        """
        self.model_name = model_name
        
        # Auto-detect device with fallback hierarchy: CUDA -> MPS -> CPU
        if device == "auto":
            self.device = self._detect_best_device()
        else:
            self.device = device
        
        logger.info(f"Loading MiniLM Cross-Encoder: {model_name}")
        logger.info(f"Attempting to use device: {self.device}")
        
        # Load model and tokenizer with device fallback
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        # Try to move model to the selected device with fallback
        self.device = self._move_model_to_device(self.model, self.device)
        self.model.eval()
        
        # Timing statistics
        self.timing_stats = {
            "total_time": 0.0,
            "total_passages": 0,
            "batch_times": []
        }
        
        logger.info(f"MiniLM Cross-Encoder loaded successfully on device: {self.device}")
    
    def _detect_best_device(self) -> str:
        """
        Detect the best available device in order of preference: CUDA -> MPS -> CPU.
        
        Returns:
            str: Best available device
        """
        # First try CUDA
        if torch.cuda.is_available():
            try:
                # Test if CUDA actually works
                test_tensor = torch.tensor([1.0])
                test_tensor = test_tensor.cuda()
                logger.info("CUDA detected and working")
                return "cuda"
            except Exception as e:
                logger.warning(f"CUDA detected but not working: {e}")
        
        # Then try MPS (Metal Performance Shaders for Apple Silicon)
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            try:
                # Test if MPS actually works
                test_tensor = torch.tensor([1.0])
                test_tensor = test_tensor.to('mps')
                logger.info("MPS detected and working")
                return "mps"
            except Exception as e:
                logger.warning(f"MPS detected but not working: {e}")
        
        # Fallback to CPU
        logger.info("Using CPU as fallback device")
        return "cpu"
    
    def _move_model_to_device(self, model, target_device: str) -> str:
        """
        Move model to target device with fallback on failure.
        
        Args:
            model: PyTorch model to move
            target_device: Target device string
            
        Returns:
            str: Actual device used (may be different from target if fallback occurred)
        """
        try:
            model.to(target_device)
            # Test the device with a dummy forward pass
            dummy_input = {
                'input_ids': torch.tensor([[101, 2023, 2003, 1037, 3231, 102]], device=target_device),
                'token_type_ids': torch.tensor([[0, 0, 0, 0, 0, 0]], device=target_device),
                'attention_mask': torch.tensor([[1, 1, 1, 1, 1, 1]], device=target_device)
            }
            with torch.no_grad():
                _ = model(**dummy_input)
            
            logger.info(f"Successfully moved model to {target_device}")
            return target_device
            
        except Exception as e:
            logger.warning(f"Failed to use {target_device}: {e}")
            
            # Try fallback devices
            fallback_devices = []
            if target_device == "cuda":
                fallback_devices = ["mps", "cpu"]
            elif target_device == "mps":
                fallback_devices = ["cpu"]
            elif target_device != "cpu":
                fallback_devices = ["cpu"]
            
            for fallback_device in fallback_devices:
                try:
                    if fallback_device == "mps" and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
                        continue
                        
                    model.to(fallback_device)
                    # Test the fallback device
                    dummy_input = {
                        'input_ids': torch.tensor([[101, 2023, 2003, 1037, 3231, 102]], device=fallback_device),
                        'token_type_ids': torch.tensor([[0, 0, 0, 0, 0, 0]], device=fallback_device),
                        'attention_mask': torch.tensor([[1, 1, 1, 1, 1, 1]], device=fallback_device)
                    }
                    with torch.no_grad():
                        _ = model(**dummy_input)
                    
                    logger.warning(f"Falling back to {fallback_device} device")
                    return fallback_device
                    
                except Exception as fallback_e:
                    logger.warning(f"Fallback to {fallback_device} also failed: {fallback_e}")
                    continue
            
            # If all devices fail, force CPU as last resort
            logger.error("All device options failed, forcing CPU")
            model.to("cpu")
            return "cpu"
    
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
            
            # Move to device with error handling
            try:
                features = {k: v.to(self.device) for k, v in features.items()}
            except Exception as device_e:
                logger.warning(f"Failed to move features to {self.device}: {device_e}")
                # Try to fall back to CPU
                self.device = "cpu"
                self.model.to("cpu")
                features = {k: v.to(self.device) for k, v in features.items()}
                logger.warning("Fell back to CPU for feature processing")
            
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
    
    def compute_token_importances_for_passage(
        self, 
        query: str, 
        passage: str, 
        merge_subword_tokens: bool = True
    ) -> Dict[str, Any]:
        """
        Compute token importances for a single query-passage pair.
        
        Args:
            query: Query text
            passage: Passage text
            merge_subword_tokens: Whether to merge subword tokens
            
        Returns:
            Dictionary with token importance data
        """
        try:
            tokens_text, importances_text, tokens_query, importances_query = compute_token_importances(
                query, passage, self.model, self.tokenizer
            )
            
            if merge_subword_tokens:
                tokens_text, importances_text = merge_subwords(tokens_text, importances_text)
                tokens_query, importances_query = merge_subwords(tokens_query, importances_query)
            
            return {
                "tokens_text": tokens_text,
                "importances_text": importances_text,
                "tokens_query": tokens_query,
                "importances_query": importances_query
            }
        except Exception as e:
            logger.error(f"Token importance computation failed: {e}")
            import traceback
            logger.error(f"Token importance traceback: {traceback.format_exc()}")
            return {
                "tokens_text": [],
                "importances_text": [],
                "tokens_query": [],
                "importances_query": []
            }
    
    def score_query_results(self, query: str, results: List[Dict[str, Any]], include_token_importances: bool = False) -> List[Dict[str, Any]]:
        """
        Add MiniLM cross-encoder scores to query results.
        
        Args:
            query: Query text
            results: List of retrieval results
            include_token_importances: Whether to include token importance data
            
        Returns:
            Results with added minilm_ce_score field and optionally token importance data
        """
        if not results:
            return results
        
        # Extract passages
        passages = [result["text"] for result in results]
        
        # Get scores
        scores = self.score_passages(query, passages)
        
        # Add scores to results
        scored_results = []
        for result, score, passage in zip(results, scores, passages):
            scored_result = result.copy()
            scored_result["minilm_ce_score"] = score
            
            # Add token importance data if requested
            if include_token_importances:
                token_data = self.compute_token_importances_for_passage(query, passage)
                scored_result["minilm_token_importance"] = token_data
            
            scored_results.append(scored_result)
        
        return scored_results


class BGECrossEncoder:
    """
    BGE Cross-Encoder using BAAI/bge-reranker-v2-m3 from HuggingFace.
    """
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "auto"):
        """
        Initialize BGE Cross-Encoder.
        
        Args:
            model_name: HuggingFace model name
            device: Device to run on (auto, cpu, cuda, mps)
        """
        self.model_name = model_name
        
        # Auto-detect device with fallback hierarchy: CUDA -> MPS -> CPU
        if device == "auto":
            self.device = self._detect_best_device()
        else:
            self.device = device
        
        logger.info(f"Loading BGE Cross-Encoder: {model_name}")
        logger.info(f"Attempting to use device: {self.device}")
        
        # Load model and tokenizer with device fallback
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        # Try to move model to the selected device with fallback
        self.device = self._move_model_to_device(self.model, self.device)
        self.model.eval()
        
        # Timing statistics
        self.timing_stats = {
            "total_time": 0.0,
            "total_passages": 0,
            "batch_times": []
        }
        
        logger.info(f"BGE Cross-Encoder loaded successfully on device: {self.device}")
    
    def _detect_best_device(self) -> str:
        """
        Detect the best available device in order of preference: CUDA -> MPS -> CPU.
        
        Returns:
            str: Best available device
        """
        # First try CUDA
        if torch.cuda.is_available():
            try:
                # Test if CUDA actually works
                test_tensor = torch.tensor([1.0])
                test_tensor = test_tensor.cuda()
                logger.info("CUDA detected and working")
                return "cuda"
            except Exception as e:
                logger.warning(f"CUDA detected but not working: {e}")
        
        # Then try MPS (Metal Performance Shaders for Apple Silicon)
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            try:
                # Test if MPS actually works
                test_tensor = torch.tensor([1.0])
                test_tensor = test_tensor.to('mps')
                logger.info("MPS detected and working")
                return "mps"
            except Exception as e:
                logger.warning(f"MPS detected but not working: {e}")
        
        # Fallback to CPU
        logger.info("Using CPU as fallback device")
        return "cpu"
    
    def _move_model_to_device(self, model, target_device: str) -> str:
        """
        Move model to target device with fallback on failure.
        
        Args:
            model: PyTorch model to move
            target_device: Target device string
            
        Returns:
            str: Actual device used (may be different from target if fallback occurred)
        """
        try:
            model.to(target_device)
            # Test the device with a dummy forward pass
            dummy_input = {
                'input_ids': torch.tensor([[101, 2023, 2003, 1037, 3231, 102]], device=target_device),
                'token_type_ids': torch.tensor([[0, 0, 0, 0, 0, 0]], device=target_device),
                'attention_mask': torch.tensor([[1, 1, 1, 1, 1, 1]], device=target_device)
            }
            with torch.no_grad():
                _ = model(**dummy_input)
            
            logger.info(f"Successfully moved model to {target_device}")
            return target_device
            
        except Exception as e:
            logger.warning(f"Failed to use {target_device}: {e}")
            
            # Try fallback devices
            fallback_devices = []
            if target_device == "cuda":
                fallback_devices = ["mps", "cpu"]
            elif target_device == "mps":
                fallback_devices = ["cpu"]
            elif target_device != "cpu":
                fallback_devices = ["cpu"]
            
            for fallback_device in fallback_devices:
                try:
                    if fallback_device == "mps" and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
                        continue
                        
                    model.to(fallback_device)
                    # Test the fallback device
                    dummy_input = {
                        'input_ids': torch.tensor([[101, 2023, 2003, 1037, 3231, 102]], device=fallback_device),
                        'token_type_ids': torch.tensor([[0, 0, 0, 0, 0, 0]], device=fallback_device),
                        'attention_mask': torch.tensor([[1, 1, 1, 1, 1, 1]], device=fallback_device)
                    }
                    with torch.no_grad():
                        _ = model(**dummy_input)
                    
                    logger.warning(f"Falling back to {fallback_device} device")
                    return fallback_device
                    
                except Exception as fallback_e:
                    logger.warning(f"Fallback to {fallback_device} also failed: {fallback_e}")
                    continue
            
            # If all devices fail, force CPU as last resort
            logger.error("All device options failed, forcing CPU")
            model.to("cpu")
            return "cpu"
    
    def score_passages(self, query: str, passages: List[str], batch_size: int = 16) -> List[float]:
        """
        Score passages against a query using local BGE model.
        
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
            
            # Move to device with error handling
            try:
                features = {k: v.to(self.device) for k, v in features.items()}
            except Exception as device_e:
                logger.warning(f"Failed to move features to {self.device}: {device_e}")
                # Try to fall back to CPU
                self.device = "cpu"
                self.model.to("cpu")
                features = {k: v.to(self.device) for k, v in features.items()}
                logger.warning("Fell back to CPU for feature processing")
            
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
            logger.error(f"BGE scoring error: {e}")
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
    
    def compute_token_importances_for_passage(
        self, 
        query: str, 
        passage: str, 
        merge_subword_tokens: bool = True
    ) -> Dict[str, Any]:
        """
        Compute token importances for a single query-passage pair.
        
        Args:
            query: Query text
            passage: Passage text
            merge_subword_tokens: Whether to merge subword tokens
            
        Returns:
            Dictionary with token importance data
        """
        try:
            tokens_text, importances_text, tokens_query, importances_query = compute_token_importances(
                query, passage, self.model, self.tokenizer
            )
            
            if merge_subword_tokens:
                tokens_text, importances_text = merge_subwords(tokens_text, importances_text)
                tokens_query, importances_query = merge_subwords(tokens_query, importances_query)
            
            return {
                "tokens_text": tokens_text,
                "importances_text": importances_text,
                "tokens_query": tokens_query,
                "importances_query": importances_query
            }
        except Exception as e:
            logger.error(f"Token importance computation failed: {e}")
            import traceback
            logger.error(f"Token importance traceback: {traceback.format_exc()}")
            return {
                "tokens_text": [],
                "importances_text": [],
                "tokens_query": [],
                "importances_query": []
            }
    
    def score_query_results(self, query: str, results: List[Dict[str, Any]], include_token_importances: bool = False) -> List[Dict[str, Any]]:
        """
        Add BGE cross-encoder scores to query results.
        
        Args:
            query: Query text
            results: List of retrieval results
            include_token_importances: Whether to include token importance data
            
        Returns:
            Results with added bge_ce_score field and optionally token importance data
        """
        if not results:
            return results
        
        # Extract passages
        passages = [result["text"] for result in results]
        
        # Get scores
        scores = self.score_passages(query, passages)
        
        # Add scores to results
        scored_results = []
        for result, score, passage in zip(results, scores, passages):
            scored_result = result.copy()
            scored_result["bge_ce_score"] = score
            
            # Add token importance data if requested
            if include_token_importances:
                token_data = self.compute_token_importances_for_passage(query, passage)
                scored_result["bge_token_importance"] = token_data
            
            scored_results.append(scored_result)
        
        return scored_results


class CrossEncoderEvaluator:
    """
    Utility class for evaluating with cross-encoders separately.
    """
    
    def __init__(self, use_minilm: bool = True, use_bge: bool = False, 
                 nvidia_api_key: str = None, use_nvidia: bool = False, **kwargs):
        """
        Initialize cross-encoder evaluator.
        
        Args:
            use_minilm: Whether to use MiniLM cross-encoder
            use_bge: Whether to use BGE cross-encoder
            nvidia_api_key: Legacy parameter (ignored)
            use_nvidia: Legacy parameter (ignored)
            **kwargs: Additional parameters (ignored for compatibility)
        """
        self.use_minilm = use_minilm
        self.use_bge = use_bge
        
        self.minilm_encoder = None
        self.bge_encoder = None
        
        if self.use_minilm:
            self.minilm_encoder = MiniLMCrossEncoder()
            
        if self.use_bge:
            self.bge_encoder = BGECrossEncoder()
        
        logger.info(f"CrossEncoderEvaluator initialized: MiniLM={self.use_minilm}, BGE={self.use_bge}")
    
    def score_all_results(self, 
                         query: str, 
                         results: List[Dict[str, Any]], 
                         include_token_importances: bool = False) -> List[Dict[str, Any]]:
        """
        Score results with all available cross-encoders.
        
        Args:
            query: Query text
            results: List of retrieval results
            include_token_importances: Whether to include token importance data
            
        Returns:
            Results with cross-encoder scores added and optionally token importance data
        """
        scored_results = results.copy()
        
        if self.use_minilm and self.minilm_encoder:
            try:
                scored_results = self.minilm_encoder.score_query_results(
                    query, scored_results, include_token_importances=include_token_importances
                )
                logger.debug(f"Added MiniLM cross-encoder scores for {len(scored_results)} results")
                if include_token_importances:
                    logger.debug(f"Added token importance data for {len(scored_results)} results")
            except Exception as e:
                logger.error(f"MiniLM scoring failed: {e}")
        
        if self.use_bge and self.bge_encoder:
            try:
                scored_results = self.bge_encoder.score_query_results(
                    query, scored_results, include_token_importances=include_token_importances
                )
                logger.debug(f"Added BGE cross-encoder scores for {len(scored_results)} results")
                if include_token_importances:
                    logger.debug(f"Added token importance data for {len(scored_results)} results")
            except Exception as e:
                logger.error(f"BGE scoring failed: {e}")
        
        return scored_results
    
    def get_timing_stats(self) -> Dict[str, Any]:
        """Get timing statistics from all cross-encoders."""
        timing_stats = {}
        
        if self.use_minilm and self.minilm_encoder:
            timing_stats["minilm"] = self.minilm_encoder.get_timing_stats()
        
        if self.use_bge and self.bge_encoder:
            timing_stats["bge"] = self.bge_encoder.get_timing_stats()
        
        return timing_stats
    
    def reset_timing_stats(self):
        """Reset timing statistics for all cross-encoders."""
        if self.use_minilm and self.minilm_encoder:
            self.minilm_encoder.reset_timing_stats()
        
        if self.use_bge and self.bge_encoder:
            self.bge_encoder.reset_timing_stats()
    
    def compute_separate_scores(self, results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """
        Compute separate cross-encoder score statistics (MiniLM and BGE kept separate).
        
        Args:
            results: Dictionary of query_id -> results
            
        Returns:
            Dictionary with separate score statistics
        """
        score_stats = {
            "minilm": {
                "per_query": {},
                "overall": {}
            },
            "bge": {
                "per_query": {},
                "overall": {}
            }
        }
        
        all_minilm_scores = []
        all_bge_scores = []
        
        # Per-query statistics (kept separate)
        for query_id, query_results in results.items():
            query_minilm_scores = []
            query_bge_scores = []
            
            for result in query_results:
                if "minilm_ce_score" in result:
                    query_minilm_scores.append(result["minilm_ce_score"])
                if "bge_ce_score" in result:
                    query_bge_scores.append(result["bge_ce_score"])
            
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
            
            # BGE stats for this query
            if query_bge_scores:
                score_stats["bge"]["per_query"][query_id] = {
                    "avg_score": float(np.mean(query_bge_scores)),
                    "std_score": float(np.std(query_bge_scores)),
                    "min_score": float(np.min(query_bge_scores)),
                    "max_score": float(np.max(query_bge_scores)),
                    "num_scores": len(query_bge_scores)
                }
                all_bge_scores.extend(query_bge_scores)
        
        # Overall statistics (separate)
        if all_minilm_scores:
            score_stats["minilm"]["overall"] = {
                "avg_score": float(np.mean(all_minilm_scores)),
                "std_score": float(np.std(all_minilm_scores)),
                "min_score": float(np.min(all_minilm_scores)),
                "max_score": float(np.max(all_minilm_scores)),
                "total_scores": len(all_minilm_scores),
                "total_queries": len([q for q in score_stats["minilm"]["per_query"] if score_stats["minilm"]["per_query"][q]])
            }
        
        if all_bge_scores:
            score_stats["bge"]["overall"] = {
                "avg_score": float(np.mean(all_bge_scores)),
                "std_score": float(np.std(all_bge_scores)),
                "min_score": float(np.min(all_bge_scores)),
                "max_score": float(np.max(all_bge_scores)),
                "total_scores": len(all_bge_scores),
                "total_queries": len([q for q in score_stats["bge"]["per_query"] if score_stats["bge"]["per_query"][q]])
            }
        
        return score_stats 