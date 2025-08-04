import logging
import time
import torch
import requests
from typing import List, Dict, Any, Optional, Tuple
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

logger = logging.getLogger(__name__)


def _normalize_scores(values: List[float]) -> List[float]:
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
    Args:
        tokens: e.g. ["doc", "##1", "is", "awesom", "##e"] or ["▁doc", "1", "▁is", "awesome"]
        importances: same length as tokens
        subword_prefix: the prefix that indicates a subword (default: "##")
    """
    import re
    import string
    
    if not tokens or not importances:
        return [], []
    
    merged_tokens = []
    merged_importances = []
    
    has_sentencepiece = any(token.startswith('▁') for token in tokens[:10])
    has_bert_subwords = any(token.startswith('##') for token in tokens[:10])
    
    def clean_token(token_text: str) -> str:
        if not token_text:
            return ""
        
        # Fix common unicode/encoding issues first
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
            'ã¡': 'á',          # á with encoding issue
            'ã©': 'é',          # é with encoding issue
            'ã­': 'í',          # í with encoding issue
            'ã³': 'ó',          # ó with encoding issue
            'ãº': 'ú',          # ú with encoding issue
            'ã±': 'ñ',          # ñ with encoding issue
        }
        
        for bad_encoding, good_char in unicode_fixes.items():
            cleaned = cleaned.replace(bad_encoding, good_char)
        
        # Remove leading/trailing punctuation but preserve internal punctuation
        # This handles cases like '"romeo' -> 'romeo', 'juliet".' -> 'juliet'
        original_length = len(cleaned)
        
        while cleaned and cleaned[0] in string.punctuation:
            cleaned = cleaned[1:]
        
        # Remove trailing punctuation  
        while cleaned and cleaned[-1] in string.punctuation:
            cleaned = cleaned[:-1]
        
        if not cleaned:
            return ""
        
        # Convert to lowercase
        cleaned = cleaned.lower()
        
        # Handle possessive forms: remove 's at the end
        if cleaned.endswith("'s"):
            cleaned = cleaned[:-2]
        elif cleaned.endswith("s'"):
            cleaned = cleaned[:-1]
        
        import re
        cleaned = re.sub(r'[^\w\s.-]', '', cleaned)
        cleaned = re.sub(r'\.{2,}', '.', cleaned)
        cleaned = re.sub(r'-{2,}', '-', cleaned) 
        
        cleaned = re.sub(r'\.\d+\w*', '', cleaned)
        cleaned = re.sub(r'\d+', '', cleaned)
        
        cleaned = cleaned.strip('.-')
        
        if len(cleaned) <= 1 or not any(c.isalpha() for c in cleaned):
            return ""
            
        return cleaned
    
    def split_compound_token(token_text: str) -> List[str]:
        if not token_text:
            return []
        
        parts = re.split(r'([A-Z][a-z]*)', token_text)
        parts = [p for p in parts if p]
        
        cleaned_parts = []
        for part in parts:
            sub_parts = re.split(r'[-.]', part)
            for sub_part in sub_parts:
                cleaned_part = clean_token(sub_part)
                if cleaned_part:
                    cleaned_parts.append(cleaned_part)
        
        return cleaned_parts if cleaned_parts else [token_text]
    
    if has_sentencepiece:
        current_word = ""
        current_scores = []
        
        for tok, score in zip(tokens, importances):
            if tok.startswith('▁'):
                if current_word:
                    clean_word = clean_token(current_word)
                    if len(clean_word) > 1 and not clean_word.startswith('['):
                        merged_tokens.append(clean_word)
                        merged_importances.append(sum(current_scores) / len(current_scores))
                
                current_word = tok[1:]
                current_scores = [score]
            else:
                current_word += tok
                current_scores.append(score)
        
        if current_word:
            clean_word = clean_token(current_word)
            if len(clean_word) > 1 and not clean_word.startswith('['):
                merged_tokens.append(clean_word)
                merged_importances.append(sum(current_scores) / len(current_scores))
                
    elif has_bert_subwords:
        current_word = ""
        current_scores = []
        
        for tok, score in zip(tokens, importances):
            if tok.startswith('##'):
                part = tok[2:]  # Remove ##
                current_word += part
                current_scores.append(score)
            else:
                if current_word:
                    clean_word = clean_token(current_word)
                    if len(clean_word) > 1 and not clean_word.startswith('['):
                        merged_tokens.append(clean_word)
                        merged_importances.append(sum(current_scores) / len(current_scores))
                
                current_word = tok
                current_scores = [score]
        
        if current_word:
            clean_word = clean_token(current_word)
            if len(clean_word) > 1 and not clean_word.startswith('['):
                merged_tokens.append(clean_word)
                merged_importances.append(sum(current_scores) / len(current_scores))
    else:
        for tok, score in zip(tokens, importances):
            clean_word = clean_token(tok)
            if (len(clean_word) > 1 and 
                not clean_word.startswith('[') and 
                not clean_word.startswith('<') and
                any(c.isalpha() for c in clean_word)):
                merged_tokens.append(clean_word)
                merged_importances.append(score)
    
    final_tokens = []
    final_importances = []
    
    for token, importance in zip(merged_tokens, merged_importances):
        compound_parts = split_compound_token(token)
        
        for part in compound_parts:
            if (part and
                len(part) > 1 and
                not part.isdigit() and
                not all(c in string.punctuation for c in part) and
                any(c.isalpha() for c in part)):
                final_tokens.append(part)
                final_importances.append(importance / len(compound_parts))
    
    return final_tokens, final_importances


def compute_token_importances(
    query: str,
    text: str,
    model,
    tokenizer,
    layer: int = -1
) -> Tuple[List[str], List[float], List[str], List[float]]:
    try:
        inputs = tokenizer(
            query,
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512
        )
        
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
        
        if not hasattr(outputs, 'attentions') or outputs.attentions is None:
            logger.error(f"Model outputs do not contain attentions!")
            logger.error(f"Available keys: {list(outputs.keys())}")
            return [], [], [], []
        
        all_attentions = outputs.attentions
        final_layer_attn = all_attentions[layer][0]
        
        input_ids = inputs["input_ids"][0].cpu().tolist()
        sep_token_id = tokenizer.sep_token_id
        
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
                first_sep = sep_positions[0]
                second_sep = sep_positions[1]
                
                query_token_indices = list(range(1, first_sep))  # Skip [CLS]
                text_token_indices = list(range(first_sep + 1, second_sep))
        elif len(sep_positions) == 1:
            # Only one SEP, assume everything after is text until end
            sep_index = sep_positions[0]
            query_token_indices = list(range(1, sep_index))
            text_token_indices = list(range(sep_index + 1, len(input_ids) - 1))
        else:
            logger.warning(f"No SEP token found! Using fallback boundaries")
            mid_point = len(input_ids) // 2
            query_token_indices = list(range(1, mid_point))
            text_token_indices = list(range(mid_point, len(input_ids) - 1))
        
        if len(query_token_indices) == 0:
            logger.error(f"No query tokens found!")
            return [], [], [], []
        
        if len(text_token_indices) == 0:
            logger.error(f"No text tokens found!")
            return [], [], [], []

        attn_avg = final_layer_attn.mean(dim=0).cpu()

        importances_text = []
        for t_idx in text_token_indices:
            if query_token_indices:
                att_sum = sum(attn_avg[q_idx, t_idx].item() for q_idx in query_token_indices)
                importances_text.append(att_sum / len(query_token_indices))
            else:
                importances_text.append(0.0)
        
        importances_text = _normalize_scores(importances_text)

        importances_query = []
        for q_idx in query_token_indices:
            if text_token_indices:
                att_sum = sum(attn_avg[t_idx, q_idx].item() for t_idx in text_token_indices)
                importances_query.append(att_sum / len(text_token_indices))
            else:
                importances_query.append(0.0)
        
        importances_query = _normalize_scores(importances_query)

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
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L12-v2", device: str = "auto"):
        self.model_name = model_name
        
        if device == "auto":
            self.device = self._detect_best_device()
        else:
            self.device = device
        
        logger.info(f"Loading MiniLM Cross-Encoder: {model_name}")
        logger.info(f"Attempting to use device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        self.device = self._move_model_to_device(self.model, self.device)
        self.model.eval()
        
        self.timing_stats = {
            "total_time": 0.0,
            "total_passages": 0,
            "batch_times": []
        }
        
        logger.info(f"MiniLM Cross-Encoder loaded successfully on device: {self.device}")
    
    def _detect_best_device(self) -> str:
        if torch.cuda.is_available():
            try:
                test_tensor = torch.tensor([1.0])
                test_tensor = test_tensor.cuda()
                logger.info("CUDA detected and working")
                return "cuda"
            except Exception as e:
                logger.warning(f"CUDA detected but not working: {e}")
        
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            try:
                test_tensor = torch.tensor([1.0])
                test_tensor = test_tensor.to('mps')
                logger.info("MPS detected and working")
                return "mps"
            except Exception as e:
                logger.warning(f"MPS detected but not working: {e}")
        
        logger.info("Using CPU as fallback device")
        return "cpu"
    
    def _move_model_to_device(self, model, target_device: str) -> str:
        try:
            model.to(target_device)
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
        if not passages:
            return []
        
        all_scores = []
        query_start_time = time.time()
        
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
        try:
            queries = [query] * len(passages)
            
            features = self.tokenizer(
                queries, 
                passages, 
                padding=True, 
                truncation=True, 
                return_tensors="pt",
                max_length=512
            )
            
            try:
                features = {k: v.to(self.device) for k, v in features.items()}
            except Exception as device_e:
                logger.warning(f"Failed to move features to {self.device}: {device_e}")
                self.device = "cpu"
                self.model.to("cpu")
                features = {k: v.to(self.device) for k, v in features.items()}
                logger.warning("Fell back to CPU for feature processing")
            
            with torch.no_grad():
                logits = self.model(**features).logits
                scores = logits.squeeze(-1)
                
                if scores.dim() == 0:
                    scores = scores.unsqueeze(0)
                
                scores = scores.cpu().numpy().tolist()
                
                if not isinstance(scores, list):
                    scores = [scores]
            
            return scores
            
        except Exception as e:
            logger.error(f"MiniLM scoring error: {e}")
            return [0.0] * len(passages)
    
    def get_timing_stats(self) -> Dict[str, Any]:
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
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "auto"):

        self.model_name = model_name
        
        if device == "auto":
            self.device = self._detect_best_device()
        else:
            self.device = device
        
        logger.info(f"Loading BGE Cross-Encoder: {model_name}")
        logger.info(f"Attempting to use device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        self.device = self._move_model_to_device(self.model, self.device)
        self.model.eval()
        
        self.timing_stats = {
            "total_time": 0.0,
            "total_passages": 0,
            "batch_times": []
        }
        
        logger.info(f"BGE Cross-Encoder loaded successfully on device: {self.device}")
    
    def _detect_best_device(self) -> str:
        if torch.cuda.is_available():
            try:
                test_tensor = torch.tensor([1.0])
                test_tensor = test_tensor.cuda()
                logger.info("CUDA detected and working")
                return "cuda"
            except Exception as e:
                logger.warning(f"CUDA detected but not working: {e}")
        
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            try:
                test_tensor = torch.tensor([1.0])
                test_tensor = test_tensor.to('mps')
                logger.info("MPS detected and working")
                return "mps"
            except Exception as e:
                logger.warning(f"MPS detected but not working: {e}")
        
        logger.info("Using CPU as fallback device")
        return "cpu"
    
    def _move_model_to_device(self, model, target_device: str) -> str:

        try:
            model.to(target_device)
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
            
            logger.error("All device options failed, forcing CPU")
            model.to("cpu")
            return "cpu"
    
    def score_passages(self, query: str, passages: List[str], batch_size: int = 16) -> List[float]:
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
            
            try:
                features = {k: v.to(self.device) for k, v in features.items()}
            except Exception as device_e:
                logger.warning(f"Failed to move features to {self.device}: {device_e}")
                # Try to fall back to CPU
                self.device = "cpu"
                self.model.to("cpu")
                features = {k: v.to(self.device) for k, v in features.items()}
                logger.warning("Fell back to CPU for feature processing")
            
            with torch.no_grad():
                logits = self.model(**features).logits
                scores = logits.squeeze(-1)  # Remove last dimension if present
                
                if scores.dim() == 0:
                    scores = scores.unsqueeze(0)
                
                scores = scores.cpu().numpy().tolist()
                
                if not isinstance(scores, list):
                    scores = [scores]
            
            return scores
            
        except Exception as e:
            logger.error(f"BGE scoring error: {e}")
            # Return zero scores on error
            return [0.0] * len(passages)
    
    def get_timing_stats(self) -> Dict[str, Any]:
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


class NVIDIACrossEncoder:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.invoke_url = "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-3_2-nv-rerankqa-1b-v2/reranking"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        }
        self.session = requests.Session()
        
        self.timing_stats = {
            "total_time": 0.0,
            "total_passages": 0,
            "batch_times": []
        }
        
        logger.info("NVIDIA Cross-Encoder initialized")
    
    def score_passages(self, query: str, passages: List[str], batch_size: int = 100) -> List[float]:
        if not passages:
            return []
        
        query_start_time = time.time()
        
        # Send all passages in a single request (NVIDIA API supports multiple passages)
        passages_data = [{"text": passage} for passage in passages]
        
        payload = {
            "model": "nvidia/llama-3.2-nv-rerankqa-1b-v2",
            "query": {"text": query},
            "passages": passages_data
        }
        
        try:
            response = self.session.post(self.invoke_url, headers=self.headers, json=payload)
            response.raise_for_status()
            response_body = response.json()
            
            scores = []
            if "rankings" in response_body:
                # Sort rankings by index to match original order
                rankings = sorted(response_body["rankings"], key=lambda x: x.get("index", 0))
                scores = [ranking.get("logit", 0.0) for ranking in rankings]
            else:
                scores = [0.0] * len(passages)
                
            # Ensure we have the right number of scores
            while len(scores) < len(passages):
                scores.append(0.0)
            scores = scores[:len(passages)]
                
        except Exception as e:
            logger.error(f"NVIDIA API error for batch: {e}")
            scores = [0.0] * len(passages)
        
        query_total_time = time.time() - query_start_time
        self.timing_stats["total_time"] += query_total_time
        self.timing_stats["total_passages"] += len(passages)
        self.timing_stats["batch_times"].append({
            "batch_size": len(passages),
            "time": query_total_time,
            "time_per_passage": query_total_time / len(passages)
        })
        
        return scores
    
    def get_timing_stats(self) -> Dict[str, Any]:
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
        self.timing_stats = {
            "total_time": 0.0,
            "total_passages": 0,
            "batch_times": []
        }
    
    def score_query_results(self, query: str, results: List[Dict[str, Any]], include_token_importances: bool = False) -> List[Dict[str, Any]]:
        if not results:
            return results
        
        passages = [result["text"] for result in results]
        scores = self.score_passages(query, passages)
        
        scored_results = []
        for result, score in zip(results, scores):
            scored_result = result.copy()
            scored_result["nvidia_ce_score"] = score
            scored_results.append(scored_result)
        
        return scored_results


class CrossEncoderEvaluator:   
    def __init__(self, use_minilm: bool = True, use_bge: bool = False, 
                 nvidia_api_key: str = None, use_nvidia: bool = False, **kwargs):

        self.use_minilm = use_minilm
        self.use_bge = use_bge
        self.use_nvidia = use_nvidia
        
        self.minilm_encoder = None
        self.bge_encoder = None
        self.nvidia_encoder = None
        
        if self.use_minilm:
            self.minilm_encoder = MiniLMCrossEncoder()
            
        if self.use_bge:
            self.bge_encoder = BGECrossEncoder()
            
        if self.use_nvidia and nvidia_api_key:
            self.nvidia_encoder = NVIDIACrossEncoder(nvidia_api_key)
        
        logger.info(f"CrossEncoderEvaluator initialized: MiniLM={self.use_minilm}, BGE={self.use_bge}, NVIDIA={self.use_nvidia}")
    
    def score_all_results(self, 
                         query: str, 
                         results: List[Dict[str, Any]], 
                         include_token_importances: bool = False) -> List[Dict[str, Any]]:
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
        
        if self.use_nvidia and self.nvidia_encoder:
            try:
                scored_results = self.nvidia_encoder.score_query_results(
                    query, scored_results, include_token_importances=include_token_importances
                )
                logger.debug(f"Added NVIDIA cross-encoder scores for {len(scored_results)} results")
            except Exception as e:
                logger.error(f"NVIDIA scoring failed: {e}")
        
        return scored_results
    
    def get_timing_stats(self) -> Dict[str, Any]:
        timing_stats = {}
        
        if self.use_minilm and self.minilm_encoder:
            timing_stats["minilm"] = self.minilm_encoder.get_timing_stats()
        
        if self.use_bge and self.bge_encoder:
            timing_stats["bge"] = self.bge_encoder.get_timing_stats()
        
        if self.use_nvidia and self.nvidia_encoder:
            timing_stats["nvidia"] = self.nvidia_encoder.get_timing_stats()
        
        return timing_stats
    
    def reset_timing_stats(self):
        if self.use_minilm and self.minilm_encoder:
            self.minilm_encoder.reset_timing_stats()
        
        if self.use_bge and self.bge_encoder:
            self.bge_encoder.reset_timing_stats()
        
        if self.use_nvidia and self.nvidia_encoder:
            self.nvidia_encoder.reset_timing_stats()
    
    def compute_separate_scores(self, results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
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
        
        for query_id, query_results in results.items():
            query_minilm_scores = []
            query_bge_scores = []
            
            for result in query_results:
                if "minilm_ce_score" in result:
                    query_minilm_scores.append(result["minilm_ce_score"])
                if "bge_ce_score" in result:
                    query_bge_scores.append(result["bge_ce_score"])
            
            if query_minilm_scores:
                score_stats["minilm"]["per_query"][query_id] = {
                    "avg_score": float(np.mean(query_minilm_scores)),
                    "std_score": float(np.std(query_minilm_scores)),
                    "min_score": float(np.min(query_minilm_scores)),
                    "max_score": float(np.max(query_minilm_scores)),
                    "num_scores": len(query_minilm_scores)
                }
                all_minilm_scores.extend(query_minilm_scores)
            
            if query_bge_scores:
                score_stats["bge"]["per_query"][query_id] = {
                    "avg_score": float(np.mean(query_bge_scores)),
                    "std_score": float(np.std(query_bge_scores)),
                    "min_score": float(np.min(query_bge_scores)),
                    "max_score": float(np.max(query_bge_scores)),
                    "num_scores": len(query_bge_scores)
                }
                all_bge_scores.extend(query_bge_scores)
        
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