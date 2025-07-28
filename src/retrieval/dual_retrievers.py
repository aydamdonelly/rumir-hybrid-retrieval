"""
Dual Token-Based Retrievers
New retrievers that select top i tokens from j documents and perform retrieval.
"""

import logging
from typing import List, Dict, Any, Optional, Set
import numpy as np

from .base import BaseRetriever
from .basic_bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .reranked_retriever import RerankedRetriever
from ..evaluation.cross_encoders import CrossEncoderEvaluator

logger = logging.getLogger(__name__)

# Comprehensive stopwords list combining both provided lists
STOPWORDS = {
    "a", "about", "above", "across", "after", "again", "against", "all", "almost", "alone", "along", 
    "already", "also", "although", "always", "am", "among", "an", "and", "another", "any", "anybody", 
    "anyone", "anything", "anywhere", "are", "area", "areas", "around", "as", "ask", "asked", "asking", 
    "asks", "at", "away", "back", "backed", "backing", "backs", "be", "became", "because", "become", 
    "becomes", "been", "before", "began", "behind", "being", "beings", "below", "best", "better", 
    "between", "big", "both", "but", "by", "came", "can", "cannot", "case", "cases", "certain", 
    "certainly", "clear", "clearly", "come", "could", "did", "differ", "different", "differently", 
    "do", "does", "doing", "don", "done", "down", "downed", "downing", "downs", "during", "each", 
    "early", "either", "end", "ended", "ending", "ends", "enough", "even", "evenly", "ever", "every", 
    "everybody", "everyone", "everything", "everywhere", "face", "faces", "fact", "facts", "far", 
    "felt", "few", "find", "finds", "first", "for", "four", "from", "full", "fully", "further", 
    "furthered", "furthering", "furthers", "gave", "general", "generally", "get", "gets", "give", 
    "given", "gives", "go", "going", "good", "goods", "got", "great", "greater", "greatest", "group", 
    "grouped", "grouping", "groups", "had", "has", "have", "having", "he", "her", "here", "herself", 
    "high", "higher", "highest", "him", "himself", "his", "how", "however", "i", "if", "im", "important", 
    "in", "interest", "interested", "interesting", "interests", "into", "is", "it", "its", "itself", 
    "just", "keep", "keeps", "kind", "knew", "know", "known", "knows", "large", "largely", "last", 
    "later", "latest", "least", "less", "let", "lets", "like", "likely", "long", "longer", "longest", 
    "made", "make", "making", "man", "many", "may", "me", "member", "members", "men", "might", "more", 
    "most", "mostly", "mr", "mrs", "much", "must", "my", "myself", "necessary", "need", "needed", 
    "needing", "needs", "never", "new", "newer", "newest", "next", "no", "nobody", "non", "noone", 
    "nor", "not", "nothing", "now", "nowhere", "number", "numbers", "of", "off", "often", "old", 
    "older", "oldest", "on", "once", "one", "only", "open", "opened", "opening", "opens", "or", 
    "order", "ordered", "ordering", "orders", "other", "others", "our", "ours", "ourselves", "out", 
    "over", "own", "part", "parted", "parting", "parts", "per", "perhaps", "place", "places", "point", 
    "pointed", "pointing", "points", "possible", "present", "presented", "presenting", "presents", 
    "problem", "problems", "put", "puts", "quite", "rather", "really", "right", "room", "rooms", 
    "s", "said", "same", "saw", "say", "says", "second", "seconds", "see", "seem", "seemed", "seeming", 
    "seems", "sees", "several", "shall", "she", "should", "show", "showed", "showing", "shows", "side", 
    "sides", "since", "small", "smaller", "smallest", "so", "some", "somebody", "someone", "something", 
    "somewhere", "state", "states", "still", "such", "sure", "t", "take", "taken", "than", "that", 
    "the", "their", "theirs", "them", "themselves", "then", "there", "therefore", "these", "they", 
    "thing", "things", "think", "thinks", "this", "those", "though", "thought", "thoughts", "three", 
    "through", "thus", "to", "today", "together", "too", "took", "toward", "turn", "turned", "turning", 
    "turns", "two", "under", "until", "up", "upon", "us", "use", "used", "uses", "very", "want", 
    "wanted", "wanting", "wants", "was", "way", "ways", "we", "well", "wells", "went", "were", "what", 
    "when", "where", "whether", "which", "while", "who", "whole", "whom", "whose", "why", "will", 
    "with", "within", "without", "work", "worked", "working", "works", "would", "year", "years", 
    "yet", "you", "young", "younger", "youngest", "your", "yours", "yourself", "yourselves"
}


class DualRetriever(BaseRetriever):
    """
    Base class for dual retrievers that extract top tokens from documents.
    """
    
    def __init__(self, dataset_name: str, base_retriever: BaseRetriever, 
                 max_tokens: int = 5, max_docs: int = 3, **kwargs):
        """
        Initialize dual retriever.
        
        Args:
            dataset_name: Name of the dataset
            base_retriever: Underlying retriever to use
            max_tokens: Maximum number of tokens to select (i parameter)
            max_docs: Maximum number of documents to extract tokens from (j parameter)
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        self.base_retriever = base_retriever
        self.max_tokens = max_tokens
        self.max_docs = max_docs
        
        # Initialize cross-encoder for token extraction
        self.cross_encoder = CrossEncoderEvaluator()
        
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about this retriever."""
        return {
            "name": self.__class__.__name__,
            "dataset": self.dataset_name,
            "max_tokens": self.max_tokens,
            "max_docs": self.max_docs,
            "base_retriever": self.base_retriever.__class__.__name__ if self.base_retriever else None
        }
        
    def _extract_top_tokens_from_results(self, query: str, results: List[Dict[str, Any]]) -> List[str]:
        """
        Extract top important tokens from the results using cross-encoder attention.
        
        Args:
            query: Original query
            results: List of retrieval results
            
        Returns:
            List of important tokens
        """
        if not results:
            return []
            
        # Extract tokens from top-N documents
        global_token_scores = {}
        
        for rank, result in enumerate(results[:self.max_docs], 1):
            try:
                # Score query-document pair with cross-encoder to get token importance
                text = result.get('text', '')
                if not text:
                    continue
                    
                # Get token importance using MiniLM cross-encoder
                if not self.cross_encoder.minilm_encoder:
                    continue
                token_data = self.cross_encoder.minilm_encoder.compute_token_importances_for_passage(
                    query=query,
                    passage=text
                )
                
                if not token_data or 'tokens_text' not in token_data:
                    continue
                    
                tokens_text = token_data.get('tokens_text', [])
                importances_text = token_data.get('importances_text', [])
                
                if not tokens_text or not importances_text:
                    continue
                
                # Inverse rank weighting: higher rank gets higher weight
                doc_weight = 1.0 / rank
                
                # Aggregate token scores across documents
                for token, importance in zip(tokens_text, importances_text):
                    # Filter tokens
                    if (len(token) > 1 and  # Skip single characters
                        not token.startswith('[') and  # Skip special tokens
                        token.lower() not in query.lower() and  # Skip tokens already in query
                        token.lower() not in STOPWORDS and  # Skip stopwords
                        importance > 0.1):  # Importance threshold
                        
                        weighted_score = importance * doc_weight
                        if token in global_token_scores:
                            global_token_scores[token] += weighted_score
                        else:
                            global_token_scores[token] = weighted_score
                            
            except Exception as e:
                logger.warning(f"Failed to extract tokens from result {rank}: {e}")
                continue
        
        # Sort tokens by aggregated score and select top tokens
        if not global_token_scores:
            return []
            
        sorted_tokens = sorted(global_token_scores.items(), key=lambda x: x[1], reverse=True)
        selected_tokens = [token for token, _ in sorted_tokens[:self.max_tokens]]
        
        logger.debug(f"Selected {len(selected_tokens)} tokens from {len(results)} documents: {selected_tokens}")
        logger.debug(f"All candidate tokens (top 20): {[token for token, _ in sorted_tokens[:20]]}")
        return selected_tokens
    
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Perform dual retrieval: extract tokens from initial results and re-search.
        
        Args:
            query: Search query
            top_k: Number of results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of retrieval results
        """
        # First, get initial results
        initial_results = self.base_retriever.search(query, top_k=max(self.max_docs, 10), **kwargs)
        
        if not initial_results:
            return []
        
        # Extract important tokens
        important_tokens = self._extract_top_tokens_from_results(query, initial_results)
        
        if not important_tokens:
            # If no tokens extracted, return original results
            return initial_results[:top_k]
        
        # Create enhanced query with important tokens
        enhanced_query = f"{query} {' '.join(important_tokens)}"
        logger.debug(f"Enhanced query: '{query}' -> '{enhanced_query}'")
        
        # Perform second retrieval with enhanced query
        final_results = self.base_retriever.search(enhanced_query, top_k=top_k, **kwargs)
        
        # Add metadata about the enhancement
        for result in final_results:
            result['dual_enhanced'] = True
            result['added_tokens'] = important_tokens
            result['original_query'] = query
            result['enhanced_query'] = enhanced_query
            
        return final_results


class DualBM25Retriever(DualRetriever):
    """
    Dual BM25 retriever that extracts tokens from initial BM25 results.
    """
    
    def __init__(self, dataset_name: str, max_tokens: int = 5, max_docs: int = 3, **kwargs):
        base_retriever = BM25Retriever(dataset_name, **kwargs)
        super().__init__(dataset_name, base_retriever, max_tokens, max_docs, **kwargs)


class DualSemanticIVFPQRetriever(DualRetriever):
    """
    Dual Semantic IVFPQ retriever that extracts tokens from initial semantic results.
    """
    
    def __init__(self, dataset_name: str, max_tokens: int = 5, max_docs: int = 3, **kwargs):
        base_retriever = SemanticRetriever(dataset_name, index_type="IVFPQ", **kwargs)
        super().__init__(dataset_name, base_retriever, max_tokens, max_docs, **kwargs)


class DualBM25RerankedRetriever(DualRetriever):
    """
    Dual BM25 reranked retriever that extracts tokens from initial reranked results.
    """
    
    def __init__(self, dataset_name: str, max_tokens: int = 5, max_docs: int = 3, **kwargs):
        bm25_base = BM25Retriever(dataset_name, **kwargs)
        base_retriever = RerankedRetriever(base_retriever=bm25_base, **kwargs)
        super().__init__(dataset_name, base_retriever, max_tokens, max_docs, **kwargs)


class DualSemanticIVFPQRerankedRetriever(DualRetriever):
    """
    Dual Semantic IVFPQ reranked retriever that extracts tokens from initial reranked results.
    """
    
    def __init__(self, dataset_name: str, max_tokens: int = 5, max_docs: int = 3, **kwargs):
        semantic_base = SemanticRetriever(dataset_name, index_type="IVFPQ", **kwargs)
        base_retriever = RerankedRetriever(base_retriever=semantic_base, **kwargs)
        super().__init__(dataset_name, base_retriever, max_tokens, max_docs, **kwargs)


class SemanticEnrichedBM25Retriever(BaseRetriever):
    """
    Sequential semantic-enriched BM25 retriever:
    1. Perform semantic IVFPQ retrieval
    2. Take top i tokens from j documents from the reranked result set
    3. Append them to BM25 and run BM25 (without reranking)
    """
    
    def __init__(self, dataset_name: str, max_tokens: int = 5, max_docs: int = 3, **kwargs):
        """
        Initialize semantic-enriched BM25 retriever.
        
        Args:
            dataset_name: Name of the dataset
            max_tokens: Maximum number of tokens to select (i parameter)
            max_docs: Maximum number of documents to extract tokens from (j parameter)
            **kwargs: Additional configuration
        """
        super().__init__(dataset_name, **kwargs)
        self.max_tokens = max_tokens
        self.max_docs = max_docs
        
        # Initialize retrievers
        self.semantic_retriever = SemanticRetriever(dataset_name, index_type="IVFPQ", **kwargs)
        self.reranked_semantic = RerankedRetriever(base_retriever=self.semantic_retriever, **kwargs)
        self.bm25_retriever = BM25Retriever(dataset_name, **kwargs)
        
        # Initialize cross-encoder for token extraction
        self.cross_encoder = CrossEncoderEvaluator()
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about this retriever."""
        return {
            "name": self.__class__.__name__,
            "dataset": self.dataset_name,
            "max_tokens": self.max_tokens,
            "max_docs": self.max_docs,
            "components": ["SemanticRetriever", "RerankedRetriever", "BM25Retriever"]
        }
    
    def _extract_top_tokens_from_results(self, query: str, results: List[Dict[str, Any]]) -> List[str]:
        """
        Extract top important tokens from the results using cross-encoder attention.
        Same logic as DualRetriever.
        """
        if not results:
            return []
            
        # Extract tokens from top-N documents
        global_token_scores = {}
        
        for rank, result in enumerate(results[:self.max_docs], 1):
            try:
                # Score query-document pair with cross-encoder to get token importance
                text = result.get('text', '')
                if not text:
                    continue
                    
                # Get token importance using MiniLM cross-encoder
                if not self.cross_encoder.minilm_encoder:
                    continue
                token_data = self.cross_encoder.minilm_encoder.compute_token_importances_for_passage(
                    query=query,
                    passage=text
                )
                
                if not token_data or 'tokens_text' not in token_data:
                    continue
                    
                tokens_text = token_data.get('tokens_text', [])
                importances_text = token_data.get('importances_text', [])
                
                if not tokens_text or not importances_text:
                    continue
                
                # Inverse rank weighting: higher rank gets higher weight
                doc_weight = 1.0 / rank
                
                # Aggregate token scores across documents
                for token, importance in zip(tokens_text, importances_text):
                    # Filter tokens
                    if (len(token) > 1 and  # Skip single characters
                        not token.startswith('[') and  # Skip special tokens
                        token.lower() not in query.lower() and  # Skip tokens already in query
                        token.lower() not in STOPWORDS and  # Skip stopwords
                        importance > 0.1):  # Importance threshold
                        
                        weighted_score = importance * doc_weight
                        if token in global_token_scores:
                            global_token_scores[token] += weighted_score
                        else:
                            global_token_scores[token] = weighted_score
                            
            except Exception as e:
                logger.warning(f"Failed to extract tokens from result {rank}: {e}")
                continue
        
        # Sort tokens by aggregated score and select top tokens
        if not global_token_scores:
            return []
            
        sorted_tokens = sorted(global_token_scores.items(), key=lambda x: x[1], reverse=True)
        selected_tokens = [token for token, _ in sorted_tokens[:self.max_tokens]]
        
        logger.debug(f"Selected {len(selected_tokens)} tokens from {len(results)} documents: {selected_tokens}")
        logger.debug(f"All candidate tokens (top 20): {[token for token, _ in sorted_tokens[:20]]}")
        return selected_tokens
    
    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Perform semantic-enriched BM25 retrieval.
        
        Args:
            query: Search query
            top_k: Number of results to return
            **kwargs: Additional search parameters
            
        Returns:
            List of retrieval results
        """
        # Step 1: Perform semantic IVFPQ retrieval with reranking
        semantic_results = self.reranked_semantic.search(query, top_k=max(self.max_docs, 10), **kwargs)
        
        if not semantic_results:
            # Fallback to BM25 if semantic retrieval fails
            return self.bm25_retriever.search(query, top_k=top_k, **kwargs)
        
        # Step 2: Extract important tokens from semantic results
        important_tokens = self._extract_top_tokens_from_results(query, semantic_results)
        
        # Step 3: Create enhanced query with important tokens
        if important_tokens:
            enhanced_query = f"{query} {' '.join(important_tokens)}"
            logger.debug(f"Semantic-enriched query: '{query}' -> '{enhanced_query}'")
        else:
            enhanced_query = query
            logger.debug(f"No tokens extracted, using original query: '{query}'")
        
        # Step 4: Perform BM25 retrieval with enhanced query (no reranking)
        final_results = self.bm25_retriever.search(enhanced_query, top_k=top_k, **kwargs)
        
        # Add metadata about the enhancement
        for result in final_results:
            result['semantic_enriched'] = True
            result['semantic_tokens'] = important_tokens
            result['original_query'] = query
            result['enriched_query'] = enhanced_query
            
        return final_results