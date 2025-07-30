#!/usr/bin/env python3
"""
Token Processing Utilities for Query Expansion
"""
import logging
from typing import List, Dict, Any
from nltk.stem.snowball import SnowballStemmer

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


def _extract_and_stem_tokens(
    query: str, 
    results: List[Dict[str, Any]], 
    cross_encoder: Any,
    max_docs: int, 
    max_tokens: int,
    use_minilm: bool,
    use_bge: bool
) -> List[str]:
    """
    Extracts, cleans, stems, and deduplicates important tokens from results.
    """
    if not results:
        return []
    
    # Initialize stemmer
    stemmer = SnowballStemmer("english")
    
    global_token_scores = {}
    
    for rank, result in enumerate(results[:max_docs], 1):
        try:
            text = result.get('text', '')
            if not text:
                continue
                
            # Get token importance using the chosen cross-encoder
            encoder = None
            if use_minilm and cross_encoder.minilm_encoder:
                encoder = cross_encoder.minilm_encoder
            elif use_bge and cross_encoder.bge_encoder:
                encoder = cross_encoder.bge_encoder
            
            if not encoder:
                logger.warning(f"No encoder available for token extraction")
                continue
                
            token_data = encoder.compute_token_importances_for_passage(
                query=query,
                passage=text
            )
            
            if not token_data or 'tokens_text' not in token_data:
                logger.warning(f"Token extraction failed or returned empty data")
                continue
                
            tokens_text = token_data.get('tokens_text', [])
            importances_text = token_data.get('importances_text', [])
            
            if not tokens_text or not importances_text:
                continue
            
            doc_weight = 1.0 / rank
            
            for token, importance in zip(tokens_text, importances_text):
                # Filter tokens
                if (len(token) > 1 and
                    token.lower() not in query.lower() and
                    token.lower() not in STOPWORDS and
                    importance > 0.1):
                    
                    stemmed_token = stemmer.stem(token)
                    
                    if len(stemmed_token) > 1:
                        weighted_score = importance * doc_weight
                        if stemmed_token in global_token_scores:
                            global_token_scores[stemmed_token] += weighted_score
                        else:
                            global_token_scores[stemmed_token] = weighted_score
                        
        except Exception as e:
            logger.warning(f"Failed to extract tokens from result {rank}: {e}")
            continue
    
    if not global_token_scores:
        return []
        
    sorted_tokens = sorted(global_token_scores.items(), key=lambda x: x[1], reverse=True)
    
    # Deduplicate and select top tokens
    selected_tokens = []
    seen_tokens = set()
    for token, score in sorted_tokens:
        if token not in seen_tokens and len(selected_tokens) < max_tokens:
            selected_tokens.append(token)
            seen_tokens.add(token)
    
    logger.info(f"Token extraction successful: Selected {len(selected_tokens)} unique stemmed tokens: {selected_tokens}")
    return selected_tokens 