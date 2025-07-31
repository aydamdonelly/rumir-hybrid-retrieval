"""
Text Truncator - BEIR Best Practice Implementation
Simple 512 token truncation following BEIR standards.
"""

import logging
from typing import Dict, List, Any

from ..config import get_config
from .token_estimator import SimpleTokenEstimator

logger = logging.getLogger(__name__)


class TextTruncator:    
    def __init__(self, max_tokens: int = 512):
        self.max_tokens = max_tokens
        self.token_estimator = SimpleTokenEstimator()
        
        # Statistics tracking
        self.stats = {
            'total_documents': 0,
            'documents_truncated': 0,
            'empty_documents': 0
        }
        
        logger.info(f"TextTruncator initialized:")
        logger.info(f"  Max tokens: {self.max_tokens} (BEIR standard)")
        logger.info(f"  Using simple token estimation")
    
    def truncate_text(self, text: str, doc_id: str = None) -> Dict[str, Any]:
        if not text or not text.strip():
            logger.debug(f"Empty text for document: {doc_id}")
            self.stats['empty_documents'] += 1
            return None
        
        self.stats['total_documents'] += 1
        
        # Estimate tokens
        estimated_tokens = self.token_estimator.estimate_tokens(text)
        
        if estimated_tokens > self.max_tokens:
            words = text.split()
            target_words = int(self.max_tokens / self.token_estimator.tokens_per_word * 0.95)  # 95% safety margin
            
            if len(words) > target_words:
                text = ' '.join(words[:target_words])
                self.stats['documents_truncated'] += 1
                logger.debug(f"Document {doc_id} truncated from {len(words)} to {target_words} words")
        
        processed_text = text.strip()
        document = {
            'doc_id': doc_id,
            'text': processed_text,
            'estimated_tokens': self.token_estimator.estimate_tokens(processed_text),
            'was_truncated': estimated_tokens > self.max_tokens,
            'num_words': len(processed_text.split())
        }
        
        return document
    
    def truncate_corpus(self, corpus: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:

        all_documents = []
        
        logger.info(f"Processing corpus with {len(corpus)} documents (BEIR standard: 512 token limit)")
        
        for doc_id, doc_data in corpus.items():
            # Combine title and text (BEIR standard approach)
            text_parts = []
            if 'title' in doc_data and doc_data['title']:
                text_parts.append(doc_data['title'])
            if 'text' in doc_data and doc_data['text']:
                text_parts.append(doc_data['text'])
            
            if not text_parts:
                logger.debug(f"No text found for document {doc_id}")
                self.stats['empty_documents'] += 1
                continue
                
            text = ' '.join(text_parts)
            document = self.truncate_text(text, doc_id)
            
            if document is not None:
                # Add metadata from original document
                document.update({
                    'title': doc_data.get('title', ''),
                    'metadata': doc_data.get('metadata', {})
                })
                all_documents.append(document)
        
        logger.info(f"Processing complete: {len(all_documents)} documents processed")
        self._log_processing_stats()
        
        return all_documents
    
    def get_truncation_stats(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:

        truncated_docs = len([d for d in documents if d.get('was_truncated', False)])
        total_docs = len(documents)
        
        return {
            'total_documents': total_docs,
            'documents_truncated': truncated_docs,
            'documents_preserved': total_docs - truncated_docs,
            'truncated_vs_total': f"{truncated_docs}/{total_docs}",
            'truncation_rate': (truncated_docs / total_docs * 100) if total_docs > 0 else 0
        }
    
    def _log_processing_stats(self):
        """Log processing statistics."""
        total_docs = self.stats['total_documents']
        if total_docs == 0:
            return
            
        truncation_rate = (self.stats['documents_truncated'] / total_docs) * 100
        
        logger.info("BEIR Processing Statistics:")
        logger.info(f"  Total documents: {total_docs}")
        logger.info(f"  Documents truncated: {self.stats['documents_truncated']} ({truncation_rate:.1f}%)")
        logger.info(f"  Documents preserved: {total_docs - self.stats['documents_truncated']} ({100-truncation_rate:.1f}%)")
        logger.info(f"  Empty documents skipped: {self.stats['empty_documents']}")