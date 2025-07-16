"""
Chunk Metadata Management
Handles metadata creation, tracking, and statistics for text chunks.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class ChunkInfo:
    """Information about a single chunk"""
    text: str
    doc_id: str
    chunk_id: str
    start_word: int
    end_word: int
    num_words: int
    is_chunked: bool
    chunk_index: int
    total_chunks: int
    original_title: str = ""
    original_text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format"""
        return {
            "text": self.text,
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "start_word": self.start_word,
            "end_word": self.end_word,
            "num_words": self.num_words,
            "is_chunked": self.is_chunked,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "original_title": self.original_title,
            "original_text": self.original_text,
            **self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ChunkInfo':
        """Create from dictionary"""
        # Extract known fields
        known_fields = {
            'text', 'doc_id', 'chunk_id', 'start_word', 'end_word', 
            'num_words', 'is_chunked', 'chunk_index', 'total_chunks',
            'original_title', 'original_text'
        }
        
        chunk_data = {k: v for k, v in data.items() if k in known_fields}
        metadata = {k: v for k, v in data.items() if k not in known_fields}
        
        return cls(metadata=metadata, **chunk_data)


class ChunkMetadataManager:
    """Manages metadata for chunks"""
    
    def __init__(self, include_timestamps: bool = False):
        """
        Initialize chunk metadata manager.
        
        Args:
            include_timestamps: Whether to include creation timestamps
        """
        self.include_timestamps = include_timestamps
        self.chunk_counter = 0
        
        logger.debug(f"ChunkMetadataManager initialized: timestamps={include_timestamps}")
    
    def create_chunk_info(self, 
                         text: str,
                         doc_id: str,
                         start_word: int,
                         end_word: int,
                         num_words: int,
                         is_chunked: bool,
                         chunk_index: int,
                         total_chunks: int,
                         original_title: str = "",
                         original_text: str = "",
                         additional_metadata: Dict[str, Any] = None) -> ChunkInfo:
        """
        Create chunk information with metadata.
        
        Args:
            text: Chunk text
            doc_id: Document ID
            start_word: Start word index
            end_word: End word index
            num_words: Number of words in chunk
            is_chunked: Whether document was chunked
            chunk_index: Index of this chunk
            total_chunks: Total number of chunks
            original_title: Original document title
            original_text: Original document text
            additional_metadata: Additional metadata
            
        Returns:
            ChunkInfo object
        """
        # Generate chunk ID
        if is_chunked and total_chunks > 1:
            chunk_id = f"{doc_id}_chunk_{chunk_index}"
        else:
            chunk_id = doc_id  # Use doc_id for single chunks
        
        # Create base metadata
        metadata = additional_metadata or {}
        
        if self.include_timestamps:
            metadata["created_at"] = datetime.now().isoformat()
        
        # Add internal tracking
        self.chunk_counter += 1
        metadata["internal_id"] = self.chunk_counter
        
        return ChunkInfo(
            text=text,
            doc_id=doc_id,
            chunk_id=chunk_id,
            start_word=start_word,
            end_word=end_word,
            num_words=num_words,
            is_chunked=is_chunked,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            original_title=original_title,
            original_text=original_text,
            metadata=metadata
        )
    
    def create_single_chunk(self, 
                           text: str,
                           doc_id: str,
                           num_words: int,
                           original_title: str = "",
                           original_text: str = "",
                           additional_metadata: Dict[str, Any] = None) -> ChunkInfo:
        """
        Create metadata for a single chunk (document not split).
        
        Args:
            text: Chunk text
            doc_id: Document ID
            num_words: Number of words
            original_title: Original document title
            original_text: Original document text
            additional_metadata: Additional metadata
            
        Returns:
            ChunkInfo object
        """
        return self.create_chunk_info(
            text=text,
            doc_id=doc_id,
            start_word=0,
            end_word=num_words,
            num_words=num_words,
            is_chunked=False,
            chunk_index=0,
            total_chunks=1,
            original_title=original_title,
            original_text=original_text,
            additional_metadata=additional_metadata
        )
    
    def update_chunk_metadata(self, chunk_info: ChunkInfo, updates: Dict[str, Any]):
        """
        Update chunk metadata.
        
        Args:
            chunk_info: Chunk to update
            updates: Updates to apply
        """
        chunk_info.metadata.update(updates)
        
        if self.include_timestamps:
            chunk_info.metadata["updated_at"] = datetime.now().isoformat()
    
    def get_chunk_summary(self, chunk_info: ChunkInfo) -> Dict[str, Any]:
        """
        Get summary information for a chunk.
        
        Args:
            chunk_info: Chunk to summarize
            
        Returns:
            Summary dictionary
        """
        return {
            "chunk_id": chunk_info.chunk_id,
            "doc_id": chunk_info.doc_id,
            "num_words": chunk_info.num_words,
            "is_chunked": chunk_info.is_chunked,
            "chunk_index": chunk_info.chunk_index,
            "total_chunks": chunk_info.total_chunks,
            "text_preview": chunk_info.text[:100] + "..." if len(chunk_info.text) > 100 else chunk_info.text
        }


class ChunkingStatistics:
    """Calculates and manages chunking statistics"""
    
    def __init__(self):
        """Initialize chunking statistics"""
        self.reset()
    
    def reset(self):
        """Reset all statistics"""
        self.total_chunks = 0
        self.chunked_documents = set()
        self.non_chunked_documents = set()
        self.chunk_sizes = []
        self.document_stats = {}
        
        logger.debug("ChunkingStatistics reset")
    
    def add_chunk(self, chunk_info: ChunkInfo):
        """
        Add a chunk to statistics.
        
        Args:
            chunk_info: Chunk information
        """
        self.total_chunks += 1
        self.chunk_sizes.append(chunk_info.num_words)
        
        # Track document-level statistics
        doc_id = chunk_info.doc_id
        if doc_id not in self.document_stats:
            self.document_stats[doc_id] = {
                "total_chunks": 0,
                "is_chunked": chunk_info.is_chunked,
                "total_words": 0,
                "original_title": chunk_info.original_title,
                "original_text_length": len(chunk_info.original_text)
            }
        
        self.document_stats[doc_id]["total_chunks"] += 1
        self.document_stats[doc_id]["total_words"] += chunk_info.num_words
        
        # Track chunked vs non-chunked
        if chunk_info.is_chunked:
            self.chunked_documents.add(doc_id)
        else:
            self.non_chunked_documents.add(doc_id)
    
    def add_chunks(self, chunks: List[ChunkInfo]):
        """
        Add multiple chunks to statistics.
        
        Args:
            chunks: List of chunk information
        """
        for chunk in chunks:
            self.add_chunk(chunk)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive chunking statistics.
        
        Returns:
            Dictionary with statistics
        """
        if not self.chunk_sizes:
            return {
                "num_chunks": 0,
                "num_documents": 0,
                "chunked_documents": 0,
                "non_chunked_documents": 0,
                "chunking_rate": 0.0
            }
        
        unique_docs = len(self.document_stats)
        chunked_docs = len(self.chunked_documents)
        non_chunked_docs = len(self.non_chunked_documents)
        
        return {
            "num_chunks": self.total_chunks,
            "num_documents": unique_docs,
            "chunked_documents": chunked_docs,
            "non_chunked_documents": non_chunked_docs,
            "chunked_vs_total": f"{chunked_docs}/{unique_docs}",
            "chunking_rate": (chunked_docs / unique_docs * 100) if unique_docs > 0 else 0.0,
            "avg_chunk_size": sum(self.chunk_sizes) / len(self.chunk_sizes),
            "min_chunk_size": min(self.chunk_sizes),
            "max_chunk_size": max(self.chunk_sizes),
            "total_words": sum(self.chunk_sizes),
            "avg_chunks_per_document": self.total_chunks / unique_docs if unique_docs > 0 else 0.0
        }
    
    def get_document_statistics(self) -> Dict[str, Dict[str, Any]]:
        """
        Get per-document statistics.
        
        Returns:
            Dictionary with per-document statistics
        """
        return self.document_stats.copy()
    
    def get_chunking_distribution(self) -> Dict[str, int]:
        """
        Get distribution of chunk counts per document.
        
        Returns:
            Dictionary with chunk count distribution
        """
        distribution = {}
        
        for doc_stats in self.document_stats.values():
            chunk_count = doc_stats["total_chunks"]
            distribution[str(chunk_count)] = distribution.get(str(chunk_count), 0) + 1
        
        return distribution
    
    def get_size_distribution(self, bins: int = 10) -> Dict[str, int]:
        """
        Get distribution of chunk sizes.
        
        Args:
            bins: Number of bins for the distribution
            
        Returns:
            Dictionary with size distribution
        """
        if not self.chunk_sizes:
            return {}
        
        min_size = min(self.chunk_sizes)
        max_size = max(self.chunk_sizes)
        
        if min_size == max_size:
            return {str(min_size): len(self.chunk_sizes)}
        
        bin_size = (max_size - min_size) / bins
        distribution = {}
        
        for size in self.chunk_sizes:
            bin_index = min(int((size - min_size) / bin_size), bins - 1)
            bin_start = min_size + bin_index * bin_size
            bin_end = min_size + (bin_index + 1) * bin_size
            bin_label = f"{int(bin_start)}-{int(bin_end)}"
            
            distribution[bin_label] = distribution.get(bin_label, 0) + 1
        
        return distribution


class ChunkingReport:
    """Generates detailed reports about chunking operations"""
    
    def __init__(self, statistics: ChunkingStatistics):
        """
        Initialize chunking report.
        
        Args:
            statistics: Chunking statistics object
        """
        self.statistics = statistics
    
    def generate_summary_report(self) -> Dict[str, Any]:
        """
        Generate a summary report.
        
        Returns:
            Summary report dictionary
        """
        stats = self.statistics.get_statistics()
        
        return {
            "summary": {
                "total_chunks": stats["num_chunks"],
                "total_documents": stats["num_documents"],
                "chunking_efficiency": f"{stats['chunking_rate']:.1f}%",
                "avg_chunk_size": f"{stats['avg_chunk_size']:.1f} words",
                "total_words_processed": stats["total_words"]
            },
            "chunking_breakdown": {
                "chunked_documents": stats["chunked_documents"],
                "non_chunked_documents": stats["non_chunked_documents"],
                "chunked_vs_total": stats["chunked_vs_total"]
            },
            "size_analysis": {
                "min_chunk_size": stats["min_chunk_size"],
                "max_chunk_size": stats["max_chunk_size"],
                "avg_chunk_size": stats["avg_chunk_size"],
                "avg_chunks_per_document": f"{stats['avg_chunks_per_document']:.1f}"
            }
        }
    
    def generate_detailed_report(self) -> Dict[str, Any]:
        """
        Generate a detailed report.
        
        Returns:
            Detailed report dictionary
        """
        summary = self.generate_summary_report()
        
        return {
            **summary,
            "distributions": {
                "chunk_count_distribution": self.statistics.get_chunking_distribution(),
                "size_distribution": self.statistics.get_size_distribution()
            },
            "document_details": self.statistics.get_document_statistics()
        }
    
    def print_report(self, detailed: bool = False):
        """
        Print a formatted report.
        
        Args:
            detailed: Whether to print detailed report
        """
        if detailed:
            report = self.generate_detailed_report()
        else:
            report = self.generate_summary_report()
        
        print("\n" + "="*50)
        print("CHUNKING REPORT")
        print("="*50)
        
        # Summary
        summary = report["summary"]
        print(f"Total chunks: {summary['total_chunks']}")
        print(f"Total documents: {summary['total_documents']}")
        print(f"Chunking efficiency: {summary['chunking_efficiency']}")
        print(f"Average chunk size: {summary['avg_chunk_size']}")
        print(f"Total words processed: {summary['total_words_processed']}")
        
        # Breakdown
        breakdown = report["chunking_breakdown"]
        print(f"\nChunking breakdown:")
        print(f"  Chunked documents: {breakdown['chunked_documents']}")
        print(f"  Non-chunked documents: {breakdown['non_chunked_documents']}")
        print(f"  Ratio: {breakdown['chunked_vs_total']}")
        
        # Size analysis
        size_analysis = report["size_analysis"]
        print(f"\nSize analysis:")
        print(f"  Min chunk size: {size_analysis['min_chunk_size']}")
        print(f"  Max chunk size: {size_analysis['max_chunk_size']}")
        print(f"  Average chunk size: {size_analysis['avg_chunk_size']}")
        print(f"  Average chunks per document: {size_analysis['avg_chunks_per_document']}")
        
        if detailed and "distributions" in report:
            distributions = report["distributions"]
            
            print(f"\nChunk count distribution:")
            for count, docs in distributions["chunk_count_distribution"].items():
                print(f"  {count} chunks: {docs} documents")
            
            print(f"\nSize distribution:")
            for size_range, count in distributions["size_distribution"].items():
                print(f"  {size_range} words: {count} chunks")
        
        print("="*50)


class ChunkMetadataFactory:
    """Factory for creating chunk metadata components"""
    
    @staticmethod
    def create_metadata_manager(include_timestamps: bool = False) -> ChunkMetadataManager:
        """Create chunk metadata manager"""
        return ChunkMetadataManager(include_timestamps)
    
    @staticmethod
    def create_statistics() -> ChunkingStatistics:
        """Create chunking statistics"""
        return ChunkingStatistics()
    
    @staticmethod
    def create_report(statistics: ChunkingStatistics) -> ChunkingReport:
        """Create chunking report"""
        return ChunkingReport(statistics)