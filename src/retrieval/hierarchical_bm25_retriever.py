"""
Hierarchical BM25 Retriever
Wrapper for the external lexical search system.
"""

import logging
import subprocess
from typing import List, Dict, Any
import json

from .base import BaseRetriever
from ..config import RETRIEVAL_CONFIG, PROJECT_ROOT
from ..utils import load_data

logger = logging.getLogger(__name__)


class HierarchicalBM25Retriever(BaseRetriever):
    """
    A wrapper for the hierarchical BM25 search system located in the 'lexical' directory.
    This retriever calls the compiled Rust binaries to perform search.
    """

    def __init__(self, dataset_name: str, **kwargs):
        """
        Initialize the HierarchicalBM25Retriever.

        Args:
            dataset_name: The name of the dataset to search.
            **kwargs: Additional configuration options.
        """
        super().__init__(dataset_name, **kwargs)
        self.lexical_dir = PROJECT_ROOT / "lexical"
        self.hbm25_dir = self.lexical_dir / "hbm25"
        self.search_binary_path = self.hbm25_dir / "target" / "release" / "tantivy_ops"
        self.index_dir = self.lexical_dir / "hbm25" / "indexes" / self.dataset_name
        self.root_index_path = self.index_dir / "root_index"
        self.leaf_index_prefix = str(self.index_dir / "leaf")
        
        # Load mappings and chunk data
        self.metadata = self._load_metadata()
        self.num_clusters = self.metadata['num_clusters']
        self.id_to_chunk_map = self._load_mapping()
        self.chunks_data = self._load_chunks_data()

        if not self.search_binary_path.exists():
            raise FileNotFoundError(
                f"Search binary not found at {self.search_binary_path}. "
                "Please compile the Rust crates in 'lexical/hbm25' first using 'cargo build --release'."
            )

    def _load_metadata(self) -> Dict[str, Any]:
        """Loads the metadata file containing num_clusters."""
        metadata_path = self.index_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found for dataset {self.dataset_name} at {metadata_path}")
        with open(metadata_path, "r") as f:
            return json.load(f)

    def _load_mapping(self) -> Dict[int, Dict[str, str]]:
        """Loads the mapping from internal integer ID to chunk/doc IDs."""
        mapping_path = self.index_dir / "id_mapping.pkl"
        if not mapping_path.exists():
            raise FileNotFoundError(f"ID mapping not found for dataset {self.dataset_name} at {mapping_path}")
        return load_data(mapping_path)

    def _load_chunks_data(self) -> Dict[str, str]:
        """Loads the chunk text data."""
        chunks_path = PROJECT_ROOT / "results" / self.dataset_name / "chunks.pkl"
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks data not found for dataset {self.dataset_name} at {chunks_path}")
        
        chunks_list = load_data(chunks_path)
        return {chunk['chunk_id']: chunk['text'] for chunk in chunks_list}

    def search(self, query: str, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
        Performs a search by calling the external hierarchical BM25 binary.

        Args:
            query: The search query string.
            top_k: The number of results to return.
            **kwargs: Additional search parameters.

        Returns:
            A list of search result dictionaries.
        """
        logger.info(f"Hierarchical BM25 search for: '{query}'")

        command = [
            str(self.search_binary_path),
            "search",
            str(self.root_index_path),
            self.leaf_index_prefix,
            str(self.num_clusters),
            *query.split()
        ]

        try:
            result = subprocess.run(
                command, 
                capture_output=True, 
                text=True, 
                check=True,
                cwd=self.hbm25_dir
            )
            parsed_results = self._parse_binary_output(result.stdout)
            formatted_results = self._format_results(
                parsed_results,
                normalize_scores=False,
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            return formatted_results[:top_k]
        except subprocess.CalledProcessError as e:
            logger.error(f"Error executing search binary: {e}")
            logger.error(f"Stderr: {e.stderr}")
            return []
        except FileNotFoundError:
            logger.error(f"Search binary not found at {self.search_binary_path}")
            return []

    def _parse_binary_output(self, output: str) -> List[Dict[str, Any]]:
        """
        Parses the stdout from the search binary.

        Args:
            output: The string output from the binary.

        Returns:
            A list of parsed result dictionaries.
        """
        # Placeholder for parsing logic
        # Assumes output is lines of "doc_id score"
        parsed = []
        for line in output.strip().split('\n'):
            parts = line.split()
            if len(parts) == 2:
                try:
                    internal_id = int(parts[0])
                    score = float(parts[1])
                    if internal_id in self.id_to_chunk_map:
                        chunk_info = self.id_to_chunk_map[internal_id]
                        parsed.append({
                            "chunk_id": chunk_info['chunk_id'],
                            "doc_id": chunk_info['doc_id'],
                            "score": score,
                            "text": self.chunks_data.get(chunk_info['chunk_id'], "")
                        })
                except (ValueError, KeyError) as e:
                    logger.warning(f"Could not parse line '{line}': {e}")
        return parsed

    def get_retriever_info(self) -> Dict[str, Any]:
        return {
            "retriever_type": "HierarchicalBM25",
            "dataset_name": self.dataset_name,
            "index_type": "Hierarchical Tantivy Index",
            "backend": "Rust (lexical directory)",
        } 