"""
Hierarchical BM25 Retriever
Wrapper for the external lexical search system using the updated architecture.
"""

import logging
import sys
from pathlib import Path
from typing import List, Dict, Any
import json

from .base import BaseRetriever
from ..config import RETRIEVAL_CONFIG, PROJECT_ROOT
from ..utils import load_data

# Add the lexical search wrapper to path
lexical_path = PROJECT_ROOT / "lexical" / "hbm25" / "src"
sys.path.insert(0, str(lexical_path))

try:
    from python_search_wrapper import HierarchicalSearchWrapper
except ImportError as e:
    logging.error(f"Failed to import HierarchicalSearchWrapper: {e}")
    HierarchicalSearchWrapper = None

logger = logging.getLogger(__name__)


class HierarchicalBM25Retriever(BaseRetriever):
    """
    A wrapper for the hierarchical BM25 search system using the updated architecture.
    
    This retriever uses the Python wrapper to interface with the Rust-based
    hierarchical lexical search system, following the meeting guidance.
    """

    def __init__(self, dataset_name: str, **kwargs):
        """
        Initialize the HierarchicalBM25Retriever.

        Args:
            dataset_name: The name of the dataset to search.
            **kwargs: Additional configuration options including:
                - top_k_clusters: Number of clusters to search (default: 40)
                - per_cluster: Results per cluster (default: 10)
                - num_clusters: Total number of clusters (default: 1000)
        """
        super().__init__(dataset_name, **kwargs)
        
        if HierarchicalSearchWrapper is None:
            raise ImportError(
                "HierarchicalSearchWrapper not available. Please check the lexical directory setup."
            )
        
        # Configuration
        self.lexical_dir = PROJECT_ROOT / "lexical"
        self.hbm25_dir = self.lexical_dir / "hbm25"
        self.index_dir = self.hbm25_dir / "indexes" / self.dataset_name
        self.root_index_path = str(self.index_dir / "root_index")
        self.leaf_index_prefix = str(self.index_dir / "tantivy_index_")
        
        # Search parameters from meeting guidance
        self.top_k_clusters = kwargs.get('top_k_clusters', 40)
        self.per_cluster = kwargs.get('per_cluster', 10)
        self.num_clusters = kwargs.get('num_clusters', 1000)
        
        # Load metadata and mappings
        try:
            self.metadata = self._load_metadata()
            self.num_clusters = self.metadata.get('num_clusters', self.num_clusters)
            self.id_to_chunk_map = self._load_mapping()
            self.chunks_data = self._load_chunks_data()
        except FileNotFoundError as e:
            logger.error(f"Index data not found for {dataset_name}: {e}")
            logger.error("Please run the hierarchical indexing process first.")
            raise

        # Initialize the search wrapper
        try:
            self.search_wrapper = HierarchicalSearchWrapper(
                leaf_index_prefix=self.leaf_index_prefix,
                root_index_path=self.root_index_path,
                num_clusters=self.num_clusters
            )
            logger.info(f"Initialized HierarchicalBM25Retriever for {dataset_name}")
        except Exception as e:
            logger.error(f"Failed to initialize search wrapper: {e}")
            raise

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
        Performs hierarchical BM25 search using the Python wrapper.

        Args:
            query: The search query string.
            top_k: The number of results to return.
            **kwargs: Additional search parameters including:
                - top_k_clusters: Override default top K clusters
                - per_cluster: Override default per cluster results

        Returns:
            A list of search result dictionaries in BEIR format.
        """
        logger.info(f"Hierarchical BM25 search for: '{query}'")

        # Override parameters if provided
        search_top_k_clusters = kwargs.get('top_k_clusters', self.top_k_clusters)
        search_per_cluster = kwargs.get('per_cluster', self.per_cluster)

        try:
            # Call the hierarchical search
            raw_results = self.search_wrapper.search(
                query=query,
                top_k_clusters=search_top_k_clusters,
                per_cluster=search_per_cluster,
                total_results=top_k * 2  # Get more results for better filtering
            )
            
            # Convert to BEIR format using the mapping
            formatted_results = self._convert_to_beir_format(raw_results)
            
            # Apply final formatting
            final_results = self._format_results(
                formatted_results,
                normalize_scores=kwargs.get('normalize_scores', False),
                add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
            )
            
            logger.info(f"Retrieved {len(final_results)} results for query: '{query}'")
            return final_results[:top_k]
            
        except Exception as e:
            logger.error(f"Error in hierarchical search: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []

    def _convert_to_beir_format(self, raw_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert raw hierarchical search results to BEIR format.

        Args:
            raw_results: List of results from the search wrapper with 'doc_id' and 'score'

        Returns:
            List of results in BEIR format with chunk and document information
        """
        beir_results = []
        
        for result in raw_results:
            try:
                internal_id = result['doc_id']
                score = result['score']
                
                # Map internal ID to chunk/doc information
                if internal_id in self.id_to_chunk_map:
                    chunk_info = self.id_to_chunk_map[internal_id]
                    chunk_text = self.chunks_data.get(chunk_info['chunk_id'], "")
                    
                    beir_result = {
                        "chunk_id": chunk_info['chunk_id'],
                        "doc_id": chunk_info['doc_id'], 
                        "score": score,
                        "text": chunk_text,
                        "rank": result.get('rank', len(beir_results) + 1),
                        # Add hierarchical search specific metadata
                        "retriever_type": "hierarchical_bm25",
                        "internal_id": internal_id
                    }
                    beir_results.append(beir_result)
                else:
                    logger.warning(f"Internal ID {internal_id} not found in mapping")
                    
            except (KeyError, ValueError) as e:
                logger.warning(f"Could not convert result {result}: {e}")
                
        return beir_results

    def create_root_index(self, terms_per_cluster: int = 200000) -> bool:
        """
        Create the root index from existing leaf indexes.
        
        Args:
            terms_per_cluster: Number of terms per cluster for root index
            
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"Creating root index for {self.dataset_name}")
        
        try:
            success = self.search_wrapper.create_root_index(terms_per_cluster=terms_per_cluster)
            if success:
                logger.info("✅ Root index created successfully")
            else:
                logger.error("❌ Failed to create root index")
            return success
        except Exception as e:
            logger.error(f"Error creating root index: {e}")
            return False

    def get_retriever_info(self) -> Dict[str, Any]:
        return {
            "retriever_type": "HierarchicalBM25",
            "dataset_name": self.dataset_name,
            "index_type": "Hierarchical Tantivy Index with LDA Clustering",
            "backend": "Rust (lexical directory) via Python wrapper",
            "num_clusters": self.num_clusters,
            "top_k_clusters": self.top_k_clusters,
            "per_cluster": self.per_cluster,
            "architecture": "Two-stage: Root index → Leaf indexes",
            "clustering_algorithm": "Latent Dirichlet Allocation (LDA)",
            "search_parameters": {
                "top_k_clusters": self.top_k_clusters,
                "per_cluster": self.per_cluster,
                "total_clusters": self.num_clusters
            }
        } 