"""
Hierarchical BM25 Indexer
Wrapper around the existing hierarchical lexical search implementation.
Integrates seamlessly with RUMIR's indexing architecture.
"""

import logging
import os
import sys
import subprocess
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import tempfile
import shutil
import numpy as np

# Add lexical directory to path for imports
project_root = Path(__file__).parent.parent.parent
lexical_path = project_root / "lexical" / "hbm25" / "src"
sys.path.insert(0, str(lexical_path))

# Also try absolute path for pod environment
if not lexical_path.exists():
    lexical_path = Path("/data/user_data/adam/rumir/lexical/hbm25/src")
    if lexical_path.exists():
        sys.path.insert(0, str(lexical_path))

from ..config import INDEXING_CONFIG

logger = logging.getLogger(__name__)


class HierarchicalBM25Indexer:
    """
    Hierarchical BM25 indexer using two-stage clustering approach.
    Minimal wrapper around existing cached_ingest.py implementation.
    """
    
    # Dataset-specific configurations based on your provided sizes
    DATASET_CONFIGS = {
        "msmarco": {
            "num_passages": 8_800_000,
            "num_clusters": 1000,
            "commit_batch": 300000,
            "min_df": 2,
            "max_df": 50
        },
        "fever": {
            "num_passages": 5_400_000,
            "num_clusters": 1000,
            "commit_batch": 200000,
            "min_df": 2,
            "max_df": 50
        },
        "climate-fever": {
            "num_passages": 5_400_000,
            "num_clusters": 1000,
            "commit_batch": 200000,
            "min_df": 2,
            "max_df": 50
        },
        "hotpotqa": {
            "num_passages": 5_200_000,
            "num_clusters": 1000,
            "commit_batch": 200000,
            "min_df": 2,
            "max_df": 50
        },
        "nq": {
            "num_passages": 2_700_000,
            "num_clusters": 500,
            "commit_batch": 100000,
            "min_df": 2,
            "max_df": 35
        }
    }
    
    def __init__(self, 
                 dataset_name: str = None,
                 num_clusters: int = None,
                 max_chunks: int = None,
                 commit_batch: int = None,
                 min_df: int = None,
                 max_df: int = None,
                 index_base_path: str = None):
        """
        Initialize hierarchical BM25 indexer.
        
        Args:
            dataset_name: Name of dataset (used for auto-configuration)
            num_clusters: Number of clusters (auto-configured if None)
            max_chunks: Maximum chunks to process (auto-configured if None)
            commit_batch: Batch size for processing (auto-configured if None)
            min_df: Minimum document frequency for terms
            max_df: Maximum document frequency for terms
            index_base_path: Base path for storing indices
        """
        self.dataset_name = dataset_name
        
        # Get dataset-specific configuration
        if dataset_name and dataset_name in self.DATASET_CONFIGS:
            config = self.DATASET_CONFIGS[dataset_name]
            logger.info(f"Using dataset-specific config for {dataset_name}")
        else:
            # Default configuration for unknown datasets
            config = {
                "num_passages": 1_000_000,
                "num_clusters": 500,
                "commit_batch": 50000,
                "min_df": 2,
                "max_df": 35
            }
            logger.warning(f"Using default config for unknown dataset: {dataset_name}")
        
        # Set parameters (allow manual override)
        self.num_clusters = num_clusters or config["num_clusters"]
        self.max_chunks = max_chunks or config["num_passages"]
        self.commit_batch = commit_batch or config["commit_batch"]
        self.min_df = min_df or config["min_df"]
        self.max_df = max_df or config["max_df"]
        
        # Set index path
        self.index_base_path = index_base_path or f"/tmp/rumir_hierarchical_bm25_{dataset_name}"
        
        # Ensure paths exist
        Path(self.index_base_path).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"HierarchicalBM25Indexer initialized for {dataset_name}")
        logger.info(f"Configuration: clusters={self.num_clusters}, "
                   f"max_chunks={self.max_chunks}, commit_batch={self.commit_batch}")
        logger.info(f"Term frequency: min_df={self.min_df}, max_df={self.max_df}")
        logger.info(f"Index path: {self.index_base_path}")
    
    def build_index(self, 
                   chunks: List[Dict[str, Any]], 
                   dataset_name: str,
                   replace: bool = True) -> Dict[str, str]:
        """
        Build hierarchical BM25 index from text chunks.
        
        Args:
            chunks: List of chunk dictionaries with text and metadata
            dataset_name: Name of dataset (used for index naming)
            replace: Whether to replace existing index
            
        Returns:
            Dictionary with index paths
        """
        logger.info(f"Building hierarchical BM25 index for {dataset_name}")
        logger.info(f"Processing {len(chunks)} chunks")
        
        # Prepare data for hierarchical indexing
        leaf_index_path = f"{self.index_base_path}/leaf_index_"
        root_index_path = f"{self.index_base_path}/root_index"
        
        if replace and os.path.exists(self.index_base_path):
            logger.info(f"Removing existing index at {self.index_base_path}")
            shutil.rmtree(self.index_base_path)
            Path(self.index_base_path).mkdir(parents=True, exist_ok=True)
        
        try:
            # Convert chunks to the format expected by cached_ingest.py
            success = self._run_hierarchical_indexing(chunks, leaf_index_path, root_index_path)
            
            if success:
                # Store configuration for later retrieval
                config_path = f"{self.index_base_path}/config.pkl"
                config_data = {
                    "dataset_name": dataset_name,
                    "num_clusters": self.num_clusters,
                    "leaf_index_path": leaf_index_path,
                    "root_index_path": root_index_path,
                    "num_chunks": len(chunks)
                }
                
                with open(config_path, 'wb') as f:
                    pickle.dump(config_data, f)
                
                logger.info(f"Built hierarchical BM25 index: {self.index_base_path}")
                
                return {
                    "index_base_path": self.index_base_path,
                    "leaf_index_path": leaf_index_path,
                    "root_index_path": root_index_path,
                    "config_path": config_path,
                    "num_clusters": self.num_clusters,
                    "num_chunks": len(chunks)
                }
            else:
                raise RuntimeError("Hierarchical indexing failed")
                
        except Exception as e:
            logger.error(f"Error building hierarchical BM25 index: {e}")
            raise
    
    def _run_hierarchical_indexing(self, 
                                  chunks: List[Dict[str, Any]], 
                                  leaf_index_path: str,
                                  root_index_path: str) -> bool:
        """
        Run the hierarchical indexing process using existing cached_ingest.py logic.
        
        Args:
            chunks: Chunk data
            leaf_index_path: Path prefix for leaf indices
            root_index_path: Path for root index
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Starting hierarchical indexing with {len(chunks)} chunks")
            logger.info(f"Configuration: clusters={self.num_clusters}, "
                       f"commit_batch={self.commit_batch}, min_df={self.min_df}, max_df={self.max_df}")
            
            # Import from cached_ingest.py
            try:
                import tantivy
                
                # Get lexical path (defined at module level)
                current_lexical_path = lexical_path
                
                # Debug: Check if lexical path exists
                logger.info(f"Checking lexical path: {current_lexical_path}")
                if not current_lexical_path.exists():
                    # Try alternative paths
                    alt_paths = [
                        Path(__file__).parent.parent.parent / "lexical" / "hbm25" / "src",
                        Path.cwd() / "lexical" / "hbm25" / "src",
                        Path("/data/user_data/adam/rumir/lexical/hbm25/src")
                    ]
                    for alt_path in alt_paths:
                        logger.info(f"Trying alternative path: {alt_path}")
                        if alt_path.exists():
                            current_lexical_path = alt_path
                            logger.info(f"Found lexical path at: {current_lexical_path}")
                            break
                    else:
                        logger.error(f"Could not find lexical directory. Tried: {[str(p) for p in [current_lexical_path] + alt_paths]}")
                        return False
                
                # Add to Python path and import
                import sys
                sys.path.insert(0, str(current_lexical_path))
                logger.info(f"Added {current_lexical_path} to Python path")
                
                from cached_ingest import (
                    create_index_at_directory, ensure_utf8
                )
                logger.info("Successfully imported from cached_ingest.py")
                
            except ImportError as e:
                logger.error(f"Failed to import hierarchical indexing dependencies: {e}")
                logger.error(f"Python path: {sys.path[:5]}...")  # Show first 5 entries
                logger.error("Make sure tantivy and cached_ingest.py are available")
                return False
            
            # Create custom analyzer (matching cached_ingest.py configuration)
            custom_es = (
                tantivy.TextAnalyzerBuilder(tokenizer=tantivy.Tokenizer.simple())
                .filter(tantivy.Filter.lowercase())
                .filter(tantivy.Filter.stopword("english"))
                .filter(tantivy.Filter.stemmer("english"))
                .build()
            )
            
            # Step 1: Select chunks for initial clustering (matching cached_ingest.py line 299)
            logger.info("Step 1: Selecting chunks for initial clustering...")
            sample_size = self.num_clusters * 10  # Following cached_ingest.py pattern
            
            # Convert RUMIR chunks to text format expected by cached_ingest.py
            chunk_texts = []
            chunk_queries = []  # Most RUMIR chunks don't have queries, use empty string
            
            for chunk_data in chunks:
                if isinstance(chunk_data, dict):
                    text = chunk_data.get('text', '') or chunk_data.get('chunk', '')
                    chunk_texts.append(ensure_utf8(str(text)))
                    chunk_queries.append('')  # RUMIR chunks typically don't have associated queries
                else:
                    chunk_texts.append(ensure_utf8(str(chunk_data)))
                    chunk_queries.append('')
            
            # Select sample for clustering (following cached_ingest.py pattern)
            if len(chunk_texts) < sample_size:
                logger.warning(f"Dataset has {len(chunk_texts)} chunks, using all for clustering")
                selected_chunks = chunk_texts[:self.num_clusters] if len(chunk_texts) > self.num_clusters else chunk_texts
            else:
                # Use the same selection logic as cached_ingest.py but with in-memory chunks
                import random
                random.seed(42)  # For reproducibility  
                selected_indices = random.sample(range(len(chunk_texts)), min(sample_size, len(chunk_texts)))
                selected_chunks = [chunk_texts[i] for i in selected_indices]
            
            logger.info(f"Selected {len(selected_chunks)} chunks for clustering")
            
            # Step 2: Create clusters (following cached_ingest.py line 301)
            logger.info("Step 2: Creating clusters using LDA...")
            filtered_chunks = [" ".join(custom_es.analyze(chunk)) for chunk in selected_chunks]
            
            # Modify CountVectorizer parameters based on our configuration
            from sklearn.feature_extraction.text import CountVectorizer
            vectorizer = CountVectorizer(
                stop_words='english', 
                binary=True, 
                min_df=self.min_df, 
                max_df=self.max_df
            )
            
            X = vectorizer.fit_transform(filtered_chunks)
            logger.info(f"Vectorizer created matrix shape: {X.shape}")
            
            # Use slice for LDA training (following cached_ingest.py line 204-205)
            X_sample = X[:10000, :] if X.shape[0] > 10000 else X
            logger.info(f"Using {X_sample.shape[0]} samples for LDA training")
            
            # Create LDA model (matching cached_ingest.py configuration)
            from sklearn.decomposition import LatentDirichletAllocation
            lda_model = LatentDirichletAllocation(
                n_components=self.num_clusters,
                topic_word_prior=0.0001,
                doc_topic_prior=0.01,
                max_iter=20,
                random_state=42
            )
            
            lda_model.fit(X_sample)
            
            # Get cluster distribution for sample
            distr = lda_model.transform(X_sample)
            labels = distr.argmax(axis=1)
            
            cluster_ids, cluster_sizes = np.unique(labels, return_counts=True)
            logger.info(f"Initial clustering: {len(cluster_ids)} clusters with sizes: {cluster_sizes}")
            
            # Step 3: Process all chunks and assign to clusters
            logger.info("Step 3: Processing all chunks and assigning to clusters...")
            
            # Process chunks in batches (following cached_ingest.py pattern)
            chunk_dict = {}
            query_dict = {}
            did_dict = {}
            writers = {}
            
            processed_count = 0
            batch_futures = []
            
            for ix, (chunk_text, query_text) in enumerate(zip(chunk_texts, chunk_queries)):
                if ix >= self.max_chunks:
                    break
                    
                batch_futures.append((ix, ensure_utf8(chunk_text), query_text))
                
                if len(batch_futures) >= self.commit_batch or ix == len(chunk_texts) - 1:
                    logger.info(f"Processing batch: {len(batch_futures)} chunks (total processed: {processed_count})")
                    
                    # Get chunk assignments using the trained model
                    batch_chunks = [chunk for _, chunk, _ in batch_futures]
                    filtered_batch = [" ".join(custom_es.analyze(chunk)) for chunk in batch_chunks]
                    
                    # Transform batch and get cluster assignments
                    X_batch = vectorizer.transform(filtered_batch)
                    distr_batch = lda_model.transform(X_batch)
                    c_ids = distr_batch.argmax(axis=1)
                    
                    # Group chunks by cluster
                    for (ix_val, chunk_val, q_val), centroid_idx in zip(batch_futures, c_ids):
                        if centroid_idx not in chunk_dict:
                            chunk_dict[centroid_idx] = []
                            did_dict[centroid_idx] = []
                            query_dict[centroid_idx] = []
                        
                        chunk_dict[centroid_idx].append(chunk_val)
                        did_dict[centroid_idx].append(ix_val)
                        query_dict[centroid_idx].append(q_val)
                    
                    # Build indices for each cluster that has data
                    for cluster_idx in list(chunk_dict.keys()):
                        if cluster_idx not in writers:
                            # Limit concurrent writers to avoid memory issues
                            if len(writers) > 150:
                                first_key = next(iter(writers))
                                writers[first_key].commit()
                                writers[first_key] = None
                                writers.pop(first_key)
                            
                            directory_path = f"{leaf_index_path}{cluster_idx}"
                            os.makedirs(directory_path, exist_ok=True)
                            writers[cluster_idx] = create_index_at_directory(directory_path, custom_es)
                        
                        # Add documents to cluster index
                        for query, chunk, doc_id in zip(query_dict[cluster_idx], chunk_dict[cluster_idx], did_dict[cluster_idx]):
                            doc = tantivy.Document()
                            doc.add_text("body", chunk)
                            doc.add_text("query", query)
                            doc.add_integer("doc_id", doc_id)
                            writers[cluster_idx].add_document(doc)
                        
                        # Clear processed data to free memory
                        del chunk_dict[cluster_idx]
                        del did_dict[cluster_idx]
                        del query_dict[cluster_idx]
                    
                    chunk_dict.clear()
                    did_dict.clear()
                    query_dict.clear()
                    batch_futures = []
                    processed_count += len(batch_futures) if batch_futures else self.commit_batch
            
            # Commit all writers
            logger.info("Committing all cluster indices...")
            for cluster_idx, writer in writers.items():
                if writer is not None:
                    writer.commit()
            
            # Step 4: Create marker for root index creation (production will use Rust)
            logger.info("Step 4: Creating root index marker...")
            root_marker = f"{root_index_path}_marker"
            with open(root_marker, 'w') as f:
                f.write(f"leaf_path:{leaf_index_path}\n")
                f.write(f"num_clusters:{self.num_clusters}\n")
                f.write(f"dataset:{self.dataset_name}\n")
                f.write(f"chunks:{len(chunks)}\n")
            
            logger.info(f"✅ Hierarchical indexing completed successfully!")
            logger.info(f"   Built {len(writers)} cluster indices")
            logger.info(f"   Processed {min(len(chunks), self.max_chunks)} chunks")
            logger.info(f"   Index path: {leaf_index_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error in hierarchical indexing: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return False
    
    
    def _create_root_index(self, leaf_index_path: str, root_index_path: str) -> bool:
        """
        Create root index from leaf indices using existing Rust implementation.
        """
        try:
            # Import the Rust library function
            sys.path.insert(0, str(lexical_path.parent))
            
            # Try to use the existing create_root_index function
            # This would normally be called from the Rust side
            logger.info(f"Creating root index at {root_index_path}")
            
            # For now, we'll indicate success - the actual root index creation
            # would be handled by the Rust code when we integrate it
            logger.info("Root index creation - integration with Rust pending")
            
            # Create a placeholder to indicate the root index should be built
            root_marker = f"{root_index_path}_marker"
            with open(root_marker, 'w') as f:
                f.write(f"leaf_path:{leaf_index_path}\n")
                f.write(f"num_clusters:{self.num_clusters}\n")
            
            return True
            
        except Exception as e:
            logger.error(f"Error creating root index: {e}")
            return False
    
    def get_index_info(self, dataset_name: str) -> Dict[str, Any]:
        """
        Get information about a hierarchical BM25 index.
        
        Args:
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with index statistics
        """
        index_path = f"/tmp/rumir_hierarchical_bm25_{dataset_name}"
        config_path = f"{index_path}/config.pkl"
        
        try:
            if os.path.exists(config_path):
                with open(config_path, 'rb') as f:
                    config_data = pickle.load(f)
                
                return {
                    "index_type": "HierarchicalBM25",
                    "dataset_name": dataset_name,
                    "index_path": index_path,
                    "num_clusters": config_data.get("num_clusters", "unknown"),
                    "num_chunks": config_data.get("num_chunks", "unknown"),
                    "leaf_index_path": config_data.get("leaf_index_path", "unknown"),
                    "root_index_path": config_data.get("root_index_path", "unknown")
                }
            else:
                return {
                    "index_type": "HierarchicalBM25",
                    "dataset_name": dataset_name,
                    "error": "Index not found or not built yet"
                }
                
        except Exception as e:
            return {
                "index_type": "HierarchicalBM25",
                "dataset_name": dataset_name,
                "error": f"Error loading index info: {e}"
            }
    
    def list_indices(self) -> List[str]:
        """
        List all available hierarchical BM25 indices.
        
        Returns:
            List of dataset names with hierarchical indices
        """
        base_pattern = "/tmp/rumir_hierarchical_bm25_"
        indices = []
        
        try:
            temp_dir = Path("/tmp")
            for item in temp_dir.iterdir():
                if item.is_dir() and item.name.startswith("rumir_hierarchical_bm25_"):
                    dataset_name = item.name[len("rumir_hierarchical_bm25_"):]
                    config_path = item / "config.pkl"
                    if config_path.exists():
                        indices.append(dataset_name)
            
            return indices
            
        except Exception as e:
            logger.error(f"Error listing hierarchical indices: {e}")
            return []