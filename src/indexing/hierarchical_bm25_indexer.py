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
import time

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
            
            # Write chunks to temporary parquet files and call cached_ingest.py directly
            logger.info("Writing chunks to temporary parquet files...")
            
            import pandas as pd
            import tempfile
            
            # Create temporary directory for parquet files
            temp_dir = tempfile.mkdtemp(prefix="rumir_hierarchical_")
            logger.info(f"Created temporary directory: {temp_dir}")
            
            try:
                # Convert chunks to the format expected by cached_ingest.py
                chunk_texts = []
                for chunk_data in chunks:
                    if isinstance(chunk_data, dict):
                        text = chunk_data.get('text', '') or chunk_data.get('chunk', '')
                        chunk_texts.append(ensure_utf8(str(text)))
                    else:
                        chunk_texts.append(ensure_utf8(str(chunk_data)))
                
                # Write to parquet files in batches
                batch_size = 100000
                write_start = time.time()
                print(f"🔧 DEBUG: Writing {len(chunk_texts)} chunks to parquet files in batches of {batch_size}")
                
                for i in range(0, len(chunk_texts), batch_size):
                    batch_write_start = time.time()
                    batch = chunk_texts[i:i + batch_size]
                    df = pd.DataFrame({'chunk': batch})
                    parquet_file = os.path.join(temp_dir, f"chunks_{i//batch_size:06d}.parquet")
                    df.to_parquet(parquet_file, index=False)
                    batch_write_time = time.time() - batch_write_start
                    print(f"🔧 DEBUG: Wrote batch {i//batch_size} ({len(batch)} chunks) in {batch_write_time:.2f}s")
                
                write_time = time.time() - write_start
                logger.info(f"Wrote {len(chunk_texts)} chunks to parquet files in {write_time:.2f}s")
                
                # Modify cached_ingest.py parameters by editing the file temporarily
                original_cwd = os.getcwd()
                os.chdir(str(current_lexical_path))
                logger.info(f"Changed working directory to: {current_lexical_path}")
                
                # Call cached_ingest.py directly by modifying its parameters
                import cached_ingest
                
                # Store original functions and add debugging
                original_main = cached_ingest.main
                original_create_clusters = cached_ingest.create_clusters
                
                # Add debugging wrapper around create_clusters
                def debug_create_clusters(chunks, n_clusters, custom_es):
                    print(f"🔧 DEBUG: create_clusters called with {len(chunks)} chunks, {n_clusters} clusters")
                    cluster_start = time.time()
                    
                    # Step 1: Read vocab  
                    vocab_start = time.time()
                    with open("vocab.txt", "r") as file:
                        words = [line.strip() for line in file]
                    vocab = custom_es.analyze(" ".join(words))
                    vocab = list(set(vocab))
                    vocab_time = time.time() - vocab_start
                    print(f"🔧 DEBUG: Vocab processing: {vocab_time:.2f}s, {len(vocab)} unique words")
                    
                    # Step 2: Vectorize chunks
                    vector_start = time.time()
                    from sklearn.feature_extraction.text import CountVectorizer
                    vectorizer = CountVectorizer(stop_words='english', binary=True, min_df=2, max_df=50)
                    print(f"🔧 DEBUG: Starting vectorizer.fit_transform on {len(chunks)} chunks...")
                    X = vectorizer.fit_transform(chunks)
                    vector_time = time.time() - vector_start
                    print(f"🔧 DEBUG: Vectorization: {vector_time:.2f}s, shape: {X.shape}")
                    
                    # Save vectorizer
                    with open("count_vectorizer.pkl", "wb") as f:
                        pickle.dump(vectorizer, f)
                    
                    # Slice to 10k (this is the key optimization!)
                    print("X Shape: ", X.shape)
                    X = X[:10000,:]  
                    print("X Slice Shape: ", X.shape)
                    
                    # Save vocab file 
                    with open("vec-vocab.txt", "w") as file:
                        for word, index in sorted(vectorizer.vocabulary_.items(), key=lambda x: x[1]):
                            file.write(f"{index}: {word}\n")
                    
                    # Step 3: LDA training (the slow part)
                    lda_start = time.time()
                    print(f"🔧 DEBUG: Starting LDA training on {X.shape} matrix...")
                    from sklearn.decomposition import LatentDirichletAllocation
                    kmeans = LatentDirichletAllocation(
                        n_components=n_clusters,
                        topic_word_prior=0.0001,
                        doc_topic_prior=0.01,
                        max_iter=20,
                        random_state=42
                    )
                    
                    kmeans.fit(X)
                    lda_time = time.time() - lda_start
                    print(f"🔧 DEBUG: LDA training: {lda_time:.2f}s")
                    
                    # Step 4: Get cluster assignments
                    assign_start = time.time()
                    distr = kmeans.transform(X)
                    labels = distr.argmax(axis=1)
                    assign_time = time.time() - assign_start
                    print(f"🔧 DEBUG: Cluster assignment: {assign_time:.2f}s")
                    
                    cluster_ids, cluster_sizes = np.unique(labels, return_counts=True)
                    print(f"Number of elements assigned to each cluster: {cluster_sizes}")
                    print("Completed clustering")
                    
                    total_time = time.time() - cluster_start
                    print(f"🔧 DEBUG: create_clusters total time: {total_time:.2f}s")
                    print(f"🔧 DEBUG: Breakdown - vocab: {vocab_time:.2f}s, vector: {vector_time:.2f}s, lda: {lda_time:.2f}s, assign: {assign_time:.2f}s")
                    
                    return kmeans, vectorizer
                
                # Replace the function temporarily  
                cached_ingest.create_clusters = debug_create_clusters
                
                def modified_main():
                    table_name = "indexed_documents"
                    leaf_index_path_param = leaf_index_path
                    parquet_directory = temp_dir
                    num_clusters = self.num_clusters
                    max_chunks = self.max_chunks
                    commit_batch = self.commit_batch
                    
                    print(f"🔧 DEBUG: Starting modified_main with {num_clusters} clusters, {max_chunks} max_chunks, {commit_batch} commit_batch")
                    start_time = time.time()
                    
                    import tantivy
                    custom_es = (
                        tantivy.TextAnalyzerBuilder(tokenizer=tantivy.Tokenizer.simple())
                        .filter(tantivy.Filter.lowercase())
                        .filter(tantivy.Filter.stopword("english"))
                        .filter(tantivy.Filter.stemmer("english"))
                        .build()
                    )
                    print(f"🔧 DEBUG: Created custom analyzer in {time.time() - start_time:.2f}s")

                    # DEBUG: Time the select_chunks step
                    select_start = time.time()
                    print(f"🔧 DEBUG: Calling select_chunks({parquet_directory}, {num_clusters * 10})")
                    chunks = cached_ingest.select_chunks(parquet_directory, num_clusters * 10)
                    select_time = time.time() - select_start
                    print(f"🔧 DEBUG: select_chunks completed in {select_time:.2f}s, got {len(chunks)} chunks")
                    
                    # DEBUG: Time the filtering step
                    filter_start = time.time()
                    print(f"🔧 DEBUG: Starting text analysis/filtering of {len(chunks)} chunks...")
                    filtered_chunks = []
                    for i, chunk in enumerate(chunks):
                        if i % 1000 == 0:
                            print(f"🔧 DEBUG: Processed {i}/{len(chunks)} chunks for filtering")
                        filtered_chunks.append(" ".join(custom_es.analyze(chunk)))
                    filter_time = time.time() - filter_start
                    print(f"🔧 DEBUG: Text filtering completed in {filter_time:.2f}s")
                    
                    # DEBUG: Time the clustering step
                    cluster_start = time.time()
                    print(f"🔧 DEBUG: Starting create_clusters with {len(filtered_chunks)} filtered chunks...")
                    kmeans, vectorizer = cached_ingest.create_clusters(filtered_chunks, num_clusters, custom_es)
                    cluster_time = time.time() - cluster_start
                    print(f"🔧 DEBUG: create_clusters completed in {cluster_time:.2f}s")
                    
                    total_setup_time = time.time() - start_time
                    print(f"🔧 DEBUG: Total setup time: {total_setup_time:.2f}s (select: {select_time:.2f}s, filter: {filter_time:.2f}s, cluster: {cluster_time:.2f}s)")

                    chunk_dict = {}
                    query_dict = {}
                    did_dict = {}
                    writers = {}

                    print(f"🔧 DEBUG: Starting main processing loop...")
                    processing_start = time.time()
                    
                    batch_futures = []
                    chunk_count = 0
                    
                    print(f"🔧 DEBUG: Reading chunks from parquet directory: {parquet_directory}")
                    for ix, (chunk, query) in enumerate(cached_ingest.read_chunks_from_parquet(parquet_directory)):
                        if ix >= max_chunks:
                            print(f"🔧 DEBUG: Reached max_chunks limit ({max_chunks}), breaking")
                            break

                        batch_futures.append((ix, cached_ingest.ensure_utf8(chunk), query))
                        chunk_count += 1
                        
                        # Progress every 50k chunks
                        if ix % 50000 == 0:
                            print(f"🔧 DEBUG: Read {ix} chunks, batch size: {len(batch_futures)}")

                        if len(batch_futures) >= commit_batch:
                            print(f"🔧 DEBUG: Processing batch of {len(batch_futures)} chunks at chunk {ix}")
                            batch_start = time.time()
                            
                            # Step 1: Extract chunk list
                            extract_start = time.time()
                            chunk_list = [chunk for _, chunk, _ in batch_futures]
                            extract_time = time.time() - extract_start
                            
                            # Step 2: Process chunks (THE SLOW PART)
                            process_start = time.time()
                            print(f"🔧 DEBUG: Calling process_chunks with {len(chunk_list)} chunks...")
                            c_ids = cached_ingest.process_chunks(chunk_list, vectorizer, kmeans, custom_es)
                            process_time = time.time() - process_start
                            print(f"🔧 DEBUG: process_chunks completed in {process_time:.2f}s")

                            # Step 3: Sort results
                            sort_start = time.time()
                            sorted_pairs = sorted(zip(c_ids, batch_futures), key=lambda x: x[0])
                            sorted_c_ids, sorted_futures = zip(*sorted_pairs)
                            c_ids = list(sorted_c_ids)
                            batch_futures = list(sorted_futures)
                            sort_time = time.time() - sort_start

                            mid = time.time()
                            
                            # Step 4: Group by cluster
                            group_start = time.time()
                            for (ix_val, chunk_val, q_val), centroid_idx in zip(batch_futures, c_ids):
                                if centroid_idx not in chunk_dict:
                                    chunk_dict[centroid_idx] = []
                                    did_dict[centroid_idx] = []
                                    query_dict[centroid_idx] = []

                                chunk_dict[centroid_idx].append(chunk_val)  
                                did_dict[centroid_idx].append(ix_val)
                                query_dict[centroid_idx].append(q_val)
                            group_time = time.time() - group_start

                            # Step 5: Index documents
                            index_start = time.time()
                            for idx in list(chunk_dict.keys()):
                                if idx not in writers:
                                    if len(writers) > 150:
                                        first_key = next(iter(writers))
                                        writers[first_key].commit()
                                        writers[first_key] = None
                                        writers.pop(first_key)

                                    directory_path = f"{leaf_index_path_param}{idx}"
                                    if os.path.exists(directory_path):
                                        index = tantivy.Index.open(directory_path)
                                        index.register_tokenizer("custom_es", custom_es)
                                        writers[idx] = index.writer(30_000_000)
                                    else:
                                        os.makedirs(directory_path, exist_ok=True)
                                        writers[idx] = cached_ingest.create_index_at_directory(directory_path, custom_es)

                                for query, chunk, doc_id in zip(query_dict[idx], chunk_dict[idx], did_dict[idx]):
                                    doc = tantivy.Document()
                                    doc.add_text("body", chunk)
                                    doc.add_text("query", query)
                                    doc.add_integer("doc_id", doc_id)
                                    writers[idx].add_document(doc)
                                    if doc_id % 1000000 == 0:
                                        print("🔧 DEBUG: Committing writers at doc_id", doc_id)
                                        for i in writers:
                                            writers[i].commit()

                                del chunk_dict[idx]
                                del did_dict[idx]  
                                del query_dict[idx]
                            index_time = time.time() - index_start

                            chunk_dict.clear()
                            did_dict.clear()
                            query_dict.clear()
                            batch_futures = []

                            end = time.time()
                            total_batch_time = end - batch_start
                            print(f"🔧 DEBUG: Batch {ix} timing breakdown:")
                            print(f"  📊 Extract: {extract_time:.2f}s")
                            print(f"  📊 Process: {process_time:.2f}s")  
                            print(f"  📊 Sort: {sort_time:.2f}s")
                            print(f"  📊 Group: {group_time:.2f}s")
                            print(f"  📊 Index: {index_time:.2f}s")
                            print(f"  📊 Total: {total_batch_time:.2f}s")
                            print(f"[{ix}] processed in {mid - batch_start: .3f}s, ingested in {end - mid: .3f}s")
                    
                    total_processing_time = time.time() - processing_start
                    print(f"🔧 DEBUG: Total processing completed in {total_processing_time:.2f}s for {chunk_count} chunks")
                
                # Call the modified main
                modified_main()
                
                # Restore original functions
                cached_ingest.main = original_main
                cached_ingest.create_clusters = original_create_clusters
                
            finally:
                # Cleanup
                os.chdir(original_cwd)
                logger.info(f"Restored working directory to: {original_cwd}")
                
                # Remove temporary parquet files
                import shutil
                shutil.rmtree(temp_dir)
                logger.info(f"Cleaned up temporary directory: {temp_dir}")
            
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
    
    def _run_original_main_with_params(self, cached_ingest, leaf_index_path):
        """Run the original main() function with our parameters."""
        table_name = "indexed_documents"
        parquet_directory = "dummy"  # Not used since we override read function
        num_clusters = self.num_clusters
        max_chunks = self.max_chunks
        commit_batch = self.commit_batch
        
        import tantivy
        custom_es = (
            tantivy.TextAnalyzerBuilder(tokenizer=tantivy.Tokenizer.simple())
            .filter(tantivy.Filter.lowercase())
            .filter(tantivy.Filter.stopword("english"))
            .filter(tantivy.Filter.stemmer("english"))
            .build()
        )

        chunks = cached_ingest.select_chunks(parquet_directory, num_clusters * 10)
        filtered_chunks = [" ".join(custom_es.analyze(chunk)) for chunk in chunks]
        kmeans, vectorizer = cached_ingest.create_clusters(filtered_chunks, num_clusters, custom_es)

        chunk_dict = {}
        query_dict = {}
        did_dict = {}
        writers = {}

        batch_futures = []
        for ix, (chunk, query) in enumerate(cached_ingest.read_chunks_from_parquet(parquet_directory)):
            if ix >= max_chunks:
                break

            batch_futures.append((ix, cached_ingest.ensure_utf8(chunk), query))

            if len(batch_futures) >= commit_batch:
                start = time.time()
                chunk_list = [chunk for _, chunk, _ in batch_futures]
                c_ids = cached_ingest.process_chunks(chunk_list, vectorizer, kmeans, custom_es)

                sorted_pairs = sorted(zip(c_ids, batch_futures), key=lambda x: x[0])
                sorted_c_ids, sorted_futures = zip(*sorted_pairs)
                c_ids = list(sorted_c_ids)
                batch_futures = list(sorted_futures)

                mid = time.time()
                for (ix_val, chunk_val, q_val), centroid_idx in zip(batch_futures, c_ids):
                    if centroid_idx not in chunk_dict:
                        chunk_dict[centroid_idx] = []
                        did_dict[centroid_idx] = []
                        query_dict[centroid_idx] = []

                    chunk_dict[centroid_idx].append(chunk_val)
                    did_dict[centroid_idx].append(ix_val)
                    query_dict[centroid_idx].append(q_val)

                for idx in list(chunk_dict.keys()):
                    if idx not in writers:
                        if len(writers) > 150:
                            first_key = next(iter(writers))
                            writers[first_key].commit()
                            writers[first_key] = None
                            writers.pop(first_key)

                        directory_path = f"{leaf_index_path}{idx}"
                        if os.path.exists(directory_path):
                            index = tantivy.Index.open(directory_path)
                            index.register_tokenizer("custom_es", custom_es)
                            writers[idx] = index.writer(30_000_000)
                        else:
                            os.makedirs(directory_path, exist_ok=True)
                            writers[idx] = cached_ingest.create_index_at_directory(directory_path, custom_es)

                    for query, chunk, doc_id in zip(query_dict[idx], chunk_dict[idx], did_dict[idx]):
                        doc = tantivy.Document()
                        doc.add_text("body", chunk)
                        doc.add_text("query", query)
                        doc.add_integer("doc_id", doc_id)
                        writers[idx].add_document(doc)
                        if doc_id % 1000000 == 0:
                            print("Committing writers")
                            for i in writers:
                                writers[i].commit()

                    del chunk_dict[idx]
                    del did_dict[idx]
                    del query_dict[idx]

                chunk_dict.clear()
                did_dict.clear()
                query_dict.clear()
                batch_futures = []

                end = time.time()
                print(f"[{ix}] processed in {mid - start: .3f}s, ingested in {end - mid: .3f}s")
    
    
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