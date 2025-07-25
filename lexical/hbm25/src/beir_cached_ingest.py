#!/usr/bin/env python3
"""
BEIR Cached Ingest - Modified for BEIR Datasets

Modified version of cached_ingest.py optimized for BEIR datasets (5M chunks each).
Parameters adjusted based on meeting guidance from the supervisor.

Key changes from original:
- num_clusters: 1000 (kept as recommended)
- max_chunks: 5,500,000 (for 5M chunk datasets)
- commit_batch: 50,000 (reduced from 3M for smaller datasets)
- select_chunks: num_clusters * 10 = 10,000 (for initial clustering)
"""

import tantivy
import random
import os
import time
import pickle
import pyarrow.parquet as pq
import numpy as np
import faiss
import scipy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor
from sklearn.cluster import KMeans, SpectralClustering
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.cluster.vq import kmeans
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.decomposition import NMF
from multiprocessing import Pool
from joblib import Parallel, delayed
import argparse
from pathlib import Path

# Import the original clustering class
from cached_ingest import BinaryHierarchicalClustering

def ensure_utf8(text):
    return text.encode("utf-8", errors="ignore").decode("utf-8")

def read_chunks_from_parquet(directory_path):
    """Read chunks from parquet files created by beir_adapter.py"""
    files = sorted([file_name for file_name in os.listdir(directory_path) if file_name.endswith(".parquet")])
    for file_name in files:
        if file_name.endswith(".parquet"):
            file_path = os.path.join(directory_path, file_name)
            table = pq.read_table(file_path, columns=["chunk"])
            for chunk in table.column("chunk"):
                yield chunk.as_py(), ""

def select_chunks(directory_path, num_clusters):
    """
    Select chunks for initial clustering.
    Based on meeting guidance: use num_clusters * 10 for initial clustering.
    """
    chunks = []
    print(f"Selecting {num_clusters} chunks for initial clustering from {directory_path}")
    
    for ix, (chunk, _) in enumerate(read_chunks_from_parquet(directory_path)):
        chunks.append(ensure_utf8(chunk))
        if len(chunks) >= num_clusters:
            print("Chunks sampled: ", len(chunks))
            break

    if len(chunks) < num_clusters:
        raise ValueError(f"Not enough chunks available. Found {len(chunks)}, required {num_clusters}.")
    return chunks

def create_index_at_directory(index_path, custom_es):
    """Create Tantivy index at specified directory"""
    retries = 5
    writer = None

    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("body", tokenizer_name="custom_es", stored=False)
    schema_builder.add_text_field("query", tokenizer_name="custom_es", stored=False)
    schema_builder.add_integer_field("doc_id", stored=True)
    schema = schema_builder.build()

    for attempt in range(retries):
        try:
            index = tantivy.Index(schema, index_path)
            index.register_tokenizer("custom_es", custom_es)
            writer = index.writer(30_000_000)
            break
        except ValueError as e:
            print(f"Attempt {attempt+1}/{retries}: {index_path} writer not available, retrying soon...")
            time.sleep(1)

    if writer is None:
        raise RuntimeError("Failed to acquire writer after several retries.")

    return writer

def create_clusters(chunks, n_clusters, custom_es):
    """
    Create clusters using LDA as in the original code.
    Parameters optimized for BEIR datasets based on meeting guidance.
    """
    with open("vocab.txt", "r") as file:
        words = [line.strip() for line in file]

    vocab = custom_es.analyze(" ".join(words))
    vocab = list(set(vocab))
    
    # Use CountVectorizer with binary=True as in original
    # Parameters from meeting: min_df=2, max_df=50 for focused datasets
    vectorizer = CountVectorizer(stop_words='english', binary=True, min_df=2, max_df=50)
    X = vectorizer.fit_transform(chunks)
    
    with open("count_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("X Shape: ", X.shape)
    
    # For BEIR datasets, we use the first 10,000 chunks for clustering
    # (This was mentioned in the meeting as num_clusters * 10)
    X = X[:10000, :]
    print("X Slice Shape: ", X.shape)

    with open("vec-vocab.txt", "w") as file:
        for word, index in sorted(vectorizer.vocabulary_.items(), key=lambda x: x[1]):
            file.write(f"{index}: {word}\n")

    # Use LDA as in original code - supervisor said no changes needed to clustering algorithm
    kmeans = LatentDirichletAllocation(
        n_components=n_clusters,
        topic_word_prior=0.0001,
        doc_topic_prior=0.01,
        max_iter=20,
        random_state=42
    )

    kmeans.fit(X)
    distr = kmeans.transform(X)
    labels = distr.argmax(axis=1)

    cluster_ids, cluster_sizes = np.unique(labels, return_counts=True)
    print(f"Number of elements assigned to each cluster: {cluster_sizes}")
    print("Completed clustering")

    return kmeans, vectorizer

def transform_chunk(arg):
    """Transform chunk for cluster assignment"""
    clu_alg, vectorizer, chunks = arg
    custom_es = (
            tantivy.TextAnalyzerBuilder(tokenizer=tantivy.Tokenizer.simple())
            .filter(tantivy.Filter.lowercase())
            .filter(tantivy.Filter.stopword("english"))
            .filter(tantivy.Filter.stemmer("english"))
            .build()
    )
    filtered_chunks = []
    for chunk in chunks:
        filtered_chunks.append(" ".join(custom_es.analyze(chunk)))
    X = vectorizer.transform(filtered_chunks)
    return clu_alg.transform(X)

def process_chunks(chunks, vectorizer, clu_alg, custom_es):
    """Process chunks and assign to clusters"""
    bs = 50000  # Batch size for processing
    chunk_batches = [chunks[i:i + bs] for i in range(0, len(chunks), bs)]
    
    # Use fewer processes for smaller datasets
    num_processes = min(20, len(chunk_batches))  # Reduced from 60
    
    with Pool(processes=num_processes) as pool:
        transformed_batches = pool.map(transform_chunk, [(clu_alg, vectorizer, batch) for batch in chunk_batches])
    
    centroid_idx = np.concatenate(transformed_batches).argmax(axis=1)
    return centroid_idx

def main():
    parser = argparse.ArgumentParser(description="Build hierarchical lexical index for BEIR datasets")
    parser.add_argument("--parquet-dir", required=True, help="Directory containing parquet files from beir_adapter.py")
    parser.add_argument("--output-dir", required=True, help="Output directory for leaf indexes")
    parser.add_argument("--num-clusters", type=int, default=1000, help="Number of clusters (default: 1000)")
    parser.add_argument("--max-chunks", type=int, default=5_500_000, help="Maximum chunks to process")
    parser.add_argument("--commit-batch", type=int, default=50_000, help="Commit batch size")
    
    args = parser.parse_args()
    
    # Parameters optimized for BEIR datasets based on meeting guidance
    table_name = "indexed_documents"
    leaf_index_path = f"{args.output_dir}/tantivy_index_"
    parquet_directory = args.parquet_dir
    num_clusters = args.num_clusters
    max_chunks = args.max_chunks
    commit_batch = args.commit_batch
    
    print(f"BEIR Hierarchical Indexing Configuration:")
    print(f"  Parquet directory: {parquet_directory}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Number of clusters: {num_clusters}")
    print(f"  Maximum chunks: {max_chunks}")
    print(f"  Commit batch size: {commit_batch}")
    print(f"  Leaf index prefix: {leaf_index_path}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Custom text analyzer (same as original)
    custom_es = (
            tantivy.TextAnalyzerBuilder(tokenizer=tantivy.Tokenizer.simple())
            .filter(tantivy.Filter.lowercase())
            .filter(tantivy.Filter.stopword("english"))
            .filter(tantivy.Filter.stemmer("english"))
            .build()
    )

    # Step 1: Initial clustering (meeting guidance: num_clusters * 10)
    print(f"\nStep 1: Selecting {num_clusters * 10} chunks for initial clustering...")
    chunks = select_chunks(parquet_directory, num_clusters * 10)
    filtered_chunks = [" ".join(custom_es.analyze(chunk)) for chunk in chunks]
    kmeans, vectorizer = create_clusters(filtered_chunks, num_clusters, custom_es)
    
    # Save clustering models
    with open(f"{args.output_dir}/kmeans_model.pkl", "wb") as f:
        pickle.dump(kmeans, f)
    with open(f"{args.output_dir}/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    print("✅ Clustering models saved")

    # Step 2: Process all chunks and create leaf indexes
    print(f"\nStep 2: Processing chunks and creating leaf indexes...")
    
    chunk_dict = {}
    query_dict = {}
    did_dict = {}
    writers = {}

    batch_futures = []
    for ix, (chunk, query) in enumerate(read_chunks_from_parquet(parquet_directory)):
        if ix >= max_chunks:
            break

        batch_futures.append((ix, ensure_utf8(chunk), query))

        if len(batch_futures) >= commit_batch:
            start = time.time()
            chunk_list = [chunk for _, chunk, _ in batch_futures]
            c_ids = process_chunks(chunk_list, vectorizer, kmeans, custom_es)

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

            # Create indexes and add documents
            for idx in list(chunk_dict.keys()):
                if idx not in writers:
                    # Limit number of open writers (memory management)
                    if len(writers) > 50:  # Reduced from 150 for smaller datasets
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
                        writers[idx] = create_index_at_directory(directory_path, custom_es)

                for query, chunk, doc_id in zip(query_dict[idx], chunk_dict[idx], did_dict[idx]):
                    doc = tantivy.Document()
                    doc.add_text("body", chunk)
                    doc.add_text("query", query)
                    doc.add_integer("doc_id", doc_id)
                    writers[idx].add_document(doc)
                    
                    if doc_id % 100000 == 0:  # More frequent commits for smaller datasets
                        print(f"Processing chunk {doc_id}...")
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

    # Final commit
    print("Final commit of all writers...")
    for writer in writers.values():
        if writer is not None:
            writer.commit()
    
    print(f"✅ Hierarchical indexing complete!")
    print(f"📁 Leaf indexes created in: {args.output_dir}")
    print(f"🔍 Next step: Build root index using the Rust binary")

if __name__ == "__main__":
    main()