import tantivy
import random
import os
import time
import pickle
import pyarrow.parquet as pq
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from concurrent.futures import ThreadPoolExecutor
from sklearn.cluster import KMeans, SpectralClustering

def read_chunks_from_parquet(directory_path):
    files = sorted([file_name for file_name in os.listdir(directory_path) if file_name.endswith(".parquet")])
    for file_name in files:
        if file_name.endswith(".parquet"):
            file_path = os.path.join(directory_path, file_name)
            table = pq.read_table(file_path, columns=["chunk"])
            for chunk in table.column("chunk"):
                yield chunk.as_py()


def read_single_file(file_path):
    table = pq.read_table(file_path, columns=["chunk"])
    if len(table) > 0:
        return table.column("chunk")[random.randint(0, table.num_rows - 1)].as_py()
    return None

def read_chunk_from_parquet(directory_path, num_clusters):
    max_workers = 10
    files = sorted([file_name for file_name in os.listdir(directory_path) if file_name.endswith(".parquet")])
    files = [os.path.join(directory_path, file_name) for file_name in files]
    nclu_files = random.choices(files, k=num_clusters)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(read_single_file, nclu_files)

    for chunk in results:
        if chunk is not None:
            yield chunk

def select_chunks(directory_path, num_clusters):
    chunks = []
    for ix, chunk in enumerate(read_chunks_from_parquet(directory_path)):
        chunks.append(chunk)
        if len(chunks) % 100 == 0:
            print("Chunks sampled: ", len(chunks))

        if len(chunks) >= num_clusters:
            print("Chunks sampled: ", len(chunks))
            break

    if len(chunks) < num_clusters:
        raise ValueError(f"Not enough chunks available. Found {len(chunks)}, required {num_clusters}.")
    return chunks

def create_index_at_directory(index_path, custom_es):
    retries = 5
    writer = None

    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("body", tokenizer_name="custom_es", stored=True)
    schema_builder.add_integer_field("doc_id", stored=True)
    schema = schema_builder.build()

    for attempt in range(retries):
        try:
            index = tantivy.Index(schema, index_path)
            index.register_tokenizer("custom_es", custom_es)
            writer = index.writer(100_000_000)
            break
        except ValueError as e:
            print(f"Attempt {attempt+1}/{retries}: {index_path} writer not available, retrying soon...")
            time.sleep(1)

    if writer is None:
        raise RuntimeError("Failed to acquire writer after several retries.")

    return writer

def rebalance_clusters(data, labels, n_clusters):
    cluster_counts = np.bincount(labels, minlength=n_clusters)
    avg_points = len(data) // n_clusters

    # For clusters larger than the average, redistribute the surplus
    reassigned = []
    for cluster in range(n_clusters):
        if cluster_counts[cluster] > avg_points:
            surplus_indices = np.where(labels == cluster)[0][avg_points:]
            reassigned.append(surplus_indices)

    reassigned = np.concatenate(reassigned) if reassigned else []
    # Reassign surplus points to their nearest smaller cluster
    for idx in reassigned:
        distances = np.linalg.norm(data[idx] - kmeans.cluster_centers_, axis=1)
        nearest_cluster = np.argsort(distances)
        for nc in nearest_cluster:
            if cluster_counts[nc] < avg_points:
                labels[idx] = nc
                cluster_counts[nc] += 1
                break

    return labels

def create_clusters(chunks, n_clusters, custom_es):
    with open("vocab.txt", "r") as file:
        words = [line.strip() for line in file]

    vocab = custom_es.analyze(" ".join(words))
    vocab = list(set(vocab))
    vectorizer = TfidfVectorizer(stop_words='english', vocabulary=vocab)
    X = vectorizer.fit_transform(chunks)

    kmeans = KMeans(n_clusters=n_clusters, random_state=41)
    kmeans.fit(X)
    #reblance_clusters(X, kmeans.labels_, n_clusters)
    print("Completed clustering")

    return kmeans, vectorizer

def load_vectorizer_and_model(vectorizer_path="tfidf_vectorizer_vocab.pkl", model_path="kmeans_model.pkl"):
    vectorizer = None
    kmeans_model = None
    try:
        with open(vectorizer_path, 'rb') as f:
            vectorizer = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: Vectorizer file not found at {vectorizer_path}")
    except Exception as e:
        print(f"Error loading vectorizer: {e}")

    try:
        with open(model_path, 'rb') as f:
            kmeans_model = pickle.load(f)
        print(f"Loaded KMeans model from: {model_path}")
    except FileNotFoundError:
        print(f"Error: KMeans model file not found at {model_path}")
    except Exception as e:
        print(f"Error loading KMeans model: {e}")

    return vectorizer, kmeans_model

def process_chunk(chunk, vectorizer, kmeans, custom_es):
    filtered_chunk = " ".join(custom_es.analyze(chunk))
    X = vectorizer.transform([filtered_chunk])
    centroid_idx = kmeans.predict(X)[0]
    return centroid_idx

def main():
    table_name = "indexed_documents"
    leaf_index_path = "indexes/atantivy_index_"
    docs_per_batch = 50000
    parquet_directory = "/ssd/umesh/arxiv/"
    num_clusters = 100
    max_chunks = 10000000
    num_workers = 100

    custom_es = (
            tantivy.TextAnalyzerBuilder(tokenizer=tantivy.Tokenizer.regex('[a-z]+'))
            .filter(tantivy.Filter.lowercase())
            .filter(tantivy.Filter.stopword("english"))
            .filter(tantivy.Filter.alphanum_only())
            .filter(tantivy.Filter.stemmer("english"))
            .build()
    )

    chunks = select_chunks(parquet_directory, num_clusters * 100)
    filtered_chunks = [" ".join(custom_es.analyze(chunk)) for chunk in chunks]
    kmeans, vectorizer = create_clusters(filtered_chunks, num_clusters, custom_es)

    writers = [None] * num_clusters
    doc_count = 0

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        batch_futures = []
        for ix, chunk in enumerate(read_chunks_from_parquet(parquet_directory)):
            if ix >= max_chunks:
                break

            future = executor.submit(process_chunk, chunk, vectorizer, kmeans, custom_es)
            batch_futures.append((ix, chunk, future))

            if len(batch_futures) >= num_workers:
                for ix_val, chunk_val, fut in batch_futures:
                    centroid_idx = fut.result()

                    if writers[centroid_idx] == None:
                        directory_path = f"{leaf_index_path}{centroid_idx}"
                        os.makedirs(directory_path, exist_ok=True)
                        writers[centroid_idx] = create_index_at_directory(directory_path, custom_es)

                    doc = tantivy.Document()
                    doc.add_text("body", chunk_val)
                    doc.add_integer("doc_id", ix_val)
                    writers[centroid_idx].add_document(doc)

                    doc_count += 1
                    if doc_count % 1000 == 0:
                        print(f"Doc {ix} added to {centroid_idx}")

                    if doc_count >= docs_per_batch:
                        for i in range(num_clusters):
                            if writers[i] != None:
                                writers[i].commit()
                        doc_count = 0
                        print(f"Committed {docs_per_batch} documents to writer")
                batch_futures = []

    for i, writer in enumerate(writers):
        if writer is not None:
            writer.commit()
            print(f"Committed remaining documents to writer {i}")

if __name__ == "__main__":
    main()
