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

class BinaryHierarchicalClustering:
    def __init__(self, n_clusters=8):
        self.n_clusters = n_clusters

    def custom_feature_similarity(self, u, v):
        inter = np.sum(np.logical_and(u, v))
        union = np.sum(np.logical_or(u, v))
        similarity = inter / union if union > 0 else 0
        return 1 - similarity

    def custom_tf_distance(self, u, v):
        inter = np.sum(np.minimum(u, v))
        union = np.sum(np.maximum(u, v))
        similarity = inter / union if union > 0 else 0
        return 1 - similarity

    def fit(self, X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        D = pdist(X, metric=self.custom_tf_distance)
        Z = linkage(D, method='average')
        labels = fcluster(Z, t=self.n_clusters, criterion='maxclust') - 1
        self.labels_ = labels
        n_features = X.shape[1]
        self.cluster_centers_ = np.zeros((self.n_clusters, n_features), dtype=float)
        for cluster in range(self.n_clusters):
            members = X[labels == cluster]
            if len(members) > 0:
                summed_signature = np.sum(members, axis=0)
                norm = np.sum(summed_signature)
                if norm > 0:
                    union_signature = summed_signature / norm
                else:
                    union_signature = summed_signature
                self.cluster_centers_[cluster] = union_signature

        cluster_centers = {f"cluster_{i}": self.cluster_centers_[i] for i in range(self.n_clusters)}
        np.savez("cluster_centers.npz", **cluster_centers)
        return self

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_

    def predict(self, X_new):
        if hasattr(X_new, "toarray"):
            X_new = X_new.toarray()
        X_new = np.atleast_2d(X_new)
        predicted_labels = []
        for x in X_new:
            distances = [self.custom_tf_distance(x, center) for center in self.cluster_centers_]
            best_cluster = np.argmin(distances)
            predicted_labels.append(best_cluster)
        return np.array(predicted_labels)

    def print_common_features(self, num_nearest=10):
        n_clusters = self.cluster_centers_.shape[0]
        common_features_matrix = np.zeros((n_clusters, n_clusters), dtype=float)
        set_features = []

        for i in range(n_clusters):
            set_features.append(np.sum(self.cluster_centers_[i]))
            for j in range(i + 1, n_clusters):
                common_features = self.custom_tf_distance(self.cluster_centers_[i], self.cluster_centers_[j])
                uni = np.sum(np.maximum(self.cluster_centers_[i], self.cluster_centers_[j]))
                #print(f"{i} -> {j}: {uni: .3f}")
                common_features_matrix[i, j] = common_features
                common_features_matrix[j, i] = common_features

        for i in range(n_clusters):
            nearest_clusters = sorted(range(n_clusters), key=lambda j: common_features_matrix[i, j], reverse=False)[:num_nearest]
            print(f"Cluster {i} set features {set_features[i]: .2f}")
            for cluster in nearest_clusters:
                print(f"  Nearest Cluster {cluster} - Common Features: {common_features_matrix[i, cluster]: .3f}")

def ensure_utf8(text):
    return text.encode("utf-8", errors="ignore").decode("utf-8")

def read_passages_from_parquet(directory_path):
    files = sorted([file_name for file_name in os.listdir(directory_path) if file_name.endswith(".parquet")])
    for file_name in os.listdir(directory_path):
        if file_name.endswith(".parquet"):
            file_path = os.path.join(directory_path, file_name)
            table = pq.read_table(file_path, columns=["positive", "query"])

            for row, query in zip(table.column("positive"), table.column("query")):
                yield row.as_py(), query.as_py()


#def read_passages_from_parquet(directory_path):
#    files = sorted([file_name for file_name in os.listdir(directory_path) if file_name.endswith(".parquet")])
#    for file_name in os.listdir(directory_path):
#        if file_name.endswith(".parquet"):
#            file_path = os.path.join(directory_path, file_name)
#            table = pq.read_table(file_path, columns=["passages", "query"])
#
#            for row, query in zip(table.column("passages"), table.column("query")):
#                data = row.as_py()
#                yield data["passage_text"][0], query.as_py()

def read_chunks_from_parquet(directory_path):
    files = sorted([file_name for file_name in os.listdir(directory_path) if file_name.endswith(".parquet")])
    for file_name in files:
        if file_name.endswith(".parquet"):
            file_path = os.path.join(directory_path, file_name)
            table = pq.read_table(file_path, columns=["chunk"])
            for chunk in table.column("chunk"):
                yield chunk.as_py(), ""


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
    for ix, (chunk, _) in enumerate(read_chunks_from_parquet(directory_path)):
        chunks.append(ensure_utf8(chunk))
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
    with open("vocab.txt", "r") as file:
        words = [line.strip() for line in file]

    vocab = custom_es.analyze(" ".join(words))
    vocab = list(set(vocab))
    #vectorizer = TfidfVectorizer(stop_words='english', use_idf=False, norm='l1', min_df=2, max_df=20)
    vectorizer = CountVectorizer(stop_words='english', binary=True, min_df=2, max_df=50)
    X = vectorizer.fit_transform(chunks)
    with open("count_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("X Shape: ", X.shape)
    X = X[:10000,:]
    print("X Slice Shape: ", X.shape)

    with open("vec-vocab.txt", "w") as file:
        for word, index in sorted(vectorizer.vocabulary_.items(), key=lambda x: x[1]):
            file.write(f"{index}: {word}\n")

    #kmeans = KMeans(n_clusters=n_clusters, random_state=5, max_iter=5000)
    #kmeans = BinaryHierarchicalClustering(n_clusters=n_clusters)
    kmeans = LatentDirichletAllocation(
        n_components=n_clusters,
        topic_word_prior=0.0001,
        doc_topic_prior=0.01,
        max_iter=20,
        random_state=42
    )
    #kmeans = NMF(n_components=n_clusters, init='random', random_state=42, alpha_H=0.005, l1_ratio=1.0)

    kmeans.fit(X)
    distr = kmeans.transform(X)
    labels = distr.argmax(axis=1)

    cluster_ids, cluster_sizes = np.unique(labels, return_counts=True)
    print(f"Number of elements assigned to each cluster: {cluster_sizes}")
    #fit_and_evaluate(kmeans, X)
    #reblance_clusters(X, kmeans.labels_, n_clusters)
    print("Completed clustering")

    #kmeans.print_common_features(num_nearest=10)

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

def transform_chunk(arg):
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
    bs = 50000
    chunk_batches = [chunks[i:i + bs] for i in range(0, len(chunks), bs)]
    with Pool(processes=60) as pool:
        transformed_batches = pool.map(transform_chunk, [(clu_alg, vectorizer, batch) for batch in chunk_batches])
    centroid_idx = np.concatenate(transformed_batches).argmax(axis=1)
    #centroid_idx = kmeans.predict(X)
    #centroid_idx = kmeans.transform(X).argmax(axis=1)
    return centroid_idx

def main():
    # Get configuration from environment variables or use defaults
    table_name = os.environ.get("TABLE_NAME", "indexed_documents")
    leaf_index_path = os.environ.get("LEAF_INDEX_PATH", "/ssd/umesh/indexes/xtantivy_index_")
    parquet_directory = os.environ.get("PARQUET_DIRECTORY", "/ssd/umesh/cc/")
    num_clusters = int(os.environ.get("NUM_CLUSTERS", "1000"))
    max_chunks = int(os.environ.get("MAX_CHUNKS", "1000000000"))
    commit_batch = int(os.environ.get("COMMIT_BATCH", "3000000"))
    
    custom_es = (
            tantivy.TextAnalyzerBuilder(tokenizer=tantivy.Tokenizer.simple())
            .filter(tantivy.Filter.lowercase())
            .filter(tantivy.Filter.stopword("english"))
            .filter(tantivy.Filter.stemmer("english"))
            .build()
    )

    chunks = select_chunks(parquet_directory, num_clusters * 10)
    filtered_chunks = [" ".join(custom_es.analyze(chunk)) for chunk in chunks]
    kmeans, vectorizer = create_clusters(filtered_chunks, num_clusters, custom_es)

    chunk_dict = {}
    query_dict = {}
    did_dict = {}
    writers = {}

    batch_futures = []
    for ix, (chunk, query) in enumerate(read_chunks_from_parquet(parquet_directory)):
        if ix >= max_chunks:
            break

        #future = executor.submit(process_chunk, chunk, vectorizer, kmeans, custom_es)
        #batch_futures.append((ix, chunk, future))
        #batch_futures.append((ix, chunk, process_chunk(chunk, vectorizer, kmeans, custom_es)))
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
            #c_ids = [0 for _ in chunk_list]
            for (ix_val, chunk_val, q_val), centroid_idx in zip(batch_futures, c_ids):
                #centroid_idx = fut.result()
                #centroid_idx = ix_val % num_clusters;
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
                        writers[idx] = create_index_at_directory(directory_path, custom_es)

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

if __name__ == "__main__":
    main()
