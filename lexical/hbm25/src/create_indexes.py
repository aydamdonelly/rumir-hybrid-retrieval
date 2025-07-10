import tantivy
import random
import os
import lancedb
import pyarrow as pa
import concurrent.futures

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def read_vocabulary(file_path):
    with open(file_path, 'r') as file:
        vocabulary = file.read().splitlines()
    return vocabulary

def create_centroids(vocabulary, num_clusters=10, num_words_per_centroid=5):
    centroids = []
    for _ in range(num_clusters):
        centroid = ' '.join(random.choices(vocabulary, k=num_words_per_centroid))
        centroids.append(centroid)
    return centroids

def vectorize_text(text, vectorizer):
    return vectorizer.transform([text]).toarray()

def find_nearest_centroid(document_vector, centroids_vectors):
    similarities = cosine_similarity(document_vector, centroids_vectors)
    nearest_centroid_idx = np.argmax(similarities)
    return nearest_centroid_idx

def create_index_at_directory(index_path):
    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("body", stored=False)
    schema = schema_builder.build()

    index = tantivy.Index(schema, index_path)
    writer = index.writer()
    writer.commit()

def create_writer(index_path):
    index = tantivy.Index.open(index_path)
    writer = index.writer(30_000_000)
    return writer

def generate_document(vocabulary, num_words=500):
    return ' '.join(random.choices(vocabulary, k=num_words))

def generate_documents(vocabulary, terms_per_doc, num_docs):
    documents = []
    for _ in range(num_docs):
        document_text = generate_document(vocabulary, terms_per_doc)
        doc = tantivy.Document()
        doc.add_text("body", document_text)
        documents.append(doc)
    return documents

def main():
    table_name = "indexed_documents"
    num_clusters = 1
    num_docs = 1_000_000_000
    leaf_index_path = "indexes/xtantivy_index_"
    terms_per_doc = 100

    vocabulary = read_vocabulary("vocab.txt")
    db = lancedb.connect(uri="data/sample-lancedb")

    #if table_name in db.table_names():
    #    db.drop_table(table_name)

    #arrow_schema = pa.schema([
    #    ("text", pa.string())
    #])

    #db.create_table(table_name, schema=arrow_schema)

    #centroids = create_centroids(vocabulary, num_clusters=num_clusters, num_words_per_centroid=5)
    #vectorizer = TfidfVectorizer()
    #centroids_vectors = vectorizer.fit_transform(centroids).toarray()

    for i in range(num_clusters):
        directory_path = f"{leaf_index_path}{i}"
        os.makedirs(directory_path, exist_ok=True)
        create_index_at_directory(directory_path)

        index_path = f"{leaf_index_path}{i}"
        writer = create_writer(index_path)

        docs_per_cluster = num_docs // num_clusters
        docs_per_batch = 100000
        docs_per_thread = 100

        for _ in range(docs_per_cluster // docs_per_batch):
            with concurrent.futures.ThreadPoolExecutor(max_workers=1000) as executor:
                futures = [
                    executor.submit(generate_documents, vocabulary, terms_per_doc, docs_per_thread)
                    for _ in range(docs_per_batch // docs_per_thread)
                ]

                for future in concurrent.futures.as_completed(futures):
                    documents = future.result()
                    for doc in documents:
                        writer.add_document(doc)

                writer.commit()
                print(f"Committed {docs_per_batch} documents to writer {i}")

    print(f"Created {num_clusters} indexes at different directory paths and stored documents in LanceDB")

if __name__ == "__main__":
    main()
