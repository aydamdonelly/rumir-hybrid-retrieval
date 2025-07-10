### Clustering documents using tf-idf vectorizer and mini-batch k-means


1. build_tfidf.py - creates and save a tf-idf vectorizer using a representative subset of the
documents in file (or all the documents). The user may change the values in:
```
    input_file = "corpus.txt"  # Replace with your actual file path
    output_vectorizer_file = "tfidf_vectorizer.pkl"
    sample_percent_per_chunk = 1.00  # use all docs 
    chunk_size_val = 1000  # 1000 documents per chunk
```
- build_tfidf_vocab.py - is similar with build_tfidf.py but uses a fix vocabulary ("vocab.txt").

2. create_and_save_cluster.py - loads the vectorizer saved in 1. and uses minibatch_kmeans to incrementally
cluster the documents in a large corpus(file). It also plots the number of documents in each cluster.
The resulting kmeans model is saved in "kmeans_model.pkl" same folder. The user may change:
```
    input_file = "corpus.txt"  # Replace with your actual file path
    vectorizer_file = "tfidf_vectorizer.pkl"
    num_clusters = 2
    chunk_size = 1000
    output_plot_file = "cluster_distribution.png"
```

3. get_cluster.py - uses the saved vectorizer and kmeans model to find the clusters the new documents
provided belong to.
A sample "corpus.txt" with 30 documents (paragraphs) and a sample "new_documents.txt" with two new documents are provided.

4. sample_usage.py - illustrates how to use the pickled vectorizer and kmeans model and the functionality in get_cluster
to find the best cluster for a new document(s):
```
new_document = "This is a new document about technology and innovation."
predicted_cluster = predict_cluster_for_document(new_document, vectorizer, kmeans_model)
```
Note that: "tfidf_vectorizer_vocab.pkl" and "kmeans_model.pkl" are created using the arxiv parquet files: 43.parquet,
67.parquet and 71.parquet.