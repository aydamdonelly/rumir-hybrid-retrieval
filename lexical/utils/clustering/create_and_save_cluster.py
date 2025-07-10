import os
import pickle
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans
import numpy as np

def cluster_with_saved_tfidf(input_filepath, vectorizer_path, n_clusters, chunk_size=1000, max_iter=100, random_state=42):
    """
    Loads a pre-trained TF-IDF vectorizer, transforms documents in chunks (not all may fit in RAM),
    and performs MiniBatchKMeans clustering.

    Args:
        input_filepath (str): Path to the text corpus where each line is a document.
        n_clusters (int): The desired number of topic clusters.
        chunk_size (int): The number of documents to process in each memory chunk.
        max_iter (int): Maximum number of iterations for MiniBatchKMeans.

    Returns: A dictionary where keys are cluster IDs and values are lists of document IDs.
    """
    vectorizer = None
    kmeans_model = None
    try:
        with open(vectorizer_path, 'rb') as f:
            vectorizer = pickle.load(f)
        print(f"Loaded TF-IDF vectorizer from: {vectorizer_path}")
        print(f"Number of features in the loaded vectorizer: {len(vectorizer.vocabulary_)}")
    except FileNotFoundError:
        print(f"Error: Vectorizer file not found at {vectorizer_path}")
        return None, None, None
    except Exception as e:
        print(f"An error occurred while loading the vectorizer: {e}")
        return None, None, None

    minibatch_kmeans = MiniBatchKMeans(n_clusters=n_clusters, init='k-means++',
                                      max_iter=max_iter, batch_size=chunk_size,
                                       random_state=random_state, reassignment_ratio=0.02) #was 0.1

    cluster_assignments = {i: [] for i in range(n_clusters)}
    processed_count = 0

    try:
        with open(input_filepath, 'r', encoding='utf-8') as f:
            while True:
                chunk = [f.readline().strip() for _ in range(chunk_size)]
                chunk = [doc for doc in chunk if doc]
                if not chunk:
                    break

                print(f"Processing and clustering documents {processed_count + 1} to {processed_count + len(chunk)}")

                # Transform the current chunk using the loaded vectorizer
                X_chunk = vectorizer.transform(chunk)

                # Train MiniBatchKMeans on the current chunk
                minibatch_kmeans = minibatch_kmeans.partial_fit(X_chunk)

                # Predict cluster assignments for the chunk
                chunk_labels = minibatch_kmeans.predict(X_chunk)

                # Assign document IDs to clusters
                for i, label in enumerate(chunk_labels):
                    cluster_assignments[label].append(processed_count + i)

                processed_count += len(chunk)

    except FileNotFoundError:
        print(f"Error: File not found at {input_filepath}")
        return None, None, None
    except Exception as e:
        print(f"An error occurred during clustering: {e}")
        return None, None, None

    print("\nMiniBatchKMeans training complete.")
    # let's save the model
    model_path = "kmeans_model.pkl"
    try:
        with open(model_path, 'wb') as f:
            pickle.dump(minibatch_kmeans, f)
        print(f"Trained KMeans model saved to: {model_path}")
    except Exception as e:
        print(f"Error saving KMeans model: {e}")
    
    return cluster_assignments


def plot_cluster_sizes(cluster_results, output_filepath="cluster_sizes.png", step=5):
    """
    Plots the size of each cluster and saves the plot to a file.

    """
    cluster_ids = sorted(cluster_results.keys())
    cluster_sizes = [len(cluster_results[cluster_id]) for cluster_id in cluster_ids]

    plt.figure(figsize=(10, 6))
    plt.bar(cluster_ids, cluster_sizes, color='skyblue')
    plt.xlabel("Cluster ID")
    plt.ylabel("Number of Documents")
    plt.title("Distribution of Documents Across Clusters")
    # Customize x-axis ticks
    xticks_positions = range(0, max(cluster_ids) + 1, step)
    plt.xticks(xticks_positions)
    plt.grid(axis='y', linestyle='--')
    plt.tight_layout()

    # Save the plot to a file
    plt.savefig(output_filepath)
    print(f"Cluster size plot saved to: {output_filepath}")
    plt.close()

if __name__ == "__main__":
    #input_file = "corpus.txt"  # Replace with your actual file path
    input_file = "corpus.txt"  # Replace with your actual file path    
    vectorizer_file = "tfidf_vectorizer_vocab.pkl"
    num_clusters = 100
    chunk_size = 10000
    output_plot_file = "cluster_distribution.png"

    # Cluster the documents and save the model
    result = cluster_and_save_model(input_file, vectorizer_file, output_model_file, num_clusters=num_clusters, chunk_size=chunk_size)
    cluster_results, kmeans_model = result if isinstance(result, tuple) else (result, None)
    
    # Plot the cluster distribution
    if isinstance(cluster_results, dict):
        plot_cluster_distribution(cluster_results, output_plot_file)
    
        # Print a summary of documents in each cluster
        print("\nCluster Summary:")
        for cluster_id, doc_ids in cluster_results.items():
            print(f"  Cluster {cluster_id}: {len(doc_ids)} documents")
    else:
        print(f"Could not generate cluster summary. Result type: {type(cluster_results)}")


            
