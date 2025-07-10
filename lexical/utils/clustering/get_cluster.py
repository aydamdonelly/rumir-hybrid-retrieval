# get-cluster.py - predict new document classes

import pickle
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans

def load_vectorizer_and_model(vectorizer_path="tfidf_vectorizer.pkl", model_path="kmeans_model.pkl"):
    """
    Loads the pickled TF-IDF vectorizer and KMeans model.
    """
    vectorizer = None
    kmeans_model = None
    try:
        with open(vectorizer_path, 'rb') as f:
            vectorizer = pickle.load(f)
        print(f"Loaded TF-IDF vectorizer from: {vectorizer_path}")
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

def predict_cluster_for_document(new_document, vectorizer, kmeans_model):
    """
    Vectorizes a new document and predicts the closest cluster using the loaded model.
    """
    try:
        new_doc_vector = vectorizer.transform([new_document])
        predicted_cluster = kmeans_model.predict(new_doc_vector)[0]
        return predicted_cluster
        #centroid = kmeans_model.cluster_centers_[predicted_cluster]
        #distance = np.linalg.norm(new_doc_vector.toarray() - centroid)
        #return predicted_cluster, distance
    except Exception as e:
        print(f"Error predicting cluster: {e}")
        return None, None

if __name__ == "__main__":
    vectorizer_path = "tfidf_vectorizer_vocab.pkl"
    model_path = "kmeans_model.pkl"
    new_documents_file = sys.argv[1] if len(sys.argv) > 1 else "new_documents.txt"

    vectorizer, kmeans_model = load_vectorizer_and_model(vectorizer_path, model_path)

    if vectorizer and kmeans_model:
        try:
            with open(new_documents_file, 'r', encoding='utf-8') as f:
                for doc_id, line in enumerate(f, 1):
                    new_document = line.strip()
                    if new_document:
                        predicted_cluster = predict_cluster_for_document(new_document, vectorizer, kmeans_model)
                        #predicted_cluster, distance = predict_cluster_for_document(new_document, vectorizer, kmeans_model)
                        if predicted_cluster is not None:
                            print(f"DocId {doc_id}, class {predicted_cluster}, distance {distance:.4f}")
                        else:
                            print(f"DocId {doc_id}, could not predict cluster.")
        except FileNotFoundError:
            print(f"Error: New documents file not found at {new_documents_file}")
        except Exception as e:
            print(f"An error occurred while processing the new documents file: {e}")
    else:
        print("Failed to load vectorizer or KMeans model. Cannot predict new documents.")
        
