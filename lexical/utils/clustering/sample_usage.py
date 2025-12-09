# sample_usage.py
import pickle
from get_cluster import load_vectorizer_and_model, predict_cluster_for_document

if __name__ == "__main__":
    # Define the paths to your pickled vectorizer and model files
    vectorizer_file = "tfidf_vectorizer_vocab.pkl"
    model_file = "kmeans_model.pkl"

    # Load the vectorizer and KMeans model
    vectorizer, kmeans_model = load_vectorizer_and_model(vectorizer_file, model_file)

    if vectorizer and kmeans_model:
        # Example of a new document you want to classify
        new_document = "This is a new document about technology and innovation."

        # Predict the cluster for the new document
        #predicted_cluster, distance = predict_cluster_for_document(new_document, vectorizer, kmeans_model)
        predicted_cluster = predict_cluster_for_document(new_document, vectorizer, kmeans_model)

        if predicted_cluster is not None:
            print(f"The predicted cluster for the document is: {predicted_cluster}")
            #print(f"Distance to the cluster centroid: {distance:.4f}")
        else:
            print("Could not predict the cluster for the document.")
    else:
        print("Failed to load the necessary models. Please ensure the pickle files are in the correct location.")
        
