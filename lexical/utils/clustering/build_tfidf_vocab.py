import os
import pickle
import random
from sklearn.feature_extraction.text import TfidfVectorizer

def build_and_save_tfidf_from_chunked_sample(input_filepath, output_vectorizer_path="tfidf_vectorizer.pkl", sample_percentage_per_chunk=0.1, chunk_size=1000, random_seed=42):
    """
    Builds a TF-IDF vectorizer by reading the input file in chunks (the entire corpus may not fit in RAM)
    and randomly sampling a percentage of documents from each chunk (can be 100%), and fitting the
    vectorizer on the combined sample.

    """
    random.seed(random_seed)
    overall_sample = []

    try:
        with open(input_filepath, 'r', encoding='utf-8') as f:
            chunk_number = 0
            while True:
                chunk = [f.readline().strip() for _ in range(chunk_size)]
                chunk = [doc for doc in chunk if doc]
                if not chunk:
                    break

                chunk_number += 1
                sample_size_in_chunk = int(len(chunk) * sample_percentage_per_chunk)
                if sample_size_in_chunk > 0:
                    sampled_from_chunk = random.sample(chunk, sample_size_in_chunk)
                    overall_sample.extend(sampled_from_chunk)
                    print(f"Sampled {len(sampled_from_chunk)} documents from chunk {chunk_number} (Total sample size: {len(overall_sample)})")

    except FileNotFoundError:
        print(f"Error: File not found at {input_filepath}")
        return
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return

    if not overall_sample:
        print("Error: No documents were sampled.")
        return

    print("\nBuilding TF-IDF vectorizer on the collected sample.")
    #-------------------------------------------------------------
    # Load your vocabulary file (same as above)
    with open(vocabulary_file_path, 'r') as f:
        fixed_vocabulary = [line.strip() for line in f]
        #fixed_vocabulary = [line.strip().lower() for line in f]

    # Instantiate the TfidfVectorizer with the fixed vocabulary
    tfidf_vectorizer = TfidfVectorizer(stop_words='english', vocabulary=fixed_vocabulary, lowercase=False)
    tfidf_vectorizer.fit(overall_sample)   
    #------------------------------------------------------------
    print("Fitted TF-IDF vectorizer on the sampled data.")
    print(f"Number of features in the vectorizer: {len(tfidf_vectorizer.vocabulary_)}")  # Print the number of features
    
    # Save the fitted vectorizer
    with open(output_vectorizer_path, 'wb') as f:
        pickle.dump(tfidf_vectorizer, f)
    print(f"Fitted TF-IDF vectorizer saved to: {output_vectorizer_path}")

if __name__ == "__main__":
    #input_file = "corpus.txt"
    input_file = "/Users/cornel/__2025/_A_Hybrid_Search/_Clustering/43_67_71.txt"  # Replace with your actual file path    
    output_vectorizer_file = "tfidf_vectorizer_vocab.pkl"
    sample_percent_per_chunk = 1.0 #0.01  # use sample of docs 
    chunk_size_val = 10000  # 1000 documents per chunk
    vocabulary_file_path = 'vocab.txt'
    
    build_and_save_tfidf_from_chunked_sample(input_file, output_vectorizer_file, sample_percent_per_chunk, chunk_size_val)
    
