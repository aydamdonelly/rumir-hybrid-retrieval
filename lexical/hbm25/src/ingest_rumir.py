import argparse
import os
import pickle
import sys
from pathlib import Path

# Adjust path to import from lexical/utils
lexical_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(lexical_dir))

from utils.clustering.get_cluster import load_vectorizer_and_model, predict_cluster_for_document
import tantivy

def create_leaf_index_writer(index_path: str):
    """Creates a Tantivy index and returns a writer."""
    os.makedirs(index_path, exist_ok=True)
    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("body", stored=True)
    schema_builder.add_integer_field("doc_id", stored=True)
    schema = schema_builder.build()
    index = tantivy.Index(schema, index_path)
    return index.writer(15_000_000)  # Minimum required heap size

def main():
    parser = argparse.ArgumentParser(description="Ingest corpus and build leaf indices for HBM25.")
    parser.add_argument("--corpus-path", type=Path, required=True, help="Path to the corpus.txt file.")
    parser.add_argument("--leaf-prefix", type=Path, required=True, help="Path prefix for leaf indices.")
    parser.add_argument("--num-clusters", type=int, required=True, help="Number of clusters.")
    parser.add_argument("--vectorizer-path", type=Path, required=True, help="Path to the TF-IDF vectorizer model.")
    parser.add_argument("--kmeans-path", type=Path, required=True, help="Path to the KMeans model.")
    
    args = parser.parse_args()

    print("Loading clustering models...")
    vectorizer, kmeans_model = load_vectorizer_and_model(args.vectorizer_path, args.kmeans_path)
    if not vectorizer or not kmeans_model:
        sys.exit("Could not load clustering models. Exiting.")

    print(f"Processing documents from {args.corpus_path} with on-demand index creation...")
    writers = {}  # Only create writers as needed
    document_buffers = {i: [] for i in range(args.num_clusters)}  # Buffer documents per cluster
    
    with open(args.corpus_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            doc_text = line.strip()
            if not doc_text:
                continue

            # Predict cluster
            cluster_id = predict_cluster_for_document(doc_text, vectorizer, kmeans_model)
            
            if cluster_id is not None and 0 <= cluster_id < args.num_clusters:
                doc_data = {"text": doc_text, "doc_id": i}
                document_buffers[cluster_id].append(doc_data)
                
                # Create writer and flush buffer when it gets large enough
                if len(document_buffers[cluster_id]) >= 5000:
                    if cluster_id not in writers:
                        writers[cluster_id] = create_leaf_index_writer(f"{args.leaf_prefix}{cluster_id}")
                        print(f"Created writer for cluster {cluster_id}")
                    
                    # Add buffered documents to the index
                    for doc_data in document_buffers[cluster_id]:
                        doc = tantivy.Document()
                        doc.add_text("body", doc_data["text"])
                        doc.add_integer("doc_id", doc_data["doc_id"])
                        writers[cluster_id].add_document(doc)
                    
                    document_buffers[cluster_id].clear()

            if (i + 1) % 10000 == 0:
                print(f"Processed {i+1} documents...")

    print("Processing remaining buffered documents...")
    # Process remaining documents in buffers
    for cluster_id, docs in document_buffers.items():
        if docs:
            if cluster_id not in writers:
                writers[cluster_id] = create_leaf_index_writer(f"{args.leaf_prefix}{cluster_id}")
                print(f"Created writer for cluster {cluster_id}")
            
            for doc_data in docs:
                doc = tantivy.Document()
                doc.add_text("body", doc_data["text"])
                doc.add_integer("doc_id", doc_data["doc_id"])
                writers[cluster_id].add_document(doc)

    print("Committing all leaf indices...")
    for cluster_id, writer in writers.items():
        writer.commit()
        print(f"Committed leaf index {cluster_id}.")

    print("✅ Leaf index creation complete.")

if __name__ == "__main__":
    main() 