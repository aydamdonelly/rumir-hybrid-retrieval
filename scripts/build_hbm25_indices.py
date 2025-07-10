#!/usr/bin/env python3
"""
Index Building Script for Hierarchical BM25

Builds the necessary indices for the HierarchicalBM25Retriever by calling
the components in the 'lexical' directory.
"""

import argparse
import sys
from pathlib import Path
import subprocess
import pickle
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR, PROJECT_ROOT
from src.utils import setup_logging, load_data

def main():
    parser = argparse.ArgumentParser(description="Build indices for Hierarchical BM25")
    parser.add_argument("--datasets", nargs="+", required=True,
                       choices=list(ALL_DATASETS.keys()),
                       help="Dataset(s) to build indices for")
    parser.add_argument("--num-clusters", type=int, default=100,
                       help="Number of clusters (leaf indexes) to create.")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")

    args = parser.parse_args()
    setup_logging(args.log_level)

    for dataset_name in args.datasets:
        print(f"\n{'='*60}")
        print(f"PROCESSING DATASET FOR HBM25: {dataset_name.upper()}")
        print(f"{'='*60}")
        
        try:
            build_for_dataset(dataset_name, args.num_clusters)
        except Exception as e:
            print(f"❌ Error building HBM25 index for {dataset_name}: {e}")
            import traceback
            traceback.print_exc()

def build_for_dataset(dataset_name: str, num_clusters: int):
    """Orchestrates the index building process for a single dataset."""
    
    lexical_dir = PROJECT_ROOT / "lexical"
    hbm25_dir = lexical_dir / "hbm25"
    clustering_dir = lexical_dir / "utils" / "clustering"
    
    # Define paths
    dataset_results_dir = RESULTS_DIR / dataset_name
    corpus_path = dataset_results_dir / "corpus.pkl"
    chunks_path = dataset_results_dir / "chunks.pkl"
    
    index_output_dir = hbm25_dir / "indexes" / dataset_name
    index_output_dir.mkdir(parents=True, exist_ok=True)
    
    corpus_txt_path = clustering_dir / "corpus.txt"
    id_mapping_path = index_output_dir / "id_mapping.pkl"

    # 1. Load RUMIR corpus and prepare data
    print("Step 1: Preparing data for lexical tools...")
    if not corpus_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(f"Processed data not found for {dataset_name}. Run prepare_datasets.py first.")
    
    chunks = load_data(chunks_path)
    
    # Write chunks to corpus.txt for clustering
    with open(corpus_txt_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk['text'].replace("\n", " ") + "\n")
            
    # Create and save ID mapping
    id_mapping = {i: {"chunk_id": chunk['chunk_id'], "doc_id": chunk['doc_id']} for i, chunk in enumerate(chunks)}
    with open(id_mapping_path, "wb") as f:
        pickle.dump(id_mapping, f)

    print(f"✅ Wrote {len(chunks)} chunks to {corpus_txt_path}")
    print(f"✅ Saved ID mapping to {id_mapping_path}")

    # 2. Run clustering scripts
    print("\nStep 2: Running clustering scripts...")
    
    # Build TF-IDF vectorizer
    subprocess.run(
        [sys.executable, str(clustering_dir / "build_tfidf.py")],
        check=True,
        cwd=clustering_dir
    )
    
    # Create clusters
    subprocess.run(
        [sys.executable, str(clustering_dir / "create_and_save_cluster.py")],
        check=True,
        cwd=clustering_dir
    )
    print("✅ Clustering models created.")

    # 3. Build leaf indices
    print("\nStep 3: Building leaf indices...")
    ingest_script_path = hbm25_dir / "src" / "ingest_rumir.py"
    leaf_index_prefix = index_output_dir / f"leaf"
    vectorizer_path = clustering_dir / "tfidf_vectorizer.pkl"
    kmeans_path = clustering_dir / "kmeans_model.pkl"

    leaf_command = [
        sys.executable, str(ingest_script_path),
        "--corpus-path", str(corpus_txt_path),
        "--leaf-prefix", str(leaf_index_prefix),
        "--num-clusters", str(num_clusters),
        "--vectorizer-path", str(vectorizer_path),
        "--kmeans-path", str(kmeans_path)
    ]
    subprocess.run(leaf_command, check=True, cwd=hbm25_dir)
    print("✅ Leaf indices created.")

    # 4. Build root index
    print("\nStep 4: Building root index...")
    binary_path = hbm25_dir / "target" / "release" / "tantivy_ops"
    root_index_path = index_output_dir / "root_index"
    terms_per_cluster = 200000  # As per original script logic

    # Remove existing root index if it exists
    if root_index_path.exists():
        import shutil
        shutil.rmtree(root_index_path)
        print(f"✅ Removed existing root index at {root_index_path}")

    root_command = [
        str(binary_path),
        "create_root",
        str(leaf_index_prefix),
        str(root_index_path),
        str(num_clusters),
        str(terms_per_cluster)
    ]
    subprocess.run(root_command, check=True, cwd=hbm25_dir)
    print("✅ Root index created.")

    # 5. Save metadata
    metadata_path = index_output_dir / "metadata.json"
    metadata = {"num_clusters": num_clusters}
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)
    print(f"✅ Saved metadata to {metadata_path}")


    print(f"\n✅ Successfully prepared dataset {dataset_name} for HBM25.")

if __name__ == "__main__":
    main() 