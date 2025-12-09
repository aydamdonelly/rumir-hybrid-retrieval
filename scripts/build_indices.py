#!/usr/bin/env python3
"""Build BM25 and IVFPQ (LanceDB IVF-PQ) indices for RUMIR datasets."""

import argparse
import sys
import time
from pathlib import Path

# Ensure project modules are importable when the script is invoked directly
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR
from src.indexing import BM25Indexer, LanceDBVectorIndexer
from src.utils import setup_logging, load_data


def load_processed_artifacts(dataset_name: str):
    """Load chunk/document metadata and embeddings for a dataset."""
    dataset_dir = RESULTS_DIR / dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}. "
            f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}"
        )

    # Try both naming conventions (documents.pkl is newer, chunks.pkl is legacy)
    documents_file = dataset_dir / "documents.pkl"
    chunks_file = dataset_dir / "chunks.pkl"
    embeddings_file = dataset_dir / "chunk_embeddings.pkl"

    # Use documents.pkl if it exists, otherwise fall back to chunks.pkl
    if documents_file.exists():
        data_file = documents_file
    elif chunks_file.exists():
        data_file = chunks_file
    else:
        raise FileNotFoundError(
            f"Neither documents.pkl nor chunks.pkl found in: {dataset_dir}. "
            f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}"
        )
    
    if not embeddings_file.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {embeddings_file}. "
            f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name} --embed"
        )

    chunks = load_data(data_file)
    embeddings = load_data(embeddings_file)

    return chunks, embeddings


def build_bm25_index(chunks, dataset_name: str) -> str:
    bm25_indexer = BM25Indexer()
    start = time.time()
    table_name = bm25_indexer.build_index(chunks, dataset_name)
    elapsed = time.time() - start
    print(f"✅ Built BM25 index for {dataset_name} in {elapsed:.2f}s")
    return table_name


def build_ivfpq_index(embeddings, chunks, dataset_name: str) -> str:
    vector_indexer = LanceDBVectorIndexer()
    start = time.time()
    table_name = vector_indexer.build_index(embeddings, chunks, dataset_name)
    elapsed = time.time() - start
    print(f"✅ Built IVFPQ (LanceDB) index for {dataset_name} in {elapsed:.2f}s")
    return table_name


def test_indices(dataset_name: str, bm25_table: str, ivfpq_table: str):
    """Run lightweight sanity checks on the freshly built indices."""
    print(f"\n🧪 Testing indices for {dataset_name}...")
    test_query = "covid vaccine effectiveness"

    try:
        bm25_indexer = BM25Indexer()
        bm25_indexer._refresh_connection()
        results = bm25_indexer.search(test_query, bm25_table, limit=3)
        print(f"   BM25 search returned {len(results)} results")
    except Exception as exc:
        print(f"   ⚠️  BM25 test failed: {exc}")

    try:
        vector_indexer = LanceDBVectorIndexer()
        vector_indexer._refresh_connection()
        dataset_dir = RESULTS_DIR / dataset_name
        embeddings = load_data(dataset_dir / "chunk_embeddings.pkl")
        sample = embeddings[0:1]
        results = vector_indexer.search(sample, dataset_name, k=3)
        print(f"   IVFPQ search returned {len(results)} results")
    except Exception as exc:
        print(f"   ⚠️  IVFPQ test failed: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Build BM25 + IVFPQ indices")
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        choices=list(ALL_DATASETS.keys()),
        help="Dataset(s) to process",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    args = parser.parse_args()

    setup_logging(args.log_level)

    dataset_names = args.datasets
    print("=" * 60)
    print("Building BM25 + IVFPQ indices")
    print("Datasets:", ", ".join(dataset_names))
    print("=" * 60)

    successes = {}
    failures = []

    for dataset_name in dataset_names:
        print(f"\n🔄 Processing {dataset_name}...")
        try:
            chunks, embeddings = load_processed_artifacts(dataset_name)
            print(f"   Loaded {len(chunks)} chunks and embeddings tensor with shape {getattr(embeddings, 'shape', 'unknown')}")

            bm25_table = build_bm25_index(chunks, dataset_name)
            ivfpq_table = build_ivfpq_index(embeddings, chunks, dataset_name)

            successes[dataset_name] = {
                "bm25": bm25_table,
                "ivfpq": ivfpq_table,
            }
        except Exception as exc:
            print(f"❌ Failed to build indices for {dataset_name}: {exc}")
            failures.append(dataset_name)

    print("\n" + "=" * 60)
    print("Index building complete")
    print(f"Successful datasets: {len(successes)}")
    print(f"Failed datasets: {len(failures)}")

    if successes:
        for dataset_name, results in successes.items():
            print(f"\n  📁 {dataset_name}")
            print(f"     BM25 table : {results['bm25']}")
            print(f"     IVFPQ table: {results['ivfpq']}")

        # Run sanity test on the first successful dataset
        first_dataset = next(iter(successes.keys()))
        tables = successes[first_dataset]
        test_indices(first_dataset, tables["bm25"], tables["ivfpq"])

    if failures:
        print(f"\n❌ Datasets requiring attention: {', '.join(failures)}")


if __name__ == "__main__":  # pragma: no cover
    main()
