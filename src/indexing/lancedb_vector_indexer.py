"""
LanceDB Vector Indexer for Dense Vector Search

Builds and queries vector indices stored in LanceDB tables. This indexer is
intended to replace FAISS for environments where LanceDB is already used for
BM25 and simplifies deployment by relying on a single storage backend.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import lancedb

from ..config import INDEXING_CONFIG

logger = logging.getLogger(__name__)


class LanceDBVectorIndexer:
    """Vector indexer using LanceDB native ANN capabilities."""

    def __init__(self, db_uri: str = None):
        """Initialise the indexer and open (or create) the LanceDB database."""
        self.db_uri = db_uri or INDEXING_CONFIG["lancedb_uri"]
        self.db = lancedb.connect(self.db_uri)
        logger.info(f"LanceDBVectorIndexer connected to {self.db_uri}")

    # ---------------------------------------------------------------------
    # Table helpers
    # ---------------------------------------------------------------------

    def _table_name(self, dataset_name: str) -> str:
        return f"{dataset_name}_vector"

    def list_tables(self) -> List[str]:
        """Return all tables inside the current LanceDB database."""
        return self.db.table_names()

    # ---------------------------------------------------------------------
    # Build index
    # ---------------------------------------------------------------------

    def build_index(
        self,
        embeddings: np.ndarray,
        chunks: List[Dict[str, Any]],
        dataset_name: str,
        replace: bool = True,
    ) -> str:
        """Build or replace a LanceDB vector table for *dataset_name*.

        Parameters
        ----------
        embeddings : np.ndarray
            Dense embeddings (N, d) in float32.
        chunks : list[dict]
            Metadata entries aligned with *embeddings*.
        dataset_name : str
            Dataset identifier; will determine table name.
        replace : bool
            Drop existing table when True.
        """
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Embeddings ({len(embeddings)}) and chunks ({len(chunks)}) length mismatch"
            )

        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        table_name = self._table_name(dataset_name)

        # Remove existing table if requested
        if replace and table_name in self.db.table_names():
            logger.info(f"Dropping existing LanceDB table {table_name}")
            self.db.drop_table(table_name)

        # Prepare records – store only required fields to keep table lean
        records = []
        for idx, (embedding, chunk) in enumerate(zip(embeddings, chunks)):
            records.append(
                {
                    "id": idx,
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "text": chunk["text"],
                    "vector": embedding.tolist(),
                }
            )

        table = self.db.create_table(table_name, data=records)

        # Create vector index – use cosine metric which is common for
        # L2-normalised Granite embeddings (cosine distance = 1 − cosine sim).
        logger.info("Creating LanceDB vector index (metric=cosine, nsub=16)")
        table.create_index(
            "vector",
            metric="cosine",
            num_partitions=256,  # analogous to nlist
            num_sub_vectors=16,  # PQ partitions (defaults reasonable)
            replace=True,
        )

        logger.info(
            f"Built LanceDB vector index '{table_name}' with {len(embeddings)} vectors"
        )
        return table_name

    # ------------------------------------------------------------------
    # Load helpers
    # ------------------------------------------------------------------

    def open_table(self, dataset_name: str):
        table_name = self._table_name(dataset_name)
        if table_name not in self.db.table_names():
            raise FileNotFoundError(
                f"LanceDB table {table_name} not found in {self.db_uri}. "
                "Run build_index first."
            )
        return self.db.open_table(table_name)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: np.ndarray,
        dataset_name: str,
        k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Search the table for nearest neighbours.

        Returns list of records ordered by similarity (cosine). Each record
        includes the *_distance* key returned by LanceDB.
        """
        if query_embedding.ndim == 2 and query_embedding.shape[0] == 1:
            query_embedding = query_embedding[0]
        if query_embedding.ndim != 1:
            raise ValueError("query_embedding must be a 1-D vector or (1, d) array")
        query_embedding = query_embedding.astype(np.float32).tolist()

        table = self.open_table(dataset_name)
        results = table.search(query_embedding).metric("cosine").limit(k).to_list()
        return results

    def get_table_info(self, dataset_name: str) -> Dict[str, Any]:
        table = self.open_table(dataset_name)
        return {
            "table_name": table.name,
            "num_rows": table.count_rows(),
            "schema": str(table.schema),
        } 