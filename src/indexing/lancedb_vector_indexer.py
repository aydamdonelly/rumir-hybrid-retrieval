import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import lancedb

from ..config import INDEXING_CONFIG
from ..utils.retry_utils import with_lancedb_retry

logger = logging.getLogger(__name__)


class LanceDBVectorIndexer:

    def __init__(self, db_uri: str = None):
        self.db_uri = db_uri or INDEXING_CONFIG["lancedb_uri"]
        self.db = lancedb.connect(self.db_uri)
        
        # Initialize retry helper
        self.retry_helper = with_lancedb_retry(self.db, INDEXING_CONFIG)
        
        # Load IVFPQ parameters from config
        self.nlist = INDEXING_CONFIG.get("faiss_ivfpq_nlist", 1024)
        self.m = INDEXING_CONFIG.get("faiss_ivfpq_m", 8)
        self.nbits = INDEXING_CONFIG.get("faiss_ivfpq_nbits", 8)
        self.nprobe = INDEXING_CONFIG.get("faiss_ivfpq_nprobe", 128)
        
        logger.info(f"LanceDBVectorIndexer connected to {self.db_uri}")
        logger.info(f"IVFPQ parameters: nlist={self.nlist}, m={self.m}, nbits={self.nbits}, nprobe={self.nprobe}")
    
    def _refresh_connection(self):
        try:
            import lancedb
            self.db = lancedb.connect(self.db_uri)
            # Update retry helper with new connection
            self.retry_helper = with_lancedb_retry(self.db, INDEXING_CONFIG)
        except Exception as e:
            logger.warning(f"Failed to refresh LanceDB connection: {e}")

    def _table_name(self, dataset_name: str) -> str:
        return f"{dataset_name}_vector"

    def list_tables(self) -> List[str]:
        # Force refresh connection to detect new tables
        self._refresh_connection()
            
        try:
            raw_names = self.db.table_names()
            normalized_names = []
            for n in raw_names:
                normalized_names.append(n)
                if n.endswith(".lance"):
                    normalized_names.append(n[:-6])  # strip ".lance"

            seen = set()
            unique_names = []
            for n in normalized_names:
                if n not in seen:
                    seen.add(n)
                    unique_names.append(n)

            lance_paths = Path(self.db_uri).glob("*_vector.lance")
            for p in lance_paths:
                base = p.stem
                if base not in seen:
                    seen.add(base)
                    unique_names.append(base)

            return unique_names
        except Exception as e:
            logger.error(f"Failed to list tables: {e}")
            return []

    def build_index(
        self,
        embeddings: np.ndarray,
        chunks: List[Dict[str, Any]],
        dataset_name: str,
        replace: bool = True,
    ) -> str:

        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Embeddings ({len(embeddings)}) and chunks ({len(chunks)}) length mismatch"
            )

        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        table_name = self._table_name(dataset_name)

        if replace:
            self.retry_helper.drop_table_with_retry(table_name)

        num_vectors = len(embeddings)
        batch_size = 100000
        
        if num_vectors > batch_size:
            logger.info(f"Large dataset detected ({num_vectors:,} vectors)")
            logger.info(f"Processing in batches of {batch_size:,} to avoid memory issues")
            
            first_batch_size = min(batch_size, num_vectors)
            records = []
            for idx in range(first_batch_size):
                embedding, chunk = embeddings[idx], chunks[idx]
                records.append(
                    {
                        "id": idx,
                        "chunk_id": chunk.get("chunk_id", f"{chunk['doc_id']}_0"),
                        "doc_id": chunk["doc_id"],
                        "text": chunk["text"],
                        "vector": embedding.tolist(),
                    }
                )
            
            table = self.retry_helper.create_table_with_retry(table_name, records, mode="overwrite")
            logger.info(f"Created table with first batch: {first_batch_size:,} vectors")
            
            for batch_start in range(batch_size, num_vectors, batch_size):
                batch_end = min(batch_start + batch_size, num_vectors)
                batch_records = []
                
                for idx in range(batch_start, batch_end):
                    embedding, chunk = embeddings[idx], chunks[idx]
                    batch_records.append(
                        {
                            "id": idx,
                            "chunk_id": chunk.get("chunk_id", f"{chunk['doc_id']}_0"),
                            "doc_id": chunk["doc_id"],
                            "text": chunk["text"],
                            "vector": embedding.tolist(),
                        }
                    )
                
                table.add(batch_records)
                logger.info(f"Added batch {batch_start:,}-{batch_end:,}: {len(batch_records):,} vectors")
        else:
            # Small dataset, process normally
            records = []
            for idx, (embedding, chunk) in enumerate(zip(embeddings, chunks)):
                records.append(
                    {
                        "id": idx,
                        "chunk_id": chunk.get("chunk_id", f"{chunk['doc_id']}_0"),
                        "doc_id": chunk["doc_id"],
                        "text": chunk["text"],
                        "vector": embedding.tolist(),
                    }
                )
            
            table = self.retry_helper.create_table_with_retry(table_name, records, mode="overwrite")
            logger.info(f"Created table {table_name} with {len(records):,} vectors")

        logger.info(f"Creating LanceDB IVF_PQ index with parameters from config:")
        logger.info(f"  num_partitions={self.nlist} (nlist), num_sub_vectors={self.m} (m)")
        logger.info(f"  Using cosine metric for L2-normalized embeddings")
        
        table.create_index(
            metric="cosine",
            num_partitions=self.nlist,
            num_sub_vectors=self.m,
            # 8 for PQ bits as standard
        )

        logger.info(
            f"Built LanceDB vector index '{table_name}' with {len(embeddings)} vectors"
        )
        return table_name

    def open_table(self, dataset_name: str):
        base_name = self._table_name(dataset_name)

        self._refresh_connection()

        names = set(self.db.table_names())
        if base_name not in names and f"{base_name}.lance" not in names:
            candidate_path = Path(self.db_uri) / f"{base_name}.lance"
            if candidate_path.exists():
                return self.db.open_table(base_name)
            raise FileNotFoundError(
                f"LanceDB table {base_name} not found in {self.db_uri}. "
                "Run build_index first."
            )

        if base_name in names:
            return self.db.open_table(base_name)
        else:
            return self.db.open_table(base_name)

    def search(
        self,
        query_embedding: np.ndarray,
        dataset_name: str,
        k: int = 10,
        nprobe: int = None,
    ) -> List[Dict[str, Any]]:

        if query_embedding.ndim == 2 and query_embedding.shape[0] == 1:
            query_embedding = query_embedding[0]
        if query_embedding.ndim != 1:
            raise ValueError("query_embedding must be a 1-D vector or (1, d) array")
        query_embedding = query_embedding.astype(np.float32).tolist()

        if nprobe is None:
            nprobe = self.nprobe

        table = self.open_table(dataset_name)
        
        results = (table.search(query_embedding)
                  .metric("cosine")
                  .limit(k)
                  .nprobes(nprobe)
                  .to_list())
        
        logger.debug(f"LanceDB search with nprobes={nprobe}, returned {len(results)} results")
        return results

    def get_table_info(self, dataset_name: str) -> Dict[str, Any]:
        self._refresh_connection()
            
        table = self.open_table(dataset_name)
        return {
            "table_name": table.name,
            "num_rows": table.count_rows(),
            "schema": str(table.schema),
            "index_params": {
                "nlist": self.nlist,
                "m": self.m,
                "nprobe": self.nprobe,
                "metric": "cosine"
            }
        } 