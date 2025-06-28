# RUMIR: Research Codebase for Modular Information Retrieval

A comprehensive, research-oriented information retrieval system built for flexibility, extensibility, and reproducible evaluation on BEIR datasets.

## Table of Contents
- [System Overview](#system-overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Complete Usage Guide](#complete-usage-guide)
- [Adding New Retrieval Methods](#adding-new-retrieval-methods)
- [Configuration System](#configuration-system)
- [Evaluation System](#evaluation-system)
- [Cross-Encoders](#cross-encoders)
- [File Structure](#file-structure)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Research Usage](#research-usage)

## System Overview

RUMIR provides:
- **3 Retrieval Methods**: BM25 (enhanced), Semantic (IBM Granite), RRF Fusion
- **2 Cross-Encoders**: NVIDIA API (nv-rerankqa-mistral-4b-v3), Local MiniLM-L12-v2
- **8 BEIR Datasets**: OOD (msmarco, trec-covid, fiqa, quora, scidocs), ID (nq, hotpotqa, fever)
- **Standard IR Metrics**: NDCG@k, MRR@k, Precision@k, Recall@k
- **Modular Design**: Easy to add new retrievers via registry system

## Architecture

```
RUMIR System Architecture
├── Data Pipeline
│   ├── BEIR DataLoader → Automatic dataset downloading
│   ├── TextChunker → 256-word chunks, 50-word overlap
│   └── GraniteEmbedder → IBM Granite 30M embeddings
├── Indexing Layer
│   ├── BM25Indexer → LanceDB + Tantivy FTS (stemming + stopwords)
│   └── FAISSIndexer → FlatL2 with GPU acceleration
├── Retrieval Layer
│   ├── BM25Retriever → Enhanced lexical search
│   ├── SemanticRetriever → Dense embedding search
│   └── RRFRetriever → Reciprocal Rank Fusion
├── Evaluation Layer
│   ├── IRMetrics → Standard metrics computation
│   ├── CrossEncoders → NVIDIA + MiniLM (separate statistics)
│   └── RUMIREvaluator → Orchestrates evaluation
└── Registry System → Easy method registration
```

## Installation

### Requirements
- Python 3.8+
- CUDA (optional, for GPU acceleration)
- 16GB+ RAM recommended
- 50GB+ disk space for datasets

### Setup
```bash
# Clone repository
git clone https://github.com/yourusername/rumir.git
cd rumir

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For GPU support (optional but recommended)
pip uninstall faiss-cpu
pip install faiss-gpu

# Test setup
python scripts/test_setup.py
```

## Quick Start

```bash
# 1. Prepare a dataset (downloads BEIR data, chunks, embeds)
python scripts/prepare_datasets.py --datasets trec-covid --embed

# 2. Build indices (BM25 and FAISS)
python scripts/build_indices.py --dataset trec-covid --all-types

# 3. Test retrieval
python scripts/test_retrieval.py --dataset trec-covid --compare

# 4. Run evaluation
python scripts/evaluate_retrieval.py --datasets trec-covid --max-queries 50
```

## Complete Usage Guide

### 1. Dataset Preparation

```bash
# Single dataset with embeddings
python scripts/prepare_datasets.py --datasets trec-covid --embed

# Multiple datasets
python scripts/prepare_datasets.py --datasets trec-covid scidocs fiqa --embed

# All configured datasets
python scripts/prepare_datasets.py --all --embed

# Skip embeddings (faster, but can't use semantic search)
python scripts/prepare_datasets.py --datasets trec-covid --no-embed

# Custom chunking parameters
python scripts/prepare_datasets.py --datasets trec-covid --chunk-size 512 --overlap 100
```

**What happens:**
1. Downloads BEIR dataset from official source
2. Chunks documents (default: 256 words, 50 overlap)
3. Generates IBM Granite embeddings for chunks and queries
4. Saves to `results/{dataset_name}/`:
   - `corpus.pkl` - Original BEIR corpus
   - `queries.pkl` - Original queries
   - `qrels.pkl` - Relevance judgments
   - `chunks.pkl` - Processed chunks
   - `chunk_embeddings.pkl` - Chunk embeddings
   - `query_embeddings.pkl` - Query embeddings

### 2. Index Building

```bash
# Build all indices
python scripts/build_indices.py --dataset trec-covid --all-types

# Build only BM25
python scripts/build_indices.py --dataset trec-covid --bm25-only

# Build only FAISS
python scripts/build_indices.py --dataset trec-covid --faiss-only
```

**Indices created:**
- **BM25**: LanceDB table with Tantivy FTS in `/tmp/rumir_lancedb/`
- **FAISS**: FlatL2 index in `results/faiss_indices/{dataset}_FlatL2/`

### 3. Retrieval Testing

```bash
# Test all methods with comparison
python scripts/test_retrieval.py --dataset trec-covid --compare

# Test specific method
python scripts/test_retrieval.py --dataset trec-covid --method bm25

# Custom query
python scripts/test_retrieval.py --dataset trec-covid \
  --query "effectiveness of remdesivir" --top-k 20

# Analyze RRF fusion behavior
python scripts/test_retrieval.py --dataset trec-covid --analyze-rrf
```

### 4. Comprehensive Evaluation

```bash
# List available retrievers
python scripts/evaluate_retrieval.py --list-retrievers

# Single dataset evaluation
python scripts/evaluate_retrieval.py --datasets trec-covid \
  --max-queries 100 --top-k 1000 --k-values 5 10 20

# Multi-dataset evaluation
python scripts/evaluate_retrieval.py --datasets trec-covid scidocs fiqa \
  --max-queries 50 --k-values 10 20

# Specific retrievers only
python scripts/evaluate_retrieval.py --datasets trec-covid \
  --retrievers bm25 semantic

# Without cross-encoders (faster)
python scripts/evaluate_retrieval.py --datasets trec-covid \
  --no-cross-encoders

# MiniLM only (no NVIDIA API)
python scripts/evaluate_retrieval.py --datasets trec-covid \
  --minilm-only

# Single query comparison
python scripts/evaluate_retrieval.py --datasets trec-covid \
  --query "covid vaccine effectiveness" --compare-only
```

**Output files:**
- `evaluation_summary_{timestamp}.json` - Clean summary table
- `evaluation_detailed_{timestamp}.json` - Full results with per-query data

### Understanding Evaluation Parameters

- **`--top-k 1000`**: How many results each retriever fetches
- **`--k-values 5 10 20`**: Which k values to compute metrics for
- **`--max-queries 100`**: Sample 100 queries (reproducible with seed=42)

Example: `--top-k 1000 --k-values 10 20` means:
- Each retriever gets 1000 results per query
- Metrics computed for top-10 and top-20
- Summary shows metrics for first k value (10)

## Adding New Retrieval Methods

### Method 1: Using the Decorator

```python
# src/retrieval/my_retriever.py
from src.retrieval import BaseRetriever, register_retriever
import numpy as np

@register_retriever(
    name="my_awesome_retriever",
    description="My awesome neural retrieval method",
    category="neural",  # Options: lexical, semantic, hybrid, neural
    dependencies=["my_custom_index", "embeddings"]
)
class MyAwesomeRetriever(BaseRetriever):
    def __init__(self, dataset_name: str, **kwargs):
        super().__init__(dataset_name, **kwargs)
        # Your initialization code
        self.model = self._load_model()
        self.index = self._load_index(dataset_name)
    
    def search(self, query: str, top_k: int = 10, **kwargs):
        # Your search implementation
        # Must return List[Dict] with these keys:
        results = []
        
        # Your retrieval logic here
        embeddings = self.model.encode(query)
        scores, indices = self.index.search(embeddings, top_k)
        
        for i, (score, idx) in enumerate(zip(scores, indices)):
            results.append({
                "chunk_id": f"chunk_{idx}",
                "doc_id": f"doc_{idx}",
                "text": self.get_chunk_text(idx),
                "score": float(score),
                # Optional metadata
                "my_custom_field": "value"
            })
        
        return results
    
    def get_retriever_info(self):
        return {
            "retriever_type": "MyAwesome",
            "dataset_name": self.dataset_name,
            "model_info": str(self.model),
            "index_info": str(self.index)
        }
```

### Method 2: Manual Registration

```python
# In your script or module
from src.retrieval import retriever_registry
from my_module import MyRetriever

retriever_registry.register(
    name="my_retriever",
    retriever_class=MyRetriever,
    description="My custom retriever",
    category="hybrid",
    dependencies=["custom_index"]
)
```

### Your Retriever is Now Available!

```bash
# List retrievers (yours will appear)
python scripts/evaluate_retrieval.py --list-retrievers

# Use in evaluation
python scripts/evaluate_retrieval.py --datasets trec-covid \
  --retrievers bm25 semantic my_awesome_retriever
```

## Configuration System

### Main Configuration (`src/config/settings.py`)

```python
# Chunking parameters
CHUNKING_CONFIG = {
    "chunk_size": 256,      # Words per chunk
    "overlap": 50,          # Word overlap
    "min_chunk_size": 50,   # Minimum chunk size
}

# Embedding configuration
EMBEDDING_CONFIG = {
    "model_name": "ibm-granite/granite-embedding-30m-english",
    "batch_size": 32,
    "max_seq_length": 512,
    "device": "auto",  # auto, cuda, cpu
}

# Retrieval configuration
RETRIEVAL_CONFIG = {
    "bm25_top_k": 10,
    "semantic_top_k": 10,
    "rrf_bm25_top_k": 1000,      # BM25 component in RRF
    "rrf_semantic_top_k": 1000,  # Semantic component in RRF
    "rrf_final_top_k": 1000,     # Final RRF results
    "rrf_alpha": 60,             # RRF parameter
    "normalize_scores": True,
    "return_metadata": True,
}
```

### Modifying Configuration

```python
# In your code
from src.config import RETRIEVAL_CONFIG

# Modify before creating retrievers
RETRIEVAL_CONFIG["rrf_alpha"] = 100  # More conservative fusion
RETRIEVAL_CONFIG["semantic_top_k"] = 50  # More semantic results
```

## Evaluation System

### Output Format

#### Summary JSON (Clean Table Format)
```json
[
  {
    "Method": "BM25",
    "Precision@10": "0.7500",
    "Recall@10": "0.0031",
    "MRR@10": "0.8917",
    "NDCG@10": "0.5970",
    "Judge Score": "0.0000",
    "CE Score": "2.4038 ± 2.9726",
    "NVIDIA Score": "1.2345 ± 0.5678"
  }
]
```

#### Detailed JSON Structure
```json
{
  "evaluation_date": "2024-01-15T10:30:00",
  "detailed_results": {
    "trec-covid": {
      "dataset_info": {...},
      "methods": {
        "bm25": {
          "metrics": {"NDCG@10": "0.5970", ...},
          "cross_encoder_stats": {...}
        }
      },
      "queries": {
        "query_id_1": {
          "query_text": "covid vaccine effectiveness",
          "methods": {
            "bm25": {
              "results": [
                {
                  "chunk_id": "doc123_4",
                  "text": "chunk content...",
                  "score": 0.85,
                  "nvidia_ce_score": 2.34,
                  "minilm_ce_score": 0.91
                }
              ]
            }
          }
        }
      }
    }
  }
}
```

### Metrics Explained

- **Precision@k**: Fraction of top-k results that are relevant
- **Recall@k**: Fraction of all relevant docs found in top-k
- **MRR@k**: Mean Reciprocal Rank (1/rank of first relevant)
- **NDCG@k**: Normalized Discounted Cumulative Gain
- **CE Score**: MiniLM cross-encoder score (local model)
- **NVIDIA Score**: NVIDIA API cross-encoder score

## Cross-Encoders

### How They Work

1. **First Stage**: Retrievers get top-k chunks (e.g., 1000)
2. **Second Stage**: Each chunk scored by cross-encoders:
   - Query-chunk pair → Cross-encoder → Relevance score
3. **Statistics**: Kept completely separate for NVIDIA and MiniLM

### Configuration

```python
# Set NVIDIA API key (3 ways)
# 1. In script
NVIDIA_API_KEY = "nvapi-your-key-here"

# 2. Environment variable
export NVIDIA_API_KEY="nvapi-your-key-here"

# 3. Command line
python scripts/evaluate_retrieval.py --nvidia-api-key "nvapi-your-key-here"

# Use only MiniLM (no API needed)
python scripts/evaluate_retrieval.py --minilm-only
```

### Adding Custom Cross-Encoders

```python
from src.evaluation.cross_encoders import CrossEncoderEvaluator

class MyCustomCrossEncoder:
    def score_passages(self, query: str, passages: List[str]) -> List[float]:
        # Your implementation
        return scores
    
    def score_query_results(self, query: str, results: List[Dict]) -> List[Dict]:
        passages = [r["text"] for r in results]
        scores = self.score_passages(query, passages)
        
        for result, score in zip(results, scores):
            result["my_ce_score"] = score
        
        return results
```

## File Structure

```
rumir/
├── src/
│   ├── config/
│   │   └── settings.py         # All configuration
│   ├── data/
│   │   ├── loader.py          # BEIR data loading
│   │   └── chunker.py         # Text chunking
│   ├── embeddings/
│   │   └── embedder.py        # IBM Granite embeddings
│   ├── indexing/
│   │   ├── bm25_indexer.py    # LanceDB/Tantivy
│   │   └── faiss_indexer.py   # FAISS FlatL2
│   ├── retrieval/
│   │   ├── base.py            # Abstract base class
│   │   ├── bm25_retriever.py  # BM25 implementation
│   │   ├── semantic_retriever.py # Semantic search
│   │   ├── fusion_retriever.py   # RRF fusion
│   │   └── registry.py        # Retriever registry
│   ├── evaluation/
│   │   ├── metrics.py         # IR metrics
│   │   ├── cross_encoders.py  # NVIDIA + MiniLM
│   │   └── evaluator.py       # Main evaluator
│   └── utils/
│       └── helpers.py         # Utility functions
├── scripts/
│   ├── prepare_datasets.py    # Dataset preparation
│   ├── build_indices.py       # Index building
│   ├── test_retrieval.py      # Retrieval testing
│   ├── evaluate_retrieval.py  # Full evaluation
│   └── test_*.py              # Various test scripts
├── results/                   # Output directory
│   ├── {dataset_name}/        # Processed data
│   ├── faiss_indices/         # FAISS indices
│   └── evaluations/           # Evaluation results
└── requirements.txt           # Dependencies
```

## API Reference

### BaseRetriever (Abstract Class)

```python
class BaseRetriever(ABC):
    @abstractmethod
    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search for relevant chunks."""
        pass
    
    def batch_search(self, queries: List[str], top_k: int = 10) -> List[List[Dict]]:
        """Batch search multiple queries."""
        pass
    
    def search_from_dict(self, queries: Dict[str, str], top_k: int = 10) -> Dict[str, List[Dict]]:
        """BEIR-style search from query dictionary."""
        pass
```

### Result Dictionary Format

```python
{
    "chunk_id": str,          # Required: Unique chunk ID
    "doc_id": str,            # Required: Original document ID
    "text": str,              # Required: Chunk text
    "score": float,           # Required: Relevance score
    "rank": int,              # Added by formatter
    "normalized_score": float, # Added if normalize_scores=True
    # Optional metadata
    "num_words": int,
    "retriever_type": str,
    "nvidia_ce_score": float, # Added by cross-encoder
    "minilm_ce_score": float, # Added by cross-encoder
}
```

### Key Functions

```python
# Data loading
from src.data import BEIRDataLoader
loader = BEIRDataLoader()
corpus, queries, qrels = loader.load_dataset("trec-covid")

# Chunking
from src.data import TextChunker
chunker = TextChunker(chunk_size=256, overlap=50)
chunks = chunker.chunk_corpus(corpus)

# Embedding
from src.embeddings import GraniteEmbedder
embedder = GraniteEmbedder()
embeddings = embedder.embed_texts(texts, show_progress=True)

# Retrieval
from src.retrieval import BM25Retriever
retriever = BM25Retriever("trec-covid")
results = retriever.search("covid vaccine", top_k=10)

# Evaluation
from src.evaluation import RUMIREvaluator
evaluator = RUMIREvaluator(dataset_names=["trec-covid"])
results = evaluator.evaluate_all_methods()
```

## Troubleshooting

### Common Issues

**"Index not found"**
```bash
# Solution: Build indices first
python scripts/build_indices.py --dataset trec-covid --all-types
```

**"Dataset directory not found"**
```bash
# Solution: Prepare dataset first
python scripts/prepare_datasets.py --datasets trec-covid --embed
```

**GPU not detected**
```bash
# Check CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Install GPU version
pip uninstall faiss-cpu
pip install faiss-gpu
```

**Memory issues**
```bash
# Reduce batch size
# In code: EMBEDDING_CONFIG["batch_size"] = 16

# Or reduce queries
python scripts/evaluate_retrieval.py --max-queries 10
```

**LanceDB/Tantivy errors**
```bash
# Clear cache and rebuild
rm -rf /tmp/rumir_lancedb
python scripts/build_indices.py --dataset trec-covid --bm25-only
```

### Performance Optimization

1. **Use GPU**: 10x speedup for FAISS and embeddings
2. **Batch processing**: Retriever supports batch_search
3. **Caching**: Embeddings are cached automatically
4. **Parallel evaluation**: Use multiple datasets together

## Research Usage

### Reproducibility

- Fixed random seed (42) for query sampling
- All configurations saved in evaluation output
- Exact dataset versions via BEIR
- Deterministic chunking algorithm

### Adding Research Components

```python
# Custom scorer
class MyScorer:
    def score(self, query: str, doc: str) -> float:
        # Your scoring logic
        return score

# Custom reranker
class MyReranker:
    def rerank(self, query: str, results: List[Dict]) -> List[Dict]:
        # Your reranking logic
        return sorted_results

# Custom metric
def my_metric_at_k(qrels: Dict, results: Dict, k: int) -> float:
    # Your metric computation
    return score
```

### Experiment Tracking

```python
# All experiments automatically tracked
results = {
    "config": {
        "dataset": "trec-covid",
        "retriever_info": {...},
        "embedding_model": "ibm-granite/granite-embedding-30m-english",
        "chunk_size": 256,
        "overlap": 50
    },
    "metrics": {...},
    "timestamp": "2024-01-15T10:30:00"
}
```

## Citation

If you use RUMIR in your research, please cite:

```bibtex
@software{rumir2024,
  title = {RUMIR: Research Codebase for Modular Information Retrieval},
  year = {2024},
  url = {https://github.com/yourusername/rumir}
}
```

## License

MIT License - See LICENSE file for details.
