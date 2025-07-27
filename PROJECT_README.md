# RUMIR: Research codebase for Information Retrieval

A clean, modular codebase for information retrieval research using BEIR datasets and IBM Granite embeddings.

## Overview

This project provides a simple, debuggable framework for:
- Loading and processing BEIR datasets
- Chunking documents with configurable overlap
- Generating embeddings with IBM Granite models
- Preparing data for indexing and retrieval experiments

## Project Structure

```
rumir/
├── src/
│   ├── config/
│   │   └── settings.py          # Configuration settings
│   ├── data/
│   │   ├── loader.py           # BEIR dataset loading
│   │   └── chunker.py          # Text chunking
│   ├── embeddings/
│   │   └── embedder.py         # Granite embedding model
│   └── utils/
│       └── helpers.py          # Utility functions
├── scripts/
│   ├── prepare_datasets.py     # Main preparation script
│   └── test_setup.py          # Setup validation
├── datasets/                   # Downloaded BEIR datasets
├── embeddings/                # Cached embeddings
├── results/                   # Processed data
└── requirements.txt           # Dependencies
```

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Test Setup

```bash
# Validate that everything is working
python scripts/test_setup.py
```

### 3. Prepare Datasets

```bash
# Process specific datasets
python scripts/prepare_datasets.py --datasets scidocs fiqa

# Process all datasets
python scripts/prepare_datasets.py --all

# Skip embedding generation (faster for testing)
python scripts/prepare_datasets.py --datasets scidocs --no-embed

# Custom chunking parameters
python scripts/prepare_datasets.py --datasets scidocs --chunk-size 512 --overlap 100
```

## Configuration

Edit `src/config/settings.py` to customize:

### Datasets
- **Out-of-domain (OOD)**: msmarco, trec-covid, fiqa, quora, scidocs
- **In-domain (ID)**: nq, hotpotqa, fever

### Chunking Parameters
- `chunk_size`: Words per chunk (default: 256)
- `overlap`: Word overlap between chunks (default: 50)
- `min_chunk_size`: Minimum words in chunk (default: 50)

### Embedding Model
- Model: `ibm-granite/granite-embedding-30m-english`
- Batch size: 32
- Max sequence length: 512
- Auto GPU/MPS/CPU detection with fallback

## Components

### BEIRDataLoader
- Downloads and loads BEIR datasets automatically
- Consistent format across all datasets
- Automatic caching

### TextChunker
- Overlapping text chunking
- Configurable chunk size and overlap
- Preserves document metadata

### GraniteEmbedder
- IBM Granite embedding model
- Automatic caching of embeddings
- GPU acceleration support (CUDA/MPS/CPU fallback)
- L2 normalization for retrieval

## Output Format

For each dataset, the following files are saved in `results/{dataset_name}/`:

- `chunks.pkl` / `chunks.parquet`: Processed text chunks
- `corpus.pkl`: Original BEIR corpus
- `queries.pkl`: Original BEIR queries  
- `qrels.pkl`: Original BEIR relevance judgments
- `chunk_embeddings.pkl`: Chunk embeddings (if generated)
- `query_embeddings.pkl`: Query embeddings (if generated)
- `stats.json`: Dataset statistics

## Usage Examples

### Load Processed Data

```python
from src.utils import load_data
from pathlib import Path

# Load chunks
chunks = load_data(Path("results/scidocs/chunks.pkl"))

# Load embeddings
embeddings = load_data(Path("results/scidocs/chunk_embeddings.pkl"))

# Load queries
queries = load_data(Path("results/scidocs/queries.pkl"))
```

### Custom Processing

```python
from src.data import BEIRDataLoader, TextChunker
from src.embeddings import GraniteEmbedder

# Load data
loader = BEIRDataLoader()
corpus, queries, qrels = loader.load_dataset("scidocs")

# Custom chunking
chunker = TextChunker(chunk_size=512, overlap=100)
chunks = chunker.chunk_corpus(corpus)

# Generate embeddings
embedder = GraniteEmbedder()
embeddings = embedder.embed_chunks(chunks)
```

## Features

- **Simple & Debuggable**: Clean, modular code with minimal complexity
- **Configurable**: Easy to adjust chunking and embedding parameters
- **Caching**: Automatic caching of downloads and embeddings
- **Multiple Formats**: Save data as pickle, JSON, or parquet
- **Progress Tracking**: Progress bars and detailed logging
- **Error Handling**: Graceful handling of failures

## Dataset Information

### Small Datasets (Good for Testing)
- **scidocs**: 25K docs, 1K queries - scientific papers
- **fiqa**: 57K docs, 648 queries - financial Q&A
- **quora**: 523K docs, 10K queries - question pairs

### Medium Datasets
- **trec-covid**: 171K docs, 50 queries - COVID-19 papers
- **nq**: 2.6M docs, 3.5K queries - natural questions

### Large Datasets  
- **msmarco**: 8.8M docs, 6.9K queries - web passages
- **hotpotqa**: 5.2M docs, 7.4K queries - multi-hop reasoning
- **fever**: 5.4M docs, 6.7K queries - fact verification

## Research Parameters

The current configuration uses research-oriented parameters:
- 256-word chunks with 50-word overlap (similar to your previous setup)
- IBM Granite embedding model for consistent results
- L2 normalized embeddings for better retrieval performance

These can be easily modified in the configuration for different research requirements.

## Next Steps

This codebase provides the foundation for:
1. **Indexing**: Build BM25 and FAISS indices from the processed chunks
2. **Retrieval**: Implement lexical and semantic search
3. **Evaluation**: Compute IR metrics and cross-encoder reranking
4. **Experiments**: A/B test different approaches

The modular design makes it easy to extend with additional components while maintaining simplicity and debuggability. 