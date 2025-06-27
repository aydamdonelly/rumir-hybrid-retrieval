# BEIR: Benchmarking Information Retrieval

A comprehensive guide to understanding and using BEIR for information retrieval evaluation and research.

## What is BEIR?

**BEIR (Benchmarking Information Retrieval)** is a heterogeneous benchmark that evaluates information retrieval models across 17+ diverse datasets from different domains. It supports multiple retrieval paradigms:

- **Dense Retrieval**: Uses neural embeddings (SBERT, DPR, E5, etc.)  
- **Sparse Retrieval**: Learned sparse representations (SPLADE, SPARTA, UniCOIL)
- **Lexical Search**: Traditional keyword matching (BM25, Elasticsearch)
- **Reranking**: Two-stage retrieval with cross-encoders
- **API Models**: External services (Cohere, Voyage)

## How BEIR Works

### Core Architecture

1. **Data Loader**: `GenericDataLoader` loads datasets in standard format (corpus.jsonl, queries.jsonl, qrels/)
2. **Models**: Wrapper classes for different model types (SentenceBERT, APIs, etc.)
3. **Search Methods**: Dense (exact/FAISS), sparse, lexical search implementations  
4. **Evaluation**: Standard IR metrics (NDCG, MAP, Recall, Precision, MRR)

### Available Datasets

**Public datasets** (can be downloaded automatically):
- **Small/Medium** (good for testing): scifact (5K docs), nfcorpus (3.6K docs), arguana (8.7K docs)
- **Large** (comprehensive evaluation): hotpotqa (5.2M docs), fever (5.4M docs), dbpedia-entity (4.6M docs)
- **Others**: fiqa, quora, cqadupstack, trec-covid, webis-touche2020, climate-fever, etc.

**Private datasets** (require manual setup): bioasq, trec-news, robust04, signal1m

### Model Types

- **Dense models**: SBERT, E5, DPR, Stella - for semantic similarity
- **Sparse models**: SPLADE, SPARTA, UniCOIL - for enhanced keyword matching  
- **Lexical models**: BM25, Elasticsearch - traditional search
- **API models**: Cohere, Voyage - external services

## Using BEIR with Your Custom Components

BEIR is designed to be modular and extensible. Here's how it helps when you have your own implementations:

### 1. Data Loading & Chunking (with your own embedding model)

**What BEIR provides:**
- **Standardized data format**: Loads 17+ datasets into consistent dictionaries regardless of original format
- **Unified preprocessing**: Handles messy details of loading different BEIR datasets  
- **Data validation**: Ensures corpus/queries/qrels are properly formatted

**How you benefit:**
- No need to write 17+ different data loaders
- Your embedding model gets consistent input format across all datasets
- Focus on embedding logic rather than data wrangling
- Easy benchmarking across multiple datasets

### 2. Retrieval with Custom BM25/FAISS

**What BEIR provides:**
- **`BaseSearch` abstraction**: Clean interface for your custom retrievers
- **Unified retrieval interface**: Your implementations just need `search()`, `encode()`, `search_from_files()` methods
- **Evaluation integration**: Your search results automatically work with evaluation pipeline

**How you benefit:**
- **No evaluation code changes**: Custom retrievers work seamlessly with BEIR metrics
- **Easy A/B testing**: Compare BM25 vs FAISS vs other models with identical evaluation code
- **Consistent output format**: Results automatically work with downstream evaluation
- **Fair benchmarking**: Same datasets and methodology as published papers

### 3. Evaluation with Standard IR Metrics + Cross-Encoder Scoring

**What BEIR provides:**
- **Comprehensive IR metrics**: NDCG@k, MAP@k, Recall@k, Precision@k, MRR - all implemented and tested
- **Evaluation pipeline**: `EvaluateRetrieval` class computes all metrics from your results
- **Reranking infrastructure**: `Rerank` class applies cross-encoder scoring to your retrieval results
- **Results management**: Save/load results, generate comparison tables

**How you benefit:**
- **No metric implementation**: Don't implement NDCG, MAP, etc. yourself (error-prone)
- **Cross-encoder integration**: Use BEIR's reranking pipeline with any cross-encoder
- **Consistent evaluation**: Same metrics computed identically across experiments
- **Easy comparison**: Automatic comparison tables between different approaches

### Integration Workflow

```
Your Data → BEIR DataLoader → Your Embedding Model → Your Index
                                                          ↓
Your BM25/FAISS Search ← BEIR BaseSearch Interface ← Your Retrieval Logic
                ↓
BEIR Evaluation ← Your Cross-Encoder ← BEIR Reranking Pipeline
                ↓
Standard IR Metrics + Analysis
```

## Quick Setup

### 1. Installation

```bash
# Create virtual environment
python -m venv beir_env
source beir_env/bin/activate  # Windows: beir_env\Scripts\activate

# Install BEIR
pip install beir

# Optional dependencies for specific features
pip install faiss-cpu          # For FAISS search
pip install elasticsearch==7.9.1  # For BM25/Elasticsearch
pip install cohere voyageai     # For API models
```

### 2. Basic Evaluation Workflow

1. **Load Data**: Use `GenericDataLoader` to load any BEIR dataset into standard format
2. **Implement Search**: Create your retriever by implementing `BaseSearch` interface
3. **Run Retrieval**: Use `EvaluateRetrieval` to run your search method
4. **Evaluate Results**: Automatic computation of standard IR metrics
5. **Optional Reranking**: Apply cross-encoder scoring with `Rerank` class

### 3. Project Structure

```
your_project/
├── datasets/           # Downloaded BEIR datasets  
├── results/           # Evaluation results
├── embeddings/        # Cached embeddings (optional)
├── your_search.py     # Your custom search implementation
├── your_embedder.py   # Your custom embedding model
└── evaluate.py        # Main evaluation script
```

## Key Benefits

1. **Focus on Innovation**: Spend time on your algorithms, not boilerplate code
2. **Reproducible Benchmarking**: Results directly comparable to published papers
3. **Rapid Experimentation**: Easy testing across multiple datasets
4. **Extensibility**: Your components work within BEIR's tested ecosystem

## Standard Evaluation Metrics

- **NDCG@k**: Normalized Discounted Cumulative Gain
- **MAP@k**: Mean Average Precision  
- **Recall@k**: Fraction of relevant documents retrieved
- **Precision@k**: Fraction of retrieved documents that are relevant
- **MRR**: Mean Reciprocal Rank

## Next Steps

1. **Install BEIR**: `pip install beir`
2. **Choose datasets**: Start with small datasets like `scifact` or `nfcorpus`
3. **Implement BaseSearch**: Create your custom retriever
4. **Run evaluation**: Use `EvaluateRetrieval` to benchmark your approach
5. **Compare results**: Generate comparison tables across different methods

BEIR provides the infrastructure so you can focus on the research. Your custom components plug into BEIR's standardized interfaces, giving you robust evaluation with innovative approaches.
