# RUMIR: Research codebase for Information Retrieval

A comprehensive information retrieval research framework implementing multiple retrieval methods with intelligent document processing and evaluation.

## 🌟 Key Features

### Intelligent Document Processing
- **Conditional Chunking**: Documents are only chunked when they exceed 512 tokens (IBM Granite model limit)
- **Document Preservation**: Most documents remain as single units, preserving their semantic integrity
- **Token-Aware Processing**: Uses intelligent token estimation to minimize unnecessary chunking

### Comprehensive Retrieval Methods
- **BM25 Enhanced**: LanceDB/Tantivy with stemming and stopword removal
- **Semantic Search**: IBM Granite embeddings with FAISS indexing
  - **FlatL2**: Exact search for smaller datasets
  - **IVFPQ**: Approximate search for large-scale datasets
- **Hybrid Methods** (use IVFPQ by default for optimal large-scale performance):
  - **Reciprocal Rank Fusion (RRF)**: Classic fusion combining BM25 and semantic search
  - **Weighted Fusion**: Score combination with configurable weights and normalization
    - Balanced (0.5/0.5) with robust normalization
    - BM25-heavy (0.7/0.3) with robust normalization
    - Semantic-heavy (0.3/0.7) with robust normalization
    - Multiple normalization methods available: robust min-max, z-score, rank-based, softmax, etc.
- **Cross-Encoder Methods** (use IVFPQ by default):
  - **Threshold Replacement**: Cross-encoder guided replacement of weak semantic results with strong BM25 results
  - **Cross-Encoder Reranking**: Any base method can be reranked using cross-encoder scores
  - **CE Score Fusion**: Takes highest cross-encoder scores from BM25 and semantic results
    - Balanced (100/100)
    - BM25-heavy (1000/100) for large-scale BM25 exploration
    - Semantic-heavy (100/1000) for large-scale semantic exploration

### Advanced Evaluation Metrics
- **Dual Recall Calculation**: 
  - Document-level recall (standard): Finding any chunk from a relevant document counts as finding the document
  - Chunk-level recall (strict): All chunks from a relevant document must be found for full credit
- **Cross-Encoder Scoring**: NVIDIA API and local MiniLM models for result reranking
- **Comprehensive IR Metrics**: MRR, NDCG, Precision, Recall with chunking-aware calculations

### All BEIR Datasets Supported
- **Complete Coverage**: Supports all available BEIR datasets without restrictions
- **Robust Loading**: Handles different dataset splits and formats automatically
- **Complete Qrels**: Ensures ALL relevance judgments are loaded and considered

### Advanced Indexing for Large-Scale Datasets
- **FAISS FlatL2**: Exact search index, suitable for smaller datasets
- **FAISS IVFPQ**: Inverted File with Product Quantization for large-scale approximate search
  - Configurable nlist, m, and nbits parameters
  - Efficient memory usage and fast search for millions of documents

## 🏗️ Architecture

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

## 🚀 Quick Start

### 1. Installation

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

### 2. Prepare Dataset

```bash
# Download and process a dataset (conditional chunking applied automatically)
python scripts/prepare_datasets.py --datasets trec-covid --embed

# Process multiple datasets
python scripts/prepare_datasets.py --datasets scidocs fiqa nq --embed

# Process all available BEIR datasets
python scripts/prepare_datasets.py --all --embed
```

### 3. Build Indices

```bash
# Build all index types (BM25 + FAISS FlatL2 + FAISS IVFPQ) - DEFAULT BEHAVIOR
python scripts/build_indices.py --dataset trec-covid --all-types

# Or simply (same as above - builds all three by default)
python scripts/build_indices.py --dataset trec-covid

# Build specific index types
python scripts/build_indices.py --dataset trec-covid --bm25-only
python scripts/build_indices.py --dataset trec-covid --faiss-only  # Builds both FlatL2 and IVFPQ

# Build specific FAISS index type only
python scripts/build_indices.py --dataset trec-covid --faiss-only --faiss-index-types FlatL2
python scripts/build_indices.py --dataset trec-covid --faiss-only --faiss-index-types IVFPQ
```

### 4. Run Evaluation

```bash
# Standard evaluation: semantic runs with both FlatL2 and IVFPQ, hybrid methods use IVFPQ
python scripts/evaluate_retrieval.py --datasets trec-covid --max-queries 100

# Multi-dataset evaluation with automatic index selection
python scripts/evaluate_retrieval.py --datasets trec-covid scidocs fiqa --max-queries 50

# Force all methods to use specific index type
python scripts/evaluate_retrieval.py --datasets msmarco --max-queries 100 --faiss-index-type IVFPQ

# Specific retrievers only (note: semantic now has variants)
python scripts/evaluate_retrieval.py --datasets trec-covid --retrievers bm25 semantic_flatl2 weighted_fusion_balanced

# Compare methods on single query
python scripts/evaluate_retrieval.py --datasets trec-covid --query "covid vaccine effectiveness" --compare-only
```

## 📊 Evaluation Features

### Chunking-Aware Metrics

The system provides dual recall calculations when chunking is involved:

- **Recall@k**: Standard document-level recall (any chunk found = document found)
- **Recall_Doc@k**: Explicit document-level recall  
- **Recall_Chunk@k**: Strict chunk-level recall (all chunks must be found)

### Cross-Encoder Integration

Results can be reranked using:
- **NVIDIA Cross-Encoder**: API-based reranking with state-of-the-art models
- **MiniLM Cross-Encoder**: Local reranking for offline evaluation

### Comprehensive Output

Evaluation generates:
- **Summary JSON**: Clean metrics table format
- **Detailed JSON**: Per-query results and chunk-level data
- **Cross-Encoder Statistics**: Separate scoring statistics
- **Chunking Analysis**: Impact analysis of chunking decisions

## 🔧 Configuration

### Score Normalization

The weighted fusion retriever now supports multiple normalization methods to address the min-max penalty problem:

```python
# Robust normalization (default) - uses percentiles instead of min/max
retriever = WeightedFusionRetriever(
    dataset_name="trec-covid",
    normalization_method="robust",
    lower_percentile=10,
    upper_percentile=90
)

# Z-score normalization - preserves relative distances
retriever = WeightedFusionRetriever(
    dataset_name="trec-covid", 
    normalization_method="z_score",
    clip_range=(-2.5, 2.5)
)

# Rank-based normalization - only order matters
retriever = WeightedFusionRetriever(
    dataset_name="trec-covid",
    normalization_method="rank"
)
```

Available methods: `min_max`, `robust`, `z_score`, `rank`, `quantile`, `softmax`, `sigmoid`, `reciprocal`

See `NORMALIZATION_GUIDE.md` for detailed information about each method.

### Chunking Behavior

```python
# src/config/settings.py
CHUNKING_CONFIG = {
    "max_sequence_length": 512,    # Token limit before chunking
    "only_when_necessary": True,   # Only chunk when exceeding limit
    "chunk_size": 400,            # Words per chunk when chunking
    "overlap": 50,                # Word overlap between chunks
    "estimate_tokens_per_word": 1.3  # Token estimation ratio
}
```

### Available Datasets

The system supports all BEIR datasets:

**Out-of-Domain (OOD):**
- msmarco, trec-covid, fiqa, quora, scidocs
- webis-touche2020, cqadupstack, climate-fever
- scifact, arguana, nfcorpus, robust04
- signal1m, trec-news, bioasq

**In-Domain (ID):**
- nq, hotpotqa, fever, dbpedia-entity

## 🧪 Testing

```bash
# Test basic setup
python scripts/test_setup.py

# Test retrieval methods
python scripts/test_retrieval.py --dataset trec-covid --all-methods

# Test evaluation system
python scripts/test_evaluation.py

# Test different normalization methods
python scripts/test_normalization.py --dataset trec-covid --query "covid vaccine effectiveness"
```

## 📈 Research Insights

### Chunking Impact Analysis

The system automatically analyzes when chunking occurs and its impact:

```python
# Chunking statistics automatically logged
Documents requiring chunking: 45/1000 (4.5%)
Chunked texts due to length > 512 tokens: 12
```

### Recall Comparison

Results show both recall perspectives:

```json
{
  "Recall@10": "0.7500",      // Standard (any chunk found)
  "Recall_Doc@10": "0.7500",  // Explicit doc-level  
  "Recall_Chunk@10": "0.6800" // Strict chunk-level
}
```

This dual measurement reveals how chunking affects retrieval effectiveness and helps researchers understand the trade-offs between document preservation and processing constraints.

## 🎯 Use Cases

- **IR Research**: Compare retrieval methods with chunking-aware evaluation
- **Model Analysis**: Understand embedding model token limitations impact
- **Dataset Studies**: Evaluate across all BEIR datasets comprehensively  
- **Hybrid Systems**: Experiment with BM25/semantic fusion approaches
- **Cross-Encoder Studies**: Analyze reranking effectiveness separately

## 🤝 Contributing

Contributions welcome! The modular design makes it easy to:
- Add new retrieval methods via the registry system
- Implement additional evaluation metrics
- Support new embedding models
- Extend cross-encoder capabilities

## 📄 License

MIT License - See LICENSE file for details.
