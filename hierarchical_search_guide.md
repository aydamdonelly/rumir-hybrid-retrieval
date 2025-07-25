# Hierarchical Lexical Search Integration Guide

## Overview

The hierarchical lexical search system has been successfully integrated into your existing retrieval system as a new component. This system uses LDA clustering to create a two-level search hierarchy optimized for large-scale retrieval.

## Configuration for BEIR Datasets

Based on the supervisor's guidance and your 5M chunk datasets, here are the recommended parameters:

### Parameters for 5M Chunk Datasets (MSMARCO, FEVER, Climate-FEVER, HotpotQA, NQ)

```python
hierarchical_config = {
    "num_clusters": 1000,           # Fixed as per supervisor recommendation
    "max_chunks": 5_000_000,        # For your 5M datasets
    "commit_batch": 500_000,        # max_chunks / 10
    "top_k_clusters": 40,           # Number of clusters to search
    "per_cluster_results": 10,      # Results per cluster
}
```

## Usage Examples

### 1. Basic Hierarchical Lexical Retriever

```python
from src.retrieval.retriever_factory import RetrieverFactory

# Create a hierarchical lexical retriever
retriever = RetrieverFactory.create_hierarchical_lexical_retriever(
    dataset_name="msmarco",
    num_clusters=1000,
    top_k_clusters=40,
    per_cluster_results=10
)

# Search
results = retriever.search("What is machine learning?", top_k=100)
```

### 2. Using Predefined Configurations

```python
# Use the predefined configuration
retriever = RetrieverFactory.create_retriever(
    config_name="hierarchical_lexical",
    dataset_name="fever"
)

results = retriever.search("COVID-19 vaccines are effective", top_k=50)
```

### 3. Hybrid Retrieval (Recommended)

```python
# Combine hierarchical lexical with BM25 and semantic
retriever = RetrieverFactory.create_retriever(
    config_name="hybrid_hierarchical", 
    dataset_name="climate_fever"
)

results = retriever.search("climate change effects", top_k=100)
```

### 4. Hierarchical + Semantic with Cross-Encoder

```python
# Most advanced configuration
retriever = RetrieverFactory.create_retriever(
    config_name="hierarchical_rrf_ce",
    dataset_name="hotpotqa"
)

results = retriever.search("Who won the Nobel Prize in Physics?", top_k=50)
```

## Building Indexes

Before using the hierarchical retriever, you need to build the indexes:

### 1. Prepare Your Data

Ensure your data is in parquet format with a "chunk" column:

```
/path/to/dataset/
├── chunk_0.parquet
├── chunk_1.parquet
└── ...
```

### 2. Build the Index

```python
from src.retrieval.hierarchical_lexical_component import HierarchicalLexicalComponent

# Create component
component = HierarchicalLexicalComponent(
    dataset_name="msmarco",
    num_clusters=1000
)

# Build index from parquet files
success = component.build_index(
    data_path="/path/to/msmarco/parquet/files",
    force_rebuild=False
)

if success:
    print("Index built successfully!")
else:
    print("Index building failed")
```

### 3. Index Structure

The system creates:
- **Root index**: `{dataset}_hierarchical/root_index/`
- **Leaf indexes**: `{dataset}_hierarchical/leaf_index_0/`, `leaf_index_1/`, ..., `leaf_index_999/`

## Parameter Optimization

### For Different Dataset Sizes:

| Dataset Size | num_clusters | commit_batch | top_k_clusters |
|-------------|-------------|-------------|----------------|
| 1M chunks  | 1000        | 100_000     | 30             |
| 5M chunks  | 1000        | 500_000     | 40             |
| 10M chunks | 1000        | 1_000_000   | 50             |

### Search Parameters:

- **top_k_clusters**: Start with 40, increase for better recall
- **per_cluster_results**: 10-20 is usually sufficient
- **Total results**: top_k_clusters × per_cluster_results should be ≥ desired top_k

## Integration with Evaluation

The hierarchical retriever works with your existing evaluation framework:

```python
from scripts.evaluate_retrieval import evaluate_retrieval

# Evaluate hierarchical retriever
results = evaluate_retrieval(
    dataset_name="msmarco",
    retriever_configs=["hierarchical_lexical", "hybrid_hierarchical"],
    metrics=["recall@100", "ndcg@10"],
    query_sets=["250", "500"]
)
```

## Key Features

1. **Hierarchical Clustering**: Uses LDA to create topic-based clusters
2. **Parallel Search**: Searches multiple clusters simultaneously
3. **Configurable**: Easy parameter tuning for different datasets
4. **Composable**: Works with fusion strategies and reranking
5. **Optimized**: Designed for large-scale retrieval (tested on billions of documents)

## Troubleshooting

### Index Building Issues

1. **Memory**: Reduce `commit_batch` if running out of memory
2. **Disk Space**: Ensure sufficient space for indexes (~2x data size)
3. **Permissions**: Check write permissions to index directory

### Search Issues

1. **No Results**: Check if indexes exist and are properly built
2. **Slow Search**: Reduce `top_k_clusters` or `per_cluster_results`
3. **Poor Recall**: Increase `top_k_clusters`

## Performance Expectations

Based on the supervisor's experience:
- **Indexing**: ~40M chunks per hour on CPU
- **Search**: Fast cluster selection + parallel leaf search
- **Memory**: Moderate memory usage due to batched processing
- **Storage**: ~1.5-2x original data size for indexes

## Next Steps

1. Build indexes for your BEIR datasets
2. Run comparative evaluations
3. Experiment with query expansion using cross-encoder token importance
4. Try different fusion strategies and reranking approaches