# Hierarchical Lexical Search Implementation Guide

This guide implements the hierarchical lexical search system discussed in your meeting with your supervisor. The system uses **Latent Dirichlet Allocation (LDA)** clustering with **Tantivy indexes** to create a two-stage hierarchical search architecture.

## System Architecture

Based on your meeting discussion:

```
📊 BEIR Dataset (5M chunks)
    ↓ (beir_adapter.py)
📁 Parquet Files  
    ↓ (beir_cached_ingest.py - LDA Clustering)
🌿 Leaf Indexes (1000 clusters)
    ↓ (Rust lib - create_root_index)
🌳 Root Index
    ↓ (Two-stage search: Root → Leafs)
🔍 Search Results
```

## Key Parameters (From Meeting Guidance)

Your supervisor specified these parameters for BEIR datasets:

- **num_clusters**: `1000` (keep as recommended)
- **max_chunks**: `5,500,000` (for 5M chunk datasets)
- **commit_batch**: `50,000` (reduced from 3M for smaller datasets)
- **select_chunks**: `num_clusters * 10 = 10,000` (for initial clustering)
- **clustering algorithm**: **LDA** (Latent Dirichlet Allocation)
- **vectorization**: CountVectorizer with `binary=True`, `min_df=2`, `max_df=50`

## Installation & Setup

### 1. Compile Rust Components

```bash
cd lexical/hbm25
cargo build --release
```

### 2. Verify Required Files

Ensure these files exist in your project:
- `lexical/hbm25/src/beir_adapter.py` - Converts BEIR to parquet
- `lexical/hbm25/src/beir_cached_ingest.py` - Creates leaf indexes  
- `lexical/hbm25/src/python_search_wrapper.py` - Python-Rust interface
- `src/retrieval/hierarchical_bm25_retriever.py` - Updated retriever
- `scripts/build_hierarchical_lexical_index.py` - Complete build script

## Usage Instructions

### Method 1: Automated Build (Recommended)

Build complete hierarchical index for a BEIR dataset:

```bash
# Build for FEVER dataset
python scripts/build_hierarchical_lexical_index.py --dataset fever

# Build for MSMARCO with verification  
python scripts/build_hierarchical_lexical_index.py --dataset msmarco --verify

# Custom parameters (following meeting guidance)
python scripts/build_hierarchical_lexical_index.py \
    --dataset nq \
    --num-clusters 1000 \
    --max-chunks 5500000 \
    --commit-batch 50000 \
    --terms-per-cluster 200000
```

### Method 2: Step-by-Step Manual Build

#### Step 1: Convert BEIR Dataset to Parquet

```bash
cd lexical/hbm25/src
python beir_adapter.py fever --output-dir /path/to/parquet --verify
```

#### Step 2: Build Leaf Indexes with LDA Clustering

```bash
python beir_cached_ingest.py \
    --parquet-dir /path/to/parquet \
    --output-dir /path/to/indexes \
    --num-clusters 1000 \
    --max-chunks 5500000 \
    --commit-batch 50000
```

#### Step 3: Build Root Index

```bash
python python_search_wrapper.py create_root \
    --leaf-prefix /path/to/indexes/tantivy_index_ \
    --root-path /path/to/indexes/root_index \
    --num-clusters 1000 \
    --terms-per-cluster 200000
```

### Method 3: Use in Your Retrieval System

```python
from src.retrieval.hierarchical_bm25_retriever import HierarchicalBM25Retriever

# Initialize retriever for dataset
retriever = HierarchicalBM25Retriever(
    dataset_name="fever",
    top_k_clusters=40,  # Meeting guidance: search top 40 clusters
    per_cluster=10,     # Meeting guidance: 10 results per cluster
    num_clusters=1000   # Total clusters
)

# Search
results = retriever.search(
    query="What is climate change?",
    top_k=100
)

# Print results
for result in results[:5]:
    print(f"Score: {result['score']:.4f}")
    print(f"Text: {result['text'][:200]}...")
    print(f"Doc ID: {result['doc_id']}")
    print("---")
```

## Architecture Details

### Two-Stage Search Process

1. **Stage 1 - Root Index Search**: 
   - Query searches the root index
   - Root index contains representative terms from each cluster
   - Returns top-K most relevant clusters (default: 40)

2. **Stage 2 - Leaf Index Search**:
   - Searches within the selected clusters
   - Each cluster has its own Tantivy index
   - Returns ranked results with BM25 scoring + IDF normalization

### Clustering Process (From Meeting)

As discussed with your supervisor:

1. **Initial Centroids** (`cached_ingest.py:299-301`):
   - Sample `num_clusters * 10` documents (10,000 for 1000 clusters)
   - Use LDA to identify cluster centroids

2. **Vector Representation** (`cached_ingest.py:198`):
   - CountVectorizer with binary representation
   - Stop word removal and stemming
   - `min_df=2, max_df=50` (adjusted for focused datasets)

3. **Cluster Assignment**:
   - Process remaining documents in batches
   - Assign each document to closest cluster centroid
   - Create separate Tantivy index per cluster

## Performance Expectations

Based on your supervisor's guidance:

- **Indexing Time**: ~15 minutes for 1M documents, ~1 hour for 5M documents
- **Distribution**: Avoid skewed distributions (one cluster with 190K docs, others with few)
- **Search Speed**: Two-stage search should be faster than flat search for large corpora
- **Memory**: Reduced memory usage compared to flat indexes

## Troubleshooting

### Common Issues & Solutions

1. **Skewed Cluster Distribution**:
   ```
   Problem: One cluster has 190,000 docs, others have very few
   Solution: Adjust parameters in beir_cached_ingest.py:
   - Increase initial sample size
   - Modify LDA parameters (topic_word_prior, doc_topic_prior)
   ```

2. **Rust Binary Not Found**:
   ```bash
   cd lexical/hbm25
   cargo build --release
   # Binary should be at target/release/
   ```

3. **Memory Issues During Indexing**:
   ```
   Solution: Reduce commit_batch size or limit open writers
   # In beir_cached_ingest.py, reduce from 50 to 20 open writers
   ```

4. **Search Returns No Results**:
   ```
   Check: Root index exists and is properly built
   Verify: Leaf indexes are not empty
   Debug: Use verification in build script
   ```

## Expected Results

After successful implementation, you should see:

- **Better retrieval accuracy** through clustering similar documents
- **Faster search times** by reducing search space
- **Scalable architecture** for large document collections
- **Consistent performance** across different BEIR datasets

## Integration with Your Existing System

The `HierarchicalBM25Retriever` integrates seamlessly with your existing retrieval system:

```python
# In your evaluation scripts
retrievers = {
    "bm25": BasicBM25Retriever(dataset_name),
    "semantic": SemanticRetriever(dataset_name),
    "hierarchical_bm25": HierarchicalBM25Retriever(dataset_name),  # New!
    "consensus": ConsensusRetriever(dataset_name)
}
```

## Next Steps

1. **Test with one dataset** (e.g., FEVER) to verify functionality
2. **Compare results** with your existing retrievers
3. **Tune parameters** based on dataset characteristics
4. **Integrate into evaluation pipeline**
5. **Document insights** as your supervisor suggested for the paper

As your supervisor mentioned: *"capture these results, intermediate results, capture the insights that you get from this"* - this implementation provides the foundation for your hierarchical lexical search experiments.

## File Structure

```
lexical/hbm25/
├── src/
│   ├── beir_adapter.py              # BEIR → Parquet conversion
│   ├── beir_cached_ingest.py        # Leaf indexing with LDA  
│   ├── python_search_wrapper.py     # Python-Rust interface
│   └── cached_ingest.py            # Original (reference)
├── indexes/{dataset}/
│   ├── tantivy_index_0/            # Leaf index 0
│   ├── tantivy_index_1/            # Leaf index 1
│   ├── ...
│   ├── tantivy_index_999/          # Leaf index 999
│   ├── root_index/                 # Root index
│   ├── metadata.json               # Index metadata
│   └── parquet_data/               # Converted parquet files
└── target/release/                 # Compiled Rust binaries
```

This implementation follows your supervisor's guidance and should provide the hierarchical lexical search functionality you need for your BEIR datasets.