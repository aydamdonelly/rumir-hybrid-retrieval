# Step-by-Step: Running Hierarchical Search on MS MARCO

## Prerequisites
- MS MARCO dataset in parquet format on your pod
- Python dependencies installed (`beir`, `pandas`, etc.)

## Step 1: Build Hierarchical Index (1-2 hours)

```bash
cd /path/to/rumir
python scripts/build_hierarchical_index.py msmarco /path/to/msmarco/parquet/files --verbose
```

**What this does:**
- Creates 1000 leaf indexes using LDA clustering  
- Builds root index for fast cluster selection
- Optimized for MS MARCO's 8.84M documents
- Uses 1M commit batch size for efficiency

**Expected output:**
```
2025-01-XX XX:XX:XX - INFO - Component configuration:
  - Clusters: 1000
  - Max chunks: 10,000,000
  - Commit batch: 1,000,000
  - Index path: /tmp/rumir_data/hierarchical_indexes/msmarco
...
✅ Index built successfully in XXXX.X seconds (XX.X minutes)
```

## Step 2: Run Comparison Tests

### Quick Test (100 queries)
```bash
python scripts/compare_retrieval_methods.py msmarco /path/to/msmarco/beir/format --max-queries 100
```

### Full Test (all queries)
```bash
python scripts/compare_retrieval_methods.py msmarco /path/to/msmarco/beir/format --max-queries 1000 --output results_msmarco.json
```

## Step 3: Interpret Results

The script will output a comparison table like this:

```
================================================================================
RETRIEVAL METHOD COMPARISON RESULTS
================================================================================

                Method  NDCG@10  NDCG@100  Recall@10  Recall@100  Avg Query Time (ms)  Queries/sec
                  bm25   0.3245    0.4156     0.2180      0.6420              45.2         22.1
    hierarchical_lexical   0.3180    0.4089     0.2095      0.6205              52.8         18.9
              semantic   0.3567    0.4298     0.2345      0.6180              120.5          8.3
      hybrid_hierarchical   0.3678    0.4445     0.2456      0.6789              85.6         11.7

========================================
BEST PERFORMERS:
========================================
🏆 Best NDCG@10: hybrid_hierarchical (0.3678)
🎯 Best Recall@100: hybrid_hierarchical (0.6789)  
⚡ Fastest: bm25 (45.2ms)
```

## Step 4: Analysis

### Performance Metrics:
- **Avg Query Time (ms)**: Lower is better
- **Queries/sec**: Higher is better
- Compare hierarchical vs BM25 speed

### Accuracy Metrics:
- **NDCG@10**: Ranking quality in top 10
- **Recall@100**: How many relevant docs found in top 100
- **NDCG@100**: Overall ranking quality

### Expected Results:
- **Hierarchical lexical**: Similar accuracy to BM25, potentially faster on large datasets
- **Hybrid hierarchical**: Best accuracy (combines all methods)
- **Pure BM25**: Fastest, good baseline

## Troubleshooting

### If index building fails:
```bash
# Check disk space
df -h

# Check memory usage  
free -h

# Try with smaller commit batch
# Edit the component to use commit_batch = 500_000
```

### If comparison fails:
```bash
# Test individual components
python -c "
from src.retrieval.retriever_factory import RetrieverFactory
r = RetrieverFactory.create_retriever('bm25', 'msmarco')
print('BM25 works')
r = RetrieverFactory.create_retriever('hierarchical_lexical', 'msmarco') 
print('Hierarchical works')
"
```

### If you get import errors:
```bash
# Make sure you're in the right directory
cd /path/to/rumir
export PYTHONPATH=/path/to/rumir/src:$PYTHONPATH
```

## Advanced Options

### Test with different cluster counts:
```python
from src.retrieval.retriever_factory import RetrieverFactory

# More clusters for better accuracy
retriever = RetrieverFactory.create_hierarchical_lexical_retriever(
    dataset_name="msmarco",
    num_clusters=1000,
    top_k_clusters=60,  # Search more clusters
    per_cluster_results=15
)
```

### Custom comparison:
```python
# Edit scripts/compare_retrieval_methods.py
# Add your own retriever configurations in create_retrievers()
```

## Expected Timeline

- **Index building**: 1-2 hours for MS MARCO (8.84M docs)
- **Quick comparison (100 queries)**: 5-10 minutes  
- **Full comparison (1000+ queries)**: 30-60 minutes

## What to Look For

1. **Hierarchical vs BM25 speed**: Should be competitive or faster
2. **Hybrid performance**: Should beat individual methods
3. **Memory usage**: Monitor during index building
4. **Accuracy improvements**: Especially with fusion strategies

Run these commands on your pod and you'll have comprehensive performance and accuracy comparisons!