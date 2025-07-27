# RUMIR Evaluation System

A research-quality evaluation framework for information retrieval systems with comprehensive metrics and cross-encoder scoring. Supports multi-dataset evaluation and modular retriever system.

## Features

### 🎯 Modular Retrieval System
- **Registry-based**: Easy to add new retrieval methods via registry
- **Default Methods**: Basic BM25, Enhanced BM25, Semantic (Granite+FAISS), RRF Fusion
- **Dependency Checking**: Automatic validation of required indices
- **Extensible**: Simply register new retrievers to include them in evaluations

### 🌐 Multi-Dataset Evaluation
- **Single or Multiple Datasets**: Evaluate on one dataset or compare across multiple
- **Cross-Dataset Metrics**: Aggregate performance metrics across datasets
- **Fair Comparison**: Same queries and methods used across all datasets
- **Comprehensive Reporting**: Per-dataset and aggregated results

### 📊 Standard IR Metrics
- **MRR@k**: Mean Reciprocal Rank at k
- **NDCG@k**: Normalized Discounted Cumulative Gain at k
- **Precision@k**: Precision at k
- **Recall@k**: Recall at k
- **Timing**: Response time and throughput metrics

### 🎯 Separate Cross-Encoder Scoring
- **NVIDIA nv-rerankqa-mistral-4b-v3**: State-of-the-art API-based cross-encoder
- **MiniLM-L12-v2**: Local HuggingFace cross-encoder
- **Separate Statistics**: NVIDIA and MiniLM scores kept completely separate (no averaging)
- **Detailed Analysis**: Per-query statistics, overall statistics, score distributions
- **Automatic Scoring**: Each retrieved chunk gets relevance scores from both models

### 📈 Research Features
- **Same query sets**: Ensures fair comparison across methods and datasets
- **Configurable parameters**: Adjustable k-values, query limits, top-k retrieval
- **Comprehensive logging**: All configurations and parameters tracked
- **Multiple output formats**: JSON, pickle, and human-readable summaries
- **Statistical analysis**: Score distributions and cross-dataset comparisons

## Quick Start

### 1. Test the System
```bash
python scripts/test_evaluation.py
```

### 2. List Available Retrievers
```bash
python scripts/evaluate_retrieval.py --list-retrievers
```

### 3. Single Dataset Evaluation (No Cross-Encoders)
```bash
python scripts/evaluate_retrieval.py --datasets trec-covid --max-queries 50 --no-cross-encoders
```

### 4. Multi-Dataset Evaluation with Cross-Encoders
```bash
python scripts/evaluate_retrieval.py --datasets trec-covid scidocs fiqa --max-queries 100
```

### 5. Specific Retrievers Only
```bash
python scripts/evaluate_retrieval.py --datasets trec-covid --retrievers basic_bm25 semantic --max-queries 50
```

### 6. Single Query Analysis
```bash
python scripts/evaluate_retrieval.py --datasets trec-covid --query "covid vaccine effectiveness" --compare-only
```

## Evaluation Modes

### Single Dataset Evaluation
Evaluate retrieval methods on a single dataset:

```bash
python scripts/evaluate_retrieval.py \
    --datasets trec-covid \
    --max-queries 100 \
    --top-k 100 \
    --k-values 1 3 5 10 100
```

### Multi-Dataset Evaluation
Compare performance across multiple datasets:

```bash
python scripts/evaluate_retrieval.py \
    --datasets trec-covid scidocs fiqa nfcorpus \
    --max-queries 50 \
    --top-k 100
```

### Specific Retrievers
Evaluate only selected retrieval methods:

```bash
python scripts/evaluate_retrieval.py \
    --datasets trec-covid scidocs \
    --retrievers basic_bm25 semantic rrf \
    --max-queries 75
```

### Quick Evaluation
Fast evaluation without cross-encoders for rapid iteration:

```bash
python scripts/evaluate_retrieval.py \
    --datasets trec-covid \
    --max-queries 50 \
    --no-cross-encoders
```

### Cross-Encoder Only Local
Use only the local MiniLM cross-encoder:

```bash
python scripts/evaluate_retrieval.py \
    --datasets trec-covid \
    --minilm-only \
    --max-queries 50
```

## Adding New Retrieval Methods

The modular registry system makes it easy to add new retrieval methods:

### Method 1: Using the Decorator

```python
from src.retrieval import register_retriever, BaseRetriever

@register_retriever(
    name="my_custom_retriever",
    description="My custom retrieval method",
    category="hybrid",
    dependencies=["custom_index"]
)
class MyCustomRetriever(BaseRetriever):
    def __init__(self, dataset_name: str, **kwargs):
        super().__init__(dataset_name, **kwargs)
        # Initialize your retriever
    
    def search(self, query: str, top_k: int = 10, **kwargs):
        # Implement your search logic
        return results
    
    def get_retriever_info(self):
        return {
            "retriever_type": "MyCustom",
            "dataset_name": self.dataset_name,
            # Add other metadata
        }
```

### Method 2: Manual Registration

```python
from src.retrieval import retriever_registry

# Define your retriever class
class AnotherRetriever(BaseRetriever):
    # ... implementation ...

# Register it
retriever_registry.register(
    name="another_retriever",
    retriever_class=AnotherRetriever,
    description="Another custom retrieval method",
    category="semantic",
    dependencies=["some_index"]
)
```

### Available Categories
- `lexical`: BM25, TF-IDF, etc.
- `semantic`: Dense retrieval methods
- `hybrid`: Fusion methods combining multiple approaches
- `neural`: Advanced neural retrieval methods
- `general`: Uncategorized methods

## Cross-Encoder Configuration

### NVIDIA API Setup
The NVIDIA API key is included in the script, but you can override it:

```bash
# Using environment variable
export NVIDIA_API_KEY="your-api-key-here"
python scripts/evaluate_retrieval.py --datasets trec-covid

# Using command line argument
python scripts/evaluate_retrieval.py --datasets trec-covid --nvidia-api-key "your-api-key-here"
```

### Local Cross-Encoder Only
Skip the NVIDIA API and use only local MiniLM:

```bash
python scripts/evaluate_retrieval.py --datasets trec-covid --minilm-only
```

## Output Files

Each evaluation run generates timestamped files:

### Single Dataset: `results/evaluations/{dataset}/`
### Multi-Dataset: `results/evaluations/multi_dataset/`

### 1. Complete Results (`evaluation_results_YYYYMMDD_HHMMSS.json`)
```json
{
  "multi_dataset_summary": {
    "datasets": ["trec-covid", "scidocs"],
    "methods": ["basic_bm25", "enhanced_bm25", "semantic", "rrf"],
    "evaluation_date": "2024-01-15T10:30:00",
    "total_datasets": 2
  },
  "aggregated_metrics": {
    "basic_bm25": {
      "average_across_datasets": {
        "NDCG@10": 0.6234,
        "NDCG@10_std": 0.0234,
        "MRR@10": 0.5123,
        "Precision@10": 0.4567,
        "Recall@100": 0.7890
      },
      "per_dataset": {
        "trec-covid": {...},
        "scidocs": {...}
      }
    }
  },
  "cross_encoder_stats": {
    "basic_bm25": {
      "per_dataset": {
        "trec-covid": {
          "nvidia": {
            "overall": {
              "avg_score": 0.1234,
              "std_score": 0.0456,
              "min_score": -0.2345,
              "max_score": 0.8901,
              "total_scores": 1000,
              "total_queries": 50
            },
            "per_query": {...}
          },
          "minilm": {
            "overall": {...},
            "per_query": {...}
          }
        }
      }
    }
  }
}
```

### 2. Aggregated Summary (`aggregated_summary_YYYYMMDD_HHMMSS.json`)
Condensed version with just summary metrics and cross-encoder stats.

### 3. Detailed Results (`detailed_results_YYYYMMDD_HHMMSS.pkl`)
Complete retrieval results for every query on every dataset, including:
- All retrieved chunks with scores
- Separate NVIDIA and MiniLM cross-encoder scores for each chunk
- Detailed metadata and timing information

## Example Output

### Single Dataset
```
🔍 RUMIR COMPREHENSIVE EVALUATION
============================================================
Datasets: trec-covid
Retrievers: All available
Max queries per dataset: 100
Top-k retrieval: 100
K values for metrics: [1, 3, 5, 10, 100]
Cross-encoders: True
  - NVIDIA API: ✓
  - MiniLM local: ✓
============================================================

================================================================================
RUMIR EVALUATION RESULTS - TREC-COVID
================================================================================

📊 INFORMATION RETRIEVAL METRICS
--------------------------------------------------
Method          NDCG@10    MRR@10     P@10       R@100      
----------------------------------------------------------------------
basic_bm25      0.6234     0.5123     0.4567     0.7890     
enhanced_bm25   0.6456     0.5234     0.4678     0.7901     
semantic        0.6789     0.5456     0.4789     0.8012     
rrf             0.7012     0.5678     0.4901     0.8123     

🎯 CROSS-ENCODER SCORES (SEPARATE)
--------------------------------------------------

BASIC_BM25:
  trec-covid - NVIDIA avg: 0.1234
  trec-covid - MiniLM avg: 0.5678

ENHANCED_BM25:
  trec-covid - NVIDIA avg: 0.1345
  trec-covid - MiniLM avg: 0.5789

🏆 BEST PERFORMING METHOD
------------------------------
Method: rrf
NDCG@10: 0.7012
```

### Multi-Dataset
```
🔍 RUMIR COMPREHENSIVE EVALUATION
============================================================
Datasets: trec-covid, scidocs, fiqa
Retrievers: All available
Max queries per dataset: 50
============================================================

================================================================================
RUMIR MULTI-DATASET EVALUATION RESULTS
================================================================================
Datasets: trec-covid, scidocs, fiqa
Methods: basic_bm25, enhanced_bm25, semantic, rrf
Evaluation date: 2024-01-15T14:30:00

📊 AGGREGATED METRICS (AVERAGE ACROSS DATASETS)
------------------------------------------------------------
Method          NDCG@10      MRR@10       P@10         R@100       
---------------------------------------------------------------------------
basic_bm25      0.5234       0.4123       0.3567       0.6890      
enhanced_bm25   0.5456       0.4234       0.3678       0.6901      
semantic        0.5789       0.4456       0.3789       0.7012      
rrf             0.6012       0.4678       0.3901       0.7123      

🎯 CROSS-ENCODER SCORES (SEPARATE)
------------------------------------------------------------

BASIC_BM25:
  trec-covid - NVIDIA avg: 0.1234
  trec-covid - MiniLM avg: 0.5678
  scidocs - NVIDIA avg: 0.1456
  scidocs - MiniLM avg: 0.5234
  fiqa - NVIDIA avg: 0.1123
  fiqa - MiniLM avg: 0.5345

🏆 BEST PERFORMING METHOD (AVERAGE ACROSS DATASETS)
----------------------------------------
Method: rrf
Average NDCG@10: 0.6012
```

## Research Applications

### 1. Cross-Dataset Method Comparison
```python
from src.evaluation import RUMIREvaluator

# Compare methods across multiple datasets
evaluator = RUMIREvaluator(
    dataset_names=["trec-covid", "scidocs", "fiqa"],
    nvidia_api_key="your-key"
)
results = evaluator.evaluate_all_methods(max_queries=100)

# Analyze cross-dataset performance
for method, metrics in results["aggregated_metrics"].items():
    avg_ndcg = metrics["average_across_datasets"]["NDCG@10"]
    std_ndcg = metrics["average_across_datasets"]["NDCG@10_std"]
    print(f"{method}: {avg_ndcg:.4f} ± {std_ndcg:.4f}")
```

### 2. Cross-Encoder Analysis (Separate Scores)
```python
# Load detailed results
import pickle
with open("detailed_results_20240115_103000.pkl", "rb") as f:
    detailed_results = pickle.load(f)

# Analyze NVIDIA vs MiniLM correlation
for dataset, dataset_results in detailed_results.items():
    for method, method_results in dataset_results.items():
        nvidia_scores = []
        minilm_scores = []
        
        for query_results in method_results.values():
            for result in query_results:
                if "nvidia_ce_score" in result:
                    nvidia_scores.append(result["nvidia_ce_score"])
                if "minilm_ce_score" in result:
                    minilm_scores.append(result["minilm_ce_score"])
        
        if nvidia_scores and minilm_scores:
            correlation = np.corrcoef(nvidia_scores, minilm_scores)[0, 1]
            print(f"{dataset} - {method}: correlation = {correlation:.3f}")
```

### 3. Adding Custom Retrievers
```python
# Add a new hybrid retriever
@register_retriever(
    name="weighted_fusion",
    description="Weighted fusion of BM25 and semantic search",
    category="hybrid",
    dependencies=["bm25_index", "faiss_index"]
)
class WeightedFusionRetriever(BaseRetriever):
    def __init__(self, dataset_name: str, bm25_weight: float = 0.7, **kwargs):
        super().__init__(dataset_name, **kwargs)
        self.bm25_weight = bm25_weight
        self.semantic_weight = 1.0 - bm25_weight
        # Initialize component retrievers...
    
    def search(self, query: str, top_k: int = 10, **kwargs):
        # Implement weighted fusion logic
        return fused_results

# Now it's automatically available in evaluations
evaluator = RUMIREvaluator(
    dataset_names=["trec-covid"],
    retriever_names=["basic_bm25", "semantic", "weighted_fusion"]
)
```

## Configuration

### Evaluation Parameters
- `top_k`: Number of results to retrieve (default: 100)
- `max_queries`: Limit evaluation to N queries per dataset (default: all)
- `k_values`: List of k values for metrics (default: [1, 3, 5, 10, 100])

### Cross-Encoder Settings
- `nvidia_api_key`: NVIDIA API key for cross-encoder access
- `use_cross_encoders`: Enable/disable cross-encoder scoring
- `minilm_only`: Use only local MiniLM cross-encoder

### Retriever Selection
- `retrievers`: List of specific retrievers to evaluate (default: all available)
- Use `--list-retrievers` to see available options

### Output Options
- `output_dir`: Custom directory for results (default: results/evaluations/)
- `log_level`: Logging verbosity (DEBUG, INFO, WARNING, ERROR)

## Troubleshooting

### Common Issues

1. **Dataset not found**: Run data preparation first
   ```bash
   python scripts/prepare_datasets.py --datasets trec-covid scidocs
   ```

2. **Indices not found**: Build indices first
   ```bash
   python scripts/build_indices.py --dataset trec-covid --all-types
   python scripts/build_indices.py --dataset scidocs --all-types
   ```

3. **NVIDIA API errors**: Check API key and rate limits
   ```bash
   python scripts/evaluate_retrieval.py --datasets trec-covid --minilm-only
   ```

4. **Memory issues with multi-dataset**: Reduce max_queries or top_k
   ```bash
   python scripts/evaluate_retrieval.py --datasets trec-covid scidocs fiqa --max-queries 25 --top-k 50
   ```

5. **Retriever not found**: Check available retrievers
   ```bash
   python scripts/evaluate_retrieval.py --list-retrievers
   ```

### Performance Tips

- Use `--no-cross-encoders` for faster evaluation during development
- Limit `--max-queries` for quick testing across multiple datasets
- The NVIDIA API has rate limits, so batch processing is handled automatically
- Local MiniLM cross-encoder benefits from GPU acceleration (CUDA, MPS on Apple Silicon, or CPU fallback)
- Multi-dataset evaluation processes datasets sequentially for memory efficiency

### Token Importance Analysis

The `--show-tokens` flag enables **dual evaluation mode**, which compares original queries against token-enhanced queries:

### How It Works

1. **Original Query Evaluation**: Runs retrieval with the original query and extracts token importance using cross-encoder attention analysis
2. **Query Enhancement**: Identifies the top 3 most important tokens from the retrieved passage and adds them to the original query
3. **Enhanced Query Evaluation**: Runs retrieval again with the enhanced query
4. **Comparison**: Computes metrics for both versions and shows deltas (Enhanced - Original)

### Usage Examples

```bash
# Basic dual evaluation
python scripts/evaluate_retrieval.py \
  --datasets scidocs \
  --retrievers bm25_reranked semantic_reranked \
  --max-queries 10 \
  --show-tokens \
  --minilm-only

# Your specific example
python scripts/evaluate_retrieval.py \
  --datasets scidocs \
  --retrievers bm25 semantic_ivfpq bm25_reranked semantic_reranked \
  --max-queries 5 \
  --k-values 10 20 100 \
  --top-k 100 \
  --minilm-only \
  --show-tokens
```

### Requirements

- Only works with reranked methods (`bm25_reranked`, `semantic_reranked`, `rrf_reranked`)
- Requires MiniLM cross-encoder (use `--minilm-only`)  
- Cannot be used with `--no-cross-encoders`

### Output Format

Results are grouped by method showing:
- **Original**: Metrics from original queries
- **Enhanced**: Metrics from token-enhanced queries  
- **Delta (Δ)**: Difference between enhanced and original
- **% Change**: Percentage improvement/degradation
- **Enhancement Statistics**: Success rate, tokens added, examples

Example output:
```
📊 BM25 + CE Reranked
──────────────────────
Metric          Original    Enhanced    Delta       % Change
──────────────────────────────────────────────────────────
Precision@10    0.6500      0.7200      +0.0700 ↑  +10.8%
Recall@10       0.4200      0.4850      +0.0650 ↑  +15.5%
MRR@10          0.7100      0.7450      +0.0350 ↑  +4.9%
NDCG@10         0.6800      0.7200      +0.0400 ↑  +5.9%
```

This analysis helps determine whether query expansion using cross-encoder token importance can improve retrieval performance.

## Integration with BEIR

The evaluation system is designed to be compatible with BEIR's evaluation framework while providing additional features:

```python
# Convert results to BEIR format for individual datasets
for dataset_name, dataset_results in detailed_results.items():
    beir_results = {}
    for query_id, query_results in dataset_results["rrf"].items():
        beir_results[query_id] = {
            result["doc_id"]: result["score"] 
            for result in query_results
        }
    
    # Use with BEIR's evaluation
    from beir.retrieval.evaluation import EvaluateRetrieval
    evaluator = EvaluateRetrieval()
    beir_metrics = evaluator.evaluate(qrels, beir_results, k_values=[10, 100])
```

This comprehensive evaluation system provides research-quality metrics and analysis capabilities for comparing information retrieval methods across single or multiple datasets, with state-of-the-art cross-encoder scoring kept completely separate for detailed analysis. 