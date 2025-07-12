# Dataset Annotations and Qrels Handling in RUMIR

This document explains how relevance judgments (qrels) and annotations are handled for different datasets in the RUMIR retrieval framework.

## Overview

**IMPORTANT**: RUMIR uses a **unified approach** for handling qrels across all datasets. There is **NO dataset-specific qrels processing**. All datasets are processed through the BEIR framework, which provides a standardized interface.

## Qrels Format

All datasets use the standard BEIR qrels format:

```python
qrels: Dict[str, Dict[str, int]]
# Structure: {query_id: {document_id: relevance_score}}
```

### Example
```python
{
    "query_1": {
        "doc_123": 2,    # Highly relevant
        "doc_456": 1,    # Relevant  
        "doc_789": 0     # Not relevant (usually omitted)
    },
    "query_2": {
        "doc_234": 1,
        "doc_567": 3
    }
}
```

### Relevance Score Meanings
- `0`: Not relevant (typically not included in qrels files)
- `1`: Relevant
- `2`: Highly relevant  
- `3`: Very highly relevant (some datasets use this)

## Data Loading Process

### Main Loading Code
**File**: `src/data/loader.py:80`

```python
corpus, queries, qrels = GenericDataLoader(data_folder=str(dataset_path)).load(split=split)
```

The `GenericDataLoader` from BEIR handles all dataset-specific parsing internally, ensuring RUMIR receives a standardized format regardless of the original dataset format.

### Qrels Validation
**File**: `src/data/loader.py:105-116`

```python
# Validate qrels completeness
total_relevance_judgments = sum(len(query_rels) for query_rels in qrels.values())
logger.info(f"Total relevance judgments: {total_relevance_judgments}")

# Warn if qrels seem incomplete
if len(qrels) < len(queries):
    logger.warning(f"Qrels incomplete: {len(qrels)} qrels for {len(queries)} queries")
```

## Dataset-Specific Notes

While RUMIR treats all datasets uniformly, the underlying qrels may come from different sources and have different characteristics:

### Out-of-Domain Datasets
- **msmarco**: MS MARCO passage ranking dataset
- **trec-covid**: TREC-COVID information retrieval dataset
- **fiqa**: Financial question answering dataset
- **quora**: Quora question pairs dataset
- **scidocs**: Scientific document citation prediction
- **webis-touche2020**: Argument retrieval dataset
- **cqadupstack**: Community question answering
- **climate-fever**: Climate science fact verification
- **scifact**: Scientific fact verification
- **arguana**: Argument mining dataset
- **nfcorpus**: Nutrition facts corpus
- **robust04**: TREC Robust 2004 dataset
- **signal1m**: Signal media dataset
- **trec-news**: TREC news track
- **bioasq**: Biomedical question answering

### In-Domain Datasets  
- **nq**: Natural Questions dataset
- **hotpotqa**: Multi-hop reasoning dataset
- **fever**: Fact verification dataset
- **dbpedia-entity**: Entity linking dataset

**Note**: The "in-domain" vs "out-of-domain" distinction is for evaluation purposes and does not affect qrels processing.

## Storage and Persistence

### Qrels Storage
**File**: `scripts/prepare_datasets.py:138`

```python
save_data(qrels, dataset_dir / "qrels.pkl", format="pickle")
```

All qrels are stored as pickle files in: `/results/{dataset_name}/qrels.pkl`

### Loading in Evaluation
**File**: `src/evaluation/evaluator.py:131`

```python
qrels = load_data(dataset_dir / "qrels.pkl")
```

## Analysis Tools

### Primary Analysis Scripts

1. **`scripts/examine_qrels.py`**
   - Shows sample query-document pairs for verification
   - Analyzes qrels distribution and statistics
   - Validates qrels completeness

2. **`analyze_qrels.py`**
   - Detailed qrels analysis (example with TREC-COVID)
   - Statistics on relevance score distribution
   - Query-document relationship examples

### Analysis Functions
**File**: `src/data/loader.py:182-215`

```python
def _analyze_qrels(self, qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    # Generic qrels analysis for all datasets:
    # - Count judgments by relevance level
    # - Calculate average relevant documents per query
    # - Min/max relevant docs per query
```

## Evaluation Metrics

### Metrics Computation
**File**: `src/evaluation/metrics.py`

All information retrieval metrics use the same qrels format:

```python
def compute_mrr(qrels: Dict[str, Dict[str, int]], results: Dict[str, List[Dict[str, Any]]], k_values: List[int]) -> Dict[str, float]
def compute_ndcg(qrels: Dict[str, Dict[str, int]], ...)
def compute_precision(qrels: Dict[str, Dict[str, int]], ...)  
def compute_recall(qrels: Dict[str, Dict[str, int]], ...)
```

### Evaluation Pipeline
**File**: `src/evaluation/evaluator.py:459`

```python
metrics = IRMetrics.compute_all_metrics(qrels, results, k_values)
```

## Key Design Principles

1. **Standardization**: All datasets are normalized to the same qrels format
2. **Simplicity**: No dataset-specific processing logic in RUMIR
3. **Reliability**: BEIR handles dataset-specific parsing and validation
4. **Consistency**: Same evaluation metrics and analysis tools for all datasets
5. **Transparency**: All qrels are stored in human-readable pickle format

## Data Quality Assurance

### Automatic Validation
- **Completeness check**: Warns if qrels don't cover all queries
- **Statistics logging**: Logs total judgments and distribution
- **Format validation**: BEIR ensures proper format conversion

### Manual Verification Tools
- **Sample display**: `examine_qrels.py` shows sample entries
- **Distribution analysis**: Relevance score distribution statistics
- **Coverage analysis**: Query coverage and judgment density

## Important Notes

1. **No Custom Parsers**: RUMIR relies entirely on BEIR's dataset loaders
2. **Unified Interface**: All datasets expose the same qrels API
3. **Original Formats**: Dataset-specific formats are handled by BEIR internally
4. **Quality Control**: Built-in validation ensures data integrity
5. **Research Reproducibility**: Standardized format enables consistent evaluation

## Files to Check for Qrels Processing

- `src/data/loader.py` - Main qrels loading and validation
- `src/evaluation/evaluator.py` - Qrels usage in evaluation
- `src/evaluation/metrics.py` - Metrics computation with qrels
- `scripts/examine_qrels.py` - Qrels analysis tools
- `scripts/prepare_datasets.py` - Qrels storage

This unified approach ensures that all datasets are processed consistently while maintaining compatibility with the BEIR ecosystem and enabling fair comparison across different retrieval methods.