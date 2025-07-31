# RUMIR - Retrieval-Augmented Information Retrieval

A system for testing different retrieval and ranking strategies using multiple indexing approaches (BM25 + semantic embeddings).

## Quick Start

### 1. Setup
```bash
# Install dependencies (assumed Python environment is ready)
pip install -r requirements.txt  # if requirements.txt exists
```

### 2. Prepare Datasets
```bash
python scripts/prepare_datasets.py --datasets nfcorpus scidocs --embed
```

### 3. Build Indices
```bash
python scripts/build_indices.py --datasets nfcorpus scidocs
```

### 4. Evaluate Retrieval
```bash
python scripts/evaluate_retrieval.py --datasets nfcorpus --retrievers bm25 semantic fusion
```

## Available Datasets

**Small/Fast (good for testing):**
- `nfcorpus` - Nutrition corpus
- `scidocs` - Scientific documents
- `fiqa` - Financial QA

**Larger datasets:**
- `msmarco`, `fever`, `nq`, `hotpotqa`, `climate-fever`

## Configuration

Edit `config.yaml` to modify:
- Embedding models
- Indexing parameters  
- Retrieval strategies
- Evaluation metrics

## Output

Results are saved to:
- `results/` - Processed data, embeddings, indices
- `results/evaluations/` - Performance metrics