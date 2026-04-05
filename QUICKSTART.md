# Quick Start Guide for Patent Evaluation

This guide shows you exactly what to run to set up and evaluate all retrievers for the patent.

## Problem: LanceDB/Numpy Compatibility Error

If you see `ImportError: cannot import name 'NaN' from 'numpy'`, run:

```bash
cd /data/user_data/adam/rumir
conda activate rumir_venv/

# Fix the dependency issue
pip install --upgrade "lancedb>=0.16.0"

# Verify it's fixed
python -c "import lancedb; print(f'lancedb: {lancedb.__version__}')"
```

**OR** use the automated fix script:

```bash
./scripts/fix_dependencies.sh
```

---

## Full Pipeline (15 Datasets, 11 Retrievers)

### Step 1: Setup (if not done yet)

Download and prepare all 15 working datasets with embeddings:

```bash
cd /data/user_data/adam/rumir
conda activate rumir_venv/

# This will take 2-4 hours
./scripts/run_setup_all.sh
```

### Step 2: Build Indices

Build BM25 and IVFPQ indices for all datasets:

```bash
# Fix dependencies first (if needed)
pip install --upgrade "lancedb>=0.16.0"

# Build all indices (30-60 minutes)
./scripts/run_build_all.sh > build_all.log 2>&1 &

# Monitor progress
tail -f build_all.log
```

### Step 3: Run Evaluation

Evaluate all 11 retrievers on all 15 datasets:

```bash
# Full evaluation (8-20 hours)
./scripts/run_evaluate_all.sh > evaluate_all.log 2>&1 &

# Monitor progress
tail -f evaluate_all.log
```

---

## Quick Test (2 Datasets)

For testing before the full run:

```bash
# Setup (5-10 minutes)
./scripts/run_setup_all.sh --quick

# Build indices (2-5 minutes)
./scripts/run_build_all.sh --quick

# Evaluate (30-60 minutes)
./scripts/run_evaluate_all.sh --quick
```

---

## Retrievers Being Evaluated (11)

| Category | Retriever | Description |
|----------|-----------|-------------|
| **Baseline** | `bm25` | Lexical BM25 |
| | `semantic_ivfpq` | Dense IVFPQ |
| **Reranked** | `bm25_reranked_minilm` | BM25 + MiniLM CE |
| | `bm25_reranked_bge` | BM25 + BGE CE |
| | `semantic_ivfpq_reranked_minilm` | IVFPQ + MiniLM CE |
| | `semantic_ivfpq_reranked_bge` | IVFPQ + BGE CE |
| **Hybrid** | `rrf` | Reciprocal Rank Fusion |
| | `ce_score_fusion` | CE Score Fusion |
| **Novel (Patent)** | `semantic_enriched_bm25` | Expanded query BM25 only |
| | `semantic_enriched_score_fusion` | **Main patent method** (Claims 1 & 2) |
| | `semantic_enriched_score_fusion_adaptive` | **+ Entropy params** (Claim 3) |

---

## Datasets (15 Working)

**Out-of-Domain (11):**
- msmarco, trec-covid, fiqa, quora, scidocs
- webis-touche2020, cqadupstack, climate-fever
- scifact, arguana, nfcorpus

**In-Domain (4):**
- nq, hotpotqa, fever, dbpedia-entity

**Excluded (4):** bioasq, trec-news, robust04, signal1m (download fails)

---

## Troubleshooting

### Issue: `python3.10 not found`

The scripts use `python3.10`. If you're using conda, the Python is just `python`. Update scripts:

```bash
# Replace python3.10 with python in all scripts
sed -i 's/python3\.10/python/g' scripts/run_*.sh
```

### Issue: `ImportError: cannot import name 'NaN' from 'numpy'`

**Solution:**
```bash
pip install --upgrade "lancedb>=0.16.0"
```

### Issue: `Dataset directory not found`

Make sure you ran setup first:
```bash
./scripts/run_setup_all.sh
```

### Issue: Scripts running in wrong directory

All scripts automatically `cd` to project root, but make sure you run from `/data/user_data/adam/rumir`:

```bash
cd /data/user_data/adam/rumir
./scripts/run_build_all.sh
```

---

## Results

After evaluation completes, results are saved to:
```
/data/user_data/adam/rumir/results/evaluations/
├── multi_dataset/
│   ├── evaluation_summary_TIMESTAMP.json    ← Main results table
│   └── evaluation_detailed_TIMESTAMP.json   ← Per-query breakdown
```

The summary JSON contains metrics for all retrievers across all datasets, perfect for your paper's results section.


