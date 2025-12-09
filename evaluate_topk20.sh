#!/bin/bash

# Evaluation script for all 7 datasets with top-k 20 (more realistic RAG scenario)
# Usage: ./evaluate_topk20.sh

# Create logs directory if it doesn't exist
mkdir -p topk20_logs

# Define datasets
DATASETS=("HotpotQA" "MSMARCO" "FEVER" "Climate-FEVER" "NQ" "FiQA" "TREC-Covid")

# Define retrievers - including all existing plus new ones
RETRIEVERS="bm25 bm25_reranked semantic_ivfpq semantic_reranked rrf semantic_enriched_rrf ce_score_fusion semantic_enriched_score_fusion semantic_enriched_bm25 concat_enriched semantic_enriched_query_score_fusion"

# Parameters for top-k 20 scenario
TOP_K=20
K_VALUES="10 20"  # Changed to 10 and 20 for more realistic RAG evaluation
TOKEN_EXTRACTION_DOCS=10
TOKENS_TO_ADD=10
MAX_QUERIES=500

echo "Starting top-k 20 evaluation runs for all datasets..."
echo "This simulates more realistic RAG scenarios where ~20 chunks are retrieved"
echo ""
echo "Datasets: ${DATASETS[@]}"
echo "Retrievers: $RETRIEVERS"
echo "Top-k: $TOP_K"
echo "K-values: $K_VALUES"
echo "Token extraction docs: $TOKEN_EXTRACTION_DOCS"
echo "Tokens to add: $TOKENS_TO_ADD"
echo "Max queries: $MAX_QUERIES"
echo ""

# Run evaluation for each dataset
for DATASET in "${DATASETS[@]}"; do
    echo "=========================================="
    echo "Running top-k 20 evaluation for dataset: $DATASET"
    echo "=========================================="
    
    # Convert dataset name to lowercase for the script (if needed)
    DATASET_LOWER=$(echo "$DATASET" | tr '[:upper:]' '[:lower:]' | sed 's/_/-/g')
    
    # Define log file
    LOG_FILE="topk20_logs/${DATASET}_topk20_evaluation.log"
    
    echo "Starting evaluation for $DATASET at $(date)"
    echo "Log file: $LOG_FILE"
    
    # Run the evaluation
    python3.10 scripts/evaluate_retrieval.py \
        --datasets "$DATASET_LOWER" \
        --max-queries $MAX_QUERIES \
        --retrievers $RETRIEVERS \
        --top-k $TOP_K \
        --k-values $K_VALUES \
        --token-extraction-docs $TOKEN_EXTRACTION_DOCS \
        --tokens-to-add $TOKENS_TO_ADD \
        --minilm > "$LOG_FILE" 2>&1
    
    # Check if the evaluation was successful
    if [ $? -eq 0 ]; then
        echo "✓ Top-k 20 evaluation completed successfully for $DATASET"
    else
        echo "✗ Top-k 20 evaluation failed for $DATASET (check $LOG_FILE for details)"
    fi
    
    echo "Finished evaluation for $DATASET at $(date)"
    echo ""
done

echo "=========================================="
echo "All top-k 20 dataset evaluations completed!"
echo "=========================================="
echo "Summary:"
for DATASET in "${DATASETS[@]}"; do
    LOG_FILE="topk20_logs/${DATASET}_topk20_evaluation.log"
    if [ -f "$LOG_FILE" ]; then
        echo "- $DATASET: Log available at $LOG_FILE"
    else
        echo "- $DATASET: ✗ No log file found"
    fi
done

echo ""
echo "All top-k 20 logs are in the 'topk20_logs/' directory"
echo "These results show performance in more realistic RAG scenarios (20 retrieved chunks)"
echo "Total runtime: Started at script start, finished at $(date)"