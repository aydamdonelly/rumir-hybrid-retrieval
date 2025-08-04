#!/bin/bash

# Main evaluation script for all 7 datasets with extended retriever list
# Usage: ./evaluate_all_datasets.sh

# Create logs directory if it doesn't exist
mkdir -p logs

# Define datasets
DATASETS=("HotpotQA" "MSMARCO" "FEVER" "Climate-FEVER" "NQ" "FiQA" "TREC-Covid")

# Define retrievers - including all existing plus new ones
RETRIEVERS="bm25 bm25_reranked semantic_ivfpq semantic_reranked rrf semantic_enriched_rrf ce_score_fusion semantic_enriched_score_fusion semantic_enriched_bm25 concat_enriched semantic_enriched_query_score_fusion"

# Common parameters
TOP_K=100
K_VALUES="10 20 50 100"
TOKEN_EXTRACTION_DOCS=10
TOKENS_TO_ADD=30
MAX_QUERIES=500

echo "Starting evaluation runs for all datasets..."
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
    echo "Running evaluation for dataset: $DATASET"
    echo "=========================================="
    
    # Convert dataset name to lowercase for the script (if needed)
    DATASET_LOWER=$(echo "$DATASET" | tr '[:upper:]' '[:lower:]' | sed 's/_/-/g')
    
    # Define log file
    LOG_FILE="logs/${DATASET}_evaluation.log"
    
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
        --bge > "$LOG_FILE" 2>&1
    
    # Check if the evaluation was successful
    if [ $? -eq 0 ]; then
        echo "✓ Evaluation completed successfully for $DATASET"
    else
        echo "✗ Evaluation failed for $DATASET (check $LOG_FILE for details)"
    fi
    
    echo "Finished evaluation for $DATASET at $(date)"
    echo ""
done

echo "=========================================="
echo "All dataset evaluations completed!"
echo "=========================================="
echo "Summary:"
for DATASET in "${DATASETS[@]}"; do
    LOG_FILE="logs/${DATASET}_evaluation.log"
    if [ -f "$LOG_FILE" ]; then
        echo "- $DATASET: Log available at $LOG_FILE"
    else
        echo "- $DATASET: ✗ No log file found"
    fi
done

echo ""
echo "Total runtime: Started at script start, finished at $(date)"