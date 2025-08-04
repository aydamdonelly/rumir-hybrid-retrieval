#!/bin/bash

# Grid search script for semantic_enriched_score_fusion with different token and document parameters
# Usage: ./grid_search_enriched.sh

# Create grid search logs directory
mkdir -p grid_search_logs

# Define parameter ranges
TOKENS_TO_ADD_VALUES=(5 10 30 50)
TOKEN_EXTRACTION_DOCS_VALUES=(5 10 15 20)

# Use three datasets for grid search
DATASETS=("msmarco" "hotpotqa" "fever")

# Only test the semantic_enriched_score_fusion retriever for grid search
RETRIEVER="semantic_enriched_score_fusion"

# Common parameters
TOP_K=100
K_VALUES="10 20 50 100"
MAX_QUERIES=500

echo "Starting grid search for semantic_enriched_score_fusion..."
echo "Datasets: ${DATASETS[@]}"
echo "Retriever: $RETRIEVER"
echo "Tokens to add values: ${TOKENS_TO_ADD_VALUES[@]}"
echo "Token extraction docs values: ${TOKEN_EXTRACTION_DOCS_VALUES[@]}"
echo "Total combinations: $((${#DATASETS[@]} * ${#TOKENS_TO_ADD_VALUES[@]} * ${#TOKEN_EXTRACTION_DOCS_VALUES[@]}))"
echo ""

COMBINATION_COUNT=0
TOTAL_COMBINATIONS=$((${#DATASETS[@]} * ${#TOKENS_TO_ADD_VALUES[@]} * ${#TOKEN_EXTRACTION_DOCS_VALUES[@]}))

# Run grid search
for DATASET in "${DATASETS[@]}"; do
    echo "----------------------------------------"
    echo "Starting grid search for dataset: $DATASET"
    echo "----------------------------------------"
    
    for TOKENS_TO_ADD in "${TOKENS_TO_ADD_VALUES[@]}"; do
        for TOKEN_EXTRACTION_DOCS in "${TOKEN_EXTRACTION_DOCS_VALUES[@]}"; do
            COMBINATION_COUNT=$((COMBINATION_COUNT + 1))
            
            echo "=========================================="
            echo "Grid search combination $COMBINATION_COUNT/$TOTAL_COMBINATIONS"
            echo "Dataset: $DATASET"
            echo "Tokens to add: $TOKENS_TO_ADD"
            echo "Token extraction docs: $TOKEN_EXTRACTION_DOCS"
            echo "=========================================="
        
            # Define log file with parameters in name
            LOG_FILE="grid_search_logs/${DATASET}_${RETRIEVER}_tokens${TOKENS_TO_ADD}_docs${TOKEN_EXTRACTION_DOCS}.log"
            
            echo "Starting evaluation at $(date)"
            echo "Log file: $LOG_FILE"
            
            # Run the evaluation
            python3.10 scripts/evaluate_retrieval.py \
                --datasets "$DATASET" \
                --max-queries $MAX_QUERIES \
                --retrievers "$RETRIEVER" \
                --top-k $TOP_K \
                --k-values $K_VALUES \
                --token-extraction-docs $TOKEN_EXTRACTION_DOCS \
                --tokens-to-add $TOKENS_TO_ADD \
                --minilm > "$LOG_FILE" 2>&1
            
            # Check if the evaluation was successful
            if [ $? -eq 0 ]; then
                echo "✓ Grid search combination completed successfully"
            else
                echo "✗ Grid search combination failed (check $LOG_FILE for details)"
            fi
            
            echo "Finished combination at $(date)"
            echo ""
        done
    done
    
    echo "Finished grid search for dataset: $DATASET"
    echo ""
done

echo "=========================================="
echo "Grid search completed!"
echo "=========================================="
echo "Results summary:"
echo "Datasets: ${DATASETS[@]}"
echo "Retriever: $RETRIEVER"
echo ""

# Display results summary
echo "Parameter combinations tested:"
for DATASET in "${DATASETS[@]}"; do
    echo ""
    echo "Dataset: $DATASET"
    for TOKENS_TO_ADD in "${TOKENS_TO_ADD_VALUES[@]}"; do
        for TOKEN_EXTRACTION_DOCS in "${TOKEN_EXTRACTION_DOCS_VALUES[@]}"; do
            LOG_FILE="grid_search_logs/${DATASET}_${RETRIEVER}_tokens${TOKENS_TO_ADD}_docs${TOKEN_EXTRACTION_DOCS}.log"
            if [ -f "$LOG_FILE" ]; then
                echo "  ✓ Tokens: $TOKENS_TO_ADD, Docs: $TOKEN_EXTRACTION_DOCS - Log: $LOG_FILE"
            else
                echo "  ✗ Tokens: $TOKENS_TO_ADD, Docs: $TOKEN_EXTRACTION_DOCS - No log file found"
            fi
        done
    done
done

echo ""
echo "All grid search logs are in the 'grid_search_logs/' directory"
echo "Total runtime: Finished at $(date)"