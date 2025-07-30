#!/bin/bash
#
# Comprehensive evaluation script for 1000-query runs
# =======================================================
#
# Runs all specified datasets against both BGE and MiniLM rerankers
# with consistent parameters for query expansion and retrieval.
#

# --- Configuration ---
DATASETS=("msmarco" "climate-fever" "fever" "nq" "hotpotqa" "fiqa" "trec-covid")
RERANKERS=("bge" "minilm")
RETRIEVERS="bm25 semantic_ivfpq rrf semantic_enriched_rrf ce_score_fusion semantic_enriched_score_fusion"
MAX_QUERIES=1000
TOP_K=100
K_VALUES="100"
TOKENS_TO_ADD=10
TOKEN_EXTRACTION_DOCS=10

# --- Script Body ---
echo "Starting comprehensive 1000-query evaluation..."
echo "================================================="
echo "Datasets: ${DATASETS[@]}"
echo "Rerankers: ${RERANKERS[@]}"
echo "Retrievers: $RETRIEVERS"
echo "Max Queries: $MAX_QUERIES"
echo "Top-K: $TOP_K"
echo "================================================="

# Loop through each dataset
for dataset in "${DATASETS[@]}"; do
    echo -e "\n--- Processing dataset: $dataset ---"
    
    # Loop through each reranker
    for reranker in "${RERANKERS[@]}"; do
        log_file="1000query/${dataset}_${reranker}.log"
        echo "  Running all retrievers with reranker: $reranker"
        echo "  Logging to: $log_file"
        
        # Construct the command with all retrievers
        command="python3.10 scripts/evaluate_retrieval.py \
            --datasets $dataset \
            --$reranker \
            --tokens-to-add $TOKENS_TO_ADD \
            --token-extraction-docs $TOKEN_EXTRACTION_DOCS \
            --retrievers $RETRIEVERS \
            --top-k $TOP_K \
            --k-values $K_VALUES \
            --max-queries $MAX_QUERIES"
        
        # Print command for verification
        echo "  Executing: $command"
        
        # Run the command and redirect output to log file
        $command > "$log_file" 2>&1 &
        
        # Capture PID and wait for the process to complete
        pid=$!
        echo "  Process started with PID: $pid"
        wait $pid
        
        # Check exit code
        if [ $? -eq 0 ]; then
            echo "  ✅ Success: Evaluation for $dataset with $reranker completed."
        else
            echo "  ❌ Error: Evaluation for $dataset with $reranker failed. Check $log_file for details."
        fi
    done
done

echo -e "\n================================================="
echo "All evaluation runs are complete."
echo "=================================================" 