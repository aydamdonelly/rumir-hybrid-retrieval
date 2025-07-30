#!/bin/bash

# === Config ===
DATASETS=("msmarco" "climate-fever" "fever" "nq" "hotpotqa" "fiqa" "trec-covid")
RERANKERS=("bge" "minilm")
RETRIEVERS="bm25 semantic_ivfpq rrf semantic_enriched_rrf ce_score_fusion semantic_enriched_score_fusion"
MAX_QUERIES=1000
TOP_K=100
K_VALUES="100"
TOKENS_TO_ADD=10
TOKEN_EXTRACTION_DOCS=10

# === Create output folder ===
mkdir -p 1000query

# === Run all combinations sequentially, in subshells ===
for dataset in "${DATASETS[@]}"; do
    for reranker in "${RERANKERS[@]}"; do

        LOG_FILE="1000query/${dataset}_${reranker}.log"

        echo -e "\n--- Starting: $dataset + $reranker ---"
        echo "Logging to: $LOG_FILE"

        (
            python3.10 scripts/evaluate_retrieval.py \
                --datasets $dataset \
                --$reranker \
                --tokens-to-add $TOKENS_TO_ADD \
                --token-extraction-docs $TOKEN_EXTRACTION_DOCS \
                --retrievers $RETRIEVERS \
                --top-k $TOP_K \
                --k-values $K_VALUES \
                --max-queries $MAX_QUERIES \
                > "$LOG_FILE" 2>&1

            if [ $? -eq 0 ]; then
                echo "✅ Finished: $dataset + $reranker"
            else
                echo "❌ Failed: $dataset + $reranker – check $LOG_FILE"
            fi
        )

    done
done

echo -e "\n🎉 All evaluations done."
