#!/bin/bash
# =============================================================================
# RUMIR Evaluation Script: Comprehensive Retriever Evaluation
# =============================================================================
# This script evaluates all retrievers on all prepared datasets.
# 
# Prerequisites:
#   - Datasets must be prepared (run_setup_all.sh)
#   - Indices must be built (run_build_all.sh)
#
# Usage:
#   ./scripts/run_evaluate_all.sh                    # Full evaluation (all retrievers, all datasets)
#   ./scripts/run_evaluate_all.sh --quick            # Quick test (2 datasets, 100 queries)
#   ./scripts/run_evaluate_all.sh --max-queries 500  # Limit queries per dataset
#   ./scripts/run_evaluate_all.sh --retrievers "bm25 rrf"  # Specific retrievers only
#   ./scripts/run_evaluate_all.sh --datasets "msmarco fever"  # Specific datasets only
#
# Available Retrievers (11):
#   BASELINE:
#     - bm25                           : BM25 lexical search
#     - semantic_ivfpq                 : Dense IVFPQ retrieval
#   RERANKED:
#     - bm25_reranked_minilm           : BM25 + MiniLM CE reranking
#     - bm25_reranked_bge              : BM25 + BGE CE reranking
#     - semantic_ivfpq_reranked_minilm : IVFPQ + MiniLM CE reranking
#     - semantic_ivfpq_reranked_bge    : IVFPQ + BGE CE reranking
#   HYBRID:
#     - rrf                            : Reciprocal Rank Fusion
#     - ce_score_fusion                : Cross-Encoder Score Fusion
#   NOVEL (Patent Methods):
#     - semantic_enriched_bm25         : Expanded query BM25 only
#     - semantic_enriched_score_fusion : Main patent method (Claims 1 & 2)
#     - semantic_enriched_score_fusion_adaptive : Patent + entropy params (Claim 3)
#
# Estimated time:
#   - Full evaluation (19 datasets, 1000 queries each): 10-24 hours
#   - Quick evaluation (2 datasets, 100 queries each): 30-60 minutes
# =============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}RUMIR Comprehensive Evaluation Script${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""

# Default values
MAX_QUERIES=1000
TOP_K=100
K_VALUES="1 3 5 10 100"
DATASETS=""
RETRIEVERS=""
TOKENS_TO_ADD=10
TOKEN_EXTRACTION_DOCS=10
USE_MINILM=true
LIST_ONLY=false

# All available retrievers
ALL_RETRIEVERS="bm25 semantic_ivfpq bm25_reranked_minilm bm25_reranked_bge semantic_ivfpq_reranked_minilm semantic_ivfpq_reranked_bge rrf ce_score_fusion semantic_enriched_bm25 semantic_enriched_score_fusion semantic_enriched_score_fusion_adaptive"

# All 19 BEIR datasets
ALL_DATASETS="fever nq climate-fever trec-covid msmarco hotpotqa fiqa scifact nfcorpus bioasq trec-news robust04 webis-touche2020 arguana quora cqadupstack scidocs signal1m dbpedia-entity"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)
            DATASETS="scidocs fiqa"
            MAX_QUERIES=100
            shift
            ;;
        --max-queries)
            MAX_QUERIES="$2"
            shift 2
            ;;
        --top-k)
            TOP_K="$2"
            shift 2
            ;;
        --datasets)
            DATASETS="$2"
            shift 2
            ;;
        --retrievers)
            RETRIEVERS="$2"
            shift 2
            ;;
        --tokens-to-add)
            TOKENS_TO_ADD="$2"
            shift 2
            ;;
        --token-extraction-docs)
            TOKEN_EXTRACTION_DOCS="$2"
            shift 2
            ;;
        --bge)
            USE_MINILM=false
            shift
            ;;
        --list)
            LIST_ONLY=true
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --quick                    Quick test (2 datasets, 100 queries)"
            echo "  --max-queries N            Maximum queries per dataset (default: 1000)"
            echo "  --top-k N                  Number of results to retrieve (default: 100)"
            echo "  --datasets \"...\"           Specific datasets (space-separated)"
            echo "  --retrievers \"...\"         Specific retrievers (space-separated)"
            echo "  --tokens-to-add N          Tokens for expansion (default: 10)"
            echo "  --token-extraction-docs N  Docs for token extraction (default: 10)"
            echo "  --bge                      Use BGE instead of MiniLM for CE"
            echo "  --list                     List available retrievers and exit"
            echo "  -h, --help                 Show this help message"
            echo ""
            echo "Available Retrievers:"
            echo "  BASELINE:"
            echo "    bm25, semantic_ivfpq"
            echo "  RERANKED:"
            echo "    bm25_reranked_minilm, bm25_reranked_bge"
            echo "    semantic_ivfpq_reranked_minilm, semantic_ivfpq_reranked_bge"
            echo "  HYBRID:"
            echo "    rrf, ce_score_fusion"
            echo "  NOVEL (Patent):"
            echo "    semantic_enriched_bm25, semantic_enriched_score_fusion"
            echo "    semantic_enriched_score_fusion_adaptive"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# Change to project root
cd "$PROJECT_ROOT"

# List mode
if [ "$LIST_ONLY" = true ]; then
    echo -e "${YELLOW}Available Retrievers:${NC}"
    echo ""
    echo -e "${CYAN}BASELINE:${NC}"
    echo "  - bm25                           : BM25 lexical search"
    echo "  - semantic_ivfpq                 : Dense IVFPQ retrieval"
    echo ""
    echo -e "${CYAN}RERANKED:${NC}"
    echo "  - bm25_reranked_minilm           : BM25 + MiniLM CE reranking"
    echo "  - bm25_reranked_bge              : BM25 + BGE CE reranking"
    echo "  - semantic_ivfpq_reranked_minilm : IVFPQ + MiniLM CE reranking"
    echo "  - semantic_ivfpq_reranked_bge    : IVFPQ + BGE CE reranking"
    echo ""
    echo -e "${CYAN}HYBRID:${NC}"
    echo "  - rrf                            : Reciprocal Rank Fusion"
    echo "  - ce_score_fusion                : Cross-Encoder Score Fusion"
    echo ""
    echo -e "${CYAN}NOVEL (Patent Methods):${NC}"
    echo "  - semantic_enriched_bm25         : Expanded query BM25 only (no fusion)"
    echo "  - semantic_enriched_score_fusion : Main patent method (Claims 1 & 2)"
    echo "  - semantic_enriched_score_fusion_adaptive : + entropy params (Claim 3)"
    echo ""
    
    # Find ready datasets
    RESULTS_DIR="$PROJECT_ROOT/results"
    echo -e "${YELLOW}Datasets ready for evaluation:${NC}"
    for dataset in $ALL_DATASETS; do
        if [ -d "$RESULTS_DIR/$dataset" ] && [ -f "$RESULTS_DIR/$dataset/chunk_embeddings.pkl" ]; then
            echo "  ✓ $dataset"
        fi
    done
    exit 0
fi

# Find prepared datasets if none specified
RESULTS_DIR="$PROJECT_ROOT/results"
if [ -z "$DATASETS" ]; then
    for dataset in $ALL_DATASETS; do
        if [ -d "$RESULTS_DIR/$dataset" ] && [ -f "$RESULTS_DIR/$dataset/chunk_embeddings.pkl" ]; then
            DATASETS="$DATASETS $dataset"
        fi
    done
    DATASETS=$(echo $DATASETS | xargs)  # Trim whitespace
fi

# Use all retrievers if none specified
if [ -z "$RETRIEVERS" ]; then
    RETRIEVERS="$ALL_RETRIEVERS"
fi

if [ -z "$DATASETS" ]; then
    echo -e "${RED}Error: No prepared datasets found.${NC}"
    echo "Run ./scripts/run_setup_all.sh and ./scripts/run_build_all.sh first."
    exit 1
fi

# Count
DATASET_COUNT=$(echo $DATASETS | wc -w | tr -d ' ')
RETRIEVER_COUNT=$(echo $RETRIEVERS | wc -w | tr -d ' ')

echo -e "${YELLOW}Configuration:${NC}"
echo "  Project root: $PROJECT_ROOT"
echo "  Datasets: $DATASET_COUNT"
echo "  Retrievers: $RETRIEVER_COUNT"
echo "  Max queries per dataset: $MAX_QUERIES"
echo "  Top-k retrieval: $TOP_K"
echo "  Cross-encoder: $([ "$USE_MINILM" = true ] && echo "MiniLM" || echo "BGE")"
echo "  Token expansion: $TOKENS_TO_ADD tokens from $TOKEN_EXTRACTION_DOCS docs"
echo ""

# Check if virtual environment exists
if [ -d "venv" ]; then
    echo -e "${GREEN}Activating virtual environment...${NC}"
    source venv/bin/activate
elif [ -d "rumir_venv" ]; then
    echo -e "${GREEN}Activating rumir_venv...${NC}"
    source rumir_venv/bin/activate
else
    echo -e "${YELLOW}Warning: No virtual environment found. Using system Python.${NC}"
fi

# Check Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: python3 not found${NC}"
    exit 1
fi

echo -e "${GREEN}Python version: $(python3 --version)${NC}"
echo ""

# Show retrievers to evaluate
echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}Retrievers to Evaluate:${NC}"
echo -e "${BLUE}============================================${NC}"
for retriever in $RETRIEVERS; do
    echo "  - $retriever"
done
echo ""

# Show datasets to evaluate
echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}Datasets to Evaluate:${NC}"
echo -e "${BLUE}============================================${NC}"
for dataset in $DATASETS; do
    echo "  - $dataset"
done
echo ""

# Track timing and results
START_TIME=$(date +%s)
SUCCESSFUL=()
FAILED=()

# Build cross-encoder flags
CE_FLAGS=""
if [ "$USE_MINILM" = true ]; then
    CE_FLAGS="--minilm"
else
    CE_FLAGS="--bge"
fi

# Run evaluation for each dataset
echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}Starting Evaluation${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""

for dataset in $DATASETS; do
    echo ""
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${YELLOW}Evaluating dataset: $dataset${NC}"
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    
    # Build the command
    CMD="python3 scripts/evaluate_retrieval.py \
        --datasets $dataset \
        --retrievers $RETRIEVERS \
        --max-queries $MAX_QUERIES \
        --top-k $TOP_K \
        --k-values $K_VALUES \
        --tokens-to-add $TOKENS_TO_ADD \
        --token-extraction-docs $TOKEN_EXTRACTION_DOCS \
        $CE_FLAGS \
        --log-level INFO"
    
    echo "Running: $CMD"
    echo ""
    
    if eval $CMD; then
        echo -e "${GREEN}✓ Successfully evaluated $dataset${NC}"
        SUCCESSFUL+=("$dataset")
    else
        echo -e "${RED}✗ Failed to evaluate $dataset${NC}"
        FAILED+=("$dataset")
    fi
done

# Calculate elapsed time
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

echo ""
echo -e "${BLUE}============================================${NC}"
echo -e "${GREEN}Evaluation Complete!${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""
echo -e "Time elapsed: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo ""
echo -e "${GREEN}Successful: ${#SUCCESSFUL[@]} datasets${NC}"
for ds in "${SUCCESSFUL[@]}"; do
    echo "  ✓ $ds"
done

if [ ${#FAILED[@]} -gt 0 ]; then
    echo ""
    echo -e "${RED}Failed: ${#FAILED[@]} datasets${NC}"
    for ds in "${FAILED[@]}"; do
        echo "  ✗ $ds"
    done
fi

echo ""
echo -e "${YELLOW}Results saved to:${NC}"
echo "  $PROJECT_ROOT/results/evaluations/"
echo ""
echo -e "${CYAN}Summary files:${NC}"
echo "  - evaluation_summary_*.json   : Clean metrics table"
echo "  - evaluation_detailed_*.json  : Per-query results"
echo ""
echo -e "${CYAN}Retrievers evaluated:${NC}"
echo "  $RETRIEVERS"

