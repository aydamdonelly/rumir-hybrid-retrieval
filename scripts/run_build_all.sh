#!/bin/bash
# =============================================================================
# RUMIR Build Script: Build BM25 and IVFPQ Indices for All Datasets
# =============================================================================
# This script builds BM25 and IVFPQ indices for all prepared datasets.
# 
# Prerequisites:
#   - Datasets must be prepared first (run_setup_all.sh)
#   - Embeddings must be generated (part of setup)
#
# Usage:
#   ./scripts/run_build_all.sh           # Build indices for all datasets
#   ./scripts/run_build_all.sh --quick   # Build for 2 small datasets only
#   ./scripts/run_build_all.sh --list    # List datasets ready for indexing
#
# Estimated time:
#   - Full build: 30-60 minutes depending on dataset sizes
# =============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}RUMIR Index Building Script${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""

# Parse arguments
DATASETS=""
LIST_ONLY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)
            DATASETS="scidocs fiqa"
            shift
            ;;
        --list)
            LIST_ONLY=true
            shift
            ;;
        --datasets)
            shift
            DATASETS="$1"
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --quick          Only build for 2 small datasets for testing"
            echo "  --list           List datasets ready for indexing"
            echo "  --datasets \"...\"  Specify datasets to build (space-separated)"
            echo "  -h, --help       Show this help message"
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

# All 19 BEIR datasets
ALL_DATASETS="fever nq climate-fever trec-covid msmarco hotpotqa fiqa scifact nfcorpus bioasq trec-news robust04 webis-touche2020 arguana quora cqadupstack scidocs signal1m dbpedia-entity"

# Find prepared datasets
RESULTS_DIR="$PROJECT_ROOT/results"
PREPARED_DATASETS=""

for dataset in $ALL_DATASETS; do
    if [ -d "$RESULTS_DIR/$dataset" ] && [ -f "$RESULTS_DIR/$dataset/chunk_embeddings.pkl" ]; then
        PREPARED_DATASETS="$PREPARED_DATASETS $dataset"
    fi
done

PREPARED_DATASETS=$(echo $PREPARED_DATASETS | xargs)  # Trim whitespace

if [ "$LIST_ONLY" = true ]; then
    echo -e "${YELLOW}Datasets ready for indexing:${NC}"
    if [ -z "$PREPARED_DATASETS" ]; then
        echo "  None found. Run ./scripts/run_setup_all.sh first."
    else
        for dataset in $PREPARED_DATASETS; do
            echo "  - $dataset"
        done
        echo ""
        echo "Total: $(echo $PREPARED_DATASETS | wc -w | tr -d ' ') datasets"
    fi
    exit 0
fi

# Use prepared datasets if no specific datasets requested
if [ -z "$DATASETS" ]; then
    DATASETS="$PREPARED_DATASETS"
fi

if [ -z "$DATASETS" ]; then
    echo -e "${RED}Error: No prepared datasets found.${NC}"
    echo "Run ./scripts/run_setup_all.sh first to prepare datasets."
    exit 1
fi

# Count datasets
DATASET_COUNT=$(echo $DATASETS | wc -w | tr -d ' ')

echo -e "${YELLOW}Configuration:${NC}"
echo "  Project root: $PROJECT_ROOT"
echo "  Datasets to build: $DATASET_COUNT"
echo "  Index types: BM25, IVFPQ"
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

# Process datasets
echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}Building Indices for $DATASET_COUNT Datasets${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""
echo "Datasets: $DATASETS"
echo ""

# Track timing and results
START_TIME=$(date +%s)
SUCCESSFUL=()
FAILED=()

# Build indices for each dataset
for dataset in $DATASETS; do
    echo ""
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${YELLOW}Building indices for: $dataset${NC}"
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    
    if python3 scripts/build_indices.py --datasets "$dataset" --log-level INFO; then
        echo -e "${GREEN}✓ Successfully built indices for $dataset${NC}"
        SUCCESSFUL+=("$dataset")
    else
        echo -e "${RED}✗ Failed to build indices for $dataset${NC}"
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
echo -e "${GREEN}Index Building Complete!${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""
echo -e "Time elapsed: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo ""
echo -e "${GREEN}Successful: ${#SUCCESSFUL[@]}${NC}"
for ds in "${SUCCESSFUL[@]}"; do
    echo "  ✓ $ds"
done

if [ ${#FAILED[@]} -gt 0 ]; then
    echo ""
    echo -e "${RED}Failed: ${#FAILED[@]}${NC}"
    for ds in "${FAILED[@]}"; do
        echo "  ✗ $ds"
    done
fi

echo ""
echo -e "${YELLOW}Next step:${NC}"
echo "  Run evaluation: ./scripts/run_evaluate_all.sh"
echo ""
echo -e "Indices saved to: /tmp/rumir_lancedb/"

