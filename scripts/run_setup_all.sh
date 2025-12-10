#!/bin/bash
# =============================================================================
# RUMIR Setup Script: Download and Prepare All BEIR Datasets
# =============================================================================
# This script downloads all 19 BEIR datasets and generates embeddings.
# 
# Usage:
#   ./scripts/run_setup_all.sh           # Download all datasets
#   ./scripts/run_setup_all.sh --no-embed  # Download only (no embeddings)
#   ./scripts/run_setup_all.sh --quick     # Quick test with 2 small datasets
#
# Estimated time: 
#   - Full setup with embeddings: 2-4 hours depending on hardware
#   - Download only: 30-60 minutes depending on internet speed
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
echo -e "${BLUE}RUMIR Dataset Setup Script${NC}"
echo -e "${BLUE}============================================${NC}"
echo -e "${YELLOW}Note: 4 datasets excluded due to download issues:${NC}"
echo -e "${YELLOW}  bioasq, trec-news, robust04, signal1m${NC}"
echo ""

# Parse arguments
EMBED_FLAG="--embed"
DATASETS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --no-embed)
            EMBED_FLAG="--no-embed"
            shift
            ;;
        --quick)
            # Quick test with small datasets
            DATASETS="scidocs fiqa"
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --no-embed    Skip embedding generation (faster)"
            echo "  --quick       Only process 2 small datasets for testing"
            echo "  -h, --help    Show this help message"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# 15 working BEIR datasets (excluding: bioasq, trec-news, robust04, signal1m - download issues)
if [ -z "$DATASETS" ]; then
    DATASETS="fever nq climate-fever trec-covid msmarco hotpotqa fiqa scifact nfcorpus webis-touche2020 arguana quora cqadupstack scidocs dbpedia-entity"
fi

# Count datasets
DATASET_COUNT=$(echo $DATASETS | wc -w | tr -d ' ')

echo -e "${YELLOW}Configuration:${NC}"
echo "  Project root: $PROJECT_ROOT"
echo "  Datasets to process: $DATASET_COUNT"
echo "  Embedding generation: $([ "$EMBED_FLAG" = "--embed" ] && echo "Yes" || echo "No")"
echo ""

# Change to project root
cd "$PROJECT_ROOT"

# Check Python 3.10
if ! command -v python3.10 &> /dev/null; then
    echo -e "${RED}Error: python3.10 not found${NC}"
    exit 1
fi

echo -e "${GREEN}Python version: $(python3.10 --version)${NC}"
echo ""

# Process datasets
echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}Processing $DATASET_COUNT Datasets${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""
echo "Datasets: $DATASETS"
echo ""

# Track timing
START_TIME=$(date +%s)

# Run the prepare script with all datasets
echo -e "${YELLOW}Starting dataset preparation...${NC}"
echo ""

python3.10 scripts/prepare_datasets.py \
    --datasets $DATASETS \
    $EMBED_FLAG \
    --log-level INFO

# Calculate elapsed time
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

echo ""
echo -e "${BLUE}============================================${NC}"
echo -e "${GREEN}Dataset Setup Complete!${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""
echo -e "Time elapsed: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo ""
echo -e "${YELLOW}Next steps:${NC}"
echo "  1. Build indices:  ./scripts/run_build_all.sh"
echo "  2. Run evaluation: ./scripts/run_evaluate_all.sh"
echo ""
echo -e "Data saved to: ${PROJECT_ROOT}/results/"

