#!/bin/bash

# Fusion Comparison Testing Script
# Usage: ./run_fusion_comparison.sh [dataset] [max_queries] [top_k]

DATASET=${1:-hotpotqa}
MAX_QUERIES=${2:-250}
TOP_K=${3:-10}

echo "Running Fusion Comparison Analysis..."
echo "Dataset: $DATASET"
echo "Max Queries: $MAX_QUERIES" 
echo "Top-K: $TOP_K"
echo ""

# Create output directory
mkdir -p fusion_comparison_results

# Generate output filename with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_FILE="fusion_comparison_results/${DATASET}_comparison_${TIMESTAMP}.json"

echo "Output file: $OUTPUT_FILE"
echo ""

# Run the comparison
python3.10 test_fusion_comparison.py \
    --dataset "$DATASET" \
    --max-queries "$MAX_QUERIES" \
    --top-k "$TOP_K" \
    --output-file "$OUTPUT_FILE" \
    --verbose

echo ""
echo "Fusion comparison analysis completed!"
echo "Results saved to: $OUTPUT_FILE"