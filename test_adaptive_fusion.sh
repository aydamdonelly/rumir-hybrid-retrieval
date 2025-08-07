#!/bin/bash

# Adaptive Fusion Test Script
echo "🔍 Running Adaptive Fusion Comparison Test..."
echo "This script adapts to available indices and works in any environment"
echo ""

DATASET=${1:-HotpotQA}
MAX_QUERIES=${2:-5}

echo "Dataset: $DATASET"
echo "Max Queries: $MAX_QUERIES"
echo ""

python3.10 adaptive_fusion_test.py \
    --dataset "$DATASET" \
    --max-queries "$MAX_QUERIES" \
    --output-file "adaptive_fusion_results.json" \
    --verbose

echo ""
echo "✅ Adaptive fusion test completed!"