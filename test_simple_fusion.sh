#!/bin/bash

# Simple Fusion Test Script
echo "Testing Fusion Comparison with simple queries..."

python3.10 simple_fusion_test.py \
    --dataset "HotpotQA" \
    --max-queries 3 \
    --output-file "simple_test_results.json" \
    --verbose

echo "Simple fusion test completed!"