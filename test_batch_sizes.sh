#!/bin/bash

# Fixed Batch Size Test Script
echo "🚀 Running Cross-Encoder Batch Size Test..."
echo "Testing optimal batch sizes for BGE and MiniLM cross-encoders"
echo ""

python3.10 batch_size_test.py

echo ""
echo "✅ Batch size test completed!"