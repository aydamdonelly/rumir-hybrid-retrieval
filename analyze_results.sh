#!/bin/bash

# Quick results analysis script
# Run this after the grid search completes

LOG_DIR="${1:-evaluation_logs_20250727_090224}"

echo "🔍 ANALYZING TOKEN ENHANCEMENT RESULTS"
echo "======================================"

if [ ! -d "$LOG_DIR" ]; then
    LOG_DIR=$(ls -dt evaluation_logs_* 2>/dev/null | head -n1)
    if [ -z "$LOG_DIR" ]; then
        echo "❌ No evaluation log directory found!"
        exit 1
    fi
fi

echo "📁 Using log directory: $LOG_DIR"
echo ""

# Find successful runs
echo "✅ SUCCESSFUL EVALUATIONS:"
grep -l "EVALUATION COMPLETE" "$LOG_DIR"/*.log | wc -l | xargs echo "   Total successful runs:"

# Extract best results by dataset
echo ""
echo "🏆 BEST RESULTS BY DATASET:"
echo "------------------------------------"

for dataset in hotpotqa msmarco fever climate-fever nq; do
    echo ""
    echo "📊 $dataset (BM25 + CE):"
    grep -h "BM25 + CE.*ΔRecall@100.*+" "$LOG_DIR"/*.log | head -3 || echo "   No positive improvements found"
    
    echo "📊 $dataset (Semantic + CE):" 
    grep -h "Semantic + CE.*ΔRecall@100.*+" "$LOG_DIR"/*.log | head -3 || echo "   No positive improvements found"
done

echo ""
echo "🎯 PARAMETER COMBINATIONS WITH BEST RESULTS:"
echo "--------------------------------------------"
grep -l "ΔRecall@100.*+0\." "$LOG_DIR"/*.log | sed 's/.*eval_//' | sed 's/\.log//' | sort

echo ""
echo "📈 ALL POSITIVE RECALL IMPROVEMENTS:"
echo "-----------------------------------"
grep -h "ΔRecall@100.*+[0-9]" "$LOG_DIR"/*.log | sort -k3 -nr

echo ""
echo "📉 WORST PERFORMING COMBINATIONS:"
echo "--------------------------------"
grep -h "ΔRecall@100.*-[0-9]" "$LOG_DIR"/*.log | sort -k3 -n | head -10

echo ""
echo "💡 ANALYSIS COMPLETE - Check individual log files for detailed results"
