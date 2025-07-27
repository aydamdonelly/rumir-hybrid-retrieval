#!/bin/bash

# Token Enhancement Grid Search Evaluation
# Tests different combinations of token counts and document extraction sources
# Total: 6 token counts × 4 document counts × multiple datasets = 40+ evaluations

set -e  # Exit on error

# Configuration
DATASETS="hotpotqa msmarco fever climate-fever nq"
MAX_QUERIES=100
BASE_CMD="python3.10 scripts/evaluate_retrieval.py"
RETRIEVERS="bm25_reranked semantic_reranked"
LOG_DIR="evaluation_logs_$(date +%Y%m%d_%H%M%S)"

# Parameter grids
TOKEN_COUNTS=(3 5 10 15 30 50)
DOC_COUNTS=(1 3 5 10)

# Create log directory
mkdir -p "$LOG_DIR"

echo "==================================================================="
echo "🚀 STARTING TOKEN ENHANCEMENT GRID SEARCH EVALUATION"
echo "==================================================================="
echo "Datasets: $DATASETS"
echo "Token counts to test: ${TOKEN_COUNTS[*]}"
echo "Document counts to test: ${DOC_COUNTS[*]}"
echo "Max queries per dataset: $MAX_QUERIES"
echo "Total combinations: $((${#TOKEN_COUNTS[@]} * ${#DOC_COUNTS[@]}))"
echo "Log directory: $LOG_DIR"
echo "==================================================================="

# Track progress
total_combinations=$((${#TOKEN_COUNTS[@]} * ${#DOC_COUNTS[@]}))
current_combination=0
start_time=$(date +%s)

# Main evaluation loop
for tokens in "${TOKEN_COUNTS[@]}"; do
    for docs in "${DOC_COUNTS[@]}"; do
        current_combination=$((current_combination + 1))
        
        # Generate descriptive run name
        run_name="tokens_${tokens}_docs_${docs}"
        log_file="$LOG_DIR/eval_${run_name}.log"
        
        echo ""
        echo "-------------------------------------------------------------------"
        echo "🔄 Running combination $current_combination/$total_combinations"
        echo "   Tokens: $tokens | Documents: $docs"
        echo "   Log file: $log_file"
        echo "-------------------------------------------------------------------"
        
        # Record start time for this combination
        combo_start=$(date +%s)
        
        # Run evaluation with current parameters
        eval_cmd="$BASE_CMD \
            --datasets $DATASETS \
            --retrievers $RETRIEVERS \
            --max-queries $MAX_QUERIES \
            --show-tokens \
            --tokens-to-add $tokens \
            --token-extraction-docs $docs \
            --minilm-only \
            --top-k 100 \
            --k-values 1 3 5 10 20 50 100"
        
        echo "Command: $eval_cmd > $log_file 2>&1" | tee "$log_file"
        echo "Started at: $(date)" | tee -a "$log_file"
        echo "" | tee -a "$log_file"
        
        # Execute evaluation and capture all output (run in background, then wait)
        $eval_cmd > "$log_file" 2>&1 &
        eval_pid=$!
        
        # Wait for the background process to complete
        if wait $eval_pid; then
            combo_end=$(date +%s)
            combo_duration=$((combo_end - combo_start))
            
            echo "✅ SUCCESS: tokens=$tokens, docs=$docs (${combo_duration}s)" | tee -a "$log_file"
            echo "Completed at: $(date)" | tee -a "$log_file"
        else
            combo_end=$(date +%s)
            combo_duration=$((combo_end - combo_start))
            
            echo "❌ FAILED: tokens=$tokens, docs=$docs (${combo_duration}s)" | tee -a "$log_file"
            echo "Failed at: $(date)" | tee -a "$log_file"
            
            # Continue with next combination even if this one fails
            echo "⚠️  Continuing with next combination..."
        fi
        
        # Show progress and ETA
        current_time=$(date +%s)
        elapsed_total=$((current_time - start_time))
        avg_time_per_combo=$((elapsed_total / current_combination))
        remaining_combos=$((total_combinations - current_combination))
        eta_seconds=$((remaining_combos * avg_time_per_combo))
        eta_minutes=$((eta_seconds / 60))
        
        echo "📊 Progress: $current_combination/$total_combinations completed"
        echo "⏱️  Average time per combination: ${avg_time_per_combo}s"
        echo "🕐 Estimated time remaining: ${eta_minutes} minutes"
        
        # Brief pause between evaluations to prevent system overload
        sleep 5
    done
done

# Final summary
end_time=$(date +%s)
total_duration=$((end_time - start_time))
total_hours=$((total_duration / 3600))
total_minutes=$(((total_duration % 3600) / 60))

echo ""
echo "==================================================================="
echo "🎉 GRID SEARCH EVALUATION COMPLETE!"
echo "==================================================================="
echo "Total combinations run: $total_combinations"
echo "Total time: ${total_hours}h ${total_minutes}m"
echo "Logs saved to: $LOG_DIR"
echo ""
echo "📁 Log files generated:"
ls -la "$LOG_DIR"/*.log
echo ""
echo "🔍 To analyze results, look for 'DUAL EVALUATION RESULTS' in log files:"
echo "   grep -l 'DUAL EVALUATION RESULTS' $LOG_DIR/*.log"
echo ""
echo "📊 To extract delta metrics:"
echo "   grep 'ΔRecall@100' $LOG_DIR/*.log"
echo ""
echo "✨ Best performance analysis:"
echo "   # Find positive deltas"
echo "   grep 'ΔRecall@100.*+' $LOG_DIR/*.log"
echo ""
echo "Sleep well! Results should be ready by noon. 🌅"
echo "=================================================================="