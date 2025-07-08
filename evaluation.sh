# Script für alle Datasets einzeln
#!/bin/bash
datasets=" nfcorpus scifact scidocs fiqa hotpotqa nq fever trec-covid"

for dataset in $datasets; do
    echo "Starting evaluation for $dataset at $(date)"
    python3.10 scripts/evaluate_retrieval.py \
        --datasets $dataset \
        --max-queries 200 \
        --top-k 100 \
        --k-values 10 20 100 \
        --minilm-only \
        > ${dataset}_evaluation.log 2>&1
    
    if [ $? -eq 0 ]; then
        echo "✅ Successfully completed $dataset"
    else
        echo "❌ Failed on $dataset"
    fi
    
    # Kurze Pause für Memory cleanup
    sleep 10
done

echo "🎉 All evaluations completed!"