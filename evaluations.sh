# Beispielläufe mit unterschiedlichen nprobe-Werten
for NP in 8 16 32 64 128 256 512; do
  python scripts/evaluate_retrieval.py \
    --datasets hotpotqa \
    --retrievers bm25 semantic_ivfpq rrf ce_score_fusion \
    --max-queries 200 \
    --top-k 100 \
    --minilm-only \
    --nprobes $NP \
    --k-values 10 20 100 \
    > out_np${NP}.log 2>&1
done