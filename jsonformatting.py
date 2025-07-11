#!/usr/bin/env python3
"""
Summarise BEIR-style evaluation JSON.

For each dataset it prints specific methods:
  • bm25
  • semantic_ivfpq  
  • rrf
  • ce_score_fusion

Shows their Precision@10, NDCG@10, and Recall@10 metrics.
Marks the best score per metric with a star.

With --normalize flag, shows normalized metrics that are comparable across datasets.

Usage:
    python jsonformatting.py path/to/results.json
    python jsonformatting.py path/to/results.json --normalize
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any

# ---- helpers ---------------------------------------------------------------
# Include @100 variants so that they are displayed and (if requested) normalised as well
METRICS = [
    "Precision@10",
    "Precision@100",
    "NDCG@10",
    "Recall@10",
    "Recall@100",
]

# Only show these specific methods
ALLOWED_METHODS = ["bm25", "semantic_ivfpq", "rrf", "ce_score_fusion"]

# Average relevant documents per query for each BEIR dataset
AVG_RELEVANT_PER_QUERY = {
    "arguana": 1.0,
    "climate-fever": 3.0,
    "cqadupstack": 1.9,  # Average across all subsets
    "cqadupstack/android": 2.4,
    "cqadupstack/english": 2.4,
    "cqadupstack/gaming": 1.4,
    "cqadupstack/gis": 1.3,
    "cqadupstack/mathematica": 1.7,
    "cqadupstack/physics": 1.9,
    "cqadupstack/programmers": 1.9,
    "cqadupstack/stats": 1.4,
    "cqadupstack/tex": 1.8,
    "cqadupstack/unix": 1.6,
    "cqadupstack/webmasters": 2.8,
    "cqadupstack/wordpress": 1.4,
    "dbpedia-entity": 108.8,  # test set
    "dbpedia-entity/dev": 84.7,
    "dbpedia-entity/test": 108.8,
    "fever": 1.2,  # average
    "fever/dev": 1.2,
    "fever/test": 1.2,
    "fever/train": 1.3,
    "fiqa": 2.6,  # test set
    "fiqa/dev": 2.5,
    "fiqa/test": 2.6,
    "fiqa/train": 2.6,
    "hotpotqa": 2.0,  # average
    "hotpotqa/dev": 2.0,
    "hotpotqa/test": 2.0,
    "hotpotqa/train": 2.0,
    "msmarco": 1.1,  # train/dev average
    "msmarco/dev": 1.1,
    "msmarco/test": 215.3,
    "msmarco/train": 1.1,
    "nfcorpus": 38.2,  # test set
    "nfcorpus/dev": 35.1,
    "nfcorpus/test": 38.2,
    "nfcorpus/train": 42.7,
    "nq": 1.2,
    "quora": 1.6,  # test set
    "quora/dev": 1.5,
    "quora/test": 1.6,
    "scidocs": 29.9,
    "scifact": 1.1,  # average
    "scifact/test": 1.1,
    "scifact/train": 1.1,
    "trec-covid": 1326.7,
    "webis-touche2020": 60.4,
    "webis-touche2020/v2": 45.2,
}


def get_avg_relevant_docs(dataset_name: str) -> float:
    """Get average relevant documents per query for a dataset."""
    # Try exact match first
    if dataset_name in AVG_RELEVANT_PER_QUERY:
        return AVG_RELEVANT_PER_QUERY[dataset_name]
    
    # Try without 'beir/' prefix
    clean_name = dataset_name.replace("beir/", "")
    if clean_name in AVG_RELEVANT_PER_QUERY:
        return AVG_RELEVANT_PER_QUERY[clean_name]
    
    # Try to find partial matches (e.g., "trec-covid" in "trec-covid_bm25")
    for key in AVG_RELEVANT_PER_QUERY:
        if key in dataset_name or dataset_name in key:
            return AVG_RELEVANT_PER_QUERY[key]
    
    # Default fallback
    print(f"Warning: No avg relevant docs found for dataset '{dataset_name}', using default 2.0")
    return 2.0


def extract_metrics(method_dict: Dict[str, Any]) -> Dict[str, float]:
    """Return {metric_name: value} (float) for metrics we care about."""
    out: Dict[str, float] = {}
    for m in METRICS:
        val = method_dict.get("metrics", {}).get(m)
        if val is not None:
            try:
                out[m] = float(val)
            except (TypeError, ValueError):
                pass
    return out


def normalize_metrics(metrics: Dict[str, float], dataset_name: str) -> Dict[str, float]:
    """Generic normalisation for Precision@k and Recall@k metrics.

    For a given dataset we estimate the theoretical maximum Precision@k and Recall@k
    based on the average number of relevant documents per query ("avg_relevant").
    The formulas are the same as previously implemented for @10, but now work for any
    *k* value that appears after the '@' in the metric name (e.g. @10, @100).
    """

    normalized = metrics.copy()
    avg_relevant = get_avg_relevant_docs(dataset_name)

    for metric_name, value in metrics.items():
        # Only handle Precision@k and Recall@k variants
        if "@" not in metric_name:
            continue

        try:
            base, k_str = metric_name.split("@", 1)
            k = int(k_str)
        except ValueError:
            # Unexpected format – skip
            continue

        # Skip degenerate cases
        if k <= 0 or avg_relevant <= 0:
            normalized[metric_name] = 0.0
            continue

        if base.lower() == "recall":
            # Maximum possible recall when retrieving *k* items
            max_possible = min(k, avg_relevant) / avg_relevant
            norm_val = value / max_possible if max_possible > 0 else 0.0
            normalized[metric_name] = min(norm_val, 1.0)

        elif base.lower() == "precision":
            # Maximum possible precision when average relevant < k
            max_possible = min(k, avg_relevant) / k
            norm_val = value / max_possible if max_possible > 0 else 0.0
            normalized[metric_name] = min(norm_val, 1.0)

        # NDCG remains untouched (already normalised)

    return normalized


def pretty(value: float, is_best: bool, normalized: bool = False) -> str:
    """Format value to 4-decimals, add ⭐ if it's the best."""
    return f"{value:.4f}{' ⭐' if is_best else ''}"


# ---- main ------------------------------------------------------------------

def main(json_path: Path, normalize: bool = False) -> None:
    with json_path.open() as fp:
        data = json.load(fp)

    results = data.get("detailed_results", {})
    if not results:
        raise SystemExit("No 'detailed_results' section found.")

    # walk each dataset
    for dataset, ds_obj in results.items():
        methods = ds_obj.get("methods", {})
        if not methods:
            continue

        if normalize:
            print(f"\n=== {dataset} (normalized) ===")
        else:
            print(f"\n=== {dataset} ===")

        # collect metric values
        metric_table: Dict[str, Dict[str, float]] = {}  # metric -> method -> value
        for method_name, method_obj in methods.items():
            # Only process allowed methods
            if method_name not in ALLOWED_METHODS:
                continue
                
            vals = extract_metrics(method_obj)
            
            # Normalize if requested
            if normalize:
                vals = normalize_metrics(vals, dataset)
            
            for m, v in vals.items():
                metric_table.setdefault(m, {})[method_name] = v

        # header
        header = ["Method"] + METRICS
        col_width = max(len(h) for h in header) + 2
        print("".join(h.ljust(col_width) for h in header))

        # compute winners
        winners = {
            m: max(vals.values()) if vals else None for m, vals in metric_table.items()
        }

        # print each method row
        for method_name in sorted(methods.keys()):
            # Only show allowed methods
            if method_name not in ALLOWED_METHODS:
                continue
                
            row = [method_name.ljust(col_width)]
            for m in METRICS:
                v = metric_table.get(m, {}).get(method_name)
                if v is None:
                    row.append("-".ljust(col_width))
                else:
                    row.append(pretty(v, v == winners[m], normalized=normalize).ljust(col_width))
            print("".join(row))

    # Show summary at the end
    print(f"\n📊 SUMMARY")
    print(f"Dataset: {list(results.keys())[0] if results else 'Unknown'}")
    
    # Count only allowed methods
    allowed_methods_count = 0
    if results:
        first_dataset = list(results.values())[0]
        if "methods" in first_dataset:
            allowed_methods_count = len([m for m in first_dataset["methods"].keys() if m in ALLOWED_METHODS])
    
    print(f"Methods evaluated: {allowed_methods_count} (filtered: {', '.join(ALLOWED_METHODS)})")
    print(f"Normalization: {'Enabled' if normalize else 'Disabled'}")
    
    # Count total qrels if available in data
    try:
        first_dataset = list(results.values())[0] if results else {}
        if "dataset_info" in first_dataset:
            total_queries = first_dataset["dataset_info"].get("total_queries", "Unknown")
            print(f"Total queries: {total_queries}")
        elif "methods" in first_dataset:
            # Try to infer from any method that has timing info
            for method_data in first_dataset["methods"].values():
                if "timing" in method_data:
                    print(f"Queries processed: Available in detailed results")
                    break
    except:
        pass

    # Show normalization info if enabled
    if normalize and results:
        dataset_name = list(results.keys())[0] if results else "Unknown"
        avg_relevant = get_avg_relevant_docs(dataset_name)
        print(f"\n📊 Normalization info for {dataset_name}:")
        print(f"  • Avg relevant docs per query: {avg_relevant:.1f}")
        print(f"  • Max achievable Precision@10: {min(10, avg_relevant) / 10:.3f} → normalized to 1.0000")
        print(f"  • Max achievable Recall@10: {min(10, avg_relevant) / avg_relevant:.3f} → normalized to 1.0000")
        print(f"  • NDCG values kept as-is (already normalized)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarise BEIR metrics.")
    parser.add_argument("json_file", type=Path, help="Path to evaluation JSON")
    parser.add_argument("--normalize", action="store_true", 
                       help="Show normalized metrics (percentage of theoretical maximum)")
    args = parser.parse_args()
    main(args.json_file, normalize=args.normalize)
