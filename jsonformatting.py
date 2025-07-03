#!/usr/bin/env python3
"""
Summarise BEIR-style evaluation JSON.

For each dataset it prints every method’s
  • Precision@10
  • Recall@100
  • NDCG@10
  • NDCG@100
and marks the best score per metric with a star.

Usage:
    python summarise_beir_metrics.py path/to/results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any

# ---- helpers ---------------------------------------------------------------

METRICS = ["Precision@10", "Recall@100", "NDCG@10", "NDCG@100"]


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


def pretty(value: float, is_best: bool) -> str:
    """Format value to 4-decimals, add ⭐ if it's the best."""
    return f"{value:.4f}{' ⭐' if is_best else ''}"


# ---- main ------------------------------------------------------------------

def main(json_path: Path) -> None:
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

        # collect metric values
        metric_table: Dict[str, Dict[str, float]] = {}  # metric -> method -> value
        for method_name, method_obj in methods.items():
            vals = extract_metrics(method_obj)
            for m, v in vals.items():
                metric_table.setdefault(m, {})[method_name] = v

        print(f"\n=== {dataset} ===")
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
            row = [method_name.ljust(col_width)]
            for m in METRICS:
                v = metric_table.get(m, {}).get(method_name)
                if v is None:
                    row.append("-".ljust(col_width))
                else:
                    row.append(pretty(v, v == winners[m]).ljust(col_width))
            print("".join(row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarise BEIR metrics.")
    parser.add_argument("json_file", type=Path, help="Path to evaluation JSON")
    args = parser.parse_args()
    main(args.json_file)
