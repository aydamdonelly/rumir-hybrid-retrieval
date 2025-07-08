#!/usr/bin/env python3
"""
Parse jsonformatting.py output to LaTeX tables

This script parses the actual console output from jsonformatting.py
and creates LaTeX tables in the format requested.

Usage:
    # First, run jsonformatting.py and save output to files:
    python3 jsonformatting.py evaluations/nq.json --normalize > nq_output.txt
    python3 jsonformatting.py evaluations/fever.json --normalize > fever_output.txt
    
    # Then create LaTeX table:
    python parse_jsonformatting_to_latex.py nq_output.txt fever_output.txt
"""

import argparse
import re
from pathlib import Path
from typing import Dict, List, Any, Optional


def parse_jsonformatting_output(file_path: str) -> Dict[str, Dict[str, float]]:
    """
    Parse the text output from jsonformatting.py
    
    Expected format:
    === dataset_name (calculated avg relevant docs/query: X.X) ===
    Method        Precision@10  Recall@100    NDCG@10       NDCG@100      Recall@10
    
    bm25          0.0635        0.7842        0.3269        0.3910        0.5017
    ...
    """
    data = {}
    current_dataset = None
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # Look for dataset header
        dataset_match = re.match(r'=== (\w+)', line)
        if dataset_match:
            current_dataset = dataset_match.group(1)
            data[current_dataset] = {}
            i += 1
            continue
        
        # Look for method data lines (start with method name, then numbers)
        if current_dataset and line and not line.startswith('Method') and not line.startswith('=') and not line.startswith('📊'):
            # Split by whitespace and extract method name and values
            parts = line.split()
            if len(parts) >= 2:
                method_name = parts[0]
                values = []
                
                # Extract numeric values (skip ⭐ symbols)
                for part in parts[1:]:
                    try:
                        # Remove star symbol if present
                        clean_part = part.replace('⭐', '').strip()
                        if clean_part:
                            values.append(float(clean_part))
                    except ValueError:
                        continue
                
                # Map values to metrics (assuming standard order)
                if len(values) >= 5:  # Precision@10, Recall@100, NDCG@10, NDCG@100, Recall@10
                    data[current_dataset][method_name] = {
                        'Precision@10': values[0],
                        'Recall@100': values[1], 
                        'NDCG@10': values[2],
                        'NDCG@100': values[3],
                        'Recall@10': values[4]
                    }
        
        i += 1
    
    return data


def create_latex_table(data: Dict[str, Dict[str, Dict[str, float]]],
                      methods: List[str],
                      metrics: List[str],
                      caption: str = None,
                      label: str = None) -> str:
    """Create LaTeX table from parsed data."""
    
    # Method name mapping
    method_mapping = {
        "bm25": "BM25",
        "semantic_flatl2": "FlatL2", 
        "semantic_ivfpq": "IVF\_PQ",
        "rrf": "RRF",
        "weighted_fusion_balanced": "WF-Balanced",
        "bm25_reranked": "BM25+CE",
        "ce_score_fusion": "CE-Fusion",
        "ce_score_fusion_semantic_heavy": "CE-Fusion"
    }
    
    # Dataset name mapping
    dataset_mapping = {
        "nq": "NQ",
        "fever": "Fever", 
        "fiqa": "FiQA-2018",
        "hotpotqa": "HotpotQA",
        "scidocs": "SciDocs",
        "scifact": "SciFact",
        "nfcorpus": "NFCorpus",
        "trec-covid": "TREC-COVID"
    }
    
    # Find best values for bold formatting
    best_values = set()
    for dataset_name, dataset_data in data.items():
        for metric in metrics:
            max_value = -float('inf')
            best_method = None
            
            for method in methods:
                if method in dataset_data and metric in dataset_data[method]:
                    value = dataset_data[method][metric]
                    if value > max_value:
                        max_value = value
                        best_method = method
            
            if best_method:
                best_values.add((dataset_name, metric, best_method))
    
    # Generate LaTeX
    latex_lines = []
    
    # Table header
    latex_lines.append("\\begin{table*}[ht]")
    latex_lines.append("  \\centering")
    
    if caption:
        latex_lines.append(f"  \\caption{{{caption}}}")
    if label:
        latex_lines.append(f"  \\label{{{label}}}")
    
    latex_lines.append("  \\footnotesize")
    latex_lines.append("  \\begin{adjustbox}{max width=\\textwidth}")
    latex_lines.append("  \\setlength{\\tabcolsep}{4pt}")
    
    # Column specification
    num_methods = len(methods)
    col_spec = "l|" + "|".join(["c" * num_methods] * len(metrics))
    latex_lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    latex_lines.append("    \\toprule")
    
    # Format metric headers
    metric_headers_formatted = []
    for metric in metrics:
        if metric == "Recall@10":
            metric_headers_formatted.append("\\textbf{R@10}")
        elif metric == "Precision@10":
            metric_headers_formatted.append("\\textbf{P@10}")
        elif metric == "NDCG@10":
            metric_headers_formatted.append("\\textbf{N@10}")
        else:
            metric_headers_formatted.append(f"\\textbf{{{metric}}}")
    
    # Multi-row header
    metric_headers = " & ".join([f"\\multicolumn{{{num_methods}}}{{c}}{{{header}}}" for header in metric_headers_formatted])
    latex_lines.append(f"    \\multirow{{2}}{{*}}{{\\textbf{{Dataset}}}} &")
    latex_lines.append(f"      {metric_headers}\\\\")
    
    # Method headers
    method_headers = []
    for i, metric in enumerate(metrics):
        method_row = " & ".join([method_mapping.get(method, method) for method in methods])
        method_headers.append(method_row)
    
    latex_lines.append("    & " + " & ".join(method_headers) + " \\\\")
    latex_lines.append("    \\midrule")
    
    # Data rows
    for dataset_name in sorted(data.keys()):
        dataset_data = data[dataset_name]
        display_name = dataset_mapping.get(dataset_name, dataset_name)
        
        row_values = []
        for metric in metrics:
            for method in methods:
                value = dataset_data.get(method, {}).get(metric, 0.0)
                
                # Check if this is the best value
                is_best = (dataset_name, metric, method) in best_values
                
                formatted_value = f"{value:.3f}"
                if is_best:
                    formatted_value = f"\\textbf{{{formatted_value}}}"
                
                row_values.append(formatted_value)
        
        latex_lines.append(f"{display_name} & {' & '.join(row_values)} \\\\")
    
    # Table footer
    latex_lines.append("    \\bottomrule")
    latex_lines.append("  \\end{tabular}")
    latex_lines.append("  \\end{adjustbox}")
    latex_lines.append("\\end{table*}")
    
    return "\n".join(latex_lines)


def main():
    parser = argparse.ArgumentParser(description="Convert jsonformatting.py output to LaTeX table")
    parser.add_argument("output_files", nargs="+", help="Text files with jsonformatting.py output")
    parser.add_argument("--methods", nargs="+",
                       default=["bm25", "semantic_ivfpq", "rrf", "ce_score_fusion_semantic_heavy"],
                       help="Methods to include (default: core 4 methods)")
    parser.add_argument("--metrics", nargs="+",
                       default=["Recall@10", "Precision@10", "NDCG@10"],
                       help="Metrics to include")
    parser.add_argument("--caption", type=str,
                       help="Table caption")
    parser.add_argument("--label", type=str, 
                       help="Table label")
    parser.add_argument("--output", type=str,
                       help="Output LaTeX file")
    
    args = parser.parse_args()
    
    # Parse all output files
    all_data = {}
    for file_path in args.output_files:
        try:
            file_data = parse_jsonformatting_output(file_path)
            all_data.update(file_data)
            print(f"Parsed {file_path}: found {len(file_data)} datasets")
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
    
    if not all_data:
        print("No data found in output files!")
        return
    
    print(f"Total datasets: {list(all_data.keys())}")
    
    # Create table
    caption = args.caption or f"Evaluation results for {', '.join(args.metrics)}"
    label = args.label or "tab:evaluation_results"
    
    latex_table = create_latex_table(
        data=all_data,
        methods=args.methods,
        metrics=args.metrics,
        caption=caption,
        label=label
    )
    
    # Output
    if args.output:
        with open(args.output, 'w') as f:
            f.write(latex_table)
        print(f"LaTeX table written to {args.output}")
    else:
        print("\n" + "="*80)
        print("LATEX TABLE:")
        print("="*80)
        print(latex_table)


if __name__ == "__main__":
    main() 