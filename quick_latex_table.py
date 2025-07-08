#!/usr/bin/env python3
"""
Quick LaTeX Table Generator

Run this after running your evaluations.sh script to quickly generate
a LaTeX table with the core 4 methods.

Usage:
    # Run evaluations first
    ./evaluations.sh > all_results.txt
    
    # Then generate table
    python quick_latex_table.py
"""

import subprocess
import re
from typing import Dict, List


def run_jsonformatting_and_parse() -> Dict[str, Dict[str, float]]:
    """Run jsonformatting.py on all evaluation files and parse results."""
    
    datasets = ["nq", "fever", "fiqa", "hotpotqa", "scidocs", "scifact", "nfcorpus", "trec-covid"]
    all_data = {}
    
    for dataset in datasets:
        json_file = f"evaluations/{dataset}.json"
        try:
            # Run jsonformatting.py with normalize flag
            result = subprocess.run(
                ["python3", "jsonformatting.py", json_file, "--normalize"],
                capture_output=True,
                text=True,
                check=True
            )
            
            # Parse the output
            data = parse_output_text(result.stdout, dataset)
            if data:
                all_data[dataset] = data
                print(f"✅ Parsed {dataset}: {len(data)} methods")
            else:
                print(f"❌ No data found for {dataset}")
                
        except subprocess.CalledProcessError as e:
            print(f"❌ Error running jsonformatting.py for {dataset}: {e}")
        except FileNotFoundError:
            print(f"❌ File not found: {json_file}")
    
    return all_data


def parse_output_text(text: str, dataset_name: str) -> Dict[str, Dict[str, float]]:
    """Parse the console output from jsonformatting.py."""
    
    data = {}
    lines = text.split('\n')
    
    # Look for the table data
    in_table = False
    header_found = False
    
    for line in lines:
        line = line.strip()
        
        # Skip until we find the dataset header
        if f"=== {dataset_name}" in line:
            in_table = True
            continue
            
        if not in_table:
            continue
            
        # Skip header line
        if line.startswith("Method"):
            header_found = True
            continue
            
        # Stop at next dataset or end
        if line.startswith("===") and f"{dataset_name}" not in line:
            break
            
        # Parse method lines
        if header_found and line and not line.startswith("📊"):
            parts = line.split()
            if len(parts) >= 6:  # method + 5 values
                method_name = parts[0]
                
                # Extract numeric values, removing ⭐ symbols
                values = []
                for part in parts[1:6]:  # Take first 5 numeric columns
                    try:
                        clean_value = part.replace('⭐', '').strip()
                        if clean_value:
                            values.append(float(clean_value))
                    except ValueError:
                        continue
                
                if len(values) >= 5:
                    data[method_name] = {
                        'Precision@10': values[0],
                        'Recall@100': values[1], 
                        'NDCG@10': values[2],
                        'NDCG@100': values[3],
                        'Recall@10': values[4]
                    }
    
    return data


def create_core_latex_table(data: Dict[str, Dict[str, Dict[str, float]]]) -> str:
    """Create LaTeX table for core 4 methods."""
    
    # Core methods in order
    methods = ["bm25", "semantic_ivfpq", "rrf", "ce_score_fusion_semantic_heavy"]
    metrics = ["Recall@10", "Precision@10", "NDCG@10"]
    
    # Method display names
    method_names = ["BM25", "IVF\_PQ", "RRF", "CE-Fusion"]
    
    # Dataset display names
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
    
    # Find best values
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
    latex = []
    
    latex.append("\\begin{table*}[ht]")
    latex.append("  \\centering")
    latex.append("  \\caption{Recall@10 (R@10), Precision@10 (P@10) und nDCG@10 (N@10)")
    latex.append("           für vier Kern-Pipelines nach neuer Auswertung.")
    latex.append("           \\textbf{Fett} = bester Wert pro Datensatz / Metrik.}")
    latex.append("  \\label{tab:r10_p10_ndcg10_core_v3_corrected}")
    latex.append("  \\footnotesize")
    latex.append("  \\begin{adjustbox}{max width=\\textwidth}")
    latex.append("  \\setlength{\\tabcolsep}{4pt}")
    latex.append("  \\begin{tabular}{l|cccc|cccc|cccc}")
    latex.append("    \\toprule")
    latex.append("    \\multirow{2}{*}{\\textbf{Dataset}} &")
    latex.append("      \\multicolumn{4}{c|}{\\textbf{R@10}} &")
    latex.append("      \\multicolumn{4}{c|}{\\textbf{P@10}} &")
    latex.append("      \\multicolumn{4}{c}{\\textbf{N@10}}\\\\")
    latex.append(f"    & {' & '.join(method_names)}")
    latex.append(f"    & {' & '.join(method_names)}")
    latex.append(f"    & {' & '.join(method_names)} \\\\")
    latex.append("    \\midrule")
    
    # Data rows
    for dataset_name in sorted(data.keys()):
        if dataset_name not in data:
            continue
            
        dataset_data = data[dataset_name]
        display_name = dataset_mapping.get(dataset_name, dataset_name)
        
        row_values = []
        
        # For each metric
        for metric in metrics:
            for method in methods:
                value = dataset_data.get(method, {}).get(metric, 0.0)
                
                # Check if best value
                is_best = (dataset_name, metric, method) in best_values
                
                formatted_value = f"{value:.3f}"
                if is_best:
                    formatted_value = f"\\textbf{{{formatted_value}}}"
                
                row_values.append(formatted_value)
        
        latex.append(f"{display_name:<10} & {' & '.join(row_values)} \\\\")
    
    latex.append("    \\bottomrule")
    latex.append("  \\end{tabular}")
    latex.append("  \\end{adjustbox}")
    latex.append("\\end{table*}")
    
    return "\n".join(latex)


def main():
    print("🔄 Running jsonformatting.py on all evaluation files...")
    
    # Get data from all datasets
    data = run_jsonformatting_and_parse()
    
    if not data:
        print("❌ No data found! Make sure evaluation JSON files exist in evaluations/ directory")
        return
    
    print(f"\n✅ Successfully parsed {len(data)} datasets: {list(data.keys())}")
    
    # Generate LaTeX table
    print("\n📊 Generating LaTeX table...")
    latex_table = create_core_latex_table(data)
    
    # Save to file
    output_file = "core_methods_table.tex"
    with open(output_file, 'w') as f:
        f.write(latex_table)
    
    print(f"✅ LaTeX table saved to: {output_file}")
    
    # Also print to console
    print("\n" + "="*80)
    print("LATEX TABLE:")
    print("="*80)
    print(latex_table)


if __name__ == "__main__":
    main() 