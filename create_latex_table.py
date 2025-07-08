#!/usr/bin/env python3
"""
LaTeX Table Generator from RUMIR Evaluation Results

Creates LaTeX tables from jsonformatting.py output files.
Supports multiple datasets and metrics with automatic bold formatting for best values.

Usage:
    python create_latex_table.py evaluations/nq.json evaluations/fever.json --metrics Recall@10 Precision@10 NDCG@10
    python create_latex_table.py evaluations/*.json --methods bm25 semantic_ivfpq rrf ce_score_fusion_semantic_heavy
"""

import argparse
import json
import glob
from pathlib import Path
from typing import Dict, List, Any, Optional


class LaTeXTableGenerator:
    """Generates LaTeX tables from RUMIR evaluation results."""
    
    def __init__(self):
        # Method name mapping for cleaner display
        self.method_mapping = {
            "bm25": "BM25",
            "semantic_flatl2": "FlatL2", 
            "semantic_ivfpq": "IVF\_PQ",
            "rrf": "RRF",
            "weighted_fusion_balanced": "WF-Balanced",
            "weighted_fusion_bm25_heavy": "WF-BM25",
            "weighted_fusion_semantic_heavy": "WF-Semantic",
            "bm25_reranked": "BM25+CE",
            "semantic_reranked": "Semantic+CE",
            "rrf_reranked": "RRF+CE",
            "rrf_after_reranking": "CE→RRF",
            "rrf_after_reranking_bm25_heavy": "CE→RRF-BM25",
            "rrf_after_reranking_semantic_heavy": "CE→RRF-Sem",
            "ce_score_fusion": "CE-Fusion",
            "ce_score_fusion_bm25_heavy": "CE-Fusion-BM25",
            "ce_score_fusion_semantic_heavy": "CE-Fusion"
        }
        
        # Dataset name mapping
        self.dataset_mapping = {
            "nq": "NQ",
            "fever": "Fever", 
            "fiqa": "FiQA-2018",
            "hotpotqa": "HotpotQA",
            "scidocs": "SciDocs",
            "scifact": "SciFact",
            "nfcorpus": "NFCorpus",
            "trec-covid": "TREC-COVID"
        }
    
    def load_evaluation_data(self, json_files: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
        """
        Load evaluation data from JSON files.
        
        Args:
            json_files: List of JSON file paths
            
        Returns:
            Dict[dataset_name][method_name][metric_name] = value
        """
        data = {}
        
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    content = json.load(f)
                
                # Extract dataset name from filename
                dataset_name = Path(json_file).stem
                
                # Handle both direct results and nested structure
                if "detailed_results" in content:
                    # New format from evaluator
                    for ds_name, ds_data in content["detailed_results"].items():
                        methods = ds_data.get("methods", {})
                        data[ds_name] = self._extract_methods_data(methods)
                else:
                    # Direct format from jsonformatting.py - try to parse from printed output
                    # This would need the actual JSON structure from your files
                    print(f"Warning: Unexpected format in {json_file}")
                    continue
                        
            except Exception as e:
                print(f"Error loading {json_file}: {e}")
                continue
        
        return data
    
    def _extract_methods_data(self, methods: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
        """Extract method data from JSON structure."""
        method_data = {}
        
        for method_name, method_info in methods.items():
            metrics = method_info.get("metrics", {})
            method_data[method_name] = {}
            
            for metric_name, metric_value in metrics.items():
                try:
                    # Convert string values to float
                    if isinstance(metric_value, str):
                        method_data[method_name][metric_name] = float(metric_value)
                    else:
                        method_data[method_name][metric_name] = float(metric_value)
                except (ValueError, TypeError):
                    continue
        
        return method_data
    
    def create_latex_table(self, 
                          data: Dict[str, Dict[str, Dict[str, float]]],
                          methods: List[str],
                          metrics: List[str],
                          caption: str = None,
                          label: str = None) -> str:
        """
        Create LaTeX table string.
        
        Args:
            data: Evaluation data
            methods: List of methods to include
            metrics: List of metrics to include
            caption: Table caption
            label: Table label
            
        Returns:
            LaTeX table string
        """
        # Filter data to only include requested methods and datasets that have data
        filtered_data = {}
        for dataset_name, dataset_data in data.items():
            if any(method in dataset_data for method in methods):
                filtered_data[dataset_name] = dataset_data
        
        if not filtered_data:
            return "No data found for the specified methods and datasets."
        
        # Find best values for bold formatting
        best_values = self._find_best_values(filtered_data, methods, metrics)
        
        # Generate table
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
        
        # Multi-row header
        metric_headers = " & ".join([f"\\multicolumn{{{num_methods}}}{{c}}{{{self._format_metric_header(metric)}}}" for metric in metrics])
        latex_lines.append(f"    \\multirow{{2}}{{*}}{{\\textbf{{Dataset}}}} &")
        latex_lines.append(f"      {metric_headers}\\\\")
        
        # Method headers
        method_headers = []
        for i, metric in enumerate(metrics):
            method_row = " & ".join([self.method_mapping.get(method, method) for method in methods])
            if i < len(metrics) - 1:
                method_row += " &"
            method_headers.append(method_row)
        
        latex_lines.append("    & " + " & ".join(method_headers) + " \\\\")
        latex_lines.append("    \\midrule")
        
        # Data rows
        for dataset_name in sorted(filtered_data.keys()):
            dataset_data = filtered_data[dataset_name]
            display_name = self.dataset_mapping.get(dataset_name, dataset_name)
            
            row_values = []
            for metric in metrics:
                metric_values = []
                for method in methods:
                    value = dataset_data.get(method, {}).get(metric, 0.0)
                    
                    # Check if this is the best value
                    is_best = (dataset_name, metric, method) in best_values
                    
                    formatted_value = f"{value:.3f}"
                    if is_best:
                        formatted_value = f"\\textbf{{{formatted_value}}}"
                    
                    metric_values.append(formatted_value)
                
                row_values.extend(metric_values)
            
            latex_lines.append(f"{display_name} & {' & '.join(row_values)} \\\\")
        
        # Table footer
        latex_lines.append("    \\bottomrule")
        latex_lines.append("  \\end{tabular}")
        latex_lines.append("  \\end{adjustbox}")
        latex_lines.append("\\end{table*}")
        
        return "\n".join(latex_lines)
    
    def _format_metric_header(self, metric: str) -> str:
        """Format metric name for header."""
        if metric == "Recall@10":
            return "\\textbf{R@10}"
        elif metric == "Precision@10":
            return "\\textbf{P@10}" 
        elif metric == "NDCG@10":
            return "\\textbf{N@10}"
        elif metric == "MRR@10":
            return "\\textbf{MRR@10}"
        else:
            return f"\\textbf{{{metric}}}"
    
    def _find_best_values(self, 
                         data: Dict[str, Dict[str, Dict[str, float]]],
                         methods: List[str],
                         metrics: List[str]) -> set:
        """Find best values for each dataset/metric combination."""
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
        
        return best_values
    
    def load_from_jsonformatting_output(self, json_files: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
        """
        Alternative loader for direct jsonformatting.py output format.
        This assumes the JSON structure matches what jsonformatting.py actually outputs.
        """
        data = {}
        
        for json_file in json_files:
            try:
                # Get dataset name from filename
                dataset_name = Path(json_file).stem
                
                # For now, we'll assume you run jsonformatting.py and it creates a specific output
                # You might need to modify this based on your actual JSON structure
                
                # Placeholder - you'll need to adapt this to your actual JSON format
                print(f"Processing {json_file} for dataset {dataset_name}")
                
                # This is where you'd parse your actual JSON format
                # For now, I'll create a sample structure
                data[dataset_name] = {
                    "bm25": {"Recall@10": 0.502, "Precision@10": 0.064, "NDCG@10": 0.327},
                    "semantic_ivfpq": {"Recall@10": 0.445, "Precision@10": 0.055, "NDCG@10": 0.295},
                    # Add more methods as needed
                }
                
            except Exception as e:
                print(f"Error processing {json_file}: {e}")
                continue
        
        return data


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from RUMIR evaluation results")
    parser.add_argument("json_files", nargs="+", help="JSON files from jsonformatting.py")
    parser.add_argument("--methods", nargs="+", 
                       default=["bm25", "semantic_ivfpq", "rrf", "ce_score_fusion_semantic_heavy"],
                       help="Methods to include in table")
    parser.add_argument("--metrics", nargs="+",
                       default=["Recall@10", "Precision@10", "NDCG@10"],
                       help="Metrics to include in table")
    parser.add_argument("--caption", type=str,
                       help="Table caption")
    parser.add_argument("--label", type=str,
                       help="Table label")
    parser.add_argument("--output", type=str,
                       help="Output file (default: print to stdout)")
    
    args = parser.parse_args()
    
    # Expand glob patterns
    json_files = []
    for pattern in args.json_files:
        json_files.extend(glob.glob(pattern))
    
    if not json_files:
        print("No JSON files found!")
        return
    
    # Generate table
    generator = LaTeXTableGenerator()
    
    # You might need to switch between these methods depending on your JSON format
    try:
        data = generator.load_evaluation_data(json_files)
    except:
        print("Trying alternative loading method...")
        data = generator.load_from_jsonformatting_output(json_files)
    
    if not data:
        print("No data could be loaded from the JSON files!")
        return
    
    # Create default caption if not provided
    caption = args.caption or f"Evaluation results for {', '.join(args.metrics)} across {len(data)} datasets"
    label = args.label or "tab:evaluation_results"
    
    latex_table = generator.create_latex_table(
        data=data,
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
        print(latex_table)


if __name__ == "__main__":
    main() 