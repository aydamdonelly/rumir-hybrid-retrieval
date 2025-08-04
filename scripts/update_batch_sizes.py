#!/usr/bin/env python3
"""
Script to update cross-encoder batch sizes based on optimization results.
"""

import json
import argparse
import re
from pathlib import Path

def update_cross_encoder_batch_sizes(minilm_batch_size: int, bge_batch_size: int):
    """Update batch sizes in cross-encoder implementations."""
    
    cross_encoders_file = Path("src/evaluation/cross_encoders.py")
    
    if not cross_encoders_file.exists():
        print(f"Error: {cross_encoders_file} not found")
        return False
    
    # Read the file
    with open(cross_encoders_file, 'r') as f:
        content = f.read()
    
    # Update MiniLM batch size
    # Pattern: def score_passages(self, query: str, passages: List[str], batch_size: int = 16)
    minilm_pattern = r'(def score_passages\(self, query: str, passages: List\[str\], batch_size: int = )(\d+)(\).*?:.*?# MiniLMCrossEncoder|def score_passages\(self, query: str, passages: List\[str\], batch_size: int = )(\d+)(\).*?)'
    
    # Find MiniLM class and update its batch size
    lines = content.split('\n')
    updated_lines = []
    in_minilm_class = False
    in_bge_class = False
    
    for i, line in enumerate(lines):
        if 'class MiniLMCrossEncoder:' in line:
            in_minilm_class = True
            in_bge_class = False
        elif 'class BGECrossEncoder:' in line:
            in_minilm_class = False
            in_bge_class = True
        elif 'class ' in line and 'CrossEncoder' in line:
            in_minilm_class = False
            in_bge_class = False
        
        # Update batch sizes in score_passages method
        if 'def score_passages(' in line and 'batch_size: int =' in line:
            if in_minilm_class:
                line = re.sub(r'batch_size: int = \d+', f'batch_size: int = {minilm_batch_size}', line)
                print(f"Updated MiniLM batch size to {minilm_batch_size}")
            elif in_bge_class:
                line = re.sub(r'batch_size: int = \d+', f'batch_size: int = {bge_batch_size}', line)
                print(f"Updated BGE batch size to {bge_batch_size}")
        
        updated_lines.append(line)
    
    # Write back the updated content
    updated_content = '\n'.join(updated_lines)
    
    # Backup original file
    backup_file = cross_encoders_file.with_suffix('.py.backup')
    with open(backup_file, 'w') as f:
        f.write(content)
    print(f"Original file backed up to {backup_file}")
    
    # Write updated file
    with open(cross_encoders_file, 'w') as f:
        f.write(updated_content)
    
    print(f"Updated {cross_encoders_file}")
    return True


def load_optimization_results(results_file: str):
    """Load optimization results and extract recommended batch sizes."""
    
    try:
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        recommendations = results.get('recommendations', {})
        
        minilm_batch = recommendations.get('minilm', {}).get('optimal_batch_size')
        bge_batch = recommendations.get('bge', {}).get('optimal_batch_size')
        
        return minilm_batch, bge_batch, recommendations
        
    except Exception as e:
        print(f"Error loading results: {e}")
        return None, None, None


def main():
    parser = argparse.ArgumentParser(description="Update cross-encoder batch sizes")
    parser.add_argument("--results-file", type=str, 
                       default="batch_optimization_results.json",
                       help="JSON file with optimization results")
    parser.add_argument("--minilm-batch", type=int,
                       help="MiniLM batch size (overrides results file)")
    parser.add_argument("--bge-batch", type=int,
                       help="BGE batch size (overrides results file)")
    parser.add_argument("--preview", action="store_true",
                       help="Preview changes without applying them")
    
    args = parser.parse_args()
    
    minilm_batch = args.minilm_batch
    bge_batch = args.bge_batch
    
    # Load from results file if batch sizes not specified
    if not minilm_batch or not bge_batch:
        print(f"Loading optimization results from {args.results_file}")
        file_minilm, file_bge, recommendations = load_optimization_results(args.results_file)
        
        if file_minilm is None or file_bge is None:
            print("Could not load valid recommendations from results file")
            return
        
        minilm_batch = minilm_batch or file_minilm
        bge_batch = bge_batch or file_bge
        
        print(f"Recommendations from optimization:")
        print(f"  MiniLM: {recommendations.get('minilm', {}).get('reason', 'N/A')}")
        print(f"  BGE: {recommendations.get('bge', {}).get('reason', 'N/A')}")
    
    print(f"\nBatch sizes to apply:")
    print(f"  MiniLM: {minilm_batch}")
    print(f"  BGE: {bge_batch}")
    
    if args.preview:
        print("\nPreview mode - no changes will be made")
        return
    
    # Confirm changes
    response = input("\nApply these batch sizes? (y/N): ")
    if response.lower() != 'y':
        print("Cancelled")
        return
    
    # Update the files
    success = update_cross_encoder_batch_sizes(minilm_batch, bge_batch)
    
    if success:
        print("\nBatch sizes updated successfully!")
        print("Remember to test your retrieval pipeline with the new batch sizes.")
    else:
        print("Failed to update batch sizes")


if __name__ == "__main__":
    main()