#!/usr/bin/env python3
"""
Apply optimal batch sizes and enable multi-GPU support
"""

import json
import re
from pathlib import Path

def update_batch_sizes_and_gpu_support():
    """Update cross-encoder batch sizes and add multi-GPU support."""
    
    cross_encoders_file = Path("src/evaluation/cross_encoders.py")
    
    if not cross_encoders_file.exists():
        print(f"Error: {cross_encoders_file} not found")
        return False
    
    # Read the file
    with open(cross_encoders_file, 'r') as f:
        content = f.read()
    
    # Backup original
    backup_file = cross_encoders_file.with_suffix('.py.backup')
    with open(backup_file, 'w') as f:
        f.write(content)
    print(f"Backed up original to {backup_file}")
    
    # Apply optimizations based on your results
    updates = [
        # Update MiniLM default batch size to 256
        (r'(def score_passages\(self, query: str, passages: List\[str\], batch_size: int = )16(\).*?# MiniLMCrossEncoder|def score_passages\(self, query: str, passages: List\[str\], batch_size: int = )16(\))', 
         r'\g<1>256\g<2>'),
        
        # Update BGE default batch size to 256  
        (r'(class BGECrossEncoder:.*?def score_passages\(self, query: str, passages: List\[str\], batch_size: int = )16(\))', 
         r'\g<1>256\g<2>'),
         
        # Add GPU device selection to MiniLM init
        (r'(def __init__\(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L12-v2", device: str = "auto"\):)',
         r'def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L12-v2", device: str = "auto", gpu_id: int = 0):'),
         
        # Add GPU device selection to BGE init  
        (r'(def __init__\(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "auto"\):)',
         r'def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "auto", gpu_id: int = 1):'),
    ]
    
    # Apply text replacements
    updated_content = content
    
    # Manual updates for better control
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
        
        # Update batch sizes
        if 'def score_passages(' in line and 'batch_size: int =' in line:
            if in_minilm_class:
                line = re.sub(r'batch_size: int = \d+', 'batch_size: int = 256', line)
                print("Updated MiniLM batch size to 256")
            elif in_bge_class:
                line = re.sub(r'batch_size: int = \d+', 'batch_size: int = 256', line)
                print("Updated BGE batch size to 256")
        
        # Update constructor signatures
        if in_minilm_class and 'def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L12-v2", device: str = "auto"):' in line:
            line = line.replace('device: str = "auto"):', 'device: str = "auto", gpu_id: int = 0):')
            print("Updated MiniLM constructor for multi-GPU")
        elif in_bge_class and 'def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "auto"):' in line:
            line = line.replace('device: str = "auto"):', 'device: str = "auto", gpu_id: int = 1):')
            print("Updated BGE constructor for multi-GPU")
        
        # Update device detection for specific GPU
        if in_minilm_class and 'self.device = self._detect_best_device()' in line:
            line = line.replace('self._detect_best_device()', 'self._detect_best_device(gpu_id)')
        elif in_bge_class and 'self.device = self._detect_best_device()' in line:
            line = line.replace('self._detect_best_device()', 'self._detect_best_device(gpu_id)')
        
        # Update _detect_best_device method signature
        if 'def _detect_best_device(self) -> str:' in line:
            line = line.replace('def _detect_best_device(self) -> str:', 'def _detect_best_device(self, gpu_id: int = 0) -> str:')
        
        # Update CUDA device selection
        if 'return "cuda"' in line and ('_detect_best_device' in lines[max(0, i-10):i+1]):
            line = line.replace('return "cuda"', f'return f"cuda:{gpu_id}"')
        
        updated_lines.append(line)
    
    # Write updated content
    updated_content = '\n'.join(updated_lines)
    with open(cross_encoders_file, 'w') as f:
        f.write(updated_content)
    
    print(f"Updated {cross_encoders_file}")
    return True


def main():
    print("Applying optimal batch sizes and multi-GPU support...")
    print("\nBased on optimization results:")
    print("- MiniLM: batch_size 16 → 256 (3x faster)")
    print("- BGE: batch_size 16 → 256 (1.33x faster)")
    print("- MiniLM will use GPU 0")
    print("- BGE will use GPU 1")
    
    response = input("\nApply these optimizations? (y/N): ")
    if response.lower() != 'y':
        print("Cancelled")
        return
    
    success = update_batch_sizes_and_gpu_support()
    
    if success:
        print("\n✅ Optimizations applied successfully!")
        print("\nNext steps:")
        print("1. Test with: python3 scripts/evaluate_retrieval.py --datasets msmarco --max-queries 50 --retrievers semantic_reranked")
        print("2. Monitor GPU usage: watch -n 1 nvidia-smi")
        print("3. You should see both GPUs being used now!")
    else:
        print("❌ Failed to apply optimizations")


if __name__ == "__main__":
    main()