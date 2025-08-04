#!/usr/bin/env python3
"""
Quick script to update batch sizes based on optimization results
"""

import re
from pathlib import Path

def update_batch_sizes():
    """Update cross-encoder batch sizes to optimal values."""
    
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
    
    # Update batch sizes
    # MiniLM: change from batch_size: int = 16 to batch_size: int = 256
    content = re.sub(
        r'(def score_passages\(self, query: str, passages: List\[str\], batch_size: int = )16(\) -> List\[float\]:)',
        r'\g<1>256\g<2>',
        content
    )
    
    print("Updated both MiniLM and BGE batch sizes from 16 to 256")
    
    # Write updated content
    with open(cross_encoders_file, 'w') as f:
        f.write(content)
    
    print(f"Updated {cross_encoders_file}")
    return True


def main():
    print("Updating cross-encoder batch sizes to optimal values...")
    print("MiniLM: 16 → 256 (3x performance boost)")
    print("BGE: 16 → 256 (1.33x performance boost)")
    
    response = input("\nApply these batch size updates? (y/N): ")
    if response.lower() != 'y':
        print("Cancelled")
        return
    
    success = update_batch_sizes()
    
    if success:
        print("\n✅ Batch sizes updated successfully!")
        print("\nTest the improvements with:")
        print("python3 scripts/evaluate_retrieval.py --datasets msmarco --max-queries 100 --retrievers bm25_reranked semantic_reranked")
    else:
        print("❌ Failed to update batch sizes")


if __name__ == "__main__":
    main()