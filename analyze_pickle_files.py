#!/usr/bin/env python3
"""
Script to analyze the structure of pickle files in the nfcorpus results directory.
Focus on understanding chunk-document relationships and data structures.
"""

import pickle
from pathlib import Path
import json

# Try to import numpy and pandas, but don't fail if they're not available
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

def load_and_analyze_pickle(file_path):
    """Load a pickle file and analyze its structure."""
    print(f"\n{'='*60}")
    print(f"ANALYZING: {file_path.name}")
    print(f"{'='*60}")
    
    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        print(f"Data type: {type(data)}")
        
        if isinstance(data, dict):
            print(f"Dictionary keys: {list(data.keys())}")
            print(f"Number of keys: {len(data)}")
            
            # Show sample of each key
            for key, value in list(data.items())[:5]:  # Show first 5 items
                print(f"\nKey: {key}")
                print(f"  Value type: {type(value)}")
                if hasattr(value, 'shape'):
                    print(f"  Shape: {value.shape}")
                elif hasattr(value, '__len__'):
                    print(f"  Length: {len(value)}")
                
                # Show sample content
                value_types = [list, tuple]
                if HAS_NUMPY:
                    value_types.append(np.ndarray)
                
                if isinstance(value, tuple(value_types)):
                    if len(value) > 0:
                        print(f"  Sample content: {value[0] if hasattr(value, '__getitem__') else 'N/A'}")
                        if hasattr(value[0], 'shape') and len(value) > 0:
                            print(f"  First element shape: {value[0].shape}")
                else:
                    print(f"  Sample content: {str(value)[:100]}...")
                    
        elif isinstance(data, (list, tuple)):
            print(f"List/Tuple length: {len(data)}")
            if len(data) > 0:
                print(f"First element type: {type(data[0])}")
                if hasattr(data[0], 'shape'):
                    print(f"First element shape: {data[0].shape}")
                print(f"Sample first element: {str(data[0])[:200]}...")
                
                # Check if elements have consistent structure
                if len(data) > 1:
                    print(f"Second element type: {type(data[1])}")
                    if hasattr(data[1], 'shape'):
                        print(f"Second element shape: {data[1].shape}")
                        
        elif HAS_NUMPY and isinstance(data, np.ndarray):
            print(f"NumPy array shape: {data.shape}")
            print(f"NumPy array dtype: {data.dtype}")
            print(f"Sample content (first few elements): {data.flat[:5]}")
            
        else:
            print(f"Data content preview: {str(data)[:200]}...")
            
    except Exception as e:
        print(f"Error loading {file_path.name}: {e}")

def analyze_relationships(results_dir):
    """Analyze relationships between different pickle files."""
    print(f"\n{'='*60}")
    print("ANALYZING RELATIONSHIPS BETWEEN FILES")
    print(f"{'='*60}")
    
    # Load all pickle files
    files_data = {}
    pickle_files = ['chunk_embeddings.pkl', 'document_embeddings.pkl', 'documents.pkl', 
                   'queries.pkl', 'corpus.pkl', 'qrels.pkl', 'query_embeddings.pkl']
    
    for filename in pickle_files:
        file_path = results_dir / filename
        if file_path.exists():
            try:
                with open(file_path, 'rb') as f:
                    files_data[filename] = pickle.load(f)
                print(f"✓ Loaded {filename}")
            except Exception as e:
                print(f"✗ Failed to load {filename}: {e}")
        else:
            print(f"✗ File not found: {filename}")
    
    # Analyze chunk-document relationships
    print(f"\n{'='*40}")
    print("CHUNK-DOCUMENT RELATIONSHIP ANALYSIS")
    print(f"{'='*40}")
    
    # Check dimensions and lengths
    for name, data in files_data.items():
        if isinstance(data, dict):
            print(f"\n{name}: {len(data)} items (dictionary)")
        elif isinstance(data, (list, tuple)):
            print(f"\n{name}: {len(data)} items (list/tuple)")
        elif HAS_NUMPY and isinstance(data, np.ndarray):
            print(f"\n{name}: shape {data.shape} (numpy array)")
        else:
            print(f"\n{name}: {type(data)}")
    
    # Look for index patterns
    if 'chunk_embeddings.pkl' in files_data and 'document_embeddings.pkl' in files_data:
        chunk_emb = files_data['chunk_embeddings.pkl']
        doc_emb = files_data['document_embeddings.pkl']
        
        print(f"\nChunk embeddings structure:")
        chunk_types = [list, tuple]
        if HAS_NUMPY:
            chunk_types.append(np.ndarray)
            
        if isinstance(chunk_emb, tuple(chunk_types)):
            print(f"  - Array-like with {len(chunk_emb)} items")
            if len(chunk_emb) > 0 and hasattr(chunk_emb[0], 'shape'):
                print(f"  - Each embedding shape: {chunk_emb[0].shape}")
        
        print(f"\nDocument embeddings structure:")
        if isinstance(doc_emb, tuple(chunk_types)):
            print(f"  - Array-like with {len(doc_emb)} items")
            if len(doc_emb) > 0 and hasattr(doc_emb[0], 'shape'):
                print(f"  - Each embedding shape: {doc_emb[0].shape}")
    
    # Check if there are any mapping files or indices
    if 'documents.pkl' in files_data:
        docs = files_data['documents.pkl']
        print(f"\nDocuments structure analysis:")
        if isinstance(docs, dict):
            sample_keys = list(docs.keys())[:5]
            print(f"  - Sample document keys: {sample_keys}")
            if sample_keys:
                sample_doc = docs[sample_keys[0]]
                print(f"  - Sample document structure: {type(sample_doc)}")
                if isinstance(sample_doc, dict):
                    print(f"  - Sample document fields: {list(sample_doc.keys())}")

def main():
    results_dir = Path("/Users/adamkahirov/Desktop/code/rumir/results/nfcorpus")
    
    # Files to analyze
    pickle_files = [
        'chunk_embeddings.pkl',
        'document_embeddings.pkl',
        'documents.pkl',
        'queries.pkl',
        'corpus.pkl',
        'qrels.pkl'
    ]
    
    # Analyze each file individually
    for filename in pickle_files:
        file_path = results_dir / filename
        if file_path.exists():
            load_and_analyze_pickle(file_path)
        else:
            print(f"\n{'='*60}")
            print(f"FILE NOT FOUND: {filename}")
            print(f"{'='*60}")
    
    # Also check query_embeddings.pkl if it exists
    query_emb_path = results_dir / 'query_embeddings.pkl'
    if query_emb_path.exists():
        load_and_analyze_pickle(query_emb_path)
    
    # Analyze relationships between files
    analyze_relationships(results_dir)
    
    # Check if there's a stats.json file for additional context
    stats_path = results_dir / 'stats.json'
    if stats_path.exists():
        print(f"\n{'='*60}")
        print("STATS.JSON CONTENT")
        print(f"{'='*60}")
        try:
            with open(stats_path, 'r') as f:
                stats = json.load(f)
            print(json.dumps(stats, indent=2))
        except Exception as e:
            print(f"Error reading stats.json: {e}")

if __name__ == "__main__":
    main()