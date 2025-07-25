#!/usr/bin/env python3
"""
Python Search Wrapper for Hierarchical Lexical Search

Interfaces with the Rust search functionality to provide Python access
to the hierarchical BM25 search system. Returns results in BEIR format.
"""

import subprocess
import json
import sys
import tempfile
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import argparse

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

class HierarchicalSearchWrapper:
    """
    Python wrapper for hierarchical lexical search using Rust backend.
    
    This class provides a Python interface to the hierarchical BM25 search
    system implemented in Rust, following the architecture described in the meeting.
    """
    
    def __init__(self, 
                 leaf_index_prefix: str,
                 root_index_path: str,
                 num_clusters: int = 1000,
                 rust_binary_path: Optional[str] = None):
        """
        Initialize the hierarchical search wrapper.
        
        Args:
            leaf_index_prefix: Path prefix for leaf indexes (e.g., "/path/to/tantivy_index_")
            root_index_path: Path to the root index directory
            num_clusters: Number of clusters (should match indexing)
            rust_binary_path: Path to compiled Rust binary (optional)
        """
        self.leaf_index_prefix = leaf_index_prefix
        self.root_index_path = root_index_path
        self.num_clusters = num_clusters
        
        # Find Rust binary
        if rust_binary_path:
            self.rust_binary_path = Path(rust_binary_path)
        else:
            # Look for compiled binary in standard locations
            hbm25_dir = Path(__file__).parent.parent
            candidates = [
                hbm25_dir / "target" / "release" / "hbm25",
                hbm25_dir / "target" / "debug" / "hbm25", 
                hbm25_dir / "target" / "release" / "main",
                hbm25_dir / "target" / "debug" / "main"
            ]
            
            self.rust_binary_path = None
            for candidate in candidates:
                if candidate.exists():
                    self.rust_binary_path = candidate
                    break
            
            if not self.rust_binary_path:
                raise FileNotFoundError(
                    f"Rust binary not found. Please compile with 'cargo build --release' "
                    f"or specify rust_binary_path. Searched: {candidates}"
                )
        
        if not self.rust_binary_path.exists():
            raise FileNotFoundError(f"Rust binary not found at {self.rust_binary_path}")
        
        print(f"Using Rust binary: {self.rust_binary_path}")
        print(f"Leaf index prefix: {self.leaf_index_prefix}")
        print(f"Root index path: {self.root_index_path}")
        print(f"Number of clusters: {self.num_clusters}")
    
    def create_root_index(self, terms_per_cluster: int = 200000) -> bool:
        """
        Create root index from existing leaf indexes.
        
        Args:
            terms_per_cluster: Number of terms per cluster for root index
            
        Returns:
            True if successful, False otherwise
        """
        print(f"Creating root index with {terms_per_cluster} terms per cluster...")
        
        try:
            # Call the Rust function via Python (we'll need to build a CLI interface)
            # For now, we'll use the library directly
            import ctypes
            import os
            
            # This is a placeholder - you'll need to create a proper CLI interface
            # or use PyO3 bindings for the Rust library
            command = [
                str(self.rust_binary_path),
                "create_root",
                self.leaf_index_prefix,
                self.root_index_path,
                str(self.num_clusters),
                str(terms_per_cluster)
            ]
            
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                cwd=self.rust_binary_path.parent
            )
            
            if result.returncode == 0:
                print("✅ Root index created successfully")
                return True
            else:
                print(f"❌ Error creating root index: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"❌ Exception creating root index: {e}")
            return False
    
    def search(self, 
               query: str, 
               top_k_clusters: int = 40, 
               per_cluster: int = 10,
               total_results: int = 100) -> List[Dict[str, Any]]:
        """
        Perform hierarchical search.
        
        Args:
            query: Search query string
            top_k_clusters: Number of top clusters to search
            per_cluster: Results per cluster
            total_results: Total results to return
            
        Returns:
            List of search results with scores
        """
        print(f"Searching for: '{query}'")
        
        try:
            # Prepare query terms
            query_terms = query.strip().split()
            
            # Create temporary file for communication (if needed)
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
                query_data = {
                    'query': query,
                    'terms': query_terms,
                    'top_k_clusters': top_k_clusters,
                    'per_cluster': per_cluster,
                    'total_results': total_results
                }
                json.dump(query_data, f)
                query_file = f.name
            
            # Call Rust search function
            command = [
                str(self.rust_binary_path),
                "search",
                self.root_index_path,
                self.leaf_index_prefix,
                str(self.num_clusters),
                str(top_k_clusters),
                str(per_cluster)
            ] + query_terms
            
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                cwd=self.rust_binary_path.parent
            )
            
            # Clean up temp file
            Path(query_file).unlink(missing_ok=True)
            
            if result.returncode != 0:
                print(f"❌ Search error: {result.stderr}")
                return []
            
            # Parse results
            results = self._parse_search_output(result.stdout)
            return results[:total_results]
            
        except Exception as e:
            print(f"❌ Search exception: {e}")
            return []
    
    def _parse_search_output(self, output: str) -> List[Dict[str, Any]]:
        """
        Parse the output from Rust search binary.
        
        Expected format: lines of "doc_id score" or JSON
        
        Args:
            output: Raw output from Rust binary
            
        Returns:
            List of parsed results
        """
        results = []
        
        try:
            # Try JSON format first
            data = json.loads(output)
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, ValueError):
            pass
        
        # Parse line-by-line format: "doc_id score"
        for line in output.strip().split('\n'):
            line = line.strip()
            if not line or line.startswith('[') or line.startswith('Query'):
                continue
                
            parts = line.split()
            if len(parts) >= 2:
                try:
                    doc_id = int(parts[0])
                    score = float(parts[1])
                    
                    results.append({
                        'doc_id': doc_id,
                        'score': score,
                        'rank': len(results) + 1
                    })
                except (ValueError, IndexError):
                    print(f"Warning: Could not parse line: {line}")
        
        # Sort by score descending
        results.sort(key=lambda x: x['score'], reverse=True)
        
        # Update ranks
        for i, result in enumerate(results):
            result['rank'] = i + 1
            
        return results

def create_simple_cli_binary():
    """
    Create a simple CLI wrapper for the Rust library functions.
    This is a helper to create the missing CLI interface.
    """
    cli_code = '''
use my_bm25_lib::{search_index, create_root_index};
use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    
    if args.len() < 2 {
        eprintln!("Usage: {} <command> [args...]", args[0]);
        eprintln!("Commands:");
        eprintln!("  create_root <leaf_prefix> <root_path> <num_clusters> <terms_per_cluster>");
        eprintln!("  search <root_path> <leaf_prefix> <num_clusters> <top_k> <per_cluster> <query_terms...>");
        process::exit(1);
    }
    
    match args[1].as_str() {
        "create_root" => {
            if args.len() != 6 {
                eprintln!("create_root requires 4 arguments");
                process::exit(1);
            }
            
            let leaf_prefix = &args[2];
            let root_path = &args[3];
            let num_clusters: usize = args[4].parse().unwrap_or_else(|_| {
                eprintln!("Invalid num_clusters");
                process::exit(1);
            });
            let terms_per_cluster: usize = args[5].parse().unwrap_or_else(|_| {
                eprintln!("Invalid terms_per_cluster");
                process::exit(1);
            });
            
            match create_root_index(leaf_prefix, root_path, num_clusters, terms_per_cluster) {
                Ok(_) => println!("Root index created successfully"),
                Err(e) => {
                    eprintln!("Error creating root index: {}", e);
                    process::exit(1);
                }
            }
        }
        
        "search" => {
            if args.len() < 7 {
                eprintln!("search requires at least 5 arguments plus query terms");
                process::exit(1);
            }
            
            // Implementation would go here - this is a template
            println!("Search functionality not implemented in this template");
        }
        
        _ => {
            eprintln!("Unknown command: {}", args[1]);
            process::exit(1);
        }
    }
}
'''
    
    cli_path = Path(__file__).parent.parent / "src" / "cli_main.rs"
    with open(cli_path, 'w') as f:
        f.write(cli_code)
    
    print(f"Created CLI template at: {cli_path}")
    print("You'll need to compile this with: cargo build --release --bin cli_main")

def main():
    parser = argparse.ArgumentParser(description="Python wrapper for hierarchical lexical search")
    parser.add_argument("command", choices=["search", "create_root", "create_cli"])
    parser.add_argument("--leaf-prefix", required=False, help="Leaf index prefix")
    parser.add_argument("--root-path", required=False, help="Root index path")
    parser.add_argument("--num-clusters", type=int, default=1000, help="Number of clusters")
    parser.add_argument("--query", help="Search query")
    parser.add_argument("--top-k", type=int, default=40, help="Top K clusters")
    parser.add_argument("--per-cluster", type=int, default=10, help="Results per cluster")
    parser.add_argument("--terms-per-cluster", type=int, default=200000, help="Terms per cluster for root index")
    
    args = parser.parse_args()
    
    if args.command == "create_cli":
        create_simple_cli_binary()
        return
    
    if not args.leaf_prefix or not args.root_path:
        print("❌ --leaf-prefix and --root-path are required")
        return
    
    wrapper = HierarchicalSearchWrapper(
        leaf_index_prefix=args.leaf_prefix,
        root_index_path=args.root_path,
        num_clusters=args.num_clusters
    )
    
    if args.command == "create_root":
        success = wrapper.create_root_index(terms_per_cluster=args.terms_per_cluster)
        if not success:
            sys.exit(1)
    
    elif args.command == "search":
        if not args.query:
            print("❌ --query is required for search")
            return
        
        results = wrapper.search(
            query=args.query,
            top_k_clusters=args.top_k,
            per_cluster=args.per_cluster
        )
        
        print(f"\nFound {len(results)} results:")
        for result in results:
            print(f"Doc ID: {result['doc_id']}, Score: {result['score']:.4f}, Rank: {result['rank']}")

if __name__ == "__main__":
    main()