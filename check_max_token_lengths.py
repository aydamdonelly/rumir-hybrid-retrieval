#!/usr/bin/env python3
"""
Check Maximum Token Lengths Across RUMIR Datasets

This script analyzes all downloaded datasets to find the maximum token length
and identify passages that exceed the 512-token embedding model limit.

Usage:
    python check_max_token_lengths.py
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import RESULTS_DIR
from src.data.token_estimator import SimpleTokenEstimator
from src.utils import load_data

def analyze_dataset_tokens(dataset_name: str) -> Dict[str, Any]:
    """
    Analyze token lengths for a single dataset.
    
    Args:
        dataset_name: Name of the dataset to analyze
        
    Returns:
        Dictionary with analysis results
    """
    print(f"\n📊 Analyzing {dataset_name}...")
    
    dataset_dir = RESULTS_DIR / dataset_name
    
    # Check if dataset exists
    if not dataset_dir.exists():
        return {
            "status": "not_found",
            "error": f"Dataset directory not found: {dataset_dir}"
        }
    
    corpus_file = dataset_dir / "corpus.pkl"
    if not corpus_file.exists():
        return {
            "status": "no_corpus",
            "error": f"Corpus file not found: {corpus_file}"
        }
    
    try:
        # Load corpus
        corpus = load_data(corpus_file)
        print(f"  📁 Loaded {len(corpus):,} documents")
        
        # Initialize token estimator
        token_estimator = SimpleTokenEstimator()
        
        # Analyze token lengths
        max_tokens = 0
        max_doc_id = ""
        max_text = ""
        total_docs = 0
        exceeding_512 = []
        token_distribution = {
            "0-100": 0,
            "101-256": 0,
            "257-512": 0,
            "513-1024": 0,
            "1025+": 0
        }
        
        for doc_id, doc_data in corpus.items():
            # Combine title and text
            title = doc_data.get("title", "").strip()
            text = doc_data.get("text", "").strip()
            
            # Create full text
            if title and text:
                full_text = f"{title} {text}"
            elif title:
                full_text = title
            elif text:
                full_text = text
            else:
                continue  # Skip empty documents
            
            # Estimate tokens
            token_count = token_estimator.estimate_tokens(full_text)
            total_docs += 1
            
            # Track maximum
            if token_count > max_tokens:
                max_tokens = token_count
                max_doc_id = doc_id
                max_text = full_text[:200] + "..." if len(full_text) > 200 else full_text
            
            # Track exceeding 512
            if token_count > 512:
                exceeding_512.append({
                    "doc_id": doc_id,
                    "tokens": token_count,
                    "text_preview": full_text[:100] + "..." if len(full_text) > 100 else full_text
                })
            
            # Track distribution
            if token_count <= 100:
                token_distribution["0-100"] += 1
            elif token_count <= 256:
                token_distribution["101-256"] += 1
            elif token_count <= 512:
                token_distribution["257-512"] += 1
            elif token_count <= 1024:
                token_distribution["513-1024"] += 1
            else:
                token_distribution["1025+"] += 1
        
        # Calculate percentages
        exceeding_count = len(exceeding_512)
        exceeding_percentage = (exceeding_count / total_docs * 100) if total_docs > 0 else 0
        
        print(f"  🔍 Max tokens: {max_tokens}")
        print(f"  📈 Exceeding 512: {exceeding_count:,} ({exceeding_percentage:.1f}%)")
        
        return {
            "status": "success",
            "dataset_name": dataset_name,
            "total_docs": total_docs,
            "max_tokens": max_tokens,
            "max_doc_id": max_doc_id,
            "max_text_preview": max_text,
            "exceeding_512_count": exceeding_count,
            "exceeding_512_percentage": exceeding_percentage,
            "exceeding_512_samples": exceeding_512[:5],  # Top 5 examples
            "token_distribution": token_distribution
        }
        
    except Exception as e:
        return {
            "status": "error",
            "error": f"Error analyzing {dataset_name}: {str(e)}"
        }

def main():
    print("🔍 RUMIR Dataset Token Length Analysis")
    print("=" * 60)
    print("Checking maximum token lengths across all datasets...")
    print("Embedding model limit: 512 tokens")
    
    # List of datasets to check
    datasets = [
        "hotpotqa", 
        "fever", 
        "climate-fever", 
        "msmarco", 
        "fiqa", 
        "nq", 
        "trec-covid"
    ]
    
    results = []
    total_exceeding = 0
    
    # Analyze each dataset
    for dataset_name in datasets:
        result = analyze_dataset_tokens(dataset_name)
        results.append(result)
        
        if result["status"] == "success":
            total_exceeding += result["exceeding_512_count"]
    
    # Print summary
    print(f"\n{'='*80}")
    print("SUMMARY REPORT")
    print(f"{'='*80}")
    
    print(f"\n📊 Dataset Analysis Results:")
    print(f"{'Dataset':<15} {'Status':<12} {'Max Tokens':<12} {'Exceeding 512':<15} {'% Exceeding'}")
    print("-" * 75)
    
    for result in results:
        dataset_name = result.get("dataset_name", "Unknown")
        
        if result["status"] == "success":
            max_tokens = result["max_tokens"]
            exceeding_count = result["exceeding_512_count"]
            exceeding_pct = result["exceeding_512_percentage"]
            
            status_icon = "✅" if max_tokens <= 512 else "⚠️ "
            print(f"{dataset_name:<15} {status_icon:<12} {max_tokens:<12} {exceeding_count:<15,} {exceeding_pct:.1f}%")
            
        elif result["status"] == "not_found":
            print(f"{dataset_name:<15} {'❌ Not Found':<12} {'-':<12} {'-':<15} {'-'}")
        elif result["status"] == "no_corpus":
            print(f"{dataset_name:<15} {'❌ No Corpus':<12} {'-':<12} {'-':<15} {'-'}")
        else:
            print(f"{dataset_name:<15} {'❌ Error':<12} {'-':<12} {'-':<15} {'-'}")
    
    # Overall statistics
    successful_results = [r for r in results if r["status"] == "success"]
    if successful_results:
        print(f"\n🎯 OVERALL STATISTICS:")
        print(f"  Successfully analyzed datasets: {len(successful_results)}")
        print(f"  Total documents exceeding 512 tokens: {total_exceeding:,}")
        
        # Find dataset with highest max tokens
        max_result = max(successful_results, key=lambda x: x["max_tokens"])
        print(f"  Highest max tokens: {max_result['max_tokens']} (in {max_result['dataset_name']})")
        
        # Count datasets with issues
        problematic_datasets = [r for r in successful_results if r["max_tokens"] > 512]
        print(f"  Datasets with 512+ token passages: {len(problematic_datasets)}")
    
    # Show detailed examples for datasets exceeding 512
    print(f"\n🔍 DETAILED ANALYSIS (Datasets exceeding 512 tokens):")
    print("-" * 80)
    
    for result in results:
        if result["status"] == "success" and result["max_tokens"] > 512:
            print(f"\n📁 {result['dataset_name'].upper()}")
            print(f"  Max tokens: {result['max_tokens']} (Document: {result['max_doc_id']})")
            print(f"  Documents exceeding 512: {result['exceeding_512_count']:,} ({result['exceeding_512_percentage']:.1f}%)")
            print(f"  Max document preview: {result['max_text_preview']}")
            
            # Show token distribution
            dist = result["token_distribution"]
            print(f"  Token distribution:")
            print(f"    0-100 tokens:    {dist['0-100']:,}")
            print(f"    101-256 tokens:  {dist['101-256']:,}")
            print(f"    257-512 tokens:  {dist['257-512']:,}")
            print(f"    513-1024 tokens: {dist['513-1024']:,}")
            print(f"    1025+ tokens:    {dist['1025+']:,}")
            
            # Show sample exceeding documents
            if result["exceeding_512_samples"]:
                print(f"  Sample exceeding documents:")
                for i, sample in enumerate(result["exceeding_512_samples"][:3], 1):
                    print(f"    {i}. {sample['tokens']} tokens: {sample['text_preview']}")
    
    # Recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    print("-" * 40)
    
    if total_exceeding > 0:
        print("⚠️  Some passages exceed the 512-token embedding model limit.")
        print("   Consider these solutions:")
        print("   • Use text chunking to split long passages")
        print("   • Truncate passages to 512 tokens")
        print("   • Use a model with higher token limits")
        print("   • The existing chunking strategy should handle this automatically")
    else:
        print("✅ All passages are within the 512-token limit!")
        print("   No additional processing needed for embedding.")
    
    print(f"\n✅ Analysis complete!")

if __name__ == "__main__":
    main() 