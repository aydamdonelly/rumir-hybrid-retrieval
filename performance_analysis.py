#!/usr/bin/env python3
"""
RUMIR Performance Analysis Script
Analyzes the performance results from the results_minilm.txt file
"""
import re
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
from collections import defaultdict

def parse_results_file(filename):
    """Parse the results file and extract performance metrics."""
    results = []
    
    with open(filename, 'r') as f:
        content = f.read()
    
    # Split by dataset sections
    sections = content.split('📊 DATASET:')
    
    for section in sections[1:]:  # Skip first empty section
        lines = section.strip().split('\n')
        dataset_name = lines[0].strip()
        
        # Find the table content
        table_started = False
        for line in lines[1:]:
            if '----' in line:
                table_started = True
                continue
            
            if table_started and line.strip() and not line.startswith('Method'):
                # Parse metric line
                parts = line.split()
                if len(parts) >= 6:
                    method = ' '.join(parts[:-5])
                    dataset = parts[-5]
                    ndcg10 = float(parts[-4])
                    recall10 = float(parts[-3])
                    ndcg100 = float(parts[-2])
                    recall100 = float(parts[-1])
                    
                    results.append({
                        'dataset': dataset_name.upper(),
                        'method': method.strip(),
                        'ndcg@10': ndcg10,
                        'recall@10': recall10,
                        'ndcg@100': ndcg100,
                        'recall@100': recall100
                    })
    
    return pd.DataFrame(results)

def create_performance_heatmap(df):
    """Create a heatmap of NDCG@10 performance across methods and datasets."""
    # Pivot the data for heatmap
    pivot_data = df.pivot(index='method', columns='dataset', values='ndcg@10')
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(pivot_data, annot=True, fmt='.3f', cmap='viridis', 
                cbar_kws={'label': 'NDCG@10'})
    plt.title('NDCG@10 Performance Heatmap Across Methods and Datasets')
    plt.xlabel('Dataset')
    plt.ylabel('Retrieval Method')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('ndcg10_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_method_categories(df):
    """Categorize methods and analyze performance by category."""
    def categorize_method(method):
        method_lower = method.lower()
        if 'bm25' in method_lower and 'semantic' not in method_lower:
            return 'Lexical (BM25)'
        elif 'semantic' in method_lower and 'bm25' not in method_lower:
            return 'Semantic'
        elif any(term in method_lower for term in ['fusion', 'hybrid', 'rrf', 'weighted', 'tm2c2']):
            return 'Fusion'
        elif any(term in method_lower for term in ['reranked', 'cross-encoder', 'ce']):
            return 'Reranked'
        elif 'enriched' in method_lower:
            return 'Enriched'
        elif 'consensus' in method_lower:
            return 'Consensus'
        else:
            return 'Other'
    
    df['category'] = df['method'].apply(categorize_method)
    
    # Average performance by category
    category_performance = df.groupby('category')[['ndcg@10', 'recall@10']].mean()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    category_performance['ndcg@10'].plot(kind='bar', ax=ax1, color='skyblue')
    ax1.set_title('Average NDCG@10 by Method Category')
    ax1.set_ylabel('NDCG@10')
    ax1.tick_params(axis='x', rotation=45)
    
    category_performance['recall@10'].plot(kind='bar', ax=ax2, color='lightcoral')
    ax2.set_title('Average Recall@10 by Method Category')
    ax2.set_ylabel('Recall@10')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('category_performance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Method Category Performance Analysis:")
    print(category_performance.round(4))
    return category_performance

def find_best_performers(df):
    """Find the best performing methods for each dataset."""
    print("\n🏆 BEST PERFORMERS BY DATASET (NDCG@10):")
    print("=" * 60)
    
    best_performers = {}
    for dataset in df['dataset'].unique():
        dataset_df = df[df['dataset'] == dataset]
        best_method = dataset_df.loc[dataset_df['ndcg@10'].idxmax()]
        best_performers[dataset] = best_method
        print(f"{dataset:15} | {best_method['method']:40} | {best_method['ndcg@10']:.4f}")
    
    return best_performers

def analyze_recall_vs_precision_tradeoff(df):
    """Analyze the relationship between NDCG (precision-like) and Recall."""
    plt.figure(figsize=(12, 8))
    
    # Color by dataset
    datasets = df['dataset'].unique()
    colors = plt.cm.Set3(np.linspace(0, 1, len(datasets)))
    
    for i, dataset in enumerate(datasets):
        dataset_df = df[df['dataset'] == dataset]
        plt.scatter(dataset_df['recall@10'], dataset_df['ndcg@10'], 
                   alpha=0.7, label=dataset, c=[colors[i]], s=60)
    
    plt.xlabel('Recall@10')
    plt.ylabel('NDCG@10')
    plt.title('NDCG@10 vs Recall@10 Trade-off Across Datasets')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('recall_precision_tradeoff.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    print("🔍 RUMIR Performance Analysis")
    print("=" * 50)
    
    # Parse results
    df = parse_results_file('results_minilm.txt')
    print(f"Loaded {len(df)} performance records")
    print(f"Datasets: {', '.join(df['dataset'].unique())}")
    print(f"Methods: {len(df['method'].unique())} unique methods")
    
    # Analysis
    print("\n1. Creating performance heatmap...")
    create_performance_heatmap(df)
    
    print("\n2. Analyzing method categories...")
    analyze_method_categories(df)
    
    print("\n3. Finding best performers...")
    find_best_performers(df)
    
    print("\n4. Analyzing recall vs precision tradeoff...")
    analyze_recall_vs_precision_tradeoff(df)
    
    # Summary statistics
    print("\n📈 OVERALL STATISTICS:")
    print("=" * 30)
    print(f"Average NDCG@10: {df['ndcg@10'].mean():.4f}")
    print(f"Average Recall@10: {df['recall@10'].mean():.4f}")
    print(f"Best NDCG@10: {df['ndcg@10'].max():.4f}")
    print(f"Best Recall@10: {df['recall@10'].max():.4f}")

if __name__ == "__main__":
    main()