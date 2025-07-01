#!/usr/bin/env python3
"""
TREC-COVID QRELS Analysis Script

Detaillierte Analyse der qrels (Query-Passage-Relevance Judgments) für TREC-COVID Dataset.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from collections import Counter, defaultdict

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.utils import load_data


def analyze_qrels(qrels_path: Path, queries_path: Path = None, corpus_path: Path = None):
    """
    Comprehensive analysis of TREC-COVID qrels.
    
    Args:
        qrels_path: Path to qrels.pkl
        queries_path: Path to queries.pkl (optional)
        corpus_path: Path to corpus.pkl (optional)
    """
    print("📊 TREC-COVID QRELS ANALYSE")
    print("=" * 60)
    
    # Load qrels
    print("🔄 Lade qrels...")
    qrels = load_data(qrels_path)
    print(f"✅ Qrels geladen: {len(qrels)} Queries")
    
    # Load queries if available
    queries = None
    if queries_path and queries_path.exists():
        print("🔄 Lade queries...")
        queries = load_data(queries_path)
        print(f"✅ Queries geladen: {len(queries)} Queries")
    
    # Load corpus if available
    corpus = None
    if corpus_path and corpus_path.exists():
        print("🔄 Lade corpus...")
        corpus = load_data(corpus_path)
        print(f"✅ Corpus geladen: {len(corpus)} Dokumente")
    
    print("\n" + "=" * 60)
    print("📈 QRELS STATISTIKEN")
    print("=" * 60)
    
    # Basic statistics
    total_judgments = sum(len(docs) for docs in qrels.values())
    print(f"📋 Gesamt Queries: {len(qrels):,}")
    print(f"📋 Gesamt Relevance Judgments: {total_judgments:,}")
    print(f"📋 Durchschnittliche Judgments pro Query: {total_judgments / len(qrels):.2f}")
    
    # Relevance score distribution
    all_scores = []
    for query_judgments in qrels.values():
        all_scores.extend(query_judgments.values())
    
    score_counts = Counter(all_scores)
    print(f"\n🏷️ RELEVANCE SCORE VERTEILUNG:")
    for score in sorted(score_counts.keys()):
        count = score_counts[score]
        percentage = (count / len(all_scores)) * 100
        print(f"   Score {score}: {count:,} judgments ({percentage:.1f}%)")
    
    # Query-specific statistics
    judgments_per_query = [len(docs) for docs in qrels.values()]
    print(f"\n📊 JUDGMENTS PRO QUERY:")
    print(f"   Min: {min(judgments_per_query)}")
    print(f"   Max: {max(judgments_per_query)}")
    print(f"   Median: {np.median(judgments_per_query):.1f}")
    print(f"   Mittelwert: {np.mean(judgments_per_query):.2f}")
    print(f"   Standardabweichung: {np.std(judgments_per_query):.2f}")
    
    # Distribution of judgments per query
    judgment_distribution = Counter(judgments_per_query)
    print(f"\n📈 VERTEILUNG ANZAHL JUDGMENTS:")
    sorted_counts = sorted(judgment_distribution.items())
    for num_judgments, num_queries in sorted_counts[:10]:  # Show top 10
        print(f"   {num_judgments:3d} judgments: {num_queries:3d} queries")
    if len(sorted_counts) > 10:
        print(f"   ... und {len(sorted_counts) - 10} weitere")
    
    # Relevance score statistics per query
    relevant_per_query = []
    highly_relevant_per_query = []
    
    for query_judgments in qrels.values():
        relevant_count = sum(1 for score in query_judgments.values() if score >= 1)
        highly_relevant_count = sum(1 for score in query_judgments.values() if score >= 2)
        
        relevant_per_query.append(relevant_count)
        highly_relevant_per_query.append(highly_relevant_count)
    
    print(f"\n🎯 RELEVANTE DOKUMENTE PRO QUERY:")
    print(f"   Relevante (Score ≥ 1):")
    print(f"     Min: {min(relevant_per_query)}")
    print(f"     Max: {max(relevant_per_query)}")
    print(f"     Median: {np.median(relevant_per_query):.1f}")
    print(f"     Mittelwert: {np.mean(relevant_per_query):.2f}")
    
    print(f"   Hochrelevante (Score ≥ 2):")
    print(f"     Min: {min(highly_relevant_per_query)}")
    print(f"     Max: {max(highly_relevant_per_query)}")
    print(f"     Median: {np.median(highly_relevant_per_query):.1f}")
    print(f"     Mittelwert: {np.mean(highly_relevant_per_query):.2f}")
    
    # Document coverage
    unique_docs = set()
    for query_judgments in qrels.values():
        unique_docs.update(query_judgments.keys())
    
    print(f"\n📚 DOKUMENT ABDECKUNG:")
    print(f"   Einzigartige bewertete Dokumente: {len(unique_docs):,}")
    if corpus:
        coverage = (len(unique_docs) / len(corpus)) * 100
        print(f"   Abdeckung des Corpus: {coverage:.2f}%")
    
    # Document judgment frequency
    doc_judgment_count = defaultdict(int)
    for query_judgments in qrels.values():
        for doc_id in query_judgments.keys():
            doc_judgment_count[doc_id] += 1
    
    judgment_frequencies = list(doc_judgment_count.values())
    print(f"\n🔄 DOKUMENT JUDGMENT HÄUFIGKEIT:")
    print(f"   Durchschnittliche Bewertungen pro Dokument: {np.mean(judgment_frequencies):.2f}")
    print(f"   Max Bewertungen für ein Dokument: {max(judgment_frequencies)}")
    
    freq_distribution = Counter(judgment_frequencies)
    print(f"   Häufigkeitsverteilung:")
    for freq in sorted(freq_distribution.keys())[:10]:
        count = freq_distribution[freq]
        print(f"     {freq}x bewertet: {count} Dokumente")
    
    # Query examples with different characteristics
    print(f"\n🔍 BEISPIEL QUERIES:")
    
    # Query with most judgments
    query_with_most = max(qrels.keys(), key=lambda q: len(qrels[q]))
    print(f"\n   Query mit meisten Judgments ({len(qrels[query_with_most])} judgments):")
    print(f"   ID: {query_with_most}")
    if queries and query_with_most in queries:
        print(f"   Text: {queries[query_with_most]}")
    
    # Query with most relevant documents
    query_most_relevant = max(qrels.keys(), 
                             key=lambda q: sum(1 for score in qrels[q].values() if score >= 1))
    relevant_count = sum(1 for score in qrels[query_most_relevant].values() if score >= 1)
    print(f"\n   Query mit meisten relevanten Dokumenten ({relevant_count} relevante):")
    print(f"   ID: {query_most_relevant}")
    if queries and query_most_relevant in queries:
        print(f"   Text: {queries[query_most_relevant]}")
    
    # Query with highest average relevance
    avg_relevances = {}
    for query_id, query_judgments in qrels.items():
        avg_relevances[query_id] = np.mean(list(query_judgments.values()))
    
    query_highest_avg = max(avg_relevances.keys(), key=lambda q: avg_relevances[q])
    print(f"\n   Query mit höchster durchschnittlicher Relevanz ({avg_relevances[query_highest_avg]:.2f}):")
    print(f"   ID: {query_highest_avg}")
    if queries and query_highest_avg in queries:
        print(f"   Text: {queries[query_highest_avg]}")
    
    # Show relevance distribution for this query
    scores = list(qrels[query_highest_avg].values())
    score_dist = Counter(scores)
    print(f"   Relevance Scores: {dict(score_dist)}")
    
    print(f"\n" + "=" * 60)
    print("✅ ANALYSE ABGESCHLOSSEN")
    print("=" * 60)
    
    return {
        'total_queries': len(qrels),
        'total_judgments': total_judgments,
        'score_distribution': dict(score_counts),
        'judgments_per_query_stats': {
            'min': min(judgments_per_query),
            'max': max(judgments_per_query),
            'mean': np.mean(judgments_per_query),
            'median': np.median(judgments_per_query),
            'std': np.std(judgments_per_query)
        },
        'relevant_docs_stats': {
            'relevant_mean': np.mean(relevant_per_query),
            'highly_relevant_mean': np.mean(highly_relevant_per_query)
        },
        'unique_documents': len(unique_docs),
        'qrels': qrels,
        'queries': queries,
        'corpus': corpus
    }


def main():
    """Main analysis function."""
    # Paths to the data files
    dataset_dir = Path("results/trec-covid")
    
    qrels_path = dataset_dir / "qrels.pkl"
    queries_path = dataset_dir / "queries.pkl"
    corpus_path = dataset_dir / "corpus.pkl"
    
    if not qrels_path.exists():
        print(f"❌ Qrels file not found: {qrels_path}")
        print("Bitte stellen Sie sicher, dass die Daten verarbeitet wurden.")
        return
    
    # Run analysis
    results = analyze_qrels(qrels_path, queries_path, corpus_path)
    
    # Additional detailed analysis
    print(f"\n🔬 DETAILLIERTE QUERY-PASSAGE ANALYSE")
    print("=" * 60)
    
    qrels = results['qrels']
    queries = results['queries']
    
    # Show some specific examples
    print(f"\n📝 BEISPIEL QUERY-PASSAGE BEZIEHUNGEN:")
    
    # Take first few queries as examples
    example_queries = list(qrels.keys())[:3]
    
    for i, query_id in enumerate(example_queries, 1):
        print(f"\n--- Beispiel {i} ---")
        print(f"Query ID: {query_id}")
        
        if queries and query_id in queries:
            query_text = queries[query_id]
            print(f"Query Text: {query_text}")
        
        query_judgments = qrels[query_id]
        print(f"Anzahl bewertete Dokumente: {len(query_judgments)}")
        
        # Show relevance distribution
        scores = list(query_judgments.values())
        score_counts = Counter(scores)
        print(f"Relevance Score Verteilung:")
        for score in sorted(score_counts.keys()):
            count = score_counts[score]
            print(f"  Score {score}: {count} Dokumente")
        
        # Show some example document IDs
        print(f"Beispiel Dokument IDs:")
        for doc_id, score in list(query_judgments.items())[:5]:
            print(f"  {doc_id}: Score {score}")
        
        if len(query_judgments) > 5:
            print(f"  ... und {len(query_judgments) - 5} weitere")


if __name__ == "__main__":
    main() 