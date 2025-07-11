#!/usr/bin/env python3
"""
Examine Q->A pairs in BEIR datasets to verify annotation interpretation.

This script loads each dataset and shows 5 example query-document pairs
to verify that the qrels annotations actually represent meaningful Q->A relationships.

Usage:
    python scripts/examine_qrels.py
    python scripts/examine_qrels.py --dataset fiqa
    python scripts/examine_qrels.py --num-examples 10
"""

import argparse
import sys
from pathlib import Path
import random

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS, RESULTS_DIR
from src.utils import setup_logging, load_data


def examine_dataset_qrels(dataset_name: str, num_examples: int = 5):
    """
    Examine Q->A pairs for a specific dataset.
    
    Args:
        dataset_name: Name of the dataset to examine
        num_examples: Number of examples to show
    """
    print(f"\n{'='*80}")
    print(f"EXAMINING DATASET: {dataset_name.upper()}")
    print(f"{'='*80}")
    
    # Load dataset data
    dataset_dir = RESULTS_DIR / dataset_name
    if not dataset_dir.exists():
        print(f"❌ Dataset directory not found: {dataset_dir}")
        print(f"Please run: python scripts/prepare_datasets.py --datasets {dataset_name}")
        return
    
    try:
        corpus = load_data(dataset_dir / "corpus.pkl")
        queries = load_data(dataset_dir / "queries.pkl")
        qrels = load_data(dataset_dir / "qrels.pkl")
        
        print(f"📊 Dataset Statistics:")
        print(f"  Documents: {len(corpus):,}")
        print(f"  Queries: {len(queries):,}")
        print(f"  Qrels: {len(qrels):,}")
        
        # Calculate qrels statistics
        total_judgments = sum(len(query_rels) for query_rels in qrels.values())
        relevance_counts = {}
        for query_rels in qrels.values():
            for relevance in query_rels.values():
                relevance_counts[relevance] = relevance_counts.get(relevance, 0) + 1
        
        print(f"  Total relevance judgments: {total_judgments:,}")
        print(f"  Relevance level distribution: {relevance_counts}")
        
        # Get sample query-document pairs
        query_ids = list(qrels.keys())
        if len(query_ids) < num_examples:
            print(f"⚠️  Only {len(query_ids)} queries available, showing all")
            num_examples = len(query_ids)
        
        # Sample random queries
        random.seed(42)  # For reproducibility
        sample_query_ids = random.sample(query_ids, num_examples)
        
        print(f"\n📝 SAMPLE Q->A PAIRS ({num_examples} examples):")
        print(f"{'='*80}")
        
        for i, query_id in enumerate(sample_query_ids, 1):
            query_text = queries[query_id]
            query_rels = qrels[query_id]
            
            print(f"\n🔍 EXAMPLE {i}")
            print(f"{'='*60}")
            print(f"Query ID: {query_id}")
            print(f"Query: {query_text}")
            print(f"Number of relevant documents: {len(query_rels)}")
            
            # Show relevant documents sorted by relevance score
            sorted_docs = sorted(query_rels.items(), key=lambda x: x[1], reverse=True)
            
            for j, (doc_id, relevance) in enumerate(sorted_docs[:3], 1):  # Show top 3 relevant docs
                if doc_id in corpus:
                    doc = corpus[doc_id]
                    title = doc.get("title", "").strip()
                    text = doc.get("text", "").strip()
                    
                    # Combine title and text
                    full_text = ""
                    if title:
                        full_text += f"Title: {title}\n"
                    if text:
                        full_text += f"Text: {text}"
                    
                    # Truncate for display
                    if len(full_text) > 500:
                        full_text = full_text[:500] + "..."
                    
                    print(f"\n  📄 Relevant Document {j} (Relevance: {relevance})")
                    print(f"  Doc ID: {doc_id}")
                    print(f"  {full_text}")
                else:
                    print(f"\n  ❌ Document {doc_id} not found in corpus (relevance: {relevance})")
            
            if len(sorted_docs) > 3:
                remaining = len(sorted_docs) - 3
                print(f"\n  ... and {remaining} more relevant document(s)")
        
        # Show some analysis
        print(f"\n📈 ANNOTATION ANALYSIS:")
        print(f"{'='*60}")
        
        # Average relevant docs per query
        relevant_per_query = [len(query_rels) for query_rels in qrels.values()]
        avg_relevant = sum(relevant_per_query) / len(relevant_per_query)
        print(f"Average relevant documents per query: {avg_relevant:.2f}")
        print(f"Min relevant documents per query: {min(relevant_per_query)}")
        print(f"Max relevant documents per query: {max(relevant_per_query)}")
        
        # Check if all queries have relevant documents
        queries_without_rels = set(queries.keys()) - set(qrels.keys())
        if queries_without_rels:
            print(f"⚠️  Queries without relevance judgments: {len(queries_without_rels)}")
        else:
            print(f"✅ All queries have relevance judgments")
        
        # Check for orphaned qrels
        orphaned_qrels = set(qrels.keys()) - set(queries.keys())
        if orphaned_qrels:
            print(f"⚠️  Qrels without corresponding queries: {len(orphaned_qrels)}")
        
        # Check for missing documents
        all_doc_ids_in_qrels = set()
        for query_rels in qrels.values():
            all_doc_ids_in_qrels.update(query_rels.keys())
        
        missing_docs = all_doc_ids_in_qrels - set(corpus.keys())
        if missing_docs:
            print(f"⚠️  Documents referenced in qrels but missing from corpus: {len(missing_docs)}")
            if len(missing_docs) <= 5:
                print(f"     Missing doc IDs: {list(missing_docs)}")
        else:
            print(f"✅ All documents referenced in qrels exist in corpus")
        
    except Exception as e:
        print(f"❌ Error examining dataset {dataset_name}: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Examine Q->A pairs in BEIR datasets")
    parser.add_argument("--dataset", 
                       choices=list(ALL_DATASETS.keys()),
                       help="Specific dataset to examine (default: all available)")
    parser.add_argument("--num-examples", type=int, default=5,
                       help="Number of Q->A examples to show per dataset")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    print("🔍 BEIR DATASET Q->A PAIR EXAMINATION")
    print("This script examines the query-document relationships in BEIR datasets")
    print("to verify that relevance annotations represent meaningful Q->A pairs.")
    
    # Determine which datasets to examine
    if args.dataset:
        datasets_to_examine = [args.dataset]
    else:
        # Find available datasets
        available_datasets = []
        for dataset_name in ["fiqa", "fever", "nq", "hotpotqa", "scidocs", "scifact", "trec-covid"]:
            if dataset_name in ALL_DATASETS:
                dataset_dir = RESULTS_DIR / dataset_name
                if dataset_dir.exists():
                    available_datasets.append(dataset_name)
        
        if not available_datasets:
            print("\n❌ No processed datasets found.")
            print("Please run: python scripts/prepare_datasets.py --datasets <dataset_name>")
            return
        
        datasets_to_examine = available_datasets
    
    print(f"\nExamining datasets: {', '.join(datasets_to_examine)}")
    print(f"Examples per dataset: {args.num_examples}")
    
    # Examine each dataset
    for dataset_name in datasets_to_examine:
        examine_dataset_qrels(dataset_name, args.num_examples)
    
    print(f"\n{'='*80}")
    print("EXAMINATION COMPLETE")
    print(f"{'='*80}")
    
    print("\n💡 INTERPRETATION NOTES:")
    print("- Relevance scores typically range from 0-3 or 0-1")
    print("- Higher scores = more relevant")
    print("- Score 0 usually means 'not relevant' (often not included in qrels)")
    print("- Score 1+ means 'relevant' with varying degrees")
    print("- Some datasets use binary relevance (0/1), others use graded (0/1/2/3)")
    print("\n- The 'documents' may be:")
    print("  * Full documents (title + text)")
    print("  * Passages/paragraphs")
    print("  * Answers (in QA datasets)")
    print("  * Claims (in fact-checking datasets)")


if __name__ == "__main__":
    main() 