import os
import json
import re

def get_sort_key(filename):
    """
    Creates a sorting key (tokens, docs) from a filename to ensure logical order.
    Example: 3_tokens_1_doc.json -> (3, 1)
    """
    match = re.match(r'(\d+)_tokens_(\d+)_doc\.json', filename)
    if match:
        # Convert extracted numbers to integers for proper numerical sorting
        tokens, docs = map(int, match.groups())
        return (tokens, docs)
    # Return a default tuple that places non-matching files at the end
    return (float('inf'), float('inf'))

def extract_metrics_from_file(filepath):
    """Extracts and prints metrics from a single JSON results file."""
    # Extract parameters from filename
    filename = os.path.basename(filepath)
    match = re.match(r'(\d+)_tokens_(\d+)_doc\.json', filename)
    
    if not match:
        # This will skip any files in the folder that don't match the name format
        return
        
    num_tokens, num_docs = match.groups()
    
    print(f"\n{'='*60}")
    print(f"📄 Processing File: {filename} (Tokens: {num_tokens}, Docs: {num_docs})")
    print(f"{'='*60}")

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"  Could not read or parse file: {e}")
        return

    detailed_results = data.get('detailed_results', {})
    if not detailed_results:
        print("  No 'detailed_results' found in this file.")
        return

    # Iterate over each dataset in the file (e.g., hotpotqa, msmarco)
    for dataset_name, dataset_data in detailed_results.items():
        print(f"\n📊 Dataset: {dataset_name.upper()}")
        methods = dataset_data.get('methods', {})
        
        # Define the method groups to process
        method_groups = {
            "BM25 + Reranker": "bm25_reranked",
            "Semantic + Reranker": "semantic_reranked"
        }

        for display_name, base_key in method_groups.items():
            print(f"  ▶️  {display_name}:")
            
            # Safely get metrics dictionaries for original, enhanced, and delta methods
            original_metrics = methods.get(f"{base_key}_original", {}).get('metrics', {})
            enhanced_metrics = methods.get(f"{base_key}_enhanced", {}).get('metrics', {})
            delta_metrics = methods.get(f"{base_key}_delta", {}).get('metrics', {})

            # Extract values using .get() to prevent errors if a key is missing
            recall_orig = original_metrics.get("Recall@100", "N/A")
            ndcg_orig = original_metrics.get("NDCG@10", "N/A")

            recall_enh = enhanced_metrics.get("Recall@100", "N/A")
            ndcg_enh = enhanced_metrics.get("NDCG@10", "N/A")

            # Handle delta keys which start with the Greek delta symbol 'Δ'
            recall_delta = delta_metrics.get("\u0394Recall@100", "N/A")
            ndcg_delta = delta_metrics.get("\u0394NDCG@10", "N/A")

            # Print formatted results
            print(f"    - Original:  Recall@100: {recall_orig:<7} | nDCG@10: {ndcg_orig:<7}")
            print(f"    - Enhanced:  Recall@100: {recall_enh:<7} | nDCG@10: {ndcg_enh:<7}")
            print(f"    - Delta (Δ): Recall@100: {recall_delta:<7} | nDCG@10: {ndcg_delta:<7}")

def process_results_folder(folder_path):
    """Processes all JSON files in a given folder."""
    if not os.path.isdir(folder_path):
        print(f"❌ Error: Folder not found at '{folder_path}'")
        print("Please update the 'results_folder' variable in the script.")
        return

    # Get a list of all files ending with .json
    json_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
    
    # Sort files numerically based on tokens and then docs
    sorted_files = sorted(json_files, key=get_sort_key)
    
    if not sorted_files:
        print(f"No JSON files found in the folder: '{folder_path}'")
        return
        
    for filename in sorted_files:
        filepath = os.path.join(folder_path, filename)
        extract_metrics_from_file(filepath)

if __name__ == "__main__":
    # --- IMPORTANT ---
    # ⬇️ SET THE PATH TO YOUR FOLDER CONTAINING THE JSON FILES HERE ⬇️
    # Since you're on Windows, your path might look like the example below.
    results_folder = "/data/user_data/adam/rumir/results/evaluations/grid_search"

    process_results_folder(results_folder)
    print(f"\n{'='*60}\n✅ Script finished.\n{'='*60}")