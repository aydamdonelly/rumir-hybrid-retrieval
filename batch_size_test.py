#!/usr/bin/env python3
"""
Batch size testing script for BGE and MiniLM cross encoders.
Tests different batch sizes sequentially and measures throughput to find optimal batch size.
"""

import os
import sys
import time
import logging
from typing import List, Dict, Any, Tuple
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

import torch
import numpy as np

# Import cross-encoders
from src.evaluation.cross_encoders import BGECrossEncoder, MiniLMCrossEncoder

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def generate_test_data(batch_size: int, min_batches: int = 5, max_pairs: int = 30000) -> Tuple[List[str], List[str]]:
    """
    Generate synthetic test data scaled for proper batch size testing.
    
    Args:
        batch_size: The batch size being tested
        min_batches: Minimum number of full batches to generate
        max_pairs: Maximum number of pairs to generate (cap for very large batch sizes)
    
    Returns:
        Tuple of (queries, passages) lists of equal length
    """
    # Calculate number of pairs needed
    target_pairs = batch_size * min_batches
    num_pairs = min(target_pairs, max_pairs)
    
    logger.info(f"Generating {num_pairs} query-passage pairs for batch size {batch_size} testing...")
    
    queries = []
    passages = []
    
    # Generate diverse query templates
    query_templates = [
        "What is the main topic of this document?",
        "How does this relate to machine learning?", 
        "What are the key findings in this research?",
        "Can you explain the methodology used?",
        "What are the implications of these results?",
        "How does this compare to previous work?",
        "What are the limitations of this approach?",
        "What future work is suggested?",
        "What datasets were used in this study?",
        "How was the model evaluated?",
        "What are the performance metrics?",
        "What preprocessing steps were taken?",
        "How does this method scale?",
        "What are the computational requirements?",
        "How robust is this approach?",
        "What are potential applications?",
        "What are the main contributions?",
        "How does this handle edge cases?",
        "What assumptions are made?",
        "What is the theoretical foundation?"
    ]
    
    # Generate diverse passage templates
    passage_templates = [
        "This document discusses the implementation of neural networks for classification tasks using deep learning architectures.",
        "Machine learning algorithms have shown significant improvements in accuracy over traditional methods across various domains.",
        "The research methodology involves collecting data from multiple sources and applying statistical analysis with rigorous validation.",
        "Results indicate that the proposed approach outperforms baseline methods by 15% on average across benchmark datasets.",
        "Previous studies have explored similar techniques but with limited success in real-world applications and deployment scenarios.",
        "The main limitation of this work is the computational complexity of the training process and memory requirements.",
        "Future research should focus on optimizing the algorithm for larger datasets and real-time applications in production.",
        "Cross-validation experiments demonstrate the robustness of the proposed model across different domains and data distributions.",
        "The dataset consists of 10,000 samples collected over a 6-month period from various sources with careful quality control.",
        "Model evaluation used standard metrics including precision, recall, F1-score, and accuracy with statistical significance testing.",
        "Performance benchmarks show consistent improvements across multiple evaluation scenarios and different hardware configurations.",
        "Data preprocessing included normalization, feature extraction, and dimensionality reduction techniques for optimal performance.",
        "The proposed method scales linearly with dataset size and maintains efficiency at scale with distributed computing.",
        "Computational analysis reveals memory requirements of O(n²) and time complexity of O(n log n) for the core algorithm.",
        "Robustness testing included adversarial examples, noise injection, and distribution shift scenarios with comprehensive evaluation.",
        "Practical applications span healthcare, finance, autonomous systems, and natural language processing with proven effectiveness.",
        "The theoretical framework is based on information theory and statistical learning theory with mathematical guarantees.",
        "Edge case handling includes out-of-vocabulary terms, missing data, and extreme input values with graceful degradation.",
        "Key assumptions include data independence, stationarity, and sufficient training samples for reliable generalization.",
        "The contribution includes novel architecture design, training strategies, and evaluation protocols for the research community."
    ]
    
    for i in range(num_pairs):
        query_idx = i % len(query_templates)
        passage_idx = (i // len(query_templates)) % len(passage_templates)
        
        query = f"{query_templates[query_idx]} (Q{i+1})"
        passage = f"{passage_templates[passage_idx]} (P{i+1})"
        queries.append(query)
        passages.append(passage)
    
    return queries, passages


def test_batch_sizes(model_class, model_name: str, batch_sizes: List[int], num_trials: int = 3) -> Dict[str, Any]:
    """Test different batch sizes for a cross-encoder model with scaled data generation."""
    logger.info(f"\n{'='*50}")
    logger.info(f"Testing {model_name} Cross-Encoder")
    logger.info(f"{'='*50}")
    
    results = {}
    
    try:
        # Initialize model
        model = model_class()
        logger.info(f"Model loaded on device: {model.device}")
        
        # Test each batch size with appropriately scaled data
        for batch_size in batch_sizes:
            logger.info(f"\nTesting batch size: {batch_size}")
            
            try:
                # Generate test data scaled for this batch size
                queries, passages = generate_test_data(batch_size, min_batches=5, max_pairs=30000)
                num_pairs = len(queries)
                logger.info(f"  Generated {num_pairs} query-passage pairs")
                logger.info(f"  Expected batches: {num_pairs // batch_size} full batches + {num_pairs % batch_size} remainder")
                
                # Warmup run with smaller subset
                warmup_size = min(batch_size * 2, 100)
                model.reset_timing_stats()
                for i in range(0, warmup_size, batch_size):
                    end_idx = min(i + batch_size, warmup_size)
                    batch_queries = queries[i:end_idx]
                    batch_passages = passages[i:end_idx]
                    _ = model.score_passages(batch_queries[0], batch_passages)
                
                # Clear cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                
                # Actual benchmark trials
                trial_times = []
                for trial in range(num_trials):
                    model.reset_timing_stats()
                    
                    start_time = time.time()
                    
                    # Process all query-passage pairs in batches
                    total_scores = 0
                    for i in range(0, num_pairs, batch_size):
                        end_idx = min(i + batch_size, num_pairs)
                        batch_queries = queries[i:end_idx]
                        batch_passages = passages[i:end_idx]
                        
                        # Score this batch
                        batch_pairs = list(zip(batch_queries, batch_passages))
                        # Create a single query for batch scoring - we just need consistent query for testing
                        batch_scores = model.score_passages(batch_queries[0], batch_passages)
                        total_scores += len(batch_scores)
                    
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    
                    end_time = time.time()
                    trial_time = end_time - start_time
                    trial_times.append(trial_time)
                    
                    logger.info(f"  Trial {trial + 1}: {trial_time:.2f}s, {total_scores} pairs processed")
                
                # Calculate statistics
                avg_time = np.mean(trial_times)
                std_time = np.std(trial_times)
                min_time = np.min(trial_times)
                max_time = np.max(trial_times)
                throughput = num_pairs / avg_time  # pairs per second
                
                results[batch_size] = {
                    "avg_time_seconds": round(avg_time, 3),
                    "std_time_seconds": round(std_time, 3),
                    "min_time_seconds": round(min_time, 3),
                    "max_time_seconds": round(max_time, 3),
                    "throughput_pairs_per_sec": round(throughput, 2),
                    "num_pairs": num_pairs,
                    "num_trials": len(trial_times),
                    "num_batches": (num_pairs + batch_size - 1) // batch_size,  # ceil division
                    "success": True
                }
                
                logger.info(f"  Results: {avg_time:.2f}±{std_time:.2f}s, {throughput:.1f} pairs/sec")
                
            except Exception as e:
                logger.error(f"  Failed to test batch size {batch_size}: {e}")
                results[batch_size] = {
                    "success": False,
                    "error": str(e)
                }
                
                # Clear cache and continue
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
        
        return results
        
    except Exception as e:
        logger.error(f"Failed to initialize {model_name}: {e}")
        return {"initialization_error": str(e)}


def find_optimal_batch_size(results: Dict[str, Any], model_name: str) -> Tuple[int, Dict[str, Any]]:
    """Find the optimal batch size based on throughput."""
    valid_results = {bs: data for bs, data in results.items() 
                    if isinstance(data, dict) and data.get("success", False)}
    
    if not valid_results:
        return None, {"error": "No successful batch sizes found"}
    
    # Find best throughput
    best_batch_size = None
    best_throughput = 0
    
    for batch_size, data in valid_results.items():
        throughput = data.get("throughput_pairs_per_sec", 0)
        if throughput > best_throughput:
            best_throughput = throughput
            best_batch_size = batch_size
    
    best_result = valid_results[best_batch_size]
    
    return best_batch_size, {
        "optimal_batch_size": best_batch_size,
        "best_throughput": best_throughput,
        "avg_time": best_result["avg_time_seconds"],
        "efficiency_score": best_throughput / best_batch_size  # pairs per second per batch unit
    }


def print_results(bge_results: Dict, minilm_results: Dict):
    """Print comprehensive results."""
    print(f"\n{'='*80}")
    print("BATCH SIZE TESTING RESULTS")
    print(f"{'='*80}")
    
    # System info
    print(f"\nSystem Info:")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"PyTorch Version: {torch.__version__}")
    
    # Results table
    print(f"\n{'Model':<10} {'Batch Size':<10} {'Avg Time (s)':<12} {'Throughput (p/s)':<15} {'Pairs':<8} {'Batches':<8} {'Success':<8}")
    print("-" * 90)
    
    # BGE Results
    if bge_results and "initialization_error" not in bge_results:
        for batch_size, data in sorted(bge_results.items(), key=lambda x: x[0] if isinstance(x[0], int) else float('inf')):
            if isinstance(data, dict):
                success = "✓" if data.get("success", False) else "✗"
                avg_time = data.get("avg_time_seconds", 0)
                throughput = data.get("throughput_pairs_per_sec", 0)
                num_pairs = data.get("num_pairs", 0)
                num_batches = data.get("num_batches", 0)
                print(f"{'BGE':<10} {batch_size:<10} {avg_time:<12.3f} {throughput:<15.1f} {num_pairs:<8} {num_batches:<8} {success:<8}")
    
    # MiniLM Results  
    if minilm_results and "initialization_error" not in minilm_results:
        for batch_size, data in sorted(minilm_results.items(), key=lambda x: x[0] if isinstance(x[0], int) else float('inf')):
            if isinstance(data, dict):
                success = "✓" if data.get("success", False) else "✗"
                avg_time = data.get("avg_time_seconds", 0)
                throughput = data.get("throughput_pairs_per_sec", 0)
                num_pairs = data.get("num_pairs", 0)
                num_batches = data.get("num_batches", 0)
                print(f"{'MiniLM':<10} {batch_size:<10} {avg_time:<12.3f} {throughput:<15.1f} {num_pairs:<8} {num_batches:<8} {success:<8}")
    
    # Find and display optimal batch sizes
    print(f"\n{'='*50}")
    print("OPTIMAL BATCH SIZES")
    print(f"{'='*50}")
    
    # BGE optimal
    if bge_results and "initialization_error" not in bge_results:
        bge_optimal, bge_info = find_optimal_batch_size(bge_results, "BGE")
        if bge_optimal:
            print(f"\nBGE Cross-Encoder:")
            print(f"  Optimal batch size: {bge_optimal}")
            print(f"  Best throughput: {bge_info['best_throughput']:.1f} pairs/sec")
            print(f"  Average time: {bge_info['avg_time']:.3f} seconds")
            print(f"  Efficiency score: {bge_info['efficiency_score']:.2f}")
        else:
            print(f"\nBGE Cross-Encoder: Could not determine optimal batch size")
            print(f"  Error: {bge_info.get('error', 'Unknown error')}")
    else:
        print(f"\nBGE Cross-Encoder: Failed to initialize")
        if "initialization_error" in bge_results:
            print(f"  Error: {bge_results['initialization_error']}")
    
    # MiniLM optimal
    if minilm_results and "initialization_error" not in minilm_results:
        minilm_optimal, minilm_info = find_optimal_batch_size(minilm_results, "MiniLM")
        if minilm_optimal:
            print(f"\nMiniLM Cross-Encoder:")
            print(f"  Optimal batch size: {minilm_optimal}")
            print(f"  Best throughput: {minilm_info['best_throughput']:.1f} pairs/sec")
            print(f"  Average time: {minilm_info['avg_time']:.3f} seconds") 
            print(f"  Efficiency score: {minilm_info['efficiency_score']:.2f}")
        else:
            print(f"\nMiniLM Cross-Encoder: Could not determine optimal batch size")
            print(f"  Error: {minilm_info.get('error', 'Unknown error')}")
    else:
        print(f"\nMiniLM Cross-Encoder: Failed to initialize")
        if "initialization_error" in minilm_results:
            print(f"  Error: {minilm_results['initialization_error']}")
    
    print(f"\n{'='*80}")


def main():
    """Main function to run batch size tests."""
    # Batch sizes to test (extensive range for thorough testing)
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    num_trials = 3
    
    logger.info("Starting batch size testing for BGE and MiniLM cross encoders")
    logger.info(f"Testing batch sizes: {batch_sizes}")
    logger.info(f"Number of trials per batch size: {num_trials}")
    
    # Test BGE Cross-Encoder
    logger.info("\n" + "="*60)
    logger.info("TESTING BGE CROSS-ENCODER")
    logger.info("="*60)
    bge_results = test_batch_sizes(BGECrossEncoder, "BGE", batch_sizes, num_trials)
    
    # Test MiniLM Cross-Encoder
    logger.info("\n" + "="*60)
    logger.info("TESTING MINILM CROSS-ENCODER")
    logger.info("="*60)
    minilm_results = test_batch_sizes(MiniLMCrossEncoder, "MiniLM", batch_sizes, num_trials)
    
    # Print comprehensive results
    print_results(bge_results, minilm_results)


if __name__ == "__main__":
    main()