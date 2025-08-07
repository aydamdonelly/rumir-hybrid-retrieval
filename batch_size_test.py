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


def generate_test_data(num_passages: int = 200) -> Tuple[str, List[str]]:
    """Generate test query and passages for benchmarking."""
    query = "What are the main factors contributing to climate change and global warming?"
    
    # Generate diverse passages
    base_passages = [
        "Climate change is primarily caused by human activities that release greenhouse gases into the atmosphere. These gases trap heat and cause global temperatures to rise.",
        "The burning of fossil fuels like coal, oil, and natural gas is the largest source of greenhouse gas emissions worldwide, accounting for over 70% of total emissions.",
        "Deforestation reduces the Earth's capacity to absorb carbon dioxide from the atmosphere, while also releasing stored carbon from trees and soil.",
        "Industrial processes and manufacturing contribute significantly to global carbon emissions through energy consumption and chemical reactions.",
        "Transportation including cars, trucks, ships, and airplanes accounts for approximately 14% of global greenhouse gas emissions.",
        "Agriculture, particularly livestock farming, produces methane and nitrous oxide, two potent greenhouse gases that contribute to global warming.",
        "Solar radiation gets trapped by greenhouse gases in the atmosphere, causing the greenhouse effect and resulting in global temperature increases.",
        "Melting ice caps and glaciers contribute to rising sea levels and changing weather patterns across the globe.",
        "Ocean acidification is another consequence of increased carbon dioxide in the atmosphere, affecting marine ecosystems worldwide.",
        "Renewable energy sources like solar, wind, and hydroelectric power can help reduce greenhouse gas emissions from electricity generation."
    ]
    
    passages = []
    for i in range(num_passages):
        # Cycle through base passages and add variation
        base_idx = i % len(base_passages)
        passage = base_passages[base_idx]
        
        # Add some variation to make passages unique
        if i % 3 == 0:
            passage = f"Research shows that {passage}"
        elif i % 3 == 1:
            passage = f"{passage} Scientists continue to study these effects."
        else:
            passage = f"According to climate experts, {passage}"
        
        passages.append(passage)
    
    return query, passages


def test_batch_sizes(model_class, model_name: str, batch_sizes: List[int], num_trials: int = 3) -> Dict[str, Any]:
    """Test different batch sizes for a cross-encoder model."""
    logger.info(f"\n{'='*50}")
    logger.info(f"Testing {model_name} Cross-Encoder")
    logger.info(f"{'='*50}")
    
    results = {}
    
    try:
        # Initialize model
        model = model_class()
        logger.info(f"Model loaded on device: {model.device}")
        
        # Generate test data
        query, passages = generate_test_data()
        logger.info(f"Generated test data: 1 query, {len(passages)} passages")
        
        # Test each batch size
        for batch_size in batch_sizes:
            logger.info(f"\nTesting batch size: {batch_size}")
            
            try:
                # Warmup run
                model.reset_timing_stats()
                _ = model.score_passages(query, passages[:50], batch_size=batch_size)
                
                # Clear cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                
                # Actual benchmark trials
                trial_times = []
                for trial in range(num_trials):
                    model.reset_timing_stats()
                    
                    start_time = time.time()
                    scores = model.score_passages(query, passages, batch_size=batch_size)
                    
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    
                    end_time = time.time()
                    trial_time = end_time - start_time
                    trial_times.append(trial_time)
                    
                    logger.info(f"  Trial {trial + 1}: {trial_time:.2f}s, {len(scores)} passages processed")
                
                # Calculate statistics
                avg_time = np.mean(trial_times)
                std_time = np.std(trial_times)
                min_time = np.min(trial_times)
                max_time = np.max(trial_times)
                throughput = len(passages) / avg_time  # passages per second
                
                results[batch_size] = {
                    "avg_time_seconds": round(avg_time, 3),
                    "std_time_seconds": round(std_time, 3),
                    "min_time_seconds": round(min_time, 3),
                    "max_time_seconds": round(max_time, 3),
                    "throughput_passages_per_sec": round(throughput, 2),
                    "num_passages": len(passages),
                    "num_trials": len(trial_times),
                    "success": True
                }
                
                logger.info(f"  Results: {avg_time:.2f}±{std_time:.2f}s, {throughput:.1f} passages/sec")
                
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
        throughput = data.get("throughput_passages_per_sec", 0)
        if throughput > best_throughput:
            best_throughput = throughput
            best_batch_size = batch_size
    
    best_result = valid_results[best_batch_size]
    
    return best_batch_size, {
        "optimal_batch_size": best_batch_size,
        "best_throughput": best_throughput,
        "avg_time": best_result["avg_time_seconds"],
        "efficiency_score": best_throughput / best_batch_size  # passages per second per batch unit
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
    print(f"\n{'Model':<10} {'Batch Size':<10} {'Avg Time (s)':<12} {'Throughput (p/s)':<15} {'Success':<8}")
    print("-" * 70)
    
    # BGE Results
    if bge_results and "initialization_error" not in bge_results:
        for batch_size, data in sorted(bge_results.items(), key=lambda x: x[0] if isinstance(x[0], int) else float('inf')):
            if isinstance(data, dict):
                success = "✓" if data.get("success", False) else "✗"
                avg_time = data.get("avg_time_seconds", 0)
                throughput = data.get("throughput_passages_per_sec", 0)
                print(f"{'BGE':<10} {batch_size:<10} {avg_time:<12.3f} {throughput:<15.1f} {success:<8}")
    
    # MiniLM Results  
    if minilm_results and "initialization_error" not in minilm_results:
        for batch_size, data in sorted(minilm_results.items(), key=lambda x: x[0] if isinstance(x[0], int) else float('inf')):
            if isinstance(data, dict):
                success = "✓" if data.get("success", False) else "✗"
                avg_time = data.get("avg_time_seconds", 0)
                throughput = data.get("throughput_passages_per_sec", 0)
                print(f"{'MiniLM':<10} {batch_size:<10} {avg_time:<12.3f} {throughput:<15.1f} {success:<8}")
    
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
            print(f"  Best throughput: {bge_info['best_throughput']:.1f} passages/sec")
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
            print(f"  Best throughput: {minilm_info['best_throughput']:.1f} passages/sec")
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
    # Batch sizes to test (start small and increase)
    batch_sizes = [4, 8, 16, 32, 64, 128, 256]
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