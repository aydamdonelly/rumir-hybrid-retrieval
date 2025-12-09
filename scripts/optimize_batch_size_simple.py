#!/usr/bin/env python3
"""
Simple batch size optimization script for cross-encoders.
Runs from project root directory.
"""

import os
import sys
import json
import time
import logging
import argparse
import subprocess
from typing import Dict, List, Tuple, Any
from pathlib import Path

# Ensure we're running from project root
if not Path("src/evaluation/cross_encoders.py").exists():
    print("Error: Please run this script from the project root directory")
    print("Usage: python3 scripts/optimize_batch_size_simple.py")
    sys.exit(1)

# Change to project root and add to path
os.chdir(Path(__file__).parent.parent)
sys.path.insert(0, ".")
sys.path.insert(0, "src")

try:
    import torch
    import psutil
    import numpy as np
    
    # Import the cross encoder classes
    sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
    from evaluation.cross_encoders import BGECrossEncoder, MiniLMCrossEncoder
    
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure you're in the project root and have all dependencies installed")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_gpu_memory_info() -> Dict[str, float]:
    """Get current GPU memory usage in MB."""
    if not torch.cuda.is_available():
        return {"allocated": 0.0, "reserved": 0.0, "free": 0.0}
    
    allocated = torch.cuda.memory_allocated() / 1024**2  # MB
    reserved = torch.cuda.memory_reserved() / 1024**2    # MB
    total = torch.cuda.get_device_properties(0).total_memory / 1024**2  # MB
    free = total - reserved
    
    return {
        "allocated": allocated,
        "reserved": reserved, 
        "free": free,
        "total": total
    }


def run_nvidia_smi() -> str:
    """Run nvidia-smi to get GPU utilization."""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', 
                               '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True, timeout=10)
        return result.stdout.strip()
    except Exception as e:
        logger.warning(f"Could not run nvidia-smi: {e}")
        return ""


def generate_test_data(num_passages: int = 200) -> Tuple[str, List[str]]:
    """Generate test query and passages for benchmarking."""
    query = "What are the main factors contributing to climate change and global warming?"
    
    # Generate diverse passages
    base_passages = [
        "Climate change is primarily caused by human activities that release greenhouse gases into the atmosphere. The burning of fossil fuels represents the largest contributor to these emissions.",
        "Deforestation reduces the Earth's capacity to absorb carbon dioxide from the atmosphere while simultaneously releasing stored carbon from trees and soil.",
        "Industrial processes and manufacturing contribute significantly to global carbon emissions through energy consumption and chemical reactions that produce greenhouse gases.",
        "Transportation systems including cars, trucks, ships, and airplanes account for a major portion of global greenhouse gas emissions from fossil fuel combustion.",
        "Agriculture, particularly livestock farming, produces methane and other greenhouse gases through digestion processes and fertilizer use in crop production.",
        "Solar radiation gets trapped by greenhouse gases in the atmosphere, causing the greenhouse effect that leads to global warming and climate change.",
        "Melting ice caps and glaciers contribute to rising sea levels and changing weather patterns while reducing the planet's ability to reflect solar radiation.",
        "Ocean acidification occurs as another consequence of increased carbon dioxide absorption by seawater, affecting marine ecosystems and food chains.",
        "Renewable energy sources like solar and wind power can help reduce greenhouse gas emissions by replacing fossil fuel-based electricity generation.",
        "Energy efficiency improvements in buildings and industrial processes can significantly reduce overall carbon emissions and environmental impact."
    ]
    
    passages = []
    for i in range(num_passages):
        # Cycle through base passages with some variation
        base_idx = i % len(base_passages)
        passage = base_passages[base_idx]
        
        # Add variation to create different lengths
        if i % 3 == 0:
            passage += " This demonstrates the complex interconnected nature of environmental systems and climate processes."
        elif i % 3 == 1:
            passage += " Research continues to reveal new aspects of these environmental challenges."
        
        passages.append(passage)
    
    return query, passages


def benchmark_cross_encoder(model_class, model_name: str, batch_sizes: List[int], 
                           num_trials: int = 3) -> Dict[str, Any]:
    """Benchmark a cross-encoder model with different batch sizes."""
    logger.info(f"Benchmarking {model_name}")
    
    results = {}
    
    try:
        # Initialize model
        logger.info(f"Loading {model_name} model...")
        model = model_class()
        logger.info(f"Model loaded on device: {model.device}")
        
        # Generate test data
        query, passages = generate_test_data()
        logger.info(f"Generated test data: 1 query, {len(passages)} passages")
        
        for batch_size in batch_sizes:
            logger.info(f"Testing batch size: {batch_size}")
            
            try:
                # Reset timing stats
                if hasattr(model, 'reset_timing_stats'):
                    model.reset_timing_stats()
                
                # Warmup run
                try:
                    _ = model.score_passages(query, passages[:20], batch_size=batch_size)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as e:
                    logger.warning(f"Warmup failed for batch_size {batch_size}: {e}")
                    results[batch_size] = {"success": False, "error": f"Warmup failed: {str(e)}"}
                    continue
                
                # Actual benchmark trials
                trial_times = []
                peak_memory_used = 0
                
                for trial in range(num_trials):
                    # Clear GPU cache
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    
                    # Record initial memory
                    initial_memory = get_gpu_memory_info()
                    
                    # Run benchmark
                    start_time = time.time()
                    
                    try:
                        scores = model.score_passages(query, passages, batch_size=batch_size)
                        
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        
                        end_time = time.time()
                        trial_time = end_time - start_time
                        trial_times.append(trial_time)
                        
                        # Record peak memory usage
                        final_memory = get_gpu_memory_info()
                        memory_used = final_memory["allocated"] - initial_memory["allocated"]
                        peak_memory_used = max(peak_memory_used, memory_used)
                        
                        logger.info(f"Trial {trial + 1}: {trial_time:.2f}s, {len(scores)} scores, "
                                  f"Memory: +{memory_used:.1f}MB")
                        
                    except Exception as e:
                        logger.error(f"Trial {trial + 1} failed: {e}")
                        break
                
                # Calculate statistics
                if trial_times and len(trial_times) == num_trials:
                    avg_time = np.mean(trial_times)
                    std_time = np.std(trial_times)
                    throughput = len(passages) / avg_time  # passages per second
                    
                    results[batch_size] = {
                        "avg_time": avg_time,
                        "std_time": std_time,
                        "min_time": min(trial_times),
                        "max_time": max(trial_times),
                        "throughput": throughput,
                        "peak_memory_mb": peak_memory_used,
                        "num_passages": len(passages),
                        "success": True
                    }
                    
                    logger.info(f"Batch size {batch_size}: {avg_time:.2f}±{std_time:.2f}s, "
                              f"{throughput:.1f} passages/s, Peak memory: +{peak_memory_used:.1f}MB")
                else:
                    results[batch_size] = {"success": False, "error": "Not all trials completed successfully"}
                    
            except Exception as e:
                logger.error(f"Failed to benchmark batch size {batch_size}: {e}")
                results[batch_size] = {"success": False, "error": str(e)}
                
                # Try to recover
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
        
    except Exception as e:
        logger.error(f"Failed to initialize {model_name}: {e}")
        return {"error": str(e)}
    
    return results


def find_optimal_batch_size(results: Dict[str, Any]) -> Tuple[int, str]:
    """Find the optimal batch size based on throughput."""
    if not results or "error" in results:
        return None, "No valid results"
    
    valid_results = {bs: data for bs, data in results.items() 
                    if isinstance(data, dict) and data.get("success", False)}
    
    if not valid_results:
        return None, "No successful batch sizes"
    
    # Find best throughput
    best_throughput = 0
    best_batch_size = None
    
    for batch_size, data in valid_results.items():
        throughput = data.get("throughput", 0)
        if throughput > best_throughput:
            best_throughput = throughput
            best_batch_size = batch_size
    
    return best_batch_size, f"Best throughput: {best_throughput:.1f} passages/s"


def generate_report(bge_results: Dict, minilm_results: Dict, output_file: str):
    """Generate a performance report."""
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "system_info": {
            "gpu_info": run_nvidia_smi(),
            "gpu_memory": get_gpu_memory_info(),
            "cuda_available": torch.cuda.is_available(),
            "pytorch_version": torch.__version__
        },
        "bge_results": bge_results,
        "minilm_results": minilm_results
    }
    
    # Find optimal batch sizes
    bge_optimal, bge_reason = find_optimal_batch_size(bge_results)
    minilm_optimal, minilm_reason = find_optimal_batch_size(minilm_results)
    
    report["recommendations"] = {
        "bge": {
            "optimal_batch_size": bge_optimal,
            "reason": bge_reason
        },
        "minilm": {
            "optimal_batch_size": minilm_optimal,
            "reason": minilm_reason
        }
    }
    
    # Save JSON report
    with open(output_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Print summary
    print("\n" + "="*80)
    print("BATCH SIZE OPTIMIZATION RESULTS")
    print("="*80)
    
    print(f"\nBGE Cross-Encoder:")
    if bge_optimal:
        print(f"  Recommended batch size: {bge_optimal}")
        print(f"  Reason: {bge_reason}")
    else:
        print(f"  Could not determine optimal batch size: {bge_reason}")
    
    print(f"\nMiniLM Cross-Encoder:")
    if minilm_optimal:
        print(f"  Recommended batch size: {minilm_optimal}")
        print(f"  Reason: {minilm_reason}")
    else:
        print(f"  Could not determine optimal batch size: {minilm_reason}")
    
    # Performance table
    print(f"\nDetailed Results:")
    print(f"{'Model':<10} {'Batch':<6} {'Time(s)':<8} {'Throughput':<12} {'Memory(MB)':<12}")
    print("-" * 60)
    
    for model_name, results in [("BGE", bge_results), ("MiniLM", minilm_results)]:
        if results and "error" not in results:
            for batch_size, data in sorted(results.items()):
                if isinstance(data, dict) and data.get("success"):
                    print(f"{model_name:<10} {batch_size:<6} {data.get('avg_time', 0):<8.2f} "
                          f"{data.get('throughput', 0):<12.1f} {data.get('peak_memory_mb', 0):<12.1f}")
    
    print(f"\nFull report saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Optimize cross-encoder batch sizes")
    parser.add_argument("--batch-sizes", nargs="+", type=int, 
                       default=[8, 16, 32, 64, 128, 256],
                       help="Batch sizes to test")
    parser.add_argument("--trials", type=int, default=3,
                       help="Number of trials per batch size")
    parser.add_argument("--output", type=str, default="batch_optimization_results.json",
                       help="Output file for results")
    parser.add_argument("--models", nargs="+", choices=["bge", "minilm", "both"],
                       default=["both"], help="Models to benchmark")
    
    args = parser.parse_args()
    
    logger.info("Starting batch size optimization")
    logger.info(f"Testing batch sizes: {args.batch_sizes}")
    logger.info(f"Trials per batch size: {args.trials}")
    
    bge_results = {}
    minilm_results = {}
    
    if "bge" in args.models or "both" in args.models:
        logger.info("Benchmarking BGE Cross-Encoder...")
        bge_results = benchmark_cross_encoder(BGECrossEncoder, "BGE", args.batch_sizes, args.trials)
    
    if "minilm" in args.models or "both" in args.models:
        logger.info("Benchmarking MiniLM Cross-Encoder...")
        minilm_results = benchmark_cross_encoder(MiniLMCrossEncoder, "MiniLM", args.batch_sizes, args.trials)
    
    # Generate report
    generate_report(bge_results, minilm_results, args.output)


if __name__ == "__main__":
    main()