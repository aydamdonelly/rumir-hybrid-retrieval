#!/usr/bin/env python3
"""
Stress Test Batch Size Optimization Script

Tests sequential single large batches to find the maximum batch size that fits in memory
before performance drops, instead of parallel processing of smaller batches.

This script progressively increases batch size to find:
1. Maximum batch size before OOM (Out of Memory)
2. Optimal batch size for throughput 
3. Performance degradation points

Usage:
    python scripts/stress_test_batch_size.py --max-passages 5000 --start-batch 64 --max-batch 2048
"""

import os
import sys
import json
import time
import logging
import argparse
import subprocess
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

import torch
import psutil
import numpy as np

# Import cross-encoders directly
from src.evaluation.cross_encoders import BGECrossEncoder, MiniLMCrossEncoder

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_gpu_memory_info() -> Dict[str, float]:
    """Get current GPU memory usage in MB."""
    if not torch.cuda.is_available():
        return {"allocated": 0.0, "reserved": 0.0, "free": 0.0, "total": 0.0}
    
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


def generate_test_passages(num_passages: int = 1000, min_length: int = 100, max_length: int = 300) -> Tuple[str, List[str]]:
    """Generate test query and a large number of passages for stress testing."""
    query = "What are the main factors contributing to climate change and environmental degradation?"
    
    # Base passages with more variety for realistic stress testing
    base_passages = [
        "Climate change is primarily driven by greenhouse gas emissions from human activities including fossil fuel combustion, deforestation, and industrial processes that release carbon dioxide into the atmosphere.",
        "The transportation sector contributes significantly to global emissions through cars, trucks, ships, and airplanes that burn fossil fuels and release pollutants into the environment.",
        "Deforestation and land use changes reduce the planet's capacity to absorb carbon dioxide while simultaneously releasing stored carbon from trees and soil into the atmosphere.",
        "Industrial manufacturing processes consume large amounts of energy and produce greenhouse gases through chemical reactions and fossil fuel combustion in factories worldwide.",
        "Agriculture and livestock farming generate methane emissions through animal digestion and fertilizer use while contributing to deforestation for agricultural land expansion.",
        "Power generation from coal, natural gas, and oil plants represents one of the largest sources of carbon dioxide emissions in the global energy system.",
        "Buildings and construction activities consume significant energy for heating, cooling, and lighting while also producing emissions through cement and steel production.",
        "Waste management systems including landfills produce methane emissions while incineration releases carbon dioxide and other pollutants into the atmosphere.",
        "Ocean acidification occurs as seawater absorbs increasing amounts of atmospheric carbon dioxide, affecting marine ecosystems and food chain stability.",
        "Arctic ice melting accelerates global warming by reducing the planet's ability to reflect solar radiation while contributing to rising sea levels worldwide.",
        "Renewable energy technologies including solar panels, wind turbines, and hydroelectric systems offer alternatives to fossil fuel-based power generation.",
        "Energy efficiency improvements in buildings, transportation, and industrial processes can significantly reduce overall greenhouse gas emissions and environmental impact.",
        "Carbon capture and storage technologies aim to remove carbon dioxide from the atmosphere and store it underground to mitigate climate change effects.",
        "International cooperation and policy frameworks are essential for coordinating global efforts to reduce emissions and address climate change challenges.",
        "Economic incentives including carbon pricing, subsidies for clean energy, and regulations on emissions can drive the transition to sustainable practices."
    ]
    
    passages = []
    import random
    random.seed(42)  # For reproducibility
    
    filler_words = [
        "Additionally", "Furthermore", "Moreover", "However", "Nevertheless", 
        "Consequently", "Therefore", "In fact", "For instance", "Specifically",
        "Meanwhile", "Subsequently", "Ultimately", "Particularly", "Generally",
        "Essentially", "Importantly", "Significantly", "Notably", "Remarkably"
    ]
    
    for i in range(num_passages):
        # Select base passage
        base_idx = i % len(base_passages)
        passage = base_passages[base_idx]
        
        # Add random filler to create length variation
        target_length = random.randint(min_length, max_length)
        words = passage.split()
        
        while len(' '.join(words)) < target_length:
            filler = random.choice(filler_words)
            extension = f"{filler}, this demonstrates the complex interconnections in environmental systems."
            words.extend(extension.split())
        
        # Trim to approximate target length
        final_passage = ' '.join(words)
        if len(final_passage) > target_length + 50:  # Allow some flexibility
            final_passage = final_passage[:target_length] + "..."
        
        passages.append(final_passage)
    
    return query, passages


def stress_test_model(model_class, model_name: str, max_passages: int, 
                     start_batch_size: int, max_batch_size: int, 
                     batch_increment: str = "exponential") -> Dict[str, Any]:
    """
    Stress test a model with increasingly large batch sizes until memory limit or performance degradation.
    
    Args:
        model_class: Cross-encoder class to test
        model_name: Name for logging
        max_passages: Total number of passages to test with
        start_batch_size: Starting batch size
        max_batch_size: Maximum batch size to test
        batch_increment: "exponential" or "linear" batch size progression
    """
    logger.info(f"Stress testing {model_name} with up to {max_passages} passages")
    
    results = {
        "model_name": model_name,
        "max_passages": max_passages,
        "batch_results": {},
        "memory_limit_reached": False,
        "optimal_batch_size": None,
        "max_successful_batch_size": None
    }
    
    try:
        # Initialize model
        model = model_class()
        logger.info(f"Model loaded on device: {model.device}")
        
        # Generate large test dataset
        query, passages = generate_test_passages(max_passages)
        logger.info(f"Generated {len(passages)} passages for stress testing")
        
        # Get baseline GPU memory
        baseline_memory = get_gpu_memory_info()
        logger.info(f"Baseline GPU memory: {baseline_memory['allocated']:.1f}MB allocated, "
                   f"{baseline_memory['free']:.1f}MB free")
        
        # Generate batch sizes to test
        batch_sizes = []
        current_batch = start_batch_size
        
        while current_batch <= max_batch_size:
            batch_sizes.append(current_batch)
            
            if batch_increment == "exponential":
                if current_batch >= max_batch_size:
                    break
                current_batch = min(current_batch * 2, max_batch_size)
            else:  # linear
                current_batch += start_batch_size
        
        # Ensure we test the max batch size if not already included
        if batch_sizes[-1] != max_batch_size:
            batch_sizes.append(max_batch_size)
        
        logger.info(f"Testing batch sizes: {batch_sizes}")
        
        best_throughput = 0
        best_batch_size = None
        
        for batch_size in batch_sizes:
            logger.info(f"\n--- Testing batch size: {batch_size} ---")
            
            # Check if batch size is larger than passage count
            if batch_size > len(passages):
                logger.warning(f"Batch size {batch_size} > passage count {len(passages)}, skipping")
                continue
            
            try:
                # Clear GPU cache before test
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                
                # Reset timing stats
                if hasattr(model, 'reset_timing_stats'):
                    model.reset_timing_stats()
                
                # Memory before test
                pre_memory = get_gpu_memory_info()
                
                # Warmup run with smaller subset
                warmup_size = min(batch_size, 50)
                try:
                    _ = model.score_passages(query, passages[:warmup_size], batch_size=warmup_size)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as e:
                    logger.warning(f"Warmup failed for batch_size {batch_size}: {e}")
                
                # Actual stress test - process ALL passages with this batch size
                start_time = time.time()
                
                try:
                    scores = model.score_passages(query, passages, batch_size=batch_size)
                    
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    
                    end_time = time.time()
                    total_time = end_time - start_time
                    
                    # Memory after test
                    post_memory = get_gpu_memory_info()
                    memory_used = post_memory["reserved"] - pre_memory["reserved"]
                    peak_allocated = post_memory["allocated"]
                    
                    # Calculate throughput
                    throughput = len(passages) / total_time
                    
                    # GPU utilization
                    gpu_info = run_nvidia_smi()
                    gpu_util = 0
                    if gpu_info:
                        try:
                            gpu_util = float(gpu_info.split(',')[0])
                        except:
                            pass
                    
                    results["batch_results"][batch_size] = {
                        "success": True,
                        "total_time": total_time,
                        "throughput": throughput,
                        "passages_per_second": throughput,
                        "memory_used_mb": memory_used,
                        "peak_allocated_mb": peak_allocated,
                        "gpu_utilization": gpu_util,
                        "num_passages": len(passages),
                        "scores_generated": len(scores) if scores else 0
                    }
                    
                    # Track best performance
                    if throughput > best_throughput:
                        best_throughput = throughput
                        best_batch_size = batch_size
                    
                    # Track highest successful batch size
                    results["max_successful_batch_size"] = batch_size
                    
                    logger.info(f"SUCCESS - Batch {batch_size}: {total_time:.2f}s total, "
                              f"{throughput:.1f} passages/s, Peak memory: {peak_allocated:.1f}MB, "
                              f"GPU: {gpu_util:.1f}%")
                    
                    # Check for performance degradation
                    if len(results["batch_results"]) >= 2:
                        prev_batch_sizes = sorted([bs for bs in results["batch_results"].keys() 
                                                 if results["batch_results"][bs]["success"]])
                        if len(prev_batch_sizes) >= 2:
                            prev_throughput = results["batch_results"][prev_batch_sizes[-2]]["throughput"]
                            if throughput < prev_throughput * 0.9:  # 10% degradation
                                logger.warning(f"Performance degradation detected: "
                                             f"{throughput:.1f} vs {prev_throughput:.1f} passages/s")
                    
                except torch.cuda.OutOfMemoryError as e:
                    logger.error(f"OUT OF MEMORY - Batch {batch_size}: {e}")
                    results["batch_results"][batch_size] = {
                        "success": False,
                        "error": "OutOfMemoryError",
                        "error_details": str(e)
                    }
                    results["memory_limit_reached"] = True
                    
                    # Clear memory and continue with smaller increments if possible
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break
                
                except Exception as e:
                    logger.error(f"ERROR - Batch {batch_size}: {e}")
                    results["batch_results"][batch_size] = {
                        "success": False,
                        "error": type(e).__name__,
                        "error_details": str(e)
                    }
                    
                    # Clear memory and continue
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    # If we get multiple errors in a row, stop
                    recent_failures = sum(1 for bs in list(results["batch_results"].keys())[-3:] 
                                        if not results["batch_results"][bs]["success"])
                    if recent_failures >= 2:
                        logger.error("Multiple consecutive failures, stopping test")
                        break
            
            except Exception as e:
                logger.error(f"Critical error testing batch size {batch_size}: {e}")
                results["batch_results"][batch_size] = {
                    "success": False,
                    "error": "CriticalError", 
                    "error_details": str(e)
                }
                break
        
        # Set optimal batch size
        results["optimal_batch_size"] = best_batch_size
        
    except Exception as e:
        logger.error(f"Failed to initialize {model_name}: {e}")
        results["initialization_error"] = str(e)
    
    return results


def analyze_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze stress test results to provide insights."""
    analysis = {
        "summary": {},
        "recommendations": {},
        "memory_analysis": {},
        "performance_analysis": {}
    }
    
    if "batch_results" not in results:
        return analysis
    
    successful_batches = {bs: data for bs, data in results["batch_results"].items() 
                         if data.get("success", False)}
    
    if not successful_batches:
        analysis["summary"]["status"] = "No successful batches"
        return analysis
    
    # Basic statistics
    batch_sizes = sorted(successful_batches.keys())
    throughputs = [successful_batches[bs]["throughput"] for bs in batch_sizes]
    memory_usages = [successful_batches[bs]["peak_allocated_mb"] for bs in batch_sizes]
    
    analysis["summary"] = {
        "successful_batch_sizes": batch_sizes,
        "max_successful_batch": max(batch_sizes),
        "optimal_batch_for_throughput": batch_sizes[np.argmax(throughputs)],
        "peak_throughput": max(throughputs),
        "memory_limit_reached": results.get("memory_limit_reached", False)
    }
    
    # Memory analysis
    analysis["memory_analysis"] = {
        "min_memory_usage_mb": min(memory_usages),
        "max_memory_usage_mb": max(memory_usages),
        "memory_per_batch_item": max(memory_usages) / max(batch_sizes) if max(batch_sizes) > 0 else 0
    }
    
    # Performance analysis
    peak_idx = np.argmax(throughputs)
    analysis["performance_analysis"] = {
        "peak_performance_batch_size": batch_sizes[peak_idx],
        "peak_throughput": throughputs[peak_idx],
        "throughput_at_max_batch": throughputs[-1],
        "performance_degradation": (throughputs[peak_idx] - throughputs[-1]) / throughputs[peak_idx] * 100
    }
    
    # Recommendations
    recommendations = []
    
    # Optimal batch size recommendation
    optimal_batch = batch_sizes[peak_idx]
    recommendations.append(f"Optimal batch size for throughput: {optimal_batch} "
                          f"({throughputs[peak_idx]:.1f} passages/s)")
    
    # Memory efficiency
    if results.get("memory_limit_reached"):
        recommendations.append(f"Memory limit reached. Use batch size ≤ {max(batch_sizes)} "
                              f"({max(memory_usages):.1f}MB peak)")
    
    # Performance degradation warning
    if analysis["performance_analysis"]["performance_degradation"] > 10:
        recommendations.append("Significant performance degradation at highest batch sizes. "
                              "Consider using smaller batches for better efficiency.")
    
    analysis["recommendations"]["suggestions"] = recommendations
    
    return analysis


def generate_stress_test_report(results: Dict[str, Any], analysis: Dict[str, Any], output_file: str):
    """Generate comprehensive stress test report."""
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_type": "Sequential Large Batch Stress Test",
        "system_info": {
            "gpu_info": run_nvidia_smi(),
            "gpu_memory": get_gpu_memory_info(),
            "cuda_available": torch.cuda.is_available(),
            "pytorch_version": torch.__version__
        },
        "results": results,
        "analysis": analysis
    }
    
    # Save JSON report
    with open(output_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Print summary
    print("\n" + "="*80)
    print("STRESS TEST BATCH SIZE RESULTS")
    print("="*80)
    
    print(f"\nModel: {results.get('model_name', 'Unknown')}")
    print(f"Total passages tested: {results.get('max_passages', 0)}")
    
    if "summary" in analysis:
        summary = analysis["summary"]
        print(f"Successful batch sizes: {summary.get('successful_batch_sizes', [])}")
        print(f"Maximum successful batch: {summary.get('max_successful_batch', 'N/A')}")
        print(f"Optimal batch for throughput: {summary.get('optimal_batch_for_throughput', 'N/A')}")
        print(f"Peak throughput: {summary.get('peak_throughput', 0):.1f} passages/s")
        print(f"Memory limit reached: {'Yes' if summary.get('memory_limit_reached') else 'No'}")
    
    if "memory_analysis" in analysis:
        mem = analysis["memory_analysis"]
        print(f"\nMemory Analysis:")
        print(f"Memory usage range: {mem.get('min_memory_usage_mb', 0):.1f} - "
              f"{mem.get('max_memory_usage_mb', 0):.1f} MB")
        print(f"Memory per batch item: {mem.get('memory_per_batch_item', 0):.2f} MB")
    
    if "recommendations" in analysis and "suggestions" in analysis["recommendations"]:
        print(f"\nRecommendations:")
        for rec in analysis["recommendations"]["suggestions"]:
            print(f"  • {rec}")
    
    # Detailed results table
    print(f"\nDetailed Results:")
    print(f"{'Batch':<8} {'Status':<10} {'Time(s)':<8} {'Throughput':<12} {'Memory(MB)':<12} {'GPU(%)':<8}")
    print("-" * 70)
    
    if "batch_results" in results:
        for batch_size in sorted(results["batch_results"].keys()):
            data = results["batch_results"][batch_size]
            if data.get("success"):
                print(f"{batch_size:<8} {'SUCCESS':<10} {data.get('total_time', 0):<8.2f} "
                      f"{data.get('throughput', 0):<12.1f} {data.get('peak_allocated_mb', 0):<12.1f} "
                      f"{data.get('gpu_utilization', 0):<8.1f}")
            else:
                error_type = data.get('error', 'Unknown')
                print(f"{batch_size:<8} {error_type:<10} {'N/A':<8} {'N/A':<12} {'N/A':<12} {'N/A':<8}")
    
    print(f"\nFull report saved to: {output_file}")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Stress test cross-encoder batch sizes")
    parser.add_argument("--max-passages", type=int, default=2000,
                       help="Maximum number of passages to test with")
    parser.add_argument("--start-batch", type=int, default=64,
                       help="Starting batch size")
    parser.add_argument("--max-batch", type=int, default=1024,
                       help="Maximum batch size to test")
    parser.add_argument("--increment", choices=["exponential", "linear"], default="exponential",
                       help="Batch size increment strategy")
    parser.add_argument("--output", type=str, default="stress_test_results.json",
                       help="Output file for results")
    parser.add_argument("--model", choices=["bge", "minilm", "both"], default="both",
                       help="Model to stress test")
    
    args = parser.parse_args()
    
    logger.info("Starting stress test for sequential large batch processing")
    logger.info(f"Max passages: {args.max_passages}")
    logger.info(f"Batch size range: {args.start_batch} - {args.max_batch}")
    logger.info(f"Increment strategy: {args.increment}")
    
    all_results = {}
    
    if args.model in ["bge", "both"]:
        logger.info("\n" + "="*50)
        logger.info("STRESS TESTING BGE CROSS-ENCODER")
        logger.info("="*50)
        
        bge_results = stress_test_model(
            BGECrossEncoder, "BGE", args.max_passages,
            args.start_batch, args.max_batch, args.increment
        )
        bge_analysis = analyze_results(bge_results)
        all_results["bge"] = {"results": bge_results, "analysis": bge_analysis}
    
    if args.model in ["minilm", "both"]:
        logger.info("\n" + "="*50)
        logger.info("STRESS TESTING MINILM CROSS-ENCODER")
        logger.info("="*50)
        
        minilm_results = stress_test_model(
            MiniLMCrossEncoder, "MiniLM", args.max_passages,
            args.start_batch, args.max_batch, args.increment
        )
        minilm_analysis = analyze_results(minilm_results)
        all_results["minilm"] = {"results": minilm_results, "analysis": minilm_analysis}
    
    # Generate combined report
    final_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_parameters": {
            "max_passages": args.max_passages,
            "start_batch_size": args.start_batch,
            "max_batch_size": args.max_batch,
            "increment_strategy": args.increment
        },
        "system_info": {
            "gpu_info": run_nvidia_smi(),
            "gpu_memory": get_gpu_memory_info(),
            "cuda_available": torch.cuda.is_available()
        },
        "results": all_results
    }
    
    with open(args.output, 'w') as f:
        json.dump(final_report, f, indent=2)
    
    # Print individual reports
    for model_name, data in all_results.items():
        print(f"\n{'='*20} {model_name.upper()} RESULTS {'='*20}")
        generate_stress_test_report(data["results"], data["analysis"], 
                                  f"stress_test_{model_name}_results.json")


if __name__ == "__main__":
    main()