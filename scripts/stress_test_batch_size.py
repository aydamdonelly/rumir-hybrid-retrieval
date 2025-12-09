#!/usr/bin/env python3
"""
Cross-Encoder Latency Measurement Script

Measures latency per query for different passage counts by simulating separate queries
where each query has exactly N passages (N = 1, 2, 4, 8, 16, 32, 64, 128).

For each N:
- Sends N passages in a single batch (batch_size = N) to the model
- Measures wall-clock time per query with GPU synchronization
- Repeats measurement multiple times and averages for stability
- Reports latency in milliseconds

Usage:
    python scripts/stress_test_batch_size.py --model bge --runs 5 --output latency_results.json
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


def measure_query_latency(model_class, model_name: str, runs: int = 5) -> Dict[str, Any]:
    """
    Measure latency per query for different passage counts.
    
    Args:
        model_class: Cross-encoder class to test
        model_name: Name for logging
        runs: Number of runs per passage count for averaging
    """
    logger.info(f"Measuring query latency for {model_name}")
    
    results = {
        "model_name": model_name,
        "runs_per_measurement": runs,
        "latency_results": {},
        "memory_usage": {}
    }
    
    try:
        # Initialize model
        model = model_class()
        logger.info(f"Model loaded on device: {model.device}")
        
        # Generate test dataset - we'll use different subsets for each passage count
        query, all_passages = generate_test_passages(500)  # Generate enough passages
        logger.info(f"Generated {len(all_passages)} passages for testing")
        
        # Get baseline GPU memory
        baseline_memory = get_gpu_memory_info()
        logger.info(f"Baseline GPU memory: {baseline_memory['allocated']:.1f}MB allocated, "
                   f"{baseline_memory['free']:.1f}MB free")
        
        # Define passage counts to test
        passage_counts = [1, 2, 4, 8, 16, 32, 64, 128]
        logger.info(f"Testing passage counts: {passage_counts}")
        
        for passage_count in passage_counts:
            logger.info(f"\n--- Testing {passage_count} passages per query ---")
            
            # Check if we have enough passages
            if passage_count > len(all_passages):
                logger.warning(f"Passage count {passage_count} > available passages {len(all_passages)}, skipping")
                continue
            
            # Get passages for this query
            passages = all_passages[:passage_count]
            latencies = []
            memory_measurements = []
            
            try:
                # Warmup run
                try:
                    _ = model.score_passages(query, passages[:min(passage_count, 2)], batch_size=min(passage_count, 2))
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                except Exception as e:
                    logger.warning(f"Warmup failed for {passage_count} passages: {e}")
                
                # Run multiple measurements for this passage count
                for run in range(runs):
                    try:
                        # Clear GPU cache before each run
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                        
                        # Memory before test
                        pre_memory = get_gpu_memory_info()
                        
                        # Measure latency for this single query
                        start_time = time.time()
                        
                        # Process passages with batch_size = passage_count
                        scores = model.score_passages(query, passages, batch_size=passage_count)
                        
                        # Ensure GPU operations are complete
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        
                        end_time = time.time()
                        latency_ms = (end_time - start_time) * 1000  # Convert to milliseconds
                        
                        # Memory after test
                        post_memory = get_gpu_memory_info()
                        peak_allocated = post_memory["allocated"]
                        
                        latencies.append(latency_ms)
                        memory_measurements.append(peak_allocated)
                        
                        logger.info(f"Run {run + 1}/{runs} for {passage_count} passages: {latency_ms:.2f}ms")
                        
                    except torch.cuda.OutOfMemoryError as e:
                        logger.error(f"OUT OF MEMORY - {passage_count} passages, run {run + 1}: {e}")
                        # Clear memory and skip this run
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    
                    except Exception as e:
                        logger.error(f"ERROR - {passage_count} passages, run {run + 1}: {e}")
                        continue
                
                # Calculate average latency and memory usage
                if latencies:
                    avg_latency_ms = np.mean(latencies)
                    std_latency_ms = np.std(latencies)
                    avg_memory_mb = np.mean(memory_measurements)
                    
                    results["latency_results"][passage_count] = {
                        "avg_latency_ms": avg_latency_ms,
                        "std_latency_ms": std_latency_ms,
                        "all_latencies_ms": latencies,
                        "successful_runs": len(latencies),
                        "total_runs": runs
                    }
                    
                    results["memory_usage"][passage_count] = {
                        "avg_memory_mb": avg_memory_mb,
                        "memory_measurements": memory_measurements
                    }
                    
                    logger.info(f"SUCCESS - {passage_count} passages: {avg_latency_ms:.2f}±{std_latency_ms:.2f}ms "
                              f"(avg over {len(latencies)} runs), Peak memory: {avg_memory_mb:.1f}MB")
                else:
                    logger.error(f"No successful runs for {passage_count} passages")
                    results["latency_results"][passage_count] = {
                        "error": "No successful runs",
                        "successful_runs": 0,
                        "total_runs": runs
                    }
                    
            except Exception as e:
                logger.error(f"Critical error testing {passage_count} passages: {e}")
                results["latency_results"][passage_count] = {
                    "error": "CriticalError",
                    "error_details": str(e),
                    "successful_runs": 0,
                    "total_runs": runs
                }
                
                # Clear memory and continue
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
        
        # Summary statistics
        successful_counts = [count for count in passage_counts 
                           if count in results["latency_results"] 
                           and "avg_latency_ms" in results["latency_results"][count]]
        
        if successful_counts:
            results["summary"] = {
                "successful_passage_counts": successful_counts,
                "max_successful_count": max(successful_counts),
                "latency_range_ms": {
                    "min": min(results["latency_results"][count]["avg_latency_ms"] for count in successful_counts),
                    "max": max(results["latency_results"][count]["avg_latency_ms"] for count in successful_counts)
                }
            }
        
    except Exception as e:
        logger.error(f"Failed to initialize {model_name}: {e}")
        results["initialization_error"] = str(e)
    
    return results


def analyze_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze latency measurement results."""
    analysis = {
        "summary": {},
        "latency_analysis": {},
        "memory_analysis": {},
        "recommendations": {}
    }
    
    if "latency_results" not in results:
        return analysis
    
    successful_results = {count: data for count, data in results["latency_results"].items() 
                         if "avg_latency_ms" in data}
    
    if not successful_results:
        analysis["summary"]["status"] = "No successful measurements"
        return analysis
    
    # Extract data for analysis
    passage_counts = sorted(successful_results.keys())
    latencies = [successful_results[count]["avg_latency_ms"] for count in passage_counts]
    memory_usages = [results["memory_usage"].get(count, {}).get("avg_memory_mb", 0) for count in passage_counts]
    
    analysis["summary"] = {
        "successful_passage_counts": passage_counts,
        "max_tested_passages": max(passage_counts) if passage_counts else 0,
        "latency_range_ms": {
            "min": min(latencies),
            "max": max(latencies)
        },
        "total_runs_per_measurement": results.get("runs_per_measurement", 0)
    }
    
    # Latency analysis
    analysis["latency_analysis"] = {
        "latency_per_passage": {count: latencies[i] / count for i, count in enumerate(passage_counts)},
        "latency_scaling": {},
        "fastest_query_passages": passage_counts[np.argmin(latencies)],
        "slowest_query_passages": passage_counts[np.argmax(latencies)]
    }
    
    # Calculate latency scaling factors
    if len(passage_counts) > 1:
        base_latency = latencies[0]  # Latency for 1 passage
        scaling_factors = {}
        for i, count in enumerate(passage_counts):
            if count > 1:
                scaling_factors[count] = latencies[i] / base_latency
        analysis["latency_analysis"]["latency_scaling"] = scaling_factors
    
    # Memory analysis
    if memory_usages:
        analysis["memory_analysis"] = {
            "min_memory_mb": min(memory_usages),
            "max_memory_mb": max(memory_usages),
            "memory_per_passage": {count: memory_usages[i] / count for i, count in enumerate(passage_counts)}
        }
    
    # Recommendations
    recommendations = []
    
    # Latency efficiency
    if len(passage_counts) > 1:
        latency_per_passage = [latencies[i] / count for i, count in enumerate(passage_counts)]
        most_efficient_idx = np.argmin(latency_per_passage)
        most_efficient_count = passage_counts[most_efficient_idx]
        recommendations.append(f"Most efficient passage count: {most_efficient_count} "
                              f"({latency_per_passage[most_efficient_idx]:.2f}ms per passage)")
    
    # Memory efficiency
    if memory_usages:
        max_memory = max(memory_usages)
        max_memory_count = passage_counts[np.argmax(memory_usages)]
        recommendations.append(f"Peak memory usage: {max_memory:.1f}MB at {max_memory_count} passages")
    
    # Scaling behavior
    if "latency_scaling" in analysis["latency_analysis"] and analysis["latency_analysis"]["latency_scaling"]:
        max_scaling = max(analysis["latency_analysis"]["latency_scaling"].values())
        if max_scaling > 100:  # More than 100x scaling indicates potential inefficiency
            recommendations.append("High latency scaling detected - consider processing fewer passages per query")
    
    analysis["recommendations"]["suggestions"] = recommendations
    
    return analysis


def generate_latency_report(results: Dict[str, Any], analysis: Dict[str, Any], output_file: str):
    """Generate comprehensive latency measurement report."""
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_type": "Query Latency Measurement",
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
    print("QUERY LATENCY MEASUREMENT RESULTS")
    print("="*80)
    
    print(f"\nModel: {results.get('model_name', 'Unknown')}")
    print(f"Runs per measurement: {results.get('runs_per_measurement', 0)}")
    
    if "summary" in analysis:
        summary = analysis["summary"]
        print(f"Successful passage counts: {summary.get('successful_passage_counts', [])}")
        print(f"Maximum tested passages: {summary.get('max_tested_passages', 'N/A')}")
        latency_range = summary.get('latency_range_ms', {})
        print(f"Latency range: {latency_range.get('min', 0):.2f} - {latency_range.get('max', 0):.2f} ms")
    
    if "memory_analysis" in analysis:
        mem = analysis["memory_analysis"]
        print(f"\nMemory Analysis:")
        print(f"Memory usage range: {mem.get('min_memory_mb', 0):.1f} - {mem.get('max_memory_mb', 0):.1f} MB")
    
    if "latency_analysis" in analysis:
        lat = analysis["latency_analysis"]
        print(f"\nLatency Analysis:")
        print(f"Most efficient query size: {lat.get('fastest_query_passages', 'N/A')} passages")
        print(f"Slowest query size: {lat.get('slowest_query_passages', 'N/A')} passages")
    
    if "recommendations" in analysis and "suggestions" in analysis["recommendations"]:
        print(f"\nRecommendations:")
        for rec in analysis["recommendations"]["suggestions"]:
            print(f"  • {rec}")
    
    # Detailed results table
    print(f"\nDetailed Results:")
    print(f"{'Passages':<10} {'Avg Latency(ms)':<16} {'Std Dev(ms)':<12} {'Runs':<6} {'Memory(MB)':<12}")
    print("-" * 70)
    
    if "latency_results" in results:
        for passage_count in sorted(results["latency_results"].keys()):
            data = results["latency_results"][passage_count]
            if "avg_latency_ms" in data:
                memory_mb = results.get("memory_usage", {}).get(passage_count, {}).get("avg_memory_mb", 0)
                print(f"{passage_count:<10} {data.get('avg_latency_ms', 0):<16.2f} "
                      f"{data.get('std_latency_ms', 0):<12.2f} {data.get('successful_runs', 0):<6} "
                      f"{memory_mb:<12.1f}")
            else:
                error_type = data.get('error', 'Unknown')
                print(f"{passage_count:<10} {error_type:<16} {'N/A':<12} {data.get('successful_runs', 0):<6} {'N/A':<12}")
    
    print(f"\nFull report saved to: {output_file}")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Measure cross-encoder query latency")
    parser.add_argument("--runs", type=int, default=5,
                       help="Number of runs per passage count for averaging")
    parser.add_argument("--output", type=str, default="latency_results.json",
                       help="Output file for results")
    parser.add_argument("--model", choices=["bge", "minilm", "both"], default="both",
                       help="Model to test")
    
    args = parser.parse_args()
    
    logger.info("Starting query latency measurement")
    logger.info(f"Runs per measurement: {args.runs}")
    logger.info(f"Testing passage counts: [1, 2, 4, 8, 16, 32, 64, 128]")
    
    all_results = {}
    
    if args.model in ["bge", "both"]:
        logger.info("\n" + "="*50)
        logger.info("MEASURING BGE CROSS-ENCODER LATENCY")
        logger.info("="*50)
        
        bge_results = measure_query_latency(BGECrossEncoder, "BGE", args.runs)
        bge_analysis = analyze_results(bge_results)
        all_results["bge"] = {"results": bge_results, "analysis": bge_analysis}
    
    if args.model in ["minilm", "both"]:
        logger.info("\n" + "="*50)
        logger.info("MEASURING MINILM CROSS-ENCODER LATENCY")
        logger.info("="*50)
        
        minilm_results = measure_query_latency(MiniLMCrossEncoder, "MiniLM", args.runs)
        minilm_analysis = analyze_results(minilm_results)
        all_results["minilm"] = {"results": minilm_results, "analysis": minilm_analysis}
    
    # Generate combined report
    final_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_parameters": {
            "runs_per_measurement": args.runs,
            "passage_counts_tested": [1, 2, 4, 8, 16, 32, 64, 128]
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
        generate_latency_report(data["results"], data["analysis"], 
                              f"latency_{model_name}_results.json")
    
    # Print combined latency comparison if both models tested
    if len(all_results) > 1:
        print(f"\n{'='*20} LATENCY COMPARISON {'='*20}")
        print(f"{'Passages':<10} {'BGE (ms)':<12} {'MiniLM (ms)':<12} {'Ratio':<8}")
        print("-" * 50)
        
        # Get common passage counts
        if "bge" in all_results and "minilm" in all_results:
            bge_latencies = all_results["bge"]["results"]["latency_results"]
            minilm_latencies = all_results["minilm"]["results"]["latency_results"]
            
            common_counts = sorted(set(bge_latencies.keys()) & set(minilm_latencies.keys()))
            
            for count in common_counts:
                if ("avg_latency_ms" in bge_latencies[count] and 
                    "avg_latency_ms" in minilm_latencies[count]):
                    bge_lat = bge_latencies[count]["avg_latency_ms"]
                    minilm_lat = minilm_latencies[count]["avg_latency_ms"]
                    ratio = bge_lat / minilm_lat if minilm_lat > 0 else float('inf')
                    print(f"{count:<10} {bge_lat:<12.2f} {minilm_lat:<12.2f} {ratio:<8.2f}")


if __name__ == "__main__":
    main()