#!/usr/bin/env python3
"""
Extensive batch size testing to find absolute optimal configuration for A100 80GB.
Tests larger batch sizes and different workload scenarios.
"""

import os
import sys
import json
import time
import logging
import argparse
import subprocess
import gc
from typing import Dict, List, Tuple, Any
from pathlib import Path

# Ensure we're running from project root
if not Path("src/evaluation/cross_encoders.py").exists():
    print("Error: Please run this script from the project root directory")
    sys.exit(1)

os.chdir(Path(__file__).parent.parent)
sys.path.insert(0, ".")
sys.path.insert(0, "src")

try:
    import torch
    import psutil
    import numpy as np
    from evaluation.cross_encoders import BGECrossEncoder, MiniLMCrossEncoder
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_detailed_gpu_memory() -> Dict[str, float]:
    """Get detailed GPU memory usage in MB."""
    if not torch.cuda.is_available():
        return {"allocated": 0.0, "reserved": 0.0, "free": 0.0, "total": 0.0}
    
    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    total = torch.cuda.get_device_properties(0).total_memory / 1024**2
    free = total - reserved
    
    return {
        "allocated": allocated,
        "reserved": reserved,
        "free": free,
        "total": total,
        "utilization_percent": (reserved / total) * 100
    }


def clear_gpu_memory():
    """Aggressively clear GPU memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gc.collect()


def get_nvidia_smi_detailed() -> Dict[str, Any]:
    """Get detailed GPU stats from nvidia-smi."""
    try:
        result = subprocess.run([
            'nvidia-smi', 
            '--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw',
            '--format=csv,noheader,nounits'
        ], capture_output=True, text=True, timeout=10)
        
        if result.stdout.strip():
            parts = result.stdout.strip().split(',')
            return {
                "gpu_util": float(parts[0]),
                "mem_util": float(parts[1]), 
                "mem_used": float(parts[2]),
                "mem_total": float(parts[3]),
                "temperature": float(parts[4]),
                "power_draw": float(parts[5])
            }
    except Exception as e:
        logger.warning(f"Could not get nvidia-smi data: {e}")
    
    return {}


def generate_realistic_test_data(num_passages: int = 200, scenario: str = "mixed") -> Tuple[str, List[str]]:
    """Generate realistic test data for different scenarios."""
    
    queries = {
        "short": "climate change causes",
        "medium": "What are the main factors contributing to climate change and global warming?",
        "long": "Provide a comprehensive analysis of the primary anthropogenic and natural factors that contribute to climate change and global warming, including their relative impacts on atmospheric greenhouse gas concentrations and global temperature trends."
    }
    
    # Different passage types
    short_passages = [
        "CO2 emissions from fossil fuels cause climate change.",
        "Deforestation reduces carbon absorption capacity.",
        "Industrial processes release greenhouse gases.",
        "Transportation contributes to global emissions.",
        "Methane from agriculture affects climate."
    ]
    
    medium_passages = [
        "Climate change is primarily driven by human activities that increase greenhouse gas concentrations in the atmosphere. The burning of fossil fuels for energy production, transportation, and industrial processes releases carbon dioxide, methane, and other heat-trapping gases.",
        "Deforestation and land use changes contribute significantly to climate change by reducing the Earth's capacity to absorb carbon dioxide while simultaneously releasing stored carbon from vegetation and soils into the atmosphere.",
        "Industrial manufacturing processes and cement production release both carbon dioxide from energy consumption and process-related emissions from chemical reactions, contributing substantially to global greenhouse gas inventories.",
        "The transportation sector, including automobiles, trucks, ships, and aircraft, accounts for approximately 14% of global greenhouse gas emissions through the combustion of petroleum-based fuels.",
        "Agricultural practices, particularly livestock farming, produce methane emissions through ruminant digestion and rice cultivation, while fertilizer use releases nitrous oxide into the atmosphere."
    ]
    
    long_passages = [
        "Climate change represents one of the most significant environmental challenges of the 21st century, driven primarily by anthropogenic activities that have fundamentally altered the composition of Earth's atmosphere. The combustion of fossil fuels including coal, oil, and natural gas for electricity generation, heating, transportation, and industrial processes has led to unprecedented increases in atmospheric carbon dioxide concentrations, rising from pre-industrial levels of approximately 280 parts per million to current levels exceeding 420 parts per million. This dramatic increase in greenhouse gas concentrations enhances the natural greenhouse effect, trapping additional heat in the Earth's atmosphere and leading to global temperature increases, altered precipitation patterns, rising sea levels, and increasingly frequent extreme weather events.",
        "Deforestation and land use change constitute the second-largest source of carbon dioxide emissions globally, accounting for approximately 11% of total greenhouse gas emissions. When forests are cleared for agriculture, urban development, or logging, the carbon stored in trees and soil is released to the atmosphere, while the land's capacity to sequester carbon dioxide from the atmosphere is permanently reduced. Tropical deforestation is particularly concerning due to the high carbon density of tropical forests and their critical role in regulating regional and global climate patterns through evapotranspiration and albedo effects.",
        "Industrial processes and manufacturing activities contribute to climate change through both direct emissions from fossil fuel combustion and process-related emissions from chemical reactions. Cement production, steel manufacturing, and petrochemical processing release significant quantities of carbon dioxide, while refrigeration and air conditioning systems leak hydrofluorocarbons (HFCs) and other synthetic greenhouse gases with extremely high global warming potentials. The industrial sector's emissions have grown rapidly in developing countries as global manufacturing has shifted to regions with lower labor costs and less stringent environmental regulations."
    ]
    
    # Select passages based on scenario
    if scenario == "short":
        base_passages = short_passages
        query = queries["short"]
    elif scenario == "long":
        base_passages = long_passages  
        query = queries["long"]
    elif scenario == "mixed":
        base_passages = short_passages + medium_passages + long_passages
        query = queries["medium"]
    else:
        base_passages = medium_passages
        query = queries["medium"]
    
    # Generate required number of passages
    passages = []
    for i in range(num_passages):
        base_idx = i % len(base_passages)
        passage = base_passages[base_idx]
        
        # Add slight variations
        if i % 5 == 0:
            passage += " This illustrates the complex nature of environmental systems."
        elif i % 5 == 1:
            passage += " Research continues to reveal new aspects of these challenges."
        elif i % 5 == 2:
            passage += " The implications for future generations are significant."
        
        passages.append(passage)
    
    return query, passages


def test_memory_limits(model, query: str, passages: List[str], max_batch_size: int = 2048) -> int:
    """Find the maximum batch size before OOM."""
    
    logger.info("Testing memory limits to find maximum batch size...")
    
    # Binary search for max batch size
    low, high = 1, max_batch_size
    max_successful_batch = 1
    
    while low <= high:
        mid = (low + high) // 2
        
        try:
            clear_gpu_memory()
            logger.info(f"Testing batch size: {mid}")
            
            # Try a small subset first
            test_passages = passages[:min(50, len(passages))]
            _ = model.score_passages(query, test_passages, batch_size=mid)
            
            max_successful_batch = mid
            low = mid + 1
            logger.info(f"✅ Batch size {mid} successful")
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                high = mid - 1
                logger.info(f"❌ Batch size {mid} failed (OOM)")
                clear_gpu_memory()
            else:
                logger.error(f"Unexpected error at batch size {mid}: {e}")
                break
        except Exception as e:
            logger.error(f"Unexpected error at batch size {mid}: {e}")
            break
    
    logger.info(f"Maximum batch size found: {max_successful_batch}")
    return max_successful_batch


def comprehensive_benchmark(model_class, model_name: str, test_scenarios: Dict[str, Any]) -> Dict[str, Any]:
    """Run comprehensive benchmarks across different scenarios."""
    
    logger.info(f"Starting comprehensive benchmark for {model_name}")
    
    try:
        # Initialize model
        model = model_class()
        logger.info(f"Model loaded on device: {model.device}")
        
        results = {}
        
        # Test each scenario
        for scenario_name, scenario_config in test_scenarios.items():
            logger.info(f"\n=== Testing scenario: {scenario_name} ===")
            
            # Generate test data for this scenario
            query, passages = generate_realistic_test_data(
                num_passages=scenario_config["num_passages"],
                scenario=scenario_config["passage_type"]
            )
            
            logger.info(f"Generated {len(passages)} passages for scenario '{scenario_name}'")
            
            # Find memory limits if requested
            if scenario_config.get("find_max_batch", False):
                max_batch = test_memory_limits(model, query, passages)
                scenario_config["batch_sizes"].append(max_batch)
                scenario_config["batch_sizes"] = sorted(list(set(scenario_config["batch_sizes"])))
            
            scenario_results = {}
            
            # Test each batch size
            for batch_size in scenario_config["batch_sizes"]:
                logger.info(f"Testing batch size {batch_size} for scenario '{scenario_name}'")
                
                try:
                    # Reset timing stats
                    if hasattr(model, 'reset_timing_stats'):
                        model.reset_timing_stats()
                    
                    # Warmup
                    try:
                        clear_gpu_memory()
                        _ = model.score_passages(query, passages[:min(20, len(passages))], batch_size=batch_size)
                        clear_gpu_memory()
                    except Exception as e:
                        logger.warning(f"Warmup failed: {e}")
                    
                    # Multiple trials
                    trial_results = []
                    
                    for trial in range(scenario_config["num_trials"]):
                        clear_gpu_memory()
                        
                        # Record initial state
                        initial_memory = get_detailed_gpu_memory()
                        initial_nvidia = get_nvidia_smi_detailed()
                        
                        # Run benchmark
                        start_time = time.time()
                        
                        scores = model.score_passages(query, passages, batch_size=batch_size)
                        
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        
                        end_time = time.time()
                        
                        # Record final state
                        final_memory = get_detailed_gpu_memory()
                        final_nvidia = get_nvidia_smi_detailed()
                        
                        trial_time = end_time - start_time
                        memory_used = final_memory["allocated"] - initial_memory["allocated"]
                        memory_peak = final_memory["reserved"]
                        
                        trial_results.append({
                            "time": trial_time,
                            "memory_used_mb": memory_used,
                            "memory_peak_mb": memory_peak,
                            "memory_utilization": final_memory["utilization_percent"],
                            "gpu_util": final_nvidia.get("gpu_util", 0),
                            "temperature": final_nvidia.get("temperature", 0),
                            "power_draw": final_nvidia.get("power_draw", 0),
                            "throughput": len(passages) / trial_time
                        })
                        
                        logger.info(f"Trial {trial + 1}: {trial_time:.2f}s, "
                                  f"{len(passages) / trial_time:.1f} passages/s, "
                                  f"Memory: {memory_peak:.1f}MB ({final_memory['utilization_percent']:.1f}%)")
                    
                    # Calculate statistics
                    if trial_results:
                        times = [r["time"] for r in trial_results]
                        throughputs = [r["throughput"] for r in trial_results]
                        memory_peaks = [r["memory_peak_mb"] for r in trial_results]
                        
                        scenario_results[batch_size] = {
                            "avg_time": np.mean(times),
                            "std_time": np.std(times),
                            "min_time": np.min(times),
                            "max_time": np.max(times),
                            "avg_throughput": np.mean(throughputs),
                            "max_throughput": np.max(throughputs),
                            "avg_memory_peak_mb": np.mean(memory_peaks),
                            "max_memory_peak_mb": np.max(memory_peaks),
                            "avg_gpu_util": np.mean([r["gpu_util"] for r in trial_results]),
                            "avg_temperature": np.mean([r["temperature"] for r in trial_results]),
                            "avg_power_draw": np.mean([r["power_draw"] for r in trial_results]),
                            "num_passages": len(passages),
                            "success": True,
                            "trials": trial_results
                        }
                        
                        logger.info(f"✅ Batch {batch_size}: {np.mean(throughputs):.1f} passages/s, "
                                  f"Memory: {np.mean(memory_peaks):.1f}MB")
                    
                except Exception as e:
                    logger.error(f"❌ Batch size {batch_size} failed: {e}")
                    scenario_results[batch_size] = {
                        "success": False,
                        "error": str(e)
                    }
                    clear_gpu_memory()
            
            results[scenario_name] = scenario_results
        
        return results
        
    except Exception as e:
        logger.error(f"Failed to benchmark {model_name}: {e}")
        return {"error": str(e)}


def find_absolute_best(results: Dict[str, Any]) -> Dict[str, Any]:
    """Find the absolute best configuration across all scenarios."""
    
    best_configs = {}
    
    for scenario_name, scenario_results in results.items():
        if "error" in scenario_results:
            continue
        
        best_throughput = 0
        best_config = None
        
        for batch_size, data in scenario_results.items():
            if isinstance(data, dict) and data.get("success", False):
                throughput = data.get("avg_throughput", 0)
                memory_percent = data.get("avg_memory_peak_mb", 0) / 81920 * 100  # A100 80GB = 81920MB
                
                # Consider both throughput and memory efficiency
                # Prefer configs that use <80% memory but maximize throughput
                if memory_percent < 80 and throughput > best_throughput:
                    best_throughput = throughput
                    best_config = {
                        "batch_size": batch_size,
                        "throughput": throughput,
                        "memory_percent": memory_percent,
                        "efficiency_score": throughput / batch_size,  # throughput per batch unit
                        "scenario": scenario_name
                    }
        
        if best_config:
            best_configs[scenario_name] = best_config
    
    # Find overall best
    overall_best = None
    max_score = 0
    
    for scenario, config in best_configs.items():
        # Score = throughput * (1 - memory_penalty)
        memory_penalty = max(0, (config["memory_percent"] - 70) / 30)  # Penalty above 70%
        score = config["throughput"] * (1 - memory_penalty)
        
        if score > max_score:
            max_score = score
            overall_best = config
    
    return {
        "by_scenario": best_configs,
        "overall_best": overall_best
    }


def generate_comprehensive_report(bge_results: Dict, minilm_results: Dict, output_file: str):
    """Generate a comprehensive performance report."""
    
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "system_info": {
            "gpu_memory_total_gb": get_detailed_gpu_memory()["total"] / 1024,
            "nvidia_smi": get_nvidia_smi_detailed(),
            "cuda_version": torch.version.cuda,
            "pytorch_version": torch.__version__
        },
        "test_results": {
            "bge": bge_results,
            "minilm": minilm_results
        }
    }
    
    # Find best configurations
    bge_best = find_absolute_best(bge_results) if bge_results and "error" not in bge_results else {}
    minilm_best = find_absolute_best(minilm_results) if minilm_results and "error" not in minilm_results else {}
    
    report["recommendations"] = {
        "bge": bge_best,
        "minilm": minilm_best
    }
    
    # Save report
    with open(output_file, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "="*100)
    print("COMPREHENSIVE BATCH SIZE OPTIMIZATION RESULTS")
    print("="*100)
    
    print(f"\nSystem: A100 {report['system_info']['gpu_memory_total_gb']:.0f}GB")
    
    # BGE Results
    print(f"\n🔵 BGE Cross-Encoder Results:")
    if bge_best.get("overall_best"):
        best = bge_best["overall_best"]
        print(f"  🏆 Best Configuration:")
        print(f"     Batch Size: {best['batch_size']}")
        print(f"     Throughput: {best['throughput']:.1f} passages/sec")
        print(f"     Memory Usage: {best['memory_percent']:.1f}%")
        print(f"     Best Scenario: {best['scenario']}")
    
    # MiniLM Results  
    print(f"\n🟢 MiniLM Cross-Encoder Results:")
    if minilm_best.get("overall_best"):
        best = minilm_best["overall_best"]
        print(f"  🏆 Best Configuration:")
        print(f"     Batch Size: {best['batch_size']}")  
        print(f"     Throughput: {best['throughput']:.1f} passages/sec")
        print(f"     Memory Usage: {best['memory_percent']:.1f}%")
        print(f"     Best Scenario: {best['scenario']}")
    
    # Detailed comparison table
    print(f"\n📊 Performance Summary:")
    print(f"{'Model':<10} {'Scenario':<15} {'Batch':<8} {'Throughput':<15} {'Memory%':<10} {'Efficiency':<12}")
    print("-" * 85)
    
    for model_name, results, best_configs in [("BGE", bge_results, bge_best), ("MiniLM", minilm_results, minilm_best)]:
        if results and "error" not in results:
            for scenario_name, scenario_data in results.items():
                if isinstance(scenario_data, dict):
                    for batch_size, data in scenario_data.items():
                        if isinstance(data, dict) and data.get("success"):
                            throughput = data.get("avg_throughput", 0)
                            memory_mb = data.get("avg_memory_peak_mb", 0)
                            memory_pct = memory_mb / 81920 * 100
                            efficiency = throughput / batch_size
                            
                            marker = "🏆" if (best_configs.get("overall_best", {}).get("batch_size") == batch_size and 
                                           best_configs.get("overall_best", {}).get("scenario") == scenario_name) else "  "
                            
                            print(f"{marker} {model_name:<8} {scenario_name:<15} {batch_size:<8} {throughput:<15.1f} {memory_pct:<10.1f} {efficiency:<12.2f}")
    
    print(f"\n📁 Full report saved to: {output_file}")
    print("="*100)


def main():
    parser = argparse.ArgumentParser(description="Comprehensive batch size optimization")
    parser.add_argument("--models", nargs="+", choices=["bge", "minilm", "both"],
                       default=["both"], help="Models to benchmark")
    parser.add_argument("--output", type=str, default="comprehensive_batch_results.json",
                       help="Output file for results")
    parser.add_argument("--quick", action="store_true", 
                       help="Run quick test with fewer scenarios")
    
    args = parser.parse_args()
    
    # Define test scenarios
    if args.quick:
        test_scenarios = {
            "realistic": {
                "num_passages": 200,
                "passage_type": "mixed",
                "batch_sizes": [32, 64, 128, 256, 512, 1024],
                "num_trials": 3,
                "find_max_batch": True
            }
        }
    else:
        test_scenarios = {
            "small_workload": {
                "num_passages": 100,
                "passage_type": "short", 
                "batch_sizes": [16, 32, 64, 128, 256, 512, 1024],
                "num_trials": 5,
                "find_max_batch": False
            },
            "typical_workload": {
                "num_passages": 200,
                "passage_type": "mixed",
                "batch_sizes": [32, 64, 128, 256, 512, 1024, 2048],
                "num_trials": 5,
                "find_max_batch": True
            },
            "large_workload": {
                "num_passages": 500,
                "passage_type": "long",
                "batch_sizes": [64, 128, 256, 512, 1024],
                "num_trials": 3,
                "find_max_batch": True
            }
        }
    
    logger.info("Starting comprehensive batch size optimization")
    logger.info(f"Test scenarios: {list(test_scenarios.keys())}")
    
    bge_results = {}
    minilm_results = {}
    
    if "bge" in args.models or "both" in args.models:
        logger.info("🔵 Starting BGE Cross-Encoder comprehensive benchmark...")
        bge_results = comprehensive_benchmark(BGECrossEncoder, "BGE", test_scenarios)
    
    if "minilm" in args.models or "both" in args.models:
        logger.info("🟢 Starting MiniLM Cross-Encoder comprehensive benchmark...")
        minilm_results = comprehensive_benchmark(MiniLMCrossEncoder, "MiniLM", test_scenarios)
    
    # Generate comprehensive report
    generate_comprehensive_report(bge_results, minilm_results, args.output)


if __name__ == "__main__":
    main()