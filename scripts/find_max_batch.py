#!/usr/bin/env python3
"""
Simple script to find maximum batch sizes for your A100 80GB
"""

import os
import sys
import json
import time
import logging
from pathlib import Path

# Set up paths
project_root = Path(__file__).parent.parent
os.chdir(project_root)
sys.path.insert(0, str(project_root))

# Manual imports to avoid relative import issues
import torch
import numpy as np

# Import transformers components directly
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SimpleCrossEncoder:
    """Simplified cross-encoder for batch testing."""
    
    def __init__(self, model_name: str, device: str = "cuda:0"):
        self.model_name = model_name
        self.device = device
        
        logger.info(f"Loading {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        
        logger.info(f"Model loaded on {device}")
    
    def score_passages(self, query: str, passages: list, batch_size: int = 32) -> list:
        """Score query-passage pairs in batches."""
        all_scores = []
        
        for i in range(0, len(passages), batch_size):
            batch_passages = passages[i:i + batch_size]
            queries = [query] * len(batch_passages)
            
            # Tokenize
            features = self.tokenizer(
                queries, 
                batch_passages, 
                padding=True, 
                truncation=True, 
                return_tensors="pt",
                max_length=512
            )
            
            # Move to device
            features = {k: v.to(self.device) for k, v in features.items()}
            
            # Get scores
            with torch.no_grad():
                logits = self.model(**features).logits
                scores = logits.squeeze(-1)
                
                if scores.dim() == 0:
                    scores = scores.unsqueeze(0)
                
                batch_scores = scores.cpu().numpy().tolist()
                if not isinstance(batch_scores, list):
                    batch_scores = [batch_scores]
                
                all_scores.extend(batch_scores)
        
        return all_scores


def get_gpu_memory_mb():
    """Get GPU memory usage in MB."""
    if not torch.cuda.is_available():
        return 0, 0, 0
    
    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    total = torch.cuda.get_device_properties(0).total_memory / 1024**2
    
    return allocated, reserved, total


def clear_gpu_memory():
    """Clear GPU memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def generate_test_data(num_passages: int = 200):
    """Generate test data."""
    query = "What are the main factors contributing to climate change?"
    
    passages = [
        f"Climate change is caused by human activities that release greenhouse gases. "
        f"The primary sources include fossil fuel combustion, deforestation, and industrial processes. "
        f"This leads to global warming and environmental changes. Passage {i+1}."
        for i in range(num_passages)
    ]
    
    return query, passages


def find_max_batch_size(model, query: str, passages: list, max_test: int = 4096) -> int:
    """Find maximum batch size using binary search."""
    
    logger.info(f"Finding maximum batch size (testing up to {max_test})")
    
    low, high = 1, max_test
    max_successful = 1
    
    while low <= high:
        mid = (low + high) // 2
        
        try:
            clear_gpu_memory()
            
            # Test with smaller passage set first
            test_passages = passages[:min(50, len(passages))]
            
            logger.info(f"Testing batch size: {mid}")
            start_mem = get_gpu_memory_mb()[1]  # reserved memory
            
            _ = model.score_passages(query, test_passages, batch_size=mid)
            
            peak_mem = get_gpu_memory_mb()[1]
            memory_used = peak_mem - start_mem
            
            max_successful = mid
            low = mid + 1
            logger.info(f"✅ Batch {mid} OK - Memory: +{memory_used:.0f}MB (Peak: {peak_mem:.0f}MB)")
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                high = mid - 1
                logger.info(f"❌ Batch {mid} OOM")
                clear_gpu_memory()
            else:
                logger.error(f"Error at batch {mid}: {e}")
                high = mid - 1
        except Exception as e:
            logger.error(f"Unexpected error at batch {mid}: {e}")
            high = mid - 1
    
    return max_successful


def benchmark_batch_sizes(model, query: str, passages: list, batch_sizes: list) -> dict:
    """Benchmark different batch sizes."""
    
    results = {}
    
    for batch_size in batch_sizes:
        logger.info(f"Benchmarking batch size: {batch_size}")
        
        try:
            clear_gpu_memory()
            
            # Multiple trials
            times = []
            memory_peaks = []
            
            for trial in range(3):
                clear_gpu_memory()
                
                start_mem = get_gpu_memory_mb()[1]
                start_time = time.time()
                
                scores = model.score_passages(query, passages, batch_size=batch_size)
                
                torch.cuda.synchronize()
                end_time = time.time()
                
                peak_mem = get_gpu_memory_mb()[1]
                
                trial_time = end_time - start_time
                memory_used = peak_mem - start_mem
                throughput = len(passages) / trial_time
                
                times.append(trial_time)
                memory_peaks.append(peak_mem)
                
                logger.info(f"  Trial {trial+1}: {trial_time:.2f}s, {throughput:.1f} passages/s, Peak: {peak_mem:.0f}MB")
            
            # Calculate stats
            avg_time = np.mean(times)
            avg_throughput = len(passages) / avg_time
            avg_memory = np.mean(memory_peaks)
            
            results[batch_size] = {
                "avg_time": avg_time,
                "avg_throughput": avg_throughput,
                "avg_memory_mb": avg_memory,
                "max_memory_mb": max(memory_peaks),
                "success": True
            }
            
            logger.info(f"✅ Batch {batch_size}: {avg_throughput:.1f} passages/s, Memory: {avg_memory:.0f}MB")
            
        except Exception as e:
            logger.error(f"❌ Batch {batch_size} failed: {e}")
            results[batch_size] = {"success": False, "error": str(e)}
            clear_gpu_memory()
    
    return results


def main():
    logger.info("Starting comprehensive batch size optimization")
    
    # Model configurations
    models = {
        "MiniLM": "cross-encoder/ms-marco-MiniLM-L12-v2",
        "BGE": "BAAI/bge-reranker-v2-m3"
    }
    
    # Generate test data
    query, passages = generate_test_data(num_passages=200)
    logger.info(f"Generated test data: {len(passages)} passages")
    
    total_memory = get_gpu_memory_mb()[2]
    logger.info(f"GPU Total Memory: {total_memory:.0f}MB ({total_memory/1024:.1f}GB)")
    
    results = {}
    
    for model_name, model_path in models.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"Testing {model_name}")
        logger.info(f"{'='*60}")
        
        try:
            # Load model
            model = SimpleCrossEncoder(model_path)
            
            # Find maximum batch size
            max_batch = find_max_batch_size(model, query, passages, max_test=2048)
            logger.info(f"🏆 Maximum batch size for {model_name}: {max_batch}")
            
            # Test range of batch sizes including the maximum
            test_batches = [16, 32, 64, 128, 256, 512, 1024]
            if max_batch not in test_batches:
                test_batches.append(max_batch)
            
            # Only test feasible batch sizes
            test_batches = [b for b in sorted(test_batches) if b <= max_batch]
            
            logger.info(f"Testing batch sizes: {test_batches}")
            
            # Benchmark
            model_results = benchmark_batch_sizes(model, query, passages, test_batches)
            
            # Find best performing batch size
            best_throughput = 0
            best_batch = None
            
            for batch_size, data in model_results.items():
                if data.get("success") and data.get("avg_throughput", 0) > best_throughput:
                    best_throughput = data["avg_throughput"]
                    best_batch = batch_size
            
            results[model_name] = {
                "max_batch_size": max_batch,
                "best_batch_size": best_batch,
                "best_throughput": best_throughput,
                "detailed_results": model_results
            }
            
            logger.info(f"🎯 Best batch size for {model_name}: {best_batch} ({best_throughput:.1f} passages/s)")
            
            # Clean up
            del model
            clear_gpu_memory()
            
        except Exception as e:
            logger.error(f"Failed to test {model_name}: {e}")
            results[model_name] = {"error": str(e)}
    
    # Save results
    output_file = "max_batch_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print("\n" + "="*80)
    print("MAXIMUM BATCH SIZE RESULTS")
    print("="*80)
    print(f"GPU: A100 {total_memory/1024:.0f}GB")
    
    for model_name, data in results.items():
        if "error" not in data:
            print(f"\n🔸 {model_name}:")
            print(f"   Maximum batch size: {data['max_batch_size']}")
            print(f"   Best performance: {data['best_batch_size']} ({data['best_throughput']:.1f} passages/s)")
            
            # Show improvement vs default batch size 16
            if 16 in data["detailed_results"] and data["detailed_results"][16].get("success"):
                default_throughput = data["detailed_results"][16]["avg_throughput"]
                improvement = (data["best_throughput"] / default_throughput - 1) * 100
                print(f"   Improvement vs batch=16: +{improvement:.0f}%")
        else:
            print(f"\n❌ {model_name}: {data['error']}")
    
    print(f"\nDetailed results saved to: {output_file}")
    print("="*80)


if __name__ == "__main__":
    main()