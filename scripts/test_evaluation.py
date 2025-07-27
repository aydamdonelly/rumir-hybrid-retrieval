#!/usr/bin/env python3
"""
Test script for the RUMIR evaluation system.
Quick verification that all components work correctly.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import ALL_DATASETS
from src.evaluation import IRMetrics, CrossEncoderEvaluator, RUMIREvaluator
from src.retrieval import retriever_registry
from src.utils import setup_logging


def test_ir_metrics():
    """Test IR metrics computation."""
    print("Testing IR metrics...")
    
    # Mock data
    qrels = {
        "q1": {"doc1": 2, "doc2": 1},
        "q2": {"doc3": 1, "doc4": 2}
    }
    
    results = {
        "q1": [
            {"doc_id": "doc1", "score": 0.9},
            {"doc_id": "doc2", "score": 0.8},
            {"doc_id": "doc5", "score": 0.7}
        ],
        "q2": [
            {"doc_id": "doc4", "score": 0.95},
            {"doc_id": "doc3", "score": 0.85},
            {"doc_id": "doc6", "score": 0.75}
        ]
    }
    
    metrics = IRMetrics.compute_all_metrics(qrels, results, k_values=[1, 3, 5])
    
    print(f"✅ IR Metrics computed:")
    for metric, value in metrics.items():
        print(f"   {metric}: {value:.4f}")
    
    return True


def test_cross_encoders():
    """Test cross-encoder functionality."""
    print("\nTesting cross-encoders...")
    
    # Test with dummy data
    query = "test query"
    passages = ["This is a test passage.", "Another test passage."]
    
    try:
        # Test MiniLM (local)
        from src.evaluation.cross_encoders import MiniLMCrossEncoder
        minilm = MiniLMCrossEncoder()
        scores = minilm.score_passages(query, passages)
        print(f"✅ MiniLM scores: {scores}")
        
        # Test NVIDIA (will likely fail without proper API key, but should not crash)
        try:
            from src.evaluation.cross_encoders import NVIDIACrossEncoder
            nvidia = NVIDIACrossEncoder("dummy_key")
            # This will fail, but we just want to test instantiation
            print("✅ NVIDIA cross-encoder instantiated (API calls will fail with dummy key)")
        except Exception as e:
            print(f"⚠️  NVIDIA cross-encoder test skipped: {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ Cross-encoder test failed: {e}")
        return False


def test_retriever_registry():
    """Test the retriever registry system."""
    print("\nTesting retriever registry...")
    
    try:
        # List available retrievers
        retrievers = retriever_registry.list_retrievers()
        print(f"✅ Available retrievers: {len(retrievers)}")
        
        for retriever in retrievers:
            print(f"   - {retriever['name']}: {retriever['description']} ({retriever['category']})")
        
        # Test categories
        categories = retriever_registry.get_categories()
        print(f"✅ Categories: {categories}")
        
        return True
        
    except Exception as e:
        print(f"❌ Registry test failed: {e}")
        return False


def test_evaluator_setup():
    """Test evaluator setup without running full evaluation."""
    print("\nTesting evaluator setup...")
    
    # Find a dataset that exists
    test_datasets = []
    for dataset in ["trec-covid", "scidocs", "nfcorpus"]:
        if dataset in ALL_DATASETS:
            dataset_dir = Path("results") / dataset
            if dataset_dir.exists():
                test_datasets.append(dataset)
    
    if not test_datasets:
        print("⚠️  No processed datasets found, skipping evaluator test")
        print("   Run: python scripts/prepare_datasets.py --datasets trec-covid")
        return True
    
    try:
        # Test single dataset
        test_dataset = test_datasets[0]
        evaluator_single = RUMIREvaluator(
            dataset_names=test_dataset,
            retriever_names=["basic_bm25"],  # Just test one retriever
            nvidia_api_key=None,  # Skip NVIDIA for test
            use_cross_encoders=False  # Skip cross-encoders for speed
        )
        
        print(f"✅ Single dataset evaluator initialized for {test_dataset}")
        print(f"   Datasets: {evaluator_single.dataset_names}")
        print(f"   Retrievers: {evaluator_single.retriever_names}")
        
        # Test multi-dataset if we have multiple
        if len(test_datasets) > 1:
            evaluator_multi = RUMIREvaluator(
                dataset_names=test_datasets[:2],  # Use first 2 datasets
                retriever_names=["basic_bm25"],  # Just test one retriever
                nvidia_api_key=None,
                use_cross_encoders=False
            )
            
            print(f"✅ Multi-dataset evaluator initialized for {test_datasets[:2]}")
            print(f"   Datasets: {evaluator_multi.dataset_names}")
        
        return True
        
    except Exception as e:
        print(f"❌ Evaluator setup failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_cross_encoder_separation():
    """Test that cross-encoder scores are kept separate."""
    print("\nTesting cross-encoder score separation...")
    
    try:
        # Create mock results with cross-encoder scores
        results = {
            "q1": [
                {
                    "doc_id": "doc1", "text": "test document", "score": 0.9,
                    "nvidia_ce_score": 0.8, "minilm_ce_score": 0.7
                },
                {
                    "doc_id": "doc2", "text": "another document", "score": 0.8,
                    "nvidia_ce_score": 0.6, "minilm_ce_score": 0.9
                }
            ]
        }
        
        # Test cross-encoder evaluator
        ce_evaluator = CrossEncoderEvaluator(nvidia_api_key=None, use_nvidia=False, use_minilm=False)
        score_stats = ce_evaluator.compute_separate_scores(results)
        
        print(f"✅ Cross-encoder scores computed separately:")
        print(f"   NVIDIA stats available: {'nvidia' in score_stats}")
        print(f"   MiniLM stats available: {'minilm' in score_stats}")
        
        if 'nvidia' in score_stats and 'overall' in score_stats['nvidia']:
            nvidia_avg = score_stats['nvidia']['overall'].get('avg_score', 'N/A')
            print(f"   NVIDIA average: {nvidia_avg}")
        
        if 'minilm' in score_stats and 'overall' in score_stats['minilm']:
            minilm_avg = score_stats['minilm']['overall'].get('avg_score', 'N/A')
            print(f"   MiniLM average: {minilm_avg}")
        
        return True
        
    except Exception as e:
        print(f"❌ Cross-encoder separation test failed: {e}")
        return False


def test_cross_encoder_device_fallback():
    """Test cross-encoder device selection and fallback."""
    print("\n🔧 Testing Cross-Encoder Device Fallback")
    print("=" * 50)
    
    try:
        from src.evaluation.cross_encoders import MiniLMCrossEncoder
        import torch
        
        # Test auto device detection
        print("Testing automatic device detection...")
        encoder_auto = MiniLMCrossEncoder(device="auto")
        print(f"✅ Auto device selection: {encoder_auto.device}")
        
        # Test device fallback when explicitly specified
        device_tests = ["cuda", "mps", "cpu"]
        
        for device in device_tests:
            try:
                print(f"Testing explicit {device} device...")
                encoder = MiniLMCrossEncoder(device=device)
                print(f"✅ {device} device result: {encoder.device}")
                
                # Test a quick scoring to ensure the device actually works
                test_scores = encoder.score_passages("test query", ["test passage"])
                print(f"✅ {device} scoring test passed: {len(test_scores)} scores")
                
            except Exception as e:
                print(f"⚠️  {device} device test failed: {e}")
        
        # Test device availability detection
        print("\nDevice availability:")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if hasattr(torch.backends, 'mps'):
            print(f"MPS available: {torch.backends.mps.is_available()}")
        else:
            print("MPS not supported in this PyTorch version")
        
        print("✅ Device fallback testing completed")
        
    except Exception as e:
        print(f"❌ Device fallback test failed: {e}")
        return False
        
    return True


def main():
    """Run all tests."""
    setup_logging("INFO")
    
    print("🧪 RUMIR EVALUATION SYSTEM TEST")
    print("=" * 50)
    
    tests = [
        test_ir_metrics,
        test_cross_encoders,
        test_retriever_registry,
        test_cross_encoder_separation,
        test_evaluator_setup,
        test_cross_encoder_device_fallback
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} passed")
    
    if passed == total:
        print("🎉 All tests passed! Evaluation system is ready.")
        print("\nNext steps:")
        print("1. Make sure you have processed datasets:")
        print("   python scripts/prepare_datasets.py --datasets trec-covid scidocs")
        print("2. Build indices:")
        print("   python scripts/build_indices.py --dataset trec-covid --all-types")
        print("3. List available retrievers:")
        print("   python scripts/evaluate_retrieval.py --list-retrievers")
        print("4. Run single dataset evaluation:")
        print("   python scripts/evaluate_retrieval.py --datasets trec-covid --max-queries 50")
        print("5. Run multi-dataset evaluation:")
        print("   python scripts/evaluate_retrieval.py --datasets trec-covid scidocs --max-queries 25")
    else:
        print("⚠️  Some tests failed. Check the output above for details.")


if __name__ == "__main__":
    main() 