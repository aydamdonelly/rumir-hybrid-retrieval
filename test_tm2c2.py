#!/usr/bin/env python3
"""
Quick test script for TM2C2 implementation.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_tm2c2_imports():
    """Test that TM2C2 classes can be imported successfully."""
    try:
        from src.retrieval import (
            BalancedTM2C2Retriever,
            SemanticHeavyTM2C2Retriever,
            BM25HeavyTM2C2Retriever
        )
        print("✅ TM2C2 imports successful")
        return True
    except ImportError as e:
        print(f"❌ TM2C2 import failed: {e}")
        return False

def test_retriever_registry():
    """Test that TM2C2 retrievers are registered."""
    try:
        from src.retrieval import retriever_registry
        
        tm2c2_methods = ["tm2c2_balanced", "tm2c2_bm25_heavy", "tm2c2_semantic_heavy"]
        registered_methods = list(retriever_registry._retrievers.keys())
        
        missing_methods = [m for m in tm2c2_methods if m not in registered_methods]
        
        if missing_methods:
            print(f"❌ Missing TM2C2 methods in registry: {missing_methods}")
            return False
        else:
            print("✅ All TM2C2 methods registered successfully")
            print(f"   Registered: {tm2c2_methods}")
            return True
            
    except Exception as e:
        print(f"❌ Registry test failed: {e}")
        return False

def test_boundary_script_exists():
    """Test that the boundary capture script exists."""
    script_path = Path("scripts/capture_score_boundaries.py")
    if script_path.exists():
        print("✅ Boundary capture script exists")
        return True
    else:
        print("❌ Boundary capture script missing")
        return False

def main():
    """Run all tests."""
    print("🔍 Testing TM2C2 Implementation")
    print("=" * 50)
    
    tests = [
        test_tm2c2_imports,
        test_retriever_registry,
        test_boundary_script_exists
    ]
    
    results = []
    for test in tests:
        result = test()
        results.append(result)
        print()
    
    if all(results):
        print("🎉 All tests passed! TM2C2 implementation is ready.")
        print("\n📋 Next steps:")
        print("1. Run: python scripts/capture_score_boundaries.py --dataset msmarco")
        print("2. Use TM2C2 methods in evaluation:")
        print("   python scripts/evaluate_retrieval.py --datasets your_dataset --retrievers tm2c2_balanced tm2c2_bm25_heavy tm2c2_semantic_heavy")
        return 0
    else:
        print("❌ Some tests failed. Check the errors above.")
        return 1

if __name__ == "__main__":
    exit(main())