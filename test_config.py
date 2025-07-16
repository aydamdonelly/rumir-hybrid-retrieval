"""
Test script for unified configuration system.
Tests configuration loading, validation, and backward compatibility.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_config_loading():
    """Test basic configuration loading"""
    print("Testing configuration loading...")
    
    try:
        from src.config import get_config, config
        
        # Test loading
        loaded_config = get_config()
        print(f"✅ Configuration loaded successfully")
        print(f"  Project: {loaded_config.project.get('name', 'Unknown')}")
        print(f"  Environment: {loaded_config._raw_config.get('environment', 'auto-detected')}")
        print(f"  Project root: {loaded_config.directories.project_root}")
        
        # Test accessing specific sections
        print(f"  Chunking strategy: {loaded_config.chunking.strategy}")
        print(f"  Embedding model: {loaded_config.embeddings.model.get('name', 'Unknown')}")
        print(f"  Default top-k: {loaded_config.retrieval.default_top_k}")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration loading failed: {e}")
        return False

def test_backward_compatibility():
    """Test backward compatibility with old config imports"""
    print("\nTesting backward compatibility...")
    
    try:
        from src.config import (
            PROJECT_ROOT, DATASETS_DIR, EMBEDDINGS_DIR, RESULTS_DIR,
            ALL_DATASETS, CHUNKING_CONFIG, EMBEDDING_CONFIG, 
            INDEXING_CONFIG, RETRIEVAL_CONFIG
        )
        
        print(f"✅ Legacy imports work")
        print(f"  PROJECT_ROOT: {PROJECT_ROOT}")
        print(f"  DATASETS_DIR: {DATASETS_DIR}")
        print(f"  Available datasets: {len(ALL_DATASETS)}")
        print(f"  Chunking chunk_size: {CHUNKING_CONFIG.get('chunk_size', 'Unknown')}")
        print(f"  Embedding model: {EMBEDDING_CONFIG.get('model_name', 'Unknown')}")
        print(f"  Retrieval default_top_k: {RETRIEVAL_CONFIG.get('default_top_k', 'Unknown')}")
        
        return True
        
    except Exception as e:
        print(f"❌ Backward compatibility failed: {e}")
        return False

def test_environment_detection():
    """Test environment detection and overrides"""
    print("\nTesting environment detection...")
    
    try:
        from src.config import get_environment
        
        env = get_environment()
        print(f"✅ Environment detected: {env}")
        
        # Test different environment scenarios
        import os
        
        # Test local environment (default)
        if not os.getenv("KUBERNETES_SERVICE_HOST") and not os.getenv("PRODUCTION"):
            print("  Running in local development environment")
        
        return True
        
    except Exception as e:
        print(f"❌ Environment detection failed: {e}")
        return False

def test_directory_creation():
    """Test that directories are created properly"""
    print("\nTesting directory creation...")
    
    try:
        from src.config import (
            DATASETS_DIR, EMBEDDINGS_DIR, RESULTS_DIR, 
            CACHE_DIR, TEMP_DIR
        )
        
        directories = [DATASETS_DIR, EMBEDDINGS_DIR, RESULTS_DIR, CACHE_DIR, TEMP_DIR]
        
        for directory in directories:
            if directory.exists():
                print(f"✅ Directory exists: {directory}")
            else:
                print(f"❌ Directory missing: {directory}")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ Directory creation test failed: {e}")
        return False

def test_config_structure():
    """Test configuration structure and access patterns"""
    print("\nTesting configuration structure...")
    
    try:
        from src.config import get_config
        
        config = get_config()
        
        # Test accessing nested configuration
        tests = [
            ("project.name", lambda: config.project.get("name")),
            ("chunking.chunk_size", lambda: config.chunking.chunk_size),
            ("embeddings.batch_size", lambda: config.embeddings.batch_size),
            ("indexing.bm25.use_tantivy", lambda: config.indexing.bm25.get("use_tantivy")),
            ("retrieval.default_top_k", lambda: config.retrieval.default_top_k),
            ("retrieval.fusion.rrf.alpha", lambda: config.retrieval.fusion.get("rrf", {}).get("alpha")),
        ]
        
        for test_name, test_func in tests:
            try:
                value = test_func()
                print(f"✅ {test_name}: {value}")
            except Exception as e:
                print(f"❌ {test_name}: Failed - {e}")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration structure test failed: {e}")
        return False

def test_config_validation():
    """Test configuration validation"""
    print("\nTesting configuration validation...")
    
    try:
        from src.config import get_config
        
        config = get_config()
        
        # Test required fields
        required_tests = [
            ("project_root exists", lambda: config.directories.project_root.exists()),
            ("chunk_size > 0", lambda: config.chunking.chunk_size > 0),
            ("batch_size > 0", lambda: config.embeddings.batch_size > 0),
            ("default_top_k > 0", lambda: config.retrieval.default_top_k > 0),
        ]
        
        for test_name, test_func in required_tests:
            try:
                result = test_func()
                if result:
                    print(f"✅ {test_name}: {result}")
                else:
                    print(f"❌ {test_name}: Failed validation")
                    return False
            except Exception as e:
                print(f"❌ {test_name}: Exception - {e}")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration validation failed: {e}")
        return False

def main():
    """Run all configuration tests"""
    print("TESTING UNIFIED CONFIGURATION SYSTEM")
    print("=" * 50)
    
    tests = [
        test_config_loading,
        test_backward_compatibility,
        test_environment_detection,
        test_directory_creation,
        test_config_structure,
        test_config_validation
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} crashed: {e}")
            failed += 1
    
    print("\n" + "=" * 50)
    print("CONFIGURATION TEST SUMMARY")
    print("=" * 50)
    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    
    if failed == 0:
        print("\n🎉 ALL CONFIGURATION TESTS PASSED!")
        print("The unified configuration system is working correctly.")
    else:
        print(f"\n⚠️  {failed} tests failed. Please review the errors above.")
    
    return failed == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)