#!/usr/bin/env python3
"""
Simple import test for RUMIR project
Run this from the project root to test if imports work
"""

print("Testing basic imports...")

try:
    import sys
    print(f"✅ Python version: {sys.version}")
    
    # Test basic packages
    import numpy as np
    print("✅ numpy imported successfully")
    
    import pandas as pd
    print("✅ pandas imported successfully")
    
    import torch
    print("✅ torch imported successfully")
    
    from sentence_transformers import SentenceTransformer
    print("✅ sentence-transformers imported successfully")
    
    from beir.datasets.data_loader import GenericDataLoader
    print("✅ BEIR imported successfully")
    
    # Test project structure
    from pathlib import Path
    project_root = Path(__file__).parent
    print(f"✅ Project root: {project_root}")
    
    # Check if src directory exists
    src_dir = project_root / "src"
    if src_dir.exists():
        print("✅ src/ directory found")
    else:
        print("❌ src/ directory NOT found")
        
    # Check config
    config_file = src_dir / "config" / "settings.py"
    if config_file.exists():
        print("✅ config/settings.py found")
    else:
        print("❌ config/settings.py NOT found")
    
    # Test imports from src
    sys.path.insert(0, str(project_root))
    
    from src.config import ALL_DATASETS
    print(f"✅ Successfully imported ALL_DATASETS: {len(ALL_DATASETS)} datasets")
    
    from src.config import EMBEDDING_CONFIG
    print(f"✅ Successfully imported EMBEDDING_CONFIG: {EMBEDDING_CONFIG['model_name']}")
    
    print("\n🎉 All imports successful! Your setup is working correctly.")
    
except Exception as e:
    print(f"❌ Import failed: {e}")
    print(f"Error type: {type(e).__name__}")
    import traceback
    traceback.print_exc() 