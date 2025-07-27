#!/usr/bin/env python3
"""
Standalone test for MPS device fallback functionality in cross-encoders.
This script tests the device selection logic without requiring full RUMIR setup.
"""

import torch
import logging

# Set up basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def detect_best_device() -> str:
    """
    Detect the best available device in order of preference: CUDA -> MPS -> CPU.
    
    Returns:
        str: Best available device
    """
    # First try CUDA
    if torch.cuda.is_available():
        try:
            # Test if CUDA actually works
            test_tensor = torch.tensor([1.0])
            test_tensor = test_tensor.cuda()
            logger.info("CUDA detected and working")
            return "cuda"
        except Exception as e:
            logger.warning(f"CUDA detected but not working: {e}")
    
    # Then try MPS (Metal Performance Shaders for Apple Silicon)
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        try:
            # Test if MPS actually works
            test_tensor = torch.tensor([1.0])
            test_tensor = test_tensor.to('mps')
            logger.info("MPS detected and working")
            return "mps"
        except Exception as e:
            logger.warning(f"MPS detected but not working: {e}")
    
    # Fallback to CPU
    logger.info("Using CPU as fallback device")
    return "cpu"


def test_device_with_model(target_device: str) -> str:
    """
    Test if a device works with a simple PyTorch model.
    
    Args:
        target_device: Target device string
        
    Returns:
        str: Actual device used (may be different from target if fallback occurred)
    """
    try:
        # Create a simple model and tensor
        model = torch.nn.Linear(10, 1)
        test_input = torch.randn(1, 10)
        
        # Move to device
        model.to(target_device)
        test_input = test_input.to(target_device)
        
        # Test forward pass
        with torch.no_grad():
            output = model(test_input)
        
        logger.info(f"Successfully tested {target_device}")
        return target_device
        
    except Exception as e:
        logger.warning(f"Failed to use {target_device}: {e}")
        
        # Try fallback devices
        fallback_devices = []
        if target_device == "cuda":
            fallback_devices = ["mps", "cpu"]
        elif target_device == "mps":
            fallback_devices = ["cpu"]
        elif target_device != "cpu":
            fallback_devices = ["cpu"]
        
        for fallback_device in fallback_devices:
            try:
                if fallback_device == "mps" and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
                    continue
                    
                model.to(fallback_device)
                test_input = test_input.to(fallback_device)
                
                with torch.no_grad():
                    output = model(test_input)
                
                logger.warning(f"Falling back to {fallback_device} device")
                return fallback_device
                
            except Exception as fallback_e:
                logger.warning(f"Fallback to {fallback_device} also failed: {fallback_e}")
                continue
        
        # If all devices fail, force CPU as last resort
        logger.error("All device options failed, forcing CPU")
        return "cpu"


def main():
    """Test the device fallback functionality."""
    print("🔧 Testing MPS Device Fallback Functionality")
    print("=" * 50)
    
    # Test device availability
    print("\n📋 Device Availability:")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if hasattr(torch.backends, 'mps'):
        print(f"MPS available: {torch.backends.mps.is_available()}")
        print(f"MPS built: {torch.backends.mps.is_built()}")
    else:
        print("MPS not supported in this PyTorch version")
    
    print(f"PyTorch version: {torch.__version__}")
    
    # Test automatic device detection
    print("\n🔍 Testing Automatic Device Detection:")
    best_device = detect_best_device()
    print(f"Best device detected: {best_device}")
    
    # Test explicit device specifications with fallback
    print("\n🎯 Testing Device Fallback:")
    device_tests = ["cuda", "mps", "cpu"]
    
    for device in device_tests:
        print(f"\nTesting {device} device...")
        actual_device = test_device_with_model(device)
        if actual_device == device:
            print(f"✅ {device} worked successfully")
        else:
            print(f"⚠️  {device} fell back to {actual_device}")
    
    print("\n✅ MPS fallback testing completed!")


if __name__ == "__main__":
    main() 