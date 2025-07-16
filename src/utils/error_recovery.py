"""
Error Recovery Strategies
Implements specific recovery strategies for different error scenarios.
"""

import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional

from .error_handling import ErrorCategory, RUMIRError, register_recovery_strategy

logger = logging.getLogger(__name__)


@register_recovery_strategy(ErrorCategory.DATA_LOADING)
def recover_from_data_loading_error(error: RUMIRError) -> bool:
    """
    Attempt to recover from data loading errors.
    
    Args:
        error: The error that occurred
        
    Returns:
        True if recovery was successful, False otherwise
    """
    if not error.context:
        return False
    
    operation = error.context.operation
    parameters = error.context.parameters
    
    # Try alternative dataset splits
    if "load_dataset" in operation and "split" in parameters:
        logger.info("Attempting recovery by trying alternative dataset splits")
        return True  # Let the loader handle alternative splits
    
    # Try clearing cache for corrupted data
    if "cache" in operation.lower():
        logger.info("Attempting recovery by clearing cache")
        try:
            cache_dir = Path(parameters.get("cache_dir", "/tmp/rumir_cache"))
            if cache_dir.exists():
                import shutil
                shutil.rmtree(cache_dir)
                cache_dir.mkdir(parents=True, exist_ok=True)
                logger.info("Cache cleared successfully")
                return True
        except Exception as e:
            logger.warning(f"Failed to clear cache: {e}")
    
    return False


@register_recovery_strategy(ErrorCategory.NETWORK)
def recover_from_network_error(error: RUMIRError) -> bool:
    """
    Attempt to recover from network errors.
    
    Args:
        error: The error that occurred
        
    Returns:
        True if recovery was successful, False otherwise
    """
    if not error.context:
        return False
    
    # Wait and retry for network issues
    logger.info("Attempting recovery by waiting for network connection")
    time.sleep(5)  # Wait 5 seconds for network recovery
    
    # Check if we can reach the internet
    try:
        import urllib.request
        urllib.request.urlopen('https://www.google.com', timeout=10)
        logger.info("Network connection restored")
        return True
    except Exception:
        logger.warning("Network connection still unavailable")
        return False


@register_recovery_strategy(ErrorCategory.STORAGE)
def recover_from_storage_error(error: RUMIRError) -> bool:
    """
    Attempt to recover from storage errors.
    
    Args:
        error: The error that occurred
        
    Returns:
        True if recovery was successful, False otherwise
    """
    if not error.context:
        return False
    
    parameters = error.context.parameters
    
    # Try creating missing directories
    if "path" in parameters:
        try:
            path = Path(parameters["path"])
            if not path.exists():
                path.mkdir(parents=True, exist_ok=True)
                logger.info(f"Created missing directory: {path}")
                return True
        except Exception as e:
            logger.warning(f"Failed to create directory: {e}")
    
    # Try alternative storage locations
    if "temp" in parameters.get("path", "").lower():
        try:
            import tempfile
            temp_dir = Path(tempfile.gettempdir()) / "rumir_fallback"
            temp_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Using fallback temp directory: {temp_dir}")
            return True
        except Exception as e:
            logger.warning(f"Failed to create fallback temp directory: {e}")
    
    return False


@register_recovery_strategy(ErrorCategory.RESOURCE)
def recover_from_resource_error(error: RUMIRError) -> bool:
    """
    Attempt to recover from resource errors (memory, GPU, etc.).
    
    Args:
        error: The error that occurred
        
    Returns:
        True if recovery was successful, False otherwise
    """
    if not error.context:
        return False
    
    operation = error.context.operation
    
    # Try clearing GPU memory
    if "gpu" in operation.lower() or "cuda" in operation.lower():
        logger.info("Attempting recovery by clearing GPU memory")
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.info("GPU memory cleared")
                return True
        except ImportError:
            logger.warning("PyTorch not available for GPU memory clearing")
        except Exception as e:
            logger.warning(f"Failed to clear GPU memory: {e}")
    
    # Try garbage collection for memory issues
    if "memory" in operation.lower() or "out of memory" in str(error.original_error).lower():
        logger.info("Attempting recovery by forcing garbage collection")
        try:
            import gc
            gc.collect()
            logger.info("Garbage collection completed")
            return True
        except Exception as e:
            logger.warning(f"Garbage collection failed: {e}")
    
    return False


@register_recovery_strategy(ErrorCategory.EMBEDDING)
def recover_from_embedding_error(error: RUMIRError) -> bool:
    """
    Attempt to recover from embedding errors.
    
    Args:
        error: The error that occurred
        
    Returns:
        True if recovery was successful, False otherwise
    """
    if not error.context:
        return False
    
    operation = error.context.operation
    parameters = error.context.parameters
    
    # Try reducing batch size for memory issues
    if "batch" in operation.lower() and "batch_size" in parameters:
        current_batch_size = parameters.get("batch_size", 32)
        new_batch_size = max(1, current_batch_size // 2)
        
        if new_batch_size < current_batch_size:
            logger.info(f"Attempting recovery by reducing batch size from {current_batch_size} to {new_batch_size}")
            # This would need to be handled by the calling code
            return True
    
    # Try switching to CPU if GPU fails
    if "gpu" in operation.lower() or "cuda" in operation.lower():
        logger.info("Attempting recovery by switching to CPU")
        return True  # Let the caller handle device switching
    
    return False


@register_recovery_strategy(ErrorCategory.INDEXING)
def recover_from_indexing_error(error: RUMIRError) -> bool:
    """
    Attempt to recover from indexing errors.
    
    Args:
        error: The error that occurred
        
    Returns:
        True if recovery was successful, False otherwise
    """
    if not error.context:
        return False
    
    operation = error.context.operation
    parameters = error.context.parameters
    
    # Try clearing existing index
    if "index" in operation.lower() and "path" in parameters:
        try:
            index_path = Path(parameters["path"])
            if index_path.exists():
                if index_path.is_file():
                    index_path.unlink()
                else:
                    import shutil
                    shutil.rmtree(index_path)
                logger.info(f"Cleared existing index: {index_path}")
                return True
        except Exception as e:
            logger.warning(f"Failed to clear existing index: {e}")
    
    # Try reducing index parameters for memory issues
    if "memory" in str(error.original_error).lower() or "out of memory" in str(error.original_error).lower():
        logger.info("Attempting recovery by suggesting reduced index parameters")
        return True  # Let the caller handle parameter reduction
    
    return False


@register_recovery_strategy(ErrorCategory.VALIDATION)
def recover_from_validation_error(error: RUMIRError) -> bool:
    """
    Attempt to recover from validation errors.
    
    Args:
        error: The error that occurred
        
    Returns:
        True if recovery was successful, False otherwise
    """
    if not error.context:
        return False
    
    operation = error.context.operation
    
    # For validation errors, often we can continue with warnings
    if "validation" in operation.lower():
        logger.info("Continuing with validation warnings")
        return True
    
    # Try skipping strict validation
    if "strict" in operation.lower():
        logger.info("Attempting recovery by relaxing strict validation")
        return True
    
    return False


class ErrorRecoveryContext:
    """Context manager for operations with automatic error recovery"""
    
    def __init__(self, operation_name: str, 
                 component_name: str,
                 category: ErrorCategory,
                 recovery_attempts: int = 3,
                 recovery_delay: float = 1.0):
        self.operation_name = operation_name
        self.component_name = component_name
        self.category = category
        self.recovery_attempts = recovery_attempts
        self.recovery_delay = recovery_delay
        self.current_attempt = 0
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self.current_attempt += 1
            
            if self.current_attempt <= self.recovery_attempts:
                # Try recovery
                from .error_handling import global_recovery_manager, ErrorContext, RecoverableError
                
                context = ErrorContext(
                    operation=self.operation_name,
                    component=self.component_name,
                    parameters={},
                    timestamp=time.time(),
                    attempt=self.current_attempt,
                    max_attempts=self.recovery_attempts
                )
                
                error = RecoverableError(
                    str(exc_val),
                    self.category,
                    context,
                    exc_val
                )
                
                if global_recovery_manager.attempt_recovery(error):
                    logger.info(f"Recovery successful for {self.operation_name} (attempt {self.current_attempt})")
                    time.sleep(self.recovery_delay)
                    return True  # Suppress the exception and retry
                else:
                    logger.warning(f"Recovery failed for {self.operation_name} (attempt {self.current_attempt})")
            
            # If we get here, recovery failed or we're out of attempts
            logger.error(f"Operation {self.operation_name} failed after {self.current_attempt} attempts")
            return False  # Let the exception propagate
        
        return False


def with_recovery(operation_name: str, 
                 component_name: str,
                 category: ErrorCategory,
                 recovery_attempts: int = 3,
                 recovery_delay: float = 1.0):
    """
    Decorator to add automatic error recovery to functions.
    
    Args:
        operation_name: Name of the operation
        component_name: Name of the component
        category: Error category
        recovery_attempts: Number of recovery attempts
        recovery_delay: Delay between recovery attempts
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            for attempt in range(recovery_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt < recovery_attempts:
                        # Try recovery
                        from .error_handling import global_recovery_manager, ErrorContext, RecoverableError
                        
                        context = ErrorContext(
                            operation=operation_name,
                            component=component_name,
                            parameters={"args": str(args), "kwargs": str(kwargs)},
                            timestamp=time.time(),
                            attempt=attempt + 1,
                            max_attempts=recovery_attempts
                        )
                        
                        error = RecoverableError(
                            str(e),
                            category,
                            context,
                            e
                        )
                        
                        if global_recovery_manager.attempt_recovery(error):
                            logger.info(f"Recovery successful for {operation_name} (attempt {attempt + 1})")
                            time.sleep(recovery_delay)
                            continue
                        else:
                            logger.warning(f"Recovery failed for {operation_name} (attempt {attempt + 1})")
                    
                    # If we get here, recovery failed or we're out of attempts
                    raise e
            
            return None  # Should never reach here
        
        return wrapper
    return decorator