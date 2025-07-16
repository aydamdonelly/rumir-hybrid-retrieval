"""
Shared Retry Utilities for Robust Database Operations
Eliminates duplicate retry logic across indexing modules.
"""

import time
import logging
from typing import Any, Callable, Optional, Dict, List, Union
from functools import wraps
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RetryConfig:
    """Configuration for retry behavior"""
    max_retries: int = 3
    retry_delay: float = 1.0
    exponential_backoff: bool = False
    backoff_multiplier: float = 2.0
    max_delay: float = 60.0
    jitter: bool = True


class RetryableError(Exception):
    """Base exception for retryable errors"""
    pass


class RetryExhaustedError(Exception):
    """Raised when all retry attempts are exhausted"""
    def __init__(self, operation: str, attempts: int, last_error: Exception):
        self.operation = operation
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(f"Operation '{operation}' failed after {attempts} attempts. Last error: {last_error}")


class RetryContext:
    """Context manager for retry operations with cleanup support"""
    
    def __init__(self, 
                 operation_name: str,
                 config: RetryConfig,
                 cleanup_func: Optional[Callable] = None,
                 success_message: Optional[str] = None,
                 failure_message: Optional[str] = None):
        """
        Initialize retry context.
        
        Args:
            operation_name: Name of the operation being retried
            config: Retry configuration
            cleanup_func: Optional cleanup function called between retries
            success_message: Optional success message template
            failure_message: Optional failure message template
        """
        self.operation_name = operation_name
        self.config = config
        self.cleanup_func = cleanup_func
        self.success_message = success_message
        self.failure_message = failure_message
        self.attempt = 0
        self.last_error = None
        
    def __enter__(self):
        self.attempt += 1
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            # Success
            if self.success_message:
                logger.info(self.success_message.format(
                    operation=self.operation_name,
                    attempt=self.attempt,
                    max_retries=self.config.max_retries
                ))
            return True
        
        # Failure occurred
        self.last_error = exc_val
        
        if self.attempt >= self.config.max_retries:
            # Final attempt failed
            if self.failure_message:
                logger.error(self.failure_message.format(
                    operation=self.operation_name,
                    attempts=self.attempt,
                    max_retries=self.config.max_retries,
                    error=exc_val
                ))
            
            # Raise the final error
            raise RetryExhaustedError(self.operation_name, self.attempt, exc_val)
        else:
            # Retry attempt failed, but we have more attempts
            logger.warning(f"{self.operation_name} attempt {self.attempt}/{self.config.max_retries} failed: {exc_val}")
            
            # Perform cleanup if provided
            if self.cleanup_func:
                try:
                    self.cleanup_func()
                except Exception as cleanup_error:
                    logger.warning(f"Cleanup failed: {cleanup_error}")
            
            # Calculate delay
            delay = self._calculate_delay()
            if delay > 0:
                logger.info(f"Retrying {self.operation_name} in {delay:.2f}s...")
                time.sleep(delay)
            
            # Suppress the exception to continue retrying
            return True
    
    def _calculate_delay(self) -> float:
        """Calculate delay for next retry attempt"""
        if self.config.retry_delay <= 0:
            return 0.0
        
        delay = self.config.retry_delay
        
        if self.config.exponential_backoff:
            # Exponential backoff: delay = base_delay * (multiplier ^ attempt)
            delay = self.config.retry_delay * (self.config.backoff_multiplier ** (self.attempt - 1))
            delay = min(delay, self.config.max_delay)
        
        if self.config.jitter:
            # Add jitter to prevent thundering herd
            import random
            jitter_factor = random.uniform(0.5, 1.5)
            delay *= jitter_factor
        
        return delay


def retry_operation(operation_name: str,
                   config: RetryConfig,
                   cleanup_func: Optional[Callable] = None,
                   success_message: Optional[str] = None,
                   failure_message: Optional[str] = None):
    """
    Decorator for retrying operations with cleanup support.
    
    Args:
        operation_name: Name of the operation
        config: Retry configuration
        cleanup_func: Optional cleanup function called between retries
        success_message: Optional success message template
        failure_message: Optional failure message template
        
    Returns:
        Decorated function with retry logic
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(1, config.max_retries + 1):
                try:
                    result = func(*args, **kwargs)
                    
                    # Success
                    if success_message:
                        logger.info(success_message.format(
                            operation=operation_name,
                            attempt=attempt,
                            max_retries=config.max_retries
                        ))
                    
                    return result
                    
                except Exception as e:
                    if attempt >= config.max_retries:
                        # Final attempt failed
                        if failure_message:
                            logger.error(failure_message.format(
                                operation=operation_name,
                                attempts=attempt,
                                max_retries=config.max_retries,
                                error=e
                            ))
                        raise RetryExhaustedError(operation_name, attempt, e)
                    else:
                        # Retry attempt failed
                        logger.warning(f"{operation_name} attempt {attempt}/{config.max_retries} failed: {e}")
                        
                        # Perform cleanup if provided
                        if cleanup_func:
                            try:
                                cleanup_func()
                            except Exception as cleanup_error:
                                logger.warning(f"Cleanup failed: {cleanup_error}")
                        
                        # Calculate and apply delay
                        delay = config.retry_delay
                        if config.exponential_backoff:
                            delay = config.retry_delay * (config.backoff_multiplier ** (attempt - 1))
                            delay = min(delay, config.max_delay)
                        
                        if config.jitter:
                            import random
                            jitter_factor = random.uniform(0.5, 1.5)
                            delay *= jitter_factor
                        
                        if delay > 0:
                            logger.info(f"Retrying {operation_name} in {delay:.2f}s...")
                            time.sleep(delay)
        
        return wrapper
    return decorator


class LanceDBRetryHelper:
    """Helper class for LanceDB-specific retry operations"""
    
    def __init__(self, db, config: RetryConfig):
        """
        Initialize LanceDB retry helper.
        
        Args:
            db: LanceDB connection
            config: Retry configuration
        """
        self.db = db
        self.config = config
        
    def _refresh_connection(self):
        """Refresh LanceDB connection"""
        try:
            import lancedb
            # Reconnect using the same URI
            if hasattr(self.db, 'uri'):
                self.db = lancedb.connect(self.db.uri)
            else:
                # Fallback - try to reconnect
                self.db = lancedb.connect(self.db._uri if hasattr(self.db, '_uri') else '/tmp/rumir_lancedb')
        except Exception as e:
            logger.warning(f"Failed to refresh LanceDB connection: {e}")
    
    def drop_table_with_retry(self, table_name: str) -> bool:
        """
        Drop a table with retry logic.
        
        Args:
            table_name: Name of table to drop
            
        Returns:
            True if successful, False if table doesn't exist
        """
        # Check if table exists
        table_names = set(self.db.table_names())
        existing_name = None
        
        if table_name in table_names:
            existing_name = table_name
        elif f"{table_name}.lance" in table_names:
            existing_name = f"{table_name}.lance"
        
        if existing_name is None:
            return False  # Table doesn't exist
        
        def cleanup():
            self._refresh_connection()
        
        def drop_operation():
            self.db.drop_table(existing_name)
            return True
        
        try:
            with RetryContext(
                operation_name=f"drop_table({existing_name})",
                config=self.config,
                cleanup_func=cleanup,
                success_message="Successfully dropped table {operation} on attempt {attempt}/{max_retries}",
                failure_message="Failed to drop table {operation} after {attempts} attempts: {error}"
            ):
                return drop_operation()
        except RetryExhaustedError:
            logger.warning(f"All drop attempts failed for {existing_name}, will try to create anyway")
            return False
    
    def create_table_with_retry(self, table_name: str, data: List[Dict], mode: str = "overwrite"):
        """
        Create a table with retry logic.
        
        Args:
            table_name: Name of table to create
            data: Data to insert
            mode: Creation mode
            
        Returns:
            Created table object
        """
        def cleanup():
            # Try to drop conflicting table and refresh connection
            try:
                if table_name in self.db.table_names():
                    self.db.drop_table(table_name)
                    logger.info(f"Dropped conflicting table {table_name} before retry")
                self._refresh_connection()
            except Exception as e:
                logger.warning(f"Cleanup before retry failed: {e}")
                # Always refresh connection even if cleanup fails
                self._refresh_connection()
        
        def create_operation():
            return self.db.create_table(table_name, data=data, mode=mode)
        
        with RetryContext(
            operation_name=f"create_table({table_name})",
            config=self.config,
            cleanup_func=cleanup,
            success_message="Successfully created table {operation} on attempt {attempt}/{max_retries}",
            failure_message="Failed to create table {operation} after {attempts} attempts: {error}"
        ):
            return create_operation()


def get_retry_config_from_indexing_config(indexing_config: Dict[str, Any]) -> RetryConfig:
    """
    Create RetryConfig from indexing configuration.
    
    Args:
        indexing_config: Indexing configuration dictionary
        
    Returns:
        RetryConfig instance
    """
    return RetryConfig(
        max_retries=indexing_config.get("lancedb_operation_retries", 3),
        retry_delay=indexing_config.get("lancedb_retry_delay", 1.0),
        exponential_backoff=indexing_config.get("lancedb_exponential_backoff", False),
        backoff_multiplier=indexing_config.get("lancedb_backoff_multiplier", 2.0),
        max_delay=indexing_config.get("lancedb_max_delay", 60.0),
        jitter=indexing_config.get("lancedb_jitter", True)
    )


# Convenience function for common retry patterns
def with_lancedb_retry(db, indexing_config: Dict[str, Any]) -> LanceDBRetryHelper:
    """
    Create LanceDB retry helper with configuration.
    
    Args:
        db: LanceDB connection
        indexing_config: Indexing configuration
        
    Returns:
        LanceDBRetryHelper instance
    """
    config = get_retry_config_from_indexing_config(indexing_config)
    return LanceDBRetryHelper(db, config)


# Example usage patterns for documentation
def example_usage():
    """Example usage patterns for the retry utilities"""
    
    # Pattern 1: Using RetryContext (recommended for complex operations)
    def example_with_context():
        from ..config import get_indexing_config
        
        config = get_retry_config_from_indexing_config(get_indexing_config())
        
        def cleanup():
            # Custom cleanup logic
            pass
        
        with RetryContext(
            operation_name="complex_operation",
            config=config,
            cleanup_func=cleanup
        ):
            # Your operation here
            pass
    
    # Pattern 2: Using LanceDBRetryHelper (recommended for LanceDB operations)
    def example_with_helper():
        import lancedb
        from ..config import get_indexing_config
        
        db = lancedb.connect("/tmp/test")
        indexing_config = get_indexing_config()
        
        retry_helper = with_lancedb_retry(db, indexing_config)
        
        # Drop table with retry
        retry_helper.drop_table_with_retry("test_table")
        
        # Create table with retry
        data = [{"id": 1, "text": "test"}]
        table = retry_helper.create_table_with_retry("test_table", data)
    
    # Pattern 3: Using decorator (for simple functions)
    def example_with_decorator():
        from ..config import get_indexing_config
        
        config = get_retry_config_from_indexing_config(get_indexing_config())
        
        @retry_operation(
            operation_name="simple_operation",
            config=config,
            success_message="Operation {operation} succeeded on attempt {attempt}"
        )
        def simple_operation():
            # Your operation here
            pass
        
        simple_operation()