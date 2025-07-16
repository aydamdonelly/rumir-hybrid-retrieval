"""
Structured Error Handling System
Provides categorized exceptions, error recovery mechanisms, and consistent error reporting.
"""

import logging
import traceback
from typing import Dict, List, Any, Optional, Callable, Union
from dataclasses import dataclass
from enum import Enum
import time
import functools

logger = logging.getLogger(__name__)


class ErrorSeverity(Enum):
    """Error severity levels for categorization"""
    FATAL = "fatal"           # System cannot continue, must stop
    CRITICAL = "critical"     # Major functionality broken, should stop
    RECOVERABLE = "recoverable"  # Can continue with degraded functionality
    WARNING = "warning"       # Minor issue, can continue normally


class ErrorCategory(Enum):
    """Error categories for better organization"""
    DATA_LOADING = "data_loading"
    VALIDATION = "validation"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    RETRIEVAL = "retrieval"
    EVALUATION = "evaluation"
    CONFIGURATION = "configuration"
    NETWORK = "network"
    STORAGE = "storage"
    RESOURCE = "resource"


@dataclass
class ErrorContext:
    """Context information for structured error reporting"""
    operation: str
    component: str
    parameters: Dict[str, Any]
    timestamp: float
    attempt: int = 1
    max_attempts: int = 1
    additional_info: Optional[Dict[str, Any]] = None


class RUMIRError(Exception):
    """Base exception class for RUMIR with structured error information"""
    
    def __init__(self, 
                 message: str,
                 severity: ErrorSeverity,
                 category: ErrorCategory,
                 context: Optional[ErrorContext] = None,
                 original_error: Optional[Exception] = None,
                 recoverable: bool = None):
        super().__init__(message)
        self.message = message
        self.severity = severity
        self.category = category
        self.context = context or ErrorContext("unknown", "unknown", {}, time.time())
        self.original_error = original_error
        self.recoverable = recoverable if recoverable is not None else (severity in [ErrorSeverity.RECOVERABLE, ErrorSeverity.WARNING])
    
    def __str__(self):
        return f"[{self.severity.value.upper()}] {self.category.value}: {self.message}"


class FatalError(RUMIRError):
    """Fatal error - system cannot continue"""
    def __init__(self, message: str, category: ErrorCategory, context: Optional[ErrorContext] = None, original_error: Optional[Exception] = None):
        super().__init__(message, ErrorSeverity.FATAL, category, context, original_error, recoverable=False)


class CriticalError(RUMIRError):
    """Critical error - major functionality broken"""
    def __init__(self, message: str, category: ErrorCategory, context: Optional[ErrorContext] = None, original_error: Optional[Exception] = None):
        super().__init__(message, ErrorSeverity.CRITICAL, category, context, original_error, recoverable=False)


class RecoverableError(RUMIRError):
    """Recoverable error - can continue with degraded functionality"""
    def __init__(self, message: str, category: ErrorCategory, context: Optional[ErrorContext] = None, original_error: Optional[Exception] = None):
        super().__init__(message, ErrorSeverity.RECOVERABLE, category, context, original_error, recoverable=True)


class WarningError(RUMIRError):
    """Warning - minor issue, can continue normally"""
    def __init__(self, message: str, category: ErrorCategory, context: Optional[ErrorContext] = None, original_error: Optional[Exception] = None):
        super().__init__(message, ErrorSeverity.WARNING, category, context, original_error, recoverable=True)


class ErrorReporter:
    """Centralized error reporting and logging"""
    
    def __init__(self, component_name: str):
        self.component_name = component_name
        self.error_count = 0
        self.error_history: List[RUMIRError] = []
        self.max_history = 100
    
    def report_error(self, error: RUMIRError, should_raise: bool = True):
        """Report an error with proper logging and tracking"""
        self.error_count += 1
        
        # Add to history
        self.error_history.append(error)
        if len(self.error_history) > self.max_history:
            self.error_history.pop(0)
        
        # Log based on severity
        log_message = self._format_error_message(error)
        
        if error.severity == ErrorSeverity.FATAL:
            logger.error(log_message)
            if error.original_error:
                logger.error(f"Original error: {error.original_error}")
                logger.error(f"Traceback: {traceback.format_exc()}")
        elif error.severity == ErrorSeverity.CRITICAL:
            logger.error(log_message)
            if error.original_error:
                logger.error(f"Original error: {error.original_error}")
        elif error.severity == ErrorSeverity.RECOVERABLE:
            logger.warning(log_message)
            if error.original_error:
                logger.warning(f"Original error: {error.original_error}")
        elif error.severity == ErrorSeverity.WARNING:
            logger.warning(log_message)
        
        # Raise if requested and not recoverable
        if should_raise and not error.recoverable:
            raise error
    
    def _format_error_message(self, error: RUMIRError) -> str:
        """Format error message with context"""
        context_str = ""
        if error.context:
            context_str = f" [Operation: {error.context.operation}, Component: {error.context.component}"
            if error.context.attempt > 1:
                context_str += f", Attempt: {error.context.attempt}/{error.context.max_attempts}"
            if error.context.parameters:
                context_str += f", Params: {error.context.parameters}"
            context_str += "]"
        
        return f"{self.component_name}: {error}{context_str}"
    
    def get_error_summary(self) -> Dict[str, Any]:
        """Get summary of errors for this component"""
        if not self.error_history:
            return {"total_errors": 0, "by_severity": {}, "by_category": {}}
        
        by_severity = {}
        by_category = {}
        
        for error in self.error_history:
            severity = error.severity.value
            category = error.category.value
            
            by_severity[severity] = by_severity.get(severity, 0) + 1
            by_category[category] = by_category.get(category, 0) + 1
        
        return {
            "total_errors": len(self.error_history),
            "by_severity": by_severity,
            "by_category": by_category,
            "recent_errors": [str(error) for error in self.error_history[-5:]]
        }


class ErrorRecoveryManager:
    """Manages error recovery strategies"""
    
    def __init__(self):
        self.recovery_strategies: Dict[ErrorCategory, List[Callable]] = {}
    
    def register_recovery_strategy(self, category: ErrorCategory, strategy: Callable):
        """Register a recovery strategy for an error category"""
        if category not in self.recovery_strategies:
            self.recovery_strategies[category] = []
        self.recovery_strategies[category].append(strategy)
    
    def attempt_recovery(self, error: RUMIRError) -> bool:
        """Attempt to recover from an error"""
        if not error.recoverable:
            return False
        
        strategies = self.recovery_strategies.get(error.category, [])
        
        for strategy in strategies:
            try:
                if strategy(error):
                    logger.info(f"Recovery successful for {error.category.value} error")
                    return True
            except Exception as e:
                logger.warning(f"Recovery strategy failed: {e}")
        
        return False


def handle_errors(component_name: str, 
                 operation: str,
                 category: ErrorCategory,
                 fatal_exceptions: List[type] = None,
                 critical_exceptions: List[type] = None,
                 recoverable_exceptions: List[type] = None,
                 max_attempts: int = 1,
                 retry_delay: float = 1.0):
    """
    Decorator for comprehensive error handling with retry logic.
    
    Args:
        component_name: Name of the component
        operation: Name of the operation
        category: Error category
        fatal_exceptions: List of exception types to treat as fatal
        critical_exceptions: List of exception types to treat as critical
        recoverable_exceptions: List of exception types to treat as recoverable
        max_attempts: Maximum retry attempts
        retry_delay: Delay between retries in seconds
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            reporter = ErrorReporter(component_name)
            
            # Default exception mappings
            fatal_exc = fatal_exceptions or [SystemExit, KeyboardInterrupt]
            critical_exc = critical_exceptions or [ImportError, ModuleNotFoundError, FileNotFoundError]
            recoverable_exc = recoverable_exceptions or [ValueError, TypeError, ConnectionError]
            
            last_error = None
            
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                
                except tuple(fatal_exc) as e:
                    context = ErrorContext(
                        operation=operation,
                        component=component_name,
                        parameters={"args": str(args), "kwargs": str(kwargs)},
                        timestamp=time.time(),
                        attempt=attempt,
                        max_attempts=max_attempts
                    )
                    error = FatalError(
                        f"Fatal error in {operation}: {str(e)}",
                        category,
                        context,
                        e
                    )
                    reporter.report_error(error, should_raise=True)
                
                except tuple(critical_exc) as e:
                    context = ErrorContext(
                        operation=operation,
                        component=component_name,
                        parameters={"args": str(args), "kwargs": str(kwargs)},
                        timestamp=time.time(),
                        attempt=attempt,
                        max_attempts=max_attempts
                    )
                    error = CriticalError(
                        f"Critical error in {operation}: {str(e)}",
                        category,
                        context,
                        e
                    )
                    reporter.report_error(error, should_raise=True)
                
                except tuple(recoverable_exc) as e:
                    context = ErrorContext(
                        operation=operation,
                        component=component_name,
                        parameters={"args": str(args), "kwargs": str(kwargs)},
                        timestamp=time.time(),
                        attempt=attempt,
                        max_attempts=max_attempts
                    )
                    error = RecoverableError(
                        f"Recoverable error in {operation}: {str(e)}",
                        category,
                        context,
                        e
                    )
                    last_error = error
                    
                    if attempt < max_attempts:
                        reporter.report_error(error, should_raise=False)
                        logger.info(f"Retrying {operation} (attempt {attempt + 1}/{max_attempts}) in {retry_delay}s...")
                        time.sleep(retry_delay)
                    else:
                        reporter.report_error(error, should_raise=True)
                
                except Exception as e:
                    # Unknown exception - treat as critical
                    context = ErrorContext(
                        operation=operation,
                        component=component_name,
                        parameters={"args": str(args), "kwargs": str(kwargs)},
                        timestamp=time.time(),
                        attempt=attempt,
                        max_attempts=max_attempts
                    )
                    error = CriticalError(
                        f"Unexpected error in {operation}: {str(e)}",
                        category,
                        context,
                        e
                    )
                    reporter.report_error(error, should_raise=True)
            
            # If we get here, all attempts failed
            if last_error:
                reporter.report_error(last_error, should_raise=True)
        
        return wrapper
    return decorator


def create_error_context(operation: str, 
                        component: str, 
                        parameters: Dict[str, Any],
                        attempt: int = 1,
                        max_attempts: int = 1,
                        additional_info: Optional[Dict[str, Any]] = None) -> ErrorContext:
    """Helper function to create error context"""
    return ErrorContext(
        operation=operation,
        component=component,
        parameters=parameters,
        timestamp=time.time(),
        attempt=attempt,
        max_attempts=max_attempts,
        additional_info=additional_info
    )


def safe_operation(operation_name: str, 
                  component_name: str,
                  category: ErrorCategory,
                  default_return: Any = None,
                  raise_on_error: bool = False):
    """
    Context manager for safe operations with proper error handling.
    
    Args:
        operation_name: Name of the operation
        component_name: Name of the component
        category: Error category
        default_return: Default return value on error
        raise_on_error: Whether to raise on error
    """
    class SafeOperationContext:
        def __init__(self):
            self.reporter = ErrorReporter(component_name)
            self.operation_name = operation_name
            self.category = category
            self.default_return = default_return
            self.raise_on_error = raise_on_error
        
        def __enter__(self):
            return self
        
        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is not None:
                context = ErrorContext(
                    operation=self.operation_name,
                    component=component_name,
                    parameters={},
                    timestamp=time.time()
                )
                
                # Determine error severity based on exception type
                if exc_type in [SystemExit, KeyboardInterrupt]:
                    error = FatalError(str(exc_val), self.category, context, exc_val)
                elif exc_type in [ImportError, ModuleNotFoundError, FileNotFoundError]:
                    error = CriticalError(str(exc_val), self.category, context, exc_val)
                elif exc_type in [ValueError, TypeError, ConnectionError]:
                    error = RecoverableError(str(exc_val), self.category, context, exc_val)
                else:
                    error = CriticalError(str(exc_val), self.category, context, exc_val)
                
                self.reporter.report_error(error, should_raise=self.raise_on_error)
                
                if not self.raise_on_error:
                    return True  # Suppress the exception
            
            return False
    
    return SafeOperationContext()


# Global error recovery manager
global_recovery_manager = ErrorRecoveryManager()


def register_recovery_strategy(category: ErrorCategory):
    """Decorator to register recovery strategies"""
    def decorator(func):
        global_recovery_manager.register_recovery_strategy(category, func)
        return func
    return decorator