"""
Test Script for Error Handling System
Demonstrates the new error handling capabilities and categorization.
"""

import sys
from pathlib import Path
import logging
import time

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.utils.error_handling import (
    ErrorReporter, ErrorCategory, ErrorSeverity,
    FatalError, CriticalError, RecoverableError, WarningError,
    handle_errors, safe_operation, create_error_context
)
from src.utils.error_recovery import ErrorRecoveryContext, with_recovery


def test_error_categories():
    """Test different error categories and severities"""
    print("Testing Error Categories and Severities")
    print("=" * 50)
    
    reporter = ErrorReporter("ErrorHandlingTest")
    
    # Test warning error
    try:
        context = create_error_context(
            operation="test_warning",
            component="ErrorHandlingTest",
            parameters={"test_param": "value"}
        )
        error = WarningError(
            "This is a warning that doesn't stop execution",
            ErrorCategory.VALIDATION,
            context
        )
        reporter.report_error(error, should_raise=False)
        print("✅ Warning error handled correctly")
    except Exception as e:
        print(f"❌ Warning error failed: {e}")
    
    # Test recoverable error
    try:
        context = create_error_context(
            operation="test_recoverable",
            component="ErrorHandlingTest",
            parameters={"retry_count": 1}
        )
        error = RecoverableError(
            "This is a recoverable error",
            ErrorCategory.NETWORK,
            context
        )
        reporter.report_error(error, should_raise=False)
        print("✅ Recoverable error handled correctly")
    except Exception as e:
        print(f"❌ Recoverable error failed: {e}")
    
    # Test critical error (should not raise when should_raise=False)
    try:
        context = create_error_context(
            operation="test_critical",
            component="ErrorHandlingTest",
            parameters={"critical_param": "failed"}
        )
        error = CriticalError(
            "This is a critical error",
            ErrorCategory.DATA_LOADING,
            context
        )
        reporter.report_error(error, should_raise=False)
        print("✅ Critical error handled correctly (not raised)")
    except Exception as e:
        print(f"❌ Critical error failed: {e}")
    
    # Show error summary
    summary = reporter.get_error_summary()
    print(f"\nError Summary: {summary}")
    print()


def test_error_decorator():
    """Test the error handling decorator"""
    print("Testing Error Handling Decorator")
    print("=" * 50)
    
    @handle_errors(
        component_name="DecoratorTest",
        operation="divide_numbers",
        category=ErrorCategory.VALIDATION,
        recoverable_exceptions=[ValueError, ZeroDivisionError],
        max_attempts=3,
        retry_delay=0.1
    )
    def divide_numbers(a, b):
        if b == 0:
            raise ZeroDivisionError("Division by zero")
        return a / b
    
    # Test successful operation
    try:
        result = divide_numbers(10, 2)
        print(f"✅ Successful division: 10/2 = {result}")
    except Exception as e:
        print(f"❌ Successful division failed: {e}")
    
    # Test recoverable error (should retry)
    try:
        result = divide_numbers(10, 0)
        print(f"❌ Division by zero should have failed: {result}")
    except RecoverableError as e:
        print(f"✅ Division by zero handled correctly: {e}")
    except Exception as e:
        print(f"❌ Division by zero failed unexpectedly: {e}")
    
    print()


def test_safe_operation():
    """Test the safe operation context manager"""
    print("Testing Safe Operation Context Manager")
    print("=" * 50)
    
    # Test successful operation
    with safe_operation("test_success", "SafeOpTest", ErrorCategory.VALIDATION):
        result = 5 + 3
        print(f"✅ Safe operation succeeded: 5 + 3 = {result}")
    
    # Test operation with error (should not raise)
    with safe_operation("test_error", "SafeOpTest", ErrorCategory.VALIDATION, 
                       default_return="default_value", raise_on_error=False):
        result = 10 / 0  # This will cause an error
        print(f"❌ This should not print: {result}")
    
    print("✅ Safe operation handled error correctly")
    print()


def test_error_recovery():
    """Test error recovery mechanisms"""
    print("Testing Error Recovery Mechanisms")
    print("=" * 50)
    
    @with_recovery(
        operation_name="test_recovery",
        component_name="RecoveryTest",
        category=ErrorCategory.NETWORK,
        recovery_attempts=2,
        recovery_delay=0.1
    )
    def flaky_network_operation(success_on_attempt=3):
        # Simulate a flaky operation that succeeds on the 3rd attempt
        if not hasattr(flaky_network_operation, 'attempt_count'):
            flaky_network_operation.attempt_count = 0
        
        flaky_network_operation.attempt_count += 1
        
        if flaky_network_operation.attempt_count < success_on_attempt:
            raise ConnectionError(f"Network failed on attempt {flaky_network_operation.attempt_count}")
        
        return f"Success on attempt {flaky_network_operation.attempt_count}"
    
    # Test successful recovery
    try:
        # Reset attempt count
        if hasattr(flaky_network_operation, 'attempt_count'):
            delattr(flaky_network_operation, 'attempt_count')
        
        result = flaky_network_operation(success_on_attempt=2)
        print(f"✅ Recovery successful: {result}")
    except Exception as e:
        print(f"❌ Recovery failed: {e}")
    
    # Test failed recovery (exceeds max attempts)
    try:
        # Reset attempt count
        if hasattr(flaky_network_operation, 'attempt_count'):
            delattr(flaky_network_operation, 'attempt_count')
        
        result = flaky_network_operation(success_on_attempt=5)
        print(f"❌ Should have failed: {result}")
    except Exception as e:
        print(f"✅ Recovery failed as expected: {e}")
    
    print()


def test_error_recovery_context():
    """Test the error recovery context manager"""
    print("Testing Error Recovery Context Manager")
    print("=" * 50)
    
    attempt_count = 0
    
    try:
        with ErrorRecoveryContext(
            operation_name="test_context_recovery",
            component_name="ContextTest",
            category=ErrorCategory.STORAGE,
            recovery_attempts=3,
            recovery_delay=0.1
        ):
            attempt_count += 1
            if attempt_count < 3:
                raise FileNotFoundError(f"File not found on attempt {attempt_count}")
            print(f"✅ Context recovery succeeded on attempt {attempt_count}")
    except Exception as e:
        print(f"❌ Context recovery failed: {e}")
    
    print()


def test_comprehensive_error_scenario():
    """Test a comprehensive error scenario similar to dataset processing"""
    print("Testing Comprehensive Error Scenario")
    print("=" * 50)
    
    def process_mock_dataset(dataset_name: str, should_fail: str = None):
        """Mock dataset processing with various failure modes"""
        reporter = ErrorReporter(f"MockProcessor-{dataset_name}")
        
        try:
            # Step 1: Download (simulate failure)
            if should_fail == "download":
                context = create_error_context(
                    operation="download_dataset",
                    component=f"MockProcessor-{dataset_name}",
                    parameters={"dataset_name": dataset_name}
                )
                error = CriticalError(
                    f"Failed to download {dataset_name}",
                    ErrorCategory.NETWORK,
                    context
                )
                reporter.report_error(error, should_raise=True)
            
            # Step 2: Load (simulate failure)
            if should_fail == "load":
                context = create_error_context(
                    operation="load_dataset",
                    component=f"MockProcessor-{dataset_name}",
                    parameters={"dataset_name": dataset_name}
                )
                error = RecoverableError(
                    f"Failed to load {dataset_name} with primary split",
                    ErrorCategory.DATA_LOADING,
                    context
                )
                reporter.report_error(error, should_raise=False)
                print(f"  ⚠️ Load failed but continuing with fallback")
            
            # Step 3: Process (simulate warning)
            if should_fail == "process":
                context = create_error_context(
                    operation="process_dataset",
                    component=f"MockProcessor-{dataset_name}",
                    parameters={"dataset_name": dataset_name}
                )
                error = WarningError(
                    f"Some documents in {dataset_name} had issues",
                    ErrorCategory.VALIDATION,
                    context
                )
                reporter.report_error(error, should_raise=False)
                print(f"  ⚠️ Processing had warnings but succeeded")
            
            # Step 4: Success
            print(f"  ✅ Successfully processed {dataset_name}")
            return {"status": "success", "dataset": dataset_name}
            
        except CriticalError as e:
            print(f"  ❌ Critical error processing {dataset_name}: {e.message}")
            return {"status": "critical_error", "dataset": dataset_name, "error": str(e)}
        except Exception as e:
            print(f"  ❌ Unexpected error processing {dataset_name}: {e}")
            return {"status": "unexpected_error", "dataset": dataset_name, "error": str(e)}
    
    # Test different failure scenarios
    datasets = [
        ("success_dataset", None),
        ("download_fail_dataset", "download"),
        ("load_fail_dataset", "load"),
        ("process_warn_dataset", "process"),
    ]
    
    results = []
    for dataset_name, failure_mode in datasets:
        try:
            result = process_mock_dataset(dataset_name, failure_mode)
            results.append(result)
        except Exception as e:
            print(f"  💀 Fatal error processing {dataset_name}: {e}")
            results.append({"status": "fatal_error", "dataset": dataset_name, "error": str(e)})
    
    # Summary
    print(f"\nProcessing Summary:")
    successful = sum(1 for r in results if r["status"] == "success")
    errors = len(results) - successful
    print(f"  ✅ Successful: {successful}")
    print(f"  ❌ Errors: {errors}")
    
    print()


def main():
    """Run all error handling tests"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("RUMIR Error Handling System Test")
    print("=" * 60)
    print()
    
    tests = [
        test_error_categories,
        test_error_decorator,
        test_safe_operation,
        test_error_recovery,
        test_error_recovery_context,
        test_comprehensive_error_scenario,
    ]
    
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"❌ Test {test.__name__} failed: {e}")
            import traceback
            traceback.print_exc()
        
        time.sleep(0.1)  # Small delay between tests
    
    print("=" * 60)
    print("Error Handling System Test Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()