import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional


class ToolCallStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    CACHED = "cached"
    DEDUPLICATED = "deduplicated"


class ToolCallSkipReason(str, Enum):
    MAX_RETRIES_EXCEEDED = "max_retries_exceeded"
    USAGE_LIMIT_REACHED = "usage_limit_reached"
    HOOK_BLOCKED = "hook_blocked"
    ALREADY_EXECUTED = "already_executed"
    DEDUPLICATED_SAME_CALL = "deduplicated_same_call"


class DummyRWLock:
    def r_locked(self):
        return self
    def w_locked(self):
        return self
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass


def sanitize_tool_name(name):
    import re
    name = name.replace("-", "_").replace(" ", "_")
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return name.lower()


class ToolDeduplicationConfig:
    def __init__(
        self,
        enabled=False,
        max_retries=3,
        reuse_success_only=True,
        scope="crew",
        cache_failed_calls=False,
    ):
        self.enabled = enabled
        self.max_retries = max_retries
        self.reuse_success_only = reuse_success_only
        self.scope = scope
        self.cache_failed_calls = cache_failed_calls


@dataclass
class ToolCallRecord:
    tool_name: str
    tool_args: Dict[str, Any]
    status: ToolCallStatus = ToolCallStatus.PENDING
    result: Any = None
    error: Optional[Exception] = None
    retry_count: int = 0
    max_retries: int = 3
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    skip_reason: Optional[ToolCallSkipReason] = None
    from_agent: Optional[str] = None
    from_task: Optional[str] = None
    call_hash: str = field(init=False)

    def __post_init__(self):
        self.call_hash = self._generate_hash()

    def _generate_hash(self):
        sanitized_name = sanitize_tool_name(self.tool_name)
        sorted_args = json.dumps(self.tool_args, sort_keys=True)
        return f"{sanitized_name}:{sorted_args}"

    def can_retry(self):
        return self.retry_count < self.max_retries

    def increment_retry(self):
        self.retry_count += 1
        return self.retry_count

    def mark_success(self, result):
        self.status = ToolCallStatus.SUCCESS
        self.result = result
        self.finished_at = datetime.now()
        self.error = None

    def mark_failed(self, error):
        self.status = ToolCallStatus.FAILED
        self.error = error
        self.finished_at = datetime.now()


class ToolCallCache:
    def __init__(self, config=None):
        self.config = config or ToolDeduplicationConfig()
        self._cache = {}
        self._lock = DummyRWLock()

    def get(self, tool_name, tool_args):
        if not self.config.enabled:
            return None

        temp_record = ToolCallRecord(
            tool_name=tool_name,
            tool_args=tool_args,
            max_retries=self.config.max_retries
        )
        call_hash = temp_record.call_hash

        return self.get_by_hash(call_hash)

    def get_by_hash(self, call_hash):
        if not self.config.enabled:
            return None

        with self._lock.r_locked():
            record = self._cache.get(call_hash)
            if record is None:
                return None

            if record.status == ToolCallStatus.SUCCESS:
                return record
            elif record.status == ToolCallStatus.CACHED:
                return record
            elif record.status == ToolCallStatus.DEDUPLICATED:
                return record
            elif record.status == ToolCallStatus.FAILED:
                if self.config.cache_failed_calls:
                    return record
                else:
                    if record.can_retry():
                        return None
                    else:
                        return record
            elif record.status == ToolCallStatus.SKIPPED:
                return record

            return None

    def create_record(
        self,
        tool_name,
        tool_args=None,
        agent_role=None,
        task_id=None,
        call_hash=None,
        arguments=None,
    ):
        args = tool_args if tool_args is not None else arguments
        if args is None:
            args = {}

        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                args = {}

        if not isinstance(args, dict):
            args = {}

        if call_hash:
            record = ToolCallRecord(
                tool_name=tool_name,
                tool_args=args,
                max_retries=self.config.max_retries,
                from_agent=agent_role,
                from_task=task_id,
            )
            record.call_hash = call_hash
        else:
            record = ToolCallRecord(
                tool_name=tool_name,
                tool_args=args,
                max_retries=self.config.max_retries,
                from_agent=agent_role,
                from_task=task_id,
            )

        if self.config.enabled:
            with self._lock.w_locked():
                self._cache[record.call_hash] = record

        return record

    def update_record(self, record):
        if not self.config.enabled:
            return

        with self._lock.w_locked():
            self._cache[record.call_hash] = record

    def update_record_by_hash(
        self,
        call_hash,
        status=None,
        result=None,
        error=None,
    ):
        if not self.config.enabled:
            return False

        with self._lock.w_locked():
            record = self._cache.get(call_hash)
            if record is None:
                return False

            if status is not None:
                record.status = status
            if result is not None:
                record.result = result
            if error is not None:
                record.error = error if isinstance(error, Exception) else Exception(str(error))
                record.status = ToolCallStatus.FAILED
            elif status == ToolCallStatus.SUCCESS:
                record.error = None

            self._cache[call_hash] = record
            return True


class TestToolDeduplication:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.failures = []
    
    def assert_equal(self, actual, expected, message=""):
        if actual != expected:
            self.failed += 1
            self.failures.append("%s: Expected %s, got %s" % (message, expected, actual))
            return False
        self.passed += 1
        return True
    
    def assert_true(self, condition, message=""):
        if not condition:
            self.failed += 1
            self.failures.append("%s: Expected True, got False" % message)
            return False
        self.passed += 1
        return True
    
    def assert_false(self, condition, message=""):
        if condition:
            self.failed += 1
            self.failures.append("%s: Expected False, got True" % message)
            return False
        self.passed += 1
        return True

    def run(self):
        print("=" * 70)
        print("Tool Deduplication Unit Tests")
        print("=" * 70)
        
        self.test_1_call_hash_generation_consistency()
        self.test_2_same_call_deduplication()
        self.test_3_different_args_no_reuse()
        self.test_4_retry_limit_max_retries_3()
        self.test_5_config_switch_disabled()
        self.test_6_cache_failed_calls_config()
        self.test_7_retry_count_increment_logic()
        
        print("\n" + "=" * 70)
        print("Test Summary:")
        print("  Passed: %d" % self.passed)
        print("  Failed: %d" % self.failed)
        if self.failures:
            print("\nFailures:")
            for f in self.failures:
                print("  - %s" % f)
        print("=" * 70)
        
        return self.failed == 0

    def test_1_call_hash_generation_consistency(self):
        print("\n[Test 1] call_hash Generation Consistency")
        print("-" * 70)
        
        tool_name = "Test Tool"
        args = {"arg1": "value1", "arg2": "value2"}
        
        record1 = ToolCallRecord(
            tool_name=tool_name,
            tool_args=args,
            max_retries=3,
        )
        
        args_reordered = {"arg2": "value2", "arg1": "value1"}
        record2 = ToolCallRecord(
            tool_name=tool_name,
            tool_args=args_reordered,
            max_retries=3,
        )
        
        self.assert_equal(record1.call_hash, record2.call_hash, 
                         "Same args different order should have same hash")
        print("  Args order 1 hash: %s" % record1.call_hash)
        print("  Args order 2 hash: %s" % record2.call_hash)
        print("  Match: %s" % (record1.call_hash == record2.call_hash))
        
        record3 = ToolCallRecord(
            tool_name=tool_name,
            tool_args={"arg1": "different"},
            max_retries=3,
        )
        
        self.assert_true(record1.call_hash != record3.call_hash,
                        "Different args should have different hash")
        print("  Different args hash: %s" % record3.call_hash)
        print("  Different from original: %s" % (record1.call_hash != record3.call_hash))

    def test_2_same_call_deduplication(self):
        print("\n[Test 2] Same Call Deduplication (Success Result Reuse)")
        print("-" * 70)
        
        config = ToolDeduplicationConfig(enabled=True, max_retries=3)
        cache = ToolCallCache(config=config)
        
        record1 = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg": "value"},
        )
        record1.mark_success("cached_result_123")
        cache.update_record(record1)
        
        record2 = cache.get("test_tool", {"arg": "value"})
        
        self.assert_true(record2 is not None, "Should find cached record")
        self.assert_equal(record2.status, ToolCallStatus.SUCCESS, "Should be SUCCESS")
        self.assert_equal(record2.result, "cached_result_123", "Should reuse cached result")
        print("  First call: created record, marked SUCCESS with result 'cached_result_123'")
        print("  Second call: found cached record with result '%s'" % (record2.result if record2 else None))
        print("  Deduplication working: %s" % (record2 is not None and record2.result == "cached_result_123"))

    def test_3_different_args_no_reuse(self):
        print("\n[Test 3] Different Args No Reuse")
        print("-" * 70)
        
        config = ToolDeduplicationConfig(enabled=True, max_retries=3)
        cache = ToolCallCache(config=config)
        
        record1 = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg": "value1"},
        )
        record1.mark_success("result_value1")
        cache.update_record(record1)
        
        record2 = cache.get("test_tool", {"arg": "value2"})
        
        self.assert_true(record2 is None, "Different args should not return cached record")
        print("  Cached: tool='test_tool', args={'arg': 'value1'}, result='result_value1'")
        print("  Query:  tool='test_tool', args={'arg': 'value2'}")
        print("  Result: %s (None means not found, correct!)" % record2)
        print("  Different args not reused: %s" % (record2 is None))

    def test_4_retry_limit_max_retries_3(self):
        print("\n[Test 4] Retry Limit Enforcement (max_retries=3)")
        print("-" * 70)
        print("  Logic (simulating tool_usage.py flow):")
        print("    - 1st execution: no record, create record, set retry_count=1, execute")
        print("    - 2nd execution: found record, retry_count=1, check 1 >= 3? No ->")
        print("                    increment retry_count to 2, execute")
        print("    - 3rd execution: found record, retry_count=2, check 2 >= 3? No ->")
        print("                    increment retry_count to 3, execute")
        print("    - 4th execution: found record, retry_count=3, check 3 >= 3? Yes -> SKIP")
        print("  Expected: max_retries=3 should allow exactly 3 executions")
        print("")
        
        max_retries = 3
        config = ToolDeduplicationConfig(
            enabled=True, 
            max_retries=max_retries,
            cache_failed_calls=True,
        )
        cache = ToolCallCache(config=config)
        
        execution_count = 0
        tool_name = "failing_tool"
        tool_args = {"arg": "value"}
        last_record = None
        
        def simulate_tool_usage_flow():
            nonlocal execution_count, last_record
            
            deduplication_record = cache.get(tool_name, tool_args)
            
            call_record = None
            retry_count = 0
            should_skip = False
            
            if deduplication_record:
                retry_count = deduplication_record.retry_count
                
                if deduplication_record.status == ToolCallStatus.SUCCESS:
                    return ("DEDUPLICATED", "Reusing cached result: %s" % deduplication_record.result)
                elif deduplication_record.status == ToolCallStatus.FAILED:
                    if retry_count >= max_retries:
                        should_skip = True
                        skip_reason = "MAX_RETRIES_EXCEEDED"
                    else:
                        call_record = deduplication_record
                        call_record.increment_retry()
                        call_record.status = ToolCallStatus.RUNNING
                else:
                    return ("SKIP", "Record status: %s" % deduplication_record.status)
            else:
                call_record = cache.create_record(
                    tool_name=tool_name,
                    tool_args=tool_args,
                )
                call_record.retry_count = 1
                call_record.status = ToolCallStatus.RUNNING
            
            if should_skip:
                return ("SKIP", "Max retries exceeded. retry_count=%d, max_retries=%d" % (retry_count, max_retries))
            
            execution_count += 1
            if call_record:
                call_record.mark_failed(Exception("Execution %d failed" % execution_count))
                cache.update_record(call_record)
                last_record = call_record
                return ("EXECUTE", "Attempt %d (retry_count=%d)" % (execution_count, call_record.retry_count))
            else:
                return ("ERROR", "No call_record")
        
        results = []
        for i in range(6):
            status, message = simulate_tool_usage_flow()
            results.append((status, message))
            print("  Call %d: [%s] %s" % (i+1, status, message))
        
        execute_count = sum(1 for s, _ in results if s == "EXECUTE")
        skip_count = sum(1 for s, _ in results if s == "SKIP")
        
        print("\n  Summary:")
        print("    Execution count: %d" % execute_count)
        print("    Skip count: %d" % skip_count)
        print("    max_retries=%d means: %d executions allowed" % (max_retries, max_retries))
        print("")
        
        expected_executions = max_retries
        self.assert_equal(execute_count, expected_executions, 
                         "Should execute exactly %d times" % expected_executions)
        self.assert_true(skip_count > 0, "Subsequent calls should be skipped")
        
        if execute_count == expected_executions:
            print("  OK: max_retries=%d -> %d executions before skipping" % (max_retries, execute_count))
        else:
            print("  FAIL: expected %d executions, got %d" % (expected_executions, execute_count))

    def test_5_config_switch_disabled(self):
        print("\n[Test 5] Config Switch - Disabled (Old Logic)")
        print("-" * 70)
        
        config = ToolDeduplicationConfig(enabled=False, max_retries=3)
        cache = ToolCallCache(config=config)
        
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg": "value"},
        )
        record.mark_success("cached_result")
        cache.update_record(record)
        
        retrieved = cache.get("test_tool", {"arg": "value"})
        
        self.assert_true(retrieved is None, "When disabled, cache.get should return None")
        print("  Config: enabled=False")
        print("  Action: created record and marked SUCCESS")
        print("  Query: cache.get('test_tool', {'arg': 'value'})")
        print("  Result: %s" % retrieved)
        print("  Old logic preserved (no deduplication): %s" % (retrieved is None))

    def test_6_cache_failed_calls_config(self):
        print("\n[Test 6] cache_failed_calls Config")
        print("-" * 70)
        
        config_no_cache = ToolDeduplicationConfig(
            enabled=True, 
            max_retries=3,
            cache_failed_calls=False,
        )
        cache_no_cache = ToolCallCache(config=config_no_cache)
        
        record1 = cache_no_cache.create_record(
            tool_name="test_tool",
            tool_args={"arg": "value"},
        )
        record1.mark_failed(Exception("Failed"))
        cache_no_cache.update_record(record1)
        
        retrieved1 = cache_no_cache.get("test_tool", {"arg": "value"})
        self.assert_true(retrieved1 is None, 
                        "With cache_failed_calls=False, failed calls should be retryable")
        print("  cache_failed_calls=False:")
        print("    Created FAILED record")
        print("    cache.get() returns: %s (None = can retry, correct!)" % retrieved1)
        
        config_cache = ToolDeduplicationConfig(
            enabled=True, 
            max_retries=3,
            cache_failed_calls=True,
        )
        cache_cache = ToolCallCache(config=config_cache)
        
        record2 = cache_cache.create_record(
            tool_name="test_tool",
            tool_args={"arg": "value"},
        )
        record2.mark_failed(Exception("Failed"))
        cache_cache.update_record(record2)
        
        retrieved2 = cache_cache.get("test_tool", {"arg": "value"})
        self.assert_true(retrieved2 is not None, 
                        "With cache_failed_calls=True, failed calls should be cached")
        self.assert_equal(retrieved2.status, ToolCallStatus.FAILED, 
                         "Status should be FAILED")
        print("\n  cache_failed_calls=True:")
        print("    Created FAILED record")
        print("    cache.get() returns: status=%s" % (retrieved2.status if retrieved2 else None))
        print("    Failed call cached: %s" % (retrieved2 is not None))

    def test_7_retry_count_increment_logic(self):
        print("\n[Test 7] Retry Count Increment Logic Verification")
        print("-" * 70)
        
        config = ToolDeduplicationConfig(enabled=True, max_retries=2, cache_failed_calls=False)
        cache = ToolCallCache(config=config)
        
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg": "value"},
        )
        
        self.assert_equal(record.retry_count, 0, "Initial retry_count should be 0")
        print("  Initial state: retry_count=%d" % record.retry_count)
        
        record.increment_retry()
        self.assert_equal(record.retry_count, 1, "After 1 increment, retry_count should be 1")
        print("  After 1 increment: retry_count=%d" % record.retry_count)
        
        record.increment_retry()
        self.assert_equal(record.retry_count, 2, "After 2 increments, retry_count should be 2")
        print("  After 2 increments: retry_count=%d" % record.retry_count)
        
        self.assert_equal(record.can_retry(), False, 
                         "When retry_count=2 and max_retries=2, can_retry() should be False")
        print("  can_retry() when retry_count=2, max_retries=2: %s" % record.can_retry())
        
        print("\n  Check logic for max_retries=2:")
        print("    - retry_count=0: 0+1 > 2? No (0>2=False) -> can execute")
        print("    - retry_count=1: 1+1 > 2? No (2>2=False) -> can execute")
        print("    - retry_count=2: 2+1 > 2? Yes (3>2=True) -> should skip")
        print("  So max_retries=2 allows exactly 2 executions (correct!)")


if __name__ == "__main__":
    test = TestToolDeduplication()
    success = test.run()
    sys.exit(0 if success else 1)
