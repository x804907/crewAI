import json
import sys
import os

src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
sys.path.insert(0, src_path)

class TestToolDeduplicationCore:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.failures = []
    
    def assert_equal(self, actual, expected, message=""):
        if actual != expected:
            self.failed += 1
            self.failures.append(f"{message}: Expected {expected}, got {actual}")
            return False
        self.passed += 1
        return True
    
    def assert_true(self, condition, message=""):
        if not condition:
            self.failed += 1
            self.failures.append(f"{message}: Expected True, got False")
            return False
        self.passed += 1
        return True
    
    def assert_false(self, condition, message=""):
        if condition:
            self.failed += 1
            self.failures.append(f"{message}: Expected False, got True")
            return False
        self.passed += 1
        return True
    
    def assert_in(self, item, container, message=""):
        if item not in container:
            self.failed += 1
            self.failures.append(f"{message}: Expected '{item}' in {container}")
            return False
        self.passed += 1
        return True

    def run(self):
        print("=" * 60)
        print("Testing Tool Deduplication Core Logic")
        print("=" * 60)
        
        self.test_call_hash_generation_consistency()
        self.test_tool_call_cache_basic()
        self.test_deduplication_success_reuse()
        self.test_deduplication_different_args_no_reuse()
        self.test_retry_limit_enforcement()
        self.test_config_switch_disabled()
        self.test_cache_failed_calls_config()
        
        print("\n" + "=" * 60)
        print("Test Results:")
        print(f"  Passed: {self.passed}")
        print(f"  Failed: {self.failed}")
        if self.failures:
            print("\nFailures:")
            for f in self.failures:
                print(f"  - {f}")
        print("=" * 60)
        
        return self.failed == 0

    def test_call_hash_generation_consistency(self):
        print("\n[Test] call_hash Generation Consistency")
        print("-" * 40)
        
        from crewai.utilities.string_utils import sanitize_tool_name
        
        tool_name = "Test Tool"
        args = {"arg1": "value1", "arg2": "value2"}
        
        hash1 = f"{sanitize_tool_name(tool_name)}:{json.dumps(args, sort_keys=True)}"
        
        args_reordered = {"arg2": "value2", "arg1": "value1"}
        hash2 = f"{sanitize_tool_name(tool_name)}:{json.dumps(args_reordered, sort_keys=True)}"
        
        self.assert_equal(hash1, hash2, "Same args different order should have same hash")
        print(f"  hash1: {hash1}")
        print(f"  hash2: {hash2}")
        print(f"  Match: {hash1 == hash2}")
        
        hash_diff_arg = f"{sanitize_tool_name(tool_name)}:{json.dumps({'arg1': 'different'}, sort_keys=True)}"
        self.assert_true(hash1 != hash_diff_arg, "Different args should have different hash")
        print(f"  Different args hash: {hash_diff_arg}")
        print(f"  Different from hash1: {hash1 != hash_diff_arg}")

    def test_tool_call_cache_basic(self):
        print("\n[Test] ToolCallCache Basic Operations")
        print("-" * 40)
        
        from crewai.agents.tool_deduplication import (
            ToolCallCache,
            ToolCallStatus,
            ToolDeduplicationConfig,
        )
        
        config = ToolDeduplicationConfig(enabled=True, max_retries=2)
        cache = ToolCallCache(config=config)
        
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )
        
        self.assert_equal(record.tool_name, "test_tool", "Tool name should be set")
        self.assert_equal(record.tool_args, {"arg1": "value1"}, "Tool args should be set")
        self.assert_equal(record.status, ToolCallStatus.PENDING, "Initial status should be PENDING")
        self.assert_equal(record.retry_count, 0, "Initial retry_count should be 0")
        self.assert_equal(record.max_retries, 2, "max_retries should be 2")
        print(f"  Created record: {record.tool_name}, hash={record.call_hash}")
        
        record.mark_success("success_result")
        cache.update_record(record)
        
        retrieved = cache.get("test_tool", {"arg1": "value1"})
        self.assert_true(retrieved is not None, "Should retrieve cached record")
        self.assert_equal(retrieved.status, ToolCallStatus.SUCCESS, "Status should be SUCCESS")
        self.assert_equal(retrieved.result, "success_result", "Result should be cached")
        print(f"  Retrieved record: status={retrieved.status}, result={retrieved.result}")

    def test_deduplication_success_reuse(self):
        print("\n[Test] Deduplication - Success Result Reuse")
        print("-" * 40)
        
        from crewai.agents.tool_deduplication import (
            ToolCallCache,
            ToolCallStatus,
            ToolDeduplicationConfig,
        )
        
        config = ToolDeduplicationConfig(enabled=True, max_retries=2, reuse_success_only=True)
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
        print(f"  First call result: cached_result_123")
        print(f"  Second call result: {record2.result}")
        print(f"  Reused: {record2.result == 'cached_result_123'}")

    def test_deduplication_different_args_no_reuse(self):
        print("\n[Test] Deduplication - Different Args No Reuse")
        print("-" * 40)
        
        from crewai.agents.tool_deduplication import (
            ToolCallCache,
            ToolCallStatus,
            ToolDeduplicationConfig,
        )
        
        config = ToolDeduplicationConfig(enabled=True, max_retries=2)
        cache = ToolCallCache(config=config)
        
        record1 = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg": "value1"},
        )
        record1.mark_success("result_value1")
        cache.update_record(record1)
        
        record2 = cache.get("test_tool", {"arg": "value2"})
        
        self.assert_true(record2 is None, "Different args should not return cached record")
        print(f"  Cache for 'value1': exists and has result 'result_value1'")
        print(f"  Cache for 'value2': {record2} (None means not found, which is correct)")
        print(f"  Different args not reused: {record2 is None}")

    def test_retry_limit_enforcement(self):
        print("\n[Test] Retry Limit Enforcement")
        print("-" * 40)
        print(f"  max_retries=2 means:")
        print(f"    - 1st execution: retry_count=0, check: 0+1 > 2? No -> execute")
        print(f"    - 2nd execution: retry_count=1, check: 1+1 > 2? No -> execute")
        print(f"    - 3rd execution: retry_count=2, check: 2+1 > 2? Yes -> skip")
        print("")
        
        from crewai.agents.tool_deduplication import (
            ToolCallCache,
            ToolCallStatus,
            ToolDeduplicationConfig,
        )
        
        max_retries = 2
        config = ToolDeduplicationConfig(
            enabled=True, 
            max_retries=max_retries,
            cache_failed_calls=False,
        )
        cache = ToolCallCache(config=config)
        
        execution_count = 0
        tool_name = "failing_tool"
        tool_args = {"arg": "value"}
        
        def simulate_execution():
            nonlocal execution_count
            
            record = cache.get(tool_name, tool_args)
            
            if record is not None:
                if record.status == ToolCallStatus.SUCCESS:
                    return "SUCCESS: Reused cached result"
                elif record.status == ToolCallStatus.FAILED:
                    retry_count = record.retry_count
                    if retry_count + 1 > max_retries:
                        return f"SKIP: Max retries ({max_retries}) exceeded. retry_count={retry_count}"
                    else:
                        record.retry_count += 1
                        execution_count += 1
                        record.mark_failed(Exception(f"Attempt {record.retry_count} failed"))
                        cache.update_record(record)
                        return f"EXECUTE: Attempt {record.retry_count} (retry_count={record.retry_count})"
                elif record.status in [ToolCallStatus.SKIPPED, ToolCallStatus.DEDUPLICATED, ToolCallStatus.CACHED]:
                    return f"SKIP: Record status is {record.status}"
            
            record = cache.create_record(
                tool_name=tool_name,
                tool_args=tool_args,
            )
            execution_count += 1
            record.mark_failed(Exception("First attempt failed"))
            cache.update_record(record)
            return f"EXECUTE: First attempt (retry_count={record.retry_count})"
        
        results = []
        for i in range(5):
            result = simulate_execution()
            results.append(result)
            print(f"  Call {i+1}: {result}")
        
        print(f"\n  Total executions: {execution_count}")
        print(f"  Expected: {max_retries}")
        
        self.assert_equal(execution_count, max_retries, f"Should only execute {max_retries} times")
        self.assert_in("SKIP", results[-1], "Last call should be skipped")

    def test_config_switch_disabled(self):
        print("\n[Test] Config Switch - Disabled (Old Logic)")
        print("-" * 40)
        
        from crewai.agents.tool_deduplication import (
            ToolCallCache,
            ToolCallStatus,
            ToolDeduplicationConfig,
        )
        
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
        print(f"  Cache enabled: {config.enabled}")
        print(f"  Created record but get returns: {retrieved}")
        print(f"  Old logic preserved (no deduplication): {retrieved is None}")

    def test_cache_failed_calls_config(self):
        print("\n[Test] cache_failed_calls Config")
        print("-" * 40)
        
        from crewai.agents.tool_deduplication import (
            ToolCallCache,
            ToolCallStatus,
            ToolDeduplicationConfig,
        )
        
        config_no_cache = ToolDeduplicationConfig(
            enabled=True, 
            max_retries=2,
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
        self.assert_true(retrieved1 is None, "With cache_failed_calls=False, failed calls should be retryable")
        print(f"  cache_failed_calls=False:")
        print(f"    Created failed record")
        print(f"    get() returns: {retrieved1} (None means can retry)")
        
        config_cache = ToolDeduplicationConfig(
            enabled=True, 
            max_retries=2,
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
        self.assert_true(retrieved2 is not None, "With cache_failed_calls=True, failed calls should be cached")
        self.assert_equal(retrieved2.status, ToolCallStatus.FAILED, "Status should be FAILED")
        print(f"\n  cache_failed_calls=True:")
        print(f"    Created failed record")
        print(f"    get() returns: status={retrieved2.status if retrieved2 else None}")
        print(f"    Failed call cached: {retrieved2 is not None}")


if __name__ == "__main__":
    test = TestToolDeduplicationCore()
    success = test.run()
    sys.exit(0 if success else 1)
