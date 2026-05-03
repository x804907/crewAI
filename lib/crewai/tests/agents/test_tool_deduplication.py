from unittest.mock import MagicMock, patch, call
import pytest
from crewai.agents.tool_deduplication import (
    generate_call_hash,
    ToolCallCache,
    ToolCallRecord,
    ToolCallStatus,
    ToolCallSkipReason,
    ToolDeduplicationConfig,
)
from crewai.events.types.tool_usage_events import (
    DeduplicationSource,
    ToolUsageSkippedEvent,
)


class TestGenerateCallHash:
    def test_basic_hash_generation(self):
        hash1 = generate_call_hash("test_tool", {"arg1": "value1"})
        assert "test_tool" in hash1
        assert "arg1" in hash1

    def test_hash_consistency_with_dict_args(self):
        hash1 = generate_call_hash("test_tool", {"arg1": "value1", "arg2": "value2"})
        hash2 = generate_call_hash("test_tool", {"arg2": "value2", "arg1": "value1"})
        assert hash1 == hash2

    def test_hash_consistency_with_string_args(self):
        hash1 = generate_call_hash("test_tool", '{"arg1": "value1"}')
        hash2 = generate_call_hash("test_tool", {"arg1": "value1"})
        assert hash1 == hash2

    def test_hash_with_none_args(self):
        hash1 = generate_call_hash("test_tool", None)
        hash2 = generate_call_hash("test_tool", {})
        assert hash1 == hash2

    def test_hash_with_empty_dict(self):
        hash1 = generate_call_hash("test_tool", {})
        hash2 = generate_call_hash("test_tool", None)
        assert hash1 == hash2
        assert ":{}" in hash1

    def test_hash_different_tools(self):
        hash1 = generate_call_hash("tool1", {"arg": "value"})
        hash2 = generate_call_hash("tool2", {"arg": "value"})
        assert hash1 != hash2

    def test_hash_different_args(self):
        hash1 = generate_call_hash("test_tool", {"arg": "value1"})
        hash2 = generate_call_hash("test_tool", {"arg": "value2"})
        assert hash1 != hash2

    def test_hash_with_sanitized_tool_name(self):
        hash1 = generate_call_hash("Test Tool", {"arg": "value"})
        hash2 = generate_call_hash("test_tool", {"arg": "value"})
        assert hash1 == hash2


class TestToolCallRecord:
    def test_generate_hash_uses_generate_call_hash(self):
        record = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
            max_retries=3,
        )
        expected_hash = generate_call_hash("test_tool", {"arg1": "value1"})
        assert record.call_hash == expected_hash

    def test_hash_consistency(self):
        record1 = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg1": "value1", "arg2": "value2"},
            max_retries=3,
        )
        record2 = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg2": "value2", "arg1": "value1"},
            max_retries=3,
        )
        assert record1.call_hash == record2.call_hash

    def test_hash_different_tools(self):
        record1 = ToolCallRecord(
            tool_name="tool1",
            tool_args={"arg1": "value1"},
            max_retries=3,
        )
        record2 = ToolCallRecord(
            tool_name="tool2",
            tool_args={"arg1": "value1"},
            max_retries=3,
        )
        assert record1.call_hash != record2.call_hash

    def test_hash_different_args(self):
        record1 = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
            max_retries=3,
        )
        record2 = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg1": "value2"},
            max_retries=3,
        )
        assert record1.call_hash != record2.call_hash

    def test_can_retry(self):
        record = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
            max_retries=3,
        )
        assert record.can_retry() is True
        record.increment_retry()
        assert record.can_retry() is True
        record.increment_retry()
        assert record.can_retry() is True
        record.increment_retry()
        assert record.can_retry() is False

    def test_mark_success(self):
        record = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
            max_retries=3,
        )
        record.mark_success("test_result")
        assert record.status == ToolCallStatus.SUCCESS
        assert record.result == "test_result"
        assert record.finished_at is not None
        assert record.error is None

    def test_mark_failed(self):
        record = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
            max_retries=3,
        )
        test_error = Exception("test error")
        record.mark_failed(test_error)
        assert record.status == ToolCallStatus.FAILED
        assert record.error == test_error
        assert record.finished_at is not None

    def test_mark_deduplicated(self):
        record = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
            max_retries=3,
        )
        record.mark_deduplicated("cached_result")
        assert record.status == ToolCallStatus.DEDUPLICATED
        assert record.result == "cached_result"
        assert record.skip_reason == ToolCallSkipReason.DEDUPLICATED_SAME_CALL

    def test_mark_skipped(self):
        record = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
            max_retries=3,
        )
        record.mark_skipped(ToolCallSkipReason.MAX_RETRIES_EXCEEDED)
        assert record.status == ToolCallStatus.SKIPPED
        assert record.skip_reason == ToolCallSkipReason.MAX_RETRIES_EXCEEDED


class TestToolDeduplicationConfig:
    def test_default_config(self):
        config = ToolDeduplicationConfig()
        assert config.enabled is False
        assert config.max_retries == 3
        assert config.reuse_success_only is True
        assert config.scope == "crew"
        assert config.cache_failed_calls is False

    def test_custom_config(self):
        config = ToolDeduplicationConfig(
            enabled=True,
            max_retries=5,
            reuse_success_only=False,
            scope="task",
            cache_failed_calls=True,
        )
        assert config.enabled is True
        assert config.max_retries == 5
        assert config.reuse_success_only is False
        assert config.scope == "task"
        assert config.cache_failed_calls is True


class TestToolCallCache:
    def test_get_disabled(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=False))
        record = cache.get("test_tool", {"arg1": "value1"})
        assert record is None

    def test_get_by_hash_disabled(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=False))
        record = cache.get_by_hash("test_hash")
        assert record is None

    def test_create_and_get_success_record(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )
        record.mark_success("test_result")
        cache.update_record(record)

        retrieved = cache.get("test_tool", {"arg1": "value1"})
        assert retrieved is not None
        assert retrieved.status == ToolCallStatus.SUCCESS
        assert retrieved.result == "test_result"

    def test_get_by_hash_success(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )
        record.mark_success("test_result")
        cache.update_record(record)

        retrieved = cache.get_by_hash(record.call_hash)
        assert retrieved is not None
        assert retrieved.status == ToolCallStatus.SUCCESS

    def test_different_args_not_matched(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )
        record.mark_success("test_result")
        cache.update_record(record)

        retrieved = cache.get("test_tool", {"arg1": "value2"})
        assert retrieved is None

    def test_create_record_with_string_args(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            tool_args='{"arg1": "value1"}',
        )
        assert record.tool_args == {"arg1": "value1"}

    def test_create_record_with_none_args(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            tool_args=None,
        )
        assert record.tool_args == {}
        assert ":{}" in record.call_hash

    def test_update_record_by_hash_success(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )

        result = cache.update_record_by_hash(
            call_hash=record.call_hash,
            status=ToolCallStatus.SUCCESS,
            result="test_result",
        )
        assert result is True

        retrieved = cache.get_by_hash(record.call_hash)
        assert retrieved is not None
        assert retrieved.status == ToolCallStatus.SUCCESS
        assert retrieved.result == "test_result"

    def test_retry_count_enforcement_max_retries_3(self):
        max_retries = 3
        cache = ToolCallCache(
            config=ToolDeduplicationConfig(
                enabled=True,
                max_retries=max_retries,
                cache_failed_calls=True,
            )
        )

        execution_count = 0

        def simulate_execution():
            nonlocal execution_count
            deduplication_record = cache.get("test_tool", {"arg": "value"})

            if deduplication_record:
                retry_count = deduplication_record.retry_count

                if deduplication_record.status == ToolCallStatus.SUCCESS:
                    return ("DEDUPLICATED", "Reusing cached result")
                elif deduplication_record.status == ToolCallStatus.FAILED:
                    if retry_count >= max_retries:
                        return ("SKIP", "Max retries exceeded")
                    else:
                        deduplication_record.increment_retry()
                        execution_count += 1
                        deduplication_record.mark_failed(Exception("Failed"))
                        cache.update_record(deduplication_record)
                        return ("EXECUTE", "Retry")
            else:
                record = cache.create_record(
                    tool_name="test_tool",
                    tool_args={"arg": "value"},
                )
                record.retry_count = 1
                execution_count += 1
                record.mark_failed(Exception("First attempt failed"))
                cache.update_record(record)
                return ("EXECUTE", "First attempt")

        results = []
        for _ in range(6):
            status, _ = simulate_execution()
            results.append(status)

        execute_count = sum(1 for s in results if s == "EXECUTE")
        skip_count = sum(1 for s in results if s == "SKIP")

        assert execute_count == max_retries
        assert skip_count >= 1

    def test_retry_count_enforcement_max_retries_2(self):
        max_retries = 2
        cache = ToolCallCache(
            config=ToolDeduplicationConfig(
                enabled=True,
                max_retries=max_retries,
                cache_failed_calls=True,
            )
        )

        execution_count = 0

        def simulate_execution():
            nonlocal execution_count
            deduplication_record = cache.get("test_tool", {"arg": "value"})

            if deduplication_record:
                retry_count = deduplication_record.retry_count

                if deduplication_record.status == ToolCallStatus.SUCCESS:
                    return ("DEDUPLICATED", "Reusing cached result")
                elif deduplication_record.status == ToolCallStatus.FAILED:
                    if retry_count >= max_retries:
                        return ("SKIP", "Max retries exceeded")
                    else:
                        deduplication_record.increment_retry()
                        execution_count += 1
                        deduplication_record.mark_failed(Exception("Failed"))
                        cache.update_record(deduplication_record)
                        return ("EXECUTE", "Retry")
            else:
                record = cache.create_record(
                    tool_name="test_tool",
                    tool_args={"arg": "value"},
                )
                record.retry_count = 1
                execution_count += 1
                record.mark_failed(Exception("First attempt failed"))
                cache.update_record(record)
                return ("EXECUTE", "First attempt")

        results = []
        for _ in range(5):
            status, _ = simulate_execution()
            results.append(status)

        execute_count = sum(1 for s in results if s == "EXECUTE")
        skip_count = sum(1 for s in results if s == "SKIP")

        assert execute_count == max_retries
        assert skip_count >= 1

    def test_cache_failed_calls_enabled(self):
        cache = ToolCallCache(
            config=ToolDeduplicationConfig(
                enabled=True,
                max_retries=2,
                cache_failed_calls=True,
            )
        )
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )
        record.mark_failed(Exception("error1"))
        cache.update_record(record)

        retrieved = cache.get("test_tool", {"arg1": "value1"})
        assert retrieved is not None
        assert retrieved.status == ToolCallStatus.FAILED

    def test_cache_failed_calls_disabled_can_retry(self):
        cache = ToolCallCache(
            config=ToolDeduplicationConfig(
                enabled=True,
                max_retries=2,
                cache_failed_calls=False,
            )
        )
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )
        record.mark_failed(Exception("error1"))
        cache.update_record(record)

        retrieved = cache.get("test_tool", {"arg1": "value1"})
        assert retrieved is None

    def test_clear_cache(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        cache.create_record(
            tool_name="test_tool1",
            tool_args={"arg1": "value1"},
        )
        cache.create_record(
            tool_name="test_tool2",
            tool_args={"arg1": "value1"},
        )

        stats = cache.get_stats()
        assert stats["total_calls"] == 2

        cache.clear()

        stats = cache.get_stats()
        assert stats["total_calls"] == 0

    def test_get_stats(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))

        record1 = cache.create_record(
            tool_name="test_tool1",
            tool_args={"arg1": "value1"},
        )
        record1.mark_success("result1")
        cache.update_record(record1)

        record2 = cache.create_record(
            tool_name="test_tool2",
            tool_args={"arg1": "value1"},
        )
        record2.mark_failed(Exception("error"))
        cache.update_record(record2)

        stats = cache.get_stats()
        assert stats["total_calls"] == 2
        assert stats["success"] == 1
        assert stats["failed"] == 1
        assert stats["enabled"] is True
        assert stats["max_retries"] == 3

    def test_empty_args_hash_consistency(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))

        record1 = cache.create_record(
            tool_name="test_tool",
            tool_args={},
        )
        record1.mark_success("result1")
        cache.update_record(record1)

        record2 = cache.create_record(
            tool_name="test_tool",
            tool_args=None,
        )

        assert record1.call_hash == record2.call_hash

        retrieved = cache.get("test_tool", {})
        assert retrieved is not None
        assert retrieved.result == "result1"

    def test_string_args_hash_consistency(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))

        record1 = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg": "value"},
        )
        record1.mark_success("result1")
        cache.update_record(record1)

        hash_from_dict = generate_call_hash("test_tool", {"arg": "value"})
        hash_from_string = generate_call_hash("test_tool", '{"arg": "value"}')

        assert hash_from_dict == hash_from_string

        record2 = cache.create_record(
            tool_name="test_tool",
            tool_args='{"arg": "value"}',
        )

        assert record1.call_hash == record2.call_hash
