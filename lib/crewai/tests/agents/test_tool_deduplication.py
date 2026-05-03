from unittest.mock import MagicMock, patch, call
import pytest
from crewai.agents.tool_deduplication import (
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


class TestToolCallRecord:
    def test_generate_hash(self):
        record = ToolCallRecord(
            tool_name="test_tool",
            tool_args={"arg1": "value1", "arg2": "value2"},
            max_retries=3,
        )
        assert record.call_hash is not None
        assert len(record.call_hash) == 16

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

    def test_create_record_with_call_hash(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        custom_hash = "custom_hash_12345678"
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
            call_hash=custom_hash,
        )
        assert record.call_hash == custom_hash

        retrieved = cache.get_by_hash(custom_hash)
        assert retrieved is not None
        assert retrieved.tool_name == "test_tool"

    def test_create_record_with_arguments_alias(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            arguments={"arg1": "value1"},
        )
        assert record.tool_args == {"arg1": "value1"}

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

    def test_update_record_by_hash_failed(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )

        result = cache.update_record_by_hash(
            call_hash=record.call_hash,
            status=ToolCallStatus.FAILED,
            error="test error",
        )
        assert result is True

        retrieved = cache.get_by_hash(record.call_hash)
        assert retrieved is not None
        assert retrieved.status == ToolCallStatus.FAILED

    def test_update_record_by_hash_not_found(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        result = cache.update_record_by_hash(
            call_hash="non_existent_hash",
            status=ToolCallStatus.SUCCESS,
            result="test_result",
        )
        assert result is False

    def test_failed_call_can_retry(self):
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

    def test_failed_call_exceeds_retries(self):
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
        record.increment_retry()
        record.increment_retry()
        record.mark_failed(Exception("error1"))
        cache.update_record(record)

        retrieved = cache.get("test_tool", {"arg1": "value1"})
        assert retrieved is not None
        assert retrieved.status == ToolCallStatus.FAILED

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

    def test_reuse_success_only_false(self):
        cache = ToolCallCache(
            config=ToolDeduplicationConfig(
                enabled=True,
                reuse_success_only=False,
            )
        )
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )
        record.mark_success("test_result")
        cache.update_record(record)

        retrieved = cache.get("test_tool", {"arg1": "value1"})
        assert retrieved is not None

    def test_cached_status_returned(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )
        record.mark_cached("cached_result")
        cache.update_record(record)

        retrieved = cache.get("test_tool", {"arg1": "value1"})
        assert retrieved is not None
        assert retrieved.status == ToolCallStatus.CACHED

    def test_skipped_status_returned(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )
        record.mark_skipped(ToolCallSkipReason.MAX_RETRIES_EXCEEDED)
        cache.update_record(record)

        retrieved = cache.get("test_tool", {"arg1": "value1"})
        assert retrieved is not None
        assert retrieved.status == ToolCallStatus.SKIPPED

    def test_deduplicated_status_returned(self):
        cache = ToolCallCache(config=ToolDeduplicationConfig(enabled=True))
        record = cache.create_record(
            tool_name="test_tool",
            tool_args={"arg1": "value1"},
        )
        record.mark_deduplicated("deduplicated_result")
        cache.update_record(record)

        retrieved = cache.get("test_tool", {"arg1": "value1"})
        assert retrieved is not None
        assert retrieved.status == ToolCallStatus.DEDUPLICATED
