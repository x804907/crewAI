"""Tests for context compression and memory pollution control.

This test module verifies the context compression functionality which:
- Deduplicates repeated information in task outputs
- Compresses long tool outputs
- Marks failed/low-confidence tool results
- Preserves source, role, task stage, and confidence metadata
- Falls back to legacy behavior when disabled
"""

from __future__ import annotations

import pytest
from crewai.tasks.output_format import OutputFormat
from crewai.tasks.task_output import TaskOutput
from crewai.utilities.context_compressor import (
    ConfidenceLevel,
    ContextCompressionConfig,
    ContextCompressor,
    ContextItem,
)
from crewai.utilities.formatter import (
    aggregate_raw_outputs_from_task_outputs,
    aggregate_raw_outputs_from_tasks,
)


class TestContextCompressionConfig:
    """Tests for ContextCompressionConfig."""

    def test_default_config(self):
        """Test that default config has compression disabled."""
        config = ContextCompressionConfig()
        assert config.enabled is False
        assert config.deduplicate is True
        assert config.compress_long_outputs is True
        assert config.mark_failed_results is True
        assert config.max_output_length == 2000
        assert config.compression_ratio == 0.3

    def test_custom_config(self):
        """Test custom configuration settings."""
        config = ContextCompressionConfig(
            enabled=True,
            deduplicate=False,
            compress_long_outputs=False,
            mark_failed_results=False,
            max_output_length=500,
            compression_ratio=0.5,
        )
        assert config.enabled is True
        assert config.deduplicate is False
        assert config.compress_long_outputs is False
        assert config.mark_failed_results is False
        assert config.max_output_length == 500
        assert config.compression_ratio == 0.5


class TestContextItem:
    """Tests for ContextItem."""

    def test_context_item_creation(self):
        """Test creating a context item."""
        item = ContextItem(
            source="task_output",
            role="researcher",
            content="This is the research result.",
            confidence=ConfidenceLevel.HIGH,
            task_stage="context_output",
            metadata={"task_name": "Research Task"},
        )
        assert item.source == "task_output"
        assert item.role == "researcher"
        assert item.content == "This is the research result."
        assert item.confidence == ConfidenceLevel.HIGH
        assert item.task_stage == "context_output"
        assert item.metadata == {"task_name": "Research Task"}
        assert item.is_compressed is False
        assert item.original_length == 0

    def test_context_item_to_string_with_metadata(self):
        """Test converting context item to string with metadata."""
        item = ContextItem(
            source="task_output",
            role="writer",
            content="The article is about AI.",
            confidence=ConfidenceLevel.HIGH,
            task_stage="context_output",
            metadata={"key": "value"},
        )
        result = item.to_string(include_metadata=True)
        assert "[CONTEXT_OUTPUT]" in result
        assert "writer" in result
        assert "The article is about AI." in result
        assert "[METADATA]" in result
        assert "key: value" in result

    def test_context_item_to_string_without_metadata(self):
        """Test converting context item to string without metadata."""
        item = ContextItem(
            source="message",
            role="tool",
            content="Tool result here.",
            confidence=ConfidenceLevel.LOW,
            task_stage="conversation",
            metadata={"tool_name": "search"},
        )
        result = item.to_string(include_metadata=False)
        assert "[CONVERSATION]" in result
        assert "CONFIDENCE: LOW" in result
        assert "[METADATA]" not in result

    def test_context_item_with_compressed_flag(self):
        """Test context item with is_compressed flag."""
        item = ContextItem(
            source="task_output",
            role="analyst",
            content="Compressed content",
            confidence=ConfidenceLevel.HIGH,
            is_compressed=True,
            original_length=5000,
        )
        result = item.to_string()
        assert "[COMPRESSED (original: 5000 chars)]" in result

    def test_context_item_with_failed_confidence(self):
        """Test context item with failed confidence level."""
        item = ContextItem(
            source="message",
            role="tool",
            content="Error executing tool: something went wrong",
            confidence=ConfidenceLevel.FAILED,
            task_stage="tool_execution",
        )
        result = item.to_string()
        assert "CONFIDENCE: FAILED" in result


class TestContextCompressor:
    """Tests for ContextCompressor."""

    def test_compressor_initialization(self):
        """Test compressor initialization."""
        config = ContextCompressionConfig(enabled=True)
        compressor = ContextCompressor(config)
        assert compressor.config == config
        assert compressor._seen_hashes == set()

    def test_hash_content(self):
        """Test content hashing."""
        compressor = ContextCompressor(ContextCompressionConfig(enabled=True))
        hash1 = compressor._hash_content("test content")
        hash2 = compressor._hash_content("test content")
        hash3 = compressor._hash_content("different content")
        assert hash1 == hash2
        assert hash1 != hash3

    def test_is_duplicate_with_deduplication_enabled(self):
        """Test duplicate detection when deduplication is enabled."""
        config = ContextCompressionConfig(enabled=True, deduplicate=True)
        compressor = ContextCompressor(config)

        assert compressor._is_duplicate("content 1") is False
        assert compressor._is_duplicate("content 1") is True
        assert compressor._is_duplicate("content 2") is False
        assert compressor._is_duplicate("  CONTENT 1  ") is True

    def test_is_duplicate_with_deduplication_disabled(self):
        """Test that duplicate detection is skipped when disabled."""
        config = ContextCompressionConfig(enabled=True, deduplicate=False)
        compressor = ContextCompressor(config)

        assert compressor._is_duplicate("content 1") is False
        assert compressor._is_duplicate("content 1") is False

    def test_detect_failure_with_error_indicators(self):
        """Test failure detection with various error patterns."""
        compressor = ContextCompressor(ContextCompressionConfig(enabled=True))

        test_cases = [
            ("Error executing tool: connection failed", True),
            ("Tool execution blocked by hook. Tool: search", True),
            ("Tool 'search' has reached its usage limit of 5 times", True),
            ("Tool not found", True),
            ("Exception: something went wrong", True),
            ("Traceback (most recent call last):\n  File ...", True),
            ("Normal successful result", False),
            ("Everything worked fine", False),
        ]

        for content, expected_is_failed in test_cases:
            is_failed, _ = compressor._detect_failure(content)
            assert is_failed == expected_is_failed, f"Failed for: {content[:50]}"

    def test_reset_clears_seen_hashes(self):
        """Test that reset() clears the seen hashes set."""
        compressor = ContextCompressor(ContextCompressionConfig(enabled=True))
        compressor._is_duplicate("test content")
        assert len(compressor._seen_hashes) > 0

        compressor.reset()
        assert compressor._seen_hashes == set()

    def test_compress_content_short_content_not_compressed(self):
        """Test that short content is not compressed."""
        config = ContextCompressionConfig(
            enabled=True, compress_long_outputs=True, max_output_length=100
        )
        compressor = ContextCompressor(config)

        short_content = "This is a short content."
        result = compressor._compress_content(short_content)
        assert result == short_content

    def test_compress_content_long_content_compressed(self):
        """Test that long content is compressed."""
        config = ContextCompressionConfig(
            enabled=True, compress_long_outputs=True, max_output_length=50
        )
        compressor = ContextCompressor(config)

        long_content = "This is a very important result. " * 20
        assert len(long_content) > 50

        result = compressor._compress_content(long_content)
        assert len(result) < len(long_content)

    def test_compress_content_with_key_phrases(self):
        """Test that key phrases are preserved during compression."""
        config = ContextCompressionConfig(
            enabled=True,
            compress_long_outputs=True,
            max_output_length=50,
            preserve_key_phrases=["CRITICAL_DATA", "IMPORTANT_RESULT"],
        )
        compressor = ContextCompressor(config)

        long_content = (
            "Some filler text here. " * 10
            + "CRITICAL_DATA: value=42 "
            + "More filler text. " * 10
            + "IMPORTANT_RESULT: success=true "
            + "Even more filler." * 5
        )

        result = compressor._compress_content(long_content)
        assert "CRITICAL_DATA" in result
        assert "IMPORTANT_RESULT" in result

    def test_compress_content_disabled(self):
        """Test that compression is skipped when disabled."""
        config = ContextCompressionConfig(
            enabled=True, compress_long_outputs=False, max_output_length=10
        )
        compressor = ContextCompressor(config)

        long_content = "This is definitely longer than 10 characters."
        result = compressor._compress_content(long_content)
        assert result == long_content


class TestContextCompressorWithTaskOutputs:
    """Tests for ContextCompressor processing TaskOutput objects."""

    def create_task_output(
        self, raw: str, agent: str = "test_agent", description: str = "Test task"
    ) -> TaskOutput:
        """Helper to create a TaskOutput."""
        return TaskOutput(
            description=description,
            raw=raw,
            agent=agent,
            output_format=OutputFormat.RAW,
            messages=[],
        )

    def test_process_task_output_basic(self):
        """Test processing a basic task output."""
        config = ContextCompressionConfig(enabled=True)
        compressor = ContextCompressor(config)

        task_output = self.create_task_output(
            raw="This is the task result.",
            agent="researcher",
            description="Research task description",
        )

        item = compressor.process_task_output(task_output)

        assert item is not None
        assert item.source == "task_output"
        assert item.role == "researcher"
        assert item.content == "This is the task result."
        assert item.confidence == ConfidenceLevel.HIGH
        assert "researcher" in item.metadata["agent"]

    def test_process_task_output_duplicate_skipped(self):
        """Test that duplicate task outputs are skipped."""
        config = ContextCompressionConfig(enabled=True, deduplicate=True)
        compressor = ContextCompressor(config)

        task_output1 = self.create_task_output(raw="Duplicate content")
        task_output2 = self.create_task_output(raw="Duplicate content")
        task_output3 = self.create_task_output(raw="Different content")

        item1 = compressor.process_task_output(task_output1)
        item2 = compressor.process_task_output(task_output2)
        item3 = compressor.process_task_output(task_output3)

        assert item1 is not None
        assert item2 is None
        assert item3 is not None

    def test_process_task_output_with_failure(self):
        """Test that failed task outputs are marked correctly."""
        config = ContextCompressionConfig(enabled=True, mark_failed_results=True)
        compressor = ContextCompressor(config)

        failed_output = self.create_task_output(
            raw="Error executing tool: connection timed out",
            agent="tool_user",
        )

        item = compressor.process_task_output(failed_output)

        assert item is not None
        assert item.confidence == ConfidenceLevel.FAILED
        assert "FAILED RESULT" in item.content

    def test_process_task_output_compression_disabled_returns_none(self):
        """Test that process_task_output returns None when compression is disabled."""
        config = ContextCompressionConfig(enabled=False)
        compressor = ContextCompressor(config)

        task_output = self.create_task_output(raw="Some content")
        item = compressor.process_task_output(task_output)

        assert item is None


class TestFormatterIntegration:
    """Tests for formatter integration with context compression."""

    def create_task_output(self, raw: str, agent: str = "agent") -> TaskOutput:
        return TaskOutput(
            description=f"Task for {agent}",
            raw=raw,
            agent=agent,
            output_format=OutputFormat.RAW,
        )

    def test_aggregate_without_compression_config(self):
        """Test that legacy behavior is preserved when no config is passed."""
        outputs = [
            self.create_task_output(raw="Output 1", agent="agent1"),
            self.create_task_output(raw="Output 2", agent="agent2"),
        ]

        result = aggregate_raw_outputs_from_task_outputs(outputs)

        assert "Output 1" in result
        assert "Output 2" in result
        assert "----------" in result

    def test_aggregate_with_compression_disabled(self):
        """Test that legacy behavior is used when compression is disabled in config."""
        config = ContextCompressionConfig(enabled=False)
        outputs = [
            self.create_task_output(raw="Output A"),
            self.create_task_output(raw="Output B"),
        ]

        result = aggregate_raw_outputs_from_task_outputs(outputs, compression_config=config)

        assert "Output A" in result
        assert "Output B" in result
        assert "----------" in result

    def test_aggregate_with_compression_enabled(self):
        """Test that compression is applied when enabled."""
        config = ContextCompressionConfig(enabled=True)
        outputs = [
            self.create_task_output(raw="First output"),
            self.create_task_output(raw="Second output"),
        ]

        result = aggregate_raw_outputs_from_task_outputs(outputs, compression_config=config)

        assert "OPTIMIZED CONTEXT" in result
        assert "First output" in result
        assert "Second output" in result

    def test_aggregate_with_duplicates_deduplicated(self):
        """Test that duplicates are removed when compression is enabled."""
        config = ContextCompressionConfig(enabled=True, deduplicate=True)
        outputs = [
            self.create_task_output(raw="Same content here"),
            self.create_task_output(raw="Same content here"),
            self.create_task_output(raw="Different content"),
        ]

        result = aggregate_raw_outputs_from_task_outputs(outputs, compression_config=config)

        assert "Same content here" in result
        assert "Different content" in result
        assert result.count("Same content here") == 1

    def test_aggregate_with_long_outputs_compressed(self):
        """Test that long outputs are compressed."""
        config = ContextCompressionConfig(
            enabled=True,
            compress_long_outputs=True,
            max_output_length=100,
        )
        long_content = "This is a very long output. " * 20
        assert len(long_content) > 100

        outputs = [self.create_task_output(raw=long_content)]

        result = aggregate_raw_outputs_from_task_outputs(outputs, compression_config=config)

        assert "COMPRESSED" in result
        assert len(result) < len(long_content) + 500

    def test_aggregate_with_failed_results_marked(self):
        """Test that failed results are clearly marked."""
        config = ContextCompressionConfig(
            enabled=True,
            mark_failed_results=True,
        )
        outputs = [
            self.create_task_output(raw="Success result"),
            self.create_task_output(raw="Error executing tool: failed"),
        ]

        result = aggregate_raw_outputs_from_task_outputs(outputs, compression_config=config)

        assert "Success result" in result
        assert "FAILED" in result
        assert "CONFIDENCE" in result


class TestCompressionEdgeCases:
    """Tests for edge cases in context compression."""

    def test_empty_task_outputs_list(self):
        """Test handling of empty task outputs list."""
        config = ContextCompressionConfig(enabled=True)
        result = aggregate_raw_outputs_from_task_outputs([], compression_config=config)
        assert result == ""

    def test_task_output_with_empty_raw(self):
        """Test handling of task output with empty raw content."""
        config = ContextCompressionConfig(enabled=True)
        empty_output = TaskOutput(
            description="Empty task",
            raw="",
            agent="test",
            output_format=OutputFormat.RAW,
        )
        result = aggregate_raw_outputs_from_task_outputs(
            [empty_output], compression_config=config
        )
        assert "OPTIMIZED CONTEXT" in result

    def test_multiple_identical_outputs(self):
        """Test that multiple identical outputs are deduplicated."""
        config = ContextCompressionConfig(enabled=True, deduplicate=True)
        outputs = [
            TaskOutput(description="T1", raw="Same", agent="A1", output_format=OutputFormat.RAW),
            TaskOutput(description="T2", raw="Same", agent="A2", output_format=OutputFormat.RAW),
            TaskOutput(description="T3", raw="Same", agent="A3", output_format=OutputFormat.RAW),
        ]
        result = aggregate_raw_outputs_from_task_outputs(outputs, compression_config=config)
        assert result.count("Same") == 1

    def test_preserve_key_information(self):
        """Test that key information is preserved after compression."""
        config = ContextCompressionConfig(
            enabled=True,
            compress_long_outputs=True,
            max_output_length=50,
            preserve_key_phrases=["FINAL_ANSWER", "CRITICAL"],
        )
        long_content = (
            "Filler text. " * 20
            + "FINAL_ANSWER: The answer is 42. "
            + "More filler. " * 10
            + "CRITICAL: This must be preserved. "
            + "Even more filler." * 5
        )
        outputs = [
            TaskOutput(
                description="Test",
                raw=long_content,
                agent="agent",
                output_format=OutputFormat.RAW,
            )
        ]
        result = aggregate_raw_outputs_from_task_outputs(outputs, compression_config=config)
        assert "FINAL_ANSWER" in result
        assert "CRITICAL" in result
        assert "42" in result


class TestConfidenceLevel:
    """Tests for ConfidenceLevel enum."""

    def test_confidence_level_values(self):
        """Test confidence level enum values."""
        assert ConfidenceLevel.HIGH.value == "high"
        assert ConfidenceLevel.MEDIUM.value == "medium"
        assert ConfidenceLevel.LOW.value == "low"
        assert ConfidenceLevel.FAILED.value == "failed"

    def test_confidence_level_string_comparison(self):
        """Test that confidence levels can be compared as strings."""
        assert str(ConfidenceLevel.HIGH) == "high"
        assert ConfidenceLevel.HIGH == "high"
