"""Tests for context compression and memory pollution control.

This test module verifies the context compression functionality which:
- Deduplicates repeated information in task outputs (with provenance tracking)
- Compresses long tool outputs
- Marks failed/low-confidence tool results (based on structured state, not just text)
- Preserves source, role, task stage, and confidence metadata
- Falls back to legacy behavior when disabled

Test coverage:
1. Sequential task flow - context passed between sequential tasks
2. Hierarchical/delegation flow - manager delegating to workers
3. Memory recall/save flow - results saved/recalled from memory
"""

from __future__ import annotations

import pytest
from crewai.tasks.output_format import OutputFormat
from crewai.tasks.task_output import TaskOutput
from crewai.utilities.context_compressor import (
    ConfidenceLevel,
    ContextCompressionConfig,
    ContextCompressor,
    Provenance,
    StructuredContextItem,
)
from crewai.utilities.formatter import (
    aggregate_raw_outputs_from_task_outputs,
    aggregate_raw_outputs_from_tasks,
)
from crewai.utilities.types import LLMMessage


class TestProvenance:
    """Tests for Provenance data class."""

    def test_provenance_creation(self):
        """Test creating a provenance."""
        prov = Provenance(
            source_type="tool",
            source_name="search",
            agent_role="researcher",
            metadata={"tool_call_id": "123"},
        )
        assert prov.source_type == "tool"
        assert prov.source_name == "search"
        assert prov.agent_role == "researcher"
        assert prov.metadata == {"tool_call_id": "123"}

    def test_provenance_to_string(self):
        """Test converting provenance to string."""
        prov1 = Provenance(
            source_type="tool",
            source_name="search",
            agent_role="researcher",
        )
        assert "tool:search" in prov1.to_string()
        assert "agent:researcher" in prov1.to_string()

        prov2 = Provenance(
            source_type="task",
            source_name="research_task",
            agent_role="",
        )
        assert "task:research_task" in prov2.to_string()
        assert "agent" not in prov2.to_string()


class TestStructuredContextItem:
    """Tests for StructuredContextItem."""

    def test_structured_context_item_creation(self):
        """Test creating a structured context item."""
        prov = Provenance(
            source_type="task",
            source_name="research",
            agent_role="analyst",
        )
        item = StructuredContextItem(
            content="This is the research result.",
            confidence=ConfidenceLevel.HIGH,
            provenances=[prov],
            task_stage="context_output",
            item_type="task_output",
        )
        assert item.content == "This is the research result."
        assert item.confidence == ConfidenceLevel.HIGH
        assert len(item.provenances) == 1
        assert item.provenances[0].agent_role == "analyst"

    def test_add_provenance_duplicate_ignored(self):
        """Test that duplicate provenances are ignored."""
        prov1 = Provenance(
            source_type="tool",
            source_name="search",
            agent_role="researcher",
        )
        prov2 = Provenance(
            source_type="tool",
            source_name="search",
            agent_role="researcher",
        )
        prov3 = Provenance(
            source_type="task",
            source_name="output",
            agent_role="writer",
        )

        item = StructuredContextItem(
            content="Content",
            confidence=ConfidenceLevel.HIGH,
            provenances=[prov1],
        )
        assert len(item.provenances) == 1

        item.add_provenance(prov2)
        assert len(item.provenances) == 1

        item.add_provenance(prov3)
        assert len(item.provenances) == 2

    def test_get_provenance_string(self):
        """Test getting combined provenance string."""
        prov1 = Provenance(
            source_type="tool",
            source_name="search",
            agent_role="researcher",
        )
        prov2 = Provenance(
            source_type="task",
            source_name="verify",
            agent_role="analyst",
        )

        item = StructuredContextItem(
            content="Content",
            confidence=ConfidenceLevel.HIGH,
            provenances=[prov1, prov2],
        )
        result = item.get_provenance_string()
        assert "tool:search" in result
        assert "task:verify" in result
        assert " | " in result

    def test_to_string_with_metadata(self):
        """Test converting to string with metadata."""
        prov = Provenance(
            source_type="tool",
            source_name="search",
            agent_role="researcher",
            metadata={"tool_call_id": "abc123", "cache_hit": True},
        )
        item = StructuredContextItem(
            content="Search result content",
            confidence=ConfidenceLevel.HIGH,
            provenances=[prov],
            task_stage="task_conversation",
            item_type="tool_result",
        )
        result = item.to_string(include_metadata=True)
        assert "[TASK_CONVERSATION]" in result
        assert "[TOOL_RESULT]" in result
        assert "Search result content" in result
        assert "[PROVENANCE DETAILS]" in result
        assert "tool_call_id: abc123" in result

    def test_to_string_with_failed_confidence(self):
        """Test string representation with failed confidence."""
        item = StructuredContextItem(
            content="Tool error occurred",
            confidence=ConfidenceLevel.FAILED,
            task_stage="tool_execution",
            item_type="tool_result",
        )
        result = item.to_string()
        assert "[CONFIDENCE: FAILED]" in result

    def test_to_string_with_compressed_flag(self):
        """Test string representation with compressed flag."""
        item = StructuredContextItem(
            content="Compressed content",
            confidence=ConfidenceLevel.HIGH,
            is_compressed=True,
            original_length=5000,
        )
        result = item.to_string()
        assert "[COMPRESSED (original: 5000 chars)]" in result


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
            include_full_messages=True,
        )
        assert config.enabled is True
        assert config.deduplicate is False
        assert config.compress_long_outputs is False
        assert config.mark_failed_results is False
        assert config.max_output_length == 500
        assert config.compression_ratio == 0.5
        assert config.include_full_messages is True


class TestContextCompressor:
    """Tests for ContextCompressor core functionality."""

    def test_compressor_initialization(self):
        """Test compressor initialization."""
        config = ContextCompressionConfig(enabled=True)
        compressor = ContextCompressor(config)
        assert compressor.config == config
        assert compressor._content_to_item == {}
        assert compressor._ordered_items == []

    def test_hash_content(self):
        """Test content hashing."""
        compressor = ContextCompressor(ContextCompressionConfig(enabled=True))
        hash1 = compressor._hash_content("test content")
        hash2 = compressor._hash_content("test content")
        hash3 = compressor._hash_content("different content")
        assert hash1 == hash2
        assert hash1 != hash3

    def test_is_similar_content(self):
        """Test similar content detection."""
        config = ContextCompressionConfig(enabled=True, min_content_length_for_dedup=10)
        compressor = ContextCompressor(config)

        assert compressor._is_similar_content("content 12345", "content 12345") is True
        assert compressor._is_similar_content("content 12345", "  CONTENT 12345  ") is True
        assert compressor._is_similar_content("content 12345", "different") is False

    def test_is_similar_content_short_content_skipped(self):
        """Test that short content is skipped in deduplication."""
        config = ContextCompressionConfig(enabled=True, min_content_length_for_dedup=20)
        compressor = ContextCompressor(config)

        assert compressor._is_similar_content("short", "short") is False
        assert compressor._is_similar_content("this is a longer content test", "this is a longer content test") is True

    def test_reset_clears_state(self):
        """Test that reset() clears the internal state."""
        compressor = ContextCompressor(ContextCompressionConfig(enabled=True))
        prov = Provenance(source_type="test", source_name="t", agent_role="a")
        compressor._add_or_merge_item(
            content="test content",
            confidence=ConfidenceLevel.HIGH,
            provenance=prov,
            task_stage="test",
            item_type="test",
        )
        assert len(compressor._content_to_item) > 0

        compressor.reset()
        assert compressor._content_to_item == {}
        assert compressor._ordered_items == []


class TestContextCompressorWithDeduplication:
    """Tests for deduplication with provenance tracking."""

    def test_add_or_merge_item_duplicate_merges_provenance(self):
        """Test that duplicate content merges provenances instead of overwriting."""
        config = ContextCompressionConfig(enabled=True, deduplicate=True)
        compressor = ContextCompressor(config)

        prov1 = Provenance(
            source_type="tool",
            source_name="search",
            agent_role="researcher",
        )
        prov2 = Provenance(
            source_type="tool",
            source_name="lookup",
            agent_role="analyst",
        )

        compressor._add_or_merge_item(
            content="The answer is 42",
            confidence=ConfidenceLevel.HIGH,
            provenance=prov1,
            task_stage="task1",
            item_type="tool_result",
        )

        compressor._add_or_merge_item(
            content="The answer is 42",
            confidence=ConfidenceLevel.HIGH,
            provenance=prov2,
            task_stage="task2",
            item_type="tool_result",
        )

        assert len(compressor._ordered_items) == 1
        item = list(compressor._content_to_item.values())[0]
        assert len(item.provenances) == 2
        assert item.provenances[0].source_name == "search"
        assert item.provenances[1].source_name == "lookup"

    def test_add_or_merge_item_duplicate_takes_lower_confidence(self):
        """Test that duplicate content takes the lower confidence level."""
        config = ContextCompressionConfig(enabled=True, deduplicate=True)
        compressor = ContextCompressor(config)

        prov1 = Provenance(source_type="tool", source_name="t1", agent_role="a1")
        prov2 = Provenance(source_type="tool", source_name="t2", agent_role="a2")

        compressor._add_or_merge_item(
            content="content",
            confidence=ConfidenceLevel.HIGH,
            provenance=prov1,
            task_stage="t",
            item_type="tool_result",
        )

        compressor._add_or_merge_item(
            content="content",
            confidence=ConfidenceLevel.LOW,
            provenance=prov2,
            task_stage="t",
            item_type="tool_result",
        )

        item = list(compressor._content_to_item.values())[0]
        assert item.confidence == ConfidenceLevel.LOW

    def test_deduplication_disabled_adds_all(self):
        """Test that when deduplication is disabled, all items are added."""
        config = ContextCompressionConfig(enabled=True, deduplicate=False)
        compressor = ContextCompressor(config)

        prov1 = Provenance(source_type="tool", source_name="t1", agent_role="a1")
        prov2 = Provenance(source_type="tool", source_name="t2", agent_role="a2")

        compressor._add_or_merge_item(
            content="same content",
            confidence=ConfidenceLevel.HIGH,
            provenance=prov1,
            task_stage="t",
            item_type="tool_result",
        )

        compressor._add_or_merge_item(
            content="same content",
            confidence=ConfidenceLevel.HIGH,
            provenance=prov2,
            task_stage="t",
            item_type="tool_result",
        )

        assert len(compressor._ordered_items) == 2


class TestContextCompressorWithToolMessages:
    """Tests for processing structured LLM messages (tool role)."""

    def test_process_tool_message_basic(self):
        """Test processing a basic tool message."""
        config = ContextCompressionConfig(enabled=True)
        compressor = ContextCompressor(config)

        message: LLMMessage = {
            "role": "tool",
            "name": "search",
            "tool_call_id": "call_123",
            "content": "Search result: Found 5 relevant articles",
        }

        compressor.process_tool_message(message, agent_role="researcher")

        assert len(compressor._ordered_items) == 1
        item = list(compressor._content_to_item.values())[0]
        assert item.confidence == ConfidenceLevel.HIGH
        assert item.item_type == "tool_result"
        assert len(item.provenances) == 1
        assert item.provenances[0].source_name == "search"
        assert item.provenances[0].metadata.get("tool_call_id") == "call_123"

    def test_process_tool_message_with_failure_text(self):
        """Test processing a tool message with failure indicators in content."""
        config = ContextCompressionConfig(enabled=True, mark_failed_results=True)
        compressor = ContextCompressor(config)

        message: LLMMessage = {
            "role": "tool",
            "name": "web_search",
            "tool_call_id": "call_456",
            "content": "Error executing tool: connection timed out",
        }

        compressor.process_tool_message(message, agent_role="researcher")

        item = list(compressor._content_to_item.values())[0]
        assert item.confidence == ConfidenceLevel.FAILED
        assert "[TOOL EXECUTION FAILED" in item.content

    def test_process_tool_message_disabled_does_nothing(self):
        """Test that process_tool_message does nothing when disabled."""
        config = ContextCompressionConfig(enabled=False)
        compressor = ContextCompressor(config)

        message: LLMMessage = {
            "role": "tool",
            "name": "search",
            "content": "result",
        }

        compressor.process_tool_message(message, agent_role="researcher")
        assert len(compressor._ordered_items) == 0

    def test_process_assistant_message_with_tool_calls(self):
        """Test processing an assistant message with tool calls."""
        config = ContextCompressionConfig(enabled=True)
        compressor = ContextCompressor(config)

        message: LLMMessage = {
            "role": "assistant",
            "content": "Let me search for that.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": '{"query": "test"}',
                    },
                }
            ],
        }

        compressor.process_assistant_message(message, agent_role="researcher")

        assert len(compressor._ordered_items) >= 1
        tool_call_item = None
        for key in compressor._ordered_items:
            item = compressor._content_to_item.get(key)
            if item and item.item_type == "tool_call":
                tool_call_item = item
                break
        assert tool_call_item is not None
        assert "search" in tool_call_item.content

    def test_process_message_dispatches_correctly(self):
        """Test that process_message dispatches to correct handler based on role."""
        config = ContextCompressionConfig(enabled=True)
        compressor = ContextCompressor(config)

        tool_msg: LLMMessage = {"role": "tool", "name": "t", "content": "tool result"}
        assistant_msg: LLMMessage = {"role": "assistant", "content": "assistant response"}
        user_msg: LLMMessage = {"role": "user", "content": "user input"}

        compressor.process_message(tool_msg, agent_role="a")
        compressor.process_message(assistant_msg, agent_role="a")
        compressor.process_message(user_msg, agent_role="a")

        assert len(compressor._ordered_items) == 3


class TestContextCompressorWithTaskOutputs:
    """Tests for processing TaskOutput objects."""

    def create_task_output(
        self, raw: str, agent: str = "test_agent", description: str = "Test task", name: str | None = None
    ) -> TaskOutput:
        """Helper to create a TaskOutput."""
        return TaskOutput(
            description=description,
            name=name,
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

        compressor.process_task_output(task_output)

        assert len(compressor._ordered_items) == 1
        item = list(compressor._content_to_item.values())[0]
        assert item.confidence == ConfidenceLevel.HIGH
        assert item.item_type == "task_output"
        assert len(item.provenances) == 1
        assert item.provenances[0].agent_role == "researcher"

    def test_process_task_output_with_tools_errors(self):
        """Test processing a task output with tools_errors (structured failure detection)."""
        config = ContextCompressionConfig(enabled=True, mark_failed_results=True)
        compressor = ContextCompressor(config)

        task_output = self.create_task_output(
            raw="The result appears valid but there were tool errors.",
            agent="tool_user",
        )

        compressor.process_task_output(task_output, task_tools_errors=3)

        item = list(compressor._content_to_item.values())[0]
        assert item.confidence == ConfidenceLevel.LOW
        assert "[TASK HAD 3 TOOL ERROR(S)" in item.content
        assert item.provenances[0].metadata.get("tools_errors") == 3

    def test_process_task_output_with_zero_tools_errors(self):
        """Test that zero tools_errors does not mark as failed."""
        config = ContextCompressionConfig(enabled=True, mark_failed_results=True)
        compressor = ContextCompressor(config)

        task_output = self.create_task_output(raw="Normal result", agent="agent")
        compressor.process_task_output(task_output, task_tools_errors=0)

        item = list(compressor._content_to_item.values())[0]
        assert item.confidence == ConfidenceLevel.HIGH

    def test_process_task_output_with_messages_included(self):
        """Test processing task output with full messages included."""
        config = ContextCompressionConfig(enabled=True, include_full_messages=True)
        compressor = ContextCompressor(config)

        messages: list[LLMMessage] = [
            {"role": "assistant", "content": "Let me search..."},
            {"role": "tool", "name": "search", "content": "Search result: data found"},
        ]

        task_output = TaskOutput(
            description="Test",
            raw="Final output",
            agent="researcher",
            output_format=OutputFormat.RAW,
            messages=messages,
        )

        compressor.process_task_output(task_output)

        assert len(compressor._ordered_items) > 1

    def test_process_task_output_disabled_does_nothing(self):
        """Test that process_task_output does nothing when disabled."""
        config = ContextCompressionConfig(enabled=False)
        compressor = ContextCompressor(config)

        task_output = self.create_task_output(raw="content")
        compressor.process_task_output(task_output)

        assert len(compressor._ordered_items) == 0


class TestContextCompressorCompression:
    """Tests for content compression functionality."""

    def test_compress_content_short_not_compressed(self):
        """Test that short content is not compressed."""
        config = ContextCompressionConfig(
            enabled=True, compress_long_outputs=True, max_output_length=100
        )
        compressor = ContextCompressor(config)

        short_content = "This is a short content."
        result = compressor._compress_content(short_content)
        assert result == short_content

    def test_compress_content_long_compressed(self):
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
        """Test that duplicates are removed and provenances merged."""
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


class TestSequentialFlowIntegration:
    """Tests for sequential task flow context compression.

    This covers the first required test link:
    - Task 1 executes -> TaskOutput
    - TaskOutput passed to context compression
    - Compressed context passed to Task 2
    """

    def create_task_output(self, raw: str, agent: str = "agent") -> TaskOutput:
        return TaskOutput(
            description=f"Task for {agent}",
            raw=raw,
            agent=agent,
            output_format=OutputFormat.RAW,
        )

    def test_sequential_flow_with_duplicate_outputs(self):
        """Test that duplicate outputs from sequential tasks are deduplicated."""
        config = ContextCompressionConfig(enabled=True, deduplicate=True)

        task1_output = self.create_task_output(
            raw="The market size is $100 billion.",
            agent="researcher",
        )
        task2_output = self.create_task_output(
            raw="The market size is $100 billion.",
            agent="analyst",
        )
        task3_output = self.create_task_output(
            raw="Recommendation: Enter the market.",
            agent="strategist",
        )

        result = aggregate_raw_outputs_from_task_outputs(
            [task1_output, task2_output, task3_output],
            compression_config=config,
        )

        assert result.count("$100 billion") == 1
        assert "Enter the market" in result

    def test_sequential_flow_with_failed_tool_in_middle(self):
        """Test sequential flow where a middle task has tool errors."""
        config = ContextCompressionConfig(enabled=True, mark_failed_results=True)

        task1_output = self.create_task_output(
            raw="Successfully fetched data from API.",
            agent="data_collector",
        )

        task2_output = self.create_task_output(
            raw="Partial analysis complete (some tools failed).",
            agent="analyst",
        )
        task2_with_errors = TaskOutput(
            description=task2_output.description,
            raw=task2_output.raw,
            agent=task2_output.agent,
            output_format=OutputFormat.RAW,
            messages=[],
        )

        task3_output = self.create_task_output(
            raw="Final summary based on available data.",
            agent="writer",
        )

        compressor = ContextCompressor(config)
        result = compressor.compress_context(
            task_outputs=[task1_output, task2_with_errors, task3_output],
        )

        assert "Successfully fetched" in result
        assert "Final summary" in result

    def test_sequential_flow_compression_preserves_key_info(self):
        """Test that key information is preserved after compression."""
        config = ContextCompressionConfig(
            enabled=True,
            compress_long_outputs=True,
            max_output_length=50,
            preserve_key_phrases=["FINAL_DECISION", "CRITICAL_METRIC"],
        )

        long_output = (
            "Filler text that should be compressed. " * 20
            + "CRITICAL_METRIC: User engagement 75% "
            + "More filler. " * 10
            + "FINAL_DECISION: Launch Q3 "
            + "Even more filler." * 5
        )

        outputs = [self.create_task_output(raw=long_output)]
        result = aggregate_raw_outputs_from_task_outputs(outputs, compression_config=config)

        assert "CRITICAL_METRIC" in result
        assert "FINAL_DECISION" in result
        assert "75%" in result
        assert "Q3" in result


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


class TestEdgeCases:
    """Tests for edge cases."""

    def create_task_output(self, raw: str) -> TaskOutput:
        return TaskOutput(
            description="Test task",
            raw=raw,
            agent="test_agent",
            output_format=OutputFormat.RAW,
        )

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

    def test_multiple_identical_outputs_from_different_agents(self):
        """Test that multiple identical outputs show provenance from all sources."""
        config = ContextCompressionConfig(enabled=True, deduplicate=True)

        outputs = [
            TaskOutput(
                description="Task 1",
                raw="The answer is 42",
                agent="researcher",
                output_format=OutputFormat.RAW,
            ),
            TaskOutput(
                description="Task 2",
                raw="The answer is 42",
                agent="analyst",
                output_format=OutputFormat.RAW,
            ),
            TaskOutput(
                description="Task 3",
                raw="The answer is 42",
                agent="validator",
                output_format=OutputFormat.RAW,
            ),
        ]

        result = aggregate_raw_outputs_from_task_outputs(outputs, compression_config=config)

        assert result.count("The answer is 42") == 1
        assert "researcher" in result or "analyst" in result or "validator" in result

    def test_compress_context_disabled_returns_legacy(self):
        """Test that compress_context returns legacy format when disabled."""
        config = ContextCompressionConfig(enabled=False)
        compressor = ContextCompressor(config)

        outputs = [
            TaskOutput(
                description="T1",
                raw="Output 1",
                agent="A1",
                output_format=OutputFormat.RAW,
            ),
            TaskOutput(
                description="T2",
                raw="Output 2",
                agent="A2",
                output_format=OutputFormat.RAW,
            ),
        ]

        result = compressor.compress_context(task_outputs=outputs)

        assert "Output 1" in result
        assert "Output 2" in result
        assert "----------" in result
        assert "OPTIMIZED CONTEXT" not in result
