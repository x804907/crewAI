from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from crewai.tasks.output_format import OutputFormat
from crewai.utilities.constants import _NotSpecified

if TYPE_CHECKING:
    from crewai.task import Task
    from crewai.tasks.task_output import TaskOutput
    from crewai.utilities.types import LLMMessage


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    FAILED = "failed"


@dataclass
class ContextItem:
    source: str
    role: str
    content: str
    confidence: ConfidenceLevel
    task_stage: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)
    is_compressed: bool = False
    original_length: int = 0

    def to_string(self, include_metadata: bool = True) -> str:
        lines = [f"[{self.task_stage.upper()}] {self.role} ({self.source})"]

        if self.confidence != ConfidenceLevel.HIGH:
            lines.append(f"[CONFIDENCE: {self.confidence.value.upper()}]")

        if self.is_compressed:
            lines.append(f"[COMPRESSED (original: {self.original_length} chars)]")

        lines.append(self.content)

        if include_metadata and self.metadata:
            meta_lines = []
            for key, value in self.metadata.items():
                meta_lines.append(f"  - {key}: {value}")
            if meta_lines:
                lines.append("[METADATA]")
                lines.extend(meta_lines)

        return "\n".join(lines)


@dataclass
class ContextCompressionConfig:
    enabled: bool = False
    deduplicate: bool = True
    compress_long_outputs: bool = True
    mark_failed_results: bool = True
    max_output_length: int = 2000
    compression_ratio: float = 0.3
    include_metadata: bool = True
    preserve_key_phrases: list[str] = field(default_factory=list)


class ContextCompressor:
    """
    Context compressor for multi-agent systems.

    Features:
    - Deduplication of repeated information
    - Compression of long tool outputs
    - Marking of failed/low-confidence results
    - Preservation of source, role, task stage, and confidence metadata
    """

    DEFAULT_CONFIG = ContextCompressionConfig()

    def __init__(self, config: ContextCompressionConfig | None = None):
        self.config = config or self.DEFAULT_CONFIG
        self._seen_hashes: set[str] = set()

    def reset(self) -> None:
        self._seen_hashes.clear()

    def _hash_content(self, content: str) -> str:
        return hashlib.md5(content.encode(), usedforsecurity=False).hexdigest()

    def _is_duplicate(self, content: str) -> bool:
        if not self.config.deduplicate:
            return False
        content_hash = self._hash_content(content.strip().lower())
        if content_hash in self._seen_hashes:
            return True
        self._seen_hashes.add(content_hash)
        return False

    def _detect_failure(self, content: str) -> tuple[bool, str]:
        failure_indicators = [
            "Error executing tool:",
            "Tool execution blocked by hook",
            "has reached its usage limit",
            "Tool not found",
            "Failed to",
            "Exception:",
            "Traceback (most recent call last):",
        ]

        lower_content = content.lower()
        for indicator in failure_indicators:
            if indicator.lower() in lower_content:
                return True, indicator

        return False, ""

    def _compress_content(self, content: str) -> str:
        if not self.config.compress_long_outputs:
            return content

        original_length = len(content)
        if original_length <= self.config.max_output_length:
            return content

        target_length = int(
            max(
                self.config.max_output_length,
                original_length * self.config.compression_ratio,
            )
        )

        key_phrases_preserved = []
        for phrase in self.config.preserve_key_phrases:
            if phrase in content:
                start = max(0, content.find(phrase) - 50)
                end = min(len(content), content.find(phrase) + len(phrase) + 50)
                key_phrases_preserved.append(content[start:end])

        sentences = content.replace("\n", " ").split(". ")
        important_sentences = []

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            has_key_phrase = any(
                phrase.lower() in sentence.lower()
                for phrase in self.config.preserve_key_phrases
            )
            is_question = sentence.endswith("?")
            has_keywords = any(
                kw in sentence.lower()
                for kw in [
                    "important",
                    "critical",
                    "key",
                    "main",
                    "result",
                    "output",
                    "success",
                    "fail",
                    "error",
                    "warning",
                    "must",
                    "should",
                    "need",
                ]
            )

            if has_key_phrase or is_question or has_keywords:
                important_sentences.append(sentence)

        if key_phrases_preserved:
            compressed = "\n\n[KEY CONTEXT SNIPPETS]:\n" + "\n...\n".join(
                key_phrases_preserved
            )
        elif important_sentences:
            compressed = ". ".join(important_sentences[:10]) + "."
        else:
            half = target_length // 2
            compressed = content[:half] + "\n\n... [content truncated] ...\n\n" + content[-half:]

        return compressed

    def _extract_tool_info(self, message: dict[str, Any]) -> dict[str, Any]:
        tool_name = message.get("name", "unknown_tool")
        tool_call_id = message.get("tool_call_id", "")
        return {
            "tool_name": tool_name,
            "tool_call_id": tool_call_id,
        }

    def process_task_output(
        self,
        task_output: TaskOutput,
        task_stage: str = "task_output",
    ) -> ContextItem | None:
        if not self.config.enabled:
            return None

        content = task_output.raw
        original_length = len(content)

        if self._is_duplicate(content):
            return None

        is_failed, failure_reason = self._detect_failure(content)

        if is_failed and self.config.mark_failed_results:
            confidence = ConfidenceLevel.FAILED
            content = f"[FAILED RESULT - {failure_reason}]\n{content}"
        else:
            confidence = ConfidenceLevel.HIGH

        is_compressed = False
        if len(content) > self.config.max_output_length:
            content = self._compress_content(content)
            is_compressed = True

        metadata = {
            "task_description": task_output.description[:200]
            if task_output.description
            else "",
            "agent": task_output.agent,
            "output_format": task_output.output_format.value,
            "has_json": task_output.json_dict is not None,
            "has_pydantic": task_output.pydantic is not None,
        }

        return ContextItem(
            source="task_output",
            role=task_output.agent,
            content=content,
            confidence=confidence,
            task_stage=task_stage,
            metadata=metadata,
            is_compressed=is_compressed,
            original_length=original_length,
        )

    def process_message(
        self,
        message: dict[str, Any],
        task_stage: str = "conversation",
        agent_role: str = "unknown",
    ) -> ContextItem | None:
        if not self.config.enabled:
            return None

        role = message.get("role", "unknown")
        content = ""

        if "content" in message and message["content"]:
            content = str(message["content"])
        elif "tool_calls" in message:
            tool_calls = message.get("tool_calls", [])
            tool_descriptions = []
            for tc in tool_calls:
                if isinstance(tc, dict):
                    func = tc.get("function", {})
                    name = func.get("name", "unknown")
                    args = func.get("arguments", "{}")
                    tool_descriptions.append(f"Tool Call: {name}({args})")
            content = "\n".join(tool_descriptions)

        if not content:
            return None

        original_length = len(content)

        if self._is_duplicate(content):
            return None

        confidence = ConfidenceLevel.HIGH
        is_failed = False
        failure_reason = ""

        if role == "tool":
            tool_info = self._extract_tool_info(message)
            is_failed, failure_reason = self._detect_failure(content)

            if is_failed and self.config.mark_failed_results:
                confidence = ConfidenceLevel.FAILED
                content = (
                    f"[TOOL EXECUTION FAILED: {tool_info.get('tool_name', 'unknown')}]\n"
                    f"Reason: {failure_reason}\n"
                    f"Original Output:\n{content}"
                )
            else:
                content = (
                    f"[TOOL RESULT: {tool_info.get('tool_name', 'unknown')}]\n{content}"
                )

        is_compressed = False
        if len(content) > self.config.max_output_length:
            content = self._compress_content(content)
            is_compressed = True

        metadata: dict[str, Any] = {"message_role": role}
        if role == "tool":
            metadata.update(self._extract_tool_info(message))

        return ContextItem(
            source="message",
            role=agent_role if role in ["assistant", "user"] else role,
            content=content,
            confidence=confidence,
            task_stage=task_stage,
            metadata=metadata,
            is_compressed=is_compressed,
            original_length=original_length,
        )

    def process_task(
        self,
        task: Task,
        task_stage: str = "task_definition",
    ) -> ContextItem | None:
        if not self.config.enabled:
            return None

        content_parts = []
        if task.description:
            content_parts.append(f"Task Description: {task.description}")
        if task.expected_output:
            content_parts.append(f"Expected Output: {task.expected_output}")

        content = "\n".join(content_parts)

        if self._is_duplicate(content):
            return None

        agent_role = task.agent.role if task.agent else "unassigned"

        return ContextItem(
            source="task_definition",
            role=agent_role,
            content=content,
            confidence=ConfidenceLevel.HIGH,
            task_stage=task_stage,
            metadata={
                "task_name": task.name,
                "is_async": task.async_execution,
            },
        )

    def compress_context(
        self,
        task_outputs: list[TaskOutput],
        tasks: list[Task] | _NotSpecified | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> str:
        if not self.config.enabled:
            from crewai.utilities.formatter import aggregate_raw_outputs_from_task_outputs

            return aggregate_raw_outputs_from_task_outputs(task_outputs)

        self.reset()

        context_items: list[ContextItem] = []

        if tasks and not isinstance(tasks, _NotSpecified):
            for task in tasks:
                item = self.process_task(task, task_stage="context_task")
                if item:
                    context_items.append(item)

        for task_output in task_outputs:
            item = self.process_task_output(task_output, task_stage="context_output")
            if item:
                context_items.append(item)

            if task_output.messages:
                for msg in task_output.messages:
                    msg_item = self.process_message(
                        msg,
                        task_stage="task_conversation",
                        agent_role=task_output.agent,
                    )
                    if msg_item:
                        context_items.append(msg_item)

        if messages:
            for msg in messages:
                msg_item = self.process_message(msg, task_stage="additional_context")
                if msg_item:
                    context_items.append(msg_item)

        if not context_items:
            return ""

        result_lines = []
        result_lines.append("=" * 60)
        result_lines.append("[OPTIMIZED CONTEXT - COMPRESSED & DEDUPLICATED]")
        result_lines.append("=" * 60)
        result_lines.append("")

        for item in context_items:
            result_lines.append(item.to_string(include_metadata=self.config.include_metadata))
            result_lines.append("")
            result_lines.append("-" * 40)
            result_lines.append("")

        return "\n".join(result_lines)
