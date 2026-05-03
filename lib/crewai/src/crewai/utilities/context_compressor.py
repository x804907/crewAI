from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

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


TOOL_FAILURE_INDICATORS = [
    "Error executing tool:",
    "Tool execution blocked by hook",
    "has reached its usage limit",
    "Tool not found",
]


@dataclass
class Provenance:
    source_type: str
    source_name: str
    agent_role: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_string(self) -> str:
        parts = [f"{self.source_type}:{self.source_name}"]
        if self.agent_role and self.agent_role != "unknown":
            parts.append(f"(agent:{self.agent_role})")
        return "".join(parts)


@dataclass
class StructuredContextItem:
    content: str
    confidence: ConfidenceLevel
    provenances: list[Provenance] = field(default_factory=list)
    task_stage: str = "unknown"
    is_compressed: bool = False
    original_length: int = 0
    item_type: str = "unknown"

    def add_provenance(self, prov: Provenance) -> None:
        for existing in self.provenances:
            if (
                existing.source_type == prov.source_type
                and existing.source_name == prov.source_name
                and existing.agent_role == prov.agent_role
            ):
                return
        self.provenances.append(prov)

    def get_provenance_string(self) -> str:
        if not self.provenances:
            return ""
        return " | ".join(p.to_string() for p in self.provenances)

    def to_string(self, include_metadata: bool = True) -> str:
        lines = []

        provenance_str = self.get_provenance_string()
        if provenance_str:
            lines.append(f"[{self.task_stage.upper()}] [{self.item_type.upper()}] {provenance_str}")
        else:
            lines.append(f"[{self.task_stage.upper()}] [{self.item_type.upper()}]")

        if self.confidence != ConfidenceLevel.HIGH:
            lines.append(f"[CONFIDENCE: {self.confidence.value.upper()}]")

        if self.is_compressed:
            lines.append(f"[COMPRESSED (original: {self.original_length} chars)]")

        lines.append(self.content)

        if include_metadata and self.provenances:
            meta_lines = []
            for prov in self.provenances:
                for key, value in prov.metadata.items():
                    meta_lines.append(f"  - {key}: {value}")
            if meta_lines:
                lines.append("[PROVENANCE DETAILS]")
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
    include_full_messages: bool = False
    min_content_length_for_dedup: int = 20


class ContextCompressor:
    DEFAULT_CONFIG = ContextCompressionConfig()

    def __init__(self, config: ContextCompressionConfig | None = None):
        self.config = config or self.DEFAULT_CONFIG
        self._content_to_item: dict[str, StructuredContextItem] = {}
        self._ordered_items: list[str] = []

    def reset(self) -> None:
        self._content_to_item.clear()
        self._ordered_items.clear()

    def _hash_content(self, content: str) -> str:
        normalized = content.strip().lower()
        return hashlib.md5(normalized.encode(), usedforsecurity=False).hexdigest()

    def _is_similar_content(self, content1: str, content2: str) -> bool:
        if len(content1) < self.config.min_content_length_for_dedup:
            return False
        if len(content2) < self.config.min_content_length_for_dedup:
            return False
        return self._hash_content(content1) == self._hash_content(content2)

    def _detect_tool_failure_from_content(self, content: str) -> tuple[bool, str]:
        if not self.config.mark_failed_results:
            return False, ""

        lower_content = content.lower()
        for indicator in TOOL_FAILURE_INDICATORS:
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
                    "final",
                    "summary",
                    "conclusion",
                    "answer",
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

    def _add_or_merge_item(
        self,
        content: str,
        confidence: ConfidenceLevel,
        provenance: Provenance,
        task_stage: str,
        item_type: str,
        original_length: int | None = None,
    ) -> None:
        if not self.config.deduplicate:
            item = StructuredContextItem(
                content=content,
                confidence=confidence,
                provenances=[provenance],
                task_stage=task_stage,
                item_type=item_type,
                original_length=original_length or len(content),
            )
            content_key = self._hash_content(content) + str(len(self._ordered_items))
            self._content_to_item[content_key] = item
            self._ordered_items.append(content_key)
            return

        for existing_key, existing_item in self._content_to_item.items():
            if self._is_similar_content(content, existing_item.content):
                existing_item.add_provenance(provenance)
                if confidence.value < existing_item.confidence.value:
                    existing_item.confidence = confidence
                return

        item = StructuredContextItem(
            content=content,
            confidence=confidence,
            provenances=[provenance],
            task_stage=task_stage,
            item_type=item_type,
            original_length=original_length or len(content),
        )
        content_key = self._hash_content(content)
        self._content_to_item[content_key] = item
        self._ordered_items.append(content_key)

    def process_tool_message(
        self,
        message: LLMMessage,
        agent_role: str,
        task_stage: str = "task_conversation",
    ) -> None:
        if not self.config.enabled:
            return

        tool_name = message.get("name", "unknown_tool")
        tool_call_id = message.get("tool_call_id", "")
        content = message.get("content", "")

        if content is None:
            content = ""
        if not isinstance(content, str):
            content = str(content)

        is_failed, failure_reason = self._detect_tool_failure_from_content(content)

        original_length = len(content)
        confidence = ConfidenceLevel.HIGH
        display_content = content

        if is_failed and self.config.mark_failed_results:
            confidence = ConfidenceLevel.FAILED
            display_content = (
                f"[TOOL EXECUTION FAILED: {tool_name}]\n"
                f"Reason: {failure_reason}\n"
                f"Output: {content}"
            )
        else:
            display_content = f"[TOOL RESULT: {tool_name}]\n{content}"

        is_compressed = False
        if len(display_content) > self.config.max_output_length:
            display_content = self._compress_content(display_content)
            is_compressed = True

        provenance = Provenance(
            source_type="tool",
            source_name=tool_name,
            agent_role=agent_role,
            metadata={
                "tool_call_id": tool_call_id,
                "message_role": "tool",
            },
        )

        final_item = StructuredContextItem(
            content=display_content,
            confidence=confidence,
            provenances=[provenance],
            task_stage=task_stage,
            item_type="tool_result",
            is_compressed=is_compressed,
            original_length=original_length,
        )

        if not self.config.deduplicate:
            content_key = self._hash_content(display_content) + str(len(self._ordered_items))
            self._content_to_item[content_key] = final_item
            self._ordered_items.append(content_key)
            return

        merged = False
        for existing_key, existing_item in self._content_to_item.items():
            if self._is_similar_content(final_item.content, existing_item.content):
                existing_item.add_provenance(provenance)
                if confidence.value < existing_item.confidence.value:
                    existing_item.confidence = confidence
                merged = True
                break

        if not merged:
            content_key = self._hash_content(display_content)
            self._content_to_item[content_key] = final_item
            self._ordered_items.append(content_key)

    def process_assistant_message(
        self,
        message: LLMMessage,
        agent_role: str,
        task_stage: str = "task_conversation",
    ) -> None:
        if not self.config.enabled:
            return

        content = message.get("content", "")
        tool_calls = message.get("tool_calls")

        if content is None:
            content = ""

        if tool_calls:
            tool_descriptions = []
            for tc in tool_calls:
                if isinstance(tc, dict):
                    func = tc.get("function", {})
                    name = func.get("name", "unknown")
                    args = func.get("arguments", "{}")
                    tool_descriptions.append(f"Tool Call: {name}({args})")
            if tool_descriptions:
                display_content = "\n".join(tool_descriptions)
                provenance = Provenance(
                    source_type="assistant",
                    source_name="tool_calls",
                    agent_role=agent_role,
                    metadata={"message_role": "assistant", "has_tool_calls": True},
                )
                self._add_or_merge_item(
                    content=display_content,
                    confidence=ConfidenceLevel.HIGH,
                    provenance=provenance,
                    task_stage=task_stage,
                    item_type="tool_call",
                )

        if content and isinstance(content, str) and content.strip():
            original_length = len(content)
            display_content = content
            is_compressed = False

            if len(display_content) > self.config.max_output_length:
                display_content = self._compress_content(display_content)
                is_compressed = True

            provenance = Provenance(
                source_type="assistant",
                source_name="response",
                agent_role=agent_role,
                metadata={"message_role": "assistant"},
            )

            final_item = StructuredContextItem(
                content=display_content,
                confidence=ConfidenceLevel.HIGH,
                provenances=[provenance],
                task_stage=task_stage,
                item_type="assistant_response",
                is_compressed=is_compressed,
                original_length=original_length,
            )

            if not self.config.deduplicate:
                content_key = self._hash_content(display_content) + str(len(self._ordered_items))
                self._content_to_item[content_key] = final_item
                self._ordered_items.append(content_key)
                return

            merged = False
            for existing_key, existing_item in self._content_to_item.items():
                if self._is_similar_content(final_item.content, existing_item.content):
                    existing_item.add_provenance(provenance)
                    merged = True
                    break

            if not merged:
                content_key = self._hash_content(display_content)
                self._content_to_item[content_key] = final_item
                self._ordered_items.append(content_key)

    def process_message(
        self,
        message: LLMMessage,
        agent_role: str,
        task_stage: str = "task_conversation",
    ) -> None:
        if not self.config.enabled:
            return

        role = message.get("role", "")

        if role == "tool":
            self.process_tool_message(message, agent_role, task_stage)
        elif role == "assistant":
            self.process_assistant_message(message, agent_role, task_stage)
        elif role == "user":
            content = message.get("content", "")
            if content and isinstance(content, str) and content.strip():
                provenance = Provenance(
                    source_type="user",
                    source_name="input",
                    agent_role=agent_role,
                    metadata={"message_role": "user"},
                )
                self._add_or_merge_item(
                    content=content,
                    confidence=ConfidenceLevel.HIGH,
                    provenance=provenance,
                    task_stage=task_stage,
                    item_type="user_input",
                )

    def process_task_output(
        self,
        task_output: TaskOutput,
        task_stage: str = "task_output",
        task_tools_errors: int | None = None,
    ) -> None:
        if not self.config.enabled:
            return

        raw_content = task_output.raw
        if not raw_content:
            raw_content = ""

        original_length = len(raw_content)
        display_content = raw_content
        is_compressed = False
        confidence = ConfidenceLevel.HIGH

        if task_tools_errors is not None and task_tools_errors > 0:
            confidence = ConfidenceLevel.LOW
            display_content = (
                f"[TASK HAD {task_tools_errors} TOOL ERROR(S) - OUTPUT MAY BE UNRELIABLE]\n"
                + raw_content
            )

        if len(display_content) > self.config.max_output_length:
            display_content = self._compress_content(display_content)
            is_compressed = True

        provenance = Provenance(
            source_type="task",
            source_name=task_output.name or task_output.description[:50],
            agent_role=task_output.agent,
            metadata={
                "task_description": task_output.description[:200] if task_output.description else "",
                "output_format": task_output.output_format.value if task_output.output_format else "unknown",
                "has_json": task_output.json_dict is not None,
                "has_pydantic": task_output.pydantic is not None,
                "tools_errors": task_tools_errors if task_tools_errors is not None else "unknown",
            },
        )

        final_item = StructuredContextItem(
            content=display_content,
            confidence=confidence,
            provenances=[provenance],
            task_stage=task_stage,
            item_type="task_output",
            is_compressed=is_compressed,
            original_length=original_length,
        )

        if not self.config.deduplicate:
            content_key = self._hash_content(display_content) + str(len(self._ordered_items))
            self._content_to_item[content_key] = final_item
            self._ordered_items.append(content_key)
        else:
            merged = False
            for existing_key, existing_item in self._content_to_item.items():
                if self._is_similar_content(final_item.content, existing_item.content):
                    existing_item.add_provenance(provenance)
                    if confidence.value < existing_item.confidence.value:
                        existing_item.confidence = confidence
                    merged = True
                    break

            if not merged:
                content_key = self._hash_content(display_content)
                self._content_to_item[content_key] = final_item
                self._ordered_items.append(content_key)

        if self.config.include_full_messages and task_output.messages:
            for msg in task_output.messages:
                self.process_message(
                    msg,
                    agent_role=task_output.agent,
                    task_stage="task_conversation",
                )

    def process_task(
        self,
        task: Task,
        task_stage: str = "task_definition",
    ) -> None:
        if not self.config.enabled:
            return

        content_parts = []
        if task.description:
            content_parts.append(f"Task Description: {task.description}")
        if task.expected_output:
            content_parts.append(f"Expected Output: {task.expected_output}")

        if not content_parts:
            return

        content = "\n".join(content_parts)
        agent_role = task.agent.role if task.agent and hasattr(task.agent, "role") else "unassigned"

        provenance = Provenance(
            source_type="task_def",
            source_name=task.name or "unnamed_task",
            agent_role=agent_role,
            metadata={
                "task_name": task.name,
                "is_async": task.async_execution,
            },
        )

        self._add_or_merge_item(
            content=content,
            confidence=ConfidenceLevel.HIGH,
            provenance=provenance,
            task_stage=task_stage,
            item_type="task_definition",
        )

    def compress_context(
        self,
        task_outputs: list[TaskOutput],
        tasks: list[Task] | _NotSpecified | None = None,
        messages: list[LLMMessage] | None = None,
    ) -> str:
        if not self.config.enabled:
            from crewai.utilities.formatter import aggregate_raw_outputs_from_task_outputs

            return aggregate_raw_outputs_from_task_outputs(task_outputs)

        self.reset()

        task_tools_errors_map: dict[str, int] = {}
        if tasks and not isinstance(tasks, _NotSpecified):
            for task in tasks:
                task_key = task.name or task.description
                if hasattr(task, "tools_errors"):
                    task_tools_errors_map[task_key] = task.tools_errors
                self.process_task(task, task_stage="context_task")

        for task_output in task_outputs:
            task_key = task_output.name or task_output.description
            tools_errors = task_tools_errors_map.get(task_key)
            self.process_task_output(
                task_output,
                task_stage="context_output",
                task_tools_errors=tools_errors,
            )

        if messages:
            for msg in messages:
                self.process_message(msg, agent_role="unknown", task_stage="additional_context")

        if not self._ordered_items:
            return ""

        result_lines = []
        result_lines.append("=" * 60)
        result_lines.append("[OPTIMIZED CONTEXT - COMPRESSED & DEDUPLICATED]")
        result_lines.append("=" * 60)
        result_lines.append("")

        for key in self._ordered_items:
            item = self._content_to_item.get(key)
            if item:
                result_lines.append(item.to_string(include_metadata=self.config.include_metadata))
                result_lines.append("")
                result_lines.append("-" * 40)
                result_lines.append("")

        return "\n".join(result_lines)
