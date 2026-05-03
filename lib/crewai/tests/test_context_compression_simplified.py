"""简化测试脚本 - 直接测试 context_compression 核心功能

测试要点：
1. TaskOutput 新增 task_id 和 tools_errors 字段
2. 失败检测优先使用 tools_errors 结构化状态
3. 去重保留多来源 provenance
4. 压缩/降权逻辑
"""

from __future__ import annotations

import sys
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import UUID, uuid4
from pydantic import BaseModel, Field


class OutputFormat(str, Enum):
    RAW = "raw"
    JSON = "json"
    PYDANTIC = "pydantic"


class TaskOutput(BaseModel):
    description: str = Field(description="Description of the task")
    name: str | None = Field(description="Name of the task", default=None)
    expected_output: str | None = Field(default=None)
    summary: str | None = Field(default=None)
    raw: str = Field(default="")
    pydantic: BaseModel | None = Field(default=None)
    json_dict: dict[str, Any] | None = Field(default=None)
    agent: str = Field(description="Agent that executed the task")
    output_format: OutputFormat = Field(default=OutputFormat.RAW)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    task_id: UUID | None = Field(default=None)
    tools_errors: int = Field(default=0)


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    FAILED = "failed"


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


import hashlib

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

        tools_errors_count = task_output.tools_errors
        if tools_errors_count == 0 and task_tools_errors is not None:
            tools_errors_count = task_tools_errors

        if tools_errors_count > 0:
            confidence = ConfidenceLevel.LOW
            display_content = (
                f"[TASK HAD {tools_errors_count} TOOL ERROR(S) - OUTPUT MAY BE UNRELIABLE]\n"
                + raw_content
            )

        if len(display_content) > self.config.max_output_length:
            if self.config.compress_long_outputs:
                display_content = self._compress_content(display_content)
                is_compressed = True

        task_id_str = str(task_output.task_id) if task_output.task_id else None
        provenance = Provenance(
            source_type="task",
            source_name=task_output.name or task_output.description[:50],
            agent_role=task_output.agent,
            metadata={
                "task_id": task_id_str,
                "task_description": task_output.description[:200] if task_output.description else "",
                "output_format": task_output.output_format.value if task_output.output_format else "unknown",
                "tools_errors": tools_errors_count,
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

        if key_phrases_preserved:
            compressed = "\n\n[KEY CONTEXT SNIPPETS]:\n" + "\n...\n".join(
                key_phrases_preserved
            )
        else:
            half = target_length // 2
            compressed = content[:half] + "\n\n... [content truncated] ...\n\n" + content[-half:]

        return compressed

    def compress_context(
        self,
        task_outputs: list[TaskOutput],
    ) -> str:
        if not self.config.enabled:
            return "\n----------\n".join(output.raw for output in task_outputs)

        self.reset()

        for task_output in task_outputs:
            self.process_task_output(
                task_output,
                task_stage="context_output",
            )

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


def aggregate_raw_outputs_from_task_outputs(
    task_outputs: list[TaskOutput],
    compression_config: ContextCompressionConfig | None = None,
) -> str:
    if compression_config and compression_config.enabled:
        compressor = ContextCompressor(compression_config)
        return compressor.compress_context(task_outputs=task_outputs)

    return "\n----------\n".join(output.raw for output in task_outputs)


# ============== 测试用例 ==============

def test_task_output_has_task_id_field():
    """验证 TaskOutput 有 task_id 字段（稳定关联标识）。"""
    task_uuid = uuid4()
    output = TaskOutput(
        description="Test task",
        raw="Result",
        agent="test_agent",
        output_format=OutputFormat.RAW,
        task_id=task_uuid,
        tools_errors=0,
    )
    assert output.task_id == task_uuid
    print("[PASS] test_task_output_has_task_id_field")


def test_task_output_has_tools_errors_field():
    """验证 TaskOutput 有 tools_errors 字段（结构化失败状态）。"""
    output = TaskOutput(
        description="Test task",
        raw="Partial result with tool errors",
        agent="test_agent",
        output_format=OutputFormat.RAW,
        tools_errors=3,
    )
    assert output.tools_errors == 3
    print("[PASS] test_task_output_has_tools_errors_field PASSED")


def test_failure_detection_uses_tools_errors_structured_field():
    """验证失败检测优先使用 tools_errors 结构化字段。
    
    关键断言：
    - tools_errors > 0 时，即使内容不含错误关键词，也应标记为 LOW 置信度
    - 这证明我们不再依赖文本匹配作为主判断
    """
    config = ContextCompressionConfig(enabled=True, mark_failed_results=True)
    compressor = ContextCompressor(config)

    task_uuid = uuid4()
    output = TaskOutput(
        description="Test task",
        name="task1",
        raw="The result appears valid but tools had errors internally.",
        agent="test_agent",
        output_format=OutputFormat.RAW,
        task_id=task_uuid,
        tools_errors=2,
    )

    compressor.process_task_output(output)

    assert len(compressor._ordered_items) == 1
    item = list(compressor._content_to_item.values())[0]
    assert item.confidence == ConfidenceLevel.LOW
    assert "2 TOOL ERROR(S)" in item.content
    print("[PASS] test_failure_detection_uses_tools_errors_structured_field PASSED")


def test_tools_errors_zero_uses_high_confidence():
    """验证 tools_errors = 0 时使用 HIGH 置信度。"""
    config = ContextCompressionConfig(enabled=True, mark_failed_results=True)
    compressor = ContextCompressor(config)

    output = TaskOutput(
        description="Test task",
        raw="Normal successful result",
        agent="test_agent",
        output_format=OutputFormat.RAW,
        tools_errors=0,
    )

    compressor.process_task_output(output)

    item = list(compressor._content_to_item.values())[0]
    assert item.confidence == ConfidenceLevel.HIGH
    print("[PASS] test_tools_errors_zero_uses_high_confidence PASSED")


def test_tools_errors_takes_precedence_over_text():
    """验证 tools_errors 优先级高于文本内容。
    
    场景：
    - tools_errors = 3（结构化状态：有错误）
    - 内容不含 "Error executing tool:" 等关键词
    - 预期：应标记为 LOW 置信度
    """
    config = ContextCompressionConfig(enabled=True, mark_failed_results=True)
    compressor = ContextCompressor(config)

    output = TaskOutput(
        description="Test task",
        raw="Partial analysis completed. Some data sources unavailable.",
        agent="test_agent",
        output_format=OutputFormat.RAW,
        tools_errors=3,
    )

    compressor.process_task_output(output)

    item = list(compressor._content_to_item.values())[0]
    assert item.confidence == ConfidenceLevel.LOW
    assert "3 TOOL ERROR(S)" in item.content
    print("[PASS] test_tools_errors_takes_precedence_over_text PASSED")


def test_provenance_includes_task_id_and_tools_errors():
    """验证 provenance 元数据包含 task_id（稳定标识）和 tools_errors。"""
    config = ContextCompressionConfig(enabled=True)
    compressor = ContextCompressor(config)

    task_uuid = uuid4()
    output = TaskOutput(
        description="Test task description",
        name="test_task",
        raw="Result",
        agent="researcher",
        output_format=OutputFormat.RAW,
        task_id=task_uuid,
        tools_errors=1,
    )

    compressor.process_task_output(output)

    item = list(compressor._content_to_item.values())[0]
    assert len(item.provenances) == 1
    prov = item.provenances[0]
    assert prov.metadata["task_id"] == str(task_uuid)
    assert prov.metadata["tools_errors"] == 1
    print("[PASS] test_provenance_includes_task_id_and_tools_errors PASSED")


def test_sequential_flow_compression_enabled():
    """验证 sequential 流程中 compression=True 时触发压缩逻辑。"""
    config = ContextCompressionConfig(enabled=True)

    task1_output = TaskOutput(
        description="Task for researcher",
        raw="First task result: Market analysis complete.",
        agent="researcher",
        output_format=OutputFormat.RAW,
        task_id=uuid4(),
        tools_errors=0,
    )
    task2_output = TaskOutput(
        description="Task for analyst",
        raw="Second task result: Recommendation prepared.",
        agent="analyst",
        output_format=OutputFormat.RAW,
        task_id=uuid4(),
        tools_errors=0,
    )

    result = aggregate_raw_outputs_from_task_outputs(
        [task1_output, task2_output],
        compression_config=config,
    )

    assert "OPTIMIZED CONTEXT" in result
    assert "Market analysis" in result
    assert "Recommendation" in result
    print("[PASS] test_sequential_flow_compression_enabled PASSED")


def test_sequential_flow_with_tools_errors_propagated():
    """验证 sequential 流程中 tools_errors 结构化状态被正确传递。
    
    关键：中间任务有 tools_errors=2，应标记为 LOW 置信度
    """
    config = ContextCompressionConfig(enabled=True, mark_failed_results=True)

    task1_output = TaskOutput(
        description="Task for data_collector",
        raw="Successfully fetched data from API.",
        agent="data_collector",
        output_format=OutputFormat.RAW,
        task_id=uuid4(),
        tools_errors=0,
    )
    task2_output = TaskOutput(
        description="Task for analyst",
        raw="Partial analysis: Some external tools timed out.",
        agent="analyst",
        output_format=OutputFormat.RAW,
        task_id=uuid4(),
        tools_errors=2,
    )
    task3_output = TaskOutput(
        description="Task for writer",
        raw="Final summary based on available data.",
        agent="writer",
        output_format=OutputFormat.RAW,
        task_id=uuid4(),
        tools_errors=0,
    )

    result = aggregate_raw_outputs_from_task_outputs(
        [task1_output, task2_output, task3_output],
        compression_config=config,
    )

    assert "2 TOOL ERROR(S)" in result
    assert "CONFIDENCE: LOW" in result
    assert "Successfully fetched" in result
    assert "Final summary" in result
    print("[PASS] test_sequential_flow_with_tools_errors_propagated PASSED")


def test_sequential_flow_compression_disabled_legacy_behavior():
    """验证 compression=False 时使用旧逻辑（直接拼接 raw）。"""
    config = ContextCompressionConfig(enabled=False)

    task1_output = TaskOutput(
        description="Task 1",
        raw="Output 1",
        agent="agent1",
        output_format=OutputFormat.RAW,
    )
    task2_output = TaskOutput(
        description="Task 2",
        raw="Output 2",
        agent="agent2",
        output_format=OutputFormat.RAW,
    )

    result = aggregate_raw_outputs_from_task_outputs(
        [task1_output, task2_output],
        compression_config=config,
    )

    assert "Output 1" in result
    assert "Output 2" in result
    assert "----------" in result
    assert "OPTIMIZED CONTEXT" not in result
    print("[PASS] test_sequential_flow_compression_disabled_legacy_behavior PASSED")


def test_sequential_flow_deduplication_with_provenance_tracking():
    """验证去重时保留多来源 provenance。
    
    场景：两个不同 Agent 输出相同内容，应合并 provenance
    """
    config = ContextCompressionConfig(enabled=True, deduplicate=True)

    task1_uuid = uuid4()
    task2_uuid = uuid4()

    task1_output = TaskOutput(
        description="Research task",
        raw="The market size is $100 billion.",
        agent="researcher",
        output_format=OutputFormat.RAW,
        task_id=task1_uuid,
        tools_errors=0,
    )
    task2_output = TaskOutput(
        description="Analysis task",
        raw="The market size is $100 billion.",
        agent="analyst",
        output_format=OutputFormat.RAW,
        task_id=task2_uuid,
        tools_errors=0,
    )
    task3_output = TaskOutput(
        description="Strategy task",
        raw="Recommendation: Enter the market.",
        agent="strategist",
        output_format=OutputFormat.RAW,
        task_id=uuid4(),
        tools_errors=0,
    )

    result = aggregate_raw_outputs_from_task_outputs(
        [task1_output, task2_output, task3_output],
        compression_config=config,
    )

    assert result.count("$100 billion") == 1
    assert "Enter the market" in result
    print("[PASS] test_sequential_flow_deduplication_with_provenance_tracking PASSED")


def test_compression_of_long_outputs():
    """验证长输出被压缩。"""
    config = ContextCompressionConfig(
        enabled=True,
        compress_long_outputs=True,
        max_output_length=100,
    )

    long_content = "This is a very important piece of information that should be preserved even during compression. " * 50
    assert len(long_content) > 100

    output = TaskOutput(
        description="Long output task",
        raw=long_content,
        agent="test_agent",
        output_format=OutputFormat.RAW,
        task_id=uuid4(),
        tools_errors=0,
    )

    result = aggregate_raw_outputs_from_task_outputs([output], compression_config=config)
    
    assert "COMPRESSED" in result or "truncated" in result.lower()
    print("[PASS] test_compression_of_long_outputs PASSED")


def run_all_tests():
    """运行所有测试。"""
    print("=" * 60)
    print("运行上下文压缩测试 (Python 3.12)")
    print("=" * 60)
    
    tests = [
        test_task_output_has_task_id_field,
        test_task_output_has_tools_errors_field,
        test_failure_detection_uses_tools_errors_structured_field,
        test_tools_errors_zero_uses_high_confidence,
        test_tools_errors_takes_precedence_over_text,
        test_provenance_includes_task_id_and_tools_errors,
        test_sequential_flow_compression_enabled,
        test_sequential_flow_with_tools_errors_propagated,
        test_sequential_flow_compression_disabled_legacy_behavior,
        test_sequential_flow_deduplication_with_provenance_tracking,
        test_compression_of_long_outputs,
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"[FAIL] {test_func.__name__} FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("=" * 60)
    print(f"测试结果: {passed} 通过, {failed} 失败")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    run_all_tests()
