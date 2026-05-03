"""Structured trace data models for execution observability.

This module provides structured data models for capturing detailed execution
traces of Crew -> Task -> Agent -> Tool -> Output execution flow.

Key features:
- Structured trace events with consistent data schema
- Error tracking with stack traces and error types
- Performance metrics (duration, timing)
- Retry/skip tracking
- Parent-child relationships for dependency tracking
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
import uuid


class TraceStatus(str, Enum):
    """Status of a trace event."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    RETRYING = "retrying"


class TracePhase(str, Enum):
    """Phase of execution in the trace."""
    CREW = "crew"
    TASK = "task"
    AGENT = "agent"
    TOOL = "tool"
    LLM = "llm"
    OUTPUT = "output"


@dataclass
class TraceError:
    """Structured error information for trace events.

    Captures detailed error information including type, message,
    and optional stack trace for debugging.
    """
    error_type: str
    error_message: str
    stack_trace: Optional[str] = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_type": self.error_type,
            "error_message": self.error_message,
            "stack_trace": self.stack_trace,
            "timestamp": self.timestamp,
        }


@dataclass
class ToolTrace:
    """Trace record for a single tool execution.

    Captures all relevant information about a tool invocation,
    including input, output, errors, timing, and retry information.

    Attributes:
        tool_trace_id: Unique identifier for this tool execution
        tool_name: Name of the tool
        tool_args: Arguments passed to the tool
        tool_output: Output from the tool (if successful)
        status: Current status of the tool execution
        error: Error information (if failed)
        started_at: ISO timestamp when execution started
        finished_at: ISO timestamp when execution finished
        duration_ms: Duration in milliseconds
        retry_count: Number of retries attempted
        from_cache: Whether result was from cache
        parent_event_id: Parent event ID for dependency tracking
        agent_role: Role of the agent that invoked this tool
        task_id: ID of the task this tool belongs to
    """
    tool_trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    tool_output: Optional[str] = None
    status: TraceStatus = TraceStatus.PENDING
    error: Optional[TraceError] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_ms: Optional[float] = None
    retry_count: int = 0
    from_cache: bool = False
    parent_event_id: Optional[str] = None
    agent_role: Optional[str] = None
    task_id: Optional[str] = None

    def start(self) -> None:
        """Mark the tool execution as started."""
        self.status = TraceStatus.RUNNING
        self.started_at = datetime.now(timezone.utc).isoformat()

    def finish(self, output: str, from_cache: bool = False) -> None:
        """Mark the tool execution as successfully completed.

        Args:
            output: The output from the tool
            from_cache: Whether the result was retrieved from cache
        """
        self.status = TraceStatus.COMPLETED
        self.tool_output = output
        self.from_cache = from_cache
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._calculate_duration()

    def fail(self, error: Exception, stack_trace: Optional[str] = None) -> None:
        """Mark the tool execution as failed.

        Args:
            error: The exception that caused the failure
            stack_trace: Optional stack trace for debugging
        """
        self.status = TraceStatus.FAILED
        self.error = TraceError(
            error_type=type(error).__name__,
            error_message=str(error),
            stack_trace=stack_trace,
        )
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._calculate_duration()

    def _calculate_duration(self) -> None:
        """Calculate duration from start and finish timestamps."""
        if self.started_at and self.finished_at:
            try:
                start = datetime.fromisoformat(self.started_at.replace("Z", "+00:00"))
                end = datetime.fromisoformat(self.finished_at.replace("Z", "+00:00"))
                self.duration_ms = (end - start).total_seconds() * 1000
            except (ValueError, AttributeError):
                self.duration_ms = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_trace_id": self.tool_trace_id,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "tool_output": self.tool_output,
            "status": self.status.value,
            "error": self.error.to_dict() if self.error else None,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "retry_count": self.retry_count,
            "from_cache": self.from_cache,
            "parent_event_id": self.parent_event_id,
            "agent_role": self.agent_role,
            "task_id": self.task_id,
        }


@dataclass
class LLMTrace:
    """Trace record for an LLM call.

    Captures information about LLM invocations including
    tokens used, timing, and errors.
    """
    llm_trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    model: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    status: TraceStatus = TraceStatus.PENDING
    error: Optional[TraceError] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_ms: Optional[float] = None
    parent_event_id: Optional[str] = None
    task_id: Optional[str] = None
    agent_role: Optional[str] = None

    def start(self) -> None:
        self.status = TraceStatus.RUNNING
        self.started_at = datetime.now(timezone.utc).isoformat()

    def finish(
        self,
        model: Optional[str] = None,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
    ) -> None:
        self.status = TraceStatus.COMPLETED
        self.model = model
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._calculate_duration()

    def fail(self, error: Exception) -> None:
        self.status = TraceStatus.FAILED
        self.error = TraceError(
            error_type=type(error).__name__,
            error_message=str(error),
        )
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._calculate_duration()

    def _calculate_duration(self) -> None:
        if self.started_at and self.finished_at:
            try:
                start = datetime.fromisoformat(self.started_at.replace("Z", "+00:00"))
                end = datetime.fromisoformat(self.finished_at.replace("Z", "+00:00"))
                self.duration_ms = (end - start).total_seconds() * 1000
            except (ValueError, AttributeError):
                self.duration_ms = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_trace_id": self.llm_trace_id,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "status": self.status.value,
            "error": self.error.to_dict() if self.error else None,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "parent_event_id": self.parent_event_id,
            "task_id": self.task_id,
            "agent_role": self.agent_role,
        }


@dataclass
class AgentTrace:
    """Trace record for an Agent execution.

    Captures the complete execution of an agent within a task,
    including all tool calls and LLM invocations.
    """
    agent_trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    agent_role: str = ""
    agent_goal: Optional[str] = None
    status: TraceStatus = TraceStatus.PENDING
    error: Optional[TraceError] = None
    output: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_ms: Optional[float] = None
    iteration_count: int = 0
    tool_traces: list[ToolTrace] = field(default_factory=list)
    llm_traces: list[LLMTrace] = field(default_factory=list)
    parent_event_id: Optional[str] = None
    task_id: Optional[str] = None

    def start(self) -> None:
        self.status = TraceStatus.RUNNING
        self.started_at = datetime.now(timezone.utc).isoformat()

    def finish(self, output: str) -> None:
        self.status = TraceStatus.COMPLETED
        self.output = output
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._calculate_duration()

    def fail(self, error: Exception) -> None:
        self.status = TraceStatus.FAILED
        self.error = TraceError(
            error_type=type(error).__name__,
            error_message=str(error),
        )
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._calculate_duration()

    def add_tool_trace(self, tool_trace: ToolTrace) -> None:
        tool_trace.agent_role = self.agent_role
        tool_trace.task_id = self.task_id
        self.tool_traces.append(tool_trace)

    def add_llm_trace(self, llm_trace: LLMTrace) -> None:
        llm_trace.agent_role = self.agent_role
        llm_trace.task_id = self.task_id
        self.llm_traces.append(llm_trace)

    def _calculate_duration(self) -> None:
        if self.started_at and self.finished_at:
            try:
                start = datetime.fromisoformat(self.started_at.replace("Z", "+00:00"))
                end = datetime.fromisoformat(self.finished_at.replace("Z", "+00:00"))
                self.duration_ms = (end - start).total_seconds() * 1000
            except (ValueError, AttributeError):
                self.duration_ms = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_trace_id": self.agent_trace_id,
            "agent_role": self.agent_role,
            "agent_goal": self.agent_goal,
            "status": self.status.value,
            "error": self.error.to_dict() if self.error else None,
            "output": self.output,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "iteration_count": self.iteration_count,
            "tool_traces": [t.to_dict() for t in self.tool_traces],
            "llm_traces": [l.to_dict() for l in self.llm_traces],
            "parent_event_id": self.parent_event_id,
            "task_id": self.task_id,
        }


@dataclass
class TaskTrace:
    """Trace record for a Task execution.

    Captures the complete execution of a task, including
    the agent execution and all sub-traces.

    Attributes:
        task_trace_id: Unique identifier for this task execution
        task_id: Original task UUID
        task_name: Name or description of the task
        expected_output: Expected output of the task
        status: Current status
        error: Error information (if failed)
        output_raw: Raw output string
        output_format: Format of the output
        started_at: Start timestamp
        finished_at: Finish timestamp
        duration_ms: Duration in milliseconds
        retry_count: Number of retries (e.g., from guardrails)
        was_skipped: Whether this task was skipped (conditional tasks)
        agent_trace: Agent execution trace
        parent_task_ids: List of parent task IDs for context/dependencies
        context_tasks: List of context task IDs
        guardrail_failed: Whether guardrail validation failed
    """
    task_trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str = ""
    task_name: str = ""
    expected_output: Optional[str] = None
    status: TraceStatus = TraceStatus.PENDING
    error: Optional[TraceError] = None
    output_raw: Optional[str] = None
    output_format: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_ms: Optional[float] = None
    retry_count: int = 0
    was_skipped: bool = False
    agent_role: Optional[str] = None
    agent_trace: Optional[AgentTrace] = None
    parent_task_ids: list[str] = field(default_factory=list)
    context_tasks: list[str] = field(default_factory=list)
    guardrail_failed: bool = False
    parent_event_id: Optional[str] = None

    def start(self) -> None:
        self.status = TraceStatus.RUNNING
        self.started_at = datetime.now(timezone.utc).isoformat()

    def finish(
        self,
        output_raw: str,
        output_format: Optional[str] = None,
        was_skipped: bool = False,
    ) -> None:
        self.status = TraceStatus.SKIPPED if was_skipped else TraceStatus.COMPLETED
        self.output_raw = output_raw
        self.output_format = output_format
        self.was_skipped = was_skipped
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._calculate_duration()

    def fail(self, error: Exception) -> None:
        self.status = TraceStatus.FAILED
        self.error = TraceError(
            error_type=type(error).__name__,
            error_message=str(error),
        )
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._calculate_duration()

    def set_agent_trace(self, agent_trace: AgentTrace) -> None:
        agent_trace.task_id = self.task_id
        self.agent_trace = agent_trace
        self.agent_role = agent_trace.agent_role

    def _calculate_duration(self) -> None:
        if self.started_at and self.finished_at:
            try:
                start = datetime.fromisoformat(self.started_at.replace("Z", "+00:00"))
                end = datetime.fromisoformat(self.finished_at.replace("Z", "+00:00"))
                self.duration_ms = (end - start).total_seconds() * 1000
            except (ValueError, AttributeError):
                self.duration_ms = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_trace_id": self.task_trace_id,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "expected_output": self.expected_output,
            "status": self.status.value,
            "error": self.error.to_dict() if self.error else None,
            "output_raw": self.output_raw,
            "output_format": self.output_format,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "retry_count": self.retry_count,
            "was_skipped": self.was_skipped,
            "agent_role": self.agent_role,
            "agent_trace": self.agent_trace.to_dict() if self.agent_trace else None,
            "parent_task_ids": self.parent_task_ids,
            "context_tasks": self.context_tasks,
            "guardrail_failed": self.guardrail_failed,
            "parent_event_id": self.parent_event_id,
        }


@dataclass
class ExecutionTrace:
    """Complete structured trace of a Crew execution.

    This is the top-level trace object that captures the entire
    execution flow of a Crew, including all tasks, agents, tools,
    and LLM calls.

    Attributes:
        trace_id: Unique identifier for this execution trace
        crew_name: Name of the crew
        status: Overall execution status
        error: Top-level error (if any)
        started_at: Start timestamp
        finished_at: Finish timestamp
        duration_ms: Total duration in milliseconds
        task_traces: List of task execution traces
        summary: Computed summary for quick access
    """
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    crew_name: str = "crew"
    status: TraceStatus = TraceStatus.PENDING
    error: Optional[TraceError] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_ms: Optional[float] = None
    task_traces: list[TaskTrace] = field(default_factory=list)
    _summary_cache: Optional[dict[str, Any]] = field(default=None, repr=False)

    def start(self) -> None:
        self.status = TraceStatus.RUNNING
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._summary_cache = None

    def finish(self) -> None:
        self.status = TraceStatus.COMPLETED
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._calculate_duration()
        self._summary_cache = None

    def fail(self, error: Exception) -> None:
        self.status = TraceStatus.FAILED
        self.error = TraceError(
            error_type=type(error).__name__,
            error_message=str(error),
        )
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self._calculate_duration()
        self._summary_cache = None

    def add_task_trace(self, task_trace: TaskTrace) -> None:
        self.task_traces.append(task_trace)
        self._summary_cache = None

    def get_task_trace_by_id(self, task_id: str) -> Optional[TaskTrace]:
        """Get a task trace by its original task ID.

        Args:
            task_id: The UUID of the task

        Returns:
            The TaskTrace if found, None otherwise
        """
        for task_trace in self.task_traces:
            if task_trace.task_id == task_id:
                return task_trace
        return None

    def _calculate_duration(self) -> None:
        if self.started_at and self.finished_at:
            try:
                start = datetime.fromisoformat(self.started_at.replace("Z", "+00:00"))
                end = datetime.fromisoformat(self.finished_at.replace("Z", "+00:00"))
                self.duration_ms = (end - start).total_seconds() * 1000
            except (ValueError, AttributeError):
                self.duration_ms = None

    def get_summary(self) -> dict[str, Any]:
        """Get a computed summary of the trace for quick inspection.

        Returns:
            A dictionary containing summary statistics and key information.
        """
        if self._summary_cache is not None:
            return self._summary_cache

        total_tasks = len(self.task_traces)
        completed_tasks = sum(1 for t in self.task_traces if t.status == TraceStatus.COMPLETED)
        failed_tasks = sum(1 for t in self.task_traces if t.status == TraceStatus.FAILED)
        skipped_tasks = sum(1 for t in self.task_traces if t.status == TraceStatus.SKIPPED)

        total_tools = 0
        failed_tools = 0
        total_llm_calls = 0
        total_tokens = 0

        for task_trace in self.task_traces:
            if task_trace.agent_trace:
                total_tools += len(task_trace.agent_trace.tool_traces)
                failed_tools += sum(
                    1 for t in task_trace.agent_trace.tool_traces
                    if t.status == TraceStatus.FAILED
                )
                total_llm_calls += len(task_trace.agent_trace.llm_traces)
                for llm_trace in task_trace.agent_trace.llm_traces:
                    if llm_trace.total_tokens:
                        total_tokens += llm_trace.total_tokens

        failed_task_details: list[dict[str, Any]] = []
        for task_trace in self.task_traces:
            if task_trace.status == TraceStatus.FAILED:
                detail = {
                    "task_id": task_trace.task_id,
                    "task_name": task_trace.task_name,
                    "error": task_trace.error.to_dict() if task_trace.error else None,
                }
                if task_trace.agent_trace:
                    failed_tool_details = [
                        {
                            "tool_name": t.tool_name,
                            "error": t.error.to_dict() if t.error else None,
                        }
                        for t in task_trace.agent_trace.tool_traces
                        if t.status == TraceStatus.FAILED
                    ]
                    if failed_tool_details:
                        detail["failed_tools"] = failed_tool_details
                failed_task_details.append(detail)

        summary = {
            "trace_id": self.trace_id,
            "crew_name": self.crew_name,
            "status": self.status.value,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "tasks": {
                "total": total_tasks,
                "completed": completed_tasks,
                "failed": failed_tasks,
                "skipped": skipped_tasks,
            },
            "tools": {
                "total": total_tools,
                "failed": failed_tools,
            },
            "llm": {
                "total_calls": total_llm_calls,
                "total_tokens": total_tokens,
            },
            "failed_task_details": failed_task_details,
            "has_errors": failed_tasks > 0 or failed_tools > 0,
        }

        if self.error:
            summary["crew_error"] = self.error.to_dict()

        self._summary_cache = summary
        return summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "crew_name": self.crew_name,
            "status": self.status.value,
            "error": self.error.to_dict() if self.error else None,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "task_traces": [t.to_dict() for t in self.task_traces],
            "summary": self.get_summary(),
        }


class TraceStore:
    """Thread-local storage for the current execution trace.

    This class provides context-aware storage for the current
    ExecutionTrace, allowing it to be accessed throughout the
    execution flow without passing it explicitly.
    """

    import contextvars

    _current_trace: contextvars.ContextVar[Optional[ExecutionTrace]] = (
        contextvars.ContextVar("_current_execution_trace", default=None)
    )
    _token: Optional[Any] = None

    @classmethod
    def start_trace(cls, crew_name: str = "crew") -> ExecutionTrace:
        """Start a new execution trace.

        Args:
            crew_name: Name of the crew being executed

        Returns:
            The new ExecutionTrace instance
        """
        trace = ExecutionTrace(crew_name=crew_name)
        trace.start()
        cls._token = cls._current_trace.set(trace)
        return trace

    @classmethod
    def get_current_trace(cls) -> Optional[ExecutionTrace]:
        """Get the current execution trace.

        Returns:
            The current ExecutionTrace if one is active, None otherwise
        """
        return cls._current_trace.get()

    @classmethod
    def end_trace(cls, success: bool = True, error: Optional[Exception] = None) -> Optional[ExecutionTrace]:
        """End the current execution trace.

        Args:
            success: Whether the execution was successful
            error: Optional exception if execution failed

        Returns:
            The completed ExecutionTrace, or None if no trace was active
        """
        trace = cls._current_trace.get()
        if trace is None:
            return None

        if error:
            trace.fail(error)
        elif not success:
            trace.status = TraceStatus.FAILED
            trace.finished_at = datetime.now(timezone.utc).isoformat()
        else:
            trace.finish()

        if cls._token is not None:
            try:
                cls._current_trace.reset(cls._token)
            except (ValueError, LookupError):
                pass
            cls._token = None

        return trace
