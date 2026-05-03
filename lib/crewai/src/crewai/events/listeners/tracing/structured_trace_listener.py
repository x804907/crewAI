"""Structured trace listener for building detailed execution traces.

This listener creates structured, queryable execution traces that capture
the complete Crew -> Task -> Agent -> Tool -> Output execution flow
with detailed timing, error, and dependency information.

Key features:
- Listens to all relevant execution events
- Builds hierarchical trace structure (Crew -> Task -> Agent -> Tool -> LLM)
- Captures errors with detailed information
- Tracks timing and performance metrics
- Supports conditional tasks (skip tracking)
- Supports retry tracking
"""

from __future__ import annotations

import traceback
from typing import Any, Optional

from crewai.events.base_event_listener import BaseEventListener
from crewai.events.base_events import BaseEvent
from crewai.events.event_bus import CrewAIEventsBus
from crewai.events.listeners.tracing.structured_trace import (
    AgentTrace,
    ExecutionTrace,
    LLMTrace,
    TaskTrace,
    ToolTrace,
    TraceStore,
)
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionErrorEvent,
    AgentExecutionStartedEvent,
)
from crewai.events.types.crew_events import (
    CrewKickoffCompletedEvent,
    CrewKickoffFailedEvent,
    CrewKickoffStartedEvent,
)
from crewai.events.types.llm_events import (
    LLMCallCompletedEvent,
    LLMCallFailedEvent,
    LLMCallStartedEvent,
)
from crewai.events.types.task_events import (
    TaskCompletedEvent,
    TaskFailedEvent,
    TaskStartedEvent,
)
from crewai.events.types.tool_usage_events import (
    ToolUsageErrorEvent,
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
)


class StructuredTraceListener(BaseEventListener):
    """Listener that builds structured execution traces from events.

    This listener:
    1. Listens to all relevant execution events
    2. Builds a hierarchical ExecutionTrace structure
    3. Captures detailed timing, error, and dependency information
    4. Maintains state using TraceStore for context-aware access

    The trace can be accessed via:
    - TraceStore.get_current_trace() during execution
    - The last_trace attribute after execution completes
    """

    _instance: Optional["StructuredTraceListener"] = None
    _initialized: bool = False
    _listeners_setup: bool = False

    def __new__(cls) -> "StructuredTraceListener":
        """Create or return singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        super().__init__()
        self._initialized = True
        self.last_trace: Optional[ExecutionTrace] = None

        self._current_task_trace: Optional[TaskTrace] = None
        self._current_agent_trace: Optional[AgentTrace] = None

        self._event_to_task_trace: dict[str, TaskTrace] = {}
        self._event_to_agent_trace: dict[str, AgentTrace] = {}
        self._event_to_tool_trace: dict[str, ToolTrace] = {}
        self._event_to_llm_trace: dict[str, LLMTrace] = {}

    def setup_listeners(self, event_bus: CrewAIEventsBus) -> None:
        """Register all event listeners on the event bus.

        Args:
            event_bus: The CrewAIEventsBus to register listeners on
        """
        if self._listeners_setup:
            return

        self._register_crew_event_handlers(event_bus)
        self._register_task_event_handlers(event_bus)
        self._register_agent_event_handlers(event_bus)
        self._register_tool_event_handlers(event_bus)
        self._register_llm_event_handlers(event_bus)

        self._listeners_setup = True

    def _register_crew_event_handlers(self, event_bus: CrewAIEventsBus) -> None:
        """Register handlers for crew-level events."""

        @event_bus.on(CrewKickoffStartedEvent)
        def on_crew_started(source: Any, event: CrewKickoffStartedEvent) -> None:
            crew_name = getattr(event, "crew_name", "crew")
            trace = TraceStore.start_trace(crew_name=crew_name)
            self.last_trace = trace

        @event_bus.on(CrewKickoffCompletedEvent)
        def on_crew_completed(source: Any, event: CrewKickoffCompletedEvent) -> None:
            trace = TraceStore.get_current_trace()
            if trace:
                completed_trace = TraceStore.end_trace(success=True)
                if completed_trace:
                    self.last_trace = completed_trace

        @event_bus.on(CrewKickoffFailedEvent)
        def on_crew_failed(source: Any, event: CrewKickoffFailedEvent) -> None:
            trace = TraceStore.get_current_trace()
            if trace:
                error = Exception(event.error) if event.error else Exception("Crew execution failed")
                completed_trace = TraceStore.end_trace(success=False, error=error)
                if completed_trace:
                    self.last_trace = completed_trace

    def _register_task_event_handlers(self, event_bus: CrewAIEventsBus) -> None:
        """Register handlers for task-level events."""

        @event_bus.on(TaskStartedEvent)
        def on_task_started(source: Any, event: TaskStartedEvent) -> None:
            trace = TraceStore.get_current_trace()
            if trace is None:
                return

            task = getattr(event, "task", None)
            if task is None:
                return

            task_trace = TaskTrace(
                task_id=str(task.id),
                task_name=getattr(task, "name", None) or getattr(task, "description", ""),
                expected_output=getattr(task, "expected_output", None),
                parent_event_id=getattr(event, "parent_event_id", None),
            )

            context = getattr(task, "context", None)
            if context and hasattr(context, "__iter__") and not isinstance(context, str):
                for ctx_task in context:
                    ctx_id = getattr(ctx_task, "id", None)
                    if ctx_id:
                        task_trace.context_tasks.append(str(ctx_id))

            task_trace.start()
            trace.add_task_trace(task_trace)

            self._current_task_trace = task_trace
            self._event_to_task_trace[event.event_id] = task_trace

        @event_bus.on(TaskCompletedEvent)
        def on_task_completed(source: Any, event: TaskCompletedEvent) -> None:
            task_trace = self._find_task_trace(event)
            if task_trace is None:
                return

            output = getattr(event, "output", None)
            output_raw = getattr(output, "raw", "") if output else ""
            output_format = str(getattr(output, "output_format", "RAW")) if output else None

            was_skipped = getattr(event, "was_skipped", False)

            task_trace.finish(
                output_raw=output_raw,
                output_format=output_format,
                was_skipped=was_skipped,
            )

            if event.parent_event_id in self._event_to_task_trace:
                del self._event_to_task_trace[event.parent_event_id]

            self._current_task_trace = None

        @event_bus.on(TaskFailedEvent)
        def on_task_failed(source: Any, event: TaskFailedEvent) -> None:
            task_trace = self._find_task_trace(event)
            if task_trace is None:
                return

            error = Exception(event.error) if event.error else Exception("Task execution failed")
            task_trace.fail(error)

            if event.parent_event_id in self._event_to_task_trace:
                del self._event_to_task_trace[event.parent_event_id]

            self._current_task_trace = None

    def _register_agent_event_handlers(self, event_bus: CrewAIEventsBus) -> None:
        """Register handlers for agent-level events."""

        @event_bus.on(AgentExecutionStartedEvent)
        def on_agent_started(source: Any, event: AgentExecutionStartedEvent) -> None:
            agent = getattr(event, "agent", None)
            if agent is None:
                return

            agent_trace = AgentTrace(
                agent_role=getattr(agent, "role", ""),
                agent_goal=getattr(agent, "goal", None),
                parent_event_id=getattr(event, "parent_event_id", None),
            )

            if self._current_task_trace:
                agent_trace.task_id = self._current_task_trace.task_id
                self._current_task_trace.set_agent_trace(agent_trace)

            agent_trace.start()

            self._current_agent_trace = agent_trace
            self._event_to_agent_trace[event.event_id] = agent_trace

        @event_bus.on(AgentExecutionCompletedEvent)
        def on_agent_completed(source: Any, event: AgentExecutionCompletedEvent) -> None:
            agent_trace = self._find_agent_trace(event)
            if agent_trace is None:
                return

            output = getattr(event, "output", "")
            agent_trace.finish(output=output)

            if event.parent_event_id in self._event_to_agent_trace:
                del self._event_to_agent_trace[event.parent_event_id]

            self._current_agent_trace = None

        @event_bus.on(AgentExecutionErrorEvent)
        def on_agent_error(source: Any, event: AgentExecutionErrorEvent) -> None:
            agent_trace = self._find_agent_trace(event)
            if agent_trace is None:
                return

            error = Exception(event.error) if event.error else Exception("Agent execution error")
            agent_trace.fail(error)

            if event.parent_event_id in self._event_to_agent_trace:
                del self._event_to_agent_trace[event.parent_event_id]

            self._current_agent_trace = None

    def _register_tool_event_handlers(self, event_bus: CrewAIEventsBus) -> None:
        """Register handlers for tool-level events."""

        @event_bus.on(ToolUsageStartedEvent)
        def on_tool_started(source: Any, event: ToolUsageStartedEvent) -> None:
            tool_args = getattr(event, "tool_args", {})
            if isinstance(tool_args, str):
                try:
                    import json
                    tool_args = json.loads(tool_args)
                except (ValueError, json.JSONDecodeError):
                    tool_args = {}

            run_attempts = getattr(event, "run_attempts", 1)

            tool_trace = ToolTrace(
                tool_name=getattr(event, "tool_name", ""),
                tool_args=tool_args if isinstance(tool_args, dict) else {},
                agent_role=getattr(event, "agent_role", None),
                task_id=getattr(event, "task_id", None),
                parent_event_id=getattr(event, "parent_event_id", None),
            )

            tool_trace.retry_count = run_attempts - 1

            if self._current_agent_trace:
                tool_trace.agent_role = self._current_agent_trace.agent_role
                self._current_agent_trace.add_tool_trace(tool_trace)

            tool_trace.start()

            self._event_to_tool_trace[event.event_id] = tool_trace

        @event_bus.on(ToolUsageFinishedEvent)
        def on_tool_finished(source: Any, event: ToolUsageFinishedEvent) -> None:
            tool_trace = self._find_tool_trace(event)
            if tool_trace is None:
                return

            output = getattr(event, "output", "")
            output_str = str(output) if output is not None else ""
            from_cache = getattr(event, "from_cache", False)

            tool_trace.finish(output=output_str, from_cache=from_cache)

            started_at = getattr(event, "started_at", None)
            finished_at = getattr(event, "finished_at", None)
            if started_at and finished_at:
                try:
                    from datetime import datetime
                    if isinstance(started_at, datetime) and isinstance(finished_at, datetime):
                        tool_trace.duration_ms = (finished_at - started_at).total_seconds() * 1000
                except (ValueError, TypeError):
                    pass

            if event.parent_event_id in self._event_to_tool_trace:
                del self._event_to_tool_trace[event.parent_event_id]

        @event_bus.on(ToolUsageErrorEvent)
        def on_tool_error(source: Any, event: ToolUsageErrorEvent) -> None:
            tool_trace = self._find_tool_trace(event)
            if tool_trace is None:
                return

            error = getattr(event, "error", None)
            if not isinstance(error, Exception):
                error = Exception(str(error)) if error else Exception("Tool execution error")

            stack_trace = None
            try:
                stack_trace = traceback.format_exc()
            except Exception:
                pass

            tool_trace.fail(error=error, stack_trace=stack_trace)

            if self._current_task_trace:
                if self._current_task_trace.agent_trace:
                    for tt in self._current_task_trace.agent_trace.tool_traces:
                        if tt.tool_trace_id == tool_trace.tool_trace_id:
                            tt.retry_count += 1
                            break

            if event.parent_event_id in self._event_to_tool_trace:
                del self._event_to_tool_trace[event.parent_event_id]

    def _register_llm_event_handlers(self, event_bus: CrewAIEventsBus) -> None:
        """Register handlers for LLM-level events."""

        @event_bus.on(LLMCallStartedEvent)
        def on_llm_started(source: Any, event: LLMCallStartedEvent) -> None:
            llm_trace = LLMTrace(
                model=getattr(event, "model", None),
                task_id=getattr(event, "task_id", None),
                parent_event_id=getattr(event, "parent_event_id", None),
            )

            if self._current_agent_trace:
                llm_trace.agent_role = self._current_agent_trace.agent_role
                self._current_agent_trace.add_llm_trace(llm_trace)

            llm_trace.start()

            self._event_to_llm_trace[event.event_id] = llm_trace

        @event_bus.on(LLMCallCompletedEvent)
        def on_llm_completed(source: Any, event: LLMCallCompletedEvent) -> None:
            llm_trace = self._find_llm_trace(event)
            if llm_trace is None:
                return

            llm_trace.finish(
                model=getattr(event, "model", None),
                prompt_tokens=getattr(event, "prompt_tokens", None),
                completion_tokens=getattr(event, "completion_tokens", None),
                total_tokens=getattr(event, "total_tokens", None),
            )

            if event.parent_event_id in self._event_to_llm_trace:
                del self._event_to_llm_trace[event.parent_event_id]

        @event_bus.on(LLMCallFailedEvent)
        def on_llm_failed(source: Any, event: LLMCallFailedEvent) -> None:
            llm_trace = self._find_llm_trace(event)
            if llm_trace is None:
                return

            error = getattr(event, "error", None)
            if not isinstance(error, Exception):
                error = Exception(str(error)) if error else Exception("LLM call failed")

            llm_trace.fail(error=error)

            if event.parent_event_id in self._event_to_llm_trace:
                del self._event_to_llm_trace[event.parent_event_id]

    def _find_task_trace(self, event: BaseEvent) -> Optional[TaskTrace]:
        """Find the task trace for an event using parent relationships.

        Args:
            event: The event to find a task trace for

        Returns:
            The TaskTrace if found, None otherwise
        """
        parent_id = getattr(event, "parent_event_id", None)
        if parent_id and parent_id in self._event_to_task_trace:
            return self._event_to_task_trace[parent_id]

        if self._current_task_trace:
            return self._current_task_trace

        return None

    def _find_agent_trace(self, event: BaseEvent) -> Optional[AgentTrace]:
        """Find the agent trace for an event using parent relationships.

        Args:
            event: The event to find an agent trace for

        Returns:
            The AgentTrace if found, None otherwise
        """
        parent_id = getattr(event, "parent_event_id", None)
        if parent_id and parent_id in self._event_to_agent_trace:
            return self._event_to_agent_trace[parent_id]

        if self._current_agent_trace:
            return self._current_agent_trace

        return None

    def _find_tool_trace(self, event: BaseEvent) -> Optional[ToolTrace]:
        """Find the tool trace for an event using parent relationships.

        Args:
            event: The event to find a tool trace for

        Returns:
            The ToolTrace if found, None otherwise
        """
        parent_id = getattr(event, "parent_event_id", None)
        if parent_id and parent_id in self._event_to_tool_trace:
            return self._event_to_tool_trace[parent_id]

        if self._current_agent_trace and self._current_agent_trace.tool_traces:
            return self._current_agent_trace.tool_traces[-1]

        return None

    def _find_llm_trace(self, event: BaseEvent) -> Optional[LLMTrace]:
        """Find the LLM trace for an event using parent relationships.

        Args:
            event: The event to find an LLM trace for

        Returns:
            The LLMTrace if found, None otherwise
        """
        parent_id = getattr(event, "parent_event_id", None)
        if parent_id and parent_id in self._event_to_llm_trace:
            return self._event_to_llm_trace[parent_id]

        if self._current_agent_trace and self._current_agent_trace.llm_traces:
            return self._current_agent_trace.llm_traces[-1]

        return None

    def mark_task_skipped(self, task_id: str, reason: str = "Conditional task skipped") -> bool:
        """Mark a task as skipped in the trace.

        This is used for conditional tasks that are not executed.

        Args:
            task_id: The UUID of the skipped task
            reason: Reason for skipping

        Returns:
            True if the task was found and marked, False otherwise
        """
        trace = TraceStore.get_current_trace()
        if trace is None:
            return False

        task_trace = trace.get_task_trace_by_id(task_id)
        if task_trace is None:
            return False

        task_trace.finish(
            output_raw="",
            output_format="SKIPPED",
            was_skipped=True,
        )

        return True

    def reset(self) -> None:
        """Reset the listener state.

        This should be called between test runs or when starting fresh.
        """
        self._current_task_trace = None
        self._current_agent_trace = None
        self._event_to_task_trace.clear()
        self._event_to_agent_trace.clear()
        self._event_to_tool_trace.clear()
        self._event_to_llm_trace.clear()

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance for testing purposes."""
        if cls._instance:
            cls._instance.reset()
        cls._instance = None
        cls._initialized = False
        cls._listeners_setup = False
