"""Tests for structured execution trace functionality.

This module tests the structured trace feature that provides detailed
observability into Crew -> Task -> Agent -> Tool -> Output execution flow.

Test scenarios:
1. Normal execution with complete trace
2. Tool failure with error tracking
3. Retry behavior tracking
4. Skip behavior tracking (conditional tasks)
5. Tracing disabled uses old logic
6. Trace summary in final result
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest
from crewai import Agent, Crew, Task
from crewai.events.listeners.tracing.structured_trace import (
    ExecutionTrace,
    TraceStatus,
    TraceStore,
)
from crewai.events.listeners.tracing.structured_trace_listener import (
    StructuredTraceListener,
)
from crewai.events.listeners.tracing.utils import (
    _tracing_enabled,
    is_tracing_enabled_in_context,
    set_tracing_enabled,
)
from tests.utils import wait_for_event_handlers


class TestStructuredTraceDataModels:
    """Tests for the structured trace data models."""

    def test_tool_trace_basic(self):
        """Test basic ToolTrace functionality."""
        from crewai.events.listeners.tracing.structured_trace import ToolTrace, TraceStatus

        trace = ToolTrace(
            tool_name="search_tool",
            tool_args={"query": "test query"},
        )

        assert trace.tool_name == "search_tool"
        assert trace.tool_args == {"query": "test query"}
        assert trace.status == TraceStatus.PENDING

        trace.start()
        assert trace.status == TraceStatus.RUNNING
        assert trace.started_at is not None

        trace.finish(output="search results")
        assert trace.status == TraceStatus.COMPLETED
        assert trace.tool_output == "search results"
        assert trace.finished_at is not None
        assert trace.duration_ms is not None

    def test_tool_trace_error(self):
        """Test ToolTrace error handling."""
        from crewai.events.listeners.tracing.structured_trace import ToolTrace

        trace = ToolTrace(tool_name="error_tool")
        trace.start()

        error = ValueError("Something went wrong")
        trace.fail(error=error, stack_trace="Traceback (most recent call last)...")

        assert trace.status == TraceStatus.FAILED
        assert trace.error is not None
        assert trace.error.error_type == "ValueError"
        assert trace.error.error_message == "Something went wrong"
        assert trace.error.stack_trace is not None

    def test_agent_trace_nested_structure(self):
        """Test AgentTrace with nested tool and LLM traces."""
        from crewai.events.listeners.tracing.structured_trace import (
            AgentTrace,
            LLMTrace,
            ToolTrace,
        )

        agent_trace = AgentTrace(
            agent_role="Researcher",
            agent_goal="Research the topic",
        )
        agent_trace.start()

        tool_trace = ToolTrace(tool_name="search", tool_args={"q": "test"})
        agent_trace.add_tool_trace(tool_trace)

        llm_trace = LLMTrace(model="gpt-4")
        agent_trace.add_llm_trace(llm_trace)

        assert len(agent_trace.tool_traces) == 1
        assert len(agent_trace.llm_traces) == 1
        assert agent_trace.tool_traces[0].agent_role == "Researcher"

        agent_trace.finish(output="Research complete")
        assert agent_trace.status == TraceStatus.COMPLETED
        assert agent_trace.output == "Research complete"

    def test_task_trace_with_agent_trace(self):
        """Test TaskTrace with nested AgentTrace."""
        from crewai.events.listeners.tracing.structured_trace import (
            AgentTrace,
            TaskTrace,
        )

        task_trace = TaskTrace(
            task_id="task-123",
            task_name="Research Task",
            expected_output="A comprehensive report",
        )
        task_trace.start()

        agent_trace = AgentTrace(agent_role="Researcher")
        task_trace.set_agent_trace(agent_trace)

        assert task_trace.agent_trace is not None
        assert task_trace.agent_trace.task_id == "task-123"
        assert task_trace.agent_role == "Researcher"

        task_trace.finish(output_raw="Task completed", output_format="RAW")
        assert task_trace.status == TraceStatus.COMPLETED
        assert task_trace.output_raw == "Task completed"

    def test_execution_trace_summary(self):
        """Test ExecutionTrace summary generation."""
        from crewai.events.listeners.tracing.structured_trace import (
            AgentTrace,
            ExecutionTrace,
            LLMTrace,
            TaskTrace,
            ToolTrace,
        )

        trace = ExecutionTrace(crew_name="Test Crew")
        trace.start()

        task1 = TaskTrace(task_id="task-1", task_name="Task 1")
        task1.start()
        agent1 = AgentTrace(agent_role="Agent 1")
        agent1.start()
        tool1 = ToolTrace(tool_name="tool1")
        tool1.start()
        tool1.finish(output="result")
        agent1.add_tool_trace(tool1)
        llm1 = LLMTrace(model="gpt-4", total_tokens=100)
        llm1.start()
        llm1.finish()
        agent1.add_llm_trace(llm1)
        agent1.finish(output="done")
        task1.set_agent_trace(agent1)
        task1.finish(output_raw="done")
        trace.add_task_trace(task1)

        task2 = TaskTrace(task_id="task-2", task_name="Task 2")
        task2.start()
        task2.fail(error=ValueError("Task failed"))
        trace.add_task_trace(task2)

        trace.finish()

        summary = trace.get_summary()
        assert summary["crew_name"] == "Test Crew"
        assert summary["tasks"]["total"] == 2
        assert summary["tasks"]["completed"] == 1
        assert summary["tasks"]["failed"] == 1
        assert summary["tools"]["total"] == 1
        assert summary["tools"]["failed"] == 0
        assert summary["llm"]["total_tokens"] == 100
        assert summary["has_errors"] is True

        assert len(summary["failed_task_details"]) == 1
        assert summary["failed_task_details"][0]["task_id"] == "task-2"

    def test_task_trace_skipped(self):
        """Test TaskTrace for skipped tasks (conditional tasks)."""
        from crewai.events.listeners.tracing.structured_trace import TaskTrace

        task_trace = TaskTrace(
            task_id="task-skipped",
            task_name="Conditional Task",
        )
        task_trace.start()
        task_trace.finish(
            output_raw="",
            output_format="SKIPPED",
            was_skipped=True,
        )

        assert task_trace.status == TraceStatus.SKIPPED
        assert task_trace.was_skipped is True

    def test_trace_store_context_management(self):
        """Test TraceStore context management."""
        import contextvars

        # Reset any existing trace
        try:
            token = TraceStore._current_trace.set(None)
            TraceStore._current_trace.reset(token)
        except Exception:
            pass

        trace = TraceStore.start_trace(crew_name="Test Crew")
        assert trace is not None
        assert trace.crew_name == "Test Crew"
        assert TraceStore.get_current_trace() is trace

        ended_trace = TraceStore.end_trace(success=True)
        assert ended_trace is not None
        assert ended_trace.status == TraceStatus.COMPLETED
        assert TraceStore.get_current_trace() is None

    def test_trace_store_error_handling(self):
        """Test TraceStore error handling."""
        trace = TraceStore.start_trace(crew_name="Test Crew")
        error = ValueError("Execution failed")
        ended_trace = TraceStore.end_trace(success=False, error=error)

        assert ended_trace is not None
        assert ended_trace.status == TraceStatus.FAILED
        assert ended_trace.error is not None
        assert ended_trace.error.error_type == "ValueError"


class TestStructuredTraceListener:
    """Tests for the StructuredTraceListener."""

    @pytest.fixture(autouse=True)
    def reset_listeners(self):
        """Reset all tracing singletons between tests."""
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.event_listener import EventListener
        from crewai.events.listeners.tracing.trace_listener import (
            TraceCollectionListener,
        )

        # Reset tracing contextvar
        try:
            token = _tracing_enabled.set(None)
            _tracing_enabled.reset(token)
        except Exception:
            pass

        # Clear event bus handlers
        with crewai_event_bus._rwlock.w_locked():
            crewai_event_bus._sync_handlers = {}
            crewai_event_bus._async_handlers = {}
            crewai_event_bus._handler_dependencies = {}
            crewai_event_bus._execution_plan_cache = {}

        # Reset TraceCollectionListener singleton
        if TraceCollectionListener._instance is not None:
            instance_dict = TraceCollectionListener._instance.__dict__
            if "_initialized" in instance_dict:
                del TraceCollectionListener._instance._initialized
            if "_listeners_setup" in instance_dict:
                del TraceCollectionListener._instance._listeners_setup

        TraceCollectionListener._instance = None
        TraceCollectionListener._initialized = False
        TraceCollectionListener._listeners_setup = False

        # Reset StructuredTraceListener singleton
        StructuredTraceListener.reset_instance()

        # Reset EventListener singleton
        if hasattr(EventListener, "_instance"):
            EventListener._instance = None

        yield

        # Cleanup after test
        with crewai_event_bus._rwlock.w_locked():
            crewai_event_bus._sync_handlers = {}
            crewai_event_bus._async_handlers = {}
            crewai_event_bus._handler_dependencies = {}
            crewai_event_bus._execution_plan_cache = {}

        StructuredTraceListener.reset_instance()

        if hasattr(EventListener, "_instance"):
            EventListener._instance = None

    @pytest.fixture(autouse=True)
    def mock_user_data_and_auth(self):
        """Mock user data and auth to avoid file system pollution."""
        with (
            patch(
                "crewai.events.listeners.tracing.utils._load_user_data",
                return_value={},
            ),
            patch(
                "crewai.cli.authentication.token.get_auth_token",
                return_value="mock_token",
            ),
            patch(
                "crewai.events.listeners.tracing.trace_listener.get_auth_token",
                return_value="mock_token",
            ),
            patch(
                "crewai.events.listeners.tracing.trace_batch_manager.get_auth_token",
                return_value="mock_token",
            ),
        ):
            yield

    @pytest.fixture(autouse=True)
    def mock_plus_api(self):
        """Mock PlusAPI calls to avoid network requests."""
        with (
            patch("requests.post") as mock_post,
            patch("requests.get") as mock_get,
            patch("requests.put") as mock_put,
            patch("requests.delete") as mock_delete,
        ):
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "id": "mock-trace-id",
                "status": "success",
            }
            mock_response.raise_for_status.return_value = None

            mock_post.return_value = mock_response
            mock_get.return_value = mock_response
            mock_put.return_value = mock_response
            mock_delete.return_value = mock_response

            yield

    def test_listener_creates_trace_on_crew_start(self):
        """Test that listener creates trace when crew starts."""
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.crew_events import CrewKickoffStartedEvent

        listener = StructuredTraceListener()
        listener.setup_listeners(crewai_event_bus)

        # Enable tracing
        token = set_tracing_enabled(True)

        try:
            crewai_event_bus.emit(
                self,
                CrewKickoffStartedEvent(crew_name="Test Crew"),
            )

            wait_for_event_handlers()

            assert listener.last_trace is not None
            assert listener.last_trace.crew_name == "Test Crew"
            assert listener.last_trace.status == TraceStatus.RUNNING
        finally:
            _tracing_enabled.reset(token)

    def test_listener_completes_trace_on_crew_complete(self):
        """Test that listener completes trace when crew completes."""
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.crew_events import (
            CrewKickoffCompletedEvent,
            CrewKickoffStartedEvent,
        )

        listener = StructuredTraceListener()
        listener.setup_listeners(crewai_event_bus)

        token = set_tracing_enabled(True)

        try:
            crewai_event_bus.emit(
                self,
                CrewKickoffStartedEvent(crew_name="Test Crew"),
            )
            wait_for_event_handlers()

            crewai_event_bus.emit(
                self,
                CrewKickoffCompletedEvent(crew_name="Test Crew"),
            )
            wait_for_event_handlers()

            assert listener.last_trace is not None
            assert listener.last_trace.status == TraceStatus.COMPLETED
        finally:
            _tracing_enabled.reset(token)

    def test_listener_fails_trace_on_crew_failure(self):
        """Test that listener marks trace as failed on crew failure."""
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.crew_events import (
            CrewKickoffFailedEvent,
            CrewKickoffStartedEvent,
        )

        listener = StructuredTraceListener()
        listener.setup_listeners(crewai_event_bus)

        token = set_tracing_enabled(True)

        try:
            crewai_event_bus.emit(
                self,
                CrewKickoffStartedEvent(crew_name="Test Crew"),
            )
            wait_for_event_handlers()

            crewai_event_bus.emit(
                self,
                CrewKickoffFailedEvent(crew_name="Test Crew", error="Something went wrong"),
            )
            wait_for_event_handlers()

            assert listener.last_trace is not None
            assert listener.last_trace.status == TraceStatus.FAILED
            assert listener.last_trace.error is not None
        finally:
            _tracing_enabled.reset(token)

    def test_listener_task_events(self):
        """Test that listener handles task start/complete events."""
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.crew_events import CrewKickoffStartedEvent
        from crewai.events.types.task_events import (
            TaskCompletedEvent,
            TaskStartedEvent,
        )
        from crewai.tasks.task_output import TaskOutput

        listener = StructuredTraceListener()
        listener.setup_listeners(crewai_event_bus)

        token = set_tracing_enabled(True)

        try:
            # Start crew
            crewai_event_bus.emit(
                self,
                CrewKickoffStartedEvent(crew_name="Test Crew"),
            )
            wait_for_event_handlers()

            # Create mock task
            mock_task = MagicMock()
            mock_task.id = "task-123"
            mock_task.name = "Test Task"
            mock_task.description = "Do something"
            mock_task.expected_output = "Result"

            # Start task
            crewai_event_bus.emit(
                self,
                TaskStartedEvent(task=mock_task, context=None),
            )
            wait_for_event_handlers()

            assert listener.last_trace is not None
            assert len(listener.last_trace.task_traces) == 1
            assert listener.last_trace.task_traces[0].status == TraceStatus.RUNNING

            # Complete task
            task_output = TaskOutput(
                description="Task done",
                raw="Task completed successfully",
                agent="Test Agent",
            )
            crewai_event_bus.emit(
                self,
                TaskCompletedEvent(task=mock_task, output=task_output),
            )
            wait_for_event_handlers()

            assert listener.last_trace.task_traces[0].status == TraceStatus.COMPLETED
            assert listener.last_trace.task_traces[0].output_raw == "Task completed successfully"
        finally:
            _tracing_enabled.reset(token)

    def test_listener_task_failed_event(self):
        """Test that listener handles task failure events."""
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.crew_events import CrewKickoffStartedEvent
        from crewai.events.types.task_events import TaskFailedEvent, TaskStartedEvent

        listener = StructuredTraceListener()
        listener.setup_listeners(crewai_event_bus)

        token = set_tracing_enabled(True)

        try:
            crewai_event_bus.emit(
                self,
                CrewKickoffStartedEvent(crew_name="Test Crew"),
            )
            wait_for_event_handlers()

            mock_task = MagicMock()
            mock_task.id = "task-failed"
            mock_task.name = "Failing Task"

            crewai_event_bus.emit(
                self,
                TaskStartedEvent(task=mock_task, context=None),
            )
            wait_for_event_handlers()

            crewai_event_bus.emit(
                self,
                TaskFailedEvent(task=mock_task, error="Task failed for some reason"),
            )
            wait_for_event_handlers()

            assert len(listener.last_trace.task_traces) == 1
            assert listener.last_trace.task_traces[0].status == TraceStatus.FAILED
            assert listener.last_trace.task_traces[0].error is not None
        finally:
            _tracing_enabled.reset(token)

    def test_listener_tool_events(self):
        """Test that listener handles tool usage events."""
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.agent_events import (
            AgentExecutionCompletedEvent,
            AgentExecutionStartedEvent,
        )
        from crewai.events.types.crew_events import CrewKickoffStartedEvent
        from crewai.events.types.task_events import (
            TaskCompletedEvent,
            TaskStartedEvent,
        )
        from crewai.events.types.tool_usage_events import (
            ToolUsageFinishedEvent,
            ToolUsageStartedEvent,
        )
        from crewai.tasks.task_output import TaskOutput
        from datetime import datetime

        listener = StructuredTraceListener()
        listener.setup_listeners(crewai_event_bus)

        token = set_tracing_enabled(True)

        try:
            crewai_event_bus.emit(
                self,
                CrewKickoffStartedEvent(crew_name="Test Crew"),
            )
            wait_for_event_handlers()

            mock_task = MagicMock()
            mock_task.id = "task-1"
            mock_task.name = "Task with Tools"

            mock_agent = MagicMock()
            mock_agent.role = "Tool User"
            mock_agent.goal = "Use tools"

            crewai_event_bus.emit(
                self,
                TaskStartedEvent(task=mock_task, context=None),
            )
            wait_for_event_handlers()

            crewai_event_bus.emit(
                self,
                AgentExecutionStartedEvent(
                    agent=mock_agent,
                    task=mock_task,
                    tools=None,
                    task_prompt="Do something",
                ),
            )
            wait_for_event_handlers()

            # Start tool
            crewai_event_bus.emit(
                self,
                ToolUsageStartedEvent(
                    tool_name="search_tool",
                    tool_args={"query": "test"},
                    from_task=mock_task,
                    from_agent=mock_agent,
                ),
            )
            wait_for_event_handlers()

            # Finish tool
            started_at = datetime.now()
            finished_at = datetime.now()
            crewai_event_bus.emit(
                self,
                ToolUsageFinishedEvent(
                    tool_name="search_tool",
                    tool_args={"query": "test"},
                    output="Search results",
                    from_task=mock_task,
                    from_agent=mock_agent,
                    started_at=started_at,
                    finished_at=finished_at,
                ),
            )
            wait_for_event_handlers()

            # Complete agent
            crewai_event_bus.emit(
                self,
                AgentExecutionCompletedEvent(
                    agent=mock_agent,
                    task=mock_task,
                    output="Agent done",
                ),
            )
            wait_for_event_handlers()

            # Complete task
            task_output = TaskOutput(
                description="Done",
                raw="Task done",
                agent="Tool User",
            )
            crewai_event_bus.emit(
                self,
                TaskCompletedEvent(task=mock_task, output=task_output),
            )
            wait_for_event_handlers()

            # Verify
            task_trace = listener.last_trace.task_traces[0]
            assert task_trace.agent_trace is not None
            assert len(task_trace.agent_trace.tool_traces) == 1

            tool_trace = task_trace.agent_trace.tool_traces[0]
            assert tool_trace.tool_name == "search_tool"
            assert tool_trace.status == TraceStatus.COMPLETED
            assert tool_trace.tool_output == "Search results"
        finally:
            _tracing_enabled.reset(token)

    def test_listener_tool_error_event(self):
        """Test that listener handles tool error events."""
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.agent_events import AgentExecutionStartedEvent
        from crewai.events.types.crew_events import CrewKickoffStartedEvent
        from crewai.events.types.task_events import TaskStartedEvent
        from crewai.events.types.tool_usage_events import (
            ToolUsageErrorEvent,
            ToolUsageStartedEvent,
        )

        listener = StructuredTraceListener()
        listener.setup_listeners(crewai_event_bus)

        token = set_tracing_enabled(True)

        try:
            crewai_event_bus.emit(
                self,
                CrewKickoffStartedEvent(crew_name="Test Crew"),
            )
            wait_for_event_handlers()

            mock_task = MagicMock()
            mock_task.id = "task-1"
            mock_task.name = "Task"

            mock_agent = MagicMock()
            mock_agent.role = "Agent"

            crewai_event_bus.emit(
                self,
                TaskStartedEvent(task=mock_task, context=None),
            )
            wait_for_event_handlers()

            crewai_event_bus.emit(
                self,
                AgentExecutionStartedEvent(
                    agent=mock_agent,
                    task=mock_task,
                    tools=None,
                    task_prompt="Do it",
                ),
            )
            wait_for_event_handlers()

            crewai_event_bus.emit(
                self,
                ToolUsageStartedEvent(
                    tool_name="error_tool",
                    tool_args={},
                    from_task=mock_task,
                    from_agent=mock_agent,
                ),
            )
            wait_for_event_handlers()

            crewai_event_bus.emit(
                self,
                ToolUsageErrorEvent(
                    tool_name="error_tool",
                    tool_args={},
                    error=ValueError("Tool execution failed"),
                    from_task=mock_task,
                    from_agent=mock_agent,
                ),
            )
            wait_for_event_handlers()

            task_trace = listener.last_trace.task_traces[0]
            assert len(task_trace.agent_trace.tool_traces) == 1

            tool_trace = task_trace.agent_trace.tool_traces[0]
            assert tool_trace.status == TraceStatus.FAILED
            assert tool_trace.error is not None
            assert tool_trace.error.error_message == "Tool execution failed"
        finally:
            _tracing_enabled.reset(token)


class TestStructuredTraceIntegration:
    """Integration tests for structured trace with actual Crew execution."""

    @pytest.fixture(autouse=True)
    def reset_listeners(self):
        """Reset all tracing singletons between tests."""
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.event_listener import EventListener
        from crewai.events.listeners.tracing.trace_listener import (
            TraceCollectionListener,
        )

        # Reset tracing contextvar
        try:
            token = _tracing_enabled.set(None)
            _tracing_enabled.reset(token)
        except Exception:
            pass

        # Clear event bus handlers
        with crewai_event_bus._rwlock.w_locked():
            crewai_event_bus._sync_handlers = {}
            crewai_event_bus._async_handlers = {}
            crewai_event_bus._handler_dependencies = {}
            crewai_event_bus._execution_plan_cache = {}

        # Reset TraceCollectionListener singleton
        if TraceCollectionListener._instance is not None:
            instance_dict = TraceCollectionListener._instance.__dict__
            if "_initialized" in instance_dict:
                del TraceCollectionListener._instance._initialized
            if "_listeners_setup" in instance_dict:
                del TraceCollectionListener._instance._listeners_setup

        TraceCollectionListener._instance = None
        TraceCollectionListener._initialized = False
        TraceCollectionListener._listeners_setup = False

        # Reset StructuredTraceListener singleton
        StructuredTraceListener.reset_instance()

        # Reset EventListener singleton
        if hasattr(EventListener, "_instance"):
            EventListener._instance = None

        yield

        # Cleanup after test
        with crewai_event_bus._rwlock.w_locked():
            crewai_event_bus._sync_handlers = {}
            crewai_event_bus._async_handlers = {}
            crewai_event_bus._handler_dependencies = {}
            crewai_event_bus._execution_plan_cache = {}

        StructuredTraceListener.reset_instance()

        if hasattr(EventListener, "_instance"):
            EventListener._instance = None

    @pytest.fixture(autouse=True)
    def mock_user_data_and_auth(self):
        """Mock user data and auth to avoid file system pollution."""
        with (
            patch(
                "crewai.events.listeners.tracing.utils._load_user_data",
                return_value={},
            ),
            patch(
                "crewai.cli.authentication.token.get_auth_token",
                return_value="mock_token",
            ),
            patch(
                "crewai.events.listeners.tracing.trace_listener.get_auth_token",
                return_value="mock_token",
            ),
            patch(
                "crewai.events.listeners.tracing.trace_batch_manager.get_auth_token",
                return_value="mock_token",
            ),
        ):
            yield

    @pytest.fixture(autouse=True)
    def mock_plus_api(self):
        """Mock PlusAPI calls to avoid network requests."""
        with (
            patch("requests.post") as mock_post,
            patch("requests.get") as mock_get,
            patch("requests.put") as mock_put,
            patch("requests.delete") as mock_delete,
        ):
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "id": "mock-trace-id",
                "status": "success",
            }
            mock_response.raise_for_status.return_value = None

            mock_post.return_value = mock_response
            mock_get.return_value = mock_response
            mock_put.return_value = mock_response
            mock_delete.return_value = mock_response

            yield

    @pytest.mark.vcr()
    def test_normal_execution_has_complete_trace(self):
        """Test that normal crew execution generates complete trace when tracing enabled."""
        with patch.dict(
            os.environ,
            {
                "CREWAI_TRACING_ENABLED": "true",
                "CREWAI_DISABLE_TELEMETRY": "true",
                "CREWAI_TESTING": "true",
            },
        ):
            agent = Agent(
                role="Test Agent",
                goal="Test goal",
                backstory="Test backstory",
                llm="gpt-4o-mini",
            )
            task = Task(
                description="Say hello to the world",
                expected_output="hello world",
                agent=agent,
            )
            crew = Crew(agents=[agent], tasks=[task], tracing=True)

            result = crew.kickoff()
            wait_for_event_handlers()

            # Verify trace is present in output
            assert result.trace_id is not None
            assert result.trace_summary is not None

            # Verify trace summary structure
            summary = result.trace_summary
            assert summary["crew_name"] == "crew"
            assert summary["status"] == "completed"
            assert summary["tasks"]["total"] == 1
            assert summary["tasks"]["completed"] == 1
            assert summary["has_errors"] is False

    @pytest.mark.vcr()
    def test_tracing_disabled_uses_old_logic(self):
        """Test that when tracing is disabled, trace_summary is None."""
        with patch.dict(
            os.environ,
            {
                "CREWAI_TRACING_ENABLED": "false",
                "CREWAI_DISABLE_TELEMETRY": "true",
                "CREWAI_TESTING": "true",
            },
        ):
            agent = Agent(
                role="Test Agent",
                goal="Test goal",
                backstory="Test backstory",
                llm="gpt-4o-mini",
            )
            task = Task(
                description="Say hello to the world",
                expected_output="hello world",
                agent=agent,
            )
            # Explicitly disable tracing
            crew = Crew(agents=[agent], tasks=[task], tracing=False)

            result = crew.kickoff()
            wait_for_event_handlers()

            # Verify trace is NOT present in output when tracing disabled
            assert result.trace_id is None
            assert result.trace_summary is None

            # But execution still works normally
            assert result.raw is not None

    @pytest.mark.vcr()
    def test_tracing_default_follows_env(self):
        """Test default tracing behavior follows environment variable."""
        with patch.dict(
            os.environ,
            {
                "CREWAI_TRACING_ENABLED": "true",
                "CREWAI_DISABLE_TELEMETRY": "true",
                "CREWAI_TESTING": "true",
            },
        ):
            agent = Agent(
                role="Test Agent",
                goal="Test goal",
                backstory="Test backstory",
                llm="gpt-4o-mini",
            )
            task = Task(
                description="Say hello",
                expected_output="hello",
                agent=agent,
            )
            # Don't specify tracing parameter - should use env
            crew = Crew(agents=[agent], tasks=[task])

            result = crew.kickoff()
            wait_for_event_handlers()

            # Should have trace because env says enabled
            assert result.trace_id is not None
            assert result.trace_summary is not None

    def test_trace_summary_contains_detailed_info(self):
        """Test that trace summary contains all required information."""
        from crewai.events.listeners.tracing.structured_trace import (
            AgentTrace,
            ExecutionTrace,
            LLMTrace,
            TaskTrace,
            ToolTrace,
        )

        trace = ExecutionTrace(crew_name="Test Crew")
        trace.start()

        # Task 1: Completed with tools and LLM
        task1 = TaskTrace(task_id="task-1", task_name="Research Task")
        task1.start()

        agent1 = AgentTrace(agent_role="Researcher")
        agent1.start()

        # Successful tool
        tool1 = ToolTrace(tool_name="search", tool_args={"q": "AI"})
        tool1.start()
        tool1.finish(output="AI is cool")
        agent1.add_tool_trace(tool1)

        # Failed tool (retried)
        tool2 = ToolTrace(tool_name="api_call", tool_args={})
        tool2.start()
        tool2.retry_count = 2
        tool2.fail(error=ValueError("API timeout"))
        agent1.add_tool_trace(tool2)

        # LLM call
        llm1 = LLMTrace(model="gpt-4", total_tokens=500)
        llm1.start()
        llm1.finish()
        agent1.add_llm_trace(llm1)

        agent1.finish(output="Research complete")
        task1.set_agent_trace(agent1)
        task1.finish(output_raw="Done")
        trace.add_task_trace(task1)

        # Task 2: Skipped
        task2 = TaskTrace(task_id="task-2", task_name="Skipped Task")
        task2.start()
        task2.finish(output_raw="", was_skipped=True)
        trace.add_task_trace(task2)

        trace.finish()

        summary = trace.get_summary()

        # Verify structure
        assert summary["trace_id"] == trace.trace_id
        assert summary["crew_name"] == "Test Crew"
        assert summary["status"] == "completed"
        assert summary["started_at"] == trace.started_at
        assert summary["finished_at"] == trace.finished_at
        assert summary["duration_ms"] == trace.duration_ms

        # Task stats
        assert summary["tasks"]["total"] == 2
        assert summary["tasks"]["completed"] == 1
        assert summary["tasks"]["failed"] == 0
        assert summary["tasks"]["skipped"] == 1

        # Tool stats
        assert summary["tools"]["total"] == 2
        assert summary["tools"]["failed"] == 1

        # LLM stats
        assert summary["llm"]["total_calls"] == 1
        assert summary["llm"]["total_tokens"] == 500

        # Has errors flag
        assert summary["has_errors"] is True

        # Failed task details
        assert len(summary["failed_task_details"]) == 0

    def test_mark_task_skipped(self):
        """Test marking a task as skipped in the listener."""
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.crew_events import CrewKickoffStartedEvent
        from crewai.events.types.task_events import TaskStartedEvent

        listener = StructuredTraceListener()
        listener.setup_listeners(crewai_event_bus)

        token = set_tracing_enabled(True)

        try:
            crewai_event_bus.emit(
                self,
                CrewKickoffStartedEvent(crew_name="Test Crew"),
            )
            wait_for_event_handlers()

            mock_task = MagicMock()
            mock_task.id = "skipped-task-id"
            mock_task.name = "Conditional Task"

            crewai_event_bus.emit(
                self,
                TaskStartedEvent(task=mock_task, context=None),
            )
            wait_for_event_handlers()

            # Manually mark as skipped (like conditional task handler would)
            result = listener.mark_task_skipped(
                task_id="skipped-task-id",
                reason="Condition not met",
            )

            wait_for_event_handlers()

            assert result is True
            assert len(listener.last_trace.task_traces) == 1

            task_trace = listener.last_trace.task_traces[0]
            assert task_trace.status == TraceStatus.SKIPPED
            assert task_trace.was_skipped is True
        finally:
            _tracing_enabled.reset(token)
