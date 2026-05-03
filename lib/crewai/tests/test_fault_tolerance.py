"""Test fault tolerance functionality for crew execution."""

import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from crewai.agent import Agent
from crewai.crew import Crew
from crewai.crews.crew_output import ExecutionReport, TaskStatusSummary
from crewai.process import Process
from crewai.task import Task
from crewai.tasks.output_format import FailureStage, TaskStatus
from crewai.tasks.task_output import FailureInfo, TaskOutput


class TestFaultTolerance:
    """Test suite for fault-tolerant crew execution."""

    @pytest.fixture
    def mock_agent(self):
        """Create a mock agent for testing."""
        return Agent(
            role="Test Agent",
            goal="Complete tasks successfully",
            backstory="A test agent that can succeed or fail",
            allow_delegation=False,
        )

    @pytest.fixture
    def successful_task_output(self):
        """Create a successful task output."""
        return TaskOutput(
            name="task1",
            description="A successful task",
            expected_output="success",
            raw="Task completed successfully",
            agent="Test Agent",
            status=TaskStatus.SUCCESS,
        )

    def test_fault_tolerant_config_default_false(self):
        """Test that fault_tolerant defaults to False (backward compatible)."""
        agent = Agent(
            role="Test Agent",
            goal="Test",
            backstory="Test",
            allow_delegation=False,
        )
        task = Task(description="Test task", expected_output="test", agent=agent)
        crew = Crew(agents=[agent], tasks=[task])
        
        assert crew.fault_tolerant is False

    def test_fault_tolerant_config_can_be_enabled(self):
        """Test that fault_tolerant can be enabled."""
        agent = Agent(
            role="Test Agent",
            goal="Test",
            backstory="Test",
            allow_delegation=False,
        )
        task = Task(description="Test task", expected_output="test", agent=agent)
        crew = Crew(agents=[agent], tasks=[task], fault_tolerant=True)
        
        assert crew.fault_tolerant is True

    def test_single_task_failure_preserves_previous_results_fault_tolerant(self, mock_agent):
        """Test that when fault_tolerant is enabled, a failing task doesn't lose previous results."""
        task1 = Task(
            description="Task 1 - Successful",
            expected_output="success",
            agent=mock_agent,
        )
        task2 = Task(
            description="Task 2 - Failing",
            expected_output="fail",
            agent=mock_agent,
        )
        task3 = Task(
            description="Task 3 - After failure",
            expected_output="success",
            agent=mock_agent,
        )

        crew = Crew(
            agents=[mock_agent],
            tasks=[task1, task2, task3],
            process=Process.sequential,
            fault_tolerant=True,
        )

        def execute_task_side_effect(task, agent, context, tools):
            if task.description == "Task 2 - Failing":
                raise Exception("Simulated task failure")
            return TaskOutput(
                name=task.description,
                description=task.description,
                expected_output=task.expected_output,
                raw=f"Success: {task.description}",
                agent=agent.role if agent else "Unknown",
                status=TaskStatus.SUCCESS,
            )

        with patch.object(
            Task, "_execute_core", side_effect=execute_task_side_effect
        ):
            result = crew.kickoff()

        assert result is not None
        assert len(result.tasks_output) == 3
        
        task_outputs = result.tasks_output
        assert task_outputs[0].status == TaskStatus.SUCCESS
        assert task_outputs[0].raw == "Success: Task 1 - Successful"
        
        assert task_outputs[1].status == TaskStatus.FAILED
        assert task_outputs[1].failure_info is not None
        assert task_outputs[1].failure_info.error == "Simulated task failure"
        
        assert task_outputs[2].status == TaskStatus.SUCCESS
        assert task_outputs[2].raw == "Success: Task 3 - After failure"

        assert result.execution_report is not None
        assert isinstance(result.execution_report, ExecutionReport)
        assert result.execution_report.total_tasks == 3
        assert result.execution_report.successful_tasks == 2
        assert result.execution_report.failed_tasks == 1
        assert result.execution_report.skipped_tasks == 0

    def test_dependent_task_skipped_when_dependency_fails(self, mock_agent):
        """Test that tasks dependent on failed tasks are skipped."""
        task1 = Task(
            name="task1",
            description="Task 1 - Failing",
            expected_output="fail",
            agent=mock_agent,
        )
        task2 = Task(
            name="task2",
            description="Task 2 - Dependent on Task 1",
            expected_output="success",
            agent=mock_agent,
            context=[task1],
        )
        task3 = Task(
            name="task3",
            description="Task 3 - Independent",
            expected_output="success",
            agent=mock_agent,
        )

        crew = Crew(
            agents=[mock_agent],
            tasks=[task1, task2, task3],
            process=Process.sequential,
            fault_tolerant=True,
        )

        def execute_task_side_effect(task, agent, context, tools):
            if task.name == "task1":
                raise Exception("Simulated task1 failure")
            return TaskOutput(
                name=task.name or task.description,
                description=task.description,
                expected_output=task.expected_output,
                raw=f"Success: {task.name}",
                agent=agent.role if agent else "Unknown",
                status=TaskStatus.SUCCESS,
            )

        with patch.object(
            Task, "_execute_core", side_effect=execute_task_side_effect
        ):
            result = crew.kickoff()

        assert result.execution_report is not None
        assert result.execution_report.total_tasks == 3
        assert result.execution_report.successful_tasks == 1
        assert result.execution_report.failed_tasks == 1
        assert result.execution_report.skipped_tasks == 1

        task_outputs = result.tasks_output
        assert task_outputs[0].status == TaskStatus.FAILED
        
        assert task_outputs[1].status == TaskStatus.SKIPPED
        assert task_outputs[1].failure_info is not None
        assert task_outputs[1].failure_info.skipped_dependencies is not None
        
        assert task_outputs[2].status == TaskStatus.SUCCESS

    def test_non_fault_tolerant_behavior_raises_exception(self, mock_agent):
        """Test that when fault_tolerant is False, a failing task raises an exception (original behavior)."""
        task1 = Task(
            description="Task 1 - Successful",
            expected_output="success",
            agent=mock_agent,
        )
        task2 = Task(
            description="Task 2 - Failing",
            expected_output="fail",
            agent=mock_agent,
        )

        crew = Crew(
            agents=[mock_agent],
            tasks=[task1, task2],
            process=Process.sequential,
            fault_tolerant=False,
        )

        def execute_task_side_effect(task, agent, context, tools):
            if task.description == "Task 2 - Failing":
                raise Exception("Simulated task failure")
            return TaskOutput(
                name=task.description,
                description=task.description,
                expected_output=task.expected_output,
                raw=f"Success: {task.description}",
                agent=agent.role if agent else "Unknown",
                status=TaskStatus.SUCCESS,
            )

        with patch.object(
            Task, "_execute_core", side_effect=execute_task_side_effect
        ):
            with pytest.raises(Exception) as exc_info:
                crew.kickoff()

        assert "Simulated task failure" in str(exc_info.value)

    def test_failure_stage_detection(self, mock_agent):
        """Test that failure stages are correctly detected."""
        crew = Crew(
            agents=[mock_agent],
            tasks=[],
            fault_tolerant=True,
        )

        tool_error = Exception("Tool execution failed: search_tool error")
        assert crew._determine_failure_stage(tool_error) == FailureStage.TOOL_EXECUTION

        parse_error = Exception("Failed to parse JSON output")
        assert crew._determine_failure_stage(parse_error) == FailureStage.OUTPUT_PARSING

        guardrail_error = Exception("Guardrail validation failed: content blocked")
        assert crew._determine_failure_stage(guardrail_error) == FailureStage.GUARDRAIL

        llm_error = Exception("LLM API error: rate limit exceeded")
        assert crew._determine_failure_stage(llm_error) == FailureStage.AGENT_EXECUTION

        unknown_error = Exception("Something went wrong")
        assert crew._determine_failure_stage(unknown_error) == FailureStage.UNKNOWN

    def test_execution_report_contains_detailed_task_status(self, mock_agent):
        """Test that execution report contains detailed task status information."""
        task1 = Task(
            name="task1",
            description="Task 1",
            expected_output="success",
            agent=mock_agent,
        )
        task2 = Task(
            name="task2",
            description="Task 2",
            expected_output="fail",
            agent=mock_agent,
        )

        crew = Crew(
            agents=[mock_agent],
            tasks=[task1, task2],
            process=Process.sequential,
            fault_tolerant=True,
        )

        def execute_task_side_effect(task, agent, context, tools):
            if task.name == "task2":
                raise Exception("Tool error: search_tool failed")
            return TaskOutput(
                name=task.name,
                description=task.description,
                expected_output=task.expected_output,
                raw=f"Success: {task.name}",
                agent=agent.role if agent else "Unknown",
                status=TaskStatus.SUCCESS,
            )

        with patch.object(
            Task, "_execute_core", side_effect=execute_task_side_effect
        ):
            result = crew.kickoff()

        assert result.execution_report is not None
        assert len(result.execution_report.tasks_status) == 2
        
        for task_id, status_summary in result.execution_report.tasks_status.items():
            assert isinstance(status_summary, TaskStatusSummary)
            assert status_summary.task_id == task_id
            assert status_summary.agent is not None
            
            if status_summary.status == TaskStatus.FAILED:
                assert status_summary.failure_info is not None
                assert status_summary.failure_info.failure_stage == FailureStage.TOOL_EXECUTION
            elif status_summary.status == TaskStatus.SUCCESS:
                assert status_summary.failure_info is None

    def test_failed_task_output_contains_all_info(self, mock_agent):
        """Test that failed task outputs contain all necessary information."""
        crew = Crew(
            agents=[mock_agent],
            tasks=[],
            fault_tolerant=True,
        )

        test_exception = ValueError("Test error message")
        test_task = Task(
            name="failed_task",
            description="A task that fails",
            expected_output="result",
            agent=mock_agent,
        )

        failed_output = crew._create_failed_task_output(
            test_task, mock_agent, test_exception
        )

        assert failed_output.status == TaskStatus.FAILED
        assert failed_output.name == "failed_task"
        assert failed_output.description == "A task that fails"
        assert failed_output.agent == mock_agent.role
        
        assert failed_output.failure_info is not None
        assert failed_output.failure_info.error == "Test error message"
        assert failed_output.failure_info.error_type == "ValueError"
        assert failed_output.failure_info.failure_stage in [
            FailureStage.UNKNOWN,
            FailureStage.AGENT_EXECUTION,
        ]

    def test_skipped_task_output_contains_dependency_info(self, mock_agent):
        """Test that skipped task outputs contain dependency information."""
        crew = Crew(
            agents=[mock_agent],
            tasks=[],
            fault_tolerant=True,
        )

        test_task = Task(
            name="skipped_task",
            description="A task that is skipped",
            expected_output="result",
            agent=mock_agent,
        )

        skipped_deps = ["task-id-1", "task-id-2"]
        skipped_output = crew._create_skipped_task_output(
            test_task, mock_agent, skipped_deps
        )

        assert skipped_output.status == TaskStatus.SKIPPED
        assert skipped_output.name == "skipped_task"
        assert skipped_output.agent == mock_agent.role
        
        assert skipped_output.failure_info is not None
        assert skipped_output.failure_info.skipped_dependencies == skipped_deps
        assert "task-id-1" in skipped_output.failure_info.error
        assert "task-id-2" in skipped_output.failure_info.error

    def test_check_failed_dependencies_returns_none_when_all_deps_succeed(self, mock_agent):
        """Test that _check_failed_dependencies returns None when all dependencies succeed."""
        task1 = Task(
            name="task1",
            description="Task 1",
            expected_output="success",
            agent=mock_agent,
        )
        task2 = Task(
            name="task2",
            description="Task 2",
            expected_output="success",
            agent=mock_agent,
            context=[task1],
        )

        crew = Crew(
            agents=[mock_agent],
            tasks=[task1, task2],
            fault_tolerant=True,
        )

        task_outputs_by_id = {
            str(task1.id): TaskOutput(
                name="task1",
                description="Task 1",
                expected_output="success",
                raw="Success",
                agent="Test Agent",
                status=TaskStatus.SUCCESS,
            )
        }

        result = crew._check_failed_dependencies(task2, task_outputs_by_id)
        assert result is None

    def test_check_failed_dependencies_returns_failed_ids(self, mock_agent):
        """Test that _check_failed_dependencies returns failed dependency IDs."""
        task1 = Task(
            name="task1",
            description="Task 1",
            expected_output="success",
            agent=mock_agent,
        )
        task2 = Task(
            name="task2",
            description="Task 2",
            expected_output="success",
            agent=mock_agent,
            context=[task1],
        )

        crew = Crew(
            agents=[mock_agent],
            tasks=[task1, task2],
            fault_tolerant=True,
        )

        task_outputs_by_id = {
            str(task1.id): TaskOutput(
                name="task1",
                description="Task 1",
                expected_output="fail",
                raw="Failed",
                agent="Test Agent",
                status=TaskStatus.FAILED,
                failure_info=FailureInfo(
                    error="Test failure",
                    error_type="Exception",
                    failure_stage=FailureStage.UNKNOWN,
                ),
            )
        }

        result = crew._check_failed_dependencies(task2, task_outputs_by_id)
        assert result is not None
        assert len(result) == 1
        assert str(task1.id) in result

    def test_task_output_contains_task_id(self, mock_agent):
        """Test that TaskOutput contains stable task_id field."""
        crew = Crew(
            agents=[mock_agent],
            tasks=[],
            fault_tolerant=True,
        )

        test_exception = Exception("Test error")
        test_task = Task(
            name="test_task",
            description="A test task",
            expected_output="result",
            agent=mock_agent,
        )

        failed_output = crew._create_failed_task_output(
            test_task, mock_agent, test_exception
        )

        assert failed_output.task_id == str(test_task.id)

    def test_duplicate_task_names_handled_correctly(self, mock_agent):
        """Test that duplicate task names/descriptions don't cause issues in execution report."""
        task1 = Task(
            name="duplicate_name",
            description="Duplicate description",
            expected_output="success",
            agent=mock_agent,
        )
        task2 = Task(
            name="duplicate_name",
            description="Duplicate description",
            expected_output="fail",
            agent=mock_agent,
        )
        task3 = Task(
            name="unique_name",
            description="Unique description",
            expected_output="success",
            agent=mock_agent,
        )

        crew = Crew(
            agents=[mock_agent],
            tasks=[task1, task2, task3],
            process=Process.sequential,
            fault_tolerant=True,
        )

        task_execution_count = {}

        def execute_task_side_effect(task, agent, context, tools):
            task_id = str(task.id)
            task_execution_count[task_id] = task_execution_count.get(task_id, 0) + 1

            if task.id == task2.id:
                raise Exception("Second duplicate task failure")
            return TaskOutput(
                task_id=str(task.id),
                name=task.name,
                description=task.description,
                expected_output=task.expected_output,
                raw=f"Success: {task.description}",
                agent=agent.role if agent else "Unknown",
                status=TaskStatus.SUCCESS,
            )

        with patch.object(
            Task, "_execute_core", side_effect=execute_task_side_effect
        ):
            result = crew.kickoff()

        assert result.execution_report is not None
        assert result.execution_report.total_tasks == 3
        assert result.execution_report.successful_tasks == 2
        assert result.execution_report.failed_tasks == 1

        task_ids_in_report = set(result.execution_report.tasks_status.keys())
        expected_task_ids = {str(task1.id), str(task2.id), str(task3.id)}
        assert task_ids_in_report == expected_task_ids

        task2_output = result.tasks_output[1]
        assert task2_output.status == TaskStatus.FAILED
        assert task2_output.task_id == str(task2.id)

    def test_tool_exception_records_correct_failure_stage(self, mock_agent):
        """Test that tool exceptions are recorded with TOOL_EXECUTION failure stage."""
        crew = Crew(
            agents=[mock_agent],
            tasks=[],
            fault_tolerant=True,
        )

        tool_exceptions = [
            Exception("Tool search_tool failed to execute"),
            Exception("Error in tool execution: network timeout"),
            ValueError("Tool parameter validation failed"),
        ]

        for exc in tool_exceptions:
            stage = crew._determine_failure_stage(exc)
            assert stage == FailureStage.TOOL_EXECUTION, f"Expected TOOL_EXECUTION for: {exc}"

    def test_async_task_failure_before_conditional_task(self, mock_agent):
        """Test that async task failures are properly handled before conditional tasks."""
        from crewai.tasks.conditional_task import ConditionalTask

        task1 = Task(
            name="async_task",
            description="Async task that will fail",
            expected_output="fail",
            agent=mock_agent,
            async_execution=True,
        )

        task2 = ConditionalTask(
            name="conditional_task",
            description="Conditional task after async",
            expected_output="success",
            agent=mock_agent,
            condition=lambda x: True,
        )

        task3 = Task(
            name="final_task",
            description="Final task",
            expected_output="success",
            agent=mock_agent,
        )

        crew = Crew(
            agents=[mock_agent],
            tasks=[task1, task2, task3],
            process=Process.sequential,
            fault_tolerant=True,
        )

        def execute_task_side_effect(task, agent, context, tools):
            if task.id == task1.id:
                raise Exception("Tool execution failed: search_tool error")
            return TaskOutput(
                task_id=str(task.id),
                name=task.name,
                description=task.description,
                expected_output=task.expected_output,
                raw=f"Success: {task.description}",
                agent=agent.role if agent else "Unknown",
                status=TaskStatus.SUCCESS,
            )

        with patch.object(
            Task, "_execute_core", side_effect=execute_task_side_effect
        ):
            result = crew.kickoff()

        assert result.execution_report is not None
        assert len(result.tasks_output) == 3

        task1_output = result.tasks_output[0]
        assert task1_output.status == TaskStatus.FAILED
        assert task1_output.task_id == str(task1.id)
        assert task1_output.failure_info is not None
        assert task1_output.failure_info.failure_stage == FailureStage.TOOL_EXECUTION

    def test_conditional_task_skipped_output_has_task_id(self, mock_agent):
        """Test that conditional task skipped output has stable task_id."""
        from crewai.tasks.conditional_task import ConditionalTask

        task1 = Task(
            name="task1",
            description="First task",
            expected_output="success",
            agent=mock_agent,
        )

        cond_task = ConditionalTask(
            name="conditional_task",
            description="Conditional task that will be skipped",
            expected_output="success",
            agent=mock_agent,
            condition=lambda x: False,
        )

        task3 = Task(
            name="task3",
            description="Final task",
            expected_output="success",
            agent=mock_agent,
        )

        crew = Crew(
            agents=[mock_agent],
            tasks=[task1, cond_task, task3],
            process=Process.sequential,
            fault_tolerant=True,
        )

        def execute_task_side_effect(task, agent, context, tools):
            return TaskOutput(
                task_id=str(task.id),
                name=task.name,
                description=task.description,
                expected_output=task.expected_output,
                raw=f"Success: {task.description}",
                agent=agent.role if agent else "Unknown",
                status=TaskStatus.SUCCESS,
            )

        with patch.object(
            Task, "_execute_core", side_effect=execute_task_side_effect
        ):
            result = crew.kickoff()

        assert result.execution_report is not None
        assert len(result.tasks_output) == 3

        cond_output = result.tasks_output[1]
        assert cond_output.task_id == str(cond_task.id)

    def test_execution_report_uses_stable_task_ids(self, mock_agent):
        """Test that execution report uses stable task IDs instead of name/description."""
        task1 = Task(
            name="same_name",
            description="Same description",
            expected_output="success",
            agent=mock_agent,
        )
        task2 = Task(
            name="same_name",
            description="Same description",
            expected_output="success",
            agent=mock_agent,
        )

        crew = Crew(
            agents=[mock_agent],
            tasks=[task1, task2],
            process=Process.sequential,
            fault_tolerant=True,
        )

        def execute_task_side_effect(task, agent, context, tools):
            return TaskOutput(
                task_id=str(task.id),
                name=task.name,
                description=task.description,
                expected_output=task.expected_output,
                raw=f"Success: {task.description}",
                agent=agent.role if agent else "Unknown",
                status=TaskStatus.SUCCESS,
            )

        with patch.object(
            Task, "_execute_core", side_effect=execute_task_side_effect
        ):
            result = crew.kickoff()

        assert result.execution_report is not None
        assert result.execution_report.total_tasks == 2
        assert result.execution_report.successful_tasks == 2

        task_ids = set(result.execution_report.tasks_status.keys())
        assert str(task1.id) in task_ids
        assert str(task2.id) in task_ids
        assert len(task_ids) == 2

    def test_failed_task_output_includes_partial_output_placeholder(self, mock_agent):
        """Test that failed task output includes failure_info with all required fields."""
        crew = Crew(
            agents=[mock_agent],
            tasks=[],
            fault_tolerant=True,
        )

        test_task = Task(
            name="failing_task",
            description="A task that fails",
            expected_output="result",
            agent=mock_agent,
        )

        tool_exception = Exception("Tool 'search_tool' failed: Connection timeout")
        failed_output = crew._create_failed_task_output(
            test_task, mock_agent, tool_exception
        )

        assert failed_output.task_id == str(test_task.id)
        assert failed_output.failure_info is not None
        assert failed_output.failure_info.error == str(tool_exception)
        assert failed_output.failure_info.error_type == "Exception"
        assert failed_output.failure_info.failure_stage == FailureStage.TOOL_EXECUTION
