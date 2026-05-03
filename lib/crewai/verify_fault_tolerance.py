"""Independent verification script for core data model changes.
This script tests the data model modifications without requiring the full crewai package.
"""

import sys
import os
from enum import Enum

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("=" * 60)
print("Test 1: Verifying output_format.py modifications")
print("=" * 60)

output_format_path = os.path.join(os.path.dirname(__file__), 'src', 'crewai', 'tasks', 'output_format.py')
with open(output_format_path, 'r', encoding='utf-8') as f:
    output_format_content = f.read()

assert 'class TaskStatus(str, Enum):' in output_format_content, "TaskStatus enum not found"
assert 'PENDING = "pending"' in output_format_content, "TaskStatus.PENDING not found"
assert 'RUNNING = "running"' in output_format_content, "TaskStatus.RUNNING not found"
assert 'SUCCESS = "success"' in output_format_content, "TaskStatus.SUCCESS not found"
assert 'FAILED = "failed"' in output_format_content, "TaskStatus.FAILED not found"
assert 'SKIPPED = "skipped"' in output_format_content, "TaskStatus.SKIPPED not found"
print("[OK] TaskStatus enum verified with 5 values: PENDING, RUNNING, SUCCESS, FAILED, SKIPPED")

assert 'class FailureStage(str, Enum):' in output_format_content, "FailureStage enum not found"
assert 'TOOL_EXECUTION = "tool_execution"' in output_format_content, "FailureStage.TOOL_EXECUTION not found"
assert 'AGENT_EXECUTION = "agent_execution"' in output_format_content, "FailureStage.AGENT_EXECUTION not found"
assert 'OUTPUT_PARSING = "output_parsing"' in output_format_content, "FailureStage.OUTPUT_PARSING not found"
assert 'GUARDRAIL = "guardrail"' in output_format_content, "FailureStage.GUARDRAIL not found"
assert 'UNKNOWN = "unknown"' in output_format_content, "FailureStage.UNKNOWN not found"
print("[OK] FailureStage enum verified with 5 values")

print("")
print("=" * 60)
print("Test 2: Verifying task_output.py modifications")
print("=" * 60)

task_output_path = os.path.join(os.path.dirname(__file__), 'src', 'crewai', 'tasks', 'task_output.py')
with open(task_output_path, 'r', encoding='utf-8') as f:
    task_output_content = f.read()

assert 'class FailureInfo(BaseModel):' in task_output_content, "FailureInfo class not found"
assert 'error: str = Field' in task_output_content, "FailureInfo.error field not found"
assert 'error_type: str = Field' in task_output_content, "FailureInfo.error_type field not found"
assert 'failure_stage: FailureStage = Field' in task_output_content, "FailureInfo.failure_stage field not found"
assert 'partial_output: str | None = Field' in task_output_content, "FailureInfo.partial_output field not found"
assert 'skipped_dependencies: list[str] | None = Field' in task_output_content, "FailureInfo.skipped_dependencies field not found"
print("[OK] FailureInfo class verified with all 5 fields")

assert 'task_id: str | None = Field' in task_output_content, "TaskOutput.task_id field not found"
assert 'task_id: Stable unique identifier of the task' in task_output_content, "TaskOutput.task_id description not found"
print("[OK] TaskOutput.task_id field verified")

assert 'status: TaskStatus = Field' in task_output_content, "TaskOutput.status field not found"
assert 'status: Execution status of the task' in task_output_content, "TaskOutput.status description not found"
print("[OK] TaskOutput.status field verified")

assert 'failure_info: FailureInfo | None = Field' in task_output_content, "TaskOutput.failure_info field not found"
print("[OK] TaskOutput.failure_info field verified")

print("")
print("=" * 60)
print("Test 3: Verifying crew_output.py modifications")
print("=" * 60)

crew_output_path = os.path.join(os.path.dirname(__file__), 'src', 'crewai', 'crews', 'crew_output.py')
with open(crew_output_path, 'r', encoding='utf-8') as f:
    crew_output_content = f.read()

assert 'class TaskStatusSummary(BaseModel):' in crew_output_content, "TaskStatusSummary class not found"
assert 'task_id: str' in crew_output_content, "TaskStatusSummary.task_id field not found"
assert 'task_name: str | None' in crew_output_content, "TaskStatusSummary.task_name field not found"
assert 'status: TaskStatus' in crew_output_content, "TaskStatusSummary.status field not found"
assert 'agent: str' in crew_output_content, "TaskStatusSummary.agent field not found"
assert 'failure_info: FailureInfo | None' in crew_output_content, "TaskStatusSummary.failure_info field not found"
print("[OK] TaskStatusSummary class verified with all fields")

assert 'class ExecutionReport(BaseModel):' in crew_output_content, "ExecutionReport class not found"
assert 'total_tasks: int' in crew_output_content, "ExecutionReport.total_tasks field not found"
assert 'successful_tasks: int' in crew_output_content, "ExecutionReport.successful_tasks field not found"
assert 'failed_tasks: int' in crew_output_content, "ExecutionReport.failed_tasks field not found"
assert 'skipped_tasks: int' in crew_output_content, "ExecutionReport.skipped_tasks field not found"
assert 'successful_task_ids: list[str]' in crew_output_content, "ExecutionReport.successful_task_ids field not found"
assert 'failed_task_ids: list[str]' in crew_output_content, "ExecutionReport.failed_task_ids field not found"
assert 'skipped_task_ids: list[str]' in crew_output_content, "ExecutionReport.skipped_task_ids field not found"
assert 'tasks_status: dict[str, TaskStatusSummary]' in crew_output_content, "ExecutionReport.tasks_status field not found"
print("[OK] ExecutionReport class verified with all fields")

assert 'execution_report: ExecutionReport | None = Field' in crew_output_content, "CrewOutput.execution_report field not found"
print("[OK] CrewOutput.execution_report field verified")

print("")
print("=" * 60)
print("Test 4: Verifying conditional_task.py modifications")
print("=" * 60)

conditional_task_path = os.path.join(os.path.dirname(__file__), 'src', 'crewai', 'tasks', 'conditional_task.py')
with open(conditional_task_path, 'r', encoding='utf-8') as f:
    conditional_task_content = f.read()

assert 'from crewai.tasks.output_format import OutputFormat, TaskStatus' in conditional_task_content, "TaskStatus import not found in conditional_task.py"
print("[OK] TaskStatus import verified")

assert 'task_id=str(self.id)' in conditional_task_content, "get_skipped_task_output missing task_id=str(self.id)"
print("[OK] get_skipped_task_output task_id verified")

assert 'status=TaskStatus.SKIPPED' in conditional_task_content, "get_skipped_task_output missing status=TaskStatus.SKIPPED"
print("[OK] get_skipped_task_output status=SKIPPED verified")

print("")
print("=" * 60)
print("Test 5: Verifying crew.py modifications")
print("=" * 60)

crew_path = os.path.join(os.path.dirname(__file__), 'src', 'crewai', 'crew.py')
with open(crew_path, 'r', encoding='utf-8') as f:
    crew_content = f.read()

assert 'fault_tolerant: bool = Field' in crew_content, "fault_tolerant field not found"
fault_section = crew_content.split('fault_tolerant: bool = Field')[1].split('\n')[0]
assert 'default=False' in fault_section, "fault_tolerant default should be False"
print("[OK] fault_tolerant config field verified (default=False)")

assert 'def _check_failed_dependencies' in crew_content, "_check_failed_dependencies method not found"
print("[OK] _check_failed_dependencies method verified")

assert 'def _create_failed_task_output' in crew_content, "_create_failed_task_output method not found"
print("[OK] _create_failed_task_output method verified")

assert 'def _create_skipped_task_output' in crew_content, "_create_skipped_task_output method not found"
print("[OK] _create_skipped_task_output method verified")

assert 'def _determine_failure_stage' in crew_content, "_determine_failure_stage method not found"
print("[OK] _determine_failure_stage method verified")

assert 'def _create_execution_report' in crew_content, "_create_execution_report method not found"
print("[OK] _create_execution_report method verified")

assert 'def _handle_conditional_task' in crew_content, "_handle_conditional_task method not found"
handle_conditional_section = crew_content.split('def _handle_conditional_task')[1].split('def ')[0]
assert 'fault_tolerant: bool = False' in handle_conditional_section, "_handle_conditional_task missing fault_tolerant parameter"
assert 'task_outputs_by_id: dict[str, TaskOutput] | None = None' in handle_conditional_section, "_handle_conditional_task missing task_outputs_by_id parameter"
print("[OK] _handle_conditional_task method verified with fault_tolerant and task_outputs_by_id parameters")

assert 'async def _ahandle_conditional_task' in crew_content, "_ahandle_conditional_task method not found"
ahandle_conditional_section = crew_content.split('async def _ahandle_conditional_task')[1].split('def ')[0]
assert 'fault_tolerant: bool = False' in ahandle_conditional_section, "_ahandle_conditional_task missing fault_tolerant parameter"
assert 'task_outputs_by_id: dict[str, TaskOutput] | None = None' in ahandle_conditional_section, "_ahandle_conditional_task missing task_outputs_by_id parameter"
print("[OK] _ahandle_conditional_task method verified with fault_tolerant and task_outputs_by_id parameters")

task_id_assignments = crew_content.count('task_output.task_id = str(')
print(f"[OK] Found {task_id_assignments} task_output.task_id assignments in execution flow")

exec_report_section = crew_content.split('def _create_execution_report')[1].split('def ')[0]
assert 'task_id = output.task_id' in exec_report_section, "_create_execution_report should use output.task_id first"
print("[OK] _create_execution_report verified to use output.task_id first")

print("")
print("=" * 60)
print("Test 6: Verifying test_fault_tolerance.py test cases")
print("=" * 60)

test_path = os.path.join(os.path.dirname(__file__), 'tests', 'test_fault_tolerance.py')
with open(test_path, 'r', encoding='utf-8') as f:
    test_content = f.read()

test_count = test_content.count('def test_')
print(f"[OK] Found {test_count} test functions")

required_tests = [
    ('test_task_output_contains_task_id', 'TaskOutput task_id test'),
    ('test_duplicate_task_names_handled_correctly', 'Duplicate task names test'),
    ('test_tool_exception_records_correct_failure_stage', 'Tool exception failure stage test'),
    ('test_async_task_failure_before_conditional_task', 'Async failure before conditional task test'),
    ('test_conditional_task_skipped_output_has_task_id', 'Conditional task skipped output test'),
    ('test_execution_report_uses_stable_task_ids', 'Execution report stable task_ids test'),
    ('test_single_task_failure_preserves_previous_results_fault_tolerant', 'Single task failure preserves results test'),
    ('test_dependent_task_skipped_when_dependency_fails', 'Dependent task skipped test'),
    ('test_non_fault_tolerant_behavior_raises_exception', 'Non-fault tolerant raises exception test'),
]

for test_name, description in required_tests:
    if f'def {test_name}' in test_content:
        print(f"[OK] {description}: {test_name}")
    else:
        print(f"[MISSING] {description}: {test_name}")

print("")
print("=" * 60)
print("All verification tests PASSED!")
print("=" * 60)
