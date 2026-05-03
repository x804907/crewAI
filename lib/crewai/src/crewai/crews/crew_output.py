from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from crewai.tasks.output_format import OutputFormat, TaskStatus
from crewai.tasks.task_output import FailureInfo, TaskOutput
from crewai.types.usage_metrics import UsageMetrics


class TaskStatusSummary(BaseModel):
    """Summary of a single task's execution status.

    Attributes:
        task_id: The ID of the task
        task_name: The name of the task (if set)
        status: The execution status of the task
        agent: The agent that executed the task
        failure_info: Failure information if task failed or was skipped
    """

    task_id: str = Field(description="The ID of the task")
    task_name: str | None = Field(
        description="The name of the task (if set)", default=None
    )
    status: TaskStatus = Field(description="The execution status of the task")
    agent: str = Field(description="The agent that executed the task")
    failure_info: FailureInfo | None = Field(
        description="Failure information if task failed or was skipped", default=None
    )


class ExecutionReport(BaseModel):
    """Detailed execution report for the crew.

    Attributes:
        total_tasks: Total number of tasks
        successful_tasks: Number of successful tasks
        failed_tasks: Number of failed tasks
        skipped_tasks: Number of skipped tasks
        successful_task_ids: List of successful task IDs
        failed_task_ids: List of failed task IDs
        skipped_task_ids: List of skipped task IDs
        tasks_status: Detailed status for each task
    """

    total_tasks: int = Field(description="Total number of tasks")
    successful_tasks: int = Field(description="Number of successful tasks")
    failed_tasks: int = Field(description="Number of failed tasks")
    skipped_tasks: int = Field(description="Number of skipped tasks")
    successful_task_ids: list[str] = Field(
        description="List of successful task IDs", default_factory=list
    )
    failed_task_ids: list[str] = Field(
        description="List of failed task IDs", default_factory=list
    )
    skipped_task_ids: list[str] = Field(
        description="List of skipped task IDs", default_factory=list
    )
    tasks_status: dict[str, TaskStatusSummary] = Field(
        description="Detailed status for each task by task ID", default_factory=dict
    )


class CrewOutput(BaseModel):
    """Class that represents the result of a crew.

    Attributes:
        raw: Raw output of crew
        pydantic: Pydantic output of Crew
        json_dict: JSON dict output of Crew
        tasks_output: Output of each task
        token_usage: Processed token summary
        execution_report: Detailed execution report (only available when fault_tolerant mode is enabled)
    """

    raw: str = Field(description="Raw output of crew", default="")
    pydantic: BaseModel | None = Field(
        description="Pydantic output of Crew", default=None
    )
    json_dict: dict[str, Any] | None = Field(
        description="JSON dict output of Crew", default=None
    )
    tasks_output: list[TaskOutput] = Field(
        description="Output of each task", default_factory=list
    )
    token_usage: UsageMetrics = Field(
        description="Processed token summary", default_factory=UsageMetrics
    )
    execution_report: ExecutionReport | None = Field(
        description="Detailed execution report (only available when fault_tolerant mode is enabled)",
        default=None,
    )

    @property
    def json(self) -> str | None:  # type: ignore[override]
        if self.tasks_output[-1].output_format != OutputFormat.JSON:
            raise ValueError(
                "No JSON output found in the final task. Please make sure to set the output_json property in the final task in your crew."
            )

        return json.dumps(self.json_dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert json_output and pydantic_output to a dictionary."""
        output_dict = {}
        if self.json_dict:
            output_dict.update(self.json_dict)
        elif self.pydantic:
            output_dict.update(self.pydantic.model_dump())
        return output_dict

    def __getitem__(self, key: str) -> Any:
        if self.pydantic and hasattr(self.pydantic, key):
            return getattr(self.pydantic, key)
        if self.json_dict and key in self.json_dict:
            return self.json_dict[key]
        raise KeyError(f"Key '{key}' not found in CrewOutput.")

    def __str__(self) -> str:
        if self.pydantic:
            return str(self.pydantic)
        if self.json_dict:
            return str(self.json_dict)
        return self.raw
