from __future__ import annotations

from typing import TYPE_CHECKING, Final

from crewai.utilities.constants import _NotSpecified, NOT_SPECIFIED
from crewai.utilities.context_compressor import (
    ConfidenceLevel,
    ContextCompressionConfig,
    ContextCompressor,
)


if TYPE_CHECKING:
    from crewai.task import Task
    from crewai.tasks.task_output import TaskOutput


DIVIDERS: Final[str] = "\n\n----------\n\n"


def aggregate_raw_outputs_from_task_outputs(
    task_outputs: list[TaskOutput],
    compression_config: ContextCompressionConfig | None = None,
    tasks: list[Task] | None = None,
) -> str:
    """Generate string context from the task outputs.

    Args:
        task_outputs: List of TaskOutput objects.
        compression_config: Optional configuration for context compression.
            If provided and enabled, compression will be applied.
        tasks: Optional list of Task objects corresponding to the task_outputs.
            Used to access structured information like tools_errors.

    Returns:
        A string containing the aggregated raw outputs from the task outputs.
    """
    if compression_config and compression_config.enabled:
        compressor = ContextCompressor(compression_config)
        return compressor.compress_context(
            task_outputs=task_outputs,
            tasks=tasks if tasks is not None else NOT_SPECIFIED,
        )

    return DIVIDERS.join(output.raw for output in task_outputs)


def aggregate_raw_outputs_from_tasks(
    tasks: list[Task] | _NotSpecified,
    compression_config: ContextCompressionConfig | None = None,
) -> str:
    """Generate string context from the tasks.

    Args:
        tasks: List of Task objects or _NotSpecified.
        compression_config: Optional configuration for context compression.
            If provided and enabled, compression will be applied.

    Returns:
        A string containing the aggregated raw outputs from the tasks.
    """

    task_outputs = (
        [task.output for task in tasks if task.output is not None]
        if isinstance(tasks, list)
        else []
    )

    if compression_config and compression_config.enabled:
        compressor = ContextCompressor(compression_config)
        return compressor.compress_context(
            task_outputs=task_outputs,
            tasks=tasks if isinstance(tasks, list) else None,
        )

    return aggregate_raw_outputs_from_task_outputs(task_outputs)
