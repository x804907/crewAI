"""Task output format definitions for CrewAI."""

from enum import Enum


class OutputFormat(str, Enum):
    """Enum that represents the output format of a task.

    Attributes:
        JSON: Output as JSON dictionary format
        PYDANTIC: Output as Pydantic model instance
        RAW: Output as raw unprocessed string
    """

    JSON = "json"
    PYDANTIC = "pydantic"
    RAW = "raw"


class TaskStatus(str, Enum):
    """Enum that represents the execution status of a task.

    Attributes:
        PENDING: Task is waiting to be executed
        RUNNING: Task is currently running
        SUCCESS: Task completed successfully
        FAILED: Task failed during execution
        SKIPPED: Task was skipped (e.g., due to dependency failure)
    """

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class FailureStage(str, Enum):
    """Enum that represents the stage where a task failed.

    Attributes:
        TOOL_EXECUTION: Failure occurred during tool execution
        AGENT_EXECUTION: Failure occurred during agent execution
        OUTPUT_PARSING: Failure occurred while parsing the agent output
        GUARDRAIL: Failure occurred during guardrail validation
        UNKNOWN: Unknown failure stage
    """

    TOOL_EXECUTION = "tool_execution"
    AGENT_EXECUTION = "agent_execution"
    OUTPUT_PARSING = "output_parsing"
    GUARDRAIL = "guardrail"
    UNKNOWN = "unknown"
