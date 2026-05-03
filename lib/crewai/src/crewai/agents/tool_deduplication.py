from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field
from crewai.utilities.rw_lock import RWLock


def generate_call_hash(
    tool_name: str,
    tool_args: dict[str, Any] | str | None,
) -> str:
    from crewai.utilities.string_utils import sanitize_tool_name
    
    sanitized_name = sanitize_tool_name(tool_name)
    
    if isinstance(tool_args, dict):
        args = tool_args
    elif isinstance(tool_args, str):
        try:
            args = json.loads(tool_args)
        except (json.JSONDecodeError, TypeError):
            args = {}
    else:
        args = {}
    
    if not isinstance(args, dict):
        args = {}
    
    args_str = json.dumps(args, sort_keys=True)
    return f"{sanitized_name}:{args_str}"


class ToolCallStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    CACHED = "cached"
    DEDUPLICATED = "deduplicated"


class ToolCallSkipReason(str, Enum):
    MAX_RETRIES_EXCEEDED = "max_retries_exceeded"
    USAGE_LIMIT_REACHED = "usage_limit_reached"
    HOOK_BLOCKED = "hook_blocked"
    ALREADY_EXECUTED = "already_executed"
    DEDUPLICATED_SAME_CALL = "deduplicated_same_call"


@dataclass
class ToolCallRecord:
    tool_name: str
    tool_args: dict[str, Any]
    status: ToolCallStatus = ToolCallStatus.PENDING
    result: Any = None
    error: Optional[Exception] = None
    retry_count: int = 0
    max_retries: int = 3
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    skip_reason: Optional[ToolCallSkipReason] = None
    from_agent: Optional[str] = None
    from_task: Optional[str] = None
    call_hash: str = field(init=False)

    def __post_init__(self):
        self.call_hash = generate_call_hash(self.tool_name, self.tool_args)

    def can_retry(self) -> bool:
        return self.retry_count < self.max_retries

    def increment_retry(self) -> int:
        self.retry_count += 1
        return self.retry_count

    def mark_started(self, agent_role: Optional[str] = None, task_id: Optional[str] = None):
        self.status = ToolCallStatus.RUNNING
        self.started_at = datetime.now()
        if agent_role:
            self.from_agent = agent_role
        if task_id:
            self.from_task = task_id

    def mark_success(self, result: Any):
        self.status = ToolCallStatus.SUCCESS
        self.result = result
        self.finished_at = datetime.now()
        self.error = None

    def mark_cached(self, result: Any):
        self.status = ToolCallStatus.CACHED
        self.result = result
        self.finished_at = datetime.now()

    def mark_deduplicated(self, result: Any):
        self.status = ToolCallStatus.DEDUPLICATED
        self.result = result
        self.skip_reason = ToolCallSkipReason.DEDUPLICATED_SAME_CALL
        self.finished_at = datetime.now()

    def mark_failed(self, error: Exception):
        self.status = ToolCallStatus.FAILED
        self.error = error
        self.finished_at = datetime.now()

    def mark_skipped(self, reason: ToolCallSkipReason):
        self.status = ToolCallStatus.SKIPPED
        self.skip_reason = reason
        self.finished_at = datetime.now()


class ToolDeduplicationConfig(BaseModel):
    enabled: bool = Field(
        default=False,
        description="Whether to enable tool call deduplication and result reuse."
    )
    max_retries: int = Field(
        default=3,
        description="Maximum number of retries for failed tool calls. Set to 0 to disable retries."
    )
    reuse_success_only: bool = Field(
        default=True,
        description="Only reuse successful tool call results, not failed ones."
    )
    scope: Literal["task", "crew", "global"] = Field(
        default="crew",
        description="Scope for deduplication: 'task' (same task only), 'crew' (same crew execution), or 'global'."
    )
    cache_failed_calls: bool = Field(
        default=False,
        description="Whether to cache failed tool calls to avoid retrying the same failing call."
    )

    model_config = {"arbitrary_types_allowed": True}


class ToolCallCache:
    def __init__(self, config: Optional[ToolDeduplicationConfig] = None):
        self.config = config or ToolDeduplicationConfig()
        self._cache: dict[str, ToolCallRecord] = {}
        self._lock = RWLock()

    def get(self, tool_name: str, tool_args: dict[str, Any]) -> Optional[ToolCallRecord]:
        if not self.config.enabled:
            return None

        temp_record = ToolCallRecord(
            tool_name=tool_name,
            tool_args=tool_args,
            max_retries=self.config.max_retries
        )
        call_hash = temp_record.call_hash

        return self.get_by_hash(call_hash)

    def get_by_hash(self, call_hash: str) -> Optional[ToolCallRecord]:
        if not self.config.enabled:
            return None

        with self._lock.r_locked():
            record = self._cache.get(call_hash)
            if record is None:
                return None

            if record.status == ToolCallStatus.SUCCESS:
                return record
            elif record.status == ToolCallStatus.CACHED:
                return record
            elif record.status == ToolCallStatus.DEDUPLICATED:
                return record
            elif record.status == ToolCallStatus.FAILED:
                if self.config.cache_failed_calls:
                    return record
                else:
                    if record.can_retry():
                        return None
                    else:
                        return record
            elif record.status == ToolCallStatus.SKIPPED:
                return record

            return None

    def create_record(
        self,
        tool_name: str,
        tool_args: dict[str, Any] | str | None = None,
        agent_role: Optional[str] = None,
        task_id: Optional[str] = None,
        call_hash: Optional[str] = None,
        arguments: dict[str, Any] | str | None = None,
    ) -> ToolCallRecord:
        args = tool_args if tool_args is not None else arguments
        if args is None:
            args = {}

        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                args = {}

        if not isinstance(args, dict):
            args = {}

        if call_hash:
            record = ToolCallRecord(
                tool_name=tool_name,
                tool_args=args,
                max_retries=self.config.max_retries,
                from_agent=agent_role,
                from_task=task_id,
            )
            record.call_hash = call_hash
        else:
            record = ToolCallRecord(
                tool_name=tool_name,
                tool_args=args,
                max_retries=self.config.max_retries,
                from_agent=agent_role,
                from_task=task_id,
            )

        if self.config.enabled:
            with self._lock.w_locked():
                self._cache[record.call_hash] = record

        return record

    def update_record(self, record: ToolCallRecord) -> None:
        if not self.config.enabled:
            return

        with self._lock.w_locked():
            self._cache[record.call_hash] = record

    def update_record_by_hash(
        self,
        call_hash: str,
        status: Optional[ToolCallStatus] = None,
        result: Any = None,
        error: Optional[str | Exception] = None,
    ) -> bool:
        if not self.config.enabled:
            return False

        with self._lock.w_locked():
            record = self._cache.get(call_hash)
            if record is None:
                return False

            if status is not None:
                record.status = status
            if result is not None:
                record.result = result
            if error is not None:
                record.error = error if isinstance(error, Exception) else Exception(str(error))
                record.status = ToolCallStatus.FAILED
            elif status == ToolCallStatus.SUCCESS:
                record.error = None

            self._cache[call_hash] = record
            return True

    def clear(self) -> None:
        with self._lock.w_locked():
            self._cache.clear()

    def get_all_records(self) -> list[ToolCallRecord]:
        with self._lock.r_locked():
            return list(self._cache.values())

    def get_stats(self) -> dict[str, Any]:
        with self._lock.r_locked():
            total = len(self._cache)
            success = sum(1 for r in self._cache.values() if r.status == ToolCallStatus.SUCCESS)
            cached = sum(1 for r in self._cache.values() if r.status == ToolCallStatus.CACHED)
            deduplicated = sum(1 for r in self._cache.values() if r.status == ToolCallStatus.DEDUPLICATED)
            failed = sum(1 for r in self._cache.values() if r.status == ToolCallStatus.FAILED)
            skipped = sum(1 for r in self._cache.values() if r.status == ToolCallStatus.SKIPPED)

            return {
                "total_calls": total,
                "success": success,
                "cached": cached,
                "deduplicated": deduplicated,
                "failed": failed,
                "skipped": skipped,
                "enabled": self.config.enabled,
                "max_retries": self.config.max_retries,
            }


_global_tool_cache: Optional[ToolCallCache] = None


def get_global_tool_cache() -> ToolCallCache:
    global _global_tool_cache
    if _global_tool_cache is None:
        _global_tool_cache = ToolCallCache()
    return _global_tool_cache


def reset_global_tool_cache() -> None:
    global _global_tool_cache
    _global_tool_cache = None
