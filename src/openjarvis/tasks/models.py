"""Typed task models and validated lifecycle transitions.

This module deliberately contains data and state-management primitives only.
It does not select or execute tools, persist tasks, or expose HTTP routes.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


_SAFE_ERROR_CODE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_PEM_PRIVATE_KEY = re.compile(
    r"-----BEGIN [^-]*PRIVATE KEY-----.*?(?:-----END [^-]*PRIVATE KEY-----|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_AUTHORIZATION_CREDENTIAL = re.compile(
    r"(?i)(\"?authorization\"?\s*[:=]\s*\"?(?:bearer|basic))\s+"
    r"(?:\[[^\]]*\]|\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_ASSIGNED_SECRET = re.compile(
    r"(?i)(\"?(?:api[_-]?key|password|passwd|pwd|secret(?:[_-]?key)?|"
    r"auth[_-]?token|client[_-]?secret|access[_-]?token|refresh[_-]?token|"
    r"id[_-]?token|session[_-]?token|oauth[_-]?token|bearer[_-]?token|"
    r"db[_-]?password|private[_-]?key)\"?)"
    r"\s*([=:])\s*(?:\"[^\"]*\"|'[^']*'|\[[^\]]*\]|[^\s,;]+)"
)


def _sanitize_text(value: str, *, limit: int = 1024) -> str:
    """Return bounded, best-effort redacted text.

    Task snapshots are a presentation boundary, not a secret vault. Reuse the
    project's scanners for known credential formats, but callers must not rely
    on this function to detect arbitrary unknown secrets. Tool arguments are
    excluded from snapshots entirely.
    """
    from openjarvis.security.credential_stripper import CredentialStripper
    from openjarvis.security.scanner import SecretScanner

    sanitized = _PEM_PRIVATE_KEY.sub("[REDACTED:private_key]", str(value))
    sanitized = SecretScanner().redact(sanitized)
    sanitized = CredentialStripper().strip(sanitized)
    sanitized = _AUTHORIZATION_CREDENTIAL.sub(r"\1 [REDACTED]", sanitized)
    sanitized = _ASSIGNED_SECRET.sub(r"\1\2[REDACTED]", sanitized)
    return sanitized[:limit]


class TaskStatus(str, Enum):
    QUEUED = "queued"
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    RUNNING = "running"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


class TaskProgress(BaseModel):
    """Derived progress information safe to expose to clients."""

    completed_steps: int = Field(default=0, ge=0)
    total_steps: int = Field(default=0, ge=0)
    percent: int = Field(default=0, ge=0, le=100)


class TaskStep(BaseModel):
    """One planned task step.

    ``tool_arguments`` is intentionally internal model data. It is omitted
    from :class:`TaskSnapshot` and must never be sent to a client wholesale.
    """

    model_config = ConfigDict(validate_assignment=True)

    step_id: str = Field(default_factory=lambda: _new_id("step"), min_length=1)
    tool_name: str = Field(min_length=1, max_length=128)
    tool_arguments: Dict[str, Any] = Field(default_factory=dict)
    depends_on: Tuple[str, ...] = Field(default_factory=tuple)
    expected_outcome: str = Field(default="", max_length=4096)
    status: StepStatus = StepStatus.PENDING
    error_code: Optional[str] = Field(default=None, max_length=64)
    error_message: Optional[str] = Field(default=None, max_length=4096)
    verification_status: Optional[str] = Field(default=None, max_length=32)
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)

    _transitions: ClassVar[dict[StepStatus, frozenset[StepStatus]]] = {
        StepStatus.PENDING: frozenset(
            {
                StepStatus.RUNNING,
                StepStatus.AWAITING_APPROVAL,
                StepStatus.SKIPPED,
                StepStatus.CANCELLED,
            }
        ),
        StepStatus.RUNNING: frozenset(
            {
                StepStatus.AWAITING_APPROVAL,
                StepStatus.SUCCEEDED,
                StepStatus.FAILED,
                StepStatus.CANCELLED,
            }
        ),
        StepStatus.AWAITING_APPROVAL: frozenset(
            {StepStatus.RUNNING, StepStatus.FAILED, StepStatus.CANCELLED}
        ),
        StepStatus.SUCCEEDED: frozenset(),
        StepStatus.FAILED: frozenset(),
        StepStatus.SKIPPED: frozenset(),
        StepStatus.CANCELLED: frozenset(),
    }

    @field_validator("error_code")
    @classmethod
    def validate_error_code(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _SAFE_ERROR_CODE.fullmatch(value):
            raise ValueError("error_code must be a lowercase safe identifier")
        return value

    @field_validator("depends_on")
    @classmethod
    def validate_dependencies(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        if len(value) != len(set(value)):
            raise ValueError("depends_on must not contain duplicates")
        return value

    def transition(self, new_status: StepStatus) -> None:
        """Move the step to a legal next state."""
        new_status = StepStatus(new_status)
        if new_status not in self._transitions[self.status]:
            raise ValueError(
                f"Invalid step transition: {self.status.value} -> {new_status.value}"
            )
        self._apply_status(new_status)

    def __setattr__(self, name: str, value: Any) -> None:
        """Protect dependency edges and route status through the state machine."""
        if name == "depends_on" and "depends_on" in self.__dict__:
            raise TypeError("step dependencies are immutable after validation")
        if name == "status" and "status" in self.__dict__:
            self.transition(StepStatus(value))
            return
        super().__setattr__(name, value)

    def _apply_status(self, new_status: StepStatus) -> None:
        object.__setattr__(self, "status", new_status)
        object.__setattr__(self, "updated_at", _utc_now())

    def set_error(self, code: str, message: str) -> None:
        """Record bounded, non-secret failure information."""
        if self.status not in {StepStatus.RUNNING, StepStatus.AWAITING_APPROVAL}:
            raise ValueError("Errors can only be recorded for an active step")
        self.error_code = code
        self.error_message = _sanitize_text(message)
        self.transition(StepStatus.FAILED)


class TaskPlan(BaseModel):
    """Validated task plan containing dependency-aware steps."""

    model_config = ConfigDict(validate_assignment=True)

    plan_id: str = Field(default_factory=lambda: _new_id("plan"), min_length=1)
    steps: Tuple[TaskStep, ...] = Field(default_factory=tuple)
    created_at: datetime = Field(default_factory=_utc_now)

    def __setattr__(self, name: str, value: Any) -> None:
        """Prevent replacing the validated plan structure after construction."""
        if name == "steps" and "steps" in self.__dict__:
            raise TypeError("task plan steps are immutable after validation")
        super().__setattr__(name, value)

    @model_validator(mode="after")
    def validate_graph(self) -> "TaskPlan":
        ids = [step.step_id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("task plan step IDs must be unique")
        known = set(ids)
        for step in self.steps:
            unknown = set(step.depends_on) - known
            if unknown:
                raise ValueError(
                    f"step {step.step_id} depends on unknown steps: {sorted(unknown)}"
                )
            if step.step_id in step.depends_on:
                raise ValueError(f"step {step.step_id} cannot depend on itself")

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(step_id: str) -> None:
            if step_id in visiting:
                raise ValueError("task plan dependencies must be acyclic")
            if step_id in visited:
                return
            visiting.add(step_id)
            step = next(step for step in self.steps if step.step_id == step_id)
            for dependency in step.depends_on:
                visit(dependency)
            visiting.remove(step_id)
            visited.add(step_id)

        for step_id in ids:
            visit(step_id)
        return self


class Task(BaseModel):
    """Mutable task aggregate with a validated lifecycle state machine."""

    model_config = ConfigDict(validate_assignment=True)

    task_id: str = Field(default_factory=lambda: _new_id("task"), min_length=1)
    user_request: str = Field(min_length=1, max_length=8192)
    plan: TaskPlan = Field(default_factory=TaskPlan)
    status: TaskStatus = TaskStatus.QUEUED
    error_code: Optional[str] = Field(default=None, max_length=64)
    error_message: Optional[str] = Field(default=None, max_length=4096)
    verification_status: Optional[str] = Field(default=None, max_length=32)
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)

    _transitions: ClassVar[dict[TaskStatus, frozenset[TaskStatus]]] = {
        TaskStatus.QUEUED: frozenset(
            {TaskStatus.PLANNING, TaskStatus.CANCELLED, TaskStatus.FAILED}
        ),
        TaskStatus.PLANNING: frozenset(
            {
                TaskStatus.AWAITING_APPROVAL,
                TaskStatus.RUNNING,
                TaskStatus.FAILED,
                TaskStatus.BLOCKED,
                TaskStatus.CANCELLED,
            }
        ),
        TaskStatus.AWAITING_APPROVAL: frozenset(
            {
                TaskStatus.RUNNING,
                TaskStatus.FAILED,
                TaskStatus.BLOCKED,
                TaskStatus.CANCELLED,
            }
        ),
        TaskStatus.RUNNING: frozenset(
            {
                TaskStatus.VERIFYING,
                TaskStatus.FAILED,
                TaskStatus.BLOCKED,
                TaskStatus.CANCELLED,
            }
        ),
        TaskStatus.VERIFYING: frozenset(
            {
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.BLOCKED,
                TaskStatus.CANCELLED,
            }
        ),
        TaskStatus.COMPLETED: frozenset(),
        TaskStatus.FAILED: frozenset(),
        TaskStatus.CANCELLED: frozenset(),
        TaskStatus.BLOCKED: frozenset(),
    }

    @field_validator("error_code")
    @classmethod
    def validate_error_code(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _SAFE_ERROR_CODE.fullmatch(value):
            raise ValueError("error_code must be a lowercase safe identifier")
        return value

    @property
    def progress(self) -> TaskProgress:
        total = len(self.plan.steps)
        completed = sum(
            step.status in {StepStatus.SUCCEEDED, StepStatus.SKIPPED}
            for step in self.plan.steps
        )
        percent = (
            100
            if total and completed == total
            else (completed * 100 // total if total else 0)
        )
        return TaskProgress(
            completed_steps=completed,
            total_steps=total,
            percent=percent,
        )

    def transition(self, new_status: TaskStatus) -> None:
        """Move the task to a legal state, enforcing aggregate consistency."""
        new_status = TaskStatus(new_status)
        if new_status not in self._transitions[self.status]:
            raise ValueError(
                f"Invalid task transition: {self.status.value} -> {new_status.value}"
            )
        if new_status == TaskStatus.COMPLETED:
            if not self.plan.steps or any(
                step.status not in {StepStatus.SUCCEEDED, StepStatus.SKIPPED}
                for step in self.plan.steps
            ):
                raise ValueError(
                    "a task can complete only after all steps succeed or skip"
                )
            if self.verification_status not in {"passed", "verified"}:
                raise ValueError("a task can complete only after verification passes")
        if new_status == TaskStatus.RUNNING and any(
            step.status == StepStatus.AWAITING_APPROVAL for step in self.plan.steps
        ):
            raise ValueError("a task cannot run while a step awaits approval")
        self._apply_status(new_status)

    def __setattr__(self, name: str, value: Any) -> None:
        """Route direct status assignments through the state machine."""
        if name == "status" and "status" in self.__dict__:
            self.transition(TaskStatus(value))
            return
        super().__setattr__(name, value)

    def _apply_status(self, new_status: TaskStatus) -> None:
        object.__setattr__(self, "status", new_status)
        object.__setattr__(self, "updated_at", _utc_now())

    def transition_step(self, step_id: str, new_status: StepStatus) -> None:
        """Transition a step after checking dependency and task consistency."""
        step = next(
            (
                candidate
                for candidate in self.plan.steps
                if candidate.step_id == step_id
            ),
            None,
        )
        if step is None:
            raise KeyError(f"Unknown step: {step_id}")
        new_status = StepStatus(new_status)
        if new_status == StepStatus.RUNNING:
            if self.status not in {TaskStatus.RUNNING, TaskStatus.PLANNING}:
                raise ValueError(
                    "steps can run only while a task is planning or running"
                )
            if any(
                dependency.status not in {StepStatus.SUCCEEDED, StepStatus.SKIPPED}
                for dependency in self.plan.steps
                if dependency.step_id in step.depends_on
            ):
                raise ValueError(f"step {step_id} dependencies are not complete")
        step.transition(new_status)
        self.updated_at = _utc_now()

    def set_error(self, code: str, message: str) -> None:
        """Record bounded, sanitized task failure information."""
        if self.status in {TaskStatus.COMPLETED, TaskStatus.CANCELLED}:
            raise ValueError("terminal task errors cannot be changed")
        can_fail = TaskStatus.FAILED in self._transitions[self.status]
        if self.status != TaskStatus.FAILED and not can_fail:
            raise ValueError(
                f"Invalid task transition: {self.status.value} -> failed"
            )
        self.error_code = code
        self.error_message = _sanitize_text(message)
        if self.status != TaskStatus.FAILED:
            self.transition(TaskStatus.FAILED)

    def snapshot(self) -> "TaskSnapshot":
        """Return the sanitized client/API representation of this task."""
        return TaskSnapshot.from_task(self)


class TaskStepSnapshot(BaseModel):
    """Safe step representation; tool arguments are intentionally absent."""

    step_id: str
    tool_name: str
    depends_on: List[str] = Field(default_factory=list)
    expected_outcome: str = ""
    status: StepStatus
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    verification_status: Optional[str] = None


class TaskSnapshot(BaseModel):
    """Sanitized task representation suitable for future API/frontend use."""

    task_id: str
    user_request: str
    status: TaskStatus
    progress: TaskProgress
    current_step_id: Optional[str] = None
    steps: List[TaskStepSnapshot] = Field(default_factory=list)
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    verification_status: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_task(cls, task: Task) -> "TaskSnapshot":
        current = next(
            (
                step.step_id
                for step in task.plan.steps
                if step.status in {StepStatus.RUNNING, StepStatus.AWAITING_APPROVAL}
            ),
            None,
        )
        return cls(
            task_id=task.task_id,
            user_request=_sanitize_text(task.user_request, limit=8192),
            status=task.status,
            progress=task.progress,
            current_step_id=current,
            steps=[
                TaskStepSnapshot(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    depends_on=list(step.depends_on),
                    expected_outcome=_sanitize_text(step.expected_outcome, limit=4096),
                    status=step.status,
                    error_code=step.error_code,
                    error_message=(
                        _sanitize_text(step.error_message)
                        if step.error_message
                        else None
                    ),
                    verification_status=step.verification_status,
                )
                for step in task.plan.steps
            ],
            error_code=task.error_code,
            error_message=(
                _sanitize_text(task.error_message) if task.error_message else None
            ),
            verification_status=task.verification_status,
            created_at=task.created_at,
            updated_at=task.updated_at,
        )


__all__ = [
    "StepStatus",
    "Task",
    "TaskPlan",
    "TaskProgress",
    "TaskSnapshot",
    "TaskStatus",
    "TaskStep",
    "TaskStepSnapshot",
]
