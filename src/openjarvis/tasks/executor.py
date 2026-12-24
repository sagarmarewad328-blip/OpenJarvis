"""Deterministic, sequential execution of validated task plans."""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from typing import Any, List, Optional

from pydantic import BaseModel, Field

from openjarvis.agents.tool_resolver import (
    ResolvedAgentTools,
    ensure_registries_populated,
    resolve_agent_tools,
)
from openjarvis.core.events import EventType
from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.tasks.models import (
    StepStatus,
    Task,
    TaskStatus,
    _sanitize_text,
)
from openjarvis.tools._stubs import ToolExecutor, trusted_tool_error_code


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


_SAFE_ERROR_CODE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")


class _SanitizedToolEventBus:
    """Forward task events after recursively removing sensitive payloads."""

    def __init__(self, bus: Any) -> None:
        self._bus = bus

    @staticmethod
    def _sanitize_value(value: Any, key: str = "") -> Any:
        if key.lower() in {"arguments", "params", "parameters", "headers"}:
            return "[REDACTED]"
        if isinstance(value, dict):
            return {
                str(name): _SanitizedToolEventBus._sanitize_value(item, str(name))
                for name, item in value.items()
                if str(name).lower() not in {"arguments", "params", "parameters", "headers"}
            }
        if isinstance(value, (list, tuple)):
            return [
                _SanitizedToolEventBus._sanitize_value(item, key)
                for item in value
            ]
        if isinstance(value, str):
            return _sanitize_text(value)
        if value is None or isinstance(value, (bool, int, float)):
            return value
        return _sanitize_text(repr(value))

    def publish(self, event_type: EventType, data: Optional[dict[str, Any]] = None) -> Any:
        payload = self._sanitize_value(data or {})
        if event_type is EventType.TOOL_CALL_START:
            payload = {
                key: payload[key]
                for key in ("tool", "agent")
                if key in payload
            }
        elif event_type is EventType.TOOL_CALL_END:
            payload = {
                key: payload[key]
                for key in ("tool", "success", "latency", "agent")
                if key in payload
            }
        return self._bus.publish(event_type, payload)


class TaskStepExecutionResult(BaseModel):
    """Sanitized result retained for one executed task step."""

    step_id: str
    tool_name: str
    status: StepStatus
    success: bool = False
    output: str = ""
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    started_at: datetime
    finished_at: datetime


class TaskExecutionResult(BaseModel):
    """Result of one deterministic task execution attempt.

    ``success`` means every executed step completed successfully. It does not
    mean the aggregate task is completed: successful execution intentionally
    leaves the task in ``verifying`` until a verification component approves
    completion.
    """

    task_id: str
    status: TaskStatus
    success: bool = Field(
        default=False,
        description="Whether execution steps succeeded; not aggregate completion.",
    )
    cancelled: bool = False
    step_results: List[TaskStepExecutionResult] = Field(default_factory=list)


class TaskExecutor:
    """Execute a :class:`Task` sequentially through ``ToolExecutor``.

    Tools are resolved only from ``ToolRegistry`` through the existing
    ``resolve_agent_tools`` mechanism. Every invocation goes through the
    existing ``ToolExecutor`` security pipeline. No automatic retries are
    performed because a tool may have side effects.

    Cancellation is cooperative. A cancellation request is checked between
    steps and after a tool returns. Python cannot forcibly stop a worker that
    is already executing tool code; after timeout or cancellation, that worker
    may continue and still perform side effects until it returns.
    """

    def __init__(
        self,
        task: Task,
        *,
        engine: Any = None,
        model: str = "",
        memory_backend: Any = None,
        channel_backend: Any = None,
        app_config: Any = None,
        capability_policy: Any = None,
        rate_limiter: Any = None,
        boundary_guard: Any = None,
        bus: Any = None,
        agent_id: Optional[str] = None,
        default_timeout: float = 30.0,
    ) -> None:
        from openjarvis.security.capabilities import CapabilityPolicy
        from openjarvis.security.rate_limiter import RateLimiter

        if not isinstance(capability_policy, CapabilityPolicy):
            raise TypeError("TaskExecutor requires a CapabilityPolicy")
        if not capability_policy._default_deny:
            raise ValueError("TaskExecutor requires deny-by-default capabilities")
        if not isinstance(rate_limiter, RateLimiter):
            raise TypeError("TaskExecutor requires a RateLimiter")
        self._task = task
        effective_agent_id = agent_id or f"task:{task.task_id}"
        self._cancel_requested = threading.Event()
        self._state_lock = threading.RLock()
        self._execution_finished = False
        self._current_step: Any = None
        self._current_step_started_at: Optional[datetime] = None
        self._step_results: list[TaskStepExecutionResult] = []
        self._resolved_tools: Optional[ResolvedAgentTools] = None
        ensure_registries_populated()
        tool_names = [step.tool_name for step in task.plan.steps]
        self._resolved_tools = resolve_agent_tools(
            {
                "config": {"tools": tool_names, "mcp_tools": False}
            },
            engine=engine,
            model=model,
            memory_backend=memory_backend,
            channel_backend=channel_backend,
            app_config=app_config,
        )
        resolved_names = {tool.spec.name for tool in self._resolved_tools.instances}
        self._resolved_tool_names = frozenset(resolved_names)
        has_external_tools = any(
            not getattr(tool, "is_local", True)
            for tool in self._resolved_tools.instances
        )
        if has_external_tools:
            from openjarvis.security.boundary import BoundaryGuard

            if not isinstance(boundary_guard, BoundaryGuard):
                raise TypeError(
                    "TaskExecutor requires a BoundaryGuard for external tools"
                )
            if (
                not boundary_guard._enabled
                or boundary_guard._mode not in {"redact", "block"}
                or not boundary_guard._scanners
            ):
                raise ValueError(
                    "external task tools require enabled scanners and a "
                    "redact or block boundary"
                )
        self._tool_executor = ToolExecutor(
            self._resolved_tools.instances,
            bus=_SanitizedToolEventBus(bus) if bus is not None else None,
            capability_policy=capability_policy,
            rate_limiter=rate_limiter,
            boundary_guard=boundary_guard,
            default_timeout=default_timeout,
            agent_id=effective_agent_id,
        )

    @property
    def task(self) -> Task:
        """Return the task aggregate being executed."""
        return self._task

    @property
    def cancellation_requested(self) -> bool:
        return self._cancel_requested.is_set()

    def cancel(self) -> bool:
        """Request cancellation while an execution worker can still process it.

        Once execution has returned, including after entering ``verifying``,
        this method returns ``False`` because no worker remains to apply the
        request.
        """
        with self._state_lock:
            if self._execution_finished or self._task.status in {
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
                TaskStatus.BLOCKED,
                TaskStatus.VERIFYING,
            }:
                return False
            self._cancel_requested.set()
            return True

    def close(self) -> None:
        """Release resources owned by the existing resolver."""
        if self._resolved_tools is not None:
            self._resolved_tools.close()
            self._resolved_tools = None

    def __enter__(self) -> "TaskExecutor":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def run(self) -> TaskExecutionResult:
        """Execute once with cooperative, safely finalized cancellation.

        A timeout or cancellation cannot forcibly terminate Python tool
        threads. Tool code may therefore continue and perform side effects
        after this executor records the timeout or cancellation.
        """
        with self._state_lock:
            if self._task.status is not TaskStatus.QUEUED:
                raise ValueError(
                    "Task must be queued before execution, "
                    f"got {self._task.status.value}"
                )
        try:
            return self._run()
        except Exception as exc:
            with self._state_lock:
                terminal = {
                    TaskStatus.COMPLETED,
                    TaskStatus.CANCELLED,
                    TaskStatus.FAILED,
                    TaskStatus.BLOCKED,
                }
                if self._task.status not in terminal:
                    if self._cancel_requested.is_set():
                        return self._cancel_locked()
                    if self._current_step is not None:
                        step = self._current_step
                        if step.status == StepStatus.RUNNING:
                            step.transition(StepStatus.FAILED)
                            step.error_code = "executor_error"
                            step.error_message = _sanitize_text(str(exc))
                            step_results = self._state_result(step)
                            self._step_results.append(step_results)
                    self._task.set_error("executor_error", _sanitize_text(str(exc)))
                return self._result(self._step_results)
        finally:
            with self._state_lock:
                self._execution_finished = True

    def _run(self) -> TaskExecutionResult:
        """Execute the plan once, in deterministic dependency order."""
        step_results: list[TaskStepExecutionResult] = []
        self._step_results = step_results
        with self._state_lock:
            if self._cancel_requested.is_set():
                return self._cancel_locked()
            self._task.transition(TaskStatus.PLANNING)

        try:
            ordered_steps = self._execution_order()
        except Exception as exc:
            with self._state_lock:
                if self._cancel_requested.is_set():
                    return self._cancel_locked()
                self._task.set_error("invalid_plan", str(exc))
                return self._result(step_results)
        if not ordered_steps:
            with self._state_lock:
                if self._cancel_requested.is_set():
                    return self._cancel_locked()
                self._task.set_error(
                    "empty_plan", "Task plan contains no executable steps"
                )
                return self._result(step_results)
        with self._state_lock:
            if self._cancel_requested.is_set():
                return self._cancel_locked()
            self._task.transition(TaskStatus.RUNNING)

        failed = any(
            step.status in {StepStatus.FAILED, StepStatus.CANCELLED}
            for step in self._task.plan.steps
        )
        for step in ordered_steps:
            if step.status != StepStatus.PENDING:
                step_results.append(self._state_result(step))
                continue
            if self._cancel_requested.is_set():
                return self._cancel_locked()

            if self._dependency_failed(step):
                with self._state_lock:
                    if self._cancel_requested.is_set():
                        return self._cancel_locked()
                    self._skip_for_dependency(step)
                failed = True
                step_results.append(self._state_result(step))
                continue

            step_result = self._execute_step(step)
            with self._state_lock:
                self._current_step = None
                self._current_step_started_at = None
            step_results.append(step_result)
            if not step_results[-1].success:
                failed = True

        with self._state_lock:
            if self._cancel_requested.is_set():
                return self._cancel_locked()
            if failed:
                if self._task.status != TaskStatus.FAILED:
                    self._task.set_error(
                        "step_failed",
                        "One or more task steps failed; dependent steps were "
                        "not executed",
                    )
                return self._result(step_results)

            self._task.verification_status = "pending"
            self._task.transition(TaskStatus.VERIFYING)
            return self._result(step_results, success=True)

    @staticmethod
    def _state_result(step: Any) -> TaskStepExecutionResult:
        return TaskStepExecutionResult(
            step_id=step.step_id,
            tool_name=step.tool_name,
            status=step.status,
            success=step.status is StepStatus.SUCCEEDED,
            error_code=step.error_code,
            error_message=_sanitize_text(step.error_message or "") or None,
            started_at=step.created_at,
            finished_at=step.updated_at,
        )

    def _execution_order(self) -> list[Any]:
        """Return a stable topological order using plan order as tie-breaker."""
        steps = list(self._task.plan.steps)
        remaining = {step.step_id for step in steps}
        ordered: list[Any] = []
        while remaining:
            ready = [
                step
                for step in steps
                if step.step_id in remaining
                and all(
                    dependency not in remaining
                    for dependency in step.depends_on
                )
            ]
            if not ready:
                raise ValueError("Task plan dependencies cannot be ordered")
            for step in ready:
                ordered.append(step)
                remaining.remove(step.step_id)
        return ordered

    def _dependency_failed(self, step: Any) -> bool:
        by_id = {candidate.step_id: candidate for candidate in self._task.plan.steps}
        return any(
            by_id[dependency].status in {StepStatus.FAILED, StepStatus.CANCELLED}
            or (
                by_id[dependency].status == StepStatus.SKIPPED
                and by_id[dependency].error_code == "dependency_failed"
            )
            for dependency in step.depends_on
        )

    def _skip_for_dependency(self, step: Any) -> None:
        step.transition(StepStatus.SKIPPED)
        step.error_code = "dependency_failed"
        step.error_message = "Skipped because a required dependency failed"
        step.updated_at = _utc_now()

    def _cancel_pending_steps(self) -> None:
        for step in self._task.plan.steps:
            if step.status == StepStatus.PENDING:
                step.transition(StepStatus.CANCELLED)

    def _cancel_locked(self) -> TaskExecutionResult:
        """Apply accepted cancellation under the executor state lock."""
        with self._state_lock:
            if (
                self._current_step is not None
                and self._current_step.status == StepStatus.RUNNING
            ):
                step = self._current_step
                started_at = self._current_step_started_at or _utc_now()
                step.transition(StepStatus.CANCELLED)
                if not any(item.step_id == step.step_id for item in self._step_results):
                    self._step_results.append(
                        self._cancelled_step_result(step, started_at)
                    )
                self._current_step = None
                self._current_step_started_at = None
            self._cancel_pending_steps()
            if self._task.status not in {
                TaskStatus.CANCELLED,
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.BLOCKED,
            }:
                self._task.transition(TaskStatus.CANCELLED)
            return self._result(self._step_results, cancelled=True)

    def _execute_step(self, step: Any) -> TaskStepExecutionResult:
        started_at = _utc_now()
        with self._state_lock:
            if self._cancel_requested.is_set():
                step.transition(StepStatus.CANCELLED)
                return self._cancelled_step_result(step, started_at)
            self._current_step = step
            self._current_step_started_at = started_at
            self._task.transition_step(step.step_id, StepStatus.RUNNING)

        if step.tool_name not in self._resolved_tool_names:
            return self._fail_step(
                step,
                "unknown_tool",
                f"Tool '{step.tool_name}' is not registered",
                started_at,
            )

        try:
            arguments = json.dumps(step.tool_arguments)
        except (TypeError, ValueError) as exc:
            return self._fail_step(
                step,
                "invalid_arguments",
                f"Tool arguments could not be serialized: {exc}",
                started_at,
            )

        try:
            result = self._tool_executor.execute(
                ToolCall(
                    id=f"task_{step.step_id}",
                    name=step.tool_name,
                    arguments=arguments,
                )
            )
        except Exception as exc:  # defensive boundary around the executor
            return self._fail_step(step, "executor_error", str(exc), started_at)

        if self._cancel_requested.is_set():
            with self._state_lock:
                if step.status == StepStatus.RUNNING:
                    step.transition(StepStatus.CANCELLED)
                return self._cancelled_step_result(
                    step, started_at, output=result.content
                )

        if not result.success:
            return self._fail_step(
                step,
                self._error_code(result),
                result.content,
                started_at,
                output=result.content,
            )

        with self._state_lock:
            if self._cancel_requested.is_set():
                step.transition(StepStatus.CANCELLED)
                return self._cancelled_step_result(
                    step, started_at, output=result.content
                )
            step.transition(StepStatus.SUCCEEDED)
        return TaskStepExecutionResult(
            step_id=step.step_id,
            tool_name=step.tool_name,
            status=step.status,
            success=True,
            output=_sanitize_text(result.content),
            started_at=started_at,
            finished_at=_utc_now(),
        )

    def _fail_step(
        self,
        step: Any,
        code: str,
        message: str,
        started_at: datetime,
        *,
        output: str = "",
    ) -> TaskStepExecutionResult:
        if not isinstance(code, str) or not _SAFE_ERROR_CODE.fullmatch(code):
            code = "tool_failed"
        safe_message = _sanitize_text(message)
        with self._state_lock:
            if self._cancel_requested.is_set() and step.status == StepStatus.RUNNING:
                step.transition(StepStatus.CANCELLED)
                return self._cancelled_step_result(
                    step, started_at, output=output
                )
            step.set_error(code, safe_message)
            return TaskStepExecutionResult(
                step_id=step.step_id,
                tool_name=step.tool_name,
                status=step.status,
                output=_sanitize_text(output),
                error_code=code,
                error_message=safe_message,
                started_at=started_at,
                finished_at=_utc_now(),
            )

    def _cancelled_step_result(
        self,
        step: Any,
        started_at: datetime,
        *,
        output: str = "",
    ) -> TaskStepExecutionResult:
        return TaskStepExecutionResult(
            step_id=step.step_id,
            tool_name=step.tool_name,
            status=step.status,
            success=False,
            output=_sanitize_text(output),
            error_code="cancelled",
            error_message="Cancellation requested while the tool was running",
            started_at=started_at,
            finished_at=_utc_now(),
        )

    @staticmethod
    def _error_code(result: ToolResult) -> str:
        error_code = trusted_tool_error_code(result)
        if error_code is not None:
            return error_code
        return "tool_failed"

    def _result(
        self,
        step_results: list[TaskStepExecutionResult],
        *,
        success: bool = False,
        cancelled: bool = False,
    ) -> TaskExecutionResult:
        with self._state_lock:
            self._execution_finished = True
            return TaskExecutionResult(
                task_id=self._task.task_id,
                status=self._task.status,
                success=success,
                cancelled=cancelled,
                step_results=step_results,
            )


__all__ = ["TaskExecutionResult", "TaskExecutor", "TaskStepExecutionResult"]
