"""Deterministic, sequential execution of validated task plans."""

from __future__ import annotations

import hmac
import json
import re
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, List, Optional

from pydantic import BaseModel, Field, ValidationError

from openjarvis.agents.tool_resolver import (
    ResolvedAgentTools,
    ensure_registries_populated,
    resolve_agent_tools,
)
from openjarvis.core.events import EventType
from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.tasks.approval import (
    MAX_APPROVAL_ID_CHARS,
    MAX_APPROVAL_TTL_SECONDS,
    MAX_APPROVER_ID_CHARS,
    ApprovalRecord,
    ApprovalVerificationResult,
    ApprovalVerifier,
    _has_control_chars,
    _validate_aware_utc,
    _validate_identifier,
)
from openjarvis.tasks.models import (
    StepStatus,
    Task,
    TaskStatus,
    _sanitize_text,
)
from openjarvis.tasks.plan_validator import (
    PlanValidationError,
    ValidatedPlan,
    validate_plan,
)
from openjarvis.tasks.planner import (
    PlannerStepDraft,
    PlanningEnvelope,
    _thaw_json_tree,
)
from openjarvis.tasks.preflight import (
    PreflightResult,
    PreflightStatus,
    run_security_preflight,
)
from openjarvis.tasks.tool_catalog import ToolCatalog, build_tool_catalog
from openjarvis.tools._stubs import ToolExecutor, trusted_tool_error_code


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


_SAFE_ERROR_CODE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_SAFE_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_MAX_REQUEST_SUMMARY_CHARS = 2_048
_MISSING = object()
_REDACTED_EVENT_KEYS = frozenset(
    {
        "arguments",
        "params",
        "parameters",
        "headers",
        "content_preview",
        "token",
        "secret",
        "password",
        "passwd",
        "api_key",
        "authorization",
        "cookie",
        "set-cookie",
        "private_key",
        "access_token",
        "refresh_token",
        "client_secret",
    }
)
_MAX_EVENT_SANITIZE_DEPTH = 16


class _ScopedStepConfirmation:
    """Single-use confirmation bound to one approved step and exact args."""

    def __init__(
        self,
        *,
        plan_digest: str,
        step_id: str,
        tool_name: str,
        expected_arguments_json: str,
        approver_id: str,
        expires_at: datetime,
        cancel_event: threading.Event,
    ) -> None:
        if type(tool_name) is not str or _has_control_chars(tool_name):
            raise ValueError("tool_name must be a valid printable string")
        self._plan_digest = plan_digest
        self._step_id = step_id
        self._tool_name = tool_name
        expected_params = json.loads(expected_arguments_json)
        self._expected_prompt = (
            f"Allow execution of tool '{tool_name}' with args {expected_params}?"
        )
        if _has_control_chars(self._expected_prompt):
            raise ValueError("confirmation prompt contains disallowed characters")
        self._approver_id = approver_id
        self._expires_at = expires_at
        self._cancel_event = cancel_event
        self._lock = threading.Lock()
        self._consumed = False

    def allow(self, prompt: str, *, now: datetime) -> bool:
        if type(prompt) is not str:
            return False
        with self._lock:
            if self._consumed:
                return False
            self._consumed = True
        if _has_control_chars(prompt):
            return False
        if self._cancel_event.is_set():
            return False
        if now >= self._expires_at:
            return False
        return hmac.compare_digest(
            prompt.encode("utf-8"),
            self._expected_prompt.encode("utf-8"),
        )


class _ApprovedExecutionContext:
    """Verified approval bindings retained strictly for one execution run."""

    def __init__(
        self,
        *,
        plan_digest: str,
        approver_id: str,
        expires_at: datetime,
        step_ids: frozenset[str],
    ) -> None:
        self.plan_digest = plan_digest
        self.approver_id = approver_id
        self.expires_at = expires_at
        self.step_ids = step_ids


def _build_planning_envelope(task: Task) -> PlanningEnvelope:
    """Convert a Task aggregate into an immutable PlanningEnvelope."""
    summary = task.user_request.strip()
    if not summary:
        raise ValueError("Task user_request must not be blank")
    if len(summary) > _MAX_REQUEST_SUMMARY_CHARS:
        raise ValueError(
            f"Task user_request exceeds maximum summary length ({_MAX_REQUEST_SUMMARY_CHARS} chars)"
        )
    drafts: list[PlannerStepDraft] = []
    for step in task.plan.steps:
        raw_args = step.tool_arguments
        if type(raw_args) is not dict:
            raise ValueError("step tool_arguments must be a dict")
        drafts.append(
            PlannerStepDraft(
                step_id=step.step_id,
                tool_name=step.tool_name,
                tool_arguments=dict(raw_args),
                depends_on=tuple(step.depends_on),
                expected_outcome=step.expected_outcome,
            )
        )
    return PlanningEnvelope(
        kind="plan",
        request_summary=summary,
        steps=tuple(drafts),
    )


def _safe_code(value: Any, fallback: str) -> str:
    if type(value) is str and _SAFE_ERROR_CODE.fullmatch(value):
        return value
    return fallback


class _SanitizedToolEventBus:
    """Forward task events after recursively removing sensitive payloads."""

    def __init__(self, bus: Any) -> None:
        self._bus = bus

    @staticmethod
    def _sanitize_value(
        value: Any,
        key: str = "",
        *,
        depth: int = 0,
        active_ids: Optional[set[int]] = None,
    ) -> Any:
        if key.lower() in _REDACTED_EVENT_KEYS:
            return "[REDACTED]"
        if depth > _MAX_EVENT_SANITIZE_DEPTH:
            return "[MAX_DEPTH]"
        active = active_ids if active_ids is not None else set()
        if isinstance(value, dict):
            obj_id = id(value)
            if obj_id in active:
                return "[CYCLE]"
            active.add(obj_id)
            try:
                return {
                    str(name): (
                        "[REDACTED]"
                        if str(name).lower() in _REDACTED_EVENT_KEYS
                        else _SanitizedToolEventBus._sanitize_value(
                            item,
                            str(name),
                            depth=depth + 1,
                            active_ids=active,
                        )
                    )
                    for name, item in value.items()
                }
            finally:
                active.discard(obj_id)
        if isinstance(value, (list, tuple)):
            obj_id = id(value)
            if obj_id in active:
                return "[CYCLE]"
            active.add(obj_id)
            try:
                return [
                    _SanitizedToolEventBus._sanitize_value(
                        item,
                        key,
                        depth=depth + 1,
                        active_ids=active,
                    )
                    for item in value
                ]
            finally:
                active.discard(obj_id)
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
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    preflight_status: Optional[str] = None
    plan_digest: Optional[str] = None
    step_results: List[TaskStepExecutionResult] = Field(default_factory=list)


class TaskExecutor:
    """Execute a :class:`Task` sequentially through ``ToolExecutor``.

    Tools are resolved only from ``ToolRegistry`` through the existing
    ``resolve_agent_tools`` mechanism (with ``mcp_tools=False``). Before any
    tool runs, ``run()`` builds an immutable :class:`ToolCatalog`, validates
    the plan with :func:`validate_plan`, evaluates :func:`run_security_preflight`,
    and—when confirmation is required—verifies an :class:`ApprovalRecord`
    through the injected :class:`ApprovalVerifier`. Every invocation still
    goes through the existing ``ToolExecutor`` security pipeline using the
    frozen validated arguments and a single-use scoped confirmation callback.

    ``plan_digest`` is an integrity fingerprint only and is never treated as
    user approval.

    Cancellation is cooperative. A cancellation request is checked before and
    after preflight/approval, between steps, inside the confirmation callback,
    and after a tool returns. Python cannot forcibly stop a worker that is
    already executing tool code; after timeout or cancellation, that worker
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
        approval_verifier: Optional[ApprovalVerifier] = None,
        approval_record: Optional[ApprovalRecord] = None,
    ) -> None:
        from openjarvis.security.capabilities import CapabilityPolicy
        from openjarvis.security.rate_limiter import RateLimiter

        if not isinstance(capability_policy, CapabilityPolicy):
            raise TypeError("TaskExecutor requires a CapabilityPolicy")
        if capability_policy._default_deny is not True:
            raise ValueError("TaskExecutor requires deny-by-default capabilities")
        if not isinstance(rate_limiter, RateLimiter):
            raise TypeError("TaskExecutor requires a RateLimiter")
        self._task = task
        effective_agent_id = agent_id or f"task:{task.task_id}"
        self._agent_id = effective_agent_id
        self._capability_policy = capability_policy
        self._rate_limiter = rate_limiter
        self._approval_verifier = approval_verifier
        self._approval_record = approval_record
        self._cancel_requested = threading.Event()
        self._state_lock = threading.RLock()
        self._execution_started = False
        self._execution_finished = False
        self._current_step: Any = None
        self._current_step_started_at: Optional[datetime] = None
        self._current_step_id: Optional[str] = None
        self._current_tool_name: Optional[str] = None
        self._active_confirmation: Optional[_ScopedStepConfirmation] = None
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
        effective_boundary_guard = boundary_guard
        if boundary_guard is not None:
            from openjarvis.security.boundary import BoundaryGuard

            if (
                isinstance(boundary_guard, BoundaryGuard)
                and getattr(boundary_guard, "_bus", None) is not None
                and not isinstance(boundary_guard._bus, _SanitizedToolEventBus)
            ):
                effective_boundary_guard = BoundaryGuard(
                    mode=boundary_guard._mode,
                    enabled=boundary_guard._enabled,
                    bus=_SanitizedToolEventBus(boundary_guard._bus),
                    scanners=list(boundary_guard._scanners),
                )
        if has_external_tools:
            from openjarvis.security.boundary import BoundaryGuard

            if not isinstance(effective_boundary_guard, BoundaryGuard):
                raise TypeError(
                    "TaskExecutor requires a BoundaryGuard for external tools"
                )
            if (
                effective_boundary_guard._enabled is not True
                or effective_boundary_guard._mode not in {"redact", "block"}
                or not effective_boundary_guard._scanners
            ):
                raise ValueError(
                    "external task tools require enabled scanners and a "
                    "redact or block boundary"
                )
        self._boundary_guard = effective_boundary_guard
        self._tool_executor = ToolExecutor(
            self._resolved_tools.instances,
            bus=_SanitizedToolEventBus(bus) if bus is not None else None,
            interactive=True,
            confirm_callback=self._confirm_active_step,
            capability_policy=capability_policy,
            rate_limiter=rate_limiter,
            boundary_guard=effective_boundary_guard,
            default_timeout=default_timeout,
            agent_id=effective_agent_id,
        )
        self._tool_executor.begin_session([task.user_request])

    def _confirm_active_step(self, prompt: str) -> bool:
        """Authorize at most one exact approved step invocation; deny otherwise."""
        with self._state_lock:
            if self._cancel_requested.is_set():
                return False
            scope = self._active_confirmation
            if scope is None:
                return False
            self._active_confirmation = None
        return scope.allow(prompt, now=_utc_now())

    @property
    def task(self) -> Task:
        """Return the task aggregate being executed."""
        return self._task

    @property
    def cancellation_requested(self) -> bool:
        return self._cancel_requested.is_set()

    def cancel(self) -> bool:
        """Request cancellation while an execution worker can still process it.

        Once execution has returned, including after entering ``verifying`` or
        ``awaiting_approval``, this method returns ``False`` because no worker
        remains to apply the request.
        """
        with self._state_lock:
            if self._execution_finished or self._task.status in {
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
                TaskStatus.BLOCKED,
                TaskStatus.VERIFYING,
                TaskStatus.AWAITING_APPROVAL,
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
            if (
                self._execution_started
                or self._execution_finished
                or self._task.status is not TaskStatus.QUEUED
            ):
                raise ValueError(
                    "Task must be queued before execution, "
                    f"got {self._task.status.value}"
                )
            self._execution_started = True
            self._step_results = []
            if self._cancel_requested.is_set():
                return self._cancel_locked()
            self._task.transition(TaskStatus.PLANNING)
        try:
            return self._run()
        except Exception:
            with self._state_lock:
                terminal = {
                    TaskStatus.COMPLETED,
                    TaskStatus.CANCELLED,
                    TaskStatus.FAILED,
                    TaskStatus.BLOCKED,
                    TaskStatus.VERIFYING,
                }
                if self._task.status not in terminal:
                    if self._cancel_requested.is_set():
                        return self._cancel_locked()
                    if self._current_step is not None:
                        step = self._current_step
                        if step.status == StepStatus.RUNNING:
                            step.transition(StepStatus.FAILED)
                            step.error_code = "executor_error"
                            step.error_message = (
                                "Task step failed closed due to an unexpected error"
                            )
                            self._step_results.append(
                                self._state_result(
                                    step,
                                    step_id=self._current_step_id,
                                    tool_name=self._current_tool_name,
                                )
                            )
                    msg = "Task execution failed closed due to an unexpected error"
                    self._task.set_error("executor_error", msg)
                    return self._result(
                        self._step_results,
                        error_code="executor_error",
                        error_message=msg,
                    )
                return self._result(self._step_results)
        finally:
            with self._state_lock:
                self._active_confirmation = None
                self._execution_finished = True

    def _run_preflight(
        self,
    ) -> tuple[Optional[ValidatedPlan], Optional[PreflightResult]]:
        """Build catalog, validate plan, and execute non-executing preflight."""
        if (
            type(self._agent_id) is not str
            or not self._agent_id.strip()
            or self._agent_id != self._agent_id.strip()
            or _has_control_chars(self._agent_id)
        ):
            raise ValueError("invalid agent_id")
        if self._resolved_tools is None:
            return None, None
        catalog: ToolCatalog = build_tool_catalog(
            self._resolved_tools,
            allow_mcp=False,
        )
        envelope = _build_planning_envelope(self._task)
        try:
            validated_plan = validate_plan(envelope, catalog, allow_mcp=False)
        except PlanValidationError:
            preflight = run_security_preflight(
                envelope,
                catalog,
                capability_policy=self._capability_policy,
                agent_id=self._agent_id,
                boundary_guard=self._boundary_guard,
                allow_mcp=False,
            )
            return None, preflight

        preflight = run_security_preflight(
            validated_plan,
            catalog,
            capability_policy=self._capability_policy,
            agent_id=self._agent_id,
            boundary_guard=self._boundary_guard,
            allow_mcp=False,
        )
        return validated_plan, preflight

    def _block_task(
        self,
        step_results: list[TaskStepExecutionResult],
        code: str,
        message: str,
        *,
        preflight_status: Optional[str] = PreflightStatus.DENIED.value,
        plan_digest: Optional[str] = None,
    ) -> TaskExecutionResult:
        safe_code = _safe_code(code, "preflight_denied")
        safe_message = _sanitize_text(message)
        with self._state_lock:
            if self._cancel_requested.is_set():
                return self._cancel_locked()
            self._task.error_code = safe_code
            self._task.error_message = safe_message
            self._task.transition(TaskStatus.BLOCKED)
            return self._result(
                step_results,
                error_code=safe_code,
                error_message=safe_message,
                preflight_status=preflight_status,
                plan_digest=plan_digest,
            )

    def _await_approval(
        self,
        step_results: list[TaskStepExecutionResult],
        code: str,
        message: str,
        *,
        approval_step_ids: tuple[str, ...],
        plan_digest: Optional[str],
    ) -> TaskExecutionResult:
        safe_code = _safe_code(code, "approval_required")
        safe_message = _sanitize_text(message)
        with self._state_lock:
            if self._cancel_requested.is_set():
                return self._cancel_locked()
            for step in self._task.plan.steps:
                if (
                    step.step_id in approval_step_ids
                    and step.status is StepStatus.PENDING
                ):
                    step.transition(StepStatus.AWAITING_APPROVAL)
            self._task.error_code = safe_code
            self._task.error_message = safe_message
            self._task.transition(TaskStatus.AWAITING_APPROVAL)
            return self._result(
                step_results,
                error_code=safe_code,
                error_message=safe_message,
                preflight_status=PreflightStatus.APPROVAL_REQUIRED.value,
                plan_digest=plan_digest,
            )

    def _verify_approval(
        self,
        preflight: PreflightResult,
    ) -> tuple[Optional[_ApprovedExecutionContext], Optional[tuple[str, str]]]:
        """Verify explicit approval bound to exact plan digest and agent ID."""
        if (
            type(preflight.plan_digest) is not str
            or not _SAFE_DIGEST.fullmatch(preflight.plan_digest)
        ):
            return None, ("invalid_plan_digest", "preflight plan digest is invalid")
        if self._approval_verifier is None or not isinstance(
            self._approval_verifier, ApprovalVerifier
        ):
            return None, (
                "approval_verifier_required",
                "Trusted approval verifier is required for this plan",
            )
        if self._approval_record is None or not isinstance(
            self._approval_record, ApprovalRecord
        ):
            return None, (
                "approval_required",
                "Explicit trusted approval is required before execution",
            )
        try:
            verification = self._approval_verifier.verify(
                self._approval_record,
                expected_plan_digest=preflight.plan_digest,
                expected_agent_id=self._agent_id,
                now=_utc_now(),
            )
        except Exception:
            return None, (
                "approval_verification_error",
                "Approval verification failed closed due to an unexpected error",
            )
        if not isinstance(verification, ApprovalVerificationResult):
            return None, (
                "approval_invalid",
                "Approval verifier returned an invalid result",
            )
        try:
            raw_approved = getattr(verification, "approved", _MISSING)
            raw_code = getattr(verification, "code", _MISSING)
            raw_message = getattr(verification, "message", _MISSING)
            raw_approval_id = getattr(verification, "approval_id", _MISSING)
            raw_plan_digest = getattr(verification, "plan_digest", _MISSING)
            raw_agent_id = getattr(verification, "agent_id", _MISSING)
            raw_approver_id = getattr(verification, "approver_id", _MISSING)
            raw_expires_at = getattr(verification, "expires_at", _MISSING)
        except Exception:
            return None, (
                "approval_invalid",
                "Approval verifier returned an invalid result",
            )
        if any(
            v is _MISSING
            for v in (
                raw_approved,
                raw_code,
                raw_message,
                raw_approval_id,
                raw_plan_digest,
                raw_agent_id,
                raw_approver_id,
                raw_expires_at,
            )
        ):
            return None, (
                "approval_invalid",
                "Approval verifier result is missing required fields",
            )
        if type(raw_approved) is not bool or type(raw_code) is not str:
            return None, (
                "approval_invalid",
                "Approval verifier returned invalid field types",
            )
        if raw_approved is not True or raw_code != "approved":
            safe_msg = (
                _sanitize_text(raw_message)
                if type(raw_message) is str and raw_message
                else "Approval was rejected"
            )
            return None, (
                _safe_code(raw_code, "approval_denied"),
                safe_msg,
            )
        if (
            type(raw_message) is not str
            or type(self._agent_id) is not str
            or _has_control_chars(self._agent_id)
        ):
            return None, (
                "approval_invalid",
                "Approval verification metadata is invalid",
            )
        try:
            clean_approval_id = _validate_identifier(
                raw_approval_id, "approval_id", max_len=MAX_APPROVAL_ID_CHARS
            )
            clean_approver_id = _validate_identifier(
                raw_approver_id, "approver_id", max_len=MAX_APPROVER_ID_CHARS
            )
            expires_utc = _validate_aware_utc(raw_expires_at, "expires_at")
        except (ValueError, TypeError):
            return None, (
                "approval_invalid",
                "Approval verification metadata is invalid",
            )
        if (
            type(raw_plan_digest) is not str
            or not _SAFE_DIGEST.fullmatch(raw_plan_digest)
            or not hmac.compare_digest(
                raw_plan_digest.encode("ascii"),
                preflight.plan_digest.encode("ascii"),
            )
        ):
            return None, (
                "plan_digest_mismatch",
                "Approval verification digest does not match the preflighted plan",
            )
        if (
            type(raw_agent_id) is not str
            or _has_control_chars(raw_agent_id)
            or not hmac.compare_digest(
                raw_agent_id.encode("utf-8"),
                self._agent_id.encode("utf-8"),
            )
        ):
            return None, (
                "agent_id_mismatch",
                "Approval verification agent ID does not match this task",
            )
        now = _utc_now()
        if now >= expires_utc:
            return None, ("expired", "Approval has expired before execution")
        if (expires_utc - now) > timedelta(seconds=MAX_APPROVAL_TTL_SECONDS):
            return None, (
                "ttl_exceeded",
                "Approval expiry exceeds maximum allowed lifetime",
            )
        try:
            ApprovalVerificationResult(
                approved=True,
                code="approved",
                message=raw_message,
                approval_id=clean_approval_id,
                plan_digest=preflight.plan_digest,
                agent_id=self._agent_id,
                approver_id=clean_approver_id,
                expires_at=expires_utc,
            )
        except (ValidationError, ValueError, TypeError):
            return None, (
                "approval_invalid",
                "Approval verifier result failed validation",
            )

        return (
            _ApprovedExecutionContext(
                plan_digest=preflight.plan_digest,
                approver_id=clean_approver_id,
                expires_at=expires_utc,
                step_ids=frozenset(preflight.approval_step_ids),
            ),
            None,
        )

    def _run(self) -> TaskExecutionResult:
        """Preflight, verify approval if needed, then execute frozen snapshot."""
        step_results = self._step_results

        # Preserve empty-plan handling and cancellation behavior.
        if not self._task.plan.steps:
            try:
                ordered_steps = self._execution_order()
            except Exception:
                with self._state_lock:
                    if self._cancel_requested.is_set():
                        return self._cancel_locked()
                    msg = "Task plan could not be ordered"
                    self._task.set_error("invalid_plan", msg)
                    return self._result(
                        step_results,
                        error_code="invalid_plan",
                        error_message=msg,
                    )
            if not ordered_steps:
                with self._state_lock:
                    if self._cancel_requested.is_set():
                        return self._cancel_locked()
                    msg = "Task plan contains no executable steps"
                    self._task.set_error("empty_plan", msg)
                    return self._result(
                        step_results,
                        error_code="empty_plan",
                        error_message=msg,
                    )

        with self._state_lock:
            if self._cancel_requested.is_set():
                return self._cancel_locked()

        try:
            validated_plan, preflight = self._run_preflight()
        except Exception:
            return self._block_task(
                step_results,
                "preflight_error",
                "Security preflight failed closed due to an unexpected error",
            )

        with self._state_lock:
            if self._cancel_requested.is_set():
                return self._cancel_locked()

        if preflight is None:
            return self._block_task(
                step_results,
                "preflight_error",
                "Security preflight did not produce a result",
            )

        if preflight.status is PreflightStatus.DENIED:
            first_finding = preflight.findings[0] if preflight.findings else None
            code = first_finding.code if first_finding is not None else "preflight_denied"
            message = (
                first_finding.message
                if first_finding is not None
                else "Task plan was denied by security preflight"
            )
            return self._block_task(
                step_results,
                code,
                message,
                preflight_status=preflight.status.value,
                plan_digest=preflight.plan_digest or None,
            )

        approved_context: Optional[_ApprovedExecutionContext] = None
        if preflight.status is PreflightStatus.APPROVAL_REQUIRED:
            with self._state_lock:
                if self._cancel_requested.is_set():
                    return self._cancel_locked()
            approved_context, rejection = self._verify_approval(preflight)
            with self._state_lock:
                if self._cancel_requested.is_set():
                    return self._cancel_locked()
            if rejection is not None or approved_context is None:
                rej_code, rej_message = rejection or (
                    "approval_required",
                    "Explicit trusted approval is required before execution",
                )
                return self._await_approval(
                    step_results,
                    rej_code,
                    rej_message,
                    approval_step_ids=preflight.approval_step_ids,
                    plan_digest=preflight.plan_digest or None,
                )
        elif preflight.status is not PreflightStatus.ALLOWED or not preflight.allowed:
            return self._block_task(
                step_results,
                "preflight_denied",
                "Security preflight did not authorize execution",
                preflight_status=preflight.status.value,
                plan_digest=preflight.plan_digest or None,
            )

        if validated_plan is None:
            return self._block_task(
                step_results,
                "preflight_error",
                "Security preflight did not return a validated plan",
                preflight_status=preflight.status.value,
                plan_digest=preflight.plan_digest or None,
            )

        # Freeze validated execution snapshot to prevent TOCTOU mutations.
        frozen_tool_names: dict[str, str] = {
            vstep.step_id: vstep.tool_name for vstep in validated_plan.steps
        }
        frozen_step_args: dict[str, str] = {
            vstep.step_id: json.dumps(
                _thaw_json_tree(vstep.tool_arguments),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            )
            for vstep in validated_plan.steps
        }
        frozen_depends_on: dict[str, tuple[str, ...]] = {
            vstep.step_id: vstep.depends_on for vstep in validated_plan.steps
        }
        step_by_id = {step.step_id: step for step in self._task.plan.steps}

        try:
            ordered_ids = self._execution_order_from_snapshot(
                [vstep.step_id for vstep in validated_plan.steps],
                frozen_depends_on,
            )
            ordered_entries = [
                (step_id, step_by_id[step_id]) for step_id in ordered_ids
            ]
        except Exception:
            with self._state_lock:
                if self._cancel_requested.is_set():
                    return self._cancel_locked()
                msg = "Task plan dependencies or step identities could not be verified"
                self._task.set_error("invalid_plan", msg)
                return self._result(
                    step_results,
                    error_code="invalid_plan",
                    error_message=msg,
                    preflight_status=preflight.status.value,
                    plan_digest=preflight.plan_digest or None,
                )

        with self._state_lock:
            if self._cancel_requested.is_set():
                return self._cancel_locked()
            self._task.transition(TaskStatus.RUNNING)

        failed = any(
            step.status in {StepStatus.FAILED, StepStatus.CANCELLED}
            for _, step in ordered_entries
        )
        for frozen_step_id, step in ordered_entries:
            frozen_tool_name = frozen_tool_names[frozen_step_id]
            if step.status != StepStatus.PENDING:
                step_results.append(
                    self._state_result(
                        step,
                        step_id=frozen_step_id,
                        tool_name=frozen_tool_name,
                    )
                )
                continue
            if self._cancel_requested.is_set():
                return self._cancel_locked()

            if self._dependency_failed(
                step,
                step_by_id=step_by_id,
                depends_on=frozen_depends_on[frozen_step_id],
            ):
                with self._state_lock:
                    if self._cancel_requested.is_set():
                        return self._cancel_locked()
                    self._skip_for_dependency(step)
                failed = True
                step_results.append(
                    self._state_result(
                        step,
                        step_id=frozen_step_id,
                        tool_name=frozen_tool_name,
                    )
                )
                continue

            step_result = self._execute_step(
                step,
                frozen_step_id=frozen_step_id,
                frozen_tool_name=frozen_tool_name,
                frozen_args_json=frozen_step_args[frozen_step_id],
                approved_context=approved_context,
            )
            with self._state_lock:
                self._current_step = None
                self._current_step_started_at = None
                self._current_step_id = None
                self._current_tool_name = None
            step_results.append(step_result)
            if not step_results[-1].success:
                failed = True

        with self._state_lock:
            if self._cancel_requested.is_set():
                return self._cancel_locked()
            if failed:
                msg = (
                    "One or more task steps failed; dependent steps were "
                    "not executed"
                )
                if self._task.status != TaskStatus.FAILED:
                    self._task.set_error("step_failed", msg)
                return self._result(
                    step_results,
                    error_code=self._task.error_code or "step_failed",
                    error_message=self._task.error_message or msg,
                    preflight_status=preflight.status.value,
                    plan_digest=preflight.plan_digest or None,
                )

            self._task.verification_status = "pending"
            self._task.transition(TaskStatus.VERIFYING)
            return self._result(
                step_results,
                success=True,
                preflight_status=preflight.status.value,
                plan_digest=preflight.plan_digest or None,
            )

    @staticmethod
    def _state_result(
        step: Any,
        *,
        step_id: Optional[str] = None,
        tool_name: Optional[str] = None,
    ) -> TaskStepExecutionResult:
        return TaskStepExecutionResult(
            step_id=step_id if step_id is not None else step.step_id,
            tool_name=tool_name if tool_name is not None else step.tool_name,
            status=step.status,
            success=step.status is StepStatus.SUCCEEDED,
            error_code=step.error_code,
            error_message=_sanitize_text(step.error_message or "") or None,
            started_at=step.created_at,
            finished_at=step.updated_at,
        )

    @staticmethod
    def _execution_order_from_snapshot(
        step_ids: list[str],
        depends_on: dict[str, tuple[str, ...]],
    ) -> list[str]:
        """Return a stable topological order using validated plan order."""
        remaining = set(step_ids)
        ordered: list[str] = []
        while remaining:
            ready = [
                step_id
                for step_id in step_ids
                if step_id in remaining
                and all(dep not in remaining for dep in depends_on[step_id])
            ]
            if not ready:
                raise ValueError("Task plan dependencies cannot be ordered")
            for step_id in ready:
                ordered.append(step_id)
                remaining.remove(step_id)
        return ordered

    def _execution_order(self) -> list[Any]:
        """Return a stable topological order using plan order as tie-breaker."""
        steps = list(self._task.plan.steps)
        step_by_id = {step.step_id: step for step in steps}
        ordered_ids = self._execution_order_from_snapshot(
            [step.step_id for step in steps],
            {step.step_id: tuple(step.depends_on) for step in steps},
        )
        return [step_by_id[step_id] for step_id in ordered_ids]

    def _dependency_failed(
        self,
        step: Any,
        *,
        step_by_id: Optional[dict[str, Any]] = None,
        depends_on: Optional[tuple[str, ...]] = None,
    ) -> bool:
        by_id = (
            step_by_id
            if step_by_id is not None
            else {candidate.step_id: candidate for candidate in self._task.plan.steps}
        )
        deps = depends_on if depends_on is not None else step.depends_on
        return any(
            by_id[dependency].status in {StepStatus.FAILED, StepStatus.CANCELLED}
            or (
                by_id[dependency].status == StepStatus.SKIPPED
                and by_id[dependency].error_code == "dependency_failed"
            )
            for dependency in deps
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
                step_id = (
                    self._current_step_id
                    if self._current_step_id is not None
                    else step.step_id
                )
                tool_name = (
                    self._current_tool_name
                    if self._current_tool_name is not None
                    else step.tool_name
                )
                step.transition(StepStatus.CANCELLED)
                if not any(item.step_id == step_id for item in self._step_results):
                    self._step_results.append(
                        self._cancelled_step_result(
                            step,
                            started_at,
                            step_id=step_id,
                            tool_name=tool_name,
                        )
                    )
                self._current_step = None
                self._current_step_started_at = None
                self._current_step_id = None
                self._current_tool_name = None
            self._cancel_pending_steps()
            if self._task.status not in {
                TaskStatus.CANCELLED,
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.BLOCKED,
            }:
                self._task.transition(TaskStatus.CANCELLED)
            return self._result(self._step_results, cancelled=True)

    def _execute_step(
        self,
        step: Any,
        *,
        frozen_step_id: Optional[str] = None,
        frozen_tool_name: Optional[str] = None,
        frozen_args_json: Optional[str] = None,
        approved_context: Optional[_ApprovedExecutionContext] = None,
    ) -> TaskStepExecutionResult:
        started_at = _utc_now()
        step_id = frozen_step_id if frozen_step_id is not None else step.step_id
        tool_name = (
            frozen_tool_name if frozen_tool_name is not None else step.tool_name
        )
        with self._state_lock:
            if self._cancel_requested.is_set():
                step.transition(StepStatus.CANCELLED)
                return self._cancelled_step_result(
                    step,
                    started_at,
                    step_id=step_id,
                    tool_name=tool_name,
                )
            self._current_step = step
            self._current_step_started_at = started_at
            self._current_step_id = step_id
            self._current_tool_name = tool_name
            self._task.transition_step(step_id, StepStatus.RUNNING)

        if tool_name not in self._resolved_tool_names:
            return self._fail_step(
                step,
                "unknown_tool",
                f"Tool '{tool_name}' is not registered",
                started_at,
                step_id=step_id,
                tool_name=tool_name,
            )

        if frozen_args_json is not None:
            arguments = frozen_args_json
        else:
            try:
                arguments = json.dumps(step.tool_arguments)
            except (TypeError, ValueError):
                return self._fail_step(
                    step,
                    "invalid_arguments",
                    "Tool arguments could not be serialized",
                    started_at,
                    step_id=step_id,
                    tool_name=tool_name,
                )

        if (
            approved_context is not None
            and step_id in approved_context.step_ids
        ):
            if _utc_now() >= approved_context.expires_at:
                return self._fail_step(
                    step,
                    "approval_expired",
                    "Approval expired before executing step",
                    started_at,
                    step_id=step_id,
                    tool_name=tool_name,
                )
            with self._state_lock:
                if self._cancel_requested.is_set():
                    step.transition(StepStatus.CANCELLED)
                    return self._cancelled_step_result(
                        step,
                        started_at,
                        step_id=step_id,
                        tool_name=tool_name,
                    )
                self._active_confirmation = _ScopedStepConfirmation(
                    plan_digest=approved_context.plan_digest,
                    step_id=step_id,
                    tool_name=tool_name,
                    expected_arguments_json=arguments,
                    approver_id=approved_context.approver_id,
                    expires_at=approved_context.expires_at,
                    cancel_event=self._cancel_requested,
                )

        try:
            result = self._tool_executor.execute(
                ToolCall(
                    id=f"task_{step_id}",
                    name=tool_name,
                    arguments=arguments,
                )
            )
        except Exception:  # defensive boundary around the executor
            return self._fail_step(
                step,
                "executor_error",
                "Tool execution failed closed due to an unexpected error",
                started_at,
                step_id=step_id,
                tool_name=tool_name,
            )
        finally:
            with self._state_lock:
                self._active_confirmation = None

        if self._cancel_requested.is_set():
            with self._state_lock:
                if step.status == StepStatus.RUNNING:
                    step.transition(StepStatus.CANCELLED)
                return self._cancelled_step_result(
                    step,
                    started_at,
                    output=result.content,
                    step_id=step_id,
                    tool_name=tool_name,
                )

        if not result.success:
            return self._fail_step(
                step,
                self._error_code(result),
                result.content,
                started_at,
                output=result.content,
                step_id=step_id,
                tool_name=tool_name,
            )

        with self._state_lock:
            if self._cancel_requested.is_set():
                step.transition(StepStatus.CANCELLED)
                return self._cancelled_step_result(
                    step,
                    started_at,
                    output=result.content,
                    step_id=step_id,
                    tool_name=tool_name,
                )
            step.transition(StepStatus.SUCCEEDED)
        return TaskStepExecutionResult(
            step_id=step_id,
            tool_name=tool_name,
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
        step_id: Optional[str] = None,
        tool_name: Optional[str] = None,
    ) -> TaskStepExecutionResult:
        if not isinstance(code, str) or not _SAFE_ERROR_CODE.fullmatch(code):
            code = "tool_failed"
        resolved_step_id = step_id if step_id is not None else step.step_id
        resolved_tool_name = tool_name if tool_name is not None else step.tool_name
        safe_message = _sanitize_text(message)
        with self._state_lock:
            if self._cancel_requested.is_set() and step.status == StepStatus.RUNNING:
                step.transition(StepStatus.CANCELLED)
                return self._cancelled_step_result(
                    step,
                    started_at,
                    output=output,
                    step_id=resolved_step_id,
                    tool_name=resolved_tool_name,
                )
            step.set_error(code, safe_message)
            return TaskStepExecutionResult(
                step_id=resolved_step_id,
                tool_name=resolved_tool_name,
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
        step_id: Optional[str] = None,
        tool_name: Optional[str] = None,
    ) -> TaskStepExecutionResult:
        return TaskStepExecutionResult(
            step_id=step_id if step_id is not None else step.step_id,
            tool_name=tool_name if tool_name is not None else step.tool_name,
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
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
        preflight_status: Optional[str] = None,
        plan_digest: Optional[str] = None,
    ) -> TaskExecutionResult:
        with self._state_lock:
            self._execution_finished = True
            return TaskExecutionResult(
                task_id=self._task.task_id,
                status=self._task.status,
                success=success,
                cancelled=cancelled,
                error_code=error_code,
                error_message=error_message,
                preflight_status=preflight_status,
                plan_digest=plan_digest,
                step_results=step_results,
            )


__all__ = ["TaskExecutionResult", "TaskExecutor", "TaskStepExecutionResult"]
