"""Minimal, deterministic, fail-closed post-execution task verification gate.

Security invariants:
- Only transitions ``VERIFYING -> COMPLETED`` when every step in the plan has
  matching, valid, successful execution evidence and passes any registered
  deterministic step verifier.
- Strictly validates ``TaskExecutionResult`` error, preflight, digest, and
  cancellation consistency as well as bounded, control-char-free identifiers.
- Missing evidence, skipped/failed/cancelled steps, duplicate/extra results,
  mismatched ``task_id``/``tool_name``/``plan_digest``, malformed fields, or
  unexpected errors always fail closed to ``TaskStatus.FAILED``.
- Never invokes an LLM and never trusts self-reported success text inside tool
  outputs or pre-populated ``verification_status`` flags.
- Passes deep copies of step and result models to ``step_verifiers`` and
  re-checks task/step state after each callback.
- Respects cooperative cancellation via an exact ``threading.Event``.
- Callers remain responsible for external synchronization if sharing a mutable
  ``Task`` aggregate across threads.
"""

from __future__ import annotations

import hmac
import re
import threading
import unicodedata
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from openjarvis.tasks.executor import TaskExecutionResult, TaskStepExecutionResult
from openjarvis.tasks.models import StepStatus, Task, TaskStatus, TaskStep, _sanitize_text

_MISSING = object()
_MAX_IDENT_CHARS = 128
_SAFE_CODE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_SAFE_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_PREFLIGHT_STATUSES = frozenset({"allowed", "approval_required"})
_DISALLOWED_UNICODE_CATEGORIES = frozenset({"Cc", "Cf", "Cs"})

StepEvidenceVerifier = Callable[[TaskStep, TaskStepExecutionResult], bool]


class StepVerificationOutcome(BaseModel):
    """Immutable deterministic verification result for one planned step."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    step_id: str = Field(min_length=1, max_length=_MAX_IDENT_CHARS)
    tool_name: str = Field(min_length=1, max_length=_MAX_IDENT_CHARS)
    verified: bool = Field(strict=True)
    code: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=512)

    @field_validator("code")
    @classmethod
    def check_code(cls, value: str) -> str:
        if not _SAFE_CODE.fullmatch(value):
            raise ValueError("verification code must be a safe identifier")
        return value


class TaskVerificationResult(BaseModel):
    """Immutable outcome of verifying a task in ``VERIFYING`` state."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    task_id: str = Field(default="", max_length=_MAX_IDENT_CHARS)
    status: TaskStatus
    verified: bool = Field(strict=True)
    code: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=512)
    step_outcomes: Tuple[StepVerificationOutcome, ...] = Field(default_factory=tuple)

    @field_validator("code")
    @classmethod
    def check_code(cls, value: str) -> str:
        if not _SAFE_CODE.fullmatch(value):
            raise ValueError("verification code must be a safe identifier")
        return value

    @model_validator(mode="after")
    def check_consistency(self) -> "TaskVerificationResult":
        if self.verified:
            if self.status is not TaskStatus.COMPLETED or self.code != "verified":
                raise ValueError(
                    "verified result must have status COMPLETED and code 'verified'"
                )
            if not self.step_outcomes or any(not s.verified for s in self.step_outcomes):
                raise ValueError(
                    "verified result requires at least one step and all steps verified"
                )
        elif self.status is TaskStatus.COMPLETED or self.code == "verified":
            raise ValueError("unverified result cannot be COMPLETED or 'verified'")
        return self


def _has_control_chars(value: str) -> bool:
    return any(
        unicodedata.category(ch) in _DISALLOWED_UNICODE_CATEGORIES for ch in value
    )


def _is_valid_ident(value: Any, *, max_len: int = _MAX_IDENT_CHARS) -> bool:
    return (
        type(value) is str
        and bool(value.strip())
        and value == value.strip()
        and len(value) <= max_len
        and not _has_control_chars(value)
    )


def _safe_id_for_result(value: Any) -> str:
    return value if _is_valid_ident(value) else ""


def _is_aware_datetime(value: Any) -> bool:
    return (
        type(value) is datetime
        and value.tzinfo is not None
        and value.utcoffset() is not None
    )


def _str_eq(left: Any, right: Any) -> bool:
    if type(left) is not str or type(right) is not str:
        return False
    try:
        return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))
    except UnicodeEncodeError:
        return False


def _reset_step_flags(task: Task) -> None:
    plan = getattr(task, "plan", None)
    steps = getattr(plan, "steps", None)
    if type(steps) not in (list, tuple):
        return
    for step in steps:
        if isinstance(step, TaskStep):
            try:
                step.verification_status = "pending"
            except Exception:
                pass


def _mark_remaining_steps(task: Task, status_value: str) -> None:
    plan = getattr(task, "plan", None)
    steps = getattr(plan, "steps", None)
    if type(steps) not in (list, tuple):
        return
    for step in steps:
        if isinstance(step, TaskStep):
            try:
                if step.verification_status in {None, "pending", "verified"}:
                    if status_value != "verified" or step.verification_status == "verified":
                        step.verification_status = status_value
            except Exception:
                pass


def _align_step_outcomes(
    step_outcomes: Tuple[StepVerificationOutcome, ...],
    *,
    code: str,
    message: str,
) -> Tuple[StepVerificationOutcome, ...]:
    """Ensure outcomes stay consistent when task failure/cancel invalidates steps."""
    aligned: list[StepVerificationOutcome] = []
    for outcome in step_outcomes:
        if outcome.verified:
            aligned.append(
                StepVerificationOutcome(
                    step_id=outcome.step_id,
                    tool_name=outcome.tool_name,
                    verified=False,
                    code=code,
                    message=message,
                )
            )
        else:
            aligned.append(outcome)
    return tuple(aligned)


def _fail_task(
    task: Task,
    code: str,
    message: str,
    *,
    task_id: str,
    step_outcomes: Tuple[StepVerificationOutcome, ...] = (),
) -> TaskVerificationResult:
    safe_code = code if _SAFE_CODE.fullmatch(code) else "verification_failed"
    safe_message = _sanitize_text(message, limit=512)
    safe_tid = _safe_id_for_result(task_id)
    raw_status = getattr(task, "status", _MISSING)
    if raw_status is TaskStatus.VERIFYING:
        prev = task.verification_status
        try:
            task.set_error(safe_code, safe_message)
            task.verification_status = "failed"
            _mark_remaining_steps(task, "failed")
        except Exception:
            try:
                task.verification_status = prev
            except Exception:
                pass
        raw_status = getattr(task, "status", _MISSING)
    result_status = (
        raw_status
        if type(raw_status) is TaskStatus and raw_status is not TaskStatus.COMPLETED
        else TaskStatus.FAILED
    )
    final_outcomes = (
        _align_step_outcomes(
            step_outcomes,
            code="task_failed",
            message="Step verification invalidated because the task failed",
        )
        if result_status is TaskStatus.FAILED
        else step_outcomes
    )
    return TaskVerificationResult(
        task_id=safe_tid,
        status=result_status,
        verified=False,
        code=safe_code,
        message=safe_message,
        step_outcomes=final_outcomes,
    )


def _cancel_task(
    task: Task,
    *,
    task_id: str,
    step_outcomes: Tuple[StepVerificationOutcome, ...] = (),
) -> TaskVerificationResult:
    safe_tid = _safe_id_for_result(task_id)
    raw_status = getattr(task, "status", _MISSING)
    if raw_status is TaskStatus.VERIFYING:
        prev = task.verification_status
        try:
            task.transition(TaskStatus.CANCELLED)
            task.verification_status = "cancelled"
            _mark_remaining_steps(task, "cancelled")
        except Exception:
            try:
                task.verification_status = prev
            except Exception:
                pass
        raw_status = getattr(task, "status", _MISSING)
    if type(raw_status) is not TaskStatus or raw_status is TaskStatus.COMPLETED:
        return TaskVerificationResult(
            task_id=safe_tid,
            status=TaskStatus.FAILED,
            verified=False,
            code="invalid_task_state",
            message="Task transitioned unexpectedly during cancellation",
            step_outcomes=_align_step_outcomes(
                step_outcomes,
                code="task_failed",
                message="Step verification invalidated because the task failed",
            ),
        )
    final_outcomes = (
        _align_step_outcomes(
            step_outcomes,
            code="cancelled",
            message="Step verification invalidated because the task was cancelled",
        )
        if raw_status is TaskStatus.CANCELLED
        else step_outcomes
    )
    return TaskVerificationResult(
        task_id=safe_tid,
        status=raw_status,
        verified=False,
        code="cancelled",
        message="Task verification was cancelled",
        step_outcomes=final_outcomes,
    )


def _verify_step_result_fields(
    step: TaskStep,
    result: Any,
    *,
    expected_step_id: str,
    expected_tool_name: str,
) -> Optional[tuple[str, str]]:
    """Validate execution result fields strictly; return ``(code, message)`` on failure."""
    if type(result) is not TaskStepExecutionResult:
        return ("malformed_result", "Step execution result is invalid")

    res_step_id = getattr(result, "step_id", _MISSING)
    res_tool = getattr(result, "tool_name", _MISSING)
    res_status = getattr(result, "status", _MISSING)
    res_success = getattr(result, "success", _MISSING)
    res_output = getattr(result, "output", _MISSING)
    res_error_code = getattr(result, "error_code", _MISSING)
    res_error_msg = getattr(result, "error_message", _MISSING)
    res_started = getattr(result, "started_at", _MISSING)
    res_finished = getattr(result, "finished_at", _MISSING)

    if any(
        val is _MISSING
        for val in (
            res_step_id,
            res_tool,
            res_status,
            res_success,
            res_output,
            res_error_code,
            res_error_msg,
            res_started,
            res_finished,
        )
    ):
        return ("malformed_result", "Step execution result is missing required fields")

    if not _is_valid_ident(res_step_id) or not _str_eq(res_step_id, expected_step_id):
        return ("step_id_mismatch", "Step execution result ID does not match plan step")
    if not _is_valid_ident(res_tool) or not _str_eq(res_tool, expected_tool_name):
        return ("tool_name_mismatch", "Step execution tool does not match plan step")
    if step.status is not StepStatus.SUCCEEDED:
        return ("step_not_succeeded", "Planned step did not succeed")
    if res_status is not StepStatus.SUCCEEDED:
        return ("step_not_succeeded", "Step execution status is not succeeded")
    if type(res_success) is not bool or res_success is not True:
        return ("step_not_succeeded", "Step execution result did not succeed")
    if res_error_code is not None or res_error_msg is not None:
        return ("step_has_error", "Step execution result contains an error")
    if type(res_output) is not str:
        return ("malformed_result", "Step execution output must be a string")
    if not _is_aware_datetime(res_started) or not _is_aware_datetime(res_finished):
        return ("malformed_result", "Step execution timestamps must be timezone-aware")
    if res_finished < res_started:
        return ("malformed_result", "Step finished_at precedes started_at")
    return None


def verify_task(
    task: Task,
    execution_result: TaskExecutionResult,
    *,
    expected_plan_digest: Optional[str] = None,
    step_verifiers: Optional[Mapping[str, StepEvidenceVerifier]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> TaskVerificationResult:
    """Deterministically verify a ``VERIFYING`` task and transition fail-closed.

    - Transitions ``VERIFYING -> COMPLETED`` only when every planned step has
      matching, valid, successful execution evidence and passes any registered
      deterministic ``step_verifiers`` check (must return strict ``True``).
    - Transitions ``VERIFYING -> FAILED`` on any missing/extra/duplicate
      evidence, non-succeeded step, malformed field, contradictory result,
      digest mismatch, denied preflight status, or unexpected error.
    - Transitions ``VERIFYING -> CANCELLED`` if ``cancel_event`` is set or if
      ``execution_result`` consistently reports cancellation.
    - Does not mutate tasks that are not in ``TaskStatus.VERIFYING``.
    """
    if not isinstance(task, Task):
        return TaskVerificationResult(
            status=TaskStatus.FAILED,
            verified=False,
            code="invalid_task",
            message="Verification requires a Task instance",
        )

    raw_task_id = getattr(task, "task_id", _MISSING)
    safe_task_id = _safe_id_for_result(raw_task_id)
    raw_status = getattr(task, "status", _MISSING)
    if type(raw_status) is not TaskStatus:
        return TaskVerificationResult(
            task_id=safe_task_id,
            status=TaskStatus.FAILED,
            verified=False,
            code="invalid_task_state",
            message="Task status is missing or invalid",
        )
    if raw_status is not TaskStatus.VERIFYING:
        return TaskVerificationResult(
            task_id=safe_task_id,
            status=raw_status,
            verified=False,
            code="invalid_task_state",
            message="Task must be in verifying state before verification",
        )

    try:
        # Clear any pre-populated/untrusted task and step statuses immediately.
        task.verification_status = "pending"
        _reset_step_flags(task)

        if not _is_valid_ident(raw_task_id):
            return _fail_task(
                task,
                "invalid_task",
                "Task has an invalid task_id",
                task_id="",
            )

        if cancel_event is not None:
            if type(cancel_event) is not threading.Event:
                return _fail_task(
                    task,
                    "invalid_cancel_event",
                    "Cancellation event must be a threading.Event",
                    task_id=safe_task_id,
                )
            cancelled_flag = cancel_event.is_set()
            if type(cancelled_flag) is not bool:
                return _fail_task(
                    task,
                    "invalid_cancel_event",
                    "Cancellation event returned an invalid state",
                    task_id=safe_task_id,
                )
            if cancelled_flag:
                return _cancel_task(task, task_id=safe_task_id)

        if expected_plan_digest is not None:
            if (
                type(expected_plan_digest) is not str
                or not _SAFE_DIGEST.fullmatch(expected_plan_digest)
            ):
                return _fail_task(
                    task,
                    "invalid_plan_digest",
                    "Expected plan digest is invalid",
                    task_id=safe_task_id,
                )

        if type(execution_result) is not TaskExecutionResult:
            return _fail_task(
                task,
                "malformed_result",
                "Execution result must be a TaskExecutionResult instance",
                task_id=safe_task_id,
            )

        res_task_id = getattr(execution_result, "task_id", _MISSING)
        res_status = getattr(execution_result, "status", _MISSING)
        res_success = getattr(execution_result, "success", _MISSING)
        res_cancelled = getattr(execution_result, "cancelled", _MISSING)
        res_error_code = getattr(execution_result, "error_code", _MISSING)
        res_error_message = getattr(execution_result, "error_message", _MISSING)
        res_preflight_status = getattr(execution_result, "preflight_status", _MISSING)
        res_plan_digest = getattr(execution_result, "plan_digest", _MISSING)
        raw_step_results = getattr(execution_result, "step_results", _MISSING)

        if any(
            val is _MISSING
            for val in (
                res_task_id,
                res_status,
                res_success,
                res_cancelled,
                res_error_code,
                res_error_message,
                res_preflight_status,
                res_plan_digest,
                raw_step_results,
            )
        ):
            return _fail_task(
                task,
                "malformed_result",
                "Execution result is missing required fields",
                task_id=safe_task_id,
            )

        if not _is_valid_ident(res_task_id) or not _str_eq(res_task_id, safe_task_id):
            return _fail_task(
                task,
                "task_id_mismatch",
                "Execution result task_id does not match task",
                task_id=safe_task_id,
            )

        if type(res_cancelled) is not bool or type(res_success) is not bool:
            return _fail_task(
                task,
                "malformed_result",
                "Execution result boolean flags are invalid",
                task_id=safe_task_id,
            )

        # Validate cancellation and status consistency before accepting CANCELLED.
        if res_cancelled is True:
            if (
                res_status is TaskStatus.CANCELLED
                and res_success is False
                and res_error_code is None
                and res_error_message is None
            ):
                return _cancel_task(task, task_id=safe_task_id)
            return _fail_task(
                task,
                "invalid_execution_status",
                "Execution result contains contradictory cancellation fields",
                task_id=safe_task_id,
            )

        if res_status is not TaskStatus.VERIFYING:
            return _fail_task(
                task,
                "invalid_execution_status",
                "Execution result status must be verifying",
                task_id=safe_task_id,
            )
        if res_success is not True:
            return _fail_task(
                task,
                "execution_not_succeeded",
                "Execution result did not report step success",
                task_id=safe_task_id,
            )
        if res_error_code is not None or res_error_message is not None:
            return _fail_task(
                task,
                "execution_has_error",
                "Execution result contains an unresolved error",
                task_id=safe_task_id,
            )
        if res_preflight_status is not None:
            if (
                type(res_preflight_status) is not str
                or res_preflight_status not in _ALLOWED_PREFLIGHT_STATUSES
            ):
                return _fail_task(
                    task,
                    "invalid_preflight_status",
                    "Execution result preflight status did not authorize execution",
                    task_id=safe_task_id,
                )
        if res_plan_digest is not None:
            if (
                type(res_plan_digest) is not str
                or not _SAFE_DIGEST.fullmatch(res_plan_digest)
            ):
                return _fail_task(
                    task,
                    "invalid_plan_digest",
                    "Execution result plan digest is malformed",
                    task_id=safe_task_id,
                )
        if expected_plan_digest is not None:
            if (
                type(res_plan_digest) is not str
                or not hmac.compare_digest(
                    res_plan_digest.encode("ascii"),
                    expected_plan_digest.encode("ascii"),
                )
            ):
                return _fail_task(
                    task,
                    "plan_digest_mismatch",
                    "Execution result plan digest does not match expected digest",
                    task_id=safe_task_id,
                )
        if type(raw_step_results) not in (list, tuple):
            return _fail_task(
                task,
                "malformed_result",
                "Execution result step_results must be a sequence",
                task_id=safe_task_id,
            )

        steps = getattr(getattr(task, "plan", None), "steps", None)
        if type(steps) not in (list, tuple) or not steps:
            return _fail_task(
                task,
                "empty_plan",
                "Task plan contains no steps to verify",
                task_id=safe_task_id,
            )

        step_specs: list[tuple[str, str, TaskStep]] = []
        step_by_id: dict[str, tuple[str, TaskStep]] = {}
        for step in steps:
            if not isinstance(step, TaskStep):
                return _fail_task(
                    task,
                    "malformed_plan",
                    "Task plan contains an invalid step object",
                    task_id=safe_task_id,
                )
            sid = getattr(step, "step_id", _MISSING)
            tname = getattr(step, "tool_name", _MISSING)
            if not _is_valid_ident(sid) or not _is_valid_ident(tname):
                return _fail_task(
                    task,
                    "malformed_plan",
                    "Task plan contains an invalid step identifier or tool name",
                    task_id=safe_task_id,
                )
            if sid in step_by_id:
                return _fail_task(
                    task,
                    "malformed_plan",
                    "Task plan contains duplicate step IDs",
                    task_id=safe_task_id,
                )
            step_specs.append((sid, tname, step))
            step_by_id[sid] = (tname, step)

        # Snapshot and strictly validate step_verifiers once.
        verifiers_snapshot: dict[str, StepEvidenceVerifier] = {}
        if step_verifiers is not None:
            if not isinstance(step_verifiers, Mapping):
                return _fail_task(
                    task,
                    "invalid_step_verifiers",
                    "step_verifiers must be a mapping",
                    task_id=safe_task_id,
                )
            for verifier_step_id, checker in step_verifiers.items():
                if type(verifier_step_id) is not str or verifier_step_id not in step_by_id:
                    return _fail_task(
                        task,
                        "unknown_verifier_step",
                        "step_verifiers references a step not in the plan",
                        task_id=safe_task_id,
                    )
                if not callable(checker):
                    return _fail_task(
                        task,
                        "invalid_step_verifiers",
                        "Registered step verifier must be callable",
                        task_id=safe_task_id,
                    )
                verifiers_snapshot[verifier_step_id] = checker

        # Index step results and reject duplicates or unexpected extra steps.
        results_by_step: dict[str, TaskStepExecutionResult] = {}
        for item in raw_step_results:
            if type(item) is not TaskStepExecutionResult:
                return _fail_task(
                    task,
                    "malformed_result",
                    "Step execution result entry is invalid",
                    task_id=safe_task_id,
                )
            item_sid = getattr(item, "step_id", _MISSING)
            if not _is_valid_ident(item_sid):
                return _fail_task(
                    task,
                    "malformed_result",
                    "Step execution result is missing a valid step_id",
                    task_id=safe_task_id,
                )
            if item_sid in results_by_step:
                return _fail_task(
                    task,
                    "duplicate_evidence",
                    "Execution result contains duplicate step evidence",
                    task_id=safe_task_id,
                )
            if item_sid not in step_by_id:
                return _fail_task(
                    task,
                    "unexpected_evidence",
                    "Execution result contains evidence for an unknown step",
                    task_id=safe_task_id,
                )
            results_by_step[item_sid] = item

        outcomes: list[StepVerificationOutcome] = []
        first_failure: Optional[tuple[str, str]] = None

        for step_id, tool_name, step in step_specs:
            if cancel_event is not None and cancel_event.is_set():
                return _cancel_task(
                    task,
                    task_id=safe_task_id,
                    step_outcomes=tuple(outcomes),
                )

            step_result = results_by_step.get(step_id)
            if step_result is None:
                step.verification_status = "failed"
                outcome = StepVerificationOutcome(
                    step_id=step_id,
                    tool_name=tool_name,
                    verified=False,
                    code="missing_evidence",
                    message="No execution evidence recorded for step",
                )
                outcomes.append(outcome)
                if first_failure is None:
                    first_failure = (outcome.code, outcome.message)
                continue

            field_error = _verify_step_result_fields(
                step,
                step_result,
                expected_step_id=step_id,
                expected_tool_name=tool_name,
            )
            if field_error is not None:
                err_code, err_msg = field_error
                step.verification_status = "failed"
                outcome = StepVerificationOutcome(
                    step_id=step_id,
                    tool_name=tool_name,
                    verified=False,
                    code=err_code,
                    message=err_msg,
                )
                outcomes.append(outcome)
                if first_failure is None:
                    first_failure = (outcome.code, outcome.message)
                continue

            checker = verifiers_snapshot.get(step_id)
            if checker is not None:
                # Pass deep copies so callback mutations cannot alter trusted state.
                step_copy = step.model_copy(deep=True)
                result_copy = step_result.model_copy(deep=True)
                try:
                    verdict = checker(step_copy, result_copy)
                except Exception:
                    step.verification_status = "failed"
                    outcome = StepVerificationOutcome(
                        step_id=step_id,
                        tool_name=tool_name,
                        verified=False,
                        code="verifier_error",
                        message="Step evidence verifier failed closed",
                    )
                    outcomes.append(outcome)
                    if first_failure is None:
                        first_failure = (outcome.code, outcome.message)
                    continue

                if cancel_event is not None and cancel_event.is_set():
                    return _cancel_task(
                        task,
                        task_id=safe_task_id,
                        step_outcomes=tuple(outcomes),
                    )

                # Re-check task and step state in case the callback mutated `task`.
                if task.status is not TaskStatus.VERIFYING:
                    return _fail_task(
                        task,
                        "invalid_task_state",
                        "Task state changed unexpectedly during verification",
                        task_id=safe_task_id,
                        step_outcomes=tuple(outcomes),
                    )
                if step.status is not StepStatus.SUCCEEDED:
                    step.verification_status = "failed"
                    outcome = StepVerificationOutcome(
                        step_id=step_id,
                        tool_name=tool_name,
                        verified=False,
                        code="step_not_succeeded",
                        message="Planned step status changed during verification",
                    )
                    outcomes.append(outcome)
                    if first_failure is None:
                        first_failure = (outcome.code, outcome.message)
                    continue

                if type(verdict) is not bool or verdict is not True:
                    step.verification_status = "failed"
                    outcome = StepVerificationOutcome(
                        step_id=step_id,
                        tool_name=tool_name,
                        verified=False,
                        code="evidence_rejected",
                        message="Step evidence failed deterministic verification",
                    )
                    outcomes.append(outcome)
                    if first_failure is None:
                        first_failure = (outcome.code, outcome.message)
                    continue

            step.verification_status = "verified"
            outcomes.append(
                StepVerificationOutcome(
                    step_id=step_id,
                    tool_name=tool_name,
                    verified=True,
                    code="verified",
                    message="Step execution evidence verified",
                )
            )

        if cancel_event is not None and cancel_event.is_set():
            return _cancel_task(
                task,
                task_id=safe_task_id,
                step_outcomes=tuple(outcomes),
            )

        if first_failure is not None:
            return _fail_task(
                task,
                first_failure[0],
                first_failure[1],
                task_id=safe_task_id,
                step_outcomes=tuple(outcomes),
            )

        if task.status is not TaskStatus.VERIFYING:
            return _fail_task(
                task,
                "invalid_task_state",
                "Task is no longer verifying before completion",
                task_id=safe_task_id,
                step_outcomes=tuple(outcomes),
            )

        prev_status = task.verification_status
        task.verification_status = "verified"
        try:
            task.transition(TaskStatus.COMPLETED)
        except Exception:
            task.verification_status = prev_status
            return _fail_task(
                task,
                "verification_error",
                "Task could not transition to completed",
                task_id=safe_task_id,
                step_outcomes=tuple(outcomes),
            )

        return TaskVerificationResult(
            task_id=safe_task_id,
            status=task.status,
            verified=True,
            code="verified",
            message="All required task steps passed deterministic verification",
            step_outcomes=tuple(outcomes),
        )
    except Exception:
        return _fail_task(
            task,
            "verification_error",
            "Task verification failed closed due to an unexpected error",
            task_id=safe_task_id,
        )


__all__ = [
    "StepEvidenceVerifier",
    "StepVerificationOutcome",
    "TaskVerificationResult",
    "verify_task",
]
