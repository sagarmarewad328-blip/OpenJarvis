"""REST API routes for validated, verified, persistent task orchestration.

Strictly isolated from proactive-agent ``/v1/approvals/*`` routes. Never
exposes ``tool_arguments``, signing keys, raw LLM output, or caller-controlled
plans, tools, arguments, or clocks.
"""

from __future__ import annotations

import functools
import hmac
from datetime import datetime, timezone
from typing import Any, Dict, Literal, Optional

import anyio
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from openjarvis.tasks.approval import (
    MAX_AGENT_ID_CHARS,
    MAX_APPROVAL_ID_CHARS,
    MAX_APPROVER_ID_CHARS,
    MAX_NONCE_CHARS,
    MIN_NONCE_CHARS,
    ApprovalRecord,
    _validate_identifier,
)
from openjarvis.tasks.approval_runtime import TaskApprovalRuntime
from openjarvis.tasks.models import TaskStatus
from openjarvis.tasks.service import (
    TaskService,
    TaskServiceError,
    TaskServiceResult,
)
from openjarvis.tasks.store import MAX_LIST_LIMIT, TaskStoreError
from openjarvis.tasks.verifier import _is_valid_ident

_MAX_USER_REQUEST_CHARS = 8_192
_MAX_AGENT_ID_CHARS = 256

tasks_router = APIRouter(prefix="/v1/tasks", tags=["tasks"])

_BAD_REQUEST_CODES = frozenset(
    {
        "invalid_request",
        "invalid_task_id",
        "invalid_agent_id",
        "invalid_cancel_event",
        "invalid_plan",
        "invalid_approval_record",
        "planner_parse_error",
    }
)
_CONFLICT_CODES = frozenset(
    {
        "invalid_state",
        "version_conflict",
        "task_already_running",
        "pending_plan_unavailable",
        "pending_plan_expired",
        "pending_plan_corrupt",
        "plan_mismatch",
    }
)
_UNAVAILABLE_CODES = frozenset(
    {
        "service_busy",
        "service_closed",
        "approval_verifier_required",
        "signing_unavailable",
    }
)


class AuthenticatedUser(BaseModel):
    """Individual authenticated user identity returned by ``approval_user_resolver``.

    A shared API key alone must never be mapped to an individual user identity.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    user_id: str = Field(min_length=1, max_length=MAX_APPROVER_ID_CHARS)

    @field_validator("user_id", mode="before")
    @classmethod
    def check_user_id(cls, value: Any) -> str:
        return _validate_identifier(value, "user_id", max_len=MAX_APPROVER_ID_CHARS)


class TaskDecisionRequest(BaseModel):
    """Strict approve/reject body; caller signatures, digests, and approvers are forbidden."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    reason: Optional[str] = Field(default=None, max_length=256)


class TaskSubmitRequest(BaseModel):
    """Strict submission payload; plans, tools, arguments, and clocks are forbidden."""

    model_config = ConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
        str_strip_whitespace=False,
    )

    user_request: str = Field(min_length=1, max_length=_MAX_USER_REQUEST_CHARS)
    agent_id: Optional[str] = Field(default=None, max_length=_MAX_AGENT_ID_CHARS)

    @field_validator("agent_id")
    @classmethod
    def check_agent_id(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _is_valid_ident(
            value, max_len=_MAX_AGENT_ID_CHARS
        ):
            raise ValueError("agent_id must be a valid printable identifier")
        return value


def _parse_iso_utc(value: Any, label: str) -> datetime:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be an ISO-8601 timestamp string")
    raw = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        raise ValueError(f"{label} must be a valid ISO-8601 timestamp") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{label} must include timezone offset")
    return parsed.astimezone(timezone.utc)


class ApprovalRecordPayload(BaseModel):
    """Strict JSON wire schema that converts into a frozen :class:`ApprovalRecord`."""

    model_config = ConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
    )

    version: Literal["v1"] = "v1"
    approval_id: str = Field(min_length=1, max_length=MAX_APPROVAL_ID_CHARS)
    plan_digest: str = Field(min_length=64, max_length=64)
    agent_id: str = Field(min_length=1, max_length=MAX_AGENT_ID_CHARS)
    approver_id: str = Field(min_length=1, max_length=MAX_APPROVER_ID_CHARS)
    issued_at: str
    expires_at: str
    nonce: str = Field(min_length=MIN_NONCE_CHARS, max_length=MAX_NONCE_CHARS)
    signature: str = Field(min_length=64, max_length=64, repr=False)

    def to_record(self) -> ApprovalRecord:
        return ApprovalRecord(
            version=self.version,
            approval_id=self.approval_id,
            plan_digest=self.plan_digest,
            agent_id=self.agent_id,
            approver_id=self.approver_id,
            issued_at=_parse_iso_utc(self.issued_at, "issued_at"),
            expires_at=_parse_iso_utc(self.expires_at, "expires_at"),
            nonce=self.nonce,
            signature=self.signature,
        )


class TaskResumeRequest(BaseModel):
    """Strict resumption payload accepting only a signed :class:`ApprovalRecord`."""

    model_config = ConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
    )

    approval_record: ApprovalRecordPayload
    agent_id: Optional[str] = Field(default=None, max_length=_MAX_AGENT_ID_CHARS)

    @field_validator("agent_id")
    @classmethod
    def check_agent_id(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _is_valid_ident(
            value, max_len=_MAX_AGENT_ID_CHARS
        ):
            raise ValueError("agent_id must be a valid printable identifier")
        return value


def _get_task_service(request: Request) -> TaskService:
    svc = getattr(request.app.state, "task_service", None)
    if not isinstance(svc, TaskService) or svc.is_closed:
        raise HTTPException(status_code=503, detail="Task service is not enabled")
    return svc


def _resolve_authenticated_user(request: Request) -> AuthenticatedUser:
    resolver = getattr(request.app.state, "approval_user_resolver", None)
    if resolver is None or not callable(resolver):
        raise HTTPException(
            status_code=503,
            detail="Authenticated user identity provider is not configured",
        )
    try:
        user = resolver(request)
    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Authenticated user identity required",
        ) from None
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Authenticated user identity required",
        )
    if not isinstance(user, AuthenticatedUser):
        raise HTTPException(
            status_code=401,
            detail="Authenticated user identity is invalid",
        )
    return user


def _require_trusted_approver(
    request: Request, user: AuthenticatedUser
) -> TaskApprovalRuntime:
    runtime = getattr(request.app.state, "_task_approval_runtime", None)
    if not isinstance(runtime, TaskApprovalRuntime) or runtime.is_closed:
        raise HTTPException(
            status_code=503,
            detail="Task approval runtime is not configured",
        )
    if not runtime.is_trusted_approver(user.user_id):
        raise HTTPException(
            status_code=403,
            detail="Authenticated user is not a trusted approver",
        )
    return runtime


def _validate_task_id(task_id: str) -> str:
    if not _is_valid_ident(task_id):
        raise HTTPException(status_code=400, detail="Invalid task_id")
    return task_id


def _result_response(result: TaskServiceResult, *, is_resume: bool = False) -> JSONResponse:
    status_code = 200
    if result.outcome == "rejected":
        code = result.error_code or ""
        if code == "task_not_found":
            status_code = 404
        elif code in _UNAVAILABLE_CODES:
            status_code = 503
        elif code in _CONFLICT_CODES:
            status_code = 409
        elif code in _BAD_REQUEST_CODES:
            status_code = 400
        elif is_resume:
            status_code = 403
        else:
            status_code = 400
    return JSONResponse(
        content=result.model_dump(mode="json"),
        status_code=status_code,
    )


def _handle_store_error(exc: TaskStoreError) -> HTTPException:
    if exc.code in {"version_conflict", "invalid_transition", "plan_immutable"}:
        return HTTPException(status_code=409, detail="Task state conflict")
    if exc.code == "task_store_closed":
        return HTTPException(status_code=503, detail="Task service is closed")
    return HTTPException(status_code=503, detail="Task storage error")


@tasks_router.post("")
async def submit_task_route(req: TaskSubmitRequest, request: Request) -> JSONResponse:
    """Plan, validate, execute, verify, and persist one task request."""
    svc = _get_task_service(request)
    try:
        result = await anyio.to_thread.run_sync(
            functools.partial(
                svc.submit_task,
                req.user_request,
                agent_id=req.agent_id,
            )
        )
    except TaskServiceError as exc:
        if exc.code == "service_closed":
            raise HTTPException(status_code=503, detail="Task service is closed") from None
        raise HTTPException(status_code=500, detail="Task service error") from None
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid task request") from None
    except TaskStoreError as exc:
        raise _handle_store_error(exc) from None
    return _result_response(result, is_resume=False)


@tasks_router.get("")
async def list_tasks_route(
    request: Request,
    status: Optional[TaskStatus] = None,
    limit: int = Query(default=100, ge=1, le=MAX_LIST_LIMIT),
) -> Dict[str, Any]:
    """List sanitized task snapshots."""
    svc = _get_task_service(request)
    try:
        snapshots = await anyio.to_thread.run_sync(
            functools.partial(svc.list_snapshots, status=status, limit=limit)
        )
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid list parameters") from None
    except TaskStoreError as exc:
        raise _handle_store_error(exc) from None
    return {
        "tasks": [snap.model_dump(mode="json") for snap in snapshots],
        "count": len(snapshots),
    }


@tasks_router.get("/{task_id}")
async def get_task_route(task_id: str, request: Request) -> Dict[str, Any]:
    """Fetch one sanitized task snapshot."""
    svc = _get_task_service(request)
    clean_id = _validate_task_id(task_id)
    try:
        snapshot = await anyio.to_thread.run_sync(svc.get_snapshot, clean_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid task_id") from None
    except TaskStoreError as exc:
        raise _handle_store_error(exc) from None
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return snapshot.model_dump(mode="json")


@tasks_router.get("/{task_id}/approval")
async def get_task_approval_route(task_id: str, request: Request) -> Dict[str, Any]:
    """Retrieve sanitized approval request metadata for an awaiting task."""
    svc = _get_task_service(request)
    clean_id = _validate_task_id(task_id)
    user = await anyio.to_thread.run_sync(_resolve_authenticated_user, request)
    _require_trusted_approver(request, user)
    try:
        view = await anyio.to_thread.run_sync(svc.get_pending_approval, clean_id)
    except TaskServiceError as exc:
        if exc.code in {"service_closed", "service_busy"}:
            raise HTTPException(status_code=503, detail="Task service unavailable") from None
        raise HTTPException(status_code=500, detail="Task service error") from None
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid task_id") from None
    except TaskStoreError as exc:
        raise _handle_store_error(exc) from None
    if view is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return view.model_dump(mode="json")


@tasks_router.post("/{task_id}/approve")
async def approve_task_route(
    task_id: str,
    req: TaskDecisionRequest,
    request: Request,
) -> JSONResponse:
    """Explicitly approve a pending task via backend-only HMAC signing and resume once."""
    svc = _get_task_service(request)
    clean_id = _validate_task_id(task_id)
    user = await anyio.to_thread.run_sync(_resolve_authenticated_user, request)
    runtime = _require_trusted_approver(request, user)
    try:
        result = await anyio.to_thread.run_sync(
            functools.partial(
                svc.approve_and_resume,
                clean_id,
                approver_id=user.user_id,
                approval_runtime=runtime,
            )
        )
    except TaskServiceError as exc:
        if exc.code in {"service_closed", "service_busy"}:
            raise HTTPException(status_code=503, detail="Task service unavailable") from None
        raise HTTPException(status_code=500, detail="Task service error") from None
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid approval request") from None
    except TaskStoreError as exc:
        raise _handle_store_error(exc) from None
    return _result_response(result, is_resume=True)


@tasks_router.post("/{task_id}/reject")
async def reject_task_route(
    task_id: str,
    req: TaskDecisionRequest,
    request: Request,
) -> JSONResponse:
    """Persistently reject an ``AWAITING_APPROVAL`` task without executing any tools."""
    svc = _get_task_service(request)
    clean_id = _validate_task_id(task_id)
    user = await anyio.to_thread.run_sync(_resolve_authenticated_user, request)
    _require_trusted_approver(request, user)
    try:
        result = await anyio.to_thread.run_sync(
            functools.partial(
                svc.reject_task,
                clean_id,
                approver_id=user.user_id,
                reason=req.reason,
            )
        )
    except TaskServiceError as exc:
        if exc.code in {"service_closed", "service_busy"}:
            raise HTTPException(status_code=503, detail="Task service unavailable") from None
        raise HTTPException(status_code=500, detail="Task service error") from None
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid rejection request") from None
    except TaskStoreError as exc:
        raise _handle_store_error(exc) from None
    status_code = 200
    if result.outcome == "rejected":
        code = result.error_code or ""
        if code == "approval_rejected":
            status_code = 200
        elif code == "task_not_found":
            status_code = 404
        elif code in _UNAVAILABLE_CODES:
            status_code = 503
        elif code in _CONFLICT_CODES:
            status_code = 409
        elif code in _BAD_REQUEST_CODES:
            status_code = 400
        else:
            status_code = 403
    return JSONResponse(content=result.model_dump(mode="json"), status_code=status_code)


@tasks_router.post("/{task_id}/resume")
async def resume_task_route(
    task_id: str,
    req: TaskResumeRequest,
    request: Request,
) -> JSONResponse:
    """Resume an ``AWAITING_APPROVAL`` task with a cryptographically verified approval."""
    svc = _get_task_service(request)
    clean_id = _validate_task_id(task_id)
    if getattr(svc, "_approval_verifier", None) is None:
        raise HTTPException(
            status_code=503,
            detail="Task approval verifier is not configured",
        )
    user = await anyio.to_thread.run_sync(_resolve_authenticated_user, request)
    _require_trusted_approver(request, user)
    try:
        approval_record = req.approval_record.to_record()
    except (ValidationError, ValueError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid approval_record") from None
    if not hmac.compare_digest(
        user.user_id.encode("utf-8"),
        approval_record.approver_id.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=403,
            detail="Approval record does not belong to the authenticated user",
        )
    try:
        result = await anyio.to_thread.run_sync(
            functools.partial(
                svc.resume_task,
                clean_id,
                approval_record,
                agent_id=req.agent_id,
            )
        )
    except TaskServiceError as exc:
        if exc.code == "service_closed":
            raise HTTPException(status_code=503, detail="Task service is closed") from None
        raise HTTPException(status_code=500, detail="Task service error") from None
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid resume request") from None
    except TaskStoreError as exc:
        raise _handle_store_error(exc) from None
    return _result_response(result, is_resume=True)


@tasks_router.post("/{task_id}/cancel")
async def cancel_task_route(task_id: str, request: Request) -> Dict[str, Any]:
    """Cancel a pending, resuming, active, or queued task."""
    svc = _get_task_service(request)
    clean_id = _validate_task_id(task_id)
    try:
        snapshot = await anyio.to_thread.run_sync(svc.cancel_task, clean_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid task_id") from None
    except TaskStoreError as exc:
        raise _handle_store_error(exc) from None
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return snapshot.model_dump(mode="json")


__all__ = [
    "AuthenticatedUser",
    "TaskDecisionRequest",
    "TaskResumeRequest",
    "TaskSubmitRequest",
    "tasks_router",
]
