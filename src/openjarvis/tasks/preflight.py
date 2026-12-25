"""Non-executing security preflight for validated task plans.

Preflight evaluates a plan against the request's immutable :class:`ToolCatalog`,
a deny-by-default :class:`CapabilityPolicy`, and (for external tools) an enabled
:class:`BoundaryGuard`.

Security invariants:
- ``PreflightStatus.ALLOWED`` **never** replaces runtime checks in
  ``ToolExecutor`` (RBAC, confirmation callbacks, rate limiting, outbound
  ``BoundaryGuard`` scanning, taint checks, and tool-level sandboxing).
- ``plan_digest`` is an **integrity fingerprint only**, never user approval.
  Preflight has no digest-based approval bypass; plans with any step requiring
  confirmation always return ``APPROVAL_REQUIRED`` until a separate, trusted
  approval mechanism verifies user consent bound to that digest.
- ``boundary_guard.check_outbound()`` is never called during preflight (calling
  it can emit raw content previews on ``SECURITY_ALERT``).
- Any unexpected error fails closed as ``PreflightStatus.DENIED``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from enum import Enum
from typing import Any, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.capabilities import CapabilityPolicy
from openjarvis.tasks.argument_validator import _safe_label
from openjarvis.tasks.plan_validator import (
    PlanValidationError,
    ValidatedPlan,
    ValidatedPlanStep,
    validate_plan,
)
from openjarvis.tasks.planner import (
    PlannerStepDraft,
    PlanningEnvelope,
)
from openjarvis.tasks.tool_catalog import ToolCatalog, ToolCatalogEntry

_MISSING = object()
_SAFE_CODE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_SAFE_DIGEST = re.compile(r"^(?:[0-9a-f]{64})?$")
_MAX_AGENT_ID_CHARS = 256


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _sanitize_message(value: str) -> str:
    cleaned = "".join("?" if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in value)
    return cleaned[:512]


def _has_valid_boundary_scanners(guard: BoundaryGuard) -> bool:
    scanners = getattr(guard, "_scanners", None)
    if not isinstance(scanners, (list, tuple)) or not scanners:
        return False
    return all(
        callable(getattr(scanner, "scan", None))
        and callable(getattr(scanner, "redact", None))
        for scanner in scanners
    )


def _is_mcp_disallowed_step(
    plan: PlanningEnvelope | ValidatedPlan,
    catalog: ToolCatalog,
    step_id: Optional[str],
    *,
    allow_mcp: bool,
) -> bool:
    """Classify MCP rejection structurally from plan/catalog metadata."""
    if allow_mcp or step_id is None:
        return False
    steps = getattr(plan, "steps", None)
    entries = getattr(catalog, "entries", None)
    if not isinstance(steps, (tuple, list)) or not isinstance(entries, Mapping):
        return False
    for step in steps:
        if getattr(step, "step_id", None) != step_id:
            continue
        tool_name = getattr(step, "tool_name", None)
        if not isinstance(tool_name, str):
            return False
        entry = entries.get(tool_name)
        return isinstance(entry, ToolCatalogEntry) and getattr(entry, "is_mcp", False) is True
    return False


class PreflightStatus(str, Enum):
    """Outcome of non-executing security preflight."""

    ALLOWED = "allowed"
    APPROVAL_REQUIRED = "approval_required"
    DENIED = "denied"


class PreflightFinding(BaseModel):
    """Sanitized reason explaining a preflight denial or approval requirement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=512)
    step_id: Optional[str] = Field(default=None, max_length=128)
    tool_name: Optional[str] = Field(default=None, max_length=128)
    capability: Optional[str] = Field(default=None, max_length=128)

    @field_validator("code")
    @classmethod
    def validate_code(cls, value: str) -> str:
        if not _SAFE_CODE.fullmatch(value):
            raise ValueError("finding code must be a lowercase safe identifier")
        return value


class PreflightResult(BaseModel):
    """Immutable security-preflight decision.

    Holds no live tool handles, no ``ToolExecutor``, and no approval token.
    ``allowed=True`` authorizes only handing the plan to a runtime layer that
    continues to enforce all ``ToolExecutor`` security gates.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: PreflightStatus
    allowed: bool
    requires_approval: bool
    agent_id: str = Field(max_length=_MAX_AGENT_ID_CHARS)
    plan_digest: str = ""
    required_capabilities: Tuple[str, ...] = Field(default_factory=tuple)
    approval_step_ids: Tuple[str, ...] = Field(default_factory=tuple)
    has_external_tools: bool = False
    has_mcp_tools: bool = False
    findings: Tuple[PreflightFinding, ...] = Field(default_factory=tuple)

    @field_validator("plan_digest")
    @classmethod
    def validate_digest(cls, value: str) -> str:
        if not _SAFE_DIGEST.fullmatch(value):
            raise ValueError("plan_digest must be empty or a 64-char lowercase SHA-256 hex")
        return value

    @model_validator(mode="after")
    def validate_consistency(self) -> "PreflightResult":
        if self.allowed is not (self.status is PreflightStatus.ALLOWED):
            raise ValueError("allowed must be True if and only if status is 'allowed'")
        if self.requires_approval is not bool(self.approval_step_ids):
            raise ValueError("requires_approval must match approval_step_ids")
        if self.status is PreflightStatus.ALLOWED:
            if self.approval_step_ids or self.findings:
                raise ValueError(
                    "allowed preflight result cannot contain approval steps or findings"
                )
        elif self.status is PreflightStatus.APPROVAL_REQUIRED:
            if not self.approval_step_ids:
                raise ValueError(
                    "approval_required status requires at least one approval step"
                )
            if any(f.code != "approval_required" for f in self.findings):
                raise ValueError(
                    "approval_required status cannot include denial findings"
                )
        else:
            if not any(f.code != "approval_required" for f in self.findings):
                raise ValueError(
                    "denied preflight result requires at least one denial finding"
                )
        return self


def _compute_plan_digest(validated: ValidatedPlan) -> str:
    """Compute a deterministic SHA-256 integrity fingerprint for *validated*."""
    canonical = json.dumps(
        validated.model_dump(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _deny(
    agent_id: str,
    code: str,
    message: str,
    *,
    plan_digest: str = "",
    required_capabilities: Tuple[str, ...] = (),
    approval_step_ids: Tuple[str, ...] = (),
    has_external_tools: bool = False,
    has_mcp_tools: bool = False,
    step_id: Optional[str] = None,
    tool_name: Optional[str] = None,
    capability: Optional[str] = None,
) -> PreflightResult:
    safe_agent = _safe_label(agent_id, max_len=_MAX_AGENT_ID_CHARS) if agent_id else ""
    finding = PreflightFinding(
        code=code,
        message=_sanitize_message(message),
        step_id=_safe_label(step_id) if step_id is not None else None,
        tool_name=_safe_label(tool_name) if tool_name is not None else None,
        capability=_safe_label(capability) if capability is not None else None,
    )
    return PreflightResult(
        status=PreflightStatus.DENIED,
        allowed=False,
        requires_approval=bool(approval_step_ids),
        agent_id=safe_agent,
        plan_digest=plan_digest,
        required_capabilities=required_capabilities,
        approval_step_ids=approval_step_ids,
        has_external_tools=has_external_tools,
        has_mcp_tools=has_mcp_tools,
        findings=(finding,),
    )


def _revalidate_existing_validated_plan(
    plan: ValidatedPlan,
    catalog: ToolCatalog,
    *,
    allow_mcp: bool,
) -> ValidatedPlan:
    """Rebuild and re-validate a ``ValidatedPlan`` without trusting its metadata."""
    request_summary = getattr(plan, "request_summary", _MISSING)
    raw_steps = getattr(plan, "steps", _MISSING)
    if request_summary is _MISSING or not isinstance(request_summary, str):
        raise PlanValidationError("validated plan is missing a valid request_summary")
    if raw_steps is _MISSING or not isinstance(raw_steps, (tuple, list)) or not raw_steps:
        raise PlanValidationError("validated plan is missing valid steps")

    drafts: list[PlannerStepDraft] = []
    supplied_step_meta: list[Tuple[Any, Any, Any, Any]] = []
    for step in raw_steps:
        if not isinstance(step, ValidatedPlanStep):
            raise PlanValidationError("validated plan contains an invalid step object")
        step_id = getattr(step, "step_id", _MISSING)
        tool_name = getattr(step, "tool_name", _MISSING)
        tool_args = getattr(step, "tool_arguments", _MISSING)
        depends_on = getattr(step, "depends_on", _MISSING)
        expected_outcome = getattr(step, "expected_outcome", _MISSING)
        req_caps = getattr(step, "required_capabilities", _MISSING)
        req_confirm = getattr(step, "requires_confirmation", _MISSING)
        is_local = getattr(step, "is_local", _MISSING)
        is_mcp = getattr(step, "is_mcp", _MISSING)
        if any(
            field is _MISSING
            for field in (
                step_id,
                tool_name,
                tool_args,
                depends_on,
                expected_outcome,
                req_caps,
                req_confirm,
                is_local,
                is_mcp,
            )
        ):
            raise PlanValidationError("validated plan step is missing required fields")
        if not isinstance(tool_args, Mapping):
            raise PlanValidationError("validated plan step arguments must be an object")
        if not isinstance(depends_on, (tuple, list)):
            raise PlanValidationError("validated plan step depends_on must be a sequence")
        if not isinstance(req_caps, tuple):
            raise PlanValidationError("validated plan step capabilities must be a tuple")
        if not (
            isinstance(req_confirm, bool)
            and isinstance(is_local, bool)
            and isinstance(is_mcp, bool)
        ):
            raise PlanValidationError("validated plan step metadata flags must be booleans")

        drafts.append(
            PlannerStepDraft.model_construct(
                step_id=step_id,
                tool_name=tool_name,
                tool_arguments=tool_args,
                depends_on=tuple(depends_on),
                expected_outcome=expected_outcome,
            )
        )
        supplied_step_meta.append((req_caps, req_confirm, is_local, is_mcp))

    rebuilt_envelope = PlanningEnvelope.model_construct(
        kind="plan",
        request_summary=request_summary,
        steps=tuple(drafts),
    )
    verified = validate_plan(rebuilt_envelope, catalog, allow_mcp=allow_mcp)

    # Reject any mismatch between caller-supplied metadata and canonical result.
    for verified_step, (req_caps, req_confirm, is_local, is_mcp) in zip(
        verified.steps, supplied_step_meta
    ):
        if (
            req_caps != verified_step.required_capabilities
            or req_confirm is not verified_step.requires_confirmation
            or is_local is not verified_step.is_local
            or is_mcp is not verified_step.is_mcp
        ):
            raise PlanValidationError(
                f"step '{_safe_label(verified_step.step_id)}' metadata does not match "
                "canonical catalog metadata",
                step_id=verified_step.step_id,
            )

    if (
        getattr(plan, "required_capabilities", _MISSING) != verified.required_capabilities
        or getattr(plan, "requires_approval", _MISSING) is not verified.requires_approval
        or getattr(plan, "has_external_tools", _MISSING) is not verified.has_external_tools
        or getattr(plan, "has_mcp_tools", _MISSING) is not verified.has_mcp_tools
    ):
        raise PlanValidationError(
            "validated plan aggregate metadata does not match verified steps"
        )

    return verified


def _run_preflight_checks(
    plan: PlanningEnvelope | ValidatedPlan,
    catalog: ToolCatalog,
    *,
    capability_policy: CapabilityPolicy,
    agent_id: str,
    boundary_guard: Optional[BoundaryGuard],
    allow_mcp: bool,
) -> PreflightResult:
    if (
        not isinstance(agent_id, str)
        or not agent_id.strip()
        or agent_id != agent_id.strip()
        or len(agent_id) > _MAX_AGENT_ID_CHARS
        or _has_control_chars(agent_id)
    ):
        return _deny(
            "",
            "invalid_agent_id",
            "agent_id must be a non-blank unpadded printable string",
        )

    if not isinstance(allow_mcp, bool):
        return _deny(agent_id, "invalid_allow_mcp", "allow_mcp must be a boolean")

    if not isinstance(capability_policy, CapabilityPolicy):
        return _deny(
            agent_id,
            "invalid_capability_policy",
            "Security preflight requires a CapabilityPolicy",
        )
    if getattr(capability_policy, "_default_deny", False) is not True:
        return _deny(
            agent_id,
            "permissive_capability_policy",
            "Security preflight requires a deny-by-default CapabilityPolicy",
        )

    if not isinstance(catalog, ToolCatalog):
        return _deny(
            agent_id,
            "invalid_catalog",
            "Security preflight requires a ToolCatalog instance",
        )

    try:
        if isinstance(plan, PlanningEnvelope):
            verified = validate_plan(plan, catalog, allow_mcp=allow_mcp)
        elif isinstance(plan, ValidatedPlan):
            verified = _revalidate_existing_validated_plan(
                plan, catalog, allow_mcp=allow_mcp
            )
        else:
            return _deny(
                agent_id,
                "invalid_plan",
                "Security preflight requires a PlanningEnvelope or ValidatedPlan",
            )
    except PlanValidationError as exc:
        code = (
            "mcp_disallowed"
            if _is_mcp_disallowed_step(plan, catalog, exc.step_id, allow_mcp=allow_mcp)
            else "plan_validation_failed"
        )
        return _deny(agent_id, code, str(exc), step_id=exc.step_id)

    plan_digest = _compute_plan_digest(verified)
    approval_step_ids = tuple(
        step.step_id for step in verified.steps if step.requires_confirmation
    )
    findings: list[PreflightFinding] = []

    if verified.has_mcp_tools and not allow_mcp:
        findings.append(
            PreflightFinding(
                code="mcp_disallowed",
                message="MCP tools are not permitted for this preflight request",
            )
        )

    # Configuration check only: never call boundary_guard.check_outbound() here
    # because it may emit raw content previews on SECURITY_ALERT.
    if verified.has_external_tools:
        if not isinstance(boundary_guard, BoundaryGuard):
            findings.append(
                PreflightFinding(
                    code="boundary_guard_required",
                    message="External tools require a BoundaryGuard",
                )
            )
        elif (
            getattr(boundary_guard, "_enabled", False) is not True
            or getattr(boundary_guard, "_mode", None) not in {"redact", "block"}
            or not _has_valid_boundary_scanners(boundary_guard)
        ):
            findings.append(
                PreflightFinding(
                    code="boundary_guard_invalid",
                    message=(
                        "External tools require an enabled BoundaryGuard with "
                        "scanners and mode 'redact' or 'block'"
                    ),
                )
            )

    for step in verified.steps:
        safe_step_id = _safe_label(step.step_id)
        safe_tool = _safe_label(step.tool_name)
        for cap in step.required_capabilities:
            safe_cap = _safe_label(cap)
            try:
                allowed = capability_policy.check(agent_id, cap, step.tool_name)
            except Exception:
                findings.append(
                    PreflightFinding(
                        code="capability_check_error",
                        message=(
                            f"Capability check failed for step '{safe_step_id}' "
                            f"({safe_tool})"
                        ),
                        step_id=safe_step_id,
                        tool_name=safe_tool,
                        capability=safe_cap,
                    )
                )
                continue
            if allowed is not True:
                findings.append(
                    PreflightFinding(
                        code="capability_denied",
                        message=(
                            f"Capability '{safe_cap}' denied for step '{safe_step_id}' "
                            f"({safe_tool})"
                        ),
                        step_id=safe_step_id,
                        tool_name=safe_tool,
                        capability=safe_cap,
                    )
                )

    if findings:
        return PreflightResult(
            status=PreflightStatus.DENIED,
            allowed=False,
            requires_approval=bool(approval_step_ids),
            agent_id=agent_id,
            plan_digest=plan_digest,
            required_capabilities=verified.required_capabilities,
            approval_step_ids=approval_step_ids,
            has_external_tools=verified.has_external_tools,
            has_mcp_tools=verified.has_mcp_tools,
            findings=tuple(findings),
        )

    if approval_step_ids:
        approval_findings = tuple(
            PreflightFinding(
                code="approval_required",
                message=(
                    f"Step '{_safe_label(step_id)}' requires trusted user approval"
                ),
                step_id=_safe_label(step_id),
            )
            for step_id in approval_step_ids
        )
        return PreflightResult(
            status=PreflightStatus.APPROVAL_REQUIRED,
            allowed=False,
            requires_approval=True,
            agent_id=agent_id,
            plan_digest=plan_digest,
            required_capabilities=verified.required_capabilities,
            approval_step_ids=approval_step_ids,
            has_external_tools=verified.has_external_tools,
            has_mcp_tools=verified.has_mcp_tools,
            findings=approval_findings,
        )

    return PreflightResult(
        status=PreflightStatus.ALLOWED,
        allowed=True,
        requires_approval=False,
        agent_id=agent_id,
        plan_digest=plan_digest,
        required_capabilities=verified.required_capabilities,
        approval_step_ids=(),
        has_external_tools=verified.has_external_tools,
        has_mcp_tools=verified.has_mcp_tools,
        findings=(),
    )


def run_security_preflight(
    plan: PlanningEnvelope | ValidatedPlan,
    catalog: ToolCatalog,
    *,
    capability_policy: CapabilityPolicy,
    agent_id: str,
    boundary_guard: Optional[BoundaryGuard] = None,
    allow_mcp: bool = False,
) -> PreflightResult:
    """Run non-executing security preflight and fail closed on any error.

    A result of ``PreflightStatus.ALLOWED`` does **not** replace runtime
    ``ToolExecutor`` checks, and ``plan_digest`` is never sufficient to approve
    a step that requires confirmation.
    """
    try:
        return _run_preflight_checks(
            plan,
            catalog,
            capability_policy=capability_policy,
            agent_id=agent_id,
            boundary_guard=boundary_guard,
            allow_mcp=allow_mcp,
        )
    except Exception:
        safe_agent = (
            agent_id
            if isinstance(agent_id, str)
            and agent_id.strip()
            and agent_id == agent_id.strip()
            and len(agent_id) <= _MAX_AGENT_ID_CHARS
            and not _has_control_chars(agent_id)
            else ""
        )
        return _deny(
            safe_agent,
            "preflight_error",
            "Security preflight failed closed due to an unexpected error",
        )


__all__ = [
    "PreflightFinding",
    "PreflightResult",
    "PreflightStatus",
    "run_security_preflight",
]
