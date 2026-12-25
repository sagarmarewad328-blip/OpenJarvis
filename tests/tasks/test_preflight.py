"""Focused security and behavior tests for Task 3.3 security preflight."""

from __future__ import annotations

import inspect
import json

import pytest
from pydantic import ValidationError

import openjarvis.tasks as tasks_pkg
from openjarvis.agents.tool_resolver import ResolvedAgentTools, ensure_registries_populated
from openjarvis.core.events import EventBus
from openjarvis.core.types import ToolResult
from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.capabilities import Capability, CapabilityPolicy
from openjarvis.tasks.plan_validator import ValidatedPlan, ValidatedPlanStep, validate_plan
from openjarvis.tasks.planner import (
    ClarificationRequired,
    PlanningEnvelope,
    parse_planner_output,
)
from openjarvis.tasks.preflight import (
    PreflightFinding,
    PreflightResult,
    PreflightStatus,
    run_security_preflight,
)
from openjarvis.tasks.tool_catalog import build_tool_catalog
from openjarvis.tools._stubs import BaseTool, ToolSpec
from openjarvis.tools.file_read import FileReadTool
from openjarvis.tools.http_request import HttpRequestTool
from openjarvis.tools.mcp_adapter import MCPToolAdapter
from openjarvis.tools.shell_exec import ShellExecTool


@pytest.fixture(autouse=True)
def _populate_registry():
    ensure_registries_populated()


class _NoExecFileRead(BaseTool):
    tool_id = "file_read"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="file_read",
            description="Read file.",
            parameters=FileReadTool(allowed_dirs=[]).spec.parameters,
        )

    def execute(self, **params) -> ToolResult:
        raise AssertionError("preflight must never execute tools")


class _NoExecShell(BaseTool):
    tool_id = "shell_exec"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="shell_exec",
            description="Shell.",
            parameters=ShellExecTool().spec.parameters,
            requires_confirmation=True,
            required_capabilities=[Capability.CODE_EXECUTE],
        )

    def execute(self, **params) -> ToolResult:
        raise AssertionError("preflight must never execute tools")


class _NoExecHttp(BaseTool):
    tool_id = "http_request"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="http_request",
            description="HTTP.",
            parameters=HttpRequestTool().spec.parameters,
            required_capabilities=[Capability.NETWORK_FETCH],
        )

    def execute(self, **params) -> ToolResult:
        raise AssertionError("preflight must never execute tools")


class _FakeMCPClient:
    def call_tool(self, name, params):
        raise AssertionError("preflight must never call MCP client")


def _mcp_tool(name: str = "remote_lookup") -> MCPToolAdapter:
    return MCPToolAdapter(
        _FakeMCPClient(),
        ToolSpec(
            name=name,
            description="Remote lookup.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        ),
    )


def _envelope(steps: list[dict], summary: str = "Run task") -> PlanningEnvelope:
    parsed = parse_planner_output(
        json.dumps({"kind": "plan", "request_summary": summary, "steps": steps})
    )
    assert isinstance(parsed.outcome, PlanningEnvelope)
    return parsed.outcome


def _policy(*grants: tuple[str, str, str]) -> CapabilityPolicy:
    policy = CapabilityPolicy(default_deny=True)
    for agent_id, cap, pattern in grants:
        policy.grant(agent_id, cap, pattern)
    return policy


def test_allowed_local_plan_and_digest_is_deterministic_integrity_only():
    sig = inspect.signature(run_security_preflight)
    assert "approved_plan_digest" not in sig.parameters

    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecFileRead()]))
    env1 = _envelope(
        [{"step_id": "r1", "tool_name": "file_read", "tool_arguments": {"path": "a.txt"}}]
    )
    env2 = _envelope(
        [{"step_id": "r1", "tool_name": "file_read", "tool_arguments": {"path": "b.txt"}}]
    )
    policy = _policy(("agent-1", Capability.FILE_READ.value, "file_read"))

    res1 = run_security_preflight(env1, catalog, capability_policy=policy, agent_id="agent-1")
    res1_repeat = run_security_preflight(
        env1, catalog, capability_policy=policy, agent_id="agent-1"
    )
    res2 = run_security_preflight(env2, catalog, capability_policy=policy, agent_id="agent-1")

    assert res1.status is PreflightStatus.ALLOWED
    assert res1.allowed is True
    assert res1.requires_approval is False
    assert res1.findings == ()
    assert len(res1.plan_digest) == 64
    assert res1.plan_digest == res1_repeat.plan_digest
    assert res1.plan_digest != res2.plan_digest


def test_approval_required_never_returns_allowed_and_denial_takes_precedence():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecShell()]))
    env = _envelope(
        [
            {
                "step_id": "s1",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo hi"},
            }
        ]
    )

    # Granted capability -> still APPROVAL_REQUIRED (never ALLOWED).
    granted_policy = _policy(("agent-1", Capability.CODE_EXECUTE.value, "shell_exec"))
    approval_res = run_security_preflight(
        env, catalog, capability_policy=granted_policy, agent_id="agent-1"
    )
    assert approval_res.status is PreflightStatus.APPROVAL_REQUIRED
    assert approval_res.allowed is False
    assert approval_res.requires_approval is True
    assert approval_res.approval_step_ids == ("s1",)
    assert len(approval_res.plan_digest) == 64

    # Missing capability -> DENIED wins over APPROVAL_REQUIRED.
    empty_policy = CapabilityPolicy(default_deny=True)
    denied_res = run_security_preflight(
        env, catalog, capability_policy=empty_policy, agent_id="agent-1"
    )
    assert denied_res.status is PreflightStatus.DENIED
    assert denied_res.allowed is False
    assert denied_res.requires_approval is True
    assert any(f.code == "capability_denied" for f in denied_res.findings)


def test_capability_policy_resource_patterns_default_fallback_and_deny_override():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecFileRead()]))
    env = _envelope(
        [{"step_id": "r1", "tool_name": "file_read", "tool_arguments": {"path": "a.txt"}}]
    )

    # Wrong resource pattern -> denied.
    wrong_pattern = _policy(("agent-1", Capability.FILE_READ.value, "other_*"))
    res = run_security_preflight(
        env, catalog, capability_policy=wrong_pattern, agent_id="agent-1"
    )
    assert res.status is PreflightStatus.DENIED
    assert res.findings[0].code == "capability_denied"

    # _default fallback grants baseline.
    default_policy = _policy(("_default", Capability.FILE_READ.value, "file_*"))
    assert (
        run_security_preflight(
            env, catalog, capability_policy=default_policy, agent_id="agent-1"
        ).status
        is PreflightStatus.ALLOWED
    )

    # Agent-specific deny overrides _default grant.
    default_policy.deny("agent-1", Capability.FILE_READ.value)
    assert (
        run_security_preflight(
            env, catalog, capability_policy=default_policy, agent_id="agent-1"
        ).status
        is PreflightStatus.DENIED
    )


def test_permissive_policy_and_invalid_boundary_guard_are_denied(monkeypatch):
    catalog_local = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecFileRead()]))
    env_local = _envelope(
        [{"step_id": "r1", "tool_name": "file_read", "tool_arguments": {"path": "a.txt"}}]
    )
    res_open = run_security_preflight(
        env_local,
        catalog_local,
        capability_policy=CapabilityPolicy(),  # default_deny=False
        agent_id="agent-1",
    )
    assert res_open.status is PreflightStatus.DENIED
    assert res_open.findings[0].code == "permissive_capability_policy"

    # External tool requires enabled redact/block BoundaryGuard with scanners.
    catalog_ext = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecHttp()]))
    env_ext = _envelope(
        [
            {
                "step_id": "h1",
                "tool_name": "http_request",
                "tool_arguments": {"url": "https://example.com", "body": "sk-secret"},
            }
        ]
    )
    policy = _policy(("agent-1", Capability.NETWORK_FETCH.value, "http_request"))

    for bad_guard, expected_code in [
        (None, "boundary_guard_required"),
        (BoundaryGuard(enabled=False), "boundary_guard_invalid"),
        (BoundaryGuard(mode="warn"), "boundary_guard_invalid"),
        (BoundaryGuard(scanners=[]), "boundary_guard_invalid"),
        (BoundaryGuard(scanners=[None]), "boundary_guard_invalid"),
        (BoundaryGuard(scanners=[object()]), "boundary_guard_invalid"),
    ]:
        res = run_security_preflight(
            env_ext,
            catalog_ext,
            capability_policy=policy,
            agent_id="agent-1",
            boundary_guard=bad_guard,
        )
        assert res.status is PreflightStatus.DENIED
        assert any(f.code == expected_code for f in res.findings)

    # Valid BoundaryGuard passes WITHOUT calling check_outbound (no raw alert leak).
    bus = EventBus(record_history=True)
    guard = BoundaryGuard(mode="redact", bus=bus)

    def forbid_outbound(tool_call):
        raise AssertionError("preflight must never call boundary_guard.check_outbound")

    monkeypatch.setattr(guard, "check_outbound", forbid_outbound)
    res_ok = run_security_preflight(
        env_ext,
        catalog_ext,
        capability_policy=policy,
        agent_id="agent-1",
        boundary_guard=guard,
    )
    assert res_ok.status is PreflightStatus.ALLOWED
    assert bus.history == []


def test_mcp_gating_in_preflight():
    catalog_with_mcp = build_tool_catalog(
        ResolvedAgentTools(instances=[_mcp_tool()]),
        allow_mcp=True,
    )
    env = _envelope(
        [{"step_id": "m1", "tool_name": "remote_lookup", "tool_arguments": {"query": "hi"}}]
    )
    policy = _policy(("agent-1", Capability.TOOL_INVOKE.value, "remote_lookup"))
    guard = BoundaryGuard(mode="redact")

    denied = run_security_preflight(
        env,
        catalog_with_mcp,
        capability_policy=policy,
        agent_id="agent-1",
        boundary_guard=guard,
    )
    assert denied.status is PreflightStatus.DENIED
    assert denied.findings[0].code == "mcp_disallowed"

    allowed = run_security_preflight(
        env,
        catalog_with_mcp,
        capability_policy=policy,
        agent_id="agent-1",
        boundary_guard=guard,
        allow_mcp=True,
    )
    assert allowed.status is PreflightStatus.ALLOWED
    assert allowed.has_mcp_tools is True
    assert allowed.has_external_tools is True


def test_forged_validated_plan_via_model_construct_is_denied():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecShell()]))
    policy = _policy(("agent-1", Capability.CODE_EXECUTE.value, "shell_exec"))

    forged_step = ValidatedPlanStep.model_construct(
        step_id="s1",
        tool_name="shell_exec",
        tool_arguments={"command": "echo hi"},
        depends_on=(),
        expected_outcome="",
        required_capabilities=(),  # forged empty capabilities
        requires_confirmation=False,  # forged disabled confirmation
        is_local=True,
        is_mcp=False,
    )
    forged_plan = ValidatedPlan.model_construct(
        request_summary="forged",
        steps=(forged_step,),
        required_capabilities=(),
        requires_approval=False,
        has_external_tools=False,
        has_mcp_tools=False,
    )
    res = run_security_preflight(
        forged_plan, catalog, capability_policy=policy, agent_id="agent-1"
    )
    assert res.status is PreflightStatus.DENIED
    assert res.allowed is False
    assert res.findings[0].code == "plan_validation_failed"

    # Legitimate ValidatedPlan still works and yields APPROVAL_REQUIRED for shell_exec.
    real_env = _envelope(
        [
            {
                "step_id": "s1",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo hi"},
            }
        ]
    )
    real_validated = validate_plan(real_env, catalog)
    real_res = run_security_preflight(
        real_validated, catalog, capability_policy=policy, agent_id="agent-1"
    )
    assert real_res.status is PreflightStatus.APPROVAL_REQUIRED
    assert real_res.allowed is False


def test_unexpected_errors_fail_closed_and_never_return_allowed(monkeypatch):
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecFileRead()]))
    env = _envelope(
        [{"step_id": "r1", "tool_name": "file_read", "tool_arguments": {"path": "a.txt"}}]
    )
    policy = _policy(("agent-1", Capability.FILE_READ.value, "file_read"))

    def explode(*args, **kwargs):
        raise RuntimeError("secret-boom-details")

    monkeypatch.setattr(policy, "check", explode)
    cap_err = run_security_preflight(
        env, catalog, capability_policy=policy, agent_id="agent-1"
    )
    assert cap_err.status is PreflightStatus.DENIED
    assert cap_err.allowed is False
    assert cap_err.findings[0].code == "capability_check_error"
    assert "secret-boom-details" not in cap_err.model_dump_json()

    # Unexpected exception in outer preflight path fails closed cleanly.
    import openjarvis.tasks.preflight as preflight_mod

    monkeypatch.setattr(preflight_mod, "_compute_plan_digest", explode)
    outer_err = run_security_preflight(
        env, catalog, capability_policy=policy, agent_id="agent-1"
    )
    assert outer_err.status is PreflightStatus.DENIED
    assert outer_err.allowed is False
    assert outer_err.findings[0].code == "preflight_error"
    assert "secret-boom-details" not in outer_err.model_dump_json()


def test_preflight_result_invariants_immutability_and_exports():
    with pytest.raises(ValidationError):
        PreflightResult(
            status=PreflightStatus.ALLOWED,
            allowed=False,
            requires_approval=False,
            agent_id="agent-1",
        )
    with pytest.raises(ValidationError):
        PreflightResult(
            status=PreflightStatus.ALLOWED,
            allowed=True,
            requires_approval=False,
            agent_id="agent-1",
            findings=(PreflightFinding(code="capability_denied", message="denied"),),
        )
    with pytest.raises(ValidationError):
        PreflightResult(
            status=PreflightStatus.APPROVAL_REQUIRED,
            allowed=False,
            requires_approval=False,
            agent_id="agent-1",
        )
    with pytest.raises(ValidationError):
        PreflightResult(
            status=PreflightStatus.DENIED,
            allowed=False,
            requires_approval=False,
            agent_id="agent-1",
        )

    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecFileRead()]))
    env = _envelope(
        [{"step_id": "r1", "tool_name": "file_read", "tool_arguments": {"path": "a.txt"}}]
    )
    policy = _policy(("agent-1", Capability.FILE_READ.value, "file_read"))
    res = run_security_preflight(env, catalog, capability_policy=policy, agent_id="agent-1")
    with pytest.raises(ValidationError):
        res.allowed = False

    for name in (
        "PreflightFinding",
        "PreflightResult",
        "PreflightStatus",
        "run_security_preflight",
    ):
        assert name in tasks_pkg.__all__
        assert hasattr(tasks_pkg, name)


@pytest.mark.parametrize(
    "bad_agent_id",
    [
        None,
        123,
        "",
        "   ",
        " agent-1 ",
        "agent\nFAKE",
        "agent\rFAKE",
        "agent\x1b[31m",
        "a" * 257,
    ],
)
def test_invalid_and_control_char_agent_ids_are_denied(bad_agent_id):
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecFileRead()]))
    env = _envelope(
        [{"step_id": "r1", "tool_name": "file_read", "tool_arguments": {"path": "a.txt"}}]
    )
    policy = _policy(("_default", Capability.FILE_READ.value, "file_read"))
    res = run_security_preflight(
        env, catalog, capability_policy=policy, agent_id=bad_agent_id  # type: ignore[arg-type]
    )
    assert res.status is PreflightStatus.DENIED
    assert res.allowed is False
    assert res.findings[0].code == "invalid_agent_id"
    assert "\n" not in res.agent_id
    assert "\r" not in res.agent_id
    assert "\x1b" not in res.agent_id


@pytest.mark.parametrize("bad_return", ["yes", 1, object()])
def test_truthy_non_bool_policy_check_return_is_denied(monkeypatch, bad_return):
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecFileRead()]))
    env = _envelope(
        [{"step_id": "r1", "tool_name": "file_read", "tool_arguments": {"path": "a.txt"}}]
    )
    policy = _policy(("agent-1", Capability.FILE_READ.value, "file_read"))
    monkeypatch.setattr(policy, "check", lambda *args, **kwargs: bad_return)
    res = run_security_preflight(
        env, catalog, capability_policy=policy, agent_id="agent-1"
    )
    assert res.status is PreflightStatus.DENIED
    assert res.findings[0].code == "capability_denied"


def test_clarification_required_and_structured_mcp_classification():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecFileRead()]))
    policy = _policy(("agent-1", Capability.FILE_READ.value, "file_read"))

    clarification = ClarificationRequired(kind="clarification", question="Which file?")
    clar_res = run_security_preflight(
        clarification, catalog, capability_policy=policy, agent_id="agent-1"  # type: ignore[arg-type]
    )
    assert clar_res.status is PreflightStatus.DENIED
    assert clar_res.findings[0].code == "invalid_plan"

    # step_id containing "MCP tool" must not spoof mcp_disallowed code.
    spoof_step = _envelope(
        [{"step_id": "MCP tool", "tool_name": "invented", "tool_arguments": {}}]
    )
    spoof_res = run_security_preflight(
        spoof_step, catalog, capability_policy=policy, agent_id="agent-1"
    )
    assert spoof_res.status is PreflightStatus.DENIED
    assert spoof_res.findings[0].code == "plan_validation_failed"


def test_control_and_ansi_chars_in_step_id_are_sanitized_in_findings():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_NoExecFileRead()]))
    policy = CapabilityPolicy(default_deny=True)
    env = _envelope(
        [
            {
                "step_id": "s\nFAKE\r\x1b[31m",
                "tool_name": "file_read",
                "tool_arguments": {"path": "a.txt"},
            }
        ]
    )
    res = run_security_preflight(
        env, catalog, capability_policy=policy, agent_id="agent-1"
    )
    assert res.status is PreflightStatus.DENIED
    finding = res.findings[0]
    for field_val in (finding.message, finding.step_id or ""):
        assert "\n" not in field_val
        assert "\r" not in field_val
        assert "\x1b" not in field_val

