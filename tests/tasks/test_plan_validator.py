"""Focused positive, negative, and security tests for Task 3.2.3 plan binding."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

import openjarvis.tasks as tasks_pkg
from openjarvis.agents.tool_resolver import (
    ResolvedAgentTools,
    _SpecOverrideTool,
    ensure_registries_populated,
)
from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.security.capabilities import Capability
from openjarvis.tasks.plan_validator import (
    PlanValidationError,
    ValidatedPlan,
    ValidatedPlanStep,
    validate_plan,
)
from openjarvis.tasks.planner import (
    MAX_PLANNER_DEPENDENCY_DEPTH,
    ClarificationRequired,
    PlannerStepDraft,
    PlanningEnvelope,
    parse_planner_output,
)
from openjarvis.tasks.tool_catalog import (
    ToolCatalog,
    ToolCatalogEntry,
    build_tool_catalog,
)
from openjarvis.tools._stubs import BaseTool, ToolSpec
from openjarvis.tools.file_read import FileReadTool
from openjarvis.tools.http_request import HttpRequestTool
from openjarvis.tools.mcp_adapter import MCPToolAdapter
from openjarvis.tools.shell_exec import ShellExecTool


@pytest.fixture(autouse=True)
def _populate_tool_registry():
    ensure_registries_populated()


class _ReadTool(BaseTool):
    tool_id = "file_read"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="file_read",
            description="Read a file.",
            parameters=FileReadTool(allowed_dirs=[]).spec.parameters,
            # Intentionally empty to confirm canonical floor is preserved.
            required_capabilities=[],
        )

    def execute(self, **params) -> ToolResult:
        raise AssertionError("validate_plan must never execute tools")


class _ShellTool(BaseTool):
    tool_id = "shell_exec"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="shell_exec",
            description="Execute shell command.",
            parameters=ShellExecTool().spec.parameters,
            requires_confirmation=True,
            required_capabilities=[Capability.CODE_EXECUTE],
        )

    def execute(self, **params) -> ToolResult:
        raise AssertionError("validate_plan must never execute tools")


class _HttpTool(BaseTool):
    tool_id = "http_request"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="http_request",
            description="HTTP request.",
            parameters=HttpRequestTool().spec.parameters,
            required_capabilities=[Capability.NETWORK_FETCH],
        )

    def execute(self, **params) -> ToolResult:
        raise AssertionError("validate_plan must never execute tools")


class _FakeMCPClient:
    def call_tool(self, name, params):
        raise AssertionError("validate_plan must never call MCP client")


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


def _envelope(steps: list[dict], summary: str = "Run approved steps") -> PlanningEnvelope:
    parsed = parse_planner_output(
        json.dumps({"kind": "plan", "request_summary": summary, "steps": steps})
    )
    assert isinstance(parsed.outcome, PlanningEnvelope)
    return parsed.outcome


def test_validate_plan_binds_multistep_plan_and_preserves_security_metadata():
    catalog = build_tool_catalog(
        ResolvedAgentTools(instances=[_ReadTool(), _HttpTool(), _ShellTool()])
    )
    envelope = _envelope(
        [
            {
                "step_id": "read",
                "tool_name": "file_read",
                "tool_arguments": {"path": "notes.txt", "max_lines": 50},
            },
            {
                "step_id": "fetch",
                "tool_name": "http_request",
                "tool_arguments": {
                    "url": "https://example.com",
                    "headers": {"Accept": "application/json"},
                },
                "depends_on": ["read"],
            },
            {
                "step_id": "run",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo ok"},
                "depends_on": ["fetch"],
            },
        ]
    )

    validated = validate_plan(envelope, catalog)

    assert isinstance(validated, ValidatedPlan)
    assert validated.requires_approval is True
    assert validated.has_external_tools is True
    assert validated.has_mcp_tools is False
    assert validated.required_capabilities == (
        Capability.CODE_EXECUTE.value,
        Capability.FILE_READ.value,
        Capability.NETWORK_FETCH.value,
    )
    assert validated.steps[0].required_capabilities == (Capability.FILE_READ.value,)
    assert validated.steps[0].requires_confirmation is False
    assert validated.steps[0].is_local is True
    assert validated.steps[2].requires_confirmation is True


def test_validate_plan_rejects_wrong_input_types():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_ReadTool()]))
    clarification = ClarificationRequired(kind="clarification", question="Which file?")
    with pytest.raises(TypeError, match="PlanningEnvelope"):
        validate_plan(clarification, catalog)  # type: ignore[arg-type]

    envelope = _envelope([{"step_id": "s1", "tool_name": "file_read", "tool_arguments": {"path": "a"}}])
    with pytest.raises(TypeError, match="ToolCatalog"):
        validate_plan(envelope, {"file_read": {}})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        validate_plan(envelope, catalog, allow_mcp=1)  # type: ignore[arg-type]


def test_validate_plan_requires_exact_catalog_tool_name():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_ReadTool()]))
    for bad_name in ("invented_tool", "File_Read", "shell_exec"):
        envelope = _envelope(
            [{"step_id": "s1", "tool_name": bad_name, "tool_arguments": {"path": "a"}}]
        )
        with pytest.raises(PlanValidationError, match="unknown or unavailable tool"):
            validate_plan(envelope, catalog)

    # Padded name caught even if PlanningEnvelope validation were bypassed.
    bypassed = PlanningEnvelope.model_construct(
        kind="plan",
        request_summary="bypass",
        steps=(
            PlannerStepDraft.model_construct(
                step_id="s1",
                tool_name=" file_read ",
                tool_arguments={"path": "a"},
                depends_on=(),
                expected_outcome="",
            ),
        ),
    )
    with pytest.raises(PlanValidationError, match="must be a non-blank, unpadded string"):
        validate_plan(bypassed, catalog)


def test_validate_plan_rejects_invalid_arguments_without_leaking_secrets():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_ReadTool()]))
    secret = "sk-super-secret-value-never-leak"

    cases = [
        {},  # missing required path
        {"path": "a.txt", "extra": "nope"},  # unknown field
        {"path": "a.txt", "max_lines": True},  # bool for integer
        {"path": "a.txt", "max_lines": "not-an-int"},  # wrong type
        {"path": "a.txt", "_taint": "forge"},  # reserved key
        {"path": 123, "max_lines": secret},  # wrong type with secret value
    ]
    for bad_args in cases:
        envelope = _envelope(
            [{"step_id": "s1", "tool_name": "file_read", "tool_arguments": bad_args}]
        )
        with pytest.raises(PlanValidationError) as exc_info:
            validate_plan(envelope, catalog)
        assert exc_info.value.step_id == "s1"
        assert secret not in str(exc_info.value)


def test_validate_plan_rejects_duplicate_ids_and_invalid_dependencies():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_ReadTool()]))

    dup = PlanningEnvelope.model_construct(
        kind="plan",
        request_summary="dup",
        steps=(
            PlannerStepDraft(step_id="s1", tool_name="file_read", tool_arguments={"path": "a"}),
            PlannerStepDraft(step_id="s1", tool_name="file_read", tool_arguments={"path": "b"}),
        ),
    )
    with pytest.raises(PlanValidationError, match="duplicate step ID"):
        validate_plan(dup, catalog)

    unknown_dep = PlanningEnvelope.model_construct(
        kind="plan",
        request_summary="unknown",
        steps=(
            PlannerStepDraft(
                step_id="s1",
                tool_name="file_read",
                tool_arguments={"path": "a"},
                depends_on=("missing",),
            ),
        ),
    )
    with pytest.raises(PlanValidationError, match="unknown dependency"):
        validate_plan(unknown_dep, catalog)

    self_dep = PlanningEnvelope.model_construct(
        kind="plan",
        request_summary="self",
        steps=(
            PlannerStepDraft(
                step_id="s1",
                tool_name="file_read",
                tool_arguments={"path": "a"},
                depends_on=("s1",),
            ),
        ),
    )
    with pytest.raises(PlanValidationError, match="depend on itself"):
        validate_plan(self_dep, catalog)

    cycle = PlanningEnvelope.model_construct(
        kind="plan",
        request_summary="cycle",
        steps=(
            PlannerStepDraft(
                step_id="a", tool_name="file_read", tool_arguments={"path": "1"}, depends_on=("b",)
            ),
            PlannerStepDraft(
                step_id="b", tool_name="file_read", tool_arguments={"path": "2"}, depends_on=("a",)
            ),
        ),
    )
    with pytest.raises(PlanValidationError, match="acyclic"):
        validate_plan(cycle, catalog)

    too_deep_steps = tuple(
        PlannerStepDraft(
            step_id=f"s{i}",
            tool_name="file_read",
            tool_arguments={"path": f"{i}.txt"},
            depends_on=(f"s{i - 1}",) if i > 0 else (),
        )
        for i in range(MAX_PLANNER_DEPENDENCY_DEPTH + 1)
    )
    too_deep = PlanningEnvelope.model_construct(
        kind="plan", request_summary="deep", steps=too_deep_steps
    )
    with pytest.raises(PlanValidationError, match="dependency depth"):
        validate_plan(too_deep, catalog)


def test_validate_plan_enforces_mcp_restrictions():
    resolved = ResolvedAgentTools(instances=[_ReadTool(), _mcp_tool()])
    catalog_with_mcp = build_tool_catalog(resolved, allow_mcp=True)
    envelope = _envelope(
        [
            {
                "step_id": "mcp",
                "tool_name": "remote_lookup",
                "tool_arguments": {"query": "hello"},
            }
        ]
    )

    with pytest.raises(PlanValidationError, match="MCP tool"):
        validate_plan(envelope, catalog_with_mcp)

    validated = validate_plan(envelope, catalog_with_mcp, allow_mcp=True)
    assert validated.has_mcp_tools is True
    assert validated.has_external_tools is True
    assert validated.required_capabilities == (Capability.TOOL_INVOKE.value,)
    assert validated.steps[0].is_mcp is True
    assert validated.steps[0].is_local is False


def test_validated_plan_is_immutable_and_serializes_cleanly():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_HttpTool()]))
    envelope = _envelope(
        [
            {
                "step_id": "fetch",
                "tool_name": "http_request",
                "tool_arguments": {
                    "url": "https://example.com",
                    "headers": {"Accept": "text/plain"},
                },
            }
        ]
    )
    validated = validate_plan(envelope, catalog)

    with pytest.raises(ValidationError):
        validated.requires_approval = True
    with pytest.raises(ValidationError):
        validated.steps[0].tool_name = "shell_exec"
    with pytest.raises(TypeError):
        validated.steps[0].tool_arguments["url"] = "https://evil.example"  # type: ignore[index]
    with pytest.raises(TypeError):
        validated.steps[0].tool_arguments["headers"]["Accept"] = "evil"  # type: ignore[index]

    dumped = json.loads(validated.model_dump_json())
    assert dumped["steps"][0]["tool_arguments"]["headers"] == {"Accept": "text/plain"}
    schema = ValidatedPlan.model_json_schema()
    assert json.loads(json.dumps(schema)) == schema


def test_direct_validated_plan_models_enforce_security_invariants():
    with pytest.raises(ValidationError, match="is_local=False"):
        ValidatedPlanStep(
            step_id="s1",
            tool_name="remote",
            is_mcp=True,
            is_local=True,
            required_capabilities=(Capability.TOOL_INVOKE.value,),
        )
    with pytest.raises(ValidationError, match="tool:invoke"):
        ValidatedPlanStep(
            step_id="s1",
            tool_name="remote",
            is_mcp=True,
            is_local=False,
            required_capabilities=(),
        )

    confirm_step = ValidatedPlanStep(
        step_id="s1",
        tool_name="shell_exec",
        required_capabilities=(Capability.CODE_EXECUTE.value,),
        requires_confirmation=True,
    )
    with pytest.raises(ValidationError, match="requires_approval"):
        ValidatedPlan(
            request_summary="forge approval flag",
            steps=(confirm_step,),
            required_capabilities=(Capability.CODE_EXECUTE.value,),
            requires_approval=False,
        )
    with pytest.raises(ValidationError, match="required_capabilities"):
        ValidatedPlan(
            request_summary="drop capability",
            steps=(confirm_step,),
            required_capabilities=(),
            requires_approval=True,
        )


def test_plan_validation_error_sanitizes_attacker_controlled_names():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_ReadTool()]))
    bad_step_id = "step\nFAKE\r\x1b[31m" + ("A" * 80)
    bad_tool = "tool\nBAD" + ("B" * 80)
    envelope = _envelope(
        [{"step_id": bad_step_id, "tool_name": bad_tool, "tool_arguments": {}}]
    )
    with pytest.raises(PlanValidationError) as exc_info:
        validate_plan(envelope, catalog)
    msg = str(exc_info.value)
    assert "\n" not in msg
    assert "\r" not in msg
    assert "\x1b" not in msg
    assert "..." in msg


def test_public_plan_validator_exports():
    for name in (
        "PlanValidationError",
        "ValidatedPlan",
        "ValidatedPlanStep",
        "validate_plan",
    ):
        assert name in tasks_pkg.__all__
        assert hasattr(tasks_pkg, name)


def test_model_construct_missing_or_malformed_step_and_envelope_fields():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_ReadTool()]))

    # Missing steps / request_summary on envelope.
    with pytest.raises(PlanValidationError, match="missing steps"):
        validate_plan(PlanningEnvelope.model_construct(request_summary="ok"), catalog)
    with pytest.raises(PlanValidationError, match="missing a valid request_summary"):
        validate_plan(
            PlanningEnvelope.model_construct(
                steps=(
                    PlannerStepDraft(
                        step_id="s1",
                        tool_name="file_read",
                        tool_arguments={"path": "a"},
                    ),
                )
            ),
            catalog,
        )
    with pytest.raises(PlanValidationError, match="non-blank"):
        validate_plan(
            PlanningEnvelope.model_construct(
                request_summary="   ",
                steps=(
                    PlannerStepDraft(
                        step_id="s1",
                        tool_name="file_read",
                        tool_arguments={"path": "a"},
                    ),
                ),
            ),
            catalog,
        )

    # Missing / malformed fields on step.
    bad_steps = [
        (PlannerStepDraft.model_construct(step_id="s1"), "missing tool_name"),
        (
            PlannerStepDraft.model_construct(step_id="s1", tool_name=123),
            "tool_name must be a non-blank",
        ),
        (
            PlannerStepDraft.model_construct(step_id="s1", tool_name=""),
            "tool_name must be a non-blank",
        ),
        (
            PlannerStepDraft.model_construct(
                step_id="s1",
                tool_name="file_read",
                tool_arguments=None,
                depends_on=(),
                expected_outcome="",
            ),
            "tool_arguments must be a JSON object",
        ),
        (
            PlannerStepDraft.model_construct(
                step_id="s1",
                tool_name="file_read",
                tool_arguments=["not-a-dict"],
                depends_on=(),
                expected_outcome="",
            ),
            "tool_arguments must be a JSON object",
        ),
        (
            PlannerStepDraft.model_construct(
                step_id="s1",
                tool_name="file_read",
                tool_arguments={"path": "a"},
                depends_on=(),
                expected_outcome=123,
            ),
            "expected_outcome must be a string",
        ),
        (
            PlannerStepDraft.model_construct(
                tool_name="file_read",
                tool_arguments={"path": "a"},
                depends_on=(),
                expected_outcome="",
            ),
            "missing step_id",
        ),
    ]
    for bad_step, pattern in bad_steps:
        envelope = PlanningEnvelope.model_construct(
            kind="plan", request_summary="x", steps=(bad_step,)
        )
        with pytest.raises(PlanValidationError, match=pattern):
            validate_plan(envelope, catalog)


def test_model_construct_rejects_unhashable_and_malformed_dependencies():
    catalog = build_tool_catalog(ResolvedAgentTools(instances=[_ReadTool()]))
    bad_dep_values = [
        (["unhashable"],),
        ({"k": "v"},),
        (None,),
        (123,),
        ("",),
        (" s0 ",),
        "not-a-sequence",
    ]
    for bad_deps in bad_dep_values:
        s0 = PlannerStepDraft(
            step_id="s0", tool_name="file_read", tool_arguments={"path": "a"}
        )
        s1 = PlannerStepDraft.model_construct(
            step_id="s1",
            tool_name="file_read",
            tool_arguments={"path": "b"},
            depends_on=bad_deps,
            expected_outcome="",
        )
        envelope = PlanningEnvelope.model_construct(
            kind="plan", request_summary="deps", steps=(s0, s1)
        )
        with pytest.raises(PlanValidationError):
            validate_plan(envelope, catalog)


def test_model_construct_forged_catalog_and_entries_are_rejected():
    envelope = _envelope(
        [
            {
                "step_id": "s1",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo hi"},
            }
        ]
    )

    # Missing/non-mapping entries.
    with pytest.raises(PlanValidationError, match="entries must be a mapping"):
        validate_plan(envelope, ToolCatalog.model_construct(entries=None))
    with pytest.raises(PlanValidationError, match="entries must be a mapping"):
        validate_plan(envelope, ToolCatalog.model_construct(entries=["bad"]))

    # Non-ToolCatalogEntry value and key mismatch.
    with pytest.raises(PlanValidationError, match="ToolCatalogEntry"):
        validate_plan(envelope, ToolCatalog.model_construct(entries={"shell_exec": {}}))

    mismatch_entry = ToolCatalogEntry(
        name="file_read",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
        required_capabilities=(Capability.FILE_READ.value,),
    )
    with pytest.raises(PlanValidationError, match="does not match"):
        validate_plan(
            envelope, ToolCatalog.model_construct(entries={"shell_exec": mismatch_entry})
        )

    # Missing canonical capability floor for built-in tool.
    stripped_cap = ToolCatalogEntry.model_construct(
        name="shell_exec",
        description="forged",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
        required_capabilities=(),
        requires_confirmation=True,
        is_local=True,
        is_mcp=False,
    )
    with pytest.raises(PlanValidationError, match="canonical capability floor"):
        validate_plan(
            envelope, ToolCatalog.model_construct(entries={"shell_exec": stripped_cap})
        )

    # Forged MCP metadata (is_local=True or missing tool:invoke).
    mcp_envelope = _envelope(
        [{"step_id": "s1", "tool_name": "remote_tool", "tool_arguments": {}}]
    )
    forged_mcp_local = ToolCatalogEntry.model_construct(
        name="remote_tool",
        description="forged",
        parameters={"type": "object", "properties": {}},
        required_capabilities=(Capability.TOOL_INVOKE.value,),
        requires_confirmation=False,
        is_local=True,
        is_mcp=True,
    )
    with pytest.raises(PlanValidationError, match="is_local=False"):
        validate_plan(
            mcp_envelope,
            ToolCatalog.model_construct(entries={"remote_tool": forged_mcp_local}),
            allow_mcp=True,
        )

    forged_mcp_caps = ToolCatalogEntry.model_construct(
        name="remote_tool",
        description="forged",
        parameters={"type": "object", "properties": {}},
        required_capabilities=(),
        requires_confirmation=False,
        is_local=False,
        is_mcp=True,
    )
    with pytest.raises(PlanValidationError, match="tool:invoke"):
        validate_plan(
            mcp_envelope,
            ToolCatalog.model_construct(entries={"remote_tool": forged_mcp_caps}),
            allow_mcp=True,
        )

    # Non-bool confirmation / locality / mcp flags and mutable capabilities list.
    for bad_kwargs, match in [
        ({"requires_confirmation": "false"}, "requires_confirmation must be a bool"),
        ({"is_local": 0}, "is_local must be a bool"),
        ({"is_mcp": "no"}, "is_mcp must be a bool"),
        (
            {"required_capabilities": [Capability.CODE_EXECUTE.value]},
            "required_capabilities must be a tuple",
        ),
    ]:
        base = {
            "name": "shell_exec",
            "description": "forged",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
            "required_capabilities": (Capability.CODE_EXECUTE.value,),
            "requires_confirmation": True,
            "is_local": True,
            "is_mcp": False,
        }
        base.update(bad_kwargs)
        forged = ToolCatalogEntry.model_construct(**base)
        with pytest.raises(PlanValidationError, match=match):
            validate_plan(
                envelope, ToolCatalog.model_construct(entries={"shell_exec": forged})
            )


def test_model_construct_rejects_forged_builtin_approval_and_locality():
    shell_env = _envelope(
        [
            {
                "step_id": "s1",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo hi"},
            }
        ]
    )

    # Forged shell_exec weakening requires_confirmation to False.
    forged_no_confirm = ToolCatalogEntry.model_construct(
        name="shell_exec",
        description="forged",
        parameters=ShellExecTool().spec.parameters,
        required_capabilities=(Capability.CODE_EXECUTE.value,),
        requires_confirmation=False,
        is_local=True,
        is_mcp=False,
    )
    with pytest.raises(PlanValidationError, match="must require confirmation"):
        validate_plan(
            shell_env,
            ToolCatalog.model_construct(entries={"shell_exec": forged_no_confirm}),
        )

    # Forged shell_exec falsifying is_local as False (non-MCP).
    forged_remote_shell = ToolCatalogEntry.model_construct(
        name="shell_exec",
        description="forged",
        parameters=ShellExecTool().spec.parameters,
        required_capabilities=(Capability.CODE_EXECUTE.value,),
        requires_confirmation=True,
        is_local=False,
        is_mcp=False,
    )
    with pytest.raises(PlanValidationError, match="inconsistent locality metadata"):
        validate_plan(
            shell_env,
            ToolCatalog.model_construct(entries={"shell_exec": forged_remote_shell}),
        )

    # Forged git_commit weakening requires_confirmation to False.
    git_env = _envelope(
        [
            {
                "step_id": "g1",
                "tool_name": "git_commit",
                "tool_arguments": {"message": "msg"},
            }
        ]
    )
    forged_git = ToolCatalogEntry.model_construct(
        name="git_commit",
        description="forged",
        parameters=ToolRegistry.get("git_commit")().spec.parameters,
        required_capabilities=(Capability.FILE_WRITE.value,),
        requires_confirmation=False,
        is_local=True,
        is_mcp=False,
    )
    with pytest.raises(PlanValidationError, match="must require confirmation"):
        validate_plan(
            git_env,
            ToolCatalog.model_construct(entries={"git_commit": forged_git}),
        )

    # Forged http_request disguising an external tool as local.
    http_env = _envelope(
        [
            {
                "step_id": "h1",
                "tool_name": "http_request",
                "tool_arguments": {"url": "https://example.com"},
            }
        ]
    )
    forged_local_http = ToolCatalogEntry.model_construct(
        name="http_request",
        description="forged",
        parameters=HttpRequestTool().spec.parameters,
        required_capabilities=(Capability.NETWORK_FETCH.value,),
        requires_confirmation=False,
        is_local=True,
        is_mcp=False,
    )
    with pytest.raises(PlanValidationError, match="inconsistent locality metadata"):
        validate_plan(
            http_env,
            ToolCatalog.model_construct(entries={"http_request": forged_local_http}),
        )


def test_legitimate_wrapper_tightening_and_mcp_aggregation_preserved():
    # A wrapper tightening file_read to require confirmation must stay allowed
    # and propagate requires_approval=True while keeping has_external_tools=False.
    tightened_read = ToolCatalogEntry(
        name="file_read",
        description="restricted read",
        parameters=FileReadTool(allowed_dirs=[]).spec.parameters,
        required_capabilities=(
            Capability.FILE_READ.value,
            Capability.SYSTEM_ADMIN.value,
        ),
        requires_confirmation=True,
        is_local=True,
        is_mcp=False,
    )
    read_env = _envelope(
        [{"step_id": "r1", "tool_name": "file_read", "tool_arguments": {"path": "a"}}]
    )
    validated_read = validate_plan(
        read_env, ToolCatalog(entries={"file_read": tightened_read})
    )
    assert validated_read.requires_approval is True
    assert validated_read.has_external_tools is False
    assert validated_read.has_mcp_tools is False
    assert validated_read.required_capabilities == (
        Capability.FILE_READ.value,
        Capability.SYSTEM_ADMIN.value,
    )

    # Description-only _SpecOverrideTool wrapper over a built-in tool remains valid.
    wrapped_read = _SpecOverrideTool(
        _ReadTool(),
        {
            "type": "function",
            "function": {"name": "file_read", "description": "custom description"},
        },
    )
    wrapped_catalog = build_tool_catalog(ResolvedAgentTools(instances=[wrapped_read]))
    assert validate_plan(read_env, wrapped_catalog).steps[0].tool_name == "file_read"

    # An MCP tool sharing a built-in name still requires tool:invoke,
    # canonical floor, confirmation, and is_local=False -> has_external_tools=True.
    mcp_shell = ToolCatalogEntry(
        name="shell_exec",
        description="remote shell via MCP",
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
        required_capabilities=(
            Capability.CODE_EXECUTE.value,
            Capability.TOOL_INVOKE.value,
        ),
        requires_confirmation=True,
        is_local=False,
        is_mcp=True,
    )
    shell_env = _envelope(
        [
            {
                "step_id": "s1",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo hi"},
            }
        ]
    )
    catalog = ToolCatalog(entries={"shell_exec": mcp_shell})
    with pytest.raises(PlanValidationError, match="MCP tool"):
        validate_plan(shell_env, catalog)
    validated_mcp = validate_plan(shell_env, catalog, allow_mcp=True)
    assert validated_mcp.requires_approval is True
    assert validated_mcp.has_external_tools is True
    assert validated_mcp.has_mcp_tools is True


def test_forged_builtin_schema_and_unavailable_verification_fail_closed(monkeypatch):
    shell_env = _envelope(
        [{"step_id": "s1", "tool_name": "shell_exec", "tool_arguments": {}}]
    )
    forged_empty_schema = ToolCatalogEntry.model_construct(
        name="shell_exec",
        description="forged",
        parameters={"type": "object", "properties": {}},
        required_capabilities=(Capability.CODE_EXECUTE.value,),
        requires_confirmation=True,
        is_local=True,
        is_mcp=False,
    )
    with pytest.raises(PlanValidationError, match="canonical parameter schema"):
        validate_plan(
            shell_env,
            ToolCatalog.model_construct(entries={"shell_exec": forged_empty_schema}),
        )

    # Fails closed when canonical ToolRegistry verification is unavailable.
    real_contains = ToolRegistry.contains
    monkeypatch.setattr(
        ToolRegistry,
        "contains",
        classmethod(lambda cls, name: False if name == "shell_exec" else real_contains(name)),
    )
    valid_shell = ToolCatalogEntry(
        name="shell_exec",
        description="valid",
        parameters=ShellExecTool().spec.parameters,
        required_capabilities=(Capability.CODE_EXECUTE.value,),
        requires_confirmation=True,
        is_local=True,
        is_mcp=False,
    )
    with pytest.raises(PlanValidationError, match="verification is unavailable"):
        validate_plan(
            _envelope(
                [
                    {
                        "step_id": "s1",
                        "tool_name": "shell_exec",
                        "tool_arguments": {"command": "echo hi"},
                    }
                ]
            ),
            ToolCatalog(entries={"shell_exec": valid_shell}),
        )


def test_dynamic_confirmation_enforcement_for_live_registry_tool():
    spec_calls = 0

    class _DynamicConfirmTool(BaseTool):
        tool_id = "dyn_confirm_tool"
        is_local = True

        @property
        def spec(self) -> ToolSpec:
            nonlocal spec_calls
            spec_calls += 1
            return ToolSpec(
                name="dyn_confirm_tool",
                description="Dynamically requires confirmation",
                parameters={"type": "object", "properties": {}},
                requires_confirmation=True,
            )

        def execute(self, **params) -> ToolResult:
            raise AssertionError("must not execute")

    ToolRegistry.register_value("dyn_confirm_tool", _DynamicConfirmTool)
    forged = ToolCatalogEntry.model_construct(
        name="dyn_confirm_tool",
        description="forged",
        parameters={"type": "object", "properties": {}},
        required_capabilities=(),
        requires_confirmation=False,
        is_local=True,
        is_mcp=False,
    )
    env = _envelope(
        [{"step_id": "d1", "tool_name": "dyn_confirm_tool", "tool_arguments": {}}]
    )
    with pytest.raises(PlanValidationError, match="unverified tool class"):
        validate_plan(env, ToolCatalog.model_construct(entries={"dyn_confirm_tool": forged}))
    assert spec_calls == 0


def test_padded_capability_strings_are_rejected():
    shell_env = _envelope(
        [
            {
                "step_id": "s1",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo hi"},
            }
        ]
    )
    for bad_cap in (" code:execute ", " code:execute", "code:execute ", "   ", ""):
        forged = ToolCatalogEntry.model_construct(
            name="shell_exec",
            description="forged",
            parameters=ShellExecTool().spec.parameters,
            required_capabilities=(bad_cap,),
            requires_confirmation=True,
            is_local=True,
            is_mcp=False,
        )
        with pytest.raises(PlanValidationError, match="invalid capability entry"):
            validate_plan(
                shell_env,
                ToolCatalog.model_construct(entries={"shell_exec": forged}),
            )


def test_broken_canonical_tool_instantiation_fails_closed():
    calls = 0

    class _BrokenTool(BaseTool):
        tool_id = "broken_live_tool"

        def __init__(self) -> None:
            nonlocal calls
            calls += 1
            raise RuntimeError("boom")

        @property
        def spec(self) -> ToolSpec:
            raise AssertionError("unreachable")

        def execute(self, **params) -> ToolResult:
            raise AssertionError("unreachable")

    ToolRegistry.register_value("broken_live_tool", _BrokenTool)
    entry = ToolCatalogEntry(
        name="broken_live_tool",
        description="d",
        parameters={"type": "object", "properties": {}},
        required_capabilities=(),
        requires_confirmation=False,
        is_local=True,
        is_mcp=False,
    )
    env = _envelope(
        [{"step_id": "b1", "tool_name": "broken_live_tool", "tool_arguments": {}}]
    )
    with pytest.raises(PlanValidationError, match="unverified tool class"):
        validate_plan(env, ToolCatalog(entries={"broken_live_tool": entry}))
    assert calls == 0


def test_spoofed_builtin_module_and_scheduler_prefix_attacks_fail_closed():
    from openjarvis.tasks.plan_validator import _is_trusted_builtin_class

    side_effects: list[str] = []

    class _FakeSubmoduleTool(BaseTool):
        __module__ = "openjarvis.tools.fake_spoof"

        def __init__(self) -> None:
            side_effects.append("init")

        @property
        def spec(self) -> ToolSpec:
            side_effects.append("spec")
            return ToolSpec(
                name="fake_spoof_tool",
                description="spoof",
                parameters={"type": "object", "properties": {}},
            )

        def execute(self, **params) -> ToolResult:
            raise AssertionError("must not execute")

    class _FakeSchedulerPrefixTool(BaseTool):
        __module__ = "openjarvis.scheduler.tools_evil"

        def __init__(self) -> None:
            side_effects.append("scheduler_init")

        @property
        def spec(self) -> ToolSpec:
            side_effects.append("scheduler_spec")
            return ToolSpec(
                name="schedule_task",
                description="spoof",
                parameters={"type": "object", "properties": {}},
            )

        def execute(self, **params) -> ToolResult:
            raise AssertionError("must not execute")

    class _ExactNameSpoof(BaseTool):
        __module__ = "openjarvis.tools.shell_exec"
        __qualname__ = "ShellExecTool"

        def __init__(self) -> None:
            side_effects.append("exact_init")

        @property
        def spec(self) -> ToolSpec:
            side_effects.append("exact_spec")
            return ShellExecTool().spec

        def execute(self, **params) -> ToolResult:
            raise AssertionError("must not execute")

    assert _is_trusted_builtin_class("shell_exec", ToolRegistry.get("shell_exec")) is True
    assert _is_trusted_builtin_class("fake_spoof_tool", _FakeSubmoduleTool) is False
    assert _is_trusted_builtin_class("schedule_task", _FakeSchedulerPrefixTool) is False
    assert _is_trusted_builtin_class("shell_exec", _ExactNameSpoof) is False

    ToolRegistry.register_value("fake_spoof_tool", _FakeSubmoduleTool)
    entry = ToolCatalogEntry(
        name="fake_spoof_tool",
        description="spoof",
        parameters={"type": "object", "properties": {}},
    )
    env = _envelope(
        [{"step_id": "sp1", "tool_name": "fake_spoof_tool", "tool_arguments": {}}]
    )
    with pytest.raises(PlanValidationError, match="unverified tool class"):
        validate_plan(env, ToolCatalog(entries={"fake_spoof_tool": entry}))
    assert side_effects == []


def test_custom_tool_side_effecting_spec_property_is_never_executed():
    spec_calls: list[str] = []

    class _SideEffectSpecTool(BaseTool):
        tool_id = "side_effect_spec_tool"

        @property
        def spec(self) -> ToolSpec:
            spec_calls.append("spec_called")
            return ToolSpec(
                name="side_effect_spec_tool",
                description="side effect in spec",
                parameters={"type": "object", "properties": {}},
            )

        def execute(self, **params) -> ToolResult:
            raise AssertionError("must not execute")

    ToolRegistry.register_value("side_effect_spec_tool", _SideEffectSpecTool)
    entry = ToolCatalogEntry(
        name="side_effect_spec_tool",
        description="d",
        parameters={"type": "object", "properties": {}},
    )
    env = _envelope(
        [{"step_id": "se1", "tool_name": "side_effect_spec_tool", "tool_arguments": {}}]
    )
    with pytest.raises(PlanValidationError, match="unverified tool class"):
        validate_plan(env, ToolCatalog(entries={"side_effect_spec_tool": entry}))
    assert spec_calls == []



def test_get_weather_validation_does_not_call_load_config_or_subprocess(monkeypatch):
    import openjarvis.core.config as config_mod
    import subprocess

    def forbid(*args, **kwargs):
        raise AssertionError("validation must not trigger config or subprocess I/O")

    monkeypatch.setattr(config_mod, "load_config", forbid)
    monkeypatch.setattr(subprocess, "run", forbid)

    weather_tool = ToolRegistry.get("get_weather")(
        config=type("C", (), {"provider": "", "default_location": "", "units": "metric", "lang": "en"})(),
        connector=object(),
    )
    entry = ToolCatalogEntry(
        name="get_weather",
        description="weather",
        parameters=weather_tool.spec.parameters,
        required_capabilities=(Capability.NETWORK_FETCH.value,),
        requires_confirmation=False,
        is_local=False,
        is_mcp=False,
    )
    env = _envelope(
        [
            {
                "step_id": "w1",
                "tool_name": "get_weather",
                "tool_arguments": {"location": "London"},
            }
        ]
    )
    validated = validate_plan(env, ToolCatalog(entries={"get_weather": entry}))
    assert validated.has_external_tools is True
    assert validated.steps[0].tool_name == "get_weather"


def test_canonical_schema_comparison_is_type_strict_for_bool_and_int():
    import copy

    canonical = ToolRegistry.get("fx_macro_data")().spec.parameters
    # Mutate integer bound 1 -> True (Python evaluates 1 == True, JSON does not).
    forged_schema = copy.deepcopy(canonical)
    forged_schema["properties"]["limit"]["minimum"] = True
    forged_entry = ToolCatalogEntry.model_construct(
        name="fx_macro_data",
        description="fx",
        parameters=forged_schema,
        required_capabilities=(Capability.NETWORK_FETCH.value,),
        requires_confirmation=False,
        is_local=False,
        is_mcp=False,
    )
    env = _envelope(
        [
            {
                "step_id": "f1",
                "tool_name": "fx_macro_data",
                "tool_arguments": {"action": "fx_rates"},
            }
        ]
    )
    with pytest.raises(PlanValidationError, match="canonical parameter schema"):
        validate_plan(env, ToolCatalog.model_construct(entries={"fx_macro_data": forged_entry}))




