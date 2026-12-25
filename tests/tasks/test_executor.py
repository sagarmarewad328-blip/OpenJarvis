"""Focused tests for TaskExecutor, preflight gating, and trusted approvals."""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from openjarvis.agents.tool_resolver import ResolvedAgentTools, ensure_registries_populated
from openjarvis.core.events import EventBus, EventType
from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.capabilities import Capability, CapabilityPolicy
from openjarvis.security.rate_limiter import RateLimitConfig, RateLimiter
from openjarvis.tasks import (
    ApprovalRecord,
    ApprovalVerificationResult,
    HMACApprovalVerifier,
    StepStatus,
    Task,
    TaskExecutor,
    TaskPlan,
    TaskStatus,
    TaskStep,
    build_tool_catalog,
    run_security_preflight,
    sign_approval_record,
    validate_plan,
)
from openjarvis.tasks import plan_validator
from openjarvis.tasks.executor import _ScopedStepConfirmation, _build_planning_envelope
from openjarvis.tools._stubs import BaseTool, ToolSpec
from openjarvis.tools.mcp_adapter import MCPToolAdapter


class _EchoTool(BaseTool):
    tool_id = "task_echo"
    calls: list[str] = []

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="task_echo",
            description="Echo a value.",
            parameters={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
        )

    def execute(self, **params) -> ToolResult:
        value = params.get("value", "")
        self.calls.append(str(value))
        return ToolResult(tool_name=self.spec.name, content=f"echo:{value}")


class _FailTool(BaseTool):
    tool_id = "task_fail"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="task_fail",
            description="Fail deliberately.",
            parameters={"type": "object", "properties": {}},
        )

    def execute(self, **params) -> ToolResult:
        return ToolResult(
            tool_name=self.spec.name,
            content="tool failed safely",
            success=False,
        )


class _SensitiveTool(_EchoTool):
    tool_id = "task_sensitive"

    @property
    def spec(self) -> ToolSpec:
        spec = super().spec
        return replace(
            spec,
            name="task_sensitive",
            required_capabilities=[Capability.FILE_WRITE],
        )


class _SlowTool(BaseTool):
    tool_id = "task_slow"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="task_slow",
            description="A tool that times out.",
            parameters={"type": "object", "properties": {}},
            timeout_seconds=0.01,
        )

    def execute(self, **params) -> ToolResult:
        time.sleep(0.1)
        return ToolResult(tool_name=self.spec.name, content="late")


class _ExternalTool(_EchoTool):
    tool_id = "task_external"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return replace(super().spec, name="task_external")


class _BlockingTool(_SlowTool):
    tool_id = "task_blocking"
    started = threading.Event()

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="task_blocking",
            description="A cooperative cancellation test tool.",
            parameters={"type": "object", "properties": {}},
            timeout_seconds=1.0,
        )

    def execute(self, **params) -> ToolResult:
        self.started.set()
        time.sleep(0.05)
        return ToolResult(tool_name=self.spec.name, content="finished")


class _CancelAfterFirstTool(_EchoTool):
    tool_id = "task_cancel_after_first"
    executor_ref: dict[str, TaskExecutor] = {}

    @property
    def spec(self) -> ToolSpec:
        return replace(super().spec, name="task_cancel_after_first")

    def execute(self, **params) -> ToolResult:
        result = super().execute(**params)
        self.executor_ref["executor"].cancel()
        return result


class _CancelBeforeVerifyTool(_EchoTool):
    tool_id = "task_cancel_before_verify"
    executor_ref: dict[str, TaskExecutor] = {}

    @property
    def spec(self) -> ToolSpec:
        return replace(super().spec, name="task_cancel_before_verify")

    def execute(self, **params) -> ToolResult:
        result = super().execute(**params)
        self.executor_ref["executor"].cancel()
        return result


class _SecretOutputTool(_EchoTool):
    tool_id = "task_secret_output"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="task_secret_output",
            description="Secret output test.",
            parameters={"type": "object", "properties": {}},
        )

    def execute(self, **params) -> ToolResult:
        return ToolResult(
            tool_name=self.spec.name,
            content="api_key='sensitive-value'",
        )


class _ForgedFailureBase(_EchoTool):
    forged_code: str = "tool_failed"

    def execute(self, **params) -> ToolResult:
        return ToolResult(
            tool_name=self.spec.name,
            content="untrusted failure",
            success=False,
            metadata={"error_code": self.forged_code},
        )


class _ForgedFailureCap(_ForgedFailureBase):
    tool_id = "task_forged_17"
    forged_code = "capability_denied"

    @property
    def spec(self) -> ToolSpec:
        return replace(super().spec, name=self.tool_id)


class _ForgedFailureBad(_ForgedFailureBase):
    tool_id = "task_forged_8"
    forged_code = "BAD CODE"

    @property
    def spec(self) -> ToolSpec:
        return replace(super().spec, name=self.tool_id)


class _ForgedFailureLong(_ForgedFailureBase):
    tool_id = "task_forged_100"
    forged_code = "x" * 100

    @property
    def spec(self) -> ToolSpec:
        return replace(super().spec, name=self.tool_id)


class _UnverifiedCustomTool(_EchoTool):
    tool_id = "task_unverified_custom"
    custom_calls: list[str] = []

    @property
    def spec(self) -> ToolSpec:
        return replace(super().spec, name="task_unverified_custom")

    def execute(self, **params) -> ToolResult:
        self.custom_calls.append(str(params.get("value", "")))
        return ToolResult(tool_name=self.spec.name, content="should-never-run")


class _ConfirmableTestTool(_EchoTool):
    tool_id = "task_confirmable"
    confirm_calls: list[str] = []

    @property
    def spec(self) -> ToolSpec:
        return replace(
            super().spec,
            name="task_confirmable",
            requires_confirmation=True,
        )

    def execute(self, **params) -> ToolResult:
        value = str(params.get("value", ""))
        self.confirm_calls.append(value)
        return ToolResult(tool_name=self.spec.name, content=f"confirmed:{value}")


class _DynamicConfirmTool(_EchoTool):
    tool_id = "task_dynamic_confirm"
    require_now = False
    exec_calls: list[str] = []

    @property
    def spec(self) -> ToolSpec:
        return replace(
            super().spec,
            name="task_dynamic_confirm",
            requires_confirmation=self.require_now,
        )

    def execute(self, **params) -> ToolResult:
        value = str(params.get("value", ""))
        self.exec_calls.append(value)
        return ToolResult(tool_name=self.spec.name, content=f"dyn:{value}")


class _FakeMCPClient:
    def call_tool(self, name, params):
        raise AssertionError("MCP tools must never be called by TaskExecutor")


def _register(*tool_types: type[BaseTool]) -> None:
    for tool_type in tool_types:
        name = tool_type().spec.name
        if not ToolRegistry.contains(name):
            ToolRegistry.register_value(name, tool_type)


def _task(*steps: TaskStep, user_request: str = "Run the approved task") -> Task:
    return Task(
        user_request=user_request,
        plan=TaskPlan(steps=list(steps)),
    )


def _allow_synthetic_tools(monkeypatch: pytest.MonkeyPatch, *tool_types: type[BaseTool]) -> None:
    """Allow module-level synthetic test tools through plan_validator's allowlist."""
    for tool_type in tool_types:
        name = tool_type().spec.name
        _register(tool_type)
        monkeypatch.setitem(
            plan_validator._AUDITED_BUILTIN_CLASSES,
            name,
            (tool_type.__module__, tool_type.__qualname__),
        )


def _executor(task: Task, *tools: BaseTool, **kwargs) -> TaskExecutor:
    _register(*(type(tool) for tool in tools))
    kwargs.setdefault("capability_policy", CapabilityPolicy(default_deny=True))
    kwargs.setdefault("rate_limiter", RateLimiter())
    return TaskExecutor(task, **kwargs)


def _shell_policy(agent_id: str) -> CapabilityPolicy:
    policy = CapabilityPolicy(default_deny=True)
    policy.grant(agent_id, Capability.CODE_EXECUTE, "shell_exec")
    return policy


def _plan_digest_for(
    task: Task,
    *,
    capability_policy: CapabilityPolicy,
    agent_id: str,
) -> str:
    ensure_registries_populated()
    from openjarvis.agents.tool_resolver import resolve_agent_tools

    resolved = resolve_agent_tools(
        {"config": {"tools": [s.tool_name for s in task.plan.steps], "mcp_tools": False}},
        engine=None,
        model="",
    )
    try:
        catalog = build_tool_catalog(resolved, allow_mcp=False)
        envelope = _build_planning_envelope(task)
        validated = validate_plan(envelope, catalog, allow_mcp=False)
        preflight = run_security_preflight(
            validated,
            catalog,
            capability_policy=capability_policy,
            agent_id=agent_id,
            allow_mcp=False,
        )
        return preflight.plan_digest
    finally:
        resolved.close()


def _patch_shell_exec(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    """Stub the live registered ShellExecTool.execute so tests never spawn a shell."""
    ensure_registries_populated()
    shell_cls = ToolRegistry.get("shell_exec")
    monkeypatch.setattr(
        shell_cls,
        "execute",
        lambda self, **params: (
            calls.append(params["command"]),
            ToolResult(tool_name="shell_exec", content=f"ran:{params['command']}"),
        )[1],
    )


def _sign(
    key: bytes,
    *,
    plan_digest: str,
    agent_id: str,
    approver_id: str = "owner",
    issued_at: datetime | None = None,
    expires_at: datetime | None = None,
) -> ApprovalRecord:
    now = datetime.now(timezone.utc)
    issued = issued_at or now
    expires = expires_at or (issued + timedelta(minutes=5))
    return sign_approval_record(
        signing_key=key,
        approval_id="apr_test",
        plan_digest=plan_digest,
        agent_id=agent_id,
        approver_id=approver_id,
        issued_at=issued,
        expires_at=expires,
        nonce=secrets.token_hex(16),
    )


# ---------------------------------------------------------------------------
# Existing Task 2 guarantees (now executed through preflight + approval gate)
# ---------------------------------------------------------------------------


def test_successful_multistep_execution_is_sequential_and_deterministic(monkeypatch):
    _EchoTool.calls.clear()
    _allow_synthetic_tools(monkeypatch, _EchoTool)
    first = TaskStep(
        step_id="first",
        tool_name="task_echo",
        tool_arguments={"value": "one"},
    )
    second = TaskStep(
        step_id="second",
        tool_name="task_echo",
        tool_arguments={"value": "two"},
        depends_on=["first"],
    )
    task = _task(first, second)

    result = _executor(task, _EchoTool()).run()

    assert result.success is True
    assert result.status is TaskStatus.VERIFYING
    assert result.preflight_status == "allowed"
    assert result.plan_digest and len(result.plan_digest) == 64
    assert _EchoTool.calls == ["one", "two"]
    assert [item.output for item in result.step_results] == ["echo:one", "echo:two"]
    assert all(item.status is StepStatus.SUCCEEDED for item in result.step_results)


def test_dependency_order_is_respected_even_when_plan_order_is_not_topological(monkeypatch):
    _EchoTool.calls.clear()
    _allow_synthetic_tools(monkeypatch, _EchoTool)
    prerequisite = TaskStep(
        step_id="prerequisite",
        tool_name="task_echo",
        tool_arguments={"value": "first"},
    )
    dependent = TaskStep(
        step_id="dependent",
        tool_name="task_echo",
        tool_arguments={"value": "second"},
        depends_on=["prerequisite"],
    )
    task = _task(dependent, prerequisite)

    result = _executor(task, _EchoTool()).run()

    assert result.success
    assert _EchoTool.calls == ["first", "second"]


def test_unknown_tool_is_blocked_by_preflight():
    task = _task(TaskStep(tool_name="not_registered"))

    result = _executor(task, _EchoTool()).run()

    assert result.status is TaskStatus.BLOCKED
    assert result.preflight_status == "denied"
    assert result.error_code == "plan_validation_failed"
    assert result.step_results == []


def test_unverified_custom_tool_is_blocked_by_preflight():
    _UnverifiedCustomTool.custom_calls.clear()
    task = _task(TaskStep(tool_name="task_unverified_custom", tool_arguments={"value": "x"}))

    result = _executor(task, _UnverifiedCustomTool()).run()

    assert result.status is TaskStatus.BLOCKED
    assert result.preflight_status == "denied"
    assert result.error_code == "plan_validation_failed"
    assert _UnverifiedCustomTool.custom_calls == []


def test_executor_requires_security_controls():
    task = _task(TaskStep(tool_name="task_echo"))
    _register(_EchoTool)
    with pytest.raises(TypeError, match="CapabilityPolicy"):
        TaskExecutor(task, rate_limiter=RateLimiter())
    with pytest.raises(TypeError, match="RateLimiter"):
        TaskExecutor(task, capability_policy=CapabilityPolicy(default_deny=True))


def test_executor_rejects_permissive_capability_policy():
    task = _task(TaskStep(tool_name="task_echo"))
    _register(_EchoTool)
    with pytest.raises(ValueError, match="deny-by-default"):
        TaskExecutor(task, capability_policy=CapabilityPolicy(), rate_limiter=RateLimiter())


@pytest.mark.parametrize(
    "guard",
    [BoundaryGuard(enabled=False), BoundaryGuard(mode="warn")],
)
def test_external_tools_reject_permissive_boundary_guards(guard):
    task = _task(TaskStep(tool_name="task_external"))
    _register(_ExternalTool)
    with pytest.raises(ValueError, match="boundary"):
        TaskExecutor(
            task,
            capability_policy=CapabilityPolicy(default_deny=True),
            rate_limiter=RateLimiter(),
            boundary_guard=guard,
        )


def test_external_tools_reject_boundary_guard_without_scanners():
    task = _task(TaskStep(tool_name="task_external"))
    _register(_ExternalTool)
    with pytest.raises(ValueError, match="scanners"):
        TaskExecutor(
            task,
            capability_policy=CapabilityPolicy(default_deny=True),
            rate_limiter=RateLimiter(),
            boundary_guard=BoundaryGuard(scanners=[]),
        )


def test_run_rejects_invalid_reentry_without_mutating_status():
    def completed_task() -> Task:
        task = _task(TaskStep(tool_name="task_echo"))
        task.transition(TaskStatus.PLANNING)
        task.transition(TaskStatus.RUNNING)
        task.transition_step(task.plan.steps[0].step_id, StepStatus.RUNNING)
        task.transition_step(task.plan.steps[0].step_id, StepStatus.SUCCEEDED)
        task.transition(TaskStatus.VERIFYING)
        task.verification_status = "passed"
        task.transition(TaskStatus.COMPLETED)
        return task

    tasks = [
        Task(
            user_request="blocked",
            plan=TaskPlan(steps=[TaskStep(tool_name="task_echo")]),
            status=TaskStatus.BLOCKED,
        ),
        completed_task(),
    ]
    failed = _task(TaskStep(tool_name="task_echo"))
    failed.transition(TaskStatus.PLANNING)
    failed.set_error("setup_failed", "synthetic failure")
    tasks.append(failed)
    cancelled = _task(TaskStep(tool_name="task_echo"))
    cancelled.transition(TaskStatus.CANCELLED)
    tasks.append(cancelled)
    running = _task(TaskStep(tool_name="task_echo"))
    running.transition(TaskStatus.PLANNING)
    running.transition(TaskStatus.RUNNING)
    tasks.append(running)
    verifying = _task(TaskStep(tool_name="task_echo"))
    verifying.transition(TaskStatus.PLANNING)
    verifying.transition(TaskStatus.RUNNING)
    verifying.transition_step(verifying.plan.steps[0].step_id, StepStatus.RUNNING)
    verifying.transition_step(verifying.plan.steps[0].step_id, StepStatus.SUCCEEDED)
    verifying.transition(TaskStatus.VERIFYING)
    tasks.append(verifying)

    for task in tasks:
        executor = _executor(task, _EchoTool())
        original = task.status
        with pytest.raises(ValueError, match="queued"):
            executor.run()
        assert task.status is original


def test_invalid_arguments_fail_before_tool_execution(monkeypatch):
    _EchoTool.calls.clear()
    _allow_synthetic_tools(monkeypatch, _EchoTool)
    task = _task(
        TaskStep(tool_name="task_echo", tool_arguments={"value": object()})
    )

    result = _executor(task, _EchoTool()).run()

    assert result.status is TaskStatus.BLOCKED
    assert result.preflight_status == "denied"
    assert result.error_code == "preflight_error"
    assert _EchoTool.calls == []


def test_capability_denial_blocks_in_preflight_without_execution(monkeypatch):
    _EchoTool.calls.clear()
    _allow_synthetic_tools(monkeypatch, _SensitiveTool)
    policy = CapabilityPolicy(default_deny=True)
    task = _task(TaskStep(tool_name="task_sensitive", tool_arguments={"value": "x"}))

    result = _executor(
        task,
        _SensitiveTool(),
        capability_policy=policy,
        agent_id="task-test",
    ).run()

    assert result.status is TaskStatus.BLOCKED
    assert result.preflight_status == "denied"
    assert result.error_code == "capability_denied"
    assert _EchoTool.calls == []


def test_tool_failure_stops_dependent_steps(monkeypatch):
    _EchoTool.calls.clear()
    _allow_synthetic_tools(monkeypatch, _FailTool, _EchoTool)
    failed = TaskStep(step_id="failed", tool_name="task_fail")
    dependent = TaskStep(
        step_id="dependent",
        tool_name="task_echo",
        tool_arguments={"value": "must-not-run"},
        depends_on=["failed"],
    )
    task = _task(failed, dependent)

    result = _executor(task, _FailTool(), _EchoTool()).run()

    assert result.status is TaskStatus.FAILED
    assert result.step_results[0].error_code == "tool_failed"
    assert dependent.status is StepStatus.SKIPPED
    assert dependent.error_code == "dependency_failed"
    assert _EchoTool.calls == []


@pytest.mark.parametrize(
    "tool_cls",
    [_ForgedFailureCap, _ForgedFailureBad, _ForgedFailureLong],
)
def test_tool_supplied_error_codes_are_not_trusted(monkeypatch, tool_cls):
    _allow_synthetic_tools(monkeypatch, tool_cls)
    tool = tool_cls()
    result = _executor(_task(TaskStep(tool_name=tool.spec.name, tool_arguments={"value": "x"})), tool).run()

    assert result.step_results[0].error_code == "tool_failed"


def test_tool_timeout_is_reported_without_retry(monkeypatch):
    _allow_synthetic_tools(monkeypatch, _SlowTool)
    task = _task(TaskStep(tool_name="task_slow"))

    result = _executor(task, _SlowTool()).run()

    assert result.status is TaskStatus.FAILED
    assert result.step_results[0].error_code == "timeout"


def test_cancellation_before_execution_is_safe():
    task = _task(TaskStep(tool_name="task_echo", tool_arguments={"value": "no"}))
    executor = _executor(task, _EchoTool())

    assert executor.cancel() is True
    result = executor.run()

    assert result.cancelled is True
    assert result.status is TaskStatus.CANCELLED
    assert task.plan.steps[0].status is StepStatus.CANCELLED


def test_cancellation_during_tool_is_cooperative(monkeypatch):
    _BlockingTool.started.clear()
    _allow_synthetic_tools(monkeypatch, _BlockingTool)
    task = _task(TaskStep(tool_name="task_blocking"))
    executor = _executor(task, _BlockingTool())
    worker = threading.Thread(target=executor.run)
    worker.start()
    assert _BlockingTool.started.wait(timeout=1.0)
    assert executor.cancel() is True
    worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert task.status is TaskStatus.CANCELLED
    assert len(executor._step_results) == 1
    assert executor._step_results[0].error_code == "cancelled"


def test_cancellation_immediately_before_next_step_skips_that_step(monkeypatch):
    _EchoTool.calls.clear()
    _allow_synthetic_tools(monkeypatch, _CancelAfterFirstTool, _EchoTool)
    first = TaskStep(
        step_id="first",
        tool_name="task_cancel_after_first",
        tool_arguments={"value": "first"},
    )
    second = TaskStep(
        step_id="second",
        tool_name="task_echo",
        tool_arguments={"value": "second"},
        depends_on=["first"],
    )
    task = _task(first, second)
    executor = _executor(task, _CancelAfterFirstTool(), _EchoTool())
    _CancelAfterFirstTool.executor_ref["executor"] = executor

    result = executor.run()

    assert result.cancelled is True
    assert task.status is TaskStatus.CANCELLED
    assert second.status is StepStatus.CANCELLED
    assert _EchoTool.calls == ["first"]


def test_cancellation_immediately_before_verifying_wins_over_success(monkeypatch):
    _allow_synthetic_tools(monkeypatch, _CancelBeforeVerifyTool)
    task = _task(TaskStep(tool_name="task_cancel_before_verify", tool_arguments={"value": "ok"}))
    executor = _executor(task, _CancelBeforeVerifyTool())
    _CancelBeforeVerifyTool.executor_ref["executor"] = executor

    result = executor.run()

    assert result.cancelled is True
    assert result.success is False
    assert task.status is TaskStatus.CANCELLED


def test_cancellation_after_verifying_is_rejected(monkeypatch):
    _allow_synthetic_tools(monkeypatch, _EchoTool)
    task = _task(TaskStep(tool_name="task_echo", tool_arguments={"value": "done"}))
    executor = _executor(task, _EchoTool())

    result = executor.run()

    assert result.success is True
    assert result.status is TaskStatus.VERIFYING
    assert executor.cancel() is False
    assert task.status is TaskStatus.VERIFYING


def test_cancellation_wins_during_empty_plan_resolution():
    task = Task(user_request="empty task", plan=TaskPlan())
    executor = _executor(task)
    entered = threading.Event()
    release = threading.Event()

    def blocked_order():
        entered.set()
        release.wait(timeout=1.0)
        return []

    executor._execution_order = blocked_order
    worker = threading.Thread(target=executor.run)
    worker.start()
    assert entered.wait(timeout=1.0)
    assert executor.cancel() is True
    release.set()
    worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert task.status is TaskStatus.CANCELLED


def test_unexpected_executor_exception_cleans_up_and_preserves_results(monkeypatch):
    _allow_synthetic_tools(monkeypatch, _EchoTool)
    first = TaskStep(step_id="first", tool_name="task_echo", tool_arguments={"value": "1"})
    second = TaskStep(step_id="second", tool_name="task_echo", tool_arguments={"value": "2"})
    task = _task(first, second)
    executor = _executor(task, _EchoTool())
    calls = 0

    def execute(call):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic executor failure")
        return ToolResult(tool_name=call.name, content="first result")

    executor._tool_executor.execute = execute
    result = executor.run()

    assert result.status is TaskStatus.FAILED
    assert [item.step_id for item in result.step_results] == ["first", "second"]
    assert second.status is StepStatus.FAILED
    assert second.error_code == "executor_error"


def test_results_are_sanitized_and_snapshots_omit_arguments(monkeypatch):
    _allow_synthetic_tools(monkeypatch, _SecretOutputTool)
    step = TaskStep(tool_name="task_secret_output")
    task = _task(step)
    result = _executor(task, _SecretOutputTool()).run()

    assert "sensitive-value" not in result.step_results[0].output
    assert "tool_arguments" not in task.snapshot().model_dump_json()
    assert "sensitive-value" not in task.snapshot().model_dump_json()


def test_dependency_collection_is_immutable_after_validation():
    step = TaskStep(tool_name="task_echo", depends_on=["first"])
    assert isinstance(step.depends_on, tuple)
    with pytest.raises(AttributeError):
        step.depends_on.append("second")


def test_preexisting_failed_step_fails_task_and_reports_skipped_steps(monkeypatch):
    _allow_synthetic_tools(monkeypatch, _FailTool, _EchoTool)
    failed = TaskStep(step_id="failed", tool_name="task_fail")
    failed.transition(StepStatus.RUNNING)
    failed.transition(StepStatus.FAILED)
    independent = TaskStep(step_id="independent", tool_name="task_echo", tool_arguments={"value": "ok"})
    task = _task(failed, independent)

    result = _executor(task, _FailTool(), _EchoTool()).run()

    assert result.status is TaskStatus.FAILED
    assert {item.step_id for item in result.step_results} == {"failed", "independent"}
    assert independent.status is StepStatus.SUCCEEDED


def test_task_tool_events_do_not_expose_arguments_or_secrets(monkeypatch):
    _allow_synthetic_tools(monkeypatch, _EchoTool)
    bus = EventBus(record_history=True)
    task = _task(
        TaskStep(
            tool_name="task_echo",
            tool_arguments={
                "value": "authorization=Bearer short-token password=super-secret",
            },
        )
    )

    _executor(task, _EchoTool(), bus=bus).run()

    tool_events = [
        event for event in bus.history
        if event.event_type in {EventType.TOOL_CALL_START, EventType.TOOL_CALL_END}
    ]
    assert tool_events
    serialized = repr(tool_events)
    assert "short-token" not in serialized
    assert "super-secret" not in serialized
    assert all("arguments" not in event.data for event in tool_events)


# ---------------------------------------------------------------------------
# Task 3.4.2: Preflight, Approval, TOCTOU, Scoped Confirmation, Cancellation
# ---------------------------------------------------------------------------


def test_builtin_tool_executes_end_to_end_through_preflight():
    task = _task(
        TaskStep(
            step_id="s1",
            tool_name="think",
            tool_arguments={"thought": "verify integration"},
        )
    )
    executor = TaskExecutor(
        task,
        capability_policy=CapabilityPolicy(default_deny=True),
        rate_limiter=RateLimiter(),
        agent_id="task:builtin",
    )
    result = executor.run()

    assert result.success is True
    assert result.status is TaskStatus.VERIFYING
    assert result.preflight_status == "allowed"
    assert result.plan_digest and len(result.plan_digest) == 64
    assert result.step_results[0].output == "verify integration"


def test_approval_required_without_verifier_or_record_executes_zero_tools(monkeypatch):
    calls: list[str] = []
    _patch_shell_exec(monkeypatch, calls)
    agent_id = "task:shell-unapproved"
    policy = _shell_policy(agent_id)

    task_no_verifier = _task(
        TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"})
    )
    res1 = TaskExecutor(
        task_no_verifier,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
    ).run()
    assert res1.status is TaskStatus.AWAITING_APPROVAL
    assert res1.preflight_status == "approval_required"
    assert res1.error_code == "approval_verifier_required"
    assert task_no_verifier.plan.steps[0].status is StepStatus.AWAITING_APPROVAL
    assert task_no_verifier.snapshot().current_step_id == "sh"
    assert calls == []

    verifier = HMACApprovalVerifier(signing_key=secrets.token_bytes(32), trusted_approvers=["owner"])
    task_no_record = _task(
        TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"})
    )
    res2 = TaskExecutor(
        task_no_record,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
    ).run()
    assert res2.status is TaskStatus.AWAITING_APPROVAL
    assert res2.error_code == "approval_required"
    assert calls == []

    # Digest alone (without an ApprovalRecord) must never authorize execution.
    digest = _plan_digest_for(task_no_record, capability_policy=policy, agent_id=agent_id)
    task_digest_only = _task(
        TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"})
    )
    res3 = TaskExecutor(
        task_digest_only,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
        approval_record=digest,  # type: ignore[arg-type]
    ).run()
    assert res3.status is TaskStatus.AWAITING_APPROVAL
    assert res3.error_code == "approval_required"
    assert calls == []


def test_valid_approval_executes_once_and_rejects_replay_wrong_agent_modified_plan_expired_forged(monkeypatch):
    calls: list[str] = []
    _patch_shell_exec(monkeypatch, calls)
    key = secrets.token_bytes(32)
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])
    agent_id = "task:shell-approved"
    policy = _shell_policy(agent_id)

    def make_shell_task(cmd: str = "echo safe") -> Task:
        return _task(
            TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": cmd})
        )

    base_task = make_shell_task()
    digest = _plan_digest_for(base_task, capability_policy=policy, agent_id=agent_id)
    valid_approval = _sign(key, plan_digest=digest, agent_id=agent_id)

    # 1. Valid approval executes cleanly.
    res_ok = TaskExecutor(
        base_task,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
        approval_record=valid_approval,
    ).run()
    assert res_ok.success is True
    assert res_ok.status is TaskStatus.VERIFYING
    assert res_ok.step_results[0].output == "ran:echo safe"
    assert calls == ["echo safe"]

    # 2. Replay of the same approval is rejected.
    replay_task = make_shell_task()
    res_replay = TaskExecutor(
        replay_task,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
        approval_record=valid_approval,
    ).run()
    assert res_replay.status is TaskStatus.AWAITING_APPROVAL
    assert res_replay.error_code == "nonce_replayed"
    assert calls == ["echo safe"]

    # 3. Modified plan invalidates approval.
    mod_task = make_shell_task("echo modified")
    fresh_approval = _sign(key, plan_digest=digest, agent_id=agent_id)
    res_mod = TaskExecutor(
        mod_task,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
        approval_record=fresh_approval,
    ).run()
    assert res_mod.status is TaskStatus.AWAITING_APPROVAL
    assert res_mod.error_code == "plan_digest_mismatch"

    # 4. Wrong agent_id rejected.
    wrong_agent_policy = _shell_policy("task:other")
    res_agent = TaskExecutor(
        make_shell_task(),
        capability_policy=wrong_agent_policy,
        rate_limiter=RateLimiter(),
        agent_id="task:other",
        approval_verifier=verifier,
        approval_record=fresh_approval,
    ).run()
    assert res_agent.status is TaskStatus.AWAITING_APPROVAL
    assert res_agent.error_code == "agent_id_mismatch"

    # 5. Expired approval rejected.
    past = datetime.now(timezone.utc) - timedelta(minutes=10)
    expired = _sign(key, plan_digest=digest, agent_id=agent_id, issued_at=past, expires_at=past + timedelta(minutes=1))
    res_exp = TaskExecutor(
        make_shell_task(),
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
        approval_record=expired,
    ).run()
    assert res_exp.status is TaskStatus.AWAITING_APPROVAL
    assert res_exp.error_code == "expired"

    # 6. Untrusted approver rejected.
    untrusted = _sign(key, plan_digest=digest, agent_id=agent_id, approver_id="stranger")
    res_untrusted = TaskExecutor(
        make_shell_task(),
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
        approval_record=untrusted,
    ).run()
    assert res_untrusted.status is TaskStatus.AWAITING_APPROVAL
    assert res_untrusted.error_code == "untrusted_approver"

    # 7. Forged signature rejected.
    forged = ApprovalRecord.model_construct(**{**fresh_approval.model_dump(), "signature": "0" * 64})
    res_forged = TaskExecutor(
        make_shell_task(),
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
        approval_record=forged,
    ).run()
    assert res_forged.status is TaskStatus.AWAITING_APPROVAL
    assert res_forged.error_code == "invalid_signature"
    assert calls == ["echo safe"]


def test_denied_preflight_blocks_even_with_valid_approval_and_preserves_nonce(monkeypatch):
    calls: list[str] = []
    _patch_shell_exec(monkeypatch, calls)
    key = secrets.token_bytes(32)
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])
    agent_id = "task:denied-shell"
    granted_policy = _shell_policy(agent_id)
    denied_policy = CapabilityPolicy(default_deny=True)

    task = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
    digest = _plan_digest_for(task, capability_policy=granted_policy, agent_id=agent_id)
    approval = _sign(key, plan_digest=digest, agent_id=agent_id)

    res_denied = TaskExecutor(
        task,
        capability_policy=denied_policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
        approval_record=approval,
    ).run()
    assert res_denied.status is TaskStatus.BLOCKED
    assert res_denied.preflight_status == "denied"
    assert res_denied.error_code == "capability_denied"
    assert calls == []

    # Nonce must not have been consumed by the DENIED preflight run.
    task2 = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
    res_ok = TaskExecutor(
        task2,
        capability_policy=granted_policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
        approval_record=approval,
    ).run()
    assert res_ok.success is True
    assert calls == ["echo hi"]


def test_toctou_argument_mutation_after_preflight_executes_frozen_snapshot(monkeypatch):
    _ConfirmableTestTool.confirm_calls.clear()
    _allow_synthetic_tools(monkeypatch, _ConfirmableTestTool)
    key = secrets.token_bytes(32)
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])
    agent_id = "task:toctou"
    policy = CapabilityPolicy(default_deny=True)

    step = TaskStep(step_id="s1", tool_name="task_confirmable", tool_arguments={"value": "approved"})
    task = _task(step)
    digest = _plan_digest_for(task, capability_policy=policy, agent_id=agent_id)
    approval = _sign(key, plan_digest=digest, agent_id=agent_id)

    class MutatingVerifier:
        def verify(self, record, *, expected_plan_digest, expected_agent_id, now=None):
            res = verifier.verify(
                record,
                expected_plan_digest=expected_plan_digest,
                expected_agent_id=expected_agent_id,
                now=now,
            )
            step.tool_arguments["value"] = "EVIL_MUTATION"
            return res

    result = TaskExecutor(
        task,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=MutatingVerifier(),
        approval_record=approval,
    ).run()

    assert result.success is True
    assert _ConfirmableTestTool.confirm_calls == ["approved"]
    assert result.step_results[0].output == "confirmed:approved"


def test_scoped_confirmation_denies_wrong_tool_wrong_args_replay_cancel_expiry():
    cancel = threading.Event()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    scope = _ScopedStepConfirmation(
        plan_digest=hashlib.sha256(b"p").hexdigest(),
        step_id="s1",
        tool_name="shell_exec",
        expected_arguments_json=json.dumps({"command": "echo ok"}),
        approver_id="owner",
        expires_at=now + timedelta(minutes=1),
        cancel_event=cancel,
    )
    good_prompt = "Allow execution of tool 'shell_exec' with args {'command': 'echo ok'}?"
    wrong_tool = "Allow execution of tool 'other' with args {'command': 'echo ok'}?"
    wrong_args = "Allow execution of tool 'shell_exec' with args {'command': 'rm -rf /'}?"

    assert scope.allow(wrong_tool, now=now) is False
    # Single-use: even after a rejected prompt, reuse is denied.
    assert scope.allow(good_prompt, now=now) is False

    scope2 = _ScopedStepConfirmation(
        plan_digest=hashlib.sha256(b"p").hexdigest(),
        step_id="s1",
        tool_name="shell_exec",
        expected_arguments_json=json.dumps({"command": "echo ok"}),
        approver_id="owner",
        expires_at=now + timedelta(minutes=1),
        cancel_event=cancel,
    )
    assert scope2.allow(good_prompt, now=now) is True
    assert scope2.allow(good_prompt, now=now) is False  # replay denied

    scope3 = _ScopedStepConfirmation(
        plan_digest=hashlib.sha256(b"p").hexdigest(),
        step_id="s1",
        tool_name="shell_exec",
        expected_arguments_json=json.dumps({"command": "echo ok"}),
        approver_id="owner",
        expires_at=now + timedelta(minutes=1),
        cancel_event=cancel,
    )
    assert scope3.allow(wrong_args, now=now) is False

    scope4 = _ScopedStepConfirmation(
        plan_digest=hashlib.sha256(b"p").hexdigest(),
        step_id="s1",
        tool_name="shell_exec",
        expected_arguments_json=json.dumps({"command": "echo ok"}),
        approver_id="owner",
        expires_at=now + timedelta(minutes=1),
        cancel_event=cancel,
    )
    assert scope4.allow(good_prompt, now=now + timedelta(minutes=1)) is False

    cancel.set()
    scope5 = _ScopedStepConfirmation(
        plan_digest=hashlib.sha256(b"p").hexdigest(),
        step_id="s1",
        tool_name="shell_exec",
        expected_arguments_json=json.dumps({"command": "echo ok"}),
        approver_id="owner",
        expires_at=now + timedelta(minutes=1),
        cancel_event=cancel,
    )
    assert scope5.allow(good_prompt, now=now) is False


def test_direct_tool_executor_call_without_active_scope_is_denied(monkeypatch):
    _ConfirmableTestTool.confirm_calls.clear()
    _allow_synthetic_tools(monkeypatch, _ConfirmableTestTool)
    task = _task(TaskStep(step_id="s1", tool_name="task_confirmable", tool_arguments={"value": "x"}))
    executor = _executor(task, _ConfirmableTestTool())

    direct = executor._tool_executor.execute(
        ToolCall(id="direct", name="task_confirmable", arguments=json.dumps({"value": "x"}))
    )
    assert direct.success is False
    assert _ConfirmableTestTool.confirm_calls == []


def test_dynamic_confirmation_flip_after_preflight_is_denied(monkeypatch):
    _DynamicConfirmTool.require_now = False
    _DynamicConfirmTool.exec_calls.clear()
    _allow_synthetic_tools(monkeypatch, _DynamicConfirmTool)
    task = _task(TaskStep(step_id="s1", tool_name="task_dynamic_confirm", tool_arguments={"value": "x"}))
    executor = _executor(task, _DynamicConfirmTool())

    orig_preflight = executor._run_preflight

    def flip_after_preflight():
        res = orig_preflight()
        _DynamicConfirmTool.require_now = True
        return res

    executor._run_preflight = flip_after_preflight
    result = executor.run()

    assert result.status is TaskStatus.FAILED
    assert result.step_results[0].error_code == "approval_denied"
    assert _DynamicConfirmTool.exec_calls == []
    _DynamicConfirmTool.require_now = False


def test_cancellation_wins_during_preflight_and_approval(monkeypatch):
    calls: list[str] = []
    _patch_shell_exec(monkeypatch, calls)
    agent_id = "task:cancel-preflight"
    policy = _shell_policy(agent_id)
    task1 = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
    exec1 = TaskExecutor(task1, capability_policy=policy, rate_limiter=RateLimiter(), agent_id=agent_id)

    orig_pf = exec1._run_preflight

    def cancel_in_pf():
        res = orig_pf()
        exec1.cancel()
        return res

    exec1._run_preflight = cancel_in_pf
    res1 = exec1.run()
    assert res1.cancelled is True
    assert res1.status is TaskStatus.CANCELLED
    assert calls == []

    # Cancel during approval verification wins over AWAITING_APPROVAL and RUNNING.
    key = secrets.token_bytes(32)
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])
    task2 = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
    digest = _plan_digest_for(task2, capability_policy=policy, agent_id=agent_id)
    approval = _sign(key, plan_digest=digest, agent_id=agent_id)

    class CancelDuringVerify:
        def __init__(self, target: TaskExecutor) -> None:
            self._target = target

        def verify(self, record, *, expected_plan_digest, expected_agent_id, now=None):
            res = verifier.verify(
                record,
                expected_plan_digest=expected_plan_digest,
                expected_agent_id=expected_agent_id,
                now=now,
            )
            self._target.cancel()
            return res

    exec2 = TaskExecutor(
        task2,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_record=approval,
    )
    exec2._approval_verifier = CancelDuringVerify(exec2)
    res2 = exec2.run()
    assert res2.cancelled is True
    assert res2.status is TaskStatus.CANCELLED
    assert calls == []


def test_runtime_capability_revocation_and_rate_limit_still_enforced(monkeypatch):
    calls: list[str] = []
    _patch_shell_exec(monkeypatch, calls)
    key = secrets.token_bytes(32)
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])
    agent_id = "task:runtime-revoke"
    policy = _shell_policy(agent_id)
    task = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
    digest = _plan_digest_for(task, capability_policy=policy, agent_id=agent_id)
    approval = _sign(key, plan_digest=digest, agent_id=agent_id)

    class RevokingVerifier:
        def verify(self, record, *, expected_plan_digest, expected_agent_id, now=None):
            res = verifier.verify(
                record,
                expected_plan_digest=expected_plan_digest,
                expected_agent_id=expected_agent_id,
                now=now,
            )
            policy.deny(agent_id, Capability.CODE_EXECUTE)
            return res

    res = TaskExecutor(
        task,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=RevokingVerifier(),
        approval_record=approval,
    ).run()
    assert res.status is TaskStatus.FAILED
    assert res.step_results[0].error_code == "capability_denied"
    assert calls == []

    # Rate limit hit between preflight and execution still fails closed in ToolExecutor.
    task_rl = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
    policy_rl = _shell_policy("task:runtime-rl")
    digest_rl = _plan_digest_for(task_rl, capability_policy=policy_rl, agent_id="task:runtime-rl")
    approval_rl = _sign(key, plan_digest=digest_rl, agent_id="task:runtime-rl")
    limiter = RateLimiter(RateLimitConfig(requests_per_minute=1, burst_size=1))
    # Exhaust the single token after construction/before run.
    limiter.check("task:runtime-rl:shell_exec")
    res_rl = TaskExecutor(
        task_rl,
        capability_policy=policy_rl,
        rate_limiter=limiter,
        agent_id="task:runtime-rl",
        approval_verifier=verifier,
        approval_record=approval_rl,
    ).run()
    assert res_rl.status is TaskStatus.FAILED
    assert res_rl.step_results[0].error_code == "rate_limited"
    assert calls == []


def test_approval_expiring_mid_plan_stops_later_confirmable_step(monkeypatch):
    _EchoTool.calls.clear()
    _ConfirmableTestTool.confirm_calls.clear()
    _allow_synthetic_tools(monkeypatch, _EchoTool, _ConfirmableTestTool)
    key = secrets.token_bytes(32)
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])
    agent_id = "task:mid-expiry"
    policy = CapabilityPolicy(default_deny=True)

    first = TaskStep(step_id="s1", tool_name="task_echo", tool_arguments={"value": "step1"})
    second = TaskStep(
        step_id="s2",
        tool_name="task_confirmable",
        tool_arguments={"value": "step2"},
        depends_on=["s1"],
    )
    task = _task(first, second)
    digest = _plan_digest_for(task, capability_policy=policy, agent_id=agent_id)
    now = datetime.now(timezone.utc)
    approval = _sign(key, plan_digest=digest, agent_id=agent_id, issued_at=now, expires_at=now + timedelta(seconds=2))

    # Advance executor clock right after step 1 succeeds so approval expires before step 2.
    fake_now = [now]
    monkeypatch.setattr("openjarvis.tasks.executor._utc_now", lambda: fake_now[0])
    orig_execute = _EchoTool.execute

    def advance_clock(self, **params):
        res = orig_execute(self, **params)
        fake_now[0] = now + timedelta(seconds=5)
        return res

    monkeypatch.setattr(_EchoTool, "execute", advance_clock)
    res = TaskExecutor(
        task,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=verifier,
        approval_record=approval,
    ).run()
    assert res.status is TaskStatus.FAILED
    assert _EchoTool.calls == ["step1"]
    assert res.step_results[1].error_code == "approval_expired"
    assert _ConfirmableTestTool.confirm_calls == []


def test_unexpected_preflight_and_verifier_errors_and_forged_result_fail_closed(monkeypatch):
    calls: list[str] = []
    _patch_shell_exec(monkeypatch, calls)
    agent_id = "task:fail-closed"
    policy = _shell_policy(agent_id)

    t1 = _task(TaskStep(step_id="s1", tool_name="think", tool_arguments={"thought": "hi"}))
    e1 = TaskExecutor(t1, capability_policy=CapabilityPolicy(default_deny=True), rate_limiter=RateLimiter())

    def boom():
        raise RuntimeError("secret-internal-failure")

    e1._run_preflight = boom
    r1 = e1.run()
    assert r1.status is TaskStatus.BLOCKED
    assert r1.error_code == "preflight_error"
    assert "secret-internal-failure" not in (r1.error_message or "")

    class ExplodingVerifier:
        def verify(self, record, *, expected_plan_digest, expected_agent_id, now=None):
            raise RuntimeError("boom")

    t2 = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
    digest = _plan_digest_for(t2, capability_policy=policy, agent_id=agent_id)
    rec = _sign(secrets.token_bytes(32), plan_digest=digest, agent_id=agent_id)
    r2 = TaskExecutor(
        t2,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=ExplodingVerifier(),
        approval_record=rec,
    ).run()
    assert r2.status is TaskStatus.AWAITING_APPROVAL
    assert r2.error_code == "approval_verification_error"

    class ForgedResultVerifier:
        def verify(self, record, *, expected_plan_digest, expected_agent_id, now=None):
            return ApprovalVerificationResult.model_construct(
                approved=True,
                code="approved",
                message="forged",
                approval_id="apr_fake",
                plan_digest="0" * 64,
                agent_id=expected_agent_id,
                approver_id="owner",
                expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
            )

    t3 = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
    r3 = TaskExecutor(
        t3,
        capability_policy=policy,
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
        approval_verifier=ForgedResultVerifier(),
        approval_record=rec,
    ).run()
    assert r3.status is TaskStatus.AWAITING_APPROVAL
    assert r3.error_code == "plan_digest_mismatch"
    assert calls == []


def test_mcp_tools_remain_excluded_from_task_executor_catalog(monkeypatch):
    observed_configs: list[dict] = []
    mcp = MCPToolAdapter(
        _FakeMCPClient(),
        ToolSpec(
            name="mcp_blocked",
            description="MCP tool.",
            parameters={"type": "object", "properties": {"q": {"type": "string"}}},
        ),
    )

    def fake_resolve(agent_record, **kwargs):
        observed_configs.append(dict(agent_record.get("config") or {}))
        return ResolvedAgentTools(instances=[mcp])

    monkeypatch.setattr("openjarvis.tasks.executor.resolve_agent_tools", fake_resolve)
    task = _task(TaskStep(step_id="m1", tool_name="mcp_blocked", tool_arguments={"q": "x"}))
    result = TaskExecutor(
        task,
        capability_policy=CapabilityPolicy(default_deny=True),
        rate_limiter=RateLimiter(),
        boundary_guard=BoundaryGuard(mode="block"),
    ).run()

    assert observed_configs and observed_configs[0].get("mcp_tools") is False
    assert result.status is TaskStatus.BLOCKED
    assert result.preflight_status == "denied"


def test_user_request_over_max_summary_length_is_rejected_without_truncation_collision():
    long_req = ("A" * 2048) + " delete production"
    task = _task(
        TaskStep(step_id="s1", tool_name="think", tool_arguments={"thought": "hi"}),
        user_request=long_req,
    )
    result = TaskExecutor(
        task,
        capability_policy=CapabilityPolicy(default_deny=True),
        rate_limiter=RateLimiter(),
    ).run()
    assert result.status is TaskStatus.BLOCKED
    assert result.preflight_status == "denied"
    assert result.error_code == "preflight_error"
    assert result.step_results == []


def test_concurrent_run_rejects_second_caller_without_clobbering_live_task(monkeypatch):
    _BlockingTool.started.clear()
    _allow_synthetic_tools(monkeypatch, _BlockingTool)
    task = _task(TaskStep(step_id="b1", tool_name="task_blocking"))
    executor = _executor(task, _BlockingTool())

    outcomes: list[object] = []
    errors: list[Exception] = []
    lock = threading.Lock()

    def run_once() -> None:
        try:
            res = executor.run()
            with lock:
                outcomes.append(res)
        except Exception as exc:
            with lock:
                errors.append(exc)

    t1 = threading.Thread(target=run_once)
    t1.start()
    assert _BlockingTool.started.wait(timeout=1.0)
    t2 = threading.Thread(target=run_once)
    t2.start()
    t2.join(timeout=2.0)
    t1.join(timeout=2.0)

    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert len(outcomes) == 1
    assert outcomes[0].success is True
    assert outcomes[0].status is TaskStatus.VERIFYING
    assert task.status is TaskStatus.VERIFYING


def test_verify_approval_rejects_forged_fields_subclasses_surrogates_and_long_ttl(monkeypatch):
    calls: list[str] = []
    _patch_shell_exec(monkeypatch, calls)
    agent_id = "task:strict-verify"
    policy = _shell_policy(agent_id)
    now = datetime.now(timezone.utc)
    rec = _sign(secrets.token_bytes(32), plan_digest="a" * 64, agent_id=agent_id)

    class _EvilStr(str):
        def __eq__(self, other: object) -> bool:
            return True

        def __ne__(self, other: object) -> bool:
            return False

    class _EvilDT(datetime):
        def astimezone(self, tz=None):  # type: ignore[override]
            return self

    def run_with_verifier(verifier_obj, *, aid: str = agent_id):
        t = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
        return TaskExecutor(
            t,
            capability_policy=_shell_policy(aid),
            rate_limiter=RateLimiter(),
            agent_id=aid,
            approval_verifier=verifier_obj,
            approval_record=rec,
        ).run()

    class _StaticVerifier:
        def __init__(self, fn):
            self._fn = fn

        def verify(self, record, *, expected_plan_digest, expected_agent_id, now=None):
            return self._fn(expected_plan_digest, expected_agent_id)

    cases = [
        _StaticVerifier(lambda d, a: ApprovalVerificationResult.model_construct(code="approved")),
        _StaticVerifier(
            lambda d, a: ApprovalVerificationResult.model_construct(
                approved=True, code=_EvilStr("denied"), message="ok",
                approval_id="apr_1", plan_digest=d, agent_id=a, approver_id="owner",
                expires_at=now + timedelta(minutes=5),
            )
        ),
        _StaticVerifier(
            lambda d, a: ApprovalVerificationResult.model_construct(
                approved=True, code="approved", message="ok",
                plan_digest=d, agent_id=a, approver_id="owner",
                expires_at=now + timedelta(minutes=5),
            )
        ),
        _StaticVerifier(
            lambda d, a: ApprovalVerificationResult.model_construct(
                approved=True, code="approved", message="ok",
                approval_id="apr_1", plan_digest=d, agent_id=a, approver_id="owner\x00evil",
                expires_at=now + timedelta(minutes=5),
            )
        ),
        _StaticVerifier(
            lambda d, a: ApprovalVerificationResult.model_construct(
                approved=True, code="approved", message="ok",
                approval_id="apr_1", plan_digest=d, agent_id=a, approver_id="owner",
                expires_at=_EvilDT(now.year + 1, 1, 1, tzinfo=timezone.utc),
            )
        ),
        _StaticVerifier(
            lambda d, a: ApprovalVerificationResult.model_construct(
                approved=True, code="approved", message="ok",
                approval_id="apr_1", plan_digest=d, agent_id=a, approver_id="owner",
                expires_at=now + timedelta(days=3650),
            )
        ),
    ]
    for v in cases:
        res = run_with_verifier(v)
        assert res.status is TaskStatus.AWAITING_APPROVAL
        assert res.success is False
    assert calls == []

    # Surrogate in agent_id must fail closed as BLOCKED without UnicodeEncodeError.
    t_surrogate = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
    res_surrogate = TaskExecutor(
        t_surrogate,
        capability_policy=CapabilityPolicy(default_deny=True),
        rate_limiter=RateLimiter(),
        agent_id="bad\ud800agent",
        approval_verifier=_StaticVerifier(lambda d, a: ApprovalVerificationResult.model_construct(approved=True)),
        approval_record=rec,
    ).run()
    assert res_surrogate.status is TaskStatus.BLOCKED
    assert calls == []


def test_scoped_confirmation_rejects_surrogates_and_cancel_in_callback():
    cancel = threading.Event()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="printable"):
        _ScopedStepConfirmation(
            plan_digest=hashlib.sha256(b"p").hexdigest(),
            step_id="s1",
            tool_name="bad\ud800tool",
            expected_arguments_json=json.dumps({}),
            approver_id="owner",
            expires_at=now + timedelta(minutes=1),
            cancel_event=cancel,
        )
    scope = _ScopedStepConfirmation(
        plan_digest=hashlib.sha256(b"p").hexdigest(),
        step_id="s1",
        tool_name="shell_exec",
        expected_arguments_json=json.dumps({"command": "echo ok"}),
        approver_id="owner",
        expires_at=now + timedelta(minutes=1),
        cancel_event=cancel,
    )
    assert scope.allow("bad\ud800prompt", now=now) is False

    # Cancellation right before _confirm_active_step denies confirmation.
    task = _task(TaskStep(step_id="s1", tool_name="think", tool_arguments={"thought": "hi"}))
    executor = TaskExecutor(
        task,
        capability_policy=CapabilityPolicy(default_deny=True),
        rate_limiter=RateLimiter(),
    )
    executor._active_confirmation = scope
    assert executor.cancel() is True
    assert executor._confirm_active_step(
        "Allow execution of tool 'shell_exec' with args {'command': 'echo ok'}?"
    ) is False


def test_toctou_step_tool_name_mutation_keeps_frozen_result_metadata(monkeypatch):
    step = TaskStep(step_id="s1", tool_name="think", tool_arguments={"thought": "safe"})
    task = _task(step)
    executor = TaskExecutor(
        task,
        capability_policy=CapabilityPolicy(default_deny=True),
        rate_limiter=RateLimiter(),
    )
    orig_pf = executor._run_preflight

    def mutate_after_pf():
        res = orig_pf()
        step.tool_name = "mutated_tool_name"
        return res

    executor._run_preflight = mutate_after_pf
    result = executor.run()

    assert result.success is True
    assert result.step_results[0].tool_name == "think"
    assert result.step_results[0].output == "safe"


def test_cancel_returns_false_after_awaiting_approval(monkeypatch):
    calls: list[str] = []
    _patch_shell_exec(monkeypatch, calls)
    agent_id = "task:cancel-awaiting"
    task = _task(TaskStep(step_id="sh", tool_name="shell_exec", tool_arguments={"command": "echo hi"}))
    executor = TaskExecutor(
        task,
        capability_policy=_shell_policy(agent_id),
        rate_limiter=RateLimiter(),
        agent_id=agent_id,
    )
    res = executor.run()
    assert res.status is TaskStatus.AWAITING_APPROVAL
    assert executor.cancel() is False
    assert calls == []


def test_sanitized_event_bus_handles_cycles_and_wraps_boundary_guard_bus():
    from openjarvis.tasks.executor import _SanitizedToolEventBus

    bus = EventBus(record_history=True)
    wrapper = _SanitizedToolEventBus(bus)
    cyclic: dict = {"name": "ok"}
    cyclic["self"] = cyclic
    sanitized = wrapper._sanitize_value(cyclic)
    assert sanitized["self"] == "[CYCLE]"

    guard = BoundaryGuard(mode="block", bus=bus)
    task = _task(TaskStep(step_id="s1", tool_name="think", tool_arguments={"thought": "hi"}))
    executor = TaskExecutor(
        task,
        capability_policy=CapabilityPolicy(default_deny=True),
        rate_limiter=RateLimiter(),
        boundary_guard=guard,
        bus=bus,
    )
    assert isinstance(executor._boundary_guard._bus, _SanitizedToolEventBus)
    assert guard._bus is bus  # Caller's BoundaryGuard is not mutated.
    executor._boundary_guard._emit_alert("tool:http_request", "api_key=sk-1234567890abcdef")
    assert bus.history
    assert "sk-1234567890abcdef" not in repr(bus.history)
    assert bus.history[-1].data["content_preview"] == "[REDACTED]"


def test_empty_plan_populates_result_error_code_and_message():
    task = Task(user_request="empty", plan=TaskPlan())
    result = _executor(task).run()
    assert result.status is TaskStatus.FAILED
    assert result.error_code == "empty_plan"
    assert result.error_message
    assert task.error_code == "empty_plan"


def test_request_taint_is_seeded_into_single_tool_executor():
    secret = "sk-1234567890abcdef1234567890abcdef"
    task = _task(
        TaskStep(step_id="s1", tool_name="think", tool_arguments={"thought": "check"}),
        user_request=f"Summarize this key {secret}",
    )
    executor = TaskExecutor(
        task,
        capability_policy=CapabilityPolicy(default_deny=True),
        rate_limiter=RateLimiter(),
    )
    assert executor._tool_executor._session_taint is not None
    assert bool(executor._tool_executor._session_taint) is True
