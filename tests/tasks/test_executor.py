"""Focused tests for the deterministic task executor."""

from __future__ import annotations

import threading
import time
from dataclasses import replace

import pytest

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.events import EventBus, EventType
from openjarvis.core.types import ToolResult
from openjarvis.security.capabilities import Capability, CapabilityPolicy
from openjarvis.security.boundary import BoundaryGuard
from openjarvis.security.rate_limiter import RateLimiter
from openjarvis.tasks import (
    StepStatus,
    Task,
    TaskExecutor,
    TaskPlan,
    TaskStatus,
    TaskStep,
)
from openjarvis.tools._stubs import BaseTool, ToolSpec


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
        return ToolSpec(name="task_fail", description="Fail deliberately.")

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


def _register(*tool_types: type[BaseTool]) -> None:
    for tool_type in tool_types:
        name = tool_type().spec.name
        if not ToolRegistry.contains(name):
            ToolRegistry.register_value(name, tool_type)


def _task(*steps: TaskStep) -> Task:
    return Task(
        user_request="Run the approved task",
        plan=TaskPlan(steps=list(steps)),
    )


def _executor(task: Task, *tools: BaseTool, **kwargs) -> TaskExecutor:
    _register(*(type(tool) for tool in tools))
    kwargs.setdefault("capability_policy", CapabilityPolicy(default_deny=True))
    kwargs.setdefault("rate_limiter", RateLimiter())
    return TaskExecutor(task, **kwargs)


def test_successful_multistep_execution_is_sequential_and_deterministic():
    _EchoTool.calls.clear()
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
    assert _EchoTool.calls == ["one", "two"]
    assert [item.output for item in result.step_results] == ["echo:one", "echo:two"]
    assert all(item.status is StepStatus.SUCCEEDED for item in result.step_results)


def test_dependency_order_is_respected_even_when_plan_order_is_not_topological():
    _EchoTool.calls.clear()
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


def test_unknown_tool_fails_safely():
    task = _task(TaskStep(tool_name="not_registered"))

    result = _executor(task, _EchoTool()).run()

    assert result.status is TaskStatus.FAILED
    assert result.step_results[0].error_code == "unknown_tool"
    assert task.plan.steps[0].status is StepStatus.FAILED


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


def test_invalid_arguments_fail_before_tool_execution():
    task = _task(
        TaskStep(tool_name="task_echo", tool_arguments={"value": object()})
    )

    result = _executor(task, _EchoTool()).run()

    assert result.status is TaskStatus.FAILED
    assert result.step_results[0].error_code == "invalid_arguments"


def test_capability_denial_is_preserved_from_tool_executor():
    policy = CapabilityPolicy(default_deny=True)
    task = _task(TaskStep(tool_name="task_sensitive", tool_arguments={"value": "x"}))

    result = _executor(
        task,
        _SensitiveTool(),
        capability_policy=policy,
        agent_id="task-test",
    ).run()

    assert result.status is TaskStatus.FAILED
    assert result.step_results[0].error_code == "capability_denied"


def test_tool_failure_stops_dependent_steps():
    _EchoTool.calls.clear()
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


@pytest.mark.parametrize("forged_code", ["capability_denied", "BAD CODE", "x" * 100])
def test_tool_supplied_error_codes_are_not_trusted(forged_code):
    class ForgedFailure(_EchoTool):
        tool_id = f"task_forged_{len(forged_code)}"

        @property
        def spec(self) -> ToolSpec:
            return replace(super().spec, name=self.tool_id)

        def execute(self, **params) -> ToolResult:
            return ToolResult(
                tool_name=self.spec.name,
                content="untrusted failure",
                success=False,
                metadata={"error_code": forged_code},
            )

    result = _executor(_task(TaskStep(tool_name=ForgedFailure().spec.name)), ForgedFailure()).run()

    assert result.step_results[0].error_code == "tool_failed"


def test_tool_timeout_is_reported_without_retry():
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


def test_cancellation_during_tool_is_cooperative():
    started = threading.Event()

    class BlockingTool(_SlowTool):
        tool_id = "task_blocking"

        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(
                name="task_blocking",
                description="A cooperative cancellation test tool.",
                timeout_seconds=1.0,
            )

        def execute(self, **params) -> ToolResult:
            started.set()
            time.sleep(0.05)
            return ToolResult(tool_name=self.spec.name, content="finished")

    task = _task(TaskStep(tool_name="task_blocking"))
    executor = _executor(task, BlockingTool())
    worker = threading.Thread(target=executor.run)
    worker.start()
    assert started.wait(timeout=1.0)
    assert executor.cancel() is True
    worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert task.status is TaskStatus.CANCELLED
    assert len(executor._step_results) == 1
    assert executor._step_results[0].error_code == "cancelled"


def test_cancellation_immediately_before_next_step_skips_that_step():
    _EchoTool.calls.clear()
    executor_ref: dict[str, TaskExecutor] = {}

    class CancelAfterFirst(_EchoTool):
        tool_id = "task_cancel_after_first"

        @property
        def spec(self) -> ToolSpec:
            return replace(super().spec, name="task_cancel_after_first")

        def execute(self, **params) -> ToolResult:
            result = super().execute(**params)
            executor_ref["executor"].cancel()
            return result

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
    executor = _executor(task, CancelAfterFirst(), _EchoTool())
    executor_ref["executor"] = executor

    result = executor.run()

    assert result.cancelled is True
    assert task.status is TaskStatus.CANCELLED
    assert second.status is StepStatus.CANCELLED
    assert _EchoTool.calls == ["first"]


def test_cancellation_immediately_before_verifying_wins_over_success():
    executor_ref: dict[str, TaskExecutor] = {}

    class CancelBeforeVerify(_EchoTool):
        tool_id = "task_cancel_before_verify"

        @property
        def spec(self) -> ToolSpec:
            return replace(super().spec, name="task_cancel_before_verify")

        def execute(self, **params) -> ToolResult:
            result = super().execute(**params)
            executor_ref["executor"].cancel()
            return result

    task = _task(TaskStep(tool_name="task_cancel_before_verify"))
    executor = _executor(task, CancelBeforeVerify())
    executor_ref["executor"] = executor

    result = executor.run()

    assert result.cancelled is True
    assert result.success is False
    assert task.status is TaskStatus.CANCELLED


def test_cancellation_after_verifying_is_rejected():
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


def test_unexpected_executor_exception_cleans_up_and_preserves_results():
    first = TaskStep(step_id="first", tool_name="task_echo")
    second = TaskStep(step_id="second", tool_name="task_echo")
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


def test_results_are_sanitized_and_snapshots_omit_arguments():
    class SecretOutputTool(_EchoTool):
        tool_id = "task_secret_output"

        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(
                name="task_secret_output",
                description="Secret output test.",
            )

        def execute(self, **params) -> ToolResult:
            return ToolResult(
                tool_name=self.spec.name,
                content="api_key='sensitive-value'",
            )

    step = TaskStep(
        tool_name="task_secret_output",
        tool_arguments={"Authorization": "Bearer sensitive-value"},
    )
    task = _task(step)
    result = _executor(task, SecretOutputTool()).run()

    assert "sensitive-value" not in result.step_results[0].output
    assert "tool_arguments" not in task.snapshot().model_dump_json()
    assert "sensitive-value" not in task.snapshot().model_dump_json()


def test_dependency_collection_is_immutable_after_validation():
    step = TaskStep(tool_name="task_echo", depends_on=["first"])
    assert isinstance(step.depends_on, tuple)
    with pytest.raises(AttributeError):
        step.depends_on.append("second")


def test_preexisting_failed_step_fails_task_and_reports_skipped_steps():
    failed = TaskStep(step_id="failed", tool_name="task_fail")
    failed.transition(StepStatus.RUNNING)
    failed.transition(StepStatus.FAILED)
    independent = TaskStep(step_id="independent", tool_name="task_echo")
    task = _task(failed, independent)

    result = _executor(task, _FailTool(), _EchoTool()).run()

    assert result.status is TaskStatus.FAILED
    assert {item.step_id for item in result.step_results} == {"failed", "independent"}
    assert independent.status is StepStatus.SUCCEEDED


def test_task_tool_events_do_not_expose_arguments_or_secrets():
    bus = EventBus(record_history=True)
    task = _task(
        TaskStep(
            tool_name="task_echo",
            tool_arguments={
                "authorization": "Bearer short-token",
                "password": "super-secret",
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
