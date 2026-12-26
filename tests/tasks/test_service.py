"""Focused tests for Task 3.6.2.1 core TaskService orchestration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import inspect
import json
import secrets
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, Sequence

import pytest

from openjarvis.core.types import Message, ToolResult
from openjarvis.engine._stubs import ResponseFormat
from openjarvis.security.capabilities import Capability, CapabilityPolicy
from openjarvis.security.rate_limiter import RateLimitConfig, RateLimiter
from openjarvis.tasks import (
    DEFAULT_MAX_PENDING_PLANS,
    DEFAULT_PENDING_PLAN_TTL_SECONDS,
    SQLiteTaskStore,
    StepStatus,
    Task,
    TaskPlan,
    TaskService,
    TaskServiceError,
    TaskStatus,
    TaskStep,
)
from openjarvis.tasks.approval import (
    ApprovalVerifier,
    sign_approval_record,
)
from openjarvis.tasks.approval_store import (
    PersistentHMACApprovalVerifier,
    SQLiteTaskApprovalStore,
)
from openjarvis.tasks.planner import planner_response_format
from openjarvis.tasks.store import TaskStoreError
from openjarvis.core.registry import ToolRegistry
from openjarvis.agents.tool_resolver import ensure_registries_populated


class _StubEngine:
    def __init__(self, responses: list[Any], *, reject_response_format: bool = False):
        self._responses = list(responses)
        self._reject_response_format = reject_response_format
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.calls.append(
            {
                "messages": list(messages),
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "kwargs": dict(kwargs),
            }
        )
        if self._reject_response_format and "response_format" in kwargs:
            raise TypeError("generate() got an unexpected keyword argument 'response_format'")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return {"content": item, "usage": {}}


def _policy(grants: dict[str, set[Capability]] | None = None) -> CapabilityPolicy:
    policy = CapabilityPolicy(default_deny=True)
    for agent_id, caps in (grants or {}).items():
        policy.grant(agent_id, *caps)
    return policy


def _limiter() -> RateLimiter:
    return RateLimiter(RateLimitConfig(requests_per_minute=120, burst_size=20))


def _plan_json(
    steps: list[dict[str, Any]],
    summary: str = "Execute requested steps",
) -> str:
    return json.dumps({"kind": "plan", "request_summary": summary, "steps": steps})


def test_submit_task_happy_path_persists_verified_completion_without_args(tmp_path):
    db_path = tmp_path / "tasks.db"
    secret_arg = "SECRET_THOUGHT_ARG_554433"
    engine = _StubEngine(
        [
            _plan_json(
                [
                    {
                        "step_id": "s1",
                        "tool_name": "think",
                        "tool_arguments": {"thought": secret_arg},
                        "depends_on": [],
                        "expected_outcome": "First thought",
                    },
                    {
                        "step_id": "s2",
                        "tool_name": "think",
                        "tool_arguments": {"thought": "step two"},
                        "depends_on": ["s1"],
                        "expected_outcome": "Second thought",
                    },
                ]
            )
        ]
    )

    with SQLiteTaskStore(db_path) as store, TaskService(
        engine=engine,
        model="test-model",
        allowed_tools=["think"],
        store=store,
        capability_policy=_policy(),
        rate_limiter=_limiter(),
    ) as service:
        result = service.submit_task("Think through two steps")
        assert result.outcome == "completed"
        assert result.snapshot is not None
        assert result.snapshot.status is TaskStatus.COMPLETED
        assert result.snapshot.verification_status == "verified"
        assert [s.status for s in result.snapshot.steps] == [
            StepStatus.SUCCEEDED,
            StepStatus.SUCCEEDED,
        ]
        assert result.plan_digest is not None
        assert store.get_plan_digest(result.snapshot.task_id) == result.plan_digest
        assert secret_arg not in result.model_dump_json()
        assert "tool_arguments" not in result.model_dump_json()

        # Confirmed planner_response_format() was passed.
        assert len(engine.calls) == 1
        rf = engine.calls[0]["kwargs"].get("response_format")
        assert isinstance(rf, ResponseFormat)
        assert rf.type == planner_response_format().type
        assert rf.schema == planner_response_format().schema

        # Persisted snapshot reloads cleanly.
        reloaded = service.get_snapshot(result.snapshot.task_id)
        assert reloaded is not None
        assert reloaded.status is TaskStatus.COMPLETED

    raw = db_path.read_bytes()
    wal = Path(f"{db_path}-wal")
    if wal.exists():
        raw += wal.read_bytes()
    assert secret_arg.encode("utf-8") not in raw
    assert b"tool_arguments" not in raw


def test_clarification_and_invalid_plans_create_no_tasks(tmp_path):
    db_path = tmp_path / "tasks.db"
    responses = [
        json.dumps(
            {
                "kind": "clarification",
                "question": "Which note should I summarize?",
                "missing_information": ["note title"],
            }
        ),
        "not valid json at all",
        _plan_json(
            [
                {
                    "step_id": "s1",
                    "tool_name": "invented_tool",
                    "tool_arguments": {},
                }
            ]
        ),
        _plan_json(
            [
                {
                    "step_id": "s1",
                    "tool_name": "think",
                    "tool_arguments": {"unexpected": "field"},
                }
            ]
        ),
    ]
    engine = _StubEngine(responses)

    with SQLiteTaskStore(db_path) as store, TaskService(
        engine=engine,
        model="test-model",
        allowed_tools=["think"],
        store=store,
        capability_policy=_policy(),
        rate_limiter=_limiter(),
    ) as service:
        r_clar = service.submit_task("Summarize it")
        assert r_clar.outcome == "clarification"
        assert r_clar.clarification is not None
        assert r_clar.clarification.question == "Which note should I summarize?"
        assert r_clar.snapshot is None

        r_parse = service.submit_task("Bad JSON")
        assert r_parse.outcome == "rejected"
        assert r_parse.error_code == "planner_parse_error"

        r_tool = service.submit_task("Use fake tool")
        assert r_tool.outcome == "rejected"
        assert r_tool.error_code == "invalid_plan"

        r_args = service.submit_task("Bad args")
        assert r_args.outcome == "rejected"
        assert r_args.error_code == "invalid_plan"

        assert store.count_tasks() == 0


def test_denied_preflight_and_awaiting_approval_execute_zero_tools(tmp_path):
    db_path = tmp_path / "tasks.db"
    shell_plan = _plan_json(
        [
            {
                "step_id": "s1",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo should_not_run"},
                "expected_outcome": "Never runs without auth",
            }
        ]
    )
    engine = _StubEngine([shell_plan, shell_plan])

    with SQLiteTaskStore(db_path) as store:
        # Case 1: no CODE_EXECUTE grant -> BLOCKED
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=_policy(),
            rate_limiter=_limiter(),
        ) as svc_denied:
            r_denied = svc_denied.submit_task("Run echo", agent_id="agent-denied")
            assert r_denied.outcome == "blocked"
            assert r_denied.snapshot is not None
            assert r_denied.snapshot.status is TaskStatus.BLOCKED
            assert "should_not_run" not in r_denied.model_dump_json()

        # Case 2: CODE_EXECUTE granted, no approval -> AWAITING_APPROVAL
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=_policy({"agent-await": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
        ) as svc_await:
            r_await = svc_await.submit_task("Run echo", agent_id="agent-await")
            assert r_await.outcome == "awaiting_approval"
            assert r_await.snapshot is not None
            assert r_await.snapshot.status is TaskStatus.AWAITING_APPROVAL
            assert r_await.approval_step_ids == ("s1",)
            assert r_await.plan_digest is not None
            assert store.get_plan_digest(r_await.snapshot.task_id) == r_await.plan_digest
            assert "should_not_run" not in r_await.model_dump_json()


def test_verification_failure_and_execution_failure_persist_failed_no_retry(tmp_path):
    db_path = tmp_path / "tasks.db"
    think_plan = _plan_json(
        [
            {
                "step_id": "s1",
                "tool_name": "think",
                "tool_arguments": {"thought": "check me"},
            }
        ]
    )
    engine = _StubEngine([think_plan])

    with SQLiteTaskStore(db_path) as store, TaskService(
        engine=engine,
        model="test-model",
        allowed_tools=["think"],
        store=store,
        capability_policy=_policy(),
        rate_limiter=_limiter(),
        step_verifiers={"s1": lambda _step, _res: False},
    ) as service:
        r_ver = service.submit_task("Verify should fail")
        assert r_ver.outcome == "failed"
        assert r_ver.snapshot is not None
        assert r_ver.snapshot.status is TaskStatus.FAILED
        assert r_ver.snapshot.verification_status == "failed"
        assert len(engine.calls) == 1  # No automatic retry.

    # Execution failure via rate limiter denying step s1 (burst=0 -> denied).
    db_path2 = tmp_path / "tasks_exec_fail.db"
    engine2 = _StubEngine([think_plan])
    with SQLiteTaskStore(db_path2) as store2, TaskService(
        engine=engine2,
        model="test-model",
        allowed_tools=["think"],
        store=store2,
        capability_policy=_policy(),
        rate_limiter=RateLimiter(
            RateLimitConfig(requests_per_minute=1, burst_size=0, enabled=True)
        ),
    ) as service2:
        r_fail = service2.submit_task("Should fail rate limit")
        assert r_fail.outcome == "failed"
        assert r_fail.snapshot is not None
        assert r_fail.snapshot.status is TaskStatus.FAILED
        assert r_fail.snapshot.steps[0].status is StepStatus.FAILED
        assert len(engine2.calls) == 1


def test_startup_recovery_cancellation_secret_redaction_and_fallback(tmp_path):
    db_path = tmp_path / "tasks.db"

    # Seed an interrupted RUNNING task before constructing TaskService.
    interrupted = Task(
        task_id="t_interrupted",
        user_request="Previously running task",
        plan=TaskPlan(steps=(TaskStep(step_id="s1", tool_name="think"),)),
    )
    interrupted.transition(TaskStatus.PLANNING)
    interrupted.transition(TaskStatus.RUNNING)
    interrupted.transition_step("s1", StepStatus.RUNNING)
    with SQLiteTaskStore(db_path) as pre_store:
        pre_store.create_task(interrupted)

    bearer = "super-secret-token-xyz-123"
    engine = _StubEngine(
        [
            _plan_json(
                [
                    {
                        "step_id": "s1",
                        "tool_name": "think",
                        "tool_arguments": {"thought": f"Bearer {bearer}"},
                    }
                ]
            ),
            _plan_json(
                [
                    {
                        "step_id": "s1",
                        "tool_name": "think",
                        "tool_arguments": {"thought": "cancelled"},
                    }
                ]
            ),
        ],
        reject_response_format=True,
    )

    with SQLiteTaskStore(db_path) as store, TaskService(
        engine=engine,
        model="test-model",
        allowed_tools=["think"],
        store=store,
        capability_policy=_policy(),
        rate_limiter=_limiter(),
    ) as service:
        assert service.recovered_on_startup == 1
        rec_snap = service.get_snapshot("t_interrupted")
        assert rec_snap is not None
        assert rec_snap.status is TaskStatus.FAILED
        assert rec_snap.error_code == "interrupted_on_restart"

        # response_format TypeError falls back cleanly for planning only.
        r_ok = service.submit_task(f"Check Authorization: Bearer {bearer}")
        assert r_ok.outcome == "completed"
        assert bearer not in r_ok.model_dump_json()
        assert len(engine.calls) == 2  # 1st with response_format, 2nd fallback

        # Pre-set cancel_event prevents task creation and execution.
        preset = threading.Event()
        preset.set()
        r_cancel = service.submit_task("Do not run", cancel_event=preset)
        assert r_cancel.outcome == "cancelled"
        assert r_cancel.snapshot is None

    # Closed service rejects new submissions.
    with pytest.raises(TaskServiceError) as e_closed:
        service.submit_task("After close")
    assert e_closed.value.code == "service_closed"

    raw = db_path.read_bytes()
    wal = Path(f"{db_path}-wal")
    if wal.exists():
        raw += wal.read_bytes()
    assert bearer.encode("utf-8") not in raw


def test_constructor_rejects_unsafe_configuration(tmp_path):
    store = SQLiteTaskStore(tmp_path / "tasks.db")
    engine = _StubEngine([])
    try:
        with pytest.raises(ValueError):
            TaskService(
                engine=engine,
                model="test-model",
                allowed_tools=[],
                store=store,
                capability_policy=_policy(),
                rate_limiter=_limiter(),
            )
        with pytest.raises(ValueError):
            TaskService(
                engine=engine,
                model="test-model",
                allowed_tools=["think", "think"],
                store=store,
                capability_policy=_policy(),
                rate_limiter=_limiter(),
            )
        with pytest.raises(ValueError):
            TaskService(
                engine=engine,
                model="test-model",
                allowed_tools=["think"],
                store=store,
                capability_policy=CapabilityPolicy(default_deny=False),
                rate_limiter=_limiter(),
            )
        with pytest.raises(TypeError):
            TaskService(
                engine=engine,
                model="test-model",
                allowed_tools=["think"],
                store=store,
                capability_policy=_policy(),
                rate_limiter=None,
            )
    finally:
        store.close()


def test_external_cancellation_during_verification_is_preserved(tmp_path):
    db_path = tmp_path / "tasks.db"
    think_plan = _plan_json(
        [
            {
                "step_id": "s1",
                "tool_name": "think",
                "tool_arguments": {"thought": "race me"},
            }
        ]
    )
    engine = _StubEngine([think_plan])

    with SQLiteTaskStore(db_path) as store:
        def _cancel_externally(_step, _res) -> bool:
            snaps = store.list_snapshots()
            assert len(snaps) == 1
            store.cancel_task(snaps[0].task_id)
            return True

        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["think"],
            store=store,
            capability_policy=_policy(),
            rate_limiter=_limiter(),
            step_verifiers={"s1": _cancel_externally},
        ) as service:
            res = service.submit_task("Cancel externally during verify")
            assert res.outcome == "cancelled"
            assert res.snapshot is not None
            assert res.snapshot.status is TaskStatus.CANCELLED
            assert store.get_snapshot(res.snapshot.task_id).status is TaskStatus.CANCELLED


# ---------------------------------------------------------------------------
# Task 3.6.2.2: Approval Resumption + Bounded Cache + Cancellation
# ---------------------------------------------------------------------------

def _signing_key(seed: int = 1) -> bytes:
    return bytes((seed + i * 7) % 256 for i in range(32))


def _sign_for(
    key: bytes,
    *,
    plan_digest: str,
    agent_id: str,
    approver_id: str = "owner",
    issued_at: datetime | None = None,
    expires_at: datetime | None = None,
    nonce: str | None = None,
    approval_id: str | None = None,
):
    now = datetime.now(timezone.utc)
    issued = issued_at if issued_at is not None else now
    expires = expires_at if expires_at is not None else (issued + timedelta(minutes=5))
    return sign_approval_record(
        signing_key=key,
        approval_id=approval_id or f"apr_{secrets.token_hex(6)}",
        plan_digest=plan_digest,
        agent_id=agent_id,
        approver_id=approver_id,
        issued_at=issued,
        expires_at=expires,
        nonce=nonce or secrets.token_hex(16),
    )


def _stub_shell_exec(monkeypatch: pytest.MonkeyPatch, calls: list[str], hook=None) -> None:
    ensure_registries_populated()
    shell_cls = ToolRegistry.get("shell_exec")

    def _exec(self, **params):
        cmd = params["command"]
        if hook is not None:
            hook(cmd)
        calls.append(cmd)
        return ToolResult(tool_name="shell_exec", content=f"ran:{cmd}")

    monkeypatch.setattr(shell_cls, "execute", _exec)


def _shell_plan(command: str = "echo approved") -> str:
    return _plan_json(
        [
            {
                "step_id": "sh",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": command},
                "expected_outcome": "Run approved command",
            }
        ]
    )


def test_resume_task_happy_path_single_and_multistep_dependency(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(11)
    secret_cmd = "echo SECRET_CMD_998877"
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    engine = _StubEngine(
        [
            _shell_plan(secret_cmd),
            _plan_json(
                [
                    {
                        "step_id": "prep",
                        "tool_name": "think",
                        "tool_arguments": {"thought": "prepare step"},
                        "depends_on": [],
                        "expected_outcome": "Prepared",
                    },
                    {
                        "step_id": "sh",
                        "tool_name": "shell_exec",
                        "tool_arguments": {"command": "echo after-think"},
                        "depends_on": ["prep"],
                        "expected_outcome": "Executed after prep",
                    },
                ]
            ),
        ]
    )

    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        policy = _policy({"agent-1": {Capability.CODE_EXECUTE}})
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["think", "shell_exec"],
            store=store,
            capability_policy=policy,
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            # 1. Single-step awaiting approval -> resume -> completed.
            paused = service.submit_task("Run single command", agent_id="agent-1")
            assert paused.outcome == "awaiting_approval"
            assert paused.snapshot is not None
            assert paused.snapshot.status is TaskStatus.AWAITING_APPROVAL
            assert paused.approval_step_ids == ("sh",)
            assert calls == []
            assert service.pending_plan_count == 1
            assert secret_cmd not in paused.model_dump_json()

            approval = _sign_for(key, plan_digest=paused.plan_digest, agent_id="agent-1")
            resumed = service.resume_task(
                paused.snapshot.task_id,
                approval,
                agent_id="agent-1",
            )
            assert resumed.outcome == "completed"
            assert resumed.snapshot is not None
            assert resumed.snapshot.status is TaskStatus.COMPLETED
            assert resumed.snapshot.verification_status == "verified"
            assert resumed.snapshot.steps[0].status is StepStatus.SUCCEEDED
            assert calls == [secret_cmd]
            assert service.pending_plan_count == 0
            assert secret_cmd not in resumed.model_dump_json()

            # Second resume attempt on completed task fails closed without re-executing.
            second = service.resume_task(
                paused.snapshot.task_id,
                _sign_for(key, plan_digest=paused.plan_digest, agent_id="agent-1"),
                agent_id="agent-1",
            )
            assert second.outcome == "rejected"
            assert second.error_code == "invalid_state"
            assert calls == [secret_cmd]

            # 2. Multi-step plan where approval-gated step depends on PENDING step.
            paused_multi = service.submit_task("Think then run", agent_id="agent-1")
            assert paused_multi.outcome == "awaiting_approval"
            assert paused_multi.approval_step_ids == ("sh",)
            assert [s.status for s in paused_multi.snapshot.steps] == [
                StepStatus.PENDING,
                StepStatus.AWAITING_APPROVAL,
            ]
            assert calls == [secret_cmd]

            resumed_multi = service.resume_task(
                paused_multi.snapshot.task_id,
                _sign_for(key, plan_digest=paused_multi.plan_digest, agent_id="agent-1"),
                agent_id="agent-1",
            )
            assert resumed_multi.outcome == "completed"
            assert resumed_multi.snapshot is not None
            assert resumed_multi.snapshot.status is TaskStatus.COMPLETED
            assert [s.status for s in resumed_multi.snapshot.steps] == [
                StepStatus.SUCCEEDED,
                StepStatus.SUCCEEDED,
            ]
            assert calls == [secret_cmd, "echo after-think"]

    for db_file in (tasks_db, approvals_db):
        raw = db_file.read_bytes()
        wal = Path(f"{db_file}-wal")
        if wal.exists():
            raw += wal.read_bytes()
        assert secret_cmd.encode("utf-8") not in raw
        assert b"tool_arguments" not in raw


def test_resume_rejects_forged_untrusted_wrong_binding_and_expired_approvals(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(22)
    wrong_key = _signing_key(99)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    engine = _StubEngine([_shell_plan("echo protected")])
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=_policy({"agent-a": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            paused = service.submit_task("Run protected", agent_id="agent-a")
            assert paused.outcome == "awaiting_approval"
            tid = paused.snapshot.task_id
            digest = paused.plan_digest

            # Wrong signing key (forged).
            r_forged = service.resume_task(
                tid,
                _sign_for(wrong_key, plan_digest=digest, agent_id="agent-a"),
            )
            assert r_forged.outcome == "rejected"
            assert r_forged.error_code == "invalid_signature"
            assert r_forged.snapshot.status is TaskStatus.AWAITING_APPROVAL

            # Untrusted approver.
            r_untrusted = service.resume_task(
                tid,
                _sign_for(
                    key, plan_digest=digest, agent_id="agent-a", approver_id="mallory"
                ),
            )
            assert r_untrusted.outcome == "rejected"
            assert r_untrusted.error_code == "untrusted_approver"

            # Plan digest mismatch in approval.
            r_digest = service.resume_task(
                tid,
                _sign_for(key, plan_digest="0" * 64, agent_id="agent-a"),
            )
            assert r_digest.outcome == "rejected"
            assert r_digest.error_code == "plan_digest_mismatch"

            # Wrong agent_id in approval record.
            r_agent_rec = service.resume_task(
                tid,
                _sign_for(key, plan_digest=digest, agent_id="agent-other"),
            )
            assert r_agent_rec.outcome == "rejected"
            assert r_agent_rec.error_code == "agent_id_mismatch"

            # Wrong caller agent_id argument.
            r_agent_arg = service.resume_task(
                tid,
                _sign_for(key, plan_digest=digest, agent_id="agent-a"),
                agent_id="agent-other",
            )
            assert r_agent_arg.outcome == "rejected"
            assert r_agent_arg.error_code == "agent_id_mismatch"

            # Already expired approval.
            past = datetime.now(timezone.utc) - timedelta(minutes=10)
            expired_rec = _sign_for(
                key,
                plan_digest=digest,
                agent_id="agent-a",
                issued_at=past,
                expires_at=past + timedelta(minutes=1),
            )
            r_exp = service.resume_task(tid, expired_rec)
            assert r_exp.outcome == "rejected"
            assert r_exp.error_code == "expired"

            # Spoofed past internal clock cannot resurrect an already-expired approval.
            orig_clock = service._clock
            service._clock = lambda: past + timedelta(seconds=10)
            r_exp_spoof = service.resume_task(tid, expired_rec)
            assert r_exp_spoof.outcome == "rejected"
            assert r_exp_spoof.error_code == "expired"

            # Internal clock advanced past expires_at rejects even a fresh approval.
            fresh_short = _sign_for(
                key,
                plan_digest=digest,
                agent_id="agent-a",
                expires_at=datetime.now(timezone.utc) + timedelta(seconds=30),
            )
            service._clock = lambda: datetime.now(timezone.utc) + timedelta(seconds=45)
            r_future = service.resume_task(tid, fresh_short)
            assert r_future.outcome == "rejected"
            assert r_future.error_code == "expired"
            service._clock = orig_clock

            # Zero tool executions across every invalid attempt; valid approval still works!
            assert calls == []
            assert service.pending_plan_count == 1
            r_ok = service.resume_task(tid, fresh_short, agent_id="agent-a")
            assert r_ok.outcome == "completed"
            assert calls == ["echo protected"]


def test_replayed_approval_rejected_across_tasks_and_restarts(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(33)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    engine = _StubEngine([_shell_plan("echo same"), _shell_plan("echo same")])
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            p1 = service.submit_task("Run same command", agent_id="agent-1")
            p2 = service.submit_task("Run same command", agent_id="agent-1")
            assert p1.plan_digest == p2.plan_digest

            shared_approval = _sign_for(
                key, plan_digest=p1.plan_digest, agent_id="agent-1"
            )
            r1 = service.resume_task(p1.snapshot.task_id, shared_approval)
            assert r1.outcome == "completed"
            assert calls == ["echo same"]

            # Replay on second identical pending task fails closed.
            r2 = service.resume_task(p2.snapshot.task_id, shared_approval)
            assert r2.outcome == "rejected"
            assert r2.error_code == "nonce_replayed"
            assert r2.snapshot.status is TaskStatus.AWAITING_APPROVAL
            assert calls == ["echo same"]

    # Even after restarting TaskService + stores, replaying the consumed nonce fails.
    engine2 = _StubEngine([_shell_plan("echo same")])
    with SQLiteTaskStore(tasks_db) as store2, SQLiteTaskApprovalStore(approvals_db) as appr_store2:
        verifier2 = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store2,
        )
        with TaskService(
            engine=engine2,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store2,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier2,
        ) as service2:
            p3 = service2.submit_task("Run same command", agent_id="agent-1")
            r3 = service2.resume_task(p3.snapshot.task_id, shared_approval)
            assert r3.outcome == "rejected"
            assert r3.error_code == "nonce_replayed"
            assert calls == ["echo same"]


def test_resume_revalidation_detects_tampered_digest_topology_catalog_and_capability(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(44)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    engine = _StubEngine(
        [
            _shell_plan("echo c1"),
            _shell_plan("echo c2"),
            _shell_plan("echo c3"),
            _shell_plan("echo c4"),
        ]
    )
    policy = _policy({"agent-1": {Capability.CODE_EXECUTE}})
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=policy,
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            # 1. Tampered plan_digest in SQLite DB.
            p1 = service.submit_task("Cmd 1", agent_id="agent-1")
            conn = sqlite3.connect(tasks_db)
            conn.execute(
                "UPDATE tasks SET plan_digest = ? WHERE task_id = ?",
                ("f" * 64, p1.snapshot.task_id),
            )
            conn.commit()
            conn.close()
            r1 = service.resume_task(
                p1.snapshot.task_id,
                _sign_for(key, plan_digest=p1.plan_digest, agent_id="agent-1"),
            )
            assert r1.outcome == "rejected"
            assert r1.error_code == "plan_digest_mismatch"

            # 2. Tampered user_request in SQLite DB.
            p2 = service.submit_task("Cmd 2", agent_id="agent-1")
            conn = sqlite3.connect(tasks_db)
            conn.execute(
                "UPDATE tasks SET user_request = ? WHERE task_id = ?",
                ("Tampered request", p2.snapshot.task_id),
            )
            conn.commit()
            conn.close()
            r2 = service.resume_task(
                p2.snapshot.task_id,
                _sign_for(key, plan_digest=p2.plan_digest, agent_id="agent-1"),
            )
            assert r2.outcome == "rejected"
            assert r2.error_code == "plan_mismatch"

            # 3. Allowlisted catalog changed (tool removed) -> BLOCKED.
            p3 = service.submit_task("Cmd 3", agent_id="agent-1")
            service._allowed_tools = ("think",)
            r3 = service.resume_task(
                p3.snapshot.task_id,
                _sign_for(key, plan_digest=p3.plan_digest, agent_id="agent-1"),
            )
            assert r3.outcome == "blocked"
            assert r3.snapshot.status is TaskStatus.BLOCKED
            assert r3.snapshot.current_step_id is None
            service._allowed_tools = ("shell_exec",)

            # 4. Capability denied while awaiting approval -> BLOCKED.
            p4 = service.submit_task("Cmd 4", agent_id="agent-1")
            policy.deny("agent-1", Capability.CODE_EXECUTE)
            r4 = service.resume_task(
                p4.snapshot.task_id,
                _sign_for(key, plan_digest=p4.plan_digest, agent_id="agent-1"),
            )
            assert r4.outcome == "blocked"
            assert r4.snapshot.status is TaskStatus.BLOCKED
            assert service.pending_plan_count == 0
            assert calls == []


def test_pending_plan_cache_expiry_eviction_and_bounds(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(55)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    engine = _StubEngine(
        [
            _shell_plan("echo one"),
            _shell_plan("echo two"),
            _shell_plan("echo three"),
        ]
    )
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier,
            pending_plan_ttl_seconds=10,
            max_pending_plans=2,
        ) as service:
            p1 = service.submit_task("One", agent_id="agent-1")
            p2 = service.submit_task("Two", agent_id="agent-1")
            assert service.pending_plan_count == 2

            # Inserting p3 evicts oldest entry (p1).
            p3 = service.submit_task("Three", agent_id="agent-1")
            assert service.pending_plan_count == 2

            r_evicted = service.resume_task(
                p1.snapshot.task_id,
                _sign_for(key, plan_digest=p1.plan_digest, agent_id="agent-1"),
            )
            assert r_evicted.outcome == "rejected"
            assert r_evicted.error_code == "pending_plan_unavailable"
            assert r_evicted.snapshot.status is TaskStatus.AWAITING_APPROVAL

            # Advancing internal clock past TTL expires p2.
            orig_clock = service._clock
            service._clock = lambda: datetime.now(timezone.utc) + timedelta(seconds=15)
            r_expired = service.resume_task(
                p2.snapshot.task_id,
                _sign_for(key, plan_digest=p2.plan_digest, agent_id="agent-1"),
            )
            service._clock = orig_clock
            assert r_expired.outcome == "rejected"
            assert r_expired.error_code == "pending_plan_expired"
            assert r_expired.snapshot.status is TaskStatus.AWAITING_APPROVAL
            assert service.pending_plan_count == 0
            assert calls == []

            # p3 was also expired by the prune above; zero executions occurred.
            r_p3 = service.resume_task(
                p3.snapshot.task_id,
                _sign_for(key, plan_digest=p3.plan_digest, agent_id="agent-1"),
            )
            assert r_p3.outcome == "rejected"
            assert r_p3.error_code == "pending_plan_unavailable"
            assert calls == []

        # Invalid cache bounds rejected fail-closed.
        with pytest.raises(ValueError):
            TaskService(
                engine=engine,
                model="test-model",
                allowed_tools=["shell_exec"],
                store=store,
                capability_policy=_policy(),
                rate_limiter=_limiter(),
                pending_plan_ttl_seconds=0,
            )
        with pytest.raises(ValueError):
            TaskService(
                engine=engine,
                model="test-model",
                allowed_tools=["shell_exec"],
                store=store,
                capability_policy=_policy(),
                rate_limiter=_limiter(),
                max_pending_plans=True,  # type: ignore[arg-type]
            )
    assert DEFAULT_PENDING_PLAN_TTL_SECONDS > 0
    assert DEFAULT_MAX_PENDING_PLANS > 0


def test_restart_recovery_preserves_awaiting_without_auto_execution_or_cached_args(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(66)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    engine = _StubEngine([_shell_plan("echo never-after-restart")])
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            paused = service.submit_task("Pause before restart", agent_id="agent-1")
            assert paused.outcome == "awaiting_approval"
            tid = paused.snapshot.task_id
            digest = paused.plan_digest
            assert service.pending_plan_count == 1
        assert service.pending_plan_count == 0

    # Also seed an interrupted RUNNING task before restart.
    with SQLiteTaskStore(tasks_db) as seed_store:
        running = Task(
            task_id="t_running_crash",
            user_request="Interrupted task",
            plan=TaskPlan(steps=(TaskStep(step_id="s1", tool_name="think"),)),
        )
        running.transition(TaskStatus.PLANNING)
        running.transition(TaskStatus.RUNNING)
        running.transition_step("s1", StepStatus.RUNNING)
        seed_store.create_task(running)

    with SQLiteTaskStore(tasks_db) as store2, SQLiteTaskApprovalStore(approvals_db) as appr_store2:
        verifier2 = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store2,
        )
        with TaskService(
            engine=_StubEngine([]),
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store2,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier2,
        ) as service2:
            assert service2.recovered_on_startup == 1
            assert service2.get_snapshot("t_running_crash").status is TaskStatus.FAILED
            assert service2.get_snapshot(tid).status is TaskStatus.AWAITING_APPROVAL
            assert calls == []

            # Cannot resume after restart because tool_arguments were never persisted.
            res = service2.resume_task(
                tid,
                _sign_for(key, plan_digest=digest, agent_id="agent-1"),
            )
            assert res.outcome == "rejected"
            assert res.error_code == "pending_plan_unavailable"
            assert res.snapshot.status is TaskStatus.AWAITING_APPROVAL
            assert calls == []


def test_cancellation_and_concurrent_resume_races(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(77)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    engine = _StubEngine(
        [
            _shell_plan("echo cancel-me"),
            _shell_plan("echo race-cancel"),
            _shell_plan("echo race-double"),
        ]
    )

    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        base_verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )

        # Wrap verifier with optional hook to simulate concurrent cancel during verify.
        verify_entered = threading.Event()
        allow_verify_finish = threading.Event()
        use_hook = {"enabled": False}

        class _HookVerifier:
            def verify(
                self,
                record,
                *,
                expected_plan_digest: str,
                expected_agent_id: str,
                now: datetime | None = None,
            ):
                if use_hook["enabled"]:
                    verify_entered.set()
                    allow_verify_finish.wait(timeout=5)
                return base_verifier.verify(
                    record,
                    expected_plan_digest=expected_plan_digest,
                    expected_agent_id=expected_agent_id,
                    now=now,
                )

        assert isinstance(_HookVerifier(), ApprovalVerifier)

        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=_HookVerifier(),
        ) as service:
            # 1. Cancel pending task directly.
            p1 = service.submit_task("Cancel while pending", agent_id="agent-1")
            cancelled_snap = service.cancel_task(p1.snapshot.task_id)
            assert cancelled_snap is not None
            assert cancelled_snap.status is TaskStatus.CANCELLED
            assert service.pending_plan_count == 0
            r1 = service.resume_task(
                p1.snapshot.task_id,
                _sign_for(key, plan_digest=p1.plan_digest, agent_id="agent-1"),
            )
            assert r1.outcome == "cancelled"
            assert calls == []

            # 2. Concurrent cancel_task() during resume_task() approval verification.
            p2 = service.submit_task("Race cancel vs resume", agent_id="agent-1")
            approval_p2 = _sign_for(key, plan_digest=p2.plan_digest, agent_id="agent-1")
            use_hook["enabled"] = True
            holder: dict[str, Any] = {}

            t_resume = threading.Thread(
                target=lambda: holder.setdefault(
                    "res",
                    service.resume_task(p2.snapshot.task_id, approval_p2),
                )
            )
            t_resume.start()
            assert verify_entered.wait(timeout=5)
            snap_p2 = service.cancel_task(p2.snapshot.task_id)
            assert snap_p2 is not None
            assert snap_p2.status is TaskStatus.CANCELLED
            allow_verify_finish.set()
            t_resume.join(timeout=5)
            assert holder["res"].outcome == "cancelled"
            assert store.get_snapshot(p2.snapshot.task_id).status is TaskStatus.CANCELLED
            assert calls == []
            use_hook["enabled"] = False

            # 3. Concurrent double resume_task() executes at most once.
            p3 = service.submit_task("Race double resume", agent_id="agent-1")
            a3_1 = _sign_for(key, plan_digest=p3.plan_digest, agent_id="agent-1")
            a3_2 = _sign_for(key, plan_digest=p3.plan_digest, agent_id="agent-1")
            barrier = threading.Barrier(2)
            results: list[Any] = []
            res_lock = threading.Lock()

            def _worker(rec):
                barrier.wait()
                out = service.resume_task(p3.snapshot.task_id, rec)
                with res_lock:
                    results.append(out)

            tw1 = threading.Thread(target=_worker, args=(a3_1,))
            tw2 = threading.Thread(target=_worker, args=(a3_2,))
            tw1.start()
            tw2.start()
            tw1.join(timeout=5)
            tw2.join(timeout=5)

            outcomes = sorted(r.outcome for r in results)
            assert outcomes == ["completed", "rejected"]
            assert calls == ["echo race-double"]


def test_store_awaiting_to_pending_reset_guard_is_strict(tmp_path):
    db_path = tmp_path / "tasks.db"
    with SQLiteTaskStore(db_path) as store:
        t = Task(
            task_id="t_guard",
            user_request="Dep guard",
            plan=TaskPlan(
                steps=(
                    TaskStep(step_id="s1", tool_name="think"),
                    TaskStep(step_id="s2", tool_name="shell_exec", depends_on=("s1",)),
                )
            ),
        )
        store.create_task(t)
        t.transition(TaskStatus.PLANNING)
        store.save_state(t, expected_version=1)
        t.transition_step("s2", StepStatus.AWAITING_APPROVAL)
        t.transition(TaskStatus.AWAITING_APPROVAL)
        store.save_state(t, expected_version=2)

        # Illegal: reset AWAITING_APPROVAL -> PENDING while task stays AWAITING_APPROVAL.
        bad_stay = t.model_copy(deep=True)
        object.__setattr__(bad_stay.plan.steps[1], "status", StepStatus.PENDING)
        with pytest.raises(TaskStoreError) as exc_stay:
            store.save_state(bad_stay, expected_version=3)
        assert exc_stay.value.code == "invalid_transition"

        # Legal: atomic AWAITING_APPROVAL -> RUNNING resets dependent s2 -> PENDING.
        good_run = t.model_copy(deep=True)
        object.__setattr__(good_run, "status", TaskStatus.RUNNING)
        object.__setattr__(good_run.plan.steps[1], "status", StepStatus.PENDING)
        snap = store.save_state(good_run, expected_version=3)
        assert snap.status is TaskStatus.RUNNING
        assert [s.status for s in snap.steps] == [StepStatus.PENDING, StepStatus.PENDING]

        # Illegal: root step (no deps) cannot reset AWAITING_APPROVAL -> PENDING.
        t_root = Task(
            task_id="t_root_guard",
            user_request="Root guard",
            plan=TaskPlan(steps=(TaskStep(step_id="r1", tool_name="shell_exec"),)),
        )
        store.create_task(t_root)
        t_root.transition(TaskStatus.PLANNING)
        store.save_state(t_root, expected_version=1)
        t_root.transition_step("r1", StepStatus.AWAITING_APPROVAL)
        t_root.transition(TaskStatus.AWAITING_APPROVAL)
        store.save_state(t_root, expected_version=2)

        bad_root = t_root.model_copy(deep=True)
        object.__setattr__(bad_root, "status", TaskStatus.RUNNING)
        object.__setattr__(bad_root.plan.steps[0], "status", StepStatus.PENDING)
        with pytest.raises(TaskStoreError) as exc_root:
            store.save_state(bad_root, expected_version=3)
        assert exc_root.value.code == "invalid_transition"


def test_resume_default_agent_id_binding_and_softened_policy_still_verifies(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(88)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    # Submit without explicit agent_id -> bound to f"task:{task_id}".
    engine = _StubEngine([_shell_plan("echo bound")])
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        policy = _policy({"_default": {Capability.CODE_EXECUTE}})

        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=policy,
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            paused = service.submit_task("Default agent binding")
            assert paused.outcome == "awaiting_approval"
            tid = paused.snapshot.task_id
            default_agent = f"task:{tid}"

            # Approval bound to another agent fails.
            bad = service.resume_task(
                tid,
                _sign_for(key, plan_digest=paused.plan_digest, agent_id="other"),
            )
            assert bad.outcome == "rejected"
            assert bad.error_code == "agent_id_mismatch"
            assert calls == []

            # Even if preflight policy softens to ALLOWED on resume, approval is still enforced.
            import openjarvis.tasks.service as svc_mod
            from openjarvis.tasks.preflight import PreflightResult, PreflightStatus

            orig_preflight = svc_mod.run_security_preflight
            monkeypatch.setattr(
                svc_mod,
                "run_security_preflight",
                lambda *args, **kwargs: PreflightResult(
                    status=PreflightStatus.ALLOWED,
                    allowed=True,
                    requires_approval=False,
                    agent_id=default_agent,
                    plan_digest=paused.plan_digest,
                ),
            )
            bad_forged = service.resume_task(
                tid,
                _sign_for(
                    _signing_key(99),
                    plan_digest=paused.plan_digest,
                    agent_id=default_agent,
                ),
            )
            assert bad_forged.outcome == "rejected"
            assert bad_forged.error_code == "invalid_signature"
            assert calls == []
            monkeypatch.setattr(svc_mod, "run_security_preflight", orig_preflight)

            # Approval bound to exact `task:{tid}` succeeds.
            ok = service.resume_task(
                tid,
                _sign_for(key, plan_digest=paused.plan_digest, agent_id=default_agent),
            )
            assert ok.outcome == "completed"
            assert calls == ["echo bound"]


# ---------------------------------------------------------------------------
# Security Review Regression Tests (Findings 1-6)
# ---------------------------------------------------------------------------

def test_regression_finding1_tampered_non_awaiting_step_status_rejected(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(101)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    multi_plan = _plan_json(
        [
            {
                "step_id": "prep",
                "tool_name": "think",
                "tool_arguments": {"thought": "prep"},
                "depends_on": [],
            },
            {
                "step_id": "sh",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo should-not-run"},
                "depends_on": ["prep"],
            },
        ]
    )
    engine = _StubEngine([multi_plan, multi_plan])
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["think", "shell_exec"],
            store=store,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            # Tamper non-awaiting step prep -> succeeded.
            p1 = service.submit_task("Tamper succeeded", agent_id="agent-1")
            conn = sqlite3.connect(tasks_db)
            conn.execute(
                "UPDATE task_steps SET status = 'succeeded' WHERE task_id = ? AND step_id = 'prep'",
                (p1.snapshot.task_id,),
            )
            conn.commit()
            conn.close()

            approval_1 = _sign_for(key, plan_digest=p1.plan_digest, agent_id="agent-1")
            r1 = service.resume_task(p1.snapshot.task_id, approval_1)
            assert r1.outcome == "rejected"
            assert r1.error_code == "plan_mismatch"
            assert service.pending_plan_count == 0
            assert calls == []

            # Tamper non-awaiting step prep -> failed.
            p2 = service.submit_task("Tamper failed", agent_id="agent-1")
            conn = sqlite3.connect(tasks_db)
            conn.execute(
                "UPDATE task_steps SET status = 'failed' WHERE task_id = ? AND step_id = 'prep'",
                (p2.snapshot.task_id,),
            )
            conn.commit()
            conn.close()

            # Approval nonce from p1 was NOT consumed before rejection, so it still works
            # against a clean identical plan once the tampered task is dropped.
            r2 = service.resume_task(p2.snapshot.task_id, approval_1)
            assert r2.outcome == "rejected"
            assert r2.error_code == "plan_mismatch"
            assert service.pending_plan_count == 0
            assert calls == []


def test_regression_finding2_post_cache_store_error_fails_closed(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(102)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    engine = _StubEngine([_shell_plan("echo cache-fail")])
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        orig_get_snapshot = store.get_snapshot
        snap_calls = {"count": 0}

        def _flaky_get_snapshot(task_id: str):
            snap_calls["count"] += 1
            # Fail specifically on the post-cache double-check read.
            if snap_calls["count"] == 3:
                raise TaskStoreError("task_store_error", "simulated read failure")
            return orig_get_snapshot(task_id)

        monkeypatch.setattr(store, "get_snapshot", _flaky_get_snapshot)
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            res = service.submit_task("Cache check fails", agent_id="agent-1")
            assert res.outcome == "failed"
            assert res.error_code == "task_store_error"
            assert service.pending_plan_count == 0
            assert calls == []


def test_regression_finding3_approval_scope_expansion_blocks_resume(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(103)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    multi_plan = _plan_json(
        [
            {
                "step_id": "prep",
                "tool_name": "think",
                "tool_arguments": {"thought": "prep"},
                "depends_on": [],
            },
            {
                "step_id": "sh",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo expanded"},
                "depends_on": ["prep"],
            },
        ]
    )
    engine = _StubEngine([multi_plan])
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["think", "shell_exec"],
            store=store,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            paused = service.submit_task("Scope expansion test", agent_id="agent-1")
            assert paused.outcome == "awaiting_approval"
            assert paused.approval_step_ids == ("sh",)

            import openjarvis.tasks.service as svc_mod
            from openjarvis.tasks.preflight import PreflightResult, PreflightStatus

            monkeypatch.setattr(
                svc_mod,
                "run_security_preflight",
                lambda *args, **kwargs: PreflightResult(
                    status=PreflightStatus.APPROVAL_REQUIRED,
                    allowed=False,
                    requires_approval=True,
                    agent_id="agent-1",
                    plan_digest=paused.plan_digest,
                    approval_step_ids=("prep", "sh"),
                ),
            )
            res = service.resume_task(
                paused.snapshot.task_id,
                _sign_for(key, plan_digest=paused.plan_digest, agent_id="agent-1"),
            )
            assert res.outcome == "blocked"
            assert res.error_code == "approval_scope_changed"
            assert res.snapshot.status is TaskStatus.BLOCKED
            assert service.pending_plan_count == 0
            assert calls == []


def test_regression_finding4_resume_task_disallows_caller_now(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    assert "now" not in inspect.signature(TaskService.resume_task).parameters

    key = _signing_key(104)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    engine = _StubEngine([_shell_plan("echo no-now")])
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            paused = service.submit_task("No caller now", agent_id="agent-1")
            with pytest.raises(TypeError):
                service.resume_task(
                    paused.snapshot.task_id,
                    _sign_for(key, plan_digest=paused.plan_digest, agent_id="agent-1"),
                    now=datetime.now(timezone.utc),  # type: ignore[call-arg]
                )
            assert calls == []


def test_regression_finding5_store_get_state_is_atomic(tmp_path):
    db_path = tmp_path / "tasks.db"
    digest = "a" * 64
    with SQLiteTaskStore(db_path) as store:
        assert store.get_state("missing_task") is None

        task = Task(
            task_id="t_atomic",
            user_request="Atomic state read",
            plan=TaskPlan(steps=(TaskStep(step_id="s1", tool_name="think"),)),
        )
        created = store.create_task(task, plan_digest=digest)
        state = store.get_state("t_atomic")
        assert state is not None
        snap, version, stored_digest = state
        assert snap.task_id == created.task_id
        assert snap.status is TaskStatus.QUEUED
        assert version == 1
        assert stored_digest == digest

        task.transition(TaskStatus.PLANNING)
        store.save_state(task, expected_version=1)
        state2 = store.get_state("t_atomic")
        assert state2 is not None
        assert state2[0].status is TaskStatus.PLANNING
        assert state2[1] == 2
        assert state2[2] == digest


def test_regression_finding6_resumed_transition_checks_actual_dep_status(tmp_path):
    from openjarvis.tasks.service import _persist_execution_transitions

    db_path = tmp_path / "tasks.db"
    with SQLiteTaskStore(db_path) as store:
        for idx, dep_status in enumerate((StepStatus.SUCCEEDED, StepStatus.SKIPPED)):
            tid = f"t_dep_done_{idx}"
            base = Task(
                task_id=tid,
                user_request="Dep already done",
                plan=TaskPlan(
                    steps=(
                        TaskStep(step_id="s1", tool_name="think"),
                        TaskStep(
                            step_id="s2",
                            tool_name="shell_exec",
                            depends_on=("s1",),
                        ),
                    )
                ),
            )
            store.create_task(base)
            base.transition(TaskStatus.PLANNING)
            store.save_state(base, expected_version=1)
            base.transition_step("s2", StepStatus.AWAITING_APPROVAL)
            base.transition(TaskStatus.AWAITING_APPROVAL)
            store.save_state(base, expected_version=2)

            # Move s1 directly into SUCCEEDED or SKIPPED in DB to exercise the
            # satisfied-dependency resume branch of _persist_execution_transitions().
            conn = sqlite3.connect(db_path)
            conn.execute(
                "UPDATE task_steps SET status = ? WHERE task_id = ? AND step_id = 's1'",
                (dep_status.value, tid),
            )
            conn.commit()
            conn.close()

            mirror = base.model_copy(deep=True)
            object.__setattr__(mirror.plan.steps[0], "status", dep_status)

            target = base.model_copy(deep=True)
            object.__setattr__(target, "status", TaskStatus.VERIFYING)
            object.__setattr__(target, "verification_status", "pending")
            object.__setattr__(target.plan.steps[0], "status", dep_status)
            object.__setattr__(target.plan.steps[1], "status", StepStatus.SUCCEEDED)

            snap, next_ver = _persist_execution_transitions(
                store, target, expected_version=3, mirror=mirror
            )
            assert snap.status is TaskStatus.VERIFYING
            assert [s.status for s in snap.steps] == [dep_status, StepStatus.SUCCEEDED]
            assert next_ver >= 5


# ---------------------------------------------------------------------------
# Task 3.6.3: Integration Hardening Regression Tests
# ---------------------------------------------------------------------------

def test_hardening_init_validation_startup_recovery_failure_and_repr(tmp_path):
    store_path = tmp_path / "tasks.db"
    engine = _StubEngine([])

    with SQLiteTaskStore(store_path) as store:
        for bad_timeout in (0, -1.0, float("nan"), float("inf"), True, 9999.0):
            with pytest.raises(ValueError):
                TaskService(
                    engine=engine,
                    model="test-model",
                    allowed_tools=["think"],
                    store=store,
                    capability_policy=_policy(),
                    rate_limiter=_limiter(),
                    default_timeout=bad_timeout,  # type: ignore[arg-type]
                )
        with pytest.raises(TypeError):
            TaskService(
                engine=engine,
                model="test-model",
                allowed_tools=["think"],
                store=store,
                capability_policy=_policy(),
                rate_limiter=_limiter(),
                approval_verifier=object(),  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            TaskService(
                engine=engine,
                model="test-model",
                allowed_tools=["think"],
                store=store,
                capability_policy=_policy(),
                rate_limiter=_limiter(),
                step_verifiers=["not-a-mapping"],  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            TaskService(
                engine=engine,
                model="test-model",
                allowed_tools=["think"],
                store=store,
                capability_policy=_policy(),
                rate_limiter=_limiter(),
                step_verifiers={"s1": "not-callable"},  # type: ignore[dict-item]
            )
        for bad_max_conc in (0, -2, True, 10_000):
            with pytest.raises(ValueError):
                TaskService(
                    engine=engine,
                    model="test-model",
                    allowed_tools=["think"],
                    store=store,
                    capability_policy=_policy(),
                    rate_limiter=_limiter(),
                    max_concurrent_tasks=bad_max_conc,
                )

    # Startup recovery error with owns_store=True closes the owned store.
    owned_store = SQLiteTaskStore(tmp_path / "owned_fail.db")
    owned_store.recover_interrupted = lambda: -1  # type: ignore[method-assign]
    with pytest.raises(TaskServiceError) as exc_rec:
        TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["think"],
            store=owned_store,
            capability_policy=_policy(),
            rate_limiter=_limiter(),
            owns_store=True,
        )
    assert exc_rec.value.code == "startup_recovery_error"
    assert owned_store._closed is True

    # __repr__ never leaks model/secrets/tools; invalid close timeout rejected.
    with SQLiteTaskStore(tmp_path / "repr.db") as rep_store:
        svc = TaskService(
            engine=engine,
            model="super-secret-model-name",
            allowed_tools=["think"],
            store=rep_store,
            capability_policy=_policy(),
            rate_limiter=_limiter(),
        )
        text = repr(svc)
        assert "super-secret-model-name" not in text
        assert "allowed_tools_count=1" in text
        assert svc.is_closed is False
        for bad_close in (-1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError):
                svc.close(timeout=bad_close)  # type: ignore[arg-type]
        svc.close()
        assert svc.is_closed is True


def test_hardening_max_concurrent_tasks_and_graceful_shutdown_drain(tmp_path):
    tasks_db = tmp_path / "tasks.db"
    plan_entered = threading.Event()
    allow_plan_finish = threading.Event()

    class _BlockingEngine:
        def __init__(self):
            self.calls = 0

        def generate(self, messages, *, model, temperature=0.7, max_tokens=1024, **kwargs):
            self.calls += 1
            plan_entered.set()
            allow_plan_finish.wait(timeout=5)
            return {
                "content": _plan_json(
                    [{"step_id": "s1", "tool_name": "think", "tool_arguments": {"thought": "ok"}}]
                ),
                "usage": {},
            }

    engine = _BlockingEngine()
    store = SQLiteTaskStore(tasks_db)
    svc = TaskService(
        engine=engine,
        model="test-model",
        allowed_tools=["think"],
        store=store,
        capability_policy=_policy(),
        rate_limiter=_limiter(),
        max_concurrent_tasks=1,
        owns_store=True,
    )

    holder: dict[str, Any] = {}
    t_sub = threading.Thread(
        target=lambda: holder.setdefault("first", svc.submit_task("First task"))
    )
    t_sub.start()
    assert plan_entered.wait(timeout=5)

    # Exceeding max_concurrent_tasks fails fast with service_busy without calling engine.
    busy = svc.submit_task("Second concurrent task")
    assert busy.outcome == "rejected"
    assert busy.error_code == "service_busy"
    assert engine.calls == 1

    # Closing during planning waits for the worker to drain and avoids orphan DB tasks.
    t_close = threading.Thread(target=lambda: svc.close(timeout=5.0))
    t_close.start()
    # Give close() a brief moment to flip _closed and wait on the condition.
    for _ in range(50):
        if svc.is_closed:
            break
        threading.Event().wait(0.01)
    assert svc.is_closed is True
    allow_plan_finish.set()
    t_sub.join(timeout=5)
    t_close.join(timeout=5)

    assert holder["first"].outcome == "cancelled"
    assert holder["first"].snapshot is None
    assert store._closed is True

    # Reopen store to confirm zero orphan tasks were persisted.
    with SQLiteTaskStore(tasks_db) as verify_store:
        assert verify_store.count_tasks() == 0


def test_hardening_reentrant_close_in_step_verifier_does_not_deadlock(tmp_path):
    db_path = tmp_path / "tasks.db"
    engine = _StubEngine(
        [
            _plan_json(
                [{"step_id": "s1", "tool_name": "think", "tool_arguments": {"thought": "ok"}}]
            )
        ]
    )
    svc_ref: list[TaskService] = []

    def _close_self(_step, _res) -> bool:
        svc_ref[0].close(timeout=1.0)
        return True

    with SQLiteTaskStore(db_path) as store:
        svc = TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["think"],
            store=store,
            capability_policy=_policy(),
            rate_limiter=_limiter(),
            step_verifiers={"s1": _close_self},
        )
        svc_ref.append(svc)
        res = svc.submit_task("Close self during verify")
        assert res.outcome == "completed"
        assert svc.is_closed is True


def test_hardening_external_version_conflict_never_overwrites_state(tmp_path):
    db_path = tmp_path / "tasks.db"
    engine = _StubEngine(
        [
            _plan_json(
                [{"step_id": "s1", "tool_name": "think", "tool_arguments": {"thought": "ok"}}]
            )
        ]
    )
    with SQLiteTaskStore(db_path) as store:
        def _tamper_external(_step, _res) -> bool:
            snaps = store.list_snapshots()
            assert len(snaps) == 1
            tid = snaps[0].task_id
            # Advance version and mark FAILED externally while service is verifying.
            conn = sqlite3.connect(db_path)
            conn.execute(
                "UPDATE tasks SET status = 'failed', error_code = 'external_fail', "
                "version = version + 1 WHERE task_id = ?",
                (tid,),
            )
            conn.commit()
            conn.close()
            return True

        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["think"],
            store=store,
            capability_policy=_policy(),
            rate_limiter=_limiter(),
            step_verifiers={"s1": _tamper_external},
        ) as service:
            res = service.submit_task("External conflict during verify")
            assert res.outcome == "failed"
            assert res.error_code == "version_conflict"
            assert res.snapshot is not None
            assert res.snapshot.status is TaskStatus.FAILED
            assert res.snapshot.error_code == "external_fail"
            assert store.get_snapshot(res.snapshot.task_id).error_code == "external_fail"


def test_hardening_post_cache_deleted_task_evicts_cache(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(109)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"
    engine = _StubEngine([_shell_plan("echo vanished")])

    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        orig_get_snapshot = store.get_snapshot
        snap_calls = {"count": 0}

        def _vanish_on_post_cache(task_id: str):
            snap_calls["count"] += 1
            if snap_calls["count"] == 3:
                return None
            return orig_get_snapshot(task_id)

        monkeypatch.setattr(store, "get_snapshot", _vanish_on_post_cache)
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["shell_exec"],
            store=store,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            res = service.submit_task("Deleted post-cache", agent_id="agent-1")
            assert res.outcome == "rejected"
            assert res.error_code == "task_not_found"
            assert service.pending_plan_count == 0
            assert calls == []


def test_hardening_clarification_redacts_secrets_and_deduplicates(tmp_path):
    db_path = tmp_path / "tasks.db"
    bearer = "super-secret-bearer-token-999"
    api_key = "sk-testsecretkey1234567890abcdef"
    engine = _StubEngine(
        [
            json.dumps(
                {
                    "kind": "clarification",
                    "question": f"Please confirm Authorization: Bearer {bearer}",
                    "missing_information": [
                        f"api_key={api_key}",
                        f"api_key={api_key}2",
                        f"password={bearer}",
                    ],
                }
            )
        ]
    )
    with SQLiteTaskStore(db_path) as store, TaskService(
        engine=engine,
        model="test-model",
        allowed_tools=["think"],
        store=store,
        capability_policy=_policy(),
        rate_limiter=_limiter(),
    ) as service:
        res = service.submit_task("Clarify with secret echo")
        assert res.outcome == "clarification"
        assert res.clarification is not None
        dumped = res.model_dump_json()
        assert bearer not in dumped
        assert api_key not in dumped
        assert "[REDACTED" in res.clarification.question
        assert res.clarification.missing_information == (
            "api_key=[REDACTED]",
            "password=[REDACTED]",
        )
        assert store.count_tasks() == 0


def test_hardening_tampered_task_preserves_approval_nonce_for_clean_task(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(110)
    tasks_db = tmp_path / "tasks.db"
    approvals_db = tmp_path / "task_approvals.db"

    multi_plan = _plan_json(
        [
            {
                "step_id": "prep",
                "tool_name": "think",
                "tool_arguments": {"thought": "prep"},
                "depends_on": [],
            },
            {
                "step_id": "sh",
                "tool_name": "shell_exec",
                "tool_arguments": {"command": "echo clean-ok"},
                "depends_on": ["prep"],
            },
        ]
    )
    engine = _StubEngine([multi_plan, multi_plan])
    with SQLiteTaskStore(tasks_db) as store, SQLiteTaskApprovalStore(approvals_db) as appr_store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=appr_store,
        )
        with TaskService(
            engine=engine,
            model="test-model",
            allowed_tools=["think", "shell_exec"],
            store=store,
            capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
            rate_limiter=_limiter(),
            approval_verifier=verifier,
        ) as service:
            tampered = service.submit_task("Clean or tampered", agent_id="agent-1")
            clean = service.submit_task("Clean or tampered", agent_id="agent-1")
            assert tampered.plan_digest == clean.plan_digest

            conn = sqlite3.connect(tasks_db)
            conn.execute(
                "UPDATE task_steps SET status = 'succeeded' WHERE task_id = ? AND step_id = 'prep'",
                (tampered.snapshot.task_id,),
            )
            conn.commit()
            conn.close()

            approval = _sign_for(key, plan_digest=clean.plan_digest, agent_id="agent-1")
            r_bad = service.resume_task(tampered.snapshot.task_id, approval)
            assert r_bad.outcome == "rejected"
            assert r_bad.error_code == "plan_mismatch"
            assert calls == []

            # Same approval nonce was NEVER consumed on the tampered task and works once on clean.
            r_good = service.resume_task(clean.snapshot.task_id, approval)
            assert r_good.outcome == "completed"
            assert calls == ["echo clean-ok"]
