"""Final end-to-end integration and security regression tests for Task 3.4.3.

Exercises the complete stack:
  TaskApprovalConfig -> create_app() -> TaskApprovalRuntime ->
  PersistentHMACApprovalVerifier -> SQLiteTaskApprovalStore ->
  TaskExecutor -> ToolExecutor -> shutdown -> restart.
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import secrets
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from openjarvis.agents.tool_resolver import ensure_registries_populated, resolve_agent_tools
from openjarvis.core.config import JarvisConfig, TaskApprovalConfig
from openjarvis.core.events import EventBus
from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.security.capabilities import Capability, CapabilityPolicy
from openjarvis.security.rate_limiter import RateLimitConfig, RateLimiter
from openjarvis.server.app import create_app
from openjarvis.tasks import (
    PersistentHMACApprovalVerifier,
    SQLiteTaskApprovalStore,
    Task,
    TaskApprovalRuntimeError,
    TaskExecutor,
    TaskPlan,
    TaskStatus,
    TaskStep,
    build_tool_catalog,
    run_security_preflight,
    sign_approval_record,
    validate_plan,
)
from openjarvis.tasks.approval_store import signature_digest
from openjarvis.tasks.executor import _build_planning_envelope


def _write_key(path: Path, data: bytes, *, mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(mode)
    return path


def _dummy_engine():
    return SimpleNamespace(name="dummy", model="dummy", health=lambda: True)


def _make_config(
    tmp_path: Path,
    *,
    key_path: Path,
    db_path: Path | None = None,
    require_persisted: bool = False,
    trusted_approvers: list[str] | None = None,
) -> JarvisConfig:
    cfg = JarvisConfig()
    cfg.security.enabled = False
    cfg.traces.enabled = False
    cfg.security.task_approval = TaskApprovalConfig(
        enabled=True,
        db_path=str(db_path or (tmp_path / "approvals" / "task_approvals.db")),
        key_path=str(key_path),
        trusted_approvers=trusted_approvers if trusted_approvers is not None else ["owner"],
        require_persisted=require_persisted,
    )
    return cfg


def _make_shell_task(command: str = "echo safe") -> Task:
    return Task(
        user_request="Execute approved integration command",
        plan=TaskPlan(
            steps=[
                TaskStep(
                    step_id="sh",
                    tool_name="shell_exec",
                    tool_arguments={"command": command},
                )
            ]
        ),
    )


def _shell_policy(agent_id: str) -> CapabilityPolicy:
    policy = CapabilityPolicy(default_deny=True)
    policy.grant(agent_id, Capability.CODE_EXECUTE, "shell_exec")
    return policy


def _plan_digest(task: Task, *, policy: CapabilityPolicy, agent_id: str) -> str:
    ensure_registries_populated()
    resolved = resolve_agent_tools(
        {"config": {"tools": [s.tool_name for s in task.plan.steps], "mcp_tools": False}},
        engine=None,
        model="",
    )
    try:
        cat = build_tool_catalog(resolved, allow_mcp=False)
        val = validate_plan(_build_planning_envelope(task), cat, allow_mcp=False)
        pf = run_security_preflight(
            val, cat, capability_policy=policy, agent_id=agent_id, allow_mcp=False
        )
        return pf.plan_digest
    finally:
        resolved.close()


def _sign(
    key: bytes,
    *,
    plan_digest: str,
    agent_id: str,
    approver_id: str = "owner",
    issued_at: datetime | None = None,
    expires_at: datetime | None = None,
):
    now = datetime.now(timezone.utc)
    issued = issued_at or now
    expires = expires_at or (issued + timedelta(minutes=5))
    return sign_approval_record(
        signing_key=key,
        approval_id=f"apr_{secrets.token_hex(6)}",
        plan_digest=plan_digest,
        agent_id=agent_id,
        approver_id=approver_id,
        issued_at=issued,
        expires_at=expires,
        nonce=secrets.token_hex(16),
    )


def _stub_shell(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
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


def _shutdown(app) -> None:
    for handler in app.router.on_shutdown:
        res = handler()
        if asyncio.iscoroutine(res):
            asyncio.run(res)


def _mp_task_executor_worker(
    db_path: str,
    key: bytes,
    agent_id: str,
    record_dump: dict,
    marker_path: str,
    barrier,
    queue,
) -> None:
    ensure_registries_populated()
    shell_cls = ToolRegistry.get("shell_exec")

    def fake_exec(self, **params):
        with open(marker_path, "a", encoding="utf-8") as fh:
            fh.write(params["command"] + "\n")
        return ToolResult(tool_name="shell_exec", content="mp-ok")

    shell_cls.execute = fake_exec  # type: ignore[method-assign]
    from openjarvis.tasks.approval import ApprovalRecord

    record = ApprovalRecord(**record_dump)
    task = _make_shell_task("mp-command")
    policy = _shell_policy(agent_id)
    with SQLiteTaskApprovalStore(db_path) as store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=store,
        )
        barrier.wait()
        result = TaskExecutor(
            task,
            capability_policy=policy,
            rate_limiter=RateLimiter(),
            agent_id=agent_id,
            approval_verifier=verifier,
            approval_record=record,
        ).run()
        queue.put((result.status.value, result.error_code))


def test_full_lifecycle_restart_replay_and_zero_leakage(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    calls: list[str] = []
    _stub_shell(monkeypatch, calls)

    key = bytes(range(160, 192))
    kf = _write_key(tmp_path / "approval.key", f"hex:{key.hex()}".encode("ascii"), mode=0o600)
    db_path = tmp_path / "state" / "task_approvals.db"
    cfg = _make_config(tmp_path, key_path=kf, db_path=db_path)
    agent_id = "task:e2e-full"
    policy = _shell_policy(agent_id)
    bus = EventBus(record_history=True)

    task1 = _make_shell_task("echo lifecycle")
    digest = _plan_digest(task1, policy=policy, agent_id=agent_id)
    approval = _sign(key, plan_digest=digest, agent_id=agent_id)

    app1 = create_app(_dummy_engine(), "dummy", config=cfg, bus=bus)
    try:
        assert stat.S_IMODE(db_path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
        res1 = TaskExecutor(
            task1,
            capability_policy=policy,
            rate_limiter=RateLimiter(),
            bus=bus,
            agent_id=agent_id,
            approval_verifier=app1.state.task_approval_verifier,
            approval_record=approval,
        ).run()
        assert res1.success is True
        assert res1.status is TaskStatus.VERIFYING
        assert calls == ["echo lifecycle"]

        client = TestClient(app1)
        for path in ("/health", "/v1/info"):
            resp = client.get(path)
            assert resp.status_code in (200, 404)
            text = resp.text
            assert key.hex() not in text
            assert approval.signature not in text
            assert str(kf) not in text
            assert str(db_path) not in text
    finally:
        _shutdown(app1)

    # Restart app: replay MUST fail closed with zero tool execution.
    task2 = _make_shell_task("echo lifecycle")
    app2 = create_app(_dummy_engine(), "dummy", config=cfg, bus=bus)
    try:
        res2 = TaskExecutor(
            task2,
            capability_policy=policy,
            rate_limiter=RateLimiter(),
            bus=bus,
            agent_id=agent_id,
            approval_verifier=app2.state.task_approval_verifier,
            approval_record=approval,
        ).run()
        assert res2.status is TaskStatus.AWAITING_APPROVAL
        assert res2.error_code == "nonce_replayed"
        assert calls == ["echo lifecycle"]
    finally:
        _shutdown(app2)

    # No secrets in DB/WAL, logs, events, snapshots, or results.
    raw_db = db_path.read_bytes()
    wal = Path(f"{db_path}-wal")
    if wal.exists():
        raw_db += wal.read_bytes()
    assert key not in raw_db
    assert key.hex().encode("ascii") not in raw_db
    assert approval.signature.encode("ascii") not in raw_db
    assert signature_digest(approval.signature).encode("ascii") in raw_db

    combined_text = "\n".join(
        [
            caplog.text,
            repr(bus.history),
            task1.snapshot().model_dump_json(),
            task2.snapshot().model_dump_json(),
            res1.model_dump_json(),
            res2.model_dump_json(),
        ]
    )
    assert key.hex() not in combined_text
    assert approval.signature not in combined_text
    assert str(kf) not in combined_text
    assert str(db_path) not in combined_text


def test_multiprocess_concurrent_task_execution_allows_exactly_one(tmp_path):
    key = bytes(range(160, 192))
    db_path = tmp_path / "mp_approvals.db"
    marker = tmp_path / "exec_marker.txt"
    agent_id = "task:mp-exec"
    policy = _shell_policy(agent_id)
    task = _make_shell_task("mp-command")
    digest = _plan_digest(task, policy=policy, agent_id=agent_id)
    approval = _sign(key, plan_digest=digest, agent_id=agent_id)

    # Pre-initialize store before spawning processes.
    with SQLiteTaskApprovalStore(db_path):
        pass

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(4)
    queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_task_executor_worker,
            args=(
                str(db_path),
                key,
                agent_id,
                approval.model_dump(),
                str(marker),
                barrier,
                queue,
            ),
        )
        for _ in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=15.0)
        assert p.exitcode == 0

    results = [queue.get(timeout=2.0) for _ in range(4)]
    assert sum(1 for status, _ in results if status == "verifying") == 1
    assert (
        sum(
            1
            for status, code in results
            if status == "awaiting_approval" and code == "nonce_replayed"
        )
        == 3
    )
    assert marker.read_text(encoding="utf-8").splitlines() == ["mp-command"]


def test_expiry_revocation_wrong_plan_wrong_agent_untrusted_and_forged(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell(monkeypatch, calls)

    key = bytes(range(160, 192))
    kf = _write_key(tmp_path / "k.key", key, mode=0o600)
    db_path = tmp_path / "state" / "task_approvals.db"
    cfg = _make_config(tmp_path, key_path=kf, db_path=db_path, require_persisted=True)
    agent_id = "task:negative-matrix"
    policy = _shell_policy(agent_id)
    base_task = _make_shell_task("echo base")
    digest = _plan_digest(base_task, policy=policy, agent_id=agent_id)

    app = create_app(_dummy_engine(), "dummy", config=cfg)
    try:
        verifier = app.state.task_approval_verifier
        store = app.state._task_approval_runtime._store

        def run_case(rec, *, cmd: str = "echo base", aid: str = agent_id):
            t = _make_shell_task(cmd)
            p = _shell_policy(aid)
            return TaskExecutor(
                t,
                capability_policy=p,
                rate_limiter=RateLimiter(),
                agent_id=aid,
                approval_verifier=verifier,
                approval_record=rec,
            ).run()

        # Expired
        past = datetime.now(timezone.utc) - timedelta(minutes=10)
        expired = _sign(key, plan_digest=digest, agent_id=agent_id, issued_at=past, expires_at=past + timedelta(seconds=30))
        r_exp = run_case(expired)
        assert r_exp.status is TaskStatus.AWAITING_APPROVAL
        assert r_exp.error_code == "expired"

        # Revoked
        rev = _sign(key, plan_digest=digest, agent_id=agent_id)
        store.record_pending(rev)
        assert store.revoke(rev.nonce) is True
        r_rev = run_case(rev)
        assert r_rev.status is TaskStatus.AWAITING_APPROVAL
        assert r_rev.error_code == "approval_revoked"

        # Unregistered record rejected when require_persisted=True.
        unreg = _sign(key, plan_digest=digest, agent_id=agent_id)
        r_unreg = run_case(unreg)
        assert r_unreg.status is TaskStatus.AWAITING_APPROVAL
        assert r_unreg.error_code == "approval_not_found"

        # Wrong plan
        valid = _sign(key, plan_digest=digest, agent_id=agent_id)
        store.record_pending(valid)
        r_plan = run_case(valid, cmd="echo altered")
        assert r_plan.status is TaskStatus.AWAITING_APPROVAL
        assert r_plan.error_code == "plan_digest_mismatch"

        # Wrong agent (and valid pending record must stay unconsumed)
        r_agent = run_case(valid, aid="task:other-agent")
        assert r_agent.status is TaskStatus.AWAITING_APPROVAL
        assert r_agent.error_code == "agent_id_mismatch"
        assert store.get_metadata(valid.nonce)["status"] == "pending"

        # Untrusted approver
        untrusted = _sign(key, plan_digest=digest, agent_id=agent_id, approver_id="mallory")
        r_untrusted = run_case(untrusted)
        assert r_untrusted.status is TaskStatus.AWAITING_APPROVAL
        assert r_untrusted.error_code == "untrusted_approver"

        # Forged signature (wrong key)
        forged = _sign(bytes(range(192, 224)), plan_digest=digest, agent_id=agent_id)
        r_forged = run_case(forged)
        assert r_forged.status is TaskStatus.AWAITING_APPROVAL
        assert r_forged.error_code == "invalid_signature"

        assert calls == []
    finally:
        _shutdown(app)


def test_db_failure_corrupt_storage_and_denied_preflight_preserve_nonce(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell(monkeypatch, calls)

    key = bytes(range(160, 192))
    kf = _write_key(tmp_path / "k.key", key, mode=0o600)

    # Corrupted DB file fails closed at app startup.
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"corrupt sqlite bytes" * 30)
    corrupt_cfg = _make_config(tmp_path, key_path=kf, db_path=corrupt_db)
    with pytest.raises(TaskApprovalRuntimeError) as err_corrupt:
        create_app(_dummy_engine(), "dummy", config=corrupt_cfg)
    assert err_corrupt.value.code == "approval_runtime_error"
    assert str(corrupt_db) not in str(err_corrupt.value)
    assert str(kf) not in str(err_corrupt.value)

    # Valid app: DENIED preflight never consumes approval.
    db_path = tmp_path / "good" / "task_approvals.db"
    cfg = _make_config(tmp_path, key_path=kf, db_path=db_path)
    agent_id = "task:db-and-denied"
    granted = _shell_policy(agent_id)
    denied = CapabilityPolicy(default_deny=True)
    task_d = _make_shell_task("echo once")
    digest = _plan_digest(task_d, policy=granted, agent_id=agent_id)
    approval = _sign(key, plan_digest=digest, agent_id=agent_id)

    app = create_app(_dummy_engine(), "dummy", config=cfg)
    try:
        verifier = app.state.task_approval_verifier
        store = app.state._task_approval_runtime._store

        r_denied = TaskExecutor(
            task_d,
            capability_policy=denied,
            rate_limiter=RateLimiter(),
            agent_id=agent_id,
            approval_verifier=verifier,
            approval_record=approval,
        ).run()
        assert r_denied.status is TaskStatus.BLOCKED
        assert r_denied.error_code == "capability_denied"
        assert store.count_records() == 0
        assert calls == []

        # Still valid once capability is granted.
        r_ok = TaskExecutor(
            _make_shell_task("echo once"),
            capability_policy=granted,
            rate_limiter=RateLimiter(),
            agent_id=agent_id,
            approval_verifier=verifier,
            approval_record=approval,
        ).run()
        assert r_ok.success is True
        assert calls == ["echo once"]

        # Runtime DB failure (dropped metadata table) fails closed.
        fresh_approval = _sign(key, plan_digest=digest, agent_id=agent_id)
        store._conn.execute("DROP TABLE task_approval_meta")
        r_fail = TaskExecutor(
            _make_shell_task("echo once"),
            capability_policy=granted,
            rate_limiter=RateLimiter(),
            agent_id=agent_id,
            approval_verifier=verifier,
            approval_record=fresh_approval,
        ).run()
        assert r_fail.status is TaskStatus.AWAITING_APPROVAL
        assert r_fail.error_code == "approval_store_error"
        assert str(db_path) not in (r_fail.error_message or "")
        assert calls == ["echo once"]
    finally:
        _shutdown(app)


def test_cancellation_capability_revocation_and_rate_limit(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell(monkeypatch, calls)

    key = bytes(range(160, 192))
    kf = _write_key(tmp_path / "k.key", key, mode=0o600)
    db_path = tmp_path / "state" / "task_approvals.db"
    cfg = _make_config(tmp_path, key_path=kf, db_path=db_path)
    agent_id = "task:runtime-gates"

    app = create_app(_dummy_engine(), "dummy", config=cfg)
    try:
        verifier = app.state.task_approval_verifier

        # 1. Cancellation during verification wins over execution.
        policy_c = _shell_policy(agent_id)
        task_c = _make_shell_task("echo cancel")
        digest_c = _plan_digest(task_c, policy=policy_c, agent_id=agent_id)
        rec_c = _sign(key, plan_digest=digest_c, agent_id=agent_id)

        class CancellingVerifier:
            def __init__(self, target):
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

        exec_c = TaskExecutor(
            task_c,
            capability_policy=policy_c,
            rate_limiter=RateLimiter(),
            agent_id=agent_id,
            approval_record=rec_c,
        )
        exec_c._approval_verifier = CancellingVerifier(exec_c)
        r_c = exec_c.run()
        assert r_c.cancelled is True
        assert r_c.status is TaskStatus.CANCELLED

        # 2. Capability denied between preflight and ToolExecutor.execute().
        policy_r = _shell_policy(agent_id)
        task_r = _make_shell_task("echo revoke")
        digest_r = _plan_digest(task_r, policy=policy_r, agent_id=agent_id)
        rec_r = _sign(key, plan_digest=digest_r, agent_id=agent_id)

        class DenyingVerifier:
            def verify(self, record, *, expected_plan_digest, expected_agent_id, now=None):
                res = verifier.verify(
                    record,
                    expected_plan_digest=expected_plan_digest,
                    expected_agent_id=expected_agent_id,
                    now=now,
                )
                policy_r.deny(agent_id, Capability.CODE_EXECUTE)
                return res

        r_cap = TaskExecutor(
            task_r,
            capability_policy=policy_r,
            rate_limiter=RateLimiter(),
            agent_id=agent_id,
            approval_verifier=DenyingVerifier(),
            approval_record=rec_r,
        ).run()
        assert r_cap.status is TaskStatus.FAILED
        assert r_cap.step_results[0].error_code == "capability_denied"

        # 3. Rate limit enforced at runtime after approval succeeds.
        policy_rl = _shell_policy(agent_id)
        task_rl = _make_shell_task("echo rl")
        digest_rl = _plan_digest(task_rl, policy=policy_rl, agent_id=agent_id)
        rec_rl = _sign(key, plan_digest=digest_rl, agent_id=agent_id)
        limiter = RateLimiter(RateLimitConfig(requests_per_minute=1, burst_size=1))
        limiter.check(f"{agent_id}:shell_exec")
        r_rl = TaskExecutor(
            task_rl,
            capability_policy=policy_rl,
            rate_limiter=limiter,
            agent_id=agent_id,
            approval_verifier=verifier,
            approval_record=rec_rl,
        ).run()
        assert r_rl.status is TaskStatus.FAILED
        assert r_rl.step_results[0].error_code == "rate_limited"
        assert calls == []
    finally:
        _shutdown(app)
