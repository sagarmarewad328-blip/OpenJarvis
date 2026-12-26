"""Security and API regression tests for Task 3.7.3 secure user approval workflow."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Sequence

import pytest
from fastapi.testclient import TestClient

from openjarvis.agents.tool_resolver import ensure_registries_populated
from openjarvis.core.config import (
    CapabilitiesConfig,
    JarvisConfig,
    SecurityConfig,
    TaskApprovalConfig,
    TasksConfig,
)
from openjarvis.core.events import EventBus
from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import Message, ToolResult
from openjarvis.security.capabilities import Capability, CapabilityPolicy
from openjarvis.security.rate_limiter import RateLimitConfig, RateLimiter
from openjarvis.server.app import create_app
from openjarvis.server.task_routes import AuthenticatedUser
from openjarvis.tasks import SQLiteTaskStore, TaskStatus
from openjarvis.tasks.approval_runtime import TaskApprovalRuntimeError


class _StubEngine:
    engine_id = "stub"

    def __init__(self, responses: list[Any] | None = None):
        self._responses = list(responses or [])

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if not self._responses:
            return {"content": "chat-ok", "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return {"content": item, "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def _shell_plan(command: str) -> str:
    return json.dumps(
        {
            "kind": "plan",
            "request_summary": "Execute approved command",
            "steps": [
                {
                    "step_id": "sh",
                    "tool_name": "shell_exec",
                    "tool_arguments": {"command": command},
                    "expected_outcome": "Run command",
                }
            ],
        }
    )


def _signing_key(seed: int = 41) -> bytes:
    return bytes((seed + i * 13) % 256 for i in range(32))


def _write_keyfile(path: Path, key: bytes) -> str:
    path.write_bytes(key)
    os.chmod(path, 0o600)
    return str(path)


def _policy(grants: dict[str, set[Capability]] | None = None) -> CapabilityPolicy:
    policy = CapabilityPolicy(default_deny=True)
    for agent_id, caps in (grants or {}).items():
        policy.grant(agent_id, *caps)
    return policy


def _limiter() -> RateLimiter:
    return RateLimiter(RateLimitConfig(requests_per_minute=120, burst_size=20, enabled=True))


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


def _shutdown(app) -> None:
    for handler in app.router.on_shutdown:
        res = handler()
        if asyncio.iscoroutine(res):
            asyncio.run(res)


def _config(
    tmp_path: Path,
    *,
    key: bytes,
    trusted_approvers: list[str] | None = None,
    pending_plan_ttl_seconds: int = 900,
) -> JarvisConfig:
    cfg = JarvisConfig()
    key_path = _write_keyfile(tmp_path / "approval.key", key)
    cfg.security = SecurityConfig(
        enabled=True,
        mode="redact",
        secret_scanner=True,
        pii_scanner=True,
        audit_log_path=str(tmp_path / "audit.db"),
        capabilities=CapabilitiesConfig(enabled=True, default_deny=True),
        task_approval=TaskApprovalConfig(
            enabled=True,
            db_path=str(tmp_path / "task_approvals.db"),
            key_path=key_path,
            trusted_approvers=trusted_approvers or ["alice"],
        ),
    )
    cfg.tasks = TasksConfig(
        enabled=True,
        db_path=str(tmp_path / "tasks.db"),
        allowed_tools=["think", "shell_exec"],
        pending_plan_ttl_seconds=pending_plan_ttl_seconds,
    )
    return cfg


def _header_user_resolver(users: dict[str, str]):
    """Test-only resolver mapping an opaque signed test token header to AuthenticatedUser."""

    def _resolve(request):
        tok = request.headers.get("X-Test-User-Token", "")
        uid = users.get(tok)
        return None if uid is None else AuthenticatedUser(user_id=uid)

    return _resolve


def test_approval_workflow_requires_individual_user_identity_and_trusted_approver(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(1)
    api_key = "oj_sk_shared_api_key_not_a_user"
    cfg = _config(tmp_path, key=key, trusted_approvers=["alice"])

    # 1. No approval_user_resolver -> shared API key alone MUST fail closed with 503.
    app_no_resolver = create_app(
        _StubEngine([_shell_plan("echo no-identity")]),
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
        rate_limiter=_limiter(),
        api_key=api_key,
    )
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        with TestClient(app_no_resolver) as client:
            paused = client.post(
                "/v1/tasks",
                headers=headers,
                json={"user_request": "Need approval", "agent_id": "agent-1"},
            ).json()
            tid = paused["snapshot"]["task_id"]
            assert client.get(f"/v1/tasks/{tid}/approval", headers=headers).status_code == 503
            assert (
                client.post(f"/v1/tasks/{tid}/approve", headers=headers, json={}).status_code
                == 503
            )
            assert (
                client.post(f"/v1/tasks/{tid}/reject", headers=headers, json={}).status_code
                == 503
            )
            assert calls == []
    finally:
        _shutdown(app_no_resolver)

    # 2. Resolver configured: unauthenticated user -> 401; untrusted user -> 403.
    resolver = _header_user_resolver({"tok-alice": "alice", "tok-bob": "bob"})
    app = create_app(
        _StubEngine([_shell_plan("echo identity-ok")]),
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
        rate_limiter=_limiter(),
        approval_user_resolver=resolver,
        api_key=api_key,
    )
    try:
        with TestClient(app) as client:
            paused = client.post(
                "/v1/tasks",
                headers=headers,
                json={"user_request": "Need alice", "agent_id": "agent-1"},
            ).json()
            tid = paused["snapshot"]["task_id"]

            # Shared API key without user token -> 401.
            assert client.get(f"/v1/tasks/{tid}/approval", headers=headers).status_code == 401
            assert (
                client.post(f"/v1/tasks/{tid}/approve", headers=headers, json={}).status_code
                == 401
            )

            # Authenticated but untrusted user bob -> 403.
            bob_headers = {**headers, "X-Test-User-Token": "tok-bob"}
            assert (
                client.get(f"/v1/tasks/{tid}/approval", headers=bob_headers).status_code == 403
            )
            assert (
                client.post(f"/v1/tasks/{tid}/approve", headers=bob_headers, json={}).status_code
                == 403
            )
            assert (
                client.post(f"/v1/tasks/{tid}/reject", headers=bob_headers, json={}).status_code
                == 403
            )
            assert calls == []
    finally:
        _shutdown(app)


def test_approve_workflow_forbids_caller_fields_signs_backend_prevents_replay_and_leaks(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(2)
    api_key = "oj_sk_workflow_secret"
    secret_cmd = "echo VERY_SECRET_CMD_445566"
    cfg = _config(tmp_path, key=key, trusted_approvers=["alice"])
    resolver = _header_user_resolver({"tok-alice": "alice"})
    app = create_app(
        _StubEngine([_shell_plan(secret_cmd), _shell_plan("echo second-task")]),
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
        rate_limiter=_limiter(),
        approval_user_resolver=resolver,
        api_key=api_key,
    )
    alice_headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Test-User-Token": "tok-alice",
    }

    try:
        with TestClient(app) as client:
            paused = client.post(
                "/v1/tasks",
                headers=alice_headers,
                json={"user_request": "Run secret task", "agent_id": "agent-1"},
            ).json()
            tid = paused["snapshot"]["task_id"]
            digest = paused["plan_digest"]

            # 1. GET /approval returns sanitized metadata with no secrets/args/signatures.
            r_view = client.get(f"/v1/tasks/{tid}/approval", headers=alice_headers)
            assert r_view.status_code == 200
            view = r_view.json()
            assert view["approval_status"] == "pending"
            assert view["plan_digest"] == digest
            assert view["agent_id"] == "agent-1"
            assert view["approval_step_ids"] == ["sh"]
            assert view["expires_at"] is not None
            assert secret_cmd not in r_view.text
            assert "tool_arguments" not in r_view.text
            assert "signature" not in r_view.text
            assert "nonce" not in r_view.text
            assert api_key not in r_view.text

            # 2. Forged/caller-supplied approval fields rejected with 422.
            for bad_body in (
                {"approver_id": "alice"},
                {"signature": "0" * 64},
                {"plan_digest": digest},
                {"nonce": "a" * 32},
                {"approved": True},
                {"now": datetime.now(timezone.utc).isoformat()},
                {"tool_arguments": {"command": "id"}},
            ):
                r_bad = client.post(
                    f"/v1/tasks/{tid}/approve",
                    headers=alice_headers,
                    json=bad_body,
                )
                assert r_bad.status_code == 422

            # 3. Approve succeeds via backend-only signing; zero signing secrets leaked.
            r_ok = client.post(
                f"/v1/tasks/{tid}/approve",
                headers=alice_headers,
                json={"reason": "Reviewed and approved"},
            )
            assert r_ok.status_code == 200
            body_ok = r_ok.json()
            assert body_ok["outcome"] == "completed"
            assert body_ok["snapshot"]["status"] == "completed"
            assert body_ok["snapshot"]["verification_status"] == "verified"
            assert calls == [secret_cmd]
            assert secret_cmd not in r_ok.text
            assert "signature" not in r_ok.text
            assert "nonce" not in r_ok.text
            assert "tool_arguments" not in r_ok.text
            assert api_key not in r_ok.text

            # 4. Duplicate approve after completion returns 409; tool ran strictly once.
            r_dup = client.post(
                f"/v1/tasks/{tid}/approve",
                headers=alice_headers,
                json={},
            )
            assert r_dup.status_code == 409
            assert calls == [secret_cmd]

            # GET /approval now shows approved.
            assert (
                client.get(f"/v1/tasks/{tid}/approval", headers=alice_headers).json()[
                    "approval_status"
                ]
                == "approved"
            )

            # 5. Verify approval record persisted as consumed and bound to exact task_id.
            conn = sqlite3.connect(tmp_path / "task_approvals.db")
            rows = conn.execute(
                "SELECT approval_id, plan_digest, agent_id, approver_id, status "
                "FROM task_approval_records"
            ).fetchall()
            conn.close()
            assert len(rows) == 1
            apr_id, db_digest, db_agent, db_approver, db_status = rows[0]
            assert tid in apr_id
            assert db_digest == digest
            assert db_agent == "agent-1"
            assert db_approver == "alice"
            assert db_status == "consumed"

            # 6. Chat and proactive-agent approval routes remain intact.
            chat = client.post(
                "/v1/chat/completions",
                headers=alice_headers,
                json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat.status_code == 200
            proactive = client.get("/v1/approvals/pending", headers=alice_headers)
            assert proactive.status_code == 200
    finally:
        _shutdown(app)

    # Confirm signing key is zeroed/cleared and issue_approval fails after shutdown.
    assert app.state._task_approval_runtime is None
    for name in ("tasks.db", "task_approvals.db"):
        raw = (tmp_path / name).read_bytes()
        wal = Path(f"{tmp_path / name}-wal")
        if wal.exists():
            raw += wal.read_bytes()
        assert key not in raw
        assert secret_cmd.encode("utf-8") not in raw
        assert b"tool_arguments" not in raw


def test_reject_persists_never_executes_and_blocks_subsequent_approve(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(3)
    api_key = "oj_sk_reject_secret"
    cfg = _config(tmp_path, key=key, trusted_approvers=["alice"])
    resolver = _header_user_resolver({"tok-alice": "alice"})
    app = create_app(
        _StubEngine([_shell_plan("echo never-run")]),
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
        rate_limiter=_limiter(),
        approval_user_resolver=resolver,
        api_key=api_key,
    )
    alice_headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Test-User-Token": "tok-alice",
    }

    try:
        with TestClient(app) as client:
            paused = client.post(
                "/v1/tasks",
                headers=alice_headers,
                json={"user_request": "Reject me", "agent_id": "agent-1"},
            ).json()
            tid = paused["snapshot"]["task_id"]

            r_rej = client.post(
                f"/v1/tasks/{tid}/reject",
                headers=alice_headers,
                json={"reason": "Too risky"},
            )
            assert r_rej.status_code == 200
            body = r_rej.json()
            assert body["outcome"] == "rejected"
            assert body["error_code"] == "approval_rejected"
            assert body["snapshot"]["status"] == "failed"
            assert "alice" in body["snapshot"]["error_message"]
            assert calls == []

            # GET /approval shows rejected.
            assert (
                client.get(f"/v1/tasks/{tid}/approval", headers=alice_headers).json()[
                    "approval_status"
                ]
                == "rejected"
            )

            # Subsequent approve/reject fail with 409; still zero executions.
            assert (
                client.post(f"/v1/tasks/{tid}/approve", headers=alice_headers, json={}).status_code
                == 409
            )
            assert (
                client.post(f"/v1/tasks/{tid}/reject", headers=alice_headers, json={}).status_code
                == 409
            )
            assert calls == []
    finally:
        _shutdown(app)

    # Rejection survives restart.
    with SQLiteTaskStore(tmp_path / "tasks.db") as store:
        snap = store.get_snapshot(tid)
        assert snap is not None
        assert snap.status is TaskStatus.FAILED
        assert snap.error_code == "approval_rejected"


def test_expired_cancelled_modified_and_concurrent_approvals(tmp_path, monkeypatch):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(4)
    api_key = "oj_sk_race_secret"
    cfg = _config(
        tmp_path,
        key=key,
        trusted_approvers=["alice"],
        pending_plan_ttl_seconds=10,
    )
    resolver = _header_user_resolver({"tok-alice": "alice"})
    app = create_app(
        _StubEngine(
            [
                _shell_plan("echo expired"),
                _shell_plan("echo cancelled"),
                _shell_plan("echo tampered"),
                _shell_plan("echo race-once"),
            ]
        ),
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
        rate_limiter=_limiter(),
        approval_user_resolver=resolver,
        api_key=api_key,
    )
    alice_headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Test-User-Token": "tok-alice",
    }

    try:
        with TestClient(app) as client:
            # 1. Expired pending plan.
            p_exp = client.post(
                "/v1/tasks",
                headers=alice_headers,
                json={"user_request": "Expire me", "agent_id": "agent-1"},
            ).json()
            tid_exp = p_exp["snapshot"]["task_id"]
            orig_clock = app.state.task_service._clock
            app.state.task_service._clock = lambda: datetime.now(timezone.utc) + timedelta(
                seconds=15
            )
            assert (
                client.get(f"/v1/tasks/{tid_exp}/approval", headers=alice_headers).json()[
                    "approval_status"
                ]
                == "expired"
            )
            r_exp = client.post(
                f"/v1/tasks/{tid_exp}/approve", headers=alice_headers, json={}
            )
            app.state.task_service._clock = orig_clock
            assert r_exp.status_code == 409
            assert calls == []

            # 2. Cancelled task cannot be approved or overwritten by reject.
            p_can = client.post(
                "/v1/tasks",
                headers=alice_headers,
                json={"user_request": "Cancel me", "agent_id": "agent-1"},
            ).json()
            tid_can = p_can["snapshot"]["task_id"]
            assert client.post(f"/v1/tasks/{tid_can}/cancel", headers=alice_headers).status_code == 200
            r_can_app = client.post(
                f"/v1/tasks/{tid_can}/approve", headers=alice_headers, json={}
            )
            assert r_can_app.json()["outcome"] == "cancelled"
            r_can_rej = client.post(
                f"/v1/tasks/{tid_can}/reject", headers=alice_headers, json={}
            )
            assert r_can_rej.json()["outcome"] == "cancelled"
            assert calls == []

            # 3. Modified DB digest rejected before signing; zero records inserted.
            p_mod = client.post(
                "/v1/tasks",
                headers=alice_headers,
                json={"user_request": "Tamper me", "agent_id": "agent-1"},
            ).json()
            tid_mod = p_mod["snapshot"]["task_id"]
            conn = sqlite3.connect(tmp_path / "tasks.db")
            conn.execute(
                "UPDATE tasks SET plan_digest = ? WHERE task_id = ?",
                ("f" * 64, tid_mod),
            )
            conn.commit()
            conn.close()
            r_mod = client.post(
                f"/v1/tasks/{tid_mod}/approve", headers=alice_headers, json={}
            )
            assert r_mod.status_code == 403
            assert r_mod.json()["error_code"] == "plan_digest_mismatch"
            assert calls == []

            # 4. Concurrent double-approve executes strictly once.
            p_race = client.post(
                "/v1/tasks",
                headers=alice_headers,
                json={"user_request": "Race approve", "agent_id": "agent-1"},
            ).json()
            tid_race = p_race["snapshot"]["task_id"]
            barrier = threading.Barrier(2)
            results: list[tuple[int, str]] = []
            rlock = threading.Lock()

            def _approve():
                barrier.wait()
                resp = client.post(
                    f"/v1/tasks/{tid_race}/approve",
                    headers=alice_headers,
                    json={},
                )
                with rlock:
                    results.append((resp.status_code, resp.json()["outcome"]))

            t1 = threading.Thread(target=_approve)
            t2 = threading.Thread(target=_approve)
            t1.start()
            t2.start()
            t1.join(timeout=5)
            t2.join(timeout=5)
            statuses = sorted(code for code, _ in results)
            assert statuses == [200, 409]
            assert calls == ["echo race-once"]

            # Confirm signing fails closed after close().
            rt = app.state._task_approval_runtime
    finally:
        _shutdown(app)

    assert rt.is_closed is True
    with pytest.raises(TaskApprovalRuntimeError) as exc_closed:
        rt.issue_approval(
            task_id="t_after_close",
            plan_digest="a" * 64,
            agent_id="agent-1",
            approver_id="alice",
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        )
    assert exc_closed.value.code == "signing_unavailable"


def test_legacy_resume_endpoint_cannot_bypass_individual_user_identity(
    tmp_path, monkeypatch
):
    from openjarvis.tasks.approval import sign_approval_record
    import secrets

    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(5)
    api_key = "oj_sk_legacy_resume_secret"
    cfg = _config(tmp_path, key=key, trusted_approvers=["alice", "charlie"])
    headers = {"Authorization": f"Bearer {api_key}"}

    def _mint(plan_digest: str, agent_id: str, approver_id: str):
        now = datetime.now(timezone.utc)
        return sign_approval_record(
            signing_key=key,
            approval_id=f"apr_{secrets.token_hex(6)}",
            plan_digest=plan_digest,
            agent_id=agent_id,
            approver_id=approver_id,
            issued_at=now,
            expires_at=now + timedelta(minutes=5),
            nonce=secrets.token_urlsafe(24),
        )

    # 1. Without approval_user_resolver, shared API key + valid ApprovalRecord MUST fail (503).
    app_no_resolver = create_app(
        _StubEngine([_shell_plan("echo no-bypass")]),
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
        rate_limiter=_limiter(),
        api_key=api_key,
    )
    try:
        with TestClient(app_no_resolver) as client:
            paused = client.post(
                "/v1/tasks",
                headers=headers,
                json={"user_request": "Block legacy resume", "agent_id": "agent-1"},
            ).json()
            tid = paused["snapshot"]["task_id"]
            valid_alice = _mint(paused["plan_digest"], "agent-1", "alice")
            r_no_res = client.post(
                f"/v1/tasks/{tid}/resume",
                headers=headers,
                json={"approval_record": valid_alice.model_dump(mode="json")},
            )
            assert r_no_res.status_code == 503
            assert calls == []
            assert client.get(f"/v1/tasks/{tid}", headers=headers).json()["status"] == "awaiting_approval"
    finally:
        _shutdown(app_no_resolver)

    # 2. With resolver: missing user -> 401; untrusted user -> 403; wrong approver -> 403;
    #    alice presenting her own valid record succeeds once, replay -> 409.
    resolver = _header_user_resolver(
        {"tok-alice": "alice", "tok-bob": "bob", "tok-charlie": "charlie"}
    )
    app = create_app(
        _StubEngine([_shell_plan("echo own-record-only")]),
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
        rate_limiter=_limiter(),
        approval_user_resolver=resolver,
        api_key=api_key,
    )
    try:
        with TestClient(app) as client:
            paused = client.post(
                "/v1/tasks",
                headers=headers,
                json={"user_request": "Check approver binding", "agent_id": "agent-1"},
            ).json()
            tid = paused["snapshot"]["task_id"]
            alice_rec = _mint(paused["plan_digest"], "agent-1", "alice")
            payload = {"approval_record": alice_rec.model_dump(mode="json")}

            assert client.post(f"/v1/tasks/{tid}/resume", headers=headers, json=payload).status_code == 401
            assert (
                client.post(
                    f"/v1/tasks/{tid}/resume",
                    headers={**headers, "X-Test-User-Token": "tok-bob"},
                    json=payload,
                ).status_code
                == 403
            )
            assert (
                client.post(
                    f"/v1/tasks/{tid}/resume",
                    headers={**headers, "X-Test-User-Token": "tok-charlie"},
                    json=payload,
                ).status_code
                == 403
            )
            assert calls == []

            # Alice presenting her own valid record succeeds once (nonce was not burned above).
            r_ok = client.post(
                f"/v1/tasks/{tid}/resume",
                headers={**headers, "X-Test-User-Token": "tok-alice"},
                json=payload,
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["outcome"] == "completed"
            assert calls == ["echo own-record-only"]

            # Replay still fails closed.
            r_replay = client.post(
                f"/v1/tasks/{tid}/resume",
                headers={**headers, "X-Test-User-Token": "tok-alice"},
                json=payload,
            )
            assert r_replay.status_code == 409
            assert calls == ["echo own-record-only"]
    finally:
        _shutdown(app)
