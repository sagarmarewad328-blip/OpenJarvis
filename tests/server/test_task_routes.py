"""Integration and security tests for Task 3.7.2 FastAPI TaskService routes."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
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
    load_config,
)
from openjarvis.core.events import EventBus
from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import Message, ToolResult
from openjarvis.security.capabilities import Capability, CapabilityPolicy
from openjarvis.security.rate_limiter import RateLimitConfig, RateLimiter
from openjarvis.server.app import create_app
from openjarvis.tasks import SQLiteTaskStore, StepStatus, Task, TaskPlan, TaskStatus, TaskStep
from openjarvis.tasks.approval import sign_approval_record


class _StubEngine:
    engine_id = "stub"

    def __init__(self, responses: list[Any] | None = None):
        self._responses = list(responses or [])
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
        self.calls.append({"messages": list(messages), "model": model, "kwargs": dict(kwargs)})
        if not self._responses:
            return {"content": "chat-ok", "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return {"content": item, "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def _plan_json(steps: list[dict[str, Any]], summary: str = "Execute plan") -> str:
    return json.dumps({"kind": "plan", "request_summary": summary, "steps": steps})


def _signing_key(seed: int = 7) -> bytes:
    return bytes((seed + i * 11) % 256 for i in range(32))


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
    issued = issued_at if issued_at is not None else now
    expires = expires_at if expires_at is not None else (issued + timedelta(minutes=5))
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


def _stub_shell_exec(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    ensure_registries_populated()
    shell_cls = ToolRegistry.get("shell_exec")

    def _exec(self, **params):
        cmd = params["command"]
        calls.append(cmd)
        return ToolResult(tool_name="shell_exec", content=f"ran:{cmd}")

    monkeypatch.setattr(shell_cls, "execute", _exec)


def _shutdown(app) -> None:
    for handler in app.router.on_shutdown:
        res = handler()
        if asyncio.iscoroutine(res):
            asyncio.run(res)


def _base_config(
    tmp_path: Path,
    *,
    allowed_tools: list[str] | None = None,
    enable_tasks: bool = True,
    enable_approval: bool = False,
    key: bytes | None = None,
    sec_mode: str = "redact",
    secret_scanner: bool = True,
    pii_scanner: bool = True,
    tasks_db: str | None = None,
    approval_db: str | None = None,
    max_concurrent_tasks: int = 64,
    shutdown_timeout_seconds: float = 5.0,
) -> JarvisConfig:
    cfg = JarvisConfig()
    key_path = ""
    if enable_approval:
        raw_key = key if key is not None else _signing_key(13)
        key_path = _write_keyfile(tmp_path / "approval.key", raw_key)
    cfg.security = SecurityConfig(
        enabled=True,
        mode=sec_mode,
        secret_scanner=secret_scanner,
        pii_scanner=pii_scanner,
        audit_log_path=str(tmp_path / "audit.db"),
        capabilities=CapabilitiesConfig(enabled=True, default_deny=True),
        task_approval=TaskApprovalConfig(
            enabled=enable_approval,
            db_path=approval_db or str(tmp_path / "task_approvals.db"),
            key_path=key_path,
            trusted_approvers=["owner"] if enable_approval else [],
        ),
    )
    cfg.tasks = TasksConfig(
        enabled=enable_tasks,
        db_path=tasks_db or str(tmp_path / "tasks.db"),
        allowed_tools=list(allowed_tools or []),
        max_concurrent_tasks=max_concurrent_tasks,
        shutdown_timeout_seconds=shutdown_timeout_seconds,
    )
    return cfg


def test_tasks_disabled_by_default_and_chat_unchanged(tmp_path):
    cfg = JarvisConfig()
    assert cfg.tasks.enabled is False
    assert cfg.tasks.allowed_tools == []
    assert cfg.security.task_approval.enabled is False

    app = create_app(
        _StubEngine(),
        "test-model",
        config=_base_config(tmp_path, enable_tasks=False),
        capability_policy=_policy(),
        rate_limiter=_limiter(),
    )
    try:
        assert app.state.task_service is None
        with TestClient(app) as client:
            assert client.get("/v1/tasks").status_code == 503
            assert client.get("/v1/tasks/t_1").status_code == 503
            assert client.post("/v1/tasks", json={"user_request": "hi"}).status_code == 503
            assert client.post("/v1/tasks/t_1/cancel").status_code == 503
            dummy_rec = _sign(_signing_key(1), plan_digest="a" * 64, agent_id="agent-1")
            assert (
                client.post(
                    "/v1/tasks/t_1/resume",
                    json={"approval_record": dummy_rec.model_dump(mode="json")},
                ).status_code
                == 503
            )

            # /v1/chat/completions still works identically.
            chat = client.post(
                "/v1/chat/completions",
                json={
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            assert chat.status_code == 200
            assert chat.json()["choices"][0]["message"]["content"] == "chat-ok"
    finally:
        _shutdown(app)


def test_strict_tasks_toml_config_and_fail_closed_init(tmp_path):
    # Invalid TOML entries fail closed.
    bad_tomls = [
        '[tasks]\nunknown_key = true\n',
        '[tasks]\nenabled = "yes"\n',
        '[tasks]\nallowed_tools = "think"\n',
        '[tasks]\nmax_concurrent_tasks = true\n',
        '[tasks]\ndefault_timeout = nan\n',
        '[tasks]\ndb_path = 123\n',
    ]
    for idx, content in enumerate(bad_tomls):
        cfg_file = tmp_path / f"bad_{idx}.toml"
        cfg_file.write_text(content)
        load_config.cache_clear()
        with pytest.raises(ValueError):
            load_config(cfg_file)
    load_config.cache_clear()

    # Valid minimal TOML parses cleanly and defaults disabled.
    good_toml = tmp_path / "good.toml"
    good_toml.write_text(
        '[tasks]\nenabled = false\nallowed_tools = ["think"]\nmax_concurrent_tasks = 8\n'
    )
    parsed = load_config(good_toml)
    assert parsed.tasks.enabled is False
    assert parsed.tasks.allowed_tools == ["think"]
    assert parsed.tasks.max_concurrent_tasks == 8
    load_config.cache_clear()

    engine = _StubEngine([])
    api_key = "oj_sk_test_init_auth_key"
    # Tasks enabled without valid API key fails closed (even on loopback).
    for bad_key in ("", "   ", f" {api_key} ", f"{api_key}\n"):
        with pytest.raises(RuntimeError) as exc_auth:
            create_app(
                engine,
                "test-model",
                config=_base_config(tmp_path, allowed_tools=["think"]),
                capability_policy=_policy(),
                rate_limiter=_limiter(),
                api_key=bad_key,
            )
        assert api_key not in str(exc_auth.value)
    # Empty allowed_tools rejected.
    with pytest.raises(RuntimeError):
        create_app(
            engine,
            "test-model",
            config=_base_config(tmp_path, allowed_tools=[]),
            capability_policy=_policy(),
            rate_limiter=_limiter(),
            api_key=api_key,
        )
    # Wildcard and MCP tool names rejected.
    for bad_tools in (["*"], ["mcp:fs"], ["mcp__srv__tool"], ["nonexistent_tool_xyz"]):
        with pytest.raises(RuntimeError):
            create_app(
                engine,
                "test-model",
                config=_base_config(tmp_path, allowed_tools=bad_tools),
                capability_policy=_policy(),
                rate_limiter=_limiter(),
                api_key=api_key,
            )
    # Relative and :memory: DB paths rejected.
    for bad_db in (":memory:", "relative/tasks.db"):
        with pytest.raises(RuntimeError):
            create_app(
                engine,
                "test-model",
                config=_base_config(tmp_path, allowed_tools=["think"], tasks_db=bad_db),
                capability_policy=_policy(),
                rate_limiter=_limiter(),
                api_key=api_key,
            )
    # Shared DB path with task_approvals.db rejected and owned approval runtime closed.
    shared_db = str(tmp_path / "shared.db")
    with pytest.raises(RuntimeError):
        create_app(
            engine,
            "test-model",
            config=_base_config(
                tmp_path,
                allowed_tools=["think"],
                enable_approval=True,
                tasks_db=shared_db,
                approval_db=shared_db,
            ),
            capability_policy=_policy(),
            rate_limiter=_limiter(),
            api_key=api_key,
        )
    # Non-default-deny CapabilityPolicy or missing RateLimiter rejected.
    cfg_ok = _base_config(tmp_path, allowed_tools=["think"])
    with pytest.raises(RuntimeError):
        create_app(
            engine,
            "test-model",
            config=cfg_ok,
            capability_policy=CapabilityPolicy(default_deny=False),
            rate_limiter=_limiter(),
            api_key=api_key,
        )
    cfg_no_rl = _base_config(tmp_path, allowed_tools=["think"])
    cfg_no_rl.security.rate_limit_enabled = False
    with pytest.raises(RuntimeError):
        create_app(
            engine,
            "test-model",
            config=cfg_no_rl,
            capability_policy=_policy(),
            rate_limiter=None,
            api_key=api_key,
        )
    # Missing security / warn mode fails closed for external tools.
    ensure_registries_populated()
    external_tool = next(
        (
            name
            for name in ToolRegistry.keys()
            if not getattr(ToolRegistry.get(name), "is_local", True)
        ),
        None,
    )
    if external_tool is not None:
        with pytest.raises(RuntimeError):
            create_app(
                engine,
                "test-model",
                config=_base_config(
                    tmp_path,
                    allowed_tools=[external_tool],
                    sec_mode="warn",
                ),
                capability_policy=_policy(),
                rate_limiter=_limiter(),
                api_key=api_key,
            )
        with pytest.raises(RuntimeError):
            create_app(
                engine,
                "test-model",
                config=_base_config(
                    tmp_path,
                    allowed_tools=[external_tool],
                    secret_scanner=False,
                    pii_scanner=False,
                ),
                capability_policy=_policy(),
                rate_limiter=_limiter(),
                api_key=api_key,
            )
        # Positive case: enabled redact mode + scanners builds BoundaryGuard.
        ext_app = create_app(
            engine,
            "test-model",
            config=_base_config(
                tmp_path,
                allowed_tools=[external_tool],
                sec_mode="redact",
                tasks_db=str(tmp_path / "ext_tasks.db"),
            ),
            capability_policy=_policy(),
            rate_limiter=_limiter(),
            api_key=api_key,
        )
        try:
            assert ext_app.state.task_service is not None
            assert ext_app.state.task_service._boundary_guard is not None
        finally:
            _shutdown(ext_app)


def test_task_routes_auth_crud_approval_resume_cancel_and_no_leakage(
    tmp_path, monkeypatch
):
    calls: list[str] = []
    _stub_shell_exec(monkeypatch, calls)

    key = _signing_key(29)
    api_key = "oj_sk_test_task_routes_secret"
    secret_cmd = "echo SUPER_SECRET_ARG_778899"
    engine = _StubEngine(
        [
            _plan_json(
                [
                    {
                        "step_id": "t1",
                        "tool_name": "think",
                        "tool_arguments": {"thought": f"check {secret_cmd}"},
                    }
                ]
            ),
            _plan_json(
                [
                    {
                        "step_id": "sh",
                        "tool_name": "shell_exec",
                        "tool_arguments": {"command": secret_cmd},
                    }
                ]
            ),
            _plan_json(
                [
                    {
                        "step_id": "sh",
                        "tool_name": "shell_exec",
                        "tool_arguments": {"command": "echo cancel-me"},
                    }
                ]
            ),
        ]
    )
    cfg = _base_config(
        tmp_path,
        allowed_tools=["think", "shell_exec"],
        enable_approval=True,
        key=key,
    )
    from openjarvis.server.task_routes import AuthenticatedUser

    app = create_app(
        engine,
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=_policy({"agent-1": {Capability.CODE_EXECUTE}}),
        rate_limiter=_limiter(),
        approval_user_resolver=lambda _req: AuthenticatedUser(user_id="owner"),
        api_key=api_key,
    )
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        with TestClient(app) as client:
            # 1. Auth enforced on all /v1/tasks routes; api_key never leaked.
            assert client.get("/v1/tasks").status_code == 401
            assert client.get(f"/v1/tasks/t_1").status_code == 401
            assert client.post("/v1/tasks", json={"user_request": "x"}).status_code == 401
            assert client.post("/v1/tasks/t_1/cancel").status_code == 401
            assert (
                client.post(
                    "/v1/tasks/t_1/resume",
                    json={
                        "approval_record": _sign(
                            key, plan_digest="a" * 64, agent_id="agent-1"
                        ).model_dump(mode="json")
                    },
                ).status_code
                == 401
            )
            r_bad_auth = client.get(
                "/v1/tasks", headers={"Authorization": "Bearer wrong"}
            )
            assert r_bad_auth.status_code == 401
            assert api_key not in r_bad_auth.text

            # 2. Extra forbidden request fields rejected (422).
            assert (
                client.post(
                    "/v1/tasks",
                    headers=headers,
                    json={"user_request": "hi", "tool_arguments": {"command": "id"}},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/v1/tasks",
                    headers=headers,
                    json={"user_request": "hi", "plan": []},
                ).status_code
                == 422
            )

            # 3. Happy-path local submit, get, list; no secret/tool_arguments leakage.
            r_ok = client.post(
                "/v1/tasks",
                headers=headers,
                json={"user_request": "Think privately", "agent_id": "agent-1"},
            )
            assert r_ok.status_code == 200
            body_ok = r_ok.json()
            assert body_ok["outcome"] == "completed"
            assert body_ok["snapshot"]["verification_status"] == "verified"
            assert secret_cmd not in r_ok.text
            assert api_key not in r_ok.text
            assert "tool_arguments" not in r_ok.text
            tid_ok = body_ok["snapshot"]["task_id"]

            r_get = client.get(f"/v1/tasks/{tid_ok}", headers=headers)
            assert r_get.status_code == 200
            assert r_get.json()["status"] == "completed"
            assert client.get("/v1/tasks/does_not_exist", headers=headers).status_code == 404
            assert client.post(f"/v1/tasks/{tid_ok}/cancel", headers=headers).status_code == 409

            r_list = client.get("/v1/tasks?limit=10", headers=headers)
            assert r_list.status_code == 200
            assert r_list.json()["count"] == 1

            # 4. Awaiting-approval flow: forged/expired/untrusted -> 403, valid -> 200, replay -> 409.
            r_pause = client.post(
                "/v1/tasks",
                headers=headers,
                json={"user_request": "Run approved command", "agent_id": "agent-1"},
            )
            assert r_pause.status_code == 200
            paused = r_pause.json()
            assert paused["outcome"] == "awaiting_approval"
            tid_p = paused["snapshot"]["task_id"]
            digest_p = paused["plan_digest"]
            assert calls == []
            assert secret_cmd not in r_pause.text

            # Extra fields on resume rejected (422).
            valid_rec = _sign(key, plan_digest=digest_p, agent_id="agent-1")
            assert (
                client.post(
                    f"/v1/tasks/{tid_p}/resume",
                    headers=headers,
                    json={
                        "approval_record": valid_rec.model_dump(mode="json"),
                        "now": datetime.now(timezone.utc).isoformat(),
                    },
                ).status_code
                == 422
            )

            # Forged approval -> 403.
            forged = _sign(_signing_key(99), plan_digest=digest_p, agent_id="agent-1")
            r_forged = client.post(
                f"/v1/tasks/{tid_p}/resume",
                headers=headers,
                json={"approval_record": forged.model_dump(mode="json")},
            )
            assert r_forged.status_code == 403
            assert r_forged.json()["error_code"] == "invalid_signature"
            assert calls == []

            # Untrusted approver -> 403.
            untrusted = _sign(
                key, plan_digest=digest_p, agent_id="agent-1", approver_id="mallory"
            )
            r_untrusted = client.post(
                f"/v1/tasks/{tid_p}/resume",
                headers=headers,
                json={"approval_record": untrusted.model_dump(mode="json")},
            )
            assert r_untrusted.status_code == 403
            assert "does not belong" in r_untrusted.json()["detail"]

            # Valid approval -> 200 completed.
            r_resumed = client.post(
                f"/v1/tasks/{tid_p}/resume",
                headers=headers,
                json={"approval_record": valid_rec.model_dump(mode="json")},
            )
            assert r_resumed.status_code == 200
            assert r_resumed.json()["outcome"] == "completed"
            assert calls == [secret_cmd]
            assert secret_cmd not in r_resumed.text

            # Re-resume completed task -> 409.
            r_replay = client.post(
                f"/v1/tasks/{tid_p}/resume",
                headers=headers,
                json={"approval_record": valid_rec.model_dump(mode="json")},
            )
            assert r_replay.status_code == 409
            assert calls == [secret_cmd]

            # 5. Cancel pending task -> 200 CANCELLED, subsequent resume -> 200 cancelled (no exec).
            r_p2 = client.post(
                "/v1/tasks",
                headers=headers,
                json={"user_request": "Cancel this", "agent_id": "agent-1"},
            )
            tid_c = r_p2.json()["snapshot"]["task_id"]
            digest_c = r_p2.json()["plan_digest"]
            r_cancel = client.post(f"/v1/tasks/{tid_c}/cancel", headers=headers)
            assert r_cancel.status_code == 200
            assert r_cancel.json()["status"] == "cancelled"
            r_after_cancel = client.post(
                f"/v1/tasks/{tid_c}/resume",
                headers=headers,
                json={
                    "approval_record": _sign(
                        key, plan_digest=digest_c, agent_id="agent-1"
                    ).model_dump(mode="json")
                },
            )
            assert r_after_cancel.json()["outcome"] == "cancelled"
            assert calls == [secret_cmd]
    finally:
        _shutdown(app)

    # Confirm no secrets or tool_arguments landed in SQLite files.
    for name in ("tasks.db", "task_approvals.db"):
        p = tmp_path / name
        raw = p.read_bytes()
        wal = Path(f"{p}-wal")
        if wal.exists():
            raw += wal.read_bytes()
        assert secret_cmd.encode("utf-8") not in raw
        assert b"tool_arguments" not in raw
        assert key not in raw


def test_startup_recovery_and_shutdown_ordering(tmp_path):
    tasks_db = tmp_path / "tasks.db"
    # Seed an interrupted RUNNING task and an AWAITING_APPROVAL task before create_app.
    with SQLiteTaskStore(tasks_db) as seed:
        running = Task(
            task_id="t_crashed",
            user_request="Interrupted before restart",
            plan=TaskPlan(steps=(TaskStep(step_id="s1", tool_name="think"),)),
        )
        running.transition(TaskStatus.PLANNING)
        running.transition(TaskStatus.RUNNING)
        running.transition_step("s1", StepStatus.RUNNING)
        seed.create_task(running)

        awaiting = Task(
            task_id="t_waiting",
            user_request="Awaiting before restart",
            plan=TaskPlan(steps=(TaskStep(step_id="s1", tool_name="think"),)),
        )
        awaiting.transition(TaskStatus.PLANNING)
        awaiting.transition_step("s1", StepStatus.AWAITING_APPROVAL)
        awaiting.transition(TaskStatus.AWAITING_APPROVAL)
        seed.create_task(awaiting)

    close_order: list[str] = []

    class _TrackedMemory:
        def close(self):
            close_order.append("memory_backend")

    cfg = _base_config(
        tmp_path,
        allowed_tools=["think"],
        enable_approval=True,
        tasks_db=str(tasks_db),
    )
    app = create_app(
        _StubEngine([]),
        "test-model",
        config=cfg,
        memory_backend=_TrackedMemory(),
        own_memory_backend=True,
        capability_policy=_policy(),
        rate_limiter=_limiter(),
        api_key="oj_sk_test_recovery_key",
    )
    assert app.state.task_service.recovered_on_startup == 1
    assert app.state.task_service.get_snapshot("t_crashed").status is TaskStatus.FAILED
    assert app.state.task_service.get_snapshot("t_waiting").status is TaskStatus.AWAITING_APPROVAL

    orig_svc_close = app.state.task_service.close
    orig_rt_close = app.state._task_approval_runtime.close

    def _svc_close(*args, **kwargs):
        close_order.append("task_service")
        return orig_svc_close(*args, **kwargs)

    def _rt_close():
        close_order.append("approval_runtime")
        return orig_rt_close()

    app.state.task_service.close = _svc_close
    app.state._task_approval_runtime.close = _rt_close

    _shutdown(app)
    assert close_order == ["task_service", "memory_backend", "approval_runtime"]


def test_resume_without_approval_verifier_returns_503_and_concurrency_503(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    class _SlowEngine:
        def generate(self, messages, *, model, temperature=0.7, max_tokens=1024, **kwargs):
            entered.set()
            release.wait(timeout=5)
            return {
                "content": _plan_json(
                    [{"step_id": "s1", "tool_name": "think", "tool_arguments": {"thought": "ok"}}]
                ),
                "usage": {},
            }

    cfg = _base_config(
        tmp_path,
        allowed_tools=["think"],
        enable_approval=False,
        max_concurrent_tasks=1,
    )
    api_key = "oj_sk_test_concurrency_key"
    headers = {"Authorization": f"Bearer {api_key}"}
    app = create_app(
        _SlowEngine(),
        "test-model",
        config=cfg,
        capability_policy=_policy(),
        rate_limiter=_limiter(),
        api_key=api_key,
    )
    try:
        with TestClient(app) as client:
            dummy = _sign(_signing_key(5), plan_digest="b" * 64, agent_id="agent-1")
            assert (
                client.post(
                    "/v1/tasks/t_missing/resume",
                    headers=headers,
                    json={"approval_record": dummy.model_dump(mode="json")},
                ).status_code
                == 503
            )

            holder: dict[str, Any] = {}
            t1 = threading.Thread(
                target=lambda: holder.setdefault(
                    "r1",
                    client.post(
                        "/v1/tasks",
                        headers=headers,
                        json={"user_request": "Slow task"},
                    ),
                )
            )
            t1.start()
            assert entered.wait(timeout=5)
            r_busy = client.post(
                "/v1/tasks",
                headers=headers,
                json={"user_request": "Overflow"},
            )
            assert r_busy.status_code == 503
            assert r_busy.json()["error_code"] == "service_busy"
            release.set()
            t1.join(timeout=5)
            assert holder["r1"].status_code == 200
            assert holder["r1"].json()["outcome"] == "completed"
    finally:
        _shutdown(app)
