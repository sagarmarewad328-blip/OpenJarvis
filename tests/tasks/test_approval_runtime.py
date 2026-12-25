"""Focused tests for Task 3.4.3.3 application approval runtime integration."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import secrets
import stat
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from openjarvis.agents.tool_resolver import ensure_registries_populated
from openjarvis.core.config import JarvisConfig, TaskApprovalConfig, load_config
from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.security.capabilities import Capability, CapabilityPolicy
from openjarvis.security.rate_limiter import RateLimiter
from openjarvis.server.app import create_app
from openjarvis.tasks import (
    MAX_KEY_INPUT_BYTES,
    ApprovalVerifier,
    PersistentHMACApprovalVerifier,
    SQLiteTaskApprovalStore,
    Task,
    TaskApprovalRuntime,
    TaskApprovalRuntimeError,
    TaskExecutor,
    TaskPlan,
    TaskStatus,
    TaskStep,
    build_task_approval_runtime,
    build_tool_catalog,
    load_task_approval_key,
    run_security_preflight,
    sign_approval_record,
    validate_plan,
)
from openjarvis.tasks.executor import _build_planning_envelope


def _write_key(path: Path, data: bytes, *, mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(mode)
    return path


def _make_config(tmp_path: Path, **overrides) -> JarvisConfig:
    cfg = JarvisConfig()
    cfg.security.enabled = False
    cfg.traces.enabled = False
    cfg.security.task_approval = TaskApprovalConfig(
        db_path=str(tmp_path / "approvals" / "task_approvals.db"),
        **overrides,
    )
    return cfg


def _dummy_engine():
    return SimpleNamespace(name="dummy", model="dummy", health=lambda: True)


def _sign_shell_task(
    key: bytes,
    *,
    agent_id: str,
    command: str = "echo safe",
):
    ensure_registries_populated()
    from openjarvis.agents.tool_resolver import resolve_agent_tools

    task = Task(
        user_request="Run approved shell task",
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
    policy = CapabilityPolicy(default_deny=True)
    policy.grant(agent_id, Capability.CODE_EXECUTE, "shell_exec")
    resolved = resolve_agent_tools(
        {"config": {"tools": ["shell_exec"], "mcp_tools": False}},
        engine=None,
        model="",
    )
    try:
        cat = build_tool_catalog(resolved, allow_mcp=False)
        val = validate_plan(_build_planning_envelope(task), cat, allow_mcp=False)
        pf = run_security_preflight(
            val, cat, capability_policy=policy, agent_id=agent_id, allow_mcp=False
        )
    finally:
        resolved.close()
    now = datetime.now(timezone.utc)
    rec = sign_approval_record(
        signing_key=key,
        approval_id=f"apr_{secrets.token_hex(6)}",
        plan_digest=pf.plan_digest,
        agent_id=agent_id,
        approver_id="owner",
        issued_at=now,
        expires_at=now + timedelta(minutes=5),
        nonce=secrets.token_hex(16),
    )
    return task, policy, rec


# ---------------------------------------------------------------------------
# Key loader security
# ---------------------------------------------------------------------------


def test_key_loader_accepts_owner_only_file_and_formats(tmp_path):
    raw = bytes(range(128, 160))  # deterministic 32-byte binary key
    raw_file = _write_key(tmp_path / "raw.key", raw, mode=0o600)
    assert load_task_approval_key(key_path=str(raw_file)) == raw

    ro_file = _write_key(tmp_path / "ro.key", raw, mode=0o400)
    assert load_task_approval_key(key_path=str(ro_file)) == raw

    hex_file = _write_key(tmp_path / "hex.key", f"hex:{raw.hex()}\n".encode("ascii"))
    assert load_task_approval_key(key_path=str(hex_file)) == raw

    b64 = base64.b64encode(raw).decode("ascii")
    b64_file = _write_key(tmp_path / "b64.key", f"base64:{b64}\n".encode("ascii"))
    assert load_task_approval_key(key_path=str(b64_file)) == raw

    plain_hex_file = _write_key(tmp_path / "plain_hex.key", raw.hex().encode("ascii"))
    assert load_task_approval_key(key_path=str(plain_hex_file)) == raw

    plain_b64_file = _write_key(tmp_path / "plain_b64.key", b64.encode("ascii"))
    assert load_task_approval_key(key_path=str(plain_b64_file)) == raw


def test_key_loader_rejects_ambiguous_encodings_bom_comments_and_low_entropy(tmp_path, monkeypatch):
    # Short pure-hex strings must NEVER fall through to base64 or raw ASCII.
    short_hex_22 = secrets.token_hex(22)  # 44 chars -> 22 bytes entropy
    short_hex_16 = secrets.token_hex(16)  # 32 chars -> 16 bytes entropy
    for val in (short_hex_22, short_hex_16):
        monkeypatch.setenv("OJ_AMBIG", val)
        with pytest.raises(TaskApprovalRuntimeError) as e_env:
            load_task_approval_key(key_env_var="OJ_AMBIG")
        assert e_env.value.code == "invalid_key"
        assert e_env.value.__context__ is None
        kf = _write_key(tmp_path / f"ambig_{len(val)}.key", val.encode("ascii"), mode=0o600)
        with pytest.raises(TaskApprovalRuntimeError) as e_file:
            load_task_approval_key(key_path=str(kf))
        assert e_file.value.code == "invalid_key"

    # Malformed prefixed keyfile with comment and UTF-8 BOM must fail closed.
    comment_kf = _write_key(tmp_path / "comment.key", b"hex:" + b"a1" * 32 + b"\n# comment", mode=0o600)
    with pytest.raises(TaskApprovalRuntimeError) as e_cmt:
        load_task_approval_key(key_path=str(comment_kf))
    assert e_cmt.value.code == "invalid_key"

    bom_kf = _write_key(tmp_path / "bom.key", b"\xef\xbb\xbfhex:" + b"a1" * 32, mode=0o600)
    with pytest.raises(TaskApprovalRuntimeError) as e_bom:
        load_task_approval_key(key_path=str(bom_kf))
    assert e_bom.value.code == "invalid_key"

    # Zero-entropy base64 key rejected.
    zero_b64 = "A" * 44
    monkeypatch.setenv("OJ_ZERO", zero_b64)
    with pytest.raises(TaskApprovalRuntimeError) as e_zero:
        load_task_approval_key(key_env_var="OJ_ZERO")
    assert e_zero.value.code == "invalid_key"

    # Executable owner-only file (0700) rejected.
    exec_kf = _write_key(tmp_path / "exec.key", bytes(range(128, 160)), mode=0o700)
    with pytest.raises(TaskApprovalRuntimeError) as e_exec:
        load_task_approval_key(key_path=str(exec_kf))
    assert e_exec.value.code == "insecure_key_permissions"

    # FIFO/named pipe rejected immediately without hanging.
    fifo = tmp_path / "pipe.key"
    os.mkfifo(fifo, 0o600)
    with pytest.raises(TaskApprovalRuntimeError) as e_fifo:
        load_task_approval_key(key_path=str(fifo))
    assert e_fifo.value.code == "invalid_key_path"
    assert e_fifo.value.__context__ is None

    # Relative key path rejected.
    with pytest.raises(TaskApprovalRuntimeError) as e_rel:
        load_task_approval_key(key_path="relative.key")
    assert e_rel.value.code == "invalid_key_path"


def test_key_loader_rejects_bad_permissions_symlinks_owner_and_sizes(tmp_path, monkeypatch):
    raw = secrets.token_bytes(32)

    # Neither or both sources rejected.
    with pytest.raises(TaskApprovalRuntimeError) as e_none:
        load_task_approval_key()
    assert e_none.value.code == "missing_key"

    kf = _write_key(tmp_path / "k.key", raw, mode=0o600)
    monkeypatch.setenv("OJ_TEST_KEY", raw.hex())
    with pytest.raises(TaskApprovalRuntimeError) as e_both:
        load_task_approval_key(key_path=str(kf), key_env_var="OJ_TEST_KEY")
    assert e_both.value.code == "invalid_key_config"

    # Group/world readable rejected without leaking path or bytes.
    for bad_mode in (0o640, 0o644, 0o604):
        bad_file = _write_key(tmp_path / f"bad_{oct(bad_mode)}.key", raw, mode=bad_mode)
        with pytest.raises(TaskApprovalRuntimeError) as e_perm:
            load_task_approval_key(key_path=str(bad_file))
        assert e_perm.value.code == "insecure_key_permissions"
        assert str(bad_file) not in str(e_perm.value)

    # Symlink file and symlink parent rejected.
    sym_file = tmp_path / "sym.key"
    sym_file.symlink_to(kf)
    with pytest.raises(TaskApprovalRuntimeError) as e_sym:
        load_task_approval_key(key_path=str(sym_file))
    assert e_sym.value.code == "invalid_key_path"

    real_dir = tmp_path / "real_dir"
    nested_key = _write_key(real_dir / "nested.key", raw, mode=0o600)
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(TaskApprovalRuntimeError) as e_symdir:
        load_task_approval_key(key_path=str(sym_dir / "nested.key"))
    assert e_symdir.value.code == "invalid_key_path"

    # Directory path and empty path rejected.
    with pytest.raises(TaskApprovalRuntimeError):
        load_task_approval_key(key_path=str(real_dir))
    with pytest.raises(TaskApprovalRuntimeError):
        load_task_approval_key(key_path="   ")

    # Wrong owner UID rejected.
    orig_fstat = os.fstat

    def fake_fstat(fd: int):
        st = orig_fstat(fd)
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_uid=st.st_uid + 1,
            st_size=st.st_size,
        )

    monkeypatch.setattr(os, "fstat", fake_fstat)
    with pytest.raises(TaskApprovalRuntimeError) as e_uid:
        load_task_approval_key(key_path=str(nested_key))
    assert e_uid.value.code == "insecure_key_permissions"
    monkeypatch.setattr(os, "fstat", orig_fstat)

    # Too short, empty, and oversized files rejected.
    empty_file = _write_key(tmp_path / "empty.key", b"", mode=0o600)
    with pytest.raises(TaskApprovalRuntimeError):
        load_task_approval_key(key_path=str(empty_file))

    short_file = _write_key(tmp_path / "short.key", b"x" * 31, mode=0o600)
    with pytest.raises(TaskApprovalRuntimeError) as e_short:
        load_task_approval_key(key_path=str(short_file))
    assert e_short.value.code == "invalid_key"

    big_file = _write_key(tmp_path / "big.key", b"A" * (MAX_KEY_INPUT_BYTES + 1), mode=0o600)
    with pytest.raises(TaskApprovalRuntimeError) as e_big:
        load_task_approval_key(key_path=str(big_file))
    assert e_big.value.code == "invalid_key"


def test_key_loader_env_var_validation_and_redaction(monkeypatch):
    raw = secrets.token_bytes(32)
    monkeypatch.setenv("OJ_APR_HEX", f"hex:{raw.hex()}")
    assert load_task_approval_key(key_env_var="OJ_APR_HEX") == raw

    b64 = base64.b64encode(raw).decode("ascii")
    monkeypatch.setenv("OJ_APR_B64", b64)
    assert load_task_approval_key(key_env_var="OJ_APR_B64") == raw

    secret_bad = "NOT_A_VALID_SECRET_VALUE_MUST_NOT_LEAK"
    monkeypatch.setenv("OJ_APR_BAD", secret_bad)
    with pytest.raises(TaskApprovalRuntimeError) as e_bad:
        load_task_approval_key(key_env_var="OJ_APR_BAD")
    assert e_bad.value.code == "invalid_key"
    assert secret_bad not in str(e_bad.value)

    monkeypatch.setenv("OJ_APR_SHORT", secrets.token_hex(16))
    with pytest.raises(TaskApprovalRuntimeError):
        load_task_approval_key(key_env_var="OJ_APR_SHORT")

    monkeypatch.setenv("OJ_APR_BIG", "a" * (MAX_KEY_INPUT_BYTES + 2))
    with pytest.raises(TaskApprovalRuntimeError):
        load_task_approval_key(key_env_var="OJ_APR_BIG")

    with pytest.raises(TaskApprovalRuntimeError) as e_name:
        load_task_approval_key(key_env_var="INVALID-NAME!")
    assert e_name.value.code == "invalid_key_env"

    with pytest.raises(TaskApprovalRuntimeError) as e_missing:
        load_task_approval_key(key_env_var="OJ_DOES_NOT_EXIST_XYZ")
    assert e_missing.value.code == "missing_key"


# ---------------------------------------------------------------------------
# Config parsing and runtime lifecycle
# ---------------------------------------------------------------------------


def test_task_approval_config_defaults_and_toml_round_trip(tmp_path):
    default_cfg = JarvisConfig()
    assert default_cfg.security.task_approval.enabled is False
    assert default_cfg.security.task_approval.trusted_approvers == []
    assert default_cfg.security.task_approval.require_persisted is False

    toml_path = tmp_path / "config.toml"
    toml_path.write_text(
        """
[security.task_approval]
enabled = true
db_path = "/tmp/example_task_approvals.db"
key_env_var = "OJ_TASK_APPROVAL_KEY"
trusted_approvers = ["owner", "ops"]
require_persisted = true
max_clock_skew_seconds = 30
max_ttl_seconds = 600
""",
        encoding="utf-8",
    )
    loaded = load_config(toml_path)
    ta = loaded.security.task_approval
    assert ta.enabled is True
    assert ta.db_path == "/tmp/example_task_approvals.db"
    assert ta.key_env_var == "OJ_TASK_APPROVAL_KEY"
    assert ta.trusted_approvers == ["owner", "ops"]
    assert ta.require_persisted is True
    assert ta.max_clock_skew_seconds == 30
    assert ta.max_ttl_seconds == 600

    # Single-item trusted_approvers preserved.
    one_toml = tmp_path / "one.toml"
    one_toml.write_text(
        '[security.task_approval]\nenabled = true\ntrusted_approvers = ["solo"]\n',
        encoding="utf-8",
    )
    assert load_config(one_toml).security.task_approval.trusted_approvers == ["solo"]

    # Non-table, unknown/secret keys, and type confusion fail closed.
    bad_tomls = [
        "[security]\ntask_approval = true\n",
        '[security.task_approval]\nsigning_key = "PLAINTEXT_SECRET"\n',
        "[security.task_approval]\nrequire_persist = true\n",
        "[security.task_approval]\nenabled = 1\n",
        "[security.task_approval]\nrequire_persisted = 1\n",
        "[security.task_approval]\nmax_ttl_seconds = true\n",
        '[security.task_approval]\ntrusted_approvers = "owner"\n',
    ]
    for i, body in enumerate(bad_tomls):
        bad_path = tmp_path / f"bad_{i}.toml"
        bad_path.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(bad_path)


def test_runtime_rejects_memory_and_relative_db_paths(tmp_path):
    raw = bytes(range(128, 160))
    kf = _write_key(tmp_path / "k.key", raw, mode=0o600)
    for bad_db in (":memory:", "relative_approvals.db"):
        cfg = TaskApprovalConfig(
            enabled=True,
            db_path=bad_db,
            key_path=str(kf),
            trusted_approvers=["owner"],
        )
        with pytest.raises(TaskApprovalRuntimeError) as err:
            build_task_approval_runtime(cfg)
        assert err.value.code == "invalid_db_path"


def test_runtime_closes_store_on_verifier_init_failure_and_is_idempotent(tmp_path, monkeypatch):
    raw = secrets.token_bytes(32)
    kf = _write_key(tmp_path / "k.key", raw, mode=0o600)
    db_path = tmp_path / "store" / "task_approvals.db"
    cfg = TaskApprovalConfig(
        enabled=True,
        db_path=str(db_path),
        key_path=str(kf),
        trusted_approvers=["owner"],
        max_ttl_seconds=999_999,  # invalid (> MAX_APPROVAL_TTL_SECONDS)
    )
    closed_flags: list[bool] = []
    orig_close = SQLiteTaskApprovalStore.close

    def track_close(self):
        closed_flags.append(True)
        return orig_close(self)

    monkeypatch.setattr(SQLiteTaskApprovalStore, "close", track_close)
    with pytest.raises(TaskApprovalRuntimeError) as err:
        build_task_approval_runtime(cfg)
    assert err.value.code == "approval_runtime_error"
    assert str(kf) not in str(err.value)
    assert str(db_path) not in str(err.value)
    assert closed_flags == [True]

    # Idempotent close and safe repr.
    cfg.max_ttl_seconds = 600
    rt = build_task_approval_runtime(cfg)
    assert str(kf) not in repr(rt)
    assert str(db_path) not in repr(rt)
    assert raw.hex() not in repr(rt)
    assert isinstance(rt.verifier, ApprovalVerifier)
    rt.close()
    rt.close()
    assert rt.is_closed is True


# ---------------------------------------------------------------------------
# FastAPI create_app() DI, fail-closed startup, shutdown ordering, executor E2E
# ---------------------------------------------------------------------------


def _run_shutdown_handlers(app) -> None:
    for handler in app.router.on_shutdown:
        result = handler()
        if asyncio.iscoroutine(result):
            asyncio.run(result)


def test_create_app_disabled_by_default_creates_no_db_and_fails_closed_when_enabled(tmp_path):
    cfg = _make_config(tmp_path, enabled=False)
    app = create_app(_dummy_engine(), "dummy", config=cfg)
    assert app.state.task_approval_verifier is None
    assert not Path(cfg.security.task_approval.db_path).exists()

    # Enabled without key source fails closed on startup.
    bad_cfg = _make_config(tmp_path, enabled=True, trusted_approvers=["owner"])
    with pytest.raises(TaskApprovalRuntimeError) as e_missing:
        create_app(_dummy_engine(), "dummy", config=bad_cfg)
    assert e_missing.value.code == "missing_key"

    # Enabled with insecure 0644 keyfile fails closed without leaking path.
    raw = secrets.token_bytes(32)
    bad_key = _write_key(tmp_path / "world.key", raw, mode=0o644)
    perm_cfg = _make_config(
        tmp_path,
        enabled=True,
        key_path=str(bad_key),
        trusted_approvers=["owner"],
    )
    with pytest.raises(TaskApprovalRuntimeError) as e_perm:
        create_app(_dummy_engine(), "dummy", config=perm_cfg)
    assert e_perm.value.code == "insecure_key_permissions"
    assert str(bad_key) not in str(e_perm.value)

    # Enabled without trusted_approvers fails closed.
    good_key = _write_key(tmp_path / "good.key", raw, mode=0o600)
    no_approvers_cfg = _make_config(
        tmp_path,
        enabled=True,
        key_path=str(good_key),
        trusted_approvers=[],
    )
    with pytest.raises(TaskApprovalRuntimeError) as e_appr:
        create_app(_dummy_engine(), "dummy", config=no_approvers_cfg)
    assert e_appr.value.code == "invalid_approvers"

    # Non-TaskApprovalConfig on config.security.task_approval fails closed.
    corrupt_cfg = _make_config(tmp_path, enabled=False)
    corrupt_cfg.security.task_approval = True  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="TaskApprovalConfig"):
        create_app(_dummy_engine(), "dummy", config=corrupt_cfg)


def test_create_app_injection_ownership_and_no_secret_leak(tmp_path):
    raw = secrets.token_bytes(32)
    kf = _write_key(tmp_path / "owner.key", raw, mode=0o600)
    cfg = _make_config(
        tmp_path,
        enabled=True,
        key_path=str(kf),
        trusted_approvers=["owner"],
    )
    ext_db = tmp_path / "external.db"
    with SQLiteTaskApprovalStore(ext_db) as ext_store:
        ext_verifier = PersistentHMACApprovalVerifier(
            signing_key=raw,
            trusted_approvers=["owner"],
            store=ext_store,
        )
        # Store without verifier rejected.
        with pytest.raises(ValueError, match="task_approval_verifier"):
            create_app(_dummy_engine(), "dummy", config=cfg, task_approval_store=ext_store)
        # Non-ApprovalVerifier, non-callable verify, and invalid store rejected.
        for bad_verifier in (object(), True, 123, SimpleNamespace(verify=True)):
            with pytest.raises(TypeError, match="verify"):
                create_app(_dummy_engine(), "dummy", config=cfg, task_approval_verifier=bad_verifier)
        with pytest.raises(TypeError, match="SQLiteTaskApprovalStore"):
            create_app(
                _dummy_engine(),
                "dummy",
                config=cfg,
                task_approval_verifier=ext_verifier,
                task_approval_store="not-a-store",
            )

        app = create_app(
            _dummy_engine(),
            "dummy",
            config=cfg,
            task_approval_verifier=ext_verifier,
            task_approval_store=ext_store,
        )
        assert app.state.task_approval_verifier is ext_verifier
        assert app.state._owns_task_approval_runtime is False

        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.text
        assert raw.hex() not in body
        assert str(kf) not in body
        assert cfg.security.task_approval.db_path not in body

        _run_shutdown_handlers(app)
        # Caller-owned store must NOT be closed by app shutdown.
        assert ext_store._closed is False


def test_create_app_shutdown_waits_for_worker_drain_and_skips_when_alive(tmp_path):
    raw = secrets.token_bytes(32)
    kf = _write_key(tmp_path / "k.key", raw, mode=0o600)
    cfg = _make_config(
        tmp_path,
        enabled=True,
        key_path=str(kf),
        trusted_approvers=["owner"],
    )
    app = create_app(_dummy_engine(), "dummy", config=cfg)
    rt = app.state._task_approval_runtime
    assert isinstance(rt, TaskApprovalRuntime)
    assert stat.S_IMODE(Path(cfg.security.task_approval.db_path).stat().st_mode) == 0o600

    # A live managed worker prevents premature close.
    release = threading.Event()
    started = threading.Event()

    def live_worker():
        started.set()
        release.wait(timeout=5.0)

    worker = threading.Thread(target=live_worker, daemon=True)
    worker.start()
    assert started.wait(timeout=1.0)
    with app.state._managed_worker_lock:
        app.state._managed_workers.add(worker)

    import openjarvis.server.app as app_module

    orig_drain = app_module._MANAGED_SHUTDOWN_DRAIN_SECONDS
    app_module._MANAGED_SHUTDOWN_DRAIN_SECONDS = 0.05
    try:
        _run_shutdown_handlers(app)
        assert rt.is_closed is False
    finally:
        app_module._MANAGED_SHUTDOWN_DRAIN_SECONDS = orig_drain
        release.set()
        worker.join(timeout=2.0)

    # Once drained, shutdown closes the owned runtime cleanly.
    _run_shutdown_handlers(app)
    assert rt.is_closed is True
    assert app.state.task_approval_verifier is None

    # Live scheduler drain failure also prevents premature close.
    app2 = create_app(_dummy_engine(), "dummy", config=cfg)
    rt2 = app2.state._task_approval_runtime
    app2.state.agent_scheduler = SimpleNamespace(
        request_stop=lambda: None,
        wait_stopped=lambda timeout=None: False,
    )
    _run_shutdown_handlers(app2)
    assert rt2.is_closed is False
    app2.state.agent_scheduler = SimpleNamespace(
        request_stop=lambda: None,
        wait_stopped=lambda timeout=None: True,
    )
    _run_shutdown_handlers(app2)
    assert rt2.is_closed is True


def test_create_app_failure_before_return_does_not_open_approval_store(tmp_path, monkeypatch):
    raw = bytes(range(128, 160))
    kf = _write_key(tmp_path / "k.key", raw, mode=0o600)
    db_path = tmp_path / "no_leak.db"
    cfg = _make_config(
        tmp_path,
        enabled=True,
        key_path=str(kf),
        trusted_approvers=["owner"],
    )
    cfg.security.task_approval.db_path = str(db_path)
    monkeypatch.setattr(
        "openjarvis.server.app.include_all_routes",
        lambda app: (_ for _ in ()).throw(RuntimeError("route failure")),
    )
    with pytest.raises(RuntimeError, match="route failure"):
        create_app(_dummy_engine(), "dummy", config=cfg)
    assert not db_path.exists()


def test_end_to_end_app_verifier_with_task_executor_blocks_replay_after_restart(tmp_path, monkeypatch):
    ensure_registries_populated()
    calls: list[str] = []
    monkeypatch.setattr(
        ToolRegistry.get("shell_exec"),
        "execute",
        lambda self, **params: (
            calls.append(params["command"]),
            ToolResult(tool_name="shell_exec", content="ok"),
        )[1],
    )
    raw = secrets.token_bytes(32)
    kf = _write_key(tmp_path / "e2e.key", raw, mode=0o600)
    cfg = _make_config(
        tmp_path,
        enabled=True,
        key_path=str(kf),
        trusted_approvers=["owner"],
    )
    agent_id = "task:app-e2e"
    task1, policy, rec = _sign_shell_task(raw, agent_id=agent_id)

    app1 = create_app(_dummy_engine(), "dummy", config=cfg)
    try:
        res1 = TaskExecutor(
            task1,
            capability_policy=policy,
            rate_limiter=RateLimiter(),
            agent_id=agent_id,
            approval_verifier=app1.state.task_approval_verifier,
            approval_record=rec,
        ).run()
        assert res1.success is True
        assert res1.status is TaskStatus.VERIFYING
        assert calls == ["echo safe"]
    finally:
        _run_shutdown_handlers(app1)

    # Fresh app instance after shutdown MUST reject replay.
    task2, policy2, _ = _sign_shell_task(raw, agent_id=agent_id)
    app2 = create_app(_dummy_engine(), "dummy", config=cfg)
    try:
        res2 = TaskExecutor(
            task2,
            capability_policy=policy2,
            rate_limiter=RateLimiter(),
            agent_id=agent_id,
            approval_verifier=app2.state.task_approval_verifier,
            approval_record=rec,
        ).run()
        assert res2.status is TaskStatus.AWAITING_APPROVAL
        assert res2.error_code == "nonce_replayed"
        assert calls == ["echo safe"]
    finally:
        _run_shutdown_handlers(app2)
