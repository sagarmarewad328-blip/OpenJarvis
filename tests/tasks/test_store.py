"""Focused tests for Task 3.6.1 persistent SQLite TaskStore."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import sqlite3
import stat
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from openjarvis.tasks import (
    DEFAULT_TASKS_DB_FILENAME,
    SQLiteTaskStore,
    StepStatus,
    TASKS_SCHEMA_VERSION,
    Task,
    TaskPlan,
    TaskStatus,
    TaskStep,
    TaskStoreError,
)


def _digest(label: str = "plan-v1") -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _make_task(
    *,
    task_id: str | None = None,
    user_request: str = "Run the approved task",
    steps: list[TaskStep] | None = None,
) -> Task:
    plan_steps = steps or [
        TaskStep(
            step_id="s1",
            tool_name="think",
            tool_arguments={"thought": "SECRET_TOOL_ARG_DO_NOT_PERSIST"},
            expected_outcome="Confirm result",
        )
    ]
    kwargs = {"user_request": user_request, "plan": TaskPlan(steps=plan_steps)}
    if task_id is not None:
        kwargs["task_id"] = task_id
    return Task(**kwargs)


def _mp_cancel_worker(db_path: str, task_id: str, barrier, queue) -> None:
    with SQLiteTaskStore(db_path) as store:
        barrier.wait()
        try:
            snap = store.cancel_task(task_id, expected_version=1)
            queue.put(("ok", snap.status.value if snap else None))
        except TaskStoreError as exc:
            queue.put(("err", exc.code))


def test_default_path_permissions_and_symlink_fifo_protection(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path / "oj_home"))
    with SQLiteTaskStore() as store:
        expected_db = (tmp_path / "oj_home" / DEFAULT_TASKS_DB_FILENAME).resolve()
        assert expected_db.exists()
        assert stat.S_IMODE(expected_db.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(expected_db.stat().st_mode) == 0o600
        for suffix in ("-wal", "-shm"):
            sib = Path(f"{expected_db}{suffix}")
            if sib.exists():
                assert stat.S_IMODE(sib.stat().st_mode) & 0o077 == 0
        assert store.count_tasks() == 0

    conn = sqlite3.connect(str(expected_db))
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == TASKS_SCHEMA_VERSION
    finally:
        conn.close()

    # Symlinks, sibling FIFOs, direct FIFOs, empty, and dir paths fail closed.
    real = tmp_path / "real.db"
    real.write_bytes(b"")
    link = tmp_path / "link.db"
    link.symlink_to(real)
    with pytest.raises(TaskStoreError) as e_link:
        SQLiteTaskStore(link)
    assert e_link.value.code == "invalid_db_path"

    fifo_dir = tmp_path / "fifo_dir"
    fifo_dir.mkdir(mode=0o700)
    os.mkfifo(fifo_dir / "tasks.db-journal", 0o600)
    with pytest.raises(TaskStoreError) as e_sib:
        SQLiteTaskStore(fifo_dir / "tasks.db")
    assert e_sib.value.code == "invalid_db_path"

    direct_fifo = fifo_dir / "direct.db"
    os.mkfifo(direct_fifo, 0o600)
    with pytest.raises(TaskStoreError) as e_fifo:
        SQLiteTaskStore(direct_fifo)
    assert e_fifo.value.code == "invalid_db_path"

    with pytest.raises(TaskStoreError):
        SQLiteTaskStore("")
    with pytest.raises(TaskStoreError):
        SQLiteTaskStore(fifo_dir)


def test_create_get_list_persistence_and_no_tool_arguments_or_secrets(tmp_path):
    db_path = tmp_path / "state" / "tasks.db"
    secret_arg = "SUPER_SECRET_ARG_VALUE_98765"
    secret_hdr = "Bearer super-secret-bearer-token"
    pem = "-----BEGIN PRIVATE KEY-----\nabcdef-private-material\n-----END PRIVATE KEY-----"
    task = _make_task(
        user_request=f"Summarize using Authorization: {secret_hdr}",
        steps=[
            TaskStep(
                step_id="s1",
                tool_name="http_request",
                tool_arguments={"token": secret_arg},
                expected_outcome=f"Key block {pem}",
            )
        ],
    )
    digest = _digest("persist")

    with SQLiteTaskStore(db_path) as store1:
        snap1 = store1.create_task(task, plan_digest=digest)
        assert snap1.task_id == task.task_id
        assert snap1.status is TaskStatus.QUEUED
        assert store1.get_version(task.task_id) == 1
        assert store1.get_plan_digest(task.task_id) == digest
        assert "super-secret-bearer-token" not in snap1.model_dump_json()
        assert "abcdef-private-material" not in snap1.model_dump_json()
        assert secret_arg not in snap1.model_dump_json()

        # Duplicate task_id rejected.
        with pytest.raises(TaskStoreError) as e_dup:
            store1.create_task(task)
        assert e_dup.value.code == "duplicate_task"

    # Reopen and verify persistence + raw DB/WAL hygiene.
    with SQLiteTaskStore(db_path) as store2:
        snap2 = store2.get_snapshot(task.task_id)
        assert snap2 is not None
        assert snap2.task_id == task.task_id
        assert len(store2.list_snapshots(status=TaskStatus.QUEUED)) == 1
        assert store2.list_snapshots(status=TaskStatus.COMPLETED) == []

    raw = db_path.read_bytes()
    wal = Path(f"{db_path}-wal")
    if wal.exists():
        raw += wal.read_bytes()
    assert secret_arg.encode("utf-8") not in raw
    assert b"super-secret-bearer-token" not in raw
    assert b"abcdef-private-material" not in raw
    assert b"tool_arguments" not in raw


def test_state_transitions_verification_gate_and_plan_immutability(tmp_path):
    db_path = tmp_path / "tasks.db"
    task = _make_task(
        steps=[
            TaskStep(step_id="s1", tool_name="think"),
            TaskStep(step_id="s2", tool_name="think", depends_on=["s1"]),
        ]
    )
    d1 = _digest("original")
    d2 = _digest("altered")

    with SQLiteTaskStore(db_path) as store:
        store.create_task(task, plan_digest=d1)

        # Illegal jump QUEUED -> COMPLETED rejected.
        bogus = task.model_copy(deep=True)
        object.__setattr__(bogus, "status", TaskStatus.COMPLETED)
        with pytest.raises(TaskStoreError) as e_ill:
            store.save_state(bogus, expected_version=1)
        assert e_ill.value.code == "invalid_transition"

        # Plan digest cannot change once set.
        with pytest.raises(TaskStoreError) as e_dig:
            store.save_state(task, expected_version=1, plan_digest=d2)
        assert e_dig.value.code == "plan_digest_mismatch"

        # Mutating step tool_name / topology rejected.
        mut = task.model_copy(deep=True)
        object.__setattr__(mut.plan.steps[0], "tool_name", "shell_exec")
        with pytest.raises(TaskStoreError) as e_topo:
            store.save_state(mut, expected_version=1)
        assert e_topo.value.code == "plan_immutable"

        # Walk to RUNNING then VERIFYING cleanly.
        task.transition(TaskStatus.PLANNING)
        store.save_state(task, expected_version=1)

        # Skipping directly from PLANNING to VERIFYING is rejected.
        skip_verifying = task.model_copy(deep=True)
        object.__setattr__(skip_verifying, "status", TaskStatus.VERIFYING)
        with pytest.raises(TaskStoreError) as e_skip:
            store.save_state(skip_verifying, expected_version=2)
        assert e_skip.value.code == "invalid_transition"

        task.transition(TaskStatus.RUNNING)
        store.save_state(task, expected_version=2)

        # Skipping step pending -> succeeded directly is rejected.
        skip_step = task.model_copy(deep=True)
        object.__setattr__(skip_step.plan.steps[0], "status", StepStatus.SUCCEEDED)
        with pytest.raises(TaskStoreError) as e_step_skip:
            store.save_state(skip_step, expected_version=3)
        assert e_step_skip.value.code == "invalid_transition"

        task.transition_step("s1", StepStatus.RUNNING)
        store.save_state(task, expected_version=3)
        task.transition_step("s1", StepStatus.SUCCEEDED)
        store.save_state(task, expected_version=4)
        task.transition_step("s2", StepStatus.RUNNING)
        store.save_state(task, expected_version=5)
        task.transition_step("s2", StepStatus.SUCCEEDED)
        store.save_state(task, expected_version=6)
        task.verification_status = "pending"
        task.transition(TaskStatus.VERIFYING)
        store.save_state(task, expected_version=7)

        # Stale version rejected.
        with pytest.raises(TaskStoreError) as e_ver:
            store.save_state(task, expected_version=7)
        assert e_ver.value.code == "version_conflict"

        # Verification gate enforced: COMPLETED without passed/verified fails.
        unverified_done = task.model_copy(deep=True)
        object.__setattr__(unverified_done, "status", TaskStatus.COMPLETED)
        with pytest.raises(TaskStoreError) as e_gate:
            store.save_state(unverified_done, expected_version=8)
        assert e_gate.value.code == "verification_required"

        # Verified COMPLETED succeeds and becomes terminal.
        task.verification_status = "verified"
        task.transition(TaskStatus.COMPLETED)
        snap = store.save_state(task, expected_version=8)
        assert snap.status is TaskStatus.COMPLETED
        assert store.get_version(task.task_id) == 9

        # Cannot cancel or reopen terminal task.
        with pytest.raises(TaskStoreError) as e_cancel:
            store.cancel_task(task.task_id)
        assert e_cancel.value.code == "invalid_transition"


def test_recover_interrupted_fails_active_tasks_and_preserves_safe_states(tmp_path):
    db_path = tmp_path / "tasks.db"
    now = datetime(2026, 12, 25, 16, 0, tzinfo=timezone.utc)

    t_queued = _make_task(task_id="t_queued")
    t_await = _make_task(task_id="t_await")
    t_await.transition(TaskStatus.PLANNING)
    t_await.transition_step("s1", StepStatus.AWAITING_APPROVAL)
    t_await.transition(TaskStatus.AWAITING_APPROVAL)

    t_planning = _make_task(task_id="t_planning")
    t_planning.transition(TaskStatus.PLANNING)

    t_running = _make_task(
        task_id="t_running",
        steps=[
            TaskStep(step_id="s1", tool_name="think"),
            TaskStep(step_id="s2", tool_name="think", depends_on=["s1"]),
        ],
    )
    t_running.transition(TaskStatus.PLANNING)
    t_running.transition(TaskStatus.RUNNING)
    t_running.transition_step("s1", StepStatus.RUNNING)

    t_verifying = _make_task(task_id="t_verifying")
    t_verifying.transition(TaskStatus.PLANNING)
    t_verifying.transition(TaskStatus.RUNNING)
    t_verifying.transition_step("s1", StepStatus.RUNNING)
    t_verifying.transition_step("s1", StepStatus.SUCCEEDED)
    t_verifying.verification_status = "pending"
    t_verifying.transition(TaskStatus.VERIFYING)

    t_done = _make_task(task_id="t_done")
    t_done.transition(TaskStatus.PLANNING)
    t_done.transition(TaskStatus.RUNNING)
    t_done.transition_step("s1", StepStatus.RUNNING)
    t_done.transition_step("s1", StepStatus.SUCCEEDED)
    t_done.verification_status = "verified"
    t_done.transition(TaskStatus.VERIFYING)
    t_done.transition(TaskStatus.COMPLETED)

    with SQLiteTaskStore(db_path) as store:
        for t in (t_queued, t_await, t_planning, t_running, t_verifying, t_done):
            store.create_task(t)

    # Restart and recover.
    with SQLiteTaskStore(db_path) as store2:
        recovered = store2.recover_interrupted(now=now)
        assert recovered == 3
        # Idempotent second call.
        assert store2.recover_interrupted(now=now + timedelta(seconds=1)) == 0

        assert store2.get_snapshot("t_queued").status is TaskStatus.QUEUED
        assert store2.get_snapshot("t_await").status is TaskStatus.AWAITING_APPROVAL
        assert store2.get_snapshot("t_done").status is TaskStatus.COMPLETED

        for tid in ("t_planning", "t_running", "t_verifying"):
            snap = store2.get_snapshot(tid)
            assert snap.status is TaskStatus.FAILED
            assert snap.error_code == "interrupted_on_restart"

        run_snap = store2.get_snapshot("t_running")
        assert run_snap.steps[0].status is StepStatus.FAILED
        assert run_snap.steps[1].status is StepStatus.SKIPPED
        assert store2.get_snapshot("t_verifying").verification_status == "failed"


def test_concurrent_cancel_threads_and_multiprocess(tmp_path):
    db_path = tmp_path / "tasks.db"
    t1 = _make_task(task_id="t_thread_cancel")
    t2 = _make_task(task_id="t_mp_cancel")

    with SQLiteTaskStore(db_path) as store:
        store.create_task(t1)
        store.create_task(t2)

        barrier = threading.Barrier(6)
        outcomes = []
        lock = threading.Lock()

        def worker():
            barrier.wait()
            try:
                snap = store.cancel_task(t1.task_id, expected_version=1)
                with lock:
                    outcomes.append(("ok", snap.status.value if snap else None))
            except TaskStoreError as exc:
                with lock:
                    outcomes.append(("err", exc.code))

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert sum(1 for k, v in outcomes if k == "ok" and v == "cancelled") == 1
        assert sum(1 for k, v in outcomes if k == "err" and v == "version_conflict") == 5

    ctx = multiprocessing.get_context("spawn")
    mp_barrier = ctx.Barrier(4)
    mp_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_cancel_worker,
            args=(str(db_path), t2.task_id, mp_barrier, mp_queue),
        )
        for _ in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=10.0)
        assert p.exitcode == 0
    results = [mp_queue.get(timeout=2.0) for _ in range(4)]
    assert sum(1 for k, v in results if k == "ok" and v == "cancelled") == 1
    assert sum(1 for k, v in results if k == "err" and v == "version_conflict") == 3


def test_schema_corruption_capacity_readonly_and_closed_fail_closed(tmp_path):
    # Unsupported schema version
    for bad_ver in (99, -1):
        p = tmp_path / f"v_{bad_ver}.db"
        c = sqlite3.connect(str(p))
        c.execute(f"PRAGMA user_version = {bad_ver}")
        c.close()
        with pytest.raises(TaskStoreError) as err:
            SQLiteTaskStore(p)
        assert err.value.code == "schema_error"

    # Non-empty v0 DB
    dirty = tmp_path / "dirty.db"
    c = sqlite3.connect(str(dirty))
    c.execute("CREATE TABLE other (id INTEGER PRIMARY KEY)")
    c.close()
    with pytest.raises(TaskStoreError) as e_dirty:
        SQLiteTaskStore(dirty)
    assert e_dirty.value.code == "schema_error"

    # Trigger tampering
    trig = tmp_path / "trig.db"
    with SQLiteTaskStore(trig):
        pass
    c = sqlite3.connect(str(trig))
    c.execute("CREATE TRIGGER evil AFTER INSERT ON tasks BEGIN DELETE FROM tasks; END")
    c.commit()
    c.close()
    with pytest.raises(TaskStoreError) as e_trig:
        SQLiteTaskStore(trig)
    assert e_trig.value.code == "schema_error"

    # Corrupt file
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"corrupt sqlite data" * 20)
    with pytest.raises(TaskStoreError):
        SQLiteTaskStore(corrupt)

    # Read-only DB fails closed without widening permissions
    ro = tmp_path / "ro.db"
    with SQLiteTaskStore(ro):
        pass
    ro.chmod(0o400)
    try:
        with pytest.raises(TaskStoreError):
            SQLiteTaskStore(ro)
        assert stat.S_IMODE(ro.stat().st_mode) == 0o400
    finally:
        ro.chmod(0o600)

    # Capacity limit and closed store
    cap_db = tmp_path / "cap.db"
    with SQLiteTaskStore(cap_db, max_tasks=1) as store:
        store.create_task(_make_task(task_id="t1"))
        with pytest.raises(TaskStoreError) as e_full:
            store.create_task(_make_task(task_id="t2"))
        assert e_full.value.code == "task_store_full"
    with pytest.raises(TaskStoreError) as e_closed:
        store.get_snapshot("t1")
    assert e_closed.value.code == "task_store_closed"

    # :memory: mode works
    with SQLiteTaskStore(":memory:") as mem:
        t = _make_task(task_id="t_mem")
        assert mem.create_task(t).task_id == "t_mem"
        assert mem.cancel_task("t_mem").status is TaskStatus.CANCELLED


def test_terminal_and_field_immutability_and_one_time_digest_binding(tmp_path):
    db_path = tmp_path / "tasks.db"
    d1 = _digest("first")
    d2 = _digest("second")

    with SQLiteTaskStore(db_path) as store:
        t = _make_task(
            task_id="t_imm",
            user_request="Original request",
            steps=[
                TaskStep(
                    step_id="s1",
                    tool_name="think",
                    expected_outcome="Original outcome",
                )
            ],
        )
        store.create_task(t, plan_digest="")

        # Mutating user_request or expected_outcome rejected while non-terminal.
        bad_req = t.model_copy(deep=True)
        object.__setattr__(bad_req, "user_request", "Altered request")
        with pytest.raises(TaskStoreError) as e_req:
            store.save_state(bad_req, expected_version=1)
        assert e_req.value.code == "plan_immutable"

        bad_out = t.model_copy(deep=True)
        object.__setattr__(bad_out.plan.steps[0], "expected_outcome", "Altered outcome")
        with pytest.raises(TaskStoreError) as e_out:
            store.save_state(bad_out, expected_version=1)
        assert e_out.value.code == "plan_immutable"

        # Invalid digest format rejected.
        with pytest.raises(TaskStoreError) as e_fmt:
            store.save_state(t, expected_version=1, plan_digest="NOT-HEX")
        assert e_fmt.value.code == "invalid_plan_digest"

        # One-time digest binding from "" -> d1 succeeds on non-terminal task.
        store.save_state(t, expected_version=1, plan_digest=d1)
        assert store.get_plan_digest("t_imm") == d1

        # Rebinding d1 -> d2 rejected.
        with pytest.raises(TaskStoreError) as e_rebind:
            store.save_state(t, expected_version=2, plan_digest=d2)
        assert e_rebind.value.code == "plan_digest_mismatch"

        # Move to AWAITING_APPROVAL and verify user_request still immutable.
        t.transition(TaskStatus.PLANNING)
        store.save_state(t, expected_version=2)
        t.transition_step("s1", StepStatus.AWAITING_APPROVAL)
        t.transition(TaskStatus.AWAITING_APPROVAL)
        store.save_state(t, expected_version=3)
        tamper_await = t.model_copy(deep=True)
        object.__setattr__(tamper_await, "user_request", "Sneaky rewrite")
        with pytest.raises(TaskStoreError) as e_await:
            store.save_state(tamper_await, expected_version=4)
        assert e_await.value.code == "plan_immutable"

        # Terminal FAILED task created without digest rejects all save_state updates
        # including late digest binding and error/request tampering.
        for status in (
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
            TaskStatus.BLOCKED,
        ):
            tid = f"t_term_{status.value}"
            tt = _make_task(task_id=tid)
            if status is TaskStatus.COMPLETED:
                tt.transition(TaskStatus.PLANNING)
                tt.transition(TaskStatus.RUNNING)
                tt.transition_step("s1", StepStatus.RUNNING)
                tt.transition_step("s1", StepStatus.SUCCEEDED)
                tt.verification_status = "verified"
                tt.transition(TaskStatus.VERIFYING)
                tt.transition(TaskStatus.COMPLETED)
            elif status is TaskStatus.FAILED:
                tt.set_error("boom", "failed once")
            elif status is TaskStatus.CANCELLED:
                tt.transition(TaskStatus.CANCELLED)
            else:
                tt.transition(TaskStatus.PLANNING)
                tt.transition(TaskStatus.BLOCKED)
            store.create_task(tt, plan_digest="")

            same = tt.model_copy(deep=True)
            with pytest.raises(TaskStoreError) as e_term:
                store.save_state(same, expected_version=1, plan_digest=d1)
            assert e_term.value.code == "invalid_transition"
            assert store.get_plan_digest(tid) == ""

            cleared = tt.model_copy(deep=True)
            object.__setattr__(cleared, "error_code", None)
            object.__setattr__(cleared, "error_message", None)
            with pytest.raises(TaskStoreError) as e_clr:
                store.save_state(cleared, expected_version=1)
            assert e_clr.value.code == "invalid_transition"


def test_create_task_verification_gate_and_step_dependency_consistency(tmp_path):
    db_path = tmp_path / "tasks.db"
    with SQLiteTaskStore(db_path) as store:
        # Unverified COMPLETED rejected in create_task().
        unverified = Task.model_construct(
            task_id="t_unver",
            user_request="do work",
            plan=TaskPlan(steps=[TaskStep(step_id="s1", tool_name="think", status=StepStatus.SUCCEEDED)]),
            status=TaskStatus.COMPLETED,
            verification_status=None,
            error_code=None,
            error_message=None,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        with pytest.raises(TaskStoreError) as e_unver:
            store.create_task(unverified)
        assert e_unver.value.code == "verification_required"

        # Empty COMPLETED rejected in create_task().
        empty_done = Task.model_construct(
            task_id="t_empty_done",
            user_request="do work",
            plan=TaskPlan(steps=()),
            status=TaskStatus.COMPLETED,
            verification_status="verified",
            error_code=None,
            error_message=None,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        with pytest.raises(TaskStoreError) as e_empty:
            store.create_task(empty_done)
        assert e_empty.value.code == "invalid_transition"

        # RUNNING task with step AWAITING_APPROVAL rejected in create_task() and save_state().
        bad_run = Task.model_construct(
            task_id="t_run_await",
            user_request="do work",
            plan=TaskPlan(
                steps=(
                    TaskStep(
                        step_id="s1",
                        tool_name="think",
                        status=StepStatus.AWAITING_APPROVAL,
                    ),
                )
            ),
            status=TaskStatus.RUNNING,
            verification_status=None,
            error_code=None,
            error_message=None,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        with pytest.raises(TaskStoreError) as e_ra:
            store.create_task(bad_run)
        assert e_ra.value.code == "invalid_transition"

        # Step RUNNING while parent task is QUEUED rejected in create_task().
        queued_running = Task.model_construct(
            task_id="t_q_run",
            user_request="do work",
            plan=TaskPlan(
                steps=(TaskStep(step_id="s1", tool_name="think", status=StepStatus.RUNNING),)
            ),
            status=TaskStatus.QUEUED,
            verification_status=None,
            error_code=None,
            error_message=None,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        with pytest.raises(TaskStoreError) as e_qr:
            store.create_task(queued_running)
        assert e_qr.value.code == "invalid_transition"

        # save_state() blocks step s2 entering RUNNING before dependency s1 finishes.
        dep_task = _make_task(
            task_id="t_dep",
            steps=[
                TaskStep(step_id="s1", tool_name="think"),
                TaskStep(step_id="s2", tool_name="think", depends_on=("s1",)),
            ],
        )
        store.create_task(dep_task)
        dep_task.transition(TaskStatus.PLANNING)
        store.save_state(dep_task, expected_version=1)
        dep_task.transition(TaskStatus.RUNNING)
        store.save_state(dep_task, expected_version=2)

        premature = dep_task.model_copy(deep=True)
        object.__setattr__(premature.plan.steps[1], "status", StepStatus.RUNNING)
        with pytest.raises(TaskStoreError) as e_dep:
            store.save_state(premature, expected_version=3)
        assert e_dep.value.code == "invalid_transition"

        # save_state() blocks RUNNING while a step is AWAITING_APPROVAL.
        await_task = _make_task(task_id="t_await_run")
        store.create_task(await_task)
        await_task.transition(TaskStatus.PLANNING)
        store.save_state(await_task, expected_version=1)
        await_task.transition_step("s1", StepStatus.AWAITING_APPROVAL)
        await_task.transition(TaskStatus.AWAITING_APPROVAL)
        store.save_state(await_task, expected_version=2)
        run_while_await = await_task.model_copy(deep=True)
        object.__setattr__(run_while_await, "status", TaskStatus.RUNNING)
        with pytest.raises(TaskStoreError) as e_rwa:
            store.save_state(run_while_await, expected_version=3)
        assert e_rwa.value.code == "invalid_transition"


def test_corrupt_rows_malformed_models_cycles_and_integrity_errors(tmp_path, monkeypatch):
    db_path = tmp_path / "tasks.db"
    now = datetime.now(timezone.utc)

    with SQLiteTaskStore(db_path) as store:
        # Malformed plan=None via model_construct
        bad_plan = Task.model_construct(
            task_id="t_bad_plan",
            user_request="hello",
            plan=None,
            status=TaskStatus.QUEUED,
            verification_status=None,
            error_code=None,
            error_message=None,
            created_at=now,
            updated_at=now,
        )
        with pytest.raises(TaskStoreError) as e_bp:
            store.create_task(bad_plan)
        assert e_bp.value.code == "invalid_plan"

        # Unhashable dependency item via model_construct
        bad_step = TaskStep.model_construct(
            step_id="s1",
            tool_name="think",
            tool_arguments={},
            depends_on=[["s1"]],
            expected_outcome="",
            status=StepStatus.PENDING,
            error_code=None,
            error_message=None,
            verification_status=None,
            created_at=now,
            updated_at=now,
        )
        bad_dep_task = Task.model_construct(
            task_id="t_unhash",
            user_request="hello",
            plan=TaskPlan.model_construct(plan_id="p_unhash", steps=(bad_step,), created_at=now),
            status=TaskStatus.QUEUED,
            verification_status=None,
            error_code=None,
            error_message=None,
            created_at=now,
            updated_at=now,
        )
        with pytest.raises(TaskStoreError) as e_uh:
            store.create_task(bad_dep_task)
        assert e_uh.value.code == "invalid_plan"

        # Dependency cycle via model_construct
        c1 = TaskStep.model_construct(
            step_id="s1",
            tool_name="think",
            tool_arguments={},
            depends_on=("s2",),
            expected_outcome="",
            status=StepStatus.PENDING,
            error_code=None,
            error_message=None,
            verification_status=None,
            created_at=now,
            updated_at=now,
        )
        c2 = TaskStep.model_construct(
            step_id="s2",
            tool_name="think",
            tool_arguments={},
            depends_on=("s1",),
            expected_outcome="",
            status=StepStatus.PENDING,
            error_code=None,
            error_message=None,
            verification_status=None,
            created_at=now,
            updated_at=now,
        )
        cyc_task = Task.model_construct(
            task_id="t_cycle",
            user_request="hello",
            plan=TaskPlan.model_construct(plan_id="p_cyc", steps=(c1, c2), created_at=now),
            status=TaskStatus.QUEUED,
            verification_status=None,
            error_code=None,
            error_message=None,
            created_at=now,
            updated_at=now,
        )
        with pytest.raises(TaskStoreError) as e_cyc:
            store.create_task(cyc_task)
        assert e_cyc.value.code == "invalid_plan"

        # Naive and pre-epoch timestamps raise TaskStoreError, not ValueError.
        for bad_ts in (
            datetime(2026, 1, 1, 0, 0),
            datetime(1969, 12, 31, 0, 0, tzinfo=timezone.utc),
        ):
            ts_task = _make_task(task_id="t_bad_ts")
            object.__setattr__(ts_task, "created_at", bad_ts)
            with pytest.raises(TaskStoreError) as e_ts:
                store.create_task(ts_task)
            assert e_ts.value.code == "invalid_task"

        # Valid task for row-tampering tests.
        t_corrupt = _make_task(task_id="t_corrupt")
        store.create_task(t_corrupt, plan_digest=_digest("clean"))

        # Simulate non-PK IntegrityError inside create_task() -> schema_error (not duplicate_task).
        orig_conn = store._conn

        class _IntegrityFailConn:
            in_transaction = False

            def execute(self, sql, params=()):
                if "INSERT INTO tasks (" in sql:
                    raise sqlite3.IntegrityError("CHECK constraint failed: status")
                return orig_conn.execute(sql, params)

        store._conn = _IntegrityFailConn()
        try:
            with pytest.raises(TaskStoreError) as e_int:
                store.create_task(_make_task(task_id="t_new_int"))
            assert e_int.value.code == "schema_error"
        finally:
            store._conn = orig_conn

    # Tamper plan_digest with 64 non-ASCII chars -> schema_error (no UnicodeEncodeError).
    c = sqlite3.connect(str(db_path))
    c.execute("UPDATE tasks SET plan_digest = ? WHERE task_id = 't_corrupt'", ("é" * 64,))
    c.commit()
    c.close()
    with SQLiteTaskStore(db_path) as store:
        with pytest.raises(TaskStoreError) as e_dig:
            store.save_state(t_corrupt, expected_version=1, plan_digest=_digest("clean"))
        assert e_dig.value.code == "schema_error"

    # Restore digest, tamper depends_on_json -> schema_error (no JSONDecodeError/TypeError).
    for bad_json in ("not-json", "123"):
        c = sqlite3.connect(str(db_path))
        c.execute("UPDATE tasks SET plan_digest = ? WHERE task_id = 't_corrupt'", (_digest("clean"),))
        c.execute("UPDATE task_steps SET depends_on_json = ? WHERE task_id = 't_corrupt'", (bad_json,))
        c.commit()
        c.close()
        with SQLiteTaskStore(db_path) as store:
            with pytest.raises(TaskStoreError) as e_json:
                store.save_state(t_corrupt, expected_version=1)
            assert e_json.value.code == "schema_error"


def test_cancel_verifying_unexpected_objects_wal_perms_and_concurrent_save(tmp_path):
    db_path = tmp_path / "tasks.db"
    t_ver = _make_task(
        task_id="t_cancel_ver",
        steps=[
            TaskStep(step_id="s1", tool_name="think"),
            TaskStep(step_id="s2", tool_name="think"),
            TaskStep(step_id="s3", tool_name="think"),
        ],
    )
    t_ver.transition(TaskStatus.PLANNING)
    t_ver.transition(TaskStatus.RUNNING)
    t_ver.transition_step("s1", StepStatus.RUNNING)
    t_ver.transition_step("s1", StepStatus.SUCCEEDED)
    t_ver.plan.steps[0].verification_status = "verified"
    t_ver.transition_step("s2", StepStatus.RUNNING)
    t_ver.transition_step("s2", StepStatus.SUCCEEDED)
    t_ver.plan.steps[1].verification_status = "pending"
    t_ver.transition_step("s3", StepStatus.RUNNING)
    t_ver.transition_step("s3", StepStatus.SUCCEEDED)
    t_ver.plan.steps[2].verification_status = None
    t_ver.verification_status = "pending"
    t_ver.transition(TaskStatus.VERIFYING)

    with SQLiteTaskStore(db_path) as store:
        store.create_task(t_ver)
        cancelled = store.cancel_task("t_cancel_ver")
        assert cancelled is not None
        assert cancelled.status is TaskStatus.CANCELLED
        assert cancelled.verification_status == "cancelled"
        assert [s.verification_status for s in cancelled.steps] == [
            "cancelled",
            "cancelled",
            "cancelled",
        ]

        # list_snapshots boundary checks.
        with pytest.raises(ValueError):
            store.list_snapshots(limit=0)
        with pytest.raises(ValueError):
            store.list_snapshots(limit=1001)
        with pytest.raises(ValueError):
            store.list_snapshots(status="queued")  # type: ignore[arg-type]

        # Concurrent save_state() race: exactly 1 succeeds, others get version_conflict.
        t_race = _make_task(task_id="t_save_race")
        store.create_task(t_race)
        barrier = threading.Barrier(5)
        outcomes = []
        lock = threading.Lock()

        def saver():
            cand = t_race.model_copy(deep=True)
            cand.transition(TaskStatus.PLANNING)
            barrier.wait()
            try:
                store.save_state(cand, expected_version=1)
                with lock:
                    outcomes.append("ok")
            except TaskStoreError as exc:
                with lock:
                    outcomes.append(exc.code)

        threads = [threading.Thread(target=saver) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert outcomes.count("ok") == 1
        assert outcomes.count("version_conflict") == 4

    # Permissive existing DB gets tightened to 0o600 on open.
    db_path.chmod(0o644)
    with SQLiteTaskStore(db_path):
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

    # Sibling -wal symlink rejected.
    wal_link_dir = tmp_path / "wal_sym"
    wal_link_dir.mkdir(mode=0o700)
    target = wal_link_dir / "other.wal"
    target.write_bytes(b"")
    (wal_link_dir / "tasks.db-wal").symlink_to(target)
    with pytest.raises(TaskStoreError) as e_wal:
        SQLiteTaskStore(wal_link_dir / "tasks.db")
    assert e_wal.value.code == "invalid_db_path"

    # Unexpected extra table rejected.
    extra_tbl = tmp_path / "extra_tbl.db"
    with SQLiteTaskStore(extra_tbl):
        pass
    c = sqlite3.connect(str(extra_tbl))
    c.execute("CREATE TABLE rogue (id INTEGER PRIMARY KEY)")
    c.commit()
    c.close()
    with pytest.raises(TaskStoreError) as e_tbl:
        SQLiteTaskStore(extra_tbl)
    assert e_tbl.value.code == "schema_error"

    # Unexpected view rejected.
    extra_view = tmp_path / "extra_view.db"
    with SQLiteTaskStore(extra_view):
        pass
    c = sqlite3.connect(str(extra_view))
    c.execute("CREATE VIEW rogue_view AS SELECT task_id FROM tasks")
    c.commit()
    c.close()
    with pytest.raises(TaskStoreError) as e_view:
        SQLiteTaskStore(extra_view)
    assert e_view.value.code == "schema_error"
