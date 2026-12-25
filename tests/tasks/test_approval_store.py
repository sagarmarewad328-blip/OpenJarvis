"""Focused tests for Task 3.4.3.1 SQLite task approval store."""

from __future__ import annotations

import hashlib
import multiprocessing
import secrets
import sqlite3
import stat
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from openjarvis.tasks.approval import (
    MIN_SIGNING_KEY_BYTES,
    ApprovalRecord,
    ApprovalVerifier,
    sign_approval_record,
)
from openjarvis.tasks.approval_store import (
    DEFAULT_DB_FILENAME,
    SCHEMA_VERSION,
    ConsumeOutcome,
    PersistentHMACApprovalVerifier,
    SQLiteTaskApprovalStore,
    STATUS_CONSUMED,
    STATUS_PENDING,
    STATUS_REVOKED,
    TaskApprovalStoreError,
    signature_digest,
)


def _key() -> bytes:
    return secrets.token_bytes(MIN_SIGNING_KEY_BYTES)


def _digest(label: str = "plan-v1") -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _make_record(
    key: bytes,
    *,
    approval_id: str | None = None,
    plan_digest: str | None = None,
    agent_id: str = "task:t1",
    approver_id: str = "owner",
    issued_at: datetime | None = None,
    expires_at: datetime | None = None,
    nonce: str | None = None,
) -> ApprovalRecord:
    base = issued_at or datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    expires = expires_at or (base + timedelta(minutes=5))
    return sign_approval_record(
        signing_key=key,
        approval_id=approval_id or f"apr_{secrets.token_hex(6)}",
        plan_digest=plan_digest or _digest(),
        agent_id=agent_id,
        approver_id=approver_id,
        issued_at=base,
        expires_at=expires,
        nonce=nonce or secrets.token_hex(16),
    )


def _mp_consume_worker(
    db_path: str,
    record_dump: dict,
    now_iso: str,
    barrier,
    queue,
) -> None:
    record = ApprovalRecord(**record_dump)
    now = datetime.fromisoformat(now_iso)
    with SQLiteTaskApprovalStore(db_path) as store:
        barrier.wait()
        out = store.consume_verified(
            record,
            expected_plan_digest=record.plan_digest,
            expected_agent_id=record.agent_id,
            now=now,
        )
        queue.put((out.consumed, out.code))


def test_default_path_uses_get_data_dir_and_sets_restrictive_permissions(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path / "oj_home"))
    with SQLiteTaskApprovalStore() as store:
        expected_db = (tmp_path / "oj_home" / DEFAULT_DB_FILENAME).resolve()
        assert expected_db.exists()
        assert stat.S_IMODE(expected_db.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(expected_db.stat().st_mode) == 0o600
        for suffix in ("-wal", "-shm"):
            sib = Path(f"{expected_db}{suffix}")
            if sib.exists():
                assert stat.S_IMODE(sib.stat().st_mode) & 0o077 == 0
        assert store.count_records() == 0

    conn = sqlite3.connect(str(expected_db))
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    finally:
        conn.close()


def test_symlink_parent_sibling_directory_and_shared_dir_permissions(tmp_path):
    # Direct DB symlink rejected.
    target = tmp_path / "real.db"
    target.write_bytes(b"")
    link = tmp_path / "link.db"
    link.symlink_to(target)
    with pytest.raises(TaskApprovalStoreError) as exc_info:
        SQLiteTaskApprovalStore(link)
    assert exc_info.value.code == "invalid_db_path"

    # Parent symlink rejected.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir(mode=0o755)
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(TaskApprovalStoreError) as exc_parent:
        SQLiteTaskApprovalStore(sym_dir / "task_approvals.db")
    assert exc_parent.value.code == "invalid_db_path"
    assert stat.S_IMODE(real_dir.stat().st_mode) == 0o755

    # -wal sibling symlink rejected.
    wal_dir = tmp_path / "wal_dir"
    wal_dir.mkdir(mode=0o700)
    db_file = wal_dir / "task_approvals.db"
    wal_link = wal_dir / "task_approvals.db-wal"
    wal_link.symlink_to(target)
    with pytest.raises(TaskApprovalStoreError) as exc_wal:
        SQLiteTaskApprovalStore(db_file)
    assert exc_wal.value.code == "invalid_db_path"

    # -journal sibling FIFO rejected immediately without hanging.
    import os as _os

    fifo_dir = tmp_path / "fifo_dir"
    fifo_dir.mkdir(mode=0o700)
    fifo_db = fifo_dir / "task_approvals.db"
    _os.mkfifo(fifo_dir / "task_approvals.db-journal", 0o600)
    with pytest.raises(TaskApprovalStoreError) as exc_fifo:
        SQLiteTaskApprovalStore(fifo_db)
    assert exc_fifo.value.code == "invalid_db_path"

    # Direct FIFO at DB path rejected without hanging.
    direct_fifo = fifo_dir / "direct.db"
    _os.mkfifo(direct_fifo, 0o600)
    with pytest.raises(TaskApprovalStoreError) as exc_direct_fifo:
        SQLiteTaskApprovalStore(direct_fifo)
    assert exc_direct_fifo.value.code == "invalid_db_path"

    # Empty string and directory paths rejected without chmodding them.
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    with pytest.raises(TaskApprovalStoreError) as exc_empty:
        SQLiteTaskApprovalStore("")
    assert exc_empty.value.code == "invalid_db_path"
    with pytest.raises(TaskApprovalStoreError) as exc_dir:
        SQLiteTaskApprovalStore(shared)
    assert exc_dir.value.code == "invalid_db_path"
    assert stat.S_IMODE(shared.stat().st_mode) == 0o755

    # Pre-existing caller-supplied parent directory mode is preserved.
    with SQLiteTaskApprovalStore(shared / "caller.db"):
        assert stat.S_IMODE(shared.stat().st_mode) == 0o755
        assert stat.S_IMODE((shared / "caller.db").stat().st_mode) == 0o600


def test_memory_mode_works():
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    rec = _make_record(_key(), issued_at=now)
    with SQLiteTaskApprovalStore(":memory:") as store:
        assert store.consume_verified(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
        ).consumed is True
        assert store.consume_verified(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
        ).code == "nonce_replayed"


def test_restart_safety_prevents_replay_across_reopen(tmp_path):
    db_path = tmp_path / "store" / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    key = _key()
    rec = _make_record(key, issued_at=now)

    with SQLiteTaskApprovalStore(db_path) as store1:
        res1 = store1.consume_verified(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
        )
        assert res1.consumed is True
        assert res1.code == "consumed"
        assert res1.approval_id == rec.approval_id

    with SQLiteTaskApprovalStore(db_path) as store2:
        res2 = store2.consume_verified(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now + timedelta(seconds=5),
        )
        assert res2.consumed is False
        assert res2.code == "nonce_replayed"
        meta = store2.get_metadata(rec.nonce)
        assert meta is not None
        assert meta["status"] == STATUS_CONSUMED
        assert meta["consumed_by_agent_id"] == rec.agent_id


def test_no_raw_hmac_secret_or_raw_signature_is_persisted(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    key = b"SUPER_SECRET_HMAC_KEY_32_BYTES!!"
    rec = _make_record(key, issued_at=now)

    with SQLiteTaskApprovalStore(db_path) as store:
        assert key.decode() not in repr(store)
        store.record_pending(rec, now=now)
        res = store.consume_verified(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
            require_persisted=True,
        )
        assert res.consumed is True
        meta = store.get_metadata(rec.nonce)
        assert meta is not None
        assert meta["signature_sha256"] == signature_digest(rec.signature)
        assert "signature" not in meta

    raw_bytes = db_path.read_bytes()
    wal_path = Path(f"{db_path}-wal")
    if wal_path.exists():
        raw_bytes += wal_path.read_bytes()
    assert key not in raw_bytes
    assert rec.signature.encode("ascii") not in raw_bytes
    assert signature_digest(rec.signature).encode("ascii") in raw_bytes


def test_pending_tampering_revocation_and_require_persisted(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    key = _key()
    rec = _make_record(key, issued_at=now)
    unregistered = _make_record(key, issued_at=now)

    with SQLiteTaskApprovalStore(db_path) as store:
        missing = store.consume_verified(
            unregistered,
            expected_plan_digest=unregistered.plan_digest,
            expected_agent_id=unregistered.agent_id,
            now=now,
            require_persisted=True,
        )
        assert missing.consumed is False
        assert missing.code == "approval_not_found"

        store.record_pending(rec, now=now)
        assert store.get_metadata(rec.nonce)["status"] == STATUS_PENDING

        # Duplicate nonce or approval_id rejected and transaction rolled back cleanly.
        with pytest.raises(TaskApprovalStoreError) as dup_err:
            store.record_pending(rec, now=now)
        assert dup_err.value.code == "duplicate_approval"
        assert not store._conn.in_transaction

        dup_id = _make_record(key, approval_id=rec.approval_id, issued_at=now)
        with pytest.raises(TaskApprovalStoreError) as dup_id_err:
            store.record_pending(dup_id, now=now)
        assert dup_id_err.value.code == "duplicate_approval"
        assert not store._conn.in_transaction

        dup_id_consume = store.consume_verified(
            dup_id,
            expected_plan_digest=dup_id.plan_digest,
            expected_agent_id=dup_id.agent_id,
            now=now,
        )
        assert dup_id_consume.consumed is False
        assert dup_id_consume.code == "approval_id_replayed"

        tampered = _make_record(
            key,
            approval_id=rec.approval_id,
            nonce=rec.nonce,
            plan_digest=rec.plan_digest,
            agent_id=rec.agent_id,
            approver_id="other_approver",
            issued_at=now,
        )
        tamper_res = store.consume_verified(
            tampered,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
        )
        assert tamper_res.consumed is False
        assert tamper_res.code == "approval_tampered"
        assert store.get_metadata(rec.nonce)["status"] == STATUS_PENDING

        assert (
            store.consume_verified(
                rec,
                expected_plan_digest=_digest("other"),
                expected_agent_id=rec.agent_id,
                now=now,
            ).code
            == "plan_digest_mismatch"
        )
        assert (
            store.consume_verified(
                rec,
                expected_plan_digest=rec.plan_digest,
                expected_agent_id="task:other",
                now=now,
            ).code
            == "agent_id_mismatch"
        )

        # Revocation edge cases.
        assert store.revoke(secrets.token_hex(16)) is False
        with pytest.raises(ValueError, match="nonce"):
            store.revoke("short")
        assert store.revoke(rec.nonce, approval_id="wrong_id") is False
        assert store.revoke(rec.nonce, approval_id=rec.approval_id) is True
        assert store.revoke(rec.nonce, approval_id=rec.approval_id) is True
        assert not store._conn.in_transaction
        assert store.get_metadata(rec.nonce)["status"] == STATUS_REVOKED
        rev_res = store.consume_verified(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
        )
        assert rev_res.consumed is False
        assert rev_res.code == "approval_revoked"


def test_cannot_revoke_already_consumed_record(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    rec = _make_record(_key(), issued_at=now)
    with SQLiteTaskApprovalStore(db_path) as store:
        assert store.consume_verified(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
        ).consumed is True
        assert store.revoke(rec.nonce) is False
        assert store.get_metadata(rec.nonce)["status"] == STATUS_CONSUMED


def test_concurrent_consumption_threads_and_multiprocess(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    rec = _make_record(_key(), issued_at=now)

    # Multi-thread contention on one store instance.
    with SQLiteTaskApprovalStore(db_path) as store:
        barrier = threading.Barrier(8)
        outcomes = []
        lock = threading.Lock()

        def worker() -> None:
            barrier.wait()
            out = store.consume_verified(
                rec,
                expected_plan_digest=rec.plan_digest,
                expected_agent_id=rec.agent_id,
                now=now,
            )
            with lock:
                outcomes.append(out)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert sum(1 for o in outcomes if o.consumed) == 1
        assert sum(1 for o in outcomes if o.code == "nonce_replayed") == 7

    # True multi-process contention.
    rec2 = _make_record(_key(), issued_at=now)
    ctx = multiprocessing.get_context("spawn")
    mp_barrier = ctx.Barrier(4)
    mp_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_consume_worker,
            args=(str(db_path), rec2.model_dump(), now.isoformat(), mp_barrier, mp_queue),
        )
        for _ in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=10.0)
        assert p.exitcode == 0
    results = [mp_queue.get(timeout=2.0) for _ in range(4)]
    assert sum(1 for ok, _ in results if ok) == 1
    assert sum(1 for ok, code in results if not ok and code == "nonce_replayed") == 3


def test_expiry_monotonic_watermark_and_no_poisoning_on_rejected_calls(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    key = _key()
    rec = _make_record(key, issued_at=now, expires_at=now + timedelta(seconds=60))
    far_future = datetime(2099, 1, 1, tzinfo=timezone.utc)

    with SQLiteTaskApprovalStore(db_path) as store1:
        # Rejected far-future consume (require_persisted=True) MUST NOT poison watermark.
        missing = store1.consume_verified(
            _make_record(key, issued_at=far_future, expires_at=far_future + timedelta(minutes=5)),
            expected_plan_digest=_digest(),
            expected_agent_id="task:t1",
            now=far_future,
            require_persisted=True,
        )
        assert missing.code == "approval_not_found"

        # Normal record is still accepted because watermark was not poisoned.
        assert store1.consume_verified(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
        ).consumed is True
        assert store1.prune_expired(now + timedelta(seconds=61)) == 1
        assert store1.count_records() == 0

    # Reopen and roll clock backwards: pruned nonce MUST remain rejected as expired.
    with SQLiteTaskApprovalStore(db_path) as store2:
        backward = store2.consume_verified(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
        )
        assert backward.consumed is False
        assert backward.code == "expired"

        with pytest.raises(TaskApprovalStoreError) as pending_err:
            store2.record_pending(rec, now=now)
        assert pending_err.value.code == "expired"
        assert not store2._conn.in_transaction


def test_separate_pending_and_consumed_capacity_limits(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    key = _key()
    p1 = _make_record(key, issued_at=now, expires_at=now + timedelta(minutes=5))
    c1 = _make_record(key, issued_at=now, expires_at=now + timedelta(seconds=30))
    c2 = _make_record(key, issued_at=now, expires_at=now + timedelta(minutes=5))

    with SQLiteTaskApprovalStore(db_path, max_stored_records=1) as store:
        # Filling pending quota does NOT starve direct verified consumption.
        store.record_pending(p1, now=now)
        assert store.consume_verified(
            c1, expected_plan_digest=c1.plan_digest, expected_agent_id=c1.agent_id, now=now
        ).consumed is True
        full = store.consume_verified(
            c2, expected_plan_digest=c2.plan_digest, expected_agent_id=c2.agent_id, now=now
        )
        assert full.consumed is False
        assert full.code == "nonce_store_full"

        # After c1 expires and is pruned, c2 succeeds.
        assert store.consume_verified(
            c2,
            expected_plan_digest=c2.plan_digest,
            expected_agent_id=c2.agent_id,
            now=now + timedelta(seconds=31),
        ).consumed is True


def test_schema_migrations_and_tampering_fail_closed(tmp_path):
    # Unsupported future and negative schema versions fail closed.
    for bad_ver in (99, -1):
        bad_db = tmp_path / f"ver_{bad_ver}.db"
        conn = sqlite3.connect(str(bad_db))
        conn.execute(f"PRAGMA user_version = {bad_ver}")
        conn.close()
        with pytest.raises(TaskApprovalStoreError) as exc_ver:
            SQLiteTaskApprovalStore(bad_db)
        assert exc_ver.value.code == "schema_error"

    # Unrelated non-empty DB at version 0 fails closed.
    unrelated_db = tmp_path / "unrelated.db"
    conn = sqlite3.connect(str(unrelated_db))
    conn.execute("CREATE TABLE other_app (id INTEGER PRIMARY KEY)")
    conn.close()
    with pytest.raises(TaskApprovalStoreError) as exc_unrel:
        SQLiteTaskApprovalStore(unrelated_db)
    assert exc_unrel.value.code == "schema_error"

    # Valid DB tampered with trigger fails closed.
    trigger_db = tmp_path / "trigger.db"
    with SQLiteTaskApprovalStore(trigger_db):
        pass
    conn = sqlite3.connect(str(trigger_db))
    conn.execute(
        "CREATE TRIGGER evil AFTER INSERT ON task_approval_records "
        "BEGIN UPDATE task_approval_meta SET pruned_before_us = 0; END"
    )
    conn.commit()
    conn.close()
    with pytest.raises(TaskApprovalStoreError) as exc_trig:
        SQLiteTaskApprovalStore(trigger_db)
    assert exc_trig.value.code == "schema_error"

    # Composite PK / missing CHECK / partial unique index / index_info injection bypasses fail closed.
    weak_db = tmp_path / "weak.db"
    conn = sqlite3.connect(str(weak_db))
    conn.execute(
        """
        CREATE TABLE task_approval_records (
            nonce TEXT, approval_id TEXT NOT NULL, version TEXT NOT NULL,
            plan_digest TEXT NOT NULL, agent_id TEXT NOT NULL, approver_id TEXT NOT NULL,
            issued_at_us INTEGER NOT NULL, expires_at_us INTEGER NOT NULL,
            signature_sha256 TEXT NOT NULL, status TEXT NOT NULL,
            consumed_at_us INTEGER, consumed_by_agent_id TEXT,
            PRIMARY KEY (nonce, approval_id)
        )
        """
    )
    conn.execute("CREATE TABLE decoy (approval_id TEXT)")
    conn.execute("CREATE UNIQUE INDEX decoy_idx ON decoy (approval_id)")
    conn.execute('CREATE UNIQUE INDEX "decoy_idx"") --" ON task_approval_records (nonce)')
    conn.execute(
        "CREATE TABLE task_approval_meta (id INTEGER PRIMARY KEY, pruned_before_us INTEGER NOT NULL)"
    )
    conn.execute("INSERT INTO task_approval_meta VALUES (1, 0)")
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()
    with pytest.raises(TaskApprovalStoreError) as exc_weak:
        SQLiteTaskApprovalStore(weak_db)
    assert exc_weak.value.code == "schema_error"

    # Corrupt file fails closed.
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database" * 20)
    with pytest.raises(TaskApprovalStoreError):
        SQLiteTaskApprovalStore(corrupt_db)


def test_runtime_database_failures_and_corrupt_timestamps_fail_closed(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    rec = _make_record(_key(), issued_at=now)

    # Read-only DB file fails closed without widening mode to 0600.
    ro_db = tmp_path / "readonly.db"
    with SQLiteTaskApprovalStore(ro_db):
        pass
    ro_db.chmod(0o400)
    try:
        with pytest.raises(TaskApprovalStoreError):
            SQLiteTaskApprovalStore(ro_db)
        assert stat.S_IMODE(ro_db.stat().st_mode) == 0o400
    finally:
        ro_db.chmod(0o600)

    # Closed store fails closed without exposing internals.
    store = SQLiteTaskApprovalStore(db_path)
    store.close()
    closed_res = store.consume_verified(
        rec,
        expected_plan_digest=rec.plan_digest,
        expected_agent_id=rec.agent_id,
        now=now,
    )
    assert closed_res.consumed is False
    assert closed_res.code == "approval_store_error"
    assert str(db_path) not in closed_res.message
    with pytest.raises(TaskApprovalStoreError) as closed_err:
        store.get_metadata(rec.nonce)
    assert closed_err.value.code == "approval_store_closed"

    # Corrupt timestamp in get_metadata fails closed as schema_error.
    with SQLiteTaskApprovalStore(db_path) as store2:
        store2.record_pending(rec, now=now)
        store2._conn.execute(
            "UPDATE task_approval_records SET issued_at_us = -1 WHERE nonce = ?",
            (rec.nonce,),
        )
        with pytest.raises(TaskApprovalStoreError) as ts_err:
            store2.get_metadata(rec.nonce)
        assert ts_err.value.code == "schema_error"

        store2._conn.execute("DROP TABLE task_approval_meta")
        dropped_res = store2.consume_verified(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
        )
        assert dropped_res.consumed is False
        assert dropped_res.code == "approval_store_error"
        assert str(db_path) not in dropped_res.message


# ---------------------------------------------------------------------------
# Task 3.4.3.2: PersistentHMACApprovalVerifier
# ---------------------------------------------------------------------------


def _mp_verifier_worker(
    db_path: str,
    key: bytes,
    record_dump: dict,
    now_iso: str,
    barrier,
    queue,
) -> None:
    record = ApprovalRecord(**record_dump)
    now = datetime.fromisoformat(now_iso)
    with SQLiteTaskApprovalStore(db_path) as store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=store,
        )
        barrier.wait()
        out = verifier.verify(
            record,
            expected_plan_digest=record.plan_digest,
            expected_agent_id=record.agent_id,
            now=now,
        )
        queue.put((out.approved, out.code))


def test_persistent_verifier_protocol_round_trip_and_restart_replay(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    key = b"PERSISTENT_VERIFIER_SECRET_KEY!!"
    digest = _digest("persistent-plan")
    rec = _make_record(key, plan_digest=digest, agent_id="task:p1", issued_at=now)

    with SQLiteTaskApprovalStore(db_path) as store1:
        v1 = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=store1,
        )
        assert isinstance(v1, ApprovalVerifier)
        assert key.decode() not in repr(v1)
        res1 = v1.verify(
            rec,
            expected_plan_digest=digest,
            expected_agent_id="task:p1",
            now=now,
        )
        assert res1.approved is True
        assert res1.code == "approved"
        assert res1.approval_id == rec.approval_id
        assert res1.plan_digest == digest
        assert res1.agent_id == "task:p1"
        assert res1.approver_id == "owner"

    # Reopen store and verifier: replay must be rejected.
    with SQLiteTaskApprovalStore(db_path) as store2:
        v2 = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=store2,
        )
        res2 = v2.verify(
            rec,
            expected_plan_digest=digest,
            expected_agent_id="task:p1",
            now=now + timedelta(seconds=1),
        )
        assert res2.approved is False
        assert res2.code == "nonce_replayed"

    raw = db_path.read_bytes()
    wal = Path(f"{db_path}-wal")
    if wal.exists():
        raw += wal.read_bytes()
    assert key not in raw
    assert rec.signature.encode("ascii") not in raw


def test_persistent_verifier_checks_signature_and_claims_before_db_access(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    good_key = _key()
    bad_key = _key()
    digest = _digest("p")

    with SQLiteTaskApprovalStore(db_path) as store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=good_key,
            trusted_approvers=["owner"],
            store=store,
            max_clock_skew_seconds=30,
            max_ttl_seconds=600,
        )
        consume_calls: list[str] = []
        orig_consume = store.consume_verified

        def spy_consume(*args, **kwargs):
            consume_calls.append("called")
            return orig_consume(*args, **kwargs)

        store.consume_verified = spy_consume  # type: ignore[method-assign]

        good = _make_record(good_key, plan_digest=digest, issued_at=now)
        wrong_key = _make_record(bad_key, plan_digest=digest, issued_at=now)
        tampered = ApprovalRecord.model_construct(
            **{**good.model_dump(), "agent_id": "task:tampered"}
        )
        untrusted = _make_record(good_key, plan_digest=digest, approver_id="stranger", issued_at=now)
        expired = _make_record(good_key, plan_digest=digest, issued_at=now - timedelta(minutes=10), expires_at=now)
        future = _make_record(good_key, plan_digest=digest, issued_at=now + timedelta(seconds=31))
        long_ttl = _make_record(good_key, plan_digest=digest, issued_at=now, expires_at=now + timedelta(seconds=601))
        malformed = ApprovalRecord.model_construct(approval_id="bad")

        assert verifier.verify(wrong_key, expected_plan_digest=digest, expected_agent_id="task:t1", now=now).code == "invalid_signature"
        assert verifier.verify(tampered, expected_plan_digest=digest, expected_agent_id="task:t1", now=now).code == "invalid_signature"
        assert verifier.verify(untrusted, expected_plan_digest=digest, expected_agent_id="task:t1", now=now).code == "untrusted_approver"
        assert verifier.verify(good, expected_plan_digest=_digest("other"), expected_agent_id="task:t1", now=now).code == "plan_digest_mismatch"
        assert verifier.verify(good, expected_plan_digest=digest, expected_agent_id="task:other", now=now).code == "agent_id_mismatch"
        assert verifier.verify(expired, expected_plan_digest=digest, expected_agent_id="task:t1", now=now).code == "expired"
        assert verifier.verify(future, expected_plan_digest=digest, expected_agent_id="task:t1", now=now).code == "future_dated"
        assert verifier.verify(long_ttl, expected_plan_digest=digest, expected_agent_id="task:t1", now=now).code == "ttl_exceeded"
        assert verifier.verify(malformed, expected_plan_digest=digest, expected_agent_id="task:t1", now=now).code == "invalid_record"
        assert verifier.verify(good, expected_plan_digest="BAD", expected_agent_id="task:t1", now=now).code == "invalid_plan_digest"
        assert verifier.verify(good, expected_plan_digest=digest, expected_agent_id="bad\nagent", now=now).code == "invalid_agent_id"
        # SQLite consume must NEVER have been called for any rejected check.
        assert consume_calls == []
        assert store.count_records() == 0


def test_persistent_verifier_revocation_require_persisted_and_db_failures(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    key = _key()
    rec_pending = _make_record(key, issued_at=now)
    rec_revoked = _make_record(key, issued_at=now)
    rec_unreg = _make_record(key, issued_at=now)

    with SQLiteTaskApprovalStore(db_path) as store:
        strict_verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=store,
            require_persisted=True,
        )
        # Unregistered record denied when require_persisted=True.
        assert strict_verifier.verify(
            rec_unreg,
            expected_plan_digest=rec_unreg.plan_digest,
            expected_agent_id=rec_unreg.agent_id,
            now=now,
        ).code == "approval_not_found"

        # Pending record succeeds once, then replays as nonce_replayed.
        store.record_pending(rec_pending, now=now)
        assert strict_verifier.verify(
            rec_pending,
            expected_plan_digest=rec_pending.plan_digest,
            expected_agent_id=rec_pending.agent_id,
            now=now,
        ).approved is True
        assert strict_verifier.verify(
            rec_pending,
            expected_plan_digest=rec_pending.plan_digest,
            expected_agent_id=rec_pending.agent_id,
            now=now,
        ).code == "nonce_replayed"

        # Revoked record denied.
        store.record_pending(rec_revoked, now=now)
        assert store.revoke(rec_revoked.nonce) is True
        assert strict_verifier.verify(
            rec_revoked,
            expected_plan_digest=rec_revoked.plan_digest,
            expected_agent_id=rec_revoked.agent_id,
            now=now,
        ).code == "approval_revoked"

        # Forged ConsumeOutcome fails closed (including reserved codes, bad messages, bad timestamps).
        class _EvilStr(str):
            def __eq__(self, other: object) -> bool:
                return True

        class _EvilDT(datetime):
            def astimezone(self, tz=None):  # type: ignore[override]
                return self

        orig_consume = store.consume_verified
        forged_rec = _make_record(key, issued_at=now)
        for bad_outcome in (
            ConsumeOutcome.model_construct(consumed=True, code=_EvilStr("bad"), message="ok", approval_id=forged_rec.approval_id, consumed_at=now),
            ConsumeOutcome.model_construct(consumed=True, code="consumed", message="ok", approval_id="wrong_id", consumed_at=now),
            ConsumeOutcome.model_construct(consumed=True, code="consumed", message="ok", approval_id=forged_rec.approval_id, consumed_at=datetime(2026, 12, 25, 13, 0)),
            ConsumeOutcome.model_construct(consumed=True, code="consumed", message="ok", approval_id=forged_rec.approval_id, consumed_at=_EvilDT(2026, 12, 25, 13, 0, tzinfo=timezone.utc)),
            ConsumeOutcome.model_construct(consumed=True),
            ConsumeOutcome.model_construct(consumed=False, code="approved", message="spoof"),
            ConsumeOutcome.model_construct(consumed=False, code="consumed", message="spoof"),
            "not-an-outcome",
        ):
            store.consume_verified = lambda *a, _o=bad_outcome, **kw: _o  # type: ignore[method-assign]
            res = strict_verifier.verify(
                forged_rec,
                expected_plan_digest=forged_rec.plan_digest,
                expected_agent_id=forged_rec.agent_id,
                now=now,
            )
            assert res.approved is False
            assert res.code == "approval_store_error"

        # Untrusted outcome.message values are replaced by static messages.
        for bad_msg in ("\x1b[31msecret\r\n", "   ", "a\u202eb", "bad\ud800msg"):
            store.consume_verified = lambda *a, _m=bad_msg, **kw: ConsumeOutcome.model_construct(  # type: ignore[method-assign]
                consumed=False, code="nonce_replayed", message=_m
            )
            res_msg = strict_verifier.verify(
                forged_rec,
                expected_plan_digest=forged_rec.plan_digest,
                expected_agent_id=forged_rec.agent_id,
                now=now,
            )
            assert res_msg.approved is False
            assert res_msg.code == "nonce_replayed"
            assert res_msg.message == "approval nonce was already consumed"

        # Tampered pending record (same nonce, valid HMAC with altered approver) -> approval_tampered.
        store.consume_verified = orig_consume  # type: ignore[method-assign]
        orig_rec = _make_record(key, issued_at=now, approver_id="owner")
        store.record_pending(orig_rec, now=now)
        alt_rec = _make_record(
            key,
            approval_id=orig_rec.approval_id,
            nonce=orig_rec.nonce,
            plan_digest=orig_rec.plan_digest,
            agent_id=orig_rec.agent_id,
            approver_id="backup_owner",
            issued_at=now,
        )
        alt_verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner", "backup_owner"],
            store=store,
        )
        assert alt_verifier.verify(
            alt_rec,
            expected_plan_digest=alt_rec.plan_digest,
            expected_agent_id=alt_rec.agent_id,
            now=now,
        ).code == "approval_tampered"

        # Exception in store.consume_verified fails closed.
        def boom(*a, **kw):
            raise RuntimeError("secret-db-path")

        store.consume_verified = boom  # type: ignore[method-assign]
        res_boom = strict_verifier.verify(
            forged_rec,
            expected_plan_digest=forged_rec.plan_digest,
            expected_agent_id=forged_rec.agent_id,
            now=now,
        )
        assert res_boom.approved is False
        assert res_boom.code == "approval_store_error"
        assert "secret-db-path" not in res_boom.message
        store.consume_verified = orig_consume  # type: ignore[method-assign]

    # Closed store fails closed.
    closed_verifier = PersistentHMACApprovalVerifier(
        signing_key=key,
        trusted_approvers=["owner"],
        store=store,
    )
    res_closed = closed_verifier.verify(
        forged_rec,
        expected_plan_digest=forged_rec.plan_digest,
        expected_agent_id=forged_rec.agent_id,
        now=now,
    )
    assert res_closed.approved is False
    assert res_closed.code == "approval_store_error"

    # Constructor type checks.
    with pytest.raises(TypeError, match="SQLiteTaskApprovalStore"):
        PersistentHMACApprovalVerifier(
            signing_key=key, trusted_approvers=["owner"], store="not-a-store"  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="bool"):
        PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=store,
            require_persisted=1,  # type: ignore[arg-type]
        )


def test_persistent_verifier_concurrency_threads_and_multiprocess(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    key = _key()
    rec_thread = _make_record(key, issued_at=now)

    with SQLiteTaskApprovalStore(db_path) as store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=key,
            trusted_approvers=["owner"],
            store=store,
        )
        barrier = threading.Barrier(8)
        results = []
        lock = threading.Lock()

        def worker() -> None:
            barrier.wait()
            out = verifier.verify(
                rec_thread,
                expected_plan_digest=rec_thread.plan_digest,
                expected_agent_id=rec_thread.agent_id,
                now=now,
            )
            with lock:
                results.append(out)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert sum(1 for r in results if r.approved) == 1
        assert sum(1 for r in results if r.code == "nonce_replayed") == 7

    rec_mp = _make_record(key, issued_at=now)
    ctx = multiprocessing.get_context("spawn")
    mp_barrier = ctx.Barrier(4)
    mp_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_verifier_worker,
            args=(str(db_path), key, rec_mp.model_dump(), now.isoformat(), mp_barrier, mp_queue),
        )
        for _ in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=10.0)
        assert p.exitcode == 0
    outcomes = [mp_queue.get(timeout=2.0) for _ in range(4)]
    assert sum(1 for ok, _ in outcomes if ok) == 1
    assert sum(1 for ok, code in outcomes if not ok and code == "nonce_replayed") == 3


def test_persistent_verifier_backward_clock_and_mutable_input_isolation(tmp_path):
    db_path = tmp_path / "task_approvals.db"
    now = datetime.now(timezone.utc)
    mutable_key = bytearray(b"M" * MIN_SIGNING_KEY_BYTES)
    approvers = ["owner"]
    rec = _make_record(bytes(mutable_key), issued_at=now, expires_at=now + timedelta(seconds=60))

    with SQLiteTaskApprovalStore(db_path) as store:
        verifier = PersistentHMACApprovalVerifier(
            signing_key=mutable_key,
            trusted_approvers=approvers,
            store=store,
        )
        mutable_key[:] = b"Z" * MIN_SIGNING_KEY_BYTES
        approvers.append("attacker")

        # Default now=None path succeeds using isolated key copy.
        assert verifier.verify(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
        ).approved is True
        # Mutating caller's trusted_approvers list after init has no effect.
        attacker_rec = _make_record(b"M" * MIN_SIGNING_KEY_BYTES, approver_id="attacker", issued_at=now)
        assert verifier.verify(
            attacker_rec,
            expected_plan_digest=attacker_rec.plan_digest,
            expected_agent_id=attacker_rec.agent_id,
            now=now,
        ).code == "untrusted_approver"
        assert store.prune_expired(now + timedelta(seconds=61)) == 1

    # Reopen and roll clock backward: pruned nonce stays rejected.
    with SQLiteTaskApprovalStore(db_path) as store2:
        verifier2 = PersistentHMACApprovalVerifier(
            signing_key=b"M" * MIN_SIGNING_KEY_BYTES,
            trusted_approvers=["owner"],
            store=store2,
        )
        assert verifier2.verify(
            rec,
            expected_plan_digest=rec.plan_digest,
            expected_agent_id=rec.agent_id,
            now=now,
        ).code == "expired"
