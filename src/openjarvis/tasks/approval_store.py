"""SQLite-backed, restart-safe, single-use storage for task approval records.

Design invariants:
- Dedicated ``task_approvals.db`` under :func:`get_data_dir` (never shares
  tables with proactive ``tools/approval_store.py``).
- Never stores raw HMAC keys or raw approval signatures (only SHA-256 of the
  signature hex for tamper binding and audit correlation).
- Explicit SQLite transactions (``isolation_level=None``) with ``RLock``,
  ``PRAGMA busy_timeout = 30000``, ``PRAGMA journal_mode = WAL`` (verified),
  ``PRAGMA synchronous = FULL``, ``BEGIN IMMEDIATE``, and explicit rollback.
- Persistent monotonic ``pruned_before_us`` watermark prevents evicted nonces
  from being resurrected after restarts or backward clock jumps. Callers must
  pass a trusted clock as ``now`` (advancing ``now`` far into the future on a
  committed write or ``prune_expired()`` permanently ratchets the watermark).
- Strict schema verification checks canonical DDL, exact primary keys,
  non-partial BINARY unique constraint on ``approval_id``, and zero triggers;
  fails closed on unsupported/corrupt versions, non-empty v0 DBs, symlinks,
  storage errors, duplicates, tampering, revocation, expiry, and capacity.

Note: SQLite WAL locking provides cross-thread and cross-process safety on a
single local POSIX host, not across networked filesystems or multiple hosts.
This module does not integrate with ``TaskExecutor``; callers inject
:class:`PersistentHMACApprovalVerifier` through the ``ApprovalVerifier``
protocol.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
import stat
import threading
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from openjarvis.core.paths import get_data_dir
from openjarvis.security.file_utils import secure_create
from openjarvis.tasks.approval import (
    DEFAULT_MAX_CLOCK_SKEW_SECONDS,
    MAX_AGENT_ID_CHARS,
    MAX_APPROVAL_ID_CHARS,
    MAX_APPROVAL_TTL_SECONDS,
    ApprovalRecord,
    ApprovalVerificationResult,
    _MISSING,
    _SAFE_DIGEST,
    _SAFE_NONCE,
    _SAFE_SIGNATURE,
    _is_strict_int,
    _reject as _reject_verification,
    _revalidate_record,
    _validate_aware_utc,
    _validate_identifier,
    _validate_policy_and_approvers,
    _verify_hmac_claims,
)

SCHEMA_VERSION = 1
DEFAULT_DB_FILENAME = "task_approvals.db"
BUSY_TIMEOUT_MS = 30_000
DEFAULT_MAX_STORED_RECORDS = 10_000
MAX_STORED_RECORDS_LIMIT = 1_000_000

STATUS_PENDING = "pending"
STATUS_CONSUMED = "consumed"
STATUS_REVOKED = "revoked"
STATUS_EXPIRED = "expired"

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SAFE_CODE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_SIBLING_SUFFIXES = ("-wal", "-shm", "-journal")

_CREATE_RECORDS_TABLE_SQL = """
CREATE TABLE task_approval_records (
    nonce                TEXT PRIMARY KEY,
    approval_id          TEXT NOT NULL UNIQUE,
    version              TEXT NOT NULL CHECK (version = 'v1'),
    plan_digest          TEXT NOT NULL CHECK (length(plan_digest) = 64),
    agent_id             TEXT NOT NULL,
    approver_id          TEXT NOT NULL,
    issued_at_us         INTEGER NOT NULL,
    expires_at_us        INTEGER NOT NULL CHECK (expires_at_us > issued_at_us),
    signature_sha256     TEXT NOT NULL CHECK (length(signature_sha256) = 64),
    status               TEXT NOT NULL CHECK (status IN ('pending', 'consumed', 'revoked', 'expired')),
    consumed_at_us       INTEGER,
    consumed_by_agent_id TEXT,
    CHECK ((status = 'consumed') = (consumed_at_us IS NOT NULL AND consumed_by_agent_id IS NOT NULL))
)
"""

_CREATE_META_TABLE_SQL = """
CREATE TABLE task_approval_meta (
    id               INTEGER PRIMARY KEY CHECK (id = 1),
    pruned_before_us INTEGER NOT NULL CHECK (pruned_before_us >= 0)
)
"""

_CREATE_SCHEMA_SQL = (
    _CREATE_RECORDS_TABLE_SQL,
    """
    CREATE INDEX idx_task_approvals_expires
        ON task_approval_records (status, expires_at_us)
    """,
    _CREATE_META_TABLE_SQL,
    "INSERT INTO task_approval_meta (id, pruned_before_us) VALUES (1, 0)",
    f"PRAGMA user_version = {SCHEMA_VERSION}",
)


def _normalize_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", sql).strip().lower()


_CANONICAL_RECORDS_SQL = _normalize_sql(_CREATE_RECORDS_TABLE_SQL)
_CANONICAL_META_SQL = _normalize_sql(_CREATE_META_TABLE_SQL)
_EXPECTED_RECORD_COLUMNS = frozenset(
    {
        "nonce",
        "approval_id",
        "version",
        "plan_digest",
        "agent_id",
        "approver_id",
        "issued_at_us",
        "expires_at_us",
        "signature_sha256",
        "status",
        "consumed_at_us",
        "consumed_by_agent_id",
    }
)
_EXPECTED_META_COLUMNS = frozenset({"id", "pruned_before_us"})


class TaskApprovalStoreError(RuntimeError):
    """Sanitized storage error raised when persistence operations fail closed."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code if _SAFE_CODE.fullmatch(code) else "approval_store_error"
        super().__init__(message[:512])


class ConsumeOutcome(BaseModel):
    """Immutable result of attempting to atomically consume one approval."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    consumed: bool = Field(strict=True)
    code: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=512)
    approval_id: Optional[str] = None
    consumed_at: Optional[datetime] = None

    @field_validator("code")
    @classmethod
    def check_code(cls, value: str) -> str:
        if not _SAFE_CODE.fullmatch(value):
            raise ValueError("outcome code must be a safe identifier")
        return value

    @model_validator(mode="after")
    def check_consistency(self) -> "ConsumeOutcome":
        if self.consumed:
            if self.code != "consumed":
                raise ValueError("consumed outcome must use code 'consumed'")
            if self.approval_id is None or self.consumed_at is None:
                raise ValueError("consumed outcome must include approval metadata")
        elif self.code == "consumed":
            raise ValueError("unconsumed outcome cannot use code 'consumed'")
        return self


def _reject(code: str, message: str) -> ConsumeOutcome:
    return ConsumeOutcome(
        consumed=False,
        code=code,
        message=message[:512],
    )


def signature_digest(signature: str) -> str:
    """Return SHA-256 hex digest of a validated signature without storing it."""
    if type(signature) is not str or not _SAFE_SIGNATURE.fullmatch(signature):
        raise ValueError("signature must be a 64-char lowercase hex digest")
    return hashlib.sha256(signature.encode("ascii")).hexdigest()


def _to_epoch_us(value: datetime) -> int:
    utc = _validate_aware_utc(value, "timestamp")
    delta = utc - _EPOCH_UTC
    epoch_us = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    if epoch_us < 0:
        raise ValueError("timestamp must not precede Unix epoch")
    return epoch_us


def _from_epoch_us(value: int) -> datetime:
    if not _is_strict_int(value) or value < 0:
        raise ValueError("epoch_us must be a non-negative integer")
    return _EPOCH_UTC + timedelta(microseconds=value)


def _str_eq(left: Any, right: str, *, encoding: str = "utf-8") -> bool:
    return type(left) is str and hmac.compare_digest(
        left.encode(encoding), right.encode(encoding)
    )


def _quote_sqlite_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


class SQLiteTaskApprovalStore:
    """Thread- and process-safe SQLite store for single-use task approvals."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        *,
        max_stored_records: int = DEFAULT_MAX_STORED_RECORDS,
    ) -> None:
        if not _is_strict_int(max_stored_records) or not (
            1 <= max_stored_records <= MAX_STORED_RECORDS_LIMIT
        ):
            raise ValueError(
                f"max_stored_records must be an integer in 1..{MAX_STORED_RECORDS_LIMIT}"
            )
        self._max_stored_records = max_stored_records
        self._max_pending_records = max_stored_records
        self._db_lock = threading.RLock()
        self._closed = False
        self._is_memory = False
        self._file_path: Optional[Path] = None

        if db_path is None:
            data_dir = get_data_dir()
            raw_path = data_dir / DEFAULT_DB_FILENAME
            verified = self._prepare_file_path(raw_path, owned_parent=True)
            self._file_path = verified
            connect_target = str(verified)
        elif str(db_path) == ":memory:":
            self._is_memory = True
            connect_target = ":memory:"
        else:
            raw_str = str(db_path)
            if not raw_str or "\x00" in raw_str:
                raise TaskApprovalStoreError(
                    "invalid_db_path",
                    "Task approval database path is invalid",
                )
            raw_path = Path(db_path).expanduser()
            verified = self._prepare_file_path(raw_path, owned_parent=False)
            self._file_path = verified
            connect_target = str(verified)

        try:
            self._conn = sqlite3.connect(
                connect_target,
                timeout=BUSY_TIMEOUT_MS / 1000.0,
                isolation_level=None,
                check_same_thread=False,
            )
        except sqlite3.Error:
            raise TaskApprovalStoreError(
                "approval_store_error",
                "Failed to open task approval database",
            ) from None

        try:
            self._configure_connection()
            self._init_and_migrate()
            self._tighten_sibling_permissions()
        except Exception:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            raise

    @classmethod
    def _reject_symlink_chain(cls, path: Path) -> None:
        current = path if path.is_absolute() else (Path.cwd() / path)
        for candidate in (current, *current.parents):
            if candidate.is_symlink():
                raise TaskApprovalStoreError(
                    "invalid_db_path",
                    "Task approval database path must not traverse symlinks",
                )

    @classmethod
    def _create_missing_parents(cls, parent: Path) -> None:
        missing: list[Path] = []
        cursor = parent
        while not cursor.exists():
            if cursor.is_symlink():
                raise TaskApprovalStoreError(
                    "invalid_db_path",
                    "Task approval database path must not traverse symlinks",
                )
            missing.append(cursor)
            if cursor.parent == cursor:
                break
            cursor = cursor.parent
        for directory in reversed(missing):
            directory.mkdir(mode=0o700, exist_ok=True)
            os.chmod(directory, 0o700)

    @classmethod
    def _check_siblings_not_symlinks(cls, db_path: Path) -> None:
        for suffix in _SIBLING_SUFFIXES:
            sibling = Path(f"{db_path}{suffix}")
            if sibling.is_symlink():
                raise TaskApprovalStoreError(
                    "invalid_db_path",
                    "Task approval database sibling path must not be a symlink",
                )
            if sibling.exists() and not sibling.is_file():
                raise TaskApprovalStoreError(
                    "invalid_db_path",
                    "Task approval database sibling path must be a regular file",
                )

    @classmethod
    def _prepare_file_path(cls, path: Path, *, owned_parent: bool) -> Path:
        raw_name = path.name
        if not raw_name or raw_name in {".", ".."}:
            raise TaskApprovalStoreError(
                "invalid_db_path",
                "Task approval database path must refer to a regular file",
            )
        abs_path = path if path.is_absolute() else (Path.cwd() / path)
        if abs_path.exists() and abs_path.is_dir():
            raise TaskApprovalStoreError(
                "invalid_db_path",
                "Task approval database path must not be a directory",
            )
        cls._reject_symlink_chain(abs_path)
        cls._check_siblings_not_symlinks(abs_path)

        try:
            if owned_parent:
                cls._create_missing_parents(abs_path.parent)
                os.chmod(abs_path.parent, 0o700)
            else:
                cls._create_missing_parents(abs_path.parent)
            if abs_path.parent.is_symlink():
                raise TaskApprovalStoreError(
                    "invalid_db_path",
                    "Task approval database parent must not be a symlink",
                )

            # Atomically create or open without following symlinks, without
            # blocking on FIFOs, and without a world-readable creation window
            # or widening read-only files.
            open_flags = os.O_RDWR | os.O_CREAT
            if hasattr(os, "O_NOFOLLOW"):
                open_flags |= os.O_NOFOLLOW
            if hasattr(os, "O_NONBLOCK"):
                open_flags |= os.O_NONBLOCK
            fd = os.open(str(abs_path), open_flags, 0o600)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise TaskApprovalStoreError(
                        "invalid_db_path",
                        "Task approval database path must be a regular file",
                    )
                owner_uid = (
                    os.geteuid()
                    if hasattr(os, "geteuid")
                    else (os.getuid() if hasattr(os, "getuid") else None)
                )
                if owner_uid is not None and st.st_uid != owner_uid:
                    raise TaskApprovalStoreError(
                        "invalid_db_path",
                        "Task approval database file must be owned by current user",
                    )
                if hasattr(os, "fchmod") and (st.st_mode & 0o077):
                    os.fchmod(fd, st.st_mode & 0o700)
            finally:
                os.close(fd)

            if owned_parent:
                secure_create(abs_path, mode=0o600)
        except TaskApprovalStoreError:
            raise
        except OSError:
            raise TaskApprovalStoreError(
                "approval_store_error",
                "Failed to initialize task approval database permissions",
            ) from None
        return abs_path

    def _tighten_sibling_permissions(self) -> None:
        if self._file_path is None:
            return
        for suffix in _SIBLING_SUFFIXES:
            sibling = Path(f"{self._file_path}{suffix}")
            if not sibling.exists() and not sibling.is_symlink():
                continue
            if sibling.is_symlink():
                raise TaskApprovalStoreError(
                    "invalid_db_path",
                    "Task approval database sibling path must not be a symlink",
                )
            open_flags = os.O_RDONLY
            if hasattr(os, "O_NOFOLLOW"):
                open_flags |= os.O_NOFOLLOW
            if hasattr(os, "O_NONBLOCK"):
                open_flags |= os.O_NONBLOCK
            try:
                fd = os.open(str(sibling), open_flags)
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        raise TaskApprovalStoreError(
                            "invalid_db_path",
                            "Task approval sibling must be a regular file",
                        )
                    owner_uid = (
                        os.geteuid()
                        if hasattr(os, "geteuid")
                        else (os.getuid() if hasattr(os, "getuid") else None)
                    )
                    if owner_uid is not None and st.st_uid != owner_uid:
                        raise TaskApprovalStoreError(
                            "invalid_db_path",
                            "Task approval sibling file must be owned by current user",
                        )
                    if hasattr(os, "fchmod") and (st.st_mode & 0o077):
                        os.fchmod(fd, st.st_mode & 0o700)
                finally:
                    os.close(fd)
            except TaskApprovalStoreError:
                raise
            except OSError:
                raise TaskApprovalStoreError(
                    "approval_store_error",
                    "Failed to secure task approval database sibling files",
                ) from None

    def _configure_connection(self) -> None:
        with self._db_lock:
            try:
                self._conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
                self._conn.execute("PRAGMA foreign_keys = ON")
                if not self._is_memory:
                    mode_row = self._conn.execute("PRAGMA journal_mode = WAL").fetchone()
                    if mode_row is None or str(mode_row[0]).lower() != "wal":
                        raise TaskApprovalStoreError(
                            "approval_store_error",
                            "Failed to enable WAL mode for task approval database",
                        )
                self._conn.execute("PRAGMA synchronous = FULL")
                check = self._conn.execute("PRAGMA integrity_check(1)").fetchone()
                if check is None or check[0] != "ok":
                    raise TaskApprovalStoreError(
                        "schema_error",
                        "Task approval database failed integrity check",
                    )
            except TaskApprovalStoreError:
                raise
            except sqlite3.Error:
                raise TaskApprovalStoreError(
                    "approval_store_error",
                    "Failed to configure task approval database",
                ) from None

    def _init_and_migrate(self) -> None:
        with self._db_lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    row = self._conn.execute("PRAGMA user_version").fetchone()
                    version = row[0] if row else None
                    if not _is_strict_int(version):
                        raise TaskApprovalStoreError(
                            "schema_error",
                            "Task approval database schema version is invalid",
                        )

                    if version == 0:
                        existing_objects = self._conn.execute(
                            "SELECT name FROM sqlite_master "
                            "WHERE name NOT LIKE 'sqlite_%' LIMIT 1"
                        ).fetchone()
                        if existing_objects is not None:
                            raise TaskApprovalStoreError(
                                "schema_error",
                                "Task approval database is not empty for schema version 0",
                            )
                        for statement in _CREATE_SCHEMA_SQL:
                            self._conn.execute(statement)
                    elif version == SCHEMA_VERSION:
                        self._verify_schema_locked()
                    else:
                        raise TaskApprovalStoreError(
                            "schema_error",
                            f"Unsupported task approval schema version: {version}",
                        )
                    self._conn.execute("COMMIT")
                except BaseException:
                    self._rollback_quietly()
                    raise
            except TaskApprovalStoreError:
                raise
            except sqlite3.Error:
                raise TaskApprovalStoreError(
                    "schema_error",
                    "Task approval database schema initialization failed",
                ) from None

    def _verify_schema_locked(self) -> None:
        # Reject any triggers anywhere in the database.
        trigger_row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'trigger' LIMIT 1"
        ).fetchone()
        if trigger_row is not None:
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval database contains unexpected triggers",
            )

        table_sql_rows = {
            row[0]: row[1]
            for row in self._conn.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'table' AND name IN ('task_approval_records', 'task_approval_meta')"
            ).fetchall()
        }
        if (
            "task_approval_records" not in table_sql_rows
            or "task_approval_meta" not in table_sql_rows
        ):
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval database is missing required tables",
            )
        if (
            not isinstance(table_sql_rows["task_approval_records"], str)
            or _normalize_sql(table_sql_rows["task_approval_records"])
            != _CANONICAL_RECORDS_SQL
        ):
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval records table definition does not match canonical schema",
            )
        if (
            not isinstance(table_sql_rows["task_approval_meta"], str)
            or _normalize_sql(table_sql_rows["task_approval_meta"])
            != _CANONICAL_META_SQL
        ):
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval metadata table definition does not match canonical schema",
            )

        record_info = self._conn.execute(
            "PRAGMA table_info(task_approval_records)"
        ).fetchall()
        if {row[1] for row in record_info} != _EXPECTED_RECORD_COLUMNS:
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval records table columns are invalid",
            )
        pk_cols = [
            row[1]
            for row in sorted(
                (r for r in record_info if r[5] > 0), key=lambda r: r[5]
            )
        ]
        if pk_cols != ["nonce"]:
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval records table must have sole primary key 'nonce'",
            )

        # Confirm approval_id has a non-partial BINARY UNIQUE constraint.
        has_unique_approval_id = False
        for idx_row in self._conn.execute(
            "PRAGMA index_list(task_approval_records)"
        ).fetchall():
            idx_name, is_unique, is_partial = idx_row[1], idx_row[2], idx_row[4]
            if not is_unique or is_partial:
                continue
            quoted = _quote_sqlite_ident(str(idx_name))
            xinfo = self._conn.execute(f"PRAGMA index_xinfo({quoted})").fetchall()
            key_cols = [r for r in xinfo if r[5] == 1]
            if (
                len(key_cols) == 1
                and key_cols[0][2] == "approval_id"
                and str(key_cols[0][4]).upper() == "BINARY"
            ):
                has_unique_approval_id = True
                break
        if not has_unique_approval_id:
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval records table is missing strict unique approval_id constraint",
            )

        meta_info = self._conn.execute(
            "PRAGMA table_info(task_approval_meta)"
        ).fetchall()
        if {row[1] for row in meta_info} != _EXPECTED_META_COLUMNS:
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval metadata table columns are invalid",
            )
        meta_pk_cols = [
            row[1]
            for row in sorted(
                (r for r in meta_info if r[5] > 0), key=lambda r: r[5]
            )
        ]
        if meta_pk_cols != ["id"]:
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval metadata table must have sole primary key 'id'",
            )
        meta_row = self._conn.execute(
            "SELECT pruned_before_us FROM task_approval_meta WHERE id = 1"
        ).fetchone()
        if (
            meta_row is None
            or not _is_strict_int(meta_row[0])
            or meta_row[0] < 0
        ):
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval monotonic watermark row is missing or invalid",
            )

    def _rollback_quietly(self) -> None:
        try:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise TaskApprovalStoreError(
                "approval_store_closed",
                "Task approval store is closed",
            )

    def _read_watermark_locked(self) -> int:
        row = self._conn.execute(
            "SELECT pruned_before_us FROM task_approval_meta WHERE id = 1"
        ).fetchone()
        if row is None or not _is_strict_int(row[0]) or row[0] < 0:
            raise TaskApprovalStoreError(
                "schema_error",
                "Task approval monotonic watermark row is missing or invalid",
            )
        return row[0]

    def _advance_and_prune_locked(self, now_us: int) -> tuple[int, int]:
        watermark = self._read_watermark_locked()
        if now_us > watermark:
            watermark = now_us
            self._conn.execute(
                "UPDATE task_approval_meta SET pruned_before_us = ? WHERE id = 1",
                (watermark,),
            )
        cur = self._conn.execute(
            "DELETE FROM task_approval_records WHERE expires_at_us <= ?",
            (watermark,),
        )
        return watermark, cur.rowcount

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"schema_version={SCHEMA_VERSION}, "
            f"max_stored_records={self._max_stored_records}, "
            f"closed={self._closed})"
        )

    def record_pending(
        self,
        record: ApprovalRecord,
        *,
        now: Optional[datetime] = None,
    ) -> None:
        """Persist a validated approval record in ``pending`` status.

        Stores only the SHA-256 digest of ``record.signature``, never the raw
        signature or signing key. Rejected calls roll back and do not advance
        the persistent watermark.
        """
        clean = _revalidate_record(record)
        sig_hash = signature_digest(clean.signature)
        issued_us = _to_epoch_us(clean.issued_at)
        expires_us = _to_epoch_us(clean.expires_at)
        current_time = (
            datetime.now(timezone.utc)
            if now is None
            else _validate_aware_utc(now, "now")
        )
        now_us = _to_epoch_us(current_time)
        if expires_us <= now_us:
            raise TaskApprovalStoreError("expired", "Approval record has already expired")

        with self._db_lock:
            self._ensure_open_locked()
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    watermark = self._read_watermark_locked()
                    if expires_us <= watermark:
                        raise TaskApprovalStoreError(
                            "expired",
                            "Approval record has already expired",
                        )
                    effective_watermark, _ = self._advance_and_prune_locked(now_us)
                    if expires_us <= effective_watermark:
                        raise TaskApprovalStoreError(
                            "expired",
                            "Approval record has already expired",
                        )
                    existing = self._conn.execute(
                        "SELECT 1 FROM task_approval_records "
                        "WHERE nonce = ? OR approval_id = ? LIMIT 1",
                        (clean.nonce, clean.approval_id),
                    ).fetchone()
                    if existing is not None:
                        raise TaskApprovalStoreError(
                            "duplicate_approval",
                            "Approval nonce or ID already exists",
                        )
                    pending_count = self._conn.execute(
                        "SELECT COUNT(*) FROM task_approval_records WHERE status = ?",
                        (STATUS_PENDING,),
                    ).fetchone()[0]
                    if pending_count >= self._max_pending_records:
                        raise TaskApprovalStoreError(
                            "nonce_store_full",
                            "Task approval pending queue is full; failing closed",
                        )
                    self._conn.execute(
                        """
                        INSERT INTO task_approval_records (
                            nonce, approval_id, version, plan_digest,
                            agent_id, approver_id, issued_at_us, expires_at_us,
                            signature_sha256, status, consumed_at_us,
                            consumed_by_agent_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
                        """,
                        (
                            clean.nonce,
                            clean.approval_id,
                            clean.version,
                            clean.plan_digest,
                            clean.agent_id,
                            clean.approver_id,
                            issued_us,
                            expires_us,
                            sig_hash,
                            STATUS_PENDING,
                        ),
                    )
                    self._conn.execute("COMMIT")
                except sqlite3.IntegrityError:
                    self._rollback_quietly()
                    raise TaskApprovalStoreError(
                        "duplicate_approval",
                        "Approval nonce or ID already exists",
                    ) from None
                except BaseException:
                    self._rollback_quietly()
                    raise
            except TaskApprovalStoreError:
                raise
            except sqlite3.Error:
                raise TaskApprovalStoreError(
                    "approval_store_error",
                    "Failed to persist pending approval record",
                ) from None

    def revoke(
        self,
        nonce: str,
        *,
        approval_id: Optional[str] = None,
    ) -> bool:
        """Revoke an unconsumed approval record. Returns ``False`` if absent/consumed."""
        if type(nonce) is not str or not _SAFE_NONCE.fullmatch(nonce):
            raise ValueError("nonce must be 16-128 URL-safe characters ([A-Za-z0-9_-])")
        if approval_id is not None:
            _validate_identifier(
                approval_id, "approval_id", max_len=MAX_APPROVAL_ID_CHARS
            )

        with self._db_lock:
            self._ensure_open_locked()
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    row = self._conn.execute(
                        "SELECT approval_id, status FROM task_approval_records WHERE nonce = ?",
                        (nonce,),
                    ).fetchone()
                    if row is None:
                        self._conn.execute("ROLLBACK")
                        return False
                    stored_id, status = row
                    if approval_id is not None and stored_id != approval_id:
                        self._conn.execute("ROLLBACK")
                        return False
                    if status == STATUS_CONSUMED:
                        self._conn.execute("ROLLBACK")
                        return False
                    if status == STATUS_REVOKED:
                        self._conn.execute("ROLLBACK")
                        return True
                    cur = self._conn.execute(
                        "UPDATE task_approval_records SET status = ? "
                        "WHERE nonce = ? AND status IN (?, ?)",
                        (STATUS_REVOKED, nonce, STATUS_PENDING, STATUS_EXPIRED),
                    )
                    if cur.rowcount != 1:
                        self._conn.execute("ROLLBACK")
                        return False
                    self._conn.execute("COMMIT")
                    return True
                except BaseException:
                    self._rollback_quietly()
                    raise
            except sqlite3.Error:
                raise TaskApprovalStoreError(
                    "approval_store_error",
                    "Failed to revoke approval record",
                ) from None

    def consume_verified(
        self,
        record: ApprovalRecord,
        *,
        expected_plan_digest: str,
        expected_agent_id: str,
        now: Optional[datetime] = None,
        require_persisted: bool = False,
    ) -> ConsumeOutcome:
        """Atomically consume an approval record exactly once.

        Callers must cryptographically verify ``record`` before calling this
        method. Rejected calls roll back and never advance the persistent
        monotonic watermark.
        """
        try:
            if type(require_persisted) is not bool:
                return _reject("approval_invalid", "require_persisted must be a bool")
            if (
                type(expected_plan_digest) is not str
                or not _SAFE_DIGEST.fullmatch(expected_plan_digest)
            ):
                return _reject("invalid_plan_digest", "expected plan_digest is invalid")
            try:
                _validate_identifier(
                    expected_agent_id, "expected_agent_id", max_len=MAX_AGENT_ID_CHARS
                )
            except ValueError:
                return _reject("invalid_agent_id", "expected agent_id is invalid")

            try:
                clean = _revalidate_record(record)
                sig_hash = signature_digest(clean.signature)
                issued_us = _to_epoch_us(clean.issued_at)
                expires_us = _to_epoch_us(clean.expires_at)
                current_time = (
                    datetime.now(timezone.utc)
                    if now is None
                    else _validate_aware_utc(now, "now")
                )
                now_us = _to_epoch_us(current_time)
            except Exception:
                return _reject("invalid_record", "approval record is malformed")

            if not _str_eq(clean.plan_digest, expected_plan_digest, encoding="ascii"):
                return _reject(
                    "plan_digest_mismatch",
                    "approval does not match the requested plan digest",
                )
            if not _str_eq(clean.agent_id, expected_agent_id, encoding="utf-8"):
                return _reject(
                    "agent_id_mismatch",
                    "approval does not match the requested agent ID",
                )
            if expires_us <= now_us:
                return _reject("expired", "approval has expired")

            with self._db_lock:
                if self._closed:
                    return _reject(
                        "approval_store_error",
                        "approval store is closed; failing closed",
                    )
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    existing_watermark = self._read_watermark_locked()
                    if expires_us <= existing_watermark:
                        self._conn.execute("ROLLBACK")
                        return _reject("expired", "approval has expired")

                    watermark, _ = self._advance_and_prune_locked(now_us)
                    if expires_us <= watermark:
                        self._conn.execute("ROLLBACK")
                        return _reject("expired", "approval has expired")

                    row = self._conn.execute(
                        """
                        SELECT nonce, approval_id, version, plan_digest,
                               agent_id, approver_id, issued_at_us,
                               expires_at_us, signature_sha256, status
                          FROM task_approval_records
                         WHERE nonce = ? OR approval_id = ?
                         LIMIT 1
                        """,
                        (clean.nonce, clean.approval_id),
                    ).fetchone()

                    if row is not None:
                        (
                            stored_nonce,
                            stored_approval_id,
                            stored_version,
                            stored_plan_digest,
                            stored_agent_id,
                            stored_approver_id,
                            stored_issued_us,
                            stored_expires_us,
                            stored_sig_hash,
                            stored_status,
                        ) = row
                        if stored_nonce != clean.nonce:
                            self._conn.execute("ROLLBACK")
                            return _reject(
                                "approval_id_replayed",
                                "approval ID was already used with a different nonce",
                            )
                        if stored_status == STATUS_CONSUMED:
                            self._conn.execute("ROLLBACK")
                            return _reject(
                                "nonce_replayed",
                                "approval nonce was already consumed",
                            )
                        if stored_status == STATUS_REVOKED:
                            self._conn.execute("ROLLBACK")
                            return _reject(
                                "approval_revoked",
                                "approval record was revoked",
                            )
                        if stored_status != STATUS_PENDING:
                            self._conn.execute("ROLLBACK")
                            return _reject(
                                "approval_invalid",
                                "approval record is not in a consumable state",
                            )
                        fields_match = (
                            stored_approval_id == clean.approval_id
                            and stored_version == clean.version
                            and _str_eq(stored_plan_digest, clean.plan_digest, encoding="ascii")
                            and _str_eq(stored_agent_id, clean.agent_id, encoding="utf-8")
                            and _str_eq(stored_approver_id, clean.approver_id, encoding="utf-8")
                            and stored_issued_us == issued_us
                            and stored_expires_us == expires_us
                            and _str_eq(stored_sig_hash, sig_hash, encoding="ascii")
                        )
                        if not fields_match:
                            self._conn.execute("ROLLBACK")
                            return _reject(
                                "approval_tampered",
                                "approval record does not match persisted bindings",
                            )
                        cur = self._conn.execute(
                            """
                            UPDATE task_approval_records
                               SET status = ?,
                                   consumed_at_us = ?,
                                   consumed_by_agent_id = ?
                             WHERE nonce = ?
                               AND approval_id = ?
                               AND version = ?
                               AND plan_digest = ?
                               AND agent_id = ?
                               AND approver_id = ?
                               AND issued_at_us = ?
                               AND expires_at_us = ?
                               AND signature_sha256 = ?
                               AND status = ?
                               AND expires_at_us > ?
                            """,
                            (
                                STATUS_CONSUMED,
                                now_us,
                                expected_agent_id,
                                clean.nonce,
                                clean.approval_id,
                                clean.version,
                                clean.plan_digest,
                                clean.agent_id,
                                clean.approver_id,
                                issued_us,
                                expires_us,
                                sig_hash,
                                STATUS_PENDING,
                                watermark,
                            ),
                        )
                        if cur.rowcount != 1:
                            self._conn.execute("ROLLBACK")
                            return _reject(
                                "nonce_replayed",
                                "approval could not be atomically consumed",
                            )
                        self._conn.execute("COMMIT")
                        return ConsumeOutcome(
                            consumed=True,
                            code="consumed",
                            message="Approval consumed",
                            approval_id=clean.approval_id,
                            consumed_at=_from_epoch_us(now_us),
                        )

                    if require_persisted:
                        self._conn.execute("ROLLBACK")
                        return _reject(
                            "approval_not_found",
                            "approval record is not registered in the store",
                        )

                    # Separate quota from pending rows so pending floods cannot
                    # starve direct verified consumption.
                    consumed_count = self._conn.execute(
                        "SELECT COUNT(*) FROM task_approval_records WHERE status IN (?, ?)",
                        (STATUS_CONSUMED, STATUS_REVOKED),
                    ).fetchone()[0]
                    if consumed_count >= self._max_stored_records:
                        self._conn.execute("ROLLBACK")
                        return _reject(
                            "nonce_store_full",
                            "approval store is full; failing closed",
                        )

                    try:
                        self._conn.execute(
                            """
                            INSERT INTO task_approval_records (
                                nonce, approval_id, version, plan_digest,
                                agent_id, approver_id, issued_at_us,
                                expires_at_us, signature_sha256, status,
                                consumed_at_us, consumed_by_agent_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                clean.nonce,
                                clean.approval_id,
                                clean.version,
                                clean.plan_digest,
                                clean.agent_id,
                                clean.approver_id,
                                issued_us,
                                expires_us,
                                sig_hash,
                                STATUS_CONSUMED,
                                now_us,
                                expected_agent_id,
                            ),
                        )
                    except sqlite3.IntegrityError:
                        self._rollback_quietly()
                        return _reject(
                            "nonce_replayed",
                            "approval nonce or ID was already consumed",
                        )
                    self._conn.execute("COMMIT")
                    return ConsumeOutcome(
                        consumed=True,
                        code="consumed",
                        message="Approval consumed",
                        approval_id=clean.approval_id,
                        consumed_at=_from_epoch_us(now_us),
                    )
                except BaseException:
                    self._rollback_quietly()
                    raise
        except Exception:
            return _reject(
                "approval_store_error",
                "approval store failed closed due to a storage error",
            )

    def get_metadata(self, nonce: str) -> Optional[dict[str, Any]]:
        """Return non-secret stored metadata for *nonce*, or ``None``."""
        if type(nonce) is not str or not _SAFE_NONCE.fullmatch(nonce):
            raise ValueError("nonce must be 16-128 URL-safe characters ([A-Za-z0-9_-])")
        with self._db_lock:
            self._ensure_open_locked()
            try:
                row = self._conn.execute(
                    """
                    SELECT nonce, approval_id, version, plan_digest, agent_id,
                           approver_id, issued_at_us, expires_at_us,
                           signature_sha256, status, consumed_at_us,
                           consumed_by_agent_id
                      FROM task_approval_records
                     WHERE nonce = ?
                    """,
                    (nonce,),
                ).fetchone()
            except sqlite3.Error:
                raise TaskApprovalStoreError(
                    "approval_store_error",
                    "Failed to query task approval record",
                ) from None
            if row is None:
                return None
            try:
                issued_at = _from_epoch_us(row[6])
                expires_at = _from_epoch_us(row[7])
                consumed_at = None if row[10] is None else _from_epoch_us(row[10])
            except (ValueError, OverflowError):
                raise TaskApprovalStoreError(
                    "schema_error",
                    "Task approval record contains invalid timestamps",
                ) from None
            return {
                "nonce": row[0],
                "approval_id": row[1],
                "version": row[2],
                "plan_digest": row[3],
                "agent_id": row[4],
                "approver_id": row[5],
                "issued_at": issued_at,
                "expires_at": expires_at,
                "signature_sha256": row[8],
                "status": row[9],
                "consumed_at": consumed_at,
                "consumed_by_agent_id": row[11],
            }

    def prune_expired(self, now: Optional[datetime] = None) -> int:
        """Advance watermark monotonically and delete rows at or past expiry."""
        current_time = (
            datetime.now(timezone.utc)
            if now is None
            else _validate_aware_utc(now, "now")
        )
        now_us = _to_epoch_us(current_time)
        with self._db_lock:
            self._ensure_open_locked()
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    _, deleted = self._advance_and_prune_locked(now_us)
                    self._conn.execute("COMMIT")
                    return deleted
                except BaseException:
                    self._rollback_quietly()
                    raise
            except TaskApprovalStoreError:
                raise
            except sqlite3.Error:
                raise TaskApprovalStoreError(
                    "approval_store_error",
                    "Failed to prune expired approval records",
                ) from None

    def count_records(self) -> int:
        with self._db_lock:
            self._ensure_open_locked()
            try:
                return int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM task_approval_records"
                    ).fetchone()[0]
                )
            except sqlite3.Error:
                raise TaskApprovalStoreError(
                    "approval_store_error",
                    "Failed to count task approval records",
                ) from None

    def close(self) -> None:
        with self._db_lock:
            if not self._closed:
                self._closed = True
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass

    def __enter__(self) -> "SQLiteTaskApprovalStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


_REJECTION_MESSAGES: dict[str, str] = {
    "nonce_replayed": "approval nonce was already consumed",
    "approval_id_replayed": "approval ID was already used with a different nonce",
    "approval_revoked": "approval record was revoked",
    "approval_not_found": "approval record is not registered in the store",
    "approval_tampered": "approval record does not match persisted bindings",
    "approval_invalid": "approval record is not in a consumable state",
    "expired": "approval has expired",
    "nonce_store_full": "approval store is full; failing closed",
    "plan_digest_mismatch": "approval does not match the requested plan digest",
    "agent_id_mismatch": "approval does not match the requested agent ID",
    "invalid_plan_digest": "expected plan_digest is invalid",
    "invalid_agent_id": "expected agent_id is invalid",
    "invalid_record": "approval record is malformed",
    "approval_store_error": "approval store failed closed due to a storage error",
}


class PersistentHMACApprovalVerifier:
    """Deny-by-default HMAC-SHA256 verifier backed by ``SQLiteTaskApprovalStore``.

    Reuses the shared HMAC signature and claim-validation logic from
    ``approval.py``, verifying authenticity, approver trust, exact bindings,
    and time window **before** acquiring any SQLite write lock.

    The caller owns the ``store`` lifecycle (``close()``).
    """

    def __init__(
        self,
        *,
        signing_key: bytes,
        trusted_approvers: Iterable[str],
        store: SQLiteTaskApprovalStore,
        max_clock_skew_seconds: int = DEFAULT_MAX_CLOCK_SKEW_SECONDS,
        max_ttl_seconds: int = MAX_APPROVAL_TTL_SECONDS,
        require_persisted: bool = False,
    ) -> None:
        (
            self._signing_key,
            self._trusted_approvers,
            self._max_clock_skew,
            self._max_ttl,
        ) = _validate_policy_and_approvers(
            signing_key=signing_key,
            trusted_approvers=trusted_approvers,
            max_clock_skew_seconds=max_clock_skew_seconds,
            max_ttl_seconds=max_ttl_seconds,
        )
        if not isinstance(store, SQLiteTaskApprovalStore):
            raise TypeError("store must be a SQLiteTaskApprovalStore instance")
        if type(require_persisted) is not bool:
            raise TypeError("require_persisted must be a bool")
        self._store = store
        self._require_persisted = require_persisted

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"trusted_approvers_count={len(self._trusted_approvers)}, "
            f"max_clock_skew_seconds={int(self._max_clock_skew.total_seconds())}, "
            f"max_ttl_seconds={int(self._max_ttl.total_seconds())}, "
            f"require_persisted={self._require_persisted})"
        )

    def verify(
        self,
        record: ApprovalRecord,
        *,
        expected_plan_digest: str,
        expected_agent_id: str,
        now: Optional[datetime] = None,
    ) -> ApprovalVerificationResult:
        """Verify signature & claims first, then atomically consume in SQLite."""
        try:
            verified, rejection = _verify_hmac_claims(
                record,
                signing_key=self._signing_key,
                trusted_approvers=self._trusted_approvers,
                max_clock_skew=self._max_clock_skew,
                max_ttl=self._max_ttl,
                expected_plan_digest=expected_plan_digest,
                expected_agent_id=expected_agent_id,
                now=now,
            )
            if rejection is not None or verified is None:
                return rejection or _reject_verification(
                    "verification_error",
                    "approval verification failed closed due to an unexpected error",
                )
            clean, current_time = verified

            try:
                outcome = self._store.consume_verified(
                    clean,
                    expected_plan_digest=expected_plan_digest,
                    expected_agent_id=expected_agent_id,
                    now=current_time,
                    require_persisted=self._require_persisted,
                )
            except Exception:
                return _reject_verification(
                    "approval_store_error",
                    "approval store failed closed due to a storage error",
                )

            if not isinstance(outcome, ConsumeOutcome):
                return _reject_verification(
                    "approval_store_error",
                    "approval store returned an invalid outcome",
                )
            raw_consumed = getattr(outcome, "consumed", _MISSING)
            raw_code = getattr(outcome, "code", _MISSING)
            raw_message = getattr(outcome, "message", _MISSING)
            raw_approval_id = getattr(outcome, "approval_id", _MISSING)
            raw_consumed_at = getattr(outcome, "consumed_at", _MISSING)
            if any(
                val is _MISSING
                for val in (
                    raw_consumed,
                    raw_code,
                    raw_message,
                    raw_approval_id,
                    raw_consumed_at,
                )
            ):
                return _reject_verification(
                    "approval_store_error",
                    "approval store outcome is missing required fields",
                )
            if type(raw_consumed) is not bool or type(raw_code) is not str:
                return _reject_verification(
                    "approval_store_error",
                    "approval store outcome contains invalid field types",
                )
            if raw_consumed is not True or raw_code != "consumed":
                safe_code = (
                    raw_code
                    if raw_code in _REJECTION_MESSAGES
                    else "approval_store_error"
                )
                return _reject_verification(
                    safe_code,
                    _REJECTION_MESSAGES[safe_code],
                )

            if not _str_eq(raw_approval_id, clean.approval_id, encoding="utf-8"):
                return _reject_verification(
                    "approval_store_error",
                    "approval store outcome did not match the verified approval ID",
                )
            try:
                _validate_aware_utc(raw_consumed_at, "consumed_at")
            except ValueError:
                return _reject_verification(
                    "approval_store_error",
                    "approval store outcome contained an invalid timestamp",
                )

            return ApprovalVerificationResult(
                approved=True,
                code="approved",
                message="Approval verified",
                approval_id=clean.approval_id,
                plan_digest=clean.plan_digest,
                agent_id=clean.agent_id,
                approver_id=clean.approver_id,
                expires_at=clean.expires_at,
            )
        except Exception:
            return _reject_verification(
                "verification_error",
                "approval verification failed closed due to an unexpected error",
            )


__all__ = [
    "BUSY_TIMEOUT_MS",
    "ConsumeOutcome",
    "DEFAULT_DB_FILENAME",
    "DEFAULT_MAX_STORED_RECORDS",
    "MAX_STORED_RECORDS_LIMIT",
    "PersistentHMACApprovalVerifier",
    "SCHEMA_VERSION",
    "SQLiteTaskApprovalStore",
    "STATUS_CONSUMED",
    "STATUS_EXPIRED",
    "STATUS_PENDING",
    "STATUS_REVOKED",
    "TaskApprovalStoreError",
    "signature_digest",
]
