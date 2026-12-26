"""SQLite-backed, fail-closed persistent storage for task aggregates.

Design invariants:
- Dedicated ``tasks.db`` under :func:`get_data_dir` (isolated from
  ``task_approvals.db``, ``approvals.db``, ``audit.db``, and ``memory.db``).
- Never persists ``TaskStep.tool_arguments``; sanitizes ``user_request``,
  ``expected_outcome``, and ``error_message`` via :func:`_sanitize_text`.
- Explicit SQLite transactions (``isolation_level=None``) with ``RLock``,
  ``PRAGMA busy_timeout = 30000``, verified ``journal_mode = WAL``,
  ``synchronous = FULL``, ``foreign_keys = ON``, ``integrity_check(1)``,
  ``BEGIN IMMEDIATE``, and explicit rollback.
- Restrictive permissions (``0o700`` owned dir, ``0o600`` DB file),
  symlink-chain and sibling (``-wal``/``-shm``/``-journal``) checks, and
  ``O_NOFOLLOW | O_NONBLOCK`` opens.
- Enforces legal task/step transitions (including verification gate before
  ``COMPLETED``), immutable plan topology, immutable ``plan_digest``, and
  optimistic ``version`` checks.
- Restart recovery transitions ``PLANNING``/``RUNNING``/``VERIFYING`` to
  ``FAILED`` (``interrupted_on_restart``) and never auto-reexecutes;
  ``QUEUED``, ``AWAITING_APPROVAL``, and terminal tasks remain intact.

Note: SQLite WAL locking provides cross-thread and cross-process safety on a
single local POSIX host, not across networked filesystems or multiple hosts.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import sqlite3
import stat
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

from openjarvis.core.paths import get_data_dir
from openjarvis.security.file_utils import secure_create
from openjarvis.tasks.approval import _is_strict_int, _validate_aware_utc
from openjarvis.tasks.approval_store import (
    BUSY_TIMEOUT_MS,
    _from_epoch_us,
    _normalize_sql,
    _to_epoch_us,
)
from openjarvis.tasks.models import (
    StepStatus,
    Task,
    TaskPlan,
    TaskProgress,
    TaskSnapshot,
    TaskStatus,
    TaskStep,
    TaskStepSnapshot,
    _SAFE_ERROR_CODE,
    _sanitize_text,
)
from openjarvis.tasks.planner import MAX_PLANNER_STEPS
from openjarvis.tasks.verifier import _has_control_chars, _is_valid_ident

TASKS_SCHEMA_VERSION = 1
DEFAULT_TASKS_DB_FILENAME = "tasks.db"
DEFAULT_MAX_TASKS = 10_000
MAX_TASKS_LIMIT = 1_000_000
MAX_LIST_LIMIT = 1_000

_SAFE_CODE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_SAFE_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_SIBLING_SUFFIXES = ("-wal", "-shm", "-journal")
_TERMINAL_STATUSES = frozenset(
    {
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
        TaskStatus.BLOCKED,
    }
)
_INTERRUPTED_STATUSES = (
    TaskStatus.PLANNING.value,
    TaskStatus.RUNNING.value,
    TaskStatus.VERIFYING.value,
)

_CREATE_TASKS_TABLE_SQL = """
CREATE TABLE tasks (
    task_id             TEXT PRIMARY KEY,
    plan_id             TEXT NOT NULL,
    plan_digest         TEXT NOT NULL CHECK (plan_digest = '' OR length(plan_digest) = 64),
    user_request        TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (status IN (
                            'queued', 'planning', 'awaiting_approval', 'running',
                            'verifying', 'completed', 'failed', 'cancelled', 'blocked'
                        )),
    version             INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
    error_code          TEXT,
    error_message       TEXT,
    verification_status TEXT,
    created_at_us       INTEGER NOT NULL CHECK (created_at_us >= 0),
    updated_at_us       INTEGER NOT NULL CHECK (updated_at_us >= created_at_us)
)
"""

_CREATE_STEPS_TABLE_SQL = """
CREATE TABLE task_steps (
    task_id             TEXT NOT NULL,
    step_index          INTEGER NOT NULL CHECK (step_index >= 0),
    step_id             TEXT NOT NULL,
    tool_name           TEXT NOT NULL,
    depends_on_json     TEXT NOT NULL,
    expected_outcome    TEXT NOT NULL DEFAULT '',
    status              TEXT NOT NULL CHECK (status IN (
                            'pending', 'running', 'awaiting_approval',
                            'succeeded', 'failed', 'skipped', 'cancelled'
                        )),
    error_code          TEXT,
    error_message       TEXT,
    verification_status TEXT,
    created_at_us       INTEGER NOT NULL CHECK (created_at_us >= 0),
    updated_at_us       INTEGER NOT NULL CHECK (updated_at_us >= created_at_us),
    PRIMARY KEY (task_id, step_id),
    UNIQUE (task_id, step_index),
    FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE CASCADE
)
"""

_CREATE_SCHEMA_SQL = (
    _CREATE_TASKS_TABLE_SQL,
    "CREATE INDEX idx_tasks_status_updated ON tasks (status, updated_at_us)",
    _CREATE_STEPS_TABLE_SQL,
    f"PRAGMA user_version = {TASKS_SCHEMA_VERSION}",
)

_CANONICAL_TASKS_SQL = _normalize_sql(_CREATE_TASKS_TABLE_SQL)
_CANONICAL_STEPS_SQL = _normalize_sql(_CREATE_STEPS_TABLE_SQL)
_EXPECTED_TASK_COLUMNS = frozenset(
    {
        "task_id",
        "plan_id",
        "plan_digest",
        "user_request",
        "status",
        "version",
        "error_code",
        "error_message",
        "verification_status",
        "created_at_us",
        "updated_at_us",
    }
)
_EXPECTED_STEP_COLUMNS = frozenset(
    {
        "task_id",
        "step_index",
        "step_id",
        "tool_name",
        "depends_on_json",
        "expected_outcome",
        "status",
        "error_code",
        "error_message",
        "verification_status",
        "created_at_us",
        "updated_at_us",
    }
)


class TaskStoreError(RuntimeError):
    """Sanitized storage error raised when task persistence operations fail closed."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code if _SAFE_CODE.fullmatch(code) else "task_store_error"
        super().__init__(message[:512])


def _validate_optional_error_code(value: Any) -> Optional[str]:
    if value is None:
        return None
    if type(value) is not str or not _SAFE_ERROR_CODE.fullmatch(value):
        raise TaskStoreError("invalid_task", "error_code must be a safe identifier")
    return value


def _validate_optional_verification_status(value: Any) -> Optional[str]:
    if value is None:
        return None
    if (
        type(value) is not str
        or not value.strip()
        or value != value.strip()
        or len(value) > 32
        or _has_control_chars(value)
    ):
        raise TaskStoreError("invalid_task", "verification_status is invalid")
    return value


def _validate_plan_digest(value: Any, *, allow_empty: bool = True) -> str:
    if type(value) is not str:
        raise TaskStoreError("invalid_plan_digest", "plan_digest must be a string")
    if value == "" and allow_empty:
        return ""
    if not _SAFE_DIGEST.fullmatch(value):
        raise TaskStoreError(
            "invalid_plan_digest",
            "plan_digest must be a 64-char lowercase SHA-256 hex digest",
        )
    return value


def _safe_to_epoch_us(value: Any, field: str) -> int:
    try:
        return _to_epoch_us(value)
    except (ValueError, TypeError):
        raise TaskStoreError(
            "invalid_task",
            f"{field} must be a timezone-aware UTC datetime on or after Unix epoch",
        ) from None


def _parse_db_deps_json(value: Any) -> tuple[str, ...]:
    if type(value) is not str:
        raise TaskStoreError("schema_error", "Stored task record is corrupted")
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        raise TaskStoreError("schema_error", "Stored task record is corrupted") from None
    if not isinstance(parsed, list) or not all(type(d) is str for d in parsed):
        raise TaskStoreError("schema_error", "Stored task record is corrupted")
    return tuple(parsed)


def _parse_db_task_status(value: Any) -> TaskStatus:
    try:
        return TaskStatus(value)
    except (ValueError, TypeError):
        raise TaskStoreError("schema_error", "Stored task status is invalid") from None


def _parse_db_step_status(value: Any) -> StepStatus:
    try:
        return StepStatus(value)
    except (ValueError, TypeError):
        raise TaskStoreError("schema_error", "Stored step status is invalid") from None


def _validate_db_digest(value: Any) -> str:
    try:
        return _validate_plan_digest(value, allow_empty=True)
    except TaskStoreError:
        raise TaskStoreError(
            "schema_error",
            "Stored task plan_digest is corrupted",
        ) from None


def _validate_db_nonneg_int(value: Any, label: str) -> int:
    if not _is_strict_int(value) or value < 0:
        raise TaskStoreError("schema_error", f"Stored {label} is invalid")
    return value


def _validate_db_version(value: Any) -> int:
    if not _is_strict_int(value) or value < 1:
        raise TaskStoreError("schema_error", "Stored task version is invalid")
    return value


def _validate_task_step_consistency(
    status: TaskStatus,
    steps: list[TaskStep],
    verification_status: Optional[str],
) -> None:
    if status is TaskStatus.RUNNING and any(
        step.status is StepStatus.AWAITING_APPROVAL for step in steps
    ):
        raise TaskStoreError(
            "invalid_transition",
            "Task cannot run while a step awaits approval",
        )

    step_status_by_id = {step.step_id: step.status for step in steps}
    for step in steps:
        if step.status is StepStatus.RUNNING:
            if status not in {TaskStatus.PLANNING, TaskStatus.RUNNING}:
                raise TaskStoreError(
                    "invalid_transition",
                    "Steps can run only while task is planning or running",
                )
            if any(
                step_status_by_id[dep] not in {StepStatus.SUCCEEDED, StepStatus.SKIPPED}
                for dep in step.depends_on
            ):
                raise TaskStoreError(
                    "invalid_transition",
                    "Step cannot run before its dependencies succeed or skip",
                )

    if status is TaskStatus.COMPLETED:
        if not steps or any(
            step.status not in {StepStatus.SUCCEEDED, StepStatus.SKIPPED}
            for step in steps
        ):
            raise TaskStoreError(
                "invalid_transition",
                "Task can complete only after all steps succeed or skip",
            )
        if verification_status not in {"passed", "verified"}:
            raise TaskStoreError(
                "verification_required",
                "Task can complete only after verification passes",
            )


def _validate_task_payload(task: Any) -> tuple[str, str, str, list[TaskStep]]:
    if not isinstance(task, Task):
        raise TaskStoreError("invalid_task", "Expected a Task instance")
    if not _is_valid_ident(task.task_id):
        raise TaskStoreError("invalid_task", "Task task_id is invalid")
    if type(task.status) is not TaskStatus:
        raise TaskStoreError("invalid_task", "Task status is invalid")
    if type(task.user_request) is not str or not task.user_request.strip():
        raise TaskStoreError("invalid_task", "Task user_request must be non-blank")
    if len(task.user_request) > 8_192:
        raise TaskStoreError("invalid_task", "Task user_request exceeds max length")
    if not isinstance(task.plan, TaskPlan):
        raise TaskStoreError("invalid_plan", "Task plan must be a TaskPlan instance")
    if not _is_valid_ident(task.plan.plan_id):
        raise TaskStoreError("invalid_task", "Task plan_id is invalid")
    _safe_to_epoch_us(task.created_at, "task.created_at")
    _safe_to_epoch_us(task.updated_at, "task.updated_at")
    _validate_optional_error_code(task.error_code)
    _validate_optional_verification_status(task.verification_status)

    steps = task.plan.steps
    if type(steps) not in (list, tuple) or len(steps) > MAX_PLANNER_STEPS:
        raise TaskStoreError(
            "invalid_plan",
            f"Task plan must contain at most {MAX_PLANNER_STEPS} steps",
        )

    seen_ids: set[str] = set()
    step_list: list[TaskStep] = []
    deps_by_id: dict[str, tuple[str, ...]] = {}
    for step in steps:
        if not isinstance(step, TaskStep):
            raise TaskStoreError("invalid_plan", "Task plan contains invalid step")
        if not _is_valid_ident(step.step_id) or not _is_valid_ident(step.tool_name):
            raise TaskStoreError(
                "invalid_plan",
                "Task step contains invalid step_id or tool_name",
            )
        if step.step_id in seen_ids:
            raise TaskStoreError("invalid_plan", "Task plan has duplicate step IDs")
        if type(step.status) is not StepStatus:
            raise TaskStoreError("invalid_plan", "Task step status is invalid")
        if type(step.depends_on) not in (list, tuple):
            raise TaskStoreError("invalid_plan", "Task step depends_on is invalid")
        # Validate hashability/format before deduplication with set().
        for dep in step.depends_on:
            if not _is_valid_ident(dep):
                raise TaskStoreError("invalid_plan", "Task step dependency is invalid")
        if len(step.depends_on) != len(set(step.depends_on)):
            raise TaskStoreError("invalid_plan", "Task step has duplicate dependencies")
        if type(step.expected_outcome) is not str or len(step.expected_outcome) > 4_096:
            raise TaskStoreError("invalid_plan", "Task step expected_outcome is invalid")
        _safe_to_epoch_us(step.created_at, "step.created_at")
        _safe_to_epoch_us(step.updated_at, "step.updated_at")
        _validate_optional_error_code(step.error_code)
        _validate_optional_verification_status(step.verification_status)
        seen_ids.add(step.step_id)
        deps_by_id[step.step_id] = tuple(step.depends_on)
        step_list.append(step)

    for step in step_list:
        for dep in step.depends_on:
            if dep == step.step_id or dep not in seen_ids:
                raise TaskStoreError(
                    "invalid_plan",
                    "Task step depends on unknown or self step",
                )

    # Detect multi-step dependency cycles even for model_construct() plans.
    visiting: set[str] = set()
    visited: set[str] = set()
    for step in step_list:
        root = step.step_id
        if root in visited:
            continue
        stack: list[tuple[str, int]] = [(root, 0)]
        visiting.add(root)
        while stack:
            node, idx = stack[-1]
            deps = deps_by_id[node]
            if idx >= len(deps):
                stack.pop()
                visiting.remove(node)
                visited.add(node)
                continue
            stack[-1] = (node, idx + 1)
            dep = deps[idx]
            if dep in visiting:
                raise TaskStoreError(
                    "invalid_plan",
                    "Task plan dependencies must be acyclic",
                )
            if dep not in visited:
                visiting.add(dep)
                stack.append((dep, 0))

    safe_request = _sanitize_text(task.user_request, limit=8_192)
    return task.task_id, task.plan.plan_id, safe_request, step_list


def _compute_progress(steps: list[TaskStepSnapshot]) -> TaskProgress:
    total = len(steps)
    completed = sum(
        step.status in {StepStatus.SUCCEEDED, StepStatus.SKIPPED} for step in steps
    )
    percent = (
        100
        if total and completed == total
        else (completed * 100 // total if total else 0)
    )
    return TaskProgress(completed_steps=completed, total_steps=total, percent=percent)


def _row_to_snapshot(
    task_row: tuple[Any, ...],
    step_rows: list[tuple[Any, ...]],
) -> TaskSnapshot:
    try:
        (
            task_id,
            _plan_id,
            _plan_digest,
            user_request,
            status_raw,
            _version,
            error_code,
            error_message,
            verification_status,
            created_at_us,
            updated_at_us,
        ) = task_row
        status = TaskStatus(status_raw)
        created_at = _from_epoch_us(created_at_us)
        updated_at = _from_epoch_us(updated_at_us)
        step_snaps: list[TaskStepSnapshot] = []
        current_step_id: Optional[str] = None
        for srow in step_rows:
            (
                _s_tid,
                _s_idx,
                step_id,
                tool_name,
                deps_json,
                expected_outcome,
                s_status_raw,
                s_err_code,
                s_err_msg,
                s_ver_status,
                _s_created_us,
                _s_updated_us,
            ) = srow
            s_status = StepStatus(s_status_raw)
            deps = json.loads(deps_json)
            if not isinstance(deps, list) or not all(type(d) is str for d in deps):
                raise ValueError("corrupt depends_on_json")
            if current_step_id is None and s_status in {
                StepStatus.RUNNING,
                StepStatus.AWAITING_APPROVAL,
            }:
                current_step_id = step_id
            step_snaps.append(
                TaskStepSnapshot(
                    step_id=step_id,
                    tool_name=tool_name,
                    depends_on=deps,
                    expected_outcome=expected_outcome,
                    status=s_status,
                    error_code=s_err_code,
                    error_message=s_err_msg,
                    verification_status=s_ver_status,
                )
            )
        return TaskSnapshot(
            task_id=task_id,
            user_request=user_request,
            status=status,
            progress=_compute_progress(step_snaps),
            current_step_id=current_step_id,
            steps=step_snaps,
            error_code=error_code,
            error_message=error_message,
            verification_status=verification_status,
            created_at=created_at,
            updated_at=updated_at,
        )
    except Exception:
        raise TaskStoreError(
            "schema_error",
            "Stored task record is corrupted",
        ) from None


def _owner_uid() -> Optional[int]:
    if hasattr(os, "geteuid"):
        return os.geteuid()
    if hasattr(os, "getuid"):
        return os.getuid()
    return None


class SQLiteTaskStore:
    """Thread- and process-safe SQLite store for sanitized task state."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        *,
        max_tasks: int = DEFAULT_MAX_TASKS,
    ) -> None:
        if not _is_strict_int(max_tasks) or not (1 <= max_tasks <= MAX_TASKS_LIMIT):
            raise ValueError(f"max_tasks must be an integer in 1..{MAX_TASKS_LIMIT}")
        self._max_tasks = max_tasks
        self._db_lock = threading.RLock()
        self._closed = False
        self._is_memory = False
        self._file_path: Optional[Path] = None

        if db_path is None:
            raw_path = get_data_dir() / DEFAULT_TASKS_DB_FILENAME
            verified = self._prepare_file_path(raw_path, owned_parent=True)
            self._file_path = verified
            connect_target = str(verified)
        elif str(db_path) == ":memory:":
            self._is_memory = True
            connect_target = ":memory:"
        else:
            raw_str = str(db_path)
            if not raw_str or "\x00" in raw_str:
                raise TaskStoreError("invalid_db_path", "Task database path is invalid")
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
            raise TaskStoreError(
                "task_store_error",
                "Failed to open task database",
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
                raise TaskStoreError(
                    "invalid_db_path",
                    "Task database path must not traverse symlinks",
                )

    @classmethod
    def _create_missing_parents(cls, parent: Path) -> None:
        missing: list[Path] = []
        cursor = parent
        while not cursor.exists():
            if cursor.is_symlink():
                raise TaskStoreError(
                    "invalid_db_path",
                    "Task database path must not traverse symlinks",
                )
            missing.append(cursor)
            if cursor.parent == cursor:
                break
            cursor = cursor.parent
        for directory in reversed(missing):
            directory.mkdir(mode=0o700, exist_ok=True)
            os.chmod(directory, 0o700)

    @classmethod
    def _check_siblings(cls, db_path: Path) -> None:
        for suffix in _SIBLING_SUFFIXES:
            sibling = Path(f"{db_path}{suffix}")
            if sibling.is_symlink():
                raise TaskStoreError(
                    "invalid_db_path",
                    "Task database sibling path must not be a symlink",
                )
            if sibling.exists() and not sibling.is_file():
                raise TaskStoreError(
                    "invalid_db_path",
                    "Task database sibling path must be a regular file",
                )

    @classmethod
    def _prepare_file_path(cls, path: Path, *, owned_parent: bool) -> Path:
        raw_name = path.name
        if not raw_name or raw_name in {".", ".."}:
            raise TaskStoreError(
                "invalid_db_path",
                "Task database path must refer to a regular file",
            )
        abs_path = path if path.is_absolute() else (Path.cwd() / path)
        if abs_path.exists() and abs_path.is_dir():
            raise TaskStoreError(
                "invalid_db_path",
                "Task database path must not be a directory",
            )
        cls._reject_symlink_chain(abs_path)
        cls._check_siblings(abs_path)

        try:
            cls._create_missing_parents(abs_path.parent)
            if owned_parent:
                os.chmod(abs_path.parent, 0o700)
            if abs_path.parent.is_symlink():
                raise TaskStoreError(
                    "invalid_db_path",
                    "Task database parent must not be a symlink",
                )

            open_flags = os.O_RDWR | os.O_CREAT
            if hasattr(os, "O_NOFOLLOW"):
                open_flags |= os.O_NOFOLLOW
            if hasattr(os, "O_NONBLOCK"):
                open_flags |= os.O_NONBLOCK
            fd = os.open(str(abs_path), open_flags, 0o600)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise TaskStoreError(
                        "invalid_db_path",
                        "Task database path must be a regular file",
                    )
                uid = _owner_uid()
                if uid is not None and st.st_uid != uid:
                    raise TaskStoreError(
                        "invalid_db_path",
                        "Task database file must be owned by current user",
                    )
                if hasattr(os, "fchmod") and (st.st_mode & 0o077):
                    os.fchmod(fd, st.st_mode & 0o700)
            finally:
                os.close(fd)

            if owned_parent:
                secure_create(abs_path, mode=0o600)
        except TaskStoreError:
            raise
        except OSError:
            raise TaskStoreError(
                "task_store_error",
                "Failed to initialize task database permissions",
            ) from None
        return abs_path

    def _tighten_sibling_permissions(self) -> None:
        if self._file_path is None:
            return
        uid = _owner_uid()
        for suffix in _SIBLING_SUFFIXES:
            sibling = Path(f"{self._file_path}{suffix}")
            if not sibling.exists() and not sibling.is_symlink():
                continue
            if sibling.is_symlink():
                raise TaskStoreError(
                    "invalid_db_path",
                    "Task database sibling path must not be a symlink",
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
                        raise TaskStoreError(
                            "invalid_db_path",
                            "Task database sibling must be a regular file",
                        )
                    if uid is not None and st.st_uid != uid:
                        raise TaskStoreError(
                            "invalid_db_path",
                            "Task database sibling must be owned by current user",
                        )
                    if hasattr(os, "fchmod") and (st.st_mode & 0o077):
                        os.fchmod(fd, st.st_mode & 0o700)
                finally:
                    os.close(fd)
            except TaskStoreError:
                raise
            except OSError:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to secure task database sibling files",
                ) from None

    def _configure_connection(self) -> None:
        with self._db_lock:
            try:
                self._conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
                self._conn.execute("PRAGMA foreign_keys = ON")
                if not self._is_memory:
                    mode_row = self._conn.execute("PRAGMA journal_mode = WAL").fetchone()
                    if mode_row is None or str(mode_row[0]).lower() != "wal":
                        raise TaskStoreError(
                            "task_store_error",
                            "Failed to enable WAL mode for task database",
                        )
                self._conn.execute("PRAGMA synchronous = FULL")
                check = self._conn.execute("PRAGMA integrity_check(1)").fetchone()
                if check is None or check[0] != "ok":
                    raise TaskStoreError(
                        "schema_error",
                        "Task database failed integrity check",
                    )
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to configure task database",
                ) from None

    def _init_and_migrate(self) -> None:
        with self._db_lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    row = self._conn.execute("PRAGMA user_version").fetchone()
                    version = row[0] if row else None
                    if not _is_strict_int(version):
                        raise TaskStoreError(
                            "schema_error",
                            "Task database schema version is invalid",
                        )
                    if version == 0:
                        existing = self._conn.execute(
                            "SELECT name FROM sqlite_master "
                            "WHERE name NOT LIKE 'sqlite_%' LIMIT 1"
                        ).fetchone()
                        if existing is not None:
                            raise TaskStoreError(
                                "schema_error",
                                "Task database is not empty for schema version 0",
                            )
                        for stmt in _CREATE_SCHEMA_SQL:
                            self._conn.execute(stmt)
                    elif version == TASKS_SCHEMA_VERSION:
                        self._verify_schema_locked()
                    else:
                        raise TaskStoreError(
                            "schema_error",
                            f"Unsupported task database schema version: {version}",
                        )
                    self._conn.execute("COMMIT")
                except BaseException:
                    self._rollback_quietly()
                    raise
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "schema_error",
                    "Task database schema initialization failed",
                ) from None

    def _verify_schema_locked(self) -> None:
        if (
            self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'trigger' LIMIT 1"
            ).fetchone()
            is not None
        ):
            raise TaskStoreError(
                "schema_error",
                "Task database contains unexpected triggers",
            )
        objects = self._conn.execute(
            "SELECT name, type FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for obj_name, obj_type in objects:
            if obj_type == "view":
                raise TaskStoreError(
                    "schema_error",
                    "Task database contains unexpected views",
                )
            if obj_name not in {"tasks", "task_steps"}:
                raise TaskStoreError(
                    "schema_error",
                    "Task database contains unexpected tables",
                )
        sql_rows = {
            row[0]: row[1]
            for row in self._conn.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'table' AND name IN ('tasks', 'task_steps')"
            ).fetchall()
        }
        if "tasks" not in sql_rows or "task_steps" not in sql_rows:
            raise TaskStoreError("schema_error", "Task database is missing required tables")
        if (
            not isinstance(sql_rows["tasks"], str)
            or _normalize_sql(sql_rows["tasks"]) != _CANONICAL_TASKS_SQL
        ):
            raise TaskStoreError(
                "schema_error",
                "Tasks table definition does not match canonical schema",
            )
        if (
            not isinstance(sql_rows["task_steps"], str)
            or _normalize_sql(sql_rows["task_steps"]) != _CANONICAL_STEPS_SQL
        ):
            raise TaskStoreError(
                "schema_error",
                "Task steps table definition does not match canonical schema",
            )

        task_info = self._conn.execute("PRAGMA table_info(tasks)").fetchall()
        if {row[1] for row in task_info} != _EXPECTED_TASK_COLUMNS:
            raise TaskStoreError("schema_error", "Tasks table columns are invalid")
        task_pk = [
            row[1]
            for row in sorted((r for r in task_info if r[5] > 0), key=lambda r: r[5])
        ]
        if task_pk != ["task_id"]:
            raise TaskStoreError("schema_error", "Tasks table primary key is invalid")

        step_info = self._conn.execute("PRAGMA table_info(task_steps)").fetchall()
        if {row[1] for row in step_info} != _EXPECTED_STEP_COLUMNS:
            raise TaskStoreError("schema_error", "Task steps table columns are invalid")
        step_pk = [
            row[1]
            for row in sorted((r for r in step_info if r[5] > 0), key=lambda r: r[5])
        ]
        if step_pk != ["task_id", "step_id"]:
            raise TaskStoreError(
                "schema_error",
                "Task steps table primary key is invalid",
            )

    def _rollback_quietly(self) -> None:
        try:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise TaskStoreError("task_store_closed", "Task store is closed")

    def _load_state_locked(
        self, task_id: str
    ) -> Optional[tuple[TaskSnapshot, int, str]]:
        trow = self._conn.execute(
            """
            SELECT task_id, plan_id, plan_digest, user_request, status, version,
                   error_code, error_message, verification_status,
                   created_at_us, updated_at_us
              FROM tasks WHERE task_id = ?
            """,
            (task_id,),
        ).fetchone()
        if trow is None:
            return None
        srows = self._conn.execute(
            """
            SELECT task_id, step_index, step_id, tool_name, depends_on_json,
                   expected_outcome, status, error_code, error_message,
                   verification_status, created_at_us, updated_at_us
              FROM task_steps WHERE task_id = ? ORDER BY step_index ASC
            """,
            (task_id,),
        ).fetchall()
        snapshot = _row_to_snapshot(trow, srows)
        version = _validate_db_version(trow[5])
        plan_digest = _validate_db_digest(trow[2])
        return snapshot, version, plan_digest

    def _load_snapshot_locked(self, task_id: str) -> Optional[TaskSnapshot]:
        state = self._load_state_locked(task_id)
        return None if state is None else state[0]

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"schema_version={TASKS_SCHEMA_VERSION}, "
            f"max_tasks={self._max_tasks}, "
            f"closed={self._closed})"
        )

    def create_task(
        self,
        task: Task,
        *,
        plan_digest: str = "",
    ) -> TaskSnapshot:
        """Persist a new task aggregate (without ``tool_arguments``) atomically."""
        task_id, plan_id, safe_request, steps = _validate_task_payload(task)
        _validate_task_step_consistency(task.status, steps, task.verification_status)
        clean_digest = _validate_plan_digest(plan_digest, allow_empty=True)
        created_us = _safe_to_epoch_us(task.created_at, "task.created_at")
        updated_us = max(created_us, _safe_to_epoch_us(task.updated_at, "task.updated_at"))
        safe_err_msg = (
            None
            if task.error_message is None
            else _sanitize_text(task.error_message, limit=1_024)
        )

        with self._db_lock:
            self._ensure_open_locked()
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    existing = self._conn.execute(
                        "SELECT 1 FROM tasks WHERE task_id = ? LIMIT 1",
                        (task_id,),
                    ).fetchone()
                    if existing is not None:
                        raise TaskStoreError(
                            "duplicate_task",
                            "Task with this ID already exists",
                        )
                    count = self._conn.execute(
                        "SELECT COUNT(*) FROM tasks"
                    ).fetchone()[0]
                    if count >= self._max_tasks:
                        raise TaskStoreError(
                            "task_store_full",
                            "Task store is full; failing closed",
                        )
                    self._conn.execute(
                        """
                        INSERT INTO tasks (
                            task_id, plan_id, plan_digest, user_request, status,
                            version, error_code, error_message, verification_status,
                            created_at_us, updated_at_us
                        ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
                        """,
                        (
                            task_id,
                            plan_id,
                            clean_digest,
                            safe_request,
                            task.status.value,
                            task.error_code,
                            safe_err_msg,
                            task.verification_status,
                            created_us,
                            updated_us,
                        ),
                    )
                    for idx, step in enumerate(steps):
                        s_created_us = _safe_to_epoch_us(
                            step.created_at, "step.created_at"
                        )
                        s_updated_us = max(
                            s_created_us,
                            _safe_to_epoch_us(step.updated_at, "step.updated_at"),
                        )
                        deps_json = json.dumps(
                            list(step.depends_on),
                            separators=(",", ":"),
                            ensure_ascii=True,
                        )
                        safe_outcome = _sanitize_text(
                            step.expected_outcome, limit=4_096
                        )
                        safe_s_err = (
                            None
                            if step.error_message is None
                            else _sanitize_text(step.error_message, limit=1_024)
                        )
                        self._conn.execute(
                            """
                            INSERT INTO task_steps (
                                task_id, step_index, step_id, tool_name,
                                depends_on_json, expected_outcome, status,
                                error_code, error_message, verification_status,
                                created_at_us, updated_at_us
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                task_id,
                                idx,
                                step.step_id,
                                step.tool_name,
                                deps_json,
                                safe_outcome,
                                step.status.value,
                                step.error_code,
                                safe_s_err,
                                step.verification_status,
                                s_created_us,
                                s_updated_us,
                            ),
                        )
                    snapshot = self._load_snapshot_locked(task_id)
                    if snapshot is None:
                        raise TaskStoreError(
                            "schema_error",
                            "Failed to reload persisted task snapshot",
                        )
                    self._conn.execute("COMMIT")
                    return snapshot
                except sqlite3.IntegrityError:
                    exists = self._conn.execute(
                        "SELECT 1 FROM tasks WHERE task_id = ? LIMIT 1",
                        (task_id,),
                    ).fetchone()
                    self._rollback_quietly()
                    if exists is not None:
                        raise TaskStoreError(
                            "duplicate_task",
                            "Task with this ID already exists",
                        ) from None
                    raise TaskStoreError(
                        "schema_error",
                        "Task record violated database constraints",
                    ) from None
                except BaseException:
                    self._rollback_quietly()
                    raise
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to create task record",
                ) from None

    def get_state(
        self, task_id: str
    ) -> Optional[tuple[TaskSnapshot, int, str]]:
        """Atomically return ``(snapshot, version, plan_digest)`` or ``None``."""
        if not _is_valid_ident(task_id):
            raise ValueError("task_id must be a valid identifier")
        with self._db_lock:
            self._ensure_open_locked()
            try:
                self._conn.execute("BEGIN")
                try:
                    state = self._load_state_locked(task_id)
                    self._conn.execute("COMMIT")
                    return state
                except BaseException:
                    self._rollback_quietly()
                    raise
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to retrieve task state",
                ) from None

    def get_snapshot(self, task_id: str) -> Optional[TaskSnapshot]:
        """Return sanitized :class:`TaskSnapshot` for *task_id*, or ``None``."""
        if not _is_valid_ident(task_id):
            raise ValueError("task_id must be a valid identifier")
        with self._db_lock:
            self._ensure_open_locked()
            try:
                return self._load_snapshot_locked(task_id)
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to retrieve task snapshot",
                ) from None

    def get_version(self, task_id: str) -> Optional[int]:
        """Return the current optimistic concurrency version for *task_id*."""
        if not _is_valid_ident(task_id):
            raise ValueError("task_id must be a valid identifier")
        with self._db_lock:
            self._ensure_open_locked()
            try:
                row = self._conn.execute(
                    "SELECT version FROM tasks WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                if row is None:
                    return None
                if not _is_strict_int(row[0]) or row[0] < 1:
                    raise TaskStoreError("schema_error", "Stored task version is invalid")
                return row[0]
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to retrieve task version",
                ) from None

    def get_plan_id(self, task_id: str) -> Optional[str]:
        """Return the immutable stored ``plan_id`` for *task_id*, or ``None``."""
        if not _is_valid_ident(task_id):
            raise ValueError("task_id must be a valid identifier")
        with self._db_lock:
            self._ensure_open_locked()
            try:
                row = self._conn.execute(
                    "SELECT plan_id FROM tasks WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                if row is None:
                    return None
                if not _is_valid_ident(row[0]):
                    raise TaskStoreError("schema_error", "Stored task plan_id is invalid")
                return row[0]
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to retrieve task plan_id",
                ) from None

    def get_plan_digest(self, task_id: str) -> Optional[str]:
        """Return the stored plan digest for *task_id*, or ``None`` if absent."""
        if not _is_valid_ident(task_id):
            raise ValueError("task_id must be a valid identifier")
        with self._db_lock:
            self._ensure_open_locked()
            try:
                row = self._conn.execute(
                    "SELECT plan_digest FROM tasks WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                if row is None:
                    return None
                return _validate_plan_digest(row[0], allow_empty=True)
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to retrieve task plan digest",
                ) from None

    def list_snapshots(
        self,
        *,
        status: Optional[TaskStatus] = None,
        limit: int = 100,
    ) -> List[TaskSnapshot]:
        """Return bounded sanitized task snapshots ordered by update time."""
        if status is not None and type(status) is not TaskStatus:
            raise ValueError("status must be a TaskStatus")
        if not _is_strict_int(limit) or not (1 <= limit <= MAX_LIST_LIMIT):
            raise ValueError(f"limit must be an integer in 1..{MAX_LIST_LIMIT}")
        with self._db_lock:
            self._ensure_open_locked()
            try:
                if status is not None:
                    rows = self._conn.execute(
                        "SELECT task_id FROM tasks WHERE status = ? "
                        "ORDER BY updated_at_us DESC, task_id ASC LIMIT ?",
                        (status.value, limit),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT task_id FROM tasks "
                        "ORDER BY updated_at_us DESC, task_id ASC LIMIT ?",
                        (limit,),
                    ).fetchall()
                snapshots: list[TaskSnapshot] = []
                for (tid,) in rows:
                    snap = self._load_snapshot_locked(tid)
                    if snap is not None:
                        snapshots.append(snap)
                return snapshots
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to list task snapshots",
                ) from None

    def save_state(
        self,
        task: Task,
        *,
        expected_version: int,
        plan_digest: Optional[str] = None,
    ) -> TaskSnapshot:
        """Persist validated state updates with optimistic locking and immutability checks."""
        if not _is_strict_int(expected_version) or expected_version < 1:
            raise ValueError("expected_version must be a positive integer")
        task_id, plan_id, safe_request, steps = _validate_task_payload(task)
        new_digest = (
            None
            if plan_digest is None
            else _validate_plan_digest(plan_digest, allow_empty=False)
        )
        safe_err_msg = (
            None
            if task.error_message is None
            else _sanitize_text(task.error_message, limit=1_024)
        )
        req_updated_us = _safe_to_epoch_us(task.updated_at, "task.updated_at")

        with self._db_lock:
            self._ensure_open_locked()
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    trow = self._conn.execute(
                        "SELECT plan_id, plan_digest, user_request, status, version, "
                        "created_at_us, updated_at_us "
                        "FROM tasks WHERE task_id = ?",
                        (task_id,),
                    ).fetchone()
                    if trow is None:
                        raise TaskStoreError("task_not_found", "Task does not exist")
                    (
                        db_plan_id,
                        db_digest_raw,
                        db_user_request,
                        db_status_raw,
                        db_version_raw,
                        db_created_us_raw,
                        db_updated_us_raw,
                    ) = trow
                    db_version = _validate_db_version(db_version_raw)
                    db_created_us = _validate_db_nonneg_int(
                        db_created_us_raw, "created_at_us"
                    )
                    db_updated_us = _validate_db_nonneg_int(
                        db_updated_us_raw, "updated_at_us"
                    )
                    db_digest = _validate_db_digest(db_digest_raw)
                    db_status = _parse_db_task_status(db_status_raw)
                    if type(db_user_request) is not str:
                        raise TaskStoreError(
                            "schema_error",
                            "Stored task user_request is invalid",
                        )
                    if db_version != expected_version:
                        raise TaskStoreError(
                            "version_conflict",
                            "Task was modified concurrently",
                        )
                    if db_status in _TERMINAL_STATUSES:
                        raise TaskStoreError(
                            "invalid_transition",
                            f"Cannot modify terminal task in state {db_status.value}",
                        )
                    if db_plan_id != plan_id:
                        raise TaskStoreError(
                            "plan_immutable",
                            "Task plan_id cannot change after creation",
                        )
                    if safe_request != db_user_request:
                        raise TaskStoreError(
                            "plan_immutable",
                            "Task user_request cannot change after creation",
                        )
                    effective_digest = db_digest
                    if new_digest is not None:
                        if db_digest and not hmac.compare_digest(
                            db_digest.encode("ascii"), new_digest.encode("ascii")
                        ):
                            raise TaskStoreError(
                                "plan_digest_mismatch",
                                "Task plan_digest cannot change once set",
                            )
                        effective_digest = new_digest

                    if task.status is not db_status and task.status not in Task._transitions[db_status]:
                        raise TaskStoreError(
                            "invalid_transition",
                            f"Illegal task transition: {db_status.value} -> {task.status.value}",
                        )

                    # Enforce immutable step topology and legal step transitions.
                    db_steps = self._conn.execute(
                        "SELECT step_index, step_id, tool_name, depends_on_json, "
                        "expected_outcome, status, updated_at_us "
                        "FROM task_steps WHERE task_id = ? ORDER BY step_index ASC",
                        (task_id,),
                    ).fetchall()
                    if len(db_steps) != len(steps):
                        raise TaskStoreError(
                            "plan_immutable",
                            "Task plan steps cannot be added or removed",
                        )
                    step_status_by_id = {step.step_id: step.status for step in steps}
                    for idx, (db_step, step) in enumerate(zip(db_steps, steps)):
                        (
                            db_idx,
                            db_sid,
                            db_tool,
                            db_deps_json,
                            db_expected_outcome,
                            db_s_status_raw,
                            db_s_updated_us_raw,
                        ) = db_step
                        db_deps = _parse_db_deps_json(db_deps_json)
                        _validate_db_nonneg_int(db_s_updated_us_raw, "step updated_at_us")
                        if type(db_expected_outcome) is not str:
                            raise TaskStoreError(
                                "schema_error",
                                "Stored step expected_outcome is invalid",
                            )
                        if (
                            db_idx != idx
                            or db_sid != step.step_id
                            or db_tool != step.tool_name
                            or db_deps != tuple(step.depends_on)
                        ):
                            raise TaskStoreError(
                                "plan_immutable",
                                "Task plan step topology is immutable",
                            )
                        safe_outcome = _sanitize_text(
                            step.expected_outcome, limit=4_096
                        )
                        if safe_outcome != db_expected_outcome:
                            raise TaskStoreError(
                                "plan_immutable",
                                "Task step expected_outcome cannot change after creation",
                            )
                        db_s_status = _parse_db_step_status(db_s_status_raw)
                        is_resume_dep_reset = (
                            db_status is TaskStatus.AWAITING_APPROVAL
                            and task.status is TaskStatus.RUNNING
                            and db_s_status is StepStatus.AWAITING_APPROVAL
                            and step.status is StepStatus.PENDING
                            and any(
                                step_status_by_id[dep]
                                not in {StepStatus.SUCCEEDED, StepStatus.SKIPPED}
                                for dep in step.depends_on
                            )
                        )
                        if (
                            step.status is not db_s_status
                            and step.status not in TaskStep._transitions[db_s_status]
                            and not is_resume_dep_reset
                        ):
                            raise TaskStoreError(
                                "invalid_transition",
                                f"Illegal step transition: {db_s_status.value} -> {step.status.value}",
                            )

                    _validate_task_step_consistency(
                        task.status, steps, task.verification_status
                    )

                    next_updated_us = max(db_created_us, db_updated_us, req_updated_us)
                    cur = self._conn.execute(
                        """
                        UPDATE tasks
                           SET plan_digest = ?,
                               status = ?,
                               version = version + 1,
                               error_code = ?,
                               error_message = ?,
                               verification_status = ?,
                               updated_at_us = ?
                         WHERE task_id = ? AND version = ?
                        """,
                        (
                            effective_digest,
                            task.status.value,
                            task.error_code,
                            safe_err_msg,
                            task.verification_status,
                            next_updated_us,
                            task_id,
                            expected_version,
                        ),
                    )
                    if cur.rowcount != 1:
                        raise TaskStoreError(
                            "version_conflict",
                            "Task was modified concurrently",
                        )

                    for db_step, step in zip(db_steps, steps):
                        db_s_updated_us = db_step[6]
                        s_updated_us = max(
                            db_s_updated_us,
                            _safe_to_epoch_us(step.updated_at, "step.updated_at"),
                        )
                        safe_s_err = (
                            None
                            if step.error_message is None
                            else _sanitize_text(step.error_message, limit=1_024)
                        )
                        self._conn.execute(
                            """
                            UPDATE task_steps
                               SET status = ?,
                                   error_code = ?,
                                   error_message = ?,
                                   verification_status = ?,
                                   updated_at_us = ?
                             WHERE task_id = ? AND step_id = ?
                            """,
                            (
                                step.status.value,
                                step.error_code,
                                safe_s_err,
                                step.verification_status,
                                s_updated_us,
                                task_id,
                                step.step_id,
                            ),
                        )

                    snapshot = self._load_snapshot_locked(task_id)
                    if snapshot is None:
                        raise TaskStoreError(
                            "schema_error",
                            "Failed to reload persisted task snapshot",
                        )
                    self._conn.execute("COMMIT")
                    return snapshot
                except BaseException:
                    self._rollback_quietly()
                    raise
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to save task state",
                ) from None

    def cancel_task(
        self,
        task_id: str,
        *,
        expected_version: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> Optional[TaskSnapshot]:
        """Atomically cancel a non-terminal task and its non-terminal steps."""
        if not _is_valid_ident(task_id):
            raise ValueError("task_id must be a valid identifier")
        if expected_version is not None and (
            not _is_strict_int(expected_version) or expected_version < 1
        ):
            raise ValueError("expected_version must be a positive integer")
        current_time = (
            datetime.now(timezone.utc)
            if now is None
            else _validate_aware_utc(now, "now")
        )
        now_us = _safe_to_epoch_us(current_time, "now")

        with self._db_lock:
            self._ensure_open_locked()
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    row = self._conn.execute(
                        "SELECT status, version, created_at_us, updated_at_us "
                        "FROM tasks WHERE task_id = ?",
                        (task_id,),
                    ).fetchone()
                    if row is None:
                        self._conn.execute("ROLLBACK")
                        return None
                    status_raw, db_version_raw, db_created_us_raw, db_updated_us_raw = row
                    db_version = _validate_db_version(db_version_raw)
                    db_created_us = _validate_db_nonneg_int(
                        db_created_us_raw, "created_at_us"
                    )
                    db_updated_us = _validate_db_nonneg_int(
                        db_updated_us_raw, "updated_at_us"
                    )
                    if expected_version is not None and db_version != expected_version:
                        raise TaskStoreError(
                            "version_conflict",
                            "Task was modified concurrently",
                        )
                    db_status = _parse_db_task_status(status_raw)
                    if db_status in _TERMINAL_STATUSES:
                        raise TaskStoreError(
                            "invalid_transition",
                            f"Cannot cancel terminal task in state {db_status.value}",
                        )
                    next_updated_us = max(db_created_us, db_updated_us, now_us)
                    cur = self._conn.execute(
                        """
                        UPDATE tasks
                           SET status = ?,
                               version = version + 1,
                               verification_status = CASE
                                   WHEN status = ? THEN 'cancelled'
                                   ELSE verification_status
                               END,
                               updated_at_us = ?
                         WHERE task_id = ? AND version = ?
                        """,
                        (
                            TaskStatus.CANCELLED.value,
                            TaskStatus.VERIFYING.value,
                            next_updated_us,
                            task_id,
                            db_version,
                        ),
                    )
                    if cur.rowcount != 1:
                        raise TaskStoreError(
                            "version_conflict",
                            "Task was modified concurrently",
                        )
                    self._conn.execute(
                        """
                        UPDATE task_steps
                           SET status = ?,
                               verification_status = CASE
                                   WHEN verification_status IN ('pending', 'verified') THEN 'cancelled'
                                   ELSE verification_status
                               END,
                               updated_at_us = CASE
                                   WHEN updated_at_us > ? THEN updated_at_us
                                   ELSE ?
                               END
                         WHERE task_id = ?
                           AND status IN ('pending', 'running', 'awaiting_approval')
                        """,
                        (StepStatus.CANCELLED.value, now_us, now_us, task_id),
                    )
                    # Also align previously pending/verified steps on a cancelled VERIFYING task.
                    if db_status is TaskStatus.VERIFYING:
                        self._conn.execute(
                            """
                            UPDATE task_steps
                               SET verification_status = 'cancelled',
                                   updated_at_us = CASE
                                       WHEN updated_at_us > ? THEN updated_at_us
                                       ELSE ?
                                   END
                             WHERE task_id = ?
                               AND (verification_status IS NULL OR verification_status IN ('pending', 'verified'))
                            """,
                            (now_us, now_us, task_id),
                        )
                    else:
                        self._conn.execute(
                            """
                            UPDATE task_steps
                               SET verification_status = 'cancelled',
                                   updated_at_us = CASE
                                       WHEN updated_at_us > ? THEN updated_at_us
                                       ELSE ?
                                   END
                             WHERE task_id = ?
                               AND verification_status = 'verified'
                            """,
                            (now_us, now_us, task_id),
                        )
                    snapshot = self._load_snapshot_locked(task_id)
                    if snapshot is None:
                        raise TaskStoreError(
                            "schema_error",
                            "Failed to reload persisted task snapshot",
                        )
                    self._conn.execute("COMMIT")
                    return snapshot
                except BaseException:
                    self._rollback_quietly()
                    raise
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to cancel task",
                ) from None

    def recover_interrupted(self, *, now: Optional[datetime] = None) -> int:
        """Mark interrupted ``PLANNING``/``RUNNING``/``VERIFYING`` tasks as ``FAILED``.

        Never auto-reexecutes because side effects may already have occurred.
        Preserves ``QUEUED``, ``AWAITING_APPROVAL``, and terminal tasks.
        """
        current_time = (
            datetime.now(timezone.utc)
            if now is None
            else _validate_aware_utc(now, "now")
        )
        now_us = _safe_to_epoch_us(current_time, "now")

        with self._db_lock:
            self._ensure_open_locked()
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    rows = self._conn.execute(
                        "SELECT task_id, status, created_at_us, updated_at_us "
                        "FROM tasks WHERE status IN (?, ?, ?)",
                        _INTERRUPTED_STATUSES,
                    ).fetchall()
                    for tid, status_raw, created_us_raw, updated_us_raw in rows:
                        created_us = _validate_db_nonneg_int(
                            created_us_raw, "created_at_us"
                        )
                        updated_us = _validate_db_nonneg_int(
                            updated_us_raw, "updated_at_us"
                        )
                        next_updated_us = max(created_us, updated_us, now_us)
                        new_ver_status = (
                            "failed"
                            if status_raw == TaskStatus.VERIFYING.value
                            else None
                        )
                        self._conn.execute(
                            """
                            UPDATE tasks
                               SET status = ?,
                                   version = version + 1,
                                   error_code = 'interrupted_on_restart',
                                   error_message = 'Task was interrupted by restart and will not auto-reexecute',
                                   verification_status = COALESCE(?, verification_status),
                                   updated_at_us = ?
                             WHERE task_id = ?
                            """,
                            (
                                TaskStatus.FAILED.value,
                                new_ver_status,
                                next_updated_us,
                                tid,
                            ),
                        )
                        self._conn.execute(
                            """
                            UPDATE task_steps
                               SET status = ?,
                                   error_code = 'interrupted_on_restart',
                                   error_message = 'Step was interrupted by restart and will not auto-reexecute',
                                   verification_status = 'failed',
                                   updated_at_us = CASE
                                       WHEN updated_at_us > ? THEN updated_at_us
                                       ELSE ?
                                   END
                             WHERE task_id = ?
                               AND status IN ('running', 'awaiting_approval')
                            """,
                            (StepStatus.FAILED.value, now_us, now_us, tid),
                        )
                        self._conn.execute(
                            """
                            UPDATE task_steps
                               SET status = ?,
                                   error_code = 'interrupted_on_restart',
                                   error_message = 'Not executed because task was interrupted by restart',
                                   updated_at_us = CASE
                                       WHEN updated_at_us > ? THEN updated_at_us
                                       ELSE ?
                                   END
                             WHERE task_id = ? AND status = 'pending'
                            """,
                            (StepStatus.SKIPPED.value, now_us, now_us, tid),
                        )
                        if status_raw == TaskStatus.VERIFYING.value:
                            self._conn.execute(
                                """
                                UPDATE task_steps
                                   SET verification_status = 'failed',
                                       updated_at_us = CASE
                                           WHEN updated_at_us > ? THEN updated_at_us
                                           ELSE ?
                                       END
                                 WHERE task_id = ? AND verification_status IN ('pending', 'verified')
                                """,
                                (now_us, now_us, tid),
                            )
                    self._conn.execute("COMMIT")
                    return len(rows)
                except BaseException:
                    self._rollback_quietly()
                    raise
            except TaskStoreError:
                raise
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to recover interrupted tasks",
                ) from None

    def count_tasks(self) -> int:
        with self._db_lock:
            self._ensure_open_locked()
            try:
                return int(
                    self._conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
                )
            except sqlite3.Error:
                raise TaskStoreError(
                    "task_store_error",
                    "Failed to count tasks",
                ) from None

    def close(self) -> None:
        with self._db_lock:
            if not self._closed:
                self._closed = True
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass

    def __enter__(self) -> "SQLiteTaskStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_MAX_TASKS",
    "DEFAULT_TASKS_DB_FILENAME",
    "MAX_LIST_LIMIT",
    "MAX_TASKS_LIMIT",
    "SQLiteTaskStore",
    "TASKS_SCHEMA_VERSION",
    "TaskStoreError",
]
