"""Fail-closed runtime loader and lifecycle wrapper for task approvals.

Design invariants:
- Explicit key provisioning only: never auto-generates signing keys.
- Accepts either an owner-only keyfile (``0o400``/``0o600``, no symlinks,
  regular file owned by the current effective UID, opened non-blocking with
  ``O_NOFOLLOW``) OR an explicitly named environment variable — never both,
  never raw secrets in ``config.toml``.
- Rejects ambiguous encodings (short hex decoded as base64, malformed
  ``hex:``/``base64:`` prefixes falling back to raw bytes, UTF-8 BOM, internal
  newlines/control chars, and trivial low-entropy keys).
- Enforces key bounds: decoded length >= 32 bytes, raw input <= 4096 bytes.
- Rejects ``:memory:`` and relative paths for the persistent approval store.
- Never logs secrets or leaks key bytes, keyfile paths, env values, or DB
  paths in exception messages, ``repr()``, ``__cause__``, or ``__context__``.
- Closes ``SQLiteTaskApprovalStore`` automatically on any failure (including
  ``BaseException``) and provides an idempotent, thread-safe ``close()``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import os
import re
import secrets
import stat
import threading
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from openjarvis.tasks.approval import (
    DEFAULT_MAX_CLOCK_SKEW_SECONDS,
    MAX_AGENT_ID_CHARS,
    MAX_APPROVAL_ID_CHARS,
    MAX_APPROVAL_TTL_SECONDS,
    MAX_APPROVER_ID_CHARS,
    MIN_SIGNING_KEY_BYTES,
    ApprovalRecord,
    _has_control_chars,
    _is_strict_int,
    _validate_aware_utc,
    _validate_identifier,
    _validate_signing_key,
    sign_approval_record,
)
from openjarvis.tasks.approval_store import (
    PersistentHMACApprovalVerifier,
    SQLiteTaskApprovalStore,
)

MAX_KEY_INPUT_BYTES = 4_096

_ENV_VAR_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_B64_CHARS_RE = re.compile(r"^[A-Za-z0-9+/]+=*$")
_SAFE_CODE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_HEX_PREFIX = "hex:"
_B64_PREFIX = "base64:"
_UTF8_BOM = b"\xef\xbb\xbf"
_MIN_UNIQUE_KEY_BYTES = 4


class TaskApprovalRuntimeError(RuntimeError):
    """Sanitized startup/configuration error for the task approval runtime."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code if _SAFE_CODE.fullmatch(code) else "approval_runtime_error"
        super().__init__(message[:512])


def _runtime_error(code: str, message: str) -> TaskApprovalRuntimeError:
    err = TaskApprovalRuntimeError(code, message)
    err.__cause__ = None
    err.__context__ = None
    return err


def _validate_decoded_key(key: bytes) -> bytes:
    if len(key) < MIN_SIGNING_KEY_BYTES:
        raise _runtime_error(
            "invalid_key",
            f"Signing key must decode to at least {MIN_SIGNING_KEY_BYTES} bytes",
        )
    if len(key) > MAX_KEY_INPUT_BYTES:
        raise _runtime_error(
            "invalid_key",
            f"Signing key exceeds maximum size ({MAX_KEY_INPUT_BYTES} bytes)",
        )
    if len(set(key)) < _MIN_UNIQUE_KEY_BYTES:
        raise _runtime_error(
            "invalid_key",
            "Signing key has insufficient byte diversity",
        )
    return key


def _decode_text_key(text: str) -> bytes:
    if not text or _has_control_chars(text):
        raise _runtime_error(
            "invalid_key",
            "Signing key text must be non-empty without control characters",
        )
    if text.startswith(_HEX_PREFIX):
        body = text[len(_HEX_PREFIX):]
        if not body or len(body) % 2 != 0 or not _HEX_RE.fullmatch(body):
            raise _runtime_error("invalid_key", "Signing key hex encoding is invalid")
        return _validate_decoded_key(bytes.fromhex(body))
    if text.startswith(_B64_PREFIX):
        body = text[len(_B64_PREFIX):]
        if not body or len(body) % 4 != 0 or not _B64_CHARS_RE.fullmatch(body):
            raise _runtime_error("invalid_key", "Signing key base64 encoding is invalid")
        try:
            decoded = base64.b64decode(body.encode("ascii"), validate=True)
        except (binascii.Error, UnicodeEncodeError, ValueError):
            raise _runtime_error(
                "invalid_key", "Signing key base64 encoding is invalid"
            ) from None
        return _validate_decoded_key(decoded)

    # Pure hex strings must NEVER fall through to base64 decoding.
    if _HEX_RE.fullmatch(text):
        if len(text) < MIN_SIGNING_KEY_BYTES * 2 or len(text) % 2 != 0:
            raise _runtime_error(
                "invalid_key",
                "Unprefixed hex signing key must be even-length and at least 64 hex chars",
            )
        return _validate_decoded_key(bytes.fromhex(text))

    if len(text) % 4 == 0 and _B64_CHARS_RE.fullmatch(text):
        try:
            decoded = base64.b64decode(text.encode("ascii"), validate=True)
        except (binascii.Error, UnicodeEncodeError, ValueError):
            raise _runtime_error(
                "invalid_key", "Signing key base64 encoding is invalid"
            ) from None
        return _validate_decoded_key(decoded)

    raise _runtime_error(
        "invalid_key",
        "Signing key must be valid hex or base64 encoding of at least 32 bytes",
    )


def _decode_env_key(raw_value: str) -> bytes:
    if type(raw_value) is not str or not raw_value:
        raise _runtime_error("missing_key", "Signing key environment variable is empty")
    if _has_control_chars(raw_value):
        raise _runtime_error(
            "invalid_key",
            "Signing key environment variable contains disallowed characters",
        )
    try:
        encoded = raw_value.encode("utf-8")
    except UnicodeEncodeError:
        raise _runtime_error("invalid_key", "Signing key encoding is invalid") from None
    if len(encoded) > MAX_KEY_INPUT_BYTES:
        raise _runtime_error(
            "invalid_key",
            f"Signing key input exceeds maximum size ({MAX_KEY_INPUT_BYTES} bytes)",
        )
    stripped = raw_value.strip()
    if not stripped:
        raise _runtime_error("missing_key", "Signing key environment variable is empty")
    return _decode_text_key(stripped)


def _decode_file_key(raw_bytes: bytes) -> bytes:
    if not raw_bytes:
        raise _runtime_error("invalid_key", "Signing key file is empty")
    if len(raw_bytes) > MAX_KEY_INPUT_BYTES:
        raise _runtime_error(
            "invalid_key",
            f"Signing key file exceeds maximum size ({MAX_KEY_INPUT_BYTES} bytes)",
        )
    if raw_bytes.startswith(_UTF8_BOM):
        raise _runtime_error(
            "invalid_key",
            "Signing key file must not start with a UTF-8 BOM",
        )
    if raw_bytes.startswith((b"hex:", b"base64:")):
        try:
            prefixed_text = raw_bytes.decode("ascii")
        except UnicodeDecodeError:
            raise _runtime_error(
                "invalid_key",
                "Prefixed signing key file contains non-ASCII bytes",
            ) from None
        if prefixed_text.endswith("\r\n"):
            prefixed_text = prefixed_text[:-2]
        elif prefixed_text.endswith("\n"):
            prefixed_text = prefixed_text[:-1]
        return _decode_text_key(prefixed_text)
    try:
        ascii_text = raw_bytes.decode("ascii")
    except UnicodeDecodeError:
        # Raw binary keyfile.
        return _validate_decoded_key(raw_bytes)

    # Pure ASCII keyfiles are interpreted strictly as encoded keys so malformed
    # trailing comments or short hex never silently fall back to raw ASCII bytes.
    if ascii_text.endswith("\r\n"):
        trimmed = ascii_text[:-2]
    elif ascii_text.endswith("\n"):
        trimmed = ascii_text[:-1]
    else:
        trimmed = ascii_text
    return _decode_text_key(trimmed)


def _reject_symlink_chain(path: Path) -> None:
    current = path if path.is_absolute() else (Path.cwd() / path)
    for candidate in (current, *current.parents):
        if candidate.is_symlink():
            raise _runtime_error(
                "invalid_key_path",
                "Signing key path must not traverse symlinks",
            )


def _load_key_from_file(key_path: str) -> bytes:
    if (
        not key_path.strip()
        or key_path != key_path.strip()
        or "\x00" in key_path
        or _has_control_chars(key_path)
    ):
        raise _runtime_error("invalid_key_path", "Signing key path is invalid")
    raw_path = Path(key_path).expanduser()
    if not raw_path.is_absolute():
        raise _runtime_error(
            "invalid_key_path", "Signing key path must be absolute"
        )
    if not raw_path.name or raw_path.name in {".", ".."}:
        raise _runtime_error(
            "invalid_key_path", "Signing key path must refer to a regular file"
        )
    _reject_symlink_chain(raw_path)

    open_flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        open_flags |= os.O_NONBLOCK
    try:
        fd = os.open(str(raw_path), open_flags)
    except OSError:
        raise _runtime_error(
            "invalid_key_path",
            "Failed to open signing key file",
        ) from None

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _runtime_error(
                "invalid_key_path",
                "Signing key path must refer to a regular file",
            )
        owner_uid = os.geteuid() if hasattr(os, "geteuid") else (os.getuid() if hasattr(os, "getuid") else None)
        if owner_uid is not None and st.st_uid != owner_uid:
            raise _runtime_error(
                "insecure_key_permissions",
                "Signing key file must be owned by the current user",
            )
        # Require strictly owner-only non-executable, non-special mode (e.g. 0400/0600).
        if (st.st_mode & 0o7177) != 0:
            raise _runtime_error(
                "insecure_key_permissions",
                "Signing key file permissions must be owner-only (e.g. 0600 or 0400)",
            )
        if st.st_size <= 0:
            raise _runtime_error("invalid_key", "Signing key file is empty")
        if st.st_size > MAX_KEY_INPUT_BYTES:
            raise _runtime_error(
                "invalid_key",
                f"Signing key file exceeds maximum size ({MAX_KEY_INPUT_BYTES} bytes)",
            )

        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, MAX_KEY_INPUT_BYTES + 1 - total)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_KEY_INPUT_BYTES:
                raise _runtime_error(
                    "invalid_key",
                    f"Signing key file exceeds maximum size ({MAX_KEY_INPUT_BYTES} bytes)",
                )
    except TaskApprovalRuntimeError:
        raise
    except OSError:
        raise _runtime_error(
            "invalid_key_path",
            "Failed to read signing key file",
        ) from None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    return _decode_file_key(b"".join(chunks))


def _load_key_from_env(env_var: str) -> bytes:
    if not _ENV_VAR_NAME.fullmatch(env_var):
        raise _runtime_error(
            "invalid_key_env",
            "Signing key environment variable name is invalid",
        )
    value = os.environ.get(env_var)
    if value is None:
        raise _runtime_error(
            "missing_key",
            "Configured signing key environment variable is not set",
        )
    return _decode_env_key(value)


def load_task_approval_key(
    *,
    key_path: str = "",
    key_env_var: str = "",
) -> bytes:
    """Load an explicitly provisioned HMAC signing key (never generates one)."""
    if type(key_path) is not str or type(key_env_var) is not str:
        raise _runtime_error(
            "invalid_key_config",
            "Signing key source settings must be strings",
        )
    has_file = bool(key_path)
    has_env = bool(key_env_var)
    if has_file and has_env:
        raise _runtime_error(
            "invalid_key_config",
            "Specify either key_path or key_env_var, not both",
        )
    if not has_file and not has_env:
        raise _runtime_error(
            "missing_key",
            "Explicit signing key configuration (key_path or key_env_var) is required",
        )
    if has_file:
        return _load_key_from_file(key_path)
    return _load_key_from_env(key_env_var)


class TaskApprovalRuntime:
    """Owns a ``SQLiteTaskApprovalStore`` and ``PersistentHMACApprovalVerifier``.

    When initialized with ``signing_key`` and ``trusted_approvers``, also
    supports backend-only signing of explicit user approvals without ever
    exposing the signing key material. The key buffer is zeroed on ``close()``.
    """

    def __init__(
        self,
        *,
        store: SQLiteTaskApprovalStore,
        verifier: PersistentHMACApprovalVerifier,
        signing_key: Optional[bytes] = None,
        trusted_approvers: Optional[Iterable[str]] = None,
        max_ttl_seconds: int = MAX_APPROVAL_TTL_SECONDS,
    ) -> None:
        if not isinstance(store, SQLiteTaskApprovalStore):
            raise TypeError("store must be a SQLiteTaskApprovalStore instance")
        if not isinstance(verifier, PersistentHMACApprovalVerifier):
            raise TypeError("verifier must be a PersistentHMACApprovalVerifier instance")
        if not _is_strict_int(max_ttl_seconds) or not (
            1 <= max_ttl_seconds <= MAX_APPROVAL_TTL_SECONDS
        ):
            raise ValueError(
                f"max_ttl_seconds must be an integer in 1..{MAX_APPROVAL_TTL_SECONDS}"
            )
        key_buf: Optional[bytearray] = None
        approvers: frozenset[str] = frozenset()
        if signing_key is not None:
            key_buf = bytearray(_validate_signing_key(signing_key))
            if trusted_approvers is None or isinstance(
                trusted_approvers, (str, bytes, bytearray)
            ):
                raise ValueError(
                    "trusted_approvers must be provided when signing_key is configured"
                )
            approvers = frozenset(
                _validate_identifier(a, "approver_id", max_len=MAX_APPROVER_ID_CHARS)
                for a in trusted_approvers
            )
            if not approvers:
                raise ValueError("trusted_approvers must not be empty")
        elif trusted_approvers is not None:
            if isinstance(trusted_approvers, (str, bytes, bytearray)):
                raise TypeError("trusted_approvers must be an iterable of approver IDs")
            approvers = frozenset(
                _validate_identifier(a, "approver_id", max_len=MAX_APPROVER_ID_CHARS)
                for a in trusted_approvers
            )

        self._store = store
        self.verifier = verifier
        self._signing_key_buf = key_buf
        self._trusted_approvers = approvers
        self._max_ttl_seconds = max_ttl_seconds
        self._lock = threading.Lock()
        self._closed = False

    def __repr__(self) -> str:
        return f"{type(self).__name__}(closed={self._closed})"

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def is_trusted_approver(self, approver_id: str) -> bool:
        """Return ``True`` if *approver_id* is a valid configured trusted approver."""
        try:
            clean = _validate_identifier(
                approver_id, "approver_id", max_len=MAX_APPROVER_ID_CHARS
            )
        except ValueError:
            return False
        encoded = clean.encode("utf-8")
        return any(
            hmac.compare_digest(encoded, candidate.encode("utf-8"))
            for candidate in self._trusted_approvers
        )

    def issue_approval(
        self,
        *,
        task_id: str,
        plan_digest: str,
        agent_id: str,
        approver_id: str,
        expires_at: datetime,
        now: Optional[datetime] = None,
    ) -> ApprovalRecord:
        """Sign and persist a pending approval record strictly inside the backend."""
        clean_task_id = _validate_identifier(task_id, "task_id", max_len=128)
        clean_agent_id = _validate_identifier(
            agent_id, "agent_id", max_len=MAX_AGENT_ID_CHARS
        )
        clean_approver_id = _validate_identifier(
            approver_id, "approver_id", max_len=MAX_APPROVER_ID_CHARS
        )
        if not self.is_trusted_approver(clean_approver_id):
            raise _runtime_error(
                "untrusted_approver",
                "Authenticated user is not a trusted approver",
            )
        real_now = datetime.now(timezone.utc)
        issued_at = (
            real_now
            if now is None
            else max(real_now, _validate_aware_utc(now, "now"))
        )
        utc_expires = _validate_aware_utc(expires_at, "expires_at")
        max_expires = issued_at + timedelta(seconds=self._max_ttl_seconds)
        effective_expires = min(utc_expires, max_expires)
        if effective_expires <= issued_at:
            raise _runtime_error(
                "expired",
                "Approval request has expired before signing",
            )

        suffix = secrets.token_hex(6)
        candidate_id = f"apr_{clean_task_id}_{suffix}"
        if len(candidate_id) <= MAX_APPROVAL_ID_CHARS:
            approval_id = candidate_id
        else:
            task_hash = hashlib.sha256(clean_task_id.encode("utf-8")).hexdigest()[:24]
            approval_id = f"apr_{task_hash}_{secrets.token_hex(8)}"

        nonce = secrets.token_urlsafe(24)

        with self._lock:
            if self._closed or self._signing_key_buf is None:
                raise _runtime_error(
                    "signing_unavailable",
                    "Task approval signing runtime is closed or unavailable",
                )
            key_bytes = bytes(self._signing_key_buf)

        record = sign_approval_record(
            signing_key=key_bytes,
            approval_id=approval_id,
            plan_digest=plan_digest,
            agent_id=clean_agent_id,
            approver_id=clean_approver_id,
            issued_at=issued_at,
            expires_at=effective_expires,
            nonce=nonce,
        )
        self._store.record_pending(record, now=issued_at)
        return record

    def revoke_approval(self, record: ApprovalRecord) -> bool:
        """Best-effort revoke an unconsumed approval record; no-op if consumed."""
        with self._lock:
            if self._closed:
                return False
        return self._store.revoke(record.nonce, approval_id=record.approval_id)

    def close(self) -> None:
        """Zero signing key material and idempotently close the approval store."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._signing_key_buf is not None:
                for idx in range(len(self._signing_key_buf)):
                    self._signing_key_buf[idx] = 0
                self._signing_key_buf = None
            self._store.close()

    def __enter__(self) -> "TaskApprovalRuntime":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def build_task_approval_runtime(config: Any) -> TaskApprovalRuntime:
    """Validate *config*, load the signing key, and initialize persistent runtime."""
    enabled = getattr(config, "enabled", None)
    if type(enabled) is not bool:
        raise _runtime_error(
            "invalid_config",
            "Task approval enabled setting must be a boolean",
        )
    if not enabled:
        raise _runtime_error(
            "disabled",
            "Task approval runtime is disabled by configuration",
        )

    db_path = getattr(config, "db_path", None)
    if (
        type(db_path) is not str
        or not db_path.strip()
        or db_path != db_path.strip()
        or "\x00" in db_path
        or _has_control_chars(db_path)
    ):
        raise _runtime_error(
            "invalid_db_path",
            "Task approval database path must be a valid non-blank string",
        )
    if db_path == ":memory:":
        raise _runtime_error(
            "invalid_db_path",
            "Task approval runtime requires a persistent file database path",
        )
    expanded_db_path = Path(db_path).expanduser()
    if not expanded_db_path.is_absolute():
        raise _runtime_error(
            "invalid_db_path",
            "Task approval database path must be absolute",
        )

    key_path = getattr(config, "key_path", "")
    key_env_var = getattr(config, "key_env_var", "")
    raw_approvers = getattr(config, "trusted_approvers", None)
    if not isinstance(raw_approvers, (list, tuple)) or not raw_approvers:
        raise _runtime_error(
            "invalid_approvers",
            "Task approval requires a non-empty list of trusted_approvers",
        )
    try:
        trusted_approvers = tuple(
            _validate_identifier(a, "approver_id", max_len=MAX_APPROVER_ID_CHARS)
            for a in raw_approvers
        )
    except ValueError:
        raise _runtime_error(
            "invalid_approvers",
            "Task approval trusted_approvers contains an invalid identifier",
        ) from None

    require_persisted = getattr(config, "require_persisted", False)
    if type(require_persisted) is not bool:
        raise _runtime_error(
            "invalid_config",
            "Task approval require_persisted setting must be a boolean",
        )
    max_clock_skew = getattr(
        config, "max_clock_skew_seconds", DEFAULT_MAX_CLOCK_SKEW_SECONDS
    )
    max_ttl = getattr(config, "max_ttl_seconds", MAX_APPROVAL_TTL_SECONDS)
    if not _is_strict_int(max_clock_skew) or not _is_strict_int(max_ttl):
        raise _runtime_error(
            "invalid_config",
            "Task approval clock skew and TTL limits must be integers",
        )

    signing_key = load_task_approval_key(
        key_path=key_path,
        key_env_var=key_env_var,
    )

    store: Optional[SQLiteTaskApprovalStore] = None
    try:
        store = SQLiteTaskApprovalStore(db_path=expanded_db_path)
        verifier = PersistentHMACApprovalVerifier(
            signing_key=signing_key,
            trusted_approvers=trusted_approvers,
            store=store,
            max_clock_skew_seconds=max_clock_skew,
            max_ttl_seconds=max_ttl,
            require_persisted=require_persisted,
        )
        return TaskApprovalRuntime(
            store=store,
            verifier=verifier,
            signing_key=signing_key,
            trusted_approvers=trusted_approvers,
            max_ttl_seconds=max_ttl,
        )
    except TaskApprovalRuntimeError:
        if store is not None:
            store.close()
        raise
    except BaseException as exc:
        if store is not None:
            store.close()
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise _runtime_error(
            "approval_runtime_error",
            "Failed to initialize task approval runtime",
        ) from None


__all__ = [
    "MAX_KEY_INPUT_BYTES",
    "TaskApprovalRuntime",
    "TaskApprovalRuntimeError",
    "build_task_approval_runtime",
    "load_task_approval_key",
]
