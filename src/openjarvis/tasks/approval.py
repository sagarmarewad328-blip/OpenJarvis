"""Trusted, cryptographically bound approval records and HMAC verifier.

Approval proves explicit consent bound to a specific ``(plan_digest, agent_id,
approver_id, issued_at, expires_at, nonce)``. A ``plan_digest`` alone is only
an integrity fingerprint and never authorizes execution.

Limitations:
- ``HMACApprovalVerifier`` stores consumed nonces in memory for single-process
  replay protection. Multi-worker or restart-safe replay protection requires a
  persistent atomic store.
- Callers are responsible for secure signing-key generation, custody, and
  rotation, and for ensuring ``trusted_approvers`` contains authenticated human
  identities.
"""

from __future__ import annotations

import hashlib
import heapq
import hmac
import json
import re
import threading
import unicodedata
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MIN_SIGNING_KEY_BYTES = 32
MAX_APPROVAL_ID_CHARS = 128
MAX_AGENT_ID_CHARS = 256
MAX_APPROVER_ID_CHARS = 128
MAX_NONCE_CHARS = 128
MIN_NONCE_CHARS = 16
MAX_APPROVAL_TTL_SECONDS = 86_400
DEFAULT_MAX_CLOCK_SKEW_SECONDS = 60
MAX_CLOCK_SKEW_SECONDS = 300
MAX_CONSUMED_NONCES = 10_000

_DOMAIN_SEPARATOR = b"openjarvis-task-approval:v1\n"
_MISSING = object()
_SAFE_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_SAFE_SIGNATURE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NONCE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
_SAFE_CODE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_DISALLOWED_UNICODE_CATEGORIES = frozenset({"Cc", "Cf", "Cs"})


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _has_control_chars(value: str) -> bool:
    return any(
        unicodedata.category(ch) in _DISALLOWED_UNICODE_CATEGORIES for ch in value
    )


def _validate_identifier(value: Any, label: str, *, max_len: int) -> str:
    if (
        type(value) is not str
        or not value.strip()
        or value != value.strip()
        or len(value) > max_len
        or _has_control_chars(value)
    ):
        raise ValueError(
            f"{label} must be a non-blank, unpadded printable string (max {max_len} chars)"
        )
    return value


def _validate_aware_utc(value: Any, label: str) -> datetime:
    if type(value) is not datetime:
        raise ValueError(f"{label} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    utc = value.astimezone(timezone.utc)
    return datetime(
        utc.year,
        utc.month,
        utc.day,
        utc.hour,
        utc.minute,
        utc.second,
        utc.microsecond,
        tzinfo=timezone.utc,
    )


def _validate_signing_key(signing_key: Any) -> bytes:
    if type(signing_key) not in (bytes, bytearray):
        raise TypeError("signing_key must be bytes or bytearray")
    key_bytes = bytes(signing_key)
    if len(key_bytes) < MIN_SIGNING_KEY_BYTES:
        raise ValueError(
            f"signing_key must be at least {MIN_SIGNING_KEY_BYTES} bytes"
        )
    return key_bytes


def _canonical_approval_bytes(
    *,
    version: str,
    approval_id: str,
    plan_digest: str,
    agent_id: str,
    approver_id: str,
    issued_at: datetime,
    expires_at: datetime,
    nonce: str,
) -> bytes:
    payload = {
        "version": version,
        "approval_id": approval_id,
        "plan_digest": plan_digest,
        "agent_id": agent_id,
        "approver_id": approver_id,
        "issued_at": issued_at.astimezone(timezone.utc).isoformat(),
        "expires_at": expires_at.astimezone(timezone.utc).isoformat(),
        "nonce": nonce,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return _DOMAIN_SEPARATOR + encoded


def _compute_hmac_hex(key: bytes, data: bytes) -> str:
    return hmac.new(key, data, hashlib.sha256).hexdigest()


class ApprovalRecord(BaseModel):
    """Frozen, strictly validated approval bound to a specific task plan."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    version: Literal["v1"] = "v1"
    approval_id: str = Field(min_length=1, max_length=MAX_APPROVAL_ID_CHARS)
    plan_digest: str
    agent_id: str = Field(min_length=1, max_length=MAX_AGENT_ID_CHARS)
    approver_id: str = Field(min_length=1, max_length=MAX_APPROVER_ID_CHARS)
    issued_at: datetime = Field(strict=True)
    expires_at: datetime = Field(strict=True)
    nonce: str = Field(min_length=MIN_NONCE_CHARS, max_length=MAX_NONCE_CHARS)
    signature: str = Field(repr=False)

    @field_validator("approval_id", mode="before")
    @classmethod
    def check_approval_id(cls, value: Any) -> str:
        return _validate_identifier(value, "approval_id", max_len=MAX_APPROVAL_ID_CHARS)

    @field_validator("agent_id", mode="before")
    @classmethod
    def check_agent_id(cls, value: Any) -> str:
        return _validate_identifier(value, "agent_id", max_len=MAX_AGENT_ID_CHARS)

    @field_validator("approver_id", mode="before")
    @classmethod
    def check_approver_id(cls, value: Any) -> str:
        return _validate_identifier(value, "approver_id", max_len=MAX_APPROVER_ID_CHARS)

    @field_validator("plan_digest", mode="before")
    @classmethod
    def check_plan_digest(cls, value: Any) -> str:
        if type(value) is not str or not _SAFE_DIGEST.fullmatch(value):
            raise ValueError("plan_digest must be a 64-char lowercase SHA-256 hex")
        return value

    @field_validator("nonce", mode="before")
    @classmethod
    def check_nonce(cls, value: Any) -> str:
        if type(value) is not str or not _SAFE_NONCE.fullmatch(value):
            raise ValueError(
                "nonce must be 16-128 URL-safe characters ([A-Za-z0-9_-])"
            )
        return value

    @field_validator("signature", mode="before")
    @classmethod
    def check_signature(cls, value: Any) -> str:
        if type(value) is not str or not _SAFE_SIGNATURE.fullmatch(value):
            raise ValueError("signature must be a 64-char lowercase hex digest")
        return value

    @field_validator("issued_at", "expires_at", mode="before")
    @classmethod
    def check_timestamps(cls, value: Any, info: Any) -> datetime:
        return _validate_aware_utc(value, str(info.field_name))

    @model_validator(mode="after")
    def check_time_window(self) -> "ApprovalRecord":
        if self.expires_at <= self.issued_at:
            raise ValueError("expires_at must be strictly after issued_at")
        if (self.expires_at - self.issued_at) > timedelta(
            seconds=MAX_APPROVAL_TTL_SECONDS
        ):
            raise ValueError(
                f"approval lifetime exceeds maximum ({MAX_APPROVAL_TTL_SECONDS}s)"
            )
        return self

    def canonical_bytes(self) -> bytes:
        return _canonical_approval_bytes(
            version=self.version,
            approval_id=self.approval_id,
            plan_digest=self.plan_digest,
            agent_id=self.agent_id,
            approver_id=self.approver_id,
            issued_at=self.issued_at,
            expires_at=self.expires_at,
            nonce=self.nonce,
        )


class ApprovalVerificationResult(BaseModel):
    """Immutable outcome of verifying an :class:`ApprovalRecord`."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    approved: bool = Field(strict=True)
    code: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=512)
    approval_id: Optional[str] = None
    plan_digest: Optional[str] = None
    agent_id: Optional[str] = None
    approver_id: Optional[str] = None
    expires_at: Optional[datetime] = None

    @field_validator("code")
    @classmethod
    def check_code(cls, value: str) -> str:
        if not _SAFE_CODE.fullmatch(value):
            raise ValueError("verification code must be a safe identifier")
        return value

    @model_validator(mode="after")
    def check_consistency(self) -> "ApprovalVerificationResult":
        if self.approved:
            if self.code != "approved":
                raise ValueError("approved result must have code 'approved'")
            if any(
                field is None
                for field in (
                    self.approval_id,
                    self.plan_digest,
                    self.agent_id,
                    self.approver_id,
                    self.expires_at,
                )
            ):
                raise ValueError("approved result must include bound metadata")
        elif self.code == "approved":
            raise ValueError("rejected result cannot have code 'approved'")
        return self


@runtime_checkable
class ApprovalVerifier(Protocol):
    """Protocol for trusted approval verifiers."""

    def verify(
        self,
        record: ApprovalRecord,
        *,
        expected_plan_digest: str,
        expected_agent_id: str,
        now: Optional[datetime] = None,
    ) -> ApprovalVerificationResult:
        """Verify *record* against exact plan digest, agent ID, and current time."""


def sign_approval_record(
    *,
    signing_key: bytes,
    approval_id: str,
    plan_digest: str,
    agent_id: str,
    approver_id: str,
    issued_at: datetime,
    expires_at: datetime,
    nonce: str,
) -> ApprovalRecord:
    """Validate inputs first, then construct and HMAC-SHA256-sign an approval."""
    key = _validate_signing_key(signing_key)
    clean_approval_id = _validate_identifier(
        approval_id, "approval_id", max_len=MAX_APPROVAL_ID_CHARS
    )
    clean_agent_id = _validate_identifier(
        agent_id, "agent_id", max_len=MAX_AGENT_ID_CHARS
    )
    clean_approver_id = _validate_identifier(
        approver_id, "approver_id", max_len=MAX_APPROVER_ID_CHARS
    )
    if type(plan_digest) is not str or not _SAFE_DIGEST.fullmatch(plan_digest):
        raise ValueError("plan_digest must be a 64-char lowercase SHA-256 hex")
    if type(nonce) is not str or not _SAFE_NONCE.fullmatch(nonce):
        raise ValueError("nonce must be 16-128 URL-safe characters ([A-Za-z0-9_-])")
    utc_issued = _validate_aware_utc(issued_at, "issued_at")
    utc_expires = _validate_aware_utc(expires_at, "expires_at")
    if utc_expires <= utc_issued:
        raise ValueError("expires_at must be strictly after issued_at")
    if (utc_expires - utc_issued) > timedelta(seconds=MAX_APPROVAL_TTL_SECONDS):
        raise ValueError(
            f"approval lifetime exceeds maximum ({MAX_APPROVAL_TTL_SECONDS}s)"
        )

    canonical = _canonical_approval_bytes(
        version="v1",
        approval_id=clean_approval_id,
        plan_digest=plan_digest,
        agent_id=clean_agent_id,
        approver_id=clean_approver_id,
        issued_at=utc_issued,
        expires_at=utc_expires,
        nonce=nonce,
    )
    signature = _compute_hmac_hex(key, canonical)
    return ApprovalRecord(
        version="v1",
        approval_id=clean_approval_id,
        plan_digest=plan_digest,
        agent_id=clean_agent_id,
        approver_id=clean_approver_id,
        issued_at=utc_issued,
        expires_at=utc_expires,
        nonce=nonce,
        signature=signature,
    )


def _reject(code: str, message: str) -> ApprovalVerificationResult:
    return ApprovalVerificationResult(
        approved=False,
        code=code,
        message=message[:512],
    )


def _revalidate_record(record: Any) -> ApprovalRecord:
    if not isinstance(record, ApprovalRecord):
        raise ValueError("approval record must be an ApprovalRecord instance")
    fields: dict[str, Any] = {}
    for name in (
        "version",
        "approval_id",
        "plan_digest",
        "agent_id",
        "approver_id",
        "issued_at",
        "expires_at",
        "nonce",
        "signature",
    ):
        val = getattr(record, name, _MISSING)
        if val is _MISSING:
            raise ValueError("approval record is missing required fields")
        fields[name] = val
    return ApprovalRecord(**fields)


def _validate_policy_and_approvers(
    *,
    signing_key: bytes,
    trusted_approvers: Iterable[str],
    max_clock_skew_seconds: int,
    max_ttl_seconds: int,
) -> tuple[bytes, frozenset[str], timedelta, timedelta]:
    key = _validate_signing_key(signing_key)
    if isinstance(trusted_approvers, (str, bytes, bytearray)):
        raise TypeError("trusted_approvers must be an iterable of approver IDs")
    approvers = frozenset(
        _validate_identifier(a, "approver_id", max_len=MAX_APPROVER_ID_CHARS)
        for a in trusted_approvers
    )
    if not approvers:
        raise ValueError("trusted_approvers must not be empty")
    if not _is_strict_int(max_clock_skew_seconds) or not (
        0 <= max_clock_skew_seconds <= MAX_CLOCK_SKEW_SECONDS
    ):
        raise ValueError(
            f"max_clock_skew_seconds must be an integer in 0..{MAX_CLOCK_SKEW_SECONDS}"
        )
    if not _is_strict_int(max_ttl_seconds) or not (
        1 <= max_ttl_seconds <= MAX_APPROVAL_TTL_SECONDS
    ):
        raise ValueError(
            f"max_ttl_seconds must be an integer in 1..{MAX_APPROVAL_TTL_SECONDS}"
        )
    return (
        key,
        approvers,
        timedelta(seconds=max_clock_skew_seconds),
        timedelta(seconds=max_ttl_seconds),
    )


def _verify_hmac_claims(
    record: ApprovalRecord,
    *,
    signing_key: bytes,
    trusted_approvers: frozenset[str],
    max_clock_skew: timedelta,
    max_ttl: timedelta,
    expected_plan_digest: str,
    expected_agent_id: str,
    now: Optional[datetime],
) -> tuple[
    Optional[tuple[ApprovalRecord, datetime]],
    Optional[ApprovalVerificationResult],
]:
    """Validate inputs, verify HMAC-SHA256 FIRST, then check claims and window."""
    if (
        type(expected_plan_digest) is not str
        or not _SAFE_DIGEST.fullmatch(expected_plan_digest)
    ):
        return None, _reject("invalid_plan_digest", "expected plan_digest is invalid")
    try:
        _validate_identifier(
            expected_agent_id, "expected_agent_id", max_len=MAX_AGENT_ID_CHARS
        )
    except ValueError:
        return None, _reject("invalid_agent_id", "expected agent_id is invalid")

    try:
        clean = _revalidate_record(record)
    except Exception:
        return None, _reject("invalid_record", "approval record is malformed")

    current_time = (
        datetime.now(timezone.utc)
        if now is None
        else _validate_aware_utc(now, "now")
    )

    # Verify cryptographic authenticity BEFORE inspecting claims to
    # prevent unauthenticated approver/digest/agent enumeration.
    expected_sig = _compute_hmac_hex(signing_key, clean.canonical_bytes())
    if not hmac.compare_digest(
        expected_sig.encode("ascii"), clean.signature.encode("ascii")
    ):
        return None, _reject("invalid_signature", "approval signature is invalid")

    if clean.approver_id not in trusted_approvers:
        return None, _reject("untrusted_approver", "approver is not trusted")

    if not hmac.compare_digest(
        clean.plan_digest.encode("ascii"),
        expected_plan_digest.encode("ascii"),
    ):
        return None, _reject(
            "plan_digest_mismatch",
            "approval does not match the requested plan digest",
        )

    if not hmac.compare_digest(
        clean.agent_id.encode("utf-8"),
        expected_agent_id.encode("utf-8"),
    ):
        return None, _reject(
            "agent_id_mismatch",
            "approval does not match the requested agent ID",
        )

    if clean.issued_at > current_time + max_clock_skew:
        return None, _reject("future_dated", "approval issue time is in the future")

    if clean.expires_at <= current_time:
        return None, _reject("expired", "approval has expired")

    if (clean.expires_at - clean.issued_at) > max_ttl:
        return None, _reject("ttl_exceeded", "approval lifetime exceeds policy limit")

    return (clean, current_time), None


class HMACApprovalVerifier:
    """Deny-by-default HMAC-SHA256 approval verifier with monotonic replay cache.

    Note: nonce replay tracking is in-memory and single-process only.
    """

    def __init__(
        self,
        *,
        signing_key: bytes,
        trusted_approvers: Iterable[str],
        max_clock_skew_seconds: int = DEFAULT_MAX_CLOCK_SKEW_SECONDS,
        max_ttl_seconds: int = MAX_APPROVAL_TTL_SECONDS,
        max_consumed_nonces: int = MAX_CONSUMED_NONCES,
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
        if not _is_strict_int(max_consumed_nonces) or not (
            1 <= max_consumed_nonces <= MAX_CONSUMED_NONCES
        ):
            raise ValueError(
                f"max_consumed_nonces must be an integer in 1..{MAX_CONSUMED_NONCES}"
            )
        self._max_consumed_nonces = max_consumed_nonces
        self._lock = threading.Lock()
        self._consumed_nonces: dict[str, datetime] = {}
        self._nonce_heap: list[tuple[datetime, str]] = []
        self._pruned_before: Optional[datetime] = None

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"trusted_approvers_count={len(self._trusted_approvers)}, "
            f"max_clock_skew_seconds={int(self._max_clock_skew.total_seconds())}, "
            f"max_ttl_seconds={int(self._max_ttl.total_seconds())})"
        )

    def verify(
        self,
        record: ApprovalRecord,
        *,
        expected_plan_digest: str,
        expected_agent_id: str,
        now: Optional[datetime] = None,
    ) -> ApprovalVerificationResult:
        """Verify signature first, then bindings, approver trust, window, and nonce."""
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
                return rejection or _reject(
                    "verification_error",
                    "approval verification failed closed due to an unexpected error",
                )
            clean, current_time = verified

            # Consume nonce only after every verification check has passed.
            # Use a monotonic pruning watermark + min-heap so backward clock
            # jumps or non-monotonic `now` cannot resurrect evicted nonces.
            with self._lock:
                if (
                    self._pruned_before is None
                    or current_time > self._pruned_before
                ):
                    self._pruned_before = current_time

                while (
                    self._nonce_heap
                    and self._nonce_heap[0][0] <= self._pruned_before
                ):
                    exp, evicted_nonce = heapq.heappop(self._nonce_heap)
                    if self._consumed_nonces.get(evicted_nonce) == exp:
                        del self._consumed_nonces[evicted_nonce]

                if clean.expires_at <= self._pruned_before:
                    return _reject("expired", "approval has expired")

                if clean.nonce in self._consumed_nonces:
                    return _reject("nonce_replayed", "approval nonce was already used")

                if len(self._consumed_nonces) >= self._max_consumed_nonces:
                    return _reject(
                        "nonce_store_full",
                        "approval replay cache is full; failing closed",
                    )

                self._consumed_nonces[clean.nonce] = clean.expires_at
                heapq.heappush(self._nonce_heap, (clean.expires_at, clean.nonce))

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
            return _reject(
                "verification_error",
                "approval verification failed closed due to an unexpected error",
            )


__all__ = [
    "ApprovalRecord",
    "ApprovalVerificationResult",
    "ApprovalVerifier",
    "DEFAULT_MAX_CLOCK_SKEW_SECONDS",
    "HMACApprovalVerifier",
    "MAX_APPROVAL_TTL_SECONDS",
    "MAX_CLOCK_SKEW_SECONDS",
    "MAX_CONSUMED_NONCES",
    "MIN_NONCE_CHARS",
    "MIN_SIGNING_KEY_BYTES",
    "sign_approval_record",
]
