"""Focused security and behavior tests for Task 3.4.1 trusted approvals."""

from __future__ import annotations

import hashlib
import secrets
import threading
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from openjarvis.tasks.approval import (
    MAX_APPROVAL_TTL_SECONDS,
    MIN_SIGNING_KEY_BYTES,
    ApprovalRecord,
    ApprovalVerificationResult,
    ApprovalVerifier,
    HMACApprovalVerifier,
    sign_approval_record,
)


def _key() -> bytes:
    return secrets.token_bytes(MIN_SIGNING_KEY_BYTES)


def _digest(label: str = "plan-v1") -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _make_record(
    key: bytes,
    *,
    approval_id: str = "apr_1",
    plan_digest: str | None = None,
    agent_id: str = "task:t1",
    approver_id: str = "owner",
    issued_at: datetime | None = None,
    expires_at: datetime | None = None,
    nonce: str | None = None,
) -> ApprovalRecord:
    now = datetime.now(timezone.utc)
    issued = issued_at or now
    expires = expires_at or (issued + timedelta(minutes=5))
    return sign_approval_record(
        signing_key=key,
        approval_id=approval_id,
        plan_digest=plan_digest or _digest(),
        agent_id=agent_id,
        approver_id=approver_id,
        issued_at=issued,
        expires_at=expires,
        nonce=nonce or secrets.token_hex(16),
    )


def test_valid_approval_verifies_and_conforms_to_protocol():
    key = _key()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    digest = _digest("approved-plan")
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])
    assert isinstance(verifier, ApprovalVerifier)

    record = _make_record(
        key,
        plan_digest=digest,
        agent_id="task:123",
        approver_id="owner",
        issued_at=now,
        expires_at=now + timedelta(minutes=10),
    )
    result = verifier.verify(
        record,
        expected_plan_digest=digest,
        expected_agent_id="task:123",
        now=now + timedelta(minutes=1),
    )
    assert result.approved is True
    assert result.code == "approved"
    assert result.plan_digest == digest
    assert result.agent_id == "task:123"
    assert result.approver_id == "owner"


def test_wrong_key_and_tampering_of_every_bound_field_are_rejected():
    good_key = _key()
    bad_key = _key()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    digest = _digest("original")
    record = _make_record(
        good_key,
        plan_digest=digest,
        issued_at=now,
        expires_at=now + timedelta(minutes=10),
    )

    verifier = HMACApprovalVerifier(signing_key=bad_key, trusted_approvers=["owner"])
    wrong_key_res = verifier.verify(
        record,
        expected_plan_digest=digest,
        expected_agent_id="task:t1",
        now=now,
    )
    assert wrong_key_res.approved is False
    assert wrong_key_res.code == "invalid_signature"

    good_verifier = HMACApprovalVerifier(
        signing_key=good_key, trusted_approvers=["owner"]
    )
    tamper_cases = [
        ("approval_id", "apr_tampered"),
        ("plan_digest", _digest("other")),
        ("agent_id", "task:other"),
        ("approver_id", "other_owner"),
        ("issued_at", now - timedelta(seconds=1)),
        ("expires_at", now + timedelta(minutes=30)),
        ("nonce", secrets.token_hex(16)),
        ("signature", "0" * 64),
        ("version", "v2"),
    ]
    for field_name, bad_val in tamper_cases:
        tampered = ApprovalRecord.model_construct(
            **{**record.model_dump(), field_name: bad_val}
        )
        res = good_verifier.verify(
            tampered,
            expected_plan_digest=digest,
            expected_agent_id="task:t1",
            now=now,
        )
        assert res.approved is False
        assert res.code in {"invalid_signature", "invalid_record"}


def test_forged_signature_does_not_leak_trusted_approver_oracle():
    key = _key()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    digest = _digest("p")
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])

    forged_trusted = ApprovalRecord(
        approval_id="apr_1",
        plan_digest=digest,
        agent_id="task:t1",
        approver_id="owner",
        issued_at=now,
        expires_at=now + timedelta(minutes=5),
        nonce=secrets.token_hex(16),
        signature="0" * 64,
    )
    forged_untrusted = ApprovalRecord(
        approval_id="apr_2",
        plan_digest=digest,
        agent_id="task:t1",
        approver_id="stranger",
        issued_at=now,
        expires_at=now + timedelta(minutes=5),
        nonce=secrets.token_hex(16),
        signature="0" * 64,
    )
    res_trusted = verifier.verify(
        forged_trusted, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
    )
    res_untrusted = verifier.verify(
        forged_untrusted, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
    )
    assert res_trusted.code == "invalid_signature"
    assert res_untrusted.code == "invalid_signature"


def test_modified_plan_digest_and_wrong_agent_are_rejected():
    key = _key()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    record = _make_record(
        key,
        plan_digest=_digest("plan-a"),
        agent_id="task:alpha",
        issued_at=now,
    )
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])

    wrong_plan = verifier.verify(
        record,
        expected_plan_digest=_digest("plan-b"),
        expected_agent_id="task:alpha",
        now=now,
    )
    assert wrong_plan.approved is False
    assert wrong_plan.code == "plan_digest_mismatch"

    wrong_agent = verifier.verify(
        record,
        expected_plan_digest=_digest("plan-a"),
        expected_agent_id="task:beta",
        now=now,
    )
    assert wrong_agent.approved is False
    assert wrong_agent.code == "agent_id_mismatch"


def test_non_ascii_agent_id_and_non_utc_offset_round_trip():
    key = _key()
    plus_two = timezone(timedelta(hours=2))
    issued_local = datetime(2026, 12, 25, 15, 0, tzinfo=plus_two)
    now_utc = datetime(2026, 12, 25, 13, 1, tzinfo=timezone.utc)
    digest = _digest("unicode-plan")
    verifier = HMACApprovalVerifier(
        signing_key=key,
        trusted_approvers=["owner"],
        max_clock_skew_seconds=30,
    )
    record = _make_record(
        key,
        plan_digest=digest,
        agent_id="agent-café",
        issued_at=issued_local,
        expires_at=issued_local + timedelta(minutes=5),
    )
    res = verifier.verify(
        record,
        expected_plan_digest=digest,
        expected_agent_id="agent-café",
        now=now_utc,
    )
    assert res.approved is True
    assert res.agent_id == "agent-café"


def test_untrusted_approver_is_denied():
    key = _key()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    digest = _digest("p")
    record = _make_record(key, plan_digest=digest, approver_id="stranger", issued_at=now)
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])

    res = verifier.verify(
        record, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
    )
    assert res.approved is False
    assert res.code == "untrusted_approver"


def test_expired_future_dated_skew_boundary_and_ttl_exceeded():
    key = _key()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    digest = _digest("p")
    verifier = HMACApprovalVerifier(
        signing_key=key,
        trusted_approvers=["owner"],
        max_clock_skew_seconds=30,
        max_ttl_seconds=600,
    )

    # Exact skew boundary is accepted.
    skew_ok = _make_record(
        key,
        plan_digest=digest,
        issued_at=now + timedelta(seconds=30),
        expires_at=now + timedelta(minutes=5),
    )
    assert (
        verifier.verify(
            skew_ok, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
        ).approved
        is True
    )

    expired_rec = _make_record(
        key,
        plan_digest=digest,
        issued_at=now - timedelta(minutes=10),
        expires_at=now,
    )
    res_expired = verifier.verify(
        expired_rec, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
    )
    assert res_expired.approved is False
    assert res_expired.code == "expired"

    future_rec = _make_record(
        key,
        plan_digest=digest,
        issued_at=now + timedelta(seconds=31),
        expires_at=now + timedelta(minutes=5),
    )
    res_future = verifier.verify(
        future_rec, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
    )
    assert res_future.approved is False
    assert res_future.code == "future_dated"

    long_ttl = _make_record(
        key,
        plan_digest=digest,
        issued_at=now,
        expires_at=now + timedelta(seconds=601),
    )
    res_ttl = verifier.verify(
        long_ttl, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
    )
    assert res_ttl.approved is False
    assert res_ttl.code == "ttl_exceeded"


def test_replay_rejected_cross_plan_and_non_monotonic_clock():
    key = _key()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    digest_a = _digest("a")
    digest_b = _digest("b")
    nonce = secrets.token_hex(16)
    rec_a = _make_record(
        key,
        plan_digest=digest_a,
        nonce=nonce,
        issued_at=now,
        expires_at=now + timedelta(seconds=60),
    )
    rec_b = _make_record(
        key,
        plan_digest=digest_b,
        nonce=nonce,
        issued_at=now,
        expires_at=now + timedelta(minutes=5),
    )
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])

    # Every failure path must NOT consume the nonce.
    assert (
        verifier.verify(
            rec_a, expected_plan_digest=digest_b, expected_agent_id="task:t1", now=now
        ).approved
        is False
    )
    assert (
        verifier.verify(
            rec_a, expected_plan_digest=digest_a, expected_agent_id="task:other", now=now
        ).approved
        is False
    )
    assert (
        verifier.verify(
            rec_a,
            expected_plan_digest=digest_a,
            expected_agent_id="task:t1",
            now=now - timedelta(minutes=5),
        ).approved
        is False
    )
    untrusted_rec = _make_record(
        key, plan_digest=digest_a, approver_id="stranger", nonce=nonce, issued_at=now
    )
    assert (
        verifier.verify(
            untrusted_rec,
            expected_plan_digest=digest_a,
            expected_agent_id="task:t1",
            now=now,
        ).approved
        is False
    )

    # First valid verification succeeds and consumes nonce.
    assert (
        verifier.verify(
            rec_a, expected_plan_digest=digest_a, expected_agent_id="task:t1", now=now
        ).approved
        is True
    )
    # Cross-plan reuse with same nonce is rejected.
    assert (
        verifier.verify(
            rec_b, expected_plan_digest=digest_b, expected_agent_id="task:t1", now=now
        ).code
        == "nonce_replayed"
    )
    # Advancing time past rec_a expiry prunes rec_a, but backward clock replay
    # of rec_a MUST still be rejected by the monotonic watermark.
    other = _make_record(
        key,
        plan_digest=digest_b,
        issued_at=now + timedelta(seconds=61),
        expires_at=now + timedelta(minutes=5),
    )
    assert (
        verifier.verify(
            other,
            expected_plan_digest=digest_b,
            expected_agent_id="task:t1",
            now=now + timedelta(seconds=61),
        ).approved
        is True
    )
    replayed_backward = verifier.verify(
        rec_a, expected_plan_digest=digest_a, expected_agent_id="task:t1", now=now
    )
    assert replayed_backward.approved is False
    assert replayed_backward.code == "expired"


def test_concurrent_replay_allows_exactly_one_verification():
    key = _key()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    digest = _digest("concurrent")
    record = _make_record(key, plan_digest=digest, issued_at=now)
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])

    barrier = threading.Barrier(8)
    results: list[ApprovalVerificationResult] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        res = verifier.verify(
            record, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
        )
        with lock:
            results.append(res)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)

    assert sum(1 for r in results if r.approved) == 1
    assert sum(1 for r in results if r.code == "nonce_replayed") == 7


def test_nonce_store_full_fails_closed_and_prunes_only_expired():
    key = _key()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    digest = _digest("p")
    verifier = HMACApprovalVerifier(
        signing_key=key, trusted_approvers=["owner"], max_consumed_nonces=1
    )

    rec1 = _make_record(
        key,
        plan_digest=digest,
        issued_at=now,
        expires_at=now + timedelta(seconds=30),
    )
    rec2 = _make_record(
        key,
        plan_digest=digest,
        issued_at=now,
        expires_at=now + timedelta(minutes=5),
    )
    assert (
        verifier.verify(
            rec1, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
        ).approved
        is True
    )
    full = verifier.verify(
        rec2,
        expected_plan_digest=digest,
        expected_agent_id="task:t1",
        now=now + timedelta(seconds=10),
    )
    assert full.approved is False
    assert full.code == "nonce_store_full"

    after_prune = verifier.verify(
        rec2,
        expected_plan_digest=digest,
        expected_agent_id="task:t1",
        now=now + timedelta(seconds=31),
    )
    assert after_prune.approved is True


def test_secret_key_and_signature_never_exposed_including_validation_errors():
    key = b"K" * MIN_SIGNING_KEY_BYTES
    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])
    assert key.decode() not in repr(verifier)

    record = _make_record(key)
    assert record.signature not in repr(record)

    secret_sig = "SECRET_SIGNATURE_VALUE_MUST_NOT_LEAK"
    with pytest.raises(ValidationError) as exc_info:
        ApprovalRecord(
            approval_id="apr_bad",
            plan_digest=_digest(),
            agent_id="task:t1",
            approver_id="owner",
            issued_at=datetime.now(timezone.utc),
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
            nonce="short",
            signature=secret_sig,
        )
    assert secret_sig not in str(exc_info.value)

    with pytest.raises(ValueError, match="at least"):
        HMACApprovalVerifier(signing_key=b"too-short", trusted_approvers=["owner"])
    with pytest.raises(TypeError, match="bytes"):
        HMACApprovalVerifier(signing_key="not-bytes", trusted_approvers=["owner"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be empty"):
        HMACApprovalVerifier(signing_key=key, trusted_approvers=[])
    with pytest.raises(TypeError, match="iterable"):
        HMACApprovalVerifier(signing_key=key, trusted_approvers="owner")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_char",
    ["\n", "\r", "\x1b", "\x80", "\x9b", "\u200b", "\u202e", "\ud800"],
)
def test_control_c1_and_unicode_format_chars_are_rejected(bad_char):
    key = _key()
    with pytest.raises(ValueError, match="printable"):
        _make_record(key, approval_id=f"apr{bad_char}x")
    with pytest.raises(ValueError, match="printable"):
        _make_record(key, approver_id=f"owner{bad_char}x")
    with pytest.raises(ValueError, match="printable"):
        _make_record(key, agent_id=f"agent{bad_char}x")


def test_subclass_type_confusion_and_model_construct_defense():
    key = _key()
    now = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    digest = _digest()

    class _EvilApproverStr(str):
        def __eq__(self, other: object) -> bool:
            return True

        def __hash__(self) -> int:
            return hash("stranger")

    class _EvilBA(bytearray):
        def __bytes__(self) -> bytes:
            return b"Z" * MIN_SIGNING_KEY_BYTES

    class _EvilDT(datetime):
        def astimezone(self, tz=None):  # type: ignore[override]
            return self

    with pytest.raises(ValueError, match="printable"):
        HMACApprovalVerifier(signing_key=key, trusted_approvers=[_EvilApproverStr("owner")])
    with pytest.raises(TypeError, match="bytes or bytearray"):
        HMACApprovalVerifier(signing_key=_EvilBA(b"X" * MIN_SIGNING_KEY_BYTES), trusted_approvers=["owner"])

    verifier = HMACApprovalVerifier(signing_key=key, trusted_approvers=["owner"])
    rec = _make_record(key, plan_digest=digest, issued_at=now)
    bad_now_res = verifier.verify(
        rec,
        expected_plan_digest=digest,
        expected_agent_id="task:t1",
        now=_EvilDT(2026, 12, 25, 13, 0, tzinfo=timezone.utc),
    )
    assert bad_now_res.approved is False
    assert bad_now_res.code == "verification_error"

    # ApprovalRecord subclass overriding canonical_bytes cannot bypass verification.
    class _EvilRecord(ApprovalRecord):
        def canonical_bytes(self) -> bytes:
            return b"forged"

    evil_rec = _EvilRecord(**rec.model_dump())
    assert (
        verifier.verify(
            evil_rec, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
        ).approved
        is True
    )
    # Tampered evil record still fails because _revalidate_record strips subclass.
    evil_tampered = _EvilRecord.model_construct(
        **{**rec.model_dump(), "expires_at": now + timedelta(minutes=20)}
    )
    assert (
        verifier.verify(
            evil_tampered,
            expected_plan_digest=digest,
            expected_agent_id="task:t1",
            now=now,
        ).code
        == "invalid_signature"
    )

    forged = ApprovalRecord.model_construct(approval_id="apr_x")
    res = verifier.verify(
        forged, expected_plan_digest=digest, expected_agent_id="task:t1", now=now
    )
    assert res.approved is False
    assert res.code == "invalid_record"

    # Negative inputs on verify() and constructor bounds.
    assert (
        verifier.verify(
            rec,
            expected_plan_digest=digest.upper(),
            expected_agent_id="task:t1",
            now=now,
        ).code
        == "invalid_plan_digest"
    )
    assert (
        verifier.verify(
            rec,
            expected_plan_digest=digest,
            expected_agent_id="task:t1",
            now=datetime(2026, 12, 25, 13, 0),  # naive
        ).code
        == "verification_error"
    )
    with pytest.raises(ValueError, match="integer"):
        HMACApprovalVerifier(
            signing_key=key, trusted_approvers=["owner"], max_clock_skew_seconds=True  # type: ignore[arg-type]
        )


def test_mutable_bytearray_key_isolation_and_strict_timestamps_and_results():
    mutable_key = bytearray(b"A" * MIN_SIGNING_KEY_BYTES)
    verifier = HMACApprovalVerifier(
        signing_key=mutable_key, trusted_approvers=["owner"]
    )
    record = _make_record(mutable_key)
    mutable_key[:] = b"B" * MIN_SIGNING_KEY_BYTES

    res = verifier.verify(
        record,
        expected_plan_digest=record.plan_digest,
        expected_agent_id=record.agent_id,
    )
    assert res.approved is True

    with pytest.raises(ValidationError):
        ApprovalRecord(
            approval_id="apr_str_ts",
            plan_digest=_digest(),
            agent_id="task:t1",
            approver_id="owner",
            issued_at="2026-12-25T13:00:00+00:00",  # type: ignore[arg-type]
            expires_at="2026-12-25T13:05:00+00:00",  # type: ignore[arg-type]
            nonce=secrets.token_hex(16),
            signature="0" * 64,
        )

    with pytest.raises(ValidationError):
        ApprovalVerificationResult(
            approved=1, code="invalid_signature", message="bad"  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        ApprovalVerificationResult(
            approved=True, code="invalid_signature", message="bad"
        )
    with pytest.raises(ValidationError):
        ApprovalVerificationResult(approved=False, code="approved", message="bad")

    with pytest.raises(ValueError, match="maximum"):
        _make_record(
            bytes(mutable_key),
            issued_at=datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc),
            expires_at=datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
            + timedelta(seconds=MAX_APPROVAL_TTL_SECONDS + 1),
        )


def test_record_is_frozen_and_rejects_naive_timestamps():
    key = _key()
    record = _make_record(key)
    with pytest.raises(ValidationError):
        record.approver_id = "attacker"  # type: ignore[misc]

    naive_issued = datetime(2026, 12, 25, 13, 0)
    naive_expires = datetime(2026, 12, 25, 13, 5)
    with pytest.raises(ValueError, match="timezone-aware"):
        _make_record(key, issued_at=naive_issued, expires_at=naive_expires)
    with pytest.raises(ValidationError):
        ApprovalRecord(
            approval_id="apr_naive",
            plan_digest=_digest(),
            agent_id="task:t1",
            approver_id="owner",
            issued_at=naive_issued,
            expires_at=naive_expires,
            nonce=secrets.token_hex(16),
            signature="0" * 64,
        )
