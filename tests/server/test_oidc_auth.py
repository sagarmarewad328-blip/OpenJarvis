"""Tests for backend OIDC identity integration, crypto hardening, and nonce endpoint.

Uses real locally generated RSA/ECDSA keys and JWKS with PyJWT[crypto]; no live
external identity provider or desktop frontend is tested here.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import pytest
from fastapi.testclient import TestClient

from openjarvis.agents.tool_resolver import ensure_registries_populated
from openjarvis.core.config import (
    CapabilitiesConfig,
    JarvisConfig,
    OIDCAuthConfig,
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
from openjarvis.server.oidc_auth import (
    NonceCapacityError,
    NonceRegistry,
    OIDCConfigError,
    OIDCTokenVerifier,
    build_oidc_user_resolver,
    validate_oidc_config,
)


class _FakeTokenVerifier:
    def __init__(self, tokens: dict[str, Mapping[str, Any]]):
        self._tokens = dict(tokens)

    def verify(
        self,
        token: str,
        *,
        expected_issuer: str,
        expected_audience: str,
        allowed_algorithms: tuple[str, ...],
        leeway_seconds: int,
    ) -> Optional[Mapping[str, Any]]:
        return self._tokens.get(token)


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
        return {"content": self._responses.pop(0), "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def _shell_plan(cmd: str) -> str:
    return json.dumps(
        {
            "kind": "plan",
            "request_summary": "Run approved command",
            "steps": [
                {
                    "step_id": "sh",
                    "tool_name": "shell_exec",
                    "tool_arguments": {"command": cmd},
                }
            ],
        }
    )


def _oidc_cfg(**overrides: Any) -> OIDCAuthConfig:
    data: dict[str, Any] = {
        "enabled": True,
        "issuer": "https://idp.example.com",
        "audience": "nova-jarvis-desktop",
        "jwks_uri": "https://idp.example.com/.well-known/jwks.json",
        "header_name": "X-OpenJarvis-User-Token",
        "allowed_algorithms": ["RS256", "ES256"],
        "leeway_seconds": 30,
        "jwks_cache_ttl_seconds": 300,
        "require_nonce": True,
        "subject_to_approver": {"sub-alice": "alice", "sub-bob": "bob"},
    }
    data.update(overrides)
    return OIDCAuthConfig(**data)


def _shutdown(app) -> None:
    for handler in app.router.on_shutdown:
        res = handler()
        if asyncio.iscoroutine(res):
            asyncio.run(res)


def test_oidc_toml_parsing_and_strict_config_validation(tmp_path, monkeypatch):
    bad_tomls = [
        "[security.oidc]\nunknown = true\n",
        '[security.oidc]\nenabled = "yes"\n',
        '[security.oidc]\nallowed_algorithms = "RS256"\n',
        "[security.oidc]\nleeway_seconds = true\n",
        '[security.oidc.subject_to_approver]\nsub = 123\n',
    ]
    for idx, content in enumerate(bad_tomls):
        p = tmp_path / f"oidc_bad_{idx}.toml"
        p.write_text(content)
        load_config.cache_clear()
        with pytest.raises(ValueError):
            load_config(p)
    load_config.cache_clear()

    good = tmp_path / "oidc_good.toml"
    good.write_text(
        "[security.oidc]\n"
        "enabled = false\n"
        'issuer = "https://idp.example.com"\n'
        'audience = "nova-jarvis"\n'
        "[security.oidc.subject_to_approver]\n"
        '"sub-alice" = "alice"\n'
    )
    parsed = load_config(good)
    assert parsed.security.oidc.enabled is False
    assert parsed.security.oidc.subject_to_approver == {"sub-alice": "alice"}
    load_config.cache_clear()

    # Unsafe configs fail closed.
    for overrides in (
        {"enabled": False},
        {"issuer": "http://idp.example.com"},
        {"issuer": "https://user:pass@idp.example.com"},
        {"issuer": "https://idp.example.com?foo=bar"},
        {"jwks_uri": "http://idp.example.com/jwks"},
        {"header_name": "Authorization"},
        {"allowed_algorithms": ["none"]},
        {"allowed_algorithms": ["HS256"]},
        {"allowed_algorithms": []},
        {"leeway_seconds": -1},
        {"leeway_seconds": 999},
        {"jwks_cache_ttl_seconds": 5},
        {"subject_to_approver": {}},
        {"subject_to_approver": {"sub-alice": " bad "}},
    ):
        with pytest.raises(OIDCConfigError):
            validate_oidc_config(_oidc_cfg(**overrides))

    # Disabled config returns None resolver cleanly.
    assert build_oidc_user_resolver(OIDCAuthConfig(enabled=False)) is None

    # Enabled config without PyJWT/cryptography installed fails closed cleanly.
    monkeypatch.setitem(sys.modules, "jwt", None)
    with pytest.raises(OIDCConfigError) as exc_dep:
        build_oidc_user_resolver(_oidc_cfg())
    assert exc_dep.value.code == "missing_dependency"


def test_nonce_registry_single_use_expiry_and_no_eviction():
    clock = {"t": 100.0}
    reg = NonceRegistry(ttl_seconds=10, max_nonces=2, monotonic=lambda: clock["t"])

    n1 = reg.issue()
    n2 = reg.issue()
    with pytest.raises(NonceCapacityError):
        reg.issue()  # full: never evicts unexpired n1/n2

    assert reg.consume("unknown-nonce-1234567890") is False
    assert reg.consume(n2) is True
    assert reg.consume(n2) is False  # replay blocked

    n3 = reg.issue()  # succeeds once a slot is freed
    assert reg.consume(n1) is True  # n1 was NOT evicted

    clock["t"] = 111.0  # expire n3
    assert reg.consume(n3) is False


def test_oidc_resolver_validates_claims_mappings_and_integrates_with_approvals(
    tmp_path, monkeypatch
):
    ensure_registries_populated()
    calls: list[str] = []
    shell_cls = ToolRegistry.get("shell_exec")
    monkeypatch.setattr(
        shell_cls,
        "execute",
        lambda self, **params: (
            calls.append(params["command"]),
            ToolResult(tool_name="shell_exec", content="ok"),
        )[1],
    )

    nonces = NonceRegistry(ttl_seconds=60)
    n_approve = nonces.issue()
    n_reject = nonces.issue()
    n_bob = nonces.issue()
    n_unmapped = nonces.issue()

    verifier = _FakeTokenVerifier(
        {
            "tok-alice-approve": {
                "iss": "https://idp.example.com",
                "aud": "nova-jarvis-desktop",
                "sub": "sub-alice",
                "nonce": n_approve,
            },
            "tok-alice-reject": {
                "iss": "https://idp.example.com",
                "aud": ["other", "nova-jarvis-desktop"],
                "azp": "nova-jarvis-desktop",
                "sub": "sub-alice",
                "nonce": n_reject,
            },
            "tok-bob": {
                "iss": "https://idp.example.com",
                "aud": "nova-jarvis-desktop",
                "sub": "sub-bob",
                "nonce": n_bob,
            },
            "tok-unmapped": {
                "iss": "https://idp.example.com",
                "aud": "nova-jarvis-desktop",
                "sub": "sub-mallory",
                "nonce": n_unmapped,
            },
            "tok-wrong-iss": {
                "iss": "https://evil.example.com",
                "aud": "nova-jarvis-desktop",
                "sub": "sub-alice",
                "nonce": nonces.issue(),
            },
            "tok-wrong-aud": {
                "iss": "https://idp.example.com",
                "aud": "wrong-client",
                "sub": "sub-alice",
                "nonce": nonces.issue(),
            },
            "tok-no-nonce": {
                "iss": "https://idp.example.com",
                "aud": "nova-jarvis-desktop",
                "sub": "sub-alice",
            },
        }
    )
    assert isinstance(verifier, OIDCTokenVerifier)
    resolver = build_oidc_user_resolver(
        _oidc_cfg(),
        token_verifier=verifier,
        nonce_registry=nonces,
    )
    assert resolver is not None
    assert "tok-alice-approve" not in repr(resolver)

    key_path = tmp_path / "approval.key"
    key = bytes((19 + i * 5) % 256 for i in range(32))
    key_path.write_bytes(key)
    os.chmod(key_path, 0o600)

    cfg = JarvisConfig()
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
            key_path=str(key_path),
            trusted_approvers=["alice"],  # bob is mapped, NOT trusted
        ),
    )
    cfg.tasks = TasksConfig(
        enabled=True,
        db_path=str(tmp_path / "tasks.db"),
        allowed_tools=["think", "shell_exec"],
    )

    api_key = "oj_sk_oidc_test_shared_key"
    policy = CapabilityPolicy(default_deny=True)
    policy.grant("agent-1", Capability.CODE_EXECUTE)
    limiter = RateLimiter(RateLimitConfig(requests_per_minute=120, burst_size=20, enabled=True))

    app = create_app(
        _StubEngine([_shell_plan("echo oidc-approved"), _shell_plan("echo oidc-rejected")]),
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=policy,
        rate_limiter=limiter,
        approval_user_resolver=resolver,
        api_key=api_key,
    )
    base_headers = {"Authorization": f"Bearer {api_key}"}

    try:
        with TestClient(app) as client:
            paused = client.post(
                "/v1/tasks",
                headers=base_headers,
                json={"user_request": "Approve via OIDC", "agent_id": "agent-1"},
            ).json()
            tid = paused["snapshot"]["task_id"]

            # Spoofed X-User-Id header without OIDC token -> 401.
            assert (
                client.post(
                    f"/v1/tasks/{tid}/approve",
                    headers={**base_headers, "X-User-Id": "alice"},
                    json={},
                ).status_code
                == 401
            )
            # Wrong iss / aud / missing nonce / unmapped sub -> 401.
            for bad_tok in ("tok-wrong-iss", "tok-wrong-aud", "tok-no-nonce", "tok-unmapped"):
                assert (
                    client.post(
                        f"/v1/tasks/{tid}/approve",
                        headers={**base_headers, "X-OpenJarvis-User-Token": bad_tok},
                        json={},
                    ).status_code
                    == 401
                )
            # Valid mapped user NOT in trusted_approvers -> 403.
            assert (
                client.post(
                    f"/v1/tasks/{tid}/approve",
                    headers={**base_headers, "X-OpenJarvis-User-Token": "tok-bob"},
                    json={},
                ).status_code
                == 403
            )
            assert calls == []

            # Valid Alice OIDC token + fresh nonce approves and runs once.
            r_ok = client.post(
                f"/v1/tasks/{tid}/approve",
                headers={
                    **base_headers,
                    "X-OpenJarvis-User-Token": f"Bearer tok-alice-approve",
                },
                json={"reason": "Confirmed"},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["outcome"] == "completed"
            assert calls == ["echo oidc-approved"]
            assert "tok-alice-approve" not in r_ok.text

            # Replayed OIDC token/nonce fails closed (401).
            assert (
                client.post(
                    f"/v1/tasks/{tid}/approve",
                    headers={
                        **base_headers,
                        "X-OpenJarvis-User-Token": "tok-alice-approve",
                    },
                    json={},
                ).status_code
                == 401
            )

            # Reject via valid second OIDC token never executes tools.
            p2 = client.post(
                "/v1/tasks",
                headers=base_headers,
                json={"user_request": "Reject via OIDC", "agent_id": "agent-1"},
            ).json()
            tid2 = p2["snapshot"]["task_id"]
            r_rej = client.post(
                f"/v1/tasks/{tid2}/reject",
                headers={**base_headers, "X-OpenJarvis-User-Token": "tok-alice-reject"},
                json={"reason": "Not now"},
            )
            assert r_rej.status_code == 200
            assert r_rej.json()["error_code"] == "approval_rejected"
            assert calls == ["echo oidc-approved"]

            # /v1/chat/completions still works unchanged with shared api_key.
            chat = client.post(
                "/v1/chat/completions",
                headers=base_headers,
                json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat.status_code == 200
    finally:
        _shutdown(app)


def test_create_app_fails_closed_when_oidc_enabled_without_pyjwt(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "jwt", None)
    cfg = JarvisConfig()
    cfg.security = SecurityConfig(
        enabled=True,
        audit_log_path=str(tmp_path / "audit.db"),
        oidc=_oidc_cfg(),
    )
    with pytest.raises(OIDCConfigError) as exc:
        create_app(_StubEngine(), "test-model", config=cfg)
    assert exc.value.code == "missing_dependency"


# ---------------------------------------------------------------------------
# Real PyJWTTokenVerifier cryptographic tests (local RSA + ECDSA JWKS)
# ---------------------------------------------------------------------------

def _make_rsa_and_ec_keys():
    import jwt
    from cryptography.hazmat.primitives.asymmetric import ec, rsa

    rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rsa_other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ec_priv = ec.generate_private_key(ec.SECP256R1())
    ec_other = ec.generate_private_key(ec.SECP256R1())

    rsa_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(rsa_priv.public_key()))
    rsa_jwk.update({"kid": "rsa-1", "use": "sig", "alg": "RS256"})
    ec_jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(ec_priv.public_key()))
    ec_jwk.update({"kid": "ec-1", "use": "sig", "alg": "ES256"})
    jwks = {"keys": [rsa_jwk, ec_jwk]}
    return rsa_priv, rsa_other, ec_priv, ec_other, jwks


def _build_claims(
    *,
    issuer: str = "https://idp.example.com",
    audience: str = "nova-jarvis-desktop",
    sub: str = "sub-alice",
    nonce: str = "nonce-1234567890abcdef",
    exp_offset: int = 300,
    iat_offset: int = 0,
    nbf_offset: int | None = None,
) -> dict[str, Any]:
    now = int(time.time())
    claims: dict[str, Any] = {
        "iss": issuer,
        "aud": audience,
        "sub": sub,
        "nonce": nonce,
        "iat": now + iat_offset,
        "exp": now + exp_offset,
    }
    if nbf_offset is not None:
        claims["nbf"] = now + nbf_offset
    return claims


def test_pyjwt_verifier_real_rsa_and_ecdsa_crypto_checks(monkeypatch):
    import jwt
    from openjarvis.server.oidc_auth import PyJWTTokenVerifier

    rsa_priv, rsa_other, ec_priv, ec_other, jwks = _make_rsa_and_ec_keys()
    verifier = PyJWTTokenVerifier(
        jwks_uri="https://idp.example.com/.well-known/jwks.json",
        cache_ttl_seconds=300,
    )
    monkeypatch.setattr(verifier._jwk_client, "fetch_data", lambda: jwks)

    # 1. Valid RS256 and ES256 tokens pass.
    rs_tok = jwt.encode(
        _build_claims(), rsa_priv, algorithm="RS256", headers={"kid": "rsa-1"}
    )
    es_tok = jwt.encode(
        _build_claims(), ec_priv, algorithm="ES256", headers={"kid": "ec-1"}
    )
    rs_claims = verifier.verify(
        rs_tok,
        expected_issuer="https://idp.example.com",
        expected_audience="nova-jarvis-desktop",
        allowed_algorithms=("RS256", "ES256"),
        leeway_seconds=30,
    )
    assert rs_claims is not None and rs_claims["sub"] == "sub-alice"

    es_claims = verifier.verify(
        es_tok,
        expected_issuer="https://idp.example.com",
        expected_audience="nova-jarvis-desktop",
        allowed_algorithms=("RS256", "ES256"),
        leeway_seconds=30,
    )
    assert es_claims is not None and es_claims["sub"] == "sub-alice"

    # 2. Forged RSA and ECDSA signatures (wrong key, matching kid) rejected.
    rs_forged = jwt.encode(
        _build_claims(), rsa_other, algorithm="RS256", headers={"kid": "rsa-1"}
    )
    es_forged = jwt.encode(
        _build_claims(), ec_other, algorithm="ES256", headers={"kid": "ec-1"}
    )
    for bad in (rs_forged, es_forged):
        assert (
            verifier.verify(
                bad,
                expected_issuer="https://idp.example.com",
                expected_audience="nova-jarvis-desktop",
                allowed_algorithms=("RS256", "ES256"),
                leeway_seconds=30,
            )
            is None
        )

    # 3. Expired exp, future iat, future nbf, and missing required claims rejected.
    expired_tok = jwt.encode(
        _build_claims(iat_offset=-600, exp_offset=-120),
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "rsa-1"},
    )
    future_iat_tok = jwt.encode(
        _build_claims(iat_offset=120, exp_offset=600),
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "rsa-1"},
    )
    future_nbf_tok = jwt.encode(
        _build_claims(nbf_offset=120, exp_offset=600),
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "rsa-1"},
    )
    no_iat_claims = _build_claims()
    no_iat_claims.pop("iat")
    no_iat_tok = jwt.encode(
        no_iat_claims, rsa_priv, algorithm="RS256", headers={"kid": "rsa-1"}
    )
    for bad in (expired_tok, future_iat_tok, future_nbf_tok, no_iat_tok):
        assert (
            verifier.verify(
                bad,
                expected_issuer="https://idp.example.com",
                expected_audience="nova-jarvis-desktop",
                allowed_algorithms=("RS256", "ES256"),
                leeway_seconds=30,
            )
            is None
        )

    # 4. Wrong issuer, wrong audience, unknown kid, missing kid rejected.
    wrong_iss = jwt.encode(
        _build_claims(issuer="https://other.example.com"),
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "rsa-1"},
    )
    wrong_aud = jwt.encode(
        _build_claims(audience="other-app"),
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "rsa-1"},
    )
    wrong_kid = jwt.encode(
        _build_claims(),
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "unknown-kid"},
    )
    missing_kid = jwt.encode(_build_claims(), rsa_priv, algorithm="RS256")
    for bad in (wrong_iss, wrong_aud, wrong_kid, missing_kid):
        assert (
            verifier.verify(
                bad,
                expected_issuer="https://idp.example.com",
                expected_audience="nova-jarvis-desktop",
                allowed_algorithms=("RS256", "ES256"),
                leeway_seconds=30,
            )
            is None
        )

    # 5. Wrong algorithm (disallowed ES256, HS256, none) and embedded header injection rejected.
    assert (
        verifier.verify(
            es_tok,
            expected_issuer="https://idp.example.com",
            expected_audience="nova-jarvis-desktop",
            allowed_algorithms=("RS256",),
            leeway_seconds=30,
        )
        is None
    )
    hs_tok = jwt.encode(
        _build_claims(),
        "symmetric-secret-for-alg-confusion-test-1234",
        algorithm="HS256",
        headers={"kid": "rsa-1"},
    )
    none_tok = jwt.encode(
        _build_claims(), None, algorithm="none", headers={"kid": "rsa-1"}
    )
    injected_jwk_tok = jwt.encode(
        _build_claims(),
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "rsa-1", "jwk": jwks["keys"][0]},
    )
    injected_jku_tok = jwt.encode(
        _build_claims(),
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "rsa-1", "jku": "https://evil.example.com/jwks.json"},
    )
    for bad in (hs_tok, none_tok, injected_jwk_tok, injected_jku_tok):
        assert (
            verifier.verify(
                bad,
                expected_issuer="https://idp.example.com",
                expected_audience="nova-jarvis-desktop",
                allowed_algorithms=("RS256", "ES256"),
                leeway_seconds=30,
            )
            is None
        )

    # 6. JWKS key-type confusion through the full verifier pipeline.
    for include_alg in (True, False):
        mismatched_rsa_jwk = json.loads(
            jwt.algorithms.RSAAlgorithm.to_jwk(rsa_priv.public_key())
        )
        mismatched_rsa_jwk["kid"] = "mismatched-rsa"
        mismatched_rsa_jwk["use"] = "sig"
        mismatched_ec_jwk = json.loads(
            jwt.algorithms.ECAlgorithm.to_jwk(ec_priv.public_key())
        )
        mismatched_ec_jwk["kid"] = "mismatched-ec"
        mismatched_ec_jwk["use"] = "sig"
        if include_alg:
            mismatched_rsa_jwk["alg"] = "ES256"
            mismatched_ec_jwk["alg"] = "RS256"
        mismatched_jwks = {"keys": [mismatched_rsa_jwk, mismatched_ec_jwk]}

        mismatch_verifier = PyJWTTokenVerifier(
            jwks_uri="https://idp.example.com/.well-known/jwks.json",
            cache_ttl_seconds=300,
        )
        monkeypatch.setattr(
            mismatch_verifier._jwk_client, "fetch_data", lambda d=mismatched_jwks: d
        )

        from cryptography.hazmat.primitives.asymmetric import ec, rsa

        observed_calls: list[tuple[Any, str, bool]] = []
        orig_match = mismatch_verifier._key_matches_algorithm

        def _spy_match(key, alg, _orig=orig_match, _obs=observed_calls):
            result = _orig(key, alg)
            _obs.append((key, alg, result))
            return result

        monkeypatch.setattr(mismatch_verifier, "_key_matches_algorithm", _spy_match)

        es_on_rsa = jwt.encode(
            _build_claims(),
            ec_priv,
            algorithm="ES256",
            headers={"kid": "mismatched-rsa"},
        )
        rs_on_ec = jwt.encode(
            _build_claims(),
            rsa_priv,
            algorithm="RS256",
            headers={"kid": "mismatched-ec"},
        )
        assert (
            mismatch_verifier.verify(
                es_on_rsa,
                expected_issuer="https://idp.example.com",
                expected_audience="nova-jarvis-desktop",
                allowed_algorithms=("RS256", "ES256"),
                leeway_seconds=30,
            )
            is None
        )
        assert (
            mismatch_verifier.verify(
                rs_on_ec,
                expected_issuer="https://idp.example.com",
                expected_audience="nova-jarvis-desktop",
                allowed_algorithms=("RS256", "ES256"),
                leeway_seconds=30,
            )
            is None
        )
        if not include_alg:
            assert any(
                alg == "ES256" and isinstance(key, rsa.RSAPublicKey) and res is False
                for key, alg, res in observed_calls
            )
            assert any(
                alg == "RS256"
                and isinstance(key, ec.EllipticCurvePublicKey)
                and res is False
                for key, alg, res in observed_calls
            )


def test_pyjwt_verifier_jwks_failures_fail_closed(monkeypatch):
    import jwt
    from openjarvis.server.oidc_auth import PyJWTTokenVerifier

    rsa_priv, _, _, _, _ = _make_rsa_and_ec_keys()
    tok = jwt.encode(
        _build_claims(), rsa_priv, algorithm="RS256", headers={"kid": "rsa-1"}
    )

    for failure_mode in ("network", "empty", "malformed"):
        verifier = PyJWTTokenVerifier(
            jwks_uri="https://idp.example.com/.well-known/jwks.json",
            cache_ttl_seconds=300,
        )
        if failure_mode == "network":
            def _boom():
                raise OSError("jwks unreachable")
            monkeypatch.setattr(verifier._jwk_client, "fetch_data", _boom)
        elif failure_mode == "empty":
            monkeypatch.setattr(verifier._jwk_client, "fetch_data", lambda: {"keys": []})
        else:
            monkeypatch.setattr(verifier._jwk_client, "fetch_data", lambda: "not-a-dict")

        assert (
            verifier.verify(
                tok,
                expected_issuer="https://idp.example.com",
                expected_audience="nova-jarvis-desktop",
                allowed_algorithms=("RS256",),
                leeway_seconds=30,
            )
            is None
        )


def test_pyjwt_verifier_end_to_end_task_approval_and_replay(tmp_path, monkeypatch):
    import jwt
    from openjarvis.server.oidc_auth import PyJWTTokenVerifier

    ensure_registries_populated()
    calls: list[str] = []
    shell_cls = ToolRegistry.get("shell_exec")
    monkeypatch.setattr(
        shell_cls,
        "execute",
        lambda self, **params: (
            calls.append(params["command"]),
            ToolResult(tool_name="shell_exec", content="ok"),
        )[1],
    )

    rsa_priv, rsa_other, _, _, jwks = _make_rsa_and_ec_keys()
    jwks_verifier = PyJWTTokenVerifier(
        jwks_uri="https://idp.example.com/.well-known/jwks.json",
        cache_ttl_seconds=300,
    )
    monkeypatch.setattr(jwks_verifier._jwk_client, "fetch_data", lambda: jwks)

    nonces = NonceRegistry(ttl_seconds=60)
    resolver = build_oidc_user_resolver(
        _oidc_cfg(),
        token_verifier=jwks_verifier,
        nonce_registry=nonces,
    )
    assert resolver is not None

    key_path = tmp_path / "approval.key"
    key = bytes((31 + i * 9) % 256 for i in range(32))
    key_path.write_bytes(key)
    os.chmod(key_path, 0o600)

    cfg = JarvisConfig()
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
            key_path=str(key_path),
            trusted_approvers=["alice"],
        ),
    )
    cfg.tasks = TasksConfig(
        enabled=True,
        db_path=str(tmp_path / "tasks.db"),
        allowed_tools=["think", "shell_exec"],
    )

    api_key = "oj_sk_pyjwt_e2e_key"
    policy = CapabilityPolicy(default_deny=True)
    policy.grant("agent-1", Capability.CODE_EXECUTE)
    limiter = RateLimiter(RateLimitConfig(requests_per_minute=120, burst_size=20, enabled=True))

    app = create_app(
        _StubEngine([_shell_plan("echo real-rs256-approved")]),
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=policy,
        rate_limiter=limiter,
        approval_user_resolver=resolver,
        api_key=api_key,
    )
    base_headers = {"Authorization": f"Bearer {api_key}"}
    try:
        with TestClient(app) as client:
            paused = client.post(
                "/v1/tasks",
                headers=base_headers,
                json={"user_request": "Run real RS256", "agent_id": "agent-1"},
            ).json()
            tid = paused["snapshot"]["task_id"]

            forged_tok = jwt.encode(
                _build_claims(nonce=nonces.issue()),
                rsa_other,
                algorithm="RS256",
                headers={"kid": "rsa-1"},
            )
            assert (
                client.post(
                    f"/v1/tasks/{tid}/approve",
                    headers={**base_headers, "X-OpenJarvis-User-Token": forged_tok},
                    json={},
                ).status_code
                == 401
            )
            assert calls == []

            valid_tok = jwt.encode(
                _build_claims(nonce=nonces.issue()),
                rsa_priv,
                algorithm="RS256",
                headers={"kid": "rsa-1"},
            )
            r_ok = client.post(
                f"/v1/tasks/{tid}/approve",
                headers={**base_headers, "X-OpenJarvis-User-Token": valid_tok},
                json={},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["outcome"] == "completed"
            assert calls == ["echo real-rs256-approved"]

            # Replay rejected (401).
            assert (
                client.post(
                    f"/v1/tasks/{tid}/approve",
                    headers={**base_headers, "X-OpenJarvis-User-Token": valid_tok},
                    json={},
                ).status_code
                == 401
            )
    finally:
        _shutdown(app)


# ---------------------------------------------------------------------------
# POST /v1/auth/oidc/nonce endpoint tests
# ---------------------------------------------------------------------------


def test_oidc_nonce_endpoint_disabled_and_missing_api_key_fail_closed(tmp_path):
    api_key = "oj_sk_nonce_disabled_key"
    cfg_disabled = JarvisConfig()
    cfg_disabled.security = SecurityConfig(
        enabled=True,
        audit_log_path=str(tmp_path / "audit.db"),
        oidc=OIDCAuthConfig(enabled=False),
    )

    # Disabled OIDC with API key configured: unauthenticated -> 401, authenticated -> 503.
    app = create_app(_StubEngine(), "test-model", config=cfg_disabled, api_key=api_key)
    try:
        with TestClient(app) as client:
            assert client.post("/v1/auth/oidc/nonce").status_code == 401
            resp = client.post(
                "/v1/auth/oidc/nonce",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert resp.status_code == 503
            assert api_key not in resp.text
    finally:
        _shutdown(app)

    # Disabled OIDC without API key: still 503 (never issues nonces).
    app_no_key = create_app(_StubEngine(), "test-model", config=cfg_disabled, api_key="")
    try:
        with TestClient(app_no_key) as client:
            assert client.post("/v1/auth/oidc/nonce").status_code == 503
    finally:
        _shutdown(app_no_key)

    # Enabled OIDC without API key fails closed at app creation.
    cfg_enabled = JarvisConfig()
    cfg_enabled.security = SecurityConfig(
        enabled=True,
        audit_log_path=str(tmp_path / "audit2.db"),
        oidc=_oidc_cfg(),
    )
    with pytest.raises(RuntimeError, match="api_key"):
        create_app(_StubEngine(), "test-model", config=cfg_enabled, api_key="")


def test_oidc_nonce_endpoint_auth_standalone_and_strict_body():
    from fastapi import FastAPI
    from openjarvis.server.oidc_auth import oidc_auth_router

    api_key = "oj_sk_nonce_standalone_secret"
    resolver = build_oidc_user_resolver(
        _oidc_cfg(),
        token_verifier=_FakeTokenVerifier({}),
        nonce_registry=NonceRegistry(ttl_seconds=45, max_nonces=10),
    )
    assert resolver is not None

    # Standalone app (no AuthMiddleware) proves handler-level defense-in-depth.
    bare = FastAPI()
    bare.include_router(oidc_auth_router)
    bare.state.approval_user_resolver = resolver
    bare.state.api_key = ""

    with TestClient(bare) as client:
        # Missing server api_key config -> 503.
        assert (
            client.post(
                "/v1/auth/oidc/nonce",
                headers={"Authorization": f"Bearer {api_key}"},
            ).status_code
            == 503
        )

        bare.state.api_key = api_key
        # Missing, wrong-scheme, and invalid API keys -> 401.
        for bad_headers in (
            {},
            {"Authorization": f"Basic {api_key}"},
            {"Authorization": "Bearer wrong-key"},
        ):
            r_bad = client.post("/v1/auth/oidc/nonce", headers=bad_headers)
            assert r_bad.status_code == 401
            assert api_key not in r_bad.text

        # Caller-supplied parameters rejected (422).
        r_extra = client.post(
            "/v1/auth/oidc/nonce",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"ttl_seconds": 9999},
        )
        assert r_extra.status_code == 422

        # Empty body and {} succeed with no-store headers.
        for kwargs in ({}, {"json": {}}):
            r_ok = client.post(
                "/v1/auth/oidc/nonce",
                headers={"Authorization": f"Bearer {api_key}"},
                **kwargs,
            )
            assert r_ok.status_code == 200
            assert "no-store" in r_ok.headers.get("cache-control", "")
            assert r_ok.headers.get("pragma") == "no-cache"
            data = r_ok.json()
            assert set(data.keys()) == {"nonce", "expires_in"}
            assert data["expires_in"] == 45
            assert len(data["nonce"]) >= 16
            assert api_key not in r_ok.text


def test_oidc_nonce_endpoint_expiry_replay_and_full_app_logging(tmp_path, caplog):
    import logging

    clock = {"t": 1000.0}
    nonces = NonceRegistry(ttl_seconds=30, max_nonces=5, monotonic=lambda: clock["t"])
    issued_tokens: dict[str, dict[str, Any]] = {}
    verifier = _FakeTokenVerifier(issued_tokens)

    resolver = build_oidc_user_resolver(
        _oidc_cfg(),
        token_verifier=verifier,
        nonce_registry=nonces,
    )
    assert resolver is not None

    api_key = "oj_sk_nonce_flow_secret_value"
    app = create_app(
        _StubEngine(),
        "test-model",
        approval_user_resolver=resolver,
        api_key=api_key,
    )
    headers = {"Authorization": f"Bearer {api_key}"}

    class _Req:
        def __init__(self, tok: str):
            self.headers = {"X-OpenJarvis-User-Token": tok}

    try:
        with caplog.at_level(logging.DEBUG), TestClient(app) as client:
            # Issue nonce 1 -> valid once, replay fails.
            r1 = client.post("/v1/auth/oidc/nonce", headers=headers)
            assert r1.status_code == 200
            nonce1 = r1.json()["nonce"]
            assert r1.json()["expires_in"] == 30
            verifier._tokens["tok-1"] = {
                "iss": "https://idp.example.com",
                "aud": "nova-jarvis-desktop",
                "sub": "sub-alice",
                "nonce": nonce1,
            }
            user1 = resolver(_Req("tok-1"))
            assert user1 is not None and user1.user_id == "alice"
            assert resolver(_Req("tok-1")) is None  # replay rejected

            # Issue nonce 2 -> expire before use -> rejected.
            r2 = client.post("/v1/auth/oidc/nonce", headers=headers)
            assert r2.status_code == 200
            nonce2 = r2.json()["nonce"]
            verifier._tokens["tok-2"] = {
                "iss": "https://idp.example.com",
                "aud": "nova-jarvis-desktop",
                "sub": "sub-alice",
                "nonce": nonce2,
            }
            clock["t"] = 1031.0
            assert resolver(_Req("tok-2")) is None  # expired rejected

            # Ensure neither API key, tokens, nor nonces appear in logs.
            log_text = caplog.text
            for secret in (api_key, nonce1, nonce2, "tok-1", "tok-2"):
                assert secret not in log_text
    finally:
        _shutdown(app)


def test_oidc_nonce_endpoint_concurrent_issue_and_single_use_consume():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    nonces = NonceRegistry(ttl_seconds=60, max_nonces=100)
    resolver = build_oidc_user_resolver(
        _oidc_cfg(),
        token_verifier=_FakeTokenVerifier({}),
        nonce_registry=nonces,
    )
    assert resolver is not None

    api_key = "oj_sk_nonce_concurrency_key"
    app = create_app(
        _StubEngine(),
        "test-model",
        approval_user_resolver=resolver,
        api_key=api_key,
    )
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        with TestClient(app) as client:
            # Concurrent issuance yields distinct nonces with zero errors.
            def _issue(_i: int) -> str:
                r = client.post("/v1/auth/oidc/nonce", headers=headers)
                assert r.status_code == 200
                return r.json()["nonce"]

            with ThreadPoolExecutor(max_workers=8) as pool:
                issued = list(pool.map(_issue, range(24)))
            assert len(issued) == 24
            assert len(set(issued)) == 24

            # Concurrent consumption of the same nonce succeeds exactly once.
            target = client.post("/v1/auth/oidc/nonce", headers=headers).json()["nonce"]
            barrier = threading.Barrier(12)

            def _race(_i: int) -> bool:
                barrier.wait()
                return nonces.consume(target)

            with ThreadPoolExecutor(max_workers=12) as pool:
                results = list(pool.map(_race, range(12)))
            assert results.count(True) == 1
            assert results.count(False) == 11
    finally:
        _shutdown(app)


# ---------------------------------------------------------------------------
# Security review regression tests (HIGH 1-2, MEDIUM 3-5, LOW 6-8)
# ---------------------------------------------------------------------------


def test_async_approval_route_does_not_block_event_loop(tmp_path, monkeypatch):
    import threading
    import httpx
    from openjarvis.server.task_routes import AuthenticatedUser

    ensure_registries_populated()
    key_path = tmp_path / "approval.key"
    key_path.write_bytes(bytes((31 + i * 9) % 256 for i in range(32)))
    os.chmod(key_path, 0o600)

    cfg = JarvisConfig()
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
            key_path=str(key_path),
            trusted_approvers=["alice"],
        ),
    )
    cfg.tasks = TasksConfig(
        enabled=True,
        db_path=str(tmp_path / "tasks.db"),
        allowed_tools=["think", "shell_exec"],
    )
    policy = CapabilityPolicy(default_deny=True)
    policy.grant("agent-1", Capability.CODE_EXECUTE)
    limiter = RateLimiter(RateLimitConfig(requests_per_minute=120, burst_size=20, enabled=True))

    entered = threading.Event()
    release = threading.Event()

    def _blocking_resolver(_request):
        entered.set()
        release.wait(timeout=5.0)
        return AuthenticatedUser(user_id="alice")

    api_key = "oj_sk_event_loop_test_key"
    app = create_app(
        _StubEngine([_shell_plan("echo ok")]),
        "test-model",
        config=cfg,
        bus=EventBus(record_history=False),
        capability_policy=policy,
        rate_limiter=limiter,
        approval_user_resolver=_blocking_resolver,
        api_key=api_key,
    )
    headers = {"Authorization": f"Bearer {api_key}"}

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            created = await client.post(
                "/v1/tasks",
                headers=headers,
                json={"user_request": "Test loop", "agent_id": "agent-1"},
            )
            tid = created.json()["snapshot"]["task_id"]

            approval_task = asyncio.create_task(
                client.post(f"/v1/tasks/{tid}/approve", headers=headers, json={})
            )
            for _ in range(100):
                if entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert entered.is_set()

            # While resolver is blocked in worker thread, other routes stay responsive.
            chat = await asyncio.wait_for(
                client.post(
                    "/v1/chat/completions",
                    headers=headers,
                    json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
                ),
                timeout=1.5,
            )
            assert chat.status_code == 200
            release.set()
            r_app = await asyncio.wait_for(approval_task, timeout=5.0)
            assert r_app.status_code == 200

    try:
        asyncio.run(_run())
    finally:
        release.set()
        _shutdown(app)


def test_pyjwt_jwks_failure_cooldown_and_warm_cache_isolation(monkeypatch):
    import jwt
    from openjarvis.server.oidc_auth import PyJWTTokenVerifier

    rsa_priv, _, _, _, jwks = _make_rsa_and_ec_keys()
    clock = {"t": 100.0}
    verifier = PyJWTTokenVerifier(
        jwks_uri="https://idp.example.com/.well-known/jwks.json",
        cache_ttl_seconds=300,
        failure_cooldown_seconds=30.0,
        monotonic=lambda: clock["t"],
    )

    state = {"calls": 0, "mode": "error"}

    def _fetch():
        state["calls"] += 1
        if state["mode"] == "error":
            raise OSError("network down")
        if state["mode"] == "empty":
            return {"keys": []}
        return jwks

    monkeypatch.setattr(verifier._jwk_client, "fetch_data", _fetch)
    valid_tok = jwt.encode(
        _build_claims(), rsa_priv, algorithm="RS256", headers={"kid": "rsa-1"}
    )
    unknown_tok = jwt.encode(
        _build_claims(), rsa_priv, algorithm="RS256", headers={"kid": "unknown-kid"}
    )

    # Cold network failure enters cooldown: repeated calls do not re-fetch.
    for _ in range(5):
        assert (
            verifier.verify(
                valid_tok,
                expected_issuer="https://idp.example.com",
                expected_audience="nova-jarvis-desktop",
                allowed_algorithms=("RS256",),
                leeway_seconds=30,
            )
            is None
        )
    assert state["calls"] == 1

    # After cooldown elapses, empty JWKS is retried and also triggers cooldown.
    clock["t"] = 131.0
    state["mode"] = "empty"
    for _ in range(3):
        assert (
            verifier.verify(
                valid_tok,
                expected_issuer="https://idp.example.com",
                expected_audience="nova-jarvis-desktop",
                allowed_algorithms=("RS256",),
                leeway_seconds=30,
            )
            is None
        )
    assert state["calls"] == 2

    # After cooldown elapses again, valid JWKS succeeds and warms cache.
    clock["t"] = 162.0
    state["mode"] = "ok"
    assert (
        verifier.verify(
            valid_tok,
            expected_issuer="https://idp.example.com",
            expected_audience="nova-jarvis-desktop",
            allowed_algorithms=("RS256",),
            leeway_seconds=30,
        )
        is not None
    )
    assert state["calls"] == 3

    # Failing refresh for unknown kid does NOT break warm-cache valid known kid.
    state["mode"] = "error"
    clock["t"] = 200.0  # past PyJWKClient 30s success cooldown
    assert (
        verifier.verify(
            unknown_tok,
            expected_issuer="https://idp.example.com",
            expected_audience="nova-jarvis-desktop",
            allowed_algorithms=("RS256",),
            leeway_seconds=30,
        )
        is None
    )
    assert state["calls"] == 4
    # Second unknown-kid call hits failure cooldown without re-fetching.
    assert (
        verifier.verify(
            unknown_tok,
            expected_issuer="https://idp.example.com",
            expected_audience="nova-jarvis-desktop",
            allowed_algorithms=("RS256",),
            leeway_seconds=30,
        )
        is None
    )
    assert state["calls"] == 4
    # Warm-cache valid token still succeeds!
    assert (
        verifier.verify(
            valid_tok,
            expected_issuer="https://idp.example.com",
            expected_audience="nova-jarvis-desktop",
            allowed_algorithms=("RS256",),
            leeway_seconds=30,
        )
        is not None
    )


def test_oidc_nonce_endpoint_rate_limit_capacity_and_strict_api_key():
    from concurrent.futures import ThreadPoolExecutor
    from fastapi import FastAPI
    from openjarvis.security.rate_limiter import TokenBucket
    from openjarvis.server.oidc_auth import OIDCUserResolver, oidc_auth_router

    api_key = "oj_sk_nonce_rate_limit_key"
    nonces = NonceRegistry(ttl_seconds=60, max_nonces=2)
    bucket = TokenBucket(rate=0.0, capacity=3)
    resolver = OIDCUserResolver(
        config=validate_oidc_config(_oidc_cfg()),
        verifier=_FakeTokenVerifier({}),
        nonce_registry=nonces,
        nonce_rate_limiter=bucket,
    )

    bare = FastAPI()
    bare.include_router(oidc_auth_router)
    bare.state.approval_user_resolver = resolver
    headers = {"Authorization": f"Bearer {api_key}"}

    with TestClient(bare) as client:
        # Strict API-key validation rejects whitespace/control chars.
        for bad_key in ("   ", " key", "key ", "key\n", "key\x7f"):
            bare.state.api_key = bad_key
            assert (
                client.post(
                    "/v1/auth/oidc/nonce",
                    headers={"Authorization": f"Bearer {bad_key}"},
                ).status_code
                == 503
            )

        bare.state.api_key = api_key
        # Unauthenticated calls fail 401 and do NOT consume rate-limit tokens.
        for _ in range(5):
            assert (
                client.post(
                    "/v1/auth/oidc/nonce",
                    headers={"Authorization": "Bearer wrong"},
                ).status_code
                == 401
            )

        # First 2 succeed, 3rd hits registry capacity (503, no eviction), 4th hits 429.
        r1 = client.post("/v1/auth/oidc/nonce", headers=headers)
        r2 = client.post("/v1/auth/oidc/nonce", headers=headers)
        assert r1.status_code == 200 and r2.status_code == 200
        n1, n2 = r1.json()["nonce"], r2.json()["nonce"]

        r_cap = client.post("/v1/auth/oidc/nonce", headers=headers)
        assert r_cap.status_code == 503
        assert "no-store" in r_cap.headers.get("cache-control", "")
        assert "retry-after" in r_cap.headers

        r_429 = client.post("/v1/auth/oidc/nonce", headers=headers)
        assert r_429.status_code == 429
        assert "no-store" in r_429.headers.get("cache-control", "")
        assert "retry-after" in r_429.headers

        # Unexpired nonces n1 and n2 were NOT evicted.
        assert nonces.consume(n1) is True
        assert nonces.consume(n2) is True

    # Concurrent flood respects burst cap strictly.
    flood_bucket = TokenBucket(rate=0.0, capacity=5)
    flood_nonces = NonceRegistry(ttl_seconds=60, max_nonces=50)
    bare.state.approval_user_resolver = OIDCUserResolver(
        config=validate_oidc_config(_oidc_cfg()),
        verifier=_FakeTokenVerifier({}),
        nonce_registry=flood_nonces,
        nonce_rate_limiter=flood_bucket,
    )
    with TestClient(bare) as client:
        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(
                pool.map(
                    lambda _: client.post("/v1/auth/oidc/nonce", headers=headers).status_code,
                    range(15),
                )
            )
    assert statuses.count(200) == 5
    assert statuses.count(429) == 10


def test_oidc_azp_validation_rules():
    nonces = NonceRegistry(ttl_seconds=60)
    verifier = _FakeTokenVerifier({})
    resolver = build_oidc_user_resolver(
        _oidc_cfg(),
        token_verifier=verifier,
        nonce_registry=nonces,
    )
    assert resolver is not None

    class _Req:
        def __init__(self, tok: str):
            self.headers = {"X-OpenJarvis-User-Token": tok}

    cases = [
        ("multi-no-azp", ["other", "nova-jarvis-desktop"], None, False),
        ("multi-wrong-azp", ["other", "nova-jarvis-desktop"], "other", False),
        ("multi-ok-azp", ["other", "nova-jarvis-desktop"], "nova-jarvis-desktop", True),
        ("single-wrong-azp", "nova-jarvis-desktop", "other", False),
        ("single-non-str-azp", "nova-jarvis-desktop", 123, False),
        ("single-ok-azp", "nova-jarvis-desktop", "nova-jarvis-desktop", True),
        ("single-no-azp", "nova-jarvis-desktop", None, True),
    ]
    for tok, aud, azp, expected in cases:
        claims: dict[str, Any] = {
            "iss": "https://idp.example.com",
            "aud": aud,
            "sub": "sub-alice",
            "nonce": nonces.issue(),
        }
        if azp is not None:
            claims["azp"] = azp
        verifier._tokens[tok] = claims
        user = resolver(_Req(tok))
        if expected:
            assert user is not None and user.user_id == "alice", tok
        else:
            assert user is None, tok


def test_pyjwt_rejects_non_finite_claims_and_pins_algorithm(monkeypatch):
    import jwt
    from openjarvis.server.oidc_auth import PyJWTTokenVerifier

    rsa_priv, _, _, _, jwks = _make_rsa_and_ec_keys()
    verifier = PyJWTTokenVerifier(
        jwks_uri="https://idp.example.com/.well-known/jwks.json",
        cache_ttl_seconds=300,
    )
    monkeypatch.setattr(verifier._jwk_client, "fetch_data", lambda: jwks)

    tok = jwt.encode(
        _build_claims(), rsa_priv, algorithm="RS256", headers={"kid": "rsa-1"}
    )

    # Pin jwt.decode algorithms to [alg] (not full allowed_algorithms tuple).
    seen_algs: list[Any] = []
    real_decode = verifier._jwt.decode

    def _spy_decode(*args, **kwargs):
        seen_algs.append(kwargs.get("algorithms"))
        return real_decode(*args, **kwargs)

    monkeypatch.setattr(verifier._jwt, "decode", _spy_decode)
    assert (
        verifier.verify(
            tok,
            expected_issuer="https://idp.example.com",
            expected_audience="nova-jarvis-desktop",
            allowed_algorithms=("RS256", "ES256"),
            leeway_seconds=30,
        )
        is not None
    )
    assert seen_algs == [["RS256"]]

    # Non-finite exp/iat/nbf claims fail closed.
    now = int(time.time())
    for field in ("exp", "iat", "nbf"):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad_claims = {
                "iss": "https://idp.example.com",
                "aud": "nova-jarvis-desktop",
                "sub": "sub-alice",
                "exp": now + 300,
                "iat": now,
            }
            bad_claims[field] = bad_val
            monkeypatch.setattr(verifier._jwt, "decode", lambda *a, c=bad_claims, **k: c)
            assert (
                verifier.verify(
                    tok,
                    expected_issuer="https://idp.example.com",
                    expected_audience="nova-jarvis-desktop",
                    allowed_algorithms=("RS256",),
                    leeway_seconds=30,
                )
                is None
            )


def test_oidc_only_app_fails_closed_when_auth_middleware_init_fails(
    tmp_path, monkeypatch
):
    from fastapi import FastAPI
    import openjarvis.server.auth_middleware as auth_mod

    orig_add_middleware = FastAPI.add_middleware

    def _boom_add_middleware(self, middleware_class, **options):
        if middleware_class is auth_mod.AuthMiddleware:
            raise RuntimeError("middleware boom")
        return orig_add_middleware(self, middleware_class, **options)

    monkeypatch.setattr(FastAPI, "add_middleware", _boom_add_middleware)

    cfg = JarvisConfig()
    cfg.security = SecurityConfig(
        enabled=True,
        audit_log_path=str(tmp_path / "audit.db"),
        oidc=_oidc_cfg(),
    )
    with pytest.raises(RuntimeError, match="AuthMiddleware"):
        create_app(
            _StubEngine(),
            "test-model",
            config=cfg,
            api_key="oj_sk_oidc_only_auth_fail",
        )

    # With both OIDC and Tasks disabled, existing non-fatal behavior is preserved.
    cfg_off = JarvisConfig()
    cfg_off.security = SecurityConfig(
        enabled=True,
        audit_log_path=str(tmp_path / "audit2.db"),
        oidc=OIDCAuthConfig(enabled=False),
    )
    app = create_app(
        _StubEngine(),
        "test-model",
        config=cfg_off,
        api_key="oj_sk_disabled_key",
    )
    _shutdown(app)
