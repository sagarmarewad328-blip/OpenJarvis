"""OIDC individual-user identity integration boundary for task approvals.

Design invariants:
- Keeps individual-user identity strictly separate from the shared API key
  (rejects ``header_name="Authorization"``).
- Never hand-rolls RSA/ECDSA JWT cryptography: delegates token signature and
  claim verification to an established JWT library (PyJWT + ``cryptography``)
  or an explicitly injected :class:`OIDCTokenVerifier` implementation.
- Explicit asymmetric algorithm allowlist only (never ``none`` or ``HS*``).
- Requires ``https://`` issuer and JWKS URLs without credentials, queries, or
  fragments.
- Validates ``iss``, ``aud``, ``exp``, ``iat``, ``sub``, and (when enabled) a
  server-issued single-use ``nonce`` from :class:`NonceRegistry`.
- Maps verified subjects strictly via an explicit ``subject_to_approver``
  table; never trusts caller-supplied approver IDs or unsigned headers.
- Never logs or echoes raw identity tokens in errors, ``repr()``, or responses.
"""

from __future__ import annotations

import hmac
import math
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from openjarvis.security.rate_limiter import TokenBucket
from openjarvis.server.auth_middleware import _api_keys_match, _is_valid_api_key
from openjarvis.server.task_routes import AuthenticatedUser
from openjarvis.tasks.approval import (
    MAX_APPROVER_ID_CHARS,
    _has_control_chars,
    _is_strict_int,
    _validate_identifier,
)

ALLOWED_OIDC_ALGORITHMS = frozenset(
    {"RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "EdDSA"}
)
DEFAULT_OIDC_HEADER_NAME = "X-OpenJarvis-User-Token"
MAX_OIDC_TOKEN_CHARS = 16_384
MAX_LEEWAY_SECONDS = 120
MIN_JWKS_CACHE_TTL_SECONDS = 30
MAX_JWKS_CACHE_TTL_SECONDS = 3_600
DEFAULT_NONCE_TTL_SECONDS = 300
DEFAULT_MAX_PENDING_NONCES = 10_000
DEFAULT_NONCE_RATE_PER_MINUTE = 60
DEFAULT_NONCE_BURST_SIZE = 30
MAX_SUBJECT_CHARS = 256

_SAFE_HEADER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]{0,63}$")
_SAFE_CODE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_SAFE_NONCE_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")


class OIDCConfigError(RuntimeError):
    """Sanitized fail-closed configuration error for OIDC authentication."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code if _SAFE_CODE_RE.fullmatch(code) else "oidc_config_error"
        super().__init__(message[:512])


@runtime_checkable
class OIDCTokenVerifier(Protocol):
    """Protocol implemented by PyJWT-backed or test OIDC token verifiers."""

    def verify(
        self,
        token: str,
        *,
        expected_issuer: str,
        expected_audience: str,
        allowed_algorithms: tuple[str, ...],
        leeway_seconds: int,
    ) -> Optional[Mapping[str, Any]]:
        """Return verified claims mapping on success, or ``None`` on failure."""


@dataclass(frozen=True)
class ValidatedOIDCConfig:
    """Validated, immutable OIDC configuration."""

    issuer: str
    audience: str
    jwks_uri: str
    header_name: str
    allowed_algorithms: tuple[str, ...]
    leeway_seconds: int
    jwks_cache_ttl_seconds: int
    require_nonce: bool
    subject_to_approver: tuple[tuple[str, str], ...]

    def __repr__(self) -> str:
        return (
            f"ValidatedOIDCConfig(issuer={self.issuer!r}, "
            f"header_name={self.header_name!r}, "
            f"mapped_subjects={len(self.subject_to_approver)})"
        )


def _validate_https_url(value: Any, label: str) -> str:
    if (
        type(value) is not str
        or not value.strip()
        or value != value.strip()
        or _has_control_chars(value)
    ):
        raise OIDCConfigError("invalid_url", f"OIDC {label} must be an HTTPS URL")
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise OIDCConfigError(
            "invalid_url",
            f"OIDC {label} must be an HTTPS URL without credentials, query, or fragment",
        )
    return value


def validate_oidc_config(config: Any) -> ValidatedOIDCConfig:
    """Strictly validate an ``OIDCAuthConfig`` instance; fails closed on unsafe settings."""
    enabled = getattr(config, "enabled", None)
    if type(enabled) is not bool:
        raise OIDCConfigError("invalid_config", "OIDC enabled setting must be a boolean")
    if not enabled:
        raise OIDCConfigError("disabled", "OIDC authentication is disabled")

    issuer = _validate_https_url(getattr(config, "issuer", ""), "issuer")
    audience = getattr(config, "audience", "")
    try:
        clean_audience = _validate_identifier(audience, "audience", max_len=256)
    except ValueError:
        raise OIDCConfigError("invalid_audience", "OIDC audience is invalid") from None

    raw_jwks_uri = getattr(config, "jwks_uri", "")
    if type(raw_jwks_uri) is not str:
        raise OIDCConfigError("invalid_url", "OIDC jwks_uri must be a string")
    jwks_uri = _validate_https_url(raw_jwks_uri, "jwks_uri") if raw_jwks_uri else ""

    header_name = getattr(config, "header_name", DEFAULT_OIDC_HEADER_NAME)
    if type(header_name) is not str or not _SAFE_HEADER_RE.fullmatch(header_name):
        raise OIDCConfigError("invalid_header", "OIDC header_name is invalid")
    if header_name.lower() == "authorization":
        raise OIDCConfigError(
            "invalid_header",
            "OIDC header_name must be separate from the Authorization API key header",
        )

    raw_algs = getattr(config, "allowed_algorithms", None)
    if not isinstance(raw_algs, (list, tuple)) or not raw_algs:
        raise OIDCConfigError(
            "invalid_algorithms",
            "OIDC allowed_algorithms must be a non-empty list",
        )
    clean_algs: list[str] = []
    seen_algs: set[str] = set()
    for alg in raw_algs:
        if type(alg) is not str or alg not in ALLOWED_OIDC_ALGORITHMS:
            raise OIDCConfigError(
                "invalid_algorithms",
                "OIDC allowed_algorithms permits asymmetric algorithms only",
            )
        if alg not in seen_algs:
            seen_algs.add(alg)
            clean_algs.append(alg)

    leeway = getattr(config, "leeway_seconds", 30)
    if not _is_strict_int(leeway) or not (0 <= leeway <= MAX_LEEWAY_SECONDS):
        raise OIDCConfigError(
            "invalid_leeway",
            f"OIDC leeway_seconds must be an integer in 0..{MAX_LEEWAY_SECONDS}",
        )

    jwks_ttl = getattr(config, "jwks_cache_ttl_seconds", 300)
    if not _is_strict_int(jwks_ttl) or not (
        MIN_JWKS_CACHE_TTL_SECONDS <= jwks_ttl <= MAX_JWKS_CACHE_TTL_SECONDS
    ):
        raise OIDCConfigError(
            "invalid_jwks_ttl",
            f"OIDC jwks_cache_ttl_seconds must be in {MIN_JWKS_CACHE_TTL_SECONDS}..{MAX_JWKS_CACHE_TTL_SECONDS}",
        )

    require_nonce = getattr(config, "require_nonce", True)
    if type(require_nonce) is not bool:
        raise OIDCConfigError(
            "invalid_config",
            "OIDC require_nonce setting must be a boolean",
        )

    raw_map = getattr(config, "subject_to_approver", None)
    if not isinstance(raw_map, Mapping) or not raw_map:
        raise OIDCConfigError(
            "invalid_mapping",
            "OIDC subject_to_approver must be a non-empty mapping",
        )
    clean_pairs: list[tuple[str, str]] = []
    for raw_sub, raw_approver in raw_map.items():
        try:
            sub = _validate_identifier(raw_sub, "subject", max_len=MAX_SUBJECT_CHARS)
            approver = _validate_identifier(
                raw_approver, "approver_id", max_len=MAX_APPROVER_ID_CHARS
            )
        except ValueError:
            raise OIDCConfigError(
                "invalid_mapping",
                "OIDC subject_to_approver contains an invalid identifier",
            ) from None
        clean_pairs.append((sub, approver))

    return ValidatedOIDCConfig(
        issuer=issuer,
        audience=clean_audience,
        jwks_uri=jwks_uri,
        header_name=header_name,
        allowed_algorithms=tuple(clean_algs),
        leeway_seconds=leeway,
        jwks_cache_ttl_seconds=jwks_ttl,
        require_nonce=require_nonce,
        subject_to_approver=tuple(clean_pairs),
    )


class NonceCapacityError(RuntimeError):
    """Raised when ``NonceRegistry`` is full and cannot accept new nonces safely."""


class NonceRegistry:
    """Bounded, TTL-scoped, single-use registry for server-issued OIDC nonces."""

    def __init__(
        self,
        *,
        ttl_seconds: int = DEFAULT_NONCE_TTL_SECONDS,
        max_nonces: int = DEFAULT_MAX_PENDING_NONCES,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not _is_strict_int(ttl_seconds) or not (1 <= ttl_seconds <= 3_600):
            raise ValueError("ttl_seconds must be an integer in 1..3600")
        if not _is_strict_int(max_nonces) or not (1 <= max_nonces <= 100_000):
            raise ValueError("max_nonces must be an integer in 1..100000")
        self._ttl = float(ttl_seconds)
        self._max_nonces = max_nonces
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._pending: OrderedDict[str, float] = OrderedDict()

    @property
    def ttl_seconds(self) -> int:
        return int(self._ttl)

    def _prune_locked(self, now: float) -> None:
        while self._pending:
            oldest_nonce, oldest_exp = next(iter(self._pending.items()))
            if now < oldest_exp:
                break
            del self._pending[oldest_nonce]

    def issue(self) -> str:
        """Issue and register a fresh server-generated single-use nonce.

        Never evicts unexpired nonces; raises :class:`NonceCapacityError` when
        capacity is reached after pruning expired entries.
        """
        nonce = secrets.token_urlsafe(24)
        with self._lock:
            now = self._monotonic()
            self._prune_locked(now)
            if len(self._pending) >= self._max_nonces:
                raise NonceCapacityError("Nonce registry is at capacity")
            self._pending[nonce] = now + self._ttl
        return nonce

    def consume(self, nonce: Any) -> bool:
        """Atomically verify and consume a server-issued nonce exactly once."""
        if type(nonce) is not str or not _SAFE_NONCE_RE.fullmatch(nonce):
            return False
        with self._lock:
            now = self._monotonic()
            self._prune_locked(now)
            exp = self._pending.pop(nonce, None)
            if exp is None or now >= exp:
                return False
            return True


DEFAULT_JWKS_TIMEOUT_SECONDS = 5.0
DEFAULT_JWKS_FAILURE_COOLDOWN_SECONDS = 30.0
MAX_JWKS_TIMEOUT_SECONDS = 30.0
MAX_JWKS_FAILURE_COOLDOWN_SECONDS = 300.0
_FORBIDDEN_HEADER_PARAMS = frozenset({"jwk", "jku", "x5u", "x5c"})


def _build_cooldown_jwk_client(
    py_jwk_client_cls: Any,
    *,
    jwks_uri: str,
    cache_ttl_seconds: int,
    timeout_seconds: float,
    failure_cooldown_seconds: float,
    monotonic: Callable[[], float],
) -> Any:
    """Wrap ``PyJWKClient`` with bounded negative-cache cooldown on failed fetches."""

    class _CooldownPyJWKClient(py_jwk_client_cls):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            super().__init__(
                jwks_uri,
                cache_jwk_set=True,
                lifespan=cache_ttl_seconds,
                timeout=timeout_seconds,
            )
            self._failure_cooldown_seconds = float(failure_cooldown_seconds)
            self._monotonic = monotonic
            self._cooldown_lock = threading.Lock()
            self._last_failed_fetch: Optional[float] = None

        def get_jwk_set(self, refresh: bool = False) -> Any:
            if not refresh and self.jwk_set_cache is not None:
                cached = self.jwk_set_cache.get()
                if cached is not None:
                    return cached

            with self._cooldown_lock:
                if (
                    self._failure_cooldown_seconds > 0.0
                    and self._last_failed_fetch is not None
                    and self._monotonic() - self._last_failed_fetch
                    < self._failure_cooldown_seconds
                ):
                    raise RuntimeError("JWKS fetch is cooling down after failure")

            try:
                jwk_set = super().get_jwk_set(refresh=refresh)
            except Exception:
                with self._cooldown_lock:
                    self._last_failed_fetch = self._monotonic()
                raise
            if not getattr(jwk_set, "keys", None):
                with self._cooldown_lock:
                    self._last_failed_fetch = self._monotonic()
                raise RuntimeError("JWKS endpoint returned no keys")
            with self._cooldown_lock:
                self._last_failed_fetch = None
            return jwk_set

    return _CooldownPyJWKClient()


class PyJWTTokenVerifier:
    """``OIDCTokenVerifier`` backed by PyJWT + ``cryptography`` and JWKS caching."""

    def __init__(
        self,
        *,
        jwks_uri: str,
        cache_ttl_seconds: int,
        timeout_seconds: float = DEFAULT_JWKS_TIMEOUT_SECONDS,
        failure_cooldown_seconds: float = DEFAULT_JWKS_FAILURE_COOLDOWN_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        try:
            import jwt  # type: ignore[import-not-found]
            from jwt import PyJWKClient  # type: ignore[import-not-found]
        except ImportError:
            raise OIDCConfigError(
                "missing_dependency",
                "OIDC authentication requires PyJWT with cryptography support",
            ) from None
        if not jwks_uri:
            raise OIDCConfigError(
                "missing_jwks_uri",
                "Explicit HTTPS jwks_uri is required for PyJWT verification",
            )
        _validate_https_url(jwks_uri, "jwks_uri")
        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or not (0.0 < float(timeout_seconds) <= MAX_JWKS_TIMEOUT_SECONDS)
        ):
            raise OIDCConfigError(
                "invalid_jwks_timeout",
                f"OIDC JWKS timeout must be in (0, {MAX_JWKS_TIMEOUT_SECONDS}]",
            )
        if (
            type(failure_cooldown_seconds) not in (int, float)
            or not math.isfinite(failure_cooldown_seconds)
            or not (
                0.0
                <= float(failure_cooldown_seconds)
                <= MAX_JWKS_FAILURE_COOLDOWN_SECONDS
            )
        ):
            raise OIDCConfigError(
                "invalid_jwks_cooldown",
                f"OIDC JWKS failure cooldown must be in 0..{MAX_JWKS_FAILURE_COOLDOWN_SECONDS}",
            )
        self._jwt = jwt
        self._jwk_client = _build_cooldown_jwk_client(
            PyJWKClient,
            jwks_uri=jwks_uri,
            cache_ttl_seconds=cache_ttl_seconds,
            timeout_seconds=float(timeout_seconds),
            failure_cooldown_seconds=float(failure_cooldown_seconds),
            monotonic=monotonic,
        )

    @staticmethod
    def _key_matches_algorithm(key: Any, alg: str) -> bool:
        try:
            from cryptography.hazmat.primitives.asymmetric import ec, ed448, ed25519, rsa
        except ImportError:
            return False
        if alg.startswith("RS"):
            return isinstance(key, rsa.RSAPublicKey)
        if alg.startswith("ES"):
            return isinstance(key, ec.EllipticCurvePublicKey)
        if alg == "EdDSA":
            return isinstance(key, (ed25519.Ed25519PublicKey, ed448.Ed448PublicKey))
        return False

    def verify(
        self,
        token: str,
        *,
        expected_issuer: str,
        expected_audience: str,
        allowed_algorithms: tuple[str, ...],
        leeway_seconds: int,
    ) -> Optional[Mapping[str, Any]]:
        if (
            type(token) is not str
            or not token
            or len(token) > MAX_OIDC_TOKEN_CHARS
            or not allowed_algorithms
            or any(alg not in ALLOWED_OIDC_ALGORITHMS for alg in allowed_algorithms)
        ):
            return None
        try:
            header = self._jwt.get_unverified_header(token)
            if not isinstance(header, Mapping):
                return None
            if any(param in header for param in _FORBIDDEN_HEADER_PARAMS):
                return None
            alg = header.get("alg")
            if type(alg) is not str or alg not in allowed_algorithms:
                return None
            kid = header.get("kid")
            if type(kid) is not str or not kid.strip() or kid != kid.strip():
                return None

            signing_key = self._jwk_client.get_signing_key_from_jwt(token)
            if signing_key is None or not self._key_matches_algorithm(
                signing_key.key, alg
            ):
                return None

            claims = self._jwt.decode(
                token,
                signing_key.key,
                algorithms=[alg],
                audience=expected_audience,
                issuer=expected_issuer,
                leeway=leeway_seconds,
                options={
                    "require": ["exp", "iat", "iss", "aud", "sub"],
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_nbf": True,
                    "verify_iss": True,
                    "verify_aud": True,
                },
            )
            if not isinstance(claims, Mapping):
                return None
            now_ts = time.time()
            exp = claims.get("exp")
            if type(exp) not in (int, float) or not math.isfinite(exp):
                return None
            iat = claims.get("iat")
            if (
                type(iat) not in (int, float)
                or not math.isfinite(iat)
                or iat > now_ts + leeway_seconds
            ):
                return None
            if "nbf" in claims:
                nbf = claims.get("nbf")
                if (
                    type(nbf) not in (int, float)
                    or not math.isfinite(nbf)
                    or nbf > now_ts + leeway_seconds
                ):
                    return None
        except Exception:
            return None
        return claims


class OIDCUserResolver:
    """FastAPI ``approval_user_resolver`` validating OIDC ID tokens fail-closed."""

    def __init__(
        self,
        *,
        config: ValidatedOIDCConfig,
        verifier: OIDCTokenVerifier,
        nonce_registry: Optional[NonceRegistry] = None,
        nonce_rate_limiter: Optional[TokenBucket] = None,
    ) -> None:
        if not isinstance(verifier, OIDCTokenVerifier):
            raise TypeError("verifier must implement OIDCTokenVerifier")
        self._config = config
        self._verifier = verifier
        self._nonce_registry = (
            nonce_registry if nonce_registry is not None else NonceRegistry()
        )
        self._nonce_rate_limiter = (
            nonce_rate_limiter
            if nonce_rate_limiter is not None
            else TokenBucket(
                rate=DEFAULT_NONCE_RATE_PER_MINUTE / 60.0,
                capacity=DEFAULT_NONCE_BURST_SIZE,
            )
        )

    def __repr__(self) -> str:
        return f"OIDCUserResolver(issuer={self._config.issuer!r})"

    @property
    def nonce_registry(self) -> NonceRegistry:
        return self._nonce_registry

    def allow_nonce_issue(self) -> tuple[bool, float]:
        """Consume one nonce-issuance rate-limit token."""
        return self._nonce_rate_limiter.consume(1)

    def _extract_token(self, request: Any) -> Optional[str]:
        headers = getattr(request, "headers", None)
        if headers is None:
            return None
        raw = headers.get(self._config.header_name, "")
        if type(raw) is not str or not raw:
            return None
        if raw.startswith("Bearer "):
            token = raw[len("Bearer ") :]
        elif raw.startswith("bearer "):
            token = raw[len("bearer ") :]
        else:
            token = raw
        if (
            not token
            or token != token.strip()
            or len(token) > MAX_OIDC_TOKEN_CHARS
            or _has_control_chars(token)
        ):
            return None
        return token

    def _map_subject(self, issuer: str, subject: str) -> Optional[str]:
        scoped = f"{issuer}|{subject}".encode("utf-8")
        plain = subject.encode("utf-8")
        # Prefer explicit issuer-scoped mapping over plain subject mapping.
        for key, approver in self._config.subject_to_approver:
            if hmac.compare_digest(key.encode("utf-8"), scoped):
                return approver
        for key, approver in self._config.subject_to_approver:
            if hmac.compare_digest(key.encode("utf-8"), plain):
                return approver
        return None

    def __call__(self, request: Any) -> Optional[AuthenticatedUser]:
        token = self._extract_token(request)
        if token is None:
            return None
        try:
            claims = self._verifier.verify(
                token,
                expected_issuer=self._config.issuer,
                expected_audience=self._config.audience,
                allowed_algorithms=self._config.allowed_algorithms,
                leeway_seconds=self._config.leeway_seconds,
            )
        except Exception:
            return None
        if not isinstance(claims, Mapping):
            return None

        iss = claims.get("iss")
        aud = claims.get("aud")
        sub = claims.get("sub")
        if type(iss) is not str or not hmac.compare_digest(
            iss.encode("utf-8"),
            self._config.issuer.encode("utf-8"),
        ):
            return None
        if type(aud) is str:
            aud_ok = hmac.compare_digest(
                aud.encode("utf-8"),
                self._config.audience.encode("utf-8"),
            )
        elif isinstance(aud, (list, tuple)) and all(type(x) is str for x in aud):
            aud_ok = any(
                hmac.compare_digest(
                    item.encode("utf-8"),
                    self._config.audience.encode("utf-8"),
                )
                for item in aud
            )
        else:
            aud_ok = False
        if not aud_ok:
            return None
        # OIDC Core 1.0 §3.1.3.7: require azp for multi-audience ID tokens and
        # validate it whenever present.
        is_multi_aud = isinstance(aud, (list, tuple)) and len(aud) > 1
        if "azp" in claims:
            azp = claims.get("azp")
            if type(azp) is not str or not hmac.compare_digest(
                azp.encode("utf-8"),
                self._config.audience.encode("utf-8"),
            ):
                return None
        elif is_multi_aud:
            return None
        try:
            clean_sub = _validate_identifier(sub, "sub", max_len=MAX_SUBJECT_CHARS)
        except ValueError:
            return None

        if self._config.require_nonce:
            nonce = claims.get("nonce")
            if not self._nonce_registry.consume(nonce):
                return None

        approver_id = self._map_subject(iss, clean_sub)
        if approver_id is None:
            return None
        return AuthenticatedUser(user_id=approver_id)


def build_oidc_user_resolver(
    config: Any,
    *,
    token_verifier: Optional[OIDCTokenVerifier] = None,
    nonce_registry: Optional[NonceRegistry] = None,
) -> Optional[OIDCUserResolver]:
    """Build a fail-closed :class:`OIDCUserResolver` when ``config.enabled`` is ``True``."""
    if config is None or getattr(config, "enabled", False) is False:
        return None
    validated = validate_oidc_config(config)
    verifier = (
        token_verifier
        if token_verifier is not None
        else PyJWTTokenVerifier(
            jwks_uri=validated.jwks_uri,
            cache_ttl_seconds=validated.jwks_cache_ttl_seconds,
        )
    )
    return OIDCUserResolver(
        config=validated,
        verifier=verifier,
        nonce_registry=nonce_registry,
    )


class OIDCNonceRequest(BaseModel):
    """Strict empty body schema forbidding caller-supplied nonce parameters."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


oidc_auth_router = APIRouter(prefix="/v1/auth/oidc", tags=["auth"])


@oidc_auth_router.post("/nonce")
async def issue_oidc_nonce(
    request: Request,
    payload: Optional[OIDCNonceRequest] = None,  # noqa: ARG001
) -> JSONResponse:
    """Issue a bounded, cryptographically random, single-use OIDC nonce.

    Enabled only when an :class:`OIDCUserResolver` is active on app state.
    Requires the existing shared API-key bearer authentication and never logs
    or returns tokens, keys, or registry internals.
    """
    resolver = getattr(request.app.state, "approval_user_resolver", None)
    if not isinstance(resolver, OIDCUserResolver):
        raise HTTPException(
            status_code=503,
            detail="OIDC authentication is not enabled",
        )

    expected_key = getattr(request.app.state, "api_key", "")
    if not _is_valid_api_key(expected_key):
        raise HTTPException(
            status_code=503,
            detail="API key authentication is not configured",
        )

    auth = request.headers.get("Authorization", "")
    scheme, _, token = auth.partition(" ")
    if not auth or scheme.lower() != "bearer" or not _api_keys_match(token, expected_key):
        raise HTTPException(status_code=401, detail="Invalid API key")

    allowed, wait_seconds = resolver.allow_nonce_issue()
    if not allowed:
        retry_after = (
            str(max(1, math.ceil(wait_seconds)))
            if math.isfinite(wait_seconds)
            else "60"
        )
        return JSONResponse(
            content={"detail": "Too many nonce requests"},
            status_code=429,
            headers={
                "Cache-Control": "no-store",
                "Pragma": "no-cache",
                "Retry-After": retry_after,
            },
        )

    try:
        nonce = resolver.nonce_registry.issue()
    except NonceCapacityError:
        return JSONResponse(
            content={"detail": "Nonce capacity temporarily exhausted"},
            status_code=503,
            headers={
                "Cache-Control": "no-store",
                "Pragma": "no-cache",
                "Retry-After": "10",
            },
        )
    return JSONResponse(
        content={
            "nonce": nonce,
            "expires_in": resolver.nonce_registry.ttl_seconds,
        },
        status_code=200,
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
        },
    )


__all__ = [
    "ALLOWED_OIDC_ALGORITHMS",
    "DEFAULT_JWKS_FAILURE_COOLDOWN_SECONDS",
    "DEFAULT_MAX_PENDING_NONCES",
    "DEFAULT_NONCE_BURST_SIZE",
    "DEFAULT_NONCE_RATE_PER_MINUTE",
    "DEFAULT_NONCE_TTL_SECONDS",
    "DEFAULT_OIDC_HEADER_NAME",
    "MAX_JWKS_CACHE_TTL_SECONDS",
    "MAX_LEEWAY_SECONDS",
    "MAX_OIDC_TOKEN_CHARS",
    "MIN_JWKS_CACHE_TTL_SECONDS",
    "NonceCapacityError",
    "NonceRegistry",
    "OIDCConfigError",
    "OIDCNonceRequest",
    "OIDCTokenVerifier",
    "OIDCUserResolver",
    "PyJWTTokenVerifier",
    "ValidatedOIDCConfig",
    "build_oidc_user_resolver",
    "oidc_auth_router",
    "validate_oidc_config",
]
