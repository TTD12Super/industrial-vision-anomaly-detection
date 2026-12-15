"""Application authorization backed by verified Cloudflare Access JWTs."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import base64
import json
import threading
from typing import Any

from fastapi import Depends, HTTPException, Request
from jwt import PyJWKClient
from jwt.exceptions import PyJWTError

from backend.config import Settings, get_settings


@dataclass(frozen=True)
class AccessIdentity:
    email: str
    subject: str
    role: str


@lru_cache(maxsize=4)
def _jwk_client(issuer: str) -> PyJWKClient:
    return PyJWKClient(
        f"{issuer}/cdn-cgi/access/certs", timeout=5, cache_jwk_set=True,
        lifespan=300, headers={"Accept": "application/json"},
    )


def verify_access_token(token: str, settings: Settings, *, allow_readiness: bool = False) -> AccessIdentity:
    """Validate signature and mandatory claims; never use request identity headers."""
    if settings.deployment_mode != "protected_cloud" or not settings.access_issuer or not settings.access_audience:
        raise HTTPException(503, "Protected cloud identity is not configured.")
    if not token or len(token) > 16384:
        raise HTTPException(401, "A valid Access identity is required.")
    import jwt

    try:
        def unique_object(pairs):
            value = {}
            for name, item in pairs:
                if name in value:
                    raise ValueError("duplicate JWT claim")
                value[name] = item
            return value
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("malformed JWT")
        decoded = []
        for segment in parts[:2]:
            raw = base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))
            decoded.append(json.loads(raw, object_pairs_hook=unique_object))
        header, untrusted_claims = decoded
        if not isinstance(header, dict) or header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
            raise ValueError("unsupported JWT header")
        key = _jwk_client(settings.access_issuer).get_signing_key_from_jwt(token).key
        claims: dict[str, Any] = jwt.decode(
            token, key, algorithms=["RS256"], issuer=settings.access_issuer,
            audience=settings.access_audience, leeway=30,
            options={"require": ["exp", "iss", "aud"],
                     "verify_exp": True, "verify_iat": True, "verify_nbf": True},
        )
        if claims != untrusted_claims:
            raise ValueError("JWT claims changed during verification")
    except Exception as exc:
        # Network/JWKS failures and all JWT errors fail closed with no token detail.
        raise HTTPException(401, "A valid Access identity is required.") from exc
    # Cloudflare service tokens have an empty sub and a common_name client ID.
    # Accept them only at the explicitly authorized readiness route.
    if (allow_readiness and claims.get("type") == "app" and claims.get("sub") == ""
            and "email" not in claims and isinstance(claims.get("common_name"), str)
            and claims["common_name"] in settings.access_readiness_service_ids):
        return AccessIdentity("", claims["common_name"], "readiness")
    email = claims.get("email")
    subject = claims.get("sub")
    if not isinstance(email, str) or not email.strip() or not isinstance(subject, str) or not subject.strip():
        raise HTTPException(401, "A valid Access identity is required.")
    email = email.strip().lower()
    if email not in settings.access_operator_emails:
        raise HTTPException(403, "This identity is not permitted to use Inspectra.")
    role = "administrator" if email in settings.access_admin_emails else "operator"
    return AccessIdentity(email=email, subject=subject, role=role)


def require_operator(request: Request, settings: Settings = Depends(get_settings)) -> AccessIdentity:
    existing = getattr(request.state, "access_identity", None)
    if isinstance(existing, AccessIdentity):
        if existing.role == "readiness":
            raise HTTPException(403, "This identity is limited to readiness.")
        return existing
    if settings.deployment_mode == "trusted_local":
        return AccessIdentity("trusted-local", "loopback-operator", "administrator")
    token = request.headers.get("cf-access-jwt-assertion", "")
    return verify_access_token(token, settings)


def require_health_identity(request: Request, settings: Settings = Depends(get_settings)) -> AccessIdentity:
    existing = getattr(request.state, "access_identity", None)
    if (isinstance(existing, AccessIdentity) and existing.role == "readiness"
            and request.method == "GET" and request.url.path == "/api/health"):
        return existing
    return require_operator(request, settings)


def require_admin_identity(identity: AccessIdentity = Depends(require_operator)) -> AccessIdentity:
    if identity.role != "administrator":
        raise HTTPException(403, "Administrator access is required.")
    return identity


_gates: dict[int, threading.BoundedSemaphore] = {}
_gate_lock = threading.Lock()


def acquire_inference_slot(limit: int) -> threading.BoundedSemaphore:
    """Acquire a per-process slot without queueing; deployment must use one API worker."""
    with _gate_lock:
        gate = _gates.setdefault(limit, threading.BoundedSemaphore(limit))
    if not gate.acquire(blocking=False):
        raise HTTPException(503, "Inference capacity is busy; retry shortly.", headers={"Retry-After": "2"})
    return gate
