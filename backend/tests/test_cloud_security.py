from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from backend.config import Settings
from backend.middleware.protected_api_auth import ProtectedApiAuthMiddleware
from backend.middleware.security_headers import SecurityHeadersMiddleware
from backend.security import access


@pytest.fixture
def keypair():
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private, private.public_key()


def cloud_settings(**overrides):
    values = dict(
        deployment_mode="protected_cloud", training_admin_access_mode="protected_https",
        training_management_enabled=True, training_admin_token="s" * 40,
        access_issuer="https://inspectra.cloudflareaccess.com", access_audience="audience12345678",
        access_operator_emails=("operator@example.test", "admin@example.test"),
        access_admin_emails=("admin@example.test",),
        allowed_browser_origins=("https://inspectra.example",),
    )
    values.update(overrides)
    return Settings(**values)


def make_token(private, *, kid="key-1", email="operator@example.test", sub="subject-1",
               issuer="https://inspectra.cloudflareaccess.com", audience="audience12345678",
               exp=None, nbf=None, alg="RS256", extra=None):
    now = datetime.now(timezone.utc)
    claims = {"iss": issuer, "aud": audience, "sub": sub, "email": email,
              "iat": int(now.timestamp()), "nbf": int((nbf or now - timedelta(seconds=2)).timestamp()),
              "exp": int((exp or now + timedelta(minutes=5)).timestamp())}
    claims.update(extra or {})
    if alg == "HS256":
        return jwt.encode(claims, "synthetic-test-secret-that-is-long-enough", algorithm=alg, headers={"kid": kid})
    return jwt.encode(claims, private, algorithm=alg, headers={"kid": kid})


class KeySet:
    def __init__(self, keys):
        self.keys = keys

    def get_signing_key_from_jwt(self, token):
        kid = jwt.get_unverified_header(token).get("kid")
        if kid not in self.keys:
            raise jwt.PyJWKClientError("synthetic missing key")
        return SimpleNamespace(key=self.keys[kid])


def test_verified_operator_and_administrator_identity_and_key_rotation(monkeypatch, keypair):
    private_a, public_a = keypair
    private_b = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setattr(access, "_jwk_client", lambda _issuer: KeySet({"key-1": public_a, "key-2": private_b.public_key()}))
    settings = cloud_settings()
    operator = access.verify_access_token(make_token(private_a), settings)
    administrator = access.verify_access_token(make_token(private_b, kid="key-2", email="admin@example.test"), settings)
    assert (operator.email, operator.role) == ("operator@example.test", "operator")
    assert (administrator.email, administrator.role) == ("admin@example.test", "administrator")


@pytest.mark.parametrize("kwargs", [
    {"issuer": "https://wrong.cloudflareaccess.com"},
    {"audience": "another-audience"},
    {"exp": datetime.now(timezone.utc) - timedelta(minutes=1)},
    {"nbf": datetime.now(timezone.utc) + timedelta(minutes=1)},
    {"email": "outsider@example.test"},
    {"sub": ""},
    {"email": ""},
])
def test_invalid_identity_claims_are_rejected(monkeypatch, keypair, kwargs):
    private, public = keypair
    monkeypatch.setattr(access, "_jwk_client", lambda _issuer: KeySet({"key-1": public}))
    with pytest.raises(Exception):
        access.verify_access_token(make_token(private, **kwargs), cloud_settings())


def test_bad_signature_algorithm_unknown_key_and_jwks_failure_fail_closed(monkeypatch, keypair):
    private, public = keypair
    settings = cloud_settings()
    monkeypatch.setattr(access, "_jwk_client", lambda _issuer: KeySet({"key-1": public}))
    wrong = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    for token in (make_token(wrong), make_token(private, kid="unknown"),
                  make_token(private, alg="HS256"), "not.a.jwt"):
        with pytest.raises(Exception):
            access.verify_access_token(token, settings)
    monkeypatch.setattr(access, "_jwk_client", lambda _issuer: SimpleNamespace(
        get_signing_key_from_jwt=lambda _token: (_ for _ in ()).throw(TimeoutError("synthetic timeout"))))
    with pytest.raises(Exception):
        access.verify_access_token(make_token(private), settings)


def test_missing_token_forged_identity_and_admin_bearer_do_not_authorize_side_effects(monkeypatch, keypair):
    private, public = keypair
    settings = cloud_settings()
    monkeypatch.setattr(access, "_jwk_client", lambda _issuer: KeySet({"key-1": public}))
    calls = []
    async def run(method, path, headers):
        async def endpoint(_scope, _receive, send):
            calls.append(path)
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})
        messages = iter([{"type": "http.request", "body": b"large body", "more_body": False}])
        async def receive():
            try: return next(messages)
            except StopIteration: return {"type": "http.disconnect"}
        sent = []
        async def send(message): sent.append(message)
        scope = {"type": "http", "method": method, "path": path,
                 "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()]}
        middleware = ProtectedApiAuthMiddleware(endpoint, settings=settings)
        await middleware(scope, receive, send)
        return next(item["status"] for item in sent if item["type"] == "http.response.start")

    missing = asyncio.run(run("POST", "/api/detect", {}))
    forged = asyncio.run(run("POST", "/api/detect", {"CF-Access-Authenticated-User-Email": "operator@example.test"}))
    assert missing == 401 and forged == 401
    assert calls == []
    operator = make_token(private)
    operator_inspection = asyncio.run(run("POST", "/api/detect", {"Cf-Access-Jwt-Assertion": operator}))
    assert operator_inspection == 200
    assert calls == ["/api/detect"]
    calls.clear()
    operator_delete = asyncio.run(run("DELETE", "/api/detections/" + "a" * 32,
        {"Cf-Access-Jwt-Assertion": operator, "Authorization": f"Bearer {'s' * 40}"}))
    assert operator_delete == 403
    assert calls == []
    admin = make_token(private, email="admin@example.test")
    no_bearer = asyncio.run(run("DELETE", "/api/detections/" + "a" * 32,
        {"Cf-Access-Jwt-Assertion": admin}))
    assert no_bearer == 401
    assert calls == []
    allowed = asyncio.run(run("DELETE", "/api/detections/" + "a" * 32,
        {"Cf-Access-Jwt-Assertion": admin, "Authorization": f"Bearer {'s' * 40}"}))
    assert allowed == 200
    assert calls == ["/api/detections/" + "a" * 32]


def test_state_changes_require_exact_same_origin_and_api_responses_are_private():
    app = FastAPI()
    app.add_middleware(SecurityHeadersMiddleware, deployment_mode="protected_cloud",
                       allowed_origins=("https://inspectra.example",))

    @app.post("/api/change")
    async def change():
        return JSONResponse({"ok": True})

    async def request(origin):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://test") as client:
            return await client.post("/api/change", headers={"Origin": origin} if origin else {})
    rejected = asyncio.run(request("https://attacker.example"))
    allowed = asyncio.run(request("https://inspectra.example"))
    missing = asyncio.run(request(None))
    assert rejected.status_code == 403 and missing.status_code == 403
    assert allowed.status_code == 200
    assert allowed.headers["cache-control"] == "private, no-store"
    assert allowed.headers["x-content-type-options"] == "nosniff"


def test_per_process_inference_limit_rejects_overload_without_queueing():
    gate = access.acquire_inference_slot(1)
    try:
        with pytest.raises(Exception) as error:
            access.acquire_inference_slot(1)
        assert getattr(error.value, "status_code", None) == 503
    finally:
        gate.release()


def test_service_identity_is_signed_allowlisted_and_readiness_only(monkeypatch, keypair):
    private, public = keypair
    client_id = "synthetic123.access"
    settings = cloud_settings(access_readiness_service_ids=(client_id,))
    monkeypatch.setattr(access, "_jwk_client", lambda _issuer: KeySet({"key-1": public}))
    now = int(datetime.now(timezone.utc).timestamp())
    claims = {"iss": settings.access_issuer, "aud": settings.access_audience, "exp": now + 300,
              "iat": now, "sub": "", "type": "app", "common_name": client_id}

    def token(**changes):
        return jwt.encode({**claims, **changes}, private, algorithm="RS256", headers={"kid": "key-1"})

    assert access.verify_access_token(token(), settings, allow_readiness=True).role == "readiness"
    with pytest.raises(Exception):
        access.verify_access_token(token(), settings)
    for changes in ({"common_name": "other123.access"}, {"iss": "https://other.example"},
                    {"aud": "other"}, {"exp": now - 120}, {"type": "other"},
                    {"sub": "other"}, {"email": "outsider@example.test"}):
        with pytest.raises(Exception):
            access.verify_access_token(token(**changes), settings, allow_readiness=True)

    app = FastAPI()
    app.dependency_overrides[access.get_settings] = lambda: settings
    app.add_middleware(ProtectedApiAuthMiddleware, settings=settings)

    @app.get("/api/health")
    async def health(identity=Depends(access.require_health_identity)):
        return {"role": identity.role}

    @app.post("/api/health")
    @app.get("/api/history")
    async def protected(identity=Depends(access.require_operator)):
        return {"role": identity.role}

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://test") as client:
            headers = {"Cf-Access-Jwt-Assertion": token()}
            assert (await client.get("/api/health", headers=headers)).json() == {"role": "readiness"}
            assert (await client.post("/api/health", headers=headers)).status_code == 401
            assert (await client.head("/api/health", headers=headers)).status_code == 401
            assert (await client.get("/api/history", headers=headers)).status_code == 401
            assert (await client.get("/api/health", headers={"Cf-Access-Jwt-Assertion": make_token(private)})).json() == {"role": "operator"}

    asyncio.run(exercise())


@pytest.mark.parametrize("value", ['"synthetic123.access"', '["bad"]',
                                   '["synthetic123.access", "synthetic123.access"]', "not-json"])
def test_invalid_readiness_service_id_configuration_fails_closed(value):
    from backend.config import ConfigurationError, build_settings

    with pytest.raises(ConfigurationError, match="INSPECTRA_ACCESS_READINESS_SERVICE_IDS"):
        build_settings({"INSPECTRA_ACCESS_READINESS_SERVICE_IDS": value})
