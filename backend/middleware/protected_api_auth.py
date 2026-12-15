"""Authenticate protected-cloud API requests before body parsing or side effects."""
from __future__ import annotations

import hmac
import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from starlette.responses import JSONResponse

from backend.config import Settings
from backend.security.access import AccessIdentity, verify_access_token


class ProtectedApiAuthMiddleware:
    def __init__(self, app: Callable[..., Awaitable[None]], *, settings: Settings) -> None:
        self.app = app
        self.settings = settings

    async def __call__(self, scope: dict[str, Any], receive: Callable[..., Awaitable[dict[str, Any]]],
                       send: Callable[..., Awaitable[None]]) -> None:
        if (scope.get("type") != "http" or self.settings.deployment_mode != "protected_cloud"
                or not scope.get("path", "").startswith("/api/")):
            await self.app(scope, receive, send)
            return
        path, method = scope.get("path", ""), scope.get("method", "GET").upper()
        grouped: dict[bytes, list[str]] = {}
        for key, value in scope.get("headers", ()):
            grouped.setdefault(key.lower(), []).append(value.decode("latin-1"))
        token_values = grouped.get(b"cf-access-jwt-assertion", [])
        token = token_values[0] if len(token_values) == 1 else ""
        if not token:
            await JSONResponse(status_code=401, content={"detail": "A valid Access identity is required."}, headers={
                "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
            })(scope, receive, send)
            return
        try:
            if path == "/api/health" and method == "GET":
                identity = await asyncio.to_thread(verify_access_token, token, self.settings, allow_readiness=True)
            else:
                identity = await asyncio.to_thread(verify_access_token, token, self.settings)
        except Exception as exc:
            status = getattr(exc, "status_code", 401)
            detail = getattr(exc, "detail", "A valid Access identity is required.")
            await JSONResponse(status_code=status, content={"detail": detail}, headers={
                "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
            })(scope, receive, send)
            return
        admin_operation = path.startswith("/api/v3/") or (path.startswith("/api/detections/") and method == "DELETE")
        if admin_operation:
            if identity.role != "administrator":
                await JSONResponse(status_code=403, content={"detail": "Administrator access is required."}, headers={"Cache-Control": "private, no-store"})(scope, receive, send)
                return
            authorization_values = grouped.get(b"authorization", [])
            scheme, _, supplied = (authorization_values[0] if len(authorization_values) == 1 else "").partition(" ")
            expected = self.settings.training_admin_token or ""
            if not expected:
                await JSONResponse(status_code=503, content={"detail": "Administrator authorization is not configured."}, headers={"Cache-Control": "private, no-store"})(scope, receive, send)
                return
            if scheme.lower() != "bearer" or not supplied or not supplied.isascii() or not hmac.compare_digest(supplied, expected):
                await JSONResponse(status_code=401, content={"detail": "Administrator authorization is required."}, headers={
                    "WWW-Authenticate": "Bearer", "Cache-Control": "private, no-store",
                })(scope, receive, send)
                return
        scope.setdefault("state", {})["access_identity"] = identity
        await self.app(scope, receive, send)
