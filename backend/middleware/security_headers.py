"""Conservative API response headers and same-origin mutation policy."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from starlette.responses import JSONResponse


class SecurityHeadersMiddleware:
    def __init__(self, app: Callable[..., Awaitable[None]], *, deployment_mode: str,
                 allowed_origins: tuple[str, ...]) -> None:
        self.app = app
        self.deployment_mode = deployment_mode
        self.allowed_origins = frozenset(allowed_origins)

    async def __call__(self, scope: dict[str, Any], receive: Callable[..., Awaitable[dict[str, Any]]],
                       send: Callable[..., Awaitable[None]]) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "GET").upper()
        path = scope.get("path", "")
        if self.deployment_mode == "protected_cloud" and method in {"POST", "PUT", "PATCH", "DELETE"} and path.startswith("/api/"):
            headers = {key.lower(): value.decode("latin-1") for key, value in scope.get("headers", ())}
            origin = headers.get(b"origin", "")
            # Origin is a CSRF boundary only; it never establishes identity.
            if origin not in self.allowed_origins:
                await JSONResponse(status_code=403, content={"detail": "A permitted same-origin request is required."})(scope, receive, send)
                return

        async def send_with_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                response_headers = list(message.get("headers", []))
                lower = {key.lower() for key, _ in response_headers}
                if path.startswith("/api/"):
                    for key, value in ((b"cache-control", b"private, no-store"),
                                       (b"x-content-type-options", b"nosniff"),
                                       (b"referrer-policy", b"no-referrer")):
                        if key not in lower:
                            response_headers.append((key, value))
                message["headers"] = response_headers
            await send(message)

        await self.app(scope, receive, send_with_headers)
