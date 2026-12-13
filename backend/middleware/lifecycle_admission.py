"""Apply the host-controlled lifecycle gate after protected-cloud auth."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from starlette.responses import JSONResponse

from backend.services.lifecycle_admission import LifecycleClosed, LifecycleGate, LifecycleGateError


class LifecycleAdmissionMiddleware:
    def __init__(self, app: Callable[..., Awaitable[None]], *, root: str) -> None:
        self.app = app
        self.gate = LifecycleGate(root)

    async def __call__(self, scope: dict[str, Any], receive: Callable[..., Awaitable[dict[str, Any]]],
                       send: Callable[..., Awaitable[None]]) -> None:
        if (scope.get("type") != "http" or not scope.get("path", "").startswith("/api/")
                or (scope.get("path") == "/api/health"
                    and scope.get("method", "GET").upper() == "GET")):
            await self.app(scope, receive, send)
            return
        try:
            lease = self.gate.admit()
            lease.__enter__()
        except LifecycleClosed:
            await JSONResponse(status_code=503, content={"detail": "Inspectra is closing for its approved maintenance window."},
                               headers={"Cache-Control": "private, no-store", "Retry-After": "300",
                                        "X-Content-Type-Options": "nosniff"})(scope, receive, send)
            return
        except LifecycleGateError:
            await JSONResponse(status_code=503, content={"detail": "Inspectra lifecycle state is unavailable."},
                               headers={"Cache-Control": "private, no-store",
                                        "X-Content-Type-Options": "nosniff"})(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            lease.__exit__(None, None, None)
