"""Bound detection multipart bytes even when Content-Length is absent or false."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from starlette.responses import JSONResponse


class DetectionRequestLimitMiddleware:
    def __init__(self, app: Callable[..., Awaitable[None]], *, max_request_bytes: int) -> None:
        if type(max_request_bytes) is not int or max_request_bytes < 1:
            raise ValueError("max_request_bytes must be positive")
        self.app = app
        self.max_request_bytes = max_request_bytes

    async def __call__(self, scope: dict[str, Any], receive: Callable[..., Awaitable[dict[str, Any]]],
                       send: Callable[..., Awaitable[None]]) -> None:
        if scope.get("type") != "http" or scope.get("method") != "POST" or scope.get("path") != "/api/detect":
            await self.app(scope, receive, send)
            return
        raw_lengths = [value for name, value in scope.get("headers", ()) if name.lower() == b"content-length"]
        if len(raw_lengths) > 1:
            await JSONResponse(status_code=400, content={"detail": "Request Content-Length is invalid."})(scope, receive, send)
            return
        if raw_lengths:
            try:
                declared = raw_lengths[0].decode("ascii")
                if not declared.isdecimal():
                    raise ValueError
                if int(declared) > self.max_request_bytes:
                    await JSONResponse(status_code=413, content={"detail": "Detection request exceeds the configured limit."})(scope, receive, send)
                    return
            except (UnicodeDecodeError, ValueError):
                await JSONResponse(status_code=400, content={"detail": "Request Content-Length is invalid."})(scope, receive, send)
                return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] != "http.request":
                if message["type"] == "http.disconnect":
                    break
                continue
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_request_bytes:
                await JSONResponse(status_code=413, content={"detail": "Detection request exceeds the configured limit."})(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        replayed = False

        async def replay() -> dict[str, Any]:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
