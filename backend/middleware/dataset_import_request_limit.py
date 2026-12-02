"""Bound multipart request size before FastAPI parses upload parts."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from starlette.responses import JSONResponse


class DatasetImportRequestLimitMiddleware:
    """Require a declared, bounded body size on the managed dataset upload route."""

    def __init__(self, app: Callable[..., Awaitable[None]], *, max_request_bytes: int) -> None:
        if type(max_request_bytes) is not int or max_request_bytes < 1:
            raise ValueError("max_request_bytes must be a positive integer")
        self.app = app
        self.max_request_bytes = max_request_bytes

    async def __call__(self, scope: dict[str, Any], receive: Callable[..., Awaitable[dict[str, Any]]],
                       send: Callable[..., Awaitable[None]]) -> None:
        if (scope.get("type") != "http" or scope.get("method") != "POST"
                or scope.get("path") != "/api/v3/datasets/import"):
            await self.app(scope, receive, send)
            return

        values = [value for name, value in scope.get("headers", ()) if name.lower() == b"content-length"]
        if len(values) != 1:
            status, detail = (411, "Content-Length is required for dataset imports.") if not values else (
                400, "Dataset import request has an invalid Content-Length header.")
            await JSONResponse(status_code=status, content={"detail": detail})(scope, receive, send)
            return
        try:
            raw_length = values[0].decode("ascii")
            if not raw_length.isdecimal():
                raise ValueError
            content_length = int(raw_length)
        except (UnicodeDecodeError, ValueError):
            await JSONResponse(status_code=400, content={
                "detail": "Dataset import request has an invalid Content-Length header."
            })(scope, receive, send)
            return
        if content_length > self.max_request_bytes:
            await JSONResponse(status_code=413, content={
                "detail": "Multipart request exceeds configured dataset limits."
            })(scope, receive, send)
            return
        await self.app(scope, receive, send)
