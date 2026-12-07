from __future__ import annotations

import asyncio
import json

from backend.middleware.detection_request_limit import DetectionRequestLimitMiddleware


def test_detection_body_limit_enforces_actual_bytes_without_content_length():
    calls = {"app": 0, "sent": []}
    messages = iter([
        {"type": "http.request", "body": b"a" * 600, "more_body": True},
        {"type": "http.request", "body": b"b" * 425, "more_body": True},
    ])

    async def receive():
        try: return next(messages)
        except StopIteration: return {"type": "http.disconnect"}

    async def app(_scope, _receive, _send): calls["app"] += 1
    async def send(message): calls["sent"].append(message)
    scope = {"type": "http", "method": "POST", "path": "/api/detect", "headers": []}
    asyncio.run(DetectionRequestLimitMiddleware(app, max_request_bytes=1024)(scope, receive, send))
    start = next(item for item in calls["sent"] if item["type"] == "http.response.start")
    body = next(item for item in calls["sent"] if item["type"] == "http.response.body")
    assert calls["app"] == 0 and start["status"] == 413
    assert json.loads(body["body"])["detail"] == "Detection request exceeds the configured limit."


def test_detection_body_limit_rejects_declared_oversize_before_reading():
    calls = {"app": 0, "receive": 0, "sent": []}
    async def receive(): calls["receive"] += 1; return {"type": "http.disconnect"}
    async def app(*_): calls["app"] += 1
    async def send(message): calls["sent"].append(message)
    scope = {"type": "http", "method": "POST", "path": "/api/detect", "headers": [(b"content-length", b"1025")]}
    asyncio.run(DetectionRequestLimitMiddleware(app, max_request_bytes=1024)(scope, receive, send))
    assert calls["app"] == calls["receive"] == 0
    assert next(item["status"] for item in calls["sent"] if item["type"] == "http.response.start") == 413
