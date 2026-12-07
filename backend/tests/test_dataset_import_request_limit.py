from __future__ import annotations

import json

from backend.middleware.dataset_import_request_limit import DatasetImportRequestLimitMiddleware


def _run(scope, *, limit=1024):
    calls = {"app": 0, "receive": 0, "sent": []}

    async def app(_scope, _receive, send):
        calls["app"] += 1
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def receive():
        calls["receive"] += 1
        return {"type": "http.request", "body": b""}

    async def send(message):
        calls["sent"].append(message)

    # The middleware and these fake ASGI callables are intentionally
    # non-blocking. Drive the coroutine directly so this contract test does
    # not initialize Windows' socket-pair-backed event loop.
    coroutine = DatasetImportRequestLimitMiddleware(app, max_request_bytes=limit)(scope, receive, send)
    try:
        coroutine.send(None)
    except StopIteration:
        pass
    else:
        raise AssertionError("request-size middleware unexpectedly suspended on I/O")
    return calls


def _scope(*, path="/api/v3/datasets/import", method="POST", headers=()):
    return {"type": "http", "method": method, "path": path, "headers": list(headers),
            "scheme": "http", "server": ("127.0.0.1", 8000), "client": ("127.0.0.1", 1234),
            "http_version": "1.1"}


def test_dataset_import_request_limit_allows_exact_boundary():
    result = _run(_scope(headers=[(b"content-length", b"1024")]))
    assert result["app"] == 1
    assert [m["status"] for m in result["sent"] if m["type"] == "http.response.start"] == [204]


def test_dataset_import_request_limit_rejects_over_limit_before_body_or_app():
    result = _run(_scope(headers=[(b"content-length", b"1025")]))
    assert result["app"] == 0
    assert result["receive"] == 0
    start = next(m for m in result["sent"] if m["type"] == "http.response.start")
    body = next(m for m in result["sent"] if m["type"] == "http.response.body")
    assert start["status"] == 413
    assert json.loads(body["body"])["detail"] == "Multipart request exceeds configured dataset limits."


def test_dataset_import_request_limit_requires_one_valid_content_length():
    missing = _run(_scope(headers=[]))
    malformed = _run(_scope(headers=[(b"content-length", b"1.5")]))
    duplicate = _run(_scope(headers=[(b"content-length", b"10"), (b"content-length", b"10")]))
    assert next(m["status"] for m in missing["sent"] if m["type"] == "http.response.start") == 411
    assert next(m["status"] for m in malformed["sent"] if m["type"] == "http.response.start") == 400
    assert next(m["status"] for m in duplicate["sent"] if m["type"] == "http.response.start") == 400
    assert missing["app"] == malformed["app"] == duplicate["app"] == 0


def test_dataset_import_request_limit_does_not_change_other_routes_or_methods():
    for scope in (
        _scope(path="/api/v3/health", headers=[(b"content-length", b"999999")]),
        _scope(method="GET", headers=[(b"content-length", b"999999")]),
    ):
        result = _run(scope)
        assert result["app"] == 1
        assert next(m["status"] for m in result["sent"] if m["type"] == "http.response.start") == 204


def test_dataset_import_actual_stream_bytes_are_limited_even_with_false_small_length():
    import asyncio
    calls = {"app": 0, "sent": []}
    messages = iter([
        {"type": "http.request", "body": b"a" * 700, "more_body": True},
        {"type": "http.request", "body": b"b" * 400, "more_body": True},
    ])
    async def receive(): return next(messages)
    async def app(_scope, _receive, _send):
        calls["app"] += 1
        while (await _receive()).get("more_body"):
            pass
        await _send({"type": "http.response.start", "status": 204, "headers": []})
        await _send({"type": "http.response.body", "body": b""})
    async def send(message): calls["sent"].append(message)
    scope = _scope(headers=[(b"content-length", b"100")])
    asyncio.run(DatasetImportRequestLimitMiddleware(app, max_request_bytes=1024)(scope, receive, send))
    start = next(item for item in calls["sent"] if item["type"] == "http.response.start")
    assert calls["app"] == 1
    assert start["status"] == 413
