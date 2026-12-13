"""Optional authenticated public readiness check for an operator/release gate."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit


ACCESS_HEADER = re.compile(
    r'^\s*header\s*=\s*"(?:Cookie:\s*CF_Authorization=|'
    r'CF-Access-Client-(?:Id|Secret):)[\x20-\x7e]+"\s*$'
)


def _validate_access_config(path: Path) -> None:
    try:
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or stat.S_ISLNK(info.st_mode)
            or info.st_uid != 0
            or stat.S_IMODE(info.st_mode) != 0o600
        ):
            raise ValueError
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError, ValueError) as exc:
        raise RuntimeError("protected Access readiness configuration is invalid") from exc
    if not lines or not any(ACCESS_HEADER.fullmatch(line) for line in lines):
        raise RuntimeError("protected Access readiness configuration is invalid")
    if any(line.strip() and not line.lstrip().startswith("#") and not ACCESS_HEADER.fullmatch(line) for line in lines):
        raise RuntimeError("protected Access readiness configuration is invalid")


def _ready_body(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ai = data.get("ai") or {}
        return (
            data.get("status") == "ok"
            and data.get("database") == "connected"
            and ai.get("ready") is True
            and ai.get("deployment_authorized") is True
            and ai.get("integrity_verified") is True
        )
    except (OSError, UnicodeError, json.JSONDecodeError, AttributeError):
        return False


def _valid_url(value: str) -> bool:
    parsed = urlsplit(value)
    return (
        parsed.scheme == "https"
        and parsed.hostname == "lamkhang.site"
        and parsed.username is None
        and parsed.password is None
        and parsed.path == "/api/health"
        and not parsed.query
        and not parsed.fragment
    )


def run_check(url: str, config: Path, timeout: int = 300) -> int:
    if not _valid_url(url):
        print("Authenticated public readiness URL is not approved.", file=sys.stderr)
        return 64
    try:
        _validate_access_config(config)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 78

    deadline = time.monotonic() + timeout
    fd, name = tempfile.mkstemp(prefix="inspectra-readiness-", dir="/run")
    os.fchmod(fd, 0o600)
    os.close(fd)
    body = Path(name)
    try:
        while time.monotonic() < deadline:
            remaining = max(1, int(deadline - time.monotonic()))
            request_timeout = min(12, remaining)
            try:
                result = subprocess.run(
                    [
                        "curl", "--config", str(config), "--max-time", str(request_timeout),
                        "--connect-timeout", "5", "--silent", "--show-error",
                        "--output", str(body), "--write-out", "%{http_code}", url,
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=request_timeout + 2,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                result = None
            if result is not None and result.returncode == 0 and result.stdout.strip() == "200" and _ready_body(body):
                print("Authenticated public Inspectra readiness passed.")
                return 0
            try:
                body.unlink()
            except FileNotFoundError:
                pass
            time.sleep(min(5, max(0, deadline - time.monotonic())))
        print("Authenticated public readiness did not pass before the deadline; response withheld.", file=sys.stderr)
        return 1
    finally:
        try:
            body.unlink()
        except FileNotFoundError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--curl-config", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.timeout < 1 or args.timeout > 300:
        parser.error("timeout must be between 1 and 300 seconds")
    return run_check(args.url, args.curl_config, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
