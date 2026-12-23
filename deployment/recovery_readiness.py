"""Health-only Cloudflare connector for a cold forward recovery."""
from __future__ import annotations

from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

if __package__:
    from .release_j_recovery import EVIDENCE, parse, protected_bytes
else:
    from release_j_recovery import EVIDENCE, parse, protected_bytes

EDGE_DEADLINE = 260
CONNECTOR = "/usr/bin/cloudflared"
MAX_BODY = 65536


def ready(payload: dict) -> bool:
    ai = payload.get("ai") or {}
    return (payload.get("status") == "ok" and payload.get("database") == "connected"
            and all(ai.get(key) is True for key in ("ready", "deployment_authorized", "integrity_verified")))


def handler(port: int, proof: str, *, clean: bool = False) -> type[BaseHTTPRequestHandler]:
    class HealthOnly(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(4)
            super().setup()

        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            if self.path != "/api/health":
                self.send_error(404)
                return
            claims = self.headers.get_all("Cf-Access-Jwt-Assertion", [])
            if len(claims) != 1 or not claims[0] or len(claims[0]) > 16384:
                self.send_error(401)
                return
            upstream = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
            try:
                upstream.request("GET", "/api/health", headers={"Cf-Access-Jwt-Assertion": claims[0]})
                response = upstream.getresponse()
                if response.status != 200:
                    self.send_error(401 if response.status in {401, 403} else 503)
                    return
                body = response.read(MAX_BODY + 1)
                if len(body) > MAX_BODY:
                    self.send_error(503)
                    return
                payload = json.loads(body)
                if not ready(payload) or clean and not clean_ready(payload):
                    self.send_error(503)
                    return
            except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException):
                self.send_error(503)
                return
            finally:
                upstream.close()
            payload = json.dumps({"recovery_proof": proof}).encode()
            self.send_response(200)
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return HealthOnly


def clean_ready(payload: dict) -> bool:
    localization = payload["ai"].get("localization") or {}
    return (payload.get("deployment_mode") == "protected_cloud"
            and payload.get("management_enabled") is True
            and localization.get("method") == "raw_patchcore"
            and all(localization.get(key) is True for key in ("ready", "configured", "pair_compatible")))


def connector_config(origin: str, tunnel: str, credentials: Path, port: int) -> str:
    url = urlsplit(origin)
    if (url.scheme != "https" or not url.hostname or url.netloc != url.hostname
            or url.path not in {"", "/"} or url.query or url.fragment
            or not re.fullmatch(r"[a-z0-9.-]+", url.hostname)):
        raise ValueError("recovery requires a dedicated HTTPS hostname")
    if not re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", tunnel):
        raise ValueError("invalid recovery tunnel identity")
    # JSON scalar quoting keeps the generated YAML's input literals unambiguous.
    return (f"tunnel: {tunnel}\ncredentials-file: {json.dumps(str(credentials))}\n"
            f"ingress:\n  - hostname: {url.hostname}\n    path: '^/api/health$'\n"
            f"    service: http://127.0.0.1:{port}\n  - service: http_status:404\n")


def edge_proof(origin: str, access_file: Path, proof: str) -> bool:
    try:
        result = subprocess.run(
            ["/usr/bin/curl", "--disable", "--config", str(access_file), "--proto", "=https",
             "--fail", "--silent", "--max-time", "10", "--max-filesize", "1024",
             "--write-out", "\n%{http_code}", origin.rstrip("/") + "/api/health"],
            timeout=12, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
        body, status = result.stdout.rsplit(b"\n", 1)
        return status == b"200" and json.loads(body) == {"recovery_proof": proof}
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


@contextmanager
def connector_process(argv: list[str]):
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL) as connector:
        try:
            yield connector
        finally:
            if connector.poll() is None:
                connector.terminate()
                try:
                    connector.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    connector.kill()


def run(origin: str, access_file: Path, port: int, *, clean: bool = False) -> None:
    if not 0 < port < 65536:
        raise ValueError("candidate listener is invalid")
    evidence = Path("/etc/inspectra/clean-readiness") if clean else EVIDENCE
    settings = parse(protected_bytes(evidence / "readiness-tunnel.json", 0o600))
    if set(settings) != {"origin", "tunnel_id"} or settings["origin"] != origin:
        raise ValueError("the recovery connector has no approval for this origin")
    credentials = evidence / "readiness-tunnel-credentials.json"
    if parse(protected_bytes(credentials, 0o600))["TunnelID"] != settings["tunnel_id"]:
        raise ValueError("the recovery connector credentials have a different tunnel identity")
    proof = secrets.token_hex(32)
    with tempfile.TemporaryDirectory(prefix="inspectra-recovery-readiness-", dir="/run") as temp:
        config = Path(temp) / "tunnel.yml"
        with HTTPServer(("127.0.0.1", 0), handler(port, proof, clean=clean)) as service:
            config.write_text(connector_config(origin, settings["tunnel_id"], credentials, service.server_port),
                              encoding="utf-8")
            thread = threading.Thread(target=service.serve_forever, daemon=True)
            thread.start()
            try:
                with connector_process([CONNECTOR, "--no-autoupdate", "tunnel", "--config", str(config),
                                        "run", settings["tunnel_id"]]) as connector:
                    deadline = time.monotonic() + EDGE_DEADLINE
                    while time.monotonic() < deadline and connector.poll() is None:
                        if edge_proof(origin, access_file, proof):
                            return
                        time.sleep(2)
                    raise RuntimeError("candidate HTTPS proof failed")
            finally:
                service.shutdown()


def interrupted(*_args) -> None:
    raise SystemExit(1)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        if len(sys.argv) not in {4, 5} or len(sys.argv) == 5 and sys.argv[4] != "clean":
            raise ValueError("invalid readiness mode")
        run(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), clean=len(sys.argv) == 5)
    except Exception as exc:
        print(f"Cold recovery HTTPS proof refused ({type(exc).__name__}).", file=sys.stderr)
        raise SystemExit(1)
