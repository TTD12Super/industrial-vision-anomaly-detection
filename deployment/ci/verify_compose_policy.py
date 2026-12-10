"""Fail closed if the rendered production Compose boundary drifts."""
from __future__ import annotations
import json
import sys

def main() -> int:
    config = json.load(sys.stdin)
    services = config.get("services", {})
    backend = services.get("backend", {})
    caddy = services.get("caddy", {})
    if not backend or not caddy:
        raise SystemExit("Compose must define backend and caddy services")
    if backend.get("init") is not True or caddy.get("init") is not True:
        raise SystemExit("Both services must retain Docker init")
    if backend.get("ports"):
        raise SystemExit("Backend must not publish a host port")
    if "8000" not in {str(port) for port in backend.get("expose", [])}:
        raise SystemExit("Backend must expose its private listener on 8000")
    command = [str(item) for item in backend.get("command", [])]
    if "--workers" not in command or command[command.index("--workers") + 1] != "1":
        raise SystemExit("Backend must run exactly one Uvicorn worker")
    if caddy.get("read_only") is not True:
        raise SystemExit("Caddy root filesystem must remain read-only")
    ports = caddy.get("ports", [])
    if len(ports) != 1:
        raise SystemExit("Caddy must have exactly one published listener")
    published = ports[0]
    if published.get("host_ip") != "127.0.0.1" or str(published.get("target")) != "8080":
        raise SystemExit("Caddy must bind only to loopback on container port 8080")
    if caddy.get("depends_on", {}).get("backend", {}).get("condition") != "service_healthy":
        raise SystemExit("Caddy must wait for Backend liveness")
    frozen = [mount for mount in backend.get("volumes", []) if mount.get("target") in {
        "/opt/inspectra/artifacts/exact-knn", "/opt/inspectra/artifacts/raw-patchcore"}]
    if len(frozen) != 2 or any(mount.get("read_only") is not True for mount in frozen):
        raise SystemExit("Both frozen artifact mounts must remain read-only")
    print("Compose policy passed: private single-worker Backend, loopback Caddy, read-only artifacts.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
