"""Fail closed if the rendered production Compose boundary drifts."""
from __future__ import annotations
import json
import sys

REQUIRED_MONGO_NETWORK = "inspectra-db-net"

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
    authority_mounts = [mount for mount in backend.get("volumes", [])
                        if mount.get("target") == "/run/inspectra-recovery-authority"]
    if authority_mounts or "--require-recovery-authority" in sys.argv[1:]:
        if len(authority_mounts) != 1:
            raise SystemExit("Exactly one protected recovery authority mount is required")
        mount = authority_mounts[0]
        if (mount.get("type") != "bind" or mount.get("source") != "/etc/inspectra/recovery-authority"
                or mount.get("read_only") is not True or mount.get("bind", {}).get("create_host_path") is not False):
            raise SystemExit("Recovery authority must use the approved existing read-only bind")
    if "--require-private-mongodb" in sys.argv[1:]:
        backend_networks = backend.get("networks", {})
        caddy_networks = caddy.get("networks", {})
        if not isinstance(backend_networks, dict) or not isinstance(caddy_networks, dict):
            raise SystemExit("Production services must use named networks")
        if REQUIRED_MONGO_NETWORK not in backend_networks:
            raise SystemExit("Production Backend must join the private MongoDB network")
        if REQUIRED_MONGO_NETWORK in caddy_networks:
            raise SystemExit("Caddy must not join the private MongoDB network")
        network = config.get("networks", {}).get(REQUIRED_MONGO_NETWORK, {})
        if network.get("external") is not True or network.get("name") != REQUIRED_MONGO_NETWORK:
            raise SystemExit("MongoDB network must be the existing external inspectra-db-net")
        if "inspectra" not in backend_networks or "inspectra" not in caddy_networks:
            raise SystemExit("Backend and Caddy must retain the application network")
        print("Production MongoDB policy passed: only Backend joins external inspectra-db-net.")
    print("Compose policy passed: private single-worker Backend, loopback Caddy, read-only artifacts.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
