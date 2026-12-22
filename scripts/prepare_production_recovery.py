"""Prepare the ledger in a network-isolated, pinned Release J container."""
from datetime import datetime, timedelta, timezone
import fcntl
import os
from pathlib import Path
import sys

from backend.config import get_settings
from backend.services.lifecycle_admission import LifecycleGate
from mvtec_system.namespace_handoff import IsolatedNamespaceHandoff
from mvtec_system.production_recovery import read_production_ticket


def main() -> None:
    settings = get_settings()
    root = settings.training_management_root
    if settings.deployment_mode != "protected_cloud" or root != Path("/var/lib/inspectra/management"):
        raise ValueError("protected recovery storage configuration is required")
    database = root / "jobs.sqlite"
    destination = root / "workers" / settings.training_namespace
    ticket = read_production_ticket(database, destination)
    gate = LifecycleGate(root / "lifecycle")
    admission = gate._open_lock(gate.admission_path)
    try:
        fcntl.flock(admission, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = gate._open_lock(gate.active_path)
        try:
            fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = gate._read_state()
            now = datetime.now(timezone.utc)
            request_id = "release-j-" + ticket["epoch"][:32]
            if state.get("status") == "OPEN" or (
                state.get("purpose") == "scheduled_shutdown"
                and datetime.fromisoformat(str(state["expires_at_utc"])) <= now
            ):
                gate._write_state({
                    "schema": gate.SCHEMA, "status": "CLOSING", "purpose": "release_maintenance",
                    "request_id": request_id, "requested_at_utc": now.isoformat(),
                    "expires_at_utc": (now + timedelta(hours=2)).isoformat(),
                })
            elif state.get("purpose") != "release_maintenance" or state.get("request_id") != request_id:
                raise ValueError("recovery cannot replace the current lifecycle closure")
            IsolatedNamespaceHandoff.handoff_production(database, destination)
        finally:
            os.close(active)
    finally:
        os.close(admission)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Recovery preparation refused ({type(exc).__name__}).", file=sys.stderr)
        raise SystemExit(78)
