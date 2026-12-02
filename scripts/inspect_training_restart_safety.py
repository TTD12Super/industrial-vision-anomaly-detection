"""Read-only, fail-closed inspection of training jobs before API restart."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path


NONTERMINAL_STATES = (
    "QUEUED",
    "STARTING",
    "RUNNING",
    "CANCEL_REQUESTED",
    "UNRESOLVED",
)


def inspect(database: Path, namespace: str) -> dict[str, object]:
    if not namespace or "\x00" in namespace:
        raise ValueError("a valid training namespace is required")
    resolved = database.expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise ValueError("jobs database is not a regular file")
    connection = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True, timeout=3)
    try:
        connection.execute("PRAGMA query_only=ON")
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "jobs" not in tables:
            raise ValueError("jobs table is missing")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
        if not {"namespace", "state"}.issubset(columns):
            raise ValueError("jobs table schema is incompatible")
        placeholders = ",".join("?" for _ in NONTERMINAL_STATES)
        total = connection.execute("SELECT COUNT(*) FROM jobs WHERE namespace=?", (namespace,)).fetchone()
        busy = connection.execute(
            f"SELECT state,COUNT(*) FROM jobs WHERE namespace=? AND state IN ({placeholders}) GROUP BY state",
            (namespace, *NONTERMINAL_STATES),
        ).fetchall()
        if total is None or not isinstance(total[0], int) or total[0] < 0:
            raise ValueError("jobs row count is invalid")
        counts = {state: count for state, count in busy}
        if any(state not in NONTERMINAL_STATES or not isinstance(count, int) or count < 0 for state, count in busy):
            raise ValueError("nonterminal state query returned an invalid result")
        return {
            "schema": "inspectra-restart-safety-v1",
            "ok": True,
            "namespace": namespace,
            "total_jobs": total[0],
            "nonterminal_count": sum(counts.values()),
            "nonterminal_by_state": counts,
        }
    finally:
        connection.close()


def main() -> int:
    try:
        raw_database = os.environ.get("INSPECTRA_RESTART_SAFETY_DB", "")
        namespace = os.environ.get("INSPECTRA_RESTART_SAFETY_NAMESPACE", "")
        if not raw_database:
            raise ValueError("INSPECTRA_RESTART_SAFETY_DB is required")
        result = inspect(Path(raw_database), namespace)
    except Exception as exc:
        print(json.dumps({"schema": "inspectra-restart-safety-v1", "ok": False,
                          "error": type(exc).__name__}, separators=(",", ":")))
        return 2
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
