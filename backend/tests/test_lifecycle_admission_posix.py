"""Real cross-process flock tests; execute on Linux, never against production state."""
from __future__ import annotations

import importlib.util
import multiprocessing
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

import pytest

if os.name != "posix" or not sys.platform.startswith("linux"):
    pytest.skip("requires Linux POSIX flock semantics", allow_module_level=True)

from backend.services.lifecycle_admission import LifecycleClosed, LifecycleGate
import fcntl

REPO_ROOT = Path(__file__).resolve().parents[2]
safe_spec = importlib.util.spec_from_file_location(
    "inspectra_safe_stop_posix_test", REPO_ROOT / "deployment/systemd/inspectra_safe_stop.py"
)
assert safe_spec is not None and safe_spec.loader is not None
safe_module = importlib.util.module_from_spec(safe_spec)
safe_spec.loader.exec_module(safe_module)
safe_module.SOURCE_ROOT = REPO_ROOT
HOST_GATE = safe_module._gate_class()
HOST_GATE_ERROR = HOST_GATE.__init__.__globals__["LifecycleGateError"]


def _host_gate(root: Path):
    # The host controller imports this same source file independently from the
    # backend package; both instances must coordinate through shared lock files.
    return HOST_GATE(root)


def _hold_lease(root: str, ready, release, outcome) -> None:
    gate = LifecycleGate(root)
    try:
        with gate.admit():
            ready.set()
            if not release.wait(10):
                outcome.put("release-timeout")
                return
        outcome.put("released")
    except LifecycleClosed:
        outcome.put("closed")


def _race_admission_with_close(root: str, barrier, acquired, release, outcome) -> None:
    gate = LifecycleGate(root)
    barrier.wait(10)
    try:
        with gate.admit():
            acquired.set()
            release.wait(10)
        outcome.put("admitted")
    except LifecycleClosed:
        outcome.put("rejected")


def _try_admit(root: str, outcome) -> None:
    gate = LifecycleGate(root)
    try:
        with gate.admit():
            outcome.put("admitted")
    except LifecycleClosed:
        outcome.put("rejected")


def _start_context_process(context, target, args):
    process = context.Process(target=target, args=args)
    process.start()
    return process


def test_close_denies_new_work_and_waits_for_existing_process_lease(tmp_path: Path) -> None:
    context = multiprocessing.get_context("fork")
    root = tmp_path / "lifecycle"
    root.mkdir(mode=0o770)
    gate = _host_gate(root)
    gate.set_open(allow_missing=True)
    assert (root / "state.json").stat().st_mode & 0o777 == 0o660
    ready, release, outcome = context.Event(), context.Event(), context.Queue()
    worker = _start_context_process(context, _hold_lease, (str(root), ready, release, outcome))
    assert ready.wait(5), "independent worker did not acquire its lease"

    now = datetime.now(timezone.utc)
    gate.begin_close("linux-process-test", now, now,
                     purpose="scheduled_shutdown")
    probe = context.Queue()
    _try_admit(str(root), probe)
    assert probe.get(timeout=5) == "rejected"

    # The host controller uses this same active.lock and cannot drain while
    # the container-style independent process still owns its shared lease.
    active_fd = gate._open_lock(gate.active_path)
    try:
        with pytest.raises(BlockingIOError):
            gate._flock(active_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(active_fd)

    release.set()
    worker.join(5)
    assert worker.exitcode == 0
    assert outcome.get(timeout=1) == "released"
    assert gate.state()["status"] == "CLOSING"


def test_concurrent_admission_and_close_has_no_post_close_admission(tmp_path: Path) -> None:
    context = multiprocessing.get_context("fork")
    root = tmp_path / "lifecycle"
    root.mkdir(mode=0o770)
    gate = _host_gate(root)
    gate.set_open(allow_missing=True)
    barrier = context.Barrier(2)
    acquired, release, outcome = context.Event(), context.Event(), context.Queue()
    contender = _start_context_process(
        context, _race_admission_with_close, (str(root), barrier, acquired, release, outcome)
    )
    barrier.wait(5)
    now = datetime.now(timezone.utc)
    gate.begin_close("linux-admission-race", now, now,
                     purpose="scheduled_shutdown")
    assert gate.state()["status"] == "CLOSING"

    later = context.Queue()
    _try_admit(str(root), later)
    assert later.get(timeout=5) == "rejected"
    release.set()
    contender.join(5)
    assert contender.exitcode == 0
    assert outcome.get(timeout=1) in {"admitted", "rejected"}
    assert gate.state()["status"] == "CLOSING"


def test_reopen_waits_for_leases_and_publishes_open_atomically(tmp_path: Path) -> None:
    context = multiprocessing.get_context("fork")
    root = tmp_path / "lifecycle"
    root.mkdir(mode=0o770)
    gate = _host_gate(root)
    gate.set_open(allow_missing=True)
    now = datetime.now(timezone.utc)
    ready, release, outcome = context.Event(), context.Event(), context.Queue()
    worker = _start_context_process(context, _hold_lease, (str(root), ready, release, outcome))
    assert ready.wait(5)
    gate.begin_close("linux-reopen-race", now, now, purpose="release_maintenance")

    with pytest.raises(HOST_GATE_ERROR):
        gate.set_open_when_idle(expected_purpose="release_maintenance", check_idle=lambda: None, timeout=0.1)
    assert gate.state()["status"] == "CLOSING"
    release.set()
    worker.join(5)
    assert worker.exitcode == 0
    assert outcome.get(timeout=1) == "released"
    gate.set_open_when_idle(expected_purpose="release_maintenance", check_idle=lambda: None, timeout=1)
    assert gate.state()["status"] == "OPEN"
