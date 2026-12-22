from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from backend.services.lifecycle_admission import LifecycleClosed, LifecycleGateError
from backend.services.training_management_composition import LocalTrainingDispatcher
from mvtec_system.training_evaluation import BoundedEvaluationExecutor


class _LeaseGate:
    def __init__(self):
        self.open = True
        self.calls = 0
        self.active = 0
        self.close_on_call: int | None = None
        self.on_close = None

    def state(self):
        if self.open:
            return {"status": "OPEN"}
        return {"status": "CLOSING", "purpose": "scheduled_shutdown"}

    @contextmanager
    def admit(self):
        self.calls += 1
        if self.close_on_call == self.calls:
            self.open = False
            if self.on_close:
                self.on_close()
        if not self.open:
            raise LifecycleClosed("closed")
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1


def test_training_dispatcher_rechecks_gate_before_dispatching_next_queued_job():
    gate = _LeaseGate()
    rows = [
        [],
        [SimpleNamespace(state="RUNNING", job_id="active-1")],
        [SimpleNamespace(state="SUCCEEDED", job_id="active-1")],
    ]

    class Manager:
        def __init__(self):
            self.dispatches = 0

        def list(self, *_args, **_kwargs):
            return rows.pop(0) if rows else []

        def dispatch_next(self, *_args):
            self.dispatches += 1

        def refresh(self, *_args):
            return None

    manager = Manager()
    dispatcher = LocalTrainingDispatcher(manager, namespace="test", poll_seconds=0.001,
                                         lifecycle_gate=gate)
    gate.close_on_call = 3
    gate.on_close = dispatcher._stop.set
    thread = threading.Thread(target=dispatcher._run, daemon=True)
    dispatcher._thread = thread
    thread.start()
    try:
        thread.join(timeout=2)
        assert not thread.is_alive(), f"dispatcher did not reach admission denial: {gate.calls} admission attempts"
        assert gate.calls == 3
        assert manager.dispatches == 1
        assert gate.active == 0
    finally:
        dispatcher.close(timeout_seconds=1)


def test_training_dispatcher_retains_active_lease_when_gate_state_is_unreadable(caplog):
    class UnreadableGate(_LeaseGate):
        def state(self):
            raise LifecycleGateError("lifecycle state is missing or invalid")

    gate = UnreadableGate()
    manager = SimpleNamespace(list=lambda *args, **kwargs: [])
    dispatcher = LocalTrainingDispatcher(manager, namespace="test", poll_seconds=0,
                                         lifecycle_gate=gate)
    lease = gate.admit()
    lease.__enter__()
    dispatcher._lease = lease
    dispatcher._stop.wait = lambda _seconds: dispatcher._stop.set()
    try:
        dispatcher._run()
        assert dispatcher._lease is lease
        assert gate.active == 1
        assert gate.calls == 1
        assert "Training dispatcher iteration failed (LifecycleGateError)" in caplog.text
    finally:
        dispatcher.close(timeout_seconds=1)
    assert gate.active == 0


def test_evaluation_holds_active_lease_until_background_future_finishes(tmp_path: Path):
    gate = _LeaseGate()
    started = threading.Event()
    finish = threading.Event()

    class Evaluator:
        evaluation_root = tmp_path / "evaluations"

        def evaluate(self, *_args, **_kwargs):
            started.set()
            assert finish.wait(3)
            return {"evaluation_id": "synthetic", "status": "completed"}

    executor = BoundedEvaluationExecutor(Evaluator(), maximum_pending=1, lifecycle_gate=gate)
    try:
        queued = executor.submit(tmp_path / "candidate", tmp_path / "dataset")
        assert queued["status"] == "queued"
        assert started.wait(2)
        assert gate.active == 1
        finish.set()
        deadline = time.monotonic() + 3
        while gate.active and time.monotonic() < deadline:
            time.sleep(0.01)
        assert gate.active == 0
    finally:
        finish.set()
        executor.close(wait=True)
