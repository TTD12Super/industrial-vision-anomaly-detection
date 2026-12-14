from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import ModuleType
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import closing


ROOT = Path(__file__).resolve().parents[3]

# Windows focused tests exercise state/schema and orchestration contracts. The
# real cross-process flock semantics are Linux-only and are separately required
# in the staged Ubuntu acceptance procedure.
fake_fcntl = ModuleType("fcntl")
fake_fcntl.LOCK_SH = 1
fake_fcntl.LOCK_EX = 2
fake_fcntl.LOCK_NB = 4
fake_fcntl.LOCK_UN = 8
fake_fcntl.flock = lambda _fd, _operation: None
sys.modules.setdefault("fcntl", fake_fcntl)


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gate_module = load("inspectra_lifecycle_admission_test", ROOT / "backend/services/lifecycle_admission.py")
safe = load("inspectra_safe_stop_test", ROOT / "deployment/systemd/inspectra_safe_stop.py")


def frozen_datetime(now):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz else now

    return FrozenDateTime


class LifecycleGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "lifecycle"
        self.root.mkdir()
        self.gate = gate_module.LifecycleGate(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_missing_state_fails_closed(self):
        with self.assertRaises(gate_module.LifecycleGateError):
            self.gate.admit().__enter__()

    def test_open_gate_admits_work_and_state_has_no_credentials(self):
        self.gate.set_open(allow_missing=True)
        with self.gate.admit():
            self.assertEqual(self.gate.state()["status"], "OPEN")
        raw = self.gate.state_path.read_text(encoding="utf-8")
        self.assertNotIn("token", raw.lower())
        self.assertNotIn("password", raw.lower())

    def test_close_denies_new_work_and_duplicate_request_is_idempotent(self):
        self.gate.set_open(allow_missing=True)
        requested = datetime(2026, 12, 13, 13, tzinfo=timezone.utc)
        expires = datetime(2026, 12, 14, 1, tzinfo=timezone.utc)
        first = self.gate.begin_close("schedule-1", requested, expires)
        again = self.gate.begin_close("schedule-2", requested, expires)
        self.assertEqual(first, again)
        with self.assertRaises(gate_module.LifecycleClosed):
            with self.gate.admit():
                self.fail("closed gate admitted work")

    def test_invalid_state_never_defaults_open(self):
        self.gate.state_path.write_text(json.dumps({"status": "OPEN"}), encoding="utf-8")
        with self.assertRaises(gate_module.LifecycleGateError):
            self.gate.admit().__enter__()

    def test_redirected_state_is_rejected(self):
        self.gate.set_open(allow_missing=True)
        self.gate.state_path.unlink()
        target = self.root / "target.json"
        target.write_text(json.dumps({"schema": self.gate.SCHEMA, "status": "OPEN"}), encoding="utf-8")
        try:
            self.gate.state_path.symlink_to(target)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlink creation is unavailable in this Windows environment: {type(exc).__name__}")
        with self.assertRaises(gate_module.LifecycleGateError):
            self.gate.state()

    def test_only_known_close_purposes_are_published(self):
        self.gate.set_open(allow_missing=True)
        with self.assertRaises(gate_module.LifecycleGateError):
            self.gate.begin_close("bad", datetime.now(timezone.utc), datetime.now(timezone.utc), purpose="unknown")

    def test_safe_reopen_requires_matching_close_and_idle_state(self):
        self.gate.set_open(allow_missing=True)
        now = datetime.now(timezone.utc)
        self.gate.begin_close("release", now, now, purpose="release_maintenance")
        with self.assertRaises(RuntimeError):
            self.gate.set_open_when_idle(
                expected_purpose="release_maintenance",
                check_idle=lambda: (_ for _ in ()).throw(RuntimeError("active durable work")),
                timeout=0.1,
            )
        self.assertEqual(self.gate.state()["status"], "CLOSING")
        with self.assertRaises(gate_module.LifecycleGateError):
            self.gate.set_open_when_idle(expected_purpose="scheduled_shutdown", check_idle=lambda: None)
        self.gate.set_open_when_idle(expected_purpose="release_maintenance", check_idle=lambda: None)
        self.assertEqual(self.gate.state()["status"], "OPEN")


class HostShutdownPolicyTests(unittest.TestCase):
    def _request_in_isolated_gate(self, now, request_id=None):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "lifecycle"
            root.mkdir()
            gate = gate_module.LifecycleGate(root)
            gate.set_open(allow_missing=True)
            release_lock = Path(folder) / "release.lock"
            fixed_datetime = frozen_datetime(now)

            with patch.object(safe, "GATE_ROOT", root), \
                    patch.object(safe, "SOURCE_ROOT", ROOT), \
                    patch.object(safe, "RELEASE_LOCK", release_lock), \
                    patch.object(safe, "datetime", fixed_datetime), \
                    patch.object(safe, "_check_storage"), \
                    patch.object(safe, "_verify_running_backend_gate"), \
                    patch.object(safe, "_run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
                result = safe.request(request_id)
            return result, gate.state()

    def test_default_request_ids_use_utc_at_2000_and_2100_vietnam_time(self):
        expected = {
            "2026-12-14T20:00:00+07:00": "scheduler-20261214T130000Z",
            "2026-12-14T21:00:00+07:00": "scheduler-20261214T140000Z",
        }
        for local_time, expected_id in expected.items():
            with self.subTest(local_time=local_time):
                result, state = self._request_in_isolated_gate(datetime.fromisoformat(local_time))
                self.assertEqual(result, 0)
                self.assertEqual(state["request_id"], expected_id)
                self.assertEqual(state["status"], "CLOSING")

    def test_request_without_id_closes_open_gate_and_duplicate_is_idempotent(self):
        now = datetime.fromisoformat("2026-12-14T20:00:00+07:00")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "lifecycle"
            root.mkdir()
            gate = gate_module.LifecycleGate(root)
            gate.set_open(allow_missing=True)
            release_lock = Path(folder) / "release.lock"
            fixed_datetime = frozen_datetime(now)
            with patch.object(safe, "GATE_ROOT", root), \
                    patch.object(safe, "SOURCE_ROOT", ROOT), \
                    patch.object(safe, "RELEASE_LOCK", release_lock), \
                    patch.object(safe, "datetime", fixed_datetime), \
                    patch.object(safe, "_check_storage"), \
                    patch.object(safe, "_verify_running_backend_gate"), \
                    patch.object(safe, "_run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
                self.assertEqual(safe.request(), 0)
                first = gate.state()
                self.assertEqual(safe.request(), 0)
            self.assertEqual(first["status"], "CLOSING")
            self.assertEqual(gate.state(), first)

    def test_explicit_request_ids_are_validated_and_preserved(self):
        now = datetime.fromisoformat("2026-12-14T21:00:00+07:00")
        result, state = self._request_in_isolated_gate(now, "operator.request-1:night")
        self.assertEqual(result, 0)
        self.assertEqual(state["request_id"], "operator.request-1:night")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "lifecycle"
            root.mkdir()
            gate = gate_module.LifecycleGate(root)
            gate.set_open(allow_missing=True)
            release_lock = Path(folder) / "release.lock"
            with patch.object(safe, "GATE_ROOT", root), \
                    patch.object(safe, "SOURCE_ROOT", ROOT), \
                    patch.object(safe, "RELEASE_LOCK", release_lock), \
                    patch.object(safe, "datetime", frozen_datetime(now)), \
                    patch.object(safe, "_check_storage"), \
                    patch.object(safe, "_verify_running_backend_gate"), \
                    patch.object(safe, "_acquire_release") as acquire, \
                    self.assertRaises(safe.SafeStopError):
                safe.request("invalid+identifier")
            acquire.assert_not_called()
            self.assertEqual(gate.state()["status"], "OPEN")

    def test_default_request_is_rejected_during_daytime_operating_window(self):
        now = datetime.fromisoformat("2026-12-14T19:59:59+07:00")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "lifecycle"
            root.mkdir()
            gate = gate_module.LifecycleGate(root)
            gate.set_open(allow_missing=True)
            with patch.object(safe, "GATE_ROOT", root), \
                    patch.object(safe, "SOURCE_ROOT", ROOT), \
                    patch.object(safe, "datetime", frozen_datetime(now)), \
                    patch.object(safe, "_check_storage"), \
                    patch.object(safe, "_verify_running_backend_gate"), \
                    patch.object(safe, "_acquire_release") as acquire, \
                    self.assertRaises(safe.SafeStopError):
                safe.request()
            acquire.assert_not_called()
            self.assertEqual(gate.state()["status"], "OPEN")

    def test_timer_is_armed_before_request_closes_admission(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "lifecycle"
            root.mkdir()
            gate = gate_module.LifecycleGate(root)
            gate.set_open(allow_missing=True)
            release_lock = Path(folder) / "release.lock"
            with patch.object(safe, "GATE_ROOT", root), patch.object(safe, "_check_storage"), \
                    patch.object(safe, "_verify_running_backend_gate"), \
                    patch.object(safe, "_window", return_value=False), \
                    patch.object(safe, "_acquire_release", side_effect=lambda timeout=20: os.open(release_lock, os.O_CREAT | os.O_RDWR)), \
                    patch.object(safe, "_run", side_effect=safe.SafeStopError("timer unavailable")), \
                    self.assertRaises(safe.SafeStopError):
                safe.request("timer-failure")
            self.assertEqual(gate.state()["status"], "OPEN")

    def test_next_open_is_bounded_to_0800_vietnam_time(self):
        night = datetime.fromisoformat("2026-12-13T21:15:00+07:00")
        early = datetime.fromisoformat("2026-12-14T06:00:00+07:00")
        self.assertEqual(safe._next_open(night).isoformat(), "2026-12-14T08:00:00+07:00")
        self.assertEqual(safe._next_open(early).isoformat(), "2026-12-14T08:00:00+07:00")

    def test_operating_window_uses_explicit_vietnam_timezone(self):
        day = datetime.fromisoformat("2026-12-14T08:00:00+07:00")
        night = datetime.fromisoformat("2026-12-14T20:00:00+07:00")
        self.assertTrue(safe._window(day))
        self.assertFalse(safe._window(night))

    def test_active_and_unresolved_states_prevent_idle_classification(self):
        for state in ("RUNNING", "STARTING", "CANCEL_REQUESTED", "UNRESOLVED"):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as folder:
                db = Path(folder) / "jobs.sqlite"
                with closing(sqlite3.connect(db)) as connection:
                    connection.execute("CREATE TABLE jobs(state TEXT NOT NULL)")
                    connection.execute("INSERT INTO jobs(state) VALUES(?)", (state,))
                    connection.commit()
                with patch.object(safe, "JOBS_DB", db):
                    self.assertIn(state, safe._training_state())

    def test_unknown_or_missing_job_state_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "jobs.sqlite"
            with closing(sqlite3.connect(db)) as connection:
                connection.execute("CREATE TABLE jobs(state TEXT NOT NULL)")
                connection.execute("INSERT INTO jobs(state) VALUES('MYSTERY')")
                connection.commit()
            with patch.object(safe, "JOBS_DB", db), self.assertRaises(safe.SafeStopError):
                safe._training_state()
        with patch.object(safe, "JOBS_DB", Path("Z:/missing/jobs.sqlite")), self.assertRaises(safe.SafeStopError):
            safe._training_state()

    def test_queued_jobs_are_preserved_but_not_treated_as_running(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "jobs.sqlite"
            with closing(sqlite3.connect(db)) as connection:
                connection.execute("CREATE TABLE jobs(state TEXT NOT NULL)")
                connection.execute("INSERT INTO jobs(state) VALUES('QUEUED')")
                connection.commit()
            with patch.object(safe, "JOBS_DB", db):
                self.assertEqual(safe._training_state(), ("QUEUED",))
                self.assertFalse(safe.ACTIVE_STATES.intersection(safe._training_state()))

    def test_active_training_defers_without_stopping_any_service(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "lifecycle"
            root.mkdir()
            gate = gate_module.LifecycleGate(root)
            gate.set_open(allow_missing=True)
            now = datetime.now(timezone.utc)
            gate.begin_close("scheduled-test", now, now.replace(year=now.year + 1))
            lock_path = Path(folder) / "release.lock"
            with patch.object(safe, "SOURCE_ROOT", ROOT), patch.object(safe, "GATE_ROOT", root), patch.object(safe, "_check_storage"), patch.object(safe, "_window", return_value=False), \
                    patch.object(safe, "_verify_running_backend_gate"), \
                    patch.object(safe, "_acquire_release", side_effect=lambda timeout=20: os.open(lock_path, os.O_CREAT | os.O_RDWR)), \
                    patch.object(safe, "_wait_active_idle", return_value=True), \
                    patch.object(safe, "_training_state", return_value=("RUNNING",)), \
                    patch.object(safe, "_run") as run:
                self.assertEqual(safe.attempt(), 0)
                run.assert_not_called()

    def test_idle_shutdown_orders_tunnel_app_database_then_poweroff(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "lifecycle"
            root.mkdir()
            gate = gate_module.LifecycleGate(root)
            gate.set_open(allow_missing=True)
            now = datetime.now(timezone.utc)
            gate.begin_close("scheduled-test", now, now.replace(year=now.year + 1))
            release_lock = Path(folder) / "release.lock"
            calls: list[tuple[str, ...]] = []

            def command(args, timeout, *, check=True):
                calls.append(tuple(args))
                if args[:3] == ["systemctl", "is-active", "--quiet"]:
                    return SimpleNamespace(returncode=1, stdout="", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(safe, "SOURCE_ROOT", ROOT), patch.object(safe, "GATE_ROOT", root), patch.object(safe, "_check_storage"), patch.object(safe, "_window", return_value=False), \
                    patch.object(safe, "_verify_running_backend_gate"), \
                    patch.object(safe, "_acquire_release", side_effect=lambda timeout=20: os.open(release_lock, os.O_CREAT | os.O_RDWR)), \
                    patch.object(safe, "_wait_active_idle", return_value=True), \
                    patch.object(safe, "_training_state", return_value=("SUCCEEDED",)), \
                    patch.object(safe, "_run", side_effect=command):
                self.assertEqual(safe.attempt(), 0)
            stop_calls = [call for call in calls if call[:2] == ("systemctl", "stop")]
            self.assertEqual(stop_calls, [
                ("systemctl", "stop", safe.TUNNEL_UNIT),
                ("systemctl", "stop", safe.APP_UNIT),
                ("systemctl", "stop", safe.MONGO_UNIT),
            ])
            self.assertIn(("systemctl", "poweroff"), calls)

    def test_failed_tunnel_stop_keeps_gate_closed_and_never_stops_dependencies(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "lifecycle"
            root.mkdir()
            gate = gate_module.LifecycleGate(root)
            gate.set_open(allow_missing=True)
            now = datetime.now(timezone.utc)
            gate.begin_close("scheduled-test", now, now.replace(year=now.year + 1))
            release_lock = Path(folder) / "release.lock"
            calls: list[tuple[str, ...]] = []

            def command(args, timeout, *, check=True):
                calls.append(tuple(args))
                if args[:2] == ["systemctl", "stop"] and args[2] == safe.TUNNEL_UNIT:
                    if check:
                        raise safe.SafeStopError("simulated failed tunnel stop")
                    return SimpleNamespace(returncode=1, stdout="", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(safe, "SOURCE_ROOT", ROOT), patch.object(safe, "GATE_ROOT", root), patch.object(safe, "_check_storage"), patch.object(safe, "_window", return_value=False), \
                    patch.object(safe, "_verify_running_backend_gate"), \
                    patch.object(safe, "_acquire_release", side_effect=lambda timeout=20: os.open(release_lock, os.O_CREAT | os.O_RDWR)), \
                    patch.object(safe, "_wait_active_idle", return_value=True), \
                    patch.object(safe, "_training_state", return_value=("SUCCEEDED",)), \
                    patch.object(safe, "_run", side_effect=command):
                with self.assertRaises(safe.SafeStopError):
                    safe.attempt()
            self.assertEqual(gate.state()["status"], "CLOSING")
            self.assertNotIn(("systemctl", "stop", safe.APP_UNIT), calls)
            self.assertNotIn(("systemctl", "stop", safe.MONGO_UNIT), calls)
            self.assertNotIn(("systemctl", "poweroff"), calls)

    def test_startup_and_stop_paths_are_integrated_with_shared_gate(self):
        app_source = (ROOT / "deployment/systemd/inspectra_app.py").read_text(encoding="utf-8")
        release_source = (ROOT / "deployment/release.sh").read_text(encoding="utf-8")
        main_source = (ROOT / "backend/main.py").read_text(encoding="utf-8")
        self.assertIn('"recover-start"', app_source)
        self.assertIn('"verify-stop-safe"', app_source)
        self.assertIn('maintenance-begin', release_source)
        self.assertIn('open-admission', release_source)
        self.assertIn('"verify-image"', app_source)
        self.assertIn('_verify_running_backend_gate()', release_source + (ROOT / "deployment/systemd/inspectra_safe_stop.py").read_text(encoding="utf-8"))
        self.assertLess(
            main_source.index("app.add_middleware(LifecycleAdmissionMiddleware"),
            main_source.index("app.add_middleware(ProtectedApiAuthMiddleware"),
        )

    def test_timer_request_requires_running_lifecycle_capable_backend(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "lifecycle"
            root.mkdir()
            gate = gate_module.LifecycleGate(root)
            gate.set_open(allow_missing=True)
            release_lock = Path(folder) / "release.lock"
            with patch.object(safe, "GATE_ROOT", root), patch.object(safe, "_check_storage"), \
                    patch.object(safe, "_verify_running_backend_gate", side_effect=safe.SafeStopError("old image")), \
                    patch.object(safe, "_window", return_value=False), \
                    patch.object(safe, "_acquire_release", side_effect=lambda timeout=20: os.open(release_lock, os.O_CREAT | os.O_RDWR)), \
                    patch.object(safe, "_run") as run:
                with self.assertRaises(safe.SafeStopError):
                    safe.request("old-backend")
            run.assert_not_called()
            self.assertEqual(gate.state()["status"], "OPEN")

    def test_stop_timer_is_bounded_and_does_not_force_kill(self):
        timer = (ROOT / "deployment/systemd/inspectra-safe-stop.timer").read_text(encoding="utf-8")
        service = (ROOT / "deployment/systemd/inspectra-safe-stop.service").read_text(encoding="utf-8")
        source = (ROOT / "deployment/systemd/inspectra_safe_stop.py").read_text(encoding="utf-8")
        self.assertIn("OnUnitActiveSec=5min", timer)
        self.assertIn("TimeoutStartSec=360", service)
        self.assertNotIn("kill --", source)
        self.assertNotIn("docker rm", source)


if __name__ == "__main__":
    unittest.main()
