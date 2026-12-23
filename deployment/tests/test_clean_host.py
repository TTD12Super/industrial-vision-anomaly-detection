"""Host-only first-install tests. Docker, Nitro and the HTTPS edge are explicit doubles."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deployment import clean_host as host, recovery_readiness, release_state


class TestCleanHost(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        (self.root / "state").mkdir()
        (self.root / "state/.inspectra-storage-uuid").touch()
        stack.enter_context(patch.object(host, "ROOT", self.root))
        # Permissions are separately checked below. These transaction tests run as an unprivileged CI user.
        stack.enter_context(patch.object(host.custody, "protected_dir", self.protected_dir))
        stack.enter_context(patch.object(host.custody, "protected_bytes", self.protected_bytes))
        lock = self.root / "release.lock"
        lock.touch()
        stack.enter_context(patch.object(host.app, "DOCKER_SOCKET_LOCK", lock))
        stack.enter_context(patch.object(host, "release_lock", lock.open))
        self.scope = {"filesystem_uuid": "test-only"}
        self.install = host.InstallState(self.root, "a" * 64)
        self.running = False
        self.checks = []
        # The same gate object models persistent state for all resumes of this transaction.
        from backend.services.lifecycle_admission import LifecycleGate
        lifecycle = self.root / "state/management/lifecycle"
        lifecycle.mkdir(parents=True)
        self.gate = LifecycleGate(lifecycle)
        # Pristine state is restored until the first mocked activation.
        lifecycle.rmdir()
        lifecycle.parent.rmdir()
        for name in ("verify_installed_units", "require_routing_fenced", "verify_storage", "verify_environment", "check_initial_access",
                     "verify_pair", "verify_artifacts", "verify_mongo"):
            stack.enter_context(patch.object(host, name, side_effect=lambda *args, step=name, **kw: self.checks.append(step)))
        for name in ("_check_compose", "_wait_for_liveness"):
            stack.enter_context(patch.object(host.app, name))
        stack.enter_context(patch.object(host, "verify_containers", side_effect=self.verify_containers))
        stack.enter_context(patch.object(host, "gate_state", side_effect=self.gate_state))
        stack.enter_context(patch.object(host, "verify_empty_ledger", side_effect=lambda: self.checks.append("empty")))
        stack.enter_context(patch.object(host, "authenticate", side_effect=lambda *_: self.checks.append("https")))
        stack.enter_context(patch.object(host, "command", side_effect=self.activate))

    @staticmethod
    def protected_dir(path, mode):
        if not path.is_dir() or path.is_symlink() or path.stat().st_mode & 0o777 != mode:
            raise ValueError("unsafe temporary state directory")

    @staticmethod
    def protected_bytes(path, mode):
        if not path.is_file() or path.is_symlink() or path.stat().st_mode & 0o777 != mode:
            raise ValueError("unsafe temporary record")
        return path.read_bytes()

    def gate_state(self, committed, *, may_initialize):
        from datetime import datetime, timedelta, timezone
        if not self.gate.state_path.exists() and may_initialize:
            self.gate.root.mkdir(parents=True)
            self.gate.set_open(allow_missing=True)
            now = datetime.now(timezone.utc)
            self.gate.begin_close(host.REQUEST, now, now + timedelta(hours=2), purpose="release_maintenance")
        if not committed:
            self.assertEqual(self.gate.state()["status"], "CLOSING")
        return self.gate

    def verify_containers(self, _env, *, fresh=False, running=False):
        if fresh:
            self.assertFalse(self.running)
        if running:
            self.assertTrue(self.running)
        return self.running

    def activate(self, *args, **kwargs):
        self.assertIn("--pull", args)
        self.assertIn("never", args)
        self.assertTrue(self.install.journal.exists())
        self.assertEqual(self.gate.state()["status"], "CLOSING")
        self.running = True
        self.checks.append("activation")

    def run_install(self, digest="a" * 64):
        host.install(self.scope, digest)

    def test_first_install_creates_checkpoint_after_authenticated_readiness(self):
        def readiness(*_):
            self.assertFalse(self.install.checkpoint.exists())
            self.assertFalse(self.install.receipt.exists())
            self.assertEqual(self.gate.state()["status"], "CLOSING")
        with patch.object(host, "authenticate", side_effect=readiness):
            self.run_install()
        self.assertEqual(self.install.phase(), "complete")
        self.assertEqual(release_state.read(self.install.checkpoint), {"current": host.PAIR, "previous": None})
        self.assertEqual(self.gate.state()["status"], "OPEN")

    def test_existing_management_or_prediction_data_is_refused(self):
        (self.root / "state/management").mkdir()
        with self.assertRaisesRegex(host.BootstrapError, "not a fresh"):
            self.run_install()
        self.assertFalse(self.install.journal.exists())
        self.assertFalse(self.running)

    def test_readiness_failure_then_resume_retains_running_pair_and_closed_gate(self):
        with patch.object(host, "authenticate", side_effect=host.BootstrapError("machine readiness failure")):
            with self.assertRaisesRegex(host.BootstrapError, "machine readiness"):
                self.run_install()
        self.assertEqual(self.install.phase(), "pending")
        self.assertFalse(self.install.checkpoint.exists())
        self.assertEqual(self.gate.state()["status"], "CLOSING")
        self.run_install()
        self.assertEqual(self.checks.count("activation"), 1)
        self.assertEqual(self.install.phase(), "complete")

    def test_interrupted_after_checkpoint_write_resumes_exact_pair(self):
        write = release_state.atomic_json

        def interrupted(path, data):
            if path == self.install.receipt:
                raise OSError("interrupted before receipt fsync")
            write(path, data)

        with patch.object(release_state, "atomic_json", side_effect=interrupted):
            with self.assertRaises(OSError):
                self.run_install()
        self.assertTrue(self.install.checkpoint.exists())
        self.assertEqual(self.install.phase(), "pending")
        self.assertEqual(self.gate.state()["status"], "CLOSING")
        with self.assertRaisesRegex(host.BootstrapError, "conflicting identity"):
            self.run_install("b" * 64)
        self.run_install()
        self.assertEqual(self.checks.count("activation"), 1)

    def test_committed_before_open_failure_resumes(self):
        with patch.object(self.gate, "set_open_when_idle", side_effect=RuntimeError("open refused")):
            with self.assertRaisesRegex(RuntimeError, "open refused"):
                self.run_install()
        self.assertEqual(self.install.phase(), "committed")
        self.assertEqual(self.gate.state()["status"], "CLOSING")
        self.run_install()
        self.assertEqual(self.install.phase(), "complete")

    def test_reboot_after_open_before_journal_removal_reuses_data_and_pair(self):
        with patch.object(host.InstallState, "finish", side_effect=RuntimeError("interrupted after open")):
            with self.assertRaisesRegex(RuntimeError, "after open"):
                self.run_install()
        self.assertEqual(self.install.phase(), "committed")
        self.assertEqual(self.gate.state()["status"], "OPEN")
        self.running = False
        self.run_install()
        self.assertEqual(self.checks.count("activation"), 2)
        self.assertEqual(self.install.phase(), "complete")

    def test_unrelated_or_redirected_journal_is_not_overwritten(self):
        self.install.directory.mkdir(mode=0o700)
        foreign = self.root / "foreign"
        foreign.write_text("{}", encoding="utf8")
        self.install.journal.symlink_to(foreign)
        with self.assertRaises(ValueError):
            self.run_install()
        self.assertFalse(self.running)
        self.assertTrue(self.install.journal.is_symlink())


class TestCleanHostBoundaries(unittest.TestCase):
    def test_frozen_pair_matches_digest_labels_and_architecture(self):
        def inspect(*args):
            return json.dumps([{"RepoDigests": [args[-1]], "Os": "linux", "Architecture": "amd64",
                                "Config": {"User": "10001:10001", "Labels": {
                                    "org.opencontainers.image.revision": host.REVISION}}}])
        with patch.object(host, "command", side_effect=inspect):
            host.verify_pair()
        image, = json.loads(inspect("", host.PAIR["backend"]))
        for wrong in (dict(image, RepoDigests=[]), dict(image, Architecture="arm64"),
                      dict(image, Config={"User": "10001:10001", "Labels": {
                          "org.opencontainers.image.revision": "0" * 40}})):
            with self.subTest(wrong=wrong), patch.object(host, "command", return_value=json.dumps([wrong])):
                with self.assertRaisesRegex(host.BootstrapError, "source identity"):
                    host.verify_pair()

    @unittest.skipUnless(getattr(os, "geteuid", lambda: -1)() == 0, "root-owned approval fixture")
    def test_helper_bytes_and_approval_are_independent(self):
        with tempfile.TemporaryDirectory() as temporary:
            helper = Path(temporary) / "helper.py"
            helper.write_text("# reviewed", encoding="utf8")
            # Only the checkout's own parent-chain ownership is substituted here,
            # because the test tree resides under the deliberately writable /tmp.
            scope = {"instance_id": "i-" + "1" * 17, "volume_id": "vol-" + "2" * 17,
                     "filesystem_uuid": "a14fd14e-91ae-444f-8d3a-abcdef123456",
                     "mount": str(host.ROOT), "origin": "https://inspectra-new.example",
                     "environment_sha256": "a" * 64, "inventory_sha256": "b" * 64,
                     "access_sha256": "f" * 64, "tunnel_sha256": "1" * 64,
                     "mongo_image": "mongo@sha256:" + "e" * 64,
                     "helpers": {"helper.py": "c" * 64}}
            class StagedSource:
                parents = ()

                def lstat(self):
                    return Path(temporary).lstat()

                def __truediv__(self, name):
                    return Path(temporary) / name

            with patch.object(host, "SOURCE", StagedSource()), patch.object(host, "PINNED", ("helper.py",)), \
                    patch.object(host.custody, "protected_dir"), \
                    patch.object(host.custody, "protected_bytes", side_effect=lambda *_: json.dumps(scope).encode()), \
                    patch.object(host, "verify_storage") as storage:
                with self.assertRaisesRegex(host.BootstrapError, "integrity"):
                    host.approved_host()
                storage.assert_not_called()
                scope["helpers"]["helper.py"] = hashlib.sha256(helper.read_bytes()).hexdigest()
                host.approved_host()
                helper.write_text("# changed", encoding="utf8")
                with self.assertRaisesRegex(host.BootstrapError, "integrity"):
                    host.approved_host()

    @unittest.skipUnless(getattr(os, "geteuid", lambda: -1)() == 0, "real gate ownership and POSIX flock")
    def test_production_admission_stays_closed_and_refuses_busy_reopening(self):
        from backend.services.lifecycle_admission import LifecycleClosed, LifecycleGate, LifecycleGateError
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "state").mkdir()
            with patch.object(host, "ROOT", root), patch.object(host.stop, "_gate_class", return_value=LifecycleGate):
                gate = host.gate_state(False, may_initialize=True)
                with self.assertRaises(LifecycleClosed):
                    with gate.admit():
                        self.fail("training started before installation acceptance")
                with gate.admit_internal(purposes={"release_maintenance"}):
                    with self.assertRaisesRegex(LifecycleGateError, "did not drain"):
                        gate.set_open_when_idle(expected_purpose="release_maintenance",
                                                expected_request_id=host.REQUEST, check_idle=lambda: None,
                                                timeout=0.05)
                self.assertEqual(gate.state()["status"], "CLOSING")
                # No ordinary-recovery purpose can claim or reopen this request.
                with self.assertRaises(host.stop.SafeStopError):
                    host.stop._require_ordinary_gate(gate.state())

    def test_mount_shape_and_custody_fail_before_application_use(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(host, "ROOT", root), patch.object(host.custody, "check_host") as check, \
                    patch.object(host.app, "_check_storage") as storage, \
                    patch.object(host, "command", return_value=str(root)):
                scope = {"instance_id": "i-example", "volume_id": "vol-example", "filesystem_uuid": "fresh"}
                host.verify_storage(scope)
                check.assert_called_once_with(root, {"destination_instance": "i-example",
                                                      "destination_volume": "vol-example"})
                storage.assert_called_once_with(root, "fresh")
                check.side_effect = ValueError("wrong Nitro device or host")
                with self.assertRaisesRegex(ValueError, "wrong Nitro"):
                    host.verify_storage(scope)
                storage.assert_called_once()
                check.side_effect = None
                storage.side_effect = host.app.StartupError("wrong UUID")
                with self.assertRaisesRegex(host.app.StartupError, "wrong UUID"):
                    host.verify_storage(scope)

    @unittest.skipUnless(getattr(os, "geteuid", lambda: -1)() == 0, "real root lock ownership check")
    def test_competing_installer_uses_same_nofollow_release_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            lock = Path(temporary) / "release.lock"
            with patch.object(host.app, "DOCKER_SOCKET_LOCK", lock):
                with host.release_lock():
                    with self.assertRaises(BlockingIOError):
                        host.release_lock()
                    with self.assertRaises(host.app.StartupError):
                        host.app._lock_release()
                lock.unlink()
                lock.symlink_to("/dev/null")
                with self.assertRaises(OSError):
                    host.release_lock()

    def test_clean_readiness_requires_protected_active_raw_patchcore(self):
        payload = {"deployment_mode": "protected_cloud", "management_enabled": True,
                   "ai": {"localization": {"method": "raw_patchcore", "ready": True,
                                          "configured": True, "pair_compatible": True}}}
        self.assertTrue(recovery_readiness.clean_ready(payload))
        for key, value in (("method", "legacy_exact_knn"), ("ready", False), ("pair_compatible", False)):
            localization = payload["ai"]["localization"].copy()
            payload["ai"]["localization"][key] = value
            self.assertFalse(recovery_readiness.clean_ready(payload))
            payload["ai"]["localization"] = localization

    def test_clean_host_has_no_active_or_unresolved_shutdown_exemption(self):
        host.clean_training_idle(("QUEUED", "SUCCEEDED"))
        for state in ("STARTING", "RUNNING", "CANCEL_REQUESTED", "UNRESOLVED"):
            with self.subTest(state=state), self.assertRaises(host.stop.SafeStopError):
                host.clean_training_idle((state,))
        with self.assertRaises(host.stop.SafeStopError):
            host.clean_training_idle((), offline=True)

    def test_clean_restart_waits_for_drained_and_stopped_pair(self):
        from contextlib import nullcontext
        from backend.services.lifecycle_admission import LifecycleGate
        with tempfile.TemporaryDirectory() as temporary:
            gate = LifecycleGate(Path(temporary))
            gate.set_open(allow_missing=True)
            with patch.object(host, "release_lock", side_effect=nullcontext), \
                    patch.object(host.stop, "_window", return_value=True), \
                    patch.object(host.stop, "_verify_running_backend_gate"), \
                    patch.object(host.stop, "_gate_class", return_value=lambda _: gate), \
                    patch.object(host.stop, "_wait_active_idle", side_effect=(False, True)), \
                    patch.object(host.stop, "_require_durable_idle") as idle:
                with self.assertRaisesRegex(host.BootstrapError, "prevents restart"):
                    host.prepare_restart()
                self.assertEqual(gate.state()["request_id"], host.RESTART_REQUEST)
                host.prepare_restart()
                with patch.object(host, "command", return_value="true"):
                    with self.assertRaisesRegex(host.BootstrapError, "have stopped"):
                        host.recover_restart()
                idle.assert_not_called()
                self.assertEqual(gate.state()["status"], "CLOSING")
                with patch.object(host, "command", return_value="false"):
                    self.assertEqual(host.recover_restart(), 0)
                idle.assert_called_once_with()
                self.assertEqual(gate.state()["status"], "OPEN")

    def test_ordinary_and_recovery_release_entrypoint_refuses_clean_host(self):
        shell = (host.SOURCE / "deployment/release.sh").read_text()
        condition = shell.index('[[ -e /etc/inspectra/clean-host.json')
        self.assertLess(shell.index("flock -n 9"), condition)
        self.assertLess(condition, shell.index("require-ordinary-admission"))
        self.assertIn('(( ! bootstrap ))', shell)

    def test_clean_service_dropins_use_bound_wrapper_and_keep_legacy_pin(self):
        directory = host.SOURCE / "deployment/systemd/clean-host"
        expected = {
            "docker.service.d/inspectra-storage.conf": "storage-guard",
            "inspectra-mongodb.service.d/clean-host.conf": "storage-guard",
            "inspectra-app.service.d/clean-host.conf": "app stop",
            "inspectra-safe-stop.service.d/clean-host.conf": "safe-stop attempt",
            "inspectra-safe-stop-request.service.d/clean-host.conf": "safe-stop request",
            "inspectra-cloudflared.service.d/clean-host.conf": "require-installed",
        }
        for name, action in expected.items():
            self.assertIn("deployment/clean_host.py " + action, (directory / name).read_text())
        helper = host.SOURCE / "deployment/systemd/inspectra_safe_stop.py"
        self.assertEqual(host.sha256(helper), host.inspectra_deploy.QUALIFICATION_HELPER_SHA256)


if __name__ == "__main__":
    unittest.main()
