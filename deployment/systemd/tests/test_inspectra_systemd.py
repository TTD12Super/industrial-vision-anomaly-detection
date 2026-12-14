from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import subprocess


ROOT = Path(__file__).resolve().parents[3]
SYSTEMD = ROOT / "deployment" / "systemd"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


app = load_module("inspectra_app_task48", SYSTEMD / "inspectra_app.py")
public = load_module("inspectra_public_task48", SYSTEMD / "public_readiness.py")


def service_unit_contents() -> dict[str, str]:
    result = {
        "inspectra-app.service": (SYSTEMD / "inspectra-app.service").read_text(encoding="utf-8"),
        "docker.service": (SYSTEMD / "docker.service.d" / "inspectra-storage.conf").read_text(encoding="utf-8"),
        "inspectra-mongodb.service": (SYSTEMD / "inspectra-mongodb.service.d" / "docker-order.conf").read_text(encoding="utf-8"),
        "inspectra-cloudflared.service": (SYSTEMD / "inspectra-cloudflared.service.d" / "app-order.conf").read_text(encoding="utf-8"),
    }
    return result


class ReleaseCheckpointTests(unittest.TestCase):
    def test_valid_digest_pair(self):
        backend = "ghcr.io/ttd12super/inspectra-backend@sha256:" + "a" * 64
        caddy = "ghcr.io/ttd12super/inspectra-caddy@sha256:" + "b" * 64
        self.assertEqual(app.validate_release_pair({"backend": backend, "caddy": caddy}), {"backend": backend, "caddy": caddy})

    def test_rejects_tag_missing_digest_swapped_component_and_extra_fields(self):
        good_backend = "ghcr.io/ttd12super/inspectra-backend@sha256:" + "a" * 64
        good_caddy = "ghcr.io/ttd12super/inspectra-caddy@sha256:" + "b" * 64
        for pair in (
            {"backend": "ghcr.io/ttd12super/inspectra-backend:latest", "caddy": good_caddy},
            {"backend": good_caddy, "caddy": good_backend},
            {"backend": good_backend, "caddy": good_caddy, "other": "value"},
            None,
        ):
            with self.subTest(pair=pair), self.assertRaises(app.StartupError):
                app.validate_release_pair(pair)

    def test_checkpoint_file_and_parent_modes_are_fail_closed(self):
        parent = SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=0)
        checkpoint = SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_uid=0)
        app.validate_checkpoint_metadata(checkpoint, parent)
        with self.assertRaises(app.StartupError):
            app.validate_checkpoint_metadata(SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_uid=0), parent)
        with self.assertRaises(app.StartupError):
            app.validate_checkpoint_metadata(checkpoint, SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_uid=0))


class StartupSafetyTests(unittest.TestCase):
    def test_mongo_probe_uses_protected_env_file_without_secret_arguments(self):
        env_file = Path("/etc/inspectra/compose.env")
        cmd = app._mongo_probe_command(env_file, "ghcr.io/ttd12super/inspectra-backend@sha256:" + "a" * 64, "probe-unique")
        self.assertIn("--env-file", cmd)
        self.assertIn(str(env_file), cmd)
        self.assertNotIn("--password", cmd)
        self.assertNotIn("MONGODB_URI=", " ".join(cmd))
        self.assertIn("--user", cmd)
        self.assertIn("10001:10001", cmd)
        self.assertIn("--read-only", cmd)
        compile(app.DATABASE_PROBE, "inspectra-mongodb-ping", "exec")

    def test_normal_compose_start_never_builds_or_pulls(self):
        cmd = app._compose_up_command(Path("/etc/inspectra/compose.env"))
        self.assertIn("--no-build", cmd)
        self.assertEqual(cmd[cmd.index("--pull") + 1], "never")
        self.assertEqual(cmd[-2:], ["backend", "caddy"])

    def test_rendered_compose_must_match_checkpoint_and_systemd_restart_policy(self):
        refs = {
            "backend": "ghcr.io/ttd12super/inspectra-backend@sha256:" + "a" * 64,
            "caddy": "ghcr.io/ttd12super/inspectra-caddy@sha256:" + "b" * 64,
        }
        config = {"services": {
            "backend": {"image": refs["backend"], "restart": "no"},
            "caddy": {"image": refs["caddy"], "restart": "no"},
        }}
        outputs = [
            subprocess.CompletedProcess([], 0, json.dumps(config), ""),
            subprocess.CompletedProcess([], 0, "policy passed", ""),
        ]
        with patch.object(app, "_run", side_effect=outputs):
            app._check_compose(Path("/etc/inspectra/compose.env"), {}, refs)
        config["services"]["backend"]["restart"] = "unless-stopped"
        outputs = [
            subprocess.CompletedProcess([], 0, json.dumps(config), ""),
            subprocess.CompletedProcess([], 0, "policy passed", ""),
        ]
        with patch.object(app, "_run", side_effect=outputs), self.assertRaisesRegex(app.StartupError, "restart policies"):
            app._check_compose(Path("/etc/inspectra/compose.env"), {}, refs)

    def test_image_metadata_requires_amd64_nonroot_and_matching_source(self):
        good = "amd64|10001:10001|" + "a" * 40
        with patch.object(app, "_require_ok", side_effect=[good, good]):
            app._check_images({"backend": "backend-ref", "caddy": "caddy-ref"})
        with patch.object(app, "_require_ok", side_effect=[good, "arm64|10001:10001|" + "a" * 40]):
            with self.assertRaisesRegex(app.StartupError, "architecture"):
                app._check_images({"backend": "backend-ref", "caddy": "caddy-ref"})

    def test_storage_preflight_failure_fails_closed(self):
        failed = subprocess.CompletedProcess([], 78, "", "")
        with patch.object(app, "_run", return_value=failed), self.assertRaises(app.StartupError):
            app._check_storage(Path("/mnt/inspectra"), app.DEFAULT_STORAGE_UUID)

    def test_database_probe_failure_cleans_only_its_own_probe(self):
        failed = subprocess.CompletedProcess([], 1, "", "")
        with patch.object(app, "_run", return_value=failed), patch.object(app, "_cleanup_probe") as cleanup:
            self.assertFalse(app._mongo_ping(Path("/etc/inspectra/compose.env"), "backend@sha256:" + "a" * 64))
            cleanup.assert_called_once()

    def test_database_probe_success_verifies_ephemeral_container_cleanup(self):
        passed = subprocess.CompletedProcess([], 0, "", "")
        with patch.object(app, "_run", return_value=passed), patch.object(app, "_cleanup_probe") as cleanup:
            self.assertTrue(app._mongo_ping(Path("/etc/inspectra/compose.env"), "backend@sha256:" + "a" * 64))
            cleanup.assert_called_once()

    def test_unhealthy_liveness_fails_without_retrying_forever(self):
        with patch.object(app, "_service_health", side_effect=["unhealthy", "starting"]):
            with self.assertRaisesRegex(app.StartupError, "liveness healthcheck failed"):
                app._wait_for_liveness(Path("/etc/inspectra/compose.env"), {}, timeout=0.01)

    def test_command_timeout_is_bounded_failure(self):
        with patch.object(app.subprocess, "run", side_effect=subprocess.TimeoutExpired(["docker"], 1)):
            with self.assertRaisesRegex(app.StartupError, "timed out"):
                app._run(["docker", "inspect"], timeout=1)

    def test_public_readiness_contract_and_url(self):
        self.assertTrue(public._valid_url("https://lamkhang.site/api/health"))
        for value in (
            "http://lamkhang.site/api/health",
            "https://evil.example/api/health",
            "https://user:pass@lamkhang.site/api/health",
            "https://lamkhang.site/api/health?x=1",
        ):
            with self.subTest(value=value):
                self.assertFalse(public._valid_url(value))
        ready = {"status": "ok", "database": "connected", "ai": {"ready": True, "deployment_authorized": True, "integrity_verified": True}}
        with tempfile.TemporaryDirectory() as directory:
            body = Path(directory) / "health.json"
            body.write_text(json.dumps(ready), encoding="utf-8")
            self.assertTrue(public._ready_body(body))
            ready["database"] = "disconnected"
            body.write_text(json.dumps(ready), encoding="utf-8")
            self.assertFalse(public._ready_body(body))

    def test_public_readiness_is_not_a_tunnel_startup_credential_dependency(self):
        unit = (SYSTEMD / "inspectra-cloudflared.service.d" / "app-order.conf").read_text(encoding="utf-8")
        backend_auth = (ROOT / "backend" / "security" / "access.py").read_text(encoding="utf-8")
        middleware = (ROOT / "backend" / "middleware" / "protected_api_auth.py").read_text(encoding="utf-8")
        self.assertNotIn("ExecStartPost", unit)
        self.assertNotIn("access-readiness.curl", unit)
        self.assertIn("cf-access-jwt-assertion", middleware)
        self.assertIn("settings.access_operator_emails", backend_auth)
        self.assertIn('"email"', backend_auth)


class LifecycleOrderingTests(unittest.TestCase):
    def test_active_source_paths_agree_across_unit_helper_and_runbook(self):
        active_root = "/opt/inspectra/releases/task4-9-training-safe-shutdown"
        previous_root = "/opt/inspectra/releases/task4-8-automatic-recovery"
        rollback_root = "/opt/inspectra/releases/task4-3-mongodb-network"
        unit = (SYSTEMD / "inspectra-app.service").read_text(encoding="utf-8")
        safe_service = (SYSTEMD / "inspectra-safe-stop.service").read_text(encoding="utf-8")
        request_service = (SYSTEMD / "inspectra-safe-stop-request.service").read_text(encoding="utf-8")
        docker_dropin = (SYSTEMD / "docker.service.d" / "inspectra-storage.conf").read_text(encoding="utf-8")
        helper = (SYSTEMD / "inspectra_app.py").read_text(encoding="utf-8")
        safe_helper = (SYSTEMD / "inspectra_safe_stop.py").read_text(encoding="utf-8")
        runbook = (ROOT / "deployment" / "task4-8-recovery-operations.md").read_text(encoding="utf-8")
        lifecycle_runbook = (ROOT / "deployment" / "training-safe-shutdown-operations.md").read_text(encoding="utf-8")
        self.assertEqual(app.SOURCE_ROOT.as_posix(), active_root)
        self.assertIn("ExecStartPre=/bin/sh ", docker_dropin)
        for path in (
            f"{active_root}/deployment/training-safe-shutdown-operations.md",
            f"{active_root}/deployment/systemd/inspectra_app.py",
            f"{active_root}/deployment/systemd/inspectra_safe_stop.py",
            f"{active_root}/deployment/systemd/storage-guard",
        ):
            self.assertIn(path, unit + safe_service + request_service + docker_dropin)
        self.assertIn(f"source_root={active_root}", lifecycle_runbook)
        self.assertIn(f"cd {active_root}", lifecycle_runbook)
        self.assertIn(f"candidate={active_root}", lifecycle_runbook)
        self.assertIn("SYSTEMD_UNIT_PATH=", lifecycle_runbook)
        self.assertNotIn(previous_root, unit + safe_service + request_service + docker_dropin + helper + safe_helper)
        self.assertNotIn(rollback_root, unit + safe_service + request_service + docker_dropin + helper + safe_helper)
        self.assertIn(previous_root, lifecycle_runbook)
        self.assertIn(rollback_root, lifecycle_runbook)
        self.assertIn("from `/opt/inspectra/releases/task4-8-automatic-recovery`", runbook)
        self.assertIn("Scheduler", lifecycle_runbook)
        self.assertIn("maintenance-begin", lifecycle_runbook)
        rollback = lifecycle_runbook.split("## Rollback", 1)[1]
        self.assertNotIn(f"tee {rollback_root}/deployment/compose.yaml", rollback)

    def test_ordering_graph_is_acyclic_and_has_required_edges(self):
        contents = service_unit_contents()
        edges: dict[str, set[str]] = {}
        for unit, text in contents.items():
            current = ""
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("[") and line.endswith("]"):
                    current = line[1:-1]
                elif current == "Unit" and "=" in line and not line.startswith("#"):
                    key, values = line.split("=", 1)
                    if key == "After":
                        for dep in values.split():
                            edges.setdefault(dep, set()).add(unit)
                    elif key == "Before":
                        for target in values.split():
                            edges.setdefault(unit, set()).add(target)
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str):
            if node in visiting:
                self.fail(f"systemd ordering cycle includes {node}")
            if node in visited:
                return
            visiting.add(node)
            for child in edges.get(node, set()):
                visit(child)
            visiting.remove(node)
            visited.add(node)

        for node in edges:
            visit(node)
        self.assertIn("docker.service", edges)
        self.assertIn("inspectra-mongodb.service", edges["docker.service"])
        self.assertIn("inspectra-app.service", edges["inspectra-mongodb.service"])
        self.assertIn("inspectra-cloudflared.service", edges["inspectra-app.service"])

    def test_restart_policies_do_not_bypass_systemd_gate(self):
        compose = (ROOT / "deployment" / "compose.yaml").read_text(encoding="utf-8")
        self.assertEqual(compose.count('restart: "no"'), 2)
        app_unit = (SYSTEMD / "inspectra-app.service").read_text(encoding="utf-8")
        self.assertIn("Requires=docker.service inspectra-mongodb.service", app_unit)
        self.assertIn("After=docker.service inspectra-mongodb.service mnt-inspectra.mount", app_unit)
        self.assertIn("Restart=no", app_unit)
        self.assertNotIn("PartOf=docker.service", app_unit)
        self.assertIn("StartLimitBurst=3", app_unit)
        tunnel = (SYSTEMD / "inspectra-cloudflared.service.d" / "app-order.conf").read_text(encoding="utf-8")
        self.assertIn("After=inspectra-app.service", tunnel)
        self.assertNotIn("ExecStartPost", tunnel)

    def test_recovery_and_release_share_lock_and_production_compose_pair(self):
        release = (ROOT / "deployment" / "release.sh").read_text(encoding="utf-8")
        self.assertIn("/run/lock/inspectra-release.lock", release)
        self.assertEqual(str(app.DOCKER_SOCKET_LOCK).replace("\\", "/"), "/run/lock/inspectra-release.lock")
        self.assertIn("compose.yaml", " ".join(app._compose_args(Path("/etc/inspectra/compose.env"))))
        self.assertIn("compose.production.yaml", " ".join(app._compose_args(Path("/etc/inspectra/compose.env"))))


if __name__ == "__main__":
    unittest.main()
