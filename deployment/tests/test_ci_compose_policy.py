from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import unittest


POLICY = Path(__file__).parents[1] / "ci" / "verify_compose_policy.py"
RUNNER = Path(__file__).parents[1] / "ci" / "run_focused_tests.py"
DEPLOYMENT = Path(__file__).parents[1]


def valid_config() -> dict:
    return {
        "services": {
            "backend": {
                "init": True,
                "ports": [],
                "expose": ["8000"],
                "command": ["python", "-m", "uvicorn", "backend.main:app", "--workers", "1"],
                "volumes": [
                    {"target": "/opt/inspectra/artifacts/exact-knn", "read_only": True},
                    {"target": "/opt/inspectra/artifacts/raw-patchcore", "read_only": True},
                ],
            },
            "caddy": {
                "init": True,
                "read_only": True,
                "ports": [{"host_ip": "127.0.0.1", "target": 8080}],
                "depends_on": {"backend": {"condition": "service_healthy"}},
            },
        }
    }


def valid_production_network_config() -> dict:
    config = valid_config()
    config["services"]["backend"]["networks"] = {
        "inspectra": {}, "inspectra-db-net": {}
    }
    config["services"]["caddy"]["networks"] = {"inspectra": {}}
    config["networks"] = {
        "inspectra-db-net": {"external": True, "name": "inspectra-db-net"}
    }
    return config


class ComposePolicyTests(unittest.TestCase):
    def check_config(self, config: dict, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(POLICY), *args], input=json.dumps(config),
            text=True, capture_output=True, check=False,
        )

    def test_accepts_backend_only_membership_on_external_production_mongo_network(self) -> None:
        result = self.check_config(valid_production_network_config(), "--require-private-mongodb")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_production_policy_rejects_caddy_membership_on_mongo_network(self) -> None:
        config = valid_production_network_config()
        config["services"]["caddy"]["networks"]["inspectra-db-net"] = {}
        self.assertNotEqual(self.check_config(config, "--require-private-mongodb").returncode, 0)

    def test_production_policy_requires_existing_external_mongo_network(self) -> None:
        config = valid_production_network_config()
        config["networks"]["inspectra-db-net"]["external"] = False
        self.assertNotEqual(self.check_config(config, "--require-private-mongodb").returncode, 0)

    def test_production_overlay_is_optional_and_preserves_base_compose_boundary(self) -> None:
        base = (DEPLOYMENT / "compose.yaml").read_text(encoding="utf-8")
        overlay = (DEPLOYMENT / "compose.production.yaml").read_text(encoding="utf-8")
        self.assertNotIn("inspectra-db-net", base)
        self.assertIn("inspectra-db-net", overlay)
        self.assertIn("- inspectra", overlay)
        self.assertIn("- inspectra-db-net", overlay)

    def test_accepts_private_backend_and_loopback_caddy_contract(self) -> None:
        result = self.check_config(valid_config())
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_recovery_authority_requires_the_existing_read_only_host_directory(self) -> None:
        config = valid_config()
        self.assertNotEqual(self.check_config(config, "--require-recovery-authority").returncode, 0)
        mount = {"type": "bind", "source": "/etc/inspectra/recovery-authority",
                 "target": "/run/inspectra-recovery-authority", "read_only": True,
                 "bind": {"create_host_path": False}}
        volumes = config["services"]["backend"]["volumes"]
        volumes.append(mount)
        self.assertEqual(self.check_config(config, "--require-recovery-authority").returncode, 0)
        for change in ({"source": "/tmp/untrusted"}, {"read_only": False}, {"bind": {"create_host_path": True}}):
            with self.subTest(change=change):
                volumes[-1] = mount | change
                self.assertNotEqual(self.check_config(config, "--require-recovery-authority").returncode, 0)

    def test_rejects_published_backend_port(self) -> None:
        config = valid_config()
        config["services"]["backend"]["ports"] = [{"published": "8000"}]
        self.assertNotEqual(self.check_config(config).returncode, 0)

    def test_rejects_non_loopback_caddy_listener(self) -> None:
        config = valid_config()
        config["services"]["caddy"]["ports"][0]["host_ip"] = "0.0.0.0"
        self.assertNotEqual(self.check_config(config).returncode, 0)

    def test_rejects_writable_frozen_artifact_mount(self) -> None:
        config = valid_config()
        config["services"]["backend"]["volumes"][0]["read_only"] = False
        self.assertNotEqual(self.check_config(config).returncode, 0)

    def test_rejects_multiple_backend_workers(self) -> None:
        config = valid_config()
        config["services"]["backend"]["command"][-1] = "2"
        self.assertNotEqual(self.check_config(config).returncode, 0)

    def test_backend_receives_the_selected_single_runtime_environment_file(self) -> None:
        compose = (DEPLOYMENT / "compose.yaml").read_text(encoding="utf-8")
        example = (DEPLOYMENT / "compose.env.example").read_text(encoding="utf-8")
        self.assertIn("${INSPECTRA_RUNTIME_ENV_FILE:-./.env.compose}", compose)
        self.assertIn("INSPECTRA_RUNTIME_ENV_FILE=./.env.compose", example)

    def test_release_pair_steps_fail_closed_before_activation(self) -> None:
        script = (DEPLOYMENT / "release.sh").read_text(encoding="utf-8")
        match = re.search(r"(?ms)^prepare_pair\(\) \{\r?\n(.*?)^\}", script)
        self.assertIsNotNone(match, "release.sh must define the apply_pair function")
        prepare_pair = match.group(1)
        pull = prepare_pair.index("if ! INSPECTRA_RUNTIME_ENV_FILE=")
        inspect = prepare_pair.index("if ! docker_check image inspect")
        revision = prepare_pair.index("if ! verify_pair_revision")
        self.assertIn('verify-image "$backend"', prepare_pair)
        apply_pair = re.search(r"(?ms)^apply_pair\(\) \{\r?\n(.*?)^\}", script).group(1)
        activation = apply_pair.index("up --detach --no-build")
        liveness = apply_pair.index("if ! wait_health")
        readiness = apply_pair.index("if ! wait_authenticated_readiness")
        self.assertLess(pull, inspect)
        self.assertLess(inspect, revision)
        self.assertLess(revision, prepare_pair.index('verify-image "$backend"'))
        self.assertLess(activation, liveness)
        self.assertLess(liveness, readiness)
        self.assertIn("this pair was not activated.", prepare_pair)
        self.assertIn("deployment/compose.production.yaml", script)
        self.assertIn("--require-private-mongodb", script)
        self.assertIn("inspectra-db-net|bridge|true", script)
        self.assertLess(script.index("verify_mongo_network\nvalidate_compose"), script.index('apply_pair "$new_backend"'))

    def test_release_state_is_written_only_after_readiness(self) -> None:
        script = (DEPLOYMENT / "release.sh").read_text(encoding="utf-8")
        success = script.index('if apply_pair "$new_backend" "$new_caddy"; then')
        verify = script.index('if ! verify_running_pair "$new_backend" "$new_caddy"; then', success)
        write = script.index('release_control write "$release_state"', success)
        reopen = script.index('open-admission', write)
        self.assertLess(verify, write)
        self.assertLess(write, reopen)
        self.assertIn("Checkpoint persistence is uncertain", script)

    def test_authenticated_readiness_has_a_five_minute_wall_clock_deadline(self) -> None:
        script = (DEPLOYMENT / "release.sh").read_text(encoding="utf-8")
        start = script.index("wait_authenticated_readiness() {")
        end = script.index("\n}\nprepare_pair()", start)
        readiness = script[start:end]
        self.assertIn("deadline=$((SECONDS + 300))", readiness)
        self.assertIn("remaining=$((deadline - SECONDS))", readiness)
        self.assertIn('--max-time "$request_timeout"', readiness)

    def test_pytest_junit_contract_requires_real_passes_and_no_unapproved_skips(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("inspectra_ci_pytest_runner", RUNNER)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        self.assertEqual(module.validate_counts({"tests": 4, "failures": 0, "errors": 0, "skipped": 0}), 4)
        with self.assertRaises(ValueError):
            module.validate_counts({"tests": 4, "failures": 0, "errors": 0, "skipped": 1})
        with self.assertRaises(ValueError):
            module.validate_counts({"tests": 0, "failures": 0, "errors": 0, "skipped": 0})


if __name__ == "__main__":
    unittest.main()
