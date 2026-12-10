from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


POLICY = Path(__file__).parents[1] / "ci" / "verify_compose_policy.py"
RUNNER = Path(__file__).parents[1] / "ci" / "run_focused_tests.py"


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


class ComposePolicyTests(unittest.TestCase):
    def check_config(self, config: dict) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(POLICY)], input=json.dumps(config),
            text=True, capture_output=True, check=False,
        )

    def test_accepts_private_backend_and_loopback_caddy_contract(self) -> None:
        result = self.check_config(valid_config())
        self.assertEqual(result.returncode, 0, result.stderr)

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
