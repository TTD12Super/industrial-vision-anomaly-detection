#!/usr/bin/env python3
"""Small synthetic tests for hosted-runner safety helpers; no Docker required."""
from __future__ import annotations

import importlib.util
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).with_name("verify_task2_1_hosted.py")
spec = importlib.util.spec_from_file_location("verify_task2_1_hosted", SCRIPT)
runner = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(runner)


class BudgetAndCoverageTests(unittest.TestCase):
    def test_runtime_ai_import_probe_uses_synthetic_protected_cloud_config(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        verifier = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "verify_runtime")
        commands = next(node.value for node in verifier.body if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "commands" for target in node.targets))
        probe = next(item for item in commands.elts if isinstance(item, ast.Tuple)
                     and isinstance(item.elts[0], ast.Constant)
                     and item.elts[0].value == "runtime_python_ai_imports")
        self.assertIsInstance(probe.elts[1], ast.Name)
        self.assertEqual(probe.elts[1].id, "cfg")

    def test_embedded_image_security_probe_is_valid_python(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "security_code" for target in node.targets))
        ast.parse(ast.literal_eval(assignment.value))

    def test_dependency_lock_hashes_match_reviewed_redacted_files(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp)
            runner.verify_locks(Path.cwd(), report)
            data = json.loads((report / "lock_hashes.json").read_text(encoding="utf-8"))
            self.assertTrue(all(item["matches"] for item in data.values()))

    def test_remaining_budget_caps_and_reserves(self):
        with mock.patch.object(runner.time, "monotonic", return_value=100.0):
            self.assertEqual(runner.remaining_seconds(200.0, reserve=5), 95)
            with self.assertRaises(runner.VerificationError):
                runner.remaining_seconds(104.0, reserve=5)

    def test_storage_preflight_uses_operation_reserve_and_stop_floor(self):
        guard = object.__new__(runner.DiskGuard)
        guard.sample = mock.Mock(return_value=runner.STOP_FREE_BYTES + 512 * 1024**2)
        with self.assertRaises(runner.VerificationError):
            guard.before_substantial("large build", reserve_bytes=1024**3)
        guard.before_substantial("small fixture", reserve_bytes=256 * 1024**2)

    def test_coverage_accepts_exact_nodes_and_paths(self):
        runner.require_coverage({"a.py::test_a"}, {"a.py::test_a"}, ["a.py"])

    def test_verbose_pytest_outcome_parser_preserves_node_ids(self):
        text = "tests/unit/test_sample.py::TestCase::test_ok PASSED [50%]\ntests/unit/test_sample.py::test_param[value 1] FAILED [100%]"
        outcomes = runner.parse_reported_nodes(text)
        self.assertEqual(outcomes["tests/unit/test_sample.py::TestCase::test_ok"], "PASSED")
        self.assertEqual(outcomes["tests/unit/test_sample.py::test_param[value 1]"], "FAILED")

    def test_coverage_rejects_missing_and_duplicate_paths(self):
        with self.assertRaises(runner.VerificationError):
            runner.require_coverage({"a.py::test_a"}, set(), ["a.py"])
        with self.assertRaises(runner.VerificationError):
            runner.require_coverage({"a.py::test_a"}, {"a.py::test_a"}, ["a.py", "a.py"])

    def test_source_inventory_is_exact_and_disjoint(self):
        with tempfile.TemporaryDirectory() as temp:
            batches, required = runner.write_coverage_inventory(Path.cwd(), Path(temp))
            assigned = [path for _, paths in batches for path in paths]
            self.assertEqual(set(assigned), required)
            self.assertEqual(len(assigned), len(set(assigned)))


class ReportAndFixtureTests(unittest.TestCase):
    def test_operation_ledger_command_redacts_credential_values(self):
        safe = runner.redact_command(["-e", f"INSPECTRA_ADMIN_TOKEN={runner.SYNTHETIC_ADMIN_TOKEN}",
                                     "-c", f"assert '{runner.SYNTHETIC_ADMIN_TOKEN}' not in output"])
        self.assertNotIn(runner.SYNTHETIC_ADMIN_TOKEN, " ".join(safe))
        self.assertIn("INSPECTRA_ADMIN_TOKEN=[redacted]", safe[1])

    def test_missing_and_malformed_junit_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(runner.VerificationError):
                runner.parse_junit(root / "missing.xml")
            bad = root / "bad.xml"
            bad.write_text("not xml", encoding="utf-8")
            with self.assertRaises(runner.VerificationError):
                runner.parse_junit(bad)

    def test_zero_test_and_all_skipped_junit_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "result.xml"
            report.write_text('<testsuite tests="2" skipped="2" failures="0" errors="0"></testsuite>', encoding="utf-8")
            with self.assertRaises(runner.VerificationError):
                runner.parse_junit(report)

    def test_unreviewed_skip_reason_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "result.xml"
            report.write_text('<testsuite tests="2" skipped="1"><testcase name="test_skip"><skipped message="external service unavailable"/></testcase><testcase name="test_ok"/></testsuite>', encoding="utf-8")
            with self.assertRaises(runner.VerificationError):
                runner.parse_junit(report)

    def test_fixture_cleanup_is_scoped_and_removes_owned_tree(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "owned"
            fixture = root / "batch"
            fixture.mkdir(parents=True)
            (fixture / "synthetic.xml").write_text("ok", encoding="utf-8")
            completed = mock.Mock(returncode=0, stdout="")
            with mock.patch.object(runner.subprocess, "run", return_value=completed), \
                 mock.patch.object(runner.os, "getuid", create=True, return_value=1000), \
                 mock.patch.object(runner.os, "getgid", create=True, return_value=1000):
                runner.fixture_cleanup(root, fixture)
            self.assertFalse(fixture.exists())
            outside = Path(temp) / "outside"
            outside.mkdir()
            with mock.patch.object(runner.subprocess, "run", return_value=completed), \
                 mock.patch.object(runner.os, "getuid", create=True, return_value=1000), \
                 mock.patch.object(runner.os, "getgid", create=True, return_value=1000):
                with self.assertRaises(runner.VerificationError):
                    runner.fixture_cleanup(root, outside)


class ProcessAndContainerTests(unittest.TestCase):
    def test_guarded_command_success_and_output_capture(self):
        with tempfile.TemporaryDirectory() as temp:
            evidence = Path(temp)
            logs = evidence / "logs"
            logs.mkdir()
            fake_guard = mock.Mock()
            fake_guard.evidence = evidence
            fake_guard.sample.return_value = 20 * 1024**3
            rc = runner.run_guarded([runner.sys.executable, "-c", "print('synthetic pass')"], name="pass", log_dir=logs,
                                    guard=fake_guard, deadline=runner.time.monotonic() + 400, timeout_seconds=10)
            self.assertEqual(rc, 0)
            self.assertIn("synthetic pass", (logs / "pass.log").read_text(encoding="utf-8"))

    def test_guarded_timeout_terminates_and_reaps_process(self):
        with tempfile.TemporaryDirectory() as temp:
            evidence = Path(temp)
            logs = evidence / "logs"
            logs.mkdir()
            fake_guard = mock.Mock()
            fake_guard.evidence = evidence
            fake_guard.sample.return_value = 20 * 1024**3
            with self.assertRaises(runner.VerificationError):
                runner.run_guarded([runner.sys.executable, "-c", "import time; time.sleep(10)"], name="timeout", log_dir=logs,
                                   guard=fake_guard, deadline=runner.time.monotonic() + 400, timeout_seconds=1)

    def test_guarded_disk_floor_cancels_child_process(self):
        with tempfile.TemporaryDirectory() as temp:
            evidence = Path(temp)
            logs = evidence / "logs"
            logs.mkdir()
            fake_guard = mock.Mock()
            fake_guard.evidence = evidence
            fake_guard.sample.return_value = 1
            with self.assertRaisesRegex(runner.VerificationError, "STORAGE BLOCKED"):
                runner.run_guarded([runner.sys.executable, "-c", "import time; time.sleep(10)"], name="disk-stop", log_dir=logs,
                                   guard=fake_guard, deadline=runner.time.monotonic() + 400, timeout_seconds=10)

    def test_guarded_controlled_cancellation_terminates_child(self):
        with tempfile.TemporaryDirectory() as temp:
            evidence = Path(temp)
            logs = evidence / "logs"
            logs.mkdir()
            fake_guard = mock.Mock()
            fake_guard.evidence = evidence
            fake_guard.sample.side_effect = runner.VerificationError("synthetic cancel", "CANCELLED")
            with self.assertRaisesRegex(runner.VerificationError, "synthetic cancel"):
                runner.run_guarded([runner.sys.executable, "-c", "import time; time.sleep(10)"], name="cancel", log_dir=logs,
                                   guard=fake_guard, deadline=runner.time.monotonic() + 400, timeout_seconds=10)

    def test_container_cleanup_checks_owner_and_verifies_removal(self):
        def response(args, *, timeout=30):
            if args[0] == "inspect" and "--format" in args:
                if args[-1] == "job-container":
                    return runner.subprocess.CompletedProcess([], 0, "abc123 false run-1\n")
                return runner.subprocess.CompletedProcess([], 1, "not found")
            if args[0] == "inspect":
                return runner.subprocess.CompletedProcess([], 1, "not found")
            if args[0] == "rm":
                return runner.subprocess.CompletedProcess([], 0, "abc123\n")
            return runner.subprocess.CompletedProcess([], 0, "")
        with mock.patch.object(runner, "docker_call", side_effect=response):
            runner.cleanup_container("job-container", "run-1")

    def test_container_cleanup_refuses_foreign_label(self):
        with mock.patch.object(runner, "docker_call", return_value=runner.subprocess.CompletedProcess([], 0, "abc123 false other-run\n")):
            with self.assertRaises(runner.VerificationError):
                runner.cleanup_container("job-container", "run-1")

    def test_container_cleanup_kills_only_owned_running_container(self):
        seen = {"inspect": 0}
        def response(args, *, timeout=30):
            if args[0] == "inspect" and "--format" in args:
                seen["inspect"] += 1
                running = seen["inspect"] <= 2
                return runner.subprocess.CompletedProcess([], 0, f"abc123 {str(running).lower()} run-1\n")
            if args[0] == "stop": return runner.subprocess.CompletedProcess([], 1, "stop timed out")
            if args[0] == "kill": return runner.subprocess.CompletedProcess([], 0, "abc123")
            if args[0] == "rm": return runner.subprocess.CompletedProcess([], 0, "abc123")
            if args[0] == "inspect": return runner.subprocess.CompletedProcess([], 1, "not found")
            return runner.subprocess.CompletedProcess([], 0, "")
        with mock.patch.object(runner, "docker_call", side_effect=response):
            runner.cleanup_container("job-container", "run-1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
