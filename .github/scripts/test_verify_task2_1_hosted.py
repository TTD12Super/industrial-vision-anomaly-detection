#!/usr/bin/env python3
"""Small synthetic tests for hosted-runner safety helpers; no Docker required."""
from __future__ import annotations

import importlib.util
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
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

    def test_positive_configuration_probe_matches_real_settings_contract(self):
        code = runner.protected_cloud_configuration_probe_code()
        self.assertNotIn("s.admin_access_mode", code)
        self.assertIn("s.training_admin_access_mode=='protected_https'", code)
        env = {**os.environ, **runner.protected_cloud_probe_environment()}
        result = subprocess.run([sys.executable, "-c", code], cwd=Path.cwd(), env=env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"INSPECTRA_ADMIN_ACCESS_MODE": {"value": "protected_https"', result.stdout)
        self.assertIn("configured; redacted", result.stdout)
        self.assertNotIn(runner.SYNTHETIC_ADMIN_TOKEN, result.stdout)

    def test_protected_cloud_negative_probes_fail_closed_in_real_config(self):
        base = runner.protected_cloud_probe_environment()
        for label, env in (
            ("missing-token", {key: value for key, value in base.items() if key != "INSPECTRA_ADMIN_TOKEN"}),
            ("bad-cors", {**base, "CORS_ORIGINS": "https://other.example"}),
        ):
            with self.subTest(probe=label):
                result = subprocess.run([sys.executable, "-c", "from backend.config import build_settings; build_settings()"],
                                        cwd=Path.cwd(), env={**os.environ, **env},
                                        capture_output=True, text=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("ConfigurationError", result.stderr)

    def test_bad_cors_probe_replaces_instead_of_duplicates_environment(self):
        env = runner.protected_cloud_probe_environment()
        bad = {**env, "CORS_ORIGINS": "https://other.example"}
        args = runner.docker_environment_args(bad)
        cors = [value.partition("=")[2] for value in args if value.startswith("CORS_ORIGINS=")]
        self.assertEqual(cors, ["https://other.example"])

    def test_embedded_image_security_probe_is_valid_python(self):
        code = runner.runtime_image_security_probe_code(Path.cwd())
        ast.parse(code)
        self.assertIn("test_only=set(", code)
        self.assertGreaterEqual(len(runner.runtime_test_only_distributions(Path.cwd())), 2)

    def test_locked_test_dependency_probe_covers_test_only_imports(self):
        code = runner.test_dependency_import_probe_code()
        ast.parse(code)
        self.assertIn("import pytest,httpx,psutil", code)
        self.assertIn("'psutil':'7.2.2'", code)
        self.assertIn("psutil", runner.runtime_test_only_distributions(Path.cwd()))
        self.assertNotIn("psutil", runner.locked_distribution_names(Path("deployment/requirements.backend.lock")))
        self.assertIn("psutil==7.2.2", Path("deployment/requirements.backend-test.in").read_text(encoding="utf-8"))
        self.assertIn("psutil==7.2.2", Path("deployment/requirements.backend-test.lock").read_text(encoding="utf-8"))

    def test_test_dependency_probe_is_network_isolated_and_cleans_owned_container(self):
        guard = mock.Mock()
        with tempfile.TemporaryDirectory() as temp:
            logs = Path(temp)
            with mock.patch.object(runner, "run_guarded", return_value=0) as run, \
                    mock.patch.object(runner, "cleanup_container") as cleanup:
                result = runner.verify_test_dependency_imports("test-image", "run-12345678", logs,
                                                               guard, runner.time.monotonic() + 300, set())
        command = run.call_args.args[0]
        self.assertEqual(result["status"], "PASSED")
        self.assertIn("--network", command)
        self.assertIn("none", command)
        self.assertIn("psutil", command[-1])
        cleanup.assert_called_once_with("inspectra-run-1234-test_dependency_imports", "run-12345678")

    def test_all_literal_python_container_probes_parse(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        verify_runtime = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                              and node.name == "verify_runtime")
        assignment = next(node for node in verify_runtime.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "commands" for target in node.targets))
        for command in assignment.value.elts:
            name = ast.literal_eval(command.elts[0])
            args_node = command.elts[2]
            if not isinstance(args_node, ast.List):
                continue
            args = [ast.literal_eval(item) if not isinstance(item, ast.Call) else runner.protected_cloud_configuration_probe_code()
                    for item in args_node.elts]
            for index, item in enumerate(args[:-1]):
                if item == "-c":
                    ast.parse(args[index + 1], filename=f"embedded probe {name}")

    def test_source_defined_skip_reasons_are_narrowly_allowed(self):
        reasons = [
            "Windows PID and process-time identity APIs are required",
            "host cannot create a test symlink",
            "host did not permit symlink fixture creation: unsupported",
            "local pinned DINOv2 cache is not available",
        ]
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "result.xml"
            cases = "".join(f'<testcase name="skip{i}"><skipped message="{reason}"/></testcase>'
                            for i, reason in enumerate(reasons))
            report.write_text(f'<testsuite tests="5" skipped="4"><testcase name="test_ok"/>{cases}</testsuite>', encoding="utf-8")
            result = runner.parse_junit(report)
            self.assertEqual((result["tests"], result["passed"], result["skipped"]), (5, 1, 4))

    def test_linux_case_collision_skip_remains_unapproved(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "result.xml"
            report.write_text('<testsuite tests="2" skipped="1"><testcase name="case-collision"><skipped message="Host filesystem prevents creating case-colliding directory names; key collision was verified."/></testcase><testcase name="test_ok"/></testsuite>', encoding="utf-8")
            with self.assertRaisesRegex(runner.VerificationError, "Unreviewed pytest skip reason"):
                runner.parse_junit(report)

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

    def test_test_image_packaging_audit_covers_all_modules_and_direct_script_references(self):
        repo = Path.cwd()
        files = runner.expected_test_files(repo)
        sources = runner.test_source_files(repo)
        self.assertEqual(len(files), 60)
        references = runner.referenced_test_scripts(repo, sources)
        found = set().union(*references.values())
        self.assertEqual(found, set(runner.DIRECT_TEST_SCRIPT_FILES))
        rows = runner.audit_test_image_packaging(repo)
        module_rows = [row for row in rows if row["authoritative_source_path"].startswith(("backend/tests/", "tests/unit/"))
                       and row["batch"] != "shared test support"]
        script_rows = [row for row in rows if row["authoritative_source_path"].startswith("scripts/")]
        self.assertEqual(len(module_rows), 60)
        self.assertEqual({row["authoritative_source_path"] for row in script_rows}, found)
        self.assertTrue(all(row["static_status"] == "PASS" for row in rows))
        self.assertTrue(all(row["status"] == "UNVERIFIED" for row in rows))
        dockerfile = (repo / "deployment/Dockerfile.backend").read_text(encoding="utf-8")
        runtime = runner.docker_copy_sources(dockerfile, test_stage=False)
        test = runner.docker_copy_sources(dockerfile, test_stage=True)
        self.assertEqual({path for path in runtime if path.startswith("scripts/")}, set(runner.RUNTIME_SCRIPT_FILES))
        self.assertTrue(all(runner.copied_path(path, test) or runner.copied_path(path, runtime) for path in found))
        ignore = set((repo / ".dockerignore").read_text(encoding="utf-8").splitlines())
        self.assertTrue(all(runner.build_context_includes(path, ignore) for path in found))
        code = runner.test_image_packaging_probe_code(repo, found | set(runner.RUNTIME_SCRIPT_FILES), sources)
        ast.parse(code)
        self.assertIn("inventory_sha256", code)

    def test_test_image_packaging_audit_reports_actual_module_and_script_observations(self):
        repo = Path.cwd()
        files = runner.expected_test_files(repo)
        refs = runner.referenced_test_scripts(repo, runner.test_source_files(repo))
        scripts = set().union(*refs.values())
        support = set(runner.test_source_files(repo)) - set(files)
        rows = runner.audit_test_image_packaging(repo, observed_test_scripts=scripts,
                                                 observed_test_modules=set(files), observed_test_support=support)
        self.assertTrue(all(row["status"] == "PASS" for row in rows))
        self.assertTrue(all(row["test_image_observed"] == "PASS" for row in rows))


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

    def test_guarded_expected_negative_exit_is_passed_with_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            evidence = Path(temp)
            logs = evidence / "logs"
            logs.mkdir()
            (evidence / "operation_ledger.csv").write_text("operation,status,exit_code,elapsed_seconds,log,command,detail\n", encoding="utf-8")
            fake_guard = mock.Mock()
            fake_guard.evidence = evidence
            fake_guard.sample.return_value = 20 * 1024**3
            rc = runner.run_guarded([sys.executable, "-c", "import sys; print('ConfigurationError: rejected',file=sys.stderr); sys.exit(3)"],
                                    name="negative", log_dir=logs, guard=fake_guard,
                                    deadline=runner.time.monotonic() + 400, timeout_seconds=10,
                                    expected_exit_codes=(3,), expected_output_substrings=("ConfigurationError: rejected",))
            self.assertEqual(rc, 3)
            self.assertIn("ConfigurationError: rejected", (logs / "negative.log").read_text(encoding="utf-8"))
            with (evidence / "operation_ledger.csv").open(encoding="utf-8", newline="") as stream:
                ledger = list(__import__("csv").DictReader(stream))
            final = ledger[-1]
            self.assertEqual((final["status"], final["exit_code"]), ("PASSED", "3"))
            self.assertTrue(float(final["elapsed_seconds"]) >= 0)

    def test_guarded_unexpected_exit_and_missing_negative_marker_fail(self):
        for code in (0, 3):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as temp:
                evidence = Path(temp)
                logs = evidence / "logs"
                logs.mkdir()
                (evidence / "operation_ledger.csv").write_text("operation,status,exit_code,elapsed_seconds,log,command,detail\n", encoding="utf-8")
                fake_guard = mock.Mock()
                fake_guard.evidence = evidence
                fake_guard.sample.return_value = 20 * 1024**3
                command = [sys.executable, "-c", f"import sys; print('wrong error'); sys.exit({code})"]
                runner.run_guarded(command, name="negative", log_dir=logs, guard=fake_guard,
                                   deadline=runner.time.monotonic() + 400, timeout_seconds=10,
                                   expected_exit_codes=(3,), expected_output_substrings=("expected error",))
                with (evidence / "operation_ledger.csv").open(encoding="utf-8", newline="") as stream:
                    ledger = list(__import__("csv").DictReader(stream))
                self.assertEqual(ledger[-1]["status"], "FAILED")

    def test_buildkit_cleanup_removes_unique_builder_once_and_verifies_absence(self):
        absent = runner.subprocess.CompletedProcess([], 1, "Error: no builder inspectra-task\n")
        exists = runner.subprocess.CompletedProcess([], 0, "Name: inspectra-task\n")
        removed = runner.subprocess.CompletedProcess([], 0, "inspectra-task\n")
        with mock.patch.object(runner, "docker_call", side_effect=[exists, removed, absent]) as call:
            result = runner.cleanup_buildx_builder("inspectra-task", attempted=True)
        self.assertEqual(result["status"], "REMOVED")
        self.assertEqual(sum(args.args[0][0:2] == ["buildx", "rm"] for args in call.call_args_list), 1)
        self.assertEqual(call.call_count, 3)

    def test_buildkit_cleanup_absent_is_idempotent_but_unknown_state_fails_closed(self):
        absent = runner.subprocess.CompletedProcess([], 1, "Error: no builder inspectra-task\n")
        with mock.patch.object(runner, "docker_call", return_value=absent) as call:
            result = runner.cleanup_buildx_builder("inspectra-task", attempted=True)
        self.assertEqual(result["status"], "ALREADY_ABSENT")
        self.assertEqual(call.call_count, 1)
        unknown = runner.subprocess.CompletedProcess([], 1, "Docker daemon unavailable\n")
        with mock.patch.object(runner, "docker_call", return_value=unknown):
            with self.assertRaisesRegex(runner.VerificationError, "Could not determine"):
                runner.cleanup_buildx_builder("inspectra-task", attempted=True)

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
