#!/usr/bin/env python3
"""Small synthetic tests for hosted-runner safety helpers; no Docker required."""
from __future__ import annotations

import importlib.util
import importlib.metadata
from importlib.machinery import PathFinder
import ast
import json
import os
from pathlib import Path
import re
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


def _pytest_distribution_version() -> str:
    try:
        return importlib.metadata.version("pytest")
    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def _plugin_import_origin(root: Path) -> str | None:
    spec = PathFinder.find_spec("inspectra_ci_event_ledger", [str(root)])
    return spec.origin if spec and spec.origin else None


def _sanitize_nested_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    replacements = (
        (r"(?im)((?:INSPECTRA_ADMIN_TOKEN|(?:AWS|GH|GITHUB|CLOUDFLARE|CF)_[A-Z0-9_]*(?:KEY|TOKEN|SECRET)|(?:access_)?token|secret|password)\s*[=:]\s*)[^\s,;]+", r"\1[redacted]"),
        (r"(?i)(Bearer\s+)[A-Za-z0-9._~+/-]+=*", r"\1[redacted]"),
        (r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
         "[private-key-redacted]"),
        (r"(?i)[A-Za-z]:\\Users\\[^\\]+", "<windows-user>"),
        (r"(?i)/(?:home|Users)/[^/\s\"']+", "<posix-user>"),
    )
    for pattern, replacement in replacements:
        value = re.sub(pattern, replacement, value)
    return value[-6000:]


def _nested_pytest_failure_context(*, command: list[str], returncode: int | str,
                                   stdout: str | bytes | None, stderr: str | bytes | None,
                                   cwd: Path, python_executable: str, python_version: str,
                                   pytest_version: str, plugin_path: Path,
                                   plugin_import_origin: str | None,
                                   event_path: Path, junit_path: Path,
                                   env: dict[str, str]) -> str:
    combined = f"{_sanitize_nested_output(stdout)}\n{_sanitize_nested_output(stderr)}".lower()
    if returncode == "TIMEOUT":
        classification = "TIMEOUT"
    elif "no module named pytest" in combined or "no module named 'pytest'" in combined:
        classification = "MISSING_PYTEST_MODULE"
    elif ("error loading plugin" in combined or "plugin initialization" in combined
          or "no module named 'inspectra_ci_event_ledger'" in combined):
        classification = "PLUGIN_INITIALIZATION_ERROR"
    elif "usage:" in combined or "unrecognized arguments" in combined:
        classification = "PYTEST_USAGE_ERROR"
    elif "internalerror" in combined or "internal error" in combined:
        classification = "PYTEST_INTERNAL_ERROR"
    elif returncode not in (0, 1):
        classification = "UNEXPECTED_CHILD_EXIT"
    elif not event_path.is_file():
        classification = "MISSING_EXECUTION_EVIDENCE; exit 1 alone does not prove the expected subtest failure"
    elif not junit_path.is_file():
        classification = "MISSING_JUNIT_EVIDENCE"
    else:
        classification = "CHILD_EVIDENCE_PRESENT; parent assertions must validate the expected failing subtest"
    payload = {
        "classification": classification,
        "command": [_sanitize_nested_output(item) for item in command],
        "python_executable": python_executable,
        "python_version": python_version,
        "pytest_distribution_version": pytest_version,
        "child_return_code": returncode,
        "working_directory": _sanitize_nested_output(str(cwd)),
        "expected_event_file": _sanitize_nested_output(str(event_path)),
        "event_file_exists": event_path.is_file(),
        "expected_junit_file": _sanitize_nested_output(str(junit_path)),
        "junit_file_exists": junit_path.is_file(),
        "plugin_source_exists": plugin_path.is_file(),
        "plugin_load_requested_by_cli": "inspectra_ci_event_ledger" in command,
        "plugin_import_origin_from_temp_path": _sanitize_nested_output(plugin_import_origin),
        "relevant_environment": {
            key: _sanitize_nested_output(env.get(key, ""))
            for key in ("PYTHONPATH", "INSPECTRA_CI_LEDGER_PATH")
        },
        "stdout": _sanitize_nested_output(stdout),
        "stderr": _sanitize_nested_output(stderr),
    }
    return json.dumps(payload, indent=2, sort_keys=True)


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

    def test_diagnostic_consumer_accepts_actual_verifier_hash_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp)
            runner.verify_locks(Path.cwd(), report)
            produced = json.loads((report / "lock_hashes.json").read_text(encoding="utf-8"))
            consumed = runner.validated_lock_hashes(produced)
            self.assertEqual(set(consumed), set(runner.EXPECTED_LOCKS))
            self.assertEqual(consumed, {key: item["sha256"] for key, item in produced.items()})

    def test_diagnostic_consumer_rejects_mismatched_or_missing_hash_metadata(self):
        valid = {key: {"sha256": value, "expected": value, "matches": True}
                 for key, value in runner.EXPECTED_LOCKS.items()}
        mismatch = json.loads(json.dumps(valid))
        first = next(iter(mismatch))
        mismatch[first]["sha256"] = "0" * 64
        with self.assertRaises(runner.VerificationError):
            runner.validated_lock_hashes(mismatch)
        missing = json.loads(json.dumps(valid))
        del missing[first]
        with self.assertRaises(runner.VerificationError):
            runner.validated_lock_hashes(missing)
        missing_field = json.loads(json.dumps(valid))
        del missing_field[first]["matches"]
        with self.assertRaises(runner.VerificationError):
            runner.validated_lock_hashes(missing_field)

    def test_plugin_fixture_has_separate_readonly_source_and_output_mounts(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = Path(temp) / "batch"
            fixture.mkdir()
            plugin_dir, output_dir = runner.prepare_plugin_fixture(
                fixture, "synthetic_plugin", "PLUGIN = True\n")
            plugin_file = plugin_dir / "synthetic_plugin.py"
            mounts = runner.plugin_mount_arguments(plugin_dir, output_dir)
            self.assertIn(f"src={plugin_dir},dst=/opt/inspectra-ci-plugin,readonly", mounts[1])
            self.assertIn(f"src={output_dir},dst=/tmp/inspectra-ci-output", mounts[3])
            self.assertTrue(plugin_file.is_file())
            if os.name == "posix":
                import stat
                self.assertEqual(stat.S_IMODE(plugin_dir.stat().st_mode), 0o755)
                self.assertEqual(stat.S_IMODE(plugin_file.stat().st_mode), 0o644)
                self.assertEqual(stat.S_IMODE(output_dir.stat().st_mode), 0o703)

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
    def test_failure_node_parser_reads_captured_pytest_summary_lines(self):
        output = (
            "tests/unit/test_one.py::test_bad FAILED [ 50%] - assertion mismatch\n"
            "tests/unit/test_two.py::test_error ERROR [100%]\n"
        )
        self.assertEqual(runner.parse_failed_node_ids(output), [
            "tests/unit/test_one.py::test_bad", "tests/unit/test_two.py::test_error"
        ])

    def test_docker_batch_uses_application_and_plugin_paths_init_and_captured_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            test_root, evidence, logs = root / "fixtures", root / "evidence", root / "logs"
            test_root.mkdir()
            evidence.mkdir()
            logs.mkdir()
            plugin_dir, output_dir = root / "plugin", root / "output"
            plugin_dir.mkdir()
            output_dir.mkdir()
            node = "tests/unit/test_example.py::test_failure"
            command_seen: list[str] = []

            def fake_run_guarded(command, **kwargs):
                command_seen.extend(command)
                (kwargs["log_dir"] / "batch.log").write_text(
                    f"{node} FAILED [100%] - synthetic assertion\n", encoding="utf-8"
                )
                return 1

            reconciliation = {
                "status": "FAILED", "errors": ["synthetic failure"],
                "parent_outcomes": {node: "FAILED"}, "direct_testcases": 1,
                "aggregate_extra_tests": 0, "unapproved_skip_node_ids": [],
            }
            (output_dir / "batch.xml").write_text("<testsuite />", encoding="utf-8")
            with mock.patch.object(runner, "prepare_plugin_fixture", return_value=(plugin_dir, output_dir)), \
                 mock.patch.object(runner, "run_guarded", side_effect=fake_run_guarded), \
                 mock.patch.object(runner, "record_container_metrics"), \
                 mock.patch.object(runner, "parse_junit", return_value={"tests": 1, "failures": 1}), \
                 mock.patch.object(runner, "reconcile_pytest_batch", return_value=reconciliation), \
                 mock.patch.object(runner, "cleanup_container"), \
                 mock.patch.object(runner, "fixture_cleanup"):
                result = runner.docker_run_test(
                    "batch", ["tests/unit/test_example.py"], test_root=test_root,
                    evidence=evidence, logs=logs, guard=mock.Mock(), deadline=runner.time.monotonic() + 120,
                    run_id="run-12345678", containers=set(), expected_nodes={node}
                )

            self.assertIn("--init", command_seen)
            self.assertIn(f"PYTHONPATH={runner.TEST_CONTAINER_PYTHONPATH}", command_seen)
            self.assertEqual(runner.TEST_CONTAINER_PYTHONPATH.split(":"), [
                "/app/src", "/app", "/opt/inspectra-ci-plugin"
            ])
            self.assertEqual(result["failed_node_ids"], [node])
            self.assertEqual(result["exit_code"], 1)
            self.assertEqual(result["status"], "FAILED")

    def test_container_smoke_contract_imports_application_and_plugin(self):
        source = SCRIPT.read_text(encoding="utf-8")
        diagnostics_source = Path(__file__).with_name("task2_1_targeted_diagnostics.py").read_text(encoding="utf-8")
        self.assertIn("import mvtec_system", source)
        self.assertIn("/app/src/mvtec_system/", source)
        self.assertIn("TEST_CONTAINER_PYTHONPATH", source)
        self.assertIn('PYTHONPATH=/app/src:/app:/opt/inspectra-ci-plugin', diagnostics_source)
        self.assertIn('"--init"', source)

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


class PytestAccountingTests(unittest.TestCase):
    node = "tests/unit/test_sample.py::TestSample::test_example"
    classname = "tests.unit.test_sample.TestSample"
    name = "test_example"

    def write_case(self, root: Path, *, outcome: str = "passed", reason: str = "",
                   suite_tests: int = 1, failures: int = 0, errors: int = 0,
                   skipped: int = 0, include_case: bool = True) -> Path:
        report = root / "result.xml"
        child = ""
        if outcome == "failed":
            child = "<failure message='synthetic failure'>synthetic traceback</failure>"
        elif outcome == "error":
            child = "<error message='synthetic error'>synthetic traceback</error>"
        elif outcome == "skipped":
            child = f"<skipped message='{reason}'/>"
        testcase = (
            f"<testcase classname='{self.classname}' name='{self.name}'>{child}</testcase>"
            if include_case else ""
        )
        report.write_text(
            f"<testsuites><testsuite tests='{suite_tests}' failures='{failures}' "
            f"errors='{errors}' skipped='{skipped}'>{testcase}</testsuite></testsuites>",
            encoding="utf-8",
        )
        return report

    def write_ledger(self, root: Path, reports: list[dict[str, object]], *,
                     collected: list[str] | None = None, selected: list[str] | None = None,
                     deselected: list[str] | None = None, exitstatus: int = 0) -> Path:
        ledger = root / "events.json"
        ledger.write_text(json.dumps({
            "schema": 2,
            "collected_node_ids": [self.node] if collected is None else collected,
            "selected_node_ids": [self.node] if selected is None else selected,
            "deselected_node_ids": [] if deselected is None else deselected,
            "reports": reports,
            "session_exitstatus": exitstatus,
        }), encoding="utf-8")
        return ledger

    def phases(self, *, setup: str = "passed", call: str | None = "passed",
               teardown: str | None = "passed") -> list[dict[str, object]]:
        values = [{"nodeid": self.node, "when": "setup", "outcome": setup, "report_type": "parent"}]
        if call is not None:
            values.append({"nodeid": self.node, "when": "call", "outcome": call, "report_type": "parent"})
        if teardown is not None:
            values.append({"nodeid": self.node, "when": "teardown", "outcome": teardown, "report_type": "parent"})
        return values

    def subtest(self, outcome: str, *, value: str, reason: str = "") -> dict[str, object]:
        return {
            "nodeid": self.node, "when": "call", "outcome": outcome, "report_type": "subtest",
            "subtest_context": {"msg": None, "kwargs": {"value": value}},
            "longrepr": reason,
        }

    def reconcile(self, root: Path, reports: list[dict[str, object]], *,
                  case_outcome: str = "passed", reason: str = "", suite_tests: int = 1,
                  failures: int = 0, errors: int = 0, skipped: int = 0,
                  include_case: bool = True, exitstatus: int = 0,
                  collected: list[str] | None = None, selected: list[str] | None = None,
                  deselected: list[str] | None = None):
        xml = self.write_case(root, outcome=case_outcome, reason=reason, suite_tests=suite_tests,
                              failures=failures, errors=errors, skipped=skipped,
                              include_case=include_case)
        ledger = self.write_ledger(root, reports, collected=collected, selected=selected,
                                   deselected=deselected, exitstatus=exitstatus)
        return runner.reconcile_pytest_batch({self.node}, xml, ledger, exit_code=exitstatus)

    def test_normal_one_to_one_reporting_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(Path(temp), self.phases())
            self.assertEqual(result["status"], "PASSED")
            self.assertEqual(result["direct_testcases"], 1)
            self.assertEqual(result["aggregate_extra_tests"], 0)

    def test_successful_unittest_subtest_aggregate_is_not_a_node_count(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(
                Path(temp), self.phases() + [self.subtest("passed", value="1"),
                                             self.subtest("passed", value="2")], suite_tests=3,
            )
            self.assertEqual(result["status"], "PASSED")
            self.assertEqual(result["direct_testcases"], 1)
            self.assertEqual(result["aggregate_extra_tests"], 2)
            self.assertEqual(result["typed_subtest_reports"], 2)

    def test_failed_unittest_subtest_fails_parent_and_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(
                Path(temp), self.phases() + [self.subtest("failed", value="2", reason="AssertionError")],
                case_outcome="failed", suite_tests=2, failures=1, exitstatus=1,
            )
            self.assertEqual(result["status"], "FAILED")
            self.assertEqual(result["parent_outcomes"][self.node], "FAILED")
            self.assertEqual(result["subtest_failed"], 1)

    def test_missing_node_execution_and_junit_case_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(Path(temp), [], include_case=False, suite_tests=0)
            self.assertEqual(result["status"], "FAILED")
            self.assertTrue(any("missing setup" in error for error in result["errors"]))
            self.assertTrue(any("missing JUnit" in error for error in result["errors"]))

    def test_unexpected_collected_and_junit_node_fails(self):
        extra = "tests/unit/test_sample.py::test_unexpected"
        with tempfile.TemporaryDirectory() as temp:
            xml = self.write_case(Path(temp), suite_tests=1, include_case=False)
            xml.write_text(
                f"<testsuite tests='1'><testcase classname='tests.unit.test_sample' name='test_unexpected'/></testsuite>",
                encoding="utf-8",
            )
            ledger = self.write_ledger(Path(temp), self.phases(), collected=[self.node, extra],
                                       selected=[self.node, extra])
            result = runner.reconcile_pytest_batch({self.node}, xml, ledger, exit_code=0)
            self.assertEqual(result["status"], "FAILED")
            self.assertTrue(any("unexpected JUnit testcase" in error for error in result["errors"]))

    def test_duplicate_collected_node_identity_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = self.write_ledger(Path(temp), self.phases(), collected=[self.node, self.node],
                                       selected=[self.node])
            result = runner.reconcile_pytest_batch(
                {self.node}, self.write_case(Path(temp)), ledger, exit_code=0,
            )
            self.assertEqual(result["status"], "FAILED")
            self.assertTrue(any("duplicate collected node IDs" in error for error in result["errors"]))

    def test_unexpected_pytest_report_phase_fails_closed(self):
        reports = self.phases()
        reports.append({"nodeid": self.node, "when": "custom", "outcome": "passed", "report_type": "parent"})
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(Path(temp), reports)
            self.assertEqual(result["status"], "FAILED")
            self.assertTrue(any("unexpected pytest report phase" in error for error in result["errors"]))

    def test_duplicate_execution_phase_fails(self):
        duplicate = self.phases()
        duplicate.insert(2, {"nodeid": self.node, "when": "call", "outcome": "passed", "report_type": "parent"})
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(Path(temp), duplicate)
            self.assertEqual(result["status"], "FAILED")
            self.assertTrue(any("duplicate phase report" in error for error in result["errors"]))

    def test_duplicate_parent_call_remains_failure_with_typed_subtest(self):
        reports = self.phases()
        reports.insert(2, {"nodeid": self.node, "when": "call", "outcome": "passed", "report_type": "parent"})
        reports.append(self.subtest("passed", value="1"))
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(Path(temp), reports, suite_tests=2)
            self.assertEqual(result["status"], "FAILED")
            self.assertTrue(any("duplicate phase report" in error for error in result["errors"]))

    def test_setup_failure_is_reported_as_parent_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(
                Path(temp), self.phases(setup="failed", call=None, teardown=None),
                case_outcome="error", errors=1, exitstatus=1,
            )
            self.assertEqual(result["status"], "FAILED")
            self.assertEqual(result["parent_outcomes"][self.node], "FAILED")

    def test_teardown_failure_is_not_hidden_by_passing_call(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(
                Path(temp), self.phases(teardown="failed"), case_outcome="failed",
                failures=1, exitstatus=1,
            )
            self.assertEqual(result["status"], "FAILED")
            self.assertEqual(result["parent_outcomes"][self.node], "FAILED")

    def test_approved_skip_is_accounted(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(
                Path(temp), self.phases(setup="skipped", call=None, teardown=None),
                case_outcome="skipped", reason="Windows-specific behavior",
                suite_tests=1, skipped=1,
            )
            self.assertEqual(result["status"], "FAILED")  # all-skipped batch is not coverage
            self.assertEqual(result["unapproved_skip_node_ids"], [])
            self.assertIn("batch has no passed parent test nodes", result["errors"])

    def test_unapproved_skip_fails_accounting(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(
                Path(temp), self.phases(setup="skipped", call=None, teardown=None),
                case_outcome="skipped", reason="external service unavailable",
                suite_tests=1, skipped=1,
            )
            self.assertEqual(result["status"], "FAILED")
            self.assertEqual(result["unapproved_skip_node_ids"], [self.node + ": external service unavailable"])

    def test_unidentified_subtest_skip_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(
                Path(temp), self.phases(), case_outcome="passed", suite_tests=2, skipped=1,
            )
            self.assertEqual(result["status"], "FAILED")
            self.assertTrue(any("skip outcomes without direct testcase identity" in error
                                for error in result["errors"]))

    def test_interrupted_execution_without_terminal_reports_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.reconcile(
                Path(temp), [], include_case=False, suite_tests=0, exitstatus=2,
            )
            self.assertEqual(result["status"], "FAILED")
            self.assertIn("pytest session exit status is 2", result["errors"])

    def test_real_pytest_plugin_records_pass_fail_skip_subtests_and_parent_lifecycle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "inspectra_ci_event_ledger.py").write_text(
                runner.pytest_event_ledger_plugin_source(), encoding="utf-8"
            )
            test_file = root / "test_subtests.py"
            test_file.write_text(
                "import unittest\n"
                "class SubtestExamples(unittest.TestCase):\n"
                "    def test_successful_subtests(self):\n"
                "        for value in (1, 2):\n"
                "            with self.subTest(value=value):\n"
                "                self.assertGreater(value, 0)\n"
                "    def test_failed_subtest_is_parent_failure(self):\n"
                "        for value in (1, 2):\n"
                "            with self.subTest(value=value):\n"
                "                self.assertLess(value, 2)\n"
                "    def test_skipped_subtest_is_recorded(self):\n"
                "        for value in (1, 2):\n"
                "            with self.subTest(value=value):\n"
                "                if value == 2: self.skipTest('windows-specific synthetic subtest skip')\n"
                "                self.assertGreater(value, 0)\n"
                "    def test_sensitive_subtest_context_is_redacted(self):\n"
                "        with self.subTest(admin_token='synthetic-secret-token'):\n"
                "            self.assertTrue(True)\n",
                encoding="utf-8",
            )
            junit = root / "result.xml"
            event_path = root / "events.json"
            env = {
                **os.environ,
                "PYTHONPATH": str(root),
                "INSPECTRA_CI_LEDGER_PATH": str(event_path),
            }
            command = [sys.executable, "-m", "pytest", "-p", "inspectra_ci_event_ledger",
                       "--junitxml", str(junit), "-q", str(test_file)]
            try:
                result = subprocess.run(
                    command, cwd=root, env=env, capture_output=True, text=True, timeout=30,
                )
            except subprocess.TimeoutExpired as exc:
                diagnostic = _nested_pytest_failure_context(
                    command=command, returncode="TIMEOUT", stdout=exc.stdout, stderr=exc.stderr,
                    cwd=root, python_executable=sys.executable, python_version=sys.version,
                    pytest_version=_pytest_distribution_version(), plugin_path=root / "inspectra_ci_event_ledger.py",
                    plugin_import_origin=_plugin_import_origin(root), event_path=event_path,
                    junit_path=junit, env=env,
                )
                self.fail("Nested pytest subprocess timed out:\n" + diagnostic)
            diagnostic = _nested_pytest_failure_context(
                command=command, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr,
                cwd=root, python_executable=sys.executable, python_version=sys.version,
                pytest_version=_pytest_distribution_version(), plugin_path=root / "inspectra_ci_event_ledger.py",
                plugin_import_origin=_plugin_import_origin(root), event_path=event_path,
                junit_path=junit, env=env,
            )
            self.assertEqual(result.returncode, 1, diagnostic)
            self.assertTrue(event_path.is_file(), "Nested pytest event ledger missing:\n" + diagnostic)
            self.assertTrue(junit.is_file(), "Nested pytest JUnit report missing:\n" + diagnostic)
            ledger = json.loads(event_path.read_text(encoding="utf-8"))
            self.assertEqual(len(ledger["collected_node_ids"]), 4)
            self.assertEqual(ledger["selected_node_ids"], ledger["collected_node_ids"])
            indexes = [report["report_index"] for report in ledger["reports"]]
            self.assertEqual(indexes, list(range(len(indexes))))
            self.assertTrue(all(report["pytest_report_class"] == "SubtestReport"
                                for report in ledger["reports"] if report["report_type"] == "subtest"))
            self.assertTrue(all(report["pytest_report_class"] == "TestReport"
                                for report in ledger["reports"] if report["report_type"] == "parent"))
            failed = [
                report for report in ledger["reports"]
                if report["report_type"] == "subtest" and report["when"] == "call"
                and report["outcome"] == "failed"
            ]
            self.assertEqual(len(failed), 1)
            self.assertIn("assertLess", failed[0]["longrepr"])
            self.assertEqual(failed[0]["subtest_context"]["kwargs"], {"value": "2"})
            self.assertEqual(sum(report["report_type"] == "subtest" and report["outcome"] == "passed"
                                 for report in ledger["reports"]), 5)
            sensitive = [report for report in ledger["reports"]
                         if report["report_type"] == "subtest" and "admin_token" in report["subtest_context"]["kwargs"]]
            self.assertEqual(len(sensitive), 1)
            self.assertEqual(sensitive[0]["subtest_context"]["kwargs"]["admin_token"], "[redacted]")
            self.assertNotIn("synthetic-secret-token", json.dumps(ledger))
            skipped_subtests = [report for report in ledger["reports"]
                                if report["report_type"] == "subtest" and report["outcome"] == "skipped"]
            self.assertEqual(len(skipped_subtests), 1)
            self.assertIn("windows-specific synthetic subtest skip", skipped_subtests[0]["longrepr"])
            self.assertEqual(sum(report["report_type"] == "parent" and report["when"] == "call"
                                 for report in ledger["reports"]), 4)
            root_xml = __import__("xml.etree.ElementTree", fromlist=["ElementTree"]).parse(junit).getroot()
            cases = list(root_xml.iter("testcase"))
            self.assertEqual(len(cases), 4)
            self.assertEqual(sum(case.find("failure") is not None for case in cases), 1)
            self.assertEqual(sum(case.find("skipped") is not None for case in cases), 1)
            self.assertEqual(int(root_xml.find("testsuite").attrib["tests"]), 11)
            self.assertEqual(int(root_xml.find("testsuite").attrib["failures"]), 1)
            self.assertEqual(int(root_xml.find("testsuite").attrib["skipped"]), 1)
            reconciled = runner.reconcile_pytest_batch(
                set(ledger["collected_node_ids"]), junit, event_path,
                exit_code=result.returncode,
            )
            self.assertEqual(reconciled["status"], "FAILED")
            self.assertEqual(reconciled["direct_testcases"], 4)
            self.assertEqual(reconciled["aggregate_extra_tests"], 7)
            self.assertEqual(reconciled["direct_failed"], 1)
            self.assertEqual(reconciled["direct_skipped"], 1)
            self.assertEqual(reconciled["typed_subtest_reports"], 7)


class NestedPytestDiagnosticsTests(unittest.TestCase):
    def test_missing_pytest_diagnostic_exposes_child_output_and_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plugin = root / "inspectra_ci_event_ledger.py"
            plugin.write_text("# synthetic plugin fixture\n", encoding="utf-8")
            event_path = root / "events.json"
            junit_path = root / "result.xml"
            command = ["python", "-m", "pytest", "-p", "inspectra_ci_event_ledger"]
            diagnostic = _nested_pytest_failure_context(
                command=command, returncode=1, stdout="", stderr="No module named pytest",
                cwd=root, python_executable="python-test-fixture", python_version="3.13-test",
                pytest_version="NOT INSTALLED", plugin_path=plugin,
                plugin_import_origin=str(plugin), event_path=event_path, junit_path=junit_path,
                env={"PYTHONPATH": str(root), "INSPECTRA_CI_LEDGER_PATH": str(event_path)},
            )
            self.assertIn("MISSING_PYTEST_MODULE", diagnostic)
            self.assertIn("No module named pytest", diagnostic)
            self.assertIn("NOT INSTALLED", diagnostic)
            self.assertIn("events.json", diagnostic)
            self.assertIn('"event_file_exists": false', diagnostic)
            self.assertNotIn("Users", diagnostic)
            self.assertNotIn("LAM KHANG", diagnostic)

    def test_missing_event_diagnostic_surfaces_output_and_redacts_secrets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plugin = root / "inspectra_ci_event_ledger.py"
            plugin.write_text("# synthetic plugin fixture\n", encoding="utf-8")
            event_path = root / "events.json"
            diagnostic = _nested_pytest_failure_context(
                command=["python", "-m", "pytest", "-p", "inspectra_ci_event_ledger"],
                returncode=1,
                stdout="pytest collected 2 items; 1 failed",
                stderr="INSPECTRA_ADMIN_TOKEN=synthetic-secret No event ledger",
                cwd=root, python_executable="python-test-fixture", python_version="3.13-test",
                pytest_version="9.2-test", plugin_path=plugin,
                plugin_import_origin=str(plugin), event_path=event_path,
                junit_path=root / "result.xml",
                env={"PYTHONPATH": str(root), "INSPECTRA_CI_LEDGER_PATH": str(event_path)},
            )
            self.assertIn("MISSING_EXECUTION_EVIDENCE", diagnostic)
            self.assertIn("pytest collected 2 items", diagnostic)
            self.assertIn("[redacted]", diagnostic)
            self.assertNotIn("synthetic-secret", diagnostic)

    def test_redaction_masks_windows_and_posix_home_paths(self):
        windows = _sanitize_nested_output(
            r"failure at C:\Users\Inspectra Owner\AppData\Local\Temp\events.json"
        )
        posix = _sanitize_nested_output(
            "failure at /home/inspectra-runner/work/private/events.json"
        )
        self.assertEqual(windows, r"failure at <windows-user>\AppData\Local\Temp\events.json")
        self.assertEqual(posix, "failure at <posix-user>/work/private/events.json")
        self.assertNotIn("Inspectra Owner", windows)
        self.assertNotIn("inspectra-runner", posix)


if __name__ == "__main__":
    unittest.main(verbosity=2)
