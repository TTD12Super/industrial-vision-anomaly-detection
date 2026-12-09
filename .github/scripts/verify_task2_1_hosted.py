#!/usr/bin/env python3
"""Hosted-only, bounded Task 2.1 Docker verification.

The runner never publishes images or uses deployment credentials. Every started
container and BuildKit builder is task-scoped and explicitly cleaned up.
"""
from __future__ import annotations

import argparse
import ast
import csv
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from typing import Callable

EXPECTED_LOCKS = {
    "deployment/requirements.backend.lock": "d6d9afd2f59a0a4c3dbb7435ceeb007e51f289a8467cbdc5b0f5c967cf101d77",
    "deployment/requirements.backend-test.lock": "d15a130a52075871efdc817625eef5046c4efcf35a13856dd56a32a0f2ef265d",
}
INITIAL_FREE_BYTES = 8 * 1024**3
STOP_FREE_BYTES = 4 * 1024**3
JOB_BUDGET_SECONDS = 210 * 60  # workflow is 240 min; reserve 30 min for cleanup/upload
FINALIZATION_RESERVE_SECONDS = 5 * 60
RUNTIME_IMAGE = "inspectra-backend:task2-1-verification"
TEST_IMAGE = "inspectra-backend:task2-1-verification-test"
OWNER_LABEL = "org.inspectra.task2-1-run-id"
TEST_CONTAINER_PYTHONPATH = "/app/src:/app:/opt/inspectra-ci-plugin"
SYNTHETIC_ADMIN_TOKEN = "synthetic-task2.1-admin-token-000000000001"
RUNTIME_SCRIPT_FILES = (
    "scripts/run_training_worker.py",
    "scripts/build_patchcore_localization_artifacts.py",
)
TEST_ONLY_SCRIPT_FILES = (
    "scripts/benchmark_anomalyclip_relation.py",
    "scripts/compute_pooled_pixel_metrics.py",
    "scripts/evaluate_inspectra_exact_first.py",
    "scripts/train_managed_dataset.py",
    "scripts/validate_managed_dataset.py",
    "scripts/import_dataset.py",
    "scripts/manage_training_jobs.py",
)
EXISTING_TEST_SCRIPT_FILES = (
    "scripts/verify_production_artifacts.py",
    "scripts/audit_decoded_pixel_split_duplicates.py",
    "scripts/inspect_training_restart_safety.py",
)
DIRECT_TEST_SCRIPT_FILES = (
    "scripts/build_patchcore_localization_artifacts.py",
    "scripts/verify_production_artifacts.py",
    "scripts/audit_decoded_pixel_split_duplicates.py",
    *TEST_ONLY_SCRIPT_FILES,
    "scripts/inspect_training_restart_safety.py",
)
PYTEST_OPTIONS = ["-vv", "--tb=short", "--durations=10", "--color=no", "-p", "no:cacheprovider"]
EXCLUDED_FUTURE_GATES = {
    "backend/tests/test_real_inference_e2e.py": "real pretrained-model inference is a later artifact/runtime gate",
    "backend/tests/test_mongo_integration.py": "external MongoDB integration is a later service gate",
}
REFERENCE_ROOTS = [
    "backend/tests", "tests/unit/test_portable_fs.py", "tests/unit/data",
    "tests/unit/training", "tests/unit/anomaly", "tests/unit/classification",
    "tests/unit/core", "tests/unit/production/test_artifacts_only.py",
    "tests/unit/production/test_exact_first.py", "tests/unit/evaluation",
]
SKIP_POLICY = [
    "Allow explicit Windows-only test markers (reason contains 'Windows-specific', 'Windows Job Object', or the source-defined Windows PID/process-time API reason).",
    "Allow 'No second writable filesystem is available for this test'.",
    "Allow the source-defined host symlink/junction capability skips; these are permitted only when the host refuses fixture creation.",
    "Allow the specific managed-worker fixture skip 'accepted Task 3.4.1 recovery-copy roots were not configured for this evidence run'.",
    "Allow the cached DINOv2 integration test to skip with 'local pinned DINOv2 cache is not available'; this fixture-free image never downloads weights.",
    "Do not allow the case-colliding-directory skip on the Linux runner; that filesystem behavior is required by this suite.",
    "Every other skip requires review; any batch with zero executed tests is a failure.",
]
ALLOWED_SKIP_REASONS = (
    "windows-specific", "windows job object", "no second writable filesystem is available for this test",
    "host does not permit creating a directory symlink:", "host did not permit a synthetic junction fixture.",
    "windows pid and process-time identity APIs are required",
    "host cannot create a test symlink", "host did not permit symlink fixture creation:",
    "accepted task 3.4.1 recovery-copy roots were not configured for this evidence run",
    "local pinned dinov2 cache is not available",
)


class VerificationError(RuntimeError):
    def __init__(self, message: str, status: str = "FAILED") -> None:
        super().__init__(message)
        self.status = status


def remaining_seconds(deadline: float, reserve: int = FINALIZATION_RESERVE_SECONDS) -> int:
    """Bound work to the global monotonic budget, reserving evidence finalization."""
    value = int(deadline - time.monotonic() - reserve)
    if value <= 0:
        raise VerificationError("Global execution budget exhausted", "TIMEOUT")
    return value


def require_coverage(reference: set[str], collected: set[str], batch_files: list[str]) -> None:
    if len(batch_files) != len(set(batch_files)):
        raise VerificationError("Duplicate test paths across hosted regression batches")
    if not reference:
        raise VerificationError("Required test collection is empty")
    missing = reference - collected
    extra = collected - reference
    if missing or extra:
        raise VerificationError(f"Collected test-node mismatch: missing={sorted(missing)[:20]} extra={sorted(extra)[:20]}")


def parse_reported_nodes(output: str) -> dict[str, str]:
    """Extract exact pytest node IDs from verbose per-test outcome lines."""
    outcomes: dict[str, str] = {}
    pattern = re.compile(r"^(.+)\s+(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)(?:\s+\[.*?%\])?$")
    for line in output.splitlines():
        match = pattern.match(line.strip())
        if match:
            outcomes[match.group(1)] = match.group(2)
    return outcomes


def parse_failed_node_ids(output: str) -> list[str]:
    """Extract pytest failure/error node IDs from the captured command output."""
    patterns = (
        re.compile(r"^(?:FAILED|ERROR)\s+(.+?)(?:\s+- .*)?$"),
        re.compile(r"^(.+?)\s+(?:FAILED|ERROR)(?:\s+\[.*?\])?(?:\s+- .*)?$"),
    )
    nodes: list[str] = []
    seen: set[str] = set()
    for line in output.splitlines():
        for pattern in patterns:
            match = pattern.match(line.strip())
            if match:
                node = match.group(1).strip()
                if node and node not in seen:
                    seen.add(node)
                    nodes.append(node)
                break
    return nodes


def parse_junit(path: Path, *, enforce_skip_policy: bool = True,
                require_passes: bool = True) -> dict[str, int]:
    if not path.is_file():
        raise VerificationError(f"JUnit report missing: {path}", "FAILED")
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise VerificationError(f"JUnit report malformed/unreadable: {path}: {exc}") from exc
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    if not suites:
        raise VerificationError(f"JUnit contains no testsuite: {path}")
    result = {key: 0 for key in ("tests", "failures", "errors", "skipped")}
    for suite in suites:
        for key in result:
            result[key] += int(suite.attrib.get(key, 0))
    unapproved_skips = []
    for case in root.iter("testcase"):
        skipped = case.find("skipped")
        if skipped is not None:
            reason = " ".join([skipped.attrib.get("message", ""), skipped.text or ""]).strip().lower()
            if not any(allowed.lower() in reason for allowed in ALLOWED_SKIP_REASONS):
                unapproved_skips.append(
                    f"{case.attrib.get('classname', '')}::{case.attrib.get('name', 'unknown')}: {reason[:240]}"
                )
    result["direct_testcases"] = sum(1 for _ in root.iter("testcase"))
    result["aggregate_extra_tests"] = result["tests"] - result["direct_testcases"]
    result["unapproved_skips"] = len(unapproved_skips)
    if enforce_skip_policy and unapproved_skips:
        raise VerificationError(f"Unreviewed pytest skip reason: {unapproved_skips[0]}")
    if result["aggregate_extra_tests"] < 0:
        raise VerificationError(f"JUnit direct testcase count exceeds suite aggregate: {result}")
    result["passed"] = result["tests"] - result["failures"] - result["errors"] - result["skipped"]
    if result["tests"] <= 0 or (require_passes and result["passed"] <= 0):
        raise VerificationError(f"JUnit has no executed passing tests: {result}")
    return result


def pytest_event_ledger_plugin_source() -> str:
    """Return a tiny pytest plugin that records canonical node lifecycle events."""
    return r'''
import json
import os
import re
from collections import Counter
from pathlib import Path
import pytest
from _pytest.subtests import SubtestReport

class InspectraEventLedger:
    def __init__(self):
        self.collected = []
        self.selected = []
        self.deselected = []
        self.reports = []
        self.exitstatus = None

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_collection_modifyitems(self, session, config, items):
        before = [item.nodeid for item in items]
        outcome = yield
        after = [item.nodeid for item in items]
        self.collected = before
        self.selected = after
        self.deselected = list((Counter(before) - Counter(after)).elements())

    def pytest_runtest_logreport(self, report):
        is_subtest = isinstance(report, SubtestReport)
        event = {
            "report_index": len(self.reports),
            "nodeid": report.nodeid,
            "when": report.when,
            "outcome": report.outcome,
            "report_type": "subtest" if is_subtest else "parent",
            "pytest_report_class": type(report).__name__,
            "wasxfail": bool(getattr(report, "wasxfail", False)),
            "duration_seconds": float(report.duration),
            "longrepr": str(report.longrepr)[:4000] if report.failed or report.skipped else "",
        }
        if is_subtest:
            # pytest 9.2's SubtestReport carries the structured unittest.subTest
            # context. Its serializer converts values to safe repr strings.
            context = report.context._to_json()
            sensitive_key = re.compile(r"(?i)(token|secret|password|credential|authorization|api[_-]?key)")
            sensitive_value = re.compile(
                r"(?i)\b(token|secret|password|credential|authorization|api[_-]?key)\b"
                r"(\s*[:=]\s*)([^\s,;]+)"
            )
            def redact_context_value(value):
                return sensitive_value.sub(r"\1\2[redacted]", str(value))
            event["subtest_context"] = {
                "msg": redact_context_value(context.get("msg")) if context.get("msg") is not None else None,
                "kwargs": {
                    key: "[redacted]" if sensitive_key.search(key) else redact_context_value(value)
                    for key, value in context.get("kwargs", {}).items()
                },
            }
        self.reports.append(event)

    def pytest_sessionfinish(self, session, exitstatus):
        self.exitstatus = int(exitstatus)
        destination = Path(os.environ["INSPECTRA_CI_LEDGER_PATH"])
        payload = {
            "schema": 2,
            "collected_node_ids": self.collected,
            "selected_node_ids": self.selected,
            "deselected_node_ids": self.deselected,
            "reports": self.reports,
            "session_exitstatus": self.exitstatus,
        }
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, destination)

def pytest_configure(config):
    config.pluginmanager.register(InspectraEventLedger(), "inspectra-event-ledger")
'''


def junit_node_key(nodeid: str) -> tuple[str, str]:
    """Map a collected pytest node ID to pytest-junitxml's xunit2 identity."""
    parts = nodeid.split("::")
    if len(parts) < 2 or not parts[0].endswith(".py"):
        raise VerificationError(f"Malformed canonical pytest node ID: {nodeid}")
    module = parts[0][:-3].replace("/", ".").replace("\\", ".")
    classname = ".".join((module, *parts[1:-1]))
    return classname, parts[-1]


def reconcile_pytest_batch(expected_nodes: set[str], junit_path: Path, ledger_path: Path,
                           *, exit_code: int) -> dict[str, object]:
    """Reconcile selected pytest identities, lifecycle events, and JUnit parent cases."""
    errors: list[str] = []
    if not ledger_path.is_file():
        raise VerificationError(f"Pytest event ledger missing: {ledger_path}")
    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VerificationError(f"Pytest event ledger malformed/unreadable: {exc}") from exc
    if ledger.get("schema") != 2:
        raise VerificationError("Unsupported pytest event ledger schema")

    def unique_ids(label: str, values: object) -> set[str]:
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            errors.append(f"{label} is not a string list")
            return set()
        counts = Counter(values)
        duplicates = sorted(node for node, count in counts.items() if count > 1)
        if duplicates:
            errors.append(f"duplicate {label}: {duplicates[:10]}")
        return set(values)

    collected = unique_ids("collected node IDs", ledger.get("collected_node_ids"))
    selected = unique_ids("selected node IDs", ledger.get("selected_node_ids"))
    deselected = unique_ids("deselected node IDs", ledger.get("deselected_node_ids"))
    if collected != expected_nodes:
        errors.append(
            f"collection mismatch missing={sorted(expected_nodes-collected)[:10]} "
            f"unexpected={sorted(collected-expected_nodes)[:10]}"
        )
    if selected != expected_nodes:
        errors.append(
            f"selection mismatch missing={sorted(expected_nodes-selected)[:10]} "
            f"unexpected={sorted(selected-expected_nodes)[:10]}"
        )
    if selected & deselected or (selected | deselected) != collected:
        errors.append("selected/deselected node identities do not partition collection")

    reports = ledger.get("reports")
    if not isinstance(reports, list):
        raise VerificationError("Pytest event ledger reports are missing or malformed")
    events_by_node: dict[str, list[dict[str, object]]] = defaultdict(list)
    subtests_by_node: dict[str, list[dict[str, object]]] = defaultdict(list)
    unapproved_skips: list[str] = []
    for event in reports:
        if not isinstance(event, dict) or not isinstance(event.get("nodeid"), str):
            errors.append("malformed pytest report event")
            continue
        nodeid = str(event["nodeid"])
        report_type = event.get("report_type")
        if report_type == "parent":
            events_by_node[nodeid].append(event)
        elif report_type == "subtest":
            subtests_by_node[nodeid].append(event)
        else:
            errors.append(f"unknown pytest report type {report_type!r} for {nodeid}")
    unexpected_events = (set(events_by_node) | set(subtests_by_node)) - expected_nodes
    if unexpected_events:
        errors.append(f"unexpected report node IDs: {sorted(unexpected_events)[:10]}")

    parent_outcomes: dict[str, str] = {}
    parent_lifecycle_outcomes: dict[str, str] = {}
    subtest_outcomes: Counter[str] = Counter()
    subtest_event_count = 0
    for nodeid, events in subtests_by_node.items():
        for event in events:
            subtest_event_count += 1
            phase = event.get("when")
            outcome = event.get("outcome")
            context = event.get("subtest_context")
            if phase != "call":
                errors.append(f"subtest report has non-call phase {phase!r} for {nodeid}")
            if outcome not in {"passed", "failed", "skipped"}:
                errors.append(f"subtest report has unknown outcome {outcome!r} for {nodeid}")
            else:
                subtest_outcomes[str(outcome)] += 1
            if not isinstance(context, dict) or not isinstance(context.get("kwargs"), dict):
                errors.append(f"subtest report is missing structured context for {nodeid}")
            if outcome == "skipped":
                reason = str(event.get("longrepr", "")).lower()
                context_text = json.dumps(context, ensure_ascii=False).lower() if isinstance(context, dict) else ""
                if not any(allowed.lower() in reason or allowed.lower() in context_text
                           for allowed in ALLOWED_SKIP_REASONS):
                    unapproved = f"{nodeid} subtest {context_text[:160]}: {reason[:240]}"
                    unapproved_skips.append(unapproved)
    for nodeid in sorted(expected_nodes):
        by_phase: dict[str, list[dict[str, object]]] = defaultdict(list)
        for event in events_by_node.get(nodeid, []):
            phase = str(event.get("when", "unknown"))
            if phase not in {"setup", "call", "teardown"}:
                errors.append(f"unexpected pytest report phase {phase!r} for {nodeid}")
            by_phase[phase].append(event)
        if any(len(events) != 1 for events in by_phase.values()):
            errors.append(f"duplicate phase report for {nodeid}")
        setup = by_phase.get("setup", [])
        call = by_phase.get("call", [])
        teardown = by_phase.get("teardown", [])
        if len(setup) != 1:
            errors.append(f"missing setup report for {nodeid}")
            parent_outcomes[nodeid] = "INCOMPLETE"
            continue
        setup_outcome = setup[0].get("outcome")
        if setup_outcome == "passed":
            if len(call) != 1:
                errors.append(f"missing or duplicate call report for {nodeid}")
                parent_outcomes[nodeid] = "INCOMPLETE"
                continue
            if len(teardown) != 1:
                errors.append(f"missing or duplicate teardown report for {nodeid}")
                parent_outcomes[nodeid] = "INCOMPLETE"
                continue
        elif call:
            errors.append(f"call report exists after non-passing setup for {nodeid}")
        phases = setup + call + teardown
        if any(event.get("outcome") in {"failed"} for event in phases):
            lifecycle_outcome = "FAILED"
        elif any(event.get("outcome") == "skipped" for event in phases):
            lifecycle_outcome = "SKIPPED"
        elif all(event.get("outcome") == "passed" for event in phases) and setup_outcome == "passed":
            lifecycle_outcome = "PASSED"
        else:
            errors.append(f"non-terminal or unknown phase result for {nodeid}")
            lifecycle_outcome = "INCOMPLETE"
        parent_lifecycle_outcomes[nodeid] = lifecycle_outcome
        node_subtests = subtests_by_node.get(nodeid, [])
        if node_subtests and (setup_outcome != "passed" or len(call) != 1 or len(teardown) != 1):
            errors.append(f"subtest reports lack one complete parent lifecycle for {nodeid}")
        if lifecycle_outcome == "FAILED" or any(event.get("outcome") == "failed" for event in node_subtests):
            parent_outcomes[nodeid] = "FAILED"
        elif lifecycle_outcome == "SKIPPED" or any(event.get("outcome") == "skipped" for event in node_subtests):
            parent_outcomes[nodeid] = "SKIPPED"
        else:
            parent_outcomes[nodeid] = lifecycle_outcome

    try:
        root = ET.parse(junit_path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise VerificationError(f"JUnit report malformed/unreadable: {exc}") from exc
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    if not suites:
        raise VerificationError("JUnit contains no testsuite")
    aggregates = {key: sum(int(suite.attrib.get(key, 0)) for suite in suites)
                  for key in ("tests", "failures", "errors", "skipped")}
    testcase_elements = list(root.iter("testcase"))
    case_by_node: dict[str, list[tuple[str, str]]] = defaultdict(list)
    key_to_node: dict[tuple[str, str], str] = {}
    for nodeid in expected_nodes:
        key = junit_node_key(nodeid)
        if key in key_to_node:
            errors.append(f"ambiguous JUnit identity for {nodeid}")
        key_to_node[key] = nodeid
    direct_counts: Counter[str] = Counter()
    for case in testcase_elements:
        key = (case.attrib.get("classname", ""), case.attrib.get("name", ""))
        nodeid = key_to_node.get(key)
        if nodeid is None:
            errors.append(f"unexpected JUnit testcase identity: {key}")
            continue
        failures = case.findall("failure")
        errors_xml = case.findall("error")
        skips = case.findall("skipped")
        if sum(bool(group) for group in (failures, errors_xml, skips)) > 1:
            errors.append(f"multiple incompatible JUnit outcomes for {nodeid}")
        status = "FAILED" if failures or errors_xml else "SKIPPED" if skips else "PASSED"
        direct_counts[status] += 1
        case_by_node[nodeid].append((status, key[0] + "::" + key[1]))
        for skipped in skips:
            reason = " ".join((skipped.attrib.get("message", ""), skipped.text or "")).strip().lower()
            if not any(allowed.lower() in reason for allowed in ALLOWED_SKIP_REASONS):
                unapproved_skips.append(nodeid + ": " + reason[:240])
    missing_cases = expected_nodes - set(case_by_node)
    duplicate_cases = {node for node, cases in case_by_node.items() if len(cases) != 1}
    if missing_cases:
        errors.append(f"missing JUnit parent cases: {sorted(missing_cases)[:10]}")
    if duplicate_cases:
        errors.append(f"duplicate JUnit parent cases: {sorted(duplicate_cases)[:10]}")

    for nodeid in expected_nodes & set(case_by_node) & set(parent_outcomes):
        if len(case_by_node[nodeid]) == 1 and case_by_node[nodeid][0][0] != parent_outcomes[nodeid]:
            errors.append(
                f"JUnit/event outcome mismatch for {nodeid}: "
                f"{case_by_node[nodeid][0][0]} != {parent_outcomes[nodeid]}"
            )
    if unapproved_skips:
        errors.extend("unapproved skip " + item for item in unapproved_skips)
    expected_aggregate_tests = len(expected_nodes) + subtest_event_count
    if aggregates["tests"] != expected_aggregate_tests:
        errors.append(
            f"JUnit aggregate test count={aggregates['tests']} does not match "
            f"parent nodes plus typed subtests={expected_aggregate_tests}"
        )
    aggregate_direct_pairs = (
        ("failures", direct_counts["FAILED"]),
        ("errors", sum(bool(case.findall("error")) for case in testcase_elements)),
        ("skipped", direct_counts["SKIPPED"]),
    )
    for aggregate_name, expected_count in aggregate_direct_pairs:
        if aggregates[aggregate_name] != expected_count:
            errors.append(
                f"JUnit aggregate {aggregate_name}={aggregates[aggregate_name]} "
                f"does not match direct parent testcase outcomes={expected_count}"
            )
    if aggregates["failures"] or aggregates["errors"]:
        errors.append(
            f"JUnit aggregate reports failures={aggregates['failures']} errors={aggregates['errors']}"
        )
    if aggregates["skipped"] > direct_counts["SKIPPED"]:
        errors.append(
            "JUnit contains skip outcomes without direct testcase identity; skip policy cannot be verified"
        )
    if not any(outcome == "PASSED" for outcome in parent_outcomes.values()):
        errors.append("batch has no passed parent test nodes")
    aggregates["direct_testcases"] = len(testcase_elements)
    aggregates["aggregate_extra_tests"] = aggregates["tests"] - len(testcase_elements)
    aggregates["typed_subtest_reports"] = subtest_event_count
    aggregates["subtest_passed"] = subtest_outcomes["passed"]
    aggregates["subtest_failed"] = subtest_outcomes["failed"]
    aggregates["subtest_skipped"] = subtest_outcomes["skipped"]
    aggregates["direct_passed"] = direct_counts["PASSED"]
    aggregates["direct_failed"] = direct_counts["FAILED"]
    aggregates["direct_skipped"] = direct_counts["SKIPPED"]
    aggregates["aggregate_extra_failures"] = max(0, aggregates["failures"] - direct_counts["FAILED"])
    aggregates["aggregate_extra_errors"] = max(
        0, aggregates["errors"] - sum(bool(case.findall("error")) for case in testcase_elements)
    )
    aggregates["aggregate_extra_skips"] = max(0, aggregates["skipped"] - direct_counts["SKIPPED"])
    aggregates["aggregate_passed"] = (
        aggregates["tests"] - aggregates["failures"] - aggregates["errors"] - aggregates["skipped"]
    )
    if ledger.get("session_exitstatus") != 0:
        errors.append(f"pytest session exit status is {ledger.get('session_exitstatus')!r}")
    if exit_code != 0:
        errors.append(f"pytest command exit code is {exit_code}")
    return {
        **aggregates,
        "parent_outcomes": parent_outcomes,
        "parent_lifecycle_outcomes": parent_lifecycle_outcomes,
        "collected_node_ids": sorted(collected),
        "selected_node_ids": sorted(selected),
        "deselected_node_ids": sorted(deselected),
        "unapproved_skip_node_ids": unapproved_skips,
        "errors": errors,
        "status": "PASSED" if not errors else "FAILED",
    }


def safe_child(root: Path, candidate: Path) -> Path:
    root_resolved = root.resolve(strict=True)
    candidate_resolved = candidate.resolve(strict=True)
    if candidate_resolved == root_resolved or root_resolved not in candidate_resolved.parents:
        raise VerificationError(f"Refusing cleanup outside task fixture root: {candidate}")
    if candidate.is_symlink():
        raise VerificationError(f"Refusing cleanup of symlink fixture: {candidate}")
    return candidate_resolved


def ledger_event(evidence: Path, operation: str, status: str, *, exit_code: object = "",
                 elapsed: object = "", log: str = "", detail: str = "", command: list[str] | None = None) -> None:
    path = evidence / "operation_ledger.csv"
    with path.open("a", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow([operation, status, exit_code, elapsed, log,
                                     json.dumps(redact_command(command or [])), detail])


def redact_command(argv: list[str]) -> list[str]:
    """Keep exact argv evidence while removing even the synthetic credential value."""
    return [re.sub(r"INSPECTRA_ADMIN_TOKEN=[^\s]*", "INSPECTRA_ADMIN_TOKEN=[redacted]",
                   value.replace(SYNTHETIC_ADMIN_TOKEN, "[synthetic-token-redacted]")) for value in argv]


def fixture_cleanup(root: Path, fixture: Path) -> None:
    """Repair UID 10001 bind-mount ownership, then remove one validated fixture."""
    path = safe_child(root, fixture)
    completed = subprocess.run(["sudo", "-n", "chown", "-R", f"{os.getuid()}:{os.getgid()}", str(path)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    if completed.returncode:
        raise VerificationError(f"UID-aware fixture ownership repair failed: {completed.stdout[-1000:]}")
    shutil.rmtree(path)


class DiskGuard:
    def __init__(self, evidence: Path, docker_root: str = "/var/lib/docker") -> None:
        self.evidence = evidence
        self.timeline = evidence / "disk_usage_timeline.csv"
        self.docker_root = docker_root
        self.started = time.monotonic()
        self.initial = min(self.usage().values())
        self.minimum = self.initial
        with self.timeline.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(["elapsed_seconds", "root_free_bytes", "docker_free_bytes", "runner_temp_free_bytes", "phase"])

    def usage(self) -> dict[str, int]:
        paths = {"root": "/", "docker": self.docker_root,
                 "runner_temp": os.getenv("RUNNER_TEMP", "/tmp")}
        return {key: shutil.disk_usage(path).free for key, path in paths.items()}

    def sample(self, phase: str) -> int:
        sizes = self.usage()
        free = min(sizes.values())
        self.minimum = min(self.minimum, free)
        with self.timeline.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow([round(time.monotonic() - self.started, 1), sizes["root"],
                                         sizes["docker"], sizes["runner_temp"], phase])
        return free

    def before_substantial(self, phase: str, reserve_bytes: int = 1024**3) -> None:
        free = self.sample(f"before:{phase}")
        required = STOP_FREE_BYTES + reserve_bytes
        if free < required:
            raise VerificationError(f"STORAGE BLOCKED before {phase}: {free} bytes free; require stop floor plus {reserve_bytes} reserve", "STORAGE BLOCKED")


def terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        process.wait()
        return
    if os.name == "nt":
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return
    for sig, wait_s in ((signal.SIGINT, 5), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            continue
    process.wait()


def run_guarded(argv: list[str], *, name: str, log_dir: Path, guard: DiskGuard,
                deadline: float, timeout_seconds: int, env: dict[str, str] | None = None,
                before: Callable[[], None] | None = None, cwd: Path | None = None,
                expected_exit_codes: tuple[int, ...] = (0,),
                expected_output_substrings: tuple[str, ...] = ()) -> int:
    """Stream captured output to disk without a blocking pipe read."""
    timeout = min(timeout_seconds, remaining_seconds(deadline))
    if before:
        before()
    log_path = log_dir / f"{name}.log"
    start = time.monotonic()
    ledger_event(guard.evidence, name, "RUNNING", log=log_path.name, detail="command started", command=argv)
    with log_path.open("wb") as log, log_path.open("rb") as reader:
        popen_options: dict[str, object] = {"stdout": log, "stderr": subprocess.STDOUT,
                                            "bufsize": 0, "env": env, "cwd": cwd}
        if os.name == "nt":
            popen_options["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_options["start_new_session"] = True
        process = subprocess.Popen(argv, **popen_options)
        try:
            end = start + timeout
            offset = 0
            while True:
                process.poll()
                reader.seek(offset)
                while True:
                    chunk = reader.read(65536)
                    if chunk:
                        offset += len(chunk)
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                    else:
                        break
                free = guard.sample(name)
                if free < STOP_FREE_BYTES:
                    raise VerificationError(f"STORAGE BLOCKED during {name}: {free} bytes free", "STORAGE BLOCKED")
                if time.monotonic() >= end:
                    raise VerificationError(f"Timed out during {name}", "TIMEOUT")
                if time.monotonic() >= deadline - FINALIZATION_RESERVE_SECONDS:
                    raise VerificationError(f"Global deadline reserve reached during {name}", "TIMEOUT")
                if process.poll() is not None:
                    reader.seek(offset)
                    tail = reader.read()
                    if tail:
                        offset += len(tail)
                        sys.stdout.buffer.write(tail)
                        sys.stdout.buffer.flush()
                    break
                time.sleep(0.25)
            rc = process.wait()
        except BaseException as exc:
            state = "CANCELLED" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else getattr(exc, "status", "FAILED")
            ledger_event(guard.evidence, name, state, exit_code=process.poll(), elapsed=round(time.monotonic() - start, 2), log=log_path.name, detail=str(exc), command=argv)
            terminate_process_group(process)
            raise
        finally:
            if process.poll() is None:
                terminate_process_group(process)
            else:
                process.wait()
    output = log_path.read_text(encoding="utf-8", errors="replace")
    missing_output = [item for item in expected_output_substrings if item not in output]
    accepted = rc in expected_exit_codes and not missing_output
    detail = (f"expected exit code in {expected_exit_codes}; contract output matched" if accepted else
              f"expected exit code in {expected_exit_codes}; observed {rc}; missing contract output markers: {len(missing_output)}")
    ledger_event(guard.evidence, name, "PASSED" if accepted else "FAILED", exit_code=rc,
                 elapsed=round(time.monotonic() - start, 2), log=log_path.name, detail=detail, command=argv)
    return rc


def docker_call(args: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=timeout)


def _builder_not_found(result: subprocess.CompletedProcess[str]) -> bool:
    return result.returncode != 0 and bool(re.search(r"no builder|builder .+ not found", result.stdout, re.IGNORECASE))


def cleanup_buildx_builder(builder: str, *, attempted: bool) -> dict[str, object]:
    """Remove only the unique task builder once and verify its final absence."""
    if not attempted:
        return {"status": "NOT_CREATED", "builder": builder, "remove_exit_code": None,
                "inspect_before": "not attempted", "inspect_after": "not attempted"}
    before = docker_call(["buildx", "inspect", builder], timeout=15)
    if before.returncode:
        if _builder_not_found(before):
            return {"status": "ALREADY_ABSENT", "builder": builder, "remove_exit_code": None,
                    "inspect_before": before.stdout, "inspect_after": before.stdout}
        raise VerificationError(f"Could not determine task BuildKit builder state before cleanup: {before.stdout[-1000:]}")
    removed = docker_call(["buildx", "rm", "--force", builder], timeout=60)
    after = docker_call(["buildx", "inspect", builder], timeout=15)
    if after.returncode == 0:
        raise VerificationError(f"Task BuildKit builder still exists after removal (rm rc={removed.returncode}): {after.stdout[-1000:]}")
    if not _builder_not_found(after):
        raise VerificationError(f"Could not verify task BuildKit builder absence after cleanup: {after.stdout[-1000:]}")
    return {"status": "REMOVED" if removed.returncode == 0 else "ABSENT_AFTER_REMOVE_ERROR",
            "builder": builder, "remove_exit_code": removed.returncode, "remove_output": removed.stdout,
            "inspect_before": before.stdout, "inspect_after": after.stdout}


def owned_container(name: str, run_id: str) -> tuple[str, bool]:
    result = docker_call(["inspect", "--format", "{{.Id}} {{.State.Running}} {{index .Config.Labels \"" + OWNER_LABEL + "\"}}", name])
    if result.returncode:
        return "", False
    parts = result.stdout.strip().split()
    if len(parts) != 3 or parts[2] != run_id:
        raise VerificationError(f"Container ownership mismatch; refusing lifecycle action for {name}")
    return parts[0], parts[1].lower() == "true"


def cleanup_container(name: str, run_id: str) -> None:
    container_id, running = owned_container(name, run_id)
    if not container_id:
        return
    if running:
        stopped = docker_call(["stop", "--time", "10", container_id], timeout=20)
        if stopped.returncode:
            _, still_running = owned_container(name, run_id)
            if still_running:
                killed = docker_call(["kill", container_id], timeout=15)
                if killed.returncode:
                    raise VerificationError(f"Could not stop/kill task-owned container {name}")
        _, running = owned_container(name, run_id)
        if running:
            raise VerificationError(f"Task-owned container still running after stop/kill: {name}")
    removed = docker_call(["rm", "--force", container_id], timeout=20)
    if removed.returncode:
        raise VerificationError(f"Could not remove task-owned container {name}: {removed.stdout[-1000:]}")
    verify = docker_call(["inspect", name])
    if verify.returncode == 0:
        raise VerificationError(f"Task-owned container remains after removal: {name}")


def record_container_metrics(name: str, evidence: Path) -> None:
    state = docker_call(["inspect", "--size", "--format", "{{json .State}} {{.SizeRw}}", name], timeout=15)
    stats = docker_call(["stats", "--no-stream", "--format", "{{json .}}", name], timeout=15)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    (evidence / f"container_metrics_{safe_name}.json").write_text(json.dumps({
        "inspect_exit_code": state.returncode, "state_and_size_rw": state.stdout.strip(),
        "stats_exit_code": stats.returncode, "stats": stats.stdout.strip()}, indent=2), encoding="utf-8")


def write_runner_receipt(evidence: Path) -> str:
    commands = {
        "uname": ["uname", "-a"], "cpu": ["bash", "-lc", "nproc; lscpu"],
        "memory_swap": ["bash", "-lc", "free -h; swapon --show"],
        "filesystem": ["bash", "-lc", "df -hT / /tmp \"$RUNNER_TEMP\"; stat -f -c '%T %S %b %a' / \"$RUNNER_TEMP\""],
        "docker_version": ["docker", "version"], "docker_info": ["docker", "info"],
        "docker_root": ["docker", "info", "--format", "{{.DockerRootDir}}"],
        "docker_storage": ["docker", "system", "df", "-v"], "buildx": ["docker", "buildx", "version"],
    }
    receipt: dict[str, object] = {"python": sys.version, "platform": platform.platform(),
        "machine": platform.machine(), "cpu_count": os.cpu_count(), "runner_image": os.getenv("ImageOS", "unknown"),
        "runner_arch": os.getenv("RUNNER_ARCH", "unknown"), "root_disk_initial": shutil.disk_usage("/")._asdict(), "commands": {}}
    for name, cmd in commands.items():
        completed = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=45)
        (evidence / f"runner_{name}.txt").write_text(completed.stdout, encoding="utf-8")
        receipt["commands"][name] = {"exit_code": completed.returncode, "log": f"runner_{name}.txt"}
        if completed.returncode:
            raise VerificationError(f"Runner preflight command failed: {name}")
    (evidence / "runner_environment.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return (evidence / "runner_docker_root.txt").read_text(encoding="utf-8").strip()


def verify_locks(repo: Path, evidence: Path) -> None:
    results = {}
    for relative, expected in EXPECTED_LOCKS.items():
        digest = hashlib.sha256((repo / relative).read_bytes()).hexdigest()
        results[relative] = {"sha256": digest, "expected": expected, "matches": digest == expected}
    (evidence / "lock_hashes.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if not all(item["matches"] for item in results.values()):
        raise VerificationError("Dependency lock digest differs from reviewed Task 2.1 receipt")


def validated_lock_hashes(results: object) -> dict[str, str]:
    """Validate verifier-produced lock metadata before exposing identity hashes."""
    if not isinstance(results, dict) or set(results) != set(EXPECTED_LOCKS):
        raise VerificationError("Lock hash metadata is missing or has an unexpected lock inventory")
    validated: dict[str, str] = {}
    for relative, expected in EXPECTED_LOCKS.items():
        item = results.get(relative)
        if not isinstance(item, dict):
            raise VerificationError(f"Lock hash metadata is malformed for {relative}")
        digest = item.get("sha256")
        if (item.get("expected") != expected or item.get("matches") is not True
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or digest != expected):
            raise VerificationError(f"Lock hash metadata is missing, invalid, or mismatched for {relative}")
        validated[relative] = digest
    return validated


def prepare_plugin_fixture(fixture: Path, module_name: str, plugin_source: str) -> tuple[Path, Path]:
    """Create a readable plugin source mount and a separate UID-10001 output mount."""
    plugin_dir = fixture / "plugin-source"
    output_dir = fixture / "evidence-output"
    plugin_dir.mkdir(mode=0o700)
    output_dir.mkdir(mode=0o700)
    plugin_path = plugin_dir / f"{module_name}.py"
    plugin_path.write_text(plugin_source, encoding="utf-8")
    if os.name == "posix":
        plugin_dir.chmod(0o755)
        plugin_path.chmod(0o644)
        output_dir.chmod(0o703)
    return plugin_dir, output_dir


def plugin_mount_arguments(plugin_dir: Path, output_dir: Path) -> list[str]:
    """Mount executable plugin source read-only and evidence output separately."""
    return ["--mount", f"type=bind,src={plugin_dir},dst=/opt/inspectra-ci-plugin,readonly",
            "--mount", f"type=bind,src={output_dir},dst=/tmp/inspectra-ci-output"]


def locked_distribution_names(path: Path) -> set[str]:
    """Read normalized package names from the generated exact-version lock format."""
    return {re.sub(r"[-_.]+", "-", match.group(1).lower())
            for match in re.finditer(r"(?m)^([A-Za-z0-9][A-Za-z0-9._-]*)==", path.read_text(encoding="utf-8"))}


def runtime_test_only_distributions(repo: Path) -> set[str]:
    runtime = locked_distribution_names(repo / "deployment/requirements.backend.lock")
    test = locked_distribution_names(repo / "deployment/requirements.backend-test.lock")
    return test - runtime


def protected_cloud_probe_environment() -> dict[str, str]:
    """Return only synthetic, source-supported protected-cloud settings."""
    return {
        "INSPECTRA_DEPLOYMENT_MODE": "protected_cloud",
        "INSPECTRA_ADMIN_ACCESS_MODE": "protected_https",
        "INSPECTRA_TRAINING_MANAGEMENT_ENABLED": "true",
        "INSPECTRA_ADMIN_TOKEN": SYNTHETIC_ADMIN_TOKEN,
        "INSPECTRA_ACCESS_ISSUER": "https://inspectra.cloudflareaccess.com",
        "INSPECTRA_ACCESS_AUDIENCE": "abcdefgh12345678",
        "INSPECTRA_ACCESS_OPERATOR_EMAILS": '["operator@example.test","admin@example.test"]',
        "INSPECTRA_ACCESS_ADMIN_EMAILS": '["admin@example.test"]',
        "INSPECTRA_ALLOWED_BROWSER_ORIGINS": "https://inspectra.example",
        "CORS_ORIGINS": "https://inspectra.example",
        "INSPECTRA_TRAINING_MANAGEMENT_ROOT": "/var/lib/inspectra/management",
        "INSPECTRA_TRAINING_DINO_CACHE_DIR": "/var/cache/inspectra/dinov2",
        "APP_HOST": "0.0.0.0",
    }


def test_dependency_import_probe_code() -> str:
    """Import every direct test-only dependency and verify its locked version."""
    return (
        "import importlib.metadata as metadata; import pytest,httpx,psutil; "
        "expected={'pytest':'9.2.0','httpx':'0.29.0','psutil':'7.2.2'}; "
        "actual={name:metadata.version(name) for name in expected}; "
        "assert actual==expected,actual; print('locked test dependency imports passed')"
    )


def docker_environment_args(environ: dict[str, str]) -> list[str]:
    return [part for key, value in environ.items() for part in ("-e", f"{key}={value}")]


def protected_cloud_configuration_probe_code() -> str:
    return (
        "import json; from backend.config import build_settings,configuration_diagnostics; "
        "s=build_settings(); d=configuration_diagnostics(s); j=json.dumps(d); "
        "assert s.deployment_mode=='protected_cloud'; "
        "assert s.training_admin_access_mode=='protected_https'; "
        "assert s.training_management_enabled; "
        "assert d['settings']['INSPECTRA_ADMIN_ACCESS_MODE']['value']=='protected_https'; "
        "assert 'configured; redacted' in j; "
        f"assert '{SYNTHETIC_ADMIN_TOKEN}' not in j; print(j)"
    )


def runtime_image_security_probe_code(repo: Path) -> str:
    test_only = json.dumps(sorted(runtime_test_only_distributions(repo)))
    return (
        "import importlib.metadata as m,pathlib,re; normalize=lambda n: re.sub(r'[-_.]+','-',n.lower()); "
        "names={normalize(d.metadata['Name']) for d in m.distributions()}; "
        f"test_only=set({test_only}); "
        "bad=[n for n in names if n.startswith(('nvidia-','cuda-')) or n in test_only]; assert not bad,bad; "
        "roots=[pathlib.Path(x) for x in ['/app','/opt/inspectra/artifacts','/var/lib/inspectra','/var/cache/inspectra']]; "
        "forbidden={'.pt','.pth','.ckpt','.onnx','.safetensors','.npy','.npz','.pkl','.pickle','.sqlite','.sqlite3','.db','.pem','.key','.p12','.pfx','.crt','.cer','.jpg','.jpeg','.png','.webp','.zip'}; "
        "badfiles=[str(p) for root in roots for p in (root.rglob('*') if root.exists() else []) if p.is_file() and (p.suffix.lower() in forbidden or p.name=='.env' or p.name.startswith('.env.') or p.name=='.git')]; "
        "badpaths=[str(p) for root in roots for p in (root.rglob('*') if root.exists() else []) if p.is_dir() and p.name in {'.git','.aws','.ssh','__pycache__','.pytest_cache'}]; "
        "assert not badfiles,badfiles[:20]; assert not badpaths,badpaths[:20]; "
        "scripts=sorted(p.name for p in pathlib.Path('/app/scripts').iterdir() if p.is_file()); assert scripts==['build_patchcore_localization_artifacts.py','run_training_worker.py'],scripts; "
        "print('production filesystem/package policy passed')"
    )


def expected_test_files(repo: Path) -> list[str]:
    found: set[str] = set()
    for root_text in REFERENCE_ROOTS:
        root = repo / root_text
        if root.is_file() and root.name.startswith("test_") and root.suffix == ".py":
            found.add(root.relative_to(repo).as_posix())
        elif root.is_dir():
            found.update(p.relative_to(repo).as_posix() for p in root.rglob("test_*.py") if p.is_file())
    return sorted(found - set(EXCLUDED_FUTURE_GATES))


def test_source_files(repo: Path) -> list[str]:
    """Return Python tests and support modules copied into the test image."""
    roots = (repo / "backend/tests", repo / "tests/unit")
    return sorted({path.relative_to(repo).as_posix() for root in roots if root.is_dir()
                   for path in root.rglob("*.py") if "__pycache__" not in path.parts})


def batch_for(path: str) -> str:
    if path.startswith("backend/tests/"):
        name = Path(path).name
        if any(x in name for x in ("request_limit", "image_size_safety", "runtime_safety")): return "B_request_limits_and_image_safety"
        if any(x in name for x in ("detection", "history", "repository", "localization", "pipeline", "patchcore")): return "C_detection_history_and_resource_apis"
        if "training_management" in name: return "G_training_lifecycle_model_registry_and_evaluation"
        return "A_backend_configuration_and_security"
    if path == "tests/unit/test_portable_fs.py": return "D_portable_filesystem_and_publication"
    if path.startswith("tests/unit/data/"): return "E_dataset_import_and_validation"
    if path.startswith("tests/unit/training/"):
        if Path(path).name in {"test_training_worker.py", "test_training_jobs_worker_integration.py", "test_restart_safety.py"}:
            return "F_training_worker_and_process_supervision"
        return "G_training_lifecycle_model_registry_and_evaluation"
    if path.startswith("tests/unit/anomaly/"): return "H_lightweight_anomaly_classification_and_core"
    if path.startswith("tests/unit/classification/"): return "H_lightweight_anomaly_classification_and_core"
    if path.startswith("tests/unit/core/"): return "H_lightweight_anomaly_classification_and_core"
    if path.startswith("tests/unit/evaluation/"): return "G_training_lifecycle_model_registry_and_evaluation"
    if path.startswith("tests/unit/production/"): return "I_selected_production_artifact_contracts"
    raise VerificationError(f"Unassigned required test module: {path}")


def docker_copy_sources(dockerfile: str, *, test_stage: bool) -> set[str]:
    in_test = False
    copied: set[str] = set()
    for raw in dockerfile.splitlines():
        line = raw.strip()
        if line.upper().startswith("FROM "):
            in_test = bool(re.search(r"\s+AS\s+test\s*$", line, re.IGNORECASE))
            continue
        if not line.upper().startswith("COPY ") or in_test != test_stage:
            continue
        fields = line.split()
        if len(fields) >= 3:
            copied.update(item.rstrip("/") for item in fields[1:-1] if not item.startswith("--"))
    return copied


def copied_path(path: str, copied: set[str]) -> bool:
    return path in copied or any(path.startswith(source + "/") for source in copied)


def build_context_includes(path: str, ignore_rules: set[str]) -> bool:
    if path.startswith("backend/"):
        return "!backend/" in ignore_rules and "!backend/**" in ignore_rules
    if path.startswith("tests/unit/"):
        return all(rule in ignore_rules for rule in ("!tests/", "!tests/unit/", "!tests/unit/**"))
    if path.startswith("scripts/"):
        return "!scripts/" in ignore_rules and f"!{path}" in ignore_rules
    return False


def referenced_test_scripts(repo: Path, test_files: list[str]) -> dict[str, set[str]]:
    references: dict[str, set[str]] = {}
    available_scripts = {item.relative_to(repo).as_posix() for item in (repo / "scripts").glob("*.py")}
    for relative in test_files:
        source = repo / relative
        text = source.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=relative)
        paths: set[str] = set()
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            for module in modules:
                if module.startswith("scripts."):
                    paths.add("scripts/" + module.removeprefix("scripts.").replace(".", "/") + ".py")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                paths.update("scripts/" + match for match in re.findall(r"(?:^|[/\\])scripts[/\\]([A-Za-z0-9_]+\.py)", node.value))
                for candidate in available_scripts:
                    if Path(candidate).name == node.value:
                        paths.add(candidate)
        references[relative] = paths
    return references


def audit_test_image_packaging(repo: Path, evidence: Path | None = None,
                               observed_test_scripts: set[str] | None = None,
                               observed_test_modules: set[str] | None = None,
                               observed_test_support: set[str] | None = None) -> list[dict[str, str]]:
    """Reconcile all required test modules and referenced scripts with the narrow COPY graph."""
    test_files = expected_test_files(repo)
    if len(test_files) != 60:
        raise VerificationError(f"Expected 60 required test modules, found {len(test_files)}")
    dockerfile = (repo / "deployment/Dockerfile.backend").read_text(encoding="utf-8")
    ignore = set((repo / ".dockerignore").read_text(encoding="utf-8").splitlines())
    runtime_copies = docker_copy_sources(dockerfile, test_stage=False)
    test_copies = docker_copy_sources(dockerfile, test_stage=True)
    runtime_script_sources = {path for path in runtime_copies if path.startswith("scripts/")}
    if runtime_script_sources != set(RUNTIME_SCRIPT_FILES):
        raise VerificationError(f"Runtime script boundary changed unexpectedly: {sorted(runtime_script_sources)}")
    runtime_scripts = {path for path in RUNTIME_SCRIPT_FILES if copied_path(path, runtime_copies)}
    test_script_refs = referenced_test_scripts(repo, test_files)
    all_source_refs = referenced_test_scripts(repo, test_source_files(repo))
    referenced = set().union(*all_source_refs.values()) if all_source_refs else set()
    allowed_scripts = set(RUNTIME_SCRIPT_FILES) | set(EXISTING_TEST_SCRIPT_FILES) | set(TEST_ONLY_SCRIPT_FILES)
    unknown = referenced - allowed_scripts
    if unknown:
        raise VerificationError(f"Required tests reference unreviewed script resources: {sorted(unknown)}")
    for relative in test_files:
        if not (repo / relative).is_file():
            raise VerificationError(f"Required test module missing from source: {relative}")
        target = "backend/tests" if relative.startswith("backend/tests/") else "tests/unit"
        if not copied_path(relative, test_copies) or not copied_path(target, test_copies):
            raise VerificationError(f"Test module is not copied to the test image: {relative}")
    rows: list[dict[str, str]] = []
    for relative in test_files:
        scripts = sorted(test_script_refs[relative])
        static_status = "PASS" if build_context_includes(relative, ignore) and copied_path(relative, test_copies) and all(path in test_copies or copied_path(path, runtime_copies) for path in scripts) and all(build_context_includes(path, ignore) for path in scripts if path not in runtime_scripts) else "MISSING"
        observed_status = ("UNVERIFIED" if observed_test_modules is None else
                           "PASS" if relative in observed_test_modules else "MISSING")
        rows.append({
            "test_module": relative, "batch": batch_for(relative),
            "required_internal_module_or_resource": ";".join(scripts) if scripts else "runtime project packages under backend/, src/mvtec_system/, model/inference/",
            "authoritative_source_path": relative,
            "docker_build_context": "PASS" if build_context_includes(relative, ignore) and all(build_context_includes(path, ignore) and (repo / path).is_file() for path in scripts) else "MISSING",
            "test_image_copy_rule": "PASS",
            "runtime_image_inclusion_required": "YES" if any(path in runtime_scripts for path in scripts) else "NO; test source is added only in test stage",
            "runtime_image_observed": "PASS" if any(path in runtime_scripts for path in scripts) else "NOT REQUIRED; test-only helpers are excluded",
            "test_image_observed": "PASS" if observed_test_modules is not None and relative in observed_test_modules else ("COLLECTION NOT RUN" if observed_test_modules is None else "NOT COLLECTED/FAILED"),
            "validation_method": "static AST/source and Docker COPY/.dockerignore audit; hosted image probe" if observed_test_scripts is not None else "static AST/source and Docker COPY/.dockerignore audit; hosted probe pending",
            "static_status": static_status,
            "status": "MISSING" if "MISSING" in {static_status, observed_status} else observed_status,
            "corrective_action": "none" if static_status == "PASS" else "add exact test-only COPY and .dockerignore allowlist entry",
        })
    for relative in sorted(set(test_source_files(repo)) - set(test_files)):
        static_status = "PASS" if build_context_includes(relative, ignore) and copied_path(relative, test_copies) else "MISSING"
        observed_status = ("UNVERIFIED" if observed_test_support is None else
                           "PASS" if relative in observed_test_support else "MISSING")
        rows.append({
            "test_module": relative, "batch": "shared test support",
            "required_internal_module_or_resource": "pytest package/helper source copied with the test roots",
            "authoritative_source_path": relative,
            "docker_build_context": "PASS" if build_context_includes(relative, ignore) else "MISSING",
            "test_image_copy_rule": "PASS" if copied_path(relative, test_copies) else "MISSING",
            "runtime_image_inclusion_required": "NO; test support only",
            "runtime_image_observed": "EXCLUDED",
            "test_image_observed": observed_status,
            "validation_method": "test-root COPY/.dockerignore audit plus hosted image file probe",
            "static_status": static_status,
            "status": "MISSING" if "MISSING" in {static_status, observed_status} else observed_status,
            "corrective_action": "none" if static_status == "PASS" else "add source to narrow test-stage COPY/context allowlist",
        })
    for relative in sorted(referenced):
        requiring_modules = sorted(module for module, paths in all_source_refs.items() if relative in paths)
        requiring_batches = sorted({batch_for(module) for module in requiring_modules if module in test_files})
        static_status = "PASS" if (repo / relative).is_file() and build_context_includes(relative, ignore) and (relative in runtime_scripts or copied_path(relative, test_copies)) else "MISSING"
        observed_status = ("UNVERIFIED" if observed_test_scripts is None else
                           "PASS" if relative in observed_test_scripts else "MISSING")
        rows.append({
            "test_module": ";".join(requiring_modules),
            "batch": ";".join(requiring_batches) if requiring_batches else "copied test source outside required A-I inventory",
            "required_internal_module_or_resource": relative,
            "authoritative_source_path": relative,
            "docker_build_context": "PASS" if (repo / relative).is_file() and build_context_includes(relative, ignore) else "MISSING",
            "test_image_copy_rule": "PASS" if copied_path(relative, test_copies) or copied_path(relative, runtime_copies) else "MISSING",
            "runtime_image_inclusion_required": "YES" if relative in runtime_scripts else "NO; test-only helper",
            "runtime_image_observed": "PASS" if relative in runtime_scripts else "EXCLUDED",
            "test_image_observed": "PASS" if observed_test_scripts is not None and relative in observed_test_scripts else ("NOT RUN" if observed_test_scripts is None else "FAIL"),
            "validation_method": "AST import/path reference plus exact Dockerfile COPY and .dockerignore rule",
            "static_status": static_status,
            "status": "MISSING" if "MISSING" in {static_status, observed_status} else observed_status,
            "corrective_action": "none" if static_status == "PASS" else "add exact test-only COPY and .dockerignore allowlist entry",
        })
    if evidence is not None:
        destination = evidence / "test_image_packaging_inventory.csv"
        with destination.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if any(row["status"] == "MISSING" for row in rows):
        raise VerificationError("Test image packaging inventory contains missing requirements")
    return rows


def test_image_packaging_probe_code(repo: Path, script_paths: set[str], source_files: list[str]) -> str:
    expected_files = sorted(script_paths | set(source_files))
    expected_hashes = {relative: hashlib.sha256((repo / relative).read_bytes()).hexdigest()
                       for relative in expected_files}
    expected = json.dumps(expected_hashes, sort_keys=True, separators=(",", ":"))
    return (
        "import hashlib,json,pathlib; root=pathlib.Path('/app'); "
        f"expected=json.loads({json.dumps(expected)}); "
        "missing=[p for p in expected if not (root/p).is_file()]; assert not missing,missing; "
        "actual={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in expected}; "
        "mismatch=[p for p in expected if expected[p]!=actual[p]]; assert not mismatch,mismatch; "
        "digest=hashlib.sha256(json.dumps(actual,sort_keys=True,separators=(',',':')).encode()).hexdigest(); "
        "print('TEST_IMAGE_PACKAGING='+json.dumps({'files':len(actual),'inventory_sha256':digest},sort_keys=True))"
    )


def verify_test_image_packaging(test_image: str, repo: Path, run_id: str, logs: Path,
                                guard: DiskGuard, deadline: float,
                                containers: set[str]) -> tuple[set[str], set[str], set[str], str]:
    """Check the actual test image contains every required test module and referenced script."""
    files = test_source_files(repo)
    required_tests = expected_test_files(repo)
    references = referenced_test_scripts(repo, files)
    script_paths = set().union(*references.values()) if references else set()
    # Runtime scripts are inherited into the test stage and remain part of its source contract.
    script_paths.update(path for path in RUNTIME_SCRIPT_FILES if (repo / path).is_file())
    container = f"inspectra-{run_id[:8]}-test-packaging"[:63]
    containers.add(container)
    command = ["docker", "run", "--name", container, "--label", f"{OWNER_LABEL}={run_id}",
               "--network", "none", "--entrypoint", "python", test_image, "-c",
               test_image_packaging_probe_code(repo, script_paths, files)]
    try:
        rc = run_guarded(command, name="test_image_packaging", log_dir=logs, guard=guard,
                         deadline=deadline, timeout_seconds=300,
                         before=lambda: guard.before_substantial("test image packaging probe"),
                         expected_output_substrings=("TEST_IMAGE_PACKAGING=",))
        log = (logs / "test_image_packaging.log").read_text(encoding="utf-8", errors="replace")
        if rc:
            raise VerificationError("Test image is missing required source modules; see packaging probe log")
        marker = next((line.partition("=")[2] for line in log.splitlines()
                       if line.startswith("TEST_IMAGE_PACKAGING=")), None)
        if marker is None:
            raise VerificationError("Test image packaging probe did not return its structured inventory")
        observed = json.loads(marker)
        expected_hashes = {relative: hashlib.sha256((repo / relative).read_bytes()).hexdigest()
                           for relative in sorted(script_paths | set(files))}
        expected_digest = hashlib.sha256(json.dumps(expected_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if observed != {"files": len(expected_hashes), "inventory_sha256": expected_digest}:
            raise VerificationError("Test image file hashes differ from the source/build-context contract")
        return set(script_paths), set(files), set(required_tests), expected_digest
    finally:
        cleanup_container(container, run_id)


def write_coverage_inventory(repo: Path, evidence: Path) -> tuple[list[tuple[str, list[str]]], set[str]]:
    files = expected_test_files(repo)
    assigned: dict[str, list[str]] = {}
    for path in files:
        assigned.setdefault(batch_for(path), []).append(path)
    required_batches = ["A_backend_configuration_and_security", "B_request_limits_and_image_safety",
        "C_detection_history_and_resource_apis", "D_portable_filesystem_and_publication",
        "E_dataset_import_and_validation", "F_training_worker_and_process_supervision",
        "G_training_lifecycle_model_registry_and_evaluation", "H_lightweight_anomaly_classification_and_core",
        "I_selected_production_artifact_contracts"]
    for name in required_batches:
        assigned.setdefault(name, [])
    covered = [path for paths in assigned.values() for path in paths]
    if len(covered) != len(set(covered)) or set(covered) != set(files):
        raise VerificationError("Regression batch inventory does not exactly cover required source files")
    with (evidence / "regression_coverage_inventory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_path", "batch", "status", "reason"])
        for path in files:
            writer.writerow([path, batch_for(path), "REQUIRED", "included in Linux hosted regression"])
        for path, why in EXCLUDED_FUTURE_GATES.items():
            writer.writerow([path, "", "SKIPPED", why])
        writer.writerow(["tests/unit/evaluation", "G_training_lifecycle_model_registry_and_evaluation", "AUTHORIZED ADDITION", "evaluation subtree added to the original required source paths"])
        for path in ("backend/tests", "tests/unit"):
            writer.writerow([path, "", "OUT OF SCOPE ROOT", "only the enumerated required roots/modules are included"])
    return [(name, assigned[name]) for name in required_batches], set(files)


def collect_nodes(test_image: str, name: str, paths: list[str], *, evidence: Path, logs: Path,
                  guard: DiskGuard, deadline: float, run_id: str, container_names: set[str]) -> set[str]:
    container = f"inspectra-{run_id[:8]}-{name.lower()}"[:63]
    container_names.add(container)
    command = ["docker", "run", "--name", container, "--label", f"{OWNER_LABEL}={run_id}",
        "--network", "none", "--entrypoint", "python", test_image, "-m", "pytest", "--collect-only", "-q", *paths]
    rc = run_guarded(command, name=f"collect_{name}", log_dir=logs, guard=guard, deadline=deadline,
                     timeout_seconds=900, before=lambda: guard.before_substantial(f"collect_{name}"))
    try:
        log = (logs / f"collect_{name}.log").read_text(encoding="utf-8", errors="replace")
        nodes = {line.strip() for line in log.splitlines() if "::" in line and not line.startswith("=")}
        if rc or not nodes:
            raise VerificationError(f"Collection failed or returned no node IDs for {name}; see log")
        return nodes
    finally:
        cleanup_container(container, run_id)


def docker_run_test(name: str, paths: list[str], *, test_root: Path, evidence: Path, logs: Path,
                    guard: DiskGuard, deadline: float, run_id: str, containers: set[str],
                    expected_nodes: set[str]) -> dict[str, object]:
    fixture = test_root / name
    fixture.mkdir(mode=0o700)
    plugin_dir, output_dir = prepare_plugin_fixture(
        fixture, "inspectra_ci_event_ledger", pytest_event_ledger_plugin_source())
    container = f"inspectra-{run_id[:8]}-{name.lower()}"[:63]
    containers.add(container)
    junit_name = f"{name}.xml"
    cmd = ["docker", "run", "--init", "--name", container, "--label", f"{OWNER_LABEL}={run_id}",
        "--network", "none", *plugin_mount_arguments(plugin_dir, output_dir),
        "-e", "TMPDIR=/tmp/inspectra-ci-output", "-e", f"PYTHONPATH={TEST_CONTAINER_PYTHONPATH}",
        "-e", f"INSPECTRA_CI_LEDGER_PATH=/tmp/inspectra-ci-output/{name}.pytest_events.json",
        "--entrypoint", "python", TEST_IMAGE, "-m", "pytest", "-p", "inspectra_ci_event_ledger",
        *PYTEST_OPTIONS, f"--junitxml=/tmp/inspectra-ci-output/{junit_name}", *paths]
    started = time.monotonic()
    try:
        rc = run_guarded(cmd, name=name, log_dir=logs, guard=guard, deadline=deadline,
            timeout_seconds=45 * 60, before=lambda: guard.before_substantial(name))
    except BaseException:
        # Keep only partial JUnit evidence; never upload the synthetic fixture directory.
        copied = docker_call(["cp", f"{container}:/tmp/inspectra-ci-output/{junit_name}",
                              str(evidence / f"{name}.partial.xml")], timeout=20)
        if copied.returncode:
            (evidence / f"{name}.junit_preservation.txt").write_text(copied.stdout[-1000:], encoding="utf-8")
        ledger_copy = docker_call(["cp", f"{container}:/tmp/inspectra-ci-output/{name}.pytest_events.json",
                                   str(evidence / f"{name}.partial.pytest_events.json")], timeout=20)
        if ledger_copy.returncode:
            (evidence / f"{name}.ledger_preservation.txt").write_text(
                ledger_copy.stdout[-1000:], encoding="utf-8"
            )
        raise
    record_container_metrics(container, evidence)
    result: dict[str, object] = {"name": name, "exit_code": rc,
                                  "duration_seconds": round(time.monotonic() - started, 2), "status": "PASSED" if rc == 0 else "FAILED"}
    try:
        report = output_dir / junit_name
        if report.exists():
            destination = evidence / junit_name
            shutil.copy2(report, destination)
            result.update(parse_junit(destination, enforce_skip_policy=False, require_passes=False))
            result["junit"] = destination.name
            result["status"] = "PASSED" if rc == 0 else "FAILED"
        else:
            result["status"] = "FAILED"
            raise VerificationError(f"Missing JUnit report for {name}; command exit={rc}")
        event_file = output_dir / f"{name}.pytest_events.json"
        if event_file.is_file():
            shutil.copy2(event_file, evidence / event_file.name)
        reconciliation = reconcile_pytest_batch(
            expected_nodes, destination, event_file, exit_code=rc
        )
        (evidence / f"{name}.accounting.json").write_text(
            json.dumps(reconciliation, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        outcomes = reconciliation["parent_outcomes"]
        (evidence / f"{name}.node_outcomes.json").write_text(
            json.dumps(outcomes, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        result["reported_node_count"] = len(outcomes)
        result["reported_node_ids"] = sorted(outcomes)
        result["accounting_status"] = reconciliation["status"]
        result["accounting_errors"] = reconciliation["errors"]
        result["direct_testcases"] = reconciliation["direct_testcases"]
        result["aggregate_extra_tests"] = reconciliation["aggregate_extra_tests"]
        result["parent_outcomes"] = outcomes
        result["unapproved_skip_node_ids"] = reconciliation["unapproved_skip_node_ids"]
        # run_guarded streams stdout/stderr into this task-owned log; use the
        # captured command output for summary parsing without losing raw evidence.
        output = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        result["failed_node_ids"] = parse_failed_node_ids(output)
        if rc != 0 or reconciliation["status"] != "PASSED":
            result["status"] = "FAILED"
    finally:
        cleanup_container(container, run_id)
        fixture_cleanup(test_root, fixture)
    return result


def run_container_plugin_smoke(*, test_root: Path, evidence: Path, logs: Path, guard: DiskGuard,
                               deadline: float, run_id: str, containers: set[str]) -> dict[str, object]:
    """Exercise the real non-root test image's read-only plugin and writable evidence mounts."""
    name = "container_plugin_integration_smoke"
    fixture = test_root / name
    fixture.mkdir(mode=0o700)
    plugin_source = pytest_event_ledger_plugin_source()
    plugin_dir, output_dir = prepare_plugin_fixture(fixture, "inspectra_ci_event_ledger", plugin_source)
    smoke_test = plugin_dir / "test_plugin_mount_smoke.py"
    smoke_test.write_text(r'''import importlib.util, json, os, stat, sys
from pathlib import Path
import mvtec_system

def test_nonroot_plugin_and_evidence_mount_contract():
    spec = importlib.util.find_spec("inspectra_ci_event_ledger")
    assert os.getuid() == 10001
    assert os.getgid() == 10001
    assert spec and spec.origin and spec.origin.startswith("/opt/inspectra-ci-plugin/")
    assert str(Path(mvtec_system.__file__).resolve()).startswith("/app/src/mvtec_system/")
    plugin = Path(spec.origin)
    plugin_dir = plugin.parent
    output = Path("/tmp/inspectra-ci-output")
    assert stat.S_IMODE(plugin_dir.stat().st_mode) & 0o055 == 0o055
    assert stat.S_IMODE(plugin.stat().st_mode) & 0o044 == 0o044
    assert not os.access(plugin, os.W_OK), "plugin source mount must be read-only"
    receipt = {
        "uid": os.getuid(), "gid": os.getgid(), "plugin_origin": str(plugin),
        "application_module_origin": str(Path(mvtec_system.__file__).resolve()),
        "plugin_dir_mode": oct(stat.S_IMODE(plugin_dir.stat().st_mode)),
        "plugin_file_mode": oct(stat.S_IMODE(plugin.stat().st_mode)),
        "output_dir_mode": oct(stat.S_IMODE(output.stat().st_mode)),
        "python_path": [item for item in sys.path if item.startswith(("/opt/inspectra-ci-plugin", "/app"))],
        "evidence_mount": str(output),
    }
    Path(os.environ["INSPECTRA_CI_SMOKE_RECEIPT"]).write_text(json.dumps(receipt), encoding="utf-8")
''', encoding="utf-8")
    if os.name == "posix":
        smoke_test.chmod(0o644)
    container = f"inspectra-{run_id[:8]}-plugin-smoke"[:63]
    containers.add(container)
    ledger_path = output_dir / "smoke.pytest_events.json"
    junit_path = output_dir / "smoke.junit.xml"
    receipt_path = output_dir / "smoke.container.json"
    command = ["docker", "run", "--init", "--name", container, "--label", f"{OWNER_LABEL}={run_id}",
        "--network", "none", *plugin_mount_arguments(plugin_dir, output_dir),
        "-e", "TMPDIR=/tmp/inspectra-ci-output", "-e", f"PYTHONPATH={TEST_CONTAINER_PYTHONPATH}",
        "-e", f"INSPECTRA_CI_LEDGER_PATH=/tmp/inspectra-ci-output/{ledger_path.name}",
        "-e", "INSPECTRA_CI_SMOKE_RECEIPT=/tmp/inspectra-ci-output/smoke.container.json",
        "--entrypoint", "python", TEST_IMAGE, "-m", "pytest", "-p", "inspectra_ci_event_ledger",
        "-vv", "--tb=short", "-p", "no:cacheprovider", "--rootdir=/opt/inspectra-ci-plugin",
        f"--junitxml=/tmp/inspectra-ci-output/{junit_path.name}",
        "/opt/inspectra-ci-plugin/test_plugin_mount_smoke.py"]
    try:
        rc = run_guarded(command, name=name, log_dir=logs, guard=guard, deadline=deadline,
                         timeout_seconds=120, before=lambda: guard.before_substantial(name, reserve_bytes=256 * 1024**2))
        record_container_metrics(container, evidence)
        if rc != 0:
            raise VerificationError(f"Container plugin smoke exited {rc}; see {name}.log")
        for path in (ledger_path, junit_path, receipt_path):
            if not path.is_file():
                raise VerificationError(f"Container plugin smoke did not create host-readable evidence: {path.name}")
            if not os.access(path, os.R_OK):
                raise VerificationError(f"Host cannot read container smoke evidence: {path.name}")
        junit_result = parse_junit(junit_path)
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        expected_node = "test_plugin_mount_smoke.py::test_nonroot_plugin_and_evidence_mount_contract"
        if (junit_result["tests"] != 1 or junit_result["passed"] != 1
                or ledger.get("selected_node_ids") != [expected_node]
                or not any(item.get("nodeid") == expected_node and item.get("when") == "call"
                           and item.get("outcome") == "passed" for item in ledger.get("reports", []))
                or receipt.get("uid") != 10001 or receipt.get("gid") != 10001):
            raise VerificationError("Container plugin smoke evidence failed identity/event/JUnit assertions")
        shutil.copy2(ledger_path, evidence / "container_plugin_smoke.events.json")
        shutil.copy2(junit_path, evidence / "container_plugin_smoke.junit.xml")
        (evidence / "container_plugin_smoke.json").write_text(json.dumps({
            "status": "PASSED", "pytest": junit_result, "container": receipt,
            "plugin_mount": "read-only /opt/inspectra-ci-plugin",
            "evidence_mount": "writable /tmp/inspectra-ci-output",
            "node_is_application_coverage": False}, indent=2), encoding="utf-8")
        return {"name": name, "status": "PASSED", "exit_code": rc, "tests": 1,
                "junit": "container_plugin_smoke.junit.xml", "ledger": "container_plugin_smoke.events.json"}
    finally:
        try:
            cleanup_container(container, run_id)
        finally:
            containers.discard(container)
            fixture_cleanup(test_root, fixture)


def verify_test_dependency_imports(test_image: str, run_id: str, logs: Path, guard: DiskGuard,
                                  deadline: float, containers: set[str]) -> dict[str, object]:
    """Fail before pytest collection if any direct locked test dependency is absent."""
    name = "test_dependency_imports"
    container = f"inspectra-{run_id[:8]}-{name}"
    containers.add(container)
    cmd = ["docker", "run", "--name", container, "--label", f"{OWNER_LABEL}={run_id}",
           "--network", "none", "--entrypoint", "python", test_image,
           "-c", test_dependency_import_probe_code()]
    try:
        rc = run_guarded(cmd, name=name, log_dir=logs, guard=guard, deadline=deadline,
                         timeout_seconds=300, before=lambda: guard.before_substantial(name))
        if rc != 0:
            raise VerificationError("One or more locked test-only dependencies failed their import/version probe")
        return {"name": name, "exit_code": rc, "status": "PASSED"}
    finally:
        cleanup_container(container, run_id)


def verify_runtime(runtime: str, run_id: str, logs: Path, guard: DiskGuard, deadline: float,
                   containers: set[str]) -> list[dict[str, object]]:
    # Positive checks use only synthetic credentials; output is explicitly redaction-checked.
    cfg_env = protected_cloud_probe_environment()
    cfg = docker_environment_args(cfg_env)
    without_token = {key: value for key, value in cfg_env.items() if key != "INSPECTRA_ADMIN_TOKEN"}
    bad_cors = {**cfg_env, "CORS_ORIGINS": "https://other.example"}
    cfg_without_token = docker_environment_args(without_token)
    cfg_bad_cors = docker_environment_args(bad_cors)
    commands = [
        ("runtime_version_imports", [], ["--version"], False, None),
        ("runtime_python_ai_imports", cfg, ["-c", "import sys,torch,torchvision,numpy,sklearn,cv2,fastapi,uvicorn,pymongo,jwt,cryptography; from torchvision.ops import nms; assert sys.version_info[:3]==(3,13,15); assert torch.__version__=='2.14.0+cpu'; assert torchvision.__version__=='0.29.0+cpu'; assert not torch.cuda.is_available(); assert nms(torch.tensor([[0.,0.,1.,1.],[0.,0.,1.,1.]]),torch.tensor([.9,.8]),.5).tolist()==[0]; import backend.main,model.inference,mvtec_system.training_worker,mvtec_system.training_orchestrator; print('imports and CPU NMS passed')"], False, None),
        ("runtime_pip_check", [], ["-m", "pip", "check"], False, None),
        ("runtime_uid_writable_paths", [], ["-c", "import os,pathlib; assert os.getuid()==10001; paths=['/var/lib/inspectra/predictions','/var/lib/inspectra/management','/var/cache/inspectra/dinov2','/var/tmp/inspectra']; [(lambda p:(p.mkdir(parents=True,exist_ok=True),(p/'.ci-write-check').write_text('ok'),(p/'.ci-write-check').unlink()))(pathlib.Path(x)) for x in paths]; print('uid and writable paths passed')"], False, None),
        ("runtime_configuration_positive", cfg, ["-c", protected_cloud_configuration_probe_code()], False, None),
        ("runtime_configuration_negative_missing_token", cfg_without_token, ["-c", "from backend.config import build_settings; build_settings()"], True,
         "ConfigurationError: Enabled training management requires INSPECTRA_ADMIN_TOKEN."),
        ("runtime_configuration_negative_bad_cors", cfg_bad_cors, ["-c", "from backend.config import build_settings; build_settings()"], True,
         "ConfigurationError: protected_cloud requires CORS_ORIGINS to exactly match INSPECTRA_ALLOWED_BROWSER_ORIGINS."),
    ]
    results = []
    for name, docker_options, python_args, expect_failure, expected_error in commands:
        container = f"inspectra-{run_id[:8]}-{name}"[:63]
        containers.add(container)
        cmd = ["docker", "run", "--name", container, "--label", f"{OWNER_LABEL}={run_id}", "--network", "none",
               *docker_options, "--entrypoint", "python", RUNTIME_IMAGE, *python_args]
        rc = run_guarded(cmd, name=name, log_dir=logs, guard=guard, deadline=deadline, timeout_seconds=300,
                         before=lambda: guard.before_substantial(name),
                         expected_exit_codes=(1,) if expect_failure else (0,),
                         expected_output_substrings=(expected_error,) if expected_error else ())
        record_container_metrics(container, logs.parent)
        cleanup_container(container, run_id)
        log = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        if expect_failure:
            if rc != 1 or expected_error not in log or SYNTHETIC_ADMIN_TOKEN in log:
                raise VerificationError(f"Protected-cloud fail-closed check failed: {name}")
        elif rc != 0:
            raise VerificationError(f"Runtime verification failed: {name}")
        if SYNTHETIC_ADMIN_TOKEN in log:
            raise VerificationError("Synthetic token appeared in diagnostic output")
        results.append({"name": name, "exit_code": rc, "status": "PASSED"})
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    evidence = args.evidence.resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    logs = evidence / "logs"
    logs.mkdir(exist_ok=True)
    planned = ["runner_preflight", "lock_hash_verification", "build_runtime", "build_test",
        "image_metadata_and_worker_check", "runtime_version_imports", "runtime_python_ai_imports",
        "runtime_pip_check", "runtime_uid_writable_paths", "runtime_configuration_positive",
        "runtime_configuration_negative_missing_token", "runtime_configuration_negative_bad_cors",
        "runtime_image_content_security", "test_image_packaging", "test_dependency_imports",
        "container_plugin_integration_smoke", "buildkit_cleanup"]
    batch_names = ["A_backend_configuration_and_security", "B_request_limits_and_image_safety",
        "C_detection_history_and_resource_apis", "D_portable_filesystem_and_publication",
        "E_dataset_import_and_validation", "F_training_worker_and_process_supervision",
        "G_training_lifecycle_model_registry_and_evaluation", "H_lightweight_anomaly_classification_and_core",
        "I_selected_production_artifact_contracts"]
    with (evidence / "operation_ledger.csv").open("w", newline="", encoding="utf-8") as ledger:
        writer = csv.writer(ledger)
        writer.writerow(["operation", "status", "exit_code", "elapsed_seconds", "log", "command_json_redacted", "detail"])
        writer.writerows([[name, "NOT RUN", "", "", "", "", "planned status recorded before execution"]
                          for name in [*planned, *(f"collect_{n}" for n in batch_names), *batch_names, "finalization"]])
    run_id = os.getenv("GITHUB_RUN_ID", str(uuid.uuid4())) + "-" + uuid.uuid4().hex[:8]
    deadline = time.monotonic() + JOB_BUDGET_SECONDS
    guard: DiskGuard | None = None
    docker_root = "/var/lib/docker"
    results: list[dict[str, object]] = []
    status = "NOT RUN"
    error = None
    containers: set[str] = set()
    builder = f"inspectra-task2-1-{run_id[:12]}"
    builder_attempted = False
    test_root = Path(os.getenv("RUNNER_TEMP", "/tmp")) / f"inspectra-task2-1-fixtures-{run_id[:8]}"
    context: Path | None = None
    def controlled_signal(signum: int, _frame: object) -> None:
        raise VerificationError(f"Received signal {signum}; cancelling task-owned work", "CANCELLED")
    signal.signal(signal.SIGTERM, controlled_signal)
    signal.signal(signal.SIGINT, controlled_signal)
    try:
        docker_root = write_runner_receipt(evidence)
        ledger_event(evidence, "runner_preflight", "PASSED", detail=f"Docker root: {docker_root}")
        guard = DiskGuard(evidence, docker_root)
        if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
            raise VerificationError(f"Expected Linux amd64 runner, got {platform.system()} {platform.machine()}")
        if guard.sample("preflight") < INITIAL_FREE_BYTES:
            raise VerificationError("Insufficient initial disk: 8 GiB free required", "STORAGE BLOCKED")
        repo = Path.cwd()
        verify_locks(repo, evidence)
        ledger_event(evidence, "lock_hash_verification", "PASSED", log="lock_hashes.json")
        audit_test_image_packaging(repo, evidence)
        identity_files = [".dockerignore", "deployment/Dockerfile.backend", *EXPECTED_LOCKS,
            "deployment/requirements.backend.in", "deployment/requirements.backend-test.in", "backend/security/access.py",
            ".github/workflows/verify-task2-1.yml", ".github/scripts/verify_task2_1_hosted.py",
            ".github/scripts/test_verify_task2_1_hosted.py"]
        (evidence / "source_identity.json").write_text(json.dumps({
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
            "branch": os.getenv("GITHUB_REF_NAME", "unknown"),
            "file_sha256": {p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in identity_files}}, indent=2), encoding="utf-8")

        guard.before_substantial("context preparation", reserve_bytes=512 * 1024**2)
        context = Path(os.getenv("RUNNER_TEMP", "/tmp")) / f"inspectra-task2-1-context-{run_id[:8]}"
        if context.exists() or context.is_symlink():
            raise VerificationError("Task-unique build context already exists; refusing to reuse it")
        context.mkdir(mode=0o700)
        # Narrow allowlist from the Dockerfile's COPY graph; reject symlinks and owner payloads.
        allow_dirs = ["backend", "src/mvtec_system", "model/inference"]
        allowed_files = {".dockerignore", "backend/__init__.py", "backend/config.py", "backend/dependencies.py", "backend/main.py",
            "deployment/Dockerfile.backend", *EXPECTED_LOCKS, "deployment/requirements.backend.in", "deployment/requirements.backend-test.in",
            "scripts/run_training_worker.py", "scripts/build_patchcore_localization_artifacts.py",
            *EXISTING_TEST_SCRIPT_FILES, *TEST_ONLY_SCRIPT_FILES}
        source_files = set(allowed_files)
        # Add only source and test material explicitly copied by the Dockerfile.
        for rel in [*allow_dirs, "backend/tests", "tests/unit"]:
            directory = repo / rel
            if directory.exists():
                source_files.update(p.relative_to(repo).as_posix() for p in directory.rglob("*")
                                    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
        forbidden_suffixes = {".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".npy", ".npz", ".pkl", ".pickle", ".sqlite", ".sqlite3", ".db", ".pem", ".key", ".p12", ".pfx", ".jpg", ".jpeg", ".png", ".zip"}
        manifest = []
        for rel in sorted(source_files):
            source = repo / rel
            if not source.is_file():
                raise VerificationError(f"Docker COPY input missing from source allowlist: {rel}")
            if (source.is_symlink() or source.suffix.lower() in forbidden_suffixes
                    or source.name == ".env" or source.name.startswith(".env.")
                    or any(part in {".git", ".aws", ".ssh", "__pycache__", ".pytest_cache"} for part in source.parts)):
                raise VerificationError(f"Prohibited/symlink file in effective build input: {rel}")
            target = context / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            manifest.append((rel, target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest()))
        (evidence / "build_context_manifest.csv").write_text("path,size_bytes,sha256\n" + "".join(f'"{p}",{n},{h}\n' for p,n,h in manifest), encoding="utf-8")
        (evidence / "build_context_summary.json").write_text(json.dumps({"file_count": len(manifest), "bytes": sum(x[1] for x in manifest),
            "sha256": hashlib.sha256("".join(f"{p}:{h}\n" for p,_,h in manifest).encode()).hexdigest()}, indent=2), encoding="utf-8")

        existing_builder = docker_call(["buildx", "inspect", builder], timeout=15)
        (evidence / "buildx_builder_preflight.txt").write_text(existing_builder.stdout, encoding="utf-8")
        if existing_builder.returncode == 0:
            raise VerificationError("Unique task BuildKit builder name already exists; refusing to remove a pre-existing builder")
        if not _builder_not_found(existing_builder):
            raise VerificationError(f"Could not verify unique task BuildKit builder absence: {existing_builder.stdout[-1000:]}")
        builder_attempted = True
        create = docker_call(["buildx", "create", "--name", builder, "--driver", "docker-container", "--use"], timeout=60)
        (evidence / "buildx_builder_create.txt").write_text(create.stdout, encoding="utf-8")
        if create.returncode: raise VerificationError("Could not create task-scoped BuildKit builder")
        for name, tag, target in [("build_runtime", RUNTIME_IMAGE, "runtime"), ("build_test", TEST_IMAGE, "test")]:
            guard.before_substantial(name, reserve_bytes=4 * 1024**3 if name == "build_runtime" else 2 * 1024**3)
            command = ["docker", "buildx", "build", "--builder", builder, "--progress=plain", "--platform", "linux/amd64",
                "--target", target, "--load", "-t", tag, "-f", "deployment/Dockerfile.backend", "."]
            rc = run_guarded(command, name=name, log_dir=logs, guard=guard, deadline=deadline,
                             timeout_seconds=5400, cwd=context)
            results.append({"name": name, "exit_code": rc, "status": "PASSED" if rc == 0 else "FAILED"})
            if rc: raise VerificationError(f"Image build failed: {name}")
        inspect = subprocess.run(["docker", "image", "inspect", RUNTIME_IMAGE, TEST_IMAGE], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        (evidence / "image_metadata.txt").write_text(inspect.stdout, encoding="utf-8")
        if inspect.returncode: raise VerificationError("Could not inspect built image metadata")
        ledger_event(evidence, "image_metadata_and_worker_check", "PASSED", log="image_metadata.txt")
        metadata = json.loads(inspect.stdout)
        for image in metadata:
            if image.get("Os") != "linux" or image.get("Architecture") != "amd64" or image.get("Config", {}).get("User") != "10001:10001":
                raise VerificationError(f"Unexpected platform/non-root image metadata: {image.get('RepoTags')}")
        runtime = next(item for item in metadata if RUNTIME_IMAGE in item.get("RepoTags", []))
        expected_entry = ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
        if runtime.get("Config", {}).get("Entrypoint") != expected_entry: raise VerificationError("Expected one-worker backend entrypoint not found")
        (evidence / "image_history_runtime.txt").write_text(subprocess.check_output(["docker", "history", "--no-trunc", RUNTIME_IMAGE], text=True, timeout=30), encoding="utf-8")
        (evidence / "docker_storage_after_build.txt").write_text(subprocess.check_output(["docker", "system", "df", "-v"], text=True, timeout=30), encoding="utf-8")
        runtime_commands = verify_runtime(RUNTIME_IMAGE, run_id, logs, guard, deadline, containers)
        results.extend(runtime_commands)
        # Runtime filesystem and package inspection: no image tar export and no large listings.
        security_code = runtime_image_security_probe_code(repo)
        secname = f"inspectra-{run_id[:8]}-runtime-security"; containers.add(secname)
        rc = run_guarded(["docker", "run", "--name", secname, "--label", f"{OWNER_LABEL}={run_id}", "--network", "none", "--entrypoint", "python", RUNTIME_IMAGE, "-c", security_code],
            name="runtime_image_content_security", log_dir=logs, guard=guard, deadline=deadline, timeout_seconds=300)
        cleanup_container(secname, run_id)
        if rc: raise VerificationError("Runtime image content/package security scan failed")
        results.append({"name": "runtime_image_content_security", "exit_code": 0, "status": "PASSED"})

        observed_test_scripts, observed_test_support, _, image_inventory_digest = verify_test_image_packaging(
            TEST_IMAGE, repo, run_id, logs, guard, deadline, containers)
        rows = audit_test_image_packaging(repo, evidence, observed_test_scripts=observed_test_scripts,
                                          observed_test_support=observed_test_support)
        (evidence / "test_image_packaging_observed.json").write_text(json.dumps({
            "test_image": TEST_IMAGE,
            "test_image_script_count": len(observed_test_scripts),
            "test_image_required_test_module_count": len(expected_test_files(repo)),
            "test_image_all_test_source_count": len(observed_test_support),
            "test_image_source_inventory_sha256": image_inventory_digest,
            "runtime_image_script_boundary": sorted(RUNTIME_SCRIPT_FILES),
            "test_only_scripts_excluded_from_runtime_verified": True,
            "static_requirement_count": len(rows),
            "status": "PASSED"}, indent=2), encoding="utf-8")
        results.append({"name": "test_image_packaging", "exit_code": 0, "status": "PASSED"})

        test_dependency_result = verify_test_dependency_imports(TEST_IMAGE, run_id, logs, guard, deadline, containers)
        results.append(test_dependency_result)

        batches, reference_paths = write_coverage_inventory(repo, evidence)
        test_root.mkdir(mode=0o700)
        test_root.chmod(0o700)
        smoke_result = run_container_plugin_smoke(test_root=test_root, evidence=evidence, logs=logs,
            guard=guard, deadline=deadline, run_id=run_id, containers=containers)
        results.append(smoke_result)
        ledger_event(evidence, "container_plugin_integration_smoke", "PASSED",
                     exit_code=smoke_result["exit_code"], log="container_plugin_smoke.junit.xml",
                     detail="Non-root UID/GID, read-only plugin import, pytest event ledger, JUnit and host readability verified")
        # Host pytest collection in the same test image validates concrete nodes per required batch.
        collected: set[str] = set()
        batch_nodes: dict[str, set[str]] = {}
        for batch_name, paths in batches:
            nodes = collect_nodes(TEST_IMAGE, batch_name, paths, evidence=evidence, logs=logs, guard=guard,
                                  deadline=deadline, run_id=run_id, container_names=containers)
            batch_nodes[batch_name] = nodes
            collected.update(nodes)
        # Collection's node IDs are also the denominator; each batch must execute exactly that set.
        coverage_nodes = set(collected)
        if not coverage_nodes: raise VerificationError("No pytest nodes collected")
        node_files = {node.split("::", 1)[0] for node in coverage_nodes}
        if node_files != reference_paths:
            raise VerificationError(f"Collected node file coverage mismatch: missing={sorted(reference_paths-node_files)} extra={sorted(node_files-reference_paths)}")
        if len(collected) != sum(len(nodes) for nodes in batch_nodes.values()):
            raise VerificationError("Overlapping pytest node IDs occur between regression batches")
        audit_test_image_packaging(repo, evidence, observed_test_scripts=observed_test_scripts,
                                   observed_test_modules=node_files,
                                   observed_test_support=observed_test_support)
        (evidence / "collected_node_ids.txt").write_text("\n".join(sorted(coverage_nodes)) + "\n", encoding="utf-8")
        all_batch_paths = [p for _, ps in batches for p in ps]
        if len(all_batch_paths) != len(set(all_batch_paths)) or set(all_batch_paths) != set(reference_paths):
            raise VerificationError("Batch file coverage mismatch or overlap")
        (evidence / "skip_policy.txt").write_text("\n".join(SKIP_POLICY) + "\n", encoding="utf-8")
        for batch_name, paths in batches:
            if not paths:
                results.append({"name": batch_name, "status": "NOT RUN", "reason": "required batch has no in-scope source tests"})
                continue
            ledger_event(evidence, batch_name, "RUNNING", log=f"logs/{batch_name}.log", detail="batch started")
            try:
                expected_for_batch = batch_nodes[batch_name]
                item = docker_run_test(batch_name, paths, test_root=test_root, evidence=evidence, logs=logs,
                                       guard=guard, deadline=deadline, run_id=run_id, containers=containers,
                                       expected_nodes=expected_for_batch)
                reported = set(item.get("reported_node_ids", []))
                if reported != expected_for_batch:
                    item["status"] = "FAILED"
                    item["node_coverage_error"] = f"reported={len(reported)} collected={len(expected_for_batch)} missing={sorted(expected_for_batch-reported)[:15]} unexpected={sorted(reported-expected_for_batch)[:15]}"
            except Exception as batch_exc:
                item = {"name": batch_name, "status": getattr(batch_exc, "status", "FAILED"),
                        "error": f"{type(batch_exc).__name__}: {batch_exc}", "junit": "missing or invalid"}
                if item["status"] in {"TIMEOUT", "STORAGE BLOCKED", "CANCELLED"}:
                    results.append(item)
                    ledger_event(evidence, batch_name, str(item["status"]), log=f"logs/{batch_name}.log", detail=item["error"])
                    raise
            results.append(item)
            ledger_event(evidence, batch_name, str(item["status"]), exit_code=item.get("exit_code", ""),
                         elapsed=item.get("duration_seconds", ""), log=f"logs/{batch_name}.log",
                         detail=f"JUnit={item.get('junit', 'missing')}; counts={item.get('tests', 'unknown')}")
            # Continue independent batches after failure for complete acceptance accounting.

        if any(item.get("status") != "PASSED" for item in results):
            raise VerificationError("One or more required build/runtime/regression checks did not pass")
        status = "PASSED"
    except BaseException as exc:
        status = exc.status if isinstance(exc, VerificationError) else "CANCELLED" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "FAILED"
        error = f"{type(exc).__name__}: {exc}"
        print(f"VERIFICATION {status}: {error}", file=sys.stderr, flush=True)
    finally:
        # Preserve remaining container logs before bounded cleanup; only exact run-id labelled containers.
        for container in sorted(containers):
            try:
                cleanup_container(container, run_id)
            except Exception as cleanup_exc:
                (evidence / f"container_cleanup_{container}.txt").write_text(str(cleanup_exc), encoding="utf-8")
                status = "FAILED"
        try:
            # One task-scoped cleanup attempt, including partial builder initialization.
            cleanup = cleanup_buildx_builder(builder, attempted=builder_attempted)
            (evidence / "buildkit_cleanup.json").write_text(json.dumps(cleanup, indent=2), encoding="utf-8")
            (evidence / "buildkit_cleanup.txt").write_text(
                f"{cleanup['status']}; builder absent verified by inspect-after: {cleanup['inspect_after']}\n",
                encoding="utf-8")
            results.append({"name": "buildkit_cleanup", "status": "PASSED",
                            "detail": str(cleanup["status"]), "exit_code": cleanup["remove_exit_code"]})
            if cleanup["status"] == "ABSENT_AFTER_REMOVE_ERROR":
                # The resource is verified absent; retain the nonzero rm code for audit.
                ledger_event(evidence, "buildkit_cleanup", "PASSED", exit_code=cleanup["remove_exit_code"],
                             log="buildkit_cleanup.json", detail="remove returned nonzero, but post-inspect verified absence")
            else:
                ledger_event(evidence, "buildkit_cleanup", "PASSED", exit_code=cleanup["remove_exit_code"] or "",
                             log="buildkit_cleanup.json", detail=str(cleanup["status"]))
        except Exception as cleanup_exc:
            (evidence / "buildkit_cleanup_exception.txt").write_text(str(cleanup_exc), encoding="utf-8")
            ledger_event(evidence, "buildkit_cleanup", "FAILED", log="buildkit_cleanup_exception.txt",
                         detail=f"{type(cleanup_exc).__name__}: {cleanup_exc}")
            status = "FAILED"
        try:
            if test_root.exists():
                # It is host-owned even if batch cleanup failed; validate the exact known root first.
                if test_root.parent.resolve() == Path(os.getenv("RUNNER_TEMP", "/tmp")).resolve():
                    subprocess.run(["sudo", "-n", "chown", "-R", f"{os.getuid()}:{os.getgid()}", str(test_root)],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30, check=False)
                    shutil.rmtree(test_root)
        except Exception as cleanup_exc:
            (evidence / "fixture_cleanup_exception.txt").write_text(str(cleanup_exc), encoding="utf-8")
            status = "FAILED"
        try:
            if context is not None and context.exists():
                expected_parent = Path(os.getenv("RUNNER_TEMP", "/tmp")).resolve()
                resolved_context = context.resolve(strict=True)
                if resolved_context.parent != expected_parent or not context.name.startswith("inspectra-task2-1-context-"):
                    raise VerificationError("Refusing to remove context outside the task-owned RUNNER_TEMP path")
                shutil.rmtree(resolved_context)
        except Exception as cleanup_exc:
            (evidence / "context_cleanup_exception.txt").write_text(str(cleanup_exc), encoding="utf-8")
            status = "FAILED"
        try:
            if guard is None:
                guard = DiskGuard(evidence, docker_root)
            final_free = guard.sample("final")
        except Exception as disk_exc:
            final_free = None
            (evidence / "final_disk_sample_error.txt").write_text(str(disk_exc), encoding="utf-8")
        # Final evidence writing is deliberately independent of successful sampling/cleanup.
        try:
            (evidence / "test_result_matrix.csv").write_text("batch_or_check,status,exit_code,duration_seconds,tests,passed,failures,errors,skipped,junit,failed_node_ids\n" + "".join(
                ",".join(json.dumps(item.get(key, "")) for key in ("name","status","exit_code","duration_seconds","tests","passed","failures","errors","skipped","junit","failed_node_ids")) + "\n" for item in results), encoding="utf-8")
            summary = {"status": status, "error": error, "elapsed_seconds": round(time.monotonic() - (deadline - JOB_BUDGET_SECONDS), 2),
                "initial_free_bytes": getattr(guard, "initial", None), "minimum_free_bytes": getattr(guard, "minimum", None),
                "final_free_bytes": final_free, "commands": results, "skip_policy": SKIP_POLICY}
            (evidence / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            ledger_event(evidence, "finalization", status, elapsed=summary["elapsed_seconds"],
                         log="verification_summary.json", detail=error or "summary and operation evidence finalized")
        except Exception as final_exc:
            # The job remains non-passing if evidence cannot be finalized.
            print(f"EVIDENCE FINALIZATION ERROR: {final_exc}", file=sys.stderr, flush=True)
            status = "FAILED"
    return 0 if status == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
