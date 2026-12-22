"""Run the reviewed synthetic test inventory and reject unreviewed skips."""
from __future__ import annotations
import faulthandler
import sys
import os
import shutil
import tempfile
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

FIXTURE_HEADROOM_BYTES = 512 * 1024**2
TEST_TIMEOUT_SECONDS = 360


def _timeout_test(nodeid: str) -> None:
    print(f"Focused test exceeded {TEST_TIMEOUT_SECONDS}s: {nodeid}", file=sys.stderr, flush=True)
    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
    os._exit(124)


class ParentNodeLedger:
    """Track collected parent pytest items separately from runtime subtests."""

    def __init__(self) -> None:
        self.collected_nodeids: list[str] = []
        self.call_nodeids: set[str] = set()
        self._watchdog: threading.Timer | None = None

    def pytest_runtest_logstart(self, nodeid, location) -> None:
        print(f"START {nodeid}", flush=True)
        self._watchdog = threading.Timer(TEST_TIMEOUT_SECONDS, _timeout_test, args=(nodeid,))
        self._watchdog.daemon = True
        self._watchdog.start()

    def pytest_runtest_logfinish(self, nodeid, location) -> None:
        if self._watchdog is not None:
            self._watchdog.cancel()
            self._watchdog = None

    def pytest_collection_finish(self, session) -> None:
        self.collected_nodeids = [item.nodeid for item in session.items]

    def pytest_runtest_logreport(self, report) -> None:
        if report.when == "call":
            self.call_nodeids.add(report.nodeid)


def preflight_fixture_filesystem(base_temp: Path) -> tuple[int, int]:
    """Check the actual tmp_path filesystem and its write access before pytest."""
    from mvtec_system.data.dataset_import import DatasetImportLimits

    base_temp.mkdir(parents=True, exist_ok=True)
    if not os.access(base_temp, os.W_OK):
        raise RuntimeError(f"pytest fixture directory is not writable: {base_temp}")
    try:
        with tempfile.NamedTemporaryFile(prefix="inspectra-storage-probe-", dir=base_temp) as probe:
            probe.write(b"inspectra-ci-fixture-preflight")
            probe.flush()
    except OSError as exc:
        raise RuntimeError(f"pytest fixture directory write probe failed: {type(exc).__name__}") from exc

    free_bytes = shutil.disk_usage(base_temp).free
    reserve_bytes = DatasetImportLimits().min_free_bytes
    required_bytes = reserve_bytes + FIXTURE_HEADROOM_BYTES
    print(
        "Fixture filesystem preflight: "
        f"path={base_temp}; writable=yes; free={free_bytes} bytes; "
        f"application reserve={reserve_bytes} bytes; "
        f"fixture headroom={FIXTURE_HEADROOM_BYTES} bytes; required={required_bytes} bytes"
    )
    if free_bytes < required_bytes:
        raise RuntimeError(
            "pytest fixture filesystem is below the application reserve plus fixture headroom; "
            "refusing to start tests"
        )
    return free_bytes, reserve_bytes


def junit_counts(path: Path) -> dict[str, int]:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    return {key: sum(int(suite.attrib.get(key, "0")) for suite in suites)
            for key in ("tests", "failures", "errors", "skipped")}

def validate_counts(counts: dict[str, int]) -> int:
    passed = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
    if counts["tests"] <= 0 or counts["failures"] or counts["errors"] or counts["skipped"] or passed <= 0:
        raise ValueError("Focused CI requires executed passing tests and permits no skips.")
    return passed

def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("Expected the explicit focused test module list")
    import pytest
    base_temp = Path(tempfile.gettempdir()) / "pytest-of-inspectra"
    try:
        preflight_fixture_filesystem(base_temp)
    except RuntimeError as exc:
        print(f"Fixture storage preflight failed: {exc}", file=sys.stderr)
        return 1

    ledger = ParentNodeLedger()
    with tempfile.TemporaryDirectory(prefix="inspectra-focused-ci-") as temporary:
        report = Path(temporary) / "junit.xml"
        args = ["-vv", "-rs", "-p", "no:cacheprovider", "-o", "faulthandler_timeout=120",
                f"--basetemp={base_temp}", f"--junitxml={report}", *sys.argv[1:]]
        result = int(pytest.main(args, plugins=[ledger]))
        collected = ledger.collected_nodeids
        unique_collected = set(collected)
        missing_call = unique_collected - ledger.call_nodeids
        unexpected_call = ledger.call_nodeids - unique_collected
        print(
            "Pytest parent-node accounting: "
            f"collected={len(collected)} unique={len(unique_collected)} "
            f"call-reported={len(ledger.call_nodeids)} missing-call={len(missing_call)} "
            f"unexpected-call={len(unexpected_call)}"
        )

        if not report.is_file():
            print("Pytest produced no JUnit XML; refusing to count this run as verified.", file=sys.stderr)
            return result if result != 0 else 1

        counts = junit_counts(report)
        junit_passed = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
        extra_junit_outcomes = counts["tests"] - len(unique_collected)
        print(
            "JUnit outcome accounting (separate from parent-node totals; "
            "JUnit may include subtest outcomes): "
            f"outcomes={counts['tests']} passed={junit_passed} failures={counts['failures']} "
            f"errors={counts['errors']} skipped={counts['skipped']} "
            f"outcomes-beyond-parent-nodes={extra_junit_outcomes}"
        )

        # Preserve pytest's real failure conclusion and still retain the JUnit
        # and parent-node evidence above for diagnosis.
        if result != 0:
            return result

        if len(collected) != len(unique_collected):
            print("Duplicate canonical parent node IDs were collected; refusing acceptance.", file=sys.stderr)
            return 1
        if not collected or missing_call or unexpected_call:
            print("Parent-node collection/execution reconciliation failed.", file=sys.stderr)
            return 1
        if extra_junit_outcomes < 0:
            print("JUnit outcome count is below collected parent nodes; refusing acceptance.", file=sys.stderr)
            return 1
        try:
            validate_counts(counts)
        except ValueError as exc:
            print(f"JUnit accounting rejected: {exc} Counts: {counts}", file=sys.stderr)
            return 1
        print(
            "Focused CI acceptance: "
            f"{len(unique_collected)} parent nodes executed; JUnit reports "
            f"{junit_passed} passing outcomes; 0 failures; 0 errors; 0 skipped."
        )
        return 0

if __name__ == "__main__":
    raise SystemExit(main())
