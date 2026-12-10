"""Run the reviewed synthetic test inventory and reject unreviewed skips."""
from __future__ import annotations
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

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
    with tempfile.TemporaryDirectory(prefix="inspectra-focused-ci-") as temporary:
        report = Path(temporary) / "junit.xml"
        args = ["-vv", "-rs", "-p", "no:cacheprovider", f"--junitxml={report}", *sys.argv[1:]]
        result = int(pytest.main(args))
        if result != 0:
            return result
        if not report.is_file():
            print("Pytest completed without JUnit evidence; refusing to count this run as verified.", file=sys.stderr)
            return 1
        counts = junit_counts(report)
        try:
            passed = validate_counts(counts)
        except ValueError as exc:
            print(f"JUnit accounting rejected: {exc} Counts: {counts}", file=sys.stderr)
            return 1
        print(f"Focused CI JUnit accounting: {passed} passed; 0 failed; 0 errors; 0 skipped.")
        return 0

if __name__ == "__main__":
    raise SystemExit(main())
