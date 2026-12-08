#!/usr/bin/env python3
"""Bounded Linux/Docker diagnostics for the Task 2.1 hosted regression findings."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import uuid

from verify_task2_1_hosted import (
    DiskGuard,
    INITIAL_FREE_BYTES,
    OWNER_LABEL,
    STOP_FREE_BYTES,
    TEST_IMAGE,
    VerificationError,
    cleanup_container,
    docker_call,
    ledger_event,
    plugin_mount_arguments,
    prepare_plugin_fixture,
    record_container_metrics,
    run_guarded,
    validated_lock_hashes,
    verify_locks,
)

REPETITIONS = 3
PROCESS_LIMITS = ["--cpus", "1", "--memory", "512m", "--pids-limit", "64"]
PROCESS_PLUGIN_SOURCE = r'''
import json, os, pathlib, signal, time
import mvtec_system.training_worker as worker

TARGET_NODE = "tests/unit/training/test_training_worker.py::test_posix_process_group_termination_kills_children_that_ignore_sigterm"

def proc_stat(pid):
    try:
        raw = pathlib.Path("/proc", str(pid), "stat").read_text(encoding="ascii")
        tail = raw[raw.rfind(")") + 2:].split()
        return {"pid": pid, "state": tail[0], "ppid": int(tail[1]),
                "pgid": int(tail[2]), "sid": int(tail[3]), "start_ticks": int(tail[19])}
    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError, OSError):
        return None

def process_identity(pid):
    try:
        return worker._posix_process_identity(pid)
    except Exception as exc:
        return {"identity_error": type(exc).__name__}

def group_members(pgid):
    found = []
    for item in pathlib.Path("/proc").iterdir():
        if item.name.isdigit():
            row = proc_stat(int(item.name))
            if row and row["pgid"] == pgid:
                row["identity"] = process_identity(row["pid"])
                row["identity_alive"] = worker._identity_is_alive(row["identity"])
                found.append(row)
    return sorted(found, key=lambda row: row["pid"])

def pid1():
    row = proc_stat(1)
    try:
        cmd = pathlib.Path("/proc/1/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        cmd = ""
    return {"stat": row, "cmdline": cmd}

class ProcessDiagnostics:
    def __init__(self):
        self.events = []
        self.reports = []
        self.real_killpg = None
    def pytest_configure(self, config):
        self.real_killpg = worker.os.killpg
        real = self.real_killpg
        def traced(pgid, sig):
            name = signal.Signals(sig).name if sig else "SIG0"
            stamp = time.monotonic_ns()
            self.events.append({"phase": "before_signal", "monotonic_ns": stamp,
                                "signal": name, "pgid": pgid,
                                "owner_identity": process_identity(pgid),
                                "owner_identity_alive": worker._identity_is_alive(process_identity(pgid)),
                                "members": group_members(pgid)})
            try:
                value = real(pgid, sig)
                self.events.append({"phase": "after_signal", "monotonic_ns": time.monotonic_ns(),
                                    "elapsed_ns": time.monotonic_ns() - stamp,
                                    "signal": name, "pgid": pgid,
                                    "result": "delivered", "members": group_members(pgid)})
                return value
            except BaseException as exc:
                self.events.append({"phase": "after_signal", "monotonic_ns": time.monotonic_ns(),
                                    "elapsed_ns": time.monotonic_ns() - stamp,
                                    "signal": name, "pgid": pgid,
                                    "result": type(exc).__name__, "members": group_members(pgid)})
                raise
        worker.os.killpg = traced
    def pytest_runtest_logreport(self, report):
        if report.nodeid == TARGET_NODE:
            self.reports.append({"nodeid": report.nodeid, "when": report.when,
                                 "outcome": report.outcome,
                                 "longrepr": str(report.longrepr)[:4000] if report.failed else ""})
    def pytest_unconfigure(self, config):
        if self.real_killpg is not None:
            worker.os.killpg = self.real_killpg
    def pytest_sessionfinish(self, session, exitstatus):
        pgids = sorted({event["pgid"] for event in self.events})
        result = {
            "mode": os.getenv("INSPECTRA_DIAGNOSTIC_MODE", "unknown"),
            "target_node_id": TARGET_NODE,
            "pytest_exit_code": int(exitstatus),
            "pytest_node_reports": self.reports,
            "pid1": pid1(),
            "signal_events": self.events,
            "final_group_members": {str(pgid): group_members(pgid) for pgid in pgids},
        }
        destination = pathlib.Path(os.environ["INSPECTRA_DIAGNOSTIC_OUTPUT"])
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
        os.replace(temporary, destination)

def pytest_configure(config):
    config.pluginmanager.register(ProcessDiagnostics(), "inspectra-process-diagnostics")
'''

LIVE_CONTROL_PROBE = r'''
import json, os, pathlib, signal, subprocess, sys, tempfile, time
from mvtec_system.training_worker import _identity_is_alive, _posix_process_identity

with tempfile.TemporaryDirectory(prefix="inspectra-live-control-") as directory:
    ready = pathlib.Path(directory) / "ready"
    code = ("import os,signal,sys,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
            "open(sys.argv[1],'w').write(str(os.getpid())); time.sleep(30)")
    process = subprocess.Popen([sys.executable, "-c", code, str(ready)], start_new_session=True,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 5
        while not ready.is_file() and time.monotonic() < deadline:
            time.sleep(0.01)
        identity = _posix_process_identity(process.pid)
        process.terminate()
        time.sleep(0.1)
        alive_after_sigterm = _identity_is_alive(identity)
        raw = pathlib.Path("/proc", str(process.pid), "stat").read_text(encoding="ascii")
        tail = raw[raw.rfind(")") + 2:].split()
        state = tail[0]
        observed = alive_after_sigterm is True and state != "Z" and process.poll() is None
        result = {"pid": process.pid, "identity": identity, "state_after_sigterm": state,
                  "identity_alive_after_sigterm": alive_after_sigterm,
                  "live_survivor_detected": observed}
        process.kill()
        process.wait(timeout=3)
        result["returncode_after_cleanup"] = process.returncode
        print("INSPECTRA_DIAGNOSTIC_JSON=" + json.dumps(result, sort_keys=True), flush=True)
        if not observed:
            raise SystemExit("controlled live survivor was not detected")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)
'''

CLASSIFIER_PROBE = r'''
import contextlib, io, json, math, os, platform, tempfile, threadpoolctl
import numpy as np
import scipy, sklearn, torch
from sklearn.linear_model import LogisticRegression
from mvtec_system.classification.classifier import (
    LinearClassifierConfig, fit_linear_classifier, predict_linear_classifier,
    save_linear_classifier,
)
from mvtec_system.classification.router import (
    UNKNOWN_PRODUCT_CATEGORY, routing_decision,
)
from mvtec_system.classification.calibration import DEFAULT_CLASSIFICATION_CONFIDENCE_THRESHOLD

torch.set_num_threads(1)
x = torch.tensor([[-2.,0.],[-1.,1.],[1.,-1.],[2.,0.],[0.,2.],[0.,-2.]])
y = torch.tensor([0,0,1,1,1,0], dtype=torch.int64)
mapping = {"gear":0,"widget":1}
clf = fit_linear_classifier({"embeddings":x,"labels":y}, mapping)
logits, actual = predict_linear_classifier(clf, x)
reference = LogisticRegression(max_iter=2000,random_state=42,solver="lbfgs").fit(x.numpy(),y.numpy())
expected = reference.predict_proba(x.numpy())
hi_linear = x.numpy().astype(np.float64) @ reference.coef_.astype(np.float64).T + reference.intercept_.astype(np.float64)
hi_logits = np.concatenate([np.zeros_like(hi_linear),hi_linear],axis=1)
hi_logits -= hi_logits.max(axis=1,keepdims=True)
hi_exp = np.exp(hi_logits)
high_precision = hi_exp / hi_exp.sum(axis=1,keepdims=True)
with tempfile.TemporaryDirectory(prefix="inspectra-classifier-roundtrip-") as directory:
    save_linear_classifier(directory,clf,mapping,LinearClassifierConfig(),{"artifact_version":"diagnostic"})
    loaded = torch.load(os.path.join(directory,"classifier.pt"),map_location="cpu",weights_only=True)
    loaded_logits, loaded_probs = predict_linear_classifier(loaded,x)
max_abs = float(np.max(np.abs(actual.numpy()-expected)))
denom = np.maximum(np.abs(expected),np.finfo(np.float64).tiny)
max_rel = float(np.max(np.abs(actual.numpy()-expected)/denom))
repeats = []
for _ in range(3):
    again = fit_linear_classifier({"embeddings":x,"labels":y},mapping)
    _, p = predict_linear_classifier(again,x)
    repeats.append(p.numpy().tolist())
config_out = io.StringIO()
with contextlib.redirect_stdout(config_out):
    np.__config__.show()
threshold = DEFAULT_CLASSIFICATION_CONFIDENCE_THRESHOLD
gate_rows = []
for label, confidence in (
    ("next_float_below",math.nextafter(threshold,0.0)),
    ("exact_threshold",threshold),
    ("next_float_above",math.nextafter(threshold,1.0)),
):
    decision = routing_decision("gear",confidence,0.0,{},threshold)
    gate_rows.append({"case":label,"confidence":confidence,"threshold":threshold,
                      "rejected":decision["rejected"],"status":decision["status"],
                      "unknown":decision["status"]==UNKNOWN_PRODUCT_CATEGORY})
multi = {
    "classifier_mode":"multiclass_logistic_regression","representation_version":1,
    "weights":torch.tensor([[1e-6],[-1e-6],[0.0]],dtype=torch.float32),
    "bias":torch.zeros(3,dtype=torch.float32),"classes":torch.tensor([0,1,2]),
}
tie_rows = []
for value in (-1.0,0.0,1.0):
    tie_x = torch.tensor([[value]],dtype=torch.float32)
    tie_logits,tie_probs = predict_linear_classifier(multi,tie_x)
    order = torch.argsort(tie_probs[0],descending=True,stable=True).tolist()
    confidence = float(tie_probs.max().item())
    decision = routing_decision(str(order[0]),confidence,0.0,{},threshold)
    tie_rows.append({"input":value,"logits":tie_logits[0].tolist(),"probabilities":tie_probs[0].tolist(),
                     "ranked_class_indexes":order,"confidence":confidence,
                     "decision":decision["status"],"unknown":decision["status"]==UNKNOWN_PRODUCT_CATEGORY})
result = {
    "python":platform.python_version(),"platform":platform.platform(),
    "torch":torch.__version__,"numpy":np.__version__,"scikit_learn":sklearn.__version__,
    "scipy":scipy.__version__,"torch_threads":torch.get_num_threads(),
    "threadpools":threadpoolctl.threadpool_info(),"numpy_build_config":config_out.getvalue(),
    "input_dtype_torch":str(x.dtype),"input_dtype_numpy":str(x.numpy().dtype),
    "classifier_weight_dtype":str(clf["weights"].dtype),"classifier_bias_dtype":str(clf["bias"].dtype),
    "reference_coef_dtype":str(reference.coef_.dtype),"reference_intercept_dtype":str(reference.intercept_.dtype),
    "expected_probability_dtype":str(expected.dtype),"actual_logits_dtype":str(logits.dtype),
    "actual_probability_dtype":str(actual.dtype),"loaded_weight_dtype":str(loaded["weights"].dtype),
    "loaded_probability_dtype":str(loaded_probs.dtype),
    "max_absolute_difference":max_abs,"max_relative_difference":max_rel,
    "actual_probabilities":actual.numpy().tolist(),"sklearn_probabilities":expected.tolist(),
    "higher_precision_probabilities":high_precision.tolist(),
    "app_vs_high_precision_max_abs":float(np.max(np.abs(actual.numpy()-high_precision))),
    "sklearn_vs_high_precision_max_abs":float(np.max(np.abs(expected-high_precision))),
    "reference_coefficients":reference.coef_.tolist(),"reference_intercept":reference.intercept_.tolist(),
    "app_logits":logits.tolist(),"classes":clf["classes"].tolist(),
    "predicted_indexes":actual.argmax(1).tolist(),"sklearn_predicted_indexes":reference.predict(x.numpy()).tolist(),
    "serialization_logits_max_abs":float(torch.max(torch.abs(logits-loaded_logits)).item()),
    "serialization_probability_max_abs":float(torch.max(torch.abs(actual-loaded_probs)).item()),
    "repeat_runs_identical":all(repeats[0]==value for value in repeats[1:]),
    "gate_rows":gate_rows,"near_tie_rows":tie_rows,"threshold":threshold,
}
print("INSPECTRA_DIAGNOSTIC_JSON="+json.dumps(result,sort_keys=True),flush=True)
'''


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def linux_resource_receipt(docker_root: str) -> dict[str, object]:
    meminfo: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            key, _, value = line.partition(":")
            fields = value.split()
            if fields and fields[0].isdigit():
                meminfo[key] = int(fields[0]) * (1024 if len(fields) > 1 and fields[1] == "kB" else 1)
    except OSError:
        pass
    try:
        swaps = Path("/proc/swaps").read_text(encoding="utf-8").splitlines()
    except OSError:
        swaps = []
    cgroup: dict[str, str] = {}
    for relative in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current",
                     "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                     "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            cgroup[relative] = Path(relative).read_text(encoding="ascii").strip()
        except OSError:
            cgroup[relative] = "unavailable"
    version = docker_call(["version", "--format", "{{.Client.Version}}|{{.Server.Version}}|{{.Server.Os}}/{{.Server.Arch}}"], timeout=20)
    info = docker_call(["info", "--format", "{{.Architecture}}|{{.NCPU}}|{{.MemTotal}}|{{.DockerRootDir}}"], timeout=20)
    storage = docker_call(["system", "df", "--format", "{{json .}}"], timeout=30)
    return {
        "meminfo_bytes": meminfo,
        "proc_swaps_header_and_entries": swaps,
        "cgroup_memory_files": cgroup,
        "docker_version_exit_code": version.returncode,
        "docker_version": version.stdout.strip(),
        "docker_info_exit_code": info.returncode,
        "docker_info_summary": info.stdout.strip(),
        "docker_system_df_exit_code": storage.returncode,
        "docker_system_df": storage.stdout.strip(),
        "docker_root_free_bytes": shutil.disk_usage(docker_root).free,
    }


def run_probe(code: str, *, name: str, mode: str | None, image: str, run_id: str,
              evidence: Path, logs: Path, guard: DiskGuard, deadline: float,
              owned: set[str], init: bool = False, timeout: int = 60) -> dict[str, object]:
    container = f"inspectra-{run_id[:8]}-{name.lower().replace('_', '-')}"[:63]
    owned.add(container)
    cmd = [
        "docker", "run", "--name", container, "--label", f"{OWNER_LABEL}={run_id}",
        "--network", "none", *PROCESS_LIMITS,
    ]
    if init:
        cmd.append("--init")
    if mode:
        cmd.extend(["-e", f"INSPECTRA_DIAGNOSTIC_MODE={mode}"])
    cmd.extend(["--entrypoint", "python", image, "-c", code])
    started = time.monotonic()
    try:
        rc = run_guarded(cmd, name=name, log_dir=logs, guard=guard, deadline=deadline,
                         timeout_seconds=timeout,
                         before=lambda: guard.before_substantial(name, reserve_bytes=512 * 1024**2))
        record_container_metrics(container, evidence)
        output = (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        marker = next((line.partition("=")[2] for line in output.splitlines()
                       if line.startswith("INSPECTRA_DIAGNOSTIC_JSON=")), None)
        if rc != 0 or marker is None:
            raise VerificationError(f"{name} probe did not complete with structured evidence; exit={rc}")
        data = json.loads(marker)
        data["duration_seconds"] = round(time.monotonic() - started, 3)
        data["container_name"] = container
        return data
    finally:
        cleanup_container(container, run_id)
        owned.discard(container)


def run_process_test(*, name: str, mode: str, init: bool, image: str, run_id: str,
                     evidence: Path, logs: Path, guard: DiskGuard, deadline: float,
                     owned: set[str], fixture_root: Path) -> dict[str, object]:
    fixture = fixture_root / name
    fixture.mkdir(mode=0o700)
    plugin_dir, output_dir = prepare_plugin_fixture(fixture, "inspectra_process_diag", PROCESS_PLUGIN_SOURCE)
    container = f"inspectra-{run_id[:8]}-{name.lower().replace('_', '-')}"[:63]
    owned.add(container)
    junit_name = f"{name}.xml"
    command = [
        "docker", "run", "--name", container, "--label", f"{OWNER_LABEL}={run_id}",
        "--network", "none",
        *plugin_mount_arguments(plugin_dir, output_dir),
        "-e", "PYTHONPATH=/opt/inspectra-ci-plugin:/app/src:/app",
        "-e", "PYTEST_PLUGINS=inspectra_process_diag",
        "-e", "INSPECTRA_DIAGNOSTIC_MODE=process_group_test",
        "-e", f"INSPECTRA_DIAGNOSTIC_OUTPUT=/tmp/inspectra-ci-output/{name}.json",
        "-e", "TMPDIR=/tmp/inspectra-ci-output",
    ]
    if init:
        command.append("--init")
    command.extend([
        "--entrypoint", "python", image, "-m", "pytest", "-vv", "--tb=short",
        "--durations=10", "--color=no", "-p", "no:cacheprovider",
        "-p", "inspectra_process_diag", f"--junitxml=/tmp/inspectra-ci-output/{junit_name}",
        "tests/unit/training/test_training_worker.py::"
        "test_posix_process_group_termination_kills_children_that_ignore_sigterm",
    ])
    try:
        rc = run_guarded(command, name=name, log_dir=logs, guard=guard, deadline=deadline,
                         timeout_seconds=45, expected_exit_codes=(0, 1),
                         before=lambda: guard.before_substantial(name, reserve_bytes=512 * 1024**2))
        record_container_metrics(container, evidence)
        payload = output_dir / f"{name}.json"
        if not payload.is_file():
            raise VerificationError(f"{name} process snapshot report is missing (pytest exit {rc})")
        result = json.loads(payload.read_text(encoding="utf-8"))
        result["mode"] = mode
        result["container_name"] = container
        result["pytest_process_exit_code"] = rc
        result["junit_file"] = junit_name
        junit_path = output_dir / junit_name
        result["junit_available"] = junit_path.is_file()
        if junit_path.is_file():
            shutil.copy2(junit_path, evidence / junit_name)
        else:
            (evidence / f"{name}.junit_unavailable.txt").write_text(
                f"No JUnit report was produced; pytest exit code {rc}.\n", encoding="utf-8"
            )
        shutil.copy2(payload, evidence / payload.name)
        return result
    finally:
        cleanup_container(container, run_id)
        owned.discard(container)
        from verify_task2_1_hosted import fixture_cleanup
        fixture_cleanup(fixture_root, fixture)


def main() -> int:
    repo = Path.cwd()
    evidence = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "inspectra-task2-1-targeted-diagnostics"
    evidence.mkdir(mode=0o700, parents=True, exist_ok=False)
    logs = evidence / "logs"
    logs.mkdir(mode=0o700)
    run_id = os.getenv("GITHUB_RUN_ID", "local") + "-" + uuid.uuid4().hex[:8]
    with (evidence / "operation_ledger.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(["operation", "status", "exit_code", "elapsed_seconds", "log",
                                     "command_json_redacted", "detail"])
    docker_root = subprocess.check_output(
        ["docker", "info", "--format", "{{.DockerRootDir}}"], text=True, timeout=20
    ).strip()
    guard = DiskGuard(evidence, docker_root)
    owned: set[str] = set()
    fixture_root = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / f"inspectra-task2-1-diagnostic-fixtures-{run_id[:8]}"
    fixture_root.mkdir(mode=0o700)
    deadline = time.monotonic() + 60 * 60
    status = "FAILED"
    try:
        runner_env = {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "docker_root": docker_root,
            "initial_free_bytes": guard.initial,
            "lock_sha256": {},
        }
        if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
            raise VerificationError("Targeted diagnostics require Linux amd64")
        if guard.initial < INITIAL_FREE_BYTES:
            raise VerificationError("Initial disk below the 8 GiB safety preflight", "STORAGE BLOCKED")
        runner_env["resource_receipt"] = linux_resource_receipt(docker_root)
        write_json(evidence / "runner_environment.json", runner_env)
        ledger_event(evidence, "runner_preflight", "PASSED", detail="Linux amd64, 8 GiB floor, Docker and resource receipts recorded")
        ledger_event(evidence, "lock_hash_check", "RUNNING", detail="Recomputing accepted lock hashes")
        verify_locks(repo, evidence)
        lock_hashes = json.loads((evidence / "lock_hashes.json").read_text(encoding="utf-8"))
        runner_env["lock_sha256"] = validated_lock_hashes(lock_hashes)
        write_json(evidence / "runner_environment.json", runner_env)
        ledger_event(evidence, "lock_hash_check", "PASSED", detail="Both committed locks match accepted SHA-256 identities")
        guard.before_substantial("build_test_image", reserve_bytes=2 * 1024**3)
        build_command = [
            "docker", "buildx", "build", "--progress=plain", "--platform", "linux/amd64",
            "--target", "test", "--load", "-t", TEST_IMAGE,
            "-f", "deployment/Dockerfile.backend", ".",
        ]
        rc = run_guarded(build_command, name="build_test_image", log_dir=logs, guard=guard,
                         deadline=deadline, timeout_seconds=45 * 60, cwd=repo)
        if rc != 0:
            raise VerificationError("Locked test image build failed")
        inspect = docker_call(["image", "inspect", TEST_IMAGE], timeout=30)
        (evidence / "test_image_inspect.json").write_text(inspect.stdout, encoding="utf-8")
        if inspect.returncode:
            raise VerificationError("Built test image could not be inspected")
        image_data = json.loads(inspect.stdout)[0]
        if image_data.get("Os") != "linux" or image_data.get("Architecture") != "amd64":
            raise VerificationError("Diagnostic image is not linux/amd64")
        write_json(evidence / "image_identity.json", {
            "id": image_data.get("Id"), "repo_tags": image_data.get("RepoTags"),
            "os": image_data.get("Os"), "architecture": image_data.get("Architecture"),
            "user": image_data.get("Config", {}).get("User"),
            "created": image_data.get("Created"),
            "runtime_lock_sha256": runner_env["lock_sha256"].get("deployment/requirements.backend.lock"),
            "test_lock_sha256": runner_env["lock_sha256"].get("deployment/requirements.backend-test.lock"),
        })
        ledger_event(evidence, "image_identity", "PASSED", detail=f"Inspected {image_data.get('Id')} linux/amd64")

        process_rows = []
        process_results = []
        for mode, use_init in (("A_no_init", False), ("B_init", True)):
            for iteration in range(1, REPETITIONS + 1):
                name = f"process_{mode}_{iteration}"
                result = run_process_test(name=name, mode=mode, init=use_init, image=TEST_IMAGE,
                                          run_id=run_id, evidence=evidence, logs=logs,
                                          guard=guard, deadline=deadline, owned=owned,
                                          fixture_root=fixture_root)
                result["iteration"] = iteration
                process_results.append(result)
                for event_index, event in enumerate(result.get("signal_events", [])):
                    process_rows.append({
                        "mode": mode, "iteration": iteration, "event_index": event_index,
                        "phase": event.get("phase"), "signal": event.get("signal"),
                        "signal_result": event.get("result", ""),
                        "monotonic_ns": event.get("monotonic_ns", ""),
                        "elapsed_ns": event.get("elapsed_ns", ""),
                        "pgid": event.get("pgid", ""),
                        "owner_identity": json.dumps(event.get("owner_identity"), sort_keys=True),
                        "owner_identity_alive": event.get("owner_identity_alive", ""),
                        "members_json": json.dumps(event.get("members", []), sort_keys=True),
                    })
                for pgid, members in result.get("final_group_members", {}).items():
                    for member in members:
                        process_rows.append({
                            "mode": mode, "iteration": iteration, "event_index": "final",
                            "phase": f"final_group_member_pgid_{pgid}", "signal": "", "signal_result": "",
                            "monotonic_ns": "", "elapsed_ns": "", "pgid": pgid,
                            "owner_identity": "", "owner_identity_alive": "",
                            "members_json": json.dumps(member, sort_keys=True),
                        })
        control = run_probe(LIVE_CONTROL_PROBE, name="process_C_live_control", mode="C_live_control",
                            image=TEST_IMAGE, run_id=run_id, evidence=evidence, logs=logs,
                            guard=guard, deadline=deadline, owned=owned, timeout=20)
        if not control.get("live_survivor_detected"):
            raise VerificationError("Live process control did not prove process identity detection")
        write_json(evidence / "process_diagnostics.json", {
            "repetitions_per_mode": REPETITIONS,
            "experiment_A_no_init": [row for row in process_results if row["mode"] == "A_no_init"],
            "experiment_B_init": [row for row in process_results if row["mode"] == "B_init"],
            "experiment_C_live_control": control,
        })
        with (evidence / "process_state_snapshots.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["mode", "iteration", "event_index", "phase",
                "signal", "signal_result", "monotonic_ns", "elapsed_ns", "pgid",
                "owner_identity", "owner_identity_alive", "members_json"])
            writer.writeheader()
            writer.writerows(process_rows)

        classifier = run_probe(CLASSIFIER_PROBE, name="classifier_precision", mode=None,
                               image=TEST_IMAGE, run_id=run_id, evidence=evidence, logs=logs,
                               guard=guard, deadline=deadline, owned=owned, timeout=120)
        write_json(evidence / "classifier_precision.json", classifier)
        with (evidence / "classifier_precision_results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["metric", "value"])
            for key in ("python", "torch", "numpy", "scikit_learn", "scipy",
                        "input_dtype_torch", "input_dtype_numpy", "classifier_weight_dtype",
                        "reference_coef_dtype", "expected_probability_dtype", "actual_probability_dtype",
                        "max_absolute_difference", "max_relative_difference",
                        "app_vs_high_precision_max_abs", "sklearn_vs_high_precision_max_abs",
                        "serialization_probability_max_abs", "repeat_runs_identical"):
                writer.writerow([key, json.dumps(classifier.get(key))])
        with (evidence / "classifier_threshold_boundary_results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["case", "confidence", "threshold", "rejected", "status", "unknown"])
            writer.writeheader()
            writer.writerows(classifier["gate_rows"])

        for container in sorted(owned):
            cleanup_container(container, run_id)
        owned.clear()
        fixture_root.rmdir()
        guard.sample("completed")
        status = "DIAGNOSTICS COMPLETED"
        ledger_event(evidence, "finalization", "PASSED", detail="Task-owned containers and fixtures cleaned; final disk sample recorded")
    except BaseException as exc:
        status = getattr(exc, "status", "FAILED")
        (evidence / "diagnostic_error.txt").write_text(
            f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
        )
        ledger_event(evidence, "diagnostic_run", status, detail=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for container in sorted(owned):
            try:
                cleanup_container(container, run_id)
            except Exception as cleanup_error:
                with (evidence / "cleanup_errors.txt").open("a", encoding="utf-8") as stream:
                    stream.write(f"{container}: {type(cleanup_error).__name__}: {cleanup_error}\n")
                status = "FAILED"
        if fixture_root.exists():
            try:
                from verify_task_2_1_hosted import fixture_cleanup
                fixture_cleanup(fixture_root.parent, fixture_root)
            except Exception as cleanup_error:
                with (evidence / "cleanup_errors.txt").open("a", encoding="utf-8") as stream:
                    stream.write(f"fixture root: {type(cleanup_error).__name__}: {cleanup_error}\n")
                status = "FAILED"
        ledger_event(evidence, "diagnostic_finalization", status,
                     detail="Cleanup and evidence finalization status")
        (evidence / "diagnostic_status.txt").write_text(status + "\n", encoding="utf-8")
    return 0 if status == "DIAGNOSTICS COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
