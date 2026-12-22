from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

import pytest

import mvtec_system.training_worker as training_worker_module
from mvtec_system.training import TrainingConfig
from mvtec_system.training_worker import (
    REQUEST_SCHEMA,
    RESULT_SCHEMA,
    STATE_SCHEMA,
    TrainingWorkerRequest,
    TrainingWorkerHandle,
    WorkerError,
    WorkerSupervisor,
    WorkerSupervisorConfig,
    _WindowsJob,
    _fingerprint,
    _identity_is_alive,
    _process_identity,
    _working_set,
    _controlled_environment,
    _PosixProcessGroup,
    inspect_worker,
    _mutex_name,
    _NamespaceLock,
    _worker_log_line,
    _read_json,
    _win_kernel,
)


def _request() -> TrainingWorkerRequest:
    payload = {
        "schema_version": REQUEST_SCHEMA,
        "worker_execution_id": "a" * 32,
        "import_id": "b" * 32,
        "validation_id": "c" * 32,
        "expected_import_content_fingerprint": "d" * 64,
        "expected_import_manifest_sha256": "e" * 64,
        "expected_dataset_spec_fingerprint": "f" * 64,
        "expected_validation_policy_identity": "0" * 64,
        "training_config": {
            "validation_fraction": 0.30,
            "seed": 42,
            "classifier_config": {"C": 1.0, "max_iter": 2000, "solver": "lbfgs", "random_state": 42},
            "encoder_config": {"model_name": "dinov2_vitb14", "model_revision": "7764ea0f912e53c92e82eb78a2a1631e92725fc8", "patch_feature_key": "x_norm_patchtokens", "global_feature_key": "x_norm_clstoken", "image_size": [256, 256], "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "l2_normalize_patches": True, "feature_layers": []},
            "batch_size": 2,
            "target_acceptance_rate": 0.99,
            "max_bank_gib": 4.0,
            "output_dir": None,
            "classifier_mode": None,
            "prepare_exact_knn": True,
        },
        "trusted_authorization": "local_operator",
        "deployment_authorized": False,
    }
    return TrainingWorkerRequest.from_dict(payload | {"request_fingerprint": _fingerprint(payload)})


def test_worker_request_roundtrip_is_data_only_and_fingerprinted():
    request = _request()
    restored = TrainingWorkerRequest.from_dict(request.to_dict())
    assert restored.worker_execution_id == request.worker_execution_id
    assert restored.request_fingerprint == request.request_fingerprint
    assert restored.training_config.output_dir is None
    assert restored.to_dict()["deployment_authorized"] is False


@pytest.mark.parametrize("change", ["extra", "wrong_deployment", "unsafe_id", "changed_hash"])
def test_worker_request_rejects_mutation_and_unsafe_fields(change):
    payload = _request().to_dict()
    if change == "extra": payload["executable"] = "python"
    elif change == "wrong_deployment": payload["deployment_authorized"] = True
    elif change == "unsafe_id": payload["import_id"] = "..\\outside"
    else: payload["expected_import_content_fingerprint"] = "0" * 64
    with pytest.raises(WorkerError):
        TrainingWorkerRequest.from_dict(payload)


def test_child_environment_is_allowlisted_and_configures_explicit_python_paths(monkeypatch, tmp_path):
    repo = tmp_path / "repository with spaces"
    monkeypatch.setenv("PATH", "controlled-search-path")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fixture-secret-must-not-propagate")
    monkeypatch.setenv("GITHUB_TOKEN", "fixture-token-must-not-propagate")
    child_env = _controlled_environment(repo)
    assert child_env["PATH"] == "controlled-search-path"
    assert child_env["PYTHONPATH"] == os.pathsep.join((str(repo / "src"), str(repo)))
    assert child_env["PYTHONIOENCODING"] == "utf-8"
    assert "AWS_SECRET_ACCESS_KEY" not in child_env
    assert "GITHUB_TOKEN" not in child_env


def test_supervisor_interpreter_validation_preserves_configured_invocation_path():
    configured = Path(sys.executable)
    assert WorkerSupervisor._validated_python_invocation(configured) == configured.absolute()


@pytest.mark.skipif(os.name == "nt", reason="A POSIX virtual-environment interpreter symlink is required")
def test_supervisor_preserves_venv_python_symlink_and_child_imports_venv_dependency(tmp_path):
    """Exercise the configured executable through the same supervisor validation and spawn path."""
    repo = Path(__file__).resolve().parents[3]
    venv = tmp_path / "venv"
    binary = venv / "bin"
    binary.mkdir(parents=True)
    invocation = binary / "python"
    invocation.symlink_to(Path(sys.executable).resolve())
    major_minor = f"python{sys.version_info.major}.{sys.version_info.minor}"
    (venv / "pyvenv.cfg").write_text(
        f"home = {Path(sys.executable).resolve().parent}\ninclude-system-site-packages = true\n",
        encoding="utf-8",
    )
    runtime_site_packages = Path(sys.prefix) / "lib" / major_minor / "site-packages"
    venv_site_packages = venv / "lib" / major_minor / "site-packages"
    venv_site_packages.mkdir(parents=True)
    (venv_site_packages / "inspectra-runtime-site.pth").write_text(
        str(runtime_site_packages) + "\n", encoding="utf-8",
    )
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=tmp_path / "workers", managed_root=tmp_path / "managed",
        torch_hub_cache=tmp_path / "cache", protected_roots=(), python_executable=invocation,
        minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    (tmp_path / "managed").mkdir(); (tmp_path / "cache").mkdir()
    validated = supervisor._validated_python_invocation(invocation)
    assert validated == invocation.absolute()
    assert validated.is_symlink()

    output = tmp_path / "venv-child.json"
    code = "import importlib.util,json,sys; import numpy; open(sys.argv[1],'w').write(json.dumps({'executable':sys.executable,'prefix':sys.prefix,'base_prefix':sys.base_prefix,'numpy':numpy.__version__}))"
    process = supervisor._spawn([str(validated), "-c", code, str(output)], repo=repo,
                               env=_controlled_environment(repo))
    assert process.wait(timeout=15) == 0
    receipt = json.loads(output.read_text(encoding="utf-8"))
    assert Path(receipt["executable"]) == validated
    assert Path(receipt["prefix"]) == venv
    assert receipt["prefix"] != receipt["base_prefix"]
    assert receipt["numpy"]


def test_early_worker_import_failure_is_bounded_redacted_and_reaped(tmp_path):
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=tmp_path / "workers", managed_root=tmp_path / "managed",
        torch_hub_cache=tmp_path / "cache", protected_roots=(),
        maximum_diagnostic_bytes=512, minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    execution = tmp_path / "execution"
    execution.mkdir()
    log = execution / "worker.log"
    secret = "deliberately-secret-worker-token-987654"
    message = f"bootstrap import failed token={secret} C:\\Private\\worker.py \\\\server\\share\\worker.py /private/worker/startup.py"
    code = f"raise ImportError({message!r})"
    process = supervisor._spawn([sys.executable, "-c", code], repo=tmp_path, env=_controlled_environment(tmp_path),
                                diagnostic_path=log, maximum_diagnostic_bytes=512)
    assert process.wait(timeout=10) != 0
    supervisor._join_worker_diagnostics(process)
    text = log.read_text(encoding="utf-8")
    assert "ImportError" in text and "bootstrap import failed" in text
    assert secret not in text
    assert "/private/worker/startup.py" not in text
    assert "C:\\Private\\worker.py" not in text
    assert "\\\\server\\share\\worker.py" not in text
    assert "Private" not in text and "server" not in text and "/private" not in text
    assert log.stat().st_size <= 512
    if os.name != "nt":
        assert stat.S_IMODE(log.stat().st_mode) == 0o600


def test_worker_diagnostics_drain_output_after_storage_cap(tmp_path):
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=tmp_path / "workers", managed_root=tmp_path / "managed",
        torch_hub_cache=tmp_path / "cache", protected_roots=(),
        maximum_diagnostic_bytes=512, minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    log = tmp_path / "execution" / "worker.log"
    log.parent.mkdir()
    code = "import sys; [sys.stderr.write('X' * 4096 + '\\n') for _ in range(128)]; sys.stderr.flush()"
    process = supervisor._spawn([sys.executable, "-c", code], repo=tmp_path,
                                env=_controlled_environment(tmp_path), diagnostic_path=log,
                                maximum_diagnostic_bytes=512)
    assert process.wait(timeout=10) == 0
    supervisor._join_worker_diagnostics(process)
    assert log.stat().st_size <= 512
    assert "truncated" in log.read_text(encoding="utf-8")


@pytest.mark.parametrize("record,forbidden", [
    (b"Authorization: Bearer abc.def.ghi\n", b"abc.def.ghi"),
    (b"authorization: Basic abc123 opaque-tail\n", b"abc123"),
    (b"password=\"correct horse battery staple\"\n", b"correct horse"),
    (b"token='white space secret' trailing-value\n", b"white space secret"),
    (b"ACCESS_TOKEN=synthetic-access-value\n", b"synthetic-access-value"),
    (b"AWS_SECRET_ACCESS_KEY=synthetic-aws-value\n", b"synthetic-aws-value"),
])
def test_worker_log_redacts_complete_authorization_and_quoted_values(record, forbidden):
    safe = _worker_log_line(record)
    assert forbidden not in safe
    assert b"[REDACTED]" in safe


@pytest.mark.parametrize("path", [
    b"C:\\Users\\Example User\\private model.bin",
    b"\\\\server\\share name\\private model.bin",
    b"/mnt/private data/model.bin",
])
def test_worker_log_suppresses_paths_with_spaces(path):
    safe = _worker_log_line(b"failed at " + path + b" after validation\n")
    assert path not in safe
    assert b"Example User" not in safe
    assert b"share name" not in safe
    assert b"private data" not in safe


def test_worker_log_malformed_utf8_is_safely_decoded():
    safe = _worker_log_line(b"password=before\xffafter\n")
    assert b"before" not in safe and b"after" not in safe
    assert safe.decode("utf-8", errors="strict")


@pytest.mark.parametrize("raw,forbidden", [
    (b"pass\xffword=synthetic-secret-value\n", b"synthetic-secret-value"),
    (b"Authoriz\xffation: Bearer synthetic-secret-value\n", b"synthetic-secret-value"),
    (b"pass\xe2\x82word=synthetic-secret-value\n", b"synthetic-secret-value"),
])
def test_worker_log_suppresses_invalid_utf8_inside_secret_labels(raw, forbidden):
    safe = _worker_log_line(raw)
    assert safe == b"[diagnostic record omitted: unsafe or oversized]\n"
    assert forbidden not in safe


def test_worker_log_suppresses_ambiguous_carriage_return_record():
    safe = _worker_log_line(b"password=first\rsecond-half-secret\n")
    assert b"first" not in safe and b"second-half-secret" not in safe
    assert b"omitted" in safe


def test_worker_log_oversized_unterminated_record_is_suppressed():
    secret = b"NeverPersistThisTailCredential"
    safe = _worker_log_line(b"x" * (16 * 1024) + b"password=" + secret)
    assert secret not in safe
    assert safe == b"[diagnostic record omitted: unsafe or oversized]\n"


def _diagnostic_subprocess(tmp_path, diagnostic_path, *, output_bytes=2 * 1024 * 1024):
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=tmp_path / "workers", managed_root=tmp_path / "managed",
        torch_hub_cache=tmp_path / "cache", protected_roots=(),
        maximum_diagnostic_bytes=512, minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    # Emit more than a pipe buffer while keeping the child fixture deterministic.
    code = "import os\nremaining=" + str(output_bytes) + "\nblock=b'Z'*4096\nwhile remaining:\n n=min(remaining,len(block))\n os.write(1,block[:n])\n remaining-=n\nos.write(1,b'\\n')\n"
    process = supervisor._spawn([sys.executable, "-c", code], repo=tmp_path,
                                env=_controlled_environment(tmp_path), diagnostic_path=diagnostic_path,
                                maximum_diagnostic_bytes=512)
    assert process.wait(timeout=15) == 0
    status = supervisor._join_worker_diagnostics(process)
    return process, status


def test_worker_log_redaction_handles_credential_at_read_boundary(tmp_path):
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=tmp_path / "workers", managed_root=tmp_path / "managed",
        torch_hub_cache=tmp_path / "cache", protected_roots=(),
        maximum_diagnostic_bytes=8192, minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    secret = b"BoundaryCredentialMustNotPersist"
    prefix = b"x" * (4096 - len(b"password=") - 1) + b" password="
    code = "import os\nos.write(1," + repr(prefix + secret + b"\n") + ")\n"
    log = tmp_path / "execution" / "worker.log"
    log.parent.mkdir()
    process = supervisor._spawn([sys.executable, "-c", code], repo=tmp_path,
                                env=_controlled_environment(tmp_path), diagnostic_path=log,
                                maximum_diagnostic_bytes=8192)
    assert process.wait(timeout=10) == 0
    assert supervisor._join_worker_diagnostics(process) is None
    assert secret.decode() not in log.read_text(encoding="utf-8")


def test_worker_diagnostics_suppress_oversized_unterminated_secret_record(tmp_path):
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=tmp_path / "workers", managed_root=tmp_path / "managed",
        torch_hub_cache=tmp_path / "cache", protected_roots=(),
        maximum_diagnostic_bytes=512, minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    secret = b"LongRecordSecretMustNotPersist"
    payload = b"x" * (20 * 1024) + b"password=" + secret
    code = "import os\nos.write(1," + repr(payload) + ")\n"
    log = tmp_path / "execution" / "worker.log"
    log.parent.mkdir()
    process = supervisor._spawn([sys.executable, "-c", code], repo=tmp_path,
                                env=_controlled_environment(tmp_path), diagnostic_path=log,
                                maximum_diagnostic_bytes=512)
    assert process.wait(timeout=10) == 0
    assert supervisor._join_worker_diagnostics(process) is None
    content = log.read_bytes()
    assert secret not in content
    assert b"omitted" in content
    assert len(content) <= 512


def test_diagnostic_creation_failure_keeps_draining_real_subprocess(tmp_path, monkeypatch):
    def fail_open(_path):
        raise OSError("synthetic private path and secret=never-report")
    monkeypatch.setattr(training_worker_module, "_open_worker_diagnostic", fail_open)
    process, status = _diagnostic_subprocess(tmp_path, tmp_path / "missing" / "worker.log")
    assert process.returncode == 0
    assert status == "DIAGNOSTIC_STORAGE_UNAVAILABLE"


@pytest.mark.skipif(os.name == "nt", reason="POSIX early-child startup and state recording are Linux-specific")
def test_worker_state_records_sanitized_diagnostic_storage_failure(tmp_path, monkeypatch):
    (tmp_path / "managed").mkdir()
    (tmp_path / "cache").mkdir()
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=tmp_path / "workers", managed_root=tmp_path / "managed",
        torch_hub_cache=tmp_path / "cache", protected_roots=(), python_executable=Path(sys.executable),
        startup_timeout_seconds=5, minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    supervisor._parent_gate = lambda *_args: {
        "import_content_fingerprint": "1" * 64, "import_manifest_sha256": "2" * 64,
        "dataset_spec_fingerprint": "3" * 64, "policy_identity": "4" * 64,
    }
    monkeypatch.setattr(
        training_worker_module, "_open_worker_diagnostic",
        lambda _path: (_ for _ in ()).throw(OSError("secret=SyntheticPathMustNotPersist")),
    )
    original_spawn = supervisor._spawn

    def fail_before_handshake(argv, **kwargs):
        return original_spawn([argv[0], "-c", "raise RuntimeError('synthetic early exit')"], **kwargs)

    supervisor._spawn = fail_before_handshake
    with pytest.raises(WorkerError) as raised:
        supervisor.launch("b" * 32, "c" * 32, worker_execution_id="a" * 32)
    assert raised.value.code == "STARTUP_HANDSHAKE_FAILED"
    state_path = tmp_path / "workers" / "executions" / ("a" * 32) / "execution_state.json"
    state_text = state_path.read_text(encoding="utf-8")
    state = json.loads(state_text)
    assert state["diagnostic_status"] == "DIAGNOSTIC_STORAGE_UNAVAILABLE"
    assert "SyntheticPathMustNotPersist" not in state_text
    assert "secret=" not in state_text


@pytest.mark.parametrize("failure_point", ["write", "flush", "fsync"])
def test_diagnostic_persistence_failures_keep_draining_subprocess(tmp_path, monkeypatch, failure_point):
    real_open = training_worker_module._open_worker_diagnostic

    class FailingWriter:
        def __init__(self, wrapped):
            self.wrapped = wrapped
        def write(self, value):
            if failure_point == "write":
                raise OSError("synthetic diagnostic write failure")
            return self.wrapped.write(value)
        def flush(self):
            if failure_point == "flush":
                raise OSError("synthetic diagnostic flush failure")
            return self.wrapped.flush()
        def fileno(self):
            return self.wrapped.fileno()
        def seek(self, *args):
            return self.wrapped.seek(*args)
        def close(self):
            return self.wrapped.close()

    def open_wrapped(path):
        return FailingWriter(real_open(path))

    monkeypatch.setattr(training_worker_module, "_open_worker_diagnostic", open_wrapped)
    if failure_point == "fsync":
        monkeypatch.setattr(training_worker_module.os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("synthetic sync failure")))
    log = tmp_path / failure_point / "worker.log"
    log.parent.mkdir()
    process, status = _diagnostic_subprocess(tmp_path, log)
    assert process.returncode == 0
    assert status == "DIAGNOSTIC_STORAGE_UNAVAILABLE"
    assert not log.exists() or log.stat().st_size <= 512


@pytest.mark.skipif(os.name == "nt", reason="POSIX venv symlink layout is Linux-specific")
def test_failed_worker_startup_records_exit_code_and_releases_namespace_lock(tmp_path):
    (tmp_path / "managed").mkdir(); (tmp_path / "cache").mkdir()
    interpreter = tmp_path / "venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(Path(sys.executable).resolve())
    (interpreter.parents[1] / "pyvenv.cfg").write_text(f"home = {Path(sys.executable).resolve().parent}\n", encoding="utf-8")
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=tmp_path / "workers", managed_root=tmp_path / "managed",
        torch_hub_cache=tmp_path / "cache", protected_roots=(), python_executable=interpreter,
        startup_timeout_seconds=5, minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
        maximum_diagnostic_bytes=512,
    ))
    supervisor._parent_gate = lambda *args: {
        "import_content_fingerprint": "1" * 64, "import_manifest_sha256": "2" * 64,
        "dataset_spec_fingerprint": "3" * 64, "policy_identity": "4" * 64,
    }
    original_spawn = supervisor._spawn
    def fail_before_handshake(argv, **kwargs):
        return original_spawn([argv[0], "-c", "raise ModuleNotFoundError('No module named numpy; token=private-value')"], **kwargs)
    supervisor._spawn = fail_before_handshake

    with pytest.raises(WorkerError) as raised:
        supervisor.launch("b" * 32, "c" * 32, worker_execution_id="a" * 32)
    assert raised.value.code == "STARTUP_HANDSHAKE_FAILED"
    state_path = tmp_path / "workers" / "executions" / ("a" * 32) / "execution_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["startup_failure_kind"] == "child_exited_before_handshake"
    assert state["child_exit_code"] == 1
    log = state_path.parent / "worker.log"
    text = log.read_text(encoding="utf-8")
    assert "ModuleNotFoundError" in text and "numpy" in text
    assert "private-value" not in text
    assert len(text.encode("utf-8")) <= supervisor.config.maximum_diagnostic_bytes
    assert not _identity_is_alive(state["process_identity"])

    mutex = _NamespaceLock.create(_mutex_name(tmp_path / "workers"))
    try:
        assert mutex.acquire(0), "failed child startup released the namespace lock for safe retry"
    finally:
        mutex.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group timeout behavior is Linux-specific")
def test_worker_startup_timeout_is_distinguished_and_reaped(tmp_path):
    (tmp_path / "managed").mkdir(); (tmp_path / "cache").mkdir()
    supervisor = WorkerSupervisor(WorkerSupervisorConfig(
        worker_root=tmp_path / "workers", managed_root=tmp_path / "managed",
        torch_hub_cache=tmp_path / "cache", protected_roots=(),
        python_executable=Path(sys.executable), startup_timeout_seconds=0.25,
        minimum_available_memory_bytes=1, minimum_free_disk_bytes=1,
    ))
    supervisor._parent_gate = lambda *args: {
        "import_content_fingerprint": "1" * 64, "import_manifest_sha256": "2" * 64,
        "dataset_spec_fingerprint": "3" * 64, "policy_identity": "4" * 64,
    }
    original_spawn = supervisor._spawn

    def never_handshakes(argv, **kwargs):
        return original_spawn([argv[0], "-c", "import time; time.sleep(30)"], **kwargs)

    supervisor._spawn = never_handshakes
    with pytest.raises(WorkerError) as raised:
        supervisor.launch("b" * 32, "c" * 32, worker_execution_id="a" * 32)
    assert raised.value.code == "STARTUP_HANDSHAKE_FAILED"
    state_path = tmp_path / "workers" / "executions" / ("a" * 32) / "execution_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["startup_failure_kind"] == "ownership_handshake_timeout"
    assert state["child_exit_code"] is not None
    assert not _identity_is_alive(state["process_identity"])
    mutex = _NamespaceLock.create(_mutex_name(tmp_path / "workers"))
    try:
        assert mutex.acquire(0), "timed-out startup released the namespace lock for safe retry"
    finally:
        mutex.close()


def test_json_duplicate_fields_are_rejected(tmp_path: Path):
    path = tmp_path / "request.json"
    path.write_text('{"schema_version":"one","schema_version":"two"}', encoding="utf-8")
    with pytest.raises(WorkerError, match="duplicate"):
        _read_json(path)


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object behavior is Windows-specific")
def test_job_object_assignment_and_kill_on_close_owns_real_child():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), shell=False)
    job = _WindowsJob()
    try:
        job.assign(child._handle)
        assert child.poll() is None
        job.terminate(137)
        child.wait(timeout=5)
        assert child.returncode is not None
    finally:
        job.close()
        if child.poll() is None:
            child.kill(); child.wait(timeout=5)


@pytest.mark.skipif(os.name != "nt", reason="Windows named mutex behavior is Windows-specific")
def test_named_mutex_is_shared_by_independent_processes(tmp_path: Path):
    ctypes, wintypes, kernel = _win_kernel()
    name = _mutex_name(tmp_path / "shared namespace")
    mutex = kernel.CreateMutexW(None, False, name)
    assert mutex
    assert kernel.WaitForSingleObject(mutex, 0) == 0
    code = "import sys; from mvtec_system.training_worker import _win_kernel; _,_,k=_win_kernel(); h=k.OpenMutexW(0x00100001,False,sys.argv[1]); print(k.WaitForSingleObject(h,100)); k.CloseHandle(h)"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(Path(__file__).resolve().parents[3] / "src"), str(Path(__file__).resolve().parents[3]))), PYTHONDONTWRITEBYTECODE="1")
    # Importing the worker module initializes PyTorch; cold Windows child
    # startup can exceed ten seconds even though the mutex wait itself is 100ms.
    proc = subprocess.run([sys.executable, "-c", code, name], env=env, text=True, capture_output=True, timeout=45, shell=False)
    try:
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == str(0x102)  # WAIT_TIMEOUT while parent owns slot.
    finally:
        kernel.ReleaseMutex(mutex)
        kernel.CloseHandle(mutex)


@pytest.mark.skipif(os.name != "nt", reason="Windows PID and process-time identity APIs are required")
def test_process_identity_includes_creation_time_and_detects_dead_pid():
    assert _identity_is_alive({"pid": 0x7FFFFFFF, "creation_filetime": 1}) is False
    assert _identity_is_alive({"pid": True, "creation_filetime": 1}) is None


class _RecoveryMutex:
    def CreateMutexW(self, *_args): return object()
    def WaitForSingleObject(self, *_args): return 0
    def ReleaseMutex(self, *_args): return True
    def CloseHandle(self, *_args): return True


def _recovery_fixture(tmp_path: Path, monkeypatch, *, state_name="RUNNING"):
    import hashlib
    import mvtec_system.training_worker as module

    worker_root = tmp_path / "workers"
    worker_root.mkdir()
    request = _request()
    execution = worker_root / "executions" / request.worker_execution_id
    execution.mkdir(parents=True)
    (execution / "request.json").write_text(json.dumps(request.to_dict()), encoding="utf-8")
    namespace_text = str(worker_root.resolve())
    if os.name == "nt":
        namespace_text = namespace_text.casefold()
    namespace_id = hashlib.sha256(namespace_text.encode()).hexdigest()[:24]
    state = {
        "schema_version": STATE_SCHEMA,
        "worker_execution_id": request.worker_execution_id,
        "request_fingerprint": request.request_fingerprint,
        "namespace_id": namespace_id,
        "state": state_name,
        "started_at_utc": "2026-12-01T00:00:00Z",
        "updated_at_utc": "2026-12-01T00:00:01Z",
        "supervisor_identity": {"pid": 2222, "creation_filetime": 22},
        "process_identity": {"pid": 3333, "creation_filetime": 33, "worker_execution_id": request.worker_execution_id},
        "latest_stage": "candidate_receipt_and_promotion",
        "child_exit_code": None,
        "candidate": None,
        "error": None,
        "resource_summary": {},
    }
    (execution / "execution_state.json").write_text(json.dumps(state), encoding="utf-8")
    config = WorkerSupervisorConfig(worker_root=worker_root, managed_root=tmp_path / "managed", torch_hub_cache=tmp_path / "cache", protected_roots=())
    monkeypatch.setattr(module, "_win_kernel", lambda: (None, None, _RecoveryMutex()))
    monkeypatch.setattr(module, "_identity_is_alive", lambda _identity: False)
    supervisor = WorkerSupervisor(config)
    return module, supervisor, request, execution


def test_reconcile_recovers_known_failure_idempotently(tmp_path, monkeypatch):
    module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    payload = {
        "schema_version": RESULT_SCHEMA,
        "worker_execution_id": request.worker_execution_id,
        "request_fingerprint": request.request_fingerprint,
        "import_id": request.import_id,
        "validation_id": request.validation_id,
        "expected_import_content_fingerprint": request.expected_import_content_fingerprint,
        "expected_dataset_spec_fingerprint": request.expected_dataset_spec_fingerprint,
        "orchestrator_result": {"status": "failed", "completion_state": "incomplete", "error": {"code": "CONTROLLED_FAILURE", "message": "Controlled fixture failure."}},
        "candidate_relative_path": None,
    }
    (execution / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    first = supervisor.reconcile(request.worker_execution_id)
    state_after_first = json.loads((execution / "execution_state.json").read_text("utf-8"))
    second = supervisor.reconcile(request.worker_execution_id)
    state_after_second = json.loads((execution / "execution_state.json").read_text("utf-8"))
    assert first.state == second.state == "FAILED"
    assert state_after_first == state_after_second
    assert first.child_exit_code is None  # Recovery must not invent a child exit code.


def test_reconcile_does_not_resolve_while_process_identity_is_live(tmp_path, monkeypatch):
    module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "_identity_is_alive", lambda _identity: True)
    before = (execution / "execution_state.json").read_bytes()
    with pytest.raises(WorkerError, match="still alive") as error:
        supervisor.reconcile(request.worker_execution_id)
    assert error.value.code == "WORKER_BUSY"
    assert (execution / "execution_state.json").read_bytes() == before


def test_reconcile_marks_malformed_result_unresolved_without_success(tmp_path, monkeypatch):
    _module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    (execution / "result.json").write_text('{"status":"failed","status":"passed"}', encoding="utf-8")
    with pytest.raises(WorkerError):
        supervisor.reconcile(request.worker_execution_id)
    state = json.loads((execution / "execution_state.json").read_text("utf-8"))
    assert state["state"] == "UNRESOLVED"
    assert state["error"]["code"] == "DUPLICATE_JSON_KEY"


def test_reconcile_rejects_result_request_fingerprint_mismatch(tmp_path, monkeypatch):
    _module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    payload = {
        "schema_version": RESULT_SCHEMA,
        "worker_execution_id": request.worker_execution_id,
        "request_fingerprint": "1" * 64,
        "import_id": request.import_id,
        "validation_id": request.validation_id,
        "expected_import_content_fingerprint": request.expected_import_content_fingerprint,
        "expected_dataset_spec_fingerprint": request.expected_dataset_spec_fingerprint,
        "orchestrator_result": {"status": "passed", "completion_state": "complete", "deployment_authorized": False},
        "candidate_relative_path": "candidates/" + ("2" * 32),
    }
    (execution / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    receipt = supervisor.reconcile(request.worker_execution_id)
    assert receipt.state == "UNRESOLVED"
    assert receipt.error["code"] == "RESULT_IDENTITY_MISMATCH"
    assert receipt.child_exit_code is None


def test_reconcile_missing_result_does_not_infer_completion(tmp_path, monkeypatch):
    _module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    receipt = supervisor.reconcile(request.worker_execution_id)
    assert receipt.state == "UNRESOLVED"
    assert receipt.candidate is None
    assert receipt.child_exit_code is None


def test_explicit_resolution_marks_confirmed_resultless_execution_interrupted_and_preserves_outputs(tmp_path, monkeypatch):
    _module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    partial = Path(supervisor.config.worker_root) / "candidates" / request.worker_execution_id / "partial.bin"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"partial untrusted output")

    receipt = supervisor.resolve_interrupted(request.worker_execution_id)

    state = json.loads((execution / "execution_state.json").read_text("utf-8"))
    assert receipt.state == state["state"] == "INTERRUPTED"
    assert receipt.child_exit_code is None
    assert receipt.candidate is None
    assert state["recovery_basis"].startswith("explicit_operator_reconciliation")
    assert partial.read_bytes() == b"partial untrusted output"


def test_forced_termination_resolves_only_after_dead_owners_and_missing_completion_evidence(tmp_path, monkeypatch):
    _module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch, state_name="UNRESOLVED")
    state_path = execution / "execution_state.json"
    state = json.loads(state_path.read_text("utf-8"))
    state["error"] = {
        "code": "FORCED_TERMINATION_UNRESOLVED",
        "message": "Worker was forcibly terminated; candidate state could not be proven complete.",
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")
    partial = Path(supervisor.config.worker_root) / "candidates" / request.worker_execution_id / "partial.bin"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"retain untrusted partial output")

    unresolved = supervisor.reconcile(request.worker_execution_id)
    assert unresolved.state == "UNRESOLVED"
    assert unresolved.error["code"] == "CANDIDATE_OR_RESULT_UNRESOLVED"
    interrupted = supervisor.resolve_interrupted(request.worker_execution_id)

    assert interrupted.state == "INTERRUPTED"
    assert interrupted.child_exit_code is None
    assert interrupted.candidate is None
    assert partial.read_bytes() == b"retain untrusted partial output"


def test_orphaned_execution_can_be_explicitly_interrupted_without_losing_failure_evidence(tmp_path, monkeypatch):
    _module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch, state_name="UNRESOLVED")
    state_path = execution / "execution_state.json"
    state = json.loads(state_path.read_text("utf-8"))
    state.update({
        "error": {"code": "ORPHAN_RECONCILIATION_REQUIRED", "message": "Original startup failure."},
        "child_exit_code": 1,
    })
    state_path.write_text(json.dumps(state), encoding="utf-8")
    partial = Path(supervisor.config.worker_root) / "candidates" / request.worker_execution_id / "partial.bin"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"retain partial evidence")

    reviewed = supervisor.reconcile(request.worker_execution_id)
    assert reviewed.state == "UNRESOLVED"
    assert reviewed.error["code"] == "CANDIDATE_OR_RESULT_UNRESOLVED"
    assert reviewed.child_exit_code == 1

    resolved = supervisor.resolve_interrupted(request.worker_execution_id)
    stored = json.loads(state_path.read_text("utf-8"))
    assert resolved.state == "INTERRUPTED"
    assert resolved.child_exit_code == 1
    assert stored["historical_error"] == {"code": "ORPHAN_RECONCILIATION_REQUIRED", "message": "Original startup failure."}
    assert stored["child_exit_code"] == 1
    assert partial.read_bytes() == b"retain partial evidence"


def test_orphaned_execution_with_live_owner_remains_unresolved(tmp_path, monkeypatch):
    module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch, state_name="UNRESOLVED")
    state_path = execution / "execution_state.json"
    state = json.loads(state_path.read_text("utf-8"))
    state["error"] = {"code": "ORPHAN_RECONCILIATION_REQUIRED", "message": "Original startup failure."}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(module, "_identity_is_alive", lambda _identity: True)

    with pytest.raises(WorkerError) as error:
        supervisor.resolve_interrupted(request.worker_execution_id)

    assert error.value.code == "WORKER_BUSY"
    assert json.loads(state_path.read_text("utf-8"))["error"]["code"] == "ORPHAN_RECONCILIATION_REQUIRED"


def test_prepared_launch_phase_proves_subprocess_was_not_created(tmp_path, monkeypatch):
    module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch, state_name="STARTING")
    state_path = execution / "execution_state.json"
    state = json.loads(state_path.read_text("utf-8"))
    state.update({"launch_phase": "PREPARED", "process_identity": None})
    state_path.write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(module, "_identity_is_alive", lambda identity: None if identity is None else False)

    receipt = supervisor.reconcile(request.worker_execution_id)

    assert receipt.state == "FAILED"
    assert receipt.error["code"] == "PROVEN_PRELAUNCH_REJECTION"
    assert receipt.child_exit_code is None
    assert json.loads(state_path.read_text("utf-8"))["recovery_basis"] == "immutable_execution_identity_and_pre_spawn_phase"


def test_spawn_requested_crash_window_remains_unresolved(tmp_path, monkeypatch):
    _module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch, state_name="UNRESOLVED")
    state_path = execution / "execution_state.json"
    state = json.loads(state_path.read_text("utf-8"))
    state.update({"launch_phase": "SPAWN_REQUESTED", "process_identity": None,
                  "error": {"code": "LAUNCH_OUTCOME_UNRESOLVED", "message": "Ambiguous spawn boundary."}})
    state_path.write_text(json.dumps(state), encoding="utf-8")

    receipt = supervisor.reconcile(request.worker_execution_id)

    assert receipt.state == "UNRESOLVED"
    assert receipt.error["code"] == "LAUNCH_OUTCOME_UNRESOLVED"
    assert receipt.child_exit_code is None


def test_prepared_launch_with_conflicting_candidate_evidence_is_not_rejected_as_prelaunch(tmp_path, monkeypatch):
    module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch, state_name="STARTING")
    state_path = execution / "execution_state.json"
    state = json.loads(state_path.read_text("utf-8"))
    state.update({"launch_phase": "PREPARED", "process_identity": None})
    state_path.write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(module, "_identity_is_alive", lambda identity: None if identity is None else False)
    (Path(supervisor.config.worker_root) / "candidates" / request.worker_execution_id).mkdir(parents=True)

    with pytest.raises(WorkerError) as error:
        supervisor.reconcile(request.worker_execution_id)

    assert error.value.code == "LAUNCH_EVIDENCE_CONFLICT"


def test_launch_namespace_rejection_persists_identity_bound_prelaunch_evidence(tmp_path, monkeypatch):
    module, supervisor, old_request, old_execution = _recovery_fixture(tmp_path, monkeypatch, state_name="RUNNING")
    managed = tmp_path / "managed"
    cache = tmp_path / "cache"
    managed.mkdir()
    cache.mkdir()
    worker_root = Path(supervisor.config.worker_root)
    monkeypatch.setattr(supervisor, "_validate_roots", lambda: (worker_root, managed, cache, Path(sys.executable), ()))
    monkeypatch.setattr(supervisor, "_parent_gate", lambda *_args: {
        "import_content_fingerprint": "1" * 64, "import_manifest_sha256": "2" * 64,
        "dataset_spec_fingerprint": "3" * 64, "policy_identity": "4" * 64,
    })

    with pytest.raises(WorkerError) as error:
        supervisor.launch("a" * 32, "b" * 32, worker_execution_id="c" * 32,
                          job_request_fingerprint="d" * 64)

    assert error.value.code == "UNRESOLVED_PREVIOUS_EXECUTION"
    intent_path = worker_root / "launch-intents" / ("c" * 32 + ".json")
    intent = json.loads(intent_path.read_text("utf-8"))
    assert intent["worker_execution_id"] == "c" * 32
    assert intent["phase"] == "NAMESPACE_REJECTED"
    assert intent["rejection_code"] == "UNRESOLVED_PREVIOUS_EXECUTION"
    assert not (worker_root / "executions" / ("c" * 32)).exists()
    assert json.loads((old_execution / "execution_state.json").read_text("utf-8"))["error"]["code"] == "ORPHAN_RECONCILIATION_REQUIRED"
    assert supervisor.verified_prelaunch_rejection("c" * 32, "d" * 64) == error.value.code


def test_prelaunch_intent_missing_mismatch_and_pending_evidence_are_not_trusted(tmp_path, monkeypatch):
    _module, supervisor, _request, _execution = _recovery_fixture(tmp_path, monkeypatch)
    worker_id = "c" * 32
    assert supervisor.verified_prelaunch_rejection(worker_id, "f" * 64) is None
    intent_path = Path(supervisor.config.worker_root) / "launch-intents" / (worker_id + ".json")
    intent_path.parent.mkdir(parents=True)
    record = {"schema": "inspectra-worker-launch-intent-v1", "worker_execution_id": worker_id,
              "request_fingerprint": "f" * 64, "job_request_fingerprint": "f" * 64,
              "namespace_id": supervisor._namespace_id,
              "phase": "NAMESPACE_CHECK_PENDING"}
    intent_path.write_text(json.dumps(record), encoding="utf-8")
    assert supervisor.verified_prelaunch_rejection(worker_id, "f" * 64) is None
    with pytest.raises(WorkerError) as error:
        supervisor.verified_prelaunch_rejection(worker_id, "e" * 64)
    assert error.value.code == "LAUNCH_EVIDENCE_IDENTITY_MISMATCH"


def test_prelaunch_rejection_refuses_conflicting_candidate_root(tmp_path, monkeypatch):
    _module, supervisor, _request, _execution = _recovery_fixture(tmp_path, monkeypatch)
    worker_id = "c" * 32
    root = Path(supervisor.config.worker_root)
    intent_root = root / "launch-intents"
    intent_root.mkdir(parents=True)
    (intent_root / f"{worker_id}.json").write_text(json.dumps({
        "schema": "inspectra-worker-launch-intent-v1", "worker_execution_id": worker_id,
        "request_fingerprint": "a" * 64, "job_request_fingerprint": "f" * 64,
        "namespace_id": supervisor._namespace_id, "phase": "NAMESPACE_REJECTED",
        "rejection_code": "UNRESOLVED_PREVIOUS_EXECUTION",
    }), encoding="utf-8")
    (root / "candidates" / worker_id).mkdir(parents=True)

    with pytest.raises(WorkerError) as error:
        supervisor.verified_prelaunch_rejection(worker_id, "f" * 64)

    assert error.value.code == "LAUNCH_EVIDENCE_CONFLICT"


def _prelaunch_rejection_evidence(supervisor, worker_id="c" * 32):
    root = Path(supervisor.config.worker_root)
    intent_root = root / "launch-intents"
    intent_root.mkdir(parents=True, exist_ok=True)
    (intent_root / f"{worker_id}.json").write_text(json.dumps({
        "schema": "inspectra-worker-launch-intent-v1", "worker_execution_id": worker_id,
        "request_fingerprint": "a" * 64, "job_request_fingerprint": "f" * 64,
        "namespace_id": supervisor._namespace_id, "phase": "NAMESPACE_REJECTED",
        "rejection_code": "UNRESOLVED_PREVIOUS_EXECUTION",
    }), encoding="utf-8")
    (root / "candidates").mkdir(exist_ok=True)
    return root / "candidates", root / "candidates" / worker_id


def test_prelaunch_rejection_accepts_explicitly_absent_candidate_root(tmp_path, monkeypatch):
    _module, supervisor, _request, _execution = _recovery_fixture(tmp_path, monkeypatch)
    _parent, candidate_root = _prelaunch_rejection_evidence(supervisor)

    assert not candidate_root.exists()
    assert supervisor.verified_prelaunch_rejection("c" * 32, "f" * 64) == "UNRESOLVED_PREVIOUS_EXECUTION"


@pytest.mark.parametrize("failure", [PermissionError("denied"), OSError("I/O failure")], ids=["permission", "io-error"])
def test_prelaunch_rejection_refuses_candidate_lstat_errors(tmp_path, monkeypatch, failure):
    _module, supervisor, _request, _execution = _recovery_fixture(tmp_path, monkeypatch)
    _parent, candidate_root = _prelaunch_rejection_evidence(supervisor)
    original_lstat = Path.lstat

    def failing_lstat(path):
        if path == candidate_root:
            raise failure
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", failing_lstat)
    with pytest.raises(WorkerError) as error:
        supervisor.verified_prelaunch_rejection("c" * 32, "f" * 64)
    assert error.value.code == "CANDIDATE_EVIDENCE_UNAVAILABLE"


def test_prelaunch_rejection_refuses_inaccessible_candidate_parent(tmp_path, monkeypatch):
    _module, supervisor, _request, _execution = _recovery_fixture(tmp_path, monkeypatch)
    candidate_parent, _candidate_root = _prelaunch_rejection_evidence(supervisor)
    original_lstat = Path.lstat

    def failing_lstat(path):
        if path == candidate_parent:
            raise PermissionError("synthetic inaccessible parent")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", failing_lstat)
    with pytest.raises(WorkerError) as error:
        supervisor.verified_prelaunch_rejection("c" * 32, "f" * 64)
    assert error.value.code == "CANDIDATE_EVIDENCE_UNAVAILABLE"


def test_explicit_interruption_refuses_result_or_completed_candidate_receipt(tmp_path, monkeypatch):
    _module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    (execution / "result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(WorkerError):
        supervisor.resolve_interrupted(request.worker_execution_id)
    assert json.loads((execution / "execution_state.json").read_text("utf-8"))["state"] == "UNRESOLVED"


def test_reconcile_ambiguous_process_identity_fails_closed(tmp_path, monkeypatch):
    module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "_identity_is_alive", lambda _identity: None)
    receipt = supervisor.reconcile(request.worker_execution_id)
    assert receipt.state == "UNRESOLVED"
    assert receipt.error["code"] == "PROCESS_OWNERSHIP_UNRESOLVED"
    assert receipt.child_exit_code is None


@pytest.mark.parametrize("missing_field", ["process_identity", "supervisor_identity"])
def test_reconcile_missing_process_owner_identity_fails_closed(tmp_path, monkeypatch, missing_field):
    module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "_identity_is_alive", lambda identity: False if isinstance(identity, dict) else None)
    state_path = execution / "execution_state.json"
    state = json.loads(state_path.read_text("utf-8"))
    state[missing_field] = None
    state_path.write_text(json.dumps(state), encoding="utf-8")

    receipt = supervisor.reconcile(request.worker_execution_id)

    assert receipt.state == "UNRESOLVED"
    assert receipt.error["code"] == "PROCESS_OWNERSHIP_UNRESOLVED"


def test_reconcile_conflicting_owner_liveness_fails_closed(tmp_path, monkeypatch):
    module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    state = json.loads((execution / "execution_state.json").read_text("utf-8"))
    process_identity = state["process_identity"]

    def conflicting(identity):
        return False if identity == process_identity else True

    monkeypatch.setattr(module, "_identity_is_alive", conflicting)
    before = (execution / "execution_state.json").read_bytes()

    with pytest.raises(WorkerError, match="still alive") as error:
        supervisor.reconcile(request.worker_execution_id)

    assert error.value.code == "WORKER_BUSY"
    assert (execution / "execution_state.json").read_bytes() == before


def test_reconcile_stale_dead_owner_does_not_infer_success(tmp_path, monkeypatch):
    _module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    receipt = supervisor.reconcile(request.worker_execution_id)

    assert receipt.state == "UNRESOLVED"
    assert receipt.candidate is None
    assert receipt.child_exit_code is None


@pytest.mark.skipif(os.name != "nt", reason="Windows process-open error handling is Windows-specific")
@pytest.mark.parametrize(("win_error", "expected"), [(5, None), (87, False)])
def test_process_identity_open_error_is_not_mistaken_for_death(monkeypatch, win_error, expected):
    import mvtec_system.training_worker as module

    class FakeWinTypes:
        HANDLE = object
        DWORD = object
        BOOL = object

    class FakeCtypes:
        @staticmethod
        def get_last_error(): return win_error

    class FakeKernel:
        @staticmethod
        def OpenProcess(*_args): return 0

    monkeypatch.setattr(module, "_win_kernel", lambda: (FakeCtypes, FakeWinTypes, FakeKernel()))
    assert module._identity_is_alive({"pid": 123, "creation_filetime": 456}) is expected


def test_missing_execution_state_blocks_namespace_reuse(tmp_path, monkeypatch):
    _module, supervisor, _request_obj, _execution = _recovery_fixture(tmp_path, monkeypatch)
    orphan = Path(supervisor.config.worker_root) / "executions" / ("d" * 32)
    orphan.mkdir()
    with pytest.raises(WorkerError) as error:
        supervisor._assert_namespace_reconciled(Path(supervisor.config.worker_root))
    assert error.value.code == "UNRESOLVED_PREVIOUS_EXECUTION"


def test_inspection_does_not_trust_success_state_without_result_and_candidate(tmp_path, monkeypatch):
    _module, _supervisor, request, _execution = _recovery_fixture(tmp_path, monkeypatch, state_name="SUCCEEDED")
    with pytest.raises(WorkerError) as error:
        inspect_worker(Path(_supervisor.config.worker_root), request.worker_execution_id)
    assert error.value.code == "SUCCESS_RESULT_MISSING"


def _passed_result(request: TrainingWorkerRequest, *, worker_id=None, fingerprint=None, status="passed", completion="complete", candidate_relative_path=None):
    return {
        "schema_version": RESULT_SCHEMA,
        "worker_execution_id": worker_id or request.worker_execution_id,
        "request_fingerprint": fingerprint or request.request_fingerprint,
        "import_id": request.import_id,
        "validation_id": request.validation_id,
        "expected_import_content_fingerprint": request.expected_import_content_fingerprint,
        "expected_dataset_spec_fingerprint": request.expected_dataset_spec_fingerprint,
        "orchestrator_result": {
            "status": status,
            "completion_state": completion,
            "execution_id": "e" * 32,
            "import_id": request.import_id,
            "validation_id": request.validation_id,
            "dataset_spec_fingerprint": request.expected_dataset_spec_fingerprint,
            "deployment_authorized": False,
            "error": {"code": "CONTROLLED_FAILURE", "message": "Synthetic contract fixture."} if status == "failed" else None,
        },
        "candidate_relative_path": candidate_relative_path,
    }


@pytest.mark.parametrize(
    "case",
    [
        "missing_request", "missing_state", "malformed_request", "malformed_state",
        "duplicate_nested_result_key", "unsupported_request_schema", "unsupported_state_schema",
        "unsupported_result_schema", "invalid_execution_id", "state_fingerprint_mismatch",
        "result_worker_identity_mismatch", "successful_exit_without_candidate",
        "failure_with_forged_complete_flag", "interruption_with_forged_complete_flag", "success_flag_without_candidate",
    ],
)
def test_reconcile_adversarial_durable_record_matrix(tmp_path, monkeypatch, case):
    _module, supervisor, request, execution = _recovery_fixture(tmp_path, monkeypatch)
    state_path = execution / "execution_state.json"
    request_path = execution / "request.json"
    result_path = execution / "result.json"
    state = json.loads(state_path.read_text("utf-8"))
    req = json.loads(request_path.read_text("utf-8"))
    if case == "missing_request": request_path.unlink()
    elif case == "missing_state": state_path.unlink()
    elif case == "malformed_request": request_path.write_text('{"schema_version":"broken"', encoding="utf-8")
    elif case == "malformed_state": state_path.write_text('{"state":"RUNNING"', encoding="utf-8")
    elif case == "unsupported_request_schema":
        req["schema_version"] = "future-request-v99"
        request_path.write_text(json.dumps(req), encoding="utf-8")
    elif case == "unsupported_state_schema":
        state["schema_version"] = "future-state-v99"
        state_path.write_text(json.dumps(state), encoding="utf-8")
    elif case == "invalid_execution_id":
        with pytest.raises(WorkerError, match="generated 32-character"):
            supervisor.reconcile("../" + request.worker_execution_id)
        return
    elif case == "state_fingerprint_mismatch":
        state["request_fingerprint"] = "1" * 64
        state_path.write_text(json.dumps(state), encoding="utf-8")
    else:
        payload = _passed_result(request, candidate_relative_path="candidates/" + ("e" * 32))
        if case == "duplicate_nested_result_key":
            result_path.write_text('{"orchestrator_result":{"state":{"x":1,"x":2}}}', encoding="utf-8")
        elif case == "unsupported_result_schema":
            payload["schema_version"] = "future-result-v99"
            result_path.write_text(json.dumps(payload), encoding="utf-8")
        elif case == "result_worker_identity_mismatch":
            payload["worker_execution_id"] = "9" * 32
            result_path.write_text(json.dumps(payload), encoding="utf-8")
        elif case in {"failure_with_forged_complete_flag", "interruption_with_forged_complete_flag", "success_flag_without_candidate"}:
            if case == "failure_with_forged_complete_flag":
                payload = _passed_result(request, status="failed", completion="complete")
            elif case == "interruption_with_forged_complete_flag":
                payload = _passed_result(request, status="failed", completion="complete")
                payload["orchestrator_result"]["error"] = {"code": "STOP_REQUESTED", "message": "Controlled interruption fixture."}
            state["state"] = "SUCCEEDED"
            if case == "interruption_with_forged_complete_flag":
                state["state"] = "INTERRUPTED"
            state_path.write_text(json.dumps(state), encoding="utf-8")
            result_path.write_text(json.dumps(payload), encoding="utf-8")
        elif case == "successful_exit_without_candidate":
            state["child_exit_code"] = 0
            state_path.write_text(json.dumps(state), encoding="utf-8")
            result_path.write_text(json.dumps(payload), encoding="utf-8")
    if case in {"duplicate_nested_result_key", "unsupported_result_schema", "result_worker_identity_mismatch", "successful_exit_without_candidate", "failure_with_forged_complete_flag", "interruption_with_forged_complete_flag", "success_flag_without_candidate"}:
        pass
    elif case not in {"missing_request", "missing_state", "malformed_request", "malformed_state"}:
        state_path.write_text(json.dumps(state), encoding="utf-8")

    try:
        receipt = supervisor.reconcile(request.worker_execution_id)
        assert receipt.state != "SUCCEEDED", case
        if case == "interruption_with_forged_complete_flag":
            assert receipt.state == "INTERRUPTED"
    except WorkerError:
        pass
    if state_path.exists():
        try:
            persisted = json.loads(state_path.read_text("utf-8"))
        except json.JSONDecodeError:
            persisted = None
        assert persisted is None or persisted.get("state") != "SUCCEEDED", case


@pytest.mark.skipif(os.name != "nt", reason="PID creation identity semantics are Windows-specific")
def test_pid_reuse_creation_identity_mismatch_is_not_live():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), shell=False)
    try:
        identity = _process_identity(child)
        wrong = dict(identity, creation_filetime=identity["creation_filetime"] + 1)
        assert _identity_is_alive(identity) is True
        assert _identity_is_alive(wrong) is False
    finally:
        child.terminate()
        child.wait(timeout=5)


@pytest.mark.skipif(os.name == "nt", reason="POSIX procfs process identity is Linux-specific")
def test_posix_process_identity_checks_start_ticks_and_boot_id():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        identity = _process_identity(child)
        assert identity["pid"] == child.pid
        assert isinstance(identity["start_ticks"], int)
        assert isinstance(identity["boot_id"], str)
        assert _identity_is_alive(identity) is True
        assert _identity_is_alive(identity | {"start_ticks": identity["start_ticks"] + 1}) is False
        assert _identity_is_alive(identity | {"boot_id": "mismatched-boot"}) is False
    finally:
        child.kill()
        child.wait(timeout=5)


@pytest.mark.skipif(os.name == "nt", reason="Linux procfs RSS is Linux-specific")
def test_posix_rss_probe_and_unsupported_os_memory_cap(tmp_path):
    assert isinstance(_working_set(os.getpid()), int)
    assert _working_set(0x7FFFFFFF) is None
    supervisor = WorkerSupervisor(
        WorkerSupervisorConfig(
            worker_root=tmp_path / "workers", managed_root=tmp_path / "managed",
            torch_hub_cache=tmp_path / "cache", protected_roots=(),
            os_process_memory_limit_bytes=1024,
        )
    )
    with pytest.raises(WorkerError) as error:
        supervisor._validate_roots()
    assert error.value.code == "UNSUPPORTED_PROCESS_MEMORY_LIMIT"


@pytest.mark.skipif(os.name == "nt", reason="POSIX process identity is Linux-specific")
def test_posix_process_group_refuses_mismatched_identity_without_signaling(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    identity = _process_identity(child)
    group = _PosixProcessGroup(child, identity | {"start_ticks": identity["start_ticks"] + 1})
    try:
        with pytest.raises(WorkerError, match="ownership could not be confirmed"):
            group.terminate()
        assert child.poll() is None
    finally:
        child.kill()
        child.wait(timeout=5)


@pytest.mark.skipif(os.name == "nt", reason="POSIX subprocess session options are Linux-specific")
def test_posix_spawn_preserves_unicode_and_whitespace_argv(tmp_path):
    directory = tmp_path / "spaced snow 雪"
    directory.mkdir()
    supervisor = WorkerSupervisor(
        WorkerSupervisorConfig(
            worker_root=directory / "workers", managed_root=directory / "managed",
            torch_hub_cache=directory / "cache", protected_roots=(),
        )
    )
    argument = str(directory / "argument with spaces ☃.txt")
    output_file = directory / "argv result.json"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    code = "import json,sys; open(sys.argv[1],'w',encoding='utf-8').write(json.dumps(sys.argv[2:]))"
    process = supervisor._spawn([sys.executable, "-c", code, str(output_file), argument], repo=directory, env=env)
    process.wait(timeout=5)
    assert process.returncode == 0
    assert json.loads(output_file.read_text(encoding="utf-8")) == [argument]


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups are Linux-specific")
def test_posix_process_group_termination_kills_children_that_ignore_sigterm(tmp_path):
    pid_file = tmp_path / "child pid 雪だるま.txt"
    child_code = (
        "import os,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "open(os.environ['CHILD_PID_FILE'],'w').write(str(os.getpid())); time.sleep(30)"
    )
    leader_code = (
        "import os,subprocess,sys,time; "
        "subprocess.Popen([sys.executable,'-c',sys.argv[1]],env=os.environ.copy()); time.sleep(30)"
    )
    env = dict(os.environ, CHILD_PID_FILE=str(pid_file))
    leader = subprocess.Popen(
        [sys.executable, "-c", leader_code, child_code], env=env,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    group = _PosixProcessGroup(leader, _process_identity(leader))
    try:
        deadline = time.monotonic() + 5
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pid_file.exists(), "fixture child did not start"
        child_pid = int(pid_file.read_text(encoding="utf-8"))
        group.terminate()
        assert leader.poll() is not None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                state = Path(f"/proc/{child_pid}/stat").read_text(encoding="ascii").split(") ", 1)[1][0]
            except FileNotFoundError:
                break
            if state == "Z":
                break
            time.sleep(0.05)
        else:
            pytest.fail("owned child remained active after process-group termination")
    finally:
        if leader.poll() is None:
            group.terminate()


def test_wait_returns_unresolved_when_process_has_exited():
    from types import SimpleNamespace

    receipt = SimpleNamespace(state="UNRESOLVED")
    handle = SimpleNamespace(
        poll=lambda: receipt,
        supervisor=SimpleNamespace(config=SimpleNamespace(monitor_interval_seconds=0.01)),
    )
    started = time.monotonic()
    result = TrainingWorkerHandle.wait(handle, timeout=2.0)
    elapsed = time.monotonic() - started

    assert result is receipt
    assert elapsed < 0.25
