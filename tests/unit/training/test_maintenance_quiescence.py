from dataclasses import replace
import json
from pathlib import Path

import pytest

from mvtec_system.maintenance_quiescence import (
    ProcessObservation,
    QuiescenceEvidenceError,
    capture_storage_identity,
    create_certificate,
    verify_certificate,
)


def _evidence(tmp_path, *, processes=(), complete=True):
    root = tmp_path / "workers"
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    storage = capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")
    observation = ProcessObservation("boot-1", "2026-12-22T00:00:00Z", "c" * 64, complete, tuple(processes))
    certificate = create_certificate(
        job_id="d" * 32, attempt_id="e" * 32, worker_execution_id="a" * 32,
        namespace="prod", request_fingerprint="b" * 64, storage_identity=storage,
        state_fingerprint="f" * 64, observation=observation,
    )
    return root, storage, observation, certificate


def _verify(certificate, storage, *, boot="boot-1", snapshot="c" * 64, **overrides):
    values = dict(job_id="d" * 32, attempt_id="e" * 32, worker_execution_id="a" * 32,
                  namespace="prod", request_fingerprint="b" * 64, storage_identity=storage,
                  state_fingerprint="f" * 64, current_boot_id=boot,
                  current_process_snapshot_sha256=snapshot)
    values.update(overrides)
    return verify_certificate(certificate, **values)


def test_valid_identity_bound_quiescence_evidence_verifies(tmp_path):
    _root, storage, _observation, cert = _evidence(tmp_path)
    assert _verify(cert, storage)


@pytest.mark.parametrize("processes,complete", [
    (({"pid": 41, "ppid": 1, "role": "worker"},), True),
    (({"pid": 42, "ppid": 41, "role": "descendant"},), True),
    ((), False),
])
def test_live_unknown_or_descendant_process_blocks_certificate(tmp_path, processes, complete):
    root = tmp_path / "workers"
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    storage = capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")
    observation = ProcessObservation("boot-1", "2026-12-22T00:00:00Z", "c" * 64, complete, processes)
    with pytest.raises(QuiescenceEvidenceError):
        create_certificate(job_id="d" * 32, attempt_id="e" * 32, worker_execution_id="a" * 32,
                           namespace="prod", request_fingerprint="b" * 64, storage_identity=storage,
                           state_fingerprint="f" * 64, observation=observation)


@pytest.mark.parametrize("field,value", [
    ("job_id", "0" * 32), ("attempt_id", "0" * 32), ("worker_execution_id", "0" * 32),
    ("namespace", "other"), ("request_fingerprint", "0" * 64),
    ("storage_identity", "0" * 64), ("state_fingerprint", "0" * 64),
])
def test_identity_mismatch_invalidates_certificate(tmp_path, field, value):
    _root, storage, _observation, cert = _evidence(tmp_path)
    assert not _verify(cert, storage, **{field: value})


def test_malformed_or_tampered_certificate_fails_closed(tmp_path):
    _root, storage, _observation, cert = _evidence(tmp_path)
    assert not _verify(None, storage)
    assert not _verify(replace(cert, certificate_sha256="0" * 64), storage)
    with pytest.raises(QuiescenceEvidenceError):
        create_certificate(job_id="bad", attempt_id="e" * 32, worker_execution_id="a" * 32,
                           namespace="prod", request_fingerprint="b" * 64, storage_identity=storage,
                           state_fingerprint="f" * 64,
                           observation=ProcessObservation("boot-1", "now", "c" * 64, True, ()))


def test_restart_or_changed_process_snapshot_invalidates_certificate(tmp_path):
    _root, storage, _observation, cert = _evidence(tmp_path)
    assert not _verify(cert, storage, boot="boot-2")
    assert not _verify(cert, storage, snapshot="0" * 64)
    assert not _verify(cert, storage, state_fingerprint="0" * 64)


@pytest.mark.parametrize("leaf", ["candidate", "result", "mismatched-execution"])
def test_conflicting_execution_candidate_or_result_evidence_blocks_capture(tmp_path, leaf):
    root = tmp_path / "workers"
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    execution = root / "executions" / ("a" * 32)
    if leaf == "candidate":
        (root / "candidates" / ("a" * 32)).mkdir()
    elif leaf == "mismatched-execution":
        execution.mkdir()
        (execution / "request.json").write_text(json.dumps({"worker_execution_id": "0" * 32,
            "request_fingerprint": "b" * 64}), encoding="utf-8")
        (execution / "execution_state.json").write_text(json.dumps({"worker_execution_id": "a" * 32,
            "request_fingerprint": "b" * 64}), encoding="utf-8")
    else:
        execution.mkdir()
        if leaf == "result":
            (execution / "result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(QuiescenceEvidenceError):
        capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")


def test_storage_redirect_or_inaccessible_parent_fails_closed(tmp_path):
    root = tmp_path / "workers"
    root.mkdir()
    (root / "executions").write_text("not a directory", encoding="utf-8")
    (root / "candidates").mkdir()
    with pytest.raises(QuiescenceEvidenceError):
        capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")


@pytest.mark.parametrize("failure", [PermissionError("denied"), OSError("I/O error")])
def test_inaccessible_storage_parent_fails_closed(tmp_path, monkeypatch, failure):
    root = tmp_path / "workers"
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    target = root / "executions"
    original_lstat = Path.lstat

    def failing_lstat(path):
        if path == target:
            raise failure
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", failing_lstat)
    with pytest.raises(QuiescenceEvidenceError):
        capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")


def test_redirected_storage_parent_fails_closed(tmp_path, monkeypatch):
    root = tmp_path / "workers"
    target = tmp_path / "redirect-target"
    target.mkdir()
    (root / "executions").mkdir(parents=True)
    (root / "candidates").mkdir()
    original_resolve = Path.resolve

    def redirected_resolve(path, *args, **kwargs):
        if path.name == "executions":
            return target
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirected_resolve)
    with pytest.raises(QuiescenceEvidenceError):
        capture_storage_identity(root, "a" * 32, "b" * 64, "test-ebs-uuid")
