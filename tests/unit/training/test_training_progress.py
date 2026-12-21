import json
from pathlib import Path

import pytest

from mvtec_system.training_jobs import JobError, JobState
from mvtec_system.training_progress import TrainingProgressService
from tests.unit.training.test_training_jobs import _context, _manager, _request, _Receipt


def _append(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        stream.write(json.dumps(value).encode() + b"\n")


def test_progress_is_attempt_scoped_deduplicated_ordered_and_cursor_bounded(tmp_path):
    manager, repository, supervisor = _manager(tmp_path)
    supervisor.config = type("Config", (), {"worker_root": tmp_path / "worker-root"})()
    context = _context()
    job = manager.submit(context, _request())
    first = manager.dispatch_next(context)
    first_attempt = first.attempts[0]
    first_worker = first_attempt["worker_execution_id"]
    base = supervisor.config.worker_root / "executions" / first_worker / "events.jsonl"
    event = {"worker_execution_id": first_worker, "event_type": "stage", "timestamp_utc": "2026-12-02T00:00:00Z",
             "stage": "encoder_initialization", "status": "started"}
    _append(base, event | {"sequence": 2})
    _append(base, event | {"sequence": 1, "status": "completed"})
    _append(base, event | {"sequence": 2})  # duplicate sequence does not override first event
    _append(base, {"worker_execution_id": first_worker, "sequence": "bad", "event_type": "stage"})
    with base.open("ab") as stream:
        stream.write(b'{"partial":')

    service = TrainingProgressService(manager, maximum_event_file_bytes=4096, maximum_page_size=2)
    page = service.get_progress(context, job.job_id, limit=1)
    assert page.attempt_id == first_attempt["attempt_id"]
    assert page.worker_execution_id == first_worker
    assert page.current_stage == "encoder_initialization"
    assert page.completed_stages == ("encoder_initialization",)
    assert len(page.events) == 1 and page.events[0].sequence == 1
    assert page.next_cursor == 1
    assert page.events_truncated is True
    next_page = service.get_progress(context, job.job_id, after_sequence=page.next_cursor, limit=2)
    assert [item.sequence for item in next_page.events] == [2]

    failed = _Receipt(first_worker, "FAILED", error={"code": "CONTROLLED_FAILURE", "message": "token=private"})
    supervisor.receipts[first_worker] = failed
    manager._handles.pop(first_worker, None)
    manager._persist_receipt(job.job_id, first_attempt["attempt_id"], JobState.FAILED.value, failed)
    manager.retry(context, job.job_id)
    second = manager.dispatch_next(context)
    second_attempt = second.attempts[-1]
    second_worker = second_attempt["worker_execution_id"]
    second_events = supervisor.config.worker_root / "executions" / second_worker / "events.jsonl"
    _append(second_events, {"worker_execution_id": second_worker, "sequence": 1, "event_type": "stage",
                            "stage": "resource_preflight", "status": "started"})
    current = service.get_progress(context, job.job_id, limit=2)
    assert current.attempt_id == second_attempt["attempt_id"]
    assert current.worker_execution_id == second_worker
    historical = service.get_progress(context, job.job_id, attempt_id=first_attempt["attempt_id"], limit=2)
    assert historical.worker_execution_id == first_worker
    assert all(event.stage != "resource_preflight" for event in historical.events)


def test_bounded_logs_redact_secrets_and_absolute_paths(tmp_path):
    manager, _repository, supervisor = _manager(tmp_path)
    supervisor.config = type("Config", (), {"worker_root": tmp_path / "worker-root"})()
    context = _context()
    job = manager.submit(context, _request())
    running = manager.dispatch_next(context)
    attempt = running.attempts[0]
    log = supervisor.config.worker_root / "executions" / attempt["worker_execution_id"] / "worker.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("token=secret-value at C:\\Users\\Private\\model.bin and /srv/private/model.bin\n" + "x" * 200, encoding="utf-8")
    service = TrainingProgressService(manager)
    output = service.get_bounded_log(context, job.job_id, maximum_bytes=96)
    assert len(output.encode("utf-8")) <= 140
    assert "secret-value" not in output
    assert "C:\\Users" not in output
    assert "/srv/private/model.bin" not in output
    with pytest.raises(JobError):
        service.get_progress(context, job.job_id, after_sequence=-1)


def test_bounded_logs_redact_authorization_and_space_containing_paths(tmp_path):
    manager, _repository, supervisor = _manager(tmp_path)
    supervisor.config = type("Config", (), {"worker_root": tmp_path / "worker-root"})()
    context = _context()
    job = manager.submit(context, _request())
    running = manager.dispatch_next(context)
    attempt = running.attempts[0]
    log = supervisor.config.worker_root / "executions" / attempt["worker_execution_id"] / "worker.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        'Authorization: Bearer synthetic.token.value\n'
        'password="synthetic phrase with spaces"\n'
        'at C:\\Users\\Synthetic User\\private model.bin\n'
        'at \\\\server\\share name\\private model.bin\n'
        'at /mnt/private data/model.bin\n', encoding="utf-8",
    )
    output = TrainingProgressService(manager).get_bounded_log(context, job.job_id, maximum_bytes=1024)
    for value in (
        "synthetic.token.value", "synthetic phrase", "Synthetic User", "share name", "private data",
    ):
        assert value not in output


def test_bounded_log_tail_omits_record_when_starting_inside_legacy_secret(tmp_path):
    manager, _repository, supervisor = _manager(tmp_path)
    supervisor.config = type("Config", (), {"worker_root": tmp_path / "worker-root"})()
    context = _context()
    job = manager.submit(context, _request())
    running = manager.dispatch_next(context)
    attempt = running.attempts[0]
    log = supervisor.config.worker_root / "executions" / attempt["worker_execution_id"] / "worker.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(b"password=" + b"x" * 100 + b"LegacyTailCredential" + b"y" * 100)
    output = TrainingProgressService(manager).get_bounded_log(context, job.job_id, maximum_bytes=24)
    assert "LegacyTailCredential" not in output
    assert "partial diagnostic record omitted" in output


@pytest.mark.parametrize("invalid_record", [
    b"pass\\xffword=synthetic-secret-value\\n",
    b"Authoriz\\xffation: Bearer synthetic-secret-value\\n",
    b"safe=ok\\npass\\xe2\\x82word=synthetic-secret-value\\n",
])
def test_bounded_log_omits_invalid_utf8_secret_labels_at_api_boundary(tmp_path, invalid_record):
    manager, _repository, supervisor = _manager(tmp_path)
    supervisor.config = type("Config", (), {"worker_root": tmp_path / "worker-root"})()
    context = _context()
    job = manager.submit(context, _request())
    running = manager.dispatch_next(context)
    attempt = running.attempts[0]
    log = supervisor.config.worker_root / "executions" / attempt["worker_execution_id"] / "worker.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    # Simulates legacy or tampered log bytes bypassing worker-side sanitization.
    log.write_bytes(invalid_record)
    output = TrainingProgressService(manager).get_bounded_log(context, job.job_id, maximum_bytes=1024)
    assert "synthetic-secret-value" not in output
    assert "[diagnostic record omitted: invalid UTF-8]" in output


def test_bounded_log_invalid_utf8_does_not_hide_valid_neighboring_records(tmp_path):
    manager, _repository, supervisor = _manager(tmp_path)
    supervisor.config = type("Config", (), {"worker_root": tmp_path / "worker-root"})()
    context = _context()
    job = manager.submit(context, _request())
    running = manager.dispatch_next(context)
    attempt = running.attempts[0]
    log = supervisor.config.worker_root / "executions" / attempt["worker_execution_id"] / "worker.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(b"safe diagnostic\\npass\\xffword=synthetic-secret-value\\nsafe follow-up\\n")
    output = TrainingProgressService(manager).get_bounded_log(context, job.job, maximum_bytes=1024)
    assert "synthetic-secret-value" not in output
    assert "safe diagnostic" in output and "safe follow-up" in output
    assert output.count("[diagnostic record omitted: invalid UTF-8]") == 1
