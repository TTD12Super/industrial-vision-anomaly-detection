"""Bounded, attempt-scoped progress views over durable training worker events."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

from .training_jobs import AuthorizationContext, JobError, TrainingJobManager


_SECRET_LABEL_RE = re.compile(r"(?i)token|password|secret|api[_-]?key|authorization")
_ABSOLUTE_PATH_RE = re.compile(r"(?i)(?<![\w])(?:[a-z]:[\\/]|\\\\|/(?!/))[^\r\n]*")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[^\s,;]+")


def _safe_text(value: Any, limit: int = 512) -> str:
    text = str(value or "")[:limit]
    if "\r" in text and text.replace("\r\n", "").find("\r") >= 0:
        return "[REDACTED]"
    output: list[str] = []
    for line in text.splitlines(keepends=True) or [text]:
        body = line[:-1] if line.endswith("\n") else line
        newline = "\n" if line.endswith("\n") else ""
        redacted = False
        for match in _SECRET_LABEL_RE.finditer(body):
            end = match.end()
            while end < len(body) and (body[end].isalnum() or body[end] in "_-"):
                end += 1
            if end < len(body) and body[end] in "\"'":
                end += 1
            while end < len(body) and body[end] in " \t":
                end += 1
            if end >= len(body) or body[end] not in ":=":
                continue
            value = end + 1
            while value < len(body) and body[value] in " \t":
                value += 1
            output.append(body[:value] + "[REDACTED]" + newline)
            redacted = True
            break
        if not redacted:
            output.append(line)
    text = "".join(output)
    text = _BEARER_RE.sub("Bearer [REDACTED]", text)
    return _ABSOLUTE_PATH_RE.sub("[PATH]", text)


@dataclass(frozen=True)
class ProgressEvent:
    sequence: int
    event_type: str
    timestamp_utc: str | None
    stage: str | None
    status: str | None
    processed_items: int | None
    total_items: int | None
    message: str | None
    failure_code: str | None


@dataclass(frozen=True)
class TrainingProgressSnapshot:
    job_id: str
    attempt_id: str | None
    attempt_number: int | None
    worker_execution_id: str | None
    job_state: str
    attempt_state: str | None
    current_stage: str | None
    completed_stages: tuple[str, ...]
    cursor: int
    events: tuple[ProgressEvent, ...]
    next_cursor: int | None
    events_truncated: bool
    started_at_utc: str | None
    elapsed_seconds: float | None
    progress_mode: str
    progress_percent: int | None
    failure: dict[str, str] | None
    candidate_reference: str | None


class TrainingProgressService:
    """Read job-scoped progress without loading unbounded event or log files."""

    def __init__(self, manager: TrainingJobManager, *, maximum_event_file_bytes: int = 8 * 1024 * 1024,
                 maximum_page_size: int = 200) -> None:
        if type(maximum_event_file_bytes) is not int or maximum_event_file_bytes < 1:
            raise ValueError("maximum_event_file_bytes must be a positive integer")
        if type(maximum_page_size) is not int or not 1 <= maximum_page_size <= 1000:
            raise ValueError("maximum_page_size must be between 1 and 1000")
        self.manager = manager
        self.maximum_event_file_bytes = maximum_event_file_bytes
        self.maximum_page_size = maximum_page_size

    def get_progress(self, context: AuthorizationContext, job_id: str, *, attempt_id: str | None = None,
                     after_sequence: int = 0, limit: int = 100) -> TrainingProgressSnapshot:
        if type(after_sequence) is not int or after_sequence < 0:
            raise JobError("INVALID_PROGRESS_CURSOR", "Progress cursor must be a nonnegative integer.")
        if type(limit) is not int or not 1 <= limit <= self.maximum_page_size:
            raise JobError("INVALID_PROGRESS_PAGE", "Progress page size is outside the configured bound.")
        record = self.manager.get(context, job_id)
        attempts = record.attempts
        if attempt_id is None:
            attempt = attempts[-1] if attempts else None
        else:
            attempt = next((item for item in attempts if item["attempt_id"] == attempt_id), None)
            if attempt is None:
                raise JobError("ATTEMPT_NOT_FOUND", "Training attempt was not found for this job.")

        if attempt is None:
            return TrainingProgressSnapshot(record.job_id, None, None, None, record.state, None, None, (),
                                            after_sequence, (), None, False, record.submitted_at_utc,
                                            0.0, "indeterminate", None, None, None)

        worker_id = attempt.get("worker_execution_id")
        if not isinstance(worker_id, str) or len(worker_id) != 32 or any(char not in "0123456789abcdef" for char in worker_id):
            raise JobError("INVALID_WORKER_REFERENCE", "Persisted worker reference is invalid; progress is unavailable.")
        worker_root = Path(self.manager.supervisor.config.worker_root).resolve(strict=False)
        executions_root = worker_root / "executions"
        if executions_root.is_symlink() or (hasattr(Path, "is_junction") and executions_root.is_junction()):
            raise JobError("UNSAFE_WORKER_REFERENCE", "Worker execution storage is redirected.")
        execution_dir = executions_root / worker_id
        try:
            if not executions_root.resolve(strict=False).is_relative_to(worker_root) or not execution_dir.resolve(strict=False).is_relative_to(executions_root.resolve(strict=False)):
                raise JobError("UNSAFE_WORKER_REFERENCE", "Worker progress reference is outside its managed root.")
        except OSError as exc:
            raise JobError("UNSAFE_WORKER_REFERENCE", "Worker progress reference is unavailable.") from exc
        event_path = execution_dir / "events.jsonl"
        state_path = execution_dir / "execution_state.json"
        events, truncated = self._read_events(event_path, worker_id, execution_dir)
        selected = tuple(event for event in events if event.sequence > after_sequence)[:limit]
        current_stage = None
        completed: list[str] = []
        failure = None
        candidate_reference = None
        for event in events:
            if event.event_type == "stage" and event.stage:
                if event.status == "started":
                    current_stage = event.stage
                elif event.status == "completed":
                    if event.stage not in completed:
                        completed.append(event.stage)
                    if current_stage == event.stage:
                        current_stage = None
                elif event.status == "failed":
                    current_stage = event.stage
                    failure = {"code": _safe_text(event.failure_code, 96),
                               "message": _safe_text(event.message)}
        if _safe_regular_file(state_path, execution_dir):
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if state.get("worker_execution_id") == worker_id:
                    current_stage = current_stage or _safe_text(state.get("latest_stage"), 128) or None
                    error = state.get("error")
                    if failure is None and isinstance(error, dict):
                        failure = {"code": _safe_text(error.get("code"), 96),
                                   "message": _safe_text(error.get("message"))}
                    candidate = state.get("candidate")
                    if isinstance(candidate, dict):
                        candidate_reference = _safe_text(candidate.get("candidate_id"), 128) or None
            except (OSError, UnicodeError, json.JSONDecodeError):
                pass

        started = attempt.get("created_at_utc")
        elapsed = _elapsed_seconds(started, attempt.get("completed_at_utc") or record.updated_at_utc)
        verified = attempt.get("candidate_integrity") == "verified"
        percent = 100 if record.state == "SUCCEEDED" and verified else None
        mode = "verified_terminal" if percent == 100 else "stage_or_indeterminate"
        next_cursor = (selected[-1].sequence if selected and
                       any(event.sequence > selected[-1].sequence for event in events) else None)
        return TrainingProgressSnapshot(
            record.job_id, attempt["attempt_id"], attempt.get("ordinal"), worker_id, record.state,
            attempt.get("state"), current_stage, tuple(completed), after_sequence,
            selected, next_cursor, truncated, started, elapsed, mode, percent, failure,
            candidate_reference,
        )

    def get_bounded_log(self, context: AuthorizationContext, job_id: str, *, attempt_id: str | None = None,
                        maximum_bytes: int = 64 * 1024) -> str:
        if type(maximum_bytes) is not int or not 1 <= maximum_bytes <= 1024 * 1024:
            raise JobError("INVALID_LOG_BOUND", "Log byte limit must be between 1 byte and 1 MiB.")
        record = self.manager.get(context, job_id)
        attempts = record.attempts
        attempt = (attempts[-1] if attempt_id is None and attempts else
                   next((item for item in attempts if item["attempt_id"] == attempt_id), None))
        if attempt is None:
            if attempt_id is not None:
                raise JobError("ATTEMPT_NOT_FOUND", "Training attempt was not found for this job.")
            return ""
        worker_id = attempt["worker_execution_id"]
        if not isinstance(worker_id, str) or len(worker_id) != 32 or any(char not in "0123456789abcdef" for char in worker_id):
            raise JobError("INVALID_WORKER_REFERENCE", "Persisted worker reference is invalid; log is unavailable.")
        worker_root = Path(self.manager.supervisor.config.worker_root).resolve(strict=False)
        executions_root = worker_root / "executions"
        if executions_root.is_symlink() or (hasattr(Path, "is_junction") and executions_root.is_junction()):
            raise JobError("UNSAFE_WORKER_REFERENCE", "Worker execution storage is redirected.")
        execution_dir = executions_root / worker_id
        try:
            if not executions_root.resolve(strict=False).is_relative_to(worker_root) or not execution_dir.resolve(strict=False).is_relative_to(executions_root.resolve(strict=False)):
                raise JobError("UNSAFE_WORKER_REFERENCE", "Worker log reference is outside its managed root.")
        except OSError as exc:
            raise JobError("UNSAFE_WORKER_REFERENCE", "Worker log reference is unavailable.") from exc
        path = execution_dir / "worker.log"
        if not _safe_regular_file(path, execution_dir):
            return ""
        if path.is_symlink() or (hasattr(Path, "is_junction") and path.is_junction()):
            raise JobError("UNSAFE_WORKER_REFERENCE", "Worker log reference is redirected.")
        try:
            with path.open("rb") as stream:
                stream.seek(0, 2)
                size = stream.tell()
                offset = max(0, size - maximum_bytes)
                stream.seek(offset)
                if offset:
                    # A tail beginning in the middle of a record may omit its
                    # credential/path label. Drop that partial record whole.
                    prefix = stream.readline(maximum_bytes + 1)
                    if not prefix.endswith(b"\n"):
                        return "[earlier log content omitted]\n[partial diagnostic record omitted]"
                    payload = stream.read(max(0, maximum_bytes - len(prefix)))
                else:
                    payload = stream.read(maximum_bytes)
        except FileNotFoundError:
            return ""
        except OSError as exc:
            raise JobError("LOG_UNAVAILABLE", "Worker log could not be read safely.") from exc
        # Legacy or tampered log bytes are untrusted. In particular, malformed
        # UTF-8 may split a credential label and defeat the second-layer redactor.
        # Never expose an ambiguous record or a partial multi-byte sequence.
        safe_lines = []
        for raw_line in payload.splitlines():
            try:
                safe_lines.append(_safe_text(raw_line.decode("utf-8", errors="strict"), 2048))
            except UnicodeDecodeError:
                safe_lines.append("[diagnostic record omitted: invalid UTF-8]")
        text = "\\n".join(safe_lines)
        if size > maximum_bytes:
            text = "[earlier log content omitted]\n" + text
        return text

    def _read_events(self, path: Path, worker_id: str, execution_dir: Path) -> tuple[tuple[ProgressEvent, ...], bool]:
        if not _safe_regular_file(path, execution_dir):
            return (), False
        parsed: dict[int, ProgressEvent] = {}
        consumed = 0
        truncated = False
        try:
            with path.open("rb") as stream:
                while True:
                    raw = stream.readline(64 * 1024 + 1)
                    if not raw:
                        break
                    consumed += len(raw)
                    if consumed > self.maximum_event_file_bytes or len(raw) > 64 * 1024:
                        truncated = True
                        break
                    if not raw.endswith(b"\n"):
                        truncated = True
                        break
                    try:
                        item = json.loads(raw.decode("utf-8"))
                    except (UnicodeError, json.JSONDecodeError):
                        continue
                    if not isinstance(item, dict) or item.get("worker_execution_id") != worker_id:
                        continue
                    sequence = item.get("sequence")
                    if type(sequence) is not int or sequence <= 0:
                        continue
                    kind = item.get("event_type")
                    if not isinstance(kind, str):
                        continue
                    processed = item.get("processed_items")
                    total = item.get("total_items")
                    processed = processed if type(processed) is int and processed >= 0 else None
                    total = total if type(total) is int and total >= 0 else None
                    if total is not None and processed is not None and processed > total:
                        processed = total = None
                    parsed.setdefault(sequence, ProgressEvent(
                        sequence, kind[:64], _safe_text(item.get("timestamp_utc"), 64) or None,
                        _safe_text(item.get("stage"), 128) or None,
                        _safe_text(item.get("status"), 64) or None,
                        processed, total, _safe_text(item.get("message")) or None,
                        _safe_text(item.get("failure_code"), 96) or None,
                    ))
        except OSError:
            return (), False
        return tuple(parsed[key] for key in sorted(parsed)), truncated


def _elapsed_seconds(start: Any, end: Any) -> float | None:
    from datetime import datetime
    try:
        first = datetime.fromisoformat(start.replace("Z", "+00:00"))
        last = datetime.fromisoformat(end.replace("Z", "+00:00"))
        return max(0.0, (last - first).total_seconds())
    except (AttributeError, TypeError, ValueError):
        return None


def _safe_regular_file(path: Path, expected_root: Path) -> bool:
    try:
        if path.is_symlink() or (hasattr(Path, "is_junction") and path.is_junction()):
            return False
        if not path.is_file():
            return False
        return path.resolve(strict=True).is_relative_to(expected_root.resolve(strict=True))
    except OSError:
        return False


def progress_to_dict(snapshot: TrainingProgressSnapshot) -> dict[str, Any]:
    return asdict(snapshot)
