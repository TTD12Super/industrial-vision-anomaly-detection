"""Cross-process admission gate for coordinated EC2 lifecycle operations.

The gate uses two POSIX flock files. An admission lock serializes the brief
OPEN check with a host shutdown transition; an active-work shared lock remains
held until the complete request or background operation has finished. The
host first writes CLOSING while holding the admission lock, then waits for an
exclusive active-work lock. This closes the check-then-shutdown race without
relying on process names, CPU utilization, or container health.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
try:
    import fcntl
except ImportError:  # Import remains available for Windows development/test tooling.
    fcntl = None  # type: ignore[assignment]
import json
import os
from pathlib import Path
import stat
import tempfile
import time
from typing import Callable, Iterator


class LifecycleGateError(RuntimeError):
    """Gate state could not be safely read or changed."""


class LifecycleClosed(LifecycleGateError):
    """New work is not admitted while a safe stop is pending."""


class LifecycleGate:
    SCHEMA = "inspectra-lifecycle-admission-v1"

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.admission_path = self.root / "admission.lock"
        self.active_path = self.root / "active.lock"
        self.state_path = self.root / "state.json"

    @staticmethod
    def _flock(fd: int, operation: int) -> None:
        if fcntl is None:
            raise LifecycleGateError("lifecycle file locking requires POSIX flock support")
        fcntl.flock(fd, operation)

    @staticmethod
    def _open_lock(path: Path) -> int:
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags, 0o660)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                os.close(fd)
                raise LifecycleGateError("lifecycle lock is not a regular file")
            if info.st_uid == getattr(os, "geteuid", lambda: info.st_uid)():
                os.fchmod(fd, 0o660)
                info = os.fstat(fd)
            mode = stat.S_IMODE(info.st_mode)
            if os.name == "posix" and (mode & 0o060 != 0o060 or mode & 0o007):
                os.close(fd)
                raise LifecycleGateError("lifecycle lock permissions are too restrictive or too broad")
            return fd
        except OSError as exc:
            raise LifecycleGateError("lifecycle lock is unavailable") from exc

    def _read_state(self) -> dict[str, object]:
        try:
            info = self.state_path.lstat()
            if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
                raise LifecycleGateError("lifecycle state is redirected or not a regular file")
            mode = stat.S_IMODE(info.st_mode)
            if os.name == "posix" and (mode & 0o040 != 0o040 or mode & 0o007):
                raise LifecycleGateError("lifecycle state permissions are invalid")
            value = json.loads(self.state_path.read_text(encoding="utf-8"))
        except LifecycleGateError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise LifecycleGateError("lifecycle state is missing or invalid") from exc
        if (not isinstance(value, dict) or value.get("schema") != self.SCHEMA
                or value.get("status") not in {"OPEN", "CLOSING"}):
            raise LifecycleGateError("lifecycle state schema or status is invalid")
        if value["status"] == "CLOSING":
            for key in ("request_id", "requested_at_utc", "expires_at_utc"):
                if not isinstance(value.get(key), str) or not value[key]:
                    raise LifecycleGateError("pending shutdown request is incomplete")
            if value.get("purpose") not in {"scheduled_shutdown", "release_maintenance", "startup_failed"}:
                raise LifecycleGateError("pending lifecycle purpose is invalid")
        return value

    def state(self) -> dict[str, object]:
        fd = self._open_lock(self.admission_path)
        try:
            self._flock(fd, fcntl.LOCK_SH if fcntl is not None else 0)
            return self._read_state()
        finally:
            os.close(fd)

    @contextmanager
    def admit(self) -> Iterator[None]:
        """Admit one request/operation and hold an active lease until exit."""
        admission_fd = self._open_lock(self.admission_path)
        active_fd: int | None = None
        try:
            self._flock(admission_fd, fcntl.LOCK_EX if fcntl is not None else 0)
            state = self._read_state()
            if state["status"] != "OPEN":
                raise LifecycleClosed("Inspectra is closing for its approved maintenance window")
            active_fd = self._open_lock(self.active_path)
            self._flock(active_fd, fcntl.LOCK_SH if fcntl is not None else 0)
        except BaseException:
            if active_fd is not None:
                os.close(active_fd)
            raise
        finally:
            os.close(admission_fd)
        try:
            yield
        finally:
            if active_fd is not None:
                os.close(active_fd)

    @contextmanager
    def admit_internal(self, *, purposes: set[str]) -> Iterator[None]:
        """Lease narrow startup reconciliation during a drained release only."""
        admission_fd = self._open_lock(self.admission_path)
        active_fd: int | None = None
        try:
            self._flock(admission_fd, fcntl.LOCK_EX if fcntl is not None else 0)
            state = self._read_state()
            if (state["status"] != "OPEN"
                    and not (state["status"] == "CLOSING" and state.get("purpose") in purposes)):
                raise LifecycleClosed("internal lifecycle operation is not authorized in the current state")
            active_fd = self._open_lock(self.active_path)
            self._flock(active_fd, fcntl.LOCK_SH if fcntl is not None else 0)
        except BaseException:
            if active_fd is not None:
                os.close(active_fd)
            raise
        finally:
            os.close(admission_fd)
        try:
            yield
        finally:
            if active_fd is not None:
                os.close(active_fd)

    def begin_close(self, request_id: str, requested_at: datetime, expires_at: datetime,
                    *, purpose: str = "scheduled_shutdown") -> dict[str, object]:
        """Atomically close admission; replace only an expired scheduled request."""
        if purpose not in {"scheduled_shutdown", "release_maintenance", "startup_failed"}:
            raise LifecycleGateError("lifecycle purpose is invalid")
        if (requested_at.tzinfo is None or requested_at.utcoffset() is None
                or expires_at.tzinfo is None or expires_at.utcoffset() is None):
            raise LifecycleGateError("lifecycle request timestamps must include a timezone")
        requested_at_utc = requested_at.astimezone(timezone.utc)
        expires_at_utc = expires_at.astimezone(timezone.utc)
        fd = self._open_lock(self.admission_path)
        try:
            self._flock(fd, fcntl.LOCK_EX if fcntl is not None else 0)
            current = self._read_state()
            if current["status"] == "CLOSING":
                if current.get("purpose") != "scheduled_shutdown" or purpose != "scheduled_shutdown":
                    return current
                try:
                    current_expiry = datetime.fromisoformat(
                        str(current["expires_at_utc"]))
                    if current_expiry.tzinfo is None or current_expiry.utcoffset() is None:
                        raise ValueError("timezone is missing")
                    current_expiry = current_expiry.astimezone(timezone.utc)
                except (TypeError, ValueError) as exc:
                    raise LifecycleGateError("scheduled shutdown expiry is invalid") from exc
                if current_expiry > requested_at_utc:
                    return current
            state: dict[str, object] = {
                "schema": self.SCHEMA,
                "status": "CLOSING",
                "request_id": request_id,
                "purpose": purpose,
                "requested_at_utc": requested_at_utc.isoformat(),
                "expires_at_utc": expires_at_utc.isoformat(),
            }
            self._write_state(state)
            return state
        finally:
            os.close(fd)

    def set_open(self, *, allow_missing: bool = False) -> None:
        """Open admission only when explicitly called by controlled host lifecycle."""
        fd = self._open_lock(self.admission_path)
        try:
            self._flock(fd, fcntl.LOCK_EX if fcntl is not None else 0)
            if allow_missing and not self.state_path.exists():
                if self.state_path.is_symlink():
                    raise LifecycleGateError("lifecycle state path is redirected")
            else:
                self._read_state()  # Missing/corrupt state is never silently initialized.
            self._write_state({"schema": self.SCHEMA, "status": "OPEN", "request_id": None,
                               "purpose": None, "requested_at_utc": None, "expires_at_utc": None})
        finally:
            os.close(fd)

    def set_open_when_idle(self, *, expected_purpose: str, check_idle: Callable[[], None],
                           timeout: float = 5.0, expected_request_id: str | None = None) -> None:
        """Atomically validate idleness and reopen in the normal lock order.

        Holding admission before active matches ``admit``. Once the active
        exclusive lock is held, no leased work remains and no new work can
        pass the admission mutex until OPEN is durably published.
        """
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        admission_fd = self._open_lock(self.admission_path)
        active_fd: int | None = None
        active_locked = False
        try:
            self._flock(admission_fd, fcntl.LOCK_EX if fcntl is not None else 0)
            state = self._read_state()
            if (state.get("status") != "CLOSING" or state.get("purpose") != expected_purpose
                    or (expected_request_id is not None and state.get("request_id") != expected_request_id)):
                raise LifecycleGateError("lifecycle close request changed before safe reopening")
            active_fd = self._open_lock(self.active_path)
            deadline = time.monotonic() + timeout
            while True:
                try:
                    self._flock(active_fd, (fcntl.LOCK_EX | fcntl.LOCK_NB)
                                if fcntl is not None else 0)
                    active_locked = True
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise LifecycleGateError("active work did not drain before safe reopening")
                    time.sleep(0.05)
            check_idle()
            self._write_state({"schema": self.SCHEMA, "status": "OPEN", "request_id": None,
                               "purpose": None, "requested_at_utc": None, "expires_at_utc": None})
        finally:
            if active_fd is not None:
                if active_locked and fcntl is not None:
                    fcntl.flock(active_fd, fcntl.LOCK_UN)
                os.close(active_fd)
            os.close(admission_fd)

    def _write_state(self, state: dict[str, object]) -> None:
        if self.state_path.is_symlink():
            raise LifecycleGateError("lifecycle state path is redirected")
        encoded = (json.dumps(state, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        fd = -1
        name = ""
        try:
            fd, name = tempfile.mkstemp(prefix=".state-", dir=self.root)
            os.fchmod(fd, 0o660)
            with os.fdopen(fd, "wb", closefd=True) as stream:
                fd = -1
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.state_path)
            if os.name == "posix":
                directory_fd = os.open(self.root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        except OSError as exc:
            raise LifecycleGateError("lifecycle state could not be published safely") from exc
        finally:
            if fd >= 0:
                os.close(fd)
            if name and os.path.exists(name):
                os.unlink(name)

    @contextmanager
    def active_lease(self) -> Iterator[None]:
        """Acquire a long-running worker lease only while admission is OPEN."""
        with self.admit():
            fd = self._open_lock(self.active_path)
            try:
                self._flock(fd, fcntl.LOCK_SH if fcntl is not None else 0)
            except BaseException:
                os.close(fd)
                raise
        try:
            yield
        finally:
            os.close(fd)
