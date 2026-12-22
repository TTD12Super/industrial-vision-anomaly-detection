"""Bounded host controller for EventBridge/SSM initiated safe shutdown.

This is a request-and-recheck design: SSM only records a short request and
starts a local systemd timer. The timer closes API admission, waits for shared
work leases, checks durable training state, and powers off only in the night
window. It never signals or force-terminates workload processes.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import subprocess
import sys
import time as monotonic_time
from zoneinfo import ZoneInfo

SOURCE_ROOT = Path("/opt/inspectra/releases/task4-9-training-safe-shutdown")
STORAGE_ROOT = Path("/mnt/inspectra")
STORAGE_UUID = "1d6ae6a8-a402-4ce7-b90b-6d8c732fe976"
GATE_ROOT = STORAGE_ROOT / "state/management/lifecycle"
JOBS_DB = STORAGE_ROOT / "state/management/jobs.sqlite"
RELEASE_LOCK = Path("/run/lock/inspectra-release.lock")
APP_UNIT = "inspectra-app.service"
MONGO_UNIT = "inspectra-mongodb.service"
TUNNEL_UNIT = "inspectra-cloudflared.service"
BACKEND_CONTAINER = "inspectra-task2-2-backend-1"
TZ = ZoneInfo("Asia/Ho_Chi_Minh")
ACTIVE_STATES = {"STARTING", "RUNNING", "CANCEL_REQUESTED", "UNRESOLVED"}
KNOWN_STATES = ACTIVE_STATES | {"QUEUED", "SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT", "INTERRUPTED"}
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}$")
ORDINARY_MAINTENANCE_ID = "release-maintenance"
LIFECYCLE_PROBE = (
    "import os\n"
    "from backend.middleware.lifecycle_admission import LifecycleAdmissionMiddleware\n"
    "from pathlib import Path\n"
    "main_source = Path('/app/backend/main.py').read_text(encoding='utf-8')\n"
    "assert 'app.add_middleware(LifecycleAdmissionMiddleware' in main_source\n"
    "assert os.environ.get('INSPECTRA_DEPLOYMENT_MODE') == 'protected_cloud'\n"
    "assert os.environ.get('INSPECTRA_LIFECYCLE_ROOT') == '/var/lib/inspectra/management/lifecycle'\n"
)


class SafeStopError(RuntimeError):
    pass


def _gate_class():
    path = SOURCE_ROOT / "backend/services/lifecycle_admission.py"
    spec = importlib.util.spec_from_file_location("inspectra_lifecycle_gate", path)
    if spec is None or spec.loader is None:
        raise SafeStopError("shared lifecycle gate implementation is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LifecycleGate


def _run(args: list[str], timeout: float, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SafeStopError("a bounded host lifecycle command failed") from exc
    if check and result.returncode:
        raise SafeStopError("a required host lifecycle command returned failure")
    return result


def _check_storage() -> None:
    result = _run(["/bin/bash", str(SOURCE_ROOT / "deployment/storage-preflight.sh"),
                   "check", str(STORAGE_ROOT), "1d6ae6a8-a402-4ce7-b90b-6d8c732fe976"],
                  timeout=20, check=False)
    if result.returncode:
        raise SafeStopError("persistent EBS mount preflight failed")


def _verify_lifecycle_image(backend_ref: str, env_file: Path, *, maintenance: bool = False) -> None:
    probe = LIFECYCLE_PROBE
    if maintenance:
        probe += (
            "from scripts.verify_maintenance_quiescence import main as verify_quiescence\n"
            "from mvtec_system.training_jobs import TrainingJobManager\n"
            "assert callable(verify_quiescence)\n"
            "assert callable(TrainingJobManager.certify_maintenance_quiescence)\n"
            "assert callable(TrainingJobManager.verify_maintenance_quiescence)\n"
        )
    result = _run([
        "docker", "run", "--rm", "--network", "none", "--read-only", "--user", "10001:10001",
        "--cap-drop=ALL", "--security-opt", "no-new-privileges:true", "--memory", "512m",
        "--cpus", "1", "--pids-limit", "64",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m,uid=10001,gid=10001,mode=1777",
        "--env-file", str(env_file), "--env",
        "INSPECTRA_DEPLOYMENT_MODE=protected_cloud", "--env",
        "INSPECTRA_LIFECYCLE_ROOT=/var/lib/inspectra/management/lifecycle",
        "--entrypoint", "python", backend_ref, "-c", probe,
    ], timeout=35, check=False)
    if result.returncode:
        if maintenance:
            raise SafeStopError("Backend image lacks the required maintenance-quiescence runtime")
        raise SafeStopError("Backend image does not provide the protected-cloud lifecycle gate")


def _checkpoint_backend_ref() -> str:
    checkpoint = STORAGE_ROOT / ".inspectra-release-state/releases.json"
    try:
        if checkpoint.is_symlink() or not checkpoint.is_file():
            raise SafeStopError("release checkpoint is unavailable or redirected")
        data = json.loads(checkpoint.read_text(encoding="utf-8"))
        ref = data["current"]["backend"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SafeStopError("release checkpoint cannot verify the running lifecycle image") from exc
    if not isinstance(ref, str) or not re.fullmatch(
            r"ghcr\.io/ttd12super/inspectra-backend@sha256:[a-f0-9]{64}", ref):
        raise SafeStopError("release checkpoint Backend digest is invalid")
    return ref


def _verify_checkpoint_lifecycle_image() -> None:
    _verify_lifecycle_image(_checkpoint_backend_ref(), Path("/etc/inspectra/compose.env"))


def _verify_running_backend_gate() -> None:
    ref = _checkpoint_backend_ref()
    identity = _run([
        "docker", "inspect", "--format", "{{.State.Running}}|{{.Config.Image}}", BACKEND_CONTAINER,
    ], timeout=8, check=False)
    if identity.returncode or identity.stdout.strip() != f"true|{ref}":
        raise SafeStopError("running Backend does not match the accepted lifecycle image checkpoint")
    probe = _run([
        "docker", "exec", "--user", "10001:10001", BACKEND_CONTAINER,
        "python", "-c", LIFECYCLE_PROBE,
    ], timeout=25, check=False)
    if probe.returncode:
        raise SafeStopError("running Backend does not enforce protected-cloud lifecycle admission")


def _window(now: datetime) -> bool:
    local = now.astimezone(TZ).timetz().replace(tzinfo=None)
    return time(8, 0) <= local < time(20, 0)


def _next_open(now: datetime) -> datetime:
    local = now.astimezone(TZ)
    day = local.date() + (timedelta(days=1) if local.timetz().replace(tzinfo=None) >= time(20, 0) else timedelta())
    return datetime.combine(day, time(8, 0), TZ)


def _acquire_release(timeout: float = 20.0) -> int:
    try:
        fd = os.open(RELEASE_LOCK, os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o660)
    except OSError as exc:
        raise SafeStopError("release/start lock is unavailable") from exc
    deadline = monotonic_time.monotonic() + timeout
    while monotonic_time.monotonic() < deadline:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            monotonic_time.sleep(0.2)
    os.close(fd)
    raise SafeStopError("release/start operation did not finish before the bounded deadline")


_TRAINING_STATE_QUERY = """import json, sqlite3, sys
try:
    uri = __import__('pathlib').Path(sys.argv[1]).resolve(strict=True).as_uri() + '?mode=ro'
    connection = sqlite3.connect(uri, uri=True, timeout=3.0)
    try:
        rows = connection.execute('SELECT DISTINCT state FROM jobs').fetchall()
    finally:
        connection.close()
    print(json.dumps({'ok': True, 'states': [row[0] for row in rows]}))
except (sqlite3.Error, OSError) as exc:
    code = getattr(exc, 'sqlite_errorcode', None)
    name = getattr(exc, 'sqlite_errorname', None)
    if code is None and isinstance(exc, sqlite3.OperationalError) and str(exc) == 'unable to open database file':
        code, name = 14, 'SQLITE_CANTOPEN'
    elif code is None and isinstance(exc, sqlite3.DatabaseError) and str(exc) == 'file is not a database':
        code, name = 26, 'SQLITE_NOTADB'
    print(json.dumps({'ok': False, 'exception_class': type(exc).__name__,
                      'sqlite_errorcode': code, 'sqlite_errorname': name,
                      'operation': 'SELECT_DISTINCT_STATE'}))
    raise SystemExit(1)
"""


def _training_state() -> tuple[str, ...]:
    if not JOBS_DB.is_file() or JOBS_DB.is_symlink():
        print("safe-stop diagnostic stage=training_state.validate exception_class=FileNotFoundError operation=verify_database_path",
              file=sys.stderr)
        raise SafeStopError("durable training state is missing or redirected")
    try:
        database = JOBS_DB.resolve(strict=True)
        if os.name == "nt":
            command = [sys.executable, "-c", _TRAINING_STATE_QUERY, str(database)]
        elif os.geteuid() == 0:
            command = ["/usr/bin/setpriv", "--reuid=10001", "--regid=10001",
                       "--clear-groups", "--", sys.executable, "-c", _TRAINING_STATE_QUERY, str(database)]
        elif os.geteuid() == 10001:
            command = [sys.executable, "-c", _TRAINING_STATE_QUERY, str(database)]
        else:
            raise SafeStopError("durable training-state reader requires host root or UID 10001")
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, timeout=10, check=False)
    except subprocess.TimeoutExpired as exc:
        print("safe-stop diagnostic stage=training_state.query exception_class=TimeoutExpired operation=SELECT_DISTINCT_STATE",
              file=sys.stderr)
        raise SafeStopError("durable training state query exceeded its deadline") from exc
    except (OSError, UnicodeError) as exc:
        print(f"safe-stop diagnostic stage=training_state.query exception_class={type(exc).__name__} operation=launch_read_only_reader",
              file=sys.stderr)
        raise SafeStopError("durable training state reader could not be started") from exc
    try:
        payload = json.loads(result.stdout)
    except (json.JSONDecodeError, UnicodeError):
        print(f"safe-stop diagnostic stage=training_state.result exception_class=ReaderProcessFailure "
              f"reader_exit_code={result.returncode} operation=parse_state_summary",
              file=sys.stderr)
        raise SafeStopError("durable training state reader returned invalid output")
    if result.returncode or not isinstance(payload, dict) or payload.get("ok") is not True:
        exception = str(payload.get("exception_class", "ReaderFailure"))
        code = payload.get("sqlite_errorcode")
        name = payload.get("sqlite_errorname")
        operation = str(payload.get("operation", "SELECT_DISTINCT_STATE"))
        print(f"safe-stop diagnostic stage=training_state.query exception_class={exception} "
              f"sqlite_errorcode={code if code is not None else 'none'} "
              f"sqlite_errorname={name if name is not None else 'none'} operation={operation}",
              file=sys.stderr)
        raise SafeStopError("durable training state could not be read")
    rows = payload.get("states")
    if not isinstance(rows, list) or any(not isinstance(state, str) for state in rows):
        print("safe-stop diagnostic stage=training_state.result exception_class=InvalidReaderOutput operation=validate_state_summary",
              file=sys.stderr)
        raise SafeStopError("durable training state reader returned invalid state values")
    states = tuple(sorted(rows))
    if any(state not in KNOWN_STATES for state in states):
        print("safe-stop diagnostic stage=training_state.validate exception_class=UnknownDurableState operation=validate_state_values",
              file=sys.stderr)
        raise SafeStopError("durable training state contains an unknown status")
    return states


def _assert_training_maintenance_safe(states: tuple[str, ...], *, offline: bool = False) -> None:
    if {"STARTING", "RUNNING", "CANCEL_REQUESTED"}.intersection(states):
        raise SafeStopError("active training work prevents maintenance")
    if "UNRESOLVED" not in states and not offline:
        return
    if offline:
        ref = _checkpoint_backend_ref()
        prefix = [
            "docker", "run", "--rm", "--pull", "never", "--network", "none",
            "--read-only", "--user", "10001:10001", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges:true",
            "--mount", f"type=bind,source={STORAGE_ROOT / 'state'},target=/var/lib/inspectra",
            "--mount", "type=bind,source=/etc/inspectra/recovery-authority,target=/run/inspectra-recovery-authority,readonly",
            "--env-file", "/etc/inspectra/compose.env", "--env", "INSPECTRA_DEPLOYMENT_MODE=protected_cloud",
            "--env", "INSPECTRA_TRAINING_MANAGEMENT_ROOT=/var/lib/inspectra/management",
            "--env", "INSPECTRA_TRAINING_DINO_CACHE_DIR=/var/cache/inspectra/torch/hub",
            "--entrypoint", "python", ref,
        ]
    else:
        prefix = ["docker", "exec", "--user", "10001:10001", BACKEND_CONTAINER, "python"]
    result = _run([*prefix, "/app/scripts/verify_maintenance_quiescence.py",
                   "--storage-uuid", STORAGE_UUID, "--host-gate-fenced"], timeout=20, check=False)
    try:
        payload = json.loads(result.stdout)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise SafeStopError("unresolved training state has no verifiable maintenance disposition") from exc
    if (result.returncode or not isinstance(payload, dict) or payload.get("ok") is not True
            or type(payload.get("verified_unresolved")) is not int
            or payload["verified_unresolved"] < int("UNRESOLVED" in states)):
        raise SafeStopError("unresolved training state failed maintenance certificate revalidation")


def _require_durable_idle() -> None:
    _assert_training_maintenance_safe(_training_state())


def _require_start_idle() -> None:
    if os.path.lexists("/etc/inspectra/recovery-authority"):
        _assert_training_maintenance_safe(_training_state(), offline=True)
    else:
        _require_durable_idle()


def _wait_active_idle(gate, timeout: float = 300.0) -> bool:
    fd = gate._open_lock(gate.active_path)
    deadline = monotonic_time.monotonic() + timeout
    try:
        while monotonic_time.monotonic() < deadline:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                monotonic_time.sleep(0.5)
                continue
            states = _training_state()
            try:
                _assert_training_maintenance_safe(states)
            except SafeStopError:
                return False
            return True
        return False
    finally:
        os.close(fd)


def initialize() -> int:
    if os.geteuid() != 0:
        raise SafeStopError("initial lifecycle setup requires root")
    try:
        _check_storage()
    except SafeStopError:
        raise SafeStopError("EBS storage preflight failed; lifecycle state was not initialized")
    if not GATE_ROOT.parent.is_dir() or GATE_ROOT.parent.is_symlink():
        raise SafeStopError("persistent management root is unavailable or redirected")
    if GATE_ROOT.is_symlink():
        raise SafeStopError("lifecycle directory is redirected")
    GATE_ROOT.mkdir(mode=0o2770, exist_ok=True)
    if (GATE_ROOT / "state.json").exists() or (GATE_ROOT / "state.json").is_symlink():
        raise SafeStopError("lifecycle state already exists; initialization will not overwrite it")
    os.chown(GATE_ROOT, 10001, 10001)
    os.chmod(GATE_ROOT, 0o2770)
    gate = _gate_class()(GATE_ROOT)
    gate.set_open(allow_missing=True)
    print("Lifecycle admission initialized OPEN; persistent state remains on EBS.")
    return 0


def request(request_id: str | None = None) -> int:
    _check_storage()
    _verify_running_backend_gate()
    now = datetime.now(TZ)
    if _window(now):
        raise SafeStopError("scheduled shutdown requests are not accepted during the operating window")
    request_id = request_id or (
        f"scheduler-{now.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    if not ID_RE.fullmatch(request_id):
        raise SafeStopError("shutdown request identifier is invalid")
    lock_fd = _acquire_release()
    try:
        # Arm the local recheck before closing admission. A failed timer start
        # must never strand the application behind a closed gate.
        _run(["systemctl", "start", "inspectra-safe-stop.timer"], timeout=15)
        gate = _gate_class()(GATE_ROOT)
        state = gate.begin_close(request_id, now, _next_open(now), purpose="scheduled_shutdown")
        if state.get("purpose") != "scheduled_shutdown":
            raise SafeStopError("a non-scheduled maintenance gate is already closed")
    finally:
        os.close(lock_fd)
    print(f"Safe-stop request recorded ({state['status']}); local bounded rechecks are scheduled.")
    return 0


def recover_start() -> int:
    """Reopen only during the day or after expiry, with durable state readable."""
    gate = _gate_class()(GATE_ROOT)
    state = gate.state()
    if state["status"] == "CLOSING":
        purpose = str(state.get("purpose"))
        if purpose not in {"scheduled_shutdown", "startup_failed"}:
            raise SafeStopError("release maintenance requires explicit operator reconciliation before startup")
        now = datetime.now(TZ)
        expiry = datetime.fromisoformat(str(state["expires_at_utc"])).astimezone(TZ)
        if not (_window(now) or now >= expiry):
            raise SafeStopError("an unexpired night shutdown request prevents application startup")
        gate.set_open_when_idle(expected_purpose=purpose, check_idle=_require_start_idle, timeout=2)
    elif state["status"] != "OPEN":
        raise SafeStopError("lifecycle gate state is invalid")
    return 0


def fail_start() -> int:
    gate = _gate_class()(GATE_ROOT)
    now = datetime.now(TZ)
    if gate.state().get("status") == "OPEN":
        gate.begin_close("startup-failed", now, _next_open(now), purpose="startup_failed")
    if not _wait_active_idle(gate, timeout=60):
        raise SafeStopError("partial startup has active work; automatic container cleanup is refused")
    _assert_training_maintenance_safe(_training_state())
    return 0


def _require_ordinary_gate(state: dict[str, object], *, allow_open: bool = False) -> None:
    if state["status"] == "OPEN":
        fields = ("purpose", "request_id", "requested_at_utc", "expires_at_utc")
        if allow_open and all(key in state and state[key] is None for key in fields):
            return
        raise SafeStopError("ordinary release requires a valid open gate or its own maintenance gate")
    if state.get("purpose") != "release_maintenance" or state.get("request_id") != ORDINARY_MAINTENANCE_ID:
        raise SafeStopError("another lifecycle request owns admission; ordinary release refused")
    try:
        requested_at = datetime.fromisoformat(str(state["requested_at_utc"]))
        expires_at = datetime.fromisoformat(str(state["expires_at_utc"]))
        if requested_at.utcoffset() is None or expires_at.utcoffset() is None or expires_at <= requested_at:
            raise ValueError("invalid maintenance times")
    except (KeyError, ValueError) as exc:
        raise SafeStopError("ordinary release maintenance timestamps are invalid") from exc


def require_ordinary_admission() -> int:
    """Check admission ownership while the deployment caller holds the release lock."""
    _require_ordinary_gate(_gate_class()(GATE_ROOT).state(), allow_open=True)
    return 0


def maintenance_begin() -> int:
    """Close admission and drain work before release.sh replaces containers."""
    _verify_running_backend_gate()
    gate = _gate_class()(GATE_ROOT)
    _require_ordinary_gate(gate.state(), allow_open=True)
    now = datetime.now(TZ)
    state = gate.begin_close(ORDINARY_MAINTENANCE_ID, now, now + timedelta(hours=2), purpose="release_maintenance")
    _require_ordinary_gate(state)
    if not _wait_active_idle(gate, timeout=300):
        raise SafeStopError("active work or unresolved training state prevents release maintenance")
    _assert_training_maintenance_safe(_training_state())
    return 0


def open_admission() -> int:
    _verify_checkpoint_lifecycle_image()
    gate = _gate_class()(GATE_ROOT)
    _require_ordinary_gate(gate.state())
    gate.set_open_when_idle(expected_purpose="release_maintenance", check_idle=_require_durable_idle,
                            timeout=2, expected_request_id=ORDINARY_MAINTENANCE_ID)
    return 0


def open_forward_admission(epoch: str) -> int:
    if not re.fullmatch(r"[a-f0-9]{64}", epoch):
        raise SafeStopError("forward admission requires the exact epoch")
    state_root = STORAGE_ROOT / ".inspectra-release-state"
    if os.path.lexists(state_root / "transaction.json"):
        raise SafeStopError("the forward recovery transaction is pending")
    receipt = state_root / "forward-commit.json"
    checkpoint = state_root / "releases.json"
    for path in (receipt, checkpoint):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or stat.S_IMODE(info.st_mode) != 0o600:
            raise SafeStopError("forward commit evidence is not protected")
    commit = json.loads(receipt.read_text(encoding="utf-8"))
    if (commit["forward_epoch"] != epoch
            or json.loads(checkpoint.read_text(encoding="utf-8")) != {"current": commit["candidate"], "previous": None}):
        raise SafeStopError("the forward commit differs from the checkpoint")
    _verify_running_backend_gate()
    gate = _gate_class()(GATE_ROOT)

    def verify(*, authority_only: bool = False) -> None:
        argv = ["docker", "exec", "--user", "10001:10001", BACKEND_CONTAINER,
                "python", "/app/scripts/verify_maintenance_quiescence.py", "--storage-uuid", STORAGE_UUID,
                "--recovery-epoch", epoch, "--host-gate-fenced"]
        if authority_only:
            argv.append("--authority-only")
        result = _run(argv, timeout=25, check=False)
        if result.returncode or json.loads(result.stdout).get("ok") is not True:
            raise SafeStopError("forward authority or durable idle state could not be revalidated")

    state = gate.state()
    if state.get("status") == "OPEN":
        verify(authority_only=True)
        fd = os.open(GATE_ROOT, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return 0
    if state.get("purpose") != "release_maintenance" or state.get("request_id") != "release-j-" + epoch:
        raise SafeStopError("the closed gate belongs to a different operation")
    gate.set_open_when_idle(expected_purpose="release_maintenance", check_idle=verify, timeout=2,
                            expected_request_id="release-j-" + epoch)
    return 0


def require_forward_closed(epoch: str) -> int:
    state = _gate_class()(GATE_ROOT).state()
    if (not re.fullmatch(r"[a-f0-9]{64}", epoch) or state.get("status") != "CLOSING"
            or state.get("purpose") != "release_maintenance" or state.get("request_id") != "release-j-" + epoch):
        raise SafeStopError("cold replay requires the exact closed forward gate")
    return 0


def _cancel_expired(gate) -> int:
    release_fd = _acquire_release(timeout=20)
    should_start_app = False
    try:
        state = gate.state()
        if state.get("purpose") != "scheduled_shutdown":
            raise SafeStopError("non-scheduled maintenance gate requires operator recovery")
        # Recheck the time after serializing with release/start operations.
        now = datetime.now(TZ)
        if not (_window(now) or now >= datetime.fromisoformat(str(state["expires_at_utc"])).astimezone(TZ)):
            return 0
        fd = gate._open_lock(gate.active_path)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # A current operation still owns a live lease. At the opening
            # boundary cancel the shutdown request; no process is interrupted.
            gate.set_open()
            print("Expired shutdown request cleared; active work continues without interruption.")
            return 0
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            gate.set_open_when_idle(expected_purpose="scheduled_shutdown", check_idle=_require_start_idle,
                                    timeout=2)
            should_start_app = True
        finally:
            os.close(fd)
    finally:
        os.close(release_fd)
    # Do not hold the shared release lock while systemd starts the app unit;
    # its ExecStart path acquires that same lock.
    if should_start_app:
        if _run(["systemctl", "is-active", "--quiet", APP_UNIT], timeout=8, check=False).returncode:
            _run(["systemctl", "start", APP_UNIT], timeout=600)
        print("Expired shutdown request cleared at the operating-window boundary.")
    return 0


def attempt() -> int:
    _check_storage()
    gate = _gate_class()(GATE_ROOT)
    state = gate.state()
    if state["status"] == "OPEN":
        return 0
    if state.get("purpose") != "scheduled_shutdown":
        return 0
    now = datetime.now(TZ)
    expiry = datetime.fromisoformat(str(state["expires_at_utc"])).astimezone(TZ)
    if _window(now) or now >= expiry:
        return _cancel_expired(gate)
    _verify_running_backend_gate()
    release_fd = _acquire_release(timeout=20)
    try:
        if not _wait_active_idle(gate, timeout=2):
            print("Shutdown deferred: active work lease or unresolved training state remains.")
            return 0
        states = _training_state()
        try:
            _assert_training_maintenance_safe(states)
        except SafeStopError:
            print("Shutdown deferred: durable training work is active or lacks a current quiescence certificate.")
            return 0
    finally:
        os.close(release_fd)

    # Admission is already closed and the release lock is now free. The
    # systemd app ExecStop can acquire it while stopping only its own stack.
    _run(["systemctl", "stop", TUNNEL_UNIT], timeout=90)
    if _run(["systemctl", "is-active", "--quiet", TUNNEL_UNIT], timeout=8, check=False).returncode == 0:
        raise SafeStopError("Cloudflared remained active; application and database were not stopped")
    _run(["systemctl", "stop", APP_UNIT], timeout=180)
    if _run(["systemctl", "is-active", "--quiet", APP_UNIT], timeout=8, check=False).returncode == 0:
        raise SafeStopError("application unit remained active; MongoDB and host were not stopped")
    _run(["systemctl", "stop", MONGO_UNIT], timeout=120)
    if _run(["systemctl", "is-active", "--quiet", MONGO_UNIT], timeout=8, check=False).returncode == 0:
        raise SafeStopError("MongoDB remained active; host shutdown was not requested")
    _run(["systemctl", "poweroff"], timeout=20)
    print("Idle safe stop requested; application and tunnel stopped before MongoDB, persistent EBS was retained.")
    return 0


def verify_stop_safe() -> int:
    _verify_running_backend_gate()
    gate = _gate_class()(GATE_ROOT)
    state = gate.state()
    if state.get("status") != "CLOSING":
        raise SafeStopError("application stop requires a closed lifecycle admission gate")
    if not _wait_active_idle(gate, timeout=2):
        raise SafeStopError("active operation lease or durable training work prevents application stop")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    commands = {"initialize-open": initialize, "recover-start": recover_start, "fail-start": fail_start,
                "maintenance-begin": maintenance_begin, "open-admission": open_admission,
                "require-ordinary-admission": require_ordinary_admission,
                "attempt": attempt, "verify-stop-safe": verify_stop_safe}
    try:
        if args and args[0] == "request" and len(args) <= 2:
            return request(args[1] if len(args) == 2 else None)
        if len(args) == 3 and args[0] in {"verify-image", "verify-maintenance-image"}:
            if args[0] == "verify-maintenance-image":
                _verify_lifecycle_image(args[1], Path(args[2]), maintenance=True)
            else:
                _verify_lifecycle_image(args[1], Path(args[2]))
            return 0
        if len(args) == 2 and args[0] == "open-forward-admission":
            return open_forward_admission(args[1])
        if len(args) == 2 and args[0] == "require-forward-closed":
            return require_forward_closed(args[1])
        if len(args) == 1 and args[0] in commands:
            return commands[args[0]]()
    except SafeStopError as exc:
        print(f"Inspectra safe-stop refused: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Inspectra safe-stop failed closed ({type(exc).__name__}).", file=sys.stderr)
        return 1
    print("Usage: inspectra_safe_stop.py initialize-open|request [REQUEST_ID]|attempt|recover-start|fail-start|require-ordinary-admission|maintenance-begin|open-admission|verify-stop-safe|verify-image IMAGE ENV_FILE|verify-maintenance-image IMAGE ENV_FILE", file=sys.stderr)
    return 64


if __name__ == "__main__":
    raise SystemExit(main())
