"""Systemd-owned, fail-closed Compose startup for the Inspectra EC2 host.

This process performs bounded startup checks and exits after Compose liveness
is established. It deliberately does not watch/restart a running Backend.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

try:
    import fcntl
except ImportError:  # Lets Windows run static/unit checks; deployment is Linux-only.
    fcntl = None  # type: ignore[assignment]


SOURCE_ROOT = Path("/opt/inspectra/releases/task4-9-training-safe-shutdown")
DEFAULT_ENV_FILE = Path("/etc/inspectra/compose.env")
DEFAULT_STORAGE_ROOT = Path("/mnt/inspectra")
DEFAULT_STORAGE_UUID = "1d6ae6a8-a402-4ce7-b90b-6d8c732fe976"
STATE_RELATIVE = Path(".inspectra-release-state/releases.json")
DOCKER_SOCKET_LOCK = Path("/run/lock/inspectra-release.lock")
MONGO_SERVICE = "inspectra-mongodb.service"
MONGO_CONTAINER = "inspectra-mongodb"
MONGO_NETWORK = "inspectra-db-net"
CLEAN_HOST_WRAPPER: Path | None = None
PROJECT = "inspectra-task2-2"
BACKEND_NAME = "inspectra-task2-2-backend-1"
CADDY_NAME = "inspectra-task2-2-caddy-1"
IMAGE_REF = re.compile(
    r"^ghcr\.io/ttd12super/inspectra-(backend|caddy)@sha256:[a-f0-9]{64}$"
)
REVISION = re.compile(r"^[a-f0-9]{40}$")
DATABASE_PROBE = (
    "import os, sys\n"
    "from pymongo import MongoClient\n"
    "client = MongoClient(os.environ['MONGODB_URI'], serverSelectionTimeoutMS=2500, connectTimeoutMS=1500)\n"
    "try:\n"
    "    client.admin.command('ping')\n"
    "except Exception:\n"
    "    sys.exit(1)\n"
    "finally:\n"
    "    client.close()\n"
)


class StartupError(RuntimeError):
    """Safe-to-log startup failure; details never include environment values."""


def validate_release_pair(value: object) -> dict[str, str]:
    """Validate the checkpoint schema and official immutable image references."""
    if not isinstance(value, dict) or set(value) != {"backend", "caddy"}:
        raise StartupError("release checkpoint current pair has an invalid schema")
    refs: dict[str, str] = {}
    for component in ("backend", "caddy"):
        ref = value.get(component)
        match = IMAGE_REF.fullmatch(ref) if isinstance(ref, str) else None
        if match is None or match.group(1) != component:
            raise StartupError("release checkpoint contains an invalid image reference")
        refs[component] = ref
    return refs


def load_checkpoint(path: Path) -> dict[str, str]:
    """Read the release.sh checkpoint without printing its contents."""
    try:
        info = path.lstat()
        parent = path.parent.lstat()
        validate_checkpoint_metadata(info, parent)
        with path.open("r", encoding="utf-8") as stream:
            content = json.load(stream)
    except StartupError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise StartupError("release checkpoint is missing or invalid") from exc
    if not isinstance(content, dict):
        raise StartupError("release checkpoint root is invalid")
    current = content.get("current")
    try:
        return validate_release_pair(current)
    except StartupError as exc:
        raise StartupError("release checkpoint current pair is invalid") from exc


def validate_checkpoint_metadata(info: os.stat_result, parent: os.stat_result) -> None:
    """Enforce release.sh's root-only state directory and file contract."""
    if not stat.S_ISDIR(parent.st_mode) or stat.S_ISLNK(parent.st_mode):
        raise StartupError("release checkpoint directory is not a regular directory")
    if parent.st_uid != 0 or stat.S_IMODE(parent.st_mode) != 0o700:
        raise StartupError("release checkpoint directory ownership or mode is invalid")
    if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise StartupError("release checkpoint is not a regular file")
    if info.st_uid != 0 or stat.S_IMODE(info.st_mode) != 0o600:
        raise StartupError("release checkpoint ownership or mode is invalid")


def _run(
    args: list[str], *, timeout: float, env: dict[str, str] | None = None,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a bounded command, retaining output only for local parsing."""
    try:
        result = subprocess.run(
            args,
            input=input_text,
            text=True,
            stdin=subprocess.DEVNULL if input_text is None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise StartupError("a bounded startup command timed out") from exc
    except OSError as exc:
        raise StartupError("a required host command is unavailable") from exc
    return result


def _require_ok(args: list[str], *, timeout: float, env: dict[str, str] | None = None) -> str:
    result = _run(args, timeout=timeout, env=env)
    if result.returncode != 0:
        raise StartupError("a required startup check failed")
    return result.stdout.strip()


def _safe_root_file(path: Path) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise StartupError("protected runtime configuration is unavailable") from exc
    if (
        not stat.S_ISREG(info.st_mode)
        or stat.S_ISLNK(info.st_mode)
        or info.st_uid != 0
        or stat.S_IMODE(info.st_mode) != 0o600
    ):
        raise StartupError("protected runtime configuration ownership or mode is invalid")


def _env_settings() -> tuple[Path, Path, str]:
    env_file = Path(os.environ.get("INSPECTRA_RUNTIME_ENV_FILE", str(DEFAULT_ENV_FILE)))
    storage_root = Path(os.environ.get("INSPECTRA_STORAGE_ROOT", str(DEFAULT_STORAGE_ROOT)))
    storage_uuid = os.environ.get("INSPECTRA_STORAGE_UUID", DEFAULT_STORAGE_UUID)
    if storage_root != DEFAULT_STORAGE_ROOT or storage_uuid != DEFAULT_STORAGE_UUID:
        raise StartupError("configured storage root or UUID differs from the approved mount")
    _safe_root_file(env_file)
    return env_file, storage_root, storage_uuid


def _compose_args(env_file: Path) -> list[str]:
    args = [
        "docker", "compose", "--project-directory", str(SOURCE_ROOT / "deployment"),
        "--env-file", str(env_file), "-f", str(SOURCE_ROOT / "deployment/compose.yaml"),
        "-f", str(SOURCE_ROOT / "deployment/compose.production.yaml"),
    ]
    if os.path.lexists("/etc/inspectra/recovery-authority"):
        args.extend(["-f", str(SOURCE_ROOT / "deployment/compose.recovery.yaml")])
    if CLEAN_HOST_WRAPPER is not None:
        args.extend(["-f", str(SOURCE_ROOT / "deployment/compose.clean.yaml")])
    return args


def _lifecycle_command() -> list[str]:
    if CLEAN_HOST_WRAPPER is not None:
        return ["/usr/bin/python3", str(CLEAN_HOST_WRAPPER), "safe-stop"]
    return ["/usr/bin/python3", str(SOURCE_ROOT / "deployment/systemd/inspectra_safe_stop.py")]


def _lock_release() -> object:
    if fcntl is None:
        raise StartupError("Inspectra host recovery requires POSIX file locking")
    try:
        lock = DOCKER_SOCKET_LOCK.open("a", encoding="ascii")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        except BaseException:
            lock.close()
            raise
    except (OSError, BlockingIOError) as exc:
        raise StartupError("another deployment or recovery operation holds the release lock") from exc


def _check_storage(storage_root: Path, storage_uuid: str) -> None:
    checker = SOURCE_ROOT / "deployment/storage-preflight.sh"
    result = _run(["/bin/bash", str(checker), "check", str(storage_root), storage_uuid], timeout=20)
    if result.returncode != 0:
        raise StartupError("persistent storage preflight failed")


def _check_images(refs: dict[str, str]) -> None:
    revisions: set[str] = set()
    for component in ("backend", "caddy"):
        ref = refs[component]
        metadata = _require_ok(
            [
                "docker", "image", "inspect", "--format",
                '{{.Architecture}}|{{.Config.User}}|{{ index .Config.Labels "org.opencontainers.image.revision"}}', ref,
            ],
            timeout=10,
        ).split("|", 2)
        if len(metadata) != 3 or metadata[0] != "amd64" or metadata[1] != "10001:10001" or not REVISION.fullmatch(metadata[2]):
            raise StartupError("checkpoint image architecture, runtime user, or source label is invalid")
        revision = metadata[2]
        revisions.add(revision)
    if len(revisions) != 1:
        raise StartupError("checkpoint images do not form a same-source pair")


def _check_database_network() -> None:
    value = _require_ok(
        ["docker", "network", "inspect", "--format", "{{.Name}}|{{.Driver}}|{{.Internal}}", MONGO_NETWORK],
        timeout=10,
    )
    if value != "inspectra-db-net|bridge|true":
        raise StartupError("MongoDB network is unavailable or violates the private-network contract")


def _container_running(name: str) -> bool:
    result = _run(["docker", "inspect", "--format", "{{.State.Running}}", name], timeout=8)
    return result.returncode == 0 and result.stdout.strip() == "true"


def _mongo_ping(env_file: Path, backend_ref: str) -> bool:
    name = f"inspectra-db-ready-{os.getpid()}-{time.monotonic_ns()}"
    args = _mongo_probe_command(env_file, backend_ref, name)
    try:
        result = _run(args, timeout=12)
    except StartupError:
        _cleanup_probe(name)
        return False
    if result.returncode == 0:
        _cleanup_probe(name)
        return True
    # --rm normally removes an exited probe. A timed-out client may leave its
    # exact task-owned container behind; never clean up by broad label/prune.
    _cleanup_probe(name)
    return False


def _cleanup_probe(name: str) -> None:
    ids = _run(
        [
            "docker", "ps", "-aq", "--filter", f"name=^/{name}$",
            "--filter", "label=com.inspectra.task=task4-8-mongo-probe",
        ],
        timeout=5,
    )
    if ids.returncode != 0:
        raise StartupError("task-owned database probe cleanup could not be verified")
    for container_id in filter(None, ids.stdout.splitlines()):
        cleanup = _run(["docker", "rm", "--force", container_id], timeout=8)
        if cleanup.returncode != 0:
            raise StartupError("task-owned database probe cleanup failed")
        remaining = _run(["docker", "ps", "-q", "--filter", f"id={container_id}"], timeout=5)
        if remaining.returncode != 0 or remaining.stdout.strip():
            raise StartupError("task-owned database probe remained running")


def _mongo_probe_command(env_file: Path, backend_ref: str, name: str) -> list[str]:
    """Build a bounded, non-root, secret-safe authenticated ping command."""
    return [
        "docker", "run", "--rm", "--init", "--name", name,
        "--label", "com.inspectra.task=task4-8-mongo-probe",
        "--network", MONGO_NETWORK,
        "--env-file", str(env_file),
        "--user", "10001:10001", "--read-only", "--cap-drop=ALL",
        "--security-opt", "no-new-privileges:true",
        "--memory", "128m", "--cpus", "0.5", "--pids-limit", "32",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=16m,uid=10001,gid=10001,mode=1777",
        "--entrypoint", "python3", backend_ref, "-c", DATABASE_PROBE,
    ]


def _wait_for_database(env_file: Path, backend_ref: str, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _container_running(MONGO_CONTAINER) and _mongo_ping(env_file, backend_ref):
            return
        time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))
    raise StartupError("authenticated MongoDB readiness did not pass before its deadline")


def _compose_environment(
    env_file: Path, refs: dict[str, str], storage_root: Path, storage_uuid: str,
) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "INSPECTRA_RUNTIME_ENV_FILE": str(env_file),
        "INSPECTRA_STORAGE_ROOT": str(storage_root),
        "INSPECTRA_STORAGE_UUID": storage_uuid,
        "INSPECTRA_BACKEND_IMAGE": refs["backend"],
        "INSPECTRA_CADDY_IMAGE": refs["caddy"],
    })
    return env


def _check_compose(env_file: Path, env: dict[str, str], refs: dict[str, str]) -> None:
    base = _compose_args(env_file)
    rendered = _run(base + ["config", "--format", "json"], timeout=30, env=env)
    if rendered.returncode != 0:
        raise StartupError("production Compose configuration validation failed")
    policy_args = ["python3", str(SOURCE_ROOT / "deployment/ci/verify_compose_policy.py"), "--require-private-mongodb"]
    if os.path.lexists("/etc/inspectra/recovery-authority"):
        policy_args.append("--require-recovery-authority")
    policy = _run(
        policy_args,
        timeout=20,
        input_text=rendered.stdout,
    )
    if policy.returncode != 0:
        raise StartupError("production Compose security policy validation failed")
    try:
        config = json.loads(rendered.stdout)
        services = config["services"]
        images = [services[name]["image"] for name in ("backend", "caddy")]
        restart_policies = [services[name].get("restart", "no") for name in ("backend", "caddy")]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise StartupError("rendered Compose configuration is invalid") from exc
    if images != [refs["backend"], refs["caddy"]]:
        raise StartupError("rendered Compose image pair differs from the release checkpoint")
    if restart_policies != ["no", "no"]:
        raise StartupError("Compose restart policies bypass systemd lifecycle ownership")
    if CLEAN_HOST_WRAPPER is not None:
        mounts = {item["target"]: (item["source"], item.get("read_only", False))
                  for item in services["backend"]["volumes"]}
        if mounts != clean_mounts(Path(env["INSPECTRA_STORAGE_ROOT"])):
            raise StartupError("Clean host requires only its approved storage mounts")
        if services["caddy"].get("volumes"):
            raise StartupError("Clean host Caddy must not mount writable host storage")


def clean_mounts(root: Path) -> dict[str, tuple[str, bool]]:
    return {
        "/var/lib/inspectra": (str(root / "state"), False),
        "/var/cache/inspectra": (str(root / "cache"), False),
        "/var/tmp/inspectra": (str(root / "tmp"), False),
        "/usr/local/bin/inspectra-storage-entrypoint.sh": (str(SOURCE_ROOT / "deployment/storage-entrypoint.sh"), True),
        "/opt/inspectra/artifacts/exact-knn": (str(root / "artifacts/exact-knn"), True),
        "/opt/inspectra/artifacts/raw-patchcore": (str(root / "artifacts/raw-patchcore"), True),
        "/var/cache/inspectra/torch/hub": (str(root / "artifacts/torch-hub"), True),
    }


def _compose_up_command(env_file: Path) -> list[str]:
    return _compose_args(env_file) + ["up", "--detach", "--no-build", "--pull", "never", "backend", "caddy"]


def _service_health(env_file: Path, service: str, env: dict[str, str]) -> str:
    args = _compose_args(env_file) + ["ps", "-q", service]
    container_id = _require_ok(args, timeout=10, env=env)
    if not container_id:
        return "missing"
    result = _run(
        ["docker", "inspect", "--format", "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}", container_id],
        timeout=8,
    )
    if result.returncode != 0:
        raise StartupError("container health inspection failed")
    return result.stdout.strip()


def _wait_for_liveness(env_file: Path, env: dict[str, str], timeout: float = 240.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        states = [_service_health(env_file, name, env) for name in ("backend", "caddy")]
        if states == ["healthy", "healthy"]:
            return
        if any(s in {"unhealthy", "exited", "dead"} for s in states):
            raise StartupError("Backend or Caddy liveness healthcheck failed")
        time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))
    raise StartupError("Backend and Caddy liveness checks exceeded their deadline")


def _stop_service(service: str, timeout_seconds: int) -> bool:
    ids = _run(
        [
            "docker", "ps", "-aq",
            "--filter", f"label=com.docker.compose.project={PROJECT}",
            "--filter", f"label=com.docker.compose.service={service}",
        ],
        timeout=8,
    )
    if ids.returncode != 0:
        return False
    for container_id in filter(None, ids.stdout.splitlines()):
        identity = _run(
            [
                "docker", "inspect", "--format",
                '{{.Name}}|{{index .Config.Labels "com.docker.compose.project"}}|{{index .Config.Labels "com.docker.compose.service"}}',
                container_id,
            ],
            timeout=8,
        )
        if identity.returncode != 0:
            return False
        name, project, label_service = identity.stdout.strip().lstrip("/").split("|", 2)
        if project != PROJECT or label_service != service:
            return False
        expected_name = BACKEND_NAME if service == "backend" else CADDY_NAME
        if name != expected_name:
            return False
        if CLEAN_HOST_WRAPPER is not None:
            # The clean host never asks Docker to escalate a grace timeout to SIGKILL.
            stopped = _run(["docker", "kill", "--signal=SIGTERM", container_id], timeout=8)
            if stopped.returncode != 0:
                return False
            deadline = time.monotonic() + timeout_seconds
            while time.monotonic() < deadline:
                state = _run(["docker", "inspect", "--format", "{{.State.Running}}", container_id], timeout=8)
                if state.returncode != 0:
                    return False
                if state.stdout.strip() == "false":
                    break
                time.sleep(1)
            else:
                return False
            continue
        else:
            stopped = _run(["docker", "stop", "--time", str(timeout_seconds), container_id],
                           timeout=timeout_seconds + 15)
        if stopped.returncode != 0:
            return False
        state = _run(["docker", "inspect", "--format", "{{.State.Running}}", container_id], timeout=8)
        if state.returncode == 0 and state.stdout.strip() == "true":
            return False
    return True


def stop_stack() -> int:
    """Stop only the known Compose containers in reverse dependency order."""
    lock = _lock_release()
    try:
        lifecycle = _run([*_lifecycle_command(),
                          "verify-stop-safe"], timeout=8)
        if lifecycle.returncode != 0:
            print("Inspectra stop refused because lifecycle admission is open or workload state is active/unknown.",
                  file=sys.stderr)
            return 1
        caddy_ok = _stop_service("caddy", 15)
        backend_ok = _stop_service("backend", 90)
        if not caddy_ok or not backend_ok:
            print("Inspectra graceful stop was incomplete; inspect the task-owned service status.", file=sys.stderr)
            return 1
        print("Inspectra Caddy and Backend stopped gracefully; MongoDB and persistent data were retained.")
        return 0
    finally:
        lock.close()


def start_stack() -> int:
    """Validate prerequisites, start without pull/build, and wait for liveness."""
    activated = False
    lock = _lock_release()
    try:
        env_file, storage_root, storage_uuid = _env_settings()
        _check_storage(storage_root, storage_uuid)
        transaction = storage_root / ".inspectra-release-state/transaction.json"
        if transaction.exists() or transaction.is_symlink():
            raise StartupError("unresolved release transaction requires operator reconciliation")
        refs = load_checkpoint(storage_root / STATE_RELATIVE)
        _check_images(refs)  # local immutable images only; no pull during boot
        lifecycle_probe = _run([
            *_lifecycle_command(),
            "verify-image", refs["backend"], str(env_file),
        ], timeout=45)
        if lifecycle_probe.returncode != 0:
            raise StartupError("checkpoint Backend image does not enforce lifecycle admission")
        _check_database_network()
        mongo_state = _run(["systemctl", "is-active", "--quiet", MONGO_SERVICE], timeout=8)
        if mongo_state.returncode != 0:
            raise StartupError("systemd-managed MongoDB service is not active")
        env = _compose_environment(env_file, refs, storage_root, storage_uuid)
        _check_compose(env_file, env, refs)
        if not _container_running(MONGO_CONTAINER):
            raise StartupError("systemd-managed MongoDB container is not running")
        _wait_for_database(env_file, refs["backend"])
        lifecycle = _run([*_lifecycle_command(),
                          "recover-start"], timeout=35)
        if lifecycle.returncode != 0:
            raise StartupError("lifecycle admission could not be safely recovered for startup")
        command = _compose_up_command(env_file)
        activated = True  # Compose may partially create/start services before returning failure.
        result = _run(command, timeout=180, env=env)
        if result.returncode != 0:
            raise StartupError("Compose activation failed")
        _wait_for_liveness(env_file, env)
        print("Inspectra Backend and Caddy liveness passed after storage and authenticated MongoDB readiness.")
        return 0
    except StartupError as exc:
        print(f"Inspectra startup refused: {exc}", file=sys.stderr)
        if activated:
            lifecycle = _run([*_lifecycle_command(),
                              "fail-start"], timeout=70)
            if lifecycle.returncode == 0:
                caddy_ok = _stop_service("caddy", 15)
                backend_ok = _stop_service("backend", 90)
                if not caddy_ok or not backend_ok:
                    print("Task-owned partial startup cleanup was incomplete.", file=sys.stderr)
            else:
                print("Partial startup is retained behind closed admission because safe cleanup could not be proven.",
                      file=sys.stderr)
        return 1
    finally:
        lock.close()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["start"]:
        return start_stack()
    if args == ["stop"]:
        return stop_stack()
    print("Usage: inspectra_app.py start|stop", file=sys.stderr)
    return 64


if __name__ == "__main__":
    raise SystemExit(main())
