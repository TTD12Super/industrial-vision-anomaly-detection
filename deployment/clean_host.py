"""One-time activation and lifecycle adapter for an independently approved clean host."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import stat
import sys
import time
from urllib.parse import urlsplit
from datetime import datetime, timedelta, timezone

if __package__:
    from . import inspectra_deploy, release_state, release_j_recovery as custody
    from .systemd import inspectra_app as app, inspectra_safe_stop as stop
else:
    import inspectra_deploy
    import release_state
    import release_j_recovery as custody
    from systemd import inspectra_app as app, inspectra_safe_stop as stop

ROOT = Path("/mnt/inspectra")
SOURCE = Path(__file__).resolve().parents[1]
CONFIG = Path("/etc/inspectra")
SYSTEM_UNITS = Path("/etc/systemd/system")
APPROVAL = CONFIG / "clean-host.json"
ENV = CONFIG / "compose.env"
ACCESS = CONFIG / "access-readiness.curl"
APPROVED_PAIRS = CONFIG / "approved-release-pairs.json"
INVENTORY = CONFIG / "clean-artifacts.json"
READINESS_CONFIG = CONFIG / "clean-readiness/readiness-tunnel.json"
STATE = ".inspectra-release-state"
REQUEST = "clean-first-install"
RESTART_REQUEST = "clean-app-restart"
SCHEMA = "inspectra-clean-first-install-v1"
READINESS_UNIT = "inspectra-clean-readiness.service"
REVISION = "ad14b06d37cc694fac3c875e47d3459665edc6b0"
PAIR = {
    "backend": "ghcr.io/ttd12super/inspectra-backend@sha256:01335c4ae0f2989f542ea83a2fa0a5c28570ff58132281d39f9c4b84629f1ef8",
    "caddy": "ghcr.io/ttd12super/inspectra-caddy@sha256:73e6b7e1cf4db1bad6049eaf8b3320a47c14b61ec96adbe1ffe92bfef6c29309",
}
PINNED = (
    "backend/services/lifecycle_admission.py", "deployment/clean_host.py",
    "deployment/compose.yaml", "deployment/compose.production.yaml", "deployment/compose.clean.yaml",
    "deployment/ci/verify_compose_policy.py", "deployment/inspectra_deploy.py",
    "deployment/release.sh", "deployment/release_j_recovery.py", "deployment/release_state.py",
    "deployment/recovery_readiness.py", "deployment/storage-preflight.sh", "deployment/storage-entrypoint.sh",
    "deployment/systemd/inspectra_app.py", "deployment/systemd/inspectra_safe_stop.py",
    "deployment/systemd/clean-host/inspectra-app.service.d/clean-host.conf",
    "deployment/systemd/clean-host/inspectra-safe-stop.service.d/clean-host.conf",
    "deployment/systemd/clean-host/inspectra-safe-stop-request.service.d/clean-host.conf",
    "deployment/systemd/clean-host/docker.service.d/inspectra-storage.conf",
    "deployment/systemd/clean-host/inspectra-mongodb.service.d/clean-host.conf",
    "deployment/systemd/clean-host/inspectra-cloudflared.service.d/clean-host.conf",
    "src/mvtec_system/recovery_approval.py",
)
DINO_REPO = "torch-hub/facebookresearch_dinov2_7764ea0f912e53c92e82eb78a2a1631e92725fc8/"
DINO_WEIGHTS = "torch-hub/checkpoints/dinov2_vitb14_pretrain.pth"
LEGACY_UUID = "1d6ae6a8-a402-4ce7-b90b-6d8c732fe976"
MONGO_PROBE = """
import os
from pymongo import MongoClient
from pymongo.uri_parser import parse_uri
uri = os.environ["MONGODB_URI"]
db = os.environ["MONGODB_DATABASE"]
parts = parse_uri(uri)
assert parts["nodelist"] == [("inspectra-mongodb", 27017)]
assert parts["username"] and parts["password"] and parts["database"] == db
assert {key.lower() for key in parts["options"]} <= {"authsource", "directconnection"}
with MongoClient(uri, directConnection=True, serverSelectionTimeoutMS=2500, socketTimeoutMS=3000) as client:
    hello = client.admin.command("hello")
    assert "setName" not in hello and hello.get("msg") != "isdbgrid"
    assert client.admin.command("connectionStatus")["authInfo"]["authenticatedUsers"]
    database = client[db]
    names = set(database.list_collection_names())
    assert names <= {os.environ["MONGODB_COLLECTION"]}
    assert all(database[name].find_one({}, {"_id": 1}) is None for name in names)
"""
LEDGER_PROBE = """
import sqlite3, sys
from pathlib import Path
with sqlite3.connect(Path(sys.argv[1]).as_uri() + "?mode=ro", uri=True, timeout=2) as db:
    assert db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
    assert db.execute("SELECT key,value FROM job_meta").fetchall() == [("schema","inspectra-training-jobs-v1")]
    assert db.execute("SELECT count(*) FROM jobs").fetchone() == (0,)
    assert db.execute("SELECT count(*) FROM attempts").fetchone() == (0,)
"""


class BootstrapError(RuntimeError):
    """Safe to print without displaying runtime configuration."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BootstrapError(message)


def command(*args: str, timeout: int = 15, env: dict | None = None) -> str:
    result = app._run(list(args), timeout=timeout, env=env)
    require(result.returncode == 0, f"Required {Path(args[0]).name} check failed")
    return result.stdout.strip()


def hex_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        result = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def approved_host() -> tuple[dict, str]:
    require(os.geteuid() == 0 and platform.system() == "Linux" and platform.machine() == "x86_64",
            "A root Linux amd64 host is required")
    custody.protected_dir(CONFIG, 0o700)
    raw = custody.protected_bytes(APPROVAL, 0o600)
    scope = custody.parse(raw)
    require(set(scope) == {"instance_id", "volume_id", "filesystem_uuid", "mount",
                           "origin", "environment_sha256", "inventory_sha256", "access_sha256",
                           "tunnel_sha256", "helpers", "mongo_image"},
            "Clean-host approval schema is invalid")
    uuid = scope["filesystem_uuid"]
    for key, pattern in (("instance_id", r"i-[0-9a-f]{17}"), ("volume_id", r"vol-[0-9a-f]{17}"),
                         ("filesystem_uuid", r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"),
                         ("mongo_image", r"(?:docker\.io/library/)?mongo@sha256:[0-9a-f]{64}")):
        require(isinstance(scope[key], str) and re.fullmatch(pattern, scope[key]) is not None,
                f"Invalid approved {key}")
    origin = urlsplit(scope["origin"])
    require(origin.scheme == "https" and origin.netloc == origin.hostname
            and origin.hostname is not None and "." in origin.hostname
            and re.fullmatch(r"[a-z0-9.-]+", origin.hostname) is not None
            and origin.hostname not in {"lamkhang.site", "www.lamkhang.site"}
            and not (origin.path or origin.query or origin.fragment), "Dedicated HTTPS readiness origin is required")
    require(scope["mount"] == str(ROOT) and uuid != LEGACY_UUID
            and scope["instance_id"] != "i-05879fcaa394d15c4", "Legacy host or storage is prohibited")
    require(all(hex_digest(scope[key]) for key in
                ("environment_sha256", "inventory_sha256", "access_sha256", "tunnel_sha256")),
            "Approved input hashes are invalid")
    require(isinstance(scope["helpers"], dict) and set(scope["helpers"]) == set(PINNED),
            "The exact host helper set must be independently approved")
    for directory in (SOURCE, *SOURCE.parents):
        metadata = directory.lstat()
        require(stat.S_ISDIR(metadata.st_mode) and metadata.st_uid == 0 and not metadata.st_mode & 0o022,
                "The installed source path is untrusted")
    for name in PINNED:
        path = SOURCE / name
        metadata = path.lstat()
        require(path == path.resolve(strict=True) and stat.S_ISREG(metadata.st_mode)
                and metadata.st_uid == 0 and not metadata.st_mode & 0o022
                and sha256(path) == scope["helpers"][name], "Host helper integrity verification failed")
    require(not os.path.lexists(custody.AUTHORITY), "Recovery authority is prohibited on a clean host")
    verify_storage(scope)
    return scope, custody.digest(raw)


def verify_storage(scope: dict) -> None:
    metadata = ROOT.lstat()
    require(ROOT.resolve(strict=True) == ROOT and stat.S_ISDIR(metadata.st_mode)
            and metadata.st_uid == 0 and not metadata.st_mode & 0o022, "Storage mount is redirected or untrusted")
    custody.check_host(ROOT, {"destination_instance": scope["instance_id"],
                              "destination_volume": scope["volume_id"]})
    require(command("/usr/bin/findmnt", "--mountpoint", str(ROOT), "--submounts",
                    "--noheadings", "--raw", "--output", "TARGET") == str(ROOT),
            "Unexpected submount on dedicated storage")
    app._check_storage(ROOT, scope["filesystem_uuid"])


def open_release_lock():
    fd = os.open(app.DOCKER_SOCKET_LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    lock = os.fdopen(fd, "r+")
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == 0 and not info.st_mode & 0o022,
                "Host release lock is untrusted")
        return lock
    except BaseException:
        lock.close()
        raise


def release_lock():
    lock = open_release_lock()
    try:
        stop.fcntl.flock(lock.fileno(), stop.fcntl.LOCK_EX | stop.fcntl.LOCK_NB)
        require(os.path.samestat(os.fstat(lock.fileno()), app.DOCKER_SOCKET_LOCK.lstat()),
                "Host release lock was replaced")
        return lock
    except BaseException:
        lock.close()
        raise


def verify_environment(scope: dict) -> None:
    require(custody.digest(custody.protected_bytes(ENV, 0o600)) == scope["environment_sha256"],
            "Protected Compose configuration differs from independent approval")


def verify_artifacts(scope: dict) -> None:
    raw = custody.protected_bytes(INVENTORY, 0o600)
    require(custody.digest(raw) == scope["inventory_sha256"], "Artifact inventory is not approved")
    expected = custody.parse(raw)
    require(isinstance(expected, dict) and all(hex_digest(value) for value in expected.values())
            and {"exact-knn/manifest.json", "raw-patchcore/manifest.json", DINO_WEIGHTS} <= expected.keys()
            and any(name.startswith(DINO_REPO) for name in expected), "Required frozen inventory is incomplete")
    observed = {}
    artifact_root = ROOT / "artifacts"
    for bundle in (artifact_root, *(artifact_root / name for name in ("exact-knn", "raw-patchcore", "torch-hub"))):
        require(bundle == bundle.resolve(strict=True), "Artifact root is redirected")
        metadata = bundle.lstat()
        require(stat.S_ISDIR(metadata.st_mode) and metadata.st_uid == 0 and not metadata.st_mode & 0o022,
                "Frozen directories must be root-owned")
    def inaccessible(error: OSError) -> None:
        raise BootstrapError("Frozen artifact storage could not be inspected") from error

    for bundle in ("exact-knn", "raw-patchcore", "torch-hub"):
        for root, directories, files in os.walk(artifact_root / bundle, onerror=inaccessible):
            for name in directories + files:
                path = Path(root) / name
                metadata = path.lstat()
                require(metadata.st_uid == 0 and not metadata.st_mode & 0o022,
                        "Frozen artifacts must be root-owned")
                if name in directories:
                    require(stat.S_ISDIR(metadata.st_mode), "Frozen artifact directory is redirected")
                    continue
                relative = path.relative_to(artifact_root).as_posix()
                require(stat.S_ISREG(metadata.st_mode) and relative in expected,
                        "Unexpected or redirected frozen file")
                observed[relative] = sha256(path)
    require(observed == expected, "Frozen artifact or offline cache hash mismatch")


def verify_pair() -> None:
    for ref in PAIR.values():
        image, = json.loads(command("docker", "image", "inspect", ref))
        require(ref in image.get("RepoDigests", []) and image["Os"] == "linux"
                and image["Architecture"] == "amd64" and image["Config"]["User"] == "10001:10001"
                and image["Config"]["Labels"]["org.opencontainers.image.revision"] == REVISION,
                "Published image or application source identity differs")


def require_routing_fenced() -> None:
    # The independently approved dedicated host must have no alternative ingress or Docker operator.
    for unit in ("inspectra-app.service", "inspectra-cloudflared.service", "cloudflared.service",
                 "inspectra-safe-stop.timer", READINESS_UNIT):
        require(command("systemctl", "show", "--property=ActiveState", "--value", unit)
                in {"inactive", "failed"}, f"{unit} is not fenced")
    require(not os.path.lexists(Path("/run/cloudflared")), "An ordinary tunnel runtime is present")
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            try:
                executable = (entry / "comm").read_text(encoding="ascii").strip()
            except (FileNotFoundError, ProcessLookupError, UnicodeError):
                continue
            require(executable != "cloudflared", "An existing tunnel process is not fenced")


def verify_installed_units(scope: dict) -> None:
    prefix = "deployment/systemd/clean-host/"
    for name in PINNED:
        if not name.startswith(prefix):
            continue
        relative = Path(name.removeprefix(prefix))
        installed = SYSTEM_UNITS / relative
        info = installed.lstat()
        require(installed == installed.resolve(strict=True) and stat.S_ISREG(info.st_mode)
                and info.st_uid == 0 and not info.st_mode & 0o022
                and sha256(installed) == scope["helpers"][name], "Clean-host drop-in is missing or unapproved")
        unit = relative.parent.name.removesuffix(".d")
        require(str(installed) in command("systemctl", "show", "--property=DropInPaths", "--value", unit).split(),
                "systemd has not loaded the approved clean-host drop-in")


def verify_mongo(scope: dict, *, initial: bool) -> None:
    app._check_database_network()
    require(command("systemctl", "show", "--property=ActiveState", "--value", app.MONGO_SERVICE) == "active",
            "Independent MongoDB service must be running")
    info, = json.loads(command("docker", "inspect", app.MONGO_CONTAINER))
    mounts = [mount for mount in info["Mounts"] if mount["Destination"] == "/data/db"]
    data = ROOT / "mongo"
    mongo_config = ROOT / "mongo-config"
    writable_mounts = {(mount["Type"], mount["Destination"], mount["Source"])
                       for mount in info["Mounts"] if mount["RW"]}
    require(info["State"]["Running"] is True and info["Config"]["Image"] == scope["mongo_image"]
            and data.resolve(strict=True) == data and data.is_dir() and data.stat().st_dev == ROOT.stat().st_dev
            and mongo_config.resolve(strict=True) == mongo_config and mongo_config.is_dir()
            and mongo_config.stat().st_dev == ROOT.stat().st_dev
            and len(mounts) == 1 and mounts[0]["Type"] == "bind" and mounts[0]["Source"] == str(data)
            and writable_mounts == {("bind", "/data/db", str(data)), ("bind", "/data/configdb", str(mongo_config))}
            and set(info["NetworkSettings"]["Networks"]) == {app.MONGO_NETWORK}
            and not info["HostConfig"]["PortBindings"] and info["HostConfig"]["RestartPolicy"]["Name"] == "no",
            "MongoDB image, local storage or private network differs from approval")
    network, = json.loads(command("docker", "network", "inspect", app.MONGO_NETWORK))
    require(all(endpoint["Name"] in {app.MONGO_CONTAINER, app.BACKEND_NAME}
                for endpoint in network["Containers"].values()), "Unexpected MongoDB network participant")
    if initial:
        name = f"inspectra-clean-db-{os.getpid()}"
        args = app._mongo_probe_command(ENV, PAIR["backend"], name)
        try:
            command(*args[:-2], "-I", "-c", MONGO_PROBE, timeout=22)
        finally:
            app._cleanup_probe(name)


def wait_for_local_mongo() -> None:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if app._container_running(app.MONGO_CONTAINER):
            return
        time.sleep(2)
    raise BootstrapError("Independent MongoDB container did not start before its deadline")


def verify_containers(env: dict, *, fresh: bool = False, running: bool = False) -> bool:
    containers = dict(zip((app.BACKEND_NAME, app.CADDY_NAME), PAIR.values()))
    seen = set()
    stopped = set()
    for container in command("docker", "ps", "-aq").splitlines():
        info, = json.loads(command("docker", "inspect", container))
        name = info["Name"].lstrip("/")
        if name == app.MONGO_CONTAINER:
            continue
        require(not fresh and name in containers and name not in seen and info["Config"]["Image"] == containers[name],
                "Unexpected container on the dedicated host")
        image, = json.loads(command("docker", "image", "inspect", containers[name]))
        labels = info["Config"]["Labels"]
        require(info["Image"] == image["Id"] and labels.get("com.docker.compose.project") == app.PROJECT
                and labels.get("com.docker.compose.service") == name.split("-")[-2],
                "Candidate container identity differs from the approved pair")
        host = info["HostConfig"]
        require(host["RestartPolicy"]["Name"] == "no" and host["Privileged"] is False
                and info["Config"]["User"] == "10001:10001", "Candidate security settings differ")
        if name == app.BACKEND_NAME:
            actual_mounts = {m["Destination"]: (m["Type"], m["Source"], m["RW"]) for m in info["Mounts"]}
            expected_mounts = {target: ("bind", source, not read_only)
                               for target, (source, read_only) in app.clean_mounts(ROOT).items()}
            require(actual_mounts == expected_mounts and not host["PortBindings"],
                    "Candidate mounts or Backend ingress differ from approval")
        else:
            bindings = host["PortBindings"]
            require(host["ReadonlyRootfs"] is True and set(bindings) == {"8080/tcp"}
                    and len(bindings["8080/tcp"]) == 1 and bindings["8080/tcp"][0]["HostIp"] == "127.0.0.1",
                    "Candidate Caddy is not confined to loopback")
        seen.add(name)
        if not info["State"]["Running"]:
            stopped.add(name)
    if running:
        require(seen == containers.keys() and not stopped, "The verified pair is not running")
        for component in PAIR:
            require(app._service_health(ENV, component, env) == "healthy", "Candidate liveness regressed")
    return seen == containers.keys() and not stopped


def existing_record(path: Path) -> dict | None:
    if not os.path.lexists(path):
        return None
    return custody.parse(custody.protected_bytes(path, 0o600))


class InstallState:
    def __init__(self, root: Path, approval_sha256: str):
        self.directory = root / STATE
        self.journal = self.directory / "transaction.json"
        self.checkpoint = self.directory / "releases.json"
        self.receipt = self.directory / "first-install-commit.json"
        self.record = {"schema": SCHEMA, "approval_sha256": approval_sha256,
                       "application_revision": REVISION, "candidate": PAIR,
                       "state_inode": (root / "state").stat().st_ino}
        self.expected = {"current": PAIR, "previous": None}

    def phase(self) -> str:
        if not os.path.lexists(self.directory):
            return "new"
        custody.protected_dir(self.directory, 0o700)
        journal, checkpoint, receipt = (existing_record(path)
                                        for path in (self.journal, self.checkpoint, self.receipt))
        require((journal is None or journal == self.record) and (checkpoint is None or checkpoint == self.expected)
                and (receipt is None or receipt == self.record and checkpoint == self.expected),
                "Installation journal, checkpoint or receipt has conflicting identity")
        require(not os.path.lexists(self.directory / "forward-commit.json"), "A recovery receipt exists")
        if journal is not None:
            return "committed" if receipt else "pending"
        if receipt is not None:
            return "complete"
        require(checkpoint is None and not any(self.directory.iterdir()), "An unrelated release state exists")
        return "new"

    def begin(self) -> None:
        self.directory.mkdir(mode=0o700, exist_ok=True)
        release_state.sync_dir(self.directory.parent)
        release_state.atomic_json(self.journal, self.record)

    def commit(self) -> None:
        if existing_record(self.checkpoint) is None:
            release_state.atomic_json(self.checkpoint, self.expected)
        # Reconfirm persisted names even when a previous process died after replace.
        release_state.sync_dir(self.directory)
        if existing_record(self.receipt) is None:
            release_state.atomic_json(self.receipt, self.record)
        release_state.sync_dir(self.directory)
        require(self.phase() == "committed", "First-install commit could not be confirmed")

    def finish(self) -> None:
        require(self.phase() == "committed", "First-install commit is incomplete")
        self.journal.unlink()
        release_state.sync_dir(self.directory)


def gate_state(committed: bool, *, may_initialize: bool) -> object:
    path = ROOT / "state/management"
    if may_initialize:
        for directory in (path, path / "lifecycle"):
            if not os.path.lexists(directory):
                directory.mkdir(mode=0o2770)
                os.chown(directory, 10001, 10001)
                directory.chmod(0o2770)
                release_state.sync_dir(directory.parent)
    for directory in (path, path / "lifecycle"):
        info = directory.lstat()
        require(stat.S_ISDIR(info.st_mode) and directory == directory.resolve(strict=True)
                and info.st_uid == 10001 and info.st_gid == 10001, "Initial management path is invalid")
    gate = stop._gate_class()(path / "lifecycle")
    if not os.path.lexists(gate.state_path):
        admission = gate.admission_path
        if os.path.lexists(admission):
            info = admission.lstat()
            require(stat.S_ISREG(info.st_mode) and info.st_uid == 0 and info.st_gid == 10001
                    and info.st_size == 0, "Partial initial admission lock is not trustworthy")
        require(may_initialize and not (path / "jobs.sqlite").exists()
                and set(item.name for item in path.iterdir()) == {"lifecycle"}
                and set((path / "lifecycle").iterdir()) <= {admission}, "Admission state is missing or ambiguous")
        # The release journal exists and no application can start yet.
        fd = gate._open_lock(gate.admission_path)
        try:
            gate._flock(fd, stop.fcntl.LOCK_EX | stop.fcntl.LOCK_NB)
            now = datetime.now(timezone.utc)
            gate._write_state({"schema": gate.SCHEMA, "status": "CLOSING", "request_id": REQUEST,
                               "purpose": "release_maintenance", "requested_at_utc": now.isoformat(),
                               "expires_at_utc": (now + timedelta(hours=2)).isoformat()})
            os.chown(gate.state_path, 10001, 10001)
        finally:
            os.close(fd)
    state = gate.state()
    require((state["status"] == "CLOSING" and state.get("purpose") == "release_maintenance"
             and state.get("request_id") == REQUEST) or (committed and state["status"] == "OPEN"),
            "First install does not own lifecycle admission")
    return gate


def verify_empty_ledger() -> None:
    database = ROOT / "state/management/jobs.sqlite"
    require(database.resolve(strict=True) == database and stat.S_ISREG(database.lstat().st_mode)
            and database.stat().st_uid == 10001, "Initial ledger storage is invalid")
    command("/usr/bin/setpriv", "--reuid=10001", "--regid=10001", "--clear-groups", "--",
            "/usr/bin/python3", "-I", "-c", LEDGER_PROBE, str(database), timeout=10)


def check_initial_access(scope: dict) -> None:
    # Existing approval parser checks root-only service credentials and exact pair.
    inspectra_deploy.validate([REVISION, *(ref.rsplit(":", 1)[1] for ref in PAIR.values())],
                              access_file=ACCESS, approved_pairs=APPROVED_PAIRS)
    custody.protected_dir(READINESS_CONFIG.parent, 0o700)
    raw = custody.protected_bytes(ACCESS, 0o600)
    require(custody.digest(raw) == scope["access_sha256"]
            and custody.digest(custody.protected_bytes(READINESS_CONFIG, 0o600)) == scope["tunnel_sha256"],
            "Machine readiness inputs differ from independent approval")
    for line in raw.decode().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            require(re.fullmatch(r'header\s*=\s*"CF-Access-Client-(Id|Secret): [A-Za-z0-9._-]+"', line.strip())
                    is not None, "Invalid machine readiness configuration")


def authenticate(scope: dict, env: dict) -> None:
    listener = command(*app._compose_args(ENV), "port", "caddy", "8080", env=env)
    match = re.fullmatch(r"127\.0\.0\.1:([0-9]+)", listener)
    require(match is not None, "Readiness listener must use loopback")
    command("systemd-run", "--wait", "--pipe", "--collect", f"--unit={READINESS_UNIT}",
            "--property=RuntimeMaxSec=300s", "--property=TimeoutStopSec=10s", "--property=KillMode=control-group",
            "--property=UMask=0077", "/usr/bin/python3", str(SOURCE / "deployment/recovery_readiness.py"),
            scope["origin"], str(ACCESS), match.group(1), "clean", timeout=320)


def install(scope: dict, approval_digest: str) -> None:
    with release_lock():
        install_state = InstallState(ROOT, approval_digest)
        phase = install_state.phase()
        if phase == "complete":
            release_state.sync_dir(install_state.directory)
            print("First installation was already accepted.")
            return
        verify_installed_units(scope)
        require_routing_fenced()
        verify_storage(scope)
        verify_environment(scope)
        check_initial_access(scope)
        verify_pair()
        verify_artifacts(scope)
        verify_mongo(scope, initial=True)
        env = app._compose_environment(ENV, PAIR, ROOT, scope["filesystem_uuid"])
        app._check_compose(ENV, env, PAIR)
        already_running = verify_containers(env, fresh=phase == "new")
        if phase == "new":
            require({item.name for item in (ROOT / "state").iterdir()} == {".inspectra-storage-uuid"},
                    "Existing application or management data is not a fresh installation")
            install_state.begin()
        gate = gate_state(phase == "committed", may_initialize=not already_running and phase != "committed")
        if not already_running:
            if gate.state()["status"] == "OPEN":
                # Recovery after a reboot between admission reopening and journal removal.
                verify_empty_ledger()
                now = datetime.now(timezone.utc)
                state = gate.begin_close(REQUEST, now, now + timedelta(hours=2), purpose="release_maintenance")
                require(state.get("request_id") == REQUEST, "First install could not reacquire admission")
            command(*app._compose_up_command(ENV), timeout=180, env=env)
        app._wait_for_liveness(ENV, env)
        verify_empty_ledger()
        verify_containers(env, running=True)
        authenticate(scope, env)
        require_routing_fenced()
        verify_mongo(scope, initial=True)
        verify_storage(scope)
        verify_environment(scope)
        check_initial_access(scope)
        verify_containers(env, running=True)
        install_state.commit()
        if gate.state()["status"] == "CLOSING":
            gate.set_open_when_idle(expected_purpose="release_maintenance", expected_request_id=REQUEST,
                                    check_idle=verify_empty_ledger, timeout=5)
        else:
            verify_empty_ledger()
        release_state.sync_dir(gate.state_path.parent)
        install_state.finish()
        print("Clean host accepted. Enable ordinary routing only after operator review.")


def clean_training_idle(states: tuple[str, ...], *, offline: bool = False) -> None:
    # A new host has no maintenance-disposition or namespace-handoff authority.
    if offline or stop.ACTIVE_STATES.intersection(states):
        raise stop.SafeStopError("active or unresolved clean-host training prevents maintenance")


def prepare_restart() -> None:
    with release_lock():
        stop._verify_running_backend_gate()
        gate = stop._gate_class()(stop.GATE_ROOT)
        current = gate.state()
        now = datetime.now(stop.TZ)
        require(stop._window(now), "A clean application restart requires the operating window")
        if current["status"] == "OPEN":
            current = gate.begin_close(RESTART_REQUEST, now, now + timedelta(hours=2),
                                       purpose="release_maintenance")
        require(current.get("purpose") == "release_maintenance" and current.get("request_id") == RESTART_REQUEST,
                "A different operation owns admission")
        require(stop._wait_active_idle(gate, timeout=30), "Active or unresolved work prevents restart")
        print("Clean application drained. Proceed with systemctl restart inspectra-app.service.")


def recover_restart() -> int:
    gate = stop._gate_class()(stop.GATE_ROOT)
    state = gate.state()
    if state.get("purpose") != "release_maintenance" or state.get("request_id") != RESTART_REQUEST:
        return stop.recover_start()
    require(stop._window(datetime.now(stop.TZ)), "A clean application restart requires the operating window")
    for name in (app.BACKEND_NAME, app.CADDY_NAME):
        running = command("docker", "inspect", "--format", "{{.State.Running}}", name)
        require(running == "false", "Restart admission cannot reopen before both app containers have stopped")
    gate.set_open_when_idle(expected_purpose="release_maintenance", expected_request_id=RESTART_REQUEST,
                            check_idle=stop._require_durable_idle, timeout=5)
    return 0


def main(args: list[str]) -> int:
    try:
        require(bool(args), "Usage: clean_host.py first-install|storage-guard|app|safe-stop")
        mode, *rest = args
        # Fixed local tools, daemon and protected input files. Ignore caller overrides.
        os.environ.clear()
        os.environ.update(PATH="/usr/sbin:/usr/bin:/sbin:/bin", DOCKER_HOST="unix:///var/run/docker.sock")
        scope, digest = approved_host()
        open_release_lock().close()
        app.DEFAULT_STORAGE_UUID = stop.STORAGE_UUID = scope["filesystem_uuid"]
        app.SOURCE_ROOT = stop.SOURCE_ROOT = SOURCE
        app.CLEAN_HOST_WRAPPER = SOURCE / "deployment/clean_host.py"
        if mode == "storage-guard" and not rest:
            return 0
        if mode == "first-install" and not rest:
            install(scope, digest)
            return 0
        require(InstallState(ROOT, digest).phase() == "complete", "First-install transaction remains incomplete")
        verify_environment(scope)
        stop._assert_training_maintenance_safe = clean_training_idle
        if mode == "require-installed" and not rest:
            return 0
        if mode == "prepare-restart" and not rest:
            prepare_restart()
            return 0
        if mode == "app" and rest in (["start"], ["stop"]):
            if rest == ["start"]:
                verify_pair()
                wait_for_local_mongo()
                verify_mongo(scope, initial=False)
            return app.main(rest)
        if mode == "safe-stop" and rest and rest[0] in {
            "request", "attempt", "verify-stop-safe", "verify-image", "recover-start", "fail-start"
        }:
            if rest == ["recover-start"]:
                return recover_restart()
            return stop.main(rest)
        raise BootstrapError("Unsupported clean-host lifecycle command")
    except BootstrapError as exc:
        print(f"Clean host refused. {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"Clean host refused ({type(exc).__name__}). Preserve release and lifecycle state.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
