from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import pytest

from mvtec_system.portable_fs import atomic_rename_noreplace
from mvtec_system.portable_fs import atomic_write_noreplace
import mvtec_system.portable_fs as portable_fs


def test_atomic_rename_noreplace_preserves_existing_target(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    target = tmp_path / "target"
    stage.mkdir()
    (stage / "payload").write_text("new", encoding="utf-8")
    target.mkdir()
    (target / "payload").write_text("owner", encoding="utf-8")

    with pytest.raises(FileExistsError):
        atomic_rename_noreplace(stage, target)

    assert (target / "payload").read_text(encoding="utf-8") == "owner"
    assert (stage / "payload").read_text(encoding="utf-8") == "new"


def test_atomic_write_uses_bounded_sibling_temp_name_for_long_receipt_target(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / ("validation-" + "a" * 48 + ".json")
    observed = {}
    original = portable_fs.atomic_rename_noreplace

    def record_source(source, destination):
        observed["source"] = Path(source)
        observed["destination"] = Path(destination)
        return original(source, destination)

    monkeypatch.setattr(portable_fs, "atomic_rename_noreplace", record_source)
    atomic_write_noreplace(target, b'{"completed":true}\n')

    assert observed["source"].parent == target.parent
    assert observed["destination"] == target
    assert len(observed["source"].name) <= 40
    assert target.read_bytes() == b'{"completed":true}\n'


def test_concurrent_atomic_publication_has_one_complete_winner(tmp_path: Path) -> None:
    destination = tmp_path / "published"
    stages = []
    for label in ("first", "second"):
        stage = tmp_path / f"stage-{label}"
        stage.mkdir()
        (stage / "payload").write_text(label, encoding="utf-8")
        stages.append(stage)

    gate = threading.Barrier(2)

    def publish(stage: Path) -> str:
        gate.wait()
        try:
            atomic_rename_noreplace(stage, destination)
            return "published"
        except FileExistsError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(publish, stages))

    assert sorted(outcomes) == ["conflict", "published"]
    assert (destination / "payload").read_text(encoding="utf-8") in {"first", "second"}
    assert sum(stage.exists() for stage in stages) == 1


def test_independent_processes_cannot_replace_published_candidate(tmp_path: Path) -> None:
    destination = tmp_path / "published"
    stages = []
    for label in ("process-a", "process-b"):
        stage = tmp_path / label
        stage.mkdir()
        (stage / "payload").write_text(label, encoding="utf-8")
        stages.append(stage)
    ready = [tmp_path / "ready-a", tmp_path / "ready-b"]
    go = tmp_path / "go"
    code = r'''import sys, time
from pathlib import Path
from mvtec_system.portable_fs import atomic_rename_noreplace
stage, destination, ready, go = map(Path, sys.argv[1:5])
ready.write_text("ready", encoding="ascii")
while not go.exists(): time.sleep(.005)
try:
    atomic_rename_noreplace(stage, destination)
except FileExistsError:
    print("conflict")
else:
    print("published")
'''
    source_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(source_root / "src"), str(source_root))), PYTHONDONTWRITEBYTECODE="1")
    processes = [subprocess.Popen([sys.executable, "-c", code, str(stage), str(destination), str(ready_path), str(go)],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, shell=False)
                 for stage, ready_path in zip(stages, ready)]
    try:
        deadline = time.monotonic() + 15
        while not all(path.exists() for path in ready) and time.monotonic() < deadline:
            if any(process.poll() is not None for process in processes):
                break
            time.sleep(.01)
        assert all(path.exists() for path in ready), "publication contenders did not reach the common start gate"
        go.write_text("go", encoding="ascii")
        results = [process.communicate(timeout=15) for process in processes]
    finally:
        go.touch(exist_ok=True)
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

    outcomes = sorted(stdout.strip() for stdout, _stderr in results)
    assert outcomes == ["conflict", "published"]
    assert (destination / "payload").read_text(encoding="utf-8") in {"process-a", "process-b"}
    assert sum(stage.exists() for stage in stages) == 1


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux renameat2 failure behavior is Linux-specific")
def test_cross_filesystem_publication_is_rejected(tmp_path: Path) -> None:
    alternate_fs = Path("/dev/shm")
    if not alternate_fs.is_dir() or os.stat(tmp_path).st_dev == os.stat(alternate_fs).st_dev:
        pytest.skip("No second writable filesystem is available for this test")
    stage = tmp_path / "ext4-stage"
    stage.mkdir()
    (stage / "payload").write_text("complete", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="inspectra-publish-", dir=alternate_fs) as destination_parent:
        destination = Path(destination_parent) / "published"
        with pytest.raises(OSError) as error:
            atomic_rename_noreplace(stage, destination)
        assert error.value.errno == errno.EXDEV
        assert stage.is_dir() and not destination.exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Unsupported renameat2 behavior is Linux-specific")
def test_missing_renameat2_fails_closed(tmp_path: Path, monkeypatch) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "payload").write_text("complete", encoding="utf-8")
    destination = tmp_path / "published"
    monkeypatch.setattr(portable_fs.ctypes, "CDLL", lambda *_args, **_kwargs: object())
    with pytest.raises(OSError) as error:
        atomic_rename_noreplace(stage, destination)
    assert error.value.errno == errno.ENOTSUP
    assert stage.is_dir() and not destination.exists()


def test_process_exit_immediately_after_publication_leaves_complete_destination(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "manifest.json").write_text('{"complete":true}', encoding="utf-8")
    (stage / "payload.bin").write_bytes(bytes(range(256)) * 64)
    destination = tmp_path / "published"
    code = (
        "import os,sys; from pathlib import Path; "
        "from mvtec_system.portable_fs import atomic_rename_noreplace; "
        "atomic_rename_noreplace(Path(sys.argv[1]),Path(sys.argv[2])); os._exit(0)"
    )
    source_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(source_root / "src"), str(source_root))), PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-c", code, str(stage), str(destination)], env=env, shell=False, timeout=15)
    assert result.returncode == 0
    assert not stage.exists()
    assert (destination / "manifest.json").read_text(encoding="utf-8") == '{"complete":true}'
    assert (destination / "payload.bin").read_bytes() == bytes(range(256)) * 64
