from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

import pytest
from PIL import Image

from mvtec_system.data.dataset_import import (
    DatasetImportError,
    DatasetImportLimits,
    DatasetImportRequest,
    _cleanup_stage,
    import_dataset,
)
from mvtec_system.data.dataset_spec import validate_dataset


def _image(path: Path, color=(20, 30, 40)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color).save(path)


def _train_dataset(root: Path, categories=("bearing", "gear")) -> Path:
    for index, category in enumerate(categories):
        _image(root / category / "train" / "good" / "sample.png", (index, 50, 80))
    return root


def _request(source: Path, managed: Path, *, kind="folder", profile="train_only_anomaly", **kwargs):
    return DatasetImportRequest(source, kind, managed, profile, **kwargs)


def test_folder_import_is_portable_atomic_and_independent(tmp_path):
    source = _train_dataset(tmp_path / "source", ("odd_category", "gear"))
    before = (source / "gear/train/good/sample.png").read_bytes()
    result = import_dataset(_request(source, tmp_path / "managed"))
    assert result.status == "completed"
    assert result.root_discovery["status"] == "found"
    assert result.root_discovery["structurally_compatible"] is True
    assert result.manifest.full_content_validation == "not_run"
    assert result.manifest.training_eligibility == "not_established"
    manifest_path = result.import_root / "import_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert result.manifest.file_count == 2
    assert all(not Path(row["relative_path"]).is_absolute() for row in manifest["files"])
    assert str(source.resolve()) not in manifest_path.read_text(encoding="utf-8")
    assert result.import_root.name != "odd_category"
    assert (source / "gear/train/good/sample.png").read_bytes() == before
    (source / "gear/train/good/sample.png").write_bytes(b"later source change")
    assert (result.dataset_root / "gear/train/good/sample.png").read_bytes() == before
    assert validate_dataset(result.dataset_root, profile="train_only_anomaly").valid


@pytest.mark.parametrize("count", [1, 2, 3, 15, 16])
def test_dynamic_category_counts_import(tmp_path, count):
    names = tuple(f"product_{i:02d}" for i in range(count))
    source = _train_dataset(tmp_path / f"src{count}", names)
    result = import_dataset(_request(source, tmp_path / f"managed{count}"))
    assert result.root_discovery["structurally_compatible"] is True
    spec = validate_dataset(result.dataset_root, profile="train_only_anomaly")
    assert spec.category_count == count
    assert list(spec.category_to_index) == sorted(names)


def test_zip_import_discovers_single_enclosing_root_and_matches_folder(tmp_path):
    source = _train_dataset(tmp_path / "folder" / "bundle", ("alpha", "zeta", "unfamiliar"))
    zip_path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(source.parent).as_posix())
    folder = import_dataset(_request(source.parent, tmp_path / "managed-folder"))
    zipped = import_dataset(_request(zip_path, tmp_path / "managed-zip", kind="zip"))
    assert zipped.root_discovery["selected_relative_root"] == "bundle"
    assert folder.manifest.import_content_fingerprint == zipped.manifest.import_content_fingerprint
    assert zipped.manifest.source_archive_sha256
    assert zipped.manifest.source_archive_size_bytes == zip_path.stat().st_size
    assert [row.relative_path for row in zipped.manifest.files] == sorted(row.relative_path for row in zipped.manifest.files)


def test_ambiguous_roots_require_explicit_selection(tmp_path):
    source = tmp_path / "container"
    _train_dataset(source / "first", ("a",))
    _train_dataset(source / "second", ("b",))
    ambiguous = import_dataset(_request(source, tmp_path / "managed-ambiguous"))
    assert ambiguous.root_discovery["status"] == "ambiguous"
    assert ambiguous.dataset_root is None
    selected = import_dataset(_request(source, tmp_path / "managed-selected", selected_relative_root="first"))
    assert selected.root_discovery["structurally_compatible"] is True
    assert selected.dataset_root.name == "first"


def test_labeled_evaluation_profile_imports_and_preserves_mask(tmp_path):
    root = tmp_path / "labeled"
    _image(root / "thing/train/good/train.png")
    _image(root / "thing/test/good/good.png", (90, 80, 70))
    _image(root / "thing/test/scratch/defect.png", (220, 0, 0))
    mask = root / "thing/ground_truth/scratch/defect_mask.png"
    mask.parent.mkdir(parents=True)
    Image.new("L", (8, 6), 255).save(mask)
    result = import_dataset(_request(root, tmp_path / "managed", profile="labeled_evaluation"))
    assert result.root_discovery["structurally_compatible"] is True
    validation = validate_dataset(result.dataset_root, profile="labeled_evaluation")
    assert validation.valid
    assert validation.evaluation_eligible is False  # one-category production classifier capability is distinct


@pytest.mark.parametrize("name", [
    "../escape", "CON", "bad:name", "trailing.", "two\\parts", "..\\escape", "a\\..\\escape",
    "C:/drive/file", "//server/share/file", "bad/stream:name", "trailing /file",
])
def test_unsafe_zip_paths_are_rejected_without_escape(tmp_path, name):
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(name, b"x")
    if name == "two\\parts":
        raw = archive_path.read_bytes().replace(b"two/parts", b"two\\parts")
        archive_path.write_bytes(raw)
    managed = tmp_path / "managed"
    with pytest.raises(DatasetImportError):
        import_dataset(_request(archive_path, managed, kind="zip"))
    assert not (tmp_path / "escape").exists()
    assert not list((managed / ".staging").glob("*"))


def test_zip_duplicate_case_collision_and_file_directory_conflict(tmp_path):
    for entries in [("A/file.png", "a/other.png"), ("x", "x/y.png"), ("same", "same")]:
        archive_path = tmp_path / f"{len(list(tmp_path.iterdir()))}.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            for name in entries:
                archive.writestr(name, b"x")
        with pytest.raises(DatasetImportError):
            import_dataset(_request(archive_path, tmp_path / "managed", kind="zip"))


def test_zip_symlink_entry_and_unsupported_compression_rejected(tmp_path):
    archive_path = tmp_path / "link.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        info = zipfile.ZipInfo("link")
        info.create_system = 3
        info.external_attr = (0o120777 << 16)
        archive.writestr(info, "target")
    with pytest.raises(DatasetImportError, match="special entry"):
        import_dataset(_request(archive_path, tmp_path / "managed", kind="zip"))

    special = tmp_path / "special.zip"
    with zipfile.ZipFile(special, "w") as archive:
        info = zipfile.ZipInfo("fifo")
        info.create_system = 3
        info.external_attr = (0o010644 << 16)
        archive.writestr(info, "")
    with pytest.raises(DatasetImportError, match="special entry"):
        import_dataset(_request(special, tmp_path / "managed-special", kind="zip"))


def test_zip_actual_byte_quota_and_ratio_are_enforced(tmp_path):
    archive_path = tmp_path / "large.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("alpha/train/good/data.bin", b"1234567890")
    limits = DatasetImportLimits(max_input_bytes=10_000, max_entries=20, max_files=10,
        max_single_file_bytes=5, max_total_bytes=50, max_compression_ratio=500,
        max_path_length=200, max_directory_depth=10, min_free_bytes=0)
    with pytest.raises(DatasetImportError, match="declared size"):
        import_dataset(_request(archive_path, tmp_path / "managed", kind="zip", limits=limits))


def test_zip_ratio_depth_and_input_size_limits(tmp_path):
    archive_path = tmp_path / "ratio.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("a/train/good/data.bin", b"0" * 20_000)
    limits = DatasetImportLimits(max_input_bytes=100_000, max_entries=50, max_files=10,
        max_single_file_bytes=30_000, max_total_bytes=30_000, max_compression_ratio=2,
        max_path_length=200, max_directory_depth=10, min_free_bytes=0)
    with pytest.raises(DatasetImportError, match="compression-ratio"):
        import_dataset(_request(archive_path, tmp_path / "managed", kind="zip", limits=limits))
    deeper = tmp_path / "deep.zip"
    with zipfile.ZipFile(deeper, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("a/b/c/d/e/file.bin", b"1")
    shallow = DatasetImportLimits(max_input_bytes=100_000, max_entries=50, max_files=10,
        max_single_file_bytes=30_000, max_total_bytes=30_000, max_compression_ratio=500,
        max_path_length=200, max_directory_depth=3, min_free_bytes=0)
    with pytest.raises(DatasetImportError, match="deep"):
        import_dataset(_request(deeper, tmp_path / "managed2", kind="zip", limits=shallow))
    tiny = DatasetImportLimits(max_input_bytes=1, max_entries=50, max_files=10,
        max_single_file_bytes=30_000, max_total_bytes=30_000, max_compression_ratio=500,
        max_path_length=200, max_directory_depth=10, min_free_bytes=0)
    with pytest.raises(DatasetImportError, match="archive-size"):
        import_dataset(_request(deeper, tmp_path / "managed3", kind="zip", limits=tiny))


def test_malformed_and_truncated_zip_are_rejected(tmp_path):
    for payload in (b"not zip", b"PK\x03\x04truncated"):
        archive_path = tmp_path / f"bad-{len(payload)}.zip"
        archive_path.write_bytes(payload)
        with pytest.raises(DatasetImportError):
            import_dataset(_request(archive_path, tmp_path / "managed", kind="zip"))


def test_zip_crc_failure_is_rejected(tmp_path):
    archive_path = tmp_path / "crc.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("a/train/good/file.bin", b"A" * 200)
    raw = bytearray(archive_path.read_bytes())
    offset = raw.find(b"A" * 200)
    assert offset >= 0
    raw[offset + 10] ^= 1
    archive_path.write_bytes(raw)
    managed = tmp_path / "managed"
    with pytest.raises(DatasetImportError):
        import_dataset(_request(archive_path, managed, kind="zip"))
    assert not list((managed / "imports").glob("*"))
    assert not list((managed / ".staging").glob("*"))


def test_zip_unsupported_compression_and_encryption_flags_are_rejected(tmp_path):
    unsupported = tmp_path / "unsupported.zip"
    with zipfile.ZipFile(unsupported, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("x", b"x")
    raw = bytearray(unsupported.read_bytes())
    # ZIP local and central compression method fields are both at offset +8.
    local = raw.find(b"PK\x03\x04")
    central = raw.find(b"PK\x01\x02")
    raw[local + 8:local + 10] = (99).to_bytes(2, "little")
    raw[central + 10:central + 12] = (99).to_bytes(2, "little")
    unsupported.write_bytes(raw)
    with pytest.raises(DatasetImportError, match="compression"):
        import_dataset(_request(unsupported, tmp_path / "managed", kind="zip"))

    encrypted = tmp_path / "encrypted.zip"
    with zipfile.ZipFile(encrypted, "w") as archive:
        archive.writestr("x", b"x")
    raw = bytearray(encrypted.read_bytes())
    local = raw.find(b"PK\x03\x04"); central = raw.find(b"PK\x01\x02")
    raw[local + 6] |= 1; raw[central + 8] |= 1
    encrypted.write_bytes(raw)
    with pytest.raises(DatasetImportError, match="Encrypted"):
        import_dataset(_request(encrypted, tmp_path / "managed2", kind="zip"))


def test_source_destination_overlap_and_symlink_policy(tmp_path):
    source = _train_dataset(tmp_path / "source")
    managed_inside = source / "managed"
    with pytest.raises(DatasetImportError, match="inside the source"):
        import_dataset(_request(source, managed_inside))
    assert not managed_inside.exists()
    link = tmp_path / "link"
    try:
        link.symlink_to(source, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Host does not permit creating a directory symlink: {type(exc).__name__}")
    with pytest.raises(DatasetImportError):
        import_dataset(_request(link, tmp_path / "managed2"))


def test_existing_import_is_never_overwritten(tmp_path, monkeypatch):
    source = _train_dataset(tmp_path / "source", ("a",))
    managed = tmp_path / "managed"
    identifier = "a" * 32
    target = managed / "imports" / identifier
    target.mkdir(parents=True)
    sentinel = target / "keep.txt"
    sentinel.write_text("keep")
    class FixedId:
        def __init__(self, value): self.hex = value
    values = iter((FixedId(identifier), FixedId("b" * 32)))
    monkeypatch.setattr("mvtec_system.data.dataset_import.uuid.uuid4", lambda: next(values))
    with pytest.raises((DatasetImportError, FileExistsError)):
        import_dataset(_request(source, managed))
    assert sentinel.read_text() == "keep"


def test_failed_promotion_cleans_only_owned_stage(tmp_path, monkeypatch):
    source = _train_dataset(tmp_path / "source", ("a",))
    managed = tmp_path / "managed"
    outside = tmp_path / "keep.txt"
    outside.write_text("untouched")
    def fail_publication(*args):
        raise OSError("injected promotion failure")
    monkeypatch.setattr("mvtec_system.data.dataset_import.atomic_rename_noreplace", fail_publication)
    with pytest.raises(DatasetImportError):
        import_dataset(_request(source, managed))
    assert not list((managed / ".staging").glob("*"))
    assert outside.read_text() == "untouched"
    assert list((managed / "failures").glob("*.json"))


def test_cleanup_refuses_unowned_staging_directory(tmp_path):
    parent = tmp_path / ".staging"
    stage = parent / "foreign"
    stage.mkdir(parents=True)
    (stage / ".inspectra-import-owner").write_text("other-owner")
    sentinel = stage / "keep.txt"
    sentinel.write_text("untouched")
    assert _cleanup_stage(stage, parent, "this-owner") is False
    assert sentinel.read_text() == "untouched"


def test_destination_creation_race_fails_without_replacing_existing(tmp_path, monkeypatch):
    source = _train_dataset(tmp_path / "source", ("a",))
    managed = tmp_path / "managed"
    import mvtec_system.data.dataset_import as importer
    actual_publish = importer.atomic_rename_noreplace
    def create_then_publish(src, dst):
        Path(dst).mkdir()
        (Path(dst) / "keep.txt").write_text("raced")
        return actual_publish(src, dst)
    monkeypatch.setattr(importer, "atomic_rename_noreplace", create_then_publish)
    with pytest.raises(DatasetImportError):
        import_dataset(_request(source, managed))
    target = next((managed / "imports").iterdir())
    assert (target / "keep.txt").read_text() == "raced"
    assert not list((managed / ".staging").glob("*"))


def test_concurrent_import_processes_publish_distinct_complete_datasets(tmp_path):
    source = _train_dataset(tmp_path / "source", ("a",))
    managed = tmp_path / "managed"
    ready = [tmp_path / "import-ready-a", tmp_path / "import-ready-b"]
    go = tmp_path / "import-go"
    child_code = r'''import json, sys, time
from pathlib import Path
from mvtec_system.data.dataset_import import DatasetImportRequest, import_dataset
source, managed, ready, go = map(Path, sys.argv[1:5])
ready.write_text("ready", encoding="ascii")
while not go.exists(): time.sleep(.005)
result = import_dataset(DatasetImportRequest(source, "folder", managed, "train_only_anomaly"))
print(json.dumps({"status": result.status, "import_id": result.import_id}))
'''
    source_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(source_root / "src"), str(source_root))), PYTHONDONTWRITEBYTECODE="1")
    processes = [
        subprocess.Popen([sys.executable, "-c", child_code, str(source), str(managed), str(ready_path), str(go)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, shell=False)
        for ready_path in ready
    ]
    try:
        deadline = __import__("time").monotonic() + 30
        while not all(path.exists() for path in ready) and __import__("time").monotonic() < deadline:
            if any(process.poll() is not None for process in processes):
                break
            __import__("time").sleep(.02)
        assert all(path.exists() for path in ready), "concurrent import processes did not reach the start gate"
        go.write_text("go", encoding="ascii")
        results = [process.communicate(timeout=45) for process in processes]
    finally:
        go.touch(exist_ok=True)
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

    payloads = []
    for process, (stdout, stderr) in zip(processes, results):
        assert process.returncode == 0, stderr
        payloads.append(json.loads(stdout.strip()))
    import_ids = [payload["import_id"] for payload in payloads]
    assert len(set(import_ids)) == 2
    for payload in payloads:
        assert payload["status"] == "completed"
        import_root = managed / "imports" / payload["import_id"]
        manifest = json.loads((import_root / "import_manifest.json").read_text(encoding="utf-8"))
        assert manifest["import_status"] == "completed"
        assert (import_root / "content" / "a" / "train" / "good" / "sample.png").is_file()
    assert not list((managed / ".staging").glob("*"))


def test_invalid_display_name_and_profile_selection_are_not_paths(tmp_path):
    source = _train_dataset(tmp_path / "source", ("a",))
    with pytest.raises(DatasetImportError):
        import_dataset(_request(source, tmp_path / "managed", display_name="bad\nname"))
    result = import_dataset(_request(source, tmp_path / "managed2", selected_relative_root="../../outside"))
    assert result.dataset_root is None
    assert result.root_discovery["status"] == "invalid_selection"
    manifest_text = (result.import_root / "import_manifest.json").read_text(encoding="utf-8")
    assert "../../outside" not in manifest_text


def test_folder_quota_failure_records_no_completed_import(tmp_path):
    source = _train_dataset(tmp_path / "source", ("a", "b"))
    limits = DatasetImportLimits(max_input_bytes=100, max_entries=100, max_files=1,
        max_single_file_bytes=1000, max_total_bytes=1000, max_compression_ratio=100,
        max_path_length=200, max_directory_depth=20, min_free_bytes=0)
    managed = tmp_path / "managed"
    with pytest.raises(DatasetImportError):
        import_dataset(_request(source, managed, limits=limits))
    assert not list((managed / "imports").glob("*"))
    assert not list((managed / ".staging").glob("*"))


def test_zip_entry_count_limit_is_enforced(tmp_path):
    archive_path = tmp_path / "entries.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("one", b"1")
        archive.writestr("two", b"2")
    limits = DatasetImportLimits(max_input_bytes=10_000, max_entries=1, max_files=10,
        max_single_file_bytes=100, max_total_bytes=100, max_compression_ratio=10,
        max_path_length=200, max_directory_depth=10, min_free_bytes=0)
    with pytest.raises(DatasetImportError, match="entry limit"):
        import_dataset(_request(archive_path, tmp_path / "managed", kind="zip", limits=limits))


def test_import_cli_success_and_invalid_source_combinations(tmp_path):
    source = _train_dataset(tmp_path / "source", ("a", "b"))
    managed = tmp_path / "managed"
    command = [sys.executable, "scripts/import_dataset.py", "--source-folder", str(source),
               "--managed-root", str(managed), "--profile", "train_only_anomaly"]
    env = os.environ.copy(); env["PYTHONPATH"] = "src;."; env["PYTHONDONTWRITEBYTECODE"] = "1"
    success = subprocess.run(command, capture_output=True, text=True, env=env, timeout=60)
    assert success.returncode == 0, success.stderr
    assert json.loads(success.stdout)["status"] == "completed"
    invalid = subprocess.run(command + ["--source-zip", "unused.zip"], capture_output=True, text=True, env=env, timeout=60)
    assert invalid.returncode != 0
    assert "not allowed with argument" in invalid.stderr


def test_insufficient_storage_and_manifest_failure_do_not_publish(tmp_path, monkeypatch):
    source = _train_dataset(tmp_path / "source", ("a",))
    managed = tmp_path / "low-space"
    monkeypatch.setattr("mvtec_system.data.dataset_import.shutil.disk_usage",
                        lambda _: type("Usage", (), {"free": 1})())
    limits = DatasetImportLimits(min_free_bytes=10)
    with pytest.raises(DatasetImportError, match="free-space"):
        import_dataset(_request(source, managed, limits=limits))
    assert not (managed / ".staging").exists()
    assert not (managed / "imports").exists()
    monkeypatch.undo()

    managed2 = tmp_path / "manifest-failure"
    def fail_manifest(path, payload):
        if path.name == "import_manifest.json":
            raise OSError("injected")
        return None
    monkeypatch.setattr("mvtec_system.data.dataset_import._write_json_exclusive", fail_manifest)
    with pytest.raises(DatasetImportError):
        import_dataset(_request(source, managed2))
    assert not list((managed2 / ".staging").glob("*"))
    assert not list((managed2 / "imports").glob("*"))


def test_source_mutation_during_copy_is_rejected(tmp_path, monkeypatch):
    source = _train_dataset(tmp_path / "source", ("a",))
    data = source / "a/train/good/sample.png"
    original_scan = __import__("mvtec_system.data.dataset_import", fromlist=["_scan_folder"])._scan_folder
    calls = 0
    def mutate_after_snapshot(path, limits):
        nonlocal calls
        result = original_scan(path, limits)
        calls += 1
        if calls == 1:
            data.write_bytes(data.read_bytes() + b"changed")
        return result
    monkeypatch.setattr("mvtec_system.data.dataset_import._scan_folder", mutate_after_snapshot)
    managed = tmp_path / "managed"
    with pytest.raises(DatasetImportError, match="changed"):
        import_dataset(_request(source, managed))
    assert data.exists()
    assert not list((managed / ".staging").glob("*"))
    assert not list((managed / "imports").glob("*"))
