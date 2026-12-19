from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import zipfile

import pytest
from PIL import Image

from mvtec_system.data.dataset_import import DatasetImportRequest, import_dataset
from mvtec_system.data.dataset_spec import DatasetValidationLimits
from mvtec_system.data.managed_validation import (
    DatasetValidationConfig,
    ManagedDatasetValidationRequest,
    require_current_training_dataset,
    validate_managed_dataset,
    verify_validation_current,
)


def _image(path: Path, color: tuple[int, int, int] = (20, 30, 40), *, size=(8, 6), mode="RGB") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, color if mode == "RGB" else 255).save(path)


def _train(root: Path, categories=("widget",), samples=2) -> Path:
    for category_index, category in enumerate(categories):
        for sample in range(samples):
            _image(root / category / "train" / "good" / f"normal_{sample}.png",
                   (20 + category_index, 30 + sample, 40))
    return root


def test_validation_lock_contends_across_independent_processes(tmp_path: Path) -> None:
    import sys

    import_root = tmp_path / "managed-import"
    import_root.mkdir()
    ready = tmp_path / "lock-ready"
    source_root = Path(__file__).resolve().parents[3]
    child_code = r'''import sys, time
from pathlib import Path
from mvtec_system.data.managed_validation import _validation_lock
root, ready = map(Path, sys.argv[1:3])
with _validation_lock(root):
    ready.write_text("held", encoding="ascii")
    sys.stdin.readline()
'''
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(source_root / "src"), str(source_root))), PYTHONDONTWRITEBYTECODE="1")
    owner = subprocess.Popen([sys.executable, "-c", child_code, str(import_root), str(ready)], stdin=subprocess.PIPE,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=env, shell=False)
    try:
        deadline = __import__("time").monotonic() + 15
        while not ready.exists() and owner.poll() is None and __import__("time").monotonic() < deadline:
            __import__("time").sleep(0.02)
        assert ready.exists(), owner.stderr.read() if owner.poll() is not None else "lock owner did not start"
        contender_code = r'''import sys
from pathlib import Path
from mvtec_system.data.managed_validation import _validation_lock, ManagedValidationError
try:
    with _validation_lock(Path(sys.argv[1])): pass
except ManagedValidationError as exc:
    sys.exit(17 if exc.code == "VALIDATION_IN_PROGRESS" else 18)
sys.exit(0)
'''
        contender = subprocess.run([sys.executable, "-c", contender_code, str(import_root)], env=env,
                                   capture_output=True, text=True, timeout=15, shell=False)
        assert contender.returncode == 17, contender.stderr or contender.stdout
    finally:
        if owner.stdin:
            owner.stdin.write("\n")
            owner.stdin.flush()
            owner.stdin.close()
        owner.wait(timeout=15)
    assert owner.returncode == 0


def _import(source: Path, managed: Path, *, kind="folder", profile="train_only_anomaly"):
    return import_dataset(DatasetImportRequest(source, kind, managed, profile))


def _validate(managed: Path, imported, *, profile=None, selected=None, limits=None):
    return validate_managed_dataset(ManagedDatasetValidationRequest(
        managed, imported.import_id, profile, selected, limits or DatasetValidationLimits()
    ))


@pytest.mark.parametrize(
    ("count", "mode"),
    [(1, "single_category"), (2, "binary_logistic_regression"),
     (3, "multiclass_logistic_regression"), (15, "multiclass_logistic_regression"),
     (16, "multiclass_logistic_regression")],
)
def test_folder_import_full_validation_and_classifier_mode_without_training(tmp_path, count, mode):
    names = tuple(f"unfamiliar_{i:02d}" for i in range(count))
    imported = _import(_train(tmp_path / "source", names, samples=2), tmp_path / "managed")
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "VALIDATED"
    assert result.receipt and result.receipt.category_count == count
    assert result.receipt.category_to_index == {name: i for i, name in enumerate(sorted(names))}
    assert result.receipt.training_eligible is True
    assert result.receipt.classifier_mode == mode
    assert result.receipt.completed is True
    assert result.receipt_path and result.receipt_path.is_file()


def test_valid_but_insufficient_training_samples_are_not_training_eligible(tmp_path):
    imported = _import(_train(tmp_path / "source", samples=1), tmp_path / "managed")
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "VALIDATED"
    assert result.receipt and result.receipt.training_eligible is False
    assert result.receipt.normal_training_eligible is True
    assert result.receipt.classifier_mode is None
    assert any(issue["code"] == "INSUFFICIENT_NORMAL_SAMPLES" for issue in result.receipt.warnings)


def test_labeled_profile_decodes_images_masks_and_reports_separate_eligibility(tmp_path):
    source = _train(tmp_path / "source", ("odd_part",), samples=2)
    _image(source / "odd_part/test/good/good.png", (10, 20, 30))
    _image(source / "odd_part/test/scratch/bad.png", (90, 20, 30))
    mask = source / "odd_part/ground_truth/scratch/bad_mask.png"
    mask.parent.mkdir(parents=True)
    Image.new("L", (8, 6), 255).save(mask)
    imported = _import(source, tmp_path / "managed", profile="labeled_evaluation")
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "VALIDATED"
    assert result.receipt and result.receipt.evaluation_eligible is True
    assert result.receipt.category_counts["odd_part"]["test_good"] == 1
    assert result.receipt.category_counts["odd_part"]["test_defect"] == 1
    assert result.receipt.category_counts["odd_part"]["associated_masks"] == 1
    assert "pixel_localization_metrics" in result.receipt.metric_capabilities


@pytest.mark.parametrize("profile", ["train_only_anomaly", "labeled_evaluation"])
def test_zip_import_full_validation_accepts_actual_jpeg_images_and_publishes_receipt(tmp_path, profile):
    source = tmp_path / "jpeg-source"
    for index, color in enumerate(((20, 30, 40), (70, 80, 90))):
        path = source / "widget" / "train" / "good" / f"normal_{index}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (19, 15), color).save(path, format="JPEG")
    if profile == "labeled_evaluation":
        for relative, color in (("test/good/normal.jpg", (10, 20, 30)),
                                ("test/scratch/defect.jpg", (120, 30, 40))):
            path = source / "widget" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (19, 15), color).save(path, format="JPEG")
        mask = source / "widget" / "ground_truth" / "scratch" / "defect_mask.png"
        mask.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (19, 15), 255).save(mask, format="PNG")

    archive = tmp_path / f"{profile}.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as zf:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(source).as_posix())
    imported = _import(archive, tmp_path / "managed", kind="zip", profile=profile)
    result = _validate(tmp_path / "managed", imported, profile=profile)
    assert result.state == "VALIDATED", result.error or (result.receipt.errors if result.receipt else None)
    assert result.receipt is not None and result.receipt.completed is True
    assert result.receipt.training_eligible is True
    assert result.receipt_path is not None and result.receipt_path.is_file()
    if profile == "labeled_evaluation":
        assert result.receipt.evaluation_eligible is True
    else:
        assert result.receipt.evaluation_eligible is False
    current = verify_validation_current(tmp_path / "managed", imported.import_id, result.validation_id)
    assert current.current is True and current.training_eligible is True


def test_full_labeled_validation_remains_current_for_evaluation(tmp_path):
    source = _train(tmp_path / "source", ("odd_part",), samples=2)
    _image(source / "odd_part/test/good/good.png", (10, 20, 30))
    _image(source / "odd_part/test/scratch/bad.png", (90, 20, 30))
    mask = source / "odd_part/ground_truth/scratch/bad_mask.png"
    mask.parent.mkdir(parents=True)
    Image.new("L", (8, 6), 255).save(mask)
    imported = _import(source, tmp_path / "managed", profile="labeled_evaluation")
    result = _validate(tmp_path / "managed", imported)

    current = verify_validation_current(tmp_path / "managed", imported.import_id, result.validation_id)

    assert result.receipt and result.receipt.evaluation_eligible is True
    assert current.current is True
    assert current.evaluation_eligible is True


@pytest.mark.parametrize("problem", ["missing_mask", "wrong_geometry", "invalid_mask"])
def test_labeled_profile_rejects_invalid_mask_contract(tmp_path, problem):
    source = _train(tmp_path / "source", ("part",), samples=2)
    _image(source / "part/test/good/good.png")
    _image(source / "part/test/scratch/defect.png")
    mask = source / "part/ground_truth/scratch/defect_mask.png"
    mask.parent.mkdir(parents=True)
    if problem != "missing_mask":
        if problem == "wrong_geometry":
            Image.new("L", (9, 6), 255).save(mask)
        else:
            Image.new("L", (8, 6), 127).save(mask)
    imported = _import(source, tmp_path / "managed", profile="labeled_evaluation")
    result = _validate(tmp_path / "managed", imported, selected=".")
    assert result.state == "INVALID"
    assert result.receipt
    codes = {issue["code"] for issue in result.receipt.errors}
    if problem == "missing_mask":
        assert "MISSING_DEFECT_MASK" in codes
    elif problem == "wrong_geometry":
        assert "MASK_IMAGE_GEOMETRY_MISMATCH" in codes
    else:
        assert "INVALID_MASK" in codes


def test_folder_and_zip_imports_have_equivalent_content_and_dataset_fingerprints(tmp_path):
    source = _train(tmp_path / "source", ("strange", "widget"), samples=2)
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as zf:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(source).as_posix())
    folder_import = _import(source, tmp_path / "managed_folder")
    zip_import = _import(archive, tmp_path / "managed_zip", kind="zip")
    a = _validate(tmp_path / "managed_folder", folder_import)
    b = _validate(tmp_path / "managed_zip", zip_import)
    assert a.state == b.state == "VALIDATED"
    assert a.receipt and b.receipt
    assert a.receipt.import_content_fingerprint == b.receipt.import_content_fingerprint
    assert a.receipt.dataset_spec_fingerprint == b.receipt.dataset_spec_fingerprint
    assert a.receipt.import_id != b.receipt.import_id


def test_missing_or_malformed_import_manifest_fails_closed(tmp_path):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    path = imported.import_root / "import_manifest.json"
    path.unlink()
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "FAILED"
    assert result.error and result.error["code"] == "RECEIPT_NOT_FOUND"


def test_malformed_import_manifest_json_fails_closed(tmp_path):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    (imported.import_root / "import_manifest.json").write_text("{not-json", encoding="utf-8")
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "FAILED"
    assert result.error and result.error["code"] == "MALFORMED_RECEIPT"


def test_duplicate_json_keys_in_import_manifest_are_rejected(tmp_path):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    path = imported.import_root / "import_manifest.json"
    path.write_text('{"schema_version":"inspectra-dataset-import-v1","schema_version":"forged"}', encoding="utf-8")
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "FAILED"
    assert result.error and result.error["code"] == "DUPLICATE_JSON_KEY"


@pytest.mark.parametrize("field,value,expected", [
    ("schema_version", "unsupported-schema", "UNSUPPORTED_IMPORT_SCHEMA"),
    ("import_id", "0" * 32, "IMPORT_ID_MISMATCH"),
])
def test_unsupported_or_forged_import_receipts_are_rejected(tmp_path, field, value, expected):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    path = imported.import_root / "import_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "FAILED"
    assert result.error and result.error["code"] == expected


def test_manifest_hash_inventory_tampering_is_rejected(tmp_path):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    path = imported.import_root / "import_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["files"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "FAILED"
    assert result.error and result.error["code"] == "INVALID_IMPORT_RECEIPT"


def test_invalid_managed_import_identifier_is_not_a_path(tmp_path):
    from mvtec_system.data.managed_validation import ManagedDatasetValidationRequest
    result = validate_managed_dataset(ManagedDatasetValidationRequest(tmp_path, "..\\outside"))
    assert result.state == "FAILED"
    assert result.error and result.error["code"] == "INVALID_IMPORT_ID"


@pytest.mark.parametrize("mutation", ["replace_same_size", "extra", "missing"])
def test_import_content_mutation_is_stale_and_never_validated(tmp_path, mutation):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    sample = imported.dataset_root / "widget/train/good/normal_0.png"
    if mutation == "replace_same_size":
        data = sample.read_bytes()
        sample.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    elif mutation == "extra":
        _image(imported.dataset_root / "widget/train/good/extra.png")
    else:
        sample.unlink()
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "STALE"
    assert result.receipt is None
    assert result.error and result.error["code"] == "IMPORT_CONTENT_STALE"


def test_same_size_mutation_after_validation_invalidates_receipt(tmp_path):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "VALIDATED" and result.validation_id
    sample = imported.dataset_root / "widget/train/good/normal_0.png"
    data = sample.read_bytes()
    sample.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    current = verify_validation_current(tmp_path / "managed", imported.import_id, result.validation_id)
    assert current.current is False
    assert current.reason and current.reason["code"] == "IMPORT_CONTENT_STALE"


def test_receipt_modification_and_policy_change_invalidate_currentness(tmp_path):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    result = _validate(tmp_path / "managed", imported)
    assert result.receipt_path and result.validation_id
    receipt = json.loads(result.receipt_path.read_text(encoding="utf-8"))
    receipt["training_eligible"] = False
    result.receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    current = verify_validation_current(tmp_path / "managed", imported.import_id, result.validation_id)
    assert current.current is False
    assert current.reason and current.reason["code"] == "VALIDATION_RECEIPT_MODIFIED"


def test_current_training_gate_returns_verified_spec_or_rejection(tmp_path):
    imported = _import(_train(tmp_path / "source", samples=2), tmp_path / "managed")
    result = _validate(tmp_path / "managed", imported)
    current = require_current_training_dataset(tmp_path / "managed", imported.import_id, result.validation_id)
    assert current.current and current.training_eligible and current.dataset_spec is not None
    too_strict = DatasetValidationConfig(limits=DatasetValidationLimits(max_total_pixels=1))
    stale = verify_validation_current(tmp_path / "managed", imported.import_id, result.validation_id, config=too_strict)
    assert not stale.current and stale.reason and stale.reason["code"] == "VALIDATION_POLICY_STALE"
    unverified = require_current_training_dataset(tmp_path / "managed", imported.import_id, "b" * 32)
    assert not unverified.current and unverified.dataset_spec is None


def test_corrupt_image_and_reduced_pixel_budget_are_invalid(tmp_path):
    source = _train(tmp_path / "source")
    bad = source / "widget/train/good/broken.png"
    bad.write_bytes(b"not an image")
    imported = _import(source, tmp_path / "managed")
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "INVALID"
    assert result.receipt and any(issue["code"] == "CORRUPT_IMAGE" for issue in result.receipt.errors)

    imported2 = _import(_train(tmp_path / "source2"), tmp_path / "managed2")
    tiny = DatasetValidationLimits(max_pixels_per_image=10)
    limited = _validate(tmp_path / "managed2", imported2, limits=tiny)
    assert limited.state == "INVALID"
    assert limited.receipt and any(issue["code"] == "VALIDATION_RESOURCE_LIMIT_EXCEEDED" for issue in limited.receipt.errors)


def test_aggregate_pixel_budget_rejects_before_exceeding_work_limit(tmp_path):
    imported = _import(_train(tmp_path / "source", samples=2), tmp_path / "managed")
    limits = DatasetValidationLimits(max_total_pixels=80)
    result = _validate(tmp_path / "managed", imported, limits=limits)
    assert result.state == "INVALID"
    assert result.receipt and any(issue["code"] == "VALIDATION_RESOURCE_LIMIT_EXCEEDED" for issue in result.receipt.errors)


def test_decoded_memory_and_file_count_limits_are_enforced(tmp_path):
    imported = _import(_train(tmp_path / "source", samples=2), tmp_path / "managed")
    memory_limited = _validate(tmp_path / "managed", imported,
                               limits=DatasetValidationLimits(max_decoded_memory_bytes=100))
    assert memory_limited.state == "INVALID"
    assert memory_limited.receipt and any(issue["code"] == "VALIDATION_RESOURCE_LIMIT_EXCEEDED" for issue in memory_limited.receipt.errors)
    count_limited = _validate(tmp_path / "managed", imported,
                              limits=DatasetValidationLimits(max_files=1))
    assert count_limited.state == "INVALID"
    assert count_limited.receipt and any(issue["code"] == "VALIDATION_RESOURCE_LIMIT_EXCEEDED" for issue in count_limited.receipt.errors)
    byte_limited = _validate(tmp_path / "managed", imported,
                             limits=DatasetValidationLimits(max_total_file_bytes=1))
    assert byte_limited.state == "INVALID"
    assert byte_limited.receipt and any(issue["code"] == "VALIDATION_RESOURCE_LIMIT_EXCEEDED" for issue in byte_limited.receipt.errors)


def test_selected_root_must_be_contained_and_supported_profile_is_explicit(tmp_path):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    outside = validate_managed_dataset(ManagedDatasetValidationRequest(
        tmp_path / "managed", imported.import_id, selected_relative_root="../outside"
    ))
    assert outside.state == "FAILED"
    assert outside.error and outside.error["code"] == "SELECTED_ROOT_INVALID"
    unsupported = validate_managed_dataset(ManagedDatasetValidationRequest(
        tmp_path / "managed", imported.import_id, profile="invalid"  # type: ignore[arg-type]
    ))
    assert unsupported.state == "FAILED"
    assert unsupported.error and unsupported.error["code"] == "UNSUPPORTED_PROFILE"


def test_failure_to_publish_receipt_never_reports_validated(tmp_path, monkeypatch):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    import mvtec_system.data.managed_validation as service
    original = service._atomic_write_exclusive

    def fail_receipt(path, data):
        if path.parent.name == "validation_receipts":
            raise service.ManagedValidationError("RECEIPT_PUBLICATION_FAILED", "injected")
        return original(path, data)

    monkeypatch.setattr(service, "_atomic_write_exclusive", fail_receipt)
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "FAILED"
    assert result.receipt is None
    assert not list((imported.import_root / "validation_receipts").glob("*.json"))


def test_content_change_during_full_validation_is_stale(tmp_path, monkeypatch):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    import mvtec_system.data.managed_validation as service
    original = service.validate_dataset

    def validate_then_mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        sample = imported.dataset_root / "widget/train/good/normal_0.png"
        data = sample.read_bytes()
        sample.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        return result

    monkeypatch.setattr(service, "validate_dataset", validate_then_mutate)
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "STALE"
    assert result.error and result.error["code"] == "IMPORT_CONTENT_STALE"
    assert not list((imported.import_root / "validation_receipts").glob("*.json"))


def test_managed_validation_receipt_junction_redirection_fails_closed(tmp_path):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    outside = tmp_path / "outside_receipts"
    outside.mkdir()
    sentinel = outside / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    junction = imported.import_root / "validation_receipts"
    if os.name == "nt":
        completed = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(junction), str(outside)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            pytest.skip("Host did not permit a synthetic junction fixture.")
    else:
        junction.symlink_to(outside, target_is_directory=True)
    try:
        result = _validate(tmp_path / "managed", imported)
        assert result.state == "FAILED"
        assert result.error and result.error["code"] == "UNSAFE_RECEIPT_STORAGE"
        assert sentinel.read_text(encoding="utf-8") == "keep"
        assert not list(outside.glob("*.json"))
    finally:
        if hasattr(os.path, "isjunction") and os.path.isjunction(junction):
            junction.rmdir()
        elif junction.is_symlink():
            junction.unlink()


def test_abandoned_validating_attempt_is_reconciled_as_failed(tmp_path):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    attempts = imported.import_root / "validation_attempts"
    attempts.mkdir()
    interrupted_id = "a" * 32
    (attempts / f"{interrupted_id}.json").write_text(json.dumps({
        "schema_version":"inspectra-validation-attempt-v1",
        "validation_id":interrupted_id,
        "state":"VALIDATING",
        "updated_at_utc":"2026-12-01T00:00:00+00:00",
    }), encoding="utf-8")
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "VALIDATED"
    recovered = json.loads((attempts / f"{interrupted_id}.json").read_text(encoding="utf-8"))
    assert recovered["state"] == "FAILED"


def test_conflicting_validation_attempt_fails_without_success_receipt(tmp_path, monkeypatch):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    import mvtec_system.data.managed_validation as service

    class BusyLock:
        def __enter__(self):
            raise service.ManagedValidationError("VALIDATION_IN_PROGRESS", "injected contention")

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(service, "_validation_lock", lambda _: BusyLock())
    result = _validate(tmp_path / "managed", imported)
    assert result.state == "FAILED"
    assert result.error and result.error["code"] == "VALIDATION_IN_PROGRESS"
    assert not list((imported.import_root / "validation_receipts").glob("*.json"))


def test_cli_success_and_no_overwrite(tmp_path, capsys):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    from scripts.validate_managed_dataset import main
    exit_code = main(["--managed-root", str(tmp_path / "managed"), "--import-id", imported.import_id])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["state"] == "VALIDATED"
    verify_exit = main(["--managed-root", str(tmp_path / "managed"), "--import-id", imported.import_id,
                        "--verify-current", "--validation-id", payload["validation_id"]])
    assert verify_exit == 0
    assert json.loads(capsys.readouterr().out)["current"] is True
    report = tmp_path / "outside" / "report.json"
    exit_code = main(["--managed-root", str(tmp_path / "managed"), "--import-id", imported.import_id,
                      "--output-json", str(report)])
    assert exit_code == 0 and report.is_file()
    before = report.read_bytes()
    exit_code = main(["--managed-root", str(tmp_path / "managed"), "--import-id", imported.import_id,
                      "--output-json", str(report)])
    assert exit_code == 4
    assert report.read_bytes() == before


def test_same_import_revalidation_failure_blocks_older_receipt_currentness(tmp_path):
    imported = _import(_train(tmp_path / "source"), tmp_path / "managed")
    first = _validate(tmp_path / "managed", imported)
    assert first.state == "VALIDATED" and first.validation_id
    changed_limits = DatasetValidationLimits(max_total_pixels=1)
    failed = validate_managed_dataset(ManagedDatasetValidationRequest(
        tmp_path / "managed", imported.import_id, limits=changed_limits
    ), config=DatasetValidationConfig(limits=changed_limits))
    assert failed.state == "INVALID"
    current = verify_validation_current(tmp_path / "managed", imported.import_id, first.validation_id)
    assert not current.current
    assert current.reason and current.reason["code"] == "NEWER_REVALIDATION_NOT_SUCCESSFUL"
