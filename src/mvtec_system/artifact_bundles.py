"""Portable, independently verifiable generic Exact-kNN artifact bundles.

The v1 contract packages existing Task 2.4 training outputs.  It does not
train, activate, or promise runtime compatibility for a model.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import torch

from .data.dataset_spec import validate_category_mapping

EXACT_SCHEMA = "inspectra-exact-knn-generic-v1"
PATCHCORE_SCHEMA = "inspectra-raw-patchcore-localization-v2"
_HEX = re.compile(r"^[0-9a-f]{64}$")


def _portable_identifier(value: Any) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 128 and value not in {".", ".."} and not any(ch in value for ch in ("/", "\\", ":"))


class ArtifactBundleError(ValueError):
    """Bundle failed structural, provenance, or integrity validation."""


def verify_training_sources(training_output: str | Path, dataset_root: str | Path) -> dict[str, Any]:
    """Verify the normal-source paths recorded by TrainingResult against a caller-selected root."""
    root = Path(dataset_root)
    if not root.is_dir() or root.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(root)):
        raise ArtifactBundleError("dataset root must be an existing non-link directory")
    root = root.resolve(strict=True)
    provenance = _json(Path(training_output) / "training_provenance.json")
    mapping = provenance.get("training_spec", {}).get("category_to_index", {})
    records = provenance.get("split_records")
    if not isinstance(records, list) or not records:
        raise ArtifactBundleError("training source records are missing")
    checked = []
    for row in records:
        rel = PurePosixPath(str(row.get("relative_path", "")))
        if rel.is_absolute() or not rel.parts or ".." in rel.parts or "\\" in str(row.get("relative_path")) or ":" in str(row.get("relative_path")):
            raise ArtifactBundleError("unsafe training source path")
        path = root.joinpath(*rel.parts)
        current = root
        for part in rel.parts:
            current = current / part
            if current.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(current)):
                raise ArtifactBundleError("dataset source contains a link or junction")
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ArtifactBundleError("training source escaped its selected dataset root")
        if type(row.get("size_bytes")) is not int or resolved.stat().st_size != row["size_bytes"] or _sha256(resolved) != row.get("sha256"):
            raise ArtifactBundleError("training source is missing or changed from recorded identity")
        checked.append({"relative_path": rel.as_posix(), "category": row.get("category"), "split": row.get("split"), "size_bytes": row["size_bytes"], "sha256": row["sha256"]})
    checked.sort(key=lambda x: (mapping.get(x["category"], 2**31), x["relative_path"], x["split"]))
    return {"status": "verified", "verification_scope": "all persisted normal train/validation source files only", "dataset_root_recorded": False,
            "file_count": len(checked), "source_inventory_fingerprint": _canonical_hash(checked), "records": checked}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ArtifactBundleError("duplicate JSON object key")
            out[key] = value
        return out
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ArtifactBundleError("required JSON is unreadable or malformed") from exc
    if not isinstance(value, dict):
        raise ArtifactBundleError("required JSON root must be an object")
    return value


def _relative_file(root: Path, value: str) -> Path:
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or "\\" in value or ":" in value:
        raise ArtifactBundleError("unsafe manifest-relative file reference")
    path = root.joinpath(*p.parts)
    cursor = root
    for part in p.parts:
        cursor = cursor / part
        if cursor.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(cursor)):
            raise ArtifactBundleError("symlinked bundle files are not supported")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve(strict=True)) or not resolved.is_file():
        raise ArtifactBundleError("bundle file is missing or outside bundle root")
    return resolved


def _file_inventory(root: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(path)):
            raise ArtifactBundleError("bundle may not contain symlinks")
        if path.is_file() and path.name != "manifest.json":
            rel = path.relative_to(root).as_posix()
            result[rel] = {"size_bytes": path.stat().st_size, "sha256": _sha256(path)}
    return result


def build_exact_knn_bundle(training_output: str | Path, destination: str | Path, *, dataset_root: str | Path | None = None, synthetic_fixture: bool = False) -> dict[str, Any]:
    """Package complete existing Task 2.4 outputs into an immutable directory."""
    source = Path(training_output).resolve(strict=True)
    dest = Path(destination).absolute()
    if not source.is_dir() or dest.exists():
        raise ArtifactBundleError("training output must exist and destination must be new")
    if dest.resolve(strict=False).is_relative_to(source):
        raise ArtifactBundleError("bundle destination cannot be inside training output")
    if dataset_root is not None and dest.resolve(strict=False).is_relative_to(Path(dataset_root).resolve(strict=True)):
        raise ArtifactBundleError("bundle destination cannot be inside the source dataset")
    provenance = _json(source / "training_provenance.json")
    source_check = verify_training_sources(source, dataset_root) if dataset_root is not None else None
    if provenance.get("schema_version") != "inspectra-training-preparation-v1" or provenance.get("deployment_ready") is not False:
        raise ArtifactBundleError("unsupported or ready-state training provenance")
    spec = provenance.get("training_spec", {})
    if not _portable_identifier(spec.get("dataset_identifier")):
        raise ArtifactBundleError("dataset identifier must be portable and independent of filesystem location")
    encoder_meta = spec.get("encoder", {})
    approved_encoder = (encoder_meta.get("model_name"), encoder_meta.get("model_revision")) == ("dinov2_vitb14", "7764ea0f912e53c92e82eb78a2a1631e92725fc8")
    if not synthetic_fixture and not approved_encoder:
        raise ArtifactBundleError("non-fixture Exact-kNN bundles require the approved frozen DINOv2 provenance")
    mapping = spec.get("category_to_index")
    try:
        categories = validate_category_mapping(mapping)
    except (TypeError, ValueError) as exc:
        raise ArtifactBundleError("training category mapping is invalid") from exc
    mode = spec.get("classifier_mode")
    expected_mode = {1: "single_category", 2: "binary_logistic_regression"}.get(len(categories), "multiclass_logistic_regression")
    if mode != expected_mode:
        raise ArtifactBundleError("classifier mode does not match category inventory")
    records = provenance.get("split_records")
    if not isinstance(records, list) or not records:
        raise ArtifactBundleError("training split provenance is missing")
    split_rows = []
    seen = set()
    for row in records:
        if not isinstance(row, dict) or row.get("category") not in mapping or row.get("split") not in {"train", "validation"}:
            raise ArtifactBundleError("invalid training split record")
        rel = PurePosixPath(str(row.get("relative_path", "")))
        sha = row.get("sha256")
        if rel.is_absolute() or ".." in rel.parts or "\\" in str(row.get("relative_path")) or not isinstance(sha, str) or not _HEX.fullmatch(sha):
            raise ArtifactBundleError("unsafe or malformed training source identity")
        key = (row["category"], rel.as_posix())
        if key in seen:
            raise ArtifactBundleError("duplicate training membership")
        seen.add(key)
        split_rows.append({"relative_path": rel.as_posix(), "category": row["category"], "split": row["split"], "size_bytes": row["size_bytes"], "sha256": sha})
    if any(not any(r["category"] == c and r["split"] == s for r in split_rows) for c in categories for s in ("train", "validation")):
        raise ArtifactBundleError("every category needs train and validation membership")
    if provenance.get("stage_status", {}).get("exact_knn_feature_banks") != "executed_per_category_with_existing_exact_algorithm":
        raise ArtifactBundleError("complete Exact-kNN banks were not produced")
    if not isinstance(provenance.get("image_thresholds"), dict) or not isinstance(provenance["image_thresholds"].get("categories"), dict):
        raise ArtifactBundleError("image thresholds are missing")
    if set(provenance["image_thresholds"]["categories"]) != set(categories):
        raise ArtifactBundleError("image threshold coverage differs from category inventory")
    if not isinstance(provenance.get("pixel_thresholds"), dict) or set(provenance["pixel_thresholds"].get("categories", {})) != set(categories):
        raise ArtifactBundleError("pixel threshold coverage differs from category inventory")

    staging_parent = dest.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{dest.name}.stage-", dir=staging_parent))
    try:
        # Whitelist only required outputs, preserving mode-specific absence.
        common = ["training_provenance.json", "classification_split.csv", "image_thresholds.json", "pixel_thresholds.json"]
        for rel in common:
            src = source / rel
            if not src.is_file():
                raise ArtifactBundleError(f"required training output is missing: {rel}")
            shutil.copy2(src, stage / rel)
        for category in categories:
            rel = Path("exact_knn") / category / "feature_bank.pt"
            src = source / rel
            if not src.is_file():
                raise ArtifactBundleError(f"category feature bank missing: {category}")
            (stage / rel.parent).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, stage / rel)
            metadata = source / "exact_knn" / category / "bank_metadata.json"
            if metadata.is_file():
                shutil.copy2(metadata, stage / "exact_knn" / category / "bank_metadata.json")
        if mode == "single_category":
            policy = provenance.get("routing_policy", {})
            if policy.get("automatic_routing_supported") is not False:
                raise ArtifactBundleError("single-category trusted-context policy is absent")
            (stage / "single_category.json").write_text(json.dumps({"category": categories[0], "policy": "trusted_intended_category_required", "automatic_routing_supported": False, "confidence": None}, indent=2) + "\n", encoding="utf-8")
        else:
            for rel in ("classifier/classifier.pt", "classifier/class_mapping.json", "classifier/classifier_training_config.json", "global_embeddings.pt", "routing_calibration.json"):
                src = source / rel
                if not src.is_file():
                    raise ArtifactBundleError(f"classifier-mode output is missing: {rel}")
                target = stage / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
        if source_check is not None:
            after_source_check = verify_training_sources(source, dataset_root)
            if after_source_check["source_inventory_fingerprint"] != source_check["source_inventory_fingerprint"]:
                raise ArtifactBundleError("training source inventory changed while exact bundle was packaged")
        split_fingerprint = _canonical_hash(split_rows)
        content_fp = spec.get("dataset_fingerprint")
        if not isinstance(content_fp, str) or not _HEX.fullmatch(content_fp):
            raise ArtifactBundleError("dataset fingerprint is invalid")
        manifest = {
            "schema_version": EXACT_SCHEMA, "bundle_type": "exact_knn", "bundle_id": dest.name,
            "build_status": "complete", "verification_status": "pending_independent_verification",
            "runtime_compatibility_status": "not_assessed_task_2_6",
            "dataset": {"identifier": spec.get("dataset_identifier"), "content_fingerprint": content_fp,
                        "content_fingerprint_scope": "Task 2.3 DatasetSpec inventory; profile-scoped; see provenance",
                        "profile": spec.get("dataset_profile"), "training_source_fingerprint": _canonical_hash(split_rows),
                        "training_source_fingerprint_scope": "normal train/good files in persisted train/validation split"},
            "source_currentness": "verified" if source_check else "provenance_only_not_rehashed",
            "source_currentness_receipt": source_check,
            "category_mapping": mapping, "categories": categories, "classifier_mode": mode,
            "is_synthetic_fixture": bool(synthetic_fixture),
            "encoder_provenance": "deterministic_fake_encoder_test_fixture" if synthetic_fixture else "approved_frozen_dinov2",
            "classifier_serialization_version": {"single_category": None, "binary_logistic_regression": 2, "multiclass_logistic_regression": 1}[mode],
            "class_order": categories if mode != "single_category" else [],
            "encoder": spec.get("encoder"), "preprocessing": spec.get("preprocessing"),
            "decision_profile": {"method": "exact_knn", "image_size": [256, 256], "thresholds": "image_thresholds.json", "pixel_thresholds": "pixel_thresholds.json"},
            "split_membership": split_rows, "split_fingerprint": split_fingerprint,
            "files": _file_inventory(stage), "created_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            "deployment_eligible": False,
        }
        manifest["manifest_identity"] = _canonical_hash(manifest)
        (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        verify_generic_bundle(stage, expected_type="exact_knn")
        if dest.exists():
            raise ArtifactBundleError("destination appeared during build")
        os.replace(stage, dest)
        return verify_generic_bundle(dest, expected_type="exact_knn")
    except Exception:
        # Keep failed staging evidence; never publish a partial final bundle.
        try:
            (stage / "build_state.json").write_text(json.dumps({"status": "failed"}), encoding="utf-8")
        except OSError:
            pass
        raise


def _portable_rgb_tensor(path: Path) -> torch.Tensor:
    """Apply the approved original-RGB Lanczos 320px PatchCore input profile."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ArtifactBundleError("multi-frame localization inputs are unsupported")
        image = image.convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)
        pixels = np.array(image, copy=True)
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


def _write_localization_image(source: Path, output: Path) -> None:
    from PIL import Image
    with Image.open(source) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ArtifactBundleError("multi-frame localization inputs are unsupported")
        image.convert("RGB").resize((320, 320), Image.Resampling.LANCZOS).save(output, format="PNG")


def _float32_key(values):
    import numpy as np
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return np.where((bits & np.uint32(0x80000000)) != 0, np.bitwise_not(bits), bits ^ np.uint32(0x80000000)).astype(np.uint32)


def _key_float32(key: int) -> float:
    import numpy as np
    value = np.uint32(key)
    bits = value ^ np.uint32(0x80000000) if value & np.uint32(0x80000000) else np.bitwise_not(value)
    return float(np.asarray([bits], dtype=np.uint32).view(np.float32)[0])


def _external_float32_quantile(path: Path, count: int, q: float, *, chunk_elements: int = 1_000_000) -> dict[str, Any]:
    """Compute an exact linear float32 quantile using bounded radix passes."""
    import numpy as np
    if count < 1 or not 0.0 < q <= 1.0:
        raise ArtifactBundleError("external quantile requires scores and q in (0,1]")
    data = np.memmap(path, dtype=np.float32, mode="r", shape=(count,))
    for start in range(0, count, chunk_elements):
        if not np.isfinite(data[start : start + chunk_elements]).all():
            raise ArtifactBundleError("non-finite validation score in calibration input")

    def select(rank: int) -> int:
        prefix = 0
        local_rank = rank
        for shift in (24, 16, 8, 0):
            counts = np.zeros(256, dtype=np.int64)
            for start in range(0, count, chunk_elements):
                keys = _float32_key(data[start : start + chunk_elements])
                if shift != 24:
                    keys = keys[(keys >> np.uint32(shift + 8)) == np.uint32(prefix)]
                buckets = ((keys >> np.uint32(shift)) & np.uint32(0xFF)).astype(np.int64)
                counts += np.bincount(buckets, minlength=256).astype(np.int64)
            cumulative = np.cumsum(counts)
            bucket = int(np.searchsorted(cumulative, local_rank + 1, side="left"))
            before = int(cumulative[bucket - 1]) if bucket else 0
            local_rank -= before
            prefix = (prefix << 8) | bucket
        return prefix

    # torch.quantile converts the quantile tensor to the score dtype before
    # computing the interpolation position; mirror that float32 rounding.
    q32 = float(torch.tensor(q, dtype=torch.float32).item())
    position = q32 * (count - 1)
    lower_rank, upper_rank = int(math.floor(position)), int(math.ceil(position))
    lower, upper = _key_float32(select(lower_rank)), _key_float32(select(upper_rank))
    fraction = position - lower_rank
    threshold_tensor = torch.tensor(lower, dtype=torch.float32) + (torch.tensor(upper, dtype=torch.float32) - torch.tensor(lower, dtype=torch.float32)) * torch.tensor(fraction, dtype=torch.float32)
    threshold = float(threshold_tensor.item())
    accepted = 0
    for start in range(0, count, chunk_elements):
        accepted += int(np.count_nonzero(data[start : start + chunk_elements] <= threshold))
    del data
    return {"threshold": threshold, "target_acceptance_rate": q, "observed_acceptance_rate": accepted / count,
            "sample_count": count, "quantile": q, "quantile_interpolation": "linear", "decision_rule": "score >= threshold -> DEFECT; otherwise GOOD"}


def build_generic_patchcore_bundle(
    training_output: str | Path,
    dataset_root: str | Path,
    destination: str | Path,
    *,
    encoder: Any,
    synthetic_fixture: bool = False,
) -> dict[str, Any]:
    """Build generic Raw PatchCore from the hash-backed Task 2.4 handoff.

    `encoder` is injected to support deterministic synthetic tests. Production
    callers must supply the approved frozen DINOv2 wrapper; this function never
    initializes or downloads a model itself.
    """
    from .anomaly.detectors import PatchCoreDetector
    from .anomaly.multi_layer import MultiLayerConfig

    source = Path(training_output).resolve(strict=True)
    root = Path(dataset_root).resolve(strict=True)
    dest = Path(destination).absolute()
    if dest.exists():
        raise ArtifactBundleError("PatchCore destination already exists")
    if dest.resolve(strict=False).is_relative_to(root) or dest.resolve(strict=False).is_relative_to(source):
        raise ArtifactBundleError("PatchCore destination must be outside dataset and training-output roots")
    provenance = _json(source / "training_provenance.json")
    spec = provenance.get("training_spec", {})
    if not _portable_identifier(spec.get("dataset_identifier")):
        raise ArtifactBundleError("dataset identifier must be portable and independent of filesystem location")
    mapping = spec.get("category_to_index")
    try:
        categories = validate_category_mapping(mapping)
    except (TypeError, ValueError) as exc:
        raise ArtifactBundleError("handoff category mapping is invalid") from exc
    handoff = provenance.get("patchcore_input_contract", {})
    if handoff.get("status") != "validated_original_training_sources_available" or handoff.get("source_paths_are_relative") is not True:
        raise ArtifactBundleError("Task 2.4 hash-backed Raw PatchCore handoff is unavailable")
    rows = provenance.get("split_records")
    contract_rows = handoff.get("categories")
    if not isinstance(rows, list) or not rows or not isinstance(contract_rows, dict) or set(contract_rows) != set(categories):
        raise ArtifactBundleError("handoff split membership or category records are incomplete")
    if not root.is_dir() or root.is_symlink():
        raise ArtifactBundleError("explicit dataset root must be a real directory")
    root = root.resolve(strict=True)
    membership = []
    by_category: dict[str, dict[str, list[Path]]] = {c: {"train": [], "validation": []} for c in categories}
    normalized = []
    for row in rows:
        category, split = row.get("category"), row.get("split")
        raw_rel = row.get("relative_path")
        rel = PurePosixPath(str(raw_rel))
        if category not in by_category or split not in {"train", "validation"} or rel.is_absolute() or ".." in rel.parts or "\\" in str(raw_rel) or ":" in str(raw_rel):
            raise ArtifactBundleError("unsafe or invalid handoff membership record")
        if rel.parts[:3] != (category, "train", "good"):
            raise ArtifactBundleError("PatchCore handoff must reference original category/train/good images")
        path = root.joinpath(*rel.parts)
        cursor = root
        for part in rel.parts:
            cursor = cursor / part
            if cursor.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(cursor)):
                raise ArtifactBundleError("PatchCore source path contains a link or junction")
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ArtifactBundleError("PatchCore source escaped dataset root")
        if type(row.get("size_bytes")) is not int or resolved.stat().st_size != row["size_bytes"] or _sha256(resolved) != row.get("sha256"):
            raise ArtifactBundleError("PatchCore source file is stale relative to training handoff")
        by_category[category][split].append(resolved)
        item = {"relative_path": rel.as_posix(), "category": category, "split": split, "size_bytes": row["size_bytes"], "sha256": row["sha256"]}
        membership.append(item)
        normalized.append(item)
    expected = {json.dumps(r, sort_keys=True) for r in rows}
    actual = {json.dumps(r, sort_keys=True) for r in membership}
    if expected != actual:
        raise ArtifactBundleError("PatchCore handoff membership disagrees with split records")
    flattened = [item for category in categories for item in contract_rows[category]]
    if {json.dumps(r, sort_keys=True) for r in flattened} != expected:
        raise ArtifactBundleError("PatchCore source handoff differs from persisted training split")
    if any(not by_category[c]["train"] or not by_category[c]["validation"] for c in categories):
        raise ArtifactBundleError("each category needs train and validation images")
    normalized.sort(key=lambda r: (mapping[r["category"]], r["relative_path"]))
    source_fp = _canonical_hash(normalized)
    if not isinstance(spec.get("dataset_fingerprint"), str) or not _HEX.fullmatch(spec["dataset_fingerprint"]):
        raise ArtifactBundleError("training handoff dataset fingerprint is invalid")
    cfg = getattr(encoder, "config", None)
    model_name = getattr(cfg, "model_name", None)
    revision = getattr(cfg, "model_revision", None)
    if (model_name, revision) != ("dinov2_vitb14", "7764ea0f912e53c92e82eb78a2a1631e92725fc8"):
        if not synthetic_fixture:
            raise ArtifactBundleError("production Raw PatchCore requires the approved frozen DINOv2 identity")
    if tuple(getattr(cfg, "image_size", ())) != (320, 320) or tuple(getattr(encoder, "patch_grid", ())) != (23, 23) or tuple(getattr(encoder, "padded_size", ())) != (322, 322):
        raise ArtifactBundleError("encoder is incompatible with the approved 320px/23x23/322px localization geometry")
    config = MultiLayerConfig(layers=(5, 8, 11), neighborhood_size=3, coreset_ratio=0.10, coreset_max_points=50_000, seed=42)
    if getattr(encoder, "forward", None) is None:
        raise ArtifactBundleError("encoder must expose the existing forward feature interface")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{dest.name}.stage-", dir=dest.parent))
    try:
        (stage / "build_state.json").write_text(json.dumps({"status": "building"}), encoding="utf-8")
        thresholds: dict[str, Any] = {"artifact_version": "v1", "threshold_type": "pixel_level", "calibration_split": "known_normal_validation", "target_acceptance_rate": 0.99, "categories": {}, "protocol": {"strategy": "normal_only_quantile", "test_labels_used": False}}
        results = {}
        for category in categories:
            with tempfile.TemporaryDirectory(prefix="inspectra-pc-input-", dir=dest.parent) as temp_name:
                local_train = []
                for index, original in enumerate(by_category[category]["train"]):
                    path = Path(temp_name) / f"train-{index:06d}.png"
                    _write_localization_image(original, path)
                    local_train.append(path)
                detector = PatchCoreDetector(config=config, k=1).fit(category, local_train, encoder, batch_size=1)
            if tuple(detector.coreset.shape[1:]) != (2304,) or detector.coreset.dtype != torch.float32 or not torch.isfinite(detector.coreset).all():
                raise ArtifactBundleError("PatchCore detector produced an incompatible coreset")
            score_path = stage / f".validation-scores-{category}.f32"
            score_count = 0
            with score_path.open("wb") as score_stream:
                for path in by_category[category]["validation"]:
                    features = encoder.forward(_portable_rgb_tensor(path).unsqueeze(0))
                    result = detector.predict_batch(features)[0]
                    score_map = torch.as_tensor(result.anomaly_map, dtype=torch.float32)
                    if tuple(score_map.shape) != (320, 320) or not torch.isfinite(score_map).all():
                        raise ArtifactBundleError("validation map violates Raw PatchCore geometry or finiteness")
                    flat = score_map.detach().cpu().contiguous().numpy()
                    flat.tofile(score_stream)
                    score_count += int(flat.size)
                    del features, result, score_map, flat
            threshold = _external_float32_quantile(score_path, score_count, 0.99)
            score_path.unlink()
            thresholds["categories"][category] = threshold
            category_dir = stage / "categories" / category
            detector.save(category_dir)
            coreset_path = category_dir / "coreset.pt"
            metadata = {"category": category, "status": "complete", "training_images": len(by_category[category]["train"]),
                        "validation_images": len(by_category[category]["validation"]), "coreset_points": int(detector.coreset.shape[0]),
                        "feature_dimension": 2304, "dtype": "float32", "image_size": [320, 320], "padded_size": [322, 322],
                        "patch_grid": [23, 23], "pixel_threshold": threshold,
                        "training_membership_sha256": _canonical_hash([r for r in normalized if r["category"] == category and r["split"] == "train"])}
            (category_dir / "metadata.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            results[category] = {"coreset_path": f"categories/{category}/coreset.pt", "metadata_path": f"categories/{category}/metadata.json", "coreset_points": int(detector.coreset.shape[0])}
            del detector
        (stage / "pixel_thresholds.json").write_text(json.dumps(thresholds, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        (stage / "training_membership.json").write_text(json.dumps(normalized, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        # Ensure sources did not change while the category-local build ran.
        post = verify_training_sources(source, root)
        if post["source_inventory_fingerprint"] != source_fp:
            raise ArtifactBundleError("source inventory changed during PatchCore construction")
        encoder_id = {"model_name": model_name, "model_revision": revision}
        (stage / "build_state.json").unlink()
        manifest = {"schema_version": PATCHCORE_SCHEMA, "bundle_type": "patchcore", "bundle_id": dest.name,
                    "build_status": "complete", "verification_status": "pending_independent_verification", "deployment_eligible": False,
                    "is_synthetic_fixture": bool(synthetic_fixture), "encoder_provenance": "deterministic_fake_encoder_test_fixture" if synthetic_fixture else "approved_frozen_dinov2",
                    "dataset": {"identifier": spec.get("dataset_identifier"), "content_fingerprint": spec["dataset_fingerprint"],
                                "content_fingerprint_scope": "Task 2.3 DatasetSpec inventory; profile-scoped; see provenance", "profile": spec.get("dataset_profile"),
                                "training_source_fingerprint": source_fp, "training_source_fingerprint_scope": "normal train/good files in persisted train/validation split"},
                    "source_currentness": "verified", "source_currentness_scope": "normal train/validation sources only", "source_currentness_receipt": post,
                    "category_mapping": mapping, "categories": categories, "class_order": categories,
                    "encoder": spec.get("encoder"), "encoder_identity": encoder_id,
                    "localization_profile": {"method": "Raw PatchCore", "image_size": [320, 320], "padded_size": [322, 322], "patch_grid": [23, 23],
                        "patch_size": 14, "feature_layers": [5, 8, 11], "feature_dimension_per_layer": 768, "feature_dimension": 2304,
                        "normalization": "ImageNet", "resize": "RGB Lanczos", "padding": "replicate bottom/right", "neighborhood_size": 3,
                        "coreset_ratio": 0.10, "coreset_max_points": 50000, "coreset_seed": 42, "distance": "exact Euclidean", "k": 1,
                        "threshold_policy": "normal-only validation pixel-score quantile", "threshold_quantile": 0.99},
                    "split_membership": normalized, "split_fingerprint": _canonical_hash(normalized),
                    "category_results": results, "threshold_file": "pixel_thresholds.json", "files": _file_inventory(stage),
                    "verification_semantics": "integrity and artifact contract only; not runtime authorization"}
        manifest["manifest_identity"] = _canonical_hash(manifest)
        (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        verify_generic_bundle(stage, expected_type="patchcore")
        if dest.exists():
            raise ArtifactBundleError("PatchCore destination appeared during build")
        os.replace(stage, dest)
        return verify_generic_bundle(dest, expected_type="patchcore")
    except Exception as exc:
        try:
            (stage / "build_state.json").write_text(json.dumps({"status": "failed", "error_type": type(exc).__name__}), encoding="utf-8")
        except OSError:
            pass
        raise


def verify_generic_bundle(bundle_dir: str | Path, *, expected_type: str | None = None) -> dict[str, Any]:
    root = Path(bundle_dir).resolve(strict=True)
    manifest = _json(root / "manifest.json")
    schema = manifest.get("schema_version")
    if schema not in {EXACT_SCHEMA, PATCHCORE_SCHEMA}:
        raise ArtifactBundleError(f"unsupported generic bundle schema: {schema!r}")
    kind = manifest.get("bundle_type")
    declared_identity = manifest.get("manifest_identity")
    identity_payload = dict(manifest)
    identity_payload.pop("manifest_identity", None)
    if declared_identity != _canonical_hash(identity_payload):
        raise ArtifactBundleError("manifest identity fingerprint mismatch")
    if expected_type is not None and kind != expected_type:
        raise ArtifactBundleError("bundle type does not match requested verifier")
    mapping = manifest.get("category_mapping")
    try:
        categories = validate_category_mapping(mapping)
    except (TypeError, ValueError) as exc:
        raise ArtifactBundleError("manifest category mapping is invalid") from exc
    if manifest.get("categories") != categories:
        raise ArtifactBundleError("manifest category order conflicts with mapping")
    if not _portable_identifier(manifest.get("dataset", {}).get("identifier")):
        raise ArtifactBundleError("manifest dataset identifier is not portable")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ArtifactBundleError("manifest file inventory is empty")
    normalized = {}
    for name in files:
        if not isinstance(name, str):
            raise ArtifactBundleError("manifest file path must be a string")
        norm = name.casefold()
        if norm in normalized:
            raise ArtifactBundleError("case-insensitive duplicate manifest path")
        normalized[norm] = name
    for name, entry in files.items():
        path = _relative_file(root, name)
        if not isinstance(entry, dict) or type(entry.get("size_bytes")) is not int or entry["size_bytes"] != path.stat().st_size or entry.get("sha256") != _sha256(path):
            raise ArtifactBundleError(f"file size or SHA-256 mismatch: {name}")
    actual = set(_file_inventory(root))
    if actual != set(files):
        raise ArtifactBundleError("manifest inventory does not match bundle payload files")
    if manifest.get("build_status") != "complete" or manifest.get("deployment_eligible") is not False:
        raise ArtifactBundleError("bundle is incomplete or makes an unsupported deployment claim")
    if kind == "exact_knn":
        if manifest.get("is_synthetic_fixture") not in (True, False):
            raise ArtifactBundleError("Exact-kNN fixture provenance is missing")
        if manifest.get("is_synthetic_fixture") and manifest.get("encoder_provenance") != "deterministic_fake_encoder_test_fixture":
            raise ArtifactBundleError("Exact-kNN synthetic encoder provenance is inconsistent")
        if not manifest.get("is_synthetic_fixture") and manifest.get("encoder_provenance") != "approved_frozen_dinov2":
            raise ArtifactBundleError("Exact-kNN production encoder provenance is inconsistent")
        if not manifest.get("is_synthetic_fixture") and (manifest.get("encoder", {}).get("model_name"), manifest.get("encoder", {}).get("model_revision")) != ("dinov2_vitb14", "7764ea0f912e53c92e82eb78a2a1631e92725fc8"):
            raise ArtifactBundleError("production Exact-kNN encoder identity is not the approved frozen model")
        membership = manifest.get("split_membership")
        if not isinstance(membership, list) or not membership or _canonical_hash(membership) != manifest.get("split_fingerprint"):
            raise ArtifactBundleError("Exact-kNN split membership or fingerprint is invalid")
        dataset = manifest.get("dataset", {})
        if dataset.get("training_source_fingerprint") != _canonical_hash(membership):
            raise ArtifactBundleError("Exact-kNN training-source fingerprint is invalid")
        if manifest.get("source_currentness") == "verified":
            receipt = manifest.get("source_currentness_receipt")
            if not isinstance(receipt, dict) or receipt.get("status") != "verified" or receipt.get("records") != membership or receipt.get("source_inventory_fingerprint") != dataset.get("training_source_fingerprint"):
                raise ArtifactBundleError("Exact-kNN source-currentness receipt conflicts with membership")
        if any(item.get("category") not in categories or item.get("split") not in {"train", "validation"} for item in membership):
            raise ArtifactBundleError("Exact-kNN membership references an invalid category or split")
        mode = manifest.get("classifier_mode")
        if mode not in {"single_category", "binary_logistic_regression", "multiclass_logistic_regression"}:
            raise ArtifactBundleError("invalid classifier mode")
        if mode == "single_category":
            single = _json(root / "single_category.json")
            if single.get("confidence") is not None or single.get("automatic_routing_supported") is not False:
                raise ArtifactBundleError("single category must not fabricate classifier confidence")
            if len(categories) != 1:
                raise ArtifactBundleError("single category mode needs exactly one category")
        else:
            payload = torch.load(_relative_file(root, "classifier/classifier.pt"), map_location="cpu", weights_only=True)
            if not isinstance(payload, dict):
                raise ArtifactBundleError("classifier payload is malformed")
            weights, bias = payload.get("weights"), payload.get("bias")
            if not isinstance(weights, torch.Tensor) or not isinstance(bias, torch.Tensor) or not torch.isfinite(weights).all() or not torch.isfinite(bias).all():
                raise ArtifactBundleError("classifier tensors are invalid")
            if mode == "binary_logistic_regression":
                if len(categories) != 2 or payload.get("representation_version") != 2 or tuple(weights.shape[:1]) != (1,) or tuple(bias.shape) != (1,):
                    raise ArtifactBundleError("binary classifier representation is incompatible")
                classes = payload.get("classes")
                if not isinstance(classes, torch.Tensor) or classes.dtype != torch.int64 or classes.tolist() != [0, 1]:
                    raise ArtifactBundleError("binary class order is invalid")
            else:
                if len(categories) < 3 or weights.ndim != 2 or weights.shape[0] != len(categories) or tuple(bias.shape) != (len(categories),):
                    raise ArtifactBundleError("multiclass classifier shape conflicts with category mapping")
                classes = payload.get("classes")
                if not isinstance(classes, torch.Tensor) or classes.dtype != torch.int64 or classes.tolist() != list(range(len(categories))):
                    raise ArtifactBundleError("multiclass class order is invalid")
            from .classification.classifier import predict_linear_classifier
            _, probabilities = predict_linear_classifier(payload, torch.zeros((1, weights.shape[1]), dtype=torch.float32))
            if probabilities.shape != (1, len(categories)) or not torch.isfinite(probabilities).all():
                raise ArtifactBundleError("classifier probability semantics conflict with declared class count")
            stored_mapping = _json(_relative_file(root, "classifier/class_mapping.json"))
            if stored_mapping.get("category_to_index") != mapping:
                raise ArtifactBundleError("classifier mapping file differs from bundle mapping")
            classifier_record = _json(_relative_file(root, "classifier/classifier_training_config.json"))
            if classifier_record.get("classifier_mode") != mode or classifier_record.get("class_order") != list(range(len(categories))):
                raise ArtifactBundleError("classifier training metadata conflicts with bundle mode or class order")
        thresholds = _json(root / "image_thresholds.json")
        if set(thresholds.get("categories", {})) != set(categories):
            raise ArtifactBundleError("image threshold coverage is incomplete")
        pixel_thresholds = _json(root / "pixel_thresholds.json")
        if set(pixel_thresholds.get("categories", {})) != set(categories):
            raise ArtifactBundleError("pixel threshold coverage is incomplete")
        for table in (thresholds, pixel_thresholds):
            for entry in table["categories"].values():
                value = entry.get("threshold") if isinstance(entry, dict) else None
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not __import__("math").isfinite(float(value)):
                    raise ArtifactBundleError("threshold values must be finite numeric values")
        dimensions = set()
        for category in categories:
            path = _relative_file(root, f"exact_knn/{category}/feature_bank.pt")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            features = payload.get("features") if isinstance(payload, dict) else None
            if not isinstance(features, torch.Tensor) or features.ndim != 2 or features.numel() == 0 or features.dtype != torch.float32 or not torch.isfinite(features).all():
                raise ArtifactBundleError(f"invalid feature bank for {category}")
            bank_metadata = payload.get("metadata", {})
            if not isinstance(bank_metadata, dict) or bank_metadata.get("category") != category or bank_metadata.get("embedding_dimension") != features.shape[1]:
                raise ArtifactBundleError(f"feature-bank metadata conflicts for {category}")
            dimensions.add(int(features.shape[1]))
        if len(dimensions) != 1:
            raise ArtifactBundleError("category feature-bank dimensions are inconsistent")
        if mode != "single_category" and next(iter(dimensions)) != int(weights.shape[1]):
            raise ArtifactBundleError("classifier and Exact-kNN feature dimensions differ")
    elif kind == "patchcore":
        if schema != PATCHCORE_SCHEMA:
            raise ArtifactBundleError("PatchCore bundle schema/type dispatch mismatch")
        if manifest.get("class_order") != categories:
            raise ArtifactBundleError("PatchCore category order conflicts with manifest mapping")
        profile = manifest.get("localization_profile", {})
        expected_profile = {"image_size": [320, 320], "padded_size": [322, 322], "patch_grid": [23, 23],
                            "patch_size": 14, "feature_layers": [5, 8, 11], "feature_dimension": 2304,
                            "neighborhood_size": 3, "distance": "exact Euclidean", "k": 1}
        if any(profile.get(key) != value for key, value in expected_profile.items()):
            raise ArtifactBundleError("PatchCore localization profile is incompatible")
        if manifest.get("source_currentness") != "verified" or not isinstance(manifest.get("split_membership"), list) or not manifest["split_membership"]:
            raise ArtifactBundleError("PatchCore source or split provenance is incomplete")
        if manifest.get("is_synthetic_fixture") not in (True, False):
            raise ArtifactBundleError("PatchCore synthetic provenance is missing")
        if manifest.get("is_synthetic_fixture") and manifest.get("encoder_provenance") != "deterministic_fake_encoder_test_fixture":
            raise ArtifactBundleError("synthetic encoder provenance is inconsistent")
        if not manifest.get("is_synthetic_fixture") and manifest.get("encoder_provenance") != "approved_frozen_dinov2":
            raise ArtifactBundleError("production encoder provenance is inconsistent")
        if not manifest.get("is_synthetic_fixture") and manifest.get("encoder_identity") != {"model_name": "dinov2_vitb14", "model_revision": "7764ea0f912e53c92e82eb78a2a1631e92725fc8"}:
            raise ArtifactBundleError("production PatchCore encoder identity is not the approved frozen model")
        declared_encoder = manifest.get("encoder", {})
        if (declared_encoder.get("model_name"), declared_encoder.get("model_revision")) != (manifest.get("encoder_identity", {}).get("model_name"), manifest.get("encoder_identity", {}).get("model_revision")):
            raise ArtifactBundleError("PatchCore encoder provenance conflicts with its declared encoder identity")
        membership = manifest["split_membership"]
        if _canonical_hash(membership) != manifest.get("split_fingerprint"):
            raise ArtifactBundleError("PatchCore split fingerprint mismatch")
        dataset = manifest.get("dataset", {})
        if dataset.get("training_source_fingerprint") != _canonical_hash(membership):
            raise ArtifactBundleError("PatchCore source fingerprint mismatch")
        source_receipt = manifest.get("source_currentness_receipt")
        if not isinstance(source_receipt, dict) or source_receipt.get("status") != "verified" or source_receipt.get("records") != membership or source_receipt.get("source_inventory_fingerprint") != dataset.get("training_source_fingerprint"):
            raise ArtifactBundleError("PatchCore source-currentness receipt conflicts with membership")
        threshold_file = manifest.get("threshold_file")
        thresholds = _json(_relative_file(root, threshold_file))
        if thresholds.get("threshold_type") != "pixel_level" or thresholds.get("calibration_split") != "known_normal_validation" or set(thresholds.get("categories", {})) != set(categories):
            raise ArtifactBundleError("PatchCore threshold coverage or calibration provenance is invalid")
        for category in categories:
            entry = manifest.get("category_results", {}).get(category)
            if not isinstance(entry, dict):
                raise ArtifactBundleError("PatchCore category result is missing")
            coreset_path = _relative_file(root, entry.get("coreset_path", ""))
            payload = torch.load(coreset_path, map_location="cpu", weights_only=True)
            tensor = payload.get("coreset") if isinstance(payload, dict) else None
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.shape[0] == 0 or tensor.shape[1] != 2304 or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ArtifactBundleError(f"PatchCore coreset tensor is invalid for {category}")
            if payload.get("category") != category or tuple(payload.get("image_size", ())) != (320, 320) or tuple(payload.get("padded_size", ())) != (322, 322) or tuple(payload.get("patch_grid", ())) != (23, 23):
                raise ArtifactBundleError(f"PatchCore coreset metadata conflicts for {category}")
            expected_cfg = {"layers": (5, 8, 11), "neighborhood_size": 3, "coreset_ratio": 0.1, "coreset_max_points": 50000, "reduced_dim": 100, "covariance_regularization": 0.01, "seed": 42}
            payload_cfg = payload.get("config")
            if not isinstance(payload_cfg, dict) or {key: tuple(value) if isinstance(value, list) else value for key, value in payload_cfg.items()} != expected_cfg:
                raise ArtifactBundleError(f"PatchCore detector configuration differs for {category}")
            metadata = _json(_relative_file(root, entry.get("metadata_path", "")))
            if metadata.get("status") != "complete" or metadata.get("feature_dimension") != 2304 or metadata.get("coreset_points") != tensor.shape[0] or metadata.get("pixel_threshold") != thresholds["categories"].get(category):
                raise ArtifactBundleError(f"PatchCore category metadata conflicts for {category}")
            threshold = thresholds["categories"].get(category, {}).get("threshold")
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
                raise ArtifactBundleError(f"PatchCore threshold is invalid for {category}")
            del tensor, payload
    else:
        raise ArtifactBundleError("unsupported generic bundle type")
    # Receipt is computed externally and deliberately excluded from the manifest hash.
    receipt = {"schema_version": schema, "bundle_type": kind, "bundle_id": manifest.get("bundle_id"), "manifest_sha256": _sha256(root / "manifest.json"), "verified_files": len(files), "verification_status": "passed"}
    return receipt


def verify_bundle_pair(exact_knn_dir: str | Path, patchcore_dir: str | Path) -> dict[str, Any]:
    """Verify and compare generic Exact-kNN and Raw PatchCore bundle provenance."""
    exact = Path(exact_knn_dir).resolve(strict=True)
    patch = Path(patchcore_dir).resolve(strict=True)
    er = verify_generic_bundle(exact, expected_type="exact_knn")
    pr = verify_generic_bundle(patch, expected_type="patchcore")
    em, pm = _json(exact / "manifest.json"), _json(patch / "manifest.json")
    issues: list[str] = []
    ed, pd = em.get("dataset", {}), pm.get("dataset", {})
    if ed.get("identifier") != pd.get("identifier"):
        issues.append("dataset_identifier_mismatch")
    for field in ("content_fingerprint", "content_fingerprint_scope", "training_source_fingerprint", "training_source_fingerprint_scope", "profile"):
        if ed.get(field) != pd.get(field):
            issues.append(f"dataset_{field}_mismatch")
    if em.get("source_currentness") != "verified" or pm.get("source_currentness") != "verified":
        issues.append("source_currentness_not_verified_for_both_bundles")
    if em.get("category_mapping") != pm.get("category_mapping") or em.get("categories") != pm.get("categories"):
        issues.append("category_mapping_or_order_mismatch")
    if em.get("split_membership") != pm.get("split_membership") or em.get("split_fingerprint") != pm.get("split_fingerprint"):
        issues.append("split_membership_mismatch")
    ei, pi = em.get("encoder", {}), pm.get("encoder_identity", {})
    if (ei.get("model_name"), ei.get("model_revision")) != (pi.get("model_name"), pi.get("model_revision")):
        issues.append("encoder_identity_mismatch")
    if bool(em.get("is_synthetic_fixture", False)) != bool(pm.get("is_synthetic_fixture", False)):
        issues.append("synthetic_and_production_provenance_mixed")
    if em.get("decision_profile", {}).get("image_size") != [256, 256] or pm.get("localization_profile", {}).get("image_size") != [320, 320]:
        issues.append("declared_preprocessing_profiles_incompatible")
    return {"status": "passed" if not issues else "failed", "issues": issues,
            "exact_knn_manifest_sha256": er["manifest_sha256"], "patchcore_manifest_sha256": pr["manifest_sha256"],
            "deployment_authorized": False}
