"""Reusable, DatasetSpec-driven preparation and training stages.

This module prepares only normal ``train/good`` inputs. Labeled evaluation
inventory is carried as metadata and is never read by the training stages.
Production artifact packaging and serving readiness remain separate tasks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import random
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from .anomaly.feature_bank import FeatureBankResult, load_or_build_feature_bank
from .anomaly.knn import nearest_neighbor_scores
from .anomaly.maps import make_anomaly_maps
from .anomaly.thresholds import calibrate_category_image_thresholds, calibrate_category_pixel_thresholds
from .classification.calibration import calibrate_open_set_thresholds, save_calibration
from .classification.classifier import LinearClassifierConfig, fit_linear_classifier, save_linear_classifier
from .classification.embeddings import build_global_embedding_artifact
from .core.dinov2 import DINOv2Config
from .core.dinov2 import image_tensor
from .data.dataset_spec import DatasetSpec, validate_category_mapping
from .data.dataset_spec import _is_reparse_or_link
from .data.preprocessing import SUPPORTED_IMAGE_EXTENSIONS, preprocess_image


ClassifierMode = Literal[
    "single_category",
    "binary_logistic_regression",
    "multiclass_logistic_regression",
]

_FORMAT_BY_EXTENSION = {
    ".png": {"PNG"},
    ".jpg": {"JPEG"},
    ".jpeg": {"JPEG"},
    ".bmp": {"BMP"},
    ".tif": {"TIFF"},
    ".tiff": {"TIFF"},
}
_PINNED_MODEL_NAME = "dinov2_vitb14"
_PINNED_MODEL_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


@dataclass(frozen=True)
class TrainingConfig:
    """Small training-stage configuration reusing existing model configs."""

    validation_fraction: float = 0.30
    seed: int = 42
    classifier_config: LinearClassifierConfig = LinearClassifierConfig()
    encoder_config: DINOv2Config = DINOv2Config()
    batch_size: int = 8
    target_acceptance_rate: float = 0.99
    max_bank_gib: float = 4.0
    output_dir: Path | None = None
    classifier_mode: ClassifierMode | None = None
    prepare_exact_knn: bool = True


@dataclass(frozen=True)
class TrainingSpec:
    """Validated dataset identity and explicit training-stage policy."""

    dataset_identifier: str
    dataset_fingerprint: str
    dataset_profile: str
    category_to_index: dict[str, int]
    classifier_mode: ClassifierMode
    validation_fraction: float
    seed: int
    classifier_config: LinearClassifierConfig
    encoder_config: DINOv2Config
    batch_size: int
    target_acceptance_rate: float
    max_bank_gib: float
    output_dir: Path | None
    prepare_exact_knn: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_identifier": self.dataset_identifier,
            "dataset_fingerprint": self.dataset_fingerprint,
            "dataset_profile": self.dataset_profile,
            "category_to_index": self.category_to_index,
            "category_count": len(self.category_to_index),
            "classifier_mode": self.classifier_mode,
            "training_policy": {
                "validation_fraction": self.validation_fraction,
                "seed": self.seed,
                "per_category_seed_offset": "sum(ord(character) for character in category)",
                "split_source": "normal train/good only",
            },
            "classifier_config": asdict(self.classifier_config),
            "encoder": {
                "model_name": self.encoder_config.model_name,
                "model_revision": self.encoder_config.model_revision,
                "feature_layers": list(self.encoder_config.feature_layers),
                "image_size": list(self.encoder_config.image_size),
                "feature_dimension": "reported by frozen encoder at runtime",
            },
            "preprocessing": {
                "decision_and_classifier_profile": "existing RGB Lanczos 256px preprocessing",
                "localization_profile": "raw RGB Lanczos 320px PatchCore inputs remain a separate downstream stage",
            },
            "batch_size": self.batch_size,
            "target_acceptance_rate": self.target_acceptance_rate,
            "max_bank_gib": self.max_bank_gib,
            "output_destination": "caller-selected; absolute path excluded from portable serialization",
            "exact_knn_preparation_requested": self.prepare_exact_knn,
        }


@dataclass(frozen=True)
class TrainingImageRecord:
    relative_path: str
    category: str
    split: Literal["train", "validation"]
    size_bytes: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "category": self.category,
            "split": self.split,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class TrainingResult:
    training_spec: TrainingSpec
    split_records: tuple[TrainingImageRecord, ...]
    classifier: dict[str, Any] | None
    classification_report: dict[str, Any] | None
    routing_calibration: dict[str, Any] | None
    exact_knn_bank_metadata: dict[str, dict[str, Any]]
    image_thresholds: dict[str, Any] | None
    pixel_thresholds: dict[str, Any] | None
    evaluation_inventory: dict[str, Any]
    patchcore_input_contract: dict[str, Any]
    stage_status: dict[str, str]
    output_dir: Path | None

    def provenance(self) -> dict[str, Any]:
        return {
            "schema_version": "inspectra-training-preparation-v1",
            "preparation_status": "training_stages_complete" if self.training_spec.classifier_mode != "single_category" else "single_category_prepared",
            "deployment_ready": False,
            "artifact_packaging": "deferred_to_task_2_5",
            "runtime_readiness": "deferred_to_task_2_6",
            "training_spec": self.training_spec.to_dict(),
            "split_records": [record.to_dict() for record in self.split_records],
            "stage_status": self.stage_status,
            "evaluation_inventory": self.evaluation_inventory,
            "patchcore_input_contract": self.patchcore_input_contract,
            "routing_policy": {
                "automatic_routing_supported": self.training_spec.classifier_mode != "single_category",
                "single_category_policy": "requires trusted intended-category context; no classifier confidence or automatic OOD claim",
            },
            "classifier_summary": None if self.classifier is None else {
                "classifier_mode": self.classifier.get("classifier_mode"),
                "representation_version": self.classifier.get("representation_version"),
                "class_order": self.classifier["classes"].tolist(),
                "coefficient_rows": self.classifier["coefficient_rows"],
                "feature_dimension": self.classifier["feature_dimension"],
                "probability_dimension": self.classifier["probability_dimension"],
            },
            "classification_metrics": self.classification_report,
            "routing_calibration": self.routing_calibration,
            "exact_knn_bank_metadata": self.exact_knn_bank_metadata,
            "image_thresholds": self.image_thresholds,
            "pixel_thresholds": self.pixel_thresholds,
        }


def classifier_mode_for_category_count(category_count: int) -> ClassifierMode:
    if type(category_count) is not int or category_count < 1:
        raise ValueError("Training requires at least one valid category.")
    if category_count == 1:
        return "single_category"
    if category_count == 2:
        return "binary_logistic_regression"
    return "multiclass_logistic_regression"


def create_training_spec(dataset: DatasetSpec, config: TrainingConfig | None = None) -> TrainingSpec:
    config = config or TrainingConfig()
    if not isinstance(dataset, DatasetSpec):
        raise TypeError("Training preparation requires a validated DatasetSpec.")
    if dataset.validation_errors:
        raise ValueError("DatasetSpec contains validation errors.")
    if not dataset.training_eligible:
        raise ValueError("DatasetSpec is not eligible for the existing train/validation split policy.")
    if dataset.profile not in {"train_only_anomaly", "labeled_evaluation"}:
        raise ValueError("Unsupported dataset profile for training.")
    categories = validate_category_mapping(dataset.category_to_index)
    if len(categories) != dataset.category_count:
        raise ValueError("DatasetSpec category inventory and mapping disagree.")
    if not 0.0 < config.validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1).")
    if config.batch_size < 1 or config.max_bank_gib <= 0:
        raise ValueError("batch_size and max_bank_gib must be positive.")
    if not 0.0 < config.target_acceptance_rate <= 1.0:
        raise ValueError("target_acceptance_rate must be in (0, 1].")
    if (config.encoder_config.model_name, config.encoder_config.model_revision) != (_PINNED_MODEL_NAME, _PINNED_MODEL_REVISION):
        raise ValueError("Task 2.4 uses only the approved frozen DINOv2 ViT-B/14 revision.")
    if tuple(config.encoder_config.image_size) != (256, 256) or config.encoder_config.feature_layers:
        raise ValueError("Classifier and Exact-kNN training use the existing 256px final-layer encoder profile.")
    derived_mode = classifier_mode_for_category_count(len(categories))
    if config.classifier_mode is not None and config.classifier_mode != derived_mode:
        raise ValueError("Explicit classifier mode does not match the validated category count.")
    if config.output_dir is not None and Path(config.output_dir).exists():
        raise FileExistsError("Refusing to overwrite an existing training output directory.")
    return TrainingSpec(
        dataset.dataset_identifier,
        dataset.content_fingerprint,
        dataset.profile,
        dataset.category_to_index,
        derived_mode,
        config.validation_fraction,
        config.seed,
        config.classifier_config,
        config.encoder_config,
        config.batch_size,
        config.target_acceptance_rate,
        config.max_bank_gib,
        Path(config.output_dir) if config.output_dir is not None else None,
        config.prepare_exact_knn,
    )


def _split_records(dataset: DatasetSpec, training_spec: TrainingSpec) -> tuple[TrainingImageRecord, ...]:
    root_entry = dataset.canonical_root
    if _is_reparse_or_link(root_entry):
        raise ValueError("DatasetSpec root cannot be redirected by a link or reparse point.")
    root = root_entry.resolve(strict=True)
    records: list[TrainingImageRecord] = []
    digest_splits: dict[str, set[str]] = {}
    for category in dataset.categories:
        files = sorted(category.train_good, key=lambda item: item.relative_path)
        if not files:
            raise ValueError(f"Category {category.name!r} has no normal training images.")
        validation_count = 0 if len(files) <= 1 else min(
            max(1, round(len(files) * training_spec.validation_fraction)), len(files) - 1
        )
        if validation_count == 0 or len(files) - validation_count == 0:
            raise ValueError(f"Category {category.name!r} cannot populate train and validation partitions.")
        shuffled = list(files)
        random.Random(training_spec.seed + sum(ord(character) for character in category.name)).shuffle(shuffled)
        validation_paths = {item.relative_path for item in shuffled[:validation_count]}
        for item in files:
            relative = PurePosixPath(item.relative_path)
            if relative.is_absolute() or ".." in relative.parts or "\\" in item.relative_path:
                raise ValueError("DatasetSpec contains a non-portable training path.")
            path = root.joinpath(*relative.parts)
            if _is_reparse_or_link(path):
                raise ValueError("A DatasetSpec training input cannot be a link or reparse point.")
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise ValueError("A DatasetSpec training input escaped its canonical dataset root.")
            stat_result = resolved.stat()
            if stat_result.st_size != item.size_bytes or _sha256_file(resolved) != item.sha256:
                raise ValueError(f"Stale DatasetSpec training input detected: {item.relative_path}.")
            _validate_training_image(resolved, item.relative_path)
            split = "validation" if item.relative_path in validation_paths else "train"
            digest_splits.setdefault(item.sha256, set()).add(split)
            records.append(TrainingImageRecord(item.relative_path, category.name, split, item.size_bytes, item.sha256))
    leaked = [digest for digest, splits in digest_splits.items() if len(splits) > 1]
    if leaked:
        raise ValueError("Exact duplicate training images would cross the generated train/validation split.")
    return tuple(sorted(records, key=lambda row: (training_spec.category_to_index[row.category], row.relative_path)))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_training_image(path: Path, relative_path: str) -> None:
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported training image extension: {relative_path}.")
    try:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Multi-frame training images are not supported.")
            image.load()
            if image.format not in _FORMAT_BY_EXTENSION[path.suffix.lower()]:
                raise ValueError("Training image extension and decoded format do not match.")
            image.convert("RGB").load()
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Training image is not decodable: {relative_path}.") from error


def _write_split_manifest(workspace: Path, records: tuple[TrainingImageRecord, ...]) -> Path:
    import csv

    path = workspace / "classification_split.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "category", "split"])
        writer.writeheader()
        writer.writerows({"image_path": r.relative_path, "category": r.category, "split": r.split} for r in records)
    return path


def _validate_embedding_artifact(
    artifact: dict[str, Any],
    rows: list[dict[str, str]],
    split: str,
    mapping: dict[str, int],
) -> None:
    selected = [row for row in rows if row["split"] == split]
    embeddings = artifact.get("embeddings")
    labels = artifact.get("labels")
    paths = [row["image_path"] for row in selected]
    categories = [row["category"] for row in selected]
    expected_labels = [mapping[category] for category in categories]
    if not isinstance(embeddings, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise ValueError("Embedding stage must return tensor embeddings and labels.")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(selected) or embeddings.shape[1] < 1:
        raise ValueError("Embedding stage returned incompatible feature dimensions or row counts.")
    if labels.dtype != torch.int64 or labels.shape != (len(selected),) or labels.tolist() != expected_labels:
        raise ValueError("Embedding labels do not match the validated category mapping and split.")
    if artifact.get("image_paths") != paths or artifact.get("categories") != categories or artifact.get("split") != split:
        raise ValueError("Embedding sample identities do not match the validated split manifest.")
    if not torch.isfinite(embeddings).all().item():
        raise ValueError("Embedding stage returned non-finite features.")


def _exact_knn_stages(
    records: tuple[TrainingImageRecord, ...],
    rows: list[dict[str, str]],
    processed_root: Path,
    workspace: Path,
    encoder: Any,
    spec: TrainingSpec,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    bank_metadata: dict[str, dict[str, Any]] = {}
    image_thresholds: dict[str, Any] = {"artifact_version": "v1", "threshold_type": "image_level", "calibration_split": "known_normal_validation", "target_acceptance_rate": spec.target_acceptance_rate, "categories": {}}
    pixel_thresholds: dict[str, Any] = {"artifact_version": "v1", "threshold_type": "pixel_level", "calibration_split": "known_normal_validation", "target_acceptance_rate": spec.target_acceptance_rate, "categories": {}}
    for category in sorted(spec.category_to_index, key=spec.category_to_index.get):
        train_paths = [processed_root / row["image_path"] for row in rows if row["category"] == category and row["split"] == "train"]
        validation_paths = [processed_root / row["image_path"] for row in rows if row["category"] == category and row["split"] == "validation"]
        if not train_paths or not validation_paths:
            raise ValueError(f"Exact-kNN preparation requires train and validation images for {category!r}.")
        bank_result: FeatureBankResult = load_or_build_feature_bank(
            workspace / "exact_knn",
            category,
            train_paths,
            processed_root,
            encoder,
            bank_device="cpu",
            batch_size=spec.batch_size,
            max_bank_gib=spec.max_bank_gib,
            rebuild=True,
        )
        image_scores: list[float] = []
        pixel_scores: list[np.ndarray] = []
        for path in validation_paths:
            tensor = torch.stack([image_tensor(path, encoder.config)])
            with torch.inference_mode():
                features = encoder.forward(tensor)
            patch_features = features.patch_embeddings.reshape(-1, features.patch_embeddings.shape[-1])
            patch_scores = nearest_neighbor_scores(patch_features, bank_result.features, k=1).reshape(1, -1)
            image_scores.append(float(patch_scores.max().item()))
            anomaly_map = make_anomaly_maps(patch_scores, encoder.patch_grid, encoder.padded_size, encoder.config.image_size)[0]
            pixel_scores.append(np.asarray(anomaly_map, dtype=np.float32).reshape(-1))
        image_calibration = calibrate_category_image_thresholds({category: image_scores}, spec.target_acceptance_rate)
        pixel_calibration = calibrate_category_pixel_thresholds({category: np.concatenate(pixel_scores)}, spec.target_acceptance_rate)
        image_thresholds["categories"].update(image_calibration["categories"])
        pixel_thresholds["categories"].update(pixel_calibration["categories"])
        bank_metadata[category] = bank_result.metadata
        del bank_result
    image_thresholds["protocol"] = {"strategy": "normal_only_quantile", "test_labels_used": False}
    pixel_thresholds["protocol"] = {"strategy": "normal_only_quantile", "test_labels_used": False}
    return bank_metadata, image_thresholds, pixel_thresholds


def prepare_training(
    dataset: DatasetSpec,
    config: TrainingConfig | None = None,
    *,
    encoder: Any | None = None,
) -> TrainingResult:
    """Validate current normal inputs, split, and execute reusable training stages.

    Tests may pass a deterministic fake encoder. This function does not
    initialize DINOv2, download weights, inspect test images/masks, or create a
    serving-ready production candidate.
    """

    spec = create_training_spec(dataset, config)
    if spec.classifier_mode != "single_category" and encoder is None:
        raise ValueError("Binary and multiclass training require the caller to provide the frozen encoder.")
    if encoder is not None:
        encoder_config = getattr(encoder, "config", None)
        if encoder_config != spec.encoder_config:
            raise ValueError("Provided encoder configuration differs from the validated TrainingSpec.")
    temporary = spec.output_dir is None
    if temporary:
        temp_context = tempfile.TemporaryDirectory(prefix="inspectra-training-")
        workspace = Path(temp_context.name)
    else:
        workspace = spec.output_dir
        workspace.mkdir(parents=True, exist_ok=False)
        temp_context = None
    try:
        split_records = _split_records(dataset, spec)
        processed_root = workspace / "processed_train_validation"
        processed_root.mkdir()
        raw_root = dataset.canonical_root.resolve(strict=True)
        rows: list[dict[str, str]] = []
        processed_paths: set[str] = set()
        for record in split_records:
            source = raw_root.joinpath(*PurePosixPath(record.relative_path).parts)
            processed_relative = PurePosixPath(record.relative_path).with_suffix(".png")
            collision_key = processed_relative.as_posix().casefold()
            if collision_key in processed_paths:
                salt = 0
                while True:
                    material = record.relative_path if salt == 0 else f"{record.relative_path}\0{salt}"
                    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
                    processed_relative = processed_relative.with_name(f"{processed_relative.stem}.{digest[:8]}.png")
                    collision_key = processed_relative.as_posix().casefold()
                    if collision_key not in processed_paths:
                        break
                    salt += 1
            processed_paths.add(collision_key)
            destination = preprocess_image(
                source, raw_root, processed_root, spec.encoder_config.image_size,
                destination_path=processed_root.joinpath(*processed_relative.parts),
            )
            if not destination.is_file():
                raise FileNotFoundError("Preprocessing did not produce a training image.")
            if source.stat().st_size != record.size_bytes or _sha256_file(source) != record.sha256:
                raise ValueError(f"Training input changed during preprocessing: {record.relative_path}.")
            rows.append({
                "image_path": destination.relative_to(processed_root).as_posix(),
                "category": record.category,
                "split": record.split,
            })
        rows.sort(key=lambda row: (spec.category_to_index[row["category"]], row["image_path"]))
        _write_split_manifest(workspace, tuple(split_records))

        classifier: dict[str, Any] | None = None
        classification_report: dict[str, Any] | None = None
        routing_calibration: dict[str, Any] | None = None
        stage_status: dict[str, str] = {
            "dataset_spec_validation": "passed",
            "training_input_hash_and_decode_revalidation": "passed",
            "train_validation_split": "passed",
            "test_data_used_for_training_or_calibration": "false",
            "patchcore_artifact_build": "deferred_to_task_2_5",
        }
        if spec.classifier_mode == "single_category":
            stage_status["classifier_fit"] = "not_applicable_single_category"
            stage_status["classifier_prediction_confidence"] = "unavailable"
            stage_status["automatic_product_routing"] = "unsupported_requires_trusted_context"
        else:
            if encoder is None:
                raise ValueError("Classifier mode requires a frozen encoder.")
            from .classification.embeddings import build_global_embedding_artifact
            train_artifact = build_global_embedding_artifact(rows, "train", processed_root, encoder, spec.category_to_index, spec.batch_size)
            validation_artifact = build_global_embedding_artifact(rows, "validation", processed_root, encoder, spec.category_to_index, spec.batch_size)
            _validate_embedding_artifact(train_artifact, rows, "train", spec.category_to_index)
            _validate_embedding_artifact(validation_artifact, rows, "validation", spec.category_to_index)
            if train_artifact["embeddings"].shape[1] != validation_artifact["embeddings"].shape[1]:
                raise ValueError("Training and validation feature dimensions do not match.")
            class_ids = set(train_artifact["labels"].tolist())
            if class_ids != set(spec.category_to_index.values()):
                raise ValueError("Training partition is missing one or more classifier classes.")
            if set(validation_artifact["labels"].tolist()) != set(spec.category_to_index.values()):
                raise ValueError("Validation partition is missing one or more classifier classes.")
            classifier = fit_linear_classifier(train_artifact, spec.category_to_index, spec.classifier_config)
            from .evaluation.evaluation import evaluate_product_classifier
            classification_report = evaluate_product_classifier(classifier, validation_artifact, spec.category_to_index)
            routing_calibration = calibrate_open_set_thresholds(
                classifier,
                train_artifact,
                validation_artifact,
                spec.category_to_index,
                classification_confidence_threshold=0.50,
            )
            stage_status["global_embedding_extraction"] = "executed_with_provided_frozen_encoder"
            stage_status["classifier_fit"] = "executed_sklearn_logistic_regression"
            stage_status["validation_classification_metrics"] = "executed_on_normal_validation_partition"
            stage_status["routing_calibration"] = "executed_on_validation_partition_only"
            torch.save({"train": train_artifact, "validation": validation_artifact}, workspace / "global_embeddings.pt")
            save_linear_classifier(
                workspace / "classifier",
                classifier,
                spec.category_to_index,
                spec.classifier_config,
                {"artifact_version": "training-preparation-v1", "encoder": {"model_name": spec.encoder_config.model_name, "model_revision": spec.encoder_config.model_revision}},
            )
            save_calibration(workspace / "routing_calibration.json", routing_calibration)

        bank_metadata: dict[str, dict[str, Any]] = {}
        image_thresholds = pixel_thresholds = None
        if spec.prepare_exact_knn and encoder is not None:
            bank_metadata, image_thresholds, pixel_thresholds = _exact_knn_stages(
                split_records, rows, processed_root, workspace, encoder, spec
            )
            stage_status["exact_knn_feature_banks"] = "executed_per_category_with_existing_exact_algorithm"
            stage_status["exact_knn_image_and_pixel_thresholds"] = "calibrated_from_normal_validation_only"
        elif spec.prepare_exact_knn:
            stage_status["exact_knn_feature_banks"] = "normal_training_inventory_ready_encoder_not_provided"
            stage_status["exact_knn_image_and_pixel_thresholds"] = "not_calibrated"
        else:
            stage_status["exact_knn_feature_banks"] = "not_requested"
            stage_status["exact_knn_image_and_pixel_thresholds"] = "not_calibrated"

        if image_thresholds is not None:
            (workspace / "image_thresholds.json").write_text(json.dumps(image_thresholds, indent=2) + "\n", encoding="utf-8")
            (workspace / "pixel_thresholds.json").write_text(json.dumps(pixel_thresholds, indent=2) + "\n", encoding="utf-8")

        if spec.dataset_profile == "train_only_anomaly":
            evaluation_inventory = {"status": "unavailable_or_not_requested", "test_images_used": False, "masks_used": False}
        else:
            evaluation_inventory = {
                "status": "retained_for_later_explicit_evaluation",
                "test_images_used": False,
                "masks_used": False,
                "test_good_count": sum(len(category.test_good) for category in dataset.categories),
                "test_defect_count": sum(len(category.test_defects) for category in dataset.categories),
                "mask_association_count": sum(len(category.mask_associations) for category in dataset.categories),
            }
        patchcore_input_contract = {
            "status": "validated_original_training_sources_available",
            "source_split": "train/good",
            "source_image_count": len(split_records),
            "categories": {
                category: [record.to_dict() for record in split_records if record.category == category]
                for category in spec.category_to_index
            },
            "split_membership_policy": "same deterministic category-local train/validation records as TrainingSpec",
            "source_paths_are_relative": True,
            "source_hashes_revalidated_before_classifier_preprocessing": True,
            "input_preprocessing": {
                "profile": "raw_patchcore_320",
                "image_size": [320, 320],
                "source": "original train/good image bytes from DatasetSpec; never the processed 256px classifier image",
                "execution": "deferred_to_generic_PatchCore_build_stage_Task_2_5",
            },
        }
        result = TrainingResult(
            spec, split_records, classifier, classification_report, routing_calibration,
            bank_metadata, image_thresholds, pixel_thresholds, evaluation_inventory, patchcore_input_contract,
            stage_status, None if temporary else workspace,
        )
        if not temporary:
            (workspace / "training_provenance.json").write_text(json.dumps(result.provenance(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return result
    except Exception:
        if not temporary and workspace.exists():
            shutil.rmtree(workspace)
        raise
    finally:
        if temp_context is not None:
            temp_context.cleanup()
