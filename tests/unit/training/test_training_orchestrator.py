from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from mvtec_system.classification.classifier import predict_linear_classifier
from mvtec_system.core.dinov2 import DINOv2Config, DINOv2Features
from mvtec_system.data.dataset_import import DatasetImportRequest, import_dataset
from mvtec_system.data.managed_validation import (
    ManagedDatasetValidationRequest,
    validate_managed_dataset,
)
from mvtec_system.training import TrainingConfig, TrainingImageRecord, create_training_spec
from mvtec_system.training_orchestrator import (
    OrchestrationConfig,
    TrainingOrchestrationError,
    TrainingOrchestrator,
    TrainingRequest,
    TrainingResourcePolicy,
    _PatchCoreEncoderView,
)


class _FakeParameter:
    requires_grad = False


class _FakeBackbone:
    def parameters(self):
        return iter((_FakeParameter(),))


class _FakeEncoder:
    def __init__(self, config):
        self.config = config
        self.patch_size = 14
        self.backbone = _FakeBackbone()
        self.calls = []

    def forward_intermediate_at_size(self, images, layers):
        self.calls.append((tuple(images.shape[-2:]), layers))
        batch = images.shape[0]
        patches = torch.zeros((batch, 529, 768), dtype=torch.float32)
        return DINOv2Features(torch.zeros((batch, 768)), patches, {layer: patches for layer in layers})


def _make_source(root: Path, count: int, samples: int = 2) -> Path:
    for index in range(count):
        name = f"newpart_{index}"
        folder = root / name / "train" / "good"
        folder.mkdir(parents=True)
        for sample in range(samples):
            Image.new("RGB", (12, 12), (30 + index, 60 + sample, 90)).save(folder / f"{sample:02d}.png")
    return root


def _managed_fixture(tmp_path: Path, count: int):
    source = _make_source(tmp_path / "s", count, samples=8)
    managed = tmp_path / "m"
    profile = "train_only_anomaly"
    imported = import_dataset(DatasetImportRequest(source, "folder", managed, profile))
    validated = validate_managed_dataset(ManagedDatasetValidationRequest(managed, imported.import_id, profile))
    assert validated.state == "VALIDATED" and validated.validation_id
    return managed, imported, validated


def _dependencies(*, fail_verification=False, mutate_source=None):
    events = []
    def encoder_factory(config, cache):
        events.append("encoder")
        return _FakeEncoder(config)
    def prepare(spec, config, *, encoder):
        events.append("prepare")
        training_spec = create_training_spec(spec, config)
        output = config.output_dir
        output.mkdir(parents=True)
        records = []
        for category in spec.categories:
            for split, image in (("train", category.train_good[0]), ("validation", category.train_good[1])):
                records.append(TrainingImageRecord(image.relative_path, category.name, split, image.size_bytes, image.sha256))
        mode = training_spec.classifier_mode
        classifier = None
        policy = {"automatic_routing_supported": mode != "single_category"}
        (output / "training_provenance.json").write_text(json.dumps({"routing_policy": policy}), encoding="utf-8")
        if mode != "single_category":
            classes = len(training_spec.category_to_index)
            rows = 1 if mode == "binary_logistic_regression" else classes
            classifier = {"classifier_mode": mode, "representation_version": 2 if rows == 1 else 1,
                          "weights": torch.zeros((rows, 3), dtype=torch.float64 if rows == 1 else torch.float32),
                          "bias": torch.zeros((rows,), dtype=torch.float64 if rows == 1 else torch.float32),
                          "classes": torch.arange(classes, dtype=torch.int64), "class_count": classes,
                          "coefficient_rows": rows, "probability_dimension": classes,
                          "feature_dimension": 3, "n_iter": [1]}
            (output / "classifier").mkdir()
            torch.save(classifier, output / "classifier" / "classifier.pt")
            torch.save({"validation": {"embeddings": torch.zeros((classes, 3))}}, output / "global_embeddings.pt")
        return SimpleNamespace(training_spec=training_spec, output_dir=output, classifier=classifier, split_records=tuple(records))
    def exact_builder(training_output, destination, *, dataset_root):
        events.append("exact")
        destination.mkdir()
        (destination / "manifest.json").write_text("{}", encoding="utf-8")
        return {"status": "passed"}
    def patch_builder(training_output, dataset_root, destination, *, encoder):
        events.append("patchcore")
        assert encoder.backbone is not None
        destination.mkdir()
        (destination / "manifest.json").write_text("{}", encoding="utf-8")
        if mutate_source:
            mutate_source()
        return {"status": "passed"}
    def verify(path, *, expected_type):
        events.append(f"verify:{expected_type}")
        if fail_verification:
            return {"verification_status": "failed", "manifest_sha256": "0" * 64}
        return {"verification_status": "passed", "manifest_sha256": ("1" if expected_type == "exact_knn" else "2") * 64}
    def pair(exact, patch):
        events.append("pair")
        return {"status": "passed", "issues": [], "deployment_authorized": False}
    from mvtec_system.data.managed_validation import require_current_training_dataset
    deps = SimpleNamespace(encoder_factory=encoder_factory, prepare=prepare, exact_builder=exact_builder,
                           patchcore_builder=patch_builder, verifier=verify, pair_verifier=pair,
                           currentness_gate=require_current_training_dataset)
    return deps, events


def _orchestrator(tmp_path, dependencies):
    protected = tmp_path / "protected"
    protected.mkdir(exist_ok=True)
    return TrainingOrchestrator(OrchestrationConfig(
        managed_root=tmp_path / "m",
        candidate_root=tmp_path / "candidates",
        torch_hub_cache=tmp_path / "cache",
        protected_roots=(protected,),
        resource_policy=TrainingResourcePolicy(min_available_memory_bytes=1, encoder_memory_reserve_bytes=1,
                                               memory_headroom_bytes=1, min_free_disk_bytes=1,
                                               disk_headroom_bytes=1, cpu_threads=2),
        offline=False,
    ), dependencies=dependencies)


@pytest.mark.parametrize("count,mode", [(1, "single_category"), (2, "binary_logistic_regression"), (3, "multiclass_logistic_regression")], ids=["one", "two", "three"])
def test_modes(tmp_path, count, mode):
    managed, imported, validation = _managed_fixture(tmp_path, count)
    deps, calls = _dependencies()
    result = _orchestrator(tmp_path, deps).execute(TrainingRequest(imported.import_id, validation.validation_id, TrainingConfig(batch_size=1)))
    assert result.status == "passed"
    assert result.classifier_mode == mode
    assert result.category_to_index == {f"newpart_{i}": i for i in range(count)}
    assert calls[:4] == ["encoder", "prepare", "exact", "patchcore"]
    assert [e["stage"] for e in result.stage_events if e["status"] == "completed"][-2:] == ["final_input_currentness", "candidate_receipt_and_promotion"]
    candidate = tmp_path / "candidates" / result.candidate_relative_path
    receipt = json.loads((candidate / "candidate_receipt.json").read_text("utf-8"))
    assert receipt["status"] == "complete" and receipt["deployment_authorized"] is False
    if count == 1:
        assert receipt["classifier_mode"] == "single_category"
        assert not (candidate / "training_preparation" / "classifier").exists()
    else:
        parity = json.loads((candidate / "verification" / "classifier_serialization_parity.json").read_text("utf-8"))
        assert parity["passed"] and parity["max_abs_probability_difference"] == 0.0


def test_gate_before_encoder(tmp_path):
    managed, imported, validation = _managed_fixture(tmp_path, 2)
    deps, calls = _dependencies()
    receipt = managed / "imports" / imported.import_id / "validation_receipts" / f"{validation.validation_id}.json"
    payload = json.loads(receipt.read_text("utf-8")); payload["training_eligible"] = False
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    result = _orchestrator(tmp_path, deps).execute(TrainingRequest(imported.import_id, validation.validation_id))
    assert result.status == "failed"
    assert result.error["code"] in {"VALIDATION_RECEIPT_MODIFIED", "VALIDATION_RECEIPT_MISMATCH"}
    assert calls == []
    assert not (tmp_path / "candidates" / "candidates").exists()


def test_verifier_failure_no_promotion(tmp_path):
    managed, imported, validation = _managed_fixture(tmp_path, 2)
    deps, calls = _dependencies(fail_verification=True)
    result = _orchestrator(tmp_path, deps).execute(TrainingRequest(imported.import_id, validation.validation_id))
    assert result.status == "failed" and result.candidate_relative_path is None
    assert result.error["code"] == "BUNDLE_VERIFICATION_FAILED"
    assert not list((tmp_path / "candidates" / "candidates").glob("*"))
    failed = list((tmp_path / "candidates" / ".staging").glob("*/execution_failure.json"))
    assert len(failed) == 1


def test_training_preparation_failure_keeps_private_traceback_and_sanitized_result(tmp_path):
    managed, imported, validation = _managed_fixture(tmp_path, 2)
    deps, _ = _dependencies()
    def fail_prepare(spec, config, *, encoder):
        raise FileNotFoundError("diagnostic-only missing path")
    deps.prepare = fail_prepare
    result = _orchestrator(tmp_path, deps).execute(
        TrainingRequest(imported.import_id, validation.validation_id, TrainingConfig(batch_size=1))
    )
    assert result.status == "failed"
    assert result.error == {
        "code": "TRAINING_PREPARATION_FAILED",
        "message": "Training preparation failed (FileNotFoundError).",
    }
    execution_id = result.stage_events[0]["execution_id"]
    stage = tmp_path / "candidates" / ".staging" / execution_id
    diagnostic = json.loads((stage / "training_preparation_diagnostic.json").read_text("utf-8"))
    failure = json.loads((stage / "execution_failure.json").read_text("utf-8"))
    assert diagnostic["exception_type"] == "FileNotFoundError"
    assert "diagnostic-only missing path" in diagnostic["traceback"]
    assert diagnostic["public_api_exposure"] is False
    assert failure["failure"] == result.error


def test_source_mutation_blocks_completion(tmp_path):
    managed, imported, validation = _managed_fixture(tmp_path, 1)
    source = managed / "imports" / imported.import_id / "content" / "newpart_0" / "train" / "good" / "00.png"
    def mutate():
        source.write_bytes(source.read_bytes() + b"changed")
    deps, _ = _dependencies(mutate_source=mutate)
    result = _orchestrator(tmp_path, deps).execute(TrainingRequest(imported.import_id, validation.validation_id))
    assert result.status == "failed" and result.error["code"] == "STALE_INPUT"
    assert result.candidate_relative_path is None


def test_callback_failure_nonfatal(tmp_path):
    managed, imported, validation = _managed_fixture(tmp_path, 1)
    deps, _ = _dependencies()
    result = _orchestrator(tmp_path, deps).execute(
        TrainingRequest(imported.import_id, validation.validation_id),
        event_callback=lambda _event: (_ for _ in ()).throw(RuntimeError("event sink unavailable")),
    )
    assert result.status == "passed"
    assert result.warnings and result.warnings[0]["code"] == "STAGE_CALLBACK_FAILED"
    assert all(e["processed_items"] is None and e["total_items"] is None for e in result.stage_events)


def test_invalid_request_returns_structured_failure_without_secondary_exception(tmp_path):
    deps, calls = _dependencies()
    result = _orchestrator(tmp_path, deps).execute({"import_id": "untrusted"})
    assert result.status == "failed"
    assert result.error["code"] == "INVALID_REQUEST"
    assert result.import_id == "" and result.validation_id == ""
    assert calls == []


def test_path_like_import_id_is_rejected_before_managed_path_resolution(tmp_path):
    deps, calls = _dependencies()
    result = _orchestrator(tmp_path, deps).execute(TrainingRequest("../imports", "b" * 32))
    assert result.status == "failed"
    assert result.error["code"] == "INVALID_IMPORT_ID"
    assert calls == []


def test_incompatible_split_policy_is_rejected_before_encoder(tmp_path):
    managed, imported, validation = _managed_fixture(tmp_path, 3)
    deps, calls = _dependencies()
    request = TrainingRequest(imported.import_id, validation.validation_id, TrainingConfig(seed=43))
    result = _orchestrator(tmp_path, deps).execute(request)
    assert result.status == "failed"
    assert result.error["code"] == "VALIDATION_POLICY_INCOMPATIBLE"
    assert calls == []


def test_patchcore_builder_failure_never_publishes_success(tmp_path):
    managed, imported, validation = _managed_fixture(tmp_path, 2)
    deps, calls = _dependencies()
    def fail_patchcore(*_args, **_kwargs):
        raise RuntimeError("controlled builder fault")
    deps.patchcore_builder = fail_patchcore
    result = _orchestrator(tmp_path, deps).execute(TrainingRequest(imported.import_id, validation.validation_id))
    assert result.status == "failed" and result.candidate_relative_path is None
    assert result.error["code"] == "PATCHCORE_BUILD_FAILED"
    assert not list((tmp_path / "candidates" / "candidates").glob("*"))


def test_candidate_receipt_write_failure_cannot_leave_complete_receipt(tmp_path, monkeypatch):
    managed, imported, validation = _managed_fixture(tmp_path, 1)
    deps, _ = _dependencies()
    import mvtec_system.training_orchestrator as module
    original = module._write_json_exclusive
    def fail_candidate_receipt(path, payload):
        if Path(path).name == "candidate_receipt.json":
            raise OSError("controlled receipt write failure")
        return original(path, payload)
    monkeypatch.setattr(module, "_write_json_exclusive", fail_candidate_receipt)
    result = _orchestrator(tmp_path, deps).execute(TrainingRequest(imported.import_id, validation.validation_id))
    assert result.status == "failed" and result.candidate_relative_path is None
    assert result.error["code"] == "CANDIDATE_PUBLICATION_FAILED"
    staged = list((tmp_path / "candidates" / ".staging").glob("*/"))
    assert len(staged) == 1
    assert not (staged[0] / "candidate_receipt.json").exists()
    failure = json.loads((staged[0] / "execution_failure.json").read_text("utf-8"))
    assert failure["status"] == "failed" and failure["deployment_authorized"] is False


def test_patchcore_geometry_view_reuses_frozen_backbone_without_mutating_base():
    base = _FakeEncoder(DINOv2Config())
    view = _PatchCoreEncoderView(base)
    assert view.backbone is base.backbone
    assert base.config == DINOv2Config()
    output = view.forward(torch.zeros((1, 3, 320, 320)))
    assert output.layer_patch_embeddings is not None
    assert base.calls == [((320, 320), (5, 8, 11))]


def test_cli_success_wires_typed_request_and_writes_new_result(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    import scripts.train_managed_dataset as cli

    observed = {}
    class FakeOrchestrator:
        def __init__(self, config):
            observed["config"] = config
        def execute(self, request):
            observed["request"] = request
            return SimpleNamespace(status="passed", to_dict=lambda: {"status": "passed", "deployment_authorized": False})

    monkeypatch.setattr(cli, "TrainingOrchestrator", FakeOrchestrator)
    protected = tmp_path / "protected"
    protected.mkdir()
    result_path = tmp_path / "result.json"
    argv = [
        "--managed-root", str(tmp_path / "managed"),
        "--import-id", "a" * 32,
        "--validation-id", "b" * 32,
        "--candidate-root", str(tmp_path / "candidates"),
        "--torch-hub-cache", str(tmp_path / "cache"),
        "--protected-root", str(protected),
        "--output-json", str(result_path),
    ]
    assert cli.main(argv) == 0
    assert json.loads(result_path.read_text("utf-8"))["deployment_authorized"] is False
    assert observed["request"].import_id == "a" * 32
    assert observed["request"].validation_id == "b" * 32
    assert observed["config"].offline is True
    assert json.loads(capsys.readouterr().out)["status"] == "passed"


def test_stop_request_at_completed_boundary_stops_before_encoder_or_preparation(tmp_path):
    managed = tmp_path / "managed"
    candidate = tmp_path / "candidates"
    cache = tmp_path / "cache"
    protected = tmp_path / "protected"
    for path in (managed, candidate, cache, protected):
        path.mkdir()
    dependencies, calls = _dependencies()
    orchestrator = TrainingOrchestrator(
        OrchestrationConfig(
            managed_root=managed,
            candidate_root=candidate,
            torch_hub_cache=cache,
            protected_roots=(protected,),
            resource_policy=TrainingResourcePolicy(
                min_available_memory_bytes=1,
                encoder_memory_reserve_bytes=1,
                memory_headroom_bytes=1,
                min_free_disk_bytes=1,
                disk_headroom_bytes=1,
                cpu_threads=2,
            ),
        ),
        dependencies=dependencies,
    )

    result = orchestrator.execute(
        TrainingRequest("a" * 32, "b" * 32, TrainingConfig(batch_size=1)),
        stop_requested=lambda: True,
    )

    assert result.status == "failed"
    assert result.error and result.error["code"] == "STOP_REQUESTED"
    assert not calls
    assert result.stage_events[0]["stage"] == "request_validation"
    assert result.stage_events[0]["status"] == "started"
    assert result.stage_events[1]["status"] == "completed"


@pytest.mark.parametrize(
    "stop_after,expected_calls",
    [
        ("deterministic_training_preparation", ["encoder", "prepare"]),
        ("exact_knn_bundle_construction", ["encoder", "prepare", "exact"]),
        ("raw_patchcore_bundle_construction", ["encoder", "prepare", "exact", "patchcore"]),
        ("independent_bundle_verification", ["encoder", "prepare", "exact", "patchcore", "verify:exact_knn", "verify:patchcore"]),
        ("cross_bundle_compatibility", ["encoder", "prepare", "exact", "patchcore", "verify:exact_knn", "verify:patchcore", "pair"]),
        ("final_input_currentness", ["encoder", "prepare", "exact", "patchcore", "verify:exact_knn", "verify:patchcore", "pair"]),
    ],
    ids=["before-exact", "after-exact", "after-both-builds", "after-independent-verification", "after-pair", "before-receipt"],
)
def test_publication_boundaries_stop_without_promoting_candidate(tmp_path, stop_after, expected_calls):
    managed, imported, validation = _managed_fixture(tmp_path, 2)
    deps, calls = _dependencies()
    orchestrator = _orchestrator(tmp_path, deps)
    last_completed = {"stage": None}

    def callback(event):
        if event.status == "completed":
            last_completed["stage"] = event.stage.value

    result = orchestrator.execute(
        TrainingRequest(imported.import_id, validation.validation_id, TrainingConfig(batch_size=1)),
        event_callback=callback,
        stop_requested=lambda: last_completed["stage"] == stop_after,
    )
    assert result.status == "failed"
    assert result.error and result.error["code"] == "STOP_REQUESTED"
    assert result.candidate_relative_path is None
    assert calls == expected_calls
    assert not list((tmp_path / "candidates" / "candidates").glob("*")) if (tmp_path / "candidates" / "candidates").exists() else True


def test_exact_builder_exception_keeps_candidate_unpublished(tmp_path):
    managed, imported, validation = _managed_fixture(tmp_path, 2)
    deps, calls = _dependencies()

    def fail_exact(*_args, **_kwargs):
        calls.append("exact-fault")
        raise OSError("controlled Exact-kNN builder fault")

    deps.exact_builder = fail_exact
    result = _orchestrator(tmp_path, deps).execute(TrainingRequest(imported.import_id, validation.validation_id, TrainingConfig(batch_size=1)))
    assert result.status == "failed" and result.candidate_relative_path is None
    assert result.error["code"] == "EXACT_KNN_BUILD_FAILED"
    assert not list((tmp_path / "candidates" / "candidates").glob("*"))


def test_pair_verification_failure_prevents_final_currentness_and_promotion(tmp_path):
    managed, imported, validation = _managed_fixture(tmp_path, 2)
    deps, calls = _dependencies()

    def incompatible_pair(*_args):
        calls.append("pair-fault")
        return {"status": "failed", "issues": ["controlled incompatibility"], "deployment_authorized": False}

    deps.pair_verifier = incompatible_pair
    result = _orchestrator(tmp_path, deps).execute(TrainingRequest(imported.import_id, validation.validation_id, TrainingConfig(batch_size=1)))
    assert result.status == "failed" and result.candidate_relative_path is None
    assert result.error["code"] == "BUNDLE_PAIR_INCOMPATIBLE"
    assert "final_input_currentness" not in [event["stage"] for event in result.stage_events]
    assert not list((tmp_path / "candidates" / "candidates").glob("*"))


def test_promotion_os_error_retains_staging_and_never_reports_success(tmp_path, monkeypatch):
    managed, imported, validation = _managed_fixture(tmp_path, 2)
    deps, _calls = _dependencies()
    import mvtec_system.training_orchestrator as module
    original = module.os.rename
    observed = {}

    def fail_promotion(source, destination):
        stage = Path(source)
        observed["complete_receipt_before_promotion"] = (stage / "candidate_receipt.json").is_file()
        observed["final_destination_absent"] = not Path(destination).exists()
        raise OSError("controlled atomic promotion fault")

    monkeypatch.setattr(module.os, "rename", fail_promotion)
    result = _orchestrator(tmp_path, deps).execute(TrainingRequest(imported.import_id, validation.validation_id, TrainingConfig(batch_size=1)))
    assert result.status == "failed" and result.candidate_relative_path is None
    assert result.error["code"] == "CANDIDATE_PUBLICATION_FAILED"
    assert observed == {"complete_receipt_before_promotion": True, "final_destination_absent": True}
    staging = list((tmp_path / "candidates" / ".staging").glob("*"))
    assert len(staging) == 1
    assert (staging[0] / "execution_failure.json").is_file()
    assert not list((tmp_path / "candidates" / "candidates").glob("*"))
