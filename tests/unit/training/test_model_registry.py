import json

import pytest

from mvtec_system.artifact_bundles import build_exact_knn_bundle, build_generic_patchcore_bundle, verify_bundle_pair
from mvtec_system.model_registry import ModelRegistry, ModelRegistryError
from tests.unit.test_generic_artifact_bundles import _DeterministicFakeEncoder, _fake_training_output


def _candidate(root):
    dataset = root / "dataset"
    training = _fake_training_output(root / "training", 3, dataset)
    candidate = root / "candidates" / "candidate-01"
    candidate.mkdir(parents=True)
    exact, patch = candidate / "exact_knn", candidate / "raw_patchcore"
    build_exact_knn_bundle(training, exact, dataset_root=dataset, synthetic_fixture=True)
    build_generic_patchcore_bundle(training, dataset, patch, encoder=_DeterministicFakeEncoder(), synthetic_fixture=True)
    pair = verify_bundle_pair(exact, patch)
    em = json.loads((exact / "manifest.json").read_text("utf-8"))
    pm = json.loads((patch / "manifest.json").read_text("utf-8"))
    receipt = {"schema_version": "inspectra-training-candidate-v1", "execution_id": "e" * 32,
               "status": "complete", "import_id": "i" * 32, "validation_id": "v" * 32,
               "dataset_spec_fingerprint": em["dataset"]["content_fingerprint"],
               "classifier_mode": "multiclass_logistic_regression", "category_to_index": em["category_mapping"],
               "exact_knn": {"relative_path": "exact_knn", "manifest_sha256": pair["exact_knn_manifest_sha256"]},
               "raw_patchcore": {"relative_path": "raw_patchcore", "manifest_sha256": pair["patchcore_manifest_sha256"]},
               "pair_compatibility": pair, "deployment_authorized": False}
    (candidate / "candidate_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    return candidate


def test_registry_register_is_idempotent_immutable_and_reverifies_artifacts(tmp_path):
    storage = tmp_path / "registry-root"
    candidate = _candidate(storage)
    registry = ModelRegistry(tmp_path / "registry.sqlite", storage / "candidates")
    row = registry.register("custom-inspectra", "v1", "candidate-01", job_id="job-1", attempt_id="attempt-1")
    assert row["integrity_state"] == "verified"
    assert row["deployment_authorized"] is False
    assert registry.register("custom-inspectra", "v1", "candidate-01")["candidate_execution_id"] == "e" * 32
    with pytest.raises(ModelRegistryError, match="immutable"):
        registry.register("custom-inspectra", "v1", "candidate-01", job_id="different-job")
    assert registry.verify_current("custom-inspectra", "v1")["integrity_state"] == "verified"
    payload = candidate / "raw_patchcore" / "categories" / "widget_00" / "coreset.pt"
    data = payload.read_bytes()
    payload.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    assert registry.verify_current("custom-inspectra", "v1")["integrity_state"] == "invalid_or_changed"
    assert registry.get("custom-inspectra", "v1")["registration_status"] == "registered"


def test_registry_rejects_unsafe_or_self_authorizing_candidate(tmp_path):
    storage = tmp_path / "registry-root"
    candidate = _candidate(storage)
    registry = ModelRegistry(tmp_path / "registry.sqlite", storage / "candidates")
    with pytest.raises(ModelRegistryError):
        registry.register("unsafe", "v1", "../candidate-01")
    receipt_path = candidate / "candidate_receipt.json"
    receipt = json.loads(receipt_path.read_text("utf-8"))
    receipt["deployment_authorized"] = True
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ModelRegistryError, match="non-deployment"):
        registry.register("unsafe", "v1", "candidate-01")


def test_registry_associates_only_evaluation_receipts_for_exact_version(tmp_path):
    storage = tmp_path / "registry-root"
    _candidate(storage)
    registry = ModelRegistry(tmp_path / "registry.sqlite", storage / "candidates")
    row = registry.register("evaluation-target", "v1", "candidate-01")
    receipt = {
        "schema_version": "inspectra-controlled-evaluation-v1",
        "status": "completed",
        "candidate": {
            "execution_id": row["candidate_execution_id"],
            "exact_knn_manifest_sha256": row["exact_knn_manifest_sha256"],
            "raw_patchcore_manifest_sha256": row["raw_patchcore_manifest_sha256"],
            "deployment_authorized": False,
        },
        "dataset": {"content_fingerprint": row["dataset_fingerprint"]},
        "metrics": {},
    }
    assert registry.associate_evaluation("evaluation-target", "v1", "eval-1", receipt)["status"] == "associated"
    assert registry.evaluations("evaluation-target", "v1")[0]["receipt"]["evaluation_receipt"] == receipt
    forged = {**receipt, "candidate": {**receipt["candidate"], "execution_id": "f" * 32}}
    with pytest.raises(ModelRegistryError, match="identity"):
        registry.associate_evaluation("evaluation-target", "v1", "eval-2", forged)
