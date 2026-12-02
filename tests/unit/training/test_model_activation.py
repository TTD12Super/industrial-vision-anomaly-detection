import pytest

from mvtec_system.model_activation import (
    ActivationGrant,
    ActivationPolicy,
    ModelActivationError,
    ModelActivationService,
)
from mvtec_system.model_registry import ModelRegistry
from tests.unit.training.test_model_registry import _candidate


class FakeRuntime:
    def __init__(self, categories, *, ready=True):
        self.categories = tuple(categories)
        self._ready = ready
        self.closed = False

    def status(self):
        return {"ready": self._ready}

    def close(self):
        self.closed = True


def _setup(tmp_path, *, ready=True):
    root = tmp_path / "managed-candidates"
    _candidate(root)
    registry = ModelRegistry(tmp_path / "registry.sqlite", root / "candidates")
    record = registry.register("model-a", "v1", "candidate-01")
    evaluation = {
        "schema_version": "inspectra-controlled-evaluation-v1", "status": "completed",
        "candidate": {"execution_id": record["candidate_execution_id"],
                      "exact_knn_manifest_sha256": record["exact_knn_manifest_sha256"],
                      "raw_patchcore_manifest_sha256": record["raw_patchcore_manifest_sha256"],
                      "deployment_authorized": False},
        "dataset": {"content_fingerprint": record["dataset_fingerprint"]}, "metrics": {},
    }
    registry.associate_evaluation("model-a", "v1", "eval-1", evaluation)
    policy = ActivationPolicy(
        authorized_versions={("model-a", "v1"): (record["exact_knn_manifest_sha256"], record["raw_patchcore_manifest_sha256"])},
        administrator_principals=frozenset({"local-admin"}),
    )
    runtimes = []
    def factory(_path, _record):
        runtime = FakeRuntime(_record["metadata"]["category_to_index"], ready=ready)
        runtimes.append(runtime)
        return runtime
    service = ModelActivationService(tmp_path / "activation.sqlite", registry, policy, factory,
                                     baseline_factory=lambda: FakeRuntime(()))
    return service, policy, runtimes


def test_activation_requires_trusted_grant_and_switches_only_after_ready(tmp_path):
    service, _, runtimes = _setup(tmp_path)
    with pytest.raises(ModelActivationError, match="authorization"):
        service.activate("model-a", "v1", ActivationGrant("stranger", "activate", "model-a", "v1"), expected_active=(None, None))
    result = service.activate("model-a", "v1", ActivationGrant("local-admin", "activate", "model-a", "v1"), expected_active=(None, None))
    assert result["status"] == "activated"
    assert result["deployment_authorized"] is False
    assert service.status()["active"]["version_id"] == "v1"
    assert not runtimes[0].closed


def test_failed_prepare_and_stale_compare_leave_previous_runtime_active(tmp_path):
    service, _, runtimes = _setup(tmp_path)
    grant = ActivationGrant("local-admin", "activate", "model-a", "v1")
    service.activate("model-a", "v1", grant, expected_active=(None, None))
    with pytest.raises(ModelActivationError, match="changed"):
        service.activate("model-a", "v1", grant, expected_active=(None, None))
    assert service.status()["active"]["version_id"] == "v1"
    assert not runtimes[0].closed


def test_runtime_lease_defers_close_and_restart_restores_verified_selection(tmp_path):
    service, _, runtimes = _setup(tmp_path)
    grant = ActivationGrant("local-admin", "activate", "model-a", "v1")
    service.activate("model-a", "v1", grant, expected_active=(None, None))
    with service.runtime_lease() as (runtime, identity):
        assert identity["version_id"] == "v1"
        service.close()
        assert not runtime.closed
    assert runtime.closed
    assert service.status()["ready"] is False
    assert service.restore()["status"] == "restored"
    assert service.status()["active"]["version_id"] == "v1"
    assert not runtimes[1].closed


def test_rollback_to_frozen_baseline_preserves_activation_record(tmp_path):
    service, _, _ = _setup(tmp_path)
    service.activate("model-a", "v1", ActivationGrant("local-admin", "activate", "model-a", "v1"), expected_active=(None, None))
    rolled = service.rollback(ActivationGrant("local-admin", "rollback", "model-a", "v1"), expected_active=("model-a", "v1"))
    assert rolled["status"] == "rolled_back"
    assert rolled["model_id"] is None
    assert service.status()["active"] is None
