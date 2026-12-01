"""Fresh HTTP contract tests for runtime-driven backend behavior.

These use actual FastAPI routes and the Task 2.6 generic runtime over
builder-produced synthetic bundles. Persistence is the repository over an
isolated in-memory fake collection; no MongoDB or model server is started.
"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
import torch
from PIL import Image

from backend.config import Settings
from backend.database.repository import DetectionRepository
from backend.dependencies import (
    get_active_runtime_service, get_ai_status, get_app_settings,
    get_database_status, get_detection_repository, get_detection_service,
    get_optional_repository, get_storage,
)
from backend.main import app
from backend.services.active_runtime_service import ActiveRuntimeService
from backend.services.detection_service import DetectionService
from backend.storage.file_storage import FileStorage
from backend.tests.fakes import FakeCollection
from mvtec_system.artifact_bundles import build_exact_knn_bundle, build_generic_patchcore_bundle
from mvtec_system.runtime_artifacts import ManifestDrivenAIRuntime, RuntimeArtifactError
from tests.unit.test_generic_artifact_bundles import _DeterministicFakeEncoder, _fake_training_output
from tests.unit.test_manifest_runtime import RuntimeFixtureEncoder

if os.name == "nt":
    # Avoid the blocked Proactor self-pipe socketpair path in this host while
    # still exercising the actual FastAPI app over HTTPX ASGITransport.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def _build_runtime(tmp_path: Path, count: int, *, trusted: bool = True,
                   with_localizer: bool = False, patch_value: float = 1.0) -> tuple[ActiveRuntimeService, Path]:
    dataset = tmp_path / f"dataset-{count}"
    training = _fake_training_output(tmp_path / f"training-{count}", count, dataset)
    for filename, kind in (("image_thresholds.json", "image_level"), ("pixel_thresholds.json", "pixel_level")):
        threshold_file = training / filename
        threshold_data = json.loads(threshold_file.read_text(encoding="utf-8"))
        threshold_data["threshold_type"] = kind
        threshold_file.write_text(json.dumps(threshold_data), encoding="utf-8")
    if count > 1:
        classifier_path = training / "classifier" / "classifier.pt"
        classifier = torch.load(classifier_path, map_location="cpu", weights_only=True)
        classifier["weights"].zero_()
        classifier["bias"].zero_()
        classifier["bias"][0 if count == 2 else count - 1] = 1.0
        torch.save(classifier, classifier_path)
        (training / "routing_calibration.json").write_text(
            json.dumps({"classification_confidence_threshold": 0.0}), encoding="utf-8"
        )
    exact = tmp_path / f"exact-{count}"
    build_exact_knn_bundle(training, exact, dataset_root=dataset, synthetic_fixture=True)
    patch = None
    if with_localizer:
        patch = tmp_path / f"patch-{count}"
        build_generic_patchcore_bundle(
            training, dataset, patch, encoder=_DeterministicFakeEncoder(), synthetic_fixture=True
        )
    categories = [f"widget_{i:02d}" for i in range(count)]
    assignment = type("TrustedAssignment", (), {"trusted": True, "category": categories[0]})()
    runtime = ManifestDrivenAIRuntime(
        exact, patch,
        encoder=RuntimeFixtureEncoder(patch_value=patch_value),
        test_only=True,
        trusted_context_provider=(lambda: assignment) if trusted and count == 1 else None,
    )
    return ActiveRuntimeService(runtime, allow_test_runtime=True), dataset / categories[0] / "train" / "good" / "a.png"


def _request_client(runtime: ActiveRuntimeService, tmp_path: Path):
    storage = FileStorage(root=tmp_path / "predictions")
    repository = DetectionRepository(FakeCollection())
    settings = Settings(predictions_dir=tmp_path / "predictions")
    detection = DetectionService(detectors=None, storage=storage, repository=repository, pipeline=runtime)

    def ai_status():
        status = runtime.status()
        return {
            **status,
            "message": "Core inference pipeline is ready." if status["ready"] else "Core inference pipeline is not ready.",
            "localization": {"method": "raw_patchcore", "status": "not_ready", "ready": False}
            if not status.get("localization_ready") else
            {"method": "raw_patchcore", "status": "ready", "ready": True},
        }

    overrides = {
        get_active_runtime_service: lambda: runtime,
        get_ai_status: ai_status,
        get_database_status: lambda: "connected",
        get_app_settings: lambda: settings,
        get_storage: lambda: storage,
        get_detection_repository: lambda: repository,
        get_optional_repository: lambda: repository,
        get_detection_service: lambda: detection,
    }
    app.dependency_overrides.update(overrides)

    async def request(method: str, url: str, **kwargs):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://inspectra.test"
        ) as client:
            return await client.request(method, url, **kwargs)

    return request, repository, storage, overrides


@pytest.mark.parametrize("count", [1, 2, 3, 15, 16])
def test_runtime_categories_and_health_use_verified_dynamic_inventory(tmp_path: Path, count: int):
    runtime, _ = _build_runtime(tmp_path, count)
    request, _, _, overrides = _request_client(runtime, tmp_path)
    try:
        categories = asyncio.run(request("GET", "/api/categories"))
        assert categories.status_code == 200
        assert categories.json()["categories"] == runtime.categories
        health = asyncio.run(request("GET", "/api/health"))
        assert health.status_code == 200
        assert health.json()["ai"]["category_count"] == count
        assert health.json()["ai"]["classifier_mode"] == runtime.status()["classifier_mode"]
        assert health.json()["ai"]["deployment_authorized"] is False
    finally:
        app.dependency_overrides.clear()
        runtime.close()


@pytest.mark.parametrize("count", [1, 2, 3, 15, 16])
def test_detection_and_provenance_round_trip_over_actual_http_routes(tmp_path: Path, count: int):
    runtime, sample = _build_runtime(tmp_path, count)
    request, repository, _, _ = _request_client(runtime, tmp_path)
    try:
        image_bytes = sample.read_bytes()
        response = asyncio.run(request(
            "POST", "/api/detect",
            files={"file": ("sample.png", image_bytes, "image/png")},
        ))
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "completed"
        assert body["category"] in runtime.categories
        assert body["decision_method"] == "exact_knn"
        assert body["classifier_mode"] == runtime.status()["classifier_mode"]
        assert body["model_id"] == runtime.status()["model_id"]
        if count == 1:
            assert body["assigned_category"] == runtime.categories[0]
            assert body["predicted_category"] is None
            assert body["classification_confidence"] is None
            assert body["category_source"] == "trusted_context"
        else:
            assert body["predicted_category"] == body["category"]
            assert body["classification_confidence"] is not None
        stored = repository.get_detection(body["prediction_id"])
        assert stored["model_id"] == body["model_id"]
        assert stored["classifier_mode"] == body["classifier_mode"]
        assert stored["decision_manifest_sha256"] == body["decision_manifest_sha256"]
        listed = asyncio.run(request("GET", "/api/detections?model_id=" + body["model_id"]))
        assert listed.status_code == 200
        assert listed.json()["total"] == 1
        assert listed.json()["items"][0]["dataset_id"] == body["dataset_id"]
    finally:
        app.dependency_overrides.clear()
        runtime.close()


def test_client_category_is_not_trusted_for_single_category_runtime(tmp_path: Path):
    runtime, sample = _build_runtime(tmp_path, 1, trusted=False)
    request, repository, storage, _ = _request_client(runtime, tmp_path)
    try:
        response = asyncio.run(request(
            "POST", "/api/detect",
            data={"category": runtime.categories[0]},
            files={"file": ("sample.png", sample.read_bytes(), "image/png")},
        ))
        assert response.status_code == 200
        assert response.json()["status"] == "unknown_product_category"
        assert response.json()["classification_confidence"] is None
        assert repository.count_detections() == 0
        assert list(storage.root.iterdir()) == []
    finally:
        app.dependency_overrides.clear()
        runtime.close()


def test_history_preserves_legacy_provenance_and_filters_same_category_by_model(tmp_path: Path):
    runtime, _ = _build_runtime(tmp_path, 3)
    request, repository, _, _ = _request_client(runtime, tmp_path)
    try:
        repository.create_detection({
            "prediction_id": "legacy", "category": "widget_00", "anomaly_score": 0.2,
            "processing_time_ms": 1, "created_at": datetime.now(timezone.utc),
            "result": {"input_url": "/legacy"},
        })
        repository.create_detection({
            "prediction_id": "other-model", "category": "widget_00", "anomaly_score": 0.3,
            "processing_time_ms": 1, "created_at": datetime.now(timezone.utc),
            "result": {"input_url": "/other"}, "dataset_id": "dataset-other", "model_id": "model-other",
        })
        response = asyncio.run(request("GET", "/api/detections?category=widget_00&model_id=model-other"))
        assert response.status_code == 200 and response.json()["total"] == 1
        all_rows = asyncio.run(request("GET", "/api/detections?category=widget_00"))
        assert all_rows.status_code == 200 and all_rows.json()["total"] == 2
        legacy = asyncio.run(request("GET", "/api/detections/legacy"))
        assert legacy.status_code == 200
        assert legacy.json()["model_id"] is None
        assert legacy.json()["dataset_id"] is None
    finally:
        app.dependency_overrides.clear()
        runtime.close()


def test_defect_localization_metadata_and_artifacts_round_trip_over_http(tmp_path: Path):
    runtime, sample = _build_runtime(tmp_path, 3, with_localizer=True, patch_value=0.0)
    request, repository, _, _ = _request_client(runtime, tmp_path)
    try:
        response = asyncio.run(request(
            "POST", "/api/detect",
            files={"file": ("altered.png", sample.read_bytes(), "image/png")},
        ))
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["decision"] == "DEFECT"
        assert body["decision_method"] == "exact_knn"
        assert body["localization"]["method"] == "raw_patchcore"
        assert body["localization"]["status"] == "success"
        assert body["localization"]["pixel_threshold"] is not None
        assert body["threshold"] is not None
        assert body["localization_manifest_sha256"] == body["localization"]["artifact_bundle_id"]
        for key in ("heatmap_url", "overlay_url"):
            artifact = asyncio.run(request("GET", body["result"][key]))
            assert artifact.status_code == 200
        stored = repository.get_detection(body["prediction_id"])
        assert stored["decision"] == "DEFECT"
        assert stored["localization"]["method"] == "raw_patchcore"
        assert stored["localization_manifest_sha256"] == body["localization_manifest_sha256"]
    finally:
        app.dependency_overrides.clear()
        runtime.close()


def test_optional_localization_failure_preserves_defect_without_map(tmp_path: Path):
    runtime, sample = _build_runtime(tmp_path, 3, with_localizer=True, patch_value=0.0)
    runtime.runtime.delegate._localize = lambda *_: (_ for _ in ()).throw(RuntimeError("private path"))
    request, repository, _, _ = _request_client(runtime, tmp_path)
    try:
        response = asyncio.run(request(
            "POST", "/api/detect",
            files={"file": ("altered.png", sample.read_bytes(), "image/png")},
        ))
        body = response.json()
        assert response.status_code == 200
        assert body["decision"] == "DEFECT"
        assert body["localization"]["status"] == "failed"
        assert body["localization_manifest_sha256"] is None
        assert body["result"]["heatmap_url"] is None
        stored = repository.get_detection(body["prediction_id"])
        assert stored["decision"] == "DEFECT"
        assert stored["localization"]["status"] == "failed"
    finally:
        app.dependency_overrides.clear()
        runtime.close()


def test_missing_optional_localizer_preserves_defect_as_unavailable(tmp_path: Path):
    runtime, sample = _build_runtime(tmp_path, 3, with_localizer=False, patch_value=0.0)
    request, repository, _, _ = _request_client(runtime, tmp_path)
    try:
        response = asyncio.run(request(
            "POST", "/api/detect",
            files={"file": ("altered.png", sample.read_bytes(), "image/png")},
        ))
        body = response.json()
        assert response.status_code == 200
        assert body["decision"] == "DEFECT"
        assert body["localization"]["status"] == "unavailable"
        assert body["localization_manifest_sha256"] is None
        assert body["result"]["heatmap_url"] is None
        assert repository.get_detection(body["prediction_id"])["decision"] == "DEFECT"
    finally:
        app.dependency_overrides.clear()
        runtime.close()


def test_unauthorized_generic_runtime_is_unavailable_to_application(tmp_path: Path):
    test_runtime, _ = _build_runtime(tmp_path, 3)
    exact = test_runtime.runtime.delegate.exact_root
    with pytest.raises(RuntimeArtifactError, match="injected verified encoder"):
        ManifestDrivenAIRuntime(exact)
    unauthorized = ActiveRuntimeService(test_runtime.runtime)
    request, _, _, _ = _request_client(unauthorized, tmp_path / "ordinary")
    try:
        response = asyncio.run(request("GET", "/api/categories"))
        assert response.status_code == 503
        assert response.json()["detail"] == "Active model categories are unavailable."
    finally:
        app.dependency_overrides.clear()
        unauthorized.close()
        test_runtime.close()


def test_modified_synthetic_deployment_flag_is_rejected(tmp_path: Path):
    runtime, _ = _build_runtime(tmp_path, 3)
    exact = runtime.runtime.delegate.exact_root
    manifest_path = exact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["deployment_eligible"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeArtifactError):
        ManifestDrivenAIRuntime(
            exact, encoder=RuntimeFixtureEncoder(), test_only=True,
        )
    runtime.close()
