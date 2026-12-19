import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from backend.api import training_management
from backend.api.training_management import TrainingManagementServices
from backend.config import Settings


def _request(app, method, url, **kwargs):
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, url, **kwargs)
    return asyncio.run(run())


def _app():
    app = FastAPI()
    app.include_router(training_management.router)
    return app


def test_management_fails_closed_without_configured_admin_token(monkeypatch):
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings())
    response = _request(_app(), "GET", "/api/v3/management/status")
    assert response.status_code == 503


def test_management_rejects_wrong_bearer_token(monkeypatch):
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings(training_admin_token="s" * 40))
    response = _request(_app(), "GET", "/api/v3/management/status", headers={"Authorization": "Bearer wrong"})
    assert response.status_code == 401


def test_forged_proxy_and_cloudflare_headers_do_not_authorize_protected_https(monkeypatch):
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings(
        training_admin_token="s" * 40, training_admin_access_mode="protected_https",
        training_management_enabled=True,
    ))
    response = _request(_app(), "GET", "/api/v3/management/status", headers={
        "X-Forwarded-For": "127.0.0.1", "X-Forwarded-Proto": "https",
        "CF-Access-Authenticated-User-Email": "admin@example.test",
        "Cf-Access-Jwt-Assertion": "synthetic-forged-value",
    })
    assert response.status_code == 401


def test_protected_https_still_requires_application_bearer_credential(monkeypatch):
    token = "s" * 40
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings(
        training_admin_token=token, training_admin_access_mode="protected_https",
        training_management_enabled=True,
    ))
    response = _request(_app(), "GET", "/api/v3/management/status", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 503  # Authenticated, but no management service composition exists.


def test_direct_dataset_training_evaluation_and_model_mutations_require_bearer_before_side_effects(monkeypatch):
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings(
        training_admin_token="s" * 40, training_admin_access_mode="protected_https",
        training_management_enabled=True,
    ))
    job_id, import_id, validation_id = "a" * 32, "b" * 32, "c" * 32
    protected_requests = [
        ("GET", "/api/v3/datasets", {}),
        ("POST", "/api/v3/datasets/import", {"data": {"source_type": "zip", "profile": "train_only_anomaly"}, "files": {"files": ("synthetic.zip", b"fixture-only", "application/zip")}}),
        ("POST", f"/api/v3/datasets/{import_id}/validate?profile=train_only_anomaly", {}),
        ("POST", "/api/v3/training/jobs", {"json": {"import_id": import_id, "validation_id": validation_id, "idempotency_key": "test-key"}}),
        ("POST", f"/api/v3/training/jobs/{job_id}/cancel", {}),
        ("POST", "/api/v3/evaluations", {"json": {"model_id": "model", "version_id": "v1", "import_id": import_id, "validation_id": validation_id}}),
        ("POST", "/api/v3/models/versions", {"json": {"model_id": "model", "version_id": "v1", "candidate_reference": "candidates/test"}}),
        ("POST", "/api/v3/models/activate", {"json": {"model_id": "model", "version_id": "v1"}}),
        ("POST", "/api/v3/models/rollback", {"json": {"model_id": "model", "version_id": "v1"}}),
    ]
    app = _app()
    for method, url, kwargs in protected_requests:
        response = _request(app, method, url, **kwargs)
        assert response.status_code == 401, f"{method} {url} returned {response.status_code} without application credentials"


def test_management_requires_trusted_service_composition(monkeypatch):
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings(training_admin_token="s" * 40))
    response = _request(_app(), "GET", "/api/v3/management/status", headers={"Authorization": f"Bearer {'s' * 40}"})
    assert response.status_code == 503


def test_authenticated_submission_uses_server_minted_context_and_returns_promptly(monkeypatch):
    token = "s" * 40
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings(training_admin_token=token))
    app = _app()
    calls = []
    class Manager:
        namespace = "isolated"
        def submit(self, context, request):
            calls.append((context, request))
            return SimpleNamespace(to_dict=lambda: {"job_id": "j1", "state": "QUEUED"})
    app.state.training_management = TrainingManagementServices(None, None, None, None, Manager(), None, None)
    response = _request(app, "POST", "/api/v3/training/jobs", headers={"Authorization": f"Bearer {token}"},
                        json={"import_id": "a" * 32, "validation_id": "b" * 32, "idempotency_key": "client-key"})
    assert response.status_code == 200
    assert response.json() == {"job_id": "j1", "state": "QUEUED"}
    context, request = calls[0]
    assert context.principal_id == "configured-local-administrator"
    assert context.namespace == "isolated"
    assert request.idempotency_key == "client-key"


def test_validation_endpoint_serializes_receipt_result_and_includes_state(monkeypatch, tmp_path):
    token = "s" * 40
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings(training_admin_token=token))
    import mvtec_system.data.managed_validation as validation_module

    expected = {"validation_id": "c" * 32, "import_id": "a" * 32,
                "status": "VALIDATED", "training_eligible": True}

    def validate(request, *, config):
        assert request.import_id == "a" * 32
        assert request.profile == "labeled_evaluation"
        return SimpleNamespace(state="VALIDATED", import_id="a" * 32,
                               validation_id="c" * 32, receipt=SimpleNamespace(to_dict=lambda: expected),
                               error=None)

    monkeypatch.setattr(validation_module, "validate_managed_dataset", validate)
    app = _app()
    app.state.training_management = TrainingManagementServices(
        tmp_path, tmp_path / "staging", None, SimpleNamespace(limits=object()),
        SimpleNamespace(namespace="isolated"), None, None,
    )
    response = _request(app, "POST", f"/api/v3/datasets/{'a' * 32}/validate?profile=labeled_evaluation",
                        headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json() == {**expected, "state": "VALIDATED"}


def test_validation_endpoint_returns_structured_failure_without_receipt(monkeypatch, tmp_path):
    token = "s" * 40
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings(training_admin_token=token))
    import mvtec_system.data.managed_validation as validation_module

    error = {"code": "INVALID_DATASET", "message": "Dataset is invalid."}
    monkeypatch.setattr(validation_module, "validate_managed_dataset",
                        lambda request, *, config: SimpleNamespace(
                            state="INVALID", import_id="a" * 32, validation_id=None,
                            receipt=None, error=error))
    app = _app()
    app.state.training_management = TrainingManagementServices(
        tmp_path, tmp_path / "staging", None, SimpleNamespace(limits=object()),
        SimpleNamespace(namespace="isolated"), None, None,
    )
    response = _request(app, "POST", f"/api/v3/datasets/{'a' * 32}/validate",
                        headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json() == {"state": "INVALID", "import_id": "a" * 32,
                               "validation_id": None, "error": error}


def test_import_endpoint_preserves_authoritative_manifest_count_display_name_and_import_id(monkeypatch, tmp_path):
    token = "s" * 40
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings(training_admin_token=token))
    import mvtec_system.data.dataset_import as import_module
    from mvtec_system.data.dataset_import import DatasetImportLimits

    seen = {}
    payload = {
        "status": "completed", "import_id": "a" * 32,
        "manifest": {"file_count": 70, "display_name": "VisA two-category subset"},
    }
    def perform_import(request):
        seen["display_name"] = request.display_name
        return SimpleNamespace(to_dict=lambda: payload)
    monkeypatch.setattr(import_module, "import_dataset", perform_import)
    app = _app()
    app.state.training_management = TrainingManagementServices(
        managed_root=tmp_path / "managed", upload_staging_root=tmp_path / "staging",
        import_limits=DatasetImportLimits(), validation_config=SimpleNamespace(limits=object()),
        training_jobs=SimpleNamespace(namespace="isolated"), progress=None, registry=None,
    )
    response = _request(app, "POST", "/api/v3/datasets/import",
                        headers={"Authorization": f"Bearer {token}"},
                        data={"source_type": "zip", "profile": "train_only_anomaly",
                              "display_name": "  VisA two-category subset  "},
                        files={"files": ("synthetic.zip", b"fixture", "application/zip")})
    assert response.status_code == 200, response.text
    assert response.json() == payload
    assert response.json()["manifest"]["file_count"] == 70
    assert response.json()["import_id"] == "a" * 32
    assert seen["display_name"] == "  VisA two-category subset  "


@pytest.mark.parametrize("state", ["FAILED", "STALE"])
def test_validation_endpoint_returns_domain_state_without_receipt_for_failed_attempts(monkeypatch, tmp_path, state):
    token = "s" * 40
    monkeypatch.setattr(training_management, "get_settings", lambda: Settings(training_admin_token=token))
    import mvtec_system.data.managed_validation as validation_module
    error = {"code": f"{state}_VALIDATION", "message": "Validation could not establish a current receipt."}
    monkeypatch.setattr(validation_module, "validate_managed_dataset",
                        lambda request, *, config: SimpleNamespace(
                            state=state, import_id="a" * 32, validation_id="b" * 32,
                            receipt=None, error=error))
    app = _app()
    app.state.training_management = TrainingManagementServices(
        tmp_path, tmp_path / "staging", None, SimpleNamespace(limits=object()),
        SimpleNamespace(namespace="isolated"), None, None,
    )
    response = _request(app, "POST", f"/api/v3/datasets/{'a' * 32}/validate",
                        headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json() == {"state": state, "import_id": "a" * 32,
                               "validation_id": "b" * 32, "error": error}
    assert "traceback" not in response.text.lower()
    assert "tmp_path" not in response.text
