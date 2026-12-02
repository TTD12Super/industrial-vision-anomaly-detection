import asyncio
from types import SimpleNamespace

import httpx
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
