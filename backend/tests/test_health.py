"""GET /api/health tests (no AI involved; database state is stubbed)."""

from .helpers import BackendTestCase


class TestHealth(BackendTestCase):
    def test_health_connected(self):
        client, _, _ = self.make_client(db_status="connected")
        response = client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "service": "industrial-vision-anomaly-detection",
                "database": "connected",
                "upload_max_bytes": 10 * 1024 * 1024,
                "admin_access_mode": "local",
                "management_enabled": False,
                "deployment_mode": "trusted_local",
                "ai": {"status": "ready", "ready": True, "message": "test pipeline ready", "categories": ["bottle"]},
            },
        )

    def test_health_degraded(self):
        client, _, _ = self.make_client(db_status="disconnected")
        response = client.get("/api/health")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json(),
            {
                "status": "degraded",
                "service": "industrial-vision-anomaly-detection",
                "database": "disconnected",
                "upload_max_bytes": 10 * 1024 * 1024,
                "admin_access_mode": "local",
                "management_enabled": False,
                "deployment_mode": "trusted_local",
                "ai": {"status": "ready", "ready": True, "message": "test pipeline ready", "categories": ["bottle"]},
            },
        )

    def test_health_degraded_when_ai_pipeline_is_not_ready(self):
        from backend.dependencies import get_ai_status

        client, _, _ = self.make_client(db_status="connected")
        from backend.main import app
        app.dependency_overrides[get_ai_status] = lambda: {
            "status": "not_ready", "ready": False, "message": "artifacts missing", "categories": []
        }
        response = client.get("/api/health")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "degraded")
        self.assertEqual(response.json()["ai"]["message"], "artifacts missing")
