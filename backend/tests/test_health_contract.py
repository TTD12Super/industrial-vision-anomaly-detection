"""Pure contract tests for additive, path-free health metadata."""

import unittest

from backend.dependencies import _public_active_model_version
from backend.schemas.common import AIHealth, HealthResponse


class TestHealthContract(unittest.TestCase):
    def test_active_identity_contains_only_complete_public_ids(self):
        self.assertEqual(
            _public_active_model_version({
                "active_model_version": {
                    "model_id": "custom-model",
                    "version_id": "v2",
                    "candidate_path": "private/path",
                    "token": "not-public",
                }
            }),
            {"model_id": "custom-model", "version_id": "v2"},
        )

    def test_incomplete_or_invalid_active_identity_is_omitted(self):
        for value in (
            None,
            {},
            {"model_id": "custom-model"},
            {"model_id": "", "version_id": "v2"},
            {"model_id": "custom-model", "version_id": 2},
        ):
            with self.subTest(value=value):
                self.assertIsNone(_public_active_model_version({"active_model_version": value}))

    def test_health_contract_reports_configured_single_image_limit(self):
        response = HealthResponse(
            status="ok",
            service="industrial-vision-anomaly-detection",
            database="connected",
            upload_max_bytes=27 * 1024 * 1024,
            ai=AIHealth(
                status="ready",
                ready=True,
                message="ready",
                categories=["custom-part"],
                active_model_version={"model_id": "custom-model", "version_id": "v2"},
            ),
        )
        payload = response.model_dump(exclude_none=True)
        self.assertEqual(payload["upload_max_bytes"], 27 * 1024 * 1024)
        self.assertEqual(payload["ai"]["active_model_version"], {"model_id": "custom-model", "version_id": "v2"})


if __name__ == "__main__":
    unittest.main()
