"""Pipeline service readiness tests; no model or dataset is loaded."""

import tempfile
import unittest
from pathlib import Path

from backend.services.mvtec_pipeline_service import MVTECPipelineService


class TestMVTECPipelineServiceReadiness(unittest.TestCase):
    def test_missing_production_artifacts_report_not_ready_without_creating_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            artifact_root = Path(temporary) / "not-built"
            service = MVTECPipelineService(artifact_root)

            self.assertFalse(service.initialize())
            self.assertEqual(service.status()["status"], "not_ready")
            self.assertFalse(service.status()["ready"])
            self.assertIn("Missing required pipeline artifacts", service.status()["message"])
            self.assertFalse(artifact_root.exists())


if __name__ == "__main__":
    unittest.main()
