from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from backend.config import ConfigurationError, build_settings, configuration_diagnostics


class BackendConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="inspectra-config-")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_safe_defaults_and_relative_paths_are_repository_relative(self):
        settings = build_settings({}, project_root=self.root)
        self.assertEqual(settings.app_host, "127.0.0.1")
        self.assertEqual(settings.app_port, 8000)
        self.assertEqual(settings.localization_method, "disabled")
        self.assertEqual(settings.exact_knn_artifact_dir, (self.root / "artifacts/production/mvtec_ad_candidate_20261126T153603Z").resolve())
        self.assertEqual(settings.patchcore_localization_artifact_dir, (self.root / "artifacts/production/patchcore_localization").resolve())
        self.assertEqual(settings.predictions_dir, (self.root / "artifacts/predictions").resolve())
        self.assertFalse(settings.training_management_enabled)
        self.assertEqual(settings.training_admin_access_mode, "local")
        self.assertIsNone(settings.training_management_root)
        self.assertEqual(settings.max_upload_bytes, 10 * 1024 * 1024)
        self.assertEqual(settings.dataset_import_max_archive_bytes, settings.max_upload_bytes)
        self.assertEqual(settings.dataset_import_max_file_bytes, settings.max_upload_bytes)
        self.assertEqual(settings.dataset_import_max_total_bytes, settings.max_upload_bytes)
        self.assertEqual(
            settings.sources["INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB"],
            "compatibility_default:safe_default",
        )

    def test_dataset_import_limits_are_independent_and_bounded(self):
        settings = build_settings({
            "MAX_UPLOAD_SIZE_MB": "10",
            "INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB": "1024",
            "INSPECTRA_DATASET_IMPORT_MAX_FILE_MB": "10",
            "INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB": "64",
        }, project_root=self.root)
        self.assertEqual(settings.max_upload_bytes, 10 * 1024 * 1024)
        self.assertEqual(settings.dataset_import_max_archive_bytes, 1024 * 1024 * 1024)
        self.assertEqual(settings.dataset_import_max_request_bytes, 1025 * 1024 * 1024)
        self.assertEqual(settings.dataset_import_max_file_bytes, 10 * 1024 * 1024)
        self.assertEqual(settings.dataset_import_max_total_bytes, 64 * 1024 * 1024)
        diagnostics = configuration_diagnostics(settings)["settings"]
        self.assertEqual(diagnostics["MAX_UPLOAD_SIZE_MB"]["value"], 10)
        self.assertEqual(diagnostics["INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB"]["value"], 1024)
        self.assertEqual(diagnostics["INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB"]["value"], 64)
        self.assertEqual(
            diagnostics["INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB"]["source"],
            "process_environment",
        )

    def test_dataset_import_limits_reject_invalid_and_over_maximum_values(self):
        limits = {
            "INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB": (1024, ("0", "1025", "bad")),
            "INSPECTRA_DATASET_IMPORT_MAX_FILE_MB": (8192, ("0", "8193", "bad")),
            "INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB": (51200, ("0", "51201", "bad")),
        }
        for key, (maximum, values) in limits.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ConfigurationError, key):
                    build_settings({key: value}, project_root=self.root)

    def test_training_management_requires_explicit_isolated_configuration(self):
        management_root = self.root.parent / "inspectra-isolated-management"
        dino_cache = self.root.parent / "inspectra-model-cache" / "dinov2"
        with self.assertRaisesRegex(ConfigurationError, "requires INSPECTRA_ADMIN_TOKEN"):
            build_settings({"INSPECTRA_TRAINING_MANAGEMENT_ENABLED": "true"}, project_root=self.root)
        configured = build_settings({
            "INSPECTRA_TRAINING_MANAGEMENT_ENABLED": "true",
            "INSPECTRA_ADMIN_TOKEN": "x" * 40,
            "INSPECTRA_TRAINING_MANAGEMENT_ROOT": str(management_root),
            "INSPECTRA_TRAINING_DINO_CACHE_DIR": str(dino_cache),
            "INSPECTRA_TRAINING_NAMESPACE": "closure-test",
        }, project_root=self.root)
        self.assertTrue(configured.training_management_enabled)
        self.assertEqual(configured.training_management_root, management_root.resolve())
        self.assertEqual(configured.training_namespace, "closure-test")

    def test_protected_https_admin_mode_is_explicit_and_fails_closed(self):
        with self.assertRaisesRegex(ConfigurationError, "must be 'local' or 'protected_https'"):
            build_settings({"INSPECTRA_ADMIN_ACCESS_MODE": "https"}, project_root=self.root)
        with self.assertRaisesRegex(ConfigurationError, "protected_https.*requires INSPECTRA_TRAINING_MANAGEMENT_ENABLED"):
            build_settings({"INSPECTRA_ADMIN_ACCESS_MODE": "protected_https"}, project_root=self.root)
        management_root = self.root.parent / "inspectra-protected-management"
        dino_cache = self.root.parent / "inspectra-protected-cache" / "dinov2"
        configured = build_settings({
            "INSPECTRA_ADMIN_ACCESS_MODE": "protected_https",
            "INSPECTRA_TRAINING_MANAGEMENT_ENABLED": "true",
            "INSPECTRA_ADMIN_TOKEN": "x" * 40,
            "INSPECTRA_TRAINING_MANAGEMENT_ROOT": str(management_root),
            "INSPECTRA_TRAINING_DINO_CACHE_DIR": str(dino_cache),
        }, project_root=self.root)
        self.assertEqual(configured.training_admin_access_mode, "protected_https")
        self.assertTrue(configured.training_management_enabled)
        diagnostic = configuration_diagnostics(configured)
        self.assertEqual(diagnostic["settings"]["INSPECTRA_ADMIN_ACCESS_MODE"]["value"], "protected_https")
        self.assertEqual(diagnostic["settings"]["INSPECTRA_ADMIN_TOKEN"]["value"], "configured; redacted")

    def test_protected_cloud_requires_explicit_identity_and_same_origin_configuration(self):
        base = {
            "APP_HOST": "0.0.0.0", "INSPECTRA_DEPLOYMENT_MODE": "protected_cloud",
            "INSPECTRA_ADMIN_ACCESS_MODE": "protected_https", "INSPECTRA_TRAINING_MANAGEMENT_ENABLED": "true",
            "INSPECTRA_ADMIN_TOKEN": "x" * 40,
            "INSPECTRA_TRAINING_MANAGEMENT_ROOT": str(self.root.parent / "cloud-management"),
            "INSPECTRA_TRAINING_DINO_CACHE_DIR": str(self.root.parent / "cloud-cache"),
            "INSPECTRA_ACCESS_ISSUER": "https://inspectra.cloudflareaccess.com",
            "INSPECTRA_ACCESS_AUDIENCE": "abcdefgh12345678",
            "INSPECTRA_ACCESS_OPERATOR_EMAILS": '["operator@example.test","admin@example.test"]',
            "INSPECTRA_ACCESS_ADMIN_EMAILS": '["admin@example.test"]',
            "INSPECTRA_ALLOWED_BROWSER_ORIGINS": "https://inspectra.example",
            "CORS_ORIGINS": "https://inspectra.example",
        }
        cloud = build_settings(base, project_root=self.root)
        self.assertEqual(cloud.deployment_mode, "protected_cloud")
        self.assertEqual(cloud.access_admin_emails, ("admin@example.test",))
        for change, message in [
            ({"INSPECTRA_ACCESS_AUDIENCE": ""}, "Access issuer, audience"),
            ({"INSPECTRA_ACCESS_ADMIN_EMAILS": '["other@example.test"]'}, "must also be an operator"),
            ({"CORS_ORIGINS": "*"}, "wildcard"),
            ({"INSPECTRA_ALLOWED_BROWSER_ORIGINS": "https://other.example"}, "match INSPECTRA_ALLOWED_BROWSER_ORIGINS"),
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(ConfigurationError, message):
                build_settings(base | change, project_root=self.root)

    def test_trusted_local_rejects_non_loopback_bind_and_cors_wildcard(self):
        with self.assertRaisesRegex(ConfigurationError, "loopback"):
            build_settings({"APP_HOST": "0.0.0.0"}, project_root=self.root)
        with self.assertRaisesRegex(ConfigurationError, "wildcard"):
            build_settings({"CORS_ORIGINS": "*"}, project_root=self.root)

    def test_training_activation_allowlist_binds_exact_hashes(self):
        binding = {"model_id":"custom-model", "version_id":"v1",
                   "exact_knn_manifest_sha256":"a" * 64,
                   "raw_patchcore_manifest_sha256":"b" * 64}
        settings = build_settings({"INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST": json.dumps([binding])},
                                  project_root=self.root)
        self.assertEqual(settings.training_activation_allowlist,
                         (("custom-model", "v1", "a" * 64, "b" * 64),))
        invalid = binding | {"raw_patchcore_manifest_sha256":"not-a-hash"}
        with self.assertRaisesRegex(ConfigurationError, "exact-version"):
            build_settings({"INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST": json.dumps([invalid])},
                           project_root=self.root)

    def test_file_process_precedence_and_literal_values(self):
        env_file = self.root / "selected.env"
        marker = self.root / "should-not-exist"
        env_file.write_text(
            "APP_HOST=localhost\nAPP_PORT=8123\nMONGODB_URI=mongodb://user:secret@localhost:27017/db?note=$(touch marker)\n",
            encoding="utf-8",
        )
        settings = build_settings(
            {"INSPECTRA_ENV_FILE": "selected.env", "APP_PORT": "8124"},
            project_root=self.root,
        )
        self.assertEqual(settings.app_port, 8124)
        self.assertEqual(settings.app_host, "localhost")
        self.assertEqual(settings.sources["APP_PORT"], "process_environment")
        self.assertFalse(marker.exists())
        diagnostics = json.dumps(configuration_diagnostics(settings))
        self.assertNotIn("secret", diagnostics)
        self.assertNotIn("mongodb://user", diagnostics)
        self.assertNotIn("secret", repr(settings))
        self.assertIn("credentials redacted", diagnostics)

    def test_env_file_only_and_repeated_builds_are_deterministic(self):
        env = self.root / "isolated.env"
        env.write_text("APP_PORT=8181\nINSPECTRA_LOCALIZATION_METHOD=raw_patchcore\n", encoding="utf-8")
        first = build_settings({}, project_root=self.root, env_file=env)
        second = build_settings({}, project_root=self.root, env_file=env)
        self.assertEqual(first, second)
        self.assertEqual(first.app_port, 8181)
        self.assertEqual(first.localization_method, "raw_patchcore")

    def test_utf8_bom_environment_file_is_read_without_changing_values(self):
        env = self.root / "bom.env"
        env.write_text("APP_PORT=8182\n", encoding="utf-8-sig")
        settings = build_settings({}, project_root=self.root, env_file=env)
        self.assertEqual(settings.app_port, 8182)

    def test_explicit_missing_or_empty_environment_file_fails(self):
        for env in ({"INSPECTRA_ENV_FILE": "missing.env"}, {"INSPECTRA_ENV_FILE": ""}):
            with self.subTest(env=env), self.assertRaises(ConfigurationError):
                build_settings(env, project_root=self.root)

    def test_duplicate_keys_and_malformed_env_lines_fail_even_if_process_overrides(self):
        env = self.root / "duplicate.env"
        env.write_text("APP_PORT=8001\nAPP_PORT=8002\n", encoding="utf-8")
        with self.assertRaisesRegex(ConfigurationError, "more than once"):
            build_settings({"APP_PORT": "8003"}, project_root=self.root, env_file=env)
        env.write_text("APP_PORT=8001; import os\n", encoding="utf-8")
        with self.assertRaises(ConfigurationError):
            build_settings({}, project_root=self.root, env_file=env)

    def test_legacy_alias_only_and_matching_pair_are_accepted(self):
        legacy = build_settings({"MVTEC_PIPELINE_ARTIFACT_DIR": "custom/model"}, project_root=self.root)
        self.assertEqual(legacy.exact_knn_artifact_dir, (self.root / "custom/model").resolve())
        matching = build_settings(
            {"INSPECTRA_EXACT_KNN_ARTIFACT_DIR": "custom/model", "MVTEC_PIPELINE_ARTIFACT_DIR": "custom/model"},
            project_root=self.root,
        )
        self.assertEqual(matching.exact_knn_artifact_dir, legacy.exact_knn_artifact_dir)

    def test_conflicting_aliases_fail_at_same_precedence(self):
        with self.assertRaisesRegex(ConfigurationError, "Conflicting"):
            build_settings(
                {"INSPECTRA_EXACT_KNN_ARTIFACT_DIR": "first", "MVTEC_PIPELINE_ARTIFACT_DIR": "second"},
                project_root=self.root,
            )
        env = self.root / "aliases.env"
        env.write_text("INSPECTRA_EXACT_KNN_ARTIFACT_DIR=first\nMVTEC_PIPELINE_ARTIFACT_DIR=second\n", encoding="utf-8")
        with self.assertRaisesRegex(ConfigurationError, "Conflicting"):
            build_settings({}, project_root=self.root, env_file=env)

    def test_process_alias_overrides_file_canonical_as_one_setting(self):
        env = self.root / "alias.env"
        env.write_text("INSPECTRA_EXACT_KNN_ARTIFACT_DIR=from-file\n", encoding="utf-8")
        settings = build_settings(
            {"MVTEC_PIPELINE_ARTIFACT_DIR": "from-process"}, project_root=self.root, env_file=env
        )
        self.assertEqual(settings.exact_knn_artifact_dir, (self.root / "from-process").resolve())

    def test_integer_types_and_bounds_reject_invalid_values(self):
        cases = {
            "APP_PORT": ("nope", "-1", "0", "65536", "NaN", "inf"),
            "INSPECTRA_FRONTEND_PORT": ("nope", "0", "65536"),
            "MAX_UPLOAD_SIZE_MB": ("nope", "-1", "0", "NaN", "inf"),
            "MONGODB_TIMEOUT_MS": ("nope", "-1", "0", "NaN", "inf"),
        }
        for key, values in cases.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ConfigurationError):
                    build_settings({key: value}, project_root=self.root)

    def test_empty_values_and_invalid_host_cors_localization_and_mongo_fail(self):
        invalid = [
            {"APP_HOST": ""}, {"APP_HOST": "http://localhost"},
            {"CORS_ORIGINS": "https://bad.invalid/path"},
            {"INSPECTRA_LOCALIZATION_METHOD": "padim"},
            {"MONGODB_URI": "http://localhost:27017"}, {"MONGODB_URI": "mongodb://"},
            {"MONGODB_DATABASE": "bad/name"}, {"PREDICTIONS_DIR": ""},
        ]
        for env in invalid:
            with self.subTest(env=env), self.assertRaises(ConfigurationError):
                build_settings(env, project_root=self.root)

    def test_directory_path_types_and_prediction_isolation(self):
        file_path = self.root / "not-a-directory"
        file_path.write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(ConfigurationError, "not a directory"):
            build_settings({"INSPECTRA_EXACT_KNN_ARTIFACT_DIR": str(file_path)}, project_root=self.root)
        with self.assertRaisesRegex(ConfigurationError, "separate"):
            build_settings(
                {
                    "INSPECTRA_EXACT_KNN_ARTIFACT_DIR": str(self.root / "model"),
                    "PREDICTIONS_DIR": str(self.root / "model" / "predictions"),
                },
                project_root=self.root,
            )

    def test_artifact_path_redirection_is_rejected(self):
        target = self.root / "target"
        target.mkdir()
        link = self.root / "redirect"
        try:
            os.symlink(target, link, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            if os.name == "nt":
                junction = subprocess.run(
                    ["cmd.exe", "/c", "mklink", "/J", str(link), str(target)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if junction.returncode != 0:
                    self.skipTest(f"host cannot create a test symlink or junction: {type(exc).__name__}")
            else:
                self.skipTest(f"host cannot create a test symlink: {type(exc).__name__}")
        with self.assertRaisesRegex(ConfigurationError, "redirection"):
            build_settings({"INSPECTRA_EXACT_KNN_ARTIFACT_DIR": str(link)}, project_root=self.root)

    def test_missing_artifacts_are_readiness_not_parse_errors(self):
        settings = build_settings({"INSPECTRA_EXACT_KNN_ARTIFACT_DIR": "not-yet-copied"}, project_root=self.root)
        diagnostic = configuration_diagnostics(settings)
        self.assertTrue(diagnostic["valid"])
        self.assertFalse(diagnostic["readiness"]["exact_knn_path_exists"])
        self.assertFalse(diagnostic["readiness"]["artifacts_are_verified_or_authorized"])

    def test_unsupported_model_override_is_not_accepted_from_env_file(self):
        env = self.root / "override.env"
        env.write_text("MODEL_IMAGE_SIZE=320\n", encoding="utf-8")
        with self.assertRaisesRegex(ConfigurationError, "unsupported key"):
            build_settings({}, project_root=self.root, env_file=env)


if __name__ == "__main__":
    unittest.main()
