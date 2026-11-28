"""Database-isolation and artifact-verifier tests using synthetic local fixtures only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from backend.tests.mongo_test_safety import (
    DISPOSABLE_ACK,
    DISPOSABLE_VARIABLE,
    ENABLE_VARIABLE,
    REMOTE_VARIABLE,
    URI_VARIABLE,
    UnsafeMongoTestConfiguration,
    resolve_mongo_test_target,
)


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "production_artifact_verifier", ROOT / "scripts" / "verify_production_artifacts.py"
)
assert SPEC is not None and SPEC.loader is not None
VERIFIER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = VERIFIER
SPEC.loader.exec_module(VERIFIER)

CATEGORIES = VERIFIER.CATEGORIES


def _synthetic_candidate(root: Path) -> None:
    files: dict[str, dict[str, object]] = {}

    def add(relative: str, data: bytes) -> None:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[relative] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    mapping = {name: index for index, name in enumerate(CATEGORIES)}
    add("classifier/classifier.pt", b"synthetic-model-placeholder")
    add("classifier/class_mapping.json", json.dumps({"category_to_index": mapping}).encode())
    add("embeddings/train_embeddings.pt", b"synthetic-embedding-placeholder")
    add("calibration.json", json.dumps({"class_mapping": mapping}).encode())
    add(
        "thresholds/exact_first/image_thresholds.json",
        json.dumps({"threshold_type": "image_level", "categories": {name: {} for name in CATEGORIES}}).encode(),
    )
    for category in CATEGORIES:
        add(f"feature_banks/{category}/feature_bank.pt", b"synthetic-bank-placeholder")
        add(f"feature_banks/{category}/bank_metadata.json", json.dumps({"category": category}).encode())
    for index in range(8):
        add(f"provenance/extra_{index}.json", b"{}")
    assert len(files) == 43
    manifest = {
        "artifact_version": "production-candidate-v1",
        "status": "complete",
        "serving_mode": "classifier_router_plus_exact_knn",
        "category_mapping": mapping,
        "configuration": {"feature_bank_categories": list(CATEGORIES)},
        "encoder": {
            "model_name": VERIFIER.MODEL_NAME,
            "model_revision": VERIFIER.MODEL_REVISION,
            "patch_feature_key": "x_norm_patchtokens",
            "global_feature_key": "x_norm_clstoken",
            "image_size": [256, 256],
        },
        "artifact_files": files,
    }
    (root / "artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "run_status.json").write_text('{"status":"complete"}', encoding="utf-8")


class MongoTestSafetyTests(unittest.TestCase):
    def test_requires_explicit_opt_in_before_any_connection_configuration(self):
        with self.assertRaisesRegex(UnsafeMongoTestConfiguration, ENABLE_VARIABLE):
            resolve_mongo_test_target({})

    def test_requires_disposable_ack_and_test_only_uri(self):
        env = {ENABLE_VARIABLE: "1"}
        with self.assertRaisesRegex(UnsafeMongoTestConfiguration, DISPOSABLE_VARIABLE):
            resolve_mongo_test_target(env)
        env[DISPOSABLE_VARIABLE] = DISPOSABLE_ACK
        with self.assertRaisesRegex(UnsafeMongoTestConfiguration, URI_VARIABLE):
            resolve_mongo_test_target(env)

    def test_creates_distinct_database_names_for_local_test_target(self):
        env = {
            ENABLE_VARIABLE: "1",
            DISPOSABLE_VARIABLE: DISPOSABLE_ACK,
            URI_VARIABLE: "mongodb://localhost:27017",
        }
        first = resolve_mongo_test_target(env)
        second = resolve_mongo_test_target(env)
        self.assertEqual(first.host, "localhost")
        self.assertNotEqual(first.database_name, second.database_name)
        self.assertTrue(first.database_name.startswith("inspectra_test_"))

    def test_requires_separate_ack_for_remote_endpoint(self):
        env = {
            ENABLE_VARIABLE: "1",
            DISPOSABLE_VARIABLE: DISPOSABLE_ACK,
            URI_VARIABLE: "mongodb://db.example.invalid:27017",
        }
        with self.assertRaisesRegex(UnsafeMongoTestConfiguration, REMOTE_VARIABLE):
            resolve_mongo_test_target(env)
        env[REMOTE_VARIABLE] = "1"
        self.assertEqual(resolve_mongo_test_target(env).host, "db.example.invalid")


class ArtifactVerifierTests(unittest.TestCase):
    def test_full_and_preflight_modes_on_synthetic_candidate(self):
        with tempfile.TemporaryDirectory(prefix="inspectra verifier path with spaces ") as temporary:
            root = Path(temporary) / "candidate with spaces"
            root.mkdir()
            _synthetic_candidate(root)
            light = VERIFIER.verify_artifact_dir(root)
            full = VERIFIER.verify_artifact_dir(root, full=True)
            self.assertEqual(light["verified_files"], 43)
            self.assertEqual(light["verification_mode"], "metadata_and_size_preflight")
            self.assertEqual(full["verification_mode"], "full_sha256")

    def test_detects_tamper_and_unexpected_file(self):
        with tempfile.TemporaryDirectory(prefix="inspectra verifier tamper ") as temporary:
            root = Path(temporary) / "candidate"
            root.mkdir()
            _synthetic_candidate(root)
            target = root / "classifier/classifier.pt"
            original = target.read_bytes()
            target.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            with self.assertRaisesRegex(VERIFIER.VerificationError, "SHA256_MISMATCH"):
                VERIFIER.verify_artifact_dir(root, full=True)
            target.write_bytes(original)
            (root / "unexpected.bin").write_bytes(b"extra")
            with self.assertRaisesRegex(VERIFIER.VerificationError, "UNEXPECTED"):
                VERIFIER.verify_artifact_dir(root)
            (root / "unexpected.bin").unlink()
            target.unlink()
            with self.assertRaisesRegex(VERIFIER.VerificationError, "MISSING"):
                VERIFIER.verify_artifact_dir(root)

    def test_rejects_path_escape_and_wrong_manifest_identity(self):
        with tempfile.TemporaryDirectory(prefix="inspectra verifier escape ") as temporary:
            root = Path(temporary) / "candidate"
            root.mkdir()
            _synthetic_candidate(root)
            manifest_path = root / "artifact_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["artifact_files"]["../outside.bin"] = {"bytes": 1, "sha256": "0" * 64}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(VERIFIER.VerificationError, "escapes"):
                VERIFIER.verify_artifact_dir(root)
        with tempfile.TemporaryDirectory(prefix="inspectra verifier identity ") as temporary:
            root = Path(temporary) / "candidate"
            root.mkdir()
            _synthetic_candidate(root)
            with self.assertRaisesRegex(VERIFIER.VerificationError, "manifest identity mismatch"):
                VERIFIER.verify_artifact_dir(root, expected_manifest_sha256="0" * 64)

    def test_cache_check_reports_missing_files_without_torch(self):
        with tempfile.TemporaryDirectory(prefix="inspectra empty model cache ") as temporary:
            missing = VERIFIER.check_dinov2_cache(Path(temporary) / "hub")
            self.assertEqual(len(missing), 2)


if __name__ == "__main__":
    unittest.main()
