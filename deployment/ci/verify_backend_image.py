"""Small offline smoke/security probe executed inside the official runtime image."""
from __future__ import annotations
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys

def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)

require(platform.python_version() == "3.13.15", "unexpected Python runtime")
require(os.getuid() == 10001 and os.getgid() == 10001, "runtime must be UID/GID 10001")
import cv2  # noqa: E402
import fastapi  # noqa: E402
import jwt  # noqa: E402
import numpy as np  # noqa: E402
import pymongo  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
import uvicorn  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: E402
require(torch.__version__ == "2.14.0+cpu", "unexpected PyTorch build")
require(torchvision.__version__ == "0.29.0+cpu", "unexpected torchvision build")
require(torch.version.cuda is None, "CUDA runtime must not be present")
subprocess.run([sys.executable, "-m", "pip", "check"], check=True)

# The verifier imports the application in protected-cloud mode. Supply only
# synthetic validation values so this import exercises the production settings
# contract without inheriting or exposing any owner or deployment credentials.
os.environ.update({
    "APP_HOST": "0.0.0.0",
    "INSPECTRA_DEPLOYMENT_MODE": "protected_cloud",
    "INSPECTRA_ADMIN_ACCESS_MODE": "protected_https",
    "INSPECTRA_TRAINING_MANAGEMENT_ENABLED": "true",
    "INSPECTRA_ADMIN_TOKEN": "synthetic-ci-only-token-not-valid-in-production-0001",
    "INSPECTRA_TRAINING_MANAGEMENT_ROOT": "/tmp/inspectra-ci-management",
    "INSPECTRA_TRAINING_DINO_CACHE_DIR": "/tmp/inspectra-ci-dino-cache",
    "INSPECTRA_TRAINING_NAMESPACE": "ci-smoke",
    "INSPECTRA_ACCESS_ISSUER": "https://access.example.test",
    "INSPECTRA_ACCESS_AUDIENCE": "synthetic-ci-audience-0001",
    "INSPECTRA_ACCESS_OPERATOR_EMAILS": '["operator@example.test","admin@example.test"]',
    "INSPECTRA_ACCESS_ADMIN_EMAILS": '["admin@example.test"]',
    "INSPECTRA_ALLOWED_BROWSER_ORIGINS": "https://inspectra.example.test",
    "CORS_ORIGINS": "https://inspectra.example.test",
})

# Exercise a native torchvision operator without loading data or weights.
boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9]], dtype=torch.float32)
scores = torch.tensor([0.9, 0.8], dtype=torch.float32)
require(torchvision.ops.nms(boxes, scores, 0.5).tolist() == [0], "native NMS failed")
import backend.main  # noqa: E402,F401
import model.inference  # noqa: E402,F401
import mvtec_system.runtime_artifacts  # noqa: E402,F401
import scripts.run_training_worker  # noqa: E402,F401
import scripts.verify_production_artifacts  # noqa: E402,F401
import scripts.verify_maintenance_quiescence  # noqa: E402,F401
import scripts.prepare_production_recovery  # noqa: E402,F401
require(Path("/app/scripts/verify_production_artifacts.py").is_file(), "artifact verifier missing")
require(Path("/app/scripts/verify_maintenance_quiescence.py").is_file(), "maintenance verifier missing")
require(Path("/app/scripts/prepare_production_recovery.py").is_file(), "forward recovery preparer missing")
for path in (Path("/var/lib/inspectra/predictions"), Path("/var/lib/inspectra/management"),
             Path("/var/cache/inspectra/dinov2"), Path("/var/tmp/inspectra")):
    require(path.is_dir() and os.access(path, os.W_OK), f"runtime path not writable: {path}")
for distribution in importlib.metadata.distributions():
    name = (distribution.metadata.get("Name") or "").lower().replace("_", "-")
    require(not (name.startswith("nvidia-") or name.startswith("cuda-")), "GPU/CUDA package found")
    require(name not in {"pytest", "pytest-asyncio", "pytest-cov", "coverage"},
            "test-only package found in production runtime")
prohibited_suffixes = {
    ".pem", ".key", ".p12", ".pfx", ".sqlite", ".sqlite3", ".db",
    ".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".npy", ".npz",
    ".pkl", ".pickle", ".joblib", ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff",
}
prohibited_directories = {".git", ".aws", ".ssh", "datasets", "predictions", "node_modules"}
for root in (Path("/app"), Path("/opt/inspectra")):
    if root.exists():
        for path in root.rglob("*"):
            require(path.name not in prohibited_directories, f"prohibited owner-data directory: {path}")
            if not path.is_file():
                continue
            require(not path.name.startswith(".env"), "environment file in image")
            require(path.name not in {"id_rsa", "id_ed25519"}, "private key file in image")
            require(path.suffix.lower() not in prohibited_suffixes,
                    f"prohibited artifact, dataset, database, or image payload: {path}")
subprocess.run([sys.executable, "-u", "/ci/verify_backend_worker_startup.py"], check=True, timeout=180,
               stdin=subprocess.DEVNULL, env=os.environ.copy())
print("Backend image passed imports, CPU/NMS, pip check, non-root, writable paths and content checks.")
