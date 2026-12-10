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

# Exercise a native torchvision operator without loading data or weights.
boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9]], dtype=torch.float32)
scores = torch.tensor([0.9, 0.8], dtype=torch.float32)
require(torchvision.ops.nms(boxes, scores, 0.5).tolist() == [0], "native NMS failed")
import backend.main  # noqa: E402,F401
import model.inference  # noqa: E402,F401
import mvtec_system.runtime_artifacts  # noqa: E402,F401
import scripts.run_training_worker  # noqa: E402,F401
import scripts.verify_production_artifacts  # noqa: E402,F401
require(Path("/app/scripts/verify_production_artifacts.py").is_file(), "artifact verifier missing")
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
print("Backend image passed imports, CPU/NMS, pip check, non-root, writable paths and content checks.")
