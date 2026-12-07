"""Local-filesystem storage for prediction inputs and visualizations."""

from __future__ import annotations

import re
import shutil
import os
import tempfile
import uuid
import warnings
from pathlib import Path

_PREDICTION_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
_ALLOWED_KINDS = {
    "input": "input.png",
    "heatmap": "heatmap.png",
    "overlay": "overlay.png",
}


def new_prediction_id() -> str:
    """Unique ID for one detection (uuid4 hex, safe to use in paths/URLs)."""
    return uuid.uuid4().hex


def validate_prediction_id(prediction_id: str) -> str:
    """Reject anything that is not a generated prediction ID (anti-traversal)."""
    if not _PREDICTION_ID_PATTERN.fullmatch(prediction_id or ""):
        raise FileNotFoundError(f"Prediction not found: {prediction_id}.")
    return prediction_id


class FileStorage:
    """Store prediction artifacts under ``<root>/<prediction_id>/``.

    Layout (git-ignored ``artifacts/`` tree, never in source control)::

        <root>/<prediction_id>/
            ├── input.png
            ├── heatmap.png
            ├── overlay.png
            └── result.json
    """

    def __init__(self, root: str | Path, *, max_image_pixels: int = 40_000_000) -> None:
        self.root = Path(root)
        self.max_image_pixels = max_image_pixels
        self.root.mkdir(parents=True, exist_ok=True)

    def prediction_dir(self, prediction_id: str) -> Path:
        return self.root / validate_prediction_id(prediction_id)

    def save_upload(self, prediction_id: str, source: str | Path) -> Path:
        """Persist the uploaded file bytes as ``input.png`` (normalized via PIL)."""
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required to store uploaded images.") from exc
        destination = self.prediction_dir(prediction_id)
        destination.mkdir(parents=True, exist_ok=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(source) as image:
                width, height = image.size
                if width < 1 or height < 1 or width > 8192 or height > 8192 or width * height > self.max_image_pixels:
                    raise ValueError("Image dimensions exceed the supported upload limit.")
                image.load()
                rgb = image.convert("RGB")
        output = destination / "input.png"
        rgb.save(output, "PNG")
        return output

    def save_rgb_array(self, prediction_id: str, kind: str, array) -> Path:
        """Persist a ``(H, W, 3)`` uint8 array as ``<kind>.png``."""
        if kind not in _ALLOWED_KINDS or kind == "input":
            raise ValueError(f"Unsupported artifact kind: {kind!r}.")
        try:
            import numpy as np
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("numpy and Pillow are required to store visualizations.") from exc
        pixels = np.asarray(array)
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError(f"Expected an (H, W, 3) array, got shape {pixels.shape}.")
        output = self.prediction_dir(prediction_id)
        output.mkdir(parents=True, exist_ok=True)
        destination = output / _ALLOWED_KINDS[kind]
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=output, prefix=f".{kind}-", suffix=".tmp", delete=False
            ) as handle:
                temporary = Path(handle.name)
            Image.fromarray(pixels.astype("uint8"), "RGB").save(temporary, "PNG")
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return destination

    def save_localization_map(self, prediction_id: str, anomaly_map) -> Path:
        """Atomically save a validated continuous 320px PatchCore map, without pickle."""
        import numpy as np

        values = np.asarray(anomaly_map)
        if values.dtype != np.float32 or values.shape != (320, 320):
            raise ValueError("Expected a float32 320x320 Raw PatchCore map.")
        if not np.isfinite(values).all():
            raise ValueError("Localization map contains non-finite values.")
        directory = self.prediction_dir(prediction_id)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / "localization_map.npy"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=directory, prefix=".localization-map-", suffix=".tmp", delete=False
            ) as handle:
                temporary = Path(handle.name)
                np.save(handle, values, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return destination

    def save_metadata(self, prediction_id: str, metadata: dict) -> Path:
        import json

        destination = self.prediction_dir(prediction_id)
        destination.mkdir(parents=True, exist_ok=True)
        output = destination / "result.json"
        output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return output

    def get_file(self, prediction_id: str, kind: str) -> Path:
        """Resolve a stored artifact or raise ``FileNotFoundError`` (-> 404)."""
        if kind not in _ALLOWED_KINDS:
            raise FileNotFoundError(f"Unknown artifact kind: {kind}.")
        root = self.root.resolve(strict=True)
        directory = self.prediction_dir(prediction_id)
        try:
            resolved_directory = directory.resolve(strict=True)
            path = (directory / _ALLOWED_KINDS[kind]).resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise FileNotFoundError("Prediction artifact not found.") from exc
        # A prediction directory or artifact may have been replaced with a
        # symlink. Serve only a regular file directly within this prediction's
        # resolved directory, which itself must remain an immediate child of the
        # configured storage root.
        if (
            resolved_directory != root / prediction_id
            or path.parent != resolved_directory
            or not path.is_file()
        ):
            raise FileNotFoundError(f"Prediction not found: {prediction_id}.")
        return path

    def copy_from(self, prediction_id: str, source: str | Path, filename: str) -> Path:
        """Copy an arbitrary file into the prediction folder (testing helper)."""
        destination = self.prediction_dir(prediction_id)
        destination.mkdir(parents=True, exist_ok=True)
        output = destination / Path(filename).name
        shutil.copyfile(source, output)
        return output
