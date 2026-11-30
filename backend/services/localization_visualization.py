"""Display-only rendering for continuous Raw PatchCore localization maps."""

from __future__ import annotations

import numpy as np
from PIL import Image


PATCHCORE_IMAGE_SIZE = 320
OVERLAY_OPACITY = 0.45
HEATMAP_COLORMAP = "inferno"


def render_patchcore_visualizations(anomaly_map, original_image_path):
    """Render an inferno heatmap and aligned overlay from the raw float map.

    Per-image min/max normalization is only for display. The original float32
    map is persisted separately and is not transformed by this function.
    """
    values = np.asarray(anomaly_map)
    if values.dtype != np.float32 or values.shape != (PATCHCORE_IMAGE_SIZE, PATCHCORE_IMAGE_SIZE):
        raise ValueError("Raw PatchCore visualization requires a float32 320x320 map.")
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Raw PatchCore visualization requires finite map values.")

    low = float(values.min())
    high = float(values.max())
    normalized = np.zeros_like(values) if high <= low else (values - low) / (high - low)
    import matplotlib

    heatmap = (matplotlib.colormaps[HEATMAP_COLORMAP](normalized)[..., :3] * 255).astype(np.uint8)
    with Image.open(original_image_path) as opened:
        opened.load()
        aligned = opened.convert("RGB").resize(
            (PATCHCORE_IMAGE_SIZE, PATCHCORE_IMAGE_SIZE), Image.Resampling.LANCZOS
        )
    overlay = Image.blend(aligned, Image.fromarray(heatmap, "RGB"), alpha=OVERLAY_OPACITY)
    return heatmap, np.asarray(overlay, dtype=np.uint8)
