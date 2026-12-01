"""Build a generic Raw PatchCore bundle from Task 2.4 training provenance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvtec_system.artifact_bundles import ArtifactBundleError, build_generic_patchcore_bundle  # noqa: E402
from mvtec_system.core.dinov2 import DINOv2Config, SharedDINOv2  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-output", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--torch-hub-cache", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = DINOv2Config(image_size=(320, 320), feature_layers=(5, 8, 11))
        encoder = SharedDINOv2(config=config, torch_hub_dir=args.torch_hub_cache, device="cpu", offline=True)
        result = build_generic_patchcore_bundle(args.training_output, args.dataset_root, args.destination, encoder=encoder)
    except (ArtifactBundleError, OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
