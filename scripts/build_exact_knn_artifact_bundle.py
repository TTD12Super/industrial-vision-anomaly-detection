"""Build or independently verify a generic Task 2.5 Exact-kNN bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvtec_system.artifact_bundles import (  # noqa: E402
    ArtifactBundleError,
    build_exact_knn_bundle,
    verify_generic_bundle,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--build-from-training-output", type=Path)
    actions.add_argument("--verify", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--dataset-root", type=Path, help="verify persisted training source files against this explicit root")
    args = parser.parse_args()
    try:
        if args.build_from_training_output:
            if args.destination is None:
                parser.error("--destination is required when building")
            receipt = build_exact_knn_bundle(args.build_from_training_output, args.destination, dataset_root=args.dataset_root)
        else:
            receipt = verify_generic_bundle(args.verify, expected_type="exact_knn")
    except (ArtifactBundleError, OSError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": f"{type(error).__name__}: {error}"}))
        return 2
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
