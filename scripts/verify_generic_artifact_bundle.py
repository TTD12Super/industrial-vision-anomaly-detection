"""Independently verify a generic artifact bundle or an Exact-kNN/PatchCore pair."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mvtec_system.artifact_bundles import ArtifactBundleError, verify_bundle_pair, verify_generic_bundle  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bundle", type=Path)
    group.add_argument("--pair", nargs=2, type=Path, metavar=("EXACT_KNN", "PATCHCORE"))
    args = parser.parse_args()
    try:
        result = verify_bundle_pair(*args.pair) if args.pair else verify_generic_bundle(args.bundle)
    except (ArtifactBundleError, OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("status", result.get("verification_status")) in {"passed"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
