#!/usr/bin/env python3
"""Read-only verifier for an Inspectra Raw PatchCore artifact bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_patchcore_localization_artifacts import BuildError, verify_bundle  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = verify_bundle(args.artifact_dir, require_complete=True)
    except (BuildError, OSError, ValueError, RuntimeError) as error:
        print(f"FAIL: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
