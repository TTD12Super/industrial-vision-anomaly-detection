"""Read-only structural/content validation for compatible dataset profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mvtec_system.data.dataset_spec import resolve_dataset_root, validate_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--dataset-root", type=Path)
    selection.add_argument("--datasets-root", type=Path)
    parser.add_argument("--profile", choices=("train_only_anomaly", "labeled_evaluation"), required=True)
    parser.add_argument("--validation-level", choices=("structural", "full"), default="structural")
    parser.add_argument("--dataset-id")
    parser.add_argument("--display-name")
    parser.add_argument("--output-json", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = resolve_dataset_root(dataset_root=args.dataset_root, datasets_root=args.datasets_root)
        if args.output_json is not None:
            output = args.output_json.expanduser().resolve()
            try:
                output.relative_to(root)
            except ValueError:
                pass
            else:
                raise ValueError("Validation reports must be written outside the selected dataset.")
        result = validate_dataset(
            root,
            profile=args.profile,
            validation_level=args.validation_level,
            dataset_identifier=args.dataset_id,
            display_name=args.display_name,
        )
        payload = result.to_dict()
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(serialized, encoding="utf-8")
        else:
            print(serialized, end="")
        return 0 if result.valid else 2
    except (OSError, ValueError) as error:
        message = str(error) if isinstance(error, ValueError) else f"Dataset inspection could not complete ({type(error).__name__})."
        print(json.dumps({"status": "invalid", "errors": [{"code": "DATASET_DISCOVERY_FAILED", "message": message}]}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
