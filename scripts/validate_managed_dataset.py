"""Verify and fully validate one dataset imported into trusted managed storage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mvtec_system.data.dataset_spec import DatasetValidationLimits
from mvtec_system.data.managed_validation import (
    DatasetValidationConfig,
    ManagedDatasetValidationRequest,
    validate_managed_dataset,
    verify_validation_current,
)
from mvtec_system.data.dataset_import import _is_reparse_or_link, _path_chain_has_redirect


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--managed-root", type=Path, required=True)
    parser.add_argument("--import-id", required=True)
    parser.add_argument("--profile", choices=("train_only_anomaly", "labeled_evaluation"))
    parser.add_argument("--selected-relative-root")
    parser.add_argument("--verify-current", action="store_true", help="Check an existing validation receipt without creating a new one.")
    parser.add_argument("--validation-id", help="Required with --verify-current.")
    parser.add_argument("--output-json", type=Path, help="Write a new report outside managed storage; the path must not exist.")
    parser.add_argument("--max-files", type=int, default=DatasetValidationLimits.max_files)
    parser.add_argument("--max-total-file-bytes", type=int, default=DatasetValidationLimits.max_total_file_bytes)
    parser.add_argument("--max-file-bytes", type=int, default=DatasetValidationLimits.max_file_bytes)
    parser.add_argument("--max-pixels-per-image", type=int, default=DatasetValidationLimits.max_pixels_per_image)
    parser.add_argument("--max-decoded-memory-bytes", type=int, default=DatasetValidationLimits.max_decoded_memory_bytes)
    parser.add_argument("--max-total-pixels", type=int, default=DatasetValidationLimits.max_total_pixels)
    return parser


def _write_output(path: Path, payload: dict) -> None:
    output = path.expanduser().absolute()
    managed = Path(payload["managed_root"]).resolve(strict=True)
    try:
        output.resolve(strict=False).relative_to(managed)
    except ValueError:
        pass
    else:
        raise ValueError("CLI report output must be outside managed storage.")
    if _path_chain_has_redirect(output.parent) or _is_reparse_or_link(output.parent):
        raise ValueError("CLI report parent cannot be a link or reparse point.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_current and not args.validation_id:
        build_parser().error("--verify-current requires --validation-id")
    if not args.verify_current and args.validation_id:
        build_parser().error("--validation-id is only valid with --verify-current")
    try:
        limits = DatasetValidationLimits(
            max_files=args.max_files,
            max_total_file_bytes=args.max_total_file_bytes,
            max_file_bytes=args.max_file_bytes,
            max_pixels_per_image=args.max_pixels_per_image,
            max_decoded_memory_bytes=args.max_decoded_memory_bytes,
            max_total_pixels=args.max_total_pixels,
        )
        config = DatasetValidationConfig(limits=limits)
        if args.verify_current:
            current = verify_validation_current(args.managed_root, args.import_id, args.validation_id, config=config)
            payload = {
                "status": "current" if current.current else "stale_or_unavailable",
                "current": current.current,
                "training_eligible": current.training_eligible,
                "evaluation_eligible": current.evaluation_eligible,
                "classifier_mode": current.classifier_mode,
                "profile": current.profile,
                "category_to_index": current.category_to_index,
                "reason": current.reason,
                "managed_root": str(args.managed_root.resolve(strict=True)),
            }
            exit_code = 0 if current.current else 3
        else:
            result = validate_managed_dataset(
                ManagedDatasetValidationRequest(
                    managed_root=args.managed_root,
                    import_id=args.import_id,
                    profile=args.profile,
                    selected_relative_root=args.selected_relative_root,
                    limits=limits,
                ),
                config=config,
            )
            payload = {
                "state": result.state,
                "import_id": result.import_id,
                "validation_id": result.validation_id,
                "receipt": result.receipt.to_dict() if result.receipt else None,
                "error": result.error,
                "managed_root": str(args.managed_root.resolve(strict=True)),
            }
            exit_code = {"VALIDATED": 0, "INVALID": 2, "STALE": 3, "FAILED": 4}.get(result.state, 4)
        if args.output_json:
            _write_output(args.output_json, payload)
        else:
            payload.pop("managed_root", None)
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return exit_code
    except (OSError, ValueError) as error:
        print(json.dumps({"state":"FAILED","error":{"code":"CLI_VALIDATION_FAILED","message":f"Managed validation could not complete ({type(error).__name__})."}}, indent=2), file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
