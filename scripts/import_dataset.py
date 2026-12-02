"""Safely copy a local dataset folder or ZIP into managed Inspectra storage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mvtec_system.data.dataset_import import (
    DatasetImportError,
    DatasetImportLimits,
    DatasetImportRequest,
    import_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-folder", type=Path)
    source.add_argument("--source-zip", type=Path)
    parser.add_argument("--managed-root", type=Path, required=True)
    parser.add_argument("--dataset-name")
    parser.add_argument("--profile", choices=("train_only_anomaly", "labeled_evaluation"), required=True)
    parser.add_argument("--dataset-root-relative", help="Explicit root inside imported content, using forward slashes.")
    parser.add_argument("--max-input-bytes", type=int, default=DatasetImportLimits.max_input_bytes)
    parser.add_argument("--max-entries", type=int, default=DatasetImportLimits.max_entries)
    parser.add_argument("--max-files", type=int, default=DatasetImportLimits.max_files)
    parser.add_argument("--max-single-file-bytes", type=int, default=DatasetImportLimits.max_single_file_bytes)
    parser.add_argument("--max-total-bytes", type=int, default=DatasetImportLimits.max_total_bytes)
    parser.add_argument("--max-compression-ratio", type=float, default=DatasetImportLimits.max_compression_ratio)
    parser.add_argument("--max-path-length", type=int, default=DatasetImportLimits.max_path_length)
    parser.add_argument("--max-directory-depth", type=int, default=DatasetImportLimits.max_directory_depth)
    parser.add_argument("--min-free-bytes", type=int, default=DatasetImportLimits.min_free_bytes)
    parser.add_argument("--output-json", type=Path, help="Optional report path outside the source and managed storage.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        limits = DatasetImportLimits(
            max_input_bytes=args.max_input_bytes,
            max_entries=args.max_entries,
            max_files=args.max_files,
            max_single_file_bytes=args.max_single_file_bytes,
            max_total_bytes=args.max_total_bytes,
            max_compression_ratio=args.max_compression_ratio,
            max_path_length=args.max_path_length,
            max_directory_depth=args.max_directory_depth,
            min_free_bytes=args.min_free_bytes,
        )
    except ValueError as exc:
        print(json.dumps({"status": "failed", "error": {"code": "INVALID_LIMIT", "message": str(exc)}}, indent=2), file=sys.stderr)
        return 2
    source = args.source_folder or args.source_zip
    source_type = "folder" if args.source_folder is not None else "zip"
    try:
        if args.output_json is not None:
            output = args.output_json.expanduser().resolve()
            if output.exists():
                raise DatasetImportError("INVALID_OUTPUT_PATH", "Import report output already exists.")
            for protected in (source.expanduser().resolve(), args.managed_root.expanduser().resolve()):
                try:
                    output.relative_to(protected)
                except ValueError:
                    continue
                raise DatasetImportError("INVALID_OUTPUT_PATH", "Import reports must be outside the source and managed storage.")
        result = import_dataset(DatasetImportRequest(
            source=source,
            source_type=source_type,
            managed_root=args.managed_root,
            profile=args.profile,
            display_name=args.dataset_name,
            selected_relative_root=args.dataset_root_relative,
            limits=limits,
        ))
        payload = result.to_dict()
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.output_json is None:
            print(serialized, end="")
        else:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            with args.output_json.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(serialized)
        return 0
    except DatasetImportError as exc:
        print(json.dumps({"status": "failed", "error": exc.to_dict()}, indent=2), file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": {"code": "IMPORT_REQUEST_INVALID", "message": str(exc)}}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
