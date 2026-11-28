"""Run the complete dataset-driven industrial anomaly pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mvtec_system.production import ProductionConfig, run_production
from mvtec_system.production.pipeline import HEATMAP_REFINERS


def _layers(value: str) -> tuple[int, ...]:
    layers = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not layers:
        raise argparse.ArgumentTypeError("layers must contain at least one block number")
    return layers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=Path("datasets"))
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--report-root", type=Path, default=Path("reports/production"))
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/production"))
    parser.add_argument("--artifact-output-dir", type=Path, default=None)
    parser.add_argument("--artifacts-only", action="store_true")
    parser.add_argument("--finalize-artifacts-only", action="store_true")
    parser.add_argument("--torch-hub-dir", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--validation-fraction", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--detector", choices=("exact_knn", "patchcore", "padim"), default="exact_knn")
    parser.add_argument("--orchestration", choices=("exact_first", "independent"), default="exact_first")
    parser.add_argument("--layers", type=_layers, default=(5, 8, 11))
    parser.add_argument("--neighborhood-size", type=int, default=3)
    parser.add_argument("--coreset-ratio", type=float, default=0.10)
    parser.add_argument("--coreset-max-points", type=int, default=50000)
    parser.add_argument("--padim-reduced-dim", type=int, default=100)
    parser.add_argument("--covariance-regularization", type=float, default=0.01)
    parser.add_argument("--heatmap-refiner", choices=HEATMAP_REFINERS, default="none")
    parser.add_argument("--affinity-top-k", type=int, default=128)
    parser.add_argument("--affinity-temperature", type=float, default=0.10)
    parser.add_argument("--affinity-eta", type=float, default=1.0)
    parser.add_argument(
        "--mask-postprocess",
        choices=("raw", "open3", "open5", "open3_close5", "components"),
        default="raw",
    )
    parser.add_argument("--device", default=None, help="cpu, mps, or cuda; auto-detect when omitted")
    parser.add_argument("--force", action="store_true", help="rebuild processed images and compatible artifacts")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.artifacts_only and args.finalize_artifacts_only:
        parser.error("--artifacts-only and --finalize-artifacts-only are mutually exclusive")
    if args.artifact_output_dir is not None and not (args.artifacts_only or args.finalize_artifacts_only):
        parser.error("--artifact-output-dir requires an artifact-only mode")
    if args.artifacts_only and args.torch_hub_dir is None:
        parser.error("--artifacts-only requires an explicit --torch-hub-dir for offline execution")
    if args.finalize_artifacts_only and args.artifact_output_dir is None:
        parser.error("--finalize-artifacts-only requires --artifact-output-dir")
    summary = run_production(
        ProductionConfig(
            datasets_root=args.datasets_root,
            dataset_root=args.dataset_root,
            processed_root=args.processed_root,
            report_root=args.report_root,
            artifact_root=args.artifact_root,
            artifact_output_dir=args.artifact_output_dir,
            artifacts_only=args.artifacts_only,
            finalize_artifacts_only=args.finalize_artifacts_only,
            torch_hub_dir=args.torch_hub_dir,
            image_size=args.image_size,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            batch_size=args.batch_size,
            k=args.k,
            detector=args.detector,
            orchestration=args.orchestration,
            detector_layers=args.layers,
            neighborhood_size=args.neighborhood_size,
            coreset_ratio=args.coreset_ratio,
            coreset_max_points=args.coreset_max_points,
            padim_reduced_dim=args.padim_reduced_dim,
            covariance_regularization=args.covariance_regularization,
            heatmap_refiner=args.heatmap_refiner,
            affinity_top_k=args.affinity_top_k,
            affinity_temperature=args.affinity_temperature,
            affinity_eta=args.affinity_eta,
            mask_postprocess=args.mask_postprocess,
            device=args.device,
            force=args.force,
        )
    )
    result = {"report_dir": summary["report_dir"]}
    if summary.get("artifact_dir"):
        result["artifact_dir"] = summary["artifact_dir"]
        result["status"] = summary.get("status")
    else:
        result["final_report"] = str(Path(summary["report_dir"]) / "final_report.md")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
