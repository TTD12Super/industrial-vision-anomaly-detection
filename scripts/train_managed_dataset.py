"""Train and verify a managed Inspectra dataset candidate (Windows, local only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mvtec_system.classification.classifier import LinearClassifierConfig  # noqa: E402
from mvtec_system.core.dinov2 import DINOv2Config  # noqa: E402
from mvtec_system.training import TrainingConfig  # noqa: E402
from mvtec_system.training_orchestrator import (  # noqa: E402
    OrchestrationConfig,
    TrainingOrchestrator,
    TrainingRequest,
    TrainingResourcePolicy,
)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--managed-root", type=Path, required=True)
    parser.add_argument("--import-id", required=True)
    parser.add_argument("--validation-id", required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--torch-hub-cache", type=Path, required=True)
    parser.add_argument("--protected-root", type=Path, action="append", required=True, help="Repeat for every protected dataset/artifact root that must not overlap candidate storage.")
    parser.add_argument("--display-label")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--target-acceptance-rate", type=float, default=0.99)
    parser.add_argument("--max-bank-gib", type=float, default=1.0)
    parser.add_argument("--classifier-c", type=float, default=1.0)
    parser.add_argument("--classifier-max-iter", type=int, default=2000)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--min-free-memory-gib", type=float, default=2.0)
    parser.add_argument("--min-free-disk-gib", type=float, default=2.0)
    parser.add_argument("--output-json", type=Path, help="Create a new result JSON outside managed storage/candidates.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        training = TrainingConfig(
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            classifier_config=LinearClassifierConfig(C=args.classifier_c, max_iter=args.classifier_max_iter, random_state=args.seed),
            encoder_config=DINOv2Config(),
            batch_size=args.batch_size,
            target_acceptance_rate=args.target_acceptance_rate,
            max_bank_gib=args.max_bank_gib,
            output_dir=None,
            prepare_exact_knn=True,
        )
        resources = TrainingResourcePolicy(
            min_available_memory_bytes=int(args.min_free_memory_gib * 1024**3),
            cpu_threads=args.cpu_threads,
            min_free_disk_bytes=int(args.min_free_disk_gib * 1024**3),
        )
        orchestrator = TrainingOrchestrator(OrchestrationConfig(
            managed_root=args.managed_root,
            candidate_root=args.candidate_root,
            torch_hub_cache=args.torch_hub_cache,
            protected_roots=tuple(args.protected_root),
            resource_policy=resources,
            offline=True,
        ))
        result = orchestrator.execute(TrainingRequest(args.import_id, args.validation_id, training, args.display_label))
        payload = result.to_dict()
        print(json.dumps(payload, sort_keys=True))
        if args.output_json is not None:
            output = args.output_json.absolute()
            if output.exists():
                raise FileExistsError("Refusing to overwrite the requested result JSON.")
            protected = tuple(path.absolute() for path in args.protected_root)
            forbidden = (args.managed_root.absolute(), args.candidate_root.absolute(), ROOT.absolute(), *protected)
            from mvtec_system.training_orchestrator import _reject_redirected_path  # noqa: PLC0415
            _reject_redirected_path(output)
            resolved_output = output.resolve(strict=False)
            if any(resolved_output.is_relative_to(root.resolve(strict=False)) or root.resolve(strict=False).is_relative_to(resolved_output) for root in forbidden):
                raise ValueError("CLI result JSON must be outside the repository, managed/candidate storage, and protected roots.")
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as handle:
                handle.write((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
                handle.flush()
        return 0 if result.status == "passed" else 2
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({"status": "failed", "error_code": "INVALID_CLI_CONFIGURATION", "error_type": type(exc).__name__}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
