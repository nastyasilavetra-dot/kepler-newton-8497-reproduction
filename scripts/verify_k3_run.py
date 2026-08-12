from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from kepler_newton_repro.k3_contract import (
    load_k3_contract,
    load_k3_sensitivity_contract,
)
from kepler_newton_repro.k3_runner import (
    build_k3_verification_context,
    verify_k3_run_bundle_guarded,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "k3_context.json"
DEFAULT_UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"
DEFAULT_MANIFEST = PROJECT_ROOT / "references" / "upstream.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independently verify one completed K3 run bundle."
    )
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--upstream-root", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--prepared-dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument(
        "--mode", choices=("smoke", "confirmatory", "sensitivity"), default="smoke"
    )
    parser.add_argument("--block-size", type=int, default=20)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--probe-sample-size", type=int, default=None)
    return parser


def _run_config(args: argparse.Namespace):
    if args.mode == "sensitivity":
        if args.seed is None:
            raise ValueError("sensitivity mode requires --seed")
        if args.probe_sample_size is not None:
            raise ValueError("sensitivity probe sample size cannot be overridden")
        return load_k3_sensitivity_contract(args.config).sensitivity_run(
            block_size=args.block_size,
            seed=args.seed,
            device=args.device or "cuda",
        )
    if args.seed is not None:
        raise ValueError("--seed is authorized only in sensitivity mode")
    contract = load_k3_contract(args.config)
    if args.mode == "smoke":
        run = contract.smoke_run(device=args.device or "cpu")
        if args.block_size != run.block_size:
            raise ValueError(
                f"smoke block size is sealed at {run.block_size}, not {args.block_size}"
            )
        return run
    if args.probe_sample_size is not None:
        raise ValueError("confirmatory probe sample size cannot be overridden")
    return contract.confirmatory_run(
        block_size=args.block_size,
        device=args.device or "cuda",
    )


def main() -> int:
    args = _parser().parse_args()
    try:
        context = build_k3_verification_context(
            run_config=_run_config(args),
            source_config_path=args.config,
            prepared_dataset_root=args.prepared_dataset_root,
            expected_dataset_aggregate_sha256=args.dataset_sha256,
            project_root=PROJECT_ROOT,
            upstream_root=args.upstream_root,
            manifest_path=args.manifest,
            probe_sample_size=args.probe_sample_size,
        )
        report = verify_k3_run_bundle_guarded(args.output_dir, context=context)
    except Exception as exc:
        print(
            f"K3 verification failed before report construction: {exc}", file=sys.stderr
        )
        return 2
    print(json.dumps(asdict(report), indent=2, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
