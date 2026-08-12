from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import cast

from kepler_newton_repro.k3_aggregate import (
    load_verified_k3_source_snapshot,
    validate_k3_source_snapshots,
)
from kepler_newton_repro.k3_aggregate_verify import _verify_k3_aggregate_payload
from kepler_newton_repro.k3_contract import CANONICAL_BLOCK_SIZES, load_k3_contract

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "k3_context.json"
DEFAULT_UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"
DEFAULT_MANIFEST = PROJECT_ROOT / "references" / "upstream.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify and replay one sealed seven-run K3 aggregate."
    )
    parser.add_argument("aggregate_dir", type=Path)
    parser.add_argument(
        "run_dirs",
        nargs=7,
        type=Path,
        help="Verified run directories in block-size order: 1 2 5 10 20 50 100.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--upstream-root", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--prepared-dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--probe-sample-size", type=int, default=1000)
    return parser


def main() -> int:
    args = _parser().parse_args()
    source_config_path = args.config.absolute()
    prepared_dataset_root = args.prepared_dataset_root.absolute()
    upstream_root = args.upstream_root.absolute()
    manifest_path = args.manifest.absolute()
    run_dirs = tuple(path.absolute() for path in args.run_dirs)
    try:
        contract = load_k3_contract(source_config_path)
        supplied = tuple(
            load_verified_k3_source_snapshot(
                run_dir,
                run_config=contract.confirmatory_run(
                    block_size=block_size,
                    device="cuda",
                ),
                source_config_path=source_config_path,
                prepared_dataset_root=prepared_dataset_root,
                expected_dataset_aggregate_sha256=args.dataset_sha256,
                project_root=PROJECT_ROOT,
                upstream_root=upstream_root,
                manifest_path=manifest_path,
                probe_sample_size=args.probe_sample_size,
            )
            for block_size, run_dir in zip(
                CANONICAL_BLOCK_SIZES,
                run_dirs,
                strict=True,
            )
        )
        snapshots, shared = validate_k3_source_snapshots(
            supplied,
            project_root=PROJECT_ROOT,
        )
        report = _verify_k3_aggregate_payload(
            args.aggregate_dir.absolute(),
            snapshots=snapshots,
            expected_git=cast(dict[str, object], shared["git"]),
        )
    except Exception as exc:
        print(f"K3 aggregate verification failed: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "checks_failed": report.checks_failed,
                "checks_passed": report.checks_passed,
                "failures": list(report.failures),
                "passed": report.passed,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
