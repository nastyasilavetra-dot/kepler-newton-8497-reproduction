from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from kepler_newton_repro.k3_aggregate import K3AggregateError, execute_k3_aggregate
from kepler_newton_repro.k3_contract import CANONICAL_BLOCK_SIZES, K3ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "k3_context.json"
DEFAULT_UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"
DEFAULT_MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "k3" / "k3-seven-run-aggregate"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the sealed seven-run K3 crossover aggregate."
    )
    parser.add_argument(
        "run_dirs",
        nargs=7,
        type=Path,
        help="Verified run directories in block-size order: 1 2 5 10 20 50 100.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--upstream-root", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--prepared-dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--probe-sample-size", type=int, default=1000)
    return parser


def main() -> int:
    args = _parser().parse_args()
    run_dirs = tuple(path.absolute() for path in args.run_dirs)
    try:
        result = execute_k3_aggregate(
            run_dirs_by_block_size=dict(
                zip(CANONICAL_BLOCK_SIZES, run_dirs, strict=True)
            ),
            output_dir=args.output_dir.absolute(),
            source_config_path=args.config.absolute(),
            prepared_dataset_root=args.prepared_dataset_root.absolute(),
            expected_dataset_aggregate_sha256=args.dataset_sha256,
            project_root=PROJECT_ROOT,
            upstream_root=args.upstream_root.absolute(),
            manifest_path=args.manifest.absolute(),
            probe_sample_size=args.probe_sample_size,
        )
    except (K3AggregateError, K3ConfigError, FileExistsError, OSError) as exc:
        print(f"K3 aggregate refused: {exc}", file=sys.stderr)
        return 2
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "manifest": str(result.manifest_path),
                "output_dir": str(result.output_dir),
                "summary": str(result.summary_path),
                "verdict": summary["primary_verdict"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
