from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kepler_newton_repro.k3_prepare import (
    CANONICAL_CHUNK_SIZE,
    CANONICAL_NUM_TRAJECTORIES,
    K3PreparationError,
    prepare_k3_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"
DEFAULT_MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "k3-dataset"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare one authenticated, manifest-pinned K3 dataset."
    )
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--num-trajectories", type=int, default=CANONICAL_NUM_TRAJECTORIES
    )
    parser.add_argument("--chunk-size", type=int, default=CANONICAL_CHUNK_SIZE)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        result = prepare_k3_dataset(
            upstream_root=args.upstream.resolve(),
            # Keep the final path component unresolved so authentication can
            # reject a manifest symlink instead of receiving its target.
            manifest_path=args.manifest.absolute(),
            output_root=args.output_root.absolute(),
            num_trajectories=args.num_trajectories,
            chunk_size=args.chunk_size,
        )
    except (K3PreparationError, RuntimeError, OSError) as exc:
        print(f"K3 dataset preparation refused: {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "output_root": str(result.output_root),
                "dataset_dir": str(result.dataset_dir),
                "manifest_path": str(result.manifest_path),
                "preparation_path": str(result.preparation_path),
                "dataset_aggregate_sha256": result.dataset_aggregate_sha256,
                "total_size_bytes": result.total_size_bytes,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
