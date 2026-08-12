from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kepler_newton_repro.k2 import K2ConfigError
from kepler_newton_repro.k2_aggregate import (
    K2AggregateError,
    execute_k2_aggregate,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "k2" / "k2-six-condition-aggregate"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the sealed six-condition K2 paired-bootstrap aggregate."
    )
    parser.add_argument(
        "run_dirs",
        nargs=6,
        type=Path,
        help="The six verified confirmatory run directories; order is ignored.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        result = execute_k2_aggregate(
            run_dirs=tuple(path.absolute() for path in args.run_dirs),
            output_dir=args.output_dir.absolute(),
            project_root=PROJECT_ROOT,
        )
    except (K2AggregateError, K2ConfigError, FileExistsError, OSError) as exc:
        print(f"K2 aggregate refused: {exc}", file=sys.stderr)
        return 2
    summary = json.loads(result.summary_path.read_text())
    print(
        json.dumps(
            {
                "output_dir": str(result.output_dir),
                "summary": str(result.summary_path),
                "evidence": str(result.evidence_path),
                "manifest": str(result.manifest_path),
                "verdict": summary["statistics"]["verdict"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
