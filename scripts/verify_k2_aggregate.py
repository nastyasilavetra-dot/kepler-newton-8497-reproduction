from __future__ import annotations

import argparse
import json
from pathlib import Path

from kepler_newton_repro.k2_aggregate import verify_k2_aggregate

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify and replay one six-condition K2 aggregate bundle."
    )
    parser.add_argument("aggregate_dir", type=Path)
    parser.add_argument("run_dirs", nargs=6, type=Path)
    args = parser.parse_args()
    report = verify_k2_aggregate(
        args.aggregate_dir,
        run_dirs=tuple(path.absolute() for path in args.run_dirs),
        project_root=PROJECT_ROOT,
    )
    print(
        json.dumps(
            {
                "passed": report.passed,
                "checks_passed": report.checks_passed,
                "checks_failed": report.checks_failed,
                "failures": list(report.failures),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
