from __future__ import annotations

import argparse
import json
from pathlib import Path

from kepler_newton_repro.k2_verify import verify_k2_run


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify one completed K2 run bundle.")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    report = verify_k2_run(args.output_dir)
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
