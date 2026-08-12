#!/usr/bin/env python3
"""Bootstrap and verify the pinned Newton–Kepler upstream checkout."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from kepler_newton_repro.upstream import UpstreamError, bootstrap_upstream, load_manifest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
DEFAULT_DESTINATION = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap and verify the exact pinned Newton–Kepler checkout."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = bootstrap_upstream(load_manifest(args.manifest), args.destination)
    except UpstreamError as exc:
        print(f"upstream verification failed: {exc}", file=sys.stderr)
        return 1

    print(f"verified upstream checkout: {report.destination}")
    print(f"commit: {report.commit}")
    print(f"files: {report.tracked_file_count} tracked files")
    print(f"size: {report.total_size_bytes} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
