from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kepler_newton_repro.k4_runner import K4RunError, execute_k4_run


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recompute K4 spatial probes from the authenticated Vafa checkpoint."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "k4_vafa.json",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "checkpoints" / "vafa" / "next_token.zip",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / ".cache"
        / "checkpoints"
        / "vafa"
        / "extracted"
        / "next_token"
        / "ckpt.pt",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "k4",
    )
    parser.add_argument("--determinism-repeats", type=int, default=2)
    parser.add_argument("--no-trackio", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        result = execute_k4_run(
            project_root=PROJECT_ROOT,
            config_path=args.config,
            archive_path=args.archive,
            checkpoint_path=args.checkpoint,
            output_root=args.output_root,
            process_argv=(str(Path(sys.executable).resolve()), *sys.argv),
            enable_trackio=not args.no_trackio,
            determinism_repeats=args.determinism_repeats,
        )
    except (K4RunError, OSError, KeyError, ValueError) as exc:
        print(f"K4 run refused: {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "output_dir": str(result.output_dir),
                "summary": str(result.summary_path),
                "predictions": str(result.predictions_path),
                "figure": str(result.figure_path),
                "artifacts": str(result.artifacts_path),
                "duration_seconds": result.duration_seconds,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
