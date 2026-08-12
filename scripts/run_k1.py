from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kepler_newton_repro.k1 import K1ConfigError, load_k1_experiment_config
from kepler_newton_repro.k1_runner import K1RunError, execute_k1_run
from kepler_newton_repro.upstream import UpstreamError


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the pinned K1 sine-wave reproduction harness."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "k1_spatial_map.json",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "references" / "upstream.json",
    )
    parser.add_argument(
        "--upstream",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler",
    )
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "outputs" / "k1"
    )
    parser.add_argument("--mode", choices=("smoke", "confirmatory"), default="smoke")
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--num-trajectories", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--no-trackio", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        experiment = load_k1_experiment_config(args.config)
        if args.mode == "smoke":
            if args.vocab_size is not None or args.num_trajectories is not None:
                raise K1ConfigError(
                    "smoke mode uses the preregistered smoke values; grid overrides are forbidden"
                )
            config = experiment.smoke_run()
        else:
            if args.vocab_size is None or args.num_trajectories is None:
                raise K1ConfigError(
                    "confirmatory mode requires --vocab-size and --num-trajectories"
                )
            config = experiment.confirmatory_run(
                vocab_size=args.vocab_size,
                num_trajectories=args.num_trajectories,
                device=args.device,
            )

        result = execute_k1_run(
            config,
            project_root=PROJECT_ROOT,
            config_path=args.config,
            upstream_root=args.upstream,
            manifest_path=args.manifest,
            output_root=args.output_root,
            process_argv=(str(Path(sys.executable).resolve()), *sys.argv),
            enable_trackio=not args.no_trackio,
            overwrite=args.overwrite,
        )
    except (K1ConfigError, K1RunError, UpstreamError) as exc:
        print(f"K1 run refused: {exc}")
        return 2

    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "summary": str(result.summary_path),
                "artifacts": str(result.artifacts_path),
                "final_train_loss": result.final_train_loss,
                "final_test_loss": result.final_test_loss,
                "heldout_r2": result.probe.heldout_r2,
                "duration_seconds": result.duration_seconds,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
