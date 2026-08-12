from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kepler_newton_repro.k2 import K2ConfigError, load_k2_experiment_config
from kepler_newton_repro.k2_runner import execute_k2_run

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "k2_noise.json"
DEFAULT_UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"
DEFAULT_MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "k2"


def _noise_tag(noise_scale: float) -> str:
    return format(noise_scale, "g").replace(".", "p")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one authenticated K2 noisy-context experiment."
    )
    parser.add_argument(
        "--run-kind", choices=("smoke", "confirmatory"), default="smoke"
    )
    parser.add_argument("--noise-scale", type=float)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--trackio",
        action="store_true",
        help="Opt in to local-only Trackio logging; remote-target env is refused.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        experiment = load_k2_experiment_config(args.config.resolve())
        if args.run_kind == "smoke":
            if args.noise_scale is not None:
                parser.error("--noise-scale is fixed by the smoke config")
            run_config = experiment.smoke_run()
        else:
            if args.noise_scale is None:
                parser.error("confirmatory runs require --noise-scale")
            run_config = experiment.confirmatory_run(
                noise_scale=args.noise_scale,
                device="cuda",
            )
        run_id = (
            f"k2-{run_config.run_kind}-sigma-{_noise_tag(run_config.noise_scale)}-"
            f"{run_config.source_config_sha256[:12]}"
        )
        result = execute_k2_run(
            config=run_config,
            upstream_root=args.upstream.resolve(),
            # Preserve the final path component so the authenticated loader can
            # reject a manifest symlink rather than receiving its resolved target.
            manifest_path=args.manifest.absolute(),
            output_dir=args.output_root.resolve() / run_id,
            project_root=PROJECT_ROOT,
            enable_trackio=args.trackio,
        )
    except (K2ConfigError, FileExistsError, RuntimeError, OSError) as exc:
        print(f"K2 run refused: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "output_dir": str(result.output_dir),
                "config": str(result.config_path),
                "summary": str(result.summary_path),
                "evidence": str(result.evidence_path),
                "checkpoint": str(result.checkpoint_path),
                "diagnostic": str(result.diagnostic_path),
                "manifest": str(result.manifest_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
