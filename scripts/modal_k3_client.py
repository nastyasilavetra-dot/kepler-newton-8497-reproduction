from __future__ import annotations

import argparse
import json
import re

import modal

APP_NAME = "kepler-newton-k3-confirmatory"
ACTION_FUNCTIONS = {
    "aggregate": "run_aggregate",
    "aggregate-verify": "verify_aggregate",
    "context": "context_preflight",
    "cuda": "cuda_preflight",
    "profile": "profile_runtime",
    "run": "run_confirmatory",
    "sensitivity-run": "run_confirmatory",
    "sensitivity-final": "run_sensitivity_final",
    "sensitivity-final-verify": "verify_sensitivity_final",
    "sensitivity-parent": "sensitivity_parent_preflight",
    "sensitivity-stage1": "run_sensitivity_stage1",
    "sensitivity-verify": "verify_persisted",
    "diagnostics": "run_sensitivity_diagnostics",
    "verify": "verify_persisted",
}
BLOCK_SIZES = (1, 2, 5, 10, 20, 50, 100)
SENSITIVITY_BLOCK_SIZES = (2, 100)
SENSITIVITY_SEEDS = (1, 2, 3, 4, 5)
RUN_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Invoke the authoritative deployed K3 Modal executor."
    )
    parser.add_argument("--action", required=True)
    parser.add_argument("--block-size", type=int, default=100)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-id", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    action = args.action
    block_size = args.block_size
    seed = args.seed
    run_id = args.run_id
    if action not in ACTION_FUNCTIONS:
        raise ValueError(
            f"action must be one of {tuple(ACTION_FUNCTIONS)}"
        )
    if action in {"sensitivity-run", "sensitivity-verify"}:
        if block_size not in SENSITIVITY_BLOCK_SIZES:
            raise ValueError(
                f"sensitivity block size must be one of {SENSITIVITY_BLOCK_SIZES}"
            )
        if seed not in SENSITIVITY_SEEDS:
            raise ValueError(f"sensitivity seed must be one of {SENSITIVITY_SEEDS}")
    elif seed is not None:
        raise ValueError("--seed is authorized only for sensitivity actions")
    elif block_size not in BLOCK_SIZES:
        raise ValueError(f"block size must be one of {BLOCK_SIZES}, not {block_size}")
    if action == "profile" and block_size != 100:
        raise ValueError("profile action is fixed to block size 100")
    if RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ValueError(f"invalid run id: {run_id!r}")

    function_name = ACTION_FUNCTIONS[action]
    function = modal.Function.from_name(APP_NAME, function_name)
    if action in {
        "aggregate",
        "aggregate-verify",
        "context",
        "cuda",
        "diagnostics",
        "profile",
        "sensitivity-final",
        "sensitivity-final-verify",
        "sensitivity-parent",
        "sensitivity-stage1",
    }:
        result = function.remote(run_id)
    elif action in {"sensitivity-run", "sensitivity-verify"}:
        result = function.remote(block_size, run_id, seed)
    else:
        result = function.remote(block_size, run_id)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
