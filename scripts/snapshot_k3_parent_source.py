from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from kepler_newton_repro.k3_aggregate import load_verified_k3_source_snapshot
from kepler_newton_repro.k3_contract import load_k3_contract

RESULT_MARKER = "K3_PARENT_SNAPSHOT="


def _project_commit(project_root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify one K3 parent source under its own checkout authority."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--block-size", type=int, choices=(2, 100), required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--expected-project-commit", required=True)
    parser.add_argument("--prepared-dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    observed_commit = _project_commit(project_root)
    if observed_commit != args.expected_project_commit:
        raise RuntimeError(
            "parent snapshot project commit mismatch: "
            f"{observed_commit} != {args.expected_project_commit}"
        )
    config_path = project_root / "configs" / "k3_context.json"
    manifest_path = project_root / "references" / "upstream.json"
    contract = load_k3_contract(config_path)
    snapshot = load_verified_k3_source_snapshot(
        args.output_dir,
        run_config=contract.confirmatory_run(
            block_size=args.block_size,
            device="cuda",
        ),
        source_config_path=config_path,
        prepared_dataset_root=args.prepared_dataset_root,
        expected_dataset_aggregate_sha256=args.dataset_sha256,
        project_root=project_root,
        upstream_root=args.upstream_root,
        manifest_path=manifest_path,
    )
    report = {
        "mode": "authenticated-parent-snapshot",
        "passed": True,
        "project_commit": observed_commit,
        "supports_claim_verdict": False,
        "snapshot": {
            "output_dir": str(snapshot.output_dir.resolve()),
            "source_id": snapshot.source_id,
            "block_size": snapshot.block_size,
            "summary": snapshot.summary,
            "artifact_manifest_sha256": snapshot.artifact_manifest_sha256,
            "artifact_sha256": snapshot.artifact_sha256,
            "paper_r2_last": list(snapshot.paper_r2_last),
            "held_out_r2_last": list(snapshot.held_out_r2_last),
        },
    }
    print(RESULT_MARKER + json.dumps(report, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
