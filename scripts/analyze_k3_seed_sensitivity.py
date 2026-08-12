from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression

from kepler_newton_repro.k3_contract import load_k3_sensitivity_contract
from kepler_newton_repro.k3_sensitivity_analysis import (
    CLAIM_TARGETS,
    FAMILY_TARGETS,
    bootstrap_held_out_family_scores,
    compute_fixed_layer_diagnostics,
)
from kepler_newton_repro.k3_verify import _json_object, _read_k3_bundle_files

CONFIG_SHA256 = "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d"
PROTOCOL_SHA256 = "5d08b386060255ddb3515daa9820a0bc41d3550e9e769599bb227b38bd3c86dc"
BOOTSTRAP_MASTER_SEED = 8497
BOOTSTRAP_RESAMPLES = 5000
CONFIDENCE_LEVEL = 0.95


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_verified_bundle(
    bundle: Path,
    *,
    block_size: int,
    expected_artifact_sha256: dict[str, str],
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, str]]:
    files = _read_k3_bundle_files(bundle)
    manifest = _json_object(files["artifacts.json"], "parent artifact manifest")
    if type(manifest) is not dict or set(manifest) != {"files", "schema_version"}:
        raise ValueError("malformed parent artifact manifest")
    if manifest["schema_version"] != 1 or type(manifest["files"]) is not dict:
        raise ValueError("malformed parent artifact manifest")
    expected_members = set(files) - {"artifacts.json"}
    if set(manifest["files"]) != expected_members:
        raise ValueError("parent artifact manifest membership is not exact")
    hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in files.items()
    }
    for name, record in manifest["files"].items():
        if type(name) is not str or type(record) is not dict:
            raise ValueError("malformed artifact file record")
        if set(record) != {"bytes", "sha256"}:
            raise ValueError(f"invalid manifested artifact: {name}")
        if len(files[name]) != record["bytes"] or hashes[name] != record["sha256"]:
            raise ValueError(f"artifact hash/size mismatch: {name}")
    if hashes != expected_artifact_sha256:
        raise ValueError(f"parent endpoint artifact hash map mismatch for B={block_size}")

    summary = _json_object(files["summary.json"], "parent endpoint summary")
    if summary.get("block_size") != block_size or summary.get("run_kind") != "confirmatory":
        raise ValueError(f"parent endpoint semantic identity mismatch for B={block_size}")
    with np.load(io.BytesIO(files["evidence.npz"]), allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    return arrays, summary, hashes


def _family_means(scores: np.ndarray) -> np.ndarray:
    split = len(FAMILY_TARGETS[0])
    return np.asarray([scores[:split].mean(), scores[split:].mean()], dtype=np.float64)


def _fit_policy(
    arrays: dict[str, np.ndarray], *, layer_indices: tuple[int, ...]
) -> dict[str, np.ndarray]:
    labels = tuple(str(item) for item in arrays["target_labels"].tolist())
    if len(layer_indices) != len(CLAIM_TARGETS):
        raise ValueError("policy must provide one layer index per claim target")
    paper: list[float] = []
    held: list[float] = []
    truths: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for target, layer_index in zip(CLAIM_TARGETS, layer_indices, strict=True):
        target_index = labels.index(target)
        train_x = np.asarray(
            arrays[f"final_train_activation_{layer_index:02d}"][:, -1, :]
        )
        test_x = np.asarray(
            arrays[f"final_test_activation_{layer_index:02d}"][:, -1, :]
        )
        train_y = np.asarray(
            arrays[f"final_train_target_{target_index:02d}"][:, -1],
            dtype=np.float64,
        )
        test_y = np.asarray(
            arrays[f"final_test_target_{target_index:02d}"][:, -1],
            dtype=np.float64,
        )
        probe = LinearRegression().fit(train_x, train_y)
        paper.append(float(probe.score(train_x, train_y)))
        held.append(float(probe.score(test_x, test_y)))
        truths.append(test_y)
        predictions.append(np.asarray(probe.predict(test_x), dtype=np.float64))
    return {
        "paper": np.asarray(paper, dtype=np.float64),
        "held_out": np.asarray(held, dtype=np.float64),
        "true": np.column_stack(truths),
        "predicted": np.column_stack(predictions),
    }


def _claim_layer_indices(arrays: dict[str, np.ndarray], key: str) -> tuple[int, ...]:
    labels = tuple(str(item) for item in arrays["target_labels"].tolist())
    all_indices = np.asarray(arrays[key], dtype=np.int64)
    return tuple(int(all_indices[labels.index(target)]) for target in CLAIM_TARGETS)


def _claim_stored_scores(arrays: dict[str, np.ndarray], key: str) -> np.ndarray:
    labels = tuple(str(item) for item in arrays["target_labels"].tolist())
    all_scores = np.asarray(arrays[key], dtype=np.float64)
    return np.asarray([all_scores[labels.index(target)] for target in CLAIM_TARGETS])


def _compact_bootstrap(result: dict[str, object]) -> tuple[dict[str, object], np.ndarray]:
    samples = np.asarray(result.pop("samples"), dtype=np.float64)
    return result, samples


def analyze(evidence_root: Path, project_root: Path) -> dict[str, object]:
    config_path = project_root / "configs" / "k3_seed_sensitivity.json"
    protocol_path = project_root / "references" / "K3_SENSITIVITY_PROTOCOL.md"
    if _sha256(config_path) != CONFIG_SHA256:
        raise ValueError("K3-S config hash mismatch")
    if _sha256(protocol_path) != PROTOCOL_SHA256:
        raise ValueError("K3-S protocol hash mismatch")
    contract = load_k3_sensitivity_contract(config_path)
    parent_artifacts = dict(contract.parent_endpoint_artifact_sha256)

    endpoint: dict[int, dict[str, object]] = {}
    policy_data: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for block_size in (2, 100):
        bundle = evidence_root / f"k3-b{block_size}"
        arrays, summary, hashes = _load_verified_bundle(
            bundle,
            block_size=block_size,
            expected_artifact_sha256=dict(parent_artifacts[block_size]),
        )
        layer_labels = tuple(str(item) for item in arrays["layer_labels"].tolist())
        fixed_layer_index = layer_labels.index("after_ln_f")
        fixed_indices = (fixed_layer_index,) * len(CLAIM_TARGETS)
        paper_indices = _claim_layer_indices(
            arrays, "summary_paper_selected_layer_index"
        )
        held_indices = _claim_layer_indices(
            arrays, "summary_held_out_selected_layer_index"
        )
        fixed = _fit_policy(arrays, layer_indices=fixed_indices)
        paper_selected = _fit_policy(arrays, layer_indices=paper_indices)
        held_selected = _fit_policy(arrays, layer_indices=held_indices)
        stored_paper = _claim_stored_scores(arrays, "summary_paper_r2_last")
        stored_held = _claim_stored_scores(arrays, "summary_held_out_r2_last")
        paper_difference = float(
            np.max(np.abs(paper_selected["paper"] - stored_paper))
        )
        if paper_difference > 1e-12:
            raise ValueError(
                "paper-style selected-layer recomputation mismatch "
                f"at B={block_size}: max_abs_difference={paper_difference:.17g}"
            )
        held_difference = float(
            np.max(np.abs(held_selected["held_out"] - stored_held))
        )
        if held_difference > 1e-12:
            raise ValueError(
                "held-out selected-layer recomputation mismatch "
                f"at B={block_size}: max_abs_difference={held_difference:.17g}"
            )
        fixed_public = compute_fixed_layer_diagnostics(arrays, layer_label="after_ln_f")
        if not np.allclose(
            fixed["held_out"],
            np.asarray(fixed_public["held_out_r2_last"]),
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(f"fixed-layer implementation disagreement at B={block_size}")

        endpoint[block_size] = {
            "source_bundle": str(bundle.resolve()),
            "artifact_sha256": hashes,
            "paper_selected": {
                "layer_indices": list(paper_indices),
                "target_r2_last": paper_selected["paper"].tolist(),
                "family_mean_r2_last": _family_means(paper_selected["paper"]).tolist(),
            },
            "held_out_selected": {
                "layer_indices": list(held_indices),
                "target_r2_last": held_selected["held_out"].tolist(),
                "family_mean_r2_last": _family_means(held_selected["held_out"]).tolist(),
            },
            "fixed_after_ln_f": fixed_public,
            "test_rows": len(arrays["final_test_orbital_identities"]),
            "unique_test_orbital_identities": len(
                np.unique(arrays["final_test_orbital_identities"])
            ),
            "parent_summary_family_means": summary["metrics"]["paper_style"][
                "family_mean_r2_last"
            ],
        }
        policy_data[block_size] = {
            "held_out_selected": held_selected,
            "fixed_after_ln_f": fixed,
            "identities": {
                "value": np.asarray(
                    arrays["final_test_orbital_identities"], dtype=np.int64
                )
            },
        }

    seed_sequence = np.random.SeedSequence(BOOTSTRAP_MASTER_SEED)
    child_seeds = [int(child.generate_state(1, dtype=np.uint32)[0]) for child in seed_sequence.spawn(4)]
    bootstrap: dict[str, dict[str, object]] = {}
    seed_index = 0
    for policy in ("held_out_selected", "fixed_after_ln_f"):
        compact_by_block: dict[int, dict[str, object]] = {}
        samples_by_block: dict[int, np.ndarray] = {}
        for block_size in (2, 100):
            data = policy_data[block_size][policy]
            identities = policy_data[block_size]["identities"]["value"]
            full = bootstrap_held_out_family_scores(
                data["true"],
                data["predicted"],
                identities,
                resamples=BOOTSTRAP_RESAMPLES,
                seed=child_seeds[seed_index],
                confidence_level=CONFIDENCE_LEVEL,
            )
            seed_index += 1
            compact, samples = _compact_bootstrap(full)
            compact_by_block[block_size] = compact
            samples_by_block[block_size] = samples
        newton_gap = samples_by_block[2][:, 0] - samples_by_block[100][:, 0]
        kepler_gap = samples_by_block[100][:, 1] - samples_by_block[2][:, 1]
        alpha = (1.0 - CONFIDENCE_LEVEL) / 2.0
        bootstrap[policy] = {
            "endpoints": {str(block): value for block, value in compact_by_block.items()},
            "directional_gap": {
                "newtonian_b2_minus_b100": {
                    "observed": float(
                        compact_by_block[2]["observed_family_mean_r2_last"][0]
                        - compact_by_block[100]["observed_family_mean_r2_last"][0]
                    ),
                    "lower": float(np.quantile(newton_gap, alpha)),
                    "upper": float(np.quantile(newton_gap, 1.0 - alpha)),
                },
                "keplerian_b100_minus_b2": {
                    "observed": float(
                        compact_by_block[100]["observed_family_mean_r2_last"][1]
                        - compact_by_block[2]["observed_family_mean_r2_last"][1]
                    ),
                    "lower": float(np.quantile(kepler_gap, alpha)),
                    "upper": float(np.quantile(kepler_gap, 1.0 - alpha)),
                },
            },
        }

    script_path = Path(__file__).resolve()
    return {
        "schema_version": 1,
        "analysis_id": "K3-S-local",
        "supports_claim_verdict": False,
        "scope": "conditional probe-measurement uncertainty, not training-seed uncertainty",
        "authority": {
            "config_sha256": CONFIG_SHA256,
            "protocol_sha256": PROTOCOL_SHA256,
            "script_sha256": _sha256(script_path),
        },
        "bootstrap": {
            "master_seed": BOOTSTRAP_MASTER_SEED,
            "child_seeds": child_seeds,
            "resamples": BOOTSTRAP_RESAMPLES,
            "confidence_level": CONFIDENCE_LEVEL,
            "unit": "orbital_identity",
            "endpoint_pairing": "independent",
            "policies": bootstrap,
        },
        "endpoints": {str(block): value for block, value in endpoint.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    result = analyze(args.evidence_root.resolve(), args.project_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output.resolve()), "sha256": _sha256(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
