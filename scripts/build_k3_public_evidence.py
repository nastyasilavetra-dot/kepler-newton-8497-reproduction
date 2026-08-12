"""Build a compact, deterministic public evidence bundle for final K3 reporting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import shutil
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

EXPECTED_SENSITIVITY_CONFIG_SHA256 = (
    "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d"
)
EXPECTED_ORIGINAL_AGGREGATE_SHA256 = (
    "e1b0de1115a2548983cede9cb32fa1fe62c7ce46c05d6f5c7b42913d2d427eac"
)
EXPECTED_FINAL_LEDGER_SHA256 = (
    "479ce0bcca118887b74a368cb5981cf58a5dc0fa4641c5d3891ac153f36b72bd"
)
EXPECTED_FINAL_PRODUCER_RECEIPT_SHA256 = (
    "481b1ada47ff60a1fd303b4ee017b0ece6ed5abf082f77c4f3955a1e586a72d8"
)
EXPECTED_FINAL_VERIFIER_RECEIPT_SHA256 = (
    "d8cc596002f79741032e0a1f1ac0b3fdaa500f13f6bc565e599a6bcadb033d84"
)
EXPECTED_POINT_RECEIPT_MANIFEST_SHA256 = (
    "cc20993be4c36637cda0b9f1631eb9bfc4c0b7a43f9b741127f3c2647e5476ac"
)
EXPECTED_POINT_RECEIPT_SHA256 = {
    "producer-s1-b100.json": "beea137d6187b1602f3689ea6837b7eca08e671c3f1686eb60be3881bacaf755",
    "producer-s1-b2.json": "3fea0dec572629f263154810dc5c4dd26a665913bf616e8e1a10032305a7ffdb",
    "producer-s2-b100.json": "d87c47973725b99b803de6e2ee6f563217ad974e739636ac8c7c80f2caf4660e",
    "producer-s2-b2.json": "4db323c5745d3c55251a48bdbeb14babaf87f3bdd7d4acc48de3a2e9d10fff91",
    "producer-s3-b100.json": "7af392ecde6ab8c7ba353c4c78bbfda6fd7d384e781fb10d49270771d0e29c28",
    "producer-s3-b2.json": "401164ca0ac12646a07b6b4dc9e9e117e91d9df4821550339b49f23a3bcb6361",
    "producer-s4-b100.json": "a8f9ccb518597d65b8f0ea8cf05795c7be7be0ac1638bdf2f8bfb5518c2141f8",
    "producer-s4-b2.json": "079fd363e8fc553f6ae1c957c21bbdba42dee8ee2449843f2c116df8afee6fea",
    "producer-s5-b100.json": "062e93b3c8f1224c8811fee5dd73b9d86750a6efe121075b37c657b586315402",
    "producer-s5-b2.json": "337423a6b3e9d9e13eed13ce44781b7efbe119be0aaeade1af34824e5a1d992c",
    "verifier-s1-b100.json": "f38bdec22984d15efb51558a6e319f7d18cd37470e04a8e3b4554e20ccb0f764",
    "verifier-s1-b2.json": "e0c62c148c3f40ca265078a68ff605213eb1d01f437627665d66c043fde0fc2e",
    "verifier-s2-b100.json": "4af92def515e7922f5705547c8091d4606a1a51aae0d8f973c0e6ff6110be4cd",
    "verifier-s2-b2.json": "08047f924d69f24642acbfb95f5b246f8f342647c46241eb5676e487950fc9bd",
    "verifier-s3-b100.json": "afd2518223501893db107f2ea19cbd0e177445acebfbc0069713668ac0c83d2c",
    "verifier-s3-b2.json": "76e23b0f3e093c65808029cdd57446a5c41f20d59ad98d1d1131f63b2358d3c3",
    "verifier-s4-b100.json": "3cd2930b702192f55871c2689bc4280d36b92561c1cbaf2455259c35bb243856",
    "verifier-s4-b2.json": "88cf19b4910bec032cede589a6d79a325d0f447868b8b3d51c28fa412bf0d5dd",
    "verifier-s5-b100.json": "8ed3a64e31610611f47331bddfb341cdadcd8b18a87deeac0f589d3c34a0db1f",
    "verifier-s5-b2.json": "a73ec4c79b1c94a1245b5750e8641efd2c12dc0f7b28d36c752c6328ed2e66f6",
}
EXPECTED_SENSITIVITY_REPORT_SHA256 = (
    "d9eebb677b47196d4fe822c8d988bbae2a330601e3c1dd66c1c60f570442bbb0"
)
EXPECTED_PROTOCOL_DOCUMENT_SHA256 = (
    "630b438b86174797a0bf506ce2be3a9797b50ded56c1ebf48205707a5c0bbe7b"
)
EXPECTED_DECISION_CONTRACT_SHA256 = (
    "5d08b386060255ddb3515daa9820a0bc41d3550e9e769599bb227b38bd3c86dc"
)
EXPECTED_SEEDS = [1, 2, 3, 4, 5]
EXPECTED_BLOCK_SIZES = [1, 2, 5, 10, 20, 50, 100]
EXPECTED_ENDPOINT_BLOCK_SIZES = [2, 100]
EXPECTED_DECISION_RULE = {
    "absence_threshold": 0.5,
    "aggregate_required_for_verdict": True,
    "high_threshold": 0.9,
    "keplerian_endpoint": 100,
    "minimum_crossover_gap": 0.2,
    "newtonian_endpoint": 2,
}
EXPECTED_CLASSIFICATION = "consistent_non_support"
EXPECTED_FINAL_REPORT_FILES = (
    "k3_final_report.json",
    "k3_seed_sensitivity.csv",
    "k3_crossover.png",
)
ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


class PublicEvidenceError(RuntimeError):
    """Raised when authenticated evidence does not satisfy the public contract."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-aggregate", type=Path, required=True)
    parser.add_argument("--sensitivity-report", type=Path, required=True)
    parser.add_argument("--final-ledger", type=Path, required=True)
    parser.add_argument("--sensitivity-config", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--producer-receipt", type=Path, required=True)
    parser.add_argument("--verifier-receipt", type=Path, required=True)
    parser.add_argument("--receipts-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise PublicEvidenceError(f"cannot read evidence file {path}: {exc}") from exc


def _json_object_bytes(payload: bytes, source: Path) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PublicEvidenceError(f"cannot read JSON object {source}: {exc}") from exc
    if type(value) is not dict:
        raise PublicEvidenceError(f"expected a JSON object in {source}")
    return value


def _json_object(path: Path) -> dict[str, Any]:
    return _json_object_bytes(_read_bytes(path), path)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PublicEvidenceError(message)


def _canonical_json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _validate_inputs(args: argparse.Namespace) -> dict[str, Any]:
    paths = (
        args.original_aggregate,
        args.sensitivity_report,
        args.final_ledger,
        args.sensitivity_config,
        args.protocol,
        args.producer_receipt,
        args.verifier_receipt,
    )
    for path in paths:
        _require(path.is_file(), f"required evidence file does not exist: {path}")
    _require(
        args.receipts_dir.is_dir(), "sensitivity receipts directory does not exist"
    )

    snapshots = {path: _read_bytes(path) for path in paths}
    original = _json_object_bytes(
        snapshots[args.original_aggregate], args.original_aggregate
    )
    sensitivity = _json_object_bytes(
        snapshots[args.sensitivity_report], args.sensitivity_report
    )
    ledger = _json_object_bytes(snapshots[args.final_ledger], args.final_ledger)
    config = _json_object_bytes(
        snapshots[args.sensitivity_config], args.sensitivity_config
    )
    producer_receipt = _json_object_bytes(
        snapshots[args.producer_receipt], args.producer_receipt
    )
    verifier_receipt = _json_object_bytes(
        snapshots[args.verifier_receipt], args.verifier_receipt
    )

    _require(
        _sha256_bytes(snapshots[args.original_aggregate])
        == EXPECTED_ORIGINAL_AGGREGATE_SHA256,
        "original aggregate SHA-256 mismatch",
    )
    _require(
        _sha256_bytes(snapshots[args.final_ledger]) == EXPECTED_FINAL_LEDGER_SHA256,
        "final ledger SHA-256 mismatch",
    )
    _require(
        _sha256_bytes(snapshots[args.producer_receipt])
        == EXPECTED_FINAL_PRODUCER_RECEIPT_SHA256,
        "producer receipt SHA-256 mismatch",
    )
    _require(
        _sha256_bytes(snapshots[args.verifier_receipt])
        == EXPECTED_FINAL_VERIFIER_RECEIPT_SHA256,
        "verifier receipt SHA-256 mismatch",
    )
    _require(
        _sha256_bytes(snapshots[args.sensitivity_config])
        == EXPECTED_SENSITIVITY_CONFIG_SHA256,
        "sensitivity config SHA-256 mismatch",
    )
    _require(
        _sha256_bytes(snapshots[args.sensitivity_report])
        == EXPECTED_SENSITIVITY_REPORT_SHA256,
        "sensitivity report SHA-256 mismatch",
    )
    _require(
        _sha256_bytes(snapshots[args.protocol]) == EXPECTED_PROTOCOL_DOCUMENT_SHA256,
        "protocol document SHA-256 mismatch",
    )
    _require(
        sensitivity.get("protocol_sha256") == EXPECTED_DECISION_CONTRACT_SHA256,
        "decision-contract identifier mismatch",
    )
    _require(
        sensitivity.get("config_sha256") == EXPECTED_SENSITIVITY_CONFIG_SHA256,
        "report/config hash link mismatch",
    )
    _require(original.get("primary_verdict") == "inconclusive", "K3 verdict drift")
    _require(
        original.get("display_conclusion") == "inconclusive",
        "K3 display conclusion drift",
    )
    _require(original.get("block_sizes") == EXPECTED_BLOCK_SIZES, "K3 block grid drift")
    _require(
        ledger.get("artifact_sha256", {}).get("summary.json")
        == _sha256_bytes(snapshots[args.original_aggregate]),
        "original aggregate does not match final evidence ledger",
    )
    _require(ledger.get("passed") is True, "original K3 final ledger did not pass")
    _require(
        ledger.get("decision_rule") == EXPECTED_DECISION_RULE, "decision rule drift"
    )
    _require(
        ledger.get("primary_verdict") == "inconclusive",
        "original K3 ledger verdict drift",
    )
    _require(
        sensitivity.get("classification") == EXPECTED_CLASSIFICATION,
        "sensitivity classification drift",
    )
    _require(sensitivity.get("support_count") == 0, "support count drift")
    _require(sensitivity.get("refutation_count") == 0, "refutation count drift")
    _require(sensitivity.get("inconclusive_count") == 5, "inconclusive count drift")
    _require(sensitivity.get("stage1_outcome") == "pass", "repeatability gate failed")
    _require(
        sensitivity.get("repeatability", {}).get("passed") is True,
        "repeatability failed",
    )
    _require(
        [row.get("seed") for row in sensitivity.get("seeds", [])] == EXPECTED_SEEDS,
        "sensitivity seed set/order drift",
    )
    _require(
        all(row.get("verdict") == "inconclusive" for row in sensitivity["seeds"]),
        "a per-seed K3 verdict is no longer inconclusive",
    )
    _require(
        config.get("sensitivity", {}).get("block_size")
        == EXPECTED_ENDPOINT_BLOCK_SIZES,
        "sensitivity endpoint set drift",
    )
    _require(
        config.get("sensitivity", {}).get("seed") == EXPECTED_SEEDS,
        "sensitivity config seed set drift",
    )
    _require(producer_receipt.get("passed") is True, "final producer receipt failed")
    _require(verifier_receipt.get("passed") is True, "final verifier receipt failed")
    _require(
        producer_receipt.get("sensitivity_report_sha256")
        == EXPECTED_SENSITIVITY_REPORT_SHA256,
        "producer receipt/report link mismatch",
    )
    _require(
        verifier_receipt.get("sensitivity_report_sha256")
        == EXPECTED_SENSITIVITY_REPORT_SHA256,
        "verifier receipt/report link mismatch",
    )
    _require(
        verifier_receipt.get("producer_receipt_sha256")
        == _sha256_bytes(snapshots[args.producer_receipt]),
        "verifier/producer receipt link mismatch",
    )

    point_receipt_snapshots: dict[str, bytes] = {}
    point_receipt_sha256: dict[str, str] = {}
    for name in sorted(EXPECTED_POINT_RECEIPT_SHA256):
        path = args.receipts_dir / name
        _require(path.is_file(), f"required point receipt does not exist: {path}")
        payload = _read_bytes(path)
        point_receipt_snapshots[name] = payload
        point_receipt_sha256[name] = _sha256_bytes(payload)
    _require(
        _sha256_bytes(_canonical_json_bytes(point_receipt_sha256))
        == EXPECTED_POINT_RECEIPT_MANIFEST_SHA256,
        "point receipt manifest SHA-256 mismatch",
    )
    _require(
        point_receipt_sha256 == EXPECTED_POINT_RECEIPT_SHA256,
        "point receipt SHA-256 mismatch",
    )

    receipt_summary: list[dict[str, Any]] = []
    for seed in EXPECTED_SEEDS:
        for block_size in EXPECTED_ENDPOINT_BLOCK_SIZES:
            producer_name = f"producer-s{seed}-b{block_size}.json"
            verifier_name = f"verifier-s{seed}-b{block_size}.json"
            producer_path = args.receipts_dir / producer_name
            verifier_path = args.receipts_dir / verifier_name
            producer = _json_object_bytes(
                point_receipt_snapshots[producer_name], producer_path
            )
            verifier = _json_object_bytes(
                point_receipt_snapshots[verifier_name], verifier_path
            )
            for mode, receipt in (("producer", producer), ("fresh-verifier", verifier)):
                _require(
                    receipt.get("passed") is True,
                    f"{mode} failed for s{seed}/b{block_size}",
                )
                _require(
                    receipt.get("checks_passed") == 8,
                    f"check count drift for {mode} s{seed}/b{block_size}",
                )
                _require(
                    receipt.get("checks_failed") == 0,
                    f"failed checks for {mode} s{seed}/b{block_size}",
                )
                _require(
                    receipt.get("seed") == seed, f"seed mismatch in {mode} receipt"
                )
                _require(
                    receipt.get("block_size") == block_size,
                    f"block mismatch in {mode} receipt",
                )
                _require(
                    receipt.get("mode") == mode, f"mode mismatch in {mode} receipt"
                )
            _require(
                producer.get("artifact_sha256") == verifier.get("artifact_sha256"),
                f"producer/verifier artifact disagreement for s{seed}/b{block_size}",
            )
            if seed == 1:
                report_artifacts = sensitivity["source_artifact_sha256"]["repeat"][
                    str(block_size)
                ]
            else:
                report_artifacts = sensitivity["additional_source_artifact_sha256"][
                    str(seed)
                ][str(block_size)]
            _require(
                producer.get("artifact_sha256") == report_artifacts,
                f"receipt/report artifact disagreement for s{seed}/b{block_size}",
            )
            receipt_summary.append(
                {
                    "seed": seed,
                    "block_size": block_size,
                    "producer_checks_passed": producer["checks_passed"],
                    "fresh_verifier_checks_passed": verifier["checks_passed"],
                    "artifact_sha256": producer["artifact_sha256"],
                }
            )

    return {
        "original": original,
        "sensitivity": sensitivity,
        "ledger": ledger,
        "config": config,
        "producer_receipt": producer_receipt,
        "verifier_receipt": verifier_receipt,
        "receipt_summary": receipt_summary,
        "snapshots": snapshots,
    }


def _public_report(
    args: argparse.Namespace, evidence: dict[str, Any]
) -> dict[str, Any]:
    original = evidence["original"]
    sensitivity = evidence["sensitivity"]
    ledger = evidence["ledger"]
    paper_style = original["schemes"]["paper_style"]
    held_out = original["schemes"]["held_out"]
    decision_rule = ledger["decision_rule"]
    snapshots = evidence["snapshots"]
    seed_results = [
        {
            "seed": row["seed"],
            "verdict": row["verdict"],
            "N2": row["N2"],
            "N100": row["N100"],
            "K2": row["K2"],
            "K100": row["K100"],
            "newtonian_gap_N2_minus_N100": row["newtonian_gap"],
            "keplerian_gap_K100_minus_K2": row["keplerian_gap"],
        }
        for row in sensitivity["seeds"]
    ]
    return {
        "schema_version": 1,
        "claim_id": "K3",
        "title": "Context length: Newtonian versus Keplerian representation",
        "verdict": {
            "primary_k3_verdict": "inconclusive",
            "classification": EXPECTED_CLASSIFICATION,
            "support_count": 0,
            "refutation_count": 0,
            "inconclusive_count": 5,
            "seed_sensitive": False,
        },
        "interpretation": (
            "All five seeds move in the claimed direction, but neither directional "
            "endpoint gap reaches the preregistered 0.20 materiality threshold. "
            "The result is consistent non-support: suggestive, neither supported nor refuted."
        ),
        "decision_rule": {
            "high_threshold": decision_rule["high_threshold"],
            "absence_threshold": decision_rule["absence_threshold"],
            "minimum_crossover_gap": decision_rule["minimum_crossover_gap"],
            "newtonian_endpoint": decision_rule["newtonian_endpoint"],
            "keplerian_endpoint": decision_rule["keplerian_endpoint"],
        },
        "seeds": EXPECTED_SEEDS,
        "seed_results": seed_results,
        "sensitivity_ranges": sensitivity["statistics"],
        "seed_one_full_curve": {
            "block_sizes": original["block_sizes"],
            "paper_style": {
                "newtonian": paper_style["curves"]["newtonian"],
                "keplerian": paper_style["curves"]["keplerian"],
                "endpoint_scores": paper_style["endpoint_scores"],
                "signed_endpoint_gaps": paper_style["signed_endpoint_gaps"],
                "directional_result": paper_style["directional_result"],
            },
            "held_out_secondary": {
                "newtonian": held_out["curves"]["newtonian"],
                "keplerian": held_out["curves"]["keplerian"],
                "endpoint_scores": held_out["endpoint_scores"],
                "signed_endpoint_gaps": held_out["signed_endpoint_gaps"],
                "directional_result": held_out["directional_result"],
            },
        },
        "repeatability": {
            "stage1_outcome": sensitivity["stage1_outcome"],
            "passed": sensitivity["repeatability"]["passed"],
            "paper_style_family_absolute_differences": sensitivity["repeatability"][
                "family_absolute_differences"
            ],
            "paper_style_gap_absolute_differences": sensitivity["repeatability"][
                "gap_absolute_differences"
            ],
            "checkpoint_byte_identity_required": False,
        },
        "verification": {
            "original_seven_source_aggregate": ledger["verification_checks"],
            "sensitivity_training_points": 10,
            "sensitivity_producer_checks_per_point": 8,
            "sensitivity_fresh_verifier_checks_per_point": 8,
            "sensitivity_receipts": evidence["receipt_summary"],
            "final_report_fresh_cpu_processes": 2,
            "final_report_byte_identity": True,
        },
        "provenance": {
            "original_run_id": ledger["run_id"],
            "original_project_commit": ledger["project_commit"],
            "sensitivity_run_id": evidence["producer_receipt"]["run_id"],
            "sensitivity_project_commit": evidence["producer_receipt"][
                "project_commit"
            ],
            "selector_repair_commit": evidence["producer_receipt"][
                "recovery_executor_commit"
            ],
            "dataset_aggregate_sha256": ledger["dataset_aggregate_sha256"],
        },
        "hashes": {
            "original_aggregate_sha256": _sha256_bytes(
                snapshots[args.original_aggregate]
            ),
            "final_evidence_ledger_sha256": _sha256_bytes(snapshots[args.final_ledger]),
            "sensitivity_config_sha256": _sha256_bytes(
                snapshots[args.sensitivity_config]
            ),
            "sensitivity_report_sha256": _sha256_bytes(
                snapshots[args.sensitivity_report]
            ),
            "protocol_document_sha256": _sha256_bytes(snapshots[args.protocol]),
            "decision_contract_identifier_sha256": sensitivity["protocol_sha256"],
            "final_producer_receipt_sha256": _sha256_bytes(
                snapshots[args.producer_receipt]
            ),
            "final_verifier_receipt_sha256": _sha256_bytes(
                snapshots[args.verifier_receipt]
            ),
        },
        "scope_limits": [
            "The primary paper-style probe fits and scores on the same activations, matching Figure 6c; it is not an out-of-sample causal test.",
            "The held-out probe is secondary and non-verdict-bearing under the sealed protocol.",
            "Five fixed training seeds characterize sensitivity but do not support a population confidence-interval claim.",
            "Only block sizes 2 and 100 were repeated across five seeds; the full seven-block transition curve is seed 1 only.",
        ],
    }


def _write_csv(path: Path, seed_results: list[dict[str, Any]]) -> None:
    fieldnames = [
        "seed",
        "N2",
        "N100",
        "newtonian_gap_N2_minus_N100",
        "K2",
        "K100",
        "keplerian_gap_K100_minus_K2",
        "verdict",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(seed_results)


def _write_figure(path: Path, report: dict[str, Any]) -> None:
    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")

    block_sizes = report["seed_one_full_curve"]["block_sizes"]
    paper = report["seed_one_full_curve"]["paper_style"]
    rows = report["seed_results"]
    seeds = [row["seed"] for row in rows]
    newtonian_gaps = [row["newtonian_gap_N2_minus_N100"] for row in rows]
    keplerian_gaps = [row["keplerian_gap_K100_minus_K2"] for row in rows]
    threshold = report["decision_rule"]["minimum_crossover_gap"]

    dark = "#111318"
    grid = "#D9DDE5"
    newton = "#DB5A42"
    kepler = "#3678B4"
    threshold_color = "#5D626B"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.edgecolor": dark,
            "axes.labelcolor": dark,
            "xtick.color": dark,
            "ytick.color": dark,
            "text.color": dark,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), dpi=180)
    fig.patch.set_facecolor("white")

    left = axes[0]
    left.plot(
        block_sizes,
        paper["newtonian"],
        marker="o",
        linewidth=2.2,
        markersize=5,
        color=newton,
        label="Newtonian family score",
    )
    left.plot(
        block_sizes,
        paper["keplerian"],
        marker="o",
        linewidth=2.2,
        markersize=5,
        color=kepler,
        label="Keplerian family score",
    )
    left.axhline(
        0.9,
        color=threshold_color,
        linestyle="--",
        linewidth=1.1,
        label="presence bar = 0.90",
    )
    left.set_xscale("log")
    left.set_xticks(block_sizes, labels=[str(value) for value in block_sizes])
    left.set_xlim(0.85, 118)
    left.set_ylim(0.43, 1.02)
    left.set_xlabel("Context length / block size")
    left.set_ylabel("Paper-style family R²")
    left.set_title("A. Full transition curve (seed 1)", loc="left", fontweight="bold")
    left.grid(True, axis="y", color=grid, linewidth=0.8)
    left.legend(frameon=False, loc="lower right", fontsize=8.5)

    right = axes[1]
    right.plot(
        seeds,
        newtonian_gaps,
        marker="o",
        linewidth=2.2,
        markersize=6,
        color=newton,
        label="Newtonian drop: N(2) − N(100)",
    )
    right.plot(
        seeds,
        keplerian_gaps,
        marker="o",
        linewidth=2.2,
        markersize=6,
        color=kepler,
        label="Keplerian rise: K(100) − K(2)",
    )
    right.axhline(
        threshold,
        color=threshold_color,
        linestyle="--",
        linewidth=1.4,
        label="support threshold = 0.20",
    )
    right.fill_between([0.7, 5.3], 0, threshold, color="#F1F2F4", alpha=0.85, zorder=0)
    right.set_xticks(seeds)
    right.set_xlim(0.7, 5.3)
    right.set_ylim(0, 0.285)
    right.set_xlabel("Training seed")
    right.set_ylabel("Directional endpoint gap")
    right.set_title("B. Five-seed endpoint sensitivity", loc="left", fontweight="bold")
    right.grid(True, axis="y", color=grid, linewidth=0.8)
    right.legend(
        frameon=False,
        loc="upper right",
        ncol=1,
        fontsize=8.5,
    )
    right.text(
        0.02,
        0.05,
        "0/5 seeds cross the preregistered materiality bar",
        transform=right.transAxes,
        fontsize=9,
        fontweight="bold",
        color=dark,
    )

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    fig.suptitle(
        "K3: the claimed crossover direction appears, but remains too small for support",
        x=0.06,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.84, wspace=0.28)
    fig.savefig(
        path,
        dpi=180,
        facecolor="white",
        metadata={"Software": "kepler-newton-repro deterministic public evidence"},
    )
    plt.close(fig)


def _readme(report: dict[str, Any]) -> bytes:
    text = f"""K3 PUBLIC EVIDENCE BUNDLE
=========================

Primary verdict: {report["verdict"]["primary_k3_verdict"]}
Five-seed classification: {report["verdict"]["classification"]}
Per-seed counts: 0 support / 0 refutation / 5 inconclusive

The claimed direction appears in all five endpoint seeds, but the observed
Newtonian drops ({min(row["newtonian_gap_N2_minus_N100"] for row in report["seed_results"]):.10f}–{max(row["newtonian_gap_N2_minus_N100"] for row in report["seed_results"]):.10f}) and Keplerian rises
({min(row["keplerian_gap_K100_minus_K2"] for row in report["seed_results"]):.10f}–{max(row["keplerian_gap_K100_minus_K2"] for row in report["seed_results"]):.10f}) remain below the preregistered 0.20 materiality threshold.
This is consistent non-support: suggestive, neither supported nor refuted.

FILES
-----
k3_final_report.json                 compact human- and machine-readable synthesis
k3_seed_sensitivity.csv              one row per seed
k3_crossover.png                     seed-1 curve and five-seed endpoint gaps
k3_original_aggregate_summary.json   complete seven-block seed-1 aggregate
k3_seed_sensitivity_final.json       authenticated final five-seed report
k3_final_evidence_ledger.json        original aggregate verification ledger
k3_seed_sensitivity_config.json      frozen sensitivity configuration
k3_protocol.md                       complete protocol document
final_producer_receipt.json          fresh CPU producer receipt
final_verifier_receipt.json          independent fresh CPU verifier receipt
MANIFEST.json                        byte counts and SHA-256 for every other file

HASH NOTE
---------
The final sensitivity report records decision_contract_identifier_sha256
{EXPECTED_DECISION_CONTRACT_SHA256}. This is the evaluator's sealed contract
identifier. The full evolving protocol document included here has SHA-256
{EXPECTED_PROTOCOL_DOCUMENT_SHA256}. They identify different objects and are
labelled separately in k3_final_report.json.

VERIFICATION
------------
The original seven-block aggregate passed producer and independent verifier
checks. The sensitivity extension ran ten endpoint training points (five seeds
x two block sizes); every producer and fresh verifier passed 8/8 checks. Two
fresh CPU processes independently rebuilt the final sensitivity report and
produced byte-identical JSON.

The full transition curve exists for seed 1. Seeds 2-5 repeat only the
preregistered verdict-bearing endpoints, block sizes 2 and 100.
"""
    return text.encode("utf-8")


def _write_zip(path: Path, members: dict[str, bytes]) -> None:
    manifest = {
        "schema_version": 1,
        "files": {
            name: {"bytes": len(payload), "sha256": _sha256_bytes(payload)}
            for name, payload in sorted(members.items())
        },
    }
    complete = {**members, "MANIFEST.json": _canonical_json_bytes(manifest)}
    with zipfile.ZipFile(
        path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        strict_timestamps=True,
    ) as archive:
        for name, payload in sorted(complete.items()):
            info = zipfile.ZipInfo(name, date_time=ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(
                info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )


def _artifact_manifest(output_dir: Path) -> dict[str, Any]:
    files = {}
    for name in (*EXPECTED_FINAL_REPORT_FILES, "k3_public_evidence_bundle.zip"):
        path = output_dir / name
        files[name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    return {"schema_version": 1, "files": files}


def build(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir.resolve()
    _require(not output_dir.exists(), f"output directory already exists: {output_dir}")
    candidate = output_dir.parent / f".{output_dir.name}.partial-{os.getpid()}"
    _require(not candidate.exists(), f"partial output already exists: {candidate}")
    candidate.mkdir(parents=True)
    try:
        evidence = _validate_inputs(args)
        report = _public_report(args, evidence)
        report_path = candidate / "k3_final_report.json"
        report_path.write_bytes(_canonical_json_bytes(report))
        csv_path = candidate / "k3_seed_sensitivity.csv"
        _write_csv(csv_path, report["seed_results"])
        figure_path = candidate / "k3_crossover.png"
        _write_figure(figure_path, report)

        snapshots = evidence["snapshots"]
        members = {
            "README.txt": _readme(report),
            "final_producer_receipt.json": snapshots[args.producer_receipt],
            "final_verifier_receipt.json": snapshots[args.verifier_receipt],
            "k3_crossover.png": figure_path.read_bytes(),
            "k3_final_evidence_ledger.json": snapshots[args.final_ledger],
            "k3_final_report.json": report_path.read_bytes(),
            "k3_original_aggregate_summary.json": snapshots[args.original_aggregate],
            "k3_protocol.md": snapshots[args.protocol],
            "k3_seed_sensitivity.csv": csv_path.read_bytes(),
            "k3_seed_sensitivity_config.json": snapshots[args.sensitivity_config],
            "k3_seed_sensitivity_final.json": snapshots[args.sensitivity_report],
        }
        bundle_path = candidate / "k3_public_evidence_bundle.zip"
        _write_zip(bundle_path, members)
        artifacts = _artifact_manifest(candidate)
        (candidate / "artifacts.json").write_bytes(_canonical_json_bytes(artifacts))
        os.replace(candidate, output_dir)
    except BaseException:
        shutil.rmtree(candidate, ignore_errors=True)
        raise

    return {
        "status": "verified",
        "output_dir": str(output_dir),
        "verdict": "inconclusive",
        "classification": EXPECTED_CLASSIFICATION,
        "files": _json_object(output_dir / "artifacts.json")["files"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = build(args)
    except PublicEvidenceError as exc:
        print(f"K3 public evidence refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
