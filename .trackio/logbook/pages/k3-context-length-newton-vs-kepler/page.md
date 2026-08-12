# K3 — Context length: Newton vs Kepler


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_47ab2989b188", "created_at": "2026-07-18T01:30:15+00:00", "title": "Claim and decision rule"}
-->
**Challenge claim.** Context length selects the learned world model: context 2 induces Newtonian force representations near R² 0.999, while context 100 induces Keplerian orbital-parameter representations near R² 0.998 (Section 4, Figure 6).

**Confirmatory design.** Train block sizes `{1,2,5,10,20,50,100}` on 10,000 trajectories with `noise_scale=0.1`, 2 layers, 1 head, embedding size 32, and 20,001 steps. Probe every layer for force magnitude/Fx/Fy and semi-major axis/semi-minor axis/Laplace–Runge–Lenz components. First reproduce the released paper-style probe, which fits and predicts on the same activations; label it explicitly as in-sample/resubstitution R². Then fit on training trajectories and score on held-out trajectory/orbital identities; report that stricter R² separately. Report the pre-declared best-layer summary plus all-layer results.

**Decision rule.** `verified` requires a context-dependent crossover in Newtonian versus Keplerian probe quality. High probe scores at both endpoints without a crossover do not verify the claim.


---
<!-- trackio-cell
{"type": "code", "id": "cell_72c33d38ff99", "created_at": "2026-08-12T13:33:38+00:00", "title": "Build verified K3 public evidence bundle", "command": [".venv/bin/python", "scripts/build_k3_public_evidence.py", "--original-aggregate", ".cache/k3-final-k3-confirmatory-20260811t105710z-65ed122/aggregate/summary.json", "--sensitivity-report", ".cache/k3-final-minimal/readback/k3-sensitivity-final.json", "--final-ledger", ".cache/k3-final-k3-confirmatory-20260811t105710z-65ed122/final-evidence-ledger.json", "--sensitivity-config", "configs/k3_seed_sensitivity.json", "--protocol", "references/k3_protocol.md", "--producer-receipt", ".cache/k3-final-minimal/generated/sensitivity-final-producer.json", "--verifier-receipt", ".cache/k3-final-minimal/generated/sensitivity-final-verifier.json", "--receipts-dir", ".cache/k3-final-minimal/receipts/receipts", "--output-dir", "outputs/k3/k3-final-public-20260812"], "exit_code": 0, "duration_s": 0.952}
-->
````bash
$ .venv/bin/python scripts/build_k3_public_evidence.py --original-aggregate .cache/k3-final-k3-confirmatory-20260811t105710z-65ed122/aggregate/summary.json --sensitivity-report .cache/k3-final-minimal/readback/k3-sensitivity-final.json --final-ledger .cache/k3-final-k3-confirmatory-20260811t105710z-65ed122/final-evidence-ledger.json --sensitivity-config configs/k3_seed_sensitivity.json --protocol references/k3_protocol.md --producer-receipt .cache/k3-final-minimal/generated/sensitivity-final-producer.json --verifier-receipt .cache/k3-final-minimal/generated/sensitivity-final-verifier.json --receipts-dir .cache/k3-final-minimal/receipts/receipts --output-dir outputs/k3/k3-final-public-20260812
````

exit 0 · 1.0s


````python title=build_k3_public_evidence.py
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


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PublicEvidenceError(f"cannot read JSON object {path}: {exc}") from exc
    if type(value) is not dict:
        raise PublicEvidenceError(f"expected a JSON object in {path}")
    return value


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

    original = _json_object(args.original_aggregate)
    sensitivity = _json_object(args.sensitivity_report)
    ledger = _json_object(args.final_ledger)
    config = _json_object(args.sensitivity_config)
    producer_receipt = _json_object(args.producer_receipt)
    verifier_receipt = _json_object(args.verifier_receipt)

    _require(
        _sha256(args.sensitivity_config) == EXPECTED_SENSITIVITY_CONFIG_SHA256,
        "sensitivity config SHA-256 mismatch",
    )
    _require(
        _sha256(args.sensitivity_report) == EXPECTED_SENSITIVITY_REPORT_SHA256,
        "sensitivity report SHA-256 mismatch",
    )
    _require(
        _sha256(args.protocol) == EXPECTED_PROTOCOL_DOCUMENT_SHA256,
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
        == _sha256(args.original_aggregate),
        "original aggregate does not match final evidence ledger",
    )
    _require(ledger.get("passed") is True, "original K3 final ledger did not pass")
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
        == _sha256(args.producer_receipt),
        "verifier/producer receipt link mismatch",
    )

    receipt_summary: list[dict[str, Any]] = []
    for seed in EXPECTED_SEEDS:
        for block_size in EXPECTED_ENDPOINT_BLOCK_SIZES:
            producer_path = args.receipts_dir / f"producer-s{seed}-b{block_size}.json"
            verifier_path = args.receipts_dir / f"verifier-s{seed}-b{block_size}.json"
            producer = _json_object(producer_path)
            verifier = _json_object(verifier_path)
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
            "original_aggregate_sha256": _sha256(args.original_aggregate),
            "final_evidence_ledger_sha256": _sha256(args.final_ledger),
            "sensitivity_config_sha256": _sha256(args.sensitivity_config),
            "sensitivity_report_sha256": _sha256(args.sensitivity_report),
            "protocol_document_sha256": _sha256(args.protocol),
            "decision_contract_identifier_sha256": sensitivity["protocol_sha256"],
            "final_producer_receipt_sha256": _sha256(args.producer_receipt),
            "final_verifier_receipt_sha256": _sha256(args.verifier_receipt),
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
    right.set_ylim(0, 0.225)
    right.set_xlabel("Training seed")
    right.set_ylabel("Directional endpoint gap")
    right.set_title("B. Five-seed endpoint sensitivity", loc="left", fontweight="bold")
    right.grid(True, axis="y", color=grid, linewidth=0.8)
    right.legend(frameon=False, loc="upper right", fontsize=8.5)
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

        members = {
            "README.txt": _readme(report),
            "final_producer_receipt.json": args.producer_receipt.read_bytes(),
            "final_verifier_receipt.json": args.verifier_receipt.read_bytes(),
            "k3_crossover.png": figure_path.read_bytes(),
            "k3_final_evidence_ledger.json": args.final_ledger.read_bytes(),
            "k3_final_report.json": report_path.read_bytes(),
            "k3_original_aggregate_summary.json": args.original_aggregate.read_bytes(),
            "k3_protocol.md": args.protocol.read_bytes(),
            "k3_seed_sensitivity.csv": csv_path.read_bytes(),
            "k3_seed_sensitivity_config.json": args.sensitivity_config.read_bytes(),
            "k3_seed_sensitivity_final.json": args.sensitivity_report.read_bytes(),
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

````


````json title=summary.json
{
  "artifact_kind": "seven_source_crossover_aggregate",
  "artifacts": {
    "config": "config.json"
  },
  "block_sizes": [
    1,
    2,
    5,
    10,
    20,
    50,
    100
  ],
  "claim_id": "K3",
  "display_conclusion": "inconclusive",
  "held_out_directional_result": "inconclusive",
  "one_seed_limitation": "All seven source runs use one shared seed and have no training or seed replicates; this aggregate does not estimate run-to-run or seed-to-seed uncertainty.",
  "primary_verdict": "inconclusive",
  "provenance": {
    "git": {
      "commit": "65ed122b8a5c89a61e6a33c978a2cc954b9d0712",
      "dirty": false,
      "status": []
    }
  },
  "schema_version": 1,
  "schemes": {
    "held_out": {
      "curves": {
        "keplerian": [
          0.39123657802794776,
          -38.74175258683934,
          0.9067088000415249,
          0.9667972346595597,
          0.9543610290306178,
          0.987633323475099,
          0.9990878181975642
        ],
        "newtonian": [
          0.9973978922149112,
          0.6732663468794389,
          0.636207279713425,
          0.5805684389372819,
          0.5753560880309053,
          0.5763840619291741,
          0.6538409524920005
        ]
      },
      "directional_result": "inconclusive",
      "endpoint_minima": {
        "K100": 0.9989084817871775,
        "K2": -133.153664873407,
        "N100": 0.5660061847066928,
        "N2": 0.3175833312977927
      },
      "endpoint_scores": {
        "K100": 0.9990878181975642,
        "K2": -38.74175258683934,
        "N100": 0.6538409524920005,
        "N2": 0.6732663468794389
      },
      "family_minimum_curves": {
        "keplerian": [
          0.2427183661607849,
          -133.153664873407,
          0.8535821178069466,
          0.9376268995664144,
          0.9217928119047583,
          0.9811171667224938,
          0.9989084817871775
        ],
        "newtonian": [
          0.9967352007900416,
          0.3175833312977927,
          0.5650796866543555,
          0.3810549289222165,
          0.4929253085324967,
          0.46681990365117254,
          0.5660061847066928
        ]
      },
      "per_target_values": {
        "1/a": [
          0.5094522352329509,
          -79.34185955572993,
          0.9475043784126985,
          0.9901819289258119,
          0.9896318632868657,
          0.9932730706174429,
          0.9993126404842045
        ],
        "1/a^2": [
          0.42840240338116786,
          -49.89582111186738,
          0.9227704481041443,
          0.995660221906804,
          0.992625646222903,
          0.9892872962571544,
          0.997721652584741
        ],
        "1/b": [
          0.4000190547187641,
          -40.40324365848458,
          0.8763889373831157,
          0.982163439648907,
          0.9678322056756292,
          0.9862307923821311,
          0.9872498237434473
        ],
        "1/b^2": [
          0.312252622850959,
          -45.41209642566678,
          0.7304997244640236,
          0.9505164367946306,
          0.951409093757882,
          0.9508288280842858,
          0.9520080900304698
        ],
        "F_direction_x": [
          0.9999995458502839,
          0.9989824697438489,
          0.9997215279020805,
          0.99919533509111,
          0.9975417117856396,
          0.9969111839875563,
          0.9959465067780154
        ],
        "F_direction_y": [
          0.999999834619382,
          0.9985384296622618,
          0.999610077738038,
          0.9991613551166297,
          0.9973010198093312,
          0.9953457759480847,
          0.9956431533642698
        ],
        "F_magnitude": [
          0.9981258363151402,
          0.9494709486729622,
          0.688270689690222,
          0.6855078626133039,
          0.66644610841541,
          0.7893512530191378,
          0.8000489214635971
        ],
        "Fx": [
          0.9967352007900416,
          0.3175833312977927,
          0.5650796866543555,
          0.3810549289222165,
          0.4929253085324967,
          0.47298102911721196,
          0.5954677513057116
        ],
        "Fy": [
          0.9973326395395519,
          0.7527447606675615,
          0.6552714627956973,
          0.6751425252763252,
          0.5666968471448091,
          0.46681990365117254,
          0.5660061847066928
        ],
        "LRL_angle": [
          0.056151732977724356,
          -10.821547284891917,
          0.3730513665616837,
          0.4877540869304843,
          0.45401860825492024,
          0.4967801776984757,
          0.6368589555013551
        ],
        "LRL_magnitude": [
          0.08744714403413012,
          -196.00730468383995,
          0.5572741758636313,
          0.8385414577580887,
          0.83482629186447,
          0.886890352126719,
          0.9786370937739958
        ],
        "LRL_x": [
          0.3384048615489814,
          -3.6737688675402733,
          0.9302675819181176,
          0.9783817968975846,
          0.9750880756798977,
          0.9916492016044343,
          0.9989127570891082
        ],
        "LRL_y": [
          0.2427183661607849,
          -3.1381513796508926,
          0.8997074097267136,
          0.9774680601988094,
          0.9737716125586217,
          0.9915346455387203,
          0.9989084817871775
        ],
        "a": [
          0.5613992751135255,
          -133.153664873407,
          0.8535821178069466,
          0.9376268995664144,
          0.9467916159791936,
          0.9862322800347476,
          0.9995683633257252
        ],
        "average_radius": [
          0.5042446162286518,
          -57.984990464915825,
          0.9086172258542343,
          0.9620351326751083,
          0.9353471175183665,
          0.9855338754743797,
          0.9992317300131959
        ],
        "b": [
          0.4224238092884993,
          -15.001425226759185,
          0.9432780907143217,
          0.9737121819754304,
          0.9217928119047583,
          0.9811171667224938,
          0.998961670588246
        ],
        "c": [
          0.3136460550140998,
          -557.1657476317217,
          0.5870491019535687,
          0.7702879267687818,
          0.8718528657365407,
          0.9035717171800942,
          0.9893435374805305
        ],
        "e": [
          0.08744714403413012,
          -196.00730468383995,
          0.5572741758636313,
          0.8385414577580887,
          0.83482629186447,
          0.886890352126719,
          0.9786370937739958
        ],
        "inv_r": [
          0.9999848915283379,
          0.9883993987980864,
          0.9766711783339824,
          0.9685810109931414,
          0.9473291611393527,
          0.958043078663479,
          0.9652681988018619
        ],
        "inv_r_cubed": [
          0.9819904702618817,
          0.9372567726208294,
          0.32862085128782903,
          -0.6949204703946819,
          0.28157453504656726,
          0.5350838404457153,
          0.5496430808903556
        ],
        "inv_r_squared": [
          0.9981261745307036,
          0.9494788435476945,
          0.6882520140642547,
          0.6854988431787683,
          0.6664539058717105,
          0.7893491851826275,
          0.8000484399647066
        ],
        "n_x": [
          0.2469383242773603,
          -7.509871399159113,
          0.660721492100508,
          0.7454500119004263,
          0.7518760818311718,
          0.7420866396575114,
          0.9384831326223306
        ],
        "n_y": [
          0.18767852407226704,
          0.4978722967864615,
          0.6922959665720712,
          0.7126751318276268,
          0.748032036759867,
          0.7546332278575283,
          0.9391878183092985
        ],
        "r": [
          0.9999957181081728,
          0.9995264864631755,
          0.9998941509382322,
          0.9998227699860558,
          0.9988031837155655,
          0.9977727949768432,
          0.9997449574388729
        ],
        "r_squared": [
          0.9999881573982525,
          0.9950340869855825,
          0.9991321564649085,
          0.9993451044621245,
          0.9970390327737753,
          0.9938551855790829,
          0.99971745393471
        ],
        "x": [
          0.9999999999999525,
          0.9999999999999034,
          0.9999999999999731,
          0.9999999999999957,
          0.9999999999999807,
          0.9999999999999933,
          0.9999999999999715
        ],
        "y": [
          0.9999999999999821,
          0.9999999999998965,
          0.9999999999998943,
          0.999999999999996,
          0.9999999999998961,
          0.9999999999999736,
          0.9999999999999956
        ]
      },
      "signed_endpoint_gaps": {
        "K100-K2": 39.740840405036906,
        "N2-N100": 0.0194253943874384
      }
    },
    "paper_style": {
      "curves": {
        "keplerian": [
          0.4740632328692994,
          0.9612125080124998,
          0.9728824553305088,
          0.9827140319393606,
          0.973876543075741,
          0.992376414205548,
          0.9994287106408729
        ],
        "newtonian": [
          0.9997470677511341,
          0.9995461566319399,
          0.9948883360735395,
          0.9549452724538187,
          0.9206609958485119,
          0.9242779988905414,
          0.8793672111898694
        ]
      },
      "directional_result": "inconclusive",
      "endpoint_minima": {
        "K100": 0.9992828344135412,
        "K2": 0.9159806605987744,
        "N100": 0.8477398968455521,
        "N2": 0.9993135056775091
      },
      "endpoint_scores": {
        "K100": 0.9994287106408729,
        "K2": 0.9612125080124998,
        "N100": 0.8793672111898694,
        "N2": 0.9995461566319399
      },
      "family_minimum_curves": {
        "keplerian": [
          0.3554940787434875,
          0.9159806605987744,
          0.9424487172953103,
          0.9673939573442463,
          0.9606347495931487,
          0.9883637955266792,
          0.9992828344135412
        ],
        "newtonian": [
          0.9995784458399319,
          0.9993135056775091,
          0.9924102195695624,
          0.9430668927290627,
          0.9065747218761104,
          0.9031490477197688,
          0.8477398968455521
        ]
      },
      "per_target_values": {
        "1/a": [
          0.6484188529663801,
          0.9723141244842761,
          0.9893485070653391,
          0.9957401522350525,
          0.9947418594472556,
          0.9956880906536937,
          0.999579985565931
        ],
        "1/a^2": [
          0.6242085948273063,
          0.9736368763048643,
          0.9911507251019148,
          0.9980731215726029,
          0.9973035686434248,
          0.9940219747455429,
          0.9985690425348801
        ],
        "1/b": [
          0.5197836641808289,
          0.9723002400084271,
          0.9838977020607328,
          0.9913658183297132,
          0.9851169680951564,
          0.991393689276402,
          0.9935152078736615
        ],
        "1/b^2": [
          0.4565184915965135,
          0.921480810960047,
          0.9577478950043695,
          0.9829756268681504,
          0.9792167394965274,
          0.9756211424976131,
          0.9761147162354957
        ],
        "F_direction_x": [
          0.9999998016022394,
          0.9999948396740823,
          0.9999576939146928,
          0.999661434430723,
          0.9990413639853752,
          0.9988531619465741,
          0.9980216707275948
        ],
        "F_direction_y": [
          0.9999999535154387,
          0.9999940627996657,
          0.9999746806392105,
          0.9997022161090376,
          0.998849797034442,
          0.9990596593805273,
          0.9980849997268613
        ],
        "F_magnitude": [
          0.9998862743090156,
          0.9997149166877798,
          0.9979945719984497,
          0.9740110610893516,
          0.9434628061099118,
          0.9584803272075868,
          0.9402602459263107
        ],
        "Fx": [
          0.9997764831044549,
          0.9993135056775091,
          0.9942602166526064,
          0.9477578635430419,
          0.9119454595595133,
          0.9112046217442688,
          0.8477398968455521
        ],
        "Fy": [
          0.9995784458399319,
          0.9996100475305307,
          0.9924102195695624,
          0.9430668927290627,
          0.9065747218761104,
          0.9031490477197688,
          0.8501014907977451
        ],
        "LRL_angle": [
          0.20151906872338265,
          0.47994316942436954,
          0.5808577367559389,
          0.6097210135641837,
          0.5985830068344636,
          0.6283613573890527,
          0.7437335577000179
        ],
        "LRL_magnitude": [
          0.14626262186919525,
          0.7956656491294559,
          0.8685783908200773,
          0.9025493076016532,
          0.919314445870237,
          0.9197990537268725,
          0.9844270815404883
        ],
        "LRL_x": [
          0.38745087434661696,
          0.976009408403822,
          0.9873769156635832,
          0.9908065790345808,
          0.9825716280880077,
          0.9953083162715567,
          0.9993853116966154
        ],
        "LRL_y": [
          0.3554940787434875,
          0.9830322151280458,
          0.9872586291295322,
          0.98862836796046,
          0.9845148944640338,
          0.9948661370736094,
          0.9993356685584779
        ],
        "a": [
          0.6282540267474244,
          0.9159806605987744,
          0.9424487172953103,
          0.9673939573442463,
          0.9677849001577736,
          0.9909674079503467,
          0.9997110278948571
        ],
        "average_radius": [
          0.5823356438350661,
          0.9477916750621915,
          0.9613256738912772,
          0.9783776127417172,
          0.9651843357550669,
          0.9907488712826202,
          0.9994761058284929
        ],
        "b": [
          0.5250539516396688,
          0.9698277479193571,
          0.9744455592336094,
          0.9840272234181553,
          0.9606347495931487,
          0.9883637955266792,
          0.9992828344135412
        ],
        "c": [
          0.3983076739642102,
          0.7667534603903148,
          0.8295735433573177,
          0.8645641334623322,
          0.922144575138167,
          0.9315393057733119,
          0.9924406330007182
        ],
        "e": [
          0.14626262186919525,
          0.7956656491294559,
          0.8685783908200773,
          0.9025493076016532,
          0.919314445870237,
          0.9197990537268725,
          0.9844270815404883
        ],
        "inv_r": [
          0.9999978250672406,
          0.9999462137891586,
          0.9995982047262217,
          0.9953820407258874,
          0.9895542870957797,
          0.9907666540897956,
          0.9873757859973251
        ],
        "inv_r_cubed": [
          0.999125395856423,
          0.9988113572962671,
          0.99475563067433,
          0.9428243364967689,
          0.8716412525891348,
          0.8974114488127432,
          0.8598707237165173
        ],
        "inv_r_squared": [
          0.9998862343529965,
          0.9997149629738266,
          0.9979944877451792,
          0.9740109501590422,
          0.9434621467608157,
          0.9584804509603311,
          0.9402597172385521
        ],
        "n_x": [
          0.2785191341937785,
          0.7118813117975061,
          0.7771142538813623,
          0.8035008395605259,
          0.8049601602528704,
          0.8292403046707727,
          0.9516652383888733
        ],
        "n_y": [
          0.2518186261042883,
          0.7402826067133554,
          0.7810697007203363,
          0.8095247775116641,
          0.7912090043779394,
          0.8374346223133952,
          0.9565618231095117
        ],
        "r": [
          0.9999990621994823,
          0.9999961462936905,
          0.9999471251055742,
          0.9999151966434863,
          0.9994325416127907,
          0.9987087928895146,
          0.9998161674710417
        ],
        "r_squared": [
          0.9999972325772222,
          0.9999901348788066,
          0.9998169675158456,
          0.9997401718883617,
          0.9983786356487225,
          0.996859728634012,
          0.9998133129229048
        ],
        "x": [
          0.9999999999999519,
          0.9999999999999166,
          0.9999999999999747,
          0.999999999999996,
          0.9999999999999793,
          0.9999999999999931,
          0.9999999999999714
        ],
        "y": [
          0.9999999999999821,
          0.9999999999998801,
          0.9999999999998941,
          0.9999999999999956,
          0.999999999999898,
          0.9999999999999745,
          0.9999999999999961
        ]
      },
      "signed_endpoint_gaps": {
        "K100-K2": 0.03821620262837311,
        "N2-N100": 0.12017894544207053
      }
    }
  },
  "shared_invariants": {
    "dataset_aggregate_sha256": "4c7f1e55618ab86f176244cebbff363b69feb205fc61443dcee3758f4e111144",
    "git": {
      "commit": "65ed122b8a5c89a61e6a33c978a2cc954b9d0712",
      "dirty": false,
      "status": []
    },
    "harness_files_sha256": {
      "configs/k3_context.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
      "references/upstream.json": "7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788",
      "scripts/run_k3.py": "d5557e63890c97d071c8b0051742464ac7308fa8c33290cecaafb9b436fab2ae",
      "scripts/verify_k3_run.py": "f00476d3260fef5a4c5fb9866cccc9b96ab414073d286aeb5dcf63647e955f8d",
      "src/kepler_newton_repro/k3_contract.py": "e3d5f2206f8bf3d3ed28bf0911dfec528ae543c10ea0ab2e6c88491490e3fd5c",
      "src/kepler_newton_repro/k3_dataset.py": "97071d8cb765d2ece0dcac8adffd5a2f8142a67c274cf8c4cf4c80793f8189d0",
      "src/kepler_newton_repro/k3_prepare.py": "1e3dd0d75a37bab30de9e1300085c4572357de03718ae7f70c92b9d032e56098",
      "src/kepler_newton_repro/k3_runner.py": "5fabd2b2234ee49f75d3cd862bbb36e77b50d2376badbbd76c84cf6ba5523207",
      "src/kepler_newton_repro/k3_source.py": "9759c5b44985951733a141bda918936c6aca04ba56ce493f5d6ec18fa017b06d",
      "src/kepler_newton_repro/k3_verify.py": "76fcff926710071ef5fe094718273c44a641e09a93a039f2efc24279261e0f3f"
    },
    "pinned_source_sha256": {
      "kepler_cv_blocksize.py": "19a50674a99e0718ff10ad65ecf7f7e4cc48095baf5d481e893cefde1d38025d",
      "model_cv.py": "8113ffcb84f6953f4939b094aee8bc6b44a5181bda359cad114c15455323337f"
    },
    "source_commit": "d1e37bd3597ae507b1726e10d9b40ff942606ab3",
    "source_config_sha256": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
    "upstream_manifest_sha256": "7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788"
  },
  "source_ids": [
    "k3-b1",
    "k3-b2",
    "k3-b5",
    "k3-b10",
    "k3-b20",
    "k3-b50",
    "k3-b100"
  ],
  "source_run_count": 7,
  "source_runs": [
    {
      "artifact_manifest_sha256": "e4eeb8c8afb3effe288e2846e8c06a18fee2e09abbdae62a8976a71b002d3afc",
      "artifact_sha256": {
        "checkpoint.pt": "ee4f345a1f08227bfeb67b6905689d5c2c989253d71df5f53ba80b3264222b61",
        "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
        "diagnostic.png": "49eec1f385c1f6b01b85465d054a9fb7a471b6266c1090d4fad2c943ce80876f",
        "evidence.npz": "ad8d47fb1f2669151ac7cdb1d6499bab7fb526e32d482bd4a14c68e527b6b43d",
        "summary.json": "1c0fe2b1ff57d2a5dd8301883b6bc462b495f2074e9fb3b57cf895cc59d16519"
      },
      "block_size": 1,
      "source_id": "k3-b1"
    },
    {
      "artifact_manifest_sha256": "0c083116430ec28476a4083cf53499b5bdf9a1637d313238e4c304c41be15472",
      "artifact_sha256": {
        "checkpoint.pt": "2d62bed1877105cc2073914ac7671c24533bb4ab86e449e2280089d4c4a7e24d",
        "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
        "diagnostic.png": "19e06bc441173b8ce695a44330d697fe725199782c6619695bb7c9f0d06f578d",
        "evidence.npz": "aa74f2c25aae3e887dc652f2d652aa14195b33f83ac7a0adc76ba352fde3591f",
        "summary.json": "1bf1e31db2d89e9ad23a346962b20c6890d8a7d76a39234314ead991ce043038"
      },
      "block_size": 2,
      "source_id": "k3-b2"
    },
    {
      "artifact_manifest_sha256": "94fe57a2e929719b071a26f6636890d3f8e603827dd45cb03913bf03096f9b70",
      "artifact_sha256": {
        "checkpoint.pt": "ea576f75e4fc9d4cf89678887aac4a32612e66a8a1ff697605474aa20df7f50a",
        "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
        "diagnostic.png": "54cfc8cd3feafc806c771d0e71258da81d330a4104c94ba296e94ae7c41faf35",
        "evidence.npz": "f60aab7f5502ed8d8cb500a360b4f57753bdd8cd78331b7e631b2866cbb9b216",
        "summary.json": "5aff428de78aaa2ba4ae72094a4f1a011205995bfac5b790f8732952d79db3ff"
      },
      "block_size": 5,
      "source_id": "k3-b5"
    },
    {
      "artifact_manifest_sha256": "e7e4b29e73234134d074e4e65f9f4b6cc1a76f92f2d01069a3e327b325f3c59d",
      "artifact_sha256": {
        "checkpoint.pt": "ff2766fff4d15cdd209f09056da1984d76b6cf2607bfc5ad98d8ab60ca984113",
        "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
        "diagnostic.png": "38bc048d4a4b88fa4fe67398f2bf18f759139c52bfe52a86c2c1032fd4fc68be",
        "evidence.npz": "4b65781fcacfce91fe9d777736954cb06afd10d101e993424dffa1cdfd7bc473",
        "summary.json": "a0a3b92d3bc0f8523b0599acef0b1d0115a3e76f2306db11d0b9fa467d6a7390"
      },
      "block_size": 10,
      "source_id": "k3-b10"
    },
    {
      "artifact_manifest_sha256": "696af31f9eeceddc55399fd6f538b0ef5d036f400296ab8f5c98eeaaa19cfddd",
      "artifact_sha256": {
        "checkpoint.pt": "70f0c8f18953fa531546f2c598686a58a40f2df8cedfdc878dbc47da125409e8",
        "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
        "diagnostic.png": "2363a6aba65cc685cd5fbcdb60ced333a719f145cd313a644f63da2b2ba9b64a",
        "evidence.npz": "f2f21aab052db2dfd41b758adb6c8cc3bf502ea4f00d6a7c047403caa51f0d06",
        "summary.json": "e5642598c41791e4f78145124254885d0f7e3d358cb23b65a70b9a6b85923057"
      },
      "block_size": 20,
      "source_id": "k3-b20"
    },
    {
      "artifact_manifest_sha256": "a6d5dd68bc3720fbf447349322cc02a8de8b50c71fff45739c90c85da6b39e99",
      "artifact_sha256": {
        "checkpoint.pt": "1e4ae0d7b60f8e3a16619efd704c77e8ca6284a9246c4d0b9a0de4f2d7eab0b5",
        "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
        "diagnostic.png": "fc9b72ab1f1b4e8c7ad418182c8a5e56c49247d39dcb9dd136a824b9427940c2",
        "evidence.npz": "022377bfd630c189cfcd9d674abc8d11b4e683b2c6a31c55d38b392fb4b2fc05",
        "summary.json": "589a4daa9b180794a103432edeb13d55c564141c54e2c0a3aea9c244bab788f9"
      },
      "block_size": 50,
      "source_id": "k3-b50"
    },
    {
      "artifact_manifest_sha256": "3d04254b5a02de065cf2feeaaf893117f6a62331874d85538ffee88fe970c86c",
      "artifact_sha256": {
        "checkpoint.pt": "77c731d27a13157c60c91bf00a73693e98d5e7df6559194b4a46fcaf157a1786",
        "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
        "diagnostic.png": "d79fc3feb07af307e1fa8449d4606dabd3f037193ba1bdb0c702b097719bd1a7",
        "evidence.npz": "8e20a7e5b1a26cbd2521d95c4ce95222c985174bcef7f345263c9284c4d43e1c",
        "summary.json": "f29e9b36b462bbc7684043412fb3b74aace6a4919b6beff30a8d0dddd21c3341"
      },
      "block_size": 100,
      "source_id": "k3-b100"
    }
  ],
  "supports_claim_verdict": true
}

````


````json title=k3-sensitivity-final.json
{
  "additional_seeds_authorized": true,
  "additional_source_artifact_sha256": {
    "2": {
      "100": {
        "artifacts.json": "68029309c95878e2ef88d0c0b4c2cb2b8442626130d366ce3a31f4dd32464c3a",
        "checkpoint.pt": "426dd0baf456c59e3ee1ecb54b634bdd08ad2d888f7691b13e2bbf29cdfe6d73",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "e7ff9284662c9155c4a74aeb25f398f9ffd314eaf08079885a0083eb89f53016",
        "evidence.npz": "32a341571d3c360f3d10487759aeb1df4e3478aa70d0223cce8619cc5c953145",
        "summary.json": "f7d6a14e22833a533bb1d2a713084d8d13b082810f4e322f1f67dc24e4948821"
      },
      "2": {
        "artifacts.json": "1a8f8b53d9cb7995c407c1b73ed8f98634693011e059e6f27792a9e6c9550cea",
        "checkpoint.pt": "294093bdae390a10defc7756e7331d2638c2321f78831e5443dc6cf3a4173035",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "78960f5c8a427b98bfb066b90250500264336ad134e1faeba5fe5a1c628dc42d",
        "evidence.npz": "1f1a11f91a0c03354cc0548e9d051e45e37a91701b6be1f41d281dee82a1cc3e",
        "summary.json": "73ece5f8bb754c8d9b510a59678b25562eac9b3515a06dac35d65a093f479158"
      }
    },
    "3": {
      "100": {
        "artifacts.json": "0155e9da779b69e42da3143525903d841c0d5b0f82f48651913b1e83a1673951",
        "checkpoint.pt": "9685bbc120529412bc5b58c9795920893041e49aa030077d3ce751ebb9a8392d",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "d39faeb244caef0d0b43cfa9bf2ce82f4e9929d8f8c9752ac152bb3681749e99",
        "evidence.npz": "54579e25d6f9eaef37534e092ff9f778266e927f2d449629ffa0e1e81671ebb5",
        "summary.json": "c17dd5c68891a6dd1fff0e17faefcc5f39cfd2bd2698db3a0db4b6d9beceea20"
      },
      "2": {
        "artifacts.json": "ac4ccc6583743a86d37d0194de80f5dbc5638cd281045d9a90d83bc05157c422",
        "checkpoint.pt": "8c89ebcf67e2dde7278578192f086343a406fd4a38a30ce87c09c7f2242e8b7f",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "6be17acf5bb361ace7c027c1e36701efed44bd979609d4a4d68d74c23483a98c",
        "evidence.npz": "6e8407677ba3c785608332895cb7fa4c5a2d1cfde11557a0ef182a4dd4cdca13",
        "summary.json": "b59aa4fc7c7aceb2cd22c1c2961507efd2dbc124d507e37e1eb41e391d1463c8"
      }
    },
    "4": {
      "100": {
        "artifacts.json": "73b0b7392a458e14f73e8f0498abeb48dbc8af36665edd352c8b12e94eefecb1",
        "checkpoint.pt": "d1517b6f5d19170dc6969e8825cf5389a1948c32199cb62ed537611f576f7dd9",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "96b2b9c5963797441f101a25a40132cd32ce32f47226db56acaf18488b3b67d4",
        "evidence.npz": "4767dde7434d7d60c6afe70ecedcc777259276c0cd2290d8dece511dcea4987f",
        "summary.json": "1517ac83fe764ebccba8e9fd2a4cbdaee8cde43b69fe4353cb4562383bac85c9"
      },
      "2": {
        "artifacts.json": "4fbd2f7f3301c6d25c119cb7de4a18df35910983464f5aac260a7ca40f749a41",
        "checkpoint.pt": "ab048cf99fd77e672635a6fc7120483d8c20add54c3708f6626d429cff0fc90b",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "7bdb9c328df84ad268a82ee5ebf16da1b7fc62958dbe846e42bbe4ed83aad6e3",
        "evidence.npz": "966fdbebfe1c2946d13cbd2b72f1bee18dfeb9022f4bcafd069a8007b24ef771",
        "summary.json": "9f2b3b231ac5fda4ba7c68f1d5c32d72019d4698a2b74a2cfc772b64765ddf52"
      }
    },
    "5": {
      "100": {
        "artifacts.json": "c55ef3be82002bf0948b0223bc64835b869b64134551c6352d5a14fcb6a7a71d",
        "checkpoint.pt": "23bb7eb3d1b01a097dbe4d06d1dc4ae40f202329f6601df199e72ae556e32dc7",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "4821c8e1b9e32139dedb32bfc5aa1f47a274a7c4d03cae1fbdef7bdeb46111f7",
        "evidence.npz": "76d75b92b3676e321bb205f930039a19b87d28a48bd0bf2681267912f23fc94b",
        "summary.json": "c8e5c73ae04ca6d3c6ccb256410131dadf61a9925371db1ae96bbc324d96576c"
      },
      "2": {
        "artifacts.json": "3d7909792b463e0a807a36f0bbae0f69a78a01238d71814ba3831fdcebded415",
        "checkpoint.pt": "ce3aef4d92251df98865660fef0ef4486ae014710eea8dd34e1f3d650d93f106",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "74d00480be496a94a07a282a225b7884bee09b958011132af34b0f9d9c03ff5d",
        "evidence.npz": "7437e6652d5b45dea790df543793a8b1d2cf552ebfa2e008db2555a53a3212c0",
        "summary.json": "4189808e967fa9bdc2777d2f785d3a44fea6cbe826c476874d620c6a87c2199d"
      }
    }
  },
  "aggregate_members": "original seed 1 plus new seeds 2, 3, 4, 5",
  "checkpoint_byte_identity": {
    "100": false,
    "2": false
  },
  "claim_id": "K3-S",
  "classification": "consistent_non_support",
  "config_sha256": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
  "held_out_repeatability": {
    "affects_gate": false,
    "family_absolute_differences": {
      "K100": 0.0,
      "K2": 0.0,
      "N100": 0.0,
      "N2": 0.0
    },
    "gap_absolute_differences": {
      "keplerian_gap": 0.0,
      "newtonian_gap": 0.0
    },
    "maximum_family_difference": 0.01,
    "maximum_gap_difference": 0.02,
    "passed": true
  },
  "inconclusive_count": 5,
  "protocol_sha256": "5d08b386060255ddb3515daa9820a0bc41d3550e9e769599bb227b38bd3c86dc",
  "refutation_count": 0,
  "repeatability": {
    "family_absolute_differences": {
      "K100": 0.0,
      "K2": 0.0,
      "N100": 0.0,
      "N2": 0.0
    },
    "gap_absolute_differences": {
      "keplerian_gap": 0.0,
      "newtonian_gap": 0.0
    },
    "maximum_family_difference": 0.01,
    "maximum_gap_difference": 0.02,
    "passed": true
  },
  "report_kind": "final-seed-sensitivity",
  "schema_version": 1,
  "seeds": [
    {
      "K100": 0.9994287106408729,
      "K2": 0.9612125080124998,
      "N100": 0.8793672111898694,
      "N2": 0.9995461566319399,
      "keplerian_gap": 0.03821620262837311,
      "newtonian_gap": 0.12017894544207053,
      "seed": 1,
      "verdict": "inconclusive"
    },
    {
      "K100": 0.9982790433103934,
      "K2": 0.9657612125386306,
      "N100": 0.9490706771689762,
      "N2": 0.999480705978355,
      "keplerian_gap": 0.032517830771762846,
      "newtonian_gap": 0.05041002880937884,
      "seed": 2,
      "verdict": "inconclusive"
    },
    {
      "K100": 0.998777807748149,
      "K2": 0.9607229110100877,
      "N100": 0.9366454048566112,
      "N2": 0.9995634767295348,
      "keplerian_gap": 0.038054896738061283,
      "newtonian_gap": 0.06291807187292364,
      "seed": 3,
      "verdict": "inconclusive"
    },
    {
      "K100": 0.9973402228473723,
      "K2": 0.9695165433060363,
      "N100": 0.9167914668317841,
      "N2": 0.9998634655240023,
      "keplerian_gap": 0.02782367954133602,
      "newtonian_gap": 0.08307199869221815,
      "seed": 4,
      "verdict": "inconclusive"
    },
    {
      "K100": 0.9985960183074315,
      "K2": 0.9651315975090082,
      "N100": 0.9497667702987188,
      "N2": 0.9996955684856048,
      "keplerian_gap": 0.03346442079842327,
      "newtonian_gap": 0.049928798186886,
      "seed": 5,
      "verdict": "inconclusive"
    }
  ],
  "source_artifact_sha256": {
    "original": {
      "100": {
        "artifacts.json": "3d04254b5a02de065cf2feeaaf893117f6a62331874d85538ffee88fe970c86c",
        "checkpoint.pt": "77c731d27a13157c60c91bf00a73693e98d5e7df6559194b4a46fcaf157a1786",
        "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
        "diagnostic.png": "d79fc3feb07af307e1fa8449d4606dabd3f037193ba1bdb0c702b097719bd1a7",
        "evidence.npz": "8e20a7e5b1a26cbd2521d95c4ce95222c985174bcef7f345263c9284c4d43e1c",
        "summary.json": "f29e9b36b462bbc7684043412fb3b74aace6a4919b6beff30a8d0dddd21c3341"
      },
      "2": {
        "artifacts.json": "0c083116430ec28476a4083cf53499b5bdf9a1637d313238e4c304c41be15472",
        "checkpoint.pt": "2d62bed1877105cc2073914ac7671c24533bb4ab86e449e2280089d4c4a7e24d",
        "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
        "diagnostic.png": "19e06bc441173b8ce695a44330d697fe725199782c6619695bb7c9f0d06f578d",
        "evidence.npz": "aa74f2c25aae3e887dc652f2d652aa14195b33f83ac7a0adc76ba352fde3591f",
        "summary.json": "1bf1e31db2d89e9ad23a346962b20c6890d8a7d76a39234314ead991ce043038"
      }
    },
    "repeat": {
      "100": {
        "artifacts.json": "f331e04d6aa15e19e164e58e14fa89ef317ffcfb623e4a006e40dc559a244d14",
        "checkpoint.pt": "f772abfd5d0303e77163966573bd3690ccb1fa2c3449a2c4a5054db7e09a70c7",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "d79fc3feb07af307e1fa8449d4606dabd3f037193ba1bdb0c702b097719bd1a7",
        "evidence.npz": "d7a990b2f7b7dd9d37111af014d9fc90bd3dcdca685570c22ae325bacd3e0af0",
        "summary.json": "2d769976aaa63c7eba89dde50d9450c0c73b731f7c07176cfa2c4d7ac99cf501"
      },
      "2": {
        "artifacts.json": "1e9d995111243a973df263ba38705c63a8df1a5da5b8d0af833d7a260fcc8f89",
        "checkpoint.pt": "198eb1b7c3e14c781d4ebe8c11fc629c8c22c092e150088faa875c6bec49dc8a",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "19e06bc441173b8ce695a44330d697fe725199782c6619695bb7c9f0d06f578d",
        "evidence.npz": "53847051e5451f8221c043d0dc6c0fc082bc2716ad3f22488d3172fedbc82c9a",
        "summary.json": "ead1b77c3ec2452de170085d5d7ce325cb2c95235da4f9d234b5a297978c1881"
      }
    }
  },
  "stage1_outcome": "pass",
  "statistics": {
    "K100": {
      "maximum": 0.9994287106408729,
      "median": 0.9985960183074315,
      "minimum": 0.9973402228473723
    },
    "K2": {
      "maximum": 0.9695165433060363,
      "median": 0.9651315975090082,
      "minimum": 0.9607229110100877
    },
    "N100": {
      "maximum": 0.9497667702987188,
      "median": 0.9366454048566112,
      "minimum": 0.8793672111898694
    },
    "N2": {
      "maximum": 0.9998634655240023,
      "median": 0.9995634767295348,
      "minimum": 0.999480705978355
    },
    "keplerian_gap": {
      "maximum": 0.03821620262837311,
      "median": 0.03346442079842327,
      "minimum": 0.02782367954133602
    },
    "newtonian_gap": {
      "maximum": 0.12017894544207053,
      "median": 0.06291807187292364,
      "minimum": 0.049928798186886
    }
  },
  "support_count": 0,
  "supports_claim_verdict": true
}

````


````json title=final-evidence-ledger.json
{
  "artifact_sha256": {
    "artifacts.json": "df748758a288c823e9306dea287c505df88f01bd54d7f794c3bc8dd735b7833f",
    "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
    "summary.json": "e1b0de1115a2548983cede9cb32fa1fe62c7ce46c05d6f5c7b42913d2d427eac"
  },
  "authenticated_tasks": {
    "distinct": true,
    "producer": "ta-01KZRES11SSSPVPZAZ8H8D429R",
    "verifier": "ta-01KZRFP1QM0XX6GK39MD5BZ5AR"
  },
  "claim_id": "K3",
  "dataset_aggregate_sha256": "4c7f1e55618ab86f176244cebbff363b69feb205fc61443dcee3758f4e111144",
  "decision_rule": {
    "absence_threshold": 0.5,
    "aggregate_required_for_verdict": true,
    "high_threshold": 0.9,
    "keplerian_endpoint": 100,
    "minimum_crossover_gap": 0.2,
    "newtonian_endpoint": 2
  },
  "held_out": {
    "directional_result": "inconclusive",
    "endpoint_minima": {
      "K100": 0.9989084817871775,
      "K2": -133.153664873407,
      "N100": 0.5660061847066928,
      "N2": 0.3175833312977927
    },
    "endpoint_scores": {
      "K100": 0.9990878181975642,
      "K2": -38.74175258683934,
      "N100": 0.6538409524920005,
      "N2": 0.6732663468794389
    },
    "signed_endpoint_gaps": {
      "K100-K2": 39.740840405036906,
      "N2-N100": 0.0194253943874384
    }
  },
  "one_seed_limitation": "All seven source runs use one shared seed and have no training or seed replicates; this aggregate does not estimate run-to-run or seed-to-seed uncertainty.",
  "paper_style": {
    "directional_result": "inconclusive",
    "endpoint_minima": {
      "K100": 0.9992828344135412,
      "K2": 0.9159806605987744,
      "N100": 0.8477398968455521,
      "N2": 0.9993135056775091
    },
    "endpoint_scores": {
      "K100": 0.9994287106408729,
      "K2": 0.9612125080124998,
      "N100": 0.8793672111898694,
      "N2": 0.9995461566319399
    },
    "signed_endpoint_gaps": {
      "K100-K2": 0.03821620262837311,
      "N2-N100": 0.12017894544207053
    }
  },
  "passed": true,
  "primary_verdict": "inconclusive",
  "project_bundle_sha256": "55f6d4cbe75699e89ec3bd1b0df567473358733ff8ee2deec3d4890172fab154",
  "project_commit": "65ed122b8a5c89a61e6a33c978a2cc954b9d0712",
  "run_id": "k3-confirmatory-20260811t105710z-65ed122",
  "verification_checks": {
    "failed": 0,
    "producer": 7,
    "verifier": 7
  }
}

````


````json title=k3_seed_sensitivity.json
{
  "claim_id": "K3-S",
  "title": "K3 endpoint seed-sensitivity and execution-repeatability extension",
  "run_kind": "sensitivity",
  "parent_claim_id": "K3",
  "parent_config_sha256": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
  "parent_run_id": "k3-confirmatory-20260811t105710z-65ed122",
  "parent_aggregate_summary_sha256": "e1b0de1115a2548983cede9cb32fa1fe62c7ce46c05d6f5c7b42913d2d427eac",
  "parent_endpoint_summary_sha256": {
    "2": "1bf1e31db2d89e9ad23a346962b20c6890d8a7d76a39234314ead991ce043038",
    "100": "f29e9b36b462bbc7684043412fb3b74aace6a4919b6beff30a8d0dddd21c3341"
  },
  "parent_project_commit": "65ed122b8a5c89a61e6a33c978a2cc954b9d0712",
  "parent_project_bundle_sha256": "55f6d4cbe75699e89ec3bd1b0df567473358733ff8ee2deec3d4890172fab154",
  "parent_endpoint_artifact_sha256": {
    "2": {
      "artifacts.json": "0c083116430ec28476a4083cf53499b5bdf9a1637d313238e4c304c41be15472",
      "checkpoint.pt": "2d62bed1877105cc2073914ac7671c24533bb4ab86e449e2280089d4c4a7e24d",
      "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
      "diagnostic.png": "19e06bc441173b8ce695a44330d697fe725199782c6619695bb7c9f0d06f578d",
      "evidence.npz": "aa74f2c25aae3e887dc652f2d652aa14195b33f83ac7a0adc76ba352fde3591f",
      "summary.json": "1bf1e31db2d89e9ad23a346962b20c6890d8a7d76a39234314ead991ce043038"
    },
    "100": {
      "artifacts.json": "3d04254b5a02de065cf2feeaaf893117f6a62331874d85538ffee88fe970c86c",
      "checkpoint.pt": "77c731d27a13157c60c91bf00a73693e98d5e7df6559194b4a46fcaf157a1786",
      "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
      "diagnostic.png": "d79fc3feb07af307e1fa8449d4606dabd3f037193ba1bdb0c702b097719bd1a7",
      "evidence.npz": "8e20a7e5b1a26cbd2521d95c4ce95222c985174bcef7f345263c9284c4d43e1c",
      "summary.json": "f29e9b36b462bbc7684043412fb3b74aace6a4919b6beff30a8d0dddd21c3341"
    }
  },
  "dataset_aggregate_sha256": "4c7f1e55618ab86f176244cebbff363b69feb205fc61443dcee3758f4e111144",
  "sensitivity": {
    "block_size": [2, 100],
    "seed": [1, 2, 3, 4, 5],
    "device": "cuda",
    "num_trajectories": 10000,
    "num_points_per_trajectory": 100,
    "noise_scale": 0.1,
    "n_layer": 2,
    "n_head": 1,
    "n_embd": 32,
    "input_dim": 2,
    "attention_alpha": 0.0,
    "bias": true,
    "dropout": 0.0,
    "n_steps": 20001,
    "lr": 0.001,
    "lr_schedule": {
      "multiply_by": 0.1,
      "at_step": 10000
    },
    "prob_freq": 100,
    "loss_mask": "all",
    "batch_size": 128,
    "effective_batch_size_formula": "batch_size * 100 // block_size",
    "optimizer": "torch.optim.AdamW",
    "optimizer_betas": [0.9, 0.999],
    "optimizer_epsilon": 1e-8,
    "weight_decay": 0.0,
    "probe_sample_size": 1000,
    "initialization": "released_shape_dependent_same_seed"
  },
  "repeatability": {
    "reference_seed": 1,
    "new_repeat_is_aggregate_member": false,
    "maximum_primary_family_score_absolute_difference": 0.01,
    "maximum_primary_gap_absolute_difference": 0.02,
    "stop_before_other_seeds_if_exceeded": true,
    "checkpoint_byte_identity_reported_but_not_required": true
  },
  "seed_aggregate": {
    "members": "original seed 1 plus new seeds 2, 3, 4, 5",
    "per_seed_rule": "original K3 paper-style endpoint decision rule",
    "classification": {
      "consistent_support": "5 of 5 seeds satisfy the original support rule",
      "consistent_non_support": "0 of 5 seeds satisfy the original support rule",
      "seed_sensitive": "1 to 4 of 5 seeds satisfy the original support rule",
      "execution_unstable": "the seed-1 repeatability gate fails"
    },
    "report": [
      "all per-seed endpoint family scores",
      "all per-seed directional gaps",
      "support and refutation counts",
      "median and full range across five seeds"
    ],
    "no_population_confidence_interval_claim": true
  },
  "local_diagnostics": {
    "fixed_layer": "after_ln_f",
    "compare_against": "paper per-target best of thirteen sites",
    "held_out_bootstrap_unit": "orbital_identity",
    "endpoint_bootstrap_pairing": "independent because endpoint sampled identity sets differ",
    "bootstrap_resamples": 5000,
    "bootstrap_seed": 8497,
    "confidence_level": 0.95,
    "scope": "conditional probe-measurement uncertainty, not training-seed uncertainty"
  },
  "controlled_common_initialization": {
    "status": "not_authorized_by_this_config",
    "warranted_only_if": "repeatability passes and seed aggregate is seed_sensitive",
    "requires_new_config_and_paid-compute approval": true
  }
}

````


````markdown title=k3_protocol.md
# K3 context-length crossover protocol

Status: implementation protocol; no scientific K3 verdict exists until all seven
confirmatory CUDA runs complete, every source bundle is independently verified,
and the crossover decision below is evaluated against the sealed evidence.

Canonical source config: `configs/k3_context.json`
**Canonical config SHA-256:** `387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e`

This document is the single source of truth for what K3 claims, how the seven
runs are executed and verified, and the exact decision rule that converts probe
evidence into a verdict. It is written before any confirmatory run so that no
rule can be tuned to a result.

---

## 1. Claim and paper scope

**Claim (Section 4, Figure 6).** Context length selects the learned world
model. A short context (block size 2) induces a **Newtonian** representation:
linear probes recover gravitational-force quantities at high R² (paper reports
≈ 0.999). A long context (block size 100) induces a **Keplerian**
representation: linear probes recover orbital-geometry parameters at high R²
(paper reports ≈ 0.998). Between these endpoints there is a **phase
transition** (Figure 6c): Newtonian probe quality falls as context grows,
Keplerian probe quality rises.

**Claim-bearing target.** The crossover in probe quality between the Newtonian
endpoint (block size 2) and the Keplerian endpoint (block size 100), together
with the monotone-ish transition across the swept block sizes
`{1, 2, 5, 10, 20, 50, 100}`.

**Not claimed.**

- Exact reproduction of the paper's scalar R² values. The paper's numbers are
  descriptive anchors (≈ 0.999, ≈ 0.998, ≈ 0.9), not acceptance thresholds.
- Figure 6(d) as a claim. The mean-distance-error-by-context-length panel is
  recorded as a diagnostic only; it is not part of the verdict.
- Training-seed generality. All results are conditional on seed 1 and the
  pinned `data_cv` realization, exactly as with K2.
- Any causal/mechanistic interpretation beyond "linear probes recover these
  quantities from these activations."

## 2. Endpoint selection (predeclared, before results)

The confirmatory grid is the seven block sizes `{1, 2, 5, 10, 20, 50, 100}`.
The **claim-relevant endpoints** are fixed now, not after seeing data:

- **Newtonian endpoint = block size 2.** This is the smallest block size for
  which the paper names a force-probe value (R² ≈ 0.999) and is the smallest
  context at which a Newtonian (second-order) readout is mechanistically
  meaningful. Block size 1 is trained as part of the transition grid but is
  **not** the Newtonian endpoint.
- **Keplerian endpoint = block size 100.** This is the largest block size and
  the one for which the paper names a geometry-probe value (R² ≈ 0.998).

Block sizes `{1, 5, 10, 20, 50}` form the transition curve. They are required
for the crossover-shape assessment (Section 7) but are not decision endpoints.

## 3. Sealed data provenance (`data_cv`)

K3 trains on an external dataset that the upstream repository does **not**
ship; it must be generated. This is K3's principal new provenance surface and
is sealed as follows.

1. **Generator.** `generate_kepler_cv.py` from the pinned upstream commit. It
   draws 20,000 Kepler trajectories with legacy NumPy `RandomState` seeded
   `seed = 1` plus a per-chunk offset (`seed + chunk_seed_offset`), integrates
   the two-body ODE with `scipy.integrate.solve_ivp`, and writes chunked
   `trajectories_chunk_*.pt`, `orbital_params_chunk_*.py`,
   `euler_error_chunk_*.pt`, and `metadata.pt`. Euler-error arrays are retained
   as generator diagnostics but are not claim inputs.
2. **Regenerate, never trust a download.** The output parent must already exist;
   the harness resolves it once, pins its directory identity with an open file
   descriptor, and uses descriptor-relative existence checks, partial creation,
   `fsync`, and no-replace rename throughout publication. The new partial is
   immediately opened and identity-checked; generation, semantic reload,
   manifest writing, and file/directory `fsync` run with the process working
   directory anchored to that open partial under a process-wide lock. The
   original working directory is restored by descriptor. The harness never
   recursively creates the output hierarchy. It authenticates the pinned
   generator, generates into the unique sibling partial, records the SHA-256 of
   every produced file and the dataset's aggregate manifest hash, semantically
   reloads those authenticated bytes, and only then publishes the containing
   directory with a kernel atomic no-replace rename. Failed preparation or
   publication preserves the partial directory for inspection; rollback after a
   post-publication parent-`fsync` failure is itself parent-`fsync`ed before the
   harness claims durable preservation. The published `dataset_manifest.json`
   and `preparation.json` seal dataset and source provenance.
3. **Pin.** The dataset manifest hash is embedded in the sealed run evidence.
   Every confirmatory run must load a `data_cv` whose manifest hash equals the
   pinned value. Any mismatch aborts the run before training.
4. **Split.** The released code splits the loaded trajectories 50/50 into
   train/test by index order (`[:N//2]`, `[N//2:]`). With 10,000 trajectories
   requested it loads 20,000 and takes the first 10,000 as train and the next
   10,000 as test. This exact split rule is part of the sealed protocol and is
   recorded in each run's `data_manifest`.

## 4. Sealed training protocol (per block size)

Each of the seven block sizes is trained independently in a fresh process on a
single-use GPU container. All share the sealed hyperparameters from
`configs/k3_context.json`:

- `num_trajectories = 10000` (so 20,000 loaded, 10,000 train / 10,000 test);
- `noise_scale = 0.1`;
- `n_layer = 2`, `n_head = 1`, `n_embd = 32`;
- `n_steps = 20001` (inclusive updates);
- `lr = 0.001`;
- `prob_freq = 100`;
- `loss_mask = "all"`;
- `seed = 1`;
- `batch_size = 128` **in the config**, with the released-code scaling
  `effective_batch_size = batch_size * 100 // block_size` applied inside the
  runner. This yields, per block size `{1,2,5,10,20,50,100}`, effective batch
  sizes `{12800, 6400, 2560, 1280, 640, 256, 128}`. The scaling is part of the
  sealed protocol and is recorded in each run's provenance.

Shared invariants across all seven runs:

- identical pinned `data_cv` manifest hash;
- identical clean Git identity and harness hashes (as with K2/K4);
- identical initial data identities and split rule.

Unlike K2 there is **no shared initial model-state hash requirement across
block sizes**, because model shape depends on block size. Instead each run
records its own initial model-state hash, and the verifier recomputes it.

## 5. Probe evidence (the new subsystem)

Probes are evaluated on a sampled set of training trajectories at every
`prob_freq` boundary during training, and at the final step. Two families are
computed.

### 5.1 Newtonian (force) probes

Targets (released `probe_targets`): `F_magnitude`, `F_direction_x`,
`F_direction_y`, `Fx`, `Fy`, `r`, `inv_r`, `r_squared`, `inv_r_squared`,
`inv_r_cubed`, `x`, `y`.

The **claim-relevant Newtonian targets** are predeclared as
`{F_magnitude, Fx, Fy}` (matching `configs/k3_context.json`). The remaining
force-related quantities are diagnostics.

### 5.2 Keplerian (geometry) probes

Targets (released `probe_targets`): `e`, `a`, `b`, `c`, `average_radius`,
`LRL_x`, `LRL_y`, `LRL_magnitude`, `LRL_angle`, `n_x`, `n_y`, `1/a`, `1/a^2`,
`1/b`, `1/b^2`.

The **claim-relevant Keplerian targets** are predeclared as
`{a, b, LRL_x, LRL_y}` (semi-major axis, semi-minor axis, LRL components;
matching `configs/k3_context.json`). The rest are diagnostics.

### 5.3 Two probe schemes, both recorded

- **Paper-style (in-sample / resubstitution).** Linear `LinearRegression` probe
  fit and scored on the *same* activations, matching the released code. These
  values are explicitly labelled `in_sample_r2` and are the values comparable
  to the paper's Figure 6.
- **Independent-split (held-out).** Probe fit on training-trajectory
  activations and scored on held-out trajectory/orbital identities. Recorded
  separately as `held_out_r2`. The held-out split reuses the paper-style
  sequence-row sample-index vector against the equally sized test sequence
  table. This preserves disjoint global orbital identities without consuming
  another global RNG draw; any unequal train/test sequence-table size is a
  protocol error.

For each target the released code reports both an all-positions R² (`r2`) and
a last-state R² (`r2_last`). Both are persisted. The claim uses the
**last-state** values (`r2_last`): the released Figure 6 notebook sets
`postfix = '_last'` for every probe plot including the phase-transition panel,
so last-state is the paper-comparable statistic. All-positions values are
diagnostic.

Confirmatory probe construction accepts only a loader-authenticated `K3Dataset`
handle; loose trajectory and orbital-parameter arrays are smoke-only. Chopped
sequence tensors and their identity/start mappings carry a preparation-issued
content capability and are re-authenticated before training or probing. Both
training and the probe callback use private byte-identical snapshots after that
boundary, including copied orbital-parameter rows, so caller mutation after
validation cannot alter the executed update stream or persisted evidence.

### 5.4 Layer reduction

Probes run at every hooked activation site (attention output, after attention
merge, MLP output, after MLP merge, MLP hidden, input embed, after positional
embedding, after final LayerNorm).

For the **paper-style scheme**, each claim-relevant target's summary is the
maximum `in_sample_r2_last` across all hooked sites, matching the released
Figure 6 code. The crossover family score is the mean of those best-layer
target values — exactly the paper's Figure 6c construction
(`Newton_score = mean(F_magnitude, Fx, Fy)`, `Kepler_score = mean(a, b, LRL_x,
LRL_y)`). This is the only layer reduction consumed by the primary decision
rule.

For the **held-out scheme**, the layer is selected separately for each target
using the maximum **training-split** `r2_last`; `held_out_r2_last` is then
reported at that fixed layer. Held-out scores never choose their own layer, so
the secondary report has no held-out-score selection optimism. It remains
secondary and non-verdict-bearing. Exact ties are broken by the first tied
site in canonical `hook_inventory` order, and the complete ordered set of tied
sites is persisted.

The minimum across targets is recorded as a conservative diagnostic. All-layer
training and held-out values, selected layer names, and selection scores are
persisted.

## 6. Per-run evidence bundle

Each block-size run promotes a single verified bundle containing at least:

- `config.json` — the sealed per-run config and provenance;
- `summary.json` — run-level summary incl. final paper-style per-target
  best-layer R² tables, held-out per-target train-selected-layer R² tables, and
  the run's data manifest hash;
- `evidence.npz` — full probe time series: for every hooked site, target,
  scheme, and `prob_freq` step, the R² value, exact sample indices, orbital
  identities, start-position mappings, and diagnostic sample vectors; plus
  final-step raw activations, target arrays, and per-target layer-wise R²
  arrays. Historical raw activations are not retained and historical curves
  remain descriptive producer evidence.

**Pre-result execution note.** Non-final historical checkpoints may fit all
probe targets for one layer in a single multi-output
`sklearn.linear_model.LinearRegression` solve instead of repeating the same
design-matrix factorization once per target. The estimator, inputs, targets,
R² definitions, sample/RNG schedule, and output schema remain unchanged, and
an overdetermined differential fixture must match the released single-target
path within `rtol = 1e-10`, `atol = 1e-6`. The final checkpoint must still use
the released single-target fitting path and pass the independent final replay
at its existing `rtol = atol = 1e-10`; only that replayed final checkpoint may
feed the K3 summary and verdict. This note was added after a non-verdict runtime
profile and before any successful confirmatory K3 evidence existed.
- `checkpoint.pt` — final model state, loadable only with
  `torch.load(..., weights_only=True)`;
- `diagnostic.png` — probe-curve figure;
- `artifacts.json` — the bundle manifest (entry set, byte counts, SHA-256).

As with K2/K4, a hidden partial self-verifies before promotion; promotion is
atomic; the persisted copy is re-verified after promotion.

## 7. Crossover decision rule (predeclared)

K3 has **no bootstrap inferential layer**. The verdict is a deterministic
comparison of the sealed per-block-size best-layer probe values. Let:

- `N(b)` = Newtonian support at block size `b`, defined as the **mean** of the
  best-layer `r2_last` over the claim-relevant Newtonian targets
  `{F_magnitude, Fx, Fy}` under the **in-sample** scheme (the paper's Figure 6c
  `Newton_score`).
- `K(b)` = Keplerian support at block size `b`, defined as the **mean** of the
  best-layer `r2_last` over the claim-relevant Keplerian targets
  `{a, b, LRL_x, LRL_y}` under the **in-sample** scheme (the paper's Figure 6c
  `Kepler_score`).

The per-target best-layer values feeding each mean, the per-target minima, and
the full all-layer tables are persisted as diagnostics. Using the paper's mean
family score keeps the verdict directly comparable to Figure 6c; the
secondary per-target minimum guards against a crossover carried by one strong
probe while the others collapse, and is reported alongside.

### 7.1 Quality bar

A representation is "present" only if its family score clears a predeclared
quality bar. The paper anchors are ≈ 0.999 (Newtonian) and ≈ 0.998
(Keplerian); the diagnostic low end is ≈ 0.9. The bar is fixed at:

- **HIGH = 0.90.** A family score ≥ 0.90 means the representation is
  materially present. This matches the paper's own "partially captures (R² ≈
  0.9)" language for context 100 and is well below the endpoint anchors, so it
  cannot be accused of being set to force a pass.

### 7.2 Verdicts

Let `N2 = N(2)`, `K2_ = K(2)`, `N100 = N(100)`, `K100 = K(100)`.

- **verified** iff **all** of:
  1. `N2 ≥ 0.90` — Newtonian representation present at the short endpoint;
  2. `K100 ≥ 0.90` — Keplerian representation present at the long endpoint;
  3. `N2 − N100 ≥ 0.20` — Newtonian support **falls** materially from block 2
     to block 100;
  4. `K100 − K2_ ≥ 0.20` — Keplerian support **rises** materially from block 2
     to block 100.

  The 0.20 gap is the materiality threshold for the crossover direction; it is
  large enough that both-ends-high noise (e.g. all four values ≈ 0.95) cannot
  satisfy it, directly addressing the sealed rule that "high probe scores at
  both endpoints without a crossover do not verify the claim."

- **refuted** iff the representation that should be present is absent **or**
  the crossover runs the wrong way:
  - `N2 < 0.50` (Newtonian essentially absent where the paper reports 0.999); or
  - `K100 < 0.50` (Keplerian essentially absent where the paper reports 0.998); or
  - `N100 − N2 ≥ 0.20` (Newtonian rises with context — wrong direction); or
  - `K2_ − K100 ≥ 0.20` (Keplerian falls with context — wrong direction).

- **inconclusive** for every other finite outcome, including: representations
  present but the crossover gap below 0.20, borderline quality between 0.50 and
  0.90 with a weak gap, or any missing/failed/unverifiable source run.

### 7.3 Transition-shape assessment (descriptive)

The full `{1,2,5,10,20,50,100}` curves for `N(b)` and `K(b)` are reported
descriptively to characterize the phase transition (Figure 6c). No monotonicity
or specific midpoint location is required for the verdict; the endpoints and
their directional gaps carry the claim.

### 7.4 Secondary held-out report

The `held_out_r2` scheme is the stricter test and is reported alongside. For
each target, its layer is chosen using training-split `r2_last` only and its
held-out score is then read at that fixed layer; no held-out score participates
in layer selection. If the in-sample scheme yields `verified` but the held-out
scheme does not show the crossover direction at the endpoints, the verdict is
recorded as **verified (in-sample) / not-replicated (held-out)** rather than
silently upgraded. The held-out report is secondary and non-verdict-bearing;
the primary claim-comparable scheme remains the in-sample one because that is
what the paper's Figure 6 reports.

## 8. Execution and verification chain

**Verifier boundary.** Final-step probe tables are independently recomputed
from persisted final-step activations, targets, sample/identity mappings, and
estimator settings. Historical probe curves are descriptive producer evidence
protected by manifest hashes; they are not independently replayed unless the
full per-evaluation probe inputs are persisted.

At every execution and verification boundary, the complete run config is
re-authenticated against the sealed config bytes and canonical reconstruction;
caller-supplied dataclass fields are never treated as authority.
`supports_claim_verdict` is descriptive, not an authorization bit: individual
runs cannot issue a claim verdict, and only the authenticated seven-source
aggregate may do so.

1. **Dataset pin.** Generate `data_cv` in an isolated step; record and pin the
   per-file and aggregate manifest hashes.
2. **Preflight.** Single T4 container: CUDA capability, matmul, and a
   forward/backward/optimizer gate for the largest-effective-batch block size
   (block size 1, batch 12800) to catch memory/step-time hazards before any
   evidence generation.
3. **Seven confirmatory runs.** One fresh single-use T4 container per block
   size, serially (no shared-Volume races), each promoting its verified bundle.
4. **Independent source replay.** Each bundle replayed in a separate fresh
   container with training disabled; the verifier recomputes the probe R²
   tables from the persisted activations/evidence and checks every hash.
5. **Crossover evaluation.** The Section 7 rule is evaluated against the seven
   verified final-step summaries by a sealed evaluator that reads only verified
   bundles.
6. **Final replay.** The crossover evaluation is replayed in a fresh
   container, mirroring K2's final-seal pattern.

Every verification is receipt-recorded with artifact SHA-256, container ID,
and pass/fail counts, exactly as with K2.

## 9. Known hazards

- **Batch scaling.** Block sizes 1 and 2 use effective batches 12800 and 6400.
  Preflight must confirm memory and step-time headroom; a block size that
  cannot train at its sealed batch on a T4 is a protocol blocker, not a licence
  to silently change the batch.
- **Stochastic probes.** The released code probes on a `torch.randint` sample
  of training trajectories each eval. The sampling seed/indices must be
  recorded per eval step so the verifier can reproduce the exact activations
  sample; otherwise probe R² is not independently recomputable.
- **Held-out probe split.** The held-out scheme scores probes on held-out
  trajectories, which for chopped block sizes map back to orbital identities.
  The mapping from chopped sequence to orbital identity is part of the sealed
  evidence and must be recorded for verification. It reuses the paper-style
  sequence-row indices on the equal-sized test table and consumes no additional
  global RNG draw.
- **`weights_only` loading.** Orbital-parameter chunks are stored as Python
  source (`.py`) and trajectory chunks as tensors; only tensor payloads are
  loaded with `torch.load(weights_only=True)`, and any metadata requiring a
  wider unpickler must use a narrow, enumerated allowlist, never an open one.

````


````json title=sensitivity-final-producer.json
{
  "candidate_process": "fresh-cpu-process-a",
  "classification": "consistent_non_support",
  "dataset_aggregate_sha256": "4c7f1e55618ab86f176244cebbff363b69feb205fc61443dcee3758f4e111144",
  "mode": "sensitivity-final-producer",
  "passed": true,
  "project_bundle_sha256": "9350c4cbb009ccd4c81d1e9a535a1f2c68ba6afcd53e82c6a1c669ff41c115f7",
  "project_commit": "33db394420be658aa37ee83d4f4e1b4dc7f80ad3",
  "recovery_executor_commit": "31d83ab51479317abb1ec6062fdf2403d8fe2cf1",
  "recovery_mode": "minimal-local-aggregate-selector-repair",
  "recovery_script_sha256": "721d86979e35446b6f3bec95397d047e3063691b32086d5706239a50b58a60d0",
  "run_id": "k3-sensitivity-20260811t180833z-33db394",
  "sensitivity_artifact_sha256": {
    "1": {
      "100": {
        "artifacts.json": "f331e04d6aa15e19e164e58e14fa89ef317ffcfb623e4a006e40dc559a244d14",
        "checkpoint.pt": "f772abfd5d0303e77163966573bd3690ccb1fa2c3449a2c4a5054db7e09a70c7",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "d79fc3feb07af307e1fa8449d4606dabd3f037193ba1bdb0c702b097719bd1a7",
        "evidence.npz": "d7a990b2f7b7dd9d37111af014d9fc90bd3dcdca685570c22ae325bacd3e0af0",
        "summary.json": "2d769976aaa63c7eba89dde50d9450c0c73b731f7c07176cfa2c4d7ac99cf501"
      },
      "2": {
        "artifacts.json": "1e9d995111243a973df263ba38705c63a8df1a5da5b8d0af833d7a260fcc8f89",
        "checkpoint.pt": "198eb1b7c3e14c781d4ebe8c11fc629c8c22c092e150088faa875c6bec49dc8a",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "19e06bc441173b8ce695a44330d697fe725199782c6619695bb7c9f0d06f578d",
        "evidence.npz": "53847051e5451f8221c043d0dc6c0fc082bc2716ad3f22488d3172fedbc82c9a",
        "summary.json": "ead1b77c3ec2452de170085d5d7ce325cb2c95235da4f9d234b5a297978c1881"
      }
    },
    "2": {
      "100": {
        "artifacts.json": "68029309c95878e2ef88d0c0b4c2cb2b8442626130d366ce3a31f4dd32464c3a",
        "checkpoint.pt": "426dd0baf456c59e3ee1ecb54b634bdd08ad2d888f7691b13e2bbf29cdfe6d73",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "e7ff9284662c9155c4a74aeb25f398f9ffd314eaf08079885a0083eb89f53016",
        "evidence.npz": "32a341571d3c360f3d10487759aeb1df4e3478aa70d0223cce8619cc5c953145",
        "summary.json": "f7d6a14e22833a533bb1d2a713084d8d13b082810f4e322f1f67dc24e4948821"
      },
      "2": {
        "artifacts.json": "1a8f8b53d9cb7995c407c1b73ed8f98634693011e059e6f27792a9e6c9550cea",
        "checkpoint.pt": "294093bdae390a10defc7756e7331d2638c2321f78831e5443dc6cf3a4173035",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "78960f5c8a427b98bfb066b90250500264336ad134e1faeba5fe5a1c628dc42d",
        "evidence.npz": "1f1a11f91a0c03354cc0548e9d051e45e37a91701b6be1f41d281dee82a1cc3e",
        "summary.json": "73ece5f8bb754c8d9b510a59678b25562eac9b3515a06dac35d65a093f479158"
      }
    },
    "3": {
      "100": {
        "artifacts.json": "0155e9da779b69e42da3143525903d841c0d5b0f82f48651913b1e83a1673951",
        "checkpoint.pt": "9685bbc120529412bc5b58c9795920893041e49aa030077d3ce751ebb9a8392d",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "d39faeb244caef0d0b43cfa9bf2ce82f4e9929d8f8c9752ac152bb3681749e99",
        "evidence.npz": "54579e25d6f9eaef37534e092ff9f778266e927f2d449629ffa0e1e81671ebb5",
        "summary.json": "c17dd5c68891a6dd1fff0e17faefcc5f39cfd2bd2698db3a0db4b6d9beceea20"
      },
      "2": {
        "artifacts.json": "ac4ccc6583743a86d37d0194de80f5dbc5638cd281045d9a90d83bc05157c422",
        "checkpoint.pt": "8c89ebcf67e2dde7278578192f086343a406fd4a38a30ce87c09c7f2242e8b7f",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "6be17acf5bb361ace7c027c1e36701efed44bd979609d4a4d68d74c23483a98c",
        "evidence.npz": "6e8407677ba3c785608332895cb7fa4c5a2d1cfde11557a0ef182a4dd4cdca13",
        "summary.json": "b59aa4fc7c7aceb2cd22c1c2961507efd2dbc124d507e37e1eb41e391d1463c8"
      }
    },
    "4": {
      "100": {
        "artifacts.json": "73b0b7392a458e14f73e8f0498abeb48dbc8af36665edd352c8b12e94eefecb1",
        "checkpoint.pt": "d1517b6f5d19170dc6969e8825cf5389a1948c32199cb62ed537611f576f7dd9",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "96b2b9c5963797441f101a25a40132cd32ce32f47226db56acaf18488b3b67d4",
        "evidence.npz": "4767dde7434d7d60c6afe70ecedcc777259276c0cd2290d8dece511dcea4987f",
        "summary.json": "1517ac83fe764ebccba8e9fd2a4cbdaee8cde43b69fe4353cb4562383bac85c9"
      },
      "2": {
        "artifacts.json": "4fbd2f7f3301c6d25c119cb7de4a18df35910983464f5aac260a7ca40f749a41",
        "checkpoint.pt": "ab048cf99fd77e672635a6fc7120483d8c20add54c3708f6626d429cff0fc90b",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "7bdb9c328df84ad268a82ee5ebf16da1b7fc62958dbe846e42bbe4ed83aad6e3",
        "evidence.npz": "966fdbebfe1c2946d13cbd2b72f1bee18dfeb9022f4bcafd069a8007b24ef771",
        "summary.json": "9f2b3b231ac5fda4ba7c68f1d5c32d72019d4698a2b74a2cfc772b64765ddf52"
      }
    },
    "5": {
      "100": {
        "artifacts.json": "c55ef3be82002bf0948b0223bc64835b869b64134551c6352d5a14fcb6a7a71d",
        "checkpoint.pt": "23bb7eb3d1b01a097dbe4d06d1dc4ae40f202329f6601df199e72ae556e32dc7",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "4821c8e1b9e32139dedb32bfc5aa1f47a274a7c4d03cae1fbdef7bdeb46111f7",
        "evidence.npz": "76d75b92b3676e321bb205f930039a19b87d28a48bd0bf2681267912f23fc94b",
        "summary.json": "c8e5c73ae04ca6d3c6ccb256410131dadf61a9925371db1ae96bbc324d96576c"
      },
      "2": {
        "artifacts.json": "3d7909792b463e0a807a36f0bbae0f69a78a01238d71814ba3831fdcebded415",
        "checkpoint.pt": "ce3aef4d92251df98865660fef0ef4486ae014710eea8dd34e1f3d650d93f106",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "74d00480be496a94a07a282a225b7884bee09b958011132af34b0f9d9c03ff5d",
        "evidence.npz": "7437e6652d5b45dea790df543793a8b1d2cf552ebfa2e008db2555a53a3212c0",
        "summary.json": "4189808e967fa9bdc2777d2f785d3a44fea6cbe826c476874d620c6a87c2199d"
      }
    }
  },
  "sensitivity_report_sha256": "d9eebb677b47196d4fe822c8d988bbae2a330601e3c1dd66c1c60f570442bbb0",
  "supports_claim_verdict": false
}

````


````json title=sensitivity-final-verifier.json
{
  "candidate_process": "fresh-cpu-process-b",
  "classification": "consistent_non_support",
  "dataset_aggregate_sha256": "4c7f1e55618ab86f176244cebbff363b69feb205fc61443dcee3758f4e111144",
  "mode": "sensitivity-final-verifier",
  "passed": true,
  "producer_receipt_sha256": "481b1ada47ff60a1fd303b4ee017b0ece6ed5abf082f77c4f3955a1e586a72d8",
  "project_bundle_sha256": "9350c4cbb009ccd4c81d1e9a535a1f2c68ba6afcd53e82c6a1c669ff41c115f7",
  "project_commit": "33db394420be658aa37ee83d4f4e1b4dc7f80ad3",
  "recovery_executor_commit": "31d83ab51479317abb1ec6062fdf2403d8fe2cf1",
  "recovery_mode": "minimal-local-aggregate-selector-repair",
  "recovery_script_sha256": "721d86979e35446b6f3bec95397d047e3063691b32086d5706239a50b58a60d0",
  "run_id": "k3-sensitivity-20260811t180833z-33db394",
  "sensitivity_artifact_sha256": {
    "1": {
      "100": {
        "artifacts.json": "f331e04d6aa15e19e164e58e14fa89ef317ffcfb623e4a006e40dc559a244d14",
        "checkpoint.pt": "f772abfd5d0303e77163966573bd3690ccb1fa2c3449a2c4a5054db7e09a70c7",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "d79fc3feb07af307e1fa8449d4606dabd3f037193ba1bdb0c702b097719bd1a7",
        "evidence.npz": "d7a990b2f7b7dd9d37111af014d9fc90bd3dcdca685570c22ae325bacd3e0af0",
        "summary.json": "2d769976aaa63c7eba89dde50d9450c0c73b731f7c07176cfa2c4d7ac99cf501"
      },
      "2": {
        "artifacts.json": "1e9d995111243a973df263ba38705c63a8df1a5da5b8d0af833d7a260fcc8f89",
        "checkpoint.pt": "198eb1b7c3e14c781d4ebe8c11fc629c8c22c092e150088faa875c6bec49dc8a",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "19e06bc441173b8ce695a44330d697fe725199782c6619695bb7c9f0d06f578d",
        "evidence.npz": "53847051e5451f8221c043d0dc6c0fc082bc2716ad3f22488d3172fedbc82c9a",
        "summary.json": "ead1b77c3ec2452de170085d5d7ce325cb2c95235da4f9d234b5a297978c1881"
      }
    },
    "2": {
      "100": {
        "artifacts.json": "68029309c95878e2ef88d0c0b4c2cb2b8442626130d366ce3a31f4dd32464c3a",
        "checkpoint.pt": "426dd0baf456c59e3ee1ecb54b634bdd08ad2d888f7691b13e2bbf29cdfe6d73",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "e7ff9284662c9155c4a74aeb25f398f9ffd314eaf08079885a0083eb89f53016",
        "evidence.npz": "32a341571d3c360f3d10487759aeb1df4e3478aa70d0223cce8619cc5c953145",
        "summary.json": "f7d6a14e22833a533bb1d2a713084d8d13b082810f4e322f1f67dc24e4948821"
      },
      "2": {
        "artifacts.json": "1a8f8b53d9cb7995c407c1b73ed8f98634693011e059e6f27792a9e6c9550cea",
        "checkpoint.pt": "294093bdae390a10defc7756e7331d2638c2321f78831e5443dc6cf3a4173035",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "78960f5c8a427b98bfb066b90250500264336ad134e1faeba5fe5a1c628dc42d",
        "evidence.npz": "1f1a11f91a0c03354cc0548e9d051e45e37a91701b6be1f41d281dee82a1cc3e",
        "summary.json": "73ece5f8bb754c8d9b510a59678b25562eac9b3515a06dac35d65a093f479158"
      }
    },
    "3": {
      "100": {
        "artifacts.json": "0155e9da779b69e42da3143525903d841c0d5b0f82f48651913b1e83a1673951",
        "checkpoint.pt": "9685bbc120529412bc5b58c9795920893041e49aa030077d3ce751ebb9a8392d",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "d39faeb244caef0d0b43cfa9bf2ce82f4e9929d8f8c9752ac152bb3681749e99",
        "evidence.npz": "54579e25d6f9eaef37534e092ff9f778266e927f2d449629ffa0e1e81671ebb5",
        "summary.json": "c17dd5c68891a6dd1fff0e17faefcc5f39cfd2bd2698db3a0db4b6d9beceea20"
      },
      "2": {
        "artifacts.json": "ac4ccc6583743a86d37d0194de80f5dbc5638cd281045d9a90d83bc05157c422",
        "checkpoint.pt": "8c89ebcf67e2dde7278578192f086343a406fd4a38a30ce87c09c7f2242e8b7f",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "6be17acf5bb361ace7c027c1e36701efed44bd979609d4a4d68d74c23483a98c",
        "evidence.npz": "6e8407677ba3c785608332895cb7fa4c5a2d1cfde11557a0ef182a4dd4cdca13",
        "summary.json": "b59aa4fc7c7aceb2cd22c1c2961507efd2dbc124d507e37e1eb41e391d1463c8"
      }
    },
    "4": {
      "100": {
        "artifacts.json": "73b0b7392a458e14f73e8f0498abeb48dbc8af36665edd352c8b12e94eefecb1",
        "checkpoint.pt": "d1517b6f5d19170dc6969e8825cf5389a1948c32199cb62ed537611f576f7dd9",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "96b2b9c5963797441f101a25a40132cd32ce32f47226db56acaf18488b3b67d4",
        "evidence.npz": "4767dde7434d7d60c6afe70ecedcc777259276c0cd2290d8dece511dcea4987f",
        "summary.json": "1517ac83fe764ebccba8e9fd2a4cbdaee8cde43b69fe4353cb4562383bac85c9"
      },
      "2": {
        "artifacts.json": "4fbd2f7f3301c6d25c119cb7de4a18df35910983464f5aac260a7ca40f749a41",
        "checkpoint.pt": "ab048cf99fd77e672635a6fc7120483d8c20add54c3708f6626d429cff0fc90b",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "7bdb9c328df84ad268a82ee5ebf16da1b7fc62958dbe846e42bbe4ed83aad6e3",
        "evidence.npz": "966fdbebfe1c2946d13cbd2b72f1bee18dfeb9022f4bcafd069a8007b24ef771",
        "summary.json": "9f2b3b231ac5fda4ba7c68f1d5c32d72019d4698a2b74a2cfc772b64765ddf52"
      }
    },
    "5": {
      "100": {
        "artifacts.json": "c55ef3be82002bf0948b0223bc64835b869b64134551c6352d5a14fcb6a7a71d",
        "checkpoint.pt": "23bb7eb3d1b01a097dbe4d06d1dc4ae40f202329f6601df199e72ae556e32dc7",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "4821c8e1b9e32139dedb32bfc5aa1f47a274a7c4d03cae1fbdef7bdeb46111f7",
        "evidence.npz": "76d75b92b3676e321bb205f930039a19b87d28a48bd0bf2681267912f23fc94b",
        "summary.json": "c8e5c73ae04ca6d3c6ccb256410131dadf61a9925371db1ae96bbc324d96576c"
      },
      "2": {
        "artifacts.json": "3d7909792b463e0a807a36f0bbae0f69a78a01238d71814ba3831fdcebded415",
        "checkpoint.pt": "ce3aef4d92251df98865660fef0ef4486ae014710eea8dd34e1f3d650d93f106",
        "config.json": "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d",
        "diagnostic.png": "74d00480be496a94a07a282a225b7884bee09b958011132af34b0f9d9c03ff5d",
        "evidence.npz": "7437e6652d5b45dea790df543793a8b1d2cf552ebfa2e008db2555a53a3212c0",
        "summary.json": "4189808e967fa9bdc2777d2f785d3a44fea6cbe826c476874d620c6a87c2199d"
      }
    }
  },
  "sensitivity_report_sha256": "d9eebb677b47196d4fe822c8d988bbae2a330601e3c1dd66c1c60f570442bbb0",
  "supports_claim_verdict": true
}

````


````output
{
  "classification": "consistent_non_support",
  "files": {
    "k3_crossover.png": {
      "bytes": 154359,
      "sha256": "f7114e2f64c7884bf5d55e66ee3700477676541a82e6ac533fcd6671185e2146"
    },
    "k3_final_report.json": {
      "bytes": 15015,
      "sha256": "4ac828dbef0ef6584a8d50c0209a61edd2b4a98280757f876bc92e9deb302f89"
    },
    "k3_public_evidence_bundle.zip": {
      "bytes": 182819,
      "sha256": "ceaa234306d464aa94226b6c8c5b3291d13b31222cc619bd8074908bd80e3a0c"
    },
    "k3_seed_sensitivity.csv": {
      "bytes": 738,
      "sha256": "0f4f08a250a35c0dcf044bffa303e025be04f050edf70146a4dcae981b601b96"
    }
  },
  "output_dir": "outputs/k3/k3-final-public-20260812",
  "status": "verified",
  "verdict": "inconclusive"
}

````


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_3904f8e91764", "created_at": "2026-08-12T13:33:38+00:00", "title": "Artifact: k3_seed_sensitivity.csv", "path": "outputs/k3/k3-final-public-20260812/k3_seed_sensitivity.csv", "size": 738, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/k3/k3-final-public-20260812/k3_seed_sensitivity.csv` · dataset · 738 B

https://huggingface.co/buckets/chupilka/repro-from-kepler-to-newton-artifacts#logbook-files/outputs/k3/k3-final-public-20260812/k3_seed_sensitivity.csv


---
<!-- trackio-cell
{"type": "figure", "id": "cell_e35292e6a16a", "created_at": "2026-08-12T13:45:12+00:00", "title": "K3 final crossover and five-seed sensitivity"}
-->
````html
<img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAACAQAAAM8CAYAAADK8+BmAAAAOnRFWHRTb2Z0d2FyZQBrZXBsZXItbmV3dG9uLXJlcHJvIGRldGVybWluaXN0aWMgcHVibGljIGV2aWRlbmNla5S9fAAAAAlwSFlzAAAbrwAAG68BXhqRHAABAABJREFUeJzs3QV4FFcXBuBD3BMSLLi7a4Di7u5OcW1pSwsUKBQKfynWAsWtxd29uLu7Q4IEiXvyP+cmG1Zmk02yMrv53j7bDbNjO7Z35p57boa4uLg4AgAAAAAAAAAAAAAAAAAAAItiZeoVAAAAAAAAAAAAAAAAAAAAAP1DQAAAAAAAAAAAAAAAAAAAAIAFQkAAAAAAAAAAAAAAAAAAAACABUJAAAAAAAAAAAAAAAAAAAAAgAVCQAAAAAAAAAAAAAAAAAAAAIAFQkAAAAAAAAAAAAAAAAAAAACABUJAAAAAAAAAAAAAAAAAAAAAgAVCQAAAAAAAAAAAAAAAAAAAAIAFQkAAAAAAAAAAAAAAAAAAAACABUJAAAAAAAAAAAAAAAAAAAAAgAVCQAAAAAAAAAAAAAAAAAAAAIAFQkAAAAAAAAAAAAAAAAAAAACABUJAAAAAAAAAAAAAAAAAAAAAgAVCQAAAAAAAAAAAAAAAAAAAAIAFQkAAAAAAAAAAAAAAAAAAAACABbIx9QoApCfLl6+iiMgIjeEd2relTJkymWSdzJHctqPc1scSrFr9L4WGhmoMb92qJXl7ZzPJOgGA4c5hXEeNB9saAHAdAEuC4xnAfM9HY5+/MTExdO/efbp3/wEFBgRQeITqsgsWLEAN6tfT+3IBAAAA5CBDXFxcnKlXAozv0OEj9OjRY43hjg4O1Lt3z2Sn37x5K73395f8zMvTkzp2bJ/47xs3btLpM2e1zsvW1pacnJzIzc2V8uXNSwUK5CcHBweyRHnzF6HAwECN4cePHqJSpUqaZJ3Mkdy2o9zWxxIULV6a3r17rzF87+7t5ONTxSTrBACGO4dxHTUebGsAwHUALAmOZwDzPR+Ndf5GR0fTvPl/0+LFy+jN27dax2vTuhUtW7pQb8sFAAAAkBNkCEin1q/fRNu279AY7umZMdmAgMm/TqU5c+dJfsbTb9+6SWUYBwOM+3mizutmZ2dH1ar5UOeOHah9+7ZkZSWPni3u3b9PR48e1xiePXt2atWyuUnWCQAAANIPlEUAAHBNBECZASBlWQG6de8tGkYBAO43AQDSMwQEQIroEgxQsmSJNG3VyMhIOnbshHjN/3sRrflnBeXMmdPke+rKlWuSgQ3Vq1VFQAAAAACgLAIAYES4PwPA+QGQnJWr/kEwAADKVgAAgIAAkFswgLqbN29RsxZt6OSJ/8jN1VWv8wYAAAAAAAAAAADLDQiQwl2VNmrUgLJmzUIZMmQQw8qULmXktQMAAAAwHmQIgDQHA2TMmJG2bdmoUzBAjhzZKXeuXOTl5Umenp4UFR1Nr16+ogsXL1FERITkNC9fvqI5c/6kCePHYW8BAAAAAAAAAABAkoKDQ+jOnbuSn/2zejnVq1sHWxAAAADSDQQEQJqDAbZv3UilSpXUOn2FCuVpyaIFVMWnMuXMkUNyHD+/NzR+wiTaum275Ofbtu9EQADIVt8+PSksPFxjuFcmL5OsDwCAucF1FNsaAAAAZQgA0Kf3799TXFycxnArKyuqVbMGNjYAAACkKwgIAIMGA7DKlSqKV1K8vbPRooXz6PadO3T//gONz1+8eEmRkZFkZ2eHPQayg+wVAAC4jpoL/GYBAIAlwe8aAGgj1XCDOTo6kI0NHokDAABA+oLSD6Shm4ANyQYDpIS1tTU1bFBfMiCAI3pDQ0O1BgQsWbqcoqOjNYa3b9eWMmfOlOp14tRix0+cFH9fuXJNchxfPz/6e+Fiyc/6fd2HbG1tU7zcBw8f0t279+mD/wdydXWhIkUKi22t6NcspWJjY8V3efb8OX3+HEBRkZHk6eVFOXPmEH2kmeJG6OXLl3Tv3gP69OkTBQYFie+ZKVMmypY1KxUtWkQcD4bAx9GjR4/pzZu35P/hA4WHhVNsXCy5uDiTm6sbFS5ciPLnzycixnW1fPkqiojU7PKiQ/u24jvperwqjx8VFUXnzl2gFy9finXJkzsXVapUUevxFBMTQxcvXabnz59TWFg4eWfLRlWqVCIPDw+S2zHz/r0/Xbx4id69e0eOTo6U3Ts7Va5ckezt7cnU0nJc6nocPH36jO7duy+uHRzo1KJFM63ZUxgfK7dv3xHHQvy+iCJ3D3fKkjkzlSlbmtxcXVP1Xfn7PXjwkJ4/f0HBwcHimON58fXdI6OHWCcO1jL1PPW1HV77+tLOnbs1hmfM6EGdO3VMdvlbt+2gt2/fagzn360CBfIb7Xwy1HFm6nM4pddRQ20HY/xepvQ6o++ySEq3taGvS7quj77LRuZQbrh58xY9fvKUPn74KK6hxYoVpWJFi8hmGcY8h0y5H3S9jhjyN9BUUnt8BAYG0pq16yU/GzSwv+R5y/d7CxctkZymR/duYl+b8v7MnH5/5HyvIYd7MWP/7hjz2mCM88NQ9ybGmr+x91t6Ox/lgO9VNm/ZKv5+9+695DhRUdGS50Fy5WFTlIENdV+nj2PckL/36aXsLIdjqkjRInT/3n2Tla0AAMB4MsRJ5U4Ci/d1v0G0bfsOjeGenhnp0YM7OgUDlC5dSu/rpW25Tk6O9OLZI603It458lJEhGah58ihfVSuXNlUr8+KFavoux9+SvX0vM7Khdm8+YuIArO640cPiYcLu/fspWnTZ9Ddu/c0xsmTJzf9OnkiNW/WVOflX7h4iRYtWkqHDh8RBXwprq6u1KxpY/r+u2/FzZ4h3b13n5YvX0m7du/RemOmWKdqVX1o4MB+VLtWTY3Pk9uO6jZv3kr79h+kW7fiC+78wC0pLi4u1LxZE+r3dV8qXz754yel66PteOXx+WZi7p/zREH748dPKp9zZdHw4UNo8KABicP4Es7jzl+wiPz8/FTG50qljh3b06+TJpCnpyeZ+ph5+PAR/Tz+Fzry31GNfeDm5kZdu3SiMT+NFg/cihYvLXmM7N29nXx8qpA5HpdXr16jyVOm0fHjJ1Q+37plg+T8Tp06Q4sWL6Fjx09QSEio5DrxNbF0qZLUu3dP6tihHTk4OCT7ffftOyCOmXPnL0g+nFL/zqVKlqDy5cvRpF/Ga30Aaoh56ns7hIWFUfGS5SggIEBj2mtXLyT5UOXz589UtHgZcbOsjCvAb9+8ovX8MsT5pO/jLCUMeQ6n9Dqq7+1g6N/LtFxnjF0WSYohrkvGLhvpwpTlhpIlS9Dqf9bQ7Dl/igxZ6goVKkgTxo+lZk2bmHwZhj6HTF1+0/U6YsjfQEMx9PHx5MlTqli5muRn7968lKzc5m2XJVsuyWlu3rhMObJnN8g1MaXM4fdHbvcapj6XTfW7Y4prgyHPD0Pdmxhr/rrS937D+Zi28zE1+Dpcr4HuZRhdlmuKMrCh7uv0eYwb8vfe0svOcjqmBg7oR4sWLyVTla0AAMB4zCvME4zCVMEA7MTJ05LDa3z1ldlFJacERycPHDSUevb6WvLBA+OoXf586bIVOkX68vwaN2khAj+0PVxiQUFBtH7DJvKpVpP+mvc3GQJHnv805mf6qkYdWrZ8ZZKVIYp1OnDwEB0/Ht+6Ia02b9kmtsPDR4+TfQDFeHvxNmnYuBn9MmkKGUtIaCi1bN2Opv72P40HdOzN27c07ueJNHjI8PjxQ0KpfccuooJO/QGdouXAunUbqGnz1vThwweTHjN801mzdn3xsFNqH/BNC0eJf1WzjripNAZjHpcHDhyiJs1aadx4SeFWwz179RXHwp69+7XeHDLelteu36Bvvv2eqteoozWaW/FAd9iIb6lbj9506vSZZG/+Fd/5zNlzNG/+3+J4MsY8DbUdHB0dRWS81LT8oDop27bt0AgGYHzDL/UA3FTX4JQcZyklx3NYH9vB0PvK1L9/+mKo65Ixy0bmUG4Ij4igzl160LejfpB82KgIzOnRsy/9NPZnyT5xjb0MQ55Dpiy/6XIdMeRvoKkY4xg0VRBEevv9kdO9hrnci+nrd8fSrg2GLgOYoowhh/2G89E8mOr4NMR9nbGPcWP83ptj2dmSjikAADA/llvDCqnCDwZMEQzABdFfp/xGV65c1fiMWx589903ZMmGjfiGNiVTIaXAD2S4paE23Pq1SdOWOs9PeR9M/GUyjRk3nvQpODiEWrZqR4uXLEtV4duUuPD951/zacYfs4yyvOHDvxWpApOzYeNmWrX6Xxo8dDgdPXo82fE5DdxPY8ab7Jg5e/Yc9erTT7KlkrqXL19Ry9btKTSJmyJzOy55+/cbMEiyQpkpL9/f358aNmpOu/fsS/FyOO1bk2YtRYS5lOUrVtFaLen8UssQ8zTkdujZo5vWcyopGzdvkRzeq2d32VyDU3KcpZQcz2F9bAdD7ytz/v1TZsjrkrHKRuZSbhg2/BsRdKOLxYuX0W/TfzfpMuRW5tTXftD1OmKo30BTMsYxaKkBAXL6/ZHbvYa53Ivp63fHkq4Nhi4DmKqMIYf9hvNR/kx1fBrqvs7Yx7gxfu/NrexsaccUAACYH+N3HA5mSV/BAJx2ed36jSot5549fyEeNPj6+mqMz+mY58yeQRUrlCdTKF6iuEjby+7ff0DHjmkWvLy9vally2aS09vZ6daHEvfdpCsuwC34exH9NVf6wUiv3v20tmjInTuXSEXMLWU5VRRHmqrjlJWlSpYUqZ/1oc/X/enKVe1RrNwvXdkypUVqyPf+/nTh/EV6++4dGfKmpGDBAqKf5oweHmRnZyceynEB+cbNW5IF4Vmz/6Ru3bpQdm9vMqTHT57oPO533/+oUwsbha3bttPP434SaS6NecxwmvYhw0ZqjT7PmzcPVatWlaytrEQ/iKIfM4lrgb4Z87gcP2FSklHfimOO37v37Kv1OMiRIzvV+Kp6fJr6O3fp0qXLGuNwv3+8PzklHG9b9QcAUjg9LKdw5y5jOPqd+4W/fv2G6HsxOYaYpyG3Q8mEdIfqwWd8fef1K1OmtMa8nj17TufPX9QYnj9fPvrqq2qyuQbrepyllFzPYX1sB0PvK31dZ4xVFpFi6OuSscpG5lJu4NZFLFMmL5EKlo8N3uec0lVqOXPm/EWNGjZIUTlZn8sw5vXOmPtB1+uIIX4DTc0Yx2BaKwhMeU00l98fud1rmMu9mL5+d0x5bdDn+WHoMoApyxhSjL3fcD4aTuYsmRPPg08fP9HGTZrB3dzfed++vTSGe2XyMvnxaaj7OmMf48YICDCnsrOcj6nceXLLsmwFAAD6h4AASBb3GaWvzADv3r8XaQiTw30RN2/elEYOHyr6YjKVKpUriRdbu26DZKEof768NG3qr3oLvOACpru7m+hP8s6du5Lj7d69l/6cM1OjgL1t+046cfKU5DRjx4ymUd+OVOl6gYMzONpVvRA7YeIkatmieZr7gOK+ko8cOar1Ydf8v+ZQ9eqqFWq8LpzKauq0/5E+FSxQgPr370vt27UR21nKvfv3qUcPzQI6t4rlSGrut9MY+Jiv6lOFPn78SP8dPUahoWEa4yg/oPPw8KB6deuIQvix4yclU3rydt21ey8NGzrIqMcMtzDi1JpSRo4YJh4cchYQBU45PnbcBDIkYx+XnH5VoVzZMuJBXWxMjHjoqPyQd9OmLXThgmbFMxsyeCD9MvFnlT749u8/SH37DaTw8HCNtH6/TplGy5YuTBzG6f34xk5d0yaNaNXKZSr7QOH+gwe0Y8duWr9ho6gUV2eIeRp6OyiyBEhlo1m/cZNkQIDUAyTFfOR0Ddb1OEspOZ7D+tgOht5X+rzOGLssYszz0RhlI3MrN3C/2Qvm/6VyTB09dpx69OyjUR7g6/DMmXNo3drVRl+Gsa53ptgPulxHDPUbKAeGPgbTeo6a8ppoDr8/crvXMMd7sbT87pj62qDP88PQZQA5lDHksN9wPupfzhw5Eo/xO3fvSd7P8fUsqfPAlMenIe7rTHGMGysjkLmUneV8TBUtUpiGDBogu7IVAADoH7oMgGSFhITQrdt3jLqlYmKixXI/BwRQetGwQX26evmcKNTNmvm7iPjs0rmj5LjcikKqQM4VMVJatmwuHqAoP1xiPH+pFNrcdcQ//66htOJWE9oesuzasUWjMkRx09C4cUM6cmgftWrZnPRh2NDBdPrUUerfr6/WB1CsaJEi9MsvP0t+dvrMOTKG4cOG0NnTx2nO7D9o9arltHXLxiRvpMqULkUXz5+iJYsX0Px5c+nUiSNUIH9+yXGvXbtu9GNmjZaUdPwQcuKEcRo3noMG9qe2bVqTIZniuORo6v37dtGRw/tFSyLeV/z3uTMnREtzxmnFpfj4VKYpv/6icnPIeH1+HP2d5DTbd+xU6aucW3dLtfKqW6eO5M0/K1K4MI3+YRRdPH+ali9brHEsGGKeht4OjI8vjupXt3XrdslW8JslUsdyi5IuEq3yTH0N1uU4Syk5nsP62A6G3ldy+f1LK0Ofj8YoG5lTucE7Wzb6e8E8jQq+OrVr0Y+jf5Cc5uChw/T27TujL8MY1ztTlt+Su44Y6jfQ1Ax9DFpqdwFy+v2R272Gud2LpfV3x5KuDYYuA5i6jCGH/YbzUb5MfXzq+77O2Me4sX7vzansbGnHFAAAmCd53GmArHGhccTIUSIq1Fg4ldGOHbuoUePmoo/E5NIV8sMFTm+k/uJUYeaAC2ZLlywUmREUuFD+62Tt2RTevHmj8m9u4XH58hXJcbmCRpt2bdtIDj948DClxadPn+jSJen1GTpkIOXKlSvJ6Tl9ZNmyZUgfOK03V+AponUfP34i+gDbsHETrVixSjyY+3vhYvG6cOGS5DyepCDFZmoVL15MVLAp32hVrlRRpNXUdpP1999/kZdXfFo7xg/ZunbtJItjhrsE4VRzuva9rtC3T08yFFMcl3zsbVz/r9iXUi1CONXbhw8ftEb7f923j9Z583ZUv3FUtNI6euxY4r857VzWLFk0xvtr/gJxLiSVPo6vRa1btdB4AGCIeRp6OzC+kW/bppXGuJwSUb2f3EuXr9Cjx481xm3SpBFlzpxJVtdgXY6zlJLjOayP7WDofSWn37+0MMb5aOiykbmVGzp37kDOzk6Sn/Xo3kXrduWUpcZchrGud6baD7pcRwzxGygHhj4GLTkgQA6/P3K71zC3ezF9/O5YyrXB0GUAU5cx1Jliv+F8lC9TH5+GuK8z9jFurN97cyk7W+IxBQAA5gldBoBOuEJ+2PBvydrKmjp0aJfqrZbRI2Niv0RcgAkNCaNXr1/RlSvXKDAwUHIa7iPR1saWJk/SnoI4qc/MQbeunSXTPXp6eop+qvz9P2h8FhgYpPJv7odSKnCCC+IXL14WfVBK4YKplAsXL4r5pfaBBK8PP/CR0rhxIzK28xcu0uLFy0Rar8+fP6d4+k+fUj5NSnXs0F5ye3NfnIp+y5Rxqi9uSaMuv5ZWO4FBxj1mnjx5qrXfce7HXZty5cqKeaSk31I5H5ctmjejEiWKJzkOp2rT9n0rV6qgdTpO4coPcaX6PL1z555Gy7MlS5erDONU8J06dxf7nPsOzJU7FxXIn0/0bc593vF+4j5stdH3PI2xHRQ31qv/WSOZHr9Bg3qJ/964cbPk8qRa6pn6GqzLcZZScjyH9bEdDL2v5Pb7l1rGOh8NWTYyt3JDxQpJb9d8+fJKlgekUsAachnGvN6ZYj/oej01xO+qqRn6GLTkgAA5/P7I7V7D3O7F9PW7YwnXBkOXAUxdxpBi7P2G81G+TH18GuK+ztjHuLF+782l7GypxxQAAJgfBASAChdnZ1EA5IcV6rjwMmTYSFGwa9++baq2HLeolOpzKCoqitZv2ETjxk2g4JAQydS7vXv1oPz5LTONUaUkCoDOzs6SDx+iY1Qrafw/fJScngMvJv4yOcXrFBYWLh7W8AOQ1Hgvsc4KefPkJmPhSpkffxpHy1esStN81PvtMoRSpUpIDndx1kxvzkqXLiU53C6hBY469Yo9Qx8znMpUmyxZNaPTFfiGk1O6awsSSgtTHJf16tVJdhxt+4JlkYjkV8aR/lI3iP5qD4853R+3gJdq8c773O/NG/FS7teOfxNatmpBP43+jnLmzKkxnb7naYztoKiwLlWqJN28eUtl+L79+8XDbDdXV/G7tG37Dsn+3zk9oOZyTHsN1uU4Syk5nsOGPN/0ta/k8vuXVsY6Hw1ZNjK3ckNS55X4PHNmyQeOHz99NOoyjHG9M+V+0PV6aojfVVMzxjGojbZAKnMhh98fud1rmNu9mL5+dyzh2mDoMoCpyxhSjL3fcD7Kl6mPT0Pc18np2qTP33tzLzub+zEFAADmx/S5yEBW7OztaPvWTVS0qGZLAEXBbfDQEbRl63a9LpfTF/Xo3pX++muO5OccjLBj5y6yVJmU0jCq4+wIujBES8ykKoPSsj7a+igzhJmz5qb5AZTiBsnQMnp4SA63tZWO3fLykn74FxUdJYtjJjZO+/wzUNIR44ZKlWmK4zKfDunXkropTm5bZLCS3paxavPkdK8HD+ymAQO+JldXV9IFB2itXbuevqpZTzJ1vL7naYztkFQrf36wvnPnbvH3kSNH6YPEjTv/Vkm1eDD1NViX4yyl5HgO62M7GPzaJ5Pfv7Qy5vloqLKRuZUbUntexcXGGXUZxrjemXI/6Ho9NcTvqqkZ+hjk64q2fWKMFuCW/vsjt3sNc7sX09fvjiVcGwxdBjB1GUMO+w3no3yZ+vg0xH2dsY9xY/3em0vZ2VKPKQAAMD/IEACSrfh3bNtMLVq1pQcPHmp8zgWZQYOHiUJLm9Yt9boFWzRvKvpmkuq/SmpdLIVUn1AKumbaSuoBRmpFRun+sCcl6/Pq1WsqUEA61aQ+hYWF0bx5C7R+zn1llSpZkjw9M5K1TXwlzaePn2jjpi1kCimtKLK2lj5udH1eZuhjxsPdXet43Ieqq6t0a6TIyEgKSiLlaFqY4rjkFkVpWS9ujeTtnU3r51KV1mKemVT7uFeknJv+2xSaOH4cnT13XvTTytfWp0+fkq+fH71/7y85L27p/e2oH+i/IwcMOk9jbQfWoX1b0RovNDRMZTh3E9C9WxfasGmz5LW6W9cusrwG63KcpZQcz2FDn2/62Fdy+P3TB2Oej4YqG5lbueHDx6Rb+nz4KL1d+TpszGUY+hwy9X5IyfXUEL+rpqSvYzCph9t8nyeVll0OlaDm/vsjt3sNU5/LKaXP3x1zvzYYugxg6jKGHPYbzkf5MvXxaYj7OkMd46b+vbeEsrO5H1MAAGBeEBAAWoMCdm7fIoICpFIfcVDAwEFDReGvVcvmetuKPD9tDx6io7VHP3I/WFIpCtu3ayu+S3rA/UpJcXR0oJ49u6dqnl6p7C5A8YBHm8NH/jNKhcjly1clu6BgK5YvkTx2L12+YrKHUJZ2zHAXH9r6Eb9+44bor1TKrVt3DJY2Vg7HpZSChaT3Bbt27brWG8TQ0FCtwVJJfRdO6V63Tm3xUsZpZw8f/o++Hz1GI937tes3RB+D2vabPuZpzO3g5uZGrVq1pHXrNqgMP33mLN25c5cOHDikMU3DBvUoW7asZnEN1gc5nsP6YOh9JdfrjNyvS3Jg6nIDb9cG9etpfaj66JFmilfGfb0acxmGPodMvR9SQ5+/qzxs7779GsvImNGDOnfqaKBvoN9jUKoCQOHx48dUpkxpjeGrVv9Lls4SywpJMcdzWd8MUea2hDKA3MsY5rrfkoLzUXdyPz7ldIyb+vfebMrO6eCYAgAA84CAANAqS5bMIiigJQcFSBRwuAK+/4DBZGWVgVo0byY5j3v371Oe3LlFYVMXp0+f0drncFIRkxMmTqaIiAiN4T5VKustIEBbX4nc8kEOePsUL15MVGSpp8Du0b0bFS9WVOd5vXjxkuzs7ChrMn1lJYUrzUqXKkk31ProZn/N+5s6dmhHGTNmTHIeL1++pFy5cqV6Hd6+fSs5PG/ePFoDWQ4cOEjphaGPGa5wLVasKN2+fUdj/PXrN1HLFtL7YO269WQocjgupWT39hZdtUj1Dbdm7Tpq0qSR5HSbNm+VvPaxenVra0Tic1+wUunulaPY27dvS+cvXKRly1dqfK7+AEDf8zTGdlDvNkA9IIBTG/YbMFiyr9pePXuYzTVYH+R4DuuDofeVIa8zxiyLGPt8lANTlxs2bdpK334zQrKV6pat20T2DSlVq1Yx6jIMfQ6Zej/oyhC/q4zPuXE/T9QYt1DBAgYPCNDXMcjfm/er1Piz5/5FSxf/rbKMvxcupv2p2Idyvz9LD2WFpJjLuWwu1wZjnh+GLgPIsYwhl/1mKOn1fEwNOR6f+mCIY9xYv/fmXnY2p2PK3MpWAACQMqbp4BXMBj9g2LF9CxUsIB3NyEEB/foPpj1790l+vmHDZipbvjJNmz5DMtOAsnPnL9DAwcO1fl6rVg0ydcWIFA6WCDRRamR1fXr3lB7epx/duXsvyWk/ffpEGzZuos5delD5ij4imCOtvv66j+RwX19fat+hCz19+kzycx7eq08/Wr5idZqWry0tlq+vn2QU7/oNG0VlTXpi6GOmQ/t2ktPyTeDKlZr7d+/e/QZvIWbq41Kb3r2kK5v37jsgeTN+8+Ytmvzrb5LT1KlTS6My8aexP1P1GnVERhU/vzda14Oj3C9cvCT5mZ2drcHnaejtoKxK5Urixlyd1I16jhzZqV69OmRO12B9kOM5rA+G3leGus4YuyxizPNRDkxdbnj0+DH9POEXjawcd+/dp1+nSG/XalV9UrRd9bUMQ55Dpt4PujLEb6Cp6ev44Ifm2iq3d+7cTU2bt6ZZs+fS/36fSY2atJAMgLCU+7P0UFbQxlzOZUu9NqT1/DB0GUBuZQy57DdDSa/nY2rJ7fjUB0Mc48b6vbeEsrO5HFPmWLYCAADdIUMAJItbuu3YvplatmpHj5880fg8KiqK+n49kFYuXyIZ1ch9UM34Y5Z45cuXl8qXK0d58uQid3cPiomJFjcgFy9eous3bmpdB66wqV2rpkn3VpEihSWHcz/JLVu2pcaNG5G7+5eCU4UK5alypYpGXENuvdqdlq9YRXfVHiZxwa1GzbpUpUolKle2LGXNEt+SJCAwgF6/9qWbt26LNFT6TvHcrWtnWrFilUgtpu7qtetUpWoNqlO7lkgj5uLiIvqkvnTpsohG5nUZOWJYmpZfvnw5yXTXHMFbr0ETat2qhTgm+Rg9e/ac5HpaOkMfM716dqO/5s2X7Pds1Pc/0tZtO6hGjeqiD0Xuv+7Q4SOihbYhmfq41IZvEJcuXSFuONX9MHqMiA7n66CDgz3dvn2Xdu3eIxmNbmtrK/oElMIV3T/+NI5+GvOzSGtepnQpypkzB7m7uVNUdJS4Hh84eFhUWkrNt3DhQgafpzG2g7Ie3bvq9GCie7euSfaRKMdrsD7I8RzWB0PvK0NdZ4xdFjH2+Whqcig3LF68jE6dOkNNGjcUxwZfY3fs3C2ZtYR9881wkyzDkOeQHPaDrgzxu2pq+joGGzVqqHXf8PWOX+nh/iw9lBUs4Vy2xGtDWs8PQ5cB5FjGkMN+M5T0fD6mhhyPT7ke48b4vbeEsrO5HFPmWLYCAADdISAAdE5vuGPHZmrZsh09efpUMiigz9cDaNWKpdSoUQOt8+GWb9paxWnj7u4u0kxxZYMpcVosLvxK9d/EaYHVUwN/N2qk0QtFHJ27fu1qaty0Ffn5+al8xhU0585dEC9j4RvOtWtWU9PmrejZs+eSGSa48ohfhur2onWrlrR123bJwuw//66VnObdu/eUXhj6mOHzd87sP6hHz76Sn586fUa8lLm6ulJ0dJRIn2qJx6U2nGpvndgXLSQrXy9cuCheyeHtzakAk8L7lq9l2vqjk9K+XRvyTKKfWn3N05jbgXXu1EFE3mtLxac4Zrp162x212B9kOM5rA+G3leGus4Yuyxi7PPR1ExdbuAKwLfv3ol04uopxbUFKtWvV9ckyzDkOWTq/ZAahvhdNQV9HoPcLc/8BQspODhYp2V7Z8tGfm+0t1g01/uz9FBWsKRz2ZKuDWk9PwxdBpBzGcNSrunKcD6mjJyPT7kd48b4vbeEsrO5HFPmWLYCAADdocsA0Bn3ebRz5xYRNSyFIxc5ze3Bg4f1tlVLlixBB/fvFn0tysG4sT+S3HHaqAP7dtJX1auRXDJM7N+7ixo11B4oYkj/mz5FRD7rGgm7ZFH6S4tn6GOmWdMmNOP3aUn2Vadckbhp41rxbsnHpTYFCuSnfXt2UtkypVM8Lffft2L5EurSWf/9C1f1qULTpk0x2jyNuR24L/cWzZsmOU69unUoZ44cZnkNttRzWB8Mva8MdZ0xdllErtclSyw3LFo4n0qXKqnTuM2bNaE/Zkwz6TIMeQ5ZevktVb+rOlyD00qfxwcHlM/4/Tedfjvy58tHu3ZuJUu9P0sPZYX0ei7Lvcyd1vPD0GUASyljGOJeyRBwPqaMpRyfhj7GjfV7bwllZ3M5psyxbAUAALpBQACkPChgxxbKmzdPkkEBihZv5cqVIR+fyiKlkq4cHByoQf16tHzZYjp+9JDODxCMoUXzZvT3gj8pc+ZMJGc5c+YU3TxwYbHGV9V1KpgzHo+jQRs3akg5smfXazQ6R8JuWPcv1a9fV6dsD9xNBKdSTisvLy8RVMKFZm6Ro+2YGzxoAB0+uI+8MnlRemToY+brvr1p25aNWtOP8Xy40uzUiSNGiy425XGZlIIFC9CB/btp7pyZIigqOV5envTNyGF05tQxatWyeZKV2uXKliFHRwed16VQwQKiInj7tk3kJlHBa4h5Gno7SOnZo3uy6X3N+RqsD3I8h/XB0PvKENcZU5RFjHk+mpopyw0ZM3rQvr07RZcRvAxt/XpO+fUXccxySyNTL8NQ55A5lN8M9Rso1UUba9e2DRmavo+PTh070KqVSym7luukvb09DRzYj47+d5By585l0fdn6aGsIMUczmV9M2T52BTnh6HLAHIpY8hpvxlKejwf00oux6fcj3Fj/N5bStnZHI4pcy1bAQBA8jLEmUNHr6B36zdspOs3bmoMd3F2pnFjf0p2+levX9OCBYsojqQPHwd7B/pu1Dfk4uIs/s2H2ZMnT+ne/fv08eMnCggIFP0hhoeFk4Ojg1gup43iyn9+EO7o6Jii7zNh4mTR35W6oUMG6dyqMyW4i4SzZ8/Trdu36cOHDyItsvq2qFu7NjVoUE9l2ORfp1KYRB9Tw4cNEcEWUmbP+ZPevddMm9ijW1edMycEBgbSpctX6OHDR/T5c4BI5cXb3c3VjdzcXEXhNVeunFS0SJHEfWZIwcEhdPXqNXE8fP78mYKCgkXQSOZMXpQ1a1aqVKlikgXP1GxH5uf3hk6cPElPnjwTfX3xDXG+fHmoTu3aid/77dt3NOfPvzSmtbayFgV8fayPtuNV2/gbN26mq9evS97QSaUiu3XrNq1Zt15jeLasWbX2S23MY+bKlWt0/sIFkQ6Ub6hy5MhOderUUnmo+du03ykoOEhj2kED+ouHoJZ0XCaHj9sLFy/RixcvKSDgM0VFRZOHhztlypSJypcrS8WKFU22b3tl3G/k48dPxL79+OmT2L+J12MHe3JzcxfnRamSJXXe1oaYp6G3g7pfp/xGoWFhGsNtrG1o4oRxWh+aGft8MtRxZupzOKXfy1DbwdC/l2m9zpiqLGLI89FUZSNdGKrckDd/EXGsqeNA2FIJLZD4WDl67JgoP3PZmR9G8nFXuzb3LZr8g1xjLMNY55Bcym/G+g3s0rUnHTh4SGUYB2PxvkvNg+zUfnd9Hh8cNH76zFm6ceOmmBf3PZsvXz6qV69OYgUDb8dx4ydKTj/mxx/EsWOIa2JKmcPvj1zvNeRyLhvrd8cY5WNd6fP8MHSZ3NDzT46+9xvOR9OU6RW0XVPs7ezpl4k/p3h+pi4D64Mhr02G+r235LKznI8pY5WtAADAeBAQAAAAAAAAYCS6PHA0h2WA/sXExFD+gsVE/+oK/BB4754dZpV9BQAAAEBfUHYGAADQD3QZAAAAAAAAAGBiV65eUwkGYH379EIwAAAAAAAAAACkCQICAAAAAAAAAEzsxImTKv/mvnjH/zzWZOsDAAAAAAAAAJYBAQEAAAAAAAAAJnby5GmVf//x+zRydXUx2foAAAAAAAAAgGWwMfUKAAAAAAAAAKR35cuXpWLFi4q/c2TPQY0bNzT1KgEAAAAAAACABUBAAAAAAAAAAICJTRg/ztSrAAAAAAAAAAAWCAEBAAAAAAAARtK3T08KCw/XGO6VycuslgEAAAAAYGgoOwMAAOhHhri4uDg9zQsAAAAAAAAAAAAAAAAAAABkwsrUKwAAAAAAAAAAAAAAAAAAAAD6h4AAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAuEgAAAAAAAAAAAAAAAAAAAAAALhIAAAAAAAAAAAAAAAAAAAAAAC4SAAAAAAAAAAAAAAAAAAAAAAAtkY+oVAADjePr0Ga1dt15lmJWVNY356YdUjQfyYOj9heMBzEFMTAzNmj2XIiMjE4c1adyYypcva9L1MgfBwSE098+/NIYP6N+PMmfORHLw/PkL+nfN2i8DMmSg4UMHk5ubmylXCwAAAMCk/jt6jM6ePacyrECB/NS5U0eTrROYxq1bt2nHzl0qw1xcXGjkiGHYJRa4fXDugzGPB1MdbzjOAQD0L0NcXFycAeYLYBCbNm2hBw8fSn7Wu3dPypE9u8m2vFRBRVdFChem9u3bkiEdO36C2rbrpDLM2tqa3r99larxQB4Mvb9wPIA5WLpsBY3+cWzivx0dHejalYuyqdCWs7dv31GxEmU0hp86eZSKFyua5vn7+/vT9Rs3xUO44OBgjc9/+H4U2dnZJTmP6OhoqlCpKr18+eW6NnjQAJo6ZVKa1w8AAADM08OHj2jjps1JjmNjY0tOTk6UMaMHFSyQn0qWLEkuLs4k1/XVhr/Dt9+M0Bg+afJUmvvnPJVhdevWps0b16V6PcE8bdy4mQYNGa4yLEuWzHTvzg2TrZOcWNr2wbkPxjweTHW84TgHANA/ZAgAsxEeHk6jfxpHAQEBWm/2fxz9HZnKyZOnNQpIumrapJHBAwJMaeXK1fTa11dlWN06talqVR+TrVN6hP0AligoKJim/2+GyrBuXbsgGMCELl2+QnPm/EnXrt8kX7Vrv7qRI4YnGxBgY2NDQ4cMop/G/KwSBNLv6z6UL19eva03AAAAmI8nT57SzFlzUzSNvb29uA8d/cMoKlOmNMl9fRU8PTNKBgQAABgbZ+Wb8ccsjeF9+/Qmb+9s2CEyZqn7zlK/FwCAISAgAMzG3n0HtAYDsA0bN5k0IAC0W7NuA12+fEVlmLOzMwICjAz7ASzRwkWL6ePHTyqVx8OGDjbpOqV3d+7cFb/Z+tSje1f6Y+Zs8vf/IP4dFRVF//v9D1r4d+oC8QAAACD9iYiIoH37D9Chw0dowby5Fh2UDwBgCJGRUZLBTU2bNEblq8xZ6r6z1O8FAGAIVgaZK4ABbNiwKcnPnz17TufOnce2BwBIJ0JDQ2nhoqUqw7jVV+7cuUy2TmAYjo6O1LFDe5VhW7ZupxcvXmKTAwAAQIpwd0Qjv/2OXr5EOQIAAAAAANIHZAgAs/Du3Xs6eux4suOt37CJfHyqkJwMHzaEXF1dkhynYMGCRlsfsCz58+WjsWNGqwyzsrIym/kDpMXGTVvo06cv2QFYu7atsVFlxMvLk0qVKkkuzs60e8++NM2rbZvWtODvRYn/jomJocVLltGUX3/Rw5oCAACAJWjdqiUVL15U/B0VFU2PHz+hnbt2iyAAZWFh4bR23UaTZxlUXt+kAiOlcCCss7OTyrB8edGdEoClw7kPxjweTHW84TgHANA/BASAWdi0eYvGDbyjo4O4iVe2fccumj5tCjk4OJBcDBjwNeXInt3UqwEWiltCf//dt2Y7f4C0+HfNOo3fhSZNGmOjmljFihXon9XLqUzpUpQzZ04x7PCR/9IcEFC+fFkRpPTk6dPEYRs3baaJE8aRra1tmtcbAAAAzF+zZk00AkQPH+lAHTt10xj38hXVbu3ksr66qlGjungBQPqCcx+MeTyY6njDcQ4AoH8ICACzsGHjZo1hw4YOoSVLl9Pnz58ThwUGBop+i9u2aUXm7MLFS3To0GGVYV5eXjRoYH+Ncd++fUdLly3XGP7dqG9MGhhx7dp12rM3vvLH19dP4/OjR49TSEiIyjB3dw8aNnSQ+Pvp02e0dt16lc+trKxpzE8/iL/j4uLo/PkLdPvOXZFBwsnJkUaOGCY+Cw8Pp5mz5kivWIYM5OjgQE5OTpQrV04qWqQIFSiQP8nvkty6sLv37ov1ef/+Pbm6ulLpUiWpSpXKZG1tTcl5/vwF3bh5k16+fCW2CfeBzvs7k5eXWMciRQqTnZ1dqtbN0PshKdwa5+rVa/Tu/XsKCgomZ2dnypTJk8qWLUNFChemDBkymHS7p9T79/50+fIVevnqFQUEBJCdrR1ly5ZV7COuAJWqkDTEuZyac6Nduza0atU/GtP88P234niTwkFYM/6YTbGxMSrDe/XqQTlz5EjyeL585Sq9fftW7HcXF2fKnj07Va9WlTJnzkT6wtvhypWrKsNq1awplqeLtJx3xvje+pzf9es36NLlK/Tx40fKnDkzVa5UkYoXL0aGUrxYUfEy1EPzv+YtSPy3v/8HOnbsBDVoUM8gywMAAADzV79eXcqSJbMoGyv7+FE105S5+e/oMTp79pzKML637dypo/j71KkzdPzECZXPc+fOTT26d03yHm79ho0qw7hMzEHi2u7fOGvTnTt36cbNW/Thw0dxP+7pmZHy589HPlUqi3tvQ+D7nhs3btL9+w/ozdt3FBYWJpaVKVN8mb5gwQKUN2+eZO87DfU99Dm/yMhIOnnqtPiuPJ8cObJTndq1xXFtDGn9Lskdq7GxsXT69Fm6c/cuBQUFUaZMmcR9fbGiRYy6fZJbz6ioKDp2/AQ9evRYHG+8nNq1alHWrFl0XgbP4+bN23Tr9m36/OkzhUdEkLu7m+jrnJ8rZPf2TvN6GmK7b9u+k+7cuSMyr0hZvnI1Zdu3X2UYP/tp1rQJWcL5bchjOK3fNbl1S+u+M9VvjaG+l62NLV28dElleLFixZKsS7h585bINqTMw8ODhg6Jf3YKAGAuEBAAsnf79h26deu2xvBOHduTr58frVFrIbphwyazDwjgSseZs+aqDCtUsIBkJeK7d+80xmXDhg42aUAAF7Kl1kuBb9b4pYwr4RQV0c9fvNCYnit5udKTK7aGDBlBjx4/TvyMb/QUAQERERFJLlsdtzgdNKg/9e7VQ7JyNKl14f6rR4wcRSdOnpKc77y/ZmvtxuLQoSM05bfpomCZFK5o5kLrkMEDqVXL5jqvm6H3g7ZK5GXLV4o03lxhqw1XbPbv14cGDuin9Tg11HZPqa3bdojvc+HCRa3jcDBCvbp1aPmyL+nMDXUup+bc4JuUNWvW05u3b1Wmq1C+HDVsWF/yOx05cpRm/DFLZVi2rFnpx9Hfa4zLN7+r/1lDCxctoQcPHkrOj2/q6tatTT+P/YnKlClNaXVQLdCCVaxYPtnp9HHeGep763t+HJAz6rvRdP3GTY3PanxVnebPm0O2troHPchBhQrlNIYdOnwEAQEAAACQbIWLOq5oMWcnT56muX/OUxnG5URFZYmHh7vGfQPfV7Rs0Yzc3d0l57l0+QpatGipyrB2bdtIVkRx4wwO1Fy1+l+twRX29vbUvVsX+uH7UXqrvOYy8/wFi2jBgoX09t27JMfl+zSu7Js8eYIISpei7++h7/lt2LiJJkycLALUlfGzi149u9OvkyeSoejruyR1rB4/cZK++fZ7ERCtrnbtmrRg3p8iEN8Y2yep9dyxczf9+NNYjcAi7lKxW9fOYjlubm5a583rx/Nes3a9aGCgTfny5cQzgNatWqRqPQ213Xfv3kvbtu/Quk7qz2ZZ925dUxwQINfz2xDHsL6+a3LHQ1r3nal+awz1vTp3aq+xvryeTRo31NpFD3ddqN5YkTMCAwCYG3QEDbK3br1qxCDjNMQcxdmmdUuNzziCUL2AbhF0jHq1dGfOnKXmLdqoVHhqe8CjK04/PfrHsdSjZ1+NrimSwtHFtes2lKyUVsy3XYfOIqhF6qa1c9ceyVZKKiLIL168ROfOnyc54wCdxk1a0Jix45MMBhDj+vrSpMlTqV6DJsmOq8/tnhJ8k96hU1fq139QksEAjCPAt+/YadJzOalzgx+GdOvWWWOadWoR2cl91q17F42gGX6w0aJlW1HxrK0SW7EeHGTQsHFzcTOeVqdPn5F8eJIUfZ53+v7e+p4f/xY2b9lGMhiAcSBQnXqN6KlS+n1zILWP1YOaAAAAAJQdPHhYo7KQVa5c0aI3VMmSJahCBdWAWW4Vy60qpfC98Nat2zWG9+7VXTIT2lc169HsOX8lmWmBg/U5YLxO3YZ05co10ofhI0fRxF8mJ1uBprhP4+DRZ0+fS36u7++h7/lN/98fNHjICMnjVxGM36ZdR4qIjCR9M8Y+5i7g2rbrJFmRyjgTGH+/0NBQk24frgzs07e/5LNGrtT959+11LJVO/r0SXo7ccXmVzXriPkkFQzAOAte368HUJ+vB4jz1RDSut0NSc7nt763pT6/q6X+1hhCtWpVRb2CMj4vuTGQFP4unI1YXc/uml0RAQDIHTIEgKxxSqctW7ZpDG/TJr6PvVo1a4gUSpwyWHmaTZu3yCZtD0eiurq4JDkOR/9qi5pU0DUNllyUK1uGxo4ZLf5euepfUQGsrE6dWlRVrQV3ctuAb7T4pojTwamTCgjgVtPcwjdnzhzk5elJnp6eYri/v79Ixa1eKXjg4CFxE8Ct1pPD69K+QxeRarxtm9aUL39eunTpCh0/rpomKywsnH6dMo3Wr/tHpfDLEezq68wFaE7lzan1ObX3tes3RNqwlAQpGGM/SAkMChLb4969+xopv1o0b0b58uWlV69eiRRboaFhiZ/fvXuP2nfsQgf37xbp2g253VOCU7R16NSNLl26LJndoF7d2pQ1a1axn44eO56ioAZDnMu6nBs9e3QTN8I8rsL+/QfFjY/6PudhBw4c0mj50FMt5VtwcAh16NhFZKJQb13fvFlTkc6NU8Hxfudrs6KinSu9vbw8xTipdfXadY1h5cuV1Tq+Ps87fX9vfc/vta8v9es/WJwHUlH6uXLnEmkuOaK+79cDyZxwdxVZs2RReWjy8OEjsQ117S4CAAAALNeOHTvp3r174u/o6Bh6/Pgx7dt/UGM87oKJy8dyWl9tWrVsISpcUoOz4HHWMvUgWR6u7vDh/zQqVjm7WfXq1TQCtDt26ia6bFTG5dKWLZqTp5cnnTp1ms6f/xJU7ffmDXXs3JX+O3yAcufORanFXWGtW7dBo8zM3UIULlyIrK2tyM/vDV24cIkeP3mS5Lz0/T30Pb99+w7Q7zNmaqw3Z21r0aIZubq60OkzZ8X8nj+TroxMLWPsY84Eevz4ycR5ctp8vj95+Eg1wJ3TqHMg9OBBA0yyfXg9uVKX70F4vm5urnTu3AU6o5bKnO/lRn77Pa1euUzjmO3avSeFhIRqXIP4WUlGz4xiHD7/lO3YsUvcu69aodqKOq1Su93btGlJxYoVocjIKPpj5myN+fbt00ujFXzpUqqVruZ8fuv7GNbnd02OMfadIX5rDPm9OEssBxMpW7Fytcj2IZWdkgMylHH3HobshhEAwFAQEACyxi0cpSIl27RukVjhywVo/tFWxml85BIQsHix6s2AlB7du1lcQECpUiXFix04eFijIprTVX8zcniK5skVeYpCI0dzfvVVdfH3tWvX6cHDhyqVXiuWL6HatWokuV2nTvsfzZw5RyO6V5eAAF6XzwEBtGvnVlGZqDDym+9EdLgyrjDmCmZF6im+OVAv/Hbs0I4W/q2aCksRvLB+w2aRQlwu+0EKb0f1YAAXZ2fauWOLCMpQGD58KDVr3lqkbVPgyvSpv/2PZs383aDbPSX+/GuBZDAA38BNnDBOo2/5zZu30o9jftZp3oY4l3U5N3LlyiXSqyk/aOBIeI7aVr9J27Zth/hMGXeJwPNQNmfunxqV2Hz+7d65jcqXL6uSpr9Tl+4q6zti5HdUs8ZXSaZV1IYjtH19/VSGOTs7JTkvfZ53+v7e+p7fjBmzVM4xxfm4e9c2Kq0UCX/ixCkRkGNu+KZeuWzAD8qeP39OJUoUN+l6AQAAgOnt3rNPvJKSJ09uWr50kejj2RzWt1DBgqkOCOCsij+P/0WlVTJXgPE9GAdtK1u/cZPG9L0kKnO+GfWDRiVb0aJFaPfOrYlB+IyXyy2iFbiF7jejvqetm1UrwVLi7DnN7F1zZv9BXTqrpkpn9+7fF5Vwq7Vk1dL399Dn/Lh8O37CJI115vIuz0/5Oce06TM0unpLK2PsY25tX6hQQdqza1viuThy5HDxvEA929/evftVKlONuX14Pfn827Vji8p8eZ48b2VcGXzu3PnE7gv5fu3bUT9oBAPwevL8uA9y5cpT9QrKXbv2iK4KtHVhl9rvk5rtzkHo/OJAbKnKV65ILZdEgL65n9/6Pob1+V2TY4x9Z4jfGkN+rzatW9GkSVNVutXk7BzcOET5mQmTyhzQQ62xDACAuUCXASBr69drFhI4Ck+5Uop/xKWiNPllSbh1LsSb8fs0OvrfQdFHG7+4cli5sM79f/ENE9+s8Y0Xp1LnymKu5OWUclN/my5eb99oBptwoZ1b3uqCC5fKldLs6769Ncbj+T199iWtV3jYlxbyCnnzqhaQFfimYtjQQXTpwmnq2rmTLA8BrjhevmKlxvAhQwapBAOwYkWLSAYgcCBGcqnz0rrddcWt7JVvCBUa1K9HU6dM0ggGYO3bt6VDB/aY/FxO7tzo06unxjTrN2heZ9dJDOvTu6fGfpcKeBo5YphKJTZr0KAeNWncSGUYV1gvX7GKUoMj5dVb+is/TJGir/NO399b3/PjYAnOkqNu4MB+Gje2NWt+RZ06dSBz45Exo2SXJQAAAAC6BOdy2Z2DAtIDJycn6tSxfbL3AFymVM8QxgGq6pVTfG8tFTjNwd3KlWxszE+jRStoZdzS+urVLym5L12+knh/ru21UqkBiFQK9Xx580h+96JFitC0qb/SpQtnqUSJYgb9Hvqe36lTZ0RXeOr4+6g3ehj9wyi9Hs/6/i5JGf/zGJXAHDdXV+rQvp3GeA8fPVL5t7G3z/TfNOf73ahvKH++fBrjKnfrdvr0WZGBTt2M//2mcf/aqWMHkcFR3bz5f5O+pXa7G5pcz29DbEt9fVdL/a0xNH6u17dvL43hK1epZhnlYINDhw6rDHNxcREZSwEAzBFqGEG2OJJz/4EDklGHyqpV8xEpwXSp5DJnCAj40qJXqvJXvWUot4rmFOqFipSg5i3bihbkv0z6VaSUmzlrrnj9u0a1RblCUn2LKesiUUGfLVs2yXGV00txdCxnt1D217z5NPGXX0X/lpzKWz31OxeQFS395YYjm9Uj3hmnJpciNZzTsx8/cdKg211XnP5ParohQ5JOrZ4/v+bDAGOey7qcGw0b1hddHii7cCE+alvhyZOndPHiJZVxeBqujFZ27vwFCg4J0Vheh/ZtJdePsxOo4246UoO7jFCXUaKSWJm+zjt9f299z48fXKh3FcCaNW0iOb/mWobLmafEvuYbdQAAAIDkcFApZzerUbOeSpY5SybV8nLjps0qAbZSGcI4yF69jH34iGpac5YrV07yqVJZYzhn8KpSuZLGcM5cp1x2Vdyfa3utUUqrzV1pqRswaCj9Ne9vUUn86vVrjcBhb+9slDNnToN+D33Pj1Pdq+MK5OrVq2oM53ucxo0bkr7o+7towxXsTZs01hjurZbim6nfnxtz+3A6+KpVfSTv65s0UQ3WZspdCRz576jG51myZE7MIKCOM6Cq43NEPftbWqRluxuaXM9vQ2xLfX1XS/2tMQZu9MLPfNSzfwYFBSf+e+/efRrPV9q1bS2OGwAAc4QuA0C2OI21+o8uR/O3ahXfXYByIbxly+a0eIlqC8vNW7bSpF/Ga1QAGdvwYUNE32VJ8fBIvs92c+sywFB06efx9Okz1KVrT8lKNl1Ex2jvO1xZ3ryaUeYODvaS48Yp9dvON6oc2LJ5y7bEYXys/zVvgXgxPm65z7JyZctSrVo1RAE5NanVjeGZUmWysoIFC0gO5+h8jsZVr3x99vS5Qbe7rqRaGrCKFSqQPhjqXNbl3ODjqnu3Lhp9LXIA1Ziffkj8Wyodmvq19OkTze1kY2ND69ZLp9Z79Fiz37urV6+TvqjfLKvT13mn7++t7/k9fyHdP2aBAtLno9SDCLmLjdM8r/EbCQAAAKx1q5ZUvHjRxPKhv/8H0VL06jXVcif3Fd25Sw+6cO6UKHvJYX21KZnGwHDO0lalSiWVvrKfP38hUpsrKjrXb9ysU+XOE4l7PztbO9GSX8rr16pd1jFdW95K4f61uWLv5ctXicNevXpNE3+ZnPhvruDhNN4VK5SnRg0biIBa9X2s7++h7/m9kCjTcwC6tjJvQS1l/dQw1j7m+y6pYHl7iXv72FjVez1jbh++j9I2X6l7KT4euUsD/m5Pnz1L0boULlRQY1h892gvks2Ip6u0bHdDk+v5bYhtqa/vKif6/K0xBi8vL9EQQ7n7UX6OvHnzFurTJz57wJat21P17A0AQK7k+ysC6R73n6WOC8ArJFJMK/f5o9yX03//HdNo1WpsAwZ8TTnUWuTqU3KVYJamVCnVlNdSaeIHDx0hGQzA/Wxz32+KAAw+RpYuW5Gq9eCKQ/VUY8zKSrcAlNmz/qDo6BjavmOn5OcxMTGi1Ta/tm7bThMmTqaZf/yP2rbR7CLD1AIDNaPGbW1tJVPrM76ZdnR01AgICAgMMPh210VgQKDkcg0dAZzWczm5c0OhR4+uNHPWHHGMKUdt//Tj94l/awQRdO+i037nTA/cikdXfAxwNpiUBrs4OztrDPv06bNRzjt9f299z09bS3ltx6+TGUa2f5bY14jQBwAAANasWRPRek/d3D/n0aTJU1WGPXv2XLRW7NBBM72zqddX33r36qFSScPWrd8kKmkeP36ikSGsWLGikq1p1fvkZo+fPElR2dXf359Si+8jN21cS/36D9baTSSn4r5585Z4rVi5WlSorVq5VKTdNtT30Pf8goO/tFBVcHZySjJdt74Yax9nyuQlOVyXRj3G3D5OTo5aP5NaJt/X8/rF3+sFpuj+S9t6Bkg8o0ittGx3Q5Pr+W2Ibamv7yo3+vqtMZZBgwaoBASwFav+EQEBnz59omPHT6h8xhkky5VT7doRAMCcICAAZIlvzNULEIx/jFNSgOOWrqYOCNAX5co7ZW/fvaP0giNvk8u2cPLUaRFVq27J4r81HrRcvnI11QEBacWVV8uXLaKffvqedu/eK453TlnJ6y61rwMCAmjQ4GFUsmRxKlyoEMmJm7ubZGAGV1JKBQXwDXJoqGYXA+7u+ol4Tyt3iYwdvE+4otXFRbMiWg7nsi7nhgIHKDVsUJ/27T+gErV99uw5sW9evHipMn6jhvUlg5qk9ntqcPBOSgMCOFUeB5YoB1F8/vzJKOedvr+3vuen7RgVn7u6agwPMcNU+x8/ae7r7N7eJlkXAAAAMA8DB/Sjqb/9TwReKrt89apJAwKMpVXLFjR23ETxTEVhx85d9L/pU2i9RGMMrtSRot6PemooB+9zy9exY0YnOb56l2dcLj9+9JDon/3gocN05cpVUdGk7X7q4cNH1L17Hzp39kRi61p9fw99z4/7qNal2zRdPkspfX8XbdKS4cuY20eqe8Sk5sv35or1k9qWSd1/aVtPXbKK6krumdXkeH4balvq47ta6m+NMbMa1K5dk44d+1LxzwEaFy9dpjt37opnm+rZMwEAzJk8fz0g3eOKfH20fOcKL6nWp699fWnlytUa4//w/SitrZqNSSrlFEeGSlGvvLNkuhS2uYCszjtbNslWF08kUm8bG98AjPp2ZOK/+QEVpwy7cPGieGClHNzAn23duiOxJbdc5M+XT3L4gwcPRUYGqYAf9UK1mE/+vCQHBfJLp1C/dPky1a5VU5bnckpvRPmmSzkggK3Tct3Vlr5Nar/b29vTd6O+HM+6cHXRrKRODqfOy57dWyW1X2homKjA1+XmPy3nnb6/t77nlzdPHsnPHz18TOXLa0ayP3r0mMzNmzdvNM6zvHnlcf0AAAAAeeK021JlXT8/1XKFwrTpMyg2VjVgtHOnjmbZ3ZKi/Ny5Uwf6e+FilT6t9+zZRxvVUjhzi+hOHdtLzid/Ps0yV5EihVOU5cBLKeMbt7RMTWtLvv/56qtq4qUQFhYmKtO43/bfpv2ucs/J3cJx1xGKvtv1/T30Pb88EmX6x0+eJqaiN2SZXt/fxRCMuX0eP34srh1S99wPJeabM2eOxHWQ2pYPHz3SPj+J51k8L+52MT2R2/kt5+9qqb81xjR44ACVgADGdQbqjc0cHR1EFwMAAOYMAQEgS5s2b9HLfLjibdv2ndSrZ3eV4b6+fpKZBkaOGC6LgACpaGeuAOEWrOqpp9auXU9yZ2OjmS4rMlKzQlgfoqJUW3wwO3vpfbp2nXQf3cbArbEVfWgp4yjffPnyildERCR9861q5f/Lly9ltx98fCqTi7OzRgT1zl17JAMCdu7aLdnFAHfpIAfc5xlXKnPlsrL5CxYmGRDADxkKFixgFudyvXp1NPqr27lzt8ZDUh6nXt062ve7i4tKusaIiAjRF17ZsmWSXQcOgOAbW10zG6grW6a0Rl9/3DdsUvtIH+edvr+3vufHD1T5xpoDJJTt3rNHMiBg9569ZE54X7x/r5q+sXDhQugyAAAAAJL0518LJDNCeWbMKDn+rNlzNcavUqWy2QYEKIKClStp2C+Tp5Kvr2qZunXrVlozeDWoX49mz/lLZdjHjx9pxPChOj1L4b6ky5QpTanFjTtiomNE391SKbj5/pNfN27com3bd2iUmxWVaPr+Hvqe31fVq9HvM2aqjMP3p5wRsVbNGirDOYBZPdg7LUy9j3VhzO3z8eMn0YJbucKW8fVBar7Vq38Zj++l1belv/8HcV9arVpVjWl37NqjMaxixQp6afGuL1LPlVikRKMPSzm/DUFf31Uu+07fvzXG/F7169cV3TEoB+RwXYJ6N6ec/UBO5yIAQGpohk0CmBgXvLj/ZnVdunQSqeSSekm1tNwgkZJI7rhyQ11YWDitXPWPyrDly1eJCjC5y+ih+ZDl9p07BllWgfyaxwCnQz9+4qRGH5Lqw4ypVZsO1Klzdzp06IjWFPLnz1/QGObqlvLW1IbeD3xDNWDA1xrD/164SHTLoLK823doztx5GuNy0I4+bgT0gYMThg4ZqDH8yJGj9NOYnyVb+G/dtoMaN21hNucytzJQT3XGUdvqfTH27NFNsoWFYr8PGthfYzj3gSfVsoHxsc59sHEa/oqVq9G16zdS/R2UH7QoXEtmG+rjvNP399b3/Di7QKeOHTSmWbxkmcb5ePjIf7Rxk34C8JTxb/jU36arvDZsUG0NoPDHzNka46qn8lV2+co1jWFyCSYCAAAA09uxY2dimWLK1Gki0LN6jToalYcKHJyZXnCFR3W1Skj1CprkUjhzJVTlypVUhnGwZr/+gzQCqhW46zV+LtO8RRtq2ry1ZPdxunr65BlVqVqDfhg9RvSrrW15t25pfqZ8v6nv76Hv+VWvXpUKFlANNmdjxo4XFZvKOMOZcqB3Wpl6H+vC2Nvnp7E/q6RAZ9N//0NkP1Sn3CCJK/0rVCivMc4PP46lDx8+qAz7d806Oq7WXzkbPmwwya0FOLeUVnfndtqfLcn1/DYEfX1Xuew7ff/WGPN7cZaGgf37qQzj536ccUT9+RgAgLlDhgCQnXXrN2oM49aOv0//LdkWgFyRN2nyVJVh585dEIX0vHml0yjLUbmyZShHjuwarV9H/ziWTp0+Q7ly5qSrV6/R6TNnNVr5yhFH1u4/cFBlGPffzRVzRYsWITs7WzGsUaOGog/BtKhVqwZlzpxJowVpx07dqEXzZqLv8QsXL9HFi5dEX4RShVJj4JbYhw4fES9XV1eqUKEc5cubVxTsuWL23PkLor8qddxqWI774ZuRI+jQ4f9UbmS4r72mzVpRo0YNxHfjdFt79+0XrZ+V8Y38mJ9+IDkZNnSwSM/GfcyrV6pu37GT6tSuRVmzZhWtBU6dPi35IEDu53L3bl3p9xmztFa+cqt5Hicp34wcRkeO/KcSzMAp7Hyq1aSqPlVEC6qMGTOKrlu4kvjK1Wvi+NaHhg3q09hxE1SGceo8Y5x3+v7e+p4fd3/DmTg+fPjyMIwzBjRr3pqaNGlEuXPlEhktDhw8RNmyZdP7dfD5ixeSWXik/PnXfI1h3436RmufiFL7uEGDeqlYSwAAALBEu/fsEy9dcMvM5s2aUXrSu3dPce+hTalSJZO9F5w9a4YoV37+/DlxGG9zvn+qXauWuP/hCpqPnz7R3Tt36dbtO5JdxqUW308uW75SvLy9vUWZPru3t1jm+/fv6b//jmn0wc3PlKpV8zHo99Dn/LiCauqUSdSpi2q2y3v37ot7hKZNGov7mTNnzop7CH0/2zD1Pk6OMbdPtqxZ6f79B6LyVjFfvm+8fPmKxrhtWreiypUqqgybM2uGqGBWvn+7e/eemF+TJo1FlpLr12/QiZOnNObXrm0bata0CckNP1viZ63Kxk+cJPpd52duikYFHPju5eVlEee3Iejru8pl3+n7t8aY36tz5w40ddr/NAJ/lIMc5NpNAwBASiAgAGSFI/B27NRMJ96oYUOd0gG3bdNKIyCArd+wSXb9rieFK0Km/DqJ+vTtr1GZtWPHrsR/lyhRnKZN/ZVatm5Hcta1S0f6a958lRTWyhVzClmyZElzgdDJyYlm/D6N+vQdoJL+nAv2W7dtT/w3V77yDUL7Dl3I1PjGkPurOkaa0eDKunTumKaAAEPuBxcXZ9q4fg317ttPpRKdtzsHHWhTpnQpWr1qmajslBO+Aduw7l8aOGiYqDRV9u7de9qg1veZOZ7L2bJlpcaNG2rdP1xxnDVrlmTPt00b19LX/QapZNzg73fm7DnxMpT8+fNR+XJlReW4wtFjx0UUPR+Phjzv9P299T0/3rfLly6mrt17isAcBU55p3zccfDU8mWLqHETzewWcrVnr+oDfv4O6mlBAQAAAJLDZYhVK5amu26HWjRvSpkyeYm05VJ6q3W3KKVY0SK0eeM6+rr/QJGNTzkTmj5T1+vCz8+Pdu/2S3Icrgia8ft0jVa1+v4e+p4fB72O/3kM/Tplmspw3ner/1mT+O9qVX2oc+eONGLkKNIXOe1jU2+f4iWKUeNGDUVQv/J81ZUvX45mz/pdYzjf629Y/6+41+PjVYEbF6xZs07r/Lhv9blzpDObmNrXfftoVL7ycyZ+9qqsQ4d2aapUltP5bWhp+a5y3Hf6+K0x5vfiZzKcAYCzyUrp0R3ZAQDAMqDLAJCVvfsOiBaQ6tq1ba3T9Lly5RL9a6nbuGmzRt/YcteqZXNasvhvypoli2QlIxdU9u/dRe7u8kizntx++Wf1ChGBawwtWzSnNf+slFweR5I3a9qYjhzaR5kzZSJT6dO7p+gDnbNaJIcjUflGcP483Vrcmmo/cOXx7p3baNbM36lIkcJJjst9tXNE/8EDe8R6yRHfZK1bu5pWrlgi0p3xsaONp2dG6tihndmdy0mlaNM1fZunpydt3bKBFv09T/L6q463I+9/bj3BN+lp0V2t2wNxc79vv1HOO31/b33Pr0aN6rR39w6qpNZCRaFWrZr035EDlCd3bjIXly5fUXmYwzp36qg1mwAAAACAuixZMosWgqdPHjV4H9FyxN1VdencSfIzF2dnat9etwDl8uXL0snj/9G4sT+KYPvkcPm7dKmS4t6HK15Si7M6tG/XRrK7SKnKM+5aateOLSLI1xjfQ9/z+/abEbRs6SLRelhb131bNq8nOx3ub1LKVPs4JYy1ffp93Yf+Wb2cvLNl0/iM70X48+1bN2mtqPWpUplOnThC334zXFSSJoUzxK39dxX9veAvnfq7NwV+RjtxwjjRWl2f5H5+y/m7mnrfGeq3xpjfq1+/PpLPFvi7dO7UPo1rCAAgDxnizK2WFCzagQOH6KZa/0hc6TF82BCdC8KnTp2hc+fPawznArqHh4f429fPj9auXa8xzsgRw3SqKJJy8uRpOn9Bs+/pgQP6k6urC6UlhRSnI3vw4KGo7MrunY1q1qwhHmQoWiuv/udfjel4m3Ff0govXrwUgRHqhcpR345UGabreKnB/V5zhQ6nRwsMCKTIqEiVz+vVrUPlypXV23pw6/SzZ8/Tvfv3KTIyirJlzSL6iMyZM2eS2059n6VkXXiZUhGlHJGeM0cOyf3LKcrfvHlLnz5/FlHisTEx5OziLFKFcTQ53yhok5rtZKz98OrVK9F6m7tv4L7p+YYqU6ZMokKWKzKTY8jtnhqcao6/D6f1DwwMIltbG5FundOvlylTiqytrWV1LuuCiwCcsl09NR5fB0cMH5pkEIQ23BfilSvX6LWvr9hO1tZW4tqb0cODPL08ReW1u7s76UNYWBiVLltRJTV+o4YNRCBHUtJ63hnje+tzfnfu3hMpLT99+iweQFWqWEEEPDDOIPD3wkWSASF8vqaG1DGa0gd7UufTmHHjadGipYn/5nGuXj6XeE0HAACA9OPJk6cqGeC04XIt34dwFrTChQtRkcKFElMHJ2XW7Lka/Qe3b9c21V0Ralvf5s2bUtEiRfT2DIK7w2rXrk2S0716/ZrWS3TVmD9/fpF1MTW4W6vrN26KMizf+zk6OpKHu7sov3LgOHdRp3xPo6/7My7T+3/4IMrz3De4lZU1ubm5Up48uUU2upRmotP399DX/PgeXvFsIzw8grJn96ZaNb9KbOnK5f29apm0nJ2dafCgASn6/ob6Lik5VrlrM+6mTxlX0n0zcrjBtw9nHFV/rlC3bm3R0lyxHO76j9dR3NNn96batWqI4G5d8XWFn8Xcvn1HpKvne1N3NzfRrQGnjNelVbau29PQ2z0oKFjMn48NPiZ4+yjr26dXiraNnM9vQ27LtH7X1PwWpGTfmeq3xtDfS0q//oM1fqtbt2opMisCAFgCBAQAAACA2eKHtVOmTle50b504UyKK/RB3jhwoUy5iuIBiUKXLp1o/l9zTLpeAAAAAABgGZILCAAAyzZ12v9o5kzVZwycZaRO7VomWycAAH1ClwEAAABgtgb076eSdjE6OlpkPQDLwtkzlIMBOGvQ6O/1108qAAAAAAAAAKRPImvnatWsnZw1onatmiZbJwAAfUNAAAAAAJgtFxdnGjvmR5Vha9dtoLdv35lsnUC/uEuL+QtUU/QNHNBPpE8EAAAAAAAAAEiJyMhImvrbdJoydRqN/OY7qlm7nujyVNm4sT+mqitNAAC5sjH1CgAAAACkRc8e3SgwMIgiIyMSh/n5+Yl+AMH8+fm9od69uif+m2/IOTMEAAAAAAAAAEBKRUZG0cxZc7V+3rlTB2rWtAk2LABYFAQEAAAAgFmzsrKiEcOHmHo1wEBy585F33/3LbYvAAAAAAAAABiMi7Mz9evXRyMTJQCAJUBAAAAAAAAAAAAAAACkW3Xr1CZnZyeVYfny5jXZ+gCA4djb29HYMaMT/+3u7k65cuYkH5/K5OHhgU0PABYpQ1xcXJypVwIAAAAAAAAAAAAAAAAAAAD0y0rP8wMAAAAAAAAAAAAAAAAAAAAZQEAAAAAAAAAAAAAAAAAAAACABUJAAAAAAAAAAAAAAAAAAAAAgAVCQAAAAAAAAAAAAAAAAAAAAIAFQkAAAAAAAAAAAAAAAAAAAACABUJAAAAAAAAAAAAAAAAAAAAAgAVCQADIhmcmb/ECAAAAAAAAAMAzAwAAAAAAgLRDQAAAAAAAAAAAAAAAAAAAAIAFQkAAAAAAAAAAAAAAAAAAAACABUJAAAAAAAAAAAAAAAAAAAAAgAVCQAAAAAAAAAAAAAAAAAAAAIAFQkAAAAAAAAAAAAAAAAAAAACABUJAAAAAAAAAAAAAAAAAAAAAgAVCQAAAAAAAAAAAAAAAAAAAAIAFQkAAAAAAAAAAAAAAAAAAAACABUJAAAAAAAAAAAAAAAAAAAAAgAVCQAAAAAAAAAAAAAAAAAAAAIAFQkAAAAAAAAAAAAAAAAAAAACABbIx9QpA6j179pzOX7hAFy9epk+fPothP/34PRUqVFAvmzUmJoaOHjtOJ0+eJn9/f3Jzd6MK5cpRkyaNydnZCbsOAAAAAAAAAAAAAAAAAEDGEBBghhYvWUazZ/9Jb9+90/isf78+egkIePr0GX3dbyBdu35D47Ps2bPTkkXzqWpVnzQvBwAAAAAAAAAAAAAAAAAADAMBAWbo3r37IhggT57cVKVyJfLy8qK/Fy7W2/w/f/5M7Tp0FhkIOBNAzx7dqUSJ4vTq1Wtateof8vX1pU5detD+fbuoeLGiZC7iYmMo9PpFCji8k8If3KbYsFCycnQih8IlyL1+S3IqU4kyWFmbejUhGdiPAAAAAOlTTGwcnX3wjraee0E3nn+kkIhocra3odJ5PKmtT26qWjgLWVtlMPVqAgAAAAAAAADISoa4uLg4U68EpMy9+/cpo0dGypo1i/j3xUuXqVHj5uLvvbu3k49PlTRt0rHjJtDCRUvI3t6e9uzaTuXLl0387N2791SvQWN6/dqXvqpejXbu2KK33eeZyVu8f/T3I32L9H1JfrMnUJTvC63j2GbPTd7fTia77Ln0vnzQD+xHAAAAgPTp+ftgGv3vZXr2LljrOHmzuNDv3StQnswuRl03ADAOQz4zAAAAAAAAsGRWpl4BSLmiRYokBgPoW3h4OP3771rxd5/ePVWCAViWLJlpws9jxd+nTp+hO3fukjlUIr+aNCLJYADGn7+aPJIi/V4abd1Ad9iPAAAAAOk3GKD/wjNJBgMw/nzAorP04n3S4wEAAAAAAAAApCcICAAVJ0+dpuCQEPF3u3ZtJLdOixbNRPYAtm//Admnl+fMALHBgTqNHxsUQH6zJojpQD6wHwEAAADSbzcBnBkgIDRKp/E/h0TSD/9eFtMBAAAAAAAAAACRDTYCKLt167Z4t7W1pTKlS0luHAcHBypZsgRdvnyFbiaML1eh1y8mmxlAHY//eur3ZJMxE1GGhD5IlboizaD4h8ZnyiOpjaMkQ+IwbfOR+uzLh18Wp/6Zykom+5nm95Dob1Xyswxqs5ZaRvLb5svy1eejvJLx75y1ITX78fPezeRYvCxlsLWjDLa24t2K/7axpQx2dkTWNkr7AwAAAADk5uyDd8lmBlDH45978J6qFzVMVjUAAAAAAAAAAHOCgABQ8fTpc/GePbs32dhoPzzy5M4tAgKePn0m6y0YcHhnqqYLv3dD7+sCxvdh3eKkR8iQIT44gIME7BICBUTwwJcAAsXfIpBAKZgg8W8t01pJzkdzvmI6KyRrkUMWCg4g4mtG+IPbFBsWSlaOTuRQuAS5129JTmUqUQYra1OvJgAAgNmJjomlkIhoCg7nV1T8e1jCe3gUBYVHU0jC8KDwKArhd8XnEVH0OTgyVcvdcu45AgIAAAAAAAAAABAQAOqCgoPEu5ubW5Ibx9XVJX78oPjxdeGZyVun8R488dXbjslw76Zqw3sAZXFxFBcVKV4UarpNE2dtQ8QBODa2RDbxmQvE37a2RNY8TPFSjKP6ip/eLmF86XHip7WTng8vwzodV3a/96MM6+ZQhveq157Y0GAKvXZevOIyZ6e4Lt8QZdbtOgYAAGAJ4uLiKDwqlsIiYygkMka8h6q94ofFUmhktHgX/46IodCo+M94elO4+vSDXu8rCufPrrd5AQAAAIBliA0Noah3fhQbHkpWDk5km8WbrJycTb1aoGe3b9+hT58+U/nyZcnJyclstm9ISChdvXqNMmb0oBIlipt6dWTp3bv39ODBQypZsjh5eHikej6+fn705PFTKl2mFLm5upIl09c2M5b0tG+SgwwBoCIyIr4Fjm0S2QGYvb29eI9IGF+2IsJMvQYAycoQE03Er4jwVG0tfQS9xHGWAhvdAhBE0IGtWvACByZoBCAkjKM8H8X8VYIXEsbhfxu7CwcOBlg6mTKEJp2KWAQLLP2V4vqPJ9IxuAkAAOQjNjaObrwKpCN3/OnB2xAKi4ohR1trKpzVmeoVz0Slc7qRlZXlhZFGRscmUYmveKmOIyr/I2LENuJ/x8WRWQqPijH1KgAAAACAhQbNRjy+RwGHd1DwuWMUFxWV+BlnA3XxqSOyTdoXKCqbrkrvP3hA79/5i7/LlCmd2NhPWXR0NJ07d4FsbKzJx6eKCdZSviZO+pX+++8YnTt7ggoXKkTm4vmLF9SydTuqW7c2bd64jixFREQEXbx4Wfzt4eEuureW8uzZc3r16jXlzZubcubMKTnO0OEj6dq163TtykXJz9+/96eXL1+JR9YFCuTX2pA2KjKK2rbvRH379qLpv02h9LzNlK859g72VKliBZ3WkbORv/f3p8yZMlG+fHn1No3c940xISAAVCgi3MIjIpLcMmFh8RXtzimIiPvo76dTBgF9tr554ugsWvkCQNIyxMZyRBAXD1K9qfRxi5NsNwsJXTaILhl07O6B33l8Uuv6gYMQ3myYQ1E6XiMyhAaR3aZ5lPt/S9F9AACAGXn+PphG/3tZox96ruy+9jJQvPJmcaHfu1egPJk1H4yZOtW+SKGvSLXP72FKqffVUu2LFPz8eUT8vzkgIL1ytrdBq34AAAAA0CvuYvLNgt8o9MpZyc85OCDo5EHxcipflbINGSu6pDS1WbPm0qbNW8Xfw4YOpsmTJmiMExISIiqPucLz2ZP7JAc3b96igIBAqlChHDk6OppsPUoUL04R4RHkZMJ1gC/8P3wQxypzcHCgixdOU47smnVKq1b/S3P/nEcTxo+lb0YO1/j86LHjdOTIUfpl4nhydv5ynt65c5dWrvqH9uzZR35v3iQO5wCfmjW+ol8nT9SoUM+TJzd16tSBVqxYTQP6fU358+dLV9uM7dm7j/buO0DHjp0gP7/4usBcuXLS9avaAwcU8/zxx3H06PHjxGEF8uen6dOnUL26ddI8jdz3jTEhIABUcPoY9sH/Q5Jbxj/hc4+E8eWK+//mdN8plcHenmw8MiX8K04lAlR1kOLfSk2n1JtRxUlMT1rmozy+RHOsL8vXNp+kP9NcvkSTL23LUBmUxHyS2jYAyUjswoFCZLmtonxfUOiNS+RcFpHSAADmEgzQf+EZCgj90mpHCgcLDFh0lpYMrEq59RAUwGUuDjjgCnpRoR+mWoGvUaEfFiUq/xUV+iHhUWJ6SL3SeTyx+QAAAABAr8EAr3/7niJ0rCznoAEeP8fYP2QRFKCwZOlyGtC/r9bWv3IydtwEOn3mLF26cMaklXiTfhlvsmVD0sLDw2na9Bk078/ZKd5U0//3Bzk5OVKf3j1VhnPwzNJlK8TfmTJ5Ua6cOSk4OJgeP3lKx0+cpMZNW9DO7VtFFxLKhg4ZSGvWrKOZs+fS/L/mpKttxiZMnCxa7LPs2bOTr2/yXfgdO36COnXuLjKUeHl5Ur58+ejp06f0+MkT6tK1J61bu1qjgj8105jLvjE0BASAikKFCor3d+/fU2BQkNY+NfjkYoULyztFDqdnSk1AQLYRE1HhZ0BaAxuU/1T6LOTaeXoze2KKl+PZoQ/Z584vonO5kjlWVDbH//3lXenv6EiKi1T8HRU/fmT83xrjKiquEfCQ7gQc2oHrAwCAGYiJjROZAZILBlD4HBJJP/x7mdaOrCla53NFPVfMB2mryE9oqR+UMJ56S/1YxETqzN7GilwcbcnFwYZc7G3JxdGGXBzi/83779jtL60ydNXOJ0+KpwEAAAAA0PYskzMD6BoMoMDj83Teo36VRfcBRYsWoXv37tNv036nBfP/NPXqAKQJ91/v6OBA69dvpKFDBlGxokV0nvb27Tt08eIlate2jUYXGiWKF6MZv0+jZk2bULZsWROH37t/n3r1+poePnpMv0z6lXbu2KIyXdEiRahUqZK0ffsO+m3KJHJ3d08324zx9uL6wjp1atHHDx+pVp0GSc6PK/S/+/5H8d61a2ea9cf/yM7OjiIjI+m7H34SFfjf//ATXTx/mmwSujhPzTTmsm+MAQEBoKJihfKJhZwzp89S48YNNbbQmzdv6cGDh/Hjly8n6y3oVKYS2WbPLVr16orHdypd0aDrld4lFoB1LAg7l6+aqv2YsWUXg6Z2F4ENMTGJAQQcPCCCCBQBBEkGEygHKWgJUFCab+LfPI3afHkdwHhCb12m0NtXybFYaXQdAAAgY2cfvNPoJiA5PH7N8fsoGrX5OrO2yhBfkZ9QgS/17upoQ84J/3ZNeOd/uyZ8bmtjlWRgR9e5J1K0L7kLCJ/CmXX/EgAAAAAASYh4fE9rNwHJ4ek4MMChQFGTb+N+ffvQrDl/0sZNW0RlYIkSxVM8j8+fP4tWwDGxsZQnd27KnFmRZfeL69dvUFBQMFWuXFFU1ilPe+vWHfF3tWo+ZGX15T7A39+f7t17QDlyZBeVsJcvX6WAwEDx2eXLV8jX90t3xOrTspcvX5Lfm7cirT83erS3t5dcf+77PDg4JHHdeJ245bedra0ImLC1tZWsCP306bNoEa7ocllZVFSU6Gee+zLP5OUlshloCwBJzfJ1wRWkHOwRGRlF+fPnFRW/2qivQ0BAgNin3I20T5XKGq3JHz16TKFhYZTdO5vWzBKKfZsla2YqXKgQxcbG0sNHjygwMIjy5c1DmTJpHieK9PwfP36ivPnyUM4cOVL0ne3sbGn06O/o21E/0OTJU0XLcF39s2ateG/TuqXGZ+3bt5WchiuV/5jxP2rVpj1duXpVcpy2bVrRpMlTacuW7aLPerkx1DZjyl2RcEBAck6eOi2Ou2xZsyZW7Mevox3NnDGd/jtylJ4/fyGyMiha/KdmGnPZN8aAgABQUa5cWdGvB/+ALVuxUjIggIeLg8fGhpo1ayrrLciVwd7fTqZXk0ZQbHB8ASIpVq7u5D1qMir5ZEau+1EU7GxsKINStJkpxMXGJJn5IFZLYEFyAQuSwQpJTJtuREeT72/fk7V7RnKpXJNcfGqTQ+GSlEHtRgQAAIwjPDKG3gaEkd+nsC/vn8Po1L13qZpfegsGcLa3+VKB75jQQp//7ShRsZ/w7swV+wmfO9haG7S1Ewcc/N69gk5dPzAPZzua0b2CmA4AAAAAgL3/Zz5FPP/S13RKRaagkZIU35k/k1323Kma1j5PAcrcYyjpg4OjA/04+jsa+c13NOnXqbRx/Rqdp7158xZN+OVXOnnylKjsVajqU4V+/99vKsEFi5cso3XrN9LWLRuodq2aicPXrttAP4//Rfx95NA+URehsGTpCprxxyyaO2cmVa9WNbG/czZw8DCVdfF99VT0g8727TsgWmtzq20FR0cH6tqls2Q/56O+G03Xrt+gq5fPi77S16xdLyr0WcaMGWna1MnUsWN7lWkmTvqV/vvvGJ07e0JUditcvnKVFixYRPv2HxAV5wpZs2ShH74fJVnpmJrlJ+eff9fS5F+n0oeESlgOKujapRP16N5NcnzFOnArag4Q2bx5q1gHXv7jh/EBGxzQMWHiJNqwcbPKdytSpLCo+G1Qv57KPHl+bdt1oi6dO1KbNq3EMl69ei0+4/vFpk0a0ZzZf5CXl5fKdJN//Y0OHjpMk36ZQMOHDaaU6t6tCy34exEdOHiIzpw5S9WqVdVpOu7nnlWpUilFy+P+6Jni+FNXuVJ8Q9Njx4/LttLZ2NtMm9Onz4j3pk0bqwQOMf53s2ZNRNcNJ0+eTqzcT8005rRvDA0BAenQ3wsX06VLV8jd3Y1mzfxd4/NR344UEUJHjhylWbPn0rffjEh8yHfgwCH6668F4u9ePbtLRgDKjV32XJRz4p/kN3tCki3MuUU5VyLbeecy6vqBbrAftePAhwz21kT20gURYxDZEhTdLCSV8UAtuCBW5yCFJLp9iE74O5K7cPhyQ2JoMQGfRPcB/LLOmIlcqtQiV5/aZF+wmCzSwAEAWAL+feFU/m8CwunNp1B68zmc3nwOS3xxxf+nkEhKr5JKte+i1CLfWUtLfSd7G7OoOM+T2YWWDKomuoBIKlMAZwbgYIDcmTXTFwIAAABA+sXBAOF3r5ts+bEBnyg84BPJAVcUc/3A4cP/0alTZ+irr6olOw1XGnbo1JXCwsLJzc1NVIraWFvTk6fP6Oy589SkWSs6sH93YvrxOrVriYAArkRXDgg4euy4aGTIrdn/O3pMJSCAPxPT1qklWv9zUMDNW7cpMDCQypcvJ9KcKyiyA2zYuImGDB0p7hu54r9ggQL03v+D6Lt82fKVdOPmLdq1Y4tGxSEbPHQ4nTt3gXLmzEFZMmcW3+XTp080ZNhIkfa8bNkyyW4XTk++bfsO0ac6t+7n7AGvXr2it+/e0fejf6I4iqOv+/aWnFYfy2crV/0jKt+Zq6srFcifj3z9/GjV6n/p1u34yn1tBg0ZLrIveHt7U548ucjdLT6NOgcAtGrdTlTyM87a4OXpSY8eP6b79x+IftqXLP5bsqU4L3PL1u3i2WjJkiUoKCiIXrx4SXv27qdnz1/QoQN7tFamp4a1tTVNGD+WevTsSxMnTRHzT87Hjx/p4cNH4jhWD1BIzp69+8R7o0aaDWlZmTKlxTrxecHHpRyfERt7m2mjyEJeUkumEkWQES83LdOY074xNAQEmCHuq2TGjNmJ//746Uth4n+/zyRPT8/Ef//ww7cilYmyc+cv0K5deyhLlsySAQE9unelI/8dpd2799KUqdNFlBr/mL9+7UvXb9xMPLHGjx9L5lSZnPt/Syn0xiVReRf+4DbFhoeSlYMTORQuQe4NWoluAgzdohzSBvtRvsQPqK0dWdtqFrCNKU7RhUNymQ6ioujjtn8o8rlm4SA1Yj75U8D+LeJlkymrCA5wqVqH7PMWSpeFCwAAXUVFx9L7wHDyS6jcV2nlHxBf6R8RZbxgL0tKtW9pOChg7ciadO7Be9py7jndeP6RQiNjyMnOmkrn8aR2PnlENwHmEOAAAAAAAGAqXCE2ftwY6tajt2hZf+jg3iSfXXHL8cFDR1BsbJxo4d25U4fECvaIiAiaN/9vmvrb/2jSpCm0ft0/Ynjt2jXFPBWV/Ipxz549R40bNRCNFY8ePU7fjfpGfMYp669evSZS/SvSxu/auZVatGxLp8+cpcUL54s0/Mq4BftPY8aLir3evXrQ1CmTyNHRUXx26PARGjBwqOjvfPmKVTRoYH+N78UVhju2baYaNaqLf4eGhlL/AUNEa//V/6zRqUK+UqWK1LhRQ2rQoF7iNuT14awF/QcOpt9nzKQ+vXtqdG+gr+XzNpj4y6/i72FDB9P4n8ckdjnAwRLDR4xKcnpeh40b1lD9enVVhi9eslwEA3Bj0KWLFyauI3cz8N33o2nT5q30w+ifqFHD+hpdKHAmiXr16tDCBX8lVhxfuHiJevfuJ7pe4EwQypkAihcvSiEhISLoILW47/rKlSvRhQsXaeeu3dSyRfMkx+cuGng/5dLS/YE29x88oGnTZ4juGMb8+L3kOLw9vLw86d2796IbBc66oAs+N2JiUvbsgyu4XV1dZL3NkvL5c4B498okHWCQKWE4Xx/SMk1a940lQUCAGfJ//0FEnknhvjGU8Q8OqcYDJIt/oJYu/pv+mDmHFi5aIvrk4BfjH5T27drQlF9/ITdXVzInXNnvXLaKeIH5wn6EJI8Pa2vKYO3IOdCSP5ZsbMjvj3F636DR/m/p856N4mWbNbvoUoBfdrnyIzgAANKd4PCo+Nb8n7606o9v5R/f2t8/KJw4yYw5knuqfUvElf3Vi2YRLwAAAAAASJ0mTRqRj09l0UJ9+45dWvsEV6QJ5+6F69atTYULFaQrV66KikGRLZRI9DnPlXDHjp8QLf85AwD3F1+6VEnRuPDt23eUNWsW0UgxNDSM6tapTS4uLqIVOVdoc4Um12nExMSIzAK64gaNXOlXrFhRmvH7NBHooMDp7MeN/ZFG/ziWtm7bIRkQwCnqFRXdisrC0T+MEhXyd+7e02kdOD2+okU9t/APDAig6OgYkUWhZMmSIiDh4aNHVKRwYYMsn7cBt8DnDAqTfhmvcn/ZqWMHunrtOi1evEzr9Lw89WAAtm3bdvHOXS4or6OLizP9OXcWXbp8RdQX8bHBqduV8Xdf9Pc8lUarnKr918kTqf/AIWLeygEBE8br59nsLxN/pqbNWtGUKdOpaZPG4jjU5oP/B/HukdFD5/lzloMOHbtSZGQkrVi+mHImUTHOAQNc6fze31/nSueOnbtRSEgopYR6txty22bJiYqO7yrDxlp6ubY28cEtkUpdFadmmrTuG0uCgAAzxP20cEoWXcdVN3jQABHxo5xmRx1H+Y0dM5pGfTtCRIP5+/uTm6sblS5dUpw0AADmzqlMJdFVSFJdiWjgm4uYGJ1Hj3rrS592rBUvXhYHBnC3AnY58qRupQEAZIRbiPgHRcS37Fe08E94V1T+B4dHk7nJ7ulELSrktIhU+wAAAAAAAFK4srdxkxY0dep0at6sidaNdONmfMZgTv/Pr6Rwq1sOBlCk/ueAgKPHjlHnTh1FRgBWt24dcnZ2pvUbNtGpU6dFcILis5QEBChSh3OAgXIwgAJnIuCAAE5xL4UDGdTlzh3flTBXsuvita8vjR8/SVTicwYEKf7v/SUDAvSxfMV3420tFWzOfagnFRBQ46svlf3KHjyM37YNG9TT+Mze3l7sJw4I4Bbz6gEB5cqWUQkGUKhfPz7wgKcxBN6eTRo3is+wsHpNkn3EhyfsKwd7e53mzZkU2rTrJOrIVi5fotE3vTpFvVt4WLju6+9TJUXjMw6skes20wVfBxhniJASnDBcMV5qp0nrvrEkCAgwQ5yqpV3b1qmeXurHRhvuzyUl4wMAmFO2Ce9vJ9OrSSMoNjgw2fGtXN0px4S5FBcaTEHnjlLwueOiqwBdceDBp62rxcsuVz5y8akTnzkgW3wqNEi7mNg4OvvgHW0990Kkkg6JiBYteDmVdFuf3FS1cBZU4AGkQHhUjErlfmJLf07l/ymM3gWGU3SMPJv3Z3SxE+f/qw8pi7Bn37cogRboAAAAAAAWxD5PgTR1Txnx8Dbngk/9CmTIQPaFSojMlsZc96Rwq+1mTRuLvt25v/kO7dtKjsep7FnevHkoR/ak07orV8zXqV2b5sydJyr7RUDAseNUIH9+UenNqf0VXQpwQABnF+DMxNWrV9N5/SMi4iv0PDzi+71X5+ER3/pXW0W9VIWhIrW/IvtBUni7cJcGz549F987f7585OnlSfYJ3SlwZgBuiRwVHW2Q5StvA3c3bdsg6YadWbJIZ16LiIgU+4db+0vJmNBKPDxcc9u6a9kfXHnN24nnbSjjx4+hg4cO04w/ZlGnTh20jueZ0DL8s0RaeXXXrl1PaL0fQv/+s0Iyo4K6T58/xy/HSzMwQptNG9aSKRhim+kqu3f89eT5C+nGei8Shit3J5GaadK6bywJAgIAACDdssuei3JO/JP8Zk9IMlMAt+73HjWZ7LzjI3UdChajTF0HUfjD2xR87hgFXzhBMZ8/6rzcyJdP6SO/Ni0n+7yFErsVsM2cTS/fKz16/j6YRv97mZ69C1YZHhQeTafvvxOvvFlc6PfuFUQ/1ADpHT9g+BwSSW8CwunNp/j0/YpKf0UQwKcQw92op4WNdQbK6u5I2TziX1k9HMhbvDuK9ywejiIdPwcJdZ17QuO6kBS+TnA/9AAAAAAAYDky9xiapunfLpxOQScPpXp6168aUNZBP5LcjB8/lvYfOCQqAxs3bphkpXFVnyo0f95cneddpUolcnZ2EpX9XDF+69Zt6vd1n8QGj6VKlhAZBx4/fkLPn7+g6tWqipT0ypLqYi1z5swqmQLUKVqi87IMgdP1czAAp+tf++8qypJF9T6yfccuyWZUSCvFvnn06JHk548ePU7VfDNnykRv372jh48eU/FiRbVmJlD/zorW9FKePHkquoXIljUrGUrRIkWoS+dO9O+atTR/wUKt42XNFr/dPn5I+lnuiROnqHvPPiIYaP3af1W6T0jKx4+fRPADb0e50/c2S4kyZUrRv2uITp85S9+N+kbj8xMnT4l37n4kLdOY674xBAQEAAAApfeggNz/W0qhNy5RwKEdFP7gNsWGh5KVgxM5FC5B7g1akVPpiiKjgLIMVlbkWKSUeGXqMYTC7t6IDw64eJJig3SPlox49lC8PqxfQvYFipFr1drkUrkW2XihQiolwQD9F56hgFDp/qEUuFJwwKKztGRgVcqNoACwcNExsfSOK/vVW/grvSKiYkmOXB1s4iv3MzrGV/xn/FL5zy8vF3uy0iFdP6f05yAgXa4PzMPZjmZ0r4BMIgAAAAAAoMK9fqs0BQTwsyU5KlyoEHXr2plW/7OG5s2X7qKYU/Jzxfz2HTupb9/eVKF8OcnxOJ26orsARZfE1apWpUOHj9Bf8xaIoHSel0KdOrVp7p/zaOWqfxL+rdldgJ29ndYU+hxAwHbs3E3ffjtCVGwqxMbG0u+/z1QZT984yIHVrlVDo2L85s1bdPbsOTK0alV9xPuWrdvo++++UenXnjMjaNunyc63WlXatn2HCBRZvnSRSmAGt5jft/9g4njq7t69R/v2HRCZH5TNmj1Xcpo7d+6KStq8+fJQzhxpz6L600/f05atW8V3b9myueQ4hQoWJHd3d7p77x5FR0eTjY1mNenuPXup/4AhoouEjRvWiIwauuCuFIKDg6lM6VJiWnOgr22WUhyE9ONP4+j48ZN06fIVqlihfOJnl69cFcM5a0ZTpWMpNdOY877RNwQEAABAuseV/c5lq4hXaqd3KlFOvDL3HkFht6+KbgVCLp6i2FDdW6ZGPL4rXv7//k0ORUrGdytQuSbZeKTPNEa64BbAnBlAl8o+xi2if/j3Mq0dWROVfmDWgsOjVNL4vw0IJz/xHibe/YPC05TR0lC4Hj+Tm4NKBf+XVv5O4t3FwVZvy+OMIEsGVZPMIKKeGYCDARAsBAAAAAAA6uwLFCWn8lUp9MrZFG8cns4+/5fKarn5cfT3tHnLVlq5Mr5iXl2hQgWpW9cuogUxp8jv2KEdVa1aRVT+cxDA06fPReVpkcKFadlS1RbGdevWFgEBS5et0OgSgPuh54AA/kzxb3V58+QR79P/9wf17tUjMc1+tWo+VKpUSRFEwF0SNGrcgoYNHUSlS5Wi9/7+tGbtOjp//qJY5tAhg8gQ+PuyhYuWkJ2dPZUrW4bCwsPo8uWrtGLlaoqJMXwAfunSpahmja9Eq+i69RvTsKFDqGiRwuTr60tLlq0Q2RdSg7fZzl27aceOXdTm4yfq2LG9SBl/9dp1WvD3QtHSv3GjhlSsqOZxzdu8z9cDaED/r0WWiJDgENqydbs4Drhl9pDBA1XGn/zrbyJl/aRfJtDwYYMprbJ7e9OA/v3EsbV581bJcbjCmLvJPnDwkAhg4GNJ2ZYt22jQkOEiiOXncT9RZEQknTp1RmM+lStXFIEvyq5cuao1WEKu9LHNFFkgfH394v9++jQxMEV525UqVUIEFjDugqRH966iy5KOnbrRd6NGUtGiRUQGipmz5ort37VrZ5VAl9RMY877Rt8QEAAAAKBH3B8cZxTgV1zfbyj05uX4zAGXTlNcuO59WYffvyVe/qvnk2Ox0vHdClSuSdau0n1xWSouyIVERNOn4EhRmf8xJEK88785nfkD34AUpQNnPP6olReocHZ3cneyJXcnO/HycP7yt6ujLQIGwGRiY+PoQ3CEqOh/ExBf4a/euj84XLofQlOzt7VKTN+vXunPLf2zuDmQjXV8v4jGwkEBHAR07sF72nLuOd14/pFCI2PIyc6aSufxpHY+eUQ3AZxRAAAAAAAAQB23kM42ZCy9/u17inhyX+cNxIEAPF1Sqe9Nzds7Gw0a2J9mzf5T6zh/zJhGMTHRtG79RpFNgF/qvlKq7FdQtPrnSkH+XLlLAB+fyuTk5EihoWHk6ZmRypQprTF9ly6dRMUfV0LyS8H31VNycHCgv+f/RZ27dKdr12/QtOkzVKblFsB/zpkpWXGpD199VY2aNW1Me/bup+n/U112/fp1KaOHB23SUrmqTwsW/EmtW3egR48f0y+Tfk0cztv2l4k/09hxE1I8z/Lly9Kc2X/QqO9Gi2ADRRp2hQoVytO8v2ZLTtuqZXN68+ataG2unKGAK5SnT5si5m1o34wcJo7RT58+aR2nVavm4pg6fOQ/jWOEAxQ46IGNnzBJ6zzu3r5OWbPGp9JX4PnFz78FmZO0bjO2ZNlyWrRoqUYmjZat2yX+e+f2LeLcUZg6ZZIIXDl1+ozGtuYMGNN/m6KxnNRMY877Rp8QEAAAAGAgGWxsybmcj3hljoyk0BsXRHBAyJWzFBcRrttM4mIp7M418Xq/8k9yLFGeXH1qk3Olr8ja2dVsK/hFpX5Cxf7nkAj6GBJJnxMq+T8lVPp/TAgCiDJAVPW5h/7ipQ3fq7s6KAIE4t85nbjibzcn24R/fxnG73Y2ql1LAEgJj4qht2oV/G8/h5Pf51Dxzq38o2Nk2LyfiDK62FE29/gKf0XFv0jtn/BvPg/k+LCLK/urF80iXgAAAAAAACll5ehEOcb+QW8W/KZTpgDODMDBADydqRUuXEikzpfq852NGDGMrly9RlGRUYmt8JVxK+j58+bSwAH9RMtxbo0bGhYm+oPPmzcPNW/eTLK1OHdJwJXmnz8HUKdOHTTm2atnD7px46ZoSc4Vxuq4e4L9+3bR+vUb6emzZ6KlNj9XUozL3+fggT2iJft/R4+R35s35OToSKVKlaKuXTpSrly5NObJgQf8He3sNDPTWVvbiO2UO09uleEliheniPAIMW9lq1ctp23bd9KR/47SmzdvKEvmzFS/fj1q26aVaG3N8/JIaA2dluUn17r72NGDInDi9OkzFBkVJbZ7r57dxTbes2efWH9d10GBu5LgII616zbQ7du3xf72zpaN6tWrKyr9ubW/FM4QsHXLBvp3zTo6fuIkBQYGUv58+USrbs5ooK548aIUEhJCOXJk1/k729vZie2UMaOH5OfcAp2DITZu3Cz+LdUVQetWLWnsuIm0cdMW+vabEZLnS3LUt19YWJjY3sWLF9O5iwFjMfQ2Y7yfk9tu7u5uKv92cnKi7ds20daELBKc4SNzpkzUgM+jtq0lrwupmUbO+8aYMsTxFRRABjwzeYv3j/7xaUUAACxVbEQ4hV47T0Fnj4r3uKjIlM/E2oacSlWI71agQjWyctK8YTMGLkZwS9v4VvsRCRX68X8rV/pzJT//zcMio+XZb7k+cItjbQEDHgnDxTBn/nf834521rKsQIXUnxPchYWfqOSPT98v3hP+zZX/fC7IkY11Bsrqrpq+P7HS38ORsng4koMtgl4AAMA08MwAAADkcs/HWQICDu2g4HNHKS7qSxeGGWztyKVqHXKv31JkB8C9PqQXx46foLbtOlGXzh1F8Ig5mDR5qgjcOLB/N1WqWCHN8+MMGkOHjaS5c2aKAAhLpO9tZizpYd/oAgEBIBu4uQeA9Cg2LFRkDBCZA25cJIr+ciOpqwy2tuRUprLoVsC5XFWyclCNWE7pjW2YooJfvZKfW+4ntuL/UukfYcEV/MZga20lggY4gCAxYEAEEHz5WwQVKAUYcPYCK6Q3N4nomFh6FxgumcY/vsI/XGQAkCMXBxvJNP7c4p/fPV3skTYfAABkC88MAABAbmJDQyjq/RuKDQ8lKwcnss2czWQNNgBMyRwDAgICAqhCpapUvnw52rhesxuMlOAuBqpWq0U2tjZ08vgRrRkUzJ0+t5mxpJd9owt0GQAAAGBCnDrOtXo98YoJCaaQy6dFcEDorctcYtFpHhyNHnLptHhlsLMXXRRwcIBT2SpkZWdPYZHR8a3zgyPpY0I6/vhW+/Et9j8qt+YPiaCIKFTwGxN3ieAfFCFeuuJYADe17gpUggfUujhQvBu77/bUiImNo7MP3tHWcy9EX+/cxYSzvY3o672tT26qWjiLQSutg8OjVNL3q1f6+weGU6wM82txkolMrg7x6fvdE9L4uzvEV/gnVP67OGhPBwgAAAAAAAApw5X/9nkKYLMBmCFOkz950kTRJcWr168l0+Tr6vKVq5Q1axYaNWqkRVc463ObGUt62Te6QIYAkA1E+wNAeq2AlFynoAAKvnRKBAeE3b5GFPelkj4igw0FWjlSkLUTBVo5UaC1Y+J7kJUjBSqG2zhRkI0zRcRZZmHH3ia+cjs1GQpsrTOISl3e9+kJH9fqAQNuyhkJlLIQcBcH/LeDnfGOn+fvg2n0v5fp2btgrePkzeJCv3evQHkyu6R4/rGxcfQhOEK1kp9T+gd8Se0fFB5NcmRva5WYvl+jlT+n83d3MIuADwAAgNTCMwMAAAAAebp27TqNnzCJ6tWrQ9+MHG7q1QEACQgIANnAzT0AmIKhKyB1wenFlVP0q7fa//g5hD68/0ifgsIpIMaaIqzsyBLZ2VhRRuf4iuqMzvaU0YXf7Siji70Y5qn4zMVeDHe0s6bT99/Rd6supXhZs3pVoqqFM4vgD97OAaH8ikp4V/47SuPzyHTWRQIHXrhpyTigLSMBp6ZPaV+JfC72X3hGbOfk8LKWDKxKudXOST6X3n0OI7+E9P3x719a+3PFf3SMPINA+JjOllDhr6j4F638E/7N2xb9TwIAQHqGZwYAAAAAAACpg4AAkA3c3AOAsemjAlJKhFoFf3wqfon0/Al/h0bKs7/xtLK1tkqs1E+s5BcV+qoV/Yq/neysU1zhyS38u849kWRAh1SAx9qRNVOV9SEuLk5UOicVMBAQohpc8Dk0ikIj5Nnq3FB427qpBQ/EZxxIGKYWXODqYEtDl56jZ+9DdF6Gp4sdNSidnd4FhotW/m8CwkRXGHLdHonp+90dVdL4K4IAHGwtM5MHAACAvuCZAQAAAAAAQOogIABkAzf3AGBMqalIzp7RkX5oWZICwrgyP6FSPyShgj/x35EWW/lrY50hsVJftNh34XellvxKn/EwTk9vjBbNhgrs0Keo6FgKDJMOIPic8HegWoBBYFgUxcmzMTuo4YwIypX73mrvXq72Ru92BAAAwNLgmQEAAAAAAEDqICAAZAM39wBgDNExXDEbRUdv+dHvO26n641uHRdDbjFh5BobKt7dbWLIK4sXZcmXhzLlzkmerooKfntR+W+sCn5Ddv0wo3sFowcDpBb3dx8UHqWWcSAqIYBAW0aCKIqKSV9dGhgaH/KZXB0omwe/nBLeE1r3J7T0d3GwNfVqAgAAWDw8MwAAAAAAAEgdBASAbODmHgBSKj51+5fW1Z/VKkZF6+uQSApUSt8eFG6ZrfcZt0DmCnx3+wzkGhlEzgFvyCX4PbnFxFf4u8WGkmvCO//bKS6CtFXv23hlIZcqtcjFpzbZ5y8i20AA9awP5x68py3nntON5x9FVwzcDUHpPJ7UzicP+RTObPGttLlLA/7eiedAYjYC5XPiy/kQmBBgEGah3Vbowt7WSiV9v/ors5sD2dpYmXo1AQAA0j08MwAAAAAAAEgdBASAbODmHiD94krMkIholQpMRRr1pFpCc0CAJePKa5F+X5GGPyElP6fjj0/Zb5/4eUYXe3J10GzBH/HqGQWfO0rB545RlN+rVK2HTRZvcqlSm1x9apNdngJmERwAKRMZHaMSRKP4O1BLFwc8nDNtmAM+P7JqVPQ7ULaMTpTN3UGcQzimAQAA5A/PDAAAAAAAAFIHAQEgG7i5B7AM3Epb0Re6eopz5Zb6X1opx7/zdJaOG6dz+v3ECn6XhMp8Hpbwt+Jz/rergy1Z6alFOwddRD5/TEHnjonggOj3fqmaj613TpE1wMWnDtnnzKuXdQPzxOdsUJj2gAH14AJDnevZE9L284sr/r0zOlJW9y/vDnbWel0eAAAAmAaeGQAAAAAAAKQOAgJANnBzDyA/ESIl/5dKfJW/Q6Qr/LnP8zjLr9sXuK7eXdFCX6Wi/0ulvmKYp7M9uTrqr4I/rcEBEU/ui8CA4PPHKfrDu1TNxy5n3oTggNpk551L7+sJlp8NRHHtWHXsMT19F5zi+VUrkplm965skHUFAAAAecEzAwAAAAAAgNRBQADIBm7uAYzQr7h6S16J1rvKf6fnfsW1KZnLg8a1Ky3S9XMFv7n3SR8XG0vhj+7Gdytw/gTFfP6QqvnY5SkouhTg4ADbLN56X0+wbKfuvaXvVl1K8XSzelWi6kWzGGSdAAAAQF7wzAAAAAAAACB1EBAAsoGbewDdcLrtYE7THZqyyv3omHTSbD+Bva0VuTvZkYeTHbk72Yq/xbszv9vR289htPbU0xTP15IrIONiYyj8/i3RrUDIhRMUE/g5VfOxz18kMXOArZdlbivQ/3Wt69wT9CwFWQLyZnGhtSNrmn1QDgAAAOgGzwwAAAAAAABSBwEBIBu4uQddK43OPnhHW8+9oBvPP4rU0872NlQ6jye19clNVQtnMavKoajo2MQ+t1Uq85NoyZ+eUvIruDjYJFbuuylV7nMqfnctFf4Otkn3G44KyKTFxcRQ2N1rFHz2GAVfOkmxwUGp2ncOhUrEBwdUqUU2Gb1SNQ9IH56/D6b+C8+Ia11y+NxfMrAq5c7sYpR1AwAAANPDMwMAAAAAAIDUQUAAyAZu7kGXyqLR/15OsgUptxj9vXsFymPkSiJOyc/p9eMr979U6AeGSrfkD0z4m9P4pyccrOHmaKtSca+ozFduye+mVOHP49tYWxlkfVABqZu46GgKvXWZgjlzwKXTFBsWkvKNnSEDORQtLboVcK5Ug2zcM6Z8HmDxdL3Oz+heAcEAAAAA6QyeGQAAgNwEh0eR78dQComIIWd7a8ru6UQuDramXi2zcvDgYfL/8IHatG5Jjo6OFrc8fTP39U+p2NhY2rR5C+XKmZOqVatKcsd1BBs3baacOXJQ9erVyBLpa5+kh20lNwgIANnAzT3IpeI2NjZOtMKXbKmvno4/5Eur/qiY2HS1E+1trFQq7lVb6qu12ucKf2c7kc3BSmYZHFABmTJxUZEUeuNSfLcCV85QXHhYyjd6BityLFE2PnNApRpk7eKW8nmAxeLsHecevKct556LTDAcOOVkZy0ywbTzyUM+hTObVSYYAAAA0A88MwAAADngSqzbLz+Le9bDN/0oMvrL80A7GytqUDo7ta2Sm0rk8qAMGeRx73r27Dl6+uw5VaxYngoXKiT5nXbs3E2hoaGUOXMmalC/ntHWrUGjZnT58hW6e/s6Zc2axeKWl97X//iJk/T6tS9Vq+pDefPm0fg8JiaGtm/fSRGRkZQjR3aqVbOGyudr1q6n4SO+pTX/rKQmTRpJLuP27Tt089Yt8Uy/du2alN3bO9n1unP3Hj18+IhsbKypVMmSlDt3Lr1NM2DgENq//yBduniWsmTJTOlpn/C15OGjR/T8+QsK+BxAWbJkoXLlypKrq4tZbitLg4AAkA3c3IMhUrvzj5Ciwv6zlsr9QLXPg8KiKDadpeTninrlinv+O76yn1vuS7fmd7BLOiW/OUEFZOrERkZQ6LXz8ZkDrp6juMiIlM/E2pqcSlYQwQHOFauTtRNSwAMAAACAJjwzAAAAU+OuSyduuEon775LdtwaxbLQpE7lxDM3Uxs4aCht2ryV/jd9KvXv11fls+joaFG5t2HjZlHBuWXTeipQIL/FVnDP+GMWPXv2nKb99iu5uZlfAxVzW//OXXrQwUOHaeGCv6hjx/Yqn0VERFC//oNoz979VKhQQdqyeb1oLa7AASqVqnxFWTJnoqP/HVSZ9vr1G7Rw0RI6duwEvX335XzcuGEN1a9XV+v6PH36jAYNGU4XL15SGd6iRTP6c85Mcnd3T/M0HDRQtXot6tmjG82a+Tulh30SHBxCv075jXbv2Ud+fn4q83R0dKDevXrShPFjyd7e3qy2laUx/a8RAEAyzj54l6JgAMbj15m4nyKUonTTA24065ZES33Nlvy25OZoR7Y2hknJby64tXH1olnEC3RnZWdPLpVrildseBiFXD0rggNCr1+guKjks3kIMTFifH7RMltyLl0pPjigfFWycnTC7gAAAAAAAAAAWQQDDF1yju6+DtBpfA4a4PHn9/eRRVCAlLCwMOr79UA6cPAQFS1aRAQDeHtnI0v2w/ejyJyZ+/orBAUFU/cevenkqdNUvlxZ2rD+X/Ly8tJoic6Vyz+P+0lj+hMnT4sgFla8eDF68+YNffz4KcllBgQEUJt2HenFi5eiEr9GjeoUER5BJ06eol279tAH/w+0c8cWsrKyStM0XJFet25t+nfNOhr9w3eULVtWsvR98vHjR1qydLnIisLfn4OLnJ2d6c7tu/To8WP6e+FievX6Na1asVRlOnPdVuZKnr9EAABKtp57kartYe7BAJxmTFFx78aV+WoV/Fy576ZW8e/qYCu7lPyQPlg5OJJr1briFRsaQsGXz1DwuaMUevMyUUy0bjOJjhLdEPArg60dOZWtQq5V64h3K3sHQ38FAAAAAAAAAAANnIGUMwPoGgygwOPzdDN6VJRN9wEKgYGB1KVrTzp77jxVrFiBNqz7hzJmzGjq1YJ0wN/fnzp26kbXrt8Q6ej/Wb2CXFycNcZbueof0bq8ebOmGp+VLVOaFsyfS3Vq1xaZJTjTRHIBAXPmzhMV+0WKFKZdO7ZQpkyZxPC79+5T02at6MzZc7R163Zq375tmqZhHdq1pcOH/6M1a9fRd6O+IUvfJzwuZyDh4cpBRXzt5GCAn8f/IgIoOLNDmTKlzXpbmTMEBACA7HEf0ubOSSklv2ipr956PyFNv/IwRztr2d0sAOjCysmZ3Go0EK+YkCAKuXiKgs4do7DbV4hidQvUiYuKpJCLJ8Urg72DyBjAmQOcSlcmKzs76WliOdvARQo4vJPCH9ym2LBQkWXAoXAJcq/fkpzKVKIMVpbT1QUAAAAAAAAAGN7tl5916iZACk9351UAlcjlQXLx7t176tCpK928eUu0zl21Yhk5O0tnaYyNjRXjPX32XFTu5c+Xl0qVKqnSIlph1+49opVxp47tydramq5cuUbPnj8X/Yf7VKmitR/xpKRl+dy3/MNHj8na2opaNG8mxjl48DD5f/hAbVq3JEdHR415cN/nj588oY8fPlLmLJmpfLlyWtdbfXm3bt2mBw8fkZOjI1WqVEGjdXVy0rr+nPHhxs1b5Of3hpydnCh3nlxUpHBhvWzb176+dPz4SbEtFOuSGq9evaJ27TuL78Up9xcvnK+RRp5dvXqN7t69R82bNZHc/txSPyX4+21MyCgwdcqkxIp9VqxoEfp25HD6ZfIUWrt+Q2LlfmqmUWjatAnZ2NjQ2nUbZF/JrY994unpqdEdCeO6jSGDB4psDnys3bl7TyMgwJy2lblDQAAAmEVKLrng+nk3R9skKvPtyEMiXX96T8kP6Ze1syu51W4iXjGBnyn44knRrUDY3etcstZpHnER4RR89qh4WTk6k3OFavHBAaUqUAYbWzFOpO9L8ps9gaJ8VTOKxIYGU+i18+Jlmz03eX87meyy5zLIdwUAAAAAAAAA+Zm16zY99AtM9fTP3qesK1N136++SHkzp7wynBXydqNRLUqQvnBr57btOtGTp0+pTetWtPDvv8jWNv7Zirqdu3bT+AmT6OXLVyrDCxYoQH/OnUk+PlVUhv8yaYrob718+bI0aNAwUTmt4OLsTJMnT6TevXrovK6pXX7FiuVpyNCRdOXKVTE8b948iZXYM2bOpsuXr1C9unVUKtR5WbNmzVVZZ+bk5Egjhg+j0T9opupXLK9aVR8aOmykyLag4ODgQJN+GS9ZSapNWtafW2HPnDVHo5V8sWJFadrUX6lmza/StG1v3bxNw4Z/Q/ny5U11QMD9Bw+oXfsu5OvrSz26d6XZs2ZIBh+wk6fOiPeKFSuSPvB29XvzhlxcXEQLeHXNmzcVlfsXL14SgQBckZ2aaRQ4wKZ4saLieOIK95w5c5IcGWufeCZkH/Fwd9f4zFy2lSVAQAAAyB73sxUUrv+gABvrDCot9d0S0vAn1ZLfxdFW9DcPACln7eZB7vVaiFf0548UfOGE6FYg/L7qzVZSYsNCKOjUIfGycnYl54rVybFQSfJfv5hig5O+uedggVeTR1LOiXPJzhtBAQAAAAAAAADpAQcDXHlqugykH4Mj6WOw6TOg3rt3n+bM+UtUcvbt04t+/99vWiv/uK/w4SO+TeyjnVuPZ7Cyotu37og+wdt16EwH9u2mkiU1gxV69Ogr+guv6lOFvLw86fqNm6LiedR3o0XL9Q4d2iW7rmlZfvfufejlq1di+dyXeebMmZNd3o4du+nmrdtUtGgRypsnD9nZ29HzZ8/Fuk//3wxyc3OlQQP7S07buWsPEWhRvVpVypQ5E928cUsEXPw05meqVLEClS1bJtnlp2X9jx47TuN+nij+5vUvXLgQxURH05Onz8Q+58+VAwLSsm1T68q1azT25wkiYGHkiGE0ccK4JMc/f/6CeOe+7PWBsz6wQgULiOwL6jjQgYM4QkJCydfPj3Jkz56qaZSVL19OVHKfPXueOnSQXyW3sfYJnxscLOPpmZFq1FANTDGXbWUpEBAAALJXOo8nnb6f8rRc3h6O1KxCTpXW+8qt+Z2Qkh/AZGw8PMmjYWvxiv7wnoIvHKegs8co4vFdnecRGxJEQcf3i5fO0wQFkN+sCZT7f0vRfQAAAAAAAAAApBsrVq4W75wZ4I8Z07WO9/HjRxoz5mfKlMmL/v1nJVWupNoieNnylfTD6DE0bfoMWvPvSo3pQ8PC6L8jB0RadRYdHU3jJ06iRYuWilbwrVu31JqVQB/Lj46JppPHj1DBggVIV61bt6CxY0ZTgQL5VYafv3CR2rXvRH/9tUBrQAC3DD935oSovGcxMTHUb8Bg2rFjF23YtDnFAQEpXX/ux56N+nYE/TxujMpn9+7fpzdv3qZ52+bIkZ26dO6oU3CFlMWLl4l3zhCRXMUz464mWPbs3qQPgQHxjYg8Mnpo3Yfubm4UHh5OgYFBlCN76qZR5u2dTeW76EKk5b93n1KCj9kqlSuRHPcJb5v+A4dQZGQkTfl1Brm4OEuOl5ptBSmHgAAAkL22PrlTFRDwQ6uSVL1oFoOsEwDoj41XZvJo0l68ot6/EV0K8Cvi2UODbGbOFBB64xI5l1VNfwYAAAAAAAAAYKm4NfidO3dp7779oi/6hg3rS463Z+9+Cg4JIZ+qVejZ02fiFcf/JXT96OTkJNJ8nzx1WnL6CePHJAYDMO4ffPIvE+jAgUP07NlzunzlKvlUqax1PdO6/F8m/pyiYACmSIP/5MlTun//AQUGBVJMTKwYliNHDnr48JHWdObTp01JDAZg3Jp84IB+IiCAp0uplK5/roR1cnbWrGwtWqSIeKV123K2gPnz5lJaj71Nm7dQu7atqXr1akmO/+HDB/GeUUtlfErFxsbvS20ZMcRnCVkAYmNiUj2NsowJafI/fNA9O8jWbTto/oKFlBLdu3VNVUCAofdJREQE9f16oOhSYdjQwdS5U0et46ZmW0HKISAAAGSvauEslDeLCz17p3t/XTy+T+HURSwCgOnYZs5GGVt0Fq/IN68o+Nxx0a1A5Munel1OwKEdCAgAAAAAAAAAgHSjV8/uFBoaSpMmT6Wevb+mFcsWU5MmjTTG4zTz7PDh/8QrKdzy187OTmVYtao+GuNxRgBOn88BAVzpnlRAQFqXX7FiBUqpS5eviC4Nbt26rXUcTq0uFRBQtkxpjWHe2eJbPPP2TqmUrn+nju1p06Yt9OuUabR7915RsVuqZAmqUqWySqCCPrZtao0YNkT0Vz97zl/UqUt3WvvvapVuDNRxlgVmbaOfKkxFsERQkPb6haCgIPHu4uKS6mmU2SQEC0RFRem8nuXKlRWZGFKiSpWUBwMYep9wNwo9evWhY8dO0JDBA2nypAlJjp+abQUph4AAAJA9a6sM9Hv3CtRr3ikKi9SMtlPn4WxHM7pXENMBgPmyy5aTPFt3E6/I188pKCFzALfwT6uwezdF9DOn9wIAAACQI35At3r1Grpy9Sp9/hxAWTJnpq++qka9evagLFlSH/zMLdWOHT9Bly9fIT+/N/Tu/XtydHCgQoUKUoP69ahly+ZJPvzlfmX5YX5yqUs3rl+T6nUEAADQp0LebqmeNiY2jm68+EQJDahThR89lM6dMVXPKtOy7lK4r3BusT9+wiTq3bc/LV3yd2LreOWKYEXFNPefnhSp5yoODo6S4zo6OiZ2IZCUtC7fM6G1sa44pX7bdp0oODhYlLFKlChOnhk9yc4uvluDEydP0evXvokVours7e21rpei5X1KpHT9efk7d2yh/44eo8NH/qOLly7RypWrRSaAypUr0ZzZMxKzBKR126bF+J/HkrW1Df0xczZ16dZDdFlQp3YtyXE9PT1Fa/HPnz6Tm6trmpetCIx49uyZ5Ofv3/uL/c/nhiJ9fWqmUfbp82fx7uXlpfN6tm3TSryMxRD75PPnz9SpSw+RGeDbb4aLZSQnNdsKUg4BAQBgFvJkdqHy+byS7TqAMwNwMEDuzJpReQBgvuxy5CGvdr3Is21Pinz5JLFbgai3vqmaX1x4KD0f0YWcylYm57I+5FiiHFlpuWEFAAAAMLbly1fR2J8nJD60ZZy+ltO3Llq8lFatWJpsWk8p436eSH8vXCz52bXrN2jT5q00c/ZcWr1ymQgQkPLq5St6+lT6wWhSD8YBAABMZVSLEmmaftLGa7T36utUT9+0XE6a0CFl/cgb0tAhg0Ql5pix4+nrfoNo8aIF1LpVi8TPc+bMId5LFC9Gs2fNSPH8b9+5Q7Vr1dQYfuv2HfEuVXmqLK3LT6m9nEY/OJhatGhGy5YsFNtGWc3a9UVAgJxx5X29unXEi3HwwqFDR6hvv4HUtVsvunzxrBjH2NtW3dgxo8nW1oamTZ9B3br3plUrl4qAVHXZvb1FEOt7f3+NLAepUbhwIXJxdqZ3797T7dt3RNCHsv+OHk3cLorA2NRMox4wEP9dkj7eTU2f+4SDjTl4mDNR8Hy//+5bndbBXLaVudPe+QUAgIxwNOUDv0DJz1wdbKh6kSw0q1clWjuyJoIBACwY37zY5y5AXh2/ptwzV1OGNFTiR398T4H/7SG/WePpycA29Hr6j/R5/9ZUBxkAAAAA6AP36fvDj2NEMICPT2XasO5fOnXyKC1ZtIDy5csr0tV269GHXrx4meJ5h4WFiffMmTPR8GFDaPOmdWLemzauFWmEuc9bDjxo064TBSakQNVmzE8/0KULZyRfGzcgOwAAAFiOdj55TDq9IXAf93/8Pl1UHPcfMJi2bNmW+FmjRg3E85d16zfSiROnJKcPDw+nBw8fSn7GFYuKMofCzl276cqVq+Tk5ChS2SclrctPqYDAAPFeonhxjWAAXm+uDJZ7Vinur10Zl+kaNqwvMh5wZidfP780bdvXvr60dt0G2rV7T5rX94fvR9GE8WPFcnr2+poOHDikMU6lShXF+43rN0gfuMJe0T3Gb9N+p9jYWJX09rNm/yn+bt26ZZqmUXbjxk3xzlka5E4f++Tx4yfUuGkLEQww5ddfdA4GMLdtZc6QIQAAzILfpzB6HxiuMbxnrQI0tHFRk6wTAJgW38A4Fi1NodfOp31m0VEUdvOSePn/M59svXOSU9kq8dkDipaiDDbxaeIAAAAADIkfynMrfg6ILl+uLO3Ytln0ucuKFytKX31Vnb6qWUek6+R+YpcsXpCi+Ts5OYmHfVwJoEjbq5g3tyirUeMr6td/EPn6+tLKFatpxIihWueVycuL8ufPl4ZvCwAAYB5K5PKgGsWy0Mm7SWculcLTFc/pTnLUt28vsraxplHfjaZBQ4aLckjHju1Fevm+fXrRsuUrqU27jqK1cKVKFcjL05PevntPT58+pf0HDonU5rNm/q4x37t371Gt2g2oTZtW5OXlSVevXhNZiBiXQZJLAZ/W5acU99vOZs6aQ2/evKFSJUtQUHAInT9/gfYfOCj6h1f0FS9Hf/45n/buO0CNGtan/PnzU9asWUTa9n37D4oAUnd3d1FuS8u2vXXzNg0b/o0ITlXvYiI1vhk5nGxsbGnCxEnUq08/WrZ0ITVr2iTx86+qVxNp7C9duUp9+vTSmD4wMJB279mX+O8PHz6Id+6znlv0szy5c6lk1OJK712799K+/QeoRcu2oiI/LCyc1qxdJ1q+e3t709d9+6gsJzXTMD6Xrt+4QRkzZqRixcyj7iIt+4QDRpo2byVa+tf4qjp5eHiIABJ1fG6VKlXS7LeVuUJAAACYhatPP0oOL5vX0+jrAgDy4V6/pX4CAtRE+b2iAH7t2yKyEDiVrEDO5aqQU5nKZJMxk96XBwAAAMDOnDlHj588EX+PHftjYjCAAj/gHTJ4oAgG4BZrfwRMEw95dfXLxJ81Wr4p44e///vfDHr46DGdO3+BRpD2gAAAAID01CBhUqdyNHTJObr7Or41uS6K5XAX0+m7L3Z94gxBXN4YMXIUDRk2kqKio6lb18407bdfRfDgwkVL6OChw+KlzNHRQaRUl7Jg/lwaPGQ4zfhjlsrwtm1a008//qDTeqVl+SnF3Rt06dKJ1q3bQCtX/aPy2YjhQ+nRo0eiwl2uihQpQtu276SNm7ZofMYVswsX/KXSnZMxt21Shg3lriusaey4CdT364Ei0LVli+bis2rVfMg7WzY6fPiIqDDmjAfK3rx9KwIU1C34e1Hi321at1IJCChYsACtWLaYBgwaSmfPnRcvBe5KYd2a1eTi4qwyv9RMw06cPCWyCHTp3EnW57++9snLFy8T0/5zF2f8kjL6h+80AgLMdVuZIwQEAIBZuPosPspPGf8+lMmb0STrAwDy4FSmEtlmz01Rvi8Mtoy48DAKuXRKvJh93oLkVNaHnMpWJocCRSmDlepNCQAAAEBqHfkvvi9SV1dXqlWzhuQ4zZo1EQEBUVFRdPzEycSHdLpIKhhAIXPmzCIgICxcM0MbAABAeuVsb0Pz+/vQxA1XdcoUwJkBOBiApzO1qlV9RBlAWyVv1y6dRAUxV/RxhSe3BM6TJzdNnjSBBg7sRwf2H6IHjx5SZEQkZcuWjQrkz0cNGtbX2tK/fr26dPb0cdqydTs9f/5ClGt4WI0a1TXGbdigHhUuVFBUQivj9U3p8rnl+vv37zUqj3VZ3vy/5lC3Lp3o+IlT9O7dO8qaNSs1adyQypQpTYsWLxUBmF4Jrex1WZ6zsxN16dyRChTIT7pK7fqPGD6EevfuQYcOHqb7Dx6Sv7+/yMxQpHBhUW5UzgqV2m2bI0d28X24nJgStWrVEOuSN19eyc8HDexPbm5udPr0GTpy5ChVrlSJsmXLKtaxa7fONHPmHDp67Lg4fpS5ubqJ9UlKhfLlNYZxlwncvdW27TtEC3/OkFG6VClRnpaq2E/tNJsTMmJwwI3cGGKf8HGR3P5gpUqVMKttZWkyxHEeOgAZ8MzkLd4/+sf3ZwOgrN0fR+nVh1CVYYW93eifEdIPyQAg/Yj0fUmvJo2g2ODAZMe1cnWnTF0GUuTLJxRy7TxF+aW87131+TmXriS6F3AqXZGsXdzSND8AAABI3zp27kaHD/9HPj6Vae/uHVrHy5WngGhJw61sfvrxe70tn/ufLV6yHH369In69+tL/5s+VWOcKj5fiYABTgfKj5TevX9Pzk5OVKhQQZF2tlWrFjoFHqQUnhkAAIAc8G/fnVcBtOXcczp0w5cio7/0K25vY0X1y2SndlXyiG4C0ltr1wqVqtLTp8/I99VTcnBQrXAHSKk3b95SxcpVqW6d2rR61XKz2YBcji5TthJVqFiBtm3RTJtvzvS9Tyx5W8mR6cPTAACS4R8YrhEMwMrmQ3cBAEBklz0X5Zz4J/nNnpBkpgDOJOA9ajLZeecS/87UfTBFvfUVgQHc7UDY3WsUFxWVok0aGxRAQacPixdlsCKHwsXJqUwV0b2AXa786e7mHwAAANLm1avX4j1njhxJjpc9e3bRQunV6/jx9WXxkuXiwRyXYTp17JDkuOqpQK9euy5S1f7+xyxauWIpFStaRK/rBgAAIAf8G1kil4d4jWpRnHw/hVFoRDQ52dtQ9oyO5OKg2t0PAKQOt0ofPHggzZo1l27duk0lS2q2Lpej+QsWUmhYGE3+ZTxZGn3vE0veVnKEgAAAkL1rzz5KDi+HgAAAUAoKyP2/pRR64xIFHNpB4Q9uU2x4KFk5OJFD4RLk3qCVaMGvnt7fNmt28mjURrxiw8Mo7M5VCrkaHyAQ/fF9yrZvXCyF378lXh83LiMbryzkVKYyOZetQo4lypGVg2qKNgAAAAB1wcHB4t3ZWTr9qIJLwueK8fXh4qXLNG367+Lv7t26UPnyZSXHc3N3p969elD1alUpV+5cIg3wi+cvaOeu3bRh42YRqNCmbQc6cng/5ciePcUZAJLz4ImvzvMEAAAwBif+XxiRb5j+fpfNUVRUtHh/+NRPpc96gNRq2rwtPXjwlA4fPU12ThnNIoPIy9dvacjQ4WTv7GmR5VZ97RNL21aF8+t+32Mq6DIAZAPp/0CbGTtu0eZzzzWG7xtXnzxdULgEAP3jQmnky6ciMCDk2jkKf3BHVPinVgZbW3IsVjY+QKCcjwhEAAAAAFBXsnQF8vX1pT69e9LMP/6ndQM1aNSMLl++Qs2aNqZ/Vq9I84Z8/PgJNWvRmt69e09lSpeivXt2aPQ3qxAVFUW2ttKtH/ftO0A9evWl2NhY6tq1M837c7beAwLOXbis8zwBAADAeOb99Sd9/PiBxo77mWxskCkBANKPwmYQEIAMAQBglhkC8mR2RjAAABg0BaB97vzilbFlF4oJCaLQGxcp9Op5Crl+gWKDA1M0P+6KQEx/4yL5/zOfbL1zkVNZzh7gQ45FS1EG3CgD/J+9u4CO4nr7OP6LewIxEgiQ4E6CFCvFC6UULVUq1Km7u7v9q2+9tIUW6hSnuBcS3EnQICGBhLi9Z4aSEnZJdqMb+H7OmTO7d0du7ixLsveZ5wEAGJkBvE9MwmdlZZU4HpmZmeba19e33OOWkLBLw0aMNoMBWrVqqcmTJpwxGMBwpmAAw0UXDdToS0eamQL+/PMvvfv2G3J1te2rp+SkRJsCBmrCl20AAJyL3n/n1eruAgDgDAgIAODQjmXkaMfBNIv26MjAaukPgHOTi4+f/Lr1NZfCgnxl79ii9LgTpQWyE7bZfbzcxD06ZizTfpaTp5e823SUT0wXebfvItfaQZXyMwAAAMcXEhKibdt3KPHAgRK3O/Dv68HBweU6X3x8goYOH2VmJTCCAX7/dZKCgsr3u0if3r3MgIC0tDQdOHhQEfXqlet4AAAAAIDyISAAgENbuytFhYWW7TFRBAQAqB5Ozi7ybNrKXIJGj1VeSpIy1qxQeuxyZaxfpcKsE3fs2crYPv2fReZi8IhsIu/orvKJ7iKPxs3N8wEAgHND8+bNtGTpMm3ZcuaAw8OHk5ScnGI+btGieZnPtXNnvIYOv9QMBmjZsoV+++WncgcDGDw8PYse5+bklvt4AAAAAIDyISAAgEOLjbcsF2CIieIOWgCOwbV2sPx7DzaXwrxcZW5ep/S4ZcqIW2FmArBXdsJ2c0n57Ts5+wXIp11neRvZA9p2kouvf6X8DAAAwDF0795NX339rRITE7V5yxa1aG454T/n77//275b1zKdZ9u27Ro+YrSZicAIBjAyA5Q328BJa9euNdcuLi6qUye0Qo4JAAAAACg7AgIAOLQ4KwEB4bW8FFbrzDUtAaC6OLm6ybtNB3PRmNuVe3B/UWmBzE1xKsy17y65grRjSls821zk5CzPZq3kE91V3tHnyb1+Izk5OVXazwIAAKrehQP6y9fXV8ePH9f773+ojz58v9jreXl5+ujj/zMfd+zYQVFRkXafY8vWrRo+fLQOHjpklgkwMgNUVDDAnj179NXX483H3bp2kbe3d4UcFwAAAABQdgQEAHBYGdl52rz/mEV7+0jKBQCoGdzq1FWtgSPMpSArU5kbYosCBPKSD9t3sMICZW1Zby5HfvxcrkGh8m5/nllawKt1jJw9CZQCAKCm8/Pz1T1336GXXn5NE3+cpPr165vPjYn1pKQkPfLok1q/foO57ZNPPGr1GJcMHan9iYnqeX4PvfvOm8VeM7IOGJkBDh06rNatW9ldJuDd9/5nBiVcfPFgNW4UJXd3d7M9KytLU6fN0FNPP6ejR4/K2dlZjz7yYLnGAgAAAABQMZwKC61V5waqXmBwuLlOTkpk+GFasT1Jd32x3GI0HhvRVsPPa8AoAaixjF+/cvbsNMsKGOUFsrZuNCf8y8rJzU1eLaNPBAjEdDUDEQAAQM2Un5+v666/0ZxgN3h6eiowMFCHDh0yJ+MNjz/2sB584D6r+7eP6aw9e/aa2QYmTjhxt/5Jl18xRrNmzzEf1wkNlbfPme/grx8Rod9+nVSs7Y4779GEiT+Zj41MRYGBtc3+GQEGuf9mQvLw8NCbb7yqq6+6QhWJ7wwAAAAAoGzIEADAYcXGH7HaHhNFhgAANZvxBbpHg8bmUnvolco/nqqMdf8oI3a50tesUMHxVLuOZ5QiyFi70lySxn8ot/D6ZlkBo7yAV4u2ZikDAABQM7i4uOjbb77U5198pS+++Erbtu/Q/v37zd8fOnXqqPvvvVuDBl1YpmPnF+QXPTZKBtjr/vvuMcsUTJ8xS5s2bdKRI/+VeKtXr64G9O+ncbfdoqZNm5SpfwAAAACAikeGADgMov1xunH/t1Sr4//7gslQ29dd0x7vT91sAGetwoJ8Ze/Y8m9pgWXKTtheruM5eXrLu21H+USfJ+/2XeRa2/a0wAAAoPqlpqUpNTVVQYGB8vIqvUTQnj17lJubZ5YZCAurU+y1AwcOKiMjw6bzuru7KSIiosRtUlJSlJ6eroCAWma5g8rEdwYAAAAAUDYEBMBh8Mc9TpWTl69+z81UTl7xFNp92oTp1as7MlgAzhl5KUnKWLNC6bHLlbF+lQqzMst1PI/IJvKO7iqf6C7yaNxcTs4uFdZXAACAysJ3BgAAAABQNpQMAOCQNu09ZhEMYIiJpFwAgHOLa+1g+fcebC6FebnK3LxO6XHLlBG3QrmJe+w+npFxwFhSfvtOzn4B8mnXWd4xXeTdrrNcfPwq5WcAAAAAAAAAAFQPAgIAOKTYhOKlAk6KiSIgAMC5y8nVTd5tOpiLxtyunAP7lGGUFlizQhkb46S8XLuOV5B2TGmLZ5uLnJzl2ayVfKK7yju6i9zrR1GeBQAAAAAAoIy+/ma8WbLpzjvGydfXp0aMY0LCLk38cZLatm2tiwdfVGnnOXjwkL76+ls1bdpEo0YOt3m/P6f8pQ0bNumqKy9Xgwb1K61/wNmGgAAADiku3jIgwNfTVY3D/KulPwDgiNzD6sl90EjVGjRSBVmZytwQq3QjQCBuufKSD9t3sMICZW1Zby5HfvxcrkGh8m5/nnxiusirVYycPUuvWQwAAAAAAIATvv32O8WtWaux119bcwICdu3S62+8pSuvuKxSAwIOHTpknmfwRQPtCgiYMmWqJk3+Ref36O6QAQF79+3T3LnzlZSUpODgYPXp00sR9eqV6Vjbt+/QuvUbtGfPXvOmnSaNG+mCC3rKx8e7yvqAswcBAQAcTn5BodbsSrFob9ewtlycnaqlTwDg6IwJe5+O3c2lsLBQOXt2mmUFjPICWVs3mhP+9sg7ckipf08xFyc3N3m1jDYzB/hEd5FbnbqV9nMAAAAAAABUlR8m/Kjdu/fo1ltuVO3atatsX5x9Xn3tTb319rvKz88vanNxcdG9996lJx57xObjTJ06XS++/Ko2b95i8Zqfn5+ef+5pXXftmErtA84+BAQAcDjbElOVkZ1n0R4TFVQt/QGAmsaIGvZo0Nhcag+9UvnHU5Wx7h9lxC5X+poVKjieatfxCnNzlbF2pbkkffuB3MLrm4EBRoCAV4u2ZikDwJEVFuQrY81KHZv9h7K2blBBZoacvbzl2ay1AvoPlXf7znJydqnubgIAAAAAqtiECT9q8ZKlumz0KLsn9cuzL84un3z6mZnxwDBo4IVq0aKZtmzZpukzZuqtt95VgH+A7rzjNpuOtfKfVWYwQNMmjdWqdSvVj4jQ8ePHNefvuWa2gPvuf0henp667LJLK60POPsQEADA4cRaKRdgiIkMrPK+AMDZwMXXX37d+pqLMTGavWPLv6UFlik7Ybvdx8tN3KOjxjJtspw8veXdtqN8os+Td/sucq1N8BYcS87+PUp852nl7t9drL0g47hZXsNY3Oo2UPh9z8u9ruOlGwQAAAAAAI4rLe24Xnn1DfPxO2+/Uezu/W++/c6cwDcm6q+95ir5+5deEnnw4EG6/PJL1aJ582Lt2dnZuvGmWzV12gy9978PiwUEVHQfcPYhIACAw4lLOGLR5uHmrBb1AqqlPwBwNjHugvZs2spcgkaPVV5KkjLWrFB67HJlrF+lwqxMu45XmJWh9JULzcXgEdm0qLSAR+Pm3HWNag8G2Pvc3aVmxTCCBfY+f48innlP7uEEBQAAAAA4uxw+nKQFCxcpMfGAPDzc1bBBA/Xo0d2iFvn773+onNwcPfjAfRbHOHjwkL76+luzjvmll44sav/6m/E6cOCg7rxjnNzcXDVr9hzt2LFTPj4+6tmzh5o3a2ZxrLLsc9K+/fu1YMEiHThwQF5eXmrXto26du0iZ2fnEs9j/Nzz5i3Qlq3bVJCfr2uuuUqf/t8X2r1nj7nt/332hWrVqlW074MP3CtXV+tTaCkpKXbvm5eXp7//nmfe+e3m7qbu3bqqfft2dvX57rvvKLbtlq1btWzZCh05csRMJd+hQ4w6dog549gtW75CW7ZsNfsfHh6m1q1aqU2b1iqtHv3s2X+b+xh16AcOHHDGCeWCggItXbrMrHufmZlpnsOoeV83PFz2Sk/PMN8XCQkJCvD3V+/evRQVFSlHNHPWbKWlpal161YWqfyN559/8ZU2bNio6dNnWtzVb03nTh2ttnt4eOjRRx4yAwJ27oyv1D7g7ENAAACHYtS9jktIsWhvU7+23Fwtf6kDAJSPa+1g+fcebC6FuTnK3LJe6XHLlBG3wswEYK/shG3mkvLbd3L2C5BPu87yjuki73ad5eLjx+VClTGyYRiZAWwtkVGQdkyJbz+tBq99TiALAAAAgLPGSy+/qg8+/MS8u/hUAQEBevml53XlFZcVtb3/wYfmRKy1gIBDhw6ZdxhfOKB/sYCAb7/9TnFr1poT3Pfc94B27dpdrKThTTeO1Ssvv1Bswr4s+xg10Z959gVz8t2YXD9Vq1Yt9flnH1vcUX3yPOf36G7eIb1j506z3UjvP2TI4KL06gbjuKe69547SwgIOGrXvgm7dmnkpZdr06bNFhO1xt3ctvb5ZEDAoUOHdefd95oT9afr1rWLPv/sE3My/qT4+ARdN/YmrV+/wWL7zp076aeJ35nvh9N9+NEneu75l4qNd1BQoH6c8L06dIgutq0x2Xzjzbdp69Ztxdrd3Nx0x+236sknHrMatHGmwIUbbrhFBw4eLPa+eOThB+WIVv7zj7ke0L+v1dcHXtjfHJ9Vq2PLPRnv6nbifVWnTmi19QE1EwEBABxKwuHjOpqeY9EeE0W5AACobE5u7vJu08FcNOZ25RzYZ6ZTN8oLZG5aI+Xl2nU8Y4I1bfFsc5GzszybtjYzBxgZBNzrR5l/zJ2OWu8oLChQofFlQ16uCvPzVGis84qvZazN1/5r12nbGuUwTi8TUBpj+4y1/5jvUwAAAABnn8NJR5SUZJmdtCShoSEKCrSsD79l63bzjmh7tGzRzOrk8oGDh4q1BQcHKSS4/CX55i9YqLfefs/8+7tv395q2aKFeUOWcdf1goWLtXLlP8UCAsrj1tvuUGZWlkZfOlIhISFat269Fi5arM8+/9K8e/6xRx8q1z5PP/O8Pv7k/8zHPc/vobZt2ygpKUkzZ83Rxo2bNGLEZVowf45CQoItznPzLeOKztOgYQP5+viodu1aevihBzRh4o9mXfZbbr6x2F3+ZwoGMNi7rzG5nZWdrSsuH23+nOs3bNDcufPNVO79+vXRkIsH29Rnw/Hj6Ro6fJQ58V6vXl3zznnjvXL06DHNnvO3li5brsuvHKO/Z08v6sf9Dz5iBgOE1amj/v37KSQkSAcPHdbGDRvN98CxY6kWAQFGZoIJE38yAwaMyf/cnFxNmzZDiQcOaNztd2rZ0oVF3+sYmSeGjxytI0eSzfduv759FBgYqLi4NWZ/3n3vA3Pbp558XKUxMhJcceU1Sk1NVXh4uPm+NTJZLF+2Qq++9obqhBafCLfF2++8p5wc+77TMoI1Tg2qKElC/C5z3aRJE6uvN216on1nfPG7+sviyy+/MdeXXza62vqAmomAAAAOJTY+2Wo7AQEAUPXcw+rJfdBI1Ro0UgVZmcrcEFuUPSAv+bB9BysoUNaWdeZy5MfP5RoUKu/258knpou8WsXI2dOLWu9VOsn+75L/72S6lUl3a5PsxV47ZX+LyfqiCft/2/OtnePf7U87h/FeqU7HZv1OQAAAAABwllq4eJl++2OaXftcedkIXTSwn0X7W+9+bE7y2uPbLz6waItbu15ffTuxWNvwoRdp5LCLVV7r1p24I/yB++/V4489XOw1Y8J167btqihGGvxZM/9SREREUdv4737QPfc+oA8+/Ejjbru52KS5PfsYZQKMIAHDJx/9r9gdzuZk9IhLtW37Dn3w4cd67tmnLPrm6+ureXNnWdxV/egjD2rx4iVFk/qNGkXZ9LMad+vbs29QcJB+++Unc5L8pJdeeU1vvfWufv31D6sBAWfq88effGoGA9ww9jq9/trLxe66N+7kH3vDzfpr6nRzGTZ0iNm+fv16eXp6atHCv4v1wfDPqtWqVcsyO4Ax8W8c38jWcNITjz+irt0vMMfaCDAwgjJOZpYwggGM5z9PmqDg4P+CMoxU9Q8/8rg+/OhT3XzTjQoLq1Pi2H7wwcfme/O88zqbmQtOlicwAlmefe5F/e+Dj2Svd95938x8YQ/jjnpbAwKMVP2GgADrpRQC/E+Mb1racZXHH39O0Rdffq0WLZrrntPKR1RVH1BzERAAwKHEWQkIcHF2MksGAACqjzFh79Oxu7kYf4Tl7Nmp9NjlylizXFlbNxozznYdL+/IIaX+PcVcnNzc5BHVXNm7tqswO6vG1Ho3JtlPTGafNsldUZPs/x77TMepSZPsNUnW1vXV3QUAAAAAqBDNmzUtmtw1JotPvXPdmGjt1LFDhY20Udv81Il9wzVjrtIPEyZq+fKV5p3/lwy5uEz7/P33PLP/vXtfYJHu3Ji0fe7Zp3XVmOs0Y+YsqwEBjz32sMXEelV66snHLCbiL7t0lBkQsGvXiTu7be3z739MMdfe3t7mne/GdzSGf1dyd/cw1ytWrCwKCGjWtKmZKn7fvv0W/TjTe8CoRX9qMMDJQAgjw8CECT+aZRBOBgTMmjnHXL/w3DPFggEMxjEm//yr2Z958+fristLzkhxsgzCiy88WxQMYDAyDBgBCZMm/VyslIAt7rv3brszBISF2RYMYIuT16g8Zs2eo1tvu9PMmvDDd9+Y17+q+4CajYAAAA7D+E8pNsEyIKBVRIA83V2qpU8AAEvGH2EeDRqbS+Cwq5R/PNVMs26WF1izwuaa7ScV5ubaNQlrlCLY/+ojCrnxfqkg33KS/ZRJ+hN3q58yaV4Rk+z5+f8+z+ftcRYqyEjXoS/ekX/vi+TRqLnV0hYAAAAAUBMMGNBPN95wvb786htNmzZd3bt1VZs2bXTeeZ3Uo3s3s757RTm9pvxJMdHR5uT+rl17yrzP7j0n1h3PMHnduXNHc73n3+1O1+7fievq0rJlC6ulKAxGWQB7+rxjx05zbWRDKMnRY8eKHht3+l9z3Q3q3fdC87gdOsSYk/l9evdSw4YNrPe5RXOr7aEhJ/qdlflfv/fs3Vvy9enU0QwI2L37xHYlMY7l4uKi9u3aWrzm7u6u1m1a2R0QcP9996gy+fn5mWuj9II1qWkn2v38fMt0/N9+/9Msr2EEiPz+62RFRjas8j6g5iMgAIDDSDyaqUPHLH8Bio4sHrUIAHAsLr7+8uve11wKC/KVtWOzWVYgI26ZWce9MuQlHVTia49UyrGBk9kr3CMi5ddrkPx69JdrANmKAAAAgJquZ4+uatn8xF3ztjo5cXu6B+4dp4IKyMYW3a6NHnvo7mJtRh32ivLG66/o9nG3mvXlY2Pj9Psff+q11980a7G///7b6t+vr03Hyc3NK1c/yhJrXbTPv3c3O8n6QUoL5D45WVpd3Fzd7L5z+0x9Nt5zxs97//33yMX5zDfRtW3butjd/suWLDAzLixatETrN2zQr7/9ofsfeFhDLr5In37yoby8vIr3uZRgkcq647wyjmtkUrA3Q8B1146xuWRAZNSJCfrt261/B7bt39IcjaJsK0lxqq+/Ga8HH3pUDRrU1++/TlL9+vWrvA84OxAQAMChywUYoqMICACAmsLJ2UVeTVubS9DoscpLSVLGmhUnygusX6XCrMzq7iJgs5y9CTry/Sc6MvEz+cR0lX+vQfJu30VOLmQuAgAAAGqikOAgc6kIzZs1qZDj1K5dy1wqU1RUpG6+6YZid5kPHjJMN9x4qzZvXFOUftzT00vJySlmnfHT7yTevGVLieeIjV2jFs0t7yqPjYsz18aEZln3adDgxF3s/6xaZfXcK1eeaD/TZGlJTgYTlGUiujz7llVkwwbatn2H+vbupW7dutq8n3F3fb++fczFkJ+fr1dff9MsW2BMmD/x+KNl7lP9iAjtjI/XqlWrdcEF51u8vmr1anPdoEFE6ceqH6H4+AStXbdeHTvEFHstJydHG9ZvtLt/77z7vtLTM+zaZ+CF/W0OCOjcqZP+7/++0KzZf+vpp56weH3GzNnm+vSfpzTGdXnxpVfVtGkT/fbLpBL7U1l9wNmDgAAADiPWSkCA8TtV+4YEBABATeVaO1j+vQebS2FujjK3rFd63DKzvEBuYump4uDgnJ3l5OomJ1dXcy0X11Oe//dYxtp87dTXT33N5b92FzfptP0tz3GG4/y7v7HO3BSngx++XDE/Z36+0v9ZbC4utQLld/4AMzjAva711IoAAAAA4AhWrPxHdcPDFBFRfCLWmGivFRCgw4eTlJCwS61atTTboyIbav/+/Wad9htuuK5o+8TEA2ZWgZIYrxuTwfXq1i1q+2HCj2bqfy8vT/U8v0eZ9+nTp5dcXV01b94C/fTTZF122aVF2x88eEjPPPeC+fjCAf3tHiMfHx9zfeDAATVu3KjK9i2rYcOG6s233tG99z2onydPtLi2RnDC0qXL1LRpU4WEBJsT/zNnzlb//n2L3fVvpOVv1fLEdV+71vYyjtb0H9DXnIx+6pnn9MvkiQoK+i/o5uuvv9WyZSvMc/fu1avUYw3o30//99kXevrp5zRhwnj5/5spwfi5Xn3tDbvLBRjuu/duuzMEhIXZFgxw8n1nZHTYsGGjvvn2OzO7wEnGc6Pd19dXgwZdWGy/99//UBmZmRpz9RXFrqPxsz751LP6+JP/M7M7/DL5R/NaVkYfcO4gIACAQwcENA3zl59XxdWyAgBUHyc3d3m36WAuGnO7cg7sMwMDksZ/yGWpqEl2F6PdykR6hUyy/ztpb57j3+clpCesbr5deyv51++Uu393hR43/2iyjk750Vw8m7Y6UVKgS285e5/4IggAAAAAHMWvv/1uTtQatd2bNmmssLA6Sk1N0/z5C7V9xw7VqlVLDRv+V498+PChWrxkqR565DHNnTdPjRs3NgMEpk2fIX8//xLPlZWVpR7n99GggQMUEhKi9es3aP6CheZrd9w+zjxXWfeJqFdPN954vT799HPddvtdZtBA27ZtlJSUpJmz5iglJcWcML3zjnF2j1Hr1i01Y+Ys3X3vAxp80aCiSf4HH7jXDEKorH3L6s47x+mPP6do69Zt6ti5u/r26W1mgHB2dtbeffsUF7dGu3fv0fy5s8wxyc3N1dXXXK+goECd17mz6jeIkJenl+ITEsxAAUN0dPty9enuu+7Q5Mm/aN269erWo5c5qV+7dm2zL0uWLjO3McpWGO8/W36+iT9O0tJly9W9R2/z5/Px9daK5SsVG7fGLHVx8NAhu/p3/333qDIZ2TQee/QhPf7E02YZhhkzZqlFi2basmWbps+YaW7z8EMPyN+/+L+h9z/40MzI0btXz2IBAa++9qYZDGBc0x49uumLL7+2el7j/e7r61OuPuDcQUAAAIdwJC1Le46kW7RHR5IdAADOVu5h9eQ+aKSSf/5GBRnHHWiSvfjd6ifaK2aSXace+9R1DZlkr0mMcQy/73ntfe5uFRxPLXV7Zx9f+Zx3gTJil5mT/rbI2rbRXJLGfyTf8y6Qf6+L5Nmiban1KwEAAACgKhgTwFOnTtc//6wyl1NFRjbU/957Wz4+J8oFGK6/7hrNn79AU/6apr+mTi9q79AhxpxsHH3ZVWc8l1GH/u577tdPk34uajP+Nrrxhuv16CMPlnufF557xrxz+osvvtaChYvM5aTmzZvpi88/VWhoiOw1dux1mjDhJzNN/YcffVLUfu89d5Y6qV+efcvKuGN+yh+/6P4HH9Fff00zAxJOZYxfj+7dzAALg9GPwRcN1Ow5c83AjlMZr11x+Wjdd+9d5epT3fBw8y72m28ZZ5YzmDDxp2LnuO3Wm/XkE7aVJDCCPyZOGK8bbrjFDEb57vsfin4uY0I7Pj5ekyb/Ikdj/IwpKUfNNP/GBPzJSXgjE4PxfrjzjttsPlZCQoK5LigoMAN6zmTs9dcWBQRUdB9w9iEgAIBDiEtIsdoeHUVAAACc7TybtTYzBdjLo0krhYwZZ32ynkl2GEEndesr4pn3lfjO0yVmCnCr20Dh9z8v9/D6KszPV8aaFUqdP13psUvNcgGlKczOUtrCmebiVqeu/C4YJP+eF8o1yP4vowAAAACgoowYPlTDh12i1bFx2rJlqw4ePKjAwEAzW4BRf/70YGZj4vDbb77UsuUr9M8/q80JyTZtWqnXBT2VlHTEnJBtcobU+C2aN9eyJQs0a/Ycc4Lc29vbLAfQvFmzM/bPnn2MieVXX37RvCt6wYJFZpp+Ly8vtWvbxvxZjLupT3fttWN04YGDRXfuW2OUK1i2dKHm/D3XnIjNzs4xAw9smdAvbd+Szu/h4WGO5+mp4G3pc3BwsL79+gszE8CSpUt14MBB83gREfUUExNtTqqfOm7fjf9aR48e1dKly5Wwa5fy8wvMevTdu3W1qEsf2bCh2a+2bVtbPXevXj3Ncxmp7E/Vrl1bLVk8X0uWLNP6DRuUmZlppt03tj+1JMRJoaGh5nmaNm1i8VrXLudp5YolmjlrtjmuAf4B5nGMsgx/TvlLUVFRZtkLR2MEzVxzzVX6++95ZvYK4zr17dPLoqzDSXffeYdZMsC4bqcaMmSw+TOWxtp7xN4+4NzhVGh8OgEOIDA43FwnJyVWd1dQDd78Y70mLd1l0T718f4K8vPgmgDAWSw9dpkS33zC7v3CH3pZPtFdKqVPOLsUFuQrY+0/Ojbrd2Vt3aCCrAw5e3qbwSgBA4bJu10nq5kZ8o6l6PiSOUqdN005e09E6NvMyVnebTvKv/dF8unQzSyZAQAoO74zAADAMfXtN1Bxa9Zq04Y1qlMntNL2AQCUHRkCADiE2HjL1LwNQ3wIBgCAc4B3+87mHdr21Ho3tjcmcQFbGJP9RvCIvQEkrgG1VeuiSxUwaJSyd24xswYcX/K3CjItyxxZKCxQxtqV5uLs6ye/7v3l32uQPCIt734AAAAAAAAAKgsBAQCqXWpmrnYcTLNoj46kXAAAnAvsrvXuF2Cmd7d2RzdQGYw0mp6NW5hL8NW3Kf2fRUqdP0OZG1bbtH/B8TQdm/mruRgBAX69LpJf975y8fXnggEAAAAAAKBSERAAoNqtTUiWteIlBAQAwLmjLLXegerg7OEpvx79zSX3UKJSF85U2vzpyjtyyKb9sxO2Kzvhf0r6/hP5duohv16D5N2mAwEuAAAAAGokW2reV8Q+AICycyostDYNB1Q96gGeu/43bZO+W7DTov23h/sovLZ3tfQJAFCzar0D1amwoECZG2PNrAHpKxeoMDfXrv1dA0Pkd8FA+V8wUG516lZaPwGgJuM7AwAAAAAoGwIC4DD44/7cdcNHi7Vhz9FibWG1vPT7I32rrU8AAABlkZ+epuNL5yp1/nRl79xi9/5eLdubJQV8z+tpZiMAAJzAdwYAAAAAUDaUDABQrTJz8rR53zGL9ujI2tXSHwAAgPJw8fFTQP+h5pK9e6dSF0xX2qLZKkiz/H3HmsxNa8zl8Nfvy69bH/n3GiSPJi3l5OTEhQEAAAAAAIDdCAgAUK3W7z6q/ALLyiXRUUHV0h8AAICK4tGgkULG3K7gK25Weuwypc6bpow1K40aA6XuW5iVodS5f5mLW90G8u99kfzO7y/XgEAuEAAAAAAAAGxGQEANlpycrO9/+FELFy1S0uEkBQQEqEOHaI25+ipFRUWW+/iLFy/RL7/+rk2bNysrM0uhoaHq2bOHrrryctWuzd3bqBix8clW22Mi+bIbAACcHZxc3eTbuae55KUkKW3hLKXOn6bcA/ts2j93/24d+eFTHZn4mXyiu8qv1yD5RHeRkyt/zgEAAAAAAKBkToWFhZa35sLhLVu2XNeNvUmHDydZvObp6am33nxNV15xWZmOnZmZqTvvuk+//va71ddDQ0P0xWefqEeP7qpI1AM8N437bKlW7yweFFDbx13TnuhPalwAAHDWMv4My9q6Xqnzp+v4snkqzM6ya38X/1ry63mh/C8YKPeI8gcDA4Cj4zsDAAAAACgbAgJqoN2796hXnwE6duyYIiLq6eGHHlDrVi21d98+vff+h1q9OlYuLi6aPGmCel3Q0+7j33Lr7Zr886/mYyOo4NJLRyqwdm1t3rJF77z7P23duk1+fn6aM2uamjRpXGE/F3/cn3ty8vLV/7mZys4rnja3T5swvXp1x2rrFwAAQFUqyMrU8eXzzawBWVvW272/R+OW8u89SL5de8vF27dS+ggA1Y3vDAAAAACgbAgIqIFuvuV2/fzLr2ba/gXzZ6te3bpFr2VnZ2vgoCFau269WrRorsUL59p1l/WKlf9o0EWXmI/vvGOcnn/u6WKvp6alqcf5vbVv334NGnihfvj+mwr7ufjj/tyzdleybv5kqUX7fUNa6YoeUdXSJwAAgOqUk7hHaQtmKHXBTOUfPWLXvk7uHvI97wKzpIBXi3ZycnautH4CQFXjOwMAAAAAKBu+IaphjKwAf/w5xXx82603FQsGMHh4eOiJJx41H2/evEXLV6y06/i///6nufbx8dZDD95v8bq/n58efOA+8/GMmbO0b//+Mv8sQGx88VIBJ8VEBTI4AADgnOQeXl9Bl9+kyPcnKPyhl+XTuafk4mrTvoU52UpbNEv7X3pAu+6/Vsm/jldu0sFK7zMAAAAAAAAcFwEBNcz8BQuVm5trPh4y5GKr2/Tt01u+vidShc6aNduu42/dts1cN23SRH5+1tONxkS3L6p7OmumfccHSgsI8PFwVZMwfwYKAACc05xcXOQT3UXh9z6rqA9+VPCY2+Ve3/YMSnmHE5U8+Wvtuvdq7Xv1EaUtnauCnJxK7TMAAAAAAAAcj223msBhbNiwyVx7enqqRfNmVrdxcXFRu7ZttGTpMm3cuNmu4+fmnAg28PHxOeM2p762YeOJ/gD2yi8o1NpdKRbt7SNry8XZ9jIXAAAAZzsX/1qqddEoBQwaqeyEbUqbN01pS/5WQcbx0ncuLFTmun/MxdnHT349+sm/1yB5RDatiq4DAAAAAACgmhEQUMPs3bfPXBulApyczjxpGhFRz1zv2bvXruOHhoaY6x07dp5xm1Nf2717j13HB07afiBV6dl5FgMSHUm5AAAAAGuM3/89o5qZS9DVtyn9n8VKnT9dmRtWmxP/pSlIT9Oxmb+Zi3uDxmZggBEg4OIXwIADAAAAAACcpQgIqGGOHz9xF5Cv75nv4D/1Lv6T29uqe/dumvzzrzpw8KD+nPKXLrFSluCzL7606I8tAoPDbdrurvufKHWbxo0aafDgi4r367PPlZWdXeq+I0YMV0S9EwEThi1btmrmrFml7hcUFKirrryyWNukyZN14EDpdVn79O6tNm1aFz0/dOiQfvxpUqn7OTs7647bxxVrmz17jjZtLj3zQ3R0e/U8//yi5zk5Ofr0/z6TLa679hr5+/+Xtv+ff/7R0mXLS90vMjLS4j3z5ZdfKT0jw2LbzJx8NcrOL3qe6N9Ome6BCvIo0Nad+7V9+w5Nmz691HPWqhWga8aMKdb2y6+/at++/aXue0HPnmrfvl3R86SkJE2Y+KNscdeddxR7/vfcudqwYWOp+7Vr21a9el1Q9Dw/P18fffyJTeccc/VVql27dtHz1bGxWrx4San71a9fX8OHDS3W9vU33yotLa3UfS++eLAaRf2XnnhnfLz++mtqqfv5+fnp+uuuLdb22+9/aM+e0oOIevTorg4xMUXPU1JS9N33P8gWt4+7zcySctL8+Qu0dt26Uvdr3bqV+vbpU6ztfx98aNM5r7zicgUHBxc9X7NmrRYsXFjqfvXq1dXIESOKtY3/7jsdPXqs1H0vGjRITZo0Lnq+a/du/fHHn6Xu5+PtrRtuGFuszfisT0hIKHXfbl27qFOnTkXPU1NT9c2342WLW2+5We7u7kXPFy5apLi4NaXu17JFC/Xv369Y24cffayCgoJS9738stEKDQ0ter5+/QbNnTev1P3Cwupo9KWXFmv7YcIEHTliWeLkdBcOGKDmp2TvMYL4fv31t1L38/Tw0M0331SsberUadqx88zBeSedd15ndTnvvGL/L3/19TeyxU033iAvL6+i50uWLtWqVatL3a9Z06YaOPDCYm2ffPp/RSWNSnLpqJEKD//v94FNmzZp9py/S90vJCREV1x+WbG2iT/+pMOHD5e6b/9+fdWyZcui54mJiZr88y+l7ufm5qbbbr2lWNuMGTOLyiuVpGPHDurerVvR88zMTH1+yu9PJRl7/XVFpZ8My1es0IoVK0vdj9+Nav7vRqcbOvQSNWzQoOj5mX83cpOCO0k52VJ2lmrlZ+m63N3FtvjZra72Ov/3791k/Ar703TppxmSm7vk7qkL+vRR++jook343eg//3v7pVKvGQAAAAAAgCMiIKCGKcg/MYF66oSXNa6uJy5tXt5/E662GH3pKL362hs6dOiwHnzoUTOwoG+f3uZr6ekZeuPNtzVnztyi7fNtmJSx17FjpU+GZVj5EjU1Lc38wr00eXnF70o3JjBsOeepk1knpR9Pt2lf4wvnUxmTwLbsZwQEnC4jM8OmfbOysoo9LywstGk/w+mTbUaghU3XJT3d6nU5U+CI2ymPnQrz5ebipEbB3ubz3Dzbrou1fwvHbb4u2RY/t61jdLrMjEyb9s3MsnyPlvW65GTn2LRvYKBl1gUjGMCWffNy8yyel3WM0tNtvC7ZORV3XbJsvC4ZFXhdcmz79xIQYHk3ZlracZv2Nf59nP65Zst+xmePtX+3Nn2mnBZwZc91MT5/ih0rK8u2z5RMy896Yz9bAgJO/1mNz2Fbzul3ykSs3dclt2zXJeeUSflT/5+r7M96y+uSXebrYgSInP5/nTV5FtfFts/6UwMXTjL+b7Hts/6062Lj/8HW/t+3/f/g7Aq8Ljb+e+F3o7Pid6MSf2e16XcjF7nUClVheIS0caWc/v3/4riTq445uZdwskIpL1M50yfK6fA2FXa4QAqqw+9GAAAAAAAAZwECAmoYb+8Tk6UZpUx8n3y9tEwCp/Px8daXn3+qK668RocPJ+nS0Vead8bXrlXbLD+QnZ1t3klrBAoYd6sFnHKnVGmSkxJtyiAQHFR6yvjwsGA1a1S3WFtIcKAyrEzqna5RgzA1OWXftGNJNp2zTmiQxTnr1AlWlpUJ3tM1iAgttq+Xe6FN5zQmu08/Z72wEO3fV/q+EeHFz2lMTthyTkOTyHAFBv53J/ruhFAbr0uIRX9DQ4Lk6WH5BfTBY5k69bv1QicXtWsYqFZNI8znmekpNp0zJNjyuoTXCVZGeulftDeoV6fYvr5ezjaP0ennjKsboj177L8uxpf9tp6zcWS4QkP+uxN93x4br0udYKvXxc215MAiQ2SD4mOUk5Vq0zlr165l9bqkpZY+eVK/XvExOuTnbvMYNY0KLwqIMqwPD1WCDfvWq2v53rX1nI0ahqlueFjR84P765T5utQJCZLzmavBFImsX/y6FORm2HROf38/y+sSFqKUlNLvfm9w2nVJTvay47rUlaenR9HzTeGh2mHLdbHymWL8m7cW2GDtutSP+G/fpEP7bPust3ZdQoNUWFD6ORuedl2cC2373PX29rJyXYKVlFT63e/1T/scO3bMtn+jJ6+L8f/+Sdu2hNi0b12r1yVQ2acF85zp/+CoyP/2PZp8sOz/B4cGKS83x+7r4uZs2+euh4e7xTmNn/3ggdL3rX/aZ4oRVGnP/8EBAf/9frVzh42fKfxuVON/NzpdVP2wYvva87tR04fvUX76cR1fNtcsKeC7O1UBhaX/e/HIOi6nBX+Yi2eLdgqN7qGgwNollio71343AgAAAAAAqGmcCk+/DQkO7fEnntYnn35mpg3fse3M6clHX36VeSd/925dNeXPX+0+z7Zt2/XKq2+YqfRPTrL7+vjoiisu01NPPq6+/QaaqYxvvOF6vfH6K6oIJwMCSgscQM2XcOi4Ln9nvkX7jX2b6pYB/6XbBgAAQPll74lX2vzpSls8W/mpR+3a18nTS35de8uv10XybNrKpuAAAKgMfGcAAAAAAGVDhoAa5mRtYqOmtnEHf8gpd8ScauvWE/VtT61lbI+mTZvoyy8+NdMfHzhwQAUFhapbN9ysp2uc92Rd486dOpb5Z8G5KzbB+t3IMVG23Q0GAAAA23nUj5LHmHEKuuImpcctN7MGZMQtN2ohlLpvYVamUudNMxe38Pry7zVIfucPkGvtIC4BAAAAAABADUBAQA1j3PF/0ty583TZZZdavbt/z569FtuXhREAUL9+/WJtEyb+VJTieODAAeU6Ps5NcfFHLNpcnJ3UpkGtaukPAADAucDJ1U2+nc43l7yUI0pbNMsMDshN3GPT/sZ2RyZ+piM/fSHv9ufJv9dF8onpYh4XAAAAAAAAjomAgBrGuHO/bds2WrduvVk6YNSoEWad+VP974OPi1L8X3hhxU7Y79q1W2+/8575+NprxiggIKBCj4+zn1GlZHW8ZYaAlvUC5OXORxIAAEBVMO7wr33JFao15HJlbd+otHnTlbZsrpkRoFQFBcqIXWYuLv615Nejv/x6DTIzEQAAAAAAAMCxOFd3B2C/xx992FzHrVmrO++6V0ePnqgDmpOTo3ff+5+++/4H8/ndd98hPz9fi/2fePIZdT+/ty4ZOtLq8T//4iuN/+4HpaamFrUZx/7t9z81+OJhZnuTxo31xOOPcvlgt8SjmTp0LMuiPZpyAQAAAFXOyclJXk1bK/TmBxT14SSF3vqwPFu0s3n//NSjOjptsvY8epP2PHW7js3+U/npxyu1zwAAAAAAALCdU6Fxuy5qnOdfeEnvvveB+djDw0N164br8OEkHT9+4su3Cwf013fjv5Krq+Ud19eNvUl//vmXQkNDtHnjWovX73/gYX39zXjzcXBwkPz9/JV4IFGZmScmcZs3b6afJ09U3fDwCv2ZAoNPHC85KbFCjwvHMnX1Xj03aY1F+1vXdtL5LetUS58AAABQXM6BfUpbMEOpC2YoPyXJruFxcnOXz3k9zZICXi3by8mZOHQA5cd3BgAAAABQNuTnrqGefuoJtW3bVu+99z+tXbde8fEJZnuDBvV14w1jdfu4WyxKCdjq5ptvNO8U+uPPKUpKOmIuhmbNmuqqKy7XrbfeZAYhAGURl2BZLsDJSWoXGciAAgAAOAj3sHoKuuwGBV56nTLWrVLa/Ok6vmqJlJdb6r6FuTk6vniOubiGhMm/50D5XTBQbiEEfwIAAAAAAFQ1MgScBYwU/kZ2AH9/f4WEBJe6/d59+5SamiY3V1c1bdqkxG2Tk5N19OgxBYcEy9/PT5WJaP9zw+i35ml3Unqxtqbh/vru7p7V1icAAACULj/tmNKW/K3UedOUs3uHfUNmlCZoHWNmDfDp1EPO7gQYA7AP3xkAAAAAQNkQEACHwR/3Z78jaVka/PIci/bLukXqgaGtq6VPAAAAsF92wjalzp+utMVzVJCeZte+zt6+8uveV369L5JHZFMzOxkAlIbvDAAAAACgbCgZAKDKxCWkWG2PjqJcAAAAQE1iTOSHRDZV0JW3Kn31ErOkQMa6f6TCwlL3Lcg4rmOz/zAX9/pRZtYAvx795OJfq0r6DgAAAAAAcC4hIABAlYmLT7baHh1Zm6sAAABQAzm7u8uva29zyT1ySGkLZip1wXTlHUq0af+cPfFK+u4jJU34P/l06Cb/3hfJu20nObm4VHrfAQAAAAAAzgUEBACoMrEJlgEBDYJ9FOTnyVUAAACo4dyCQhU4YoxqD7tKWVvWKXX+NB1fvkCFOdml75yfp/SVC83FpVaQ/HpeKP9eA+UeXr9ok8KCfGWsWWlmFsjaukEFmRly9vKWZ7PWCug/VN7tO8vJmUACAAAAAACAUzkVFtqQ0xGoAtQDPLulZeZqwAszLbLIDutcX4+PbFdd3QIAAEAlKshIV9qyeWZwQPb2TXbv79m8jVlSwL1hYx388GXl7t99xm3d6jZQ+H3Py73uf0EEAM4efGcAAAAAAGVDhgAAVWLNrmSrJWWjIwO5AgAAAGcpZ28fBfS92Fxy9u1S6vzpSls4U/mpR23aP2vLenOxhREssPf5exTxzHvFMgsAAAAAAACcywgIAFAl4uItywUYoqMICAAAADgXuNdrqOCrblXQZTcqY80KM2tAeuwyqaCgws5RkHZMiW8/rQavfU75AFSIHTt2atHiJdq1a5fS0zPk5+erxo0bq+f53RUREcEoAwAAAAAcHgEBAKpErJWAgDoBngqv5cUVAAAAOIc4ubrKp2N3c8k7mqy0xbOVOm9aieUA7GEcJ2PtP/KJ7lIhx8O5Gwjw8KOPa+7c+VZfd3Z21pAhg/XKSy8oPDysyvsHAAAAAICtCAgAUOkyc/K0ad8xi/aYqEA5OTlxBQAAAM5RrrUCVfviy1Rr8Ghl79hsZg1IWzJXhVkZ5TrusVm/ExCAMlu1OlYjR12utLQ087mPj7eaNmkiHx8fpaaladu27crKytIff0zRiuUr9cfvP6tJk8aMOAAAAADAIREQAKDSbdhzVPkFhRbt7SMpFwAAAACZQaKeTVqaS/CY23V8xUKlzZ+mzE1ryjQ8WVs3MKwok+zsbN10821mMEB4WJheeOFZXTJksNzc3Iq2yczM1KTJv+jZ517UgYMHdettd2j2rGkEOwMAAAAAHJJzdXcAwLlZLuBkhgAAAADgVM4envLvOUD1nnzbiBQo0+AUlDPDAM5ds2bP0a5du82sAH/+8YtGjhhWLBjA4OXlpWuvuVqTf5ogV1dXxcatMbMKAAAAAADgiAgIAFAtAQG1fNwVGeLL6AMAAOCMnL18yjQ6zp7ejCrKZMOGTeZ6+PBhatQoqsRtO3SIVu/eF5iP168nKwUAAAAAwDEREACgUuXmFWj97hSL9ujIQFJqAgAAoESezVpX6X5AQUGBOQiNoiJtGoxGUSeCBgr/3Q8AAAAAAEdDQACASrV53zFl5xVYDQgAAAAAShLQf2iZBihgwDAGFmXSsGEDc71/f6JN2+/bt89cN/h3PwAAAAAAHA0BAQAqVWyCZbkAQ0wUAQEAAAAomXf7znKra99Eq7G9d7tODC3KpF/fPvLw8NAvv/6uQ4cOl7jtjh07NefveQoMrK3ze3RnxAEAAAAADomAAACVKjb+iEWbt4ermob7M/IAAAAokZOzi8Lve17Ovrb97ujsF6Dw+5839wPKok6dUD315GNKSUnR0OGjtHzFSqvb/T13noaPHK3s7Gy99spLZhABAAAAAACOyLW6OwDg7JVfUKg1CSkW7e0b1paLs1O19AkAAAA1i3vd+op45n0lvvO0cvfvLjEzgBEM4B5ev0r7h7OLkRlgw4aNCg0N0dat23TR4KGKiopUq5Yt5OPjo9TUNK1bv1779u03t2/QoL4ZHGAspxsxYpj69+tbDT8FAAAAAAD/ISAAQKXZfiBV6dl5Fu2UCwAAAIC9QQENXvtcGWv/0bFZvytr6wYVZGXI2dNbns1aK2DAMLNMAJkBUF6xsXGaMPGnYm3x8QnmYs3u3XvMxZoWLVoQEAAAAAAAqHYEBACoNHHxyVbboyMDGXUAAADYxZjs94nuYi5AZYlu306jLx1ZIcdq0bxZhRwHAAAAAIDyICAAQKWJTbAMCPBwdVbLiABGHQAAAIDDGTVqhLkAAAAAAHC2cK7uDgA4OxUWFlrNENC6QS25u7pUS58AAAAAAAAAAACAcwkBAQAqxa7D6UpJz7Foj4kMYsQBAAAAAAAAAACAKkDJAACVIs5KuQBDdFQgIw4AAACgxmQ+S05OVlracRUUFJxxu6CgQAUEUBoNAAAAAOB4CAgAUClirZQLcHF2UtsGtRhxAAAAAA5t27bteuvtdzVz1hwdPXq01O2fe/Zp3XXnuCrpGwAAAAAA9iAgAECVZQhoUS9AXu587AAAAABwXMuWr9Doy65UenpGdXcFAAAAAIBycy7/IQCguMSUDB04mmkxLDGUCwAAAADgwPLz83X7HXebwQBdunTW1Cm/6bprx5ivPfDAvVqxbJG+/uozXdDzfLOtcaNGWrTgb429/tpq7jkAAAAAANYREACgSrIDGKIjAxltAAAAAA5ryZJlSkjYJV8fH034/lt17dpFvr6+5mv+fv5q0qSxhl4yRL/9Okm33Xqzduzcqbfefk++vj7V3XUAAAAAAKwiIABAhYuNtwwIcHKS2hMQAAAAAMCBxa1Za64HDx6kWrVqFXutsLCw2PPnnn1K9erV1a+//a7ExANV2k8AAAAAAGxFQACAKskQ0LiOn/y93BhtAAAAAA7r6NEUc92wYcOiNldXV3OdnZ1VbFs3NzddcEFP8/Gy5SuqtJ8AAAAAANiKgAAAFepIWrZ2HU63aI+JolwAAAAAAMfm7+9vkQ3Az+9EyYCDBw9ZbO/p4WGuk5KSqqyPAAAAAADYg4AAABVqzS7L7ACGmKggRhoAAACAQ6sbHm6u9ycmFrU1btzYXP/zzyqL7det31CULQAAAAAAAEdEQACAChUbbz0gIDqyNiMNAAAAwKF16BBjrjdv2lzUdn6PbmbZgLXr1mv8dz8UtX/2+ZdFQQIx0e2robcAAAAAAJSOgAAbpKSk6I677lW3Hr30wIOP6MiRI8Ve/+PPKbrjzntsORRw1ouzEhBQP8hHQX6e1dIfAAAAALBV48aN1Lx5M62OjVN8fILZFhQUpOuuHWM+vufeB9SiVTtFNW6hRx59wmzreX4PtW/fjkEGAAAAADgk1+ruQE1w1933aeq0GXJyctKWLVs15a+pmvjDeMXERJuv5+bmKSsru7q7CVS7tMxcbTuQatEeExVYLf0BAAAAAHu9+for2rp1m/Ly8oraXnzhWaWkHNUvv/6mQ4cOF7V379ZVn3/2CYMMAAAAAHBYBASUYvfuPZo2faY++N+7GjVyuCZN/kWPP/6Uhg2/VD9O/E7dunWtmisF1ABrdiWrsNCynYAAAAAAADVFjx7dzeVUHh4e+vyzj/XoIw8qLm6NcnJz1bJF86IbBQAAAAAAcFQEBJRi67ZtZg3Bq6683Hw+5uorzdqAoy+7SleNuV5T/vilKq4TUCOsSUix2h4dSYYAAAAAADVfkyaNzaUqZGVladbsOVq9Ok5Hjx5VSEiIWZ6gR49ucnYuewXIwsJCrV+/QatWrdb+xAM6fPiwPL081axJE/Xr11cNGtSv1v4BAAAAACoWAQGlcHNzU2Dt2sXaWrdupSl//qqhwy81AwNuu+2WCr4sQM0UG3/Eoi00wFPhtb2qpT8AAAAAUBMtX7FSt952h5m18FRvvvWOunTprM/+72NF1Ktn93G/+PJrvf7GWzp8OMnq68ZE/uWXXapXX3lJfn6+Vd4/AAAAAEDFIyCgFK1btdTmLVvMCHonJ6ei9kaNovT7r5N08SXD9fIrr+niwRdVwuUBao6snHxt3HvMoj0mMrDYvx0AAAAAwJlt2rxFl11+tdLS0hQcHKRrxlxlTq5v3LRZP0yYqOXLV+rS0Vdq1oypJU7aW7Nhw8aiYIDOnTup1wU9FR5WR/sPHND06TPN1ydM/EkJCbv0x+8/y8XFpUr7BwAAAACoeAQElCI4OFjt27XVrFlzdOGF/Yu91rhxI/08aaKGDB1ZCZcGqFnW70lRfkGhRXt0FOUCAAAAANQMP0z4UVOnTrN5e+OOeh8fH4WFhaljxxgN6N9PHh4e5erDo48+YU62h4eFadasqaobHl702qWXjtTQYaO0des2vfPue3r6qSfsPv6FA/rrySceVZs2rYuf9+EH9exzL+rDjz7R0mXL9dOkn3XlFZdVef8AAAAAABXLqdC49R0l2rtvn44fP64WzZtbfd2Igk89dkxdu3ZhJMshMPjElwjJSYmMYw30+eyt+mzONov2CfdeoEZ1/KqlTwAAAABgj6eefs6cEC+rkJBgvfnGq7pkyMVl2n/jxk06/4K+5uMPP3jP6oT8I48+oc8+/1L+/v7aunmd3N3d7fp+o6RU/nl5eWrbrqMOHjqk4cOG6ssvPq3S/pWE7wwAAAAAoGycy7jfOcX4Y/lMwQCGVi1blBoMkJubWwk9AxxHbEKyRVstH3dFhZIiEgAAAEDNcH6P7rrj9ttUJzTUfG6UP+vYsYPGXH2Vbr31Jl155eVq17ZN0faRkQ118003mJkBPD09zXT8Y2+4RTNmzCrT+adNn2GujUn0YUOHWN1m9OhR5jo1NVWLFi+x6/glBQMYXF1d1bRpE/NxcnJylfcPAAAAAFDxCAioZMePp+ulV17T/Q8+UtmnAqpNbl6B1u1OsWiPjqxtfoEGAAAAADXBwIED5O/vZ94h36lTRy1fulCzZvyl9997S6+89II+/N+7mjd3lub9PVPNmzdTQsIutWrVUj9O/E6r/1lm7lNQUKDHn3zaXNtr7br1RTceeHt7W90mJrp90V3369dtUEUykkgm7NplPq5bN9zh+gcAAAAAsJ9rGfaBDfLz8zV+/Pd69fU3dejQYY0YPoxxw1lr875jys61/LIrOjKoWvoDAAAAAGWRmHhAb771rsLq1NHkSRPk72e9/Fm7dm31y+Qf1aXr+Xr6mec1+tKRCguro2+++lwdOnVVfHyC1q1br/bt29l1fmM/Q4OGDc64jYuLi+rVq2tuuzM+XhVp6rTp2rt3n/n44osvcrj+GTZt3mrX9qGhIQoKrG3RvmXrdruDNlq2aGbRlpJyVAcOHrLrOIG1a6tOnRCL9h07E5STk2PXsZo0jpKbm1uxtrS049q7b79dxzECYepZCQLZtXuvMjIy7DpWZMMG8vLyLNaWmZmlhF277TqOEXTSsEGERfu+/YlKTU2z61gR9erKz8/XIpvn9h32vUeNYJfGjSIt2g8ePKzkFMsbJUoSVidUtWvXKvd73NnZWc2bncjscaojySnmd5L2CA4OUkiw5Xc527bvNEuK2KNZ08bm58Gpjh1L1f7EA3Ydp1atAIWH1bFo35mwS9lZ2XYdq1FUpDw8ipcxSc/I0O7de+06jq+vj+pHWGZc2bPXKDubbtexGjSIkM9pAVbZ2Tna+e/nra08PD3UKLKhRXvigYM6evSYXceqGx6mgAB/i++6t27bYddxzKwzTRpZtB9OOqKkpCN2HYvPctvwWW4bPsttx2e5bfgst83Z/Fne0kp/HA0BAXZYs2at/pzyl3bsjDffnPUjIjRs2CXq3Kljse3mzpuvx594Wlu2bC365adDh+iKvXKAA4mzUi7AEB0VWOV9AQAAAICymj3nb3OScOiwIWcMBjgpPDxM/fv302+//6HFi5dqwIB+ZlvPnj00e/bf2rhps90BAWlpJyY5A/yLT8Sc7mTfjInfinLgwEE9/PDj5uNuXbvo4sEXVWn/AoMtJ6OteeWN92WP/v36WS3z+MY7H9k9+f7kEyfG51SrV8dq6rRpdh2nS5fzNKB/f4v2jz7+0mqphpLcc/dd8jvtvbp16zb9NGmSXcdp3bqVRgwfbtH+7fgftHu3fRP5N94wVuHhxa9nYmKivvjyK7uO06BBA117zRiL9l9/+00bNmy061iXjR6tZs2aWryf33v/f3YdJzAwULePu82ifdbs2Vq+fIVdxxp80UXq0CGm3O9xY2Lr4YcetGhftmy5Zs+ZY9exevY8X70uuMCi/d3//Z+OH7fv8+ahBx+Qh4dHsbb16zfot99/t+s4MdHRuvjiwRbtn38xXgcO2BdcMO62WxUUVDzgwciK8t1339t1nKZNmujyyy+zaP/xx0natn27XccaM+ZqRTYsPpF/5MgRffzJp3YdJywsTDfdeINF+19/TVVsXJxdxxo+bJjatGldrC07O1tvvGnfe9PX11f33nO3Rfv8BQu0cOEiu47FZ7lt+Cy3DZ/ltuOz3DZ8ltvmbP4s//TDt+TlWfz3HkdDQICNKfMee/wp/d9nX1i89tHHn2rs9dfqzTdeNd+wDz38uL77/oei1y8ePEjPPP2kmjRpXLFXDnAgsfGWH4zeHq5qGlbyF2gAAAAA4Ej27Dlxl2hoiOVdIme6y+XU/QwnJ3ZSU1PtPn9O9okvwk6/4/t07v9OsmVnZ6kiGHe0Xj3mOiUeOKCgoEB9+umHDtU/AAAAAHBUeXn5cnQEBNjg8y++KhYM4OnpaS5Hjx41n3/19beKjm5vRjZO/vlXs61z50567tmn1LXLeZV17QCHkF9QqDW7LAMC2jesLVcX52rpEwAAAACUhZHhz7Bjx06btt++40T6ZBfX/9JiZ2RmmuugQPszpnl5eZnr7FLukMnKyipKqV5eRjr4K6+6RrFxa1SrVi1N/mmCIurVq/L+JSclVkgGgdP5+XoqLCTAot3Jyf5jWTuOv9+JMbGHj5eH1WO5lOFv6JAgf9U6LbX34YP2vy88Pdyt9sndzf6vDoNq+1ocKyfLvhT/J89trU9GX+1VO8Db4lie7va/CYxrZK1PxjW1l/HesXYsexnvZWvHMd779vL1tv7vxdnZ/rGqExwgz9PulNvjb/+/Fy8v6+9Nt1M+d20VHOinOqcdK/Woj93H8fBws9ono91egQE+FsdyKrTvLsmT42GtT8b42SvA3/K9mWVneYaT7xtrfTLeZ/bis9w2fJbbhs9y2/FZbhs+y21zdn+WF8rRORUat7/jjIzhaRfdSfv27VerVi317jtvqkNMtFmfa39iop555gX9/MuvZgT9kSPJZo20V195SWOuvlJOZXkXn8NO/nFf2pcAcCxb9x/TNf+zTPM1bmBzXd/bsoYdAAAAADiqadNm6Oprrjf/tv97zgw1b3bmWpDLV6zUxUOGmyUFZ8+cVlQqcNjwS7Vw0WL99eev6tatq13n73/hYDPV5aCBF+qH778543Zt2nXU/v37ddONY/X6ay+rfMEA15r9DQgI0C+TJyomJtph+mftO4OZM2fI2Y7vW4ya6IFW6rQbtePtrVVq1NE93dFjx3ToUJLdNdFDQ4It2uMTdpslK+wRFdVQbv8Gspya8cHeOu1+fr5W67Tv2btfmf8GudiqQf165o00pweJ7N6zz67jGAEo9SPqWq2Jbm+5DKMmulH3/VS5eXmKj99l13GM7BhRkQ0s2g8dTrK7TntoaLBqBVh+AW1vnXbjO8omjaMs2pNTjtpdp92o62t8x3m6HfEJyrfzzrfGjSLl4lJ80j41Nc3u2r4B/n6qUyfUon3X7j3K/jdria0iG9Y3SyycKiMjU3v37bfrOD4+3qpX1zJIad/+RKWnZ9h1rIh6deXtXXwCw8hCm7Brj13H8fBwV8MG9S3aDx48pGOp9gXkhNUJNWvRnyo/P9+sp2wPI1iucVSkRbvxHfqR5BS7jsVnuW34LLcNn+W247PcNnyWn9uf5QWFhWrerLH8Tvtd09EQEFCKbdu2q0u3nuZ/EksWzVPjxo2KvW68Sfv2G6i169abz3/47hsNGnRh5V2xsxgBATXTT0vi9daflrX7/u/Wbmofaf8dMQAAAABQXYxJmG49eik+PkEhIcF66snHNWL4MHPy5ySjFMDEHyfppZdfM2uQd+zYQbNm/FVUY7lps9bKy8/X9q0b7L6D//Y77jaP3bRpEy1futDqNsZkU8Oopub3EcZkuzHpXhbGca64cowWL1lqUzBAVffvTN8ZJMRvtysgAAAAAAAqixEQYPx54ugBAeTzLkXCrhORwm1at7IIBjAH0NlZQ4YMNh83adyYYACcc2LjLcsFuLs6q2VE+dPeAQAAAEBVMu4c/eKzT8wJ8sOHk3T3PfcrqnFzdercXb36DFCHTl3VqElLPfrYk2YwQHh4uP7vkw+L9v/773mqHVhb1103pkzp/I3gAsP27TvMuzqtWbJkadEdNB1iYsr0cxp3V192+VVFwQA/Tyo9GKAq+wcAAAAAqDgEBJTCSLNmiKgfccZtGtQ/kY6pSRPLFBXA2V5SIzbBMiCgTf1aci9DLTcAAAAAqG7R0e01d84MXTRooHkTQF5ennbGx2vduvVKSNhlTnYbWQQvGz3K3C7qlHTIF100UGtiV+qVl14o07kHXzTIPKfxt9bX34y3us2XX51I1V+/fkRRmQJ7pKalafTlV2npsuVFmQFsPU5V9A8AAAAAULGKFxmDhZNR7a4uZx4ql39rtRm1zYBzye6kdKUct6zXFh1FqQAAAAAANVdkZEN9/93X2p+YqGXLVmjXrl3KyMiQr6+vGjWKUreuXRQcbFlrsrzCw8N0xRWX6YcfJurd9/6nzp07qm+f3kWvf/Txp5oxc5b5+P777rF6jKeefk7Jyclq06a1xt12i0UwwKWjr9Q//6xSrVq1zGAAIwCiKvsHAAAAAKhaBAQAKLM4K9kBDDFRQYwqAAAAgBqvbni4Ro4YVqXnfP7Zp7RyxUpt277DnLzv3LmT6kdEaOOmTdq8eYu5zeCLBuqaMVdZ3f+PP6doz569unBAf4uAgAceeMQMBjA0iorUZ59/ecZ+hISE6Nlnnqzw/gEAAAAAqhYBATbauXPnGf9QXrN2XanbNG7cqFjUPHA2iI23DAhwcXYySwYAAAAAAOwXGBioKX/+pkcefUJ/TvlLK1f+Yy4GLy9P3XzTjXrs0YfM1P32SjmaUvR4dWycuZyJUQrBWkBAZfYPAAAAAFDxCAiwkTHpf3LivyzbjBg+jIAAnHXirAQEtKgbIG8PPloAAAAAoKxCQoL15Ref6tChw1qzZq1SU1MVFBykTh07ytfXp8R9n3/uGaWnp6tevboWr91x+20aOWK4TX3w8/OtlP4BAAAAAKoWs3YAyiQxJUOJRzMt2qOjAhlRAAAAAKgAoaEhGjCgn137DBs65Iyv9endS9XdPwAAAABA1SIgwIY/pAdeOKDcA+3mxlDj7BKXYJkdwBBDQAAAAAAAAAAAAADgEJilLm2AXF3l68swAaeLS/iv9uSp2jWszWABAAAAAAAAAAAADsC5ujsAoGaKiz9i0dYkzE8B3u7V0h8AAAAAAAAAAAAAxREQAMBuycezlXA43aI9OjKQ0QQAAAAAAAAAAAAcBAEBAOwWl5BstT0mioAAAAAAAAAAAAAAwFEQEADAbnHx1gMCyBAAAAAAoCbbsnWrZsyYpYSEXZWyPQAAAAAAVY2AAAAVkiEgIshbwf6ejCYAAACAGuu77yboyquv1Z9TplbK9gAAAAAAVDUCAgDY5XhWrrYmplq0Uy4AAAAAAAAAAAAAcCwEBACwy5qEFBUWWrbHRAYxkgAAAADOKcePHzfXHh7u1d0VAAAAAACsIiAAQLnLBRjIEAAAAADgXJKXl6dly1eYj0NDQ6u7OwAAAAAAWOVqvRkAbA8ICPH3VHhtL4YMAAAAQI0y8cefNG36zKLnmzZuNtc//jRJ/6xadcb9srOytWHjRu3bt18uLi7q2uW8KukvAAAAAAD2IiDATlu2blVGeoZiYqLtHmygpsvKydfGvUetZgdwcnKqlj4BAAAAQFlt2LBJf/75l0X7xo2bzMUWjzz8gMLC6nARAAAAAAAOiYAAO61fv1E33zJO7dq20fXXXaNRo0bKz8+3cq4O4GDW70lRXn6hRTvlAgAAAADURJ07dzT/tj/pn1WrtX79BnXq1FFtWreyuo8RDO3u4a56deupb59eatWqZRX2GAAAAAAA+xAQYCdvrxNp0deuW6/7H3xETz/zvEaOHG5+gRAd3d7ewwE1SlxCitX26MjAKu8LAAAAAJTX0EuGmMtJTz39nBkQcMmQi3XXneMYYAAAAABAjedUWFhoebsvSi0bMH78D/pp0mQlJR0pao9u307XGVkDRo6Qr68Po2inwOBwc52clMjYOag7P1+mlTv+e88bArzdNOPJAZQMAAAAAFDj7d69R/v371eDhg1UN/zE36hwrO8MEuK3y5mSdQAAAAAcQEFhoYw/T/wcfF6YgIByyMnJ0dRpMzT+u+81f/5CFRQUmO2+vr66dNQIM2tAu3ZtK+panfUICHBsuXkF6vf8DGXnnnifn9SrVR29fk2nausXAAAAAODsR0AAAAAAAEdTUEMCApyruwM1mbu7u4YPu0Q/T5qo2FXL9NCD96tevbo6fvy4vv5mvHr3vVD9+g/St+O/V3p6RnV3FyiXzfuPWQQDGGKiKBcAAAAAAAAAAAAAOCIyBFQwI0vAnL/navx3P2jGjFnKzc012/38/DT60pG6Yex1atWqZUWf9qxAhgDHNn7BDn0wbbNF+9d3nq+W9QKqpU8AAAAAUBkOHjykHyZM1MqVq3To8GEzQ2BJbh93i664/DIuRiUiQwAAAAAAR1NQQzIEuFZ3B842zs7Oim7fXps2bdGaNWu1Z89esz0tLU1ffvWNuQy+aKBefeVFRUREVHd3AZvFxSdbtHm7u6hpmB+jCAAAAOCsMXfefI294RalpqbavM/hw0cqtU8AAAAAAJQVAQEVmRlgzlyN/754ZoBatWrp8ssvVbeuXTR58i+aOm2GuaxeHaelS+YrIIA7q+H48gsKFZdgGRDQrmGgXF2oPAIAAADg7GAEAdx4023m2s3NTZcMuVjNmjWVn59vift179a1yvoIAAAAAIA9CAgop127duv7Hybqhwk/av/+/UXtnTt30tjrr9HwYUPl6elptg29ZIiZNeCqq69T4oED+nb8D7rrznHl7QJQ6XYcTNPxrDyL9pioQEYfAAAAwFlj2vQZOnr0qLy8PDVz+l9q3bpVdXcJAAAAAIByISCgDLKzs/XX1Oka/90PWrBgoQoLC812Pz8/XTZ6lMZef61atWppdd/27dvp1ltv1rPPvaAtW7eW7+oBVSQu3nr6y2gCAgAAAACcRXbsiDfXI0eOIBgAAAAAAHBWICDATsuWLdeYa8cqOTmlqC0mur2uu+4ajRo5Qj4+3qUeo169uuY6MyPT3tMD1SIu4b/3+0nurs5qFUHJCwAAAABnDxcXF3Md2bBBdXcFAAAAAIAKQUCAnfbtTzSDAXx9fDRy5HAzG4Bx1789WrZorgfuv0etWpUv9eCmzVv08cf/p4WLFikpKUn+/gHq2CFaN944Vr0u6FmuYx8/nq6vvxmv6dNnaNv27UpNTZOXl5f5pUjv3hfopptuUN3w8HKdAzWDkQEjNj7Zor11/Vpydz3xZRkAAAAAnA2aNG5krg8fTqrurgAAAAAAUCGcCk/mu4dNli1foY0bNmn06FHy8/OttlGbPPkX3Xn3fcrJybH6uhFw8MTjj5bp2Nu2bdell12pPXv2nnEbIyDiq68+U7++fVRRAoNPBBgkJyVW2DFRfrsPH9fot+dbtI/t00S3XdicIQYAAABw1khNTVW76M7y8fHRPysWm4HxcAwnvzNIiN8uZyen6u4OAAAAAKigsFDGnyd+vj4OPRrO1d2BmqZrl/N0ww3XVWswwNq163THXfeawQAdO3bQtKl/aHfCdi1ZPE8jRww3t3nr7fc0adLPZTr+bePuNIMBjFSJDz5wn5YvXWgef03sCr3x+iuqVauWjqen66abx+nYsWMV/NPB0cQmWGYHMMREBVZ5XwAAAACgMvn7++vll55XYmKixl1QYuoAAQAASURBVN5wi44ePcqAAwAAAABqNEoG1EDPvfCScnNzVb9+hH6Z/GNRcEKL5s31+WcfK+VoiubOna9nn39Jw4cPlZubm83H3rVrt2Lj1piP773nTj3+2MNFr/n6+ujGG65XeFiYxlw71gwGmDd/oYYNHVIJPyUcRZyVcgEuzk5q26B2tfQHAAAAACrLL7/+rsWLlyisTh3NnDVbbdt3VNeuXRQSHCynEu5KHzFimPr368uFAQAAAAA4HAICSpCZmanklJQKGWhvLy/Vrl3+CdQDBw5q/vyF5uM7br/NaqaCRx5+0AwIMO5omL9goV1fSmRkZhY9Pu+8zla36datS9HjzMwMO38CnA0ZAprX9Ze3Bx8fAAAAAM4usbFxmjDxp6Ln6ekZmjNnbqn7tWjRgoAAAAAAAIBDYkavBFOnzdDNt4yrkIEeMXyYvvj8k3IfZ+HCRSooKDAfD7xwgNVtOnfqqODgICUlHTEDA+wJCGjcKEoBAQHm3f+rV8dpQP9+Ftv8889qc23cHRETE13mnwWO78DRTCWm/BckclI05QIAAAAAnIWi27fT6EtH2r1fi+bNKqU/AAAAAACUFwEBNcymzZvNta+Pjxo2bGB1G2OivlXLllqwcJE2b9li1/Hd3d314gvP6p57H9Db77wnT08PjRo1wiwTkJycotlz/tYzzz5vbnvrLTepeTO+9DjXygUYYiKDqrwvAAAAAFDZjL9/jQUAAAAAgLMFAQElMO7A/2fFkgoZaF9fy9T+ZZGYeMBch9cNL3G7evXqFtveHldfdYUiIurpgw8/1vMvvKznnn+p2Osx0e317DNP6aorL7f72KhZ4qyUCzC0jyx/+QsAAAAAAAAAAAAAlYuAgBL4+vrI1zdKjiQ9Pd1c+3h7l7id97+vHz9+vEznSTqcpEOHDquwsNDitUOHD+vAgQPKz8+Xi4uLzccMDC45iOGkrTv329VXVJ7lWw9ZtEXU9tTBA0k6yMADAADgHNGs0YmAawAAAAAAgJrGubo7gLIxygKU5/WSvP7G27r51tu1adNm3XrrTVo4f44S4rdqxbJFeuH5Z5SWdlwvvvSqrh5zvQoKCsp8Hji2Y5m52n80y6K9eXjFZLsAAAAAAAAAAAAAULnIEFDD+Pj4mOv0jAzbMgn8u72tNm3eojfefNt8/NSTj+uuO8cVvebv56cmTRqrW9euunDQxZo5a7Z+/GmyrrziMpuOnZyUaFMGAe6+cQxz11u/Xn3a1+caAQAAAKjxvvt+gqZMmWo+HjPmSg25eHCxNnuc3B8AAAAAAEdDQEAJMjMzlZySYj729vJS7dq1i7XZ4+T+5VWnTh1zvX9/yZPrJ18PCwuz6/hTp04zSwG4ubnptltvsrpNhw7R6t6tqxYtXqI///zL5oAA1CxxCdbf59GRgVXeFwAAAACoaFu2bDUD3Q09enS3aLPHyf0BAAAAAHA0BASUYOq0Gbr5lhN3yI8YPkxffP5JsTZ7nNy/vFq2bG6ujx8/rj179qh+/fpWt9u0ebO5btGimV3H37Vrj7muWzfcDAo4k4iIeie2373bruOj5oiNP2LRFhHorRB/z2rpDwAAAABUpPNPmcTvENPeos0eJ/cHAAAAAMDREBBQw/Tseb6cnJxUWFiombPm6MYbrrfYZvXqOB06dNh83PuCC+w6vq/viRIDiYkHlJeXJ1dX62+Rffv2/7s99eTPRsezcrUtMdWiPTqK7AAAAAAAzg4DBw4wl9LaAAAAAACoyQgIKMHACwfonxVLik18n9pmj4qaOK8bHm7esbBw0WJ9+NEnuuLyy+Tj411sm9ffeMtc1wkNVZ8+vew6fqdOHaVPP1NOTo6+/Oob3XLzjRbbrF27TkuWLjMfdza2x1ln7a4UFRRatscQEAAAAAAAAAAAAADUGAQElHK3vK9vVKltVe2ppx7XRYOHKiFhly67/Cq9/NLzat26lXnX/utvvl1U7/Dxxx+Ru7u7xf433Hir/pzyl0JDQ7Vh3epirw25+CI1bNhAu3bt1jPPvqDDhw+bQQcNGtTXwUOHNGPGLL38yuvKz8+Xh4eHbrpxbJX93Kg6cQnJVttjooK4DAAAAAAAAAAAAEANQUBADdSpYwe9/dbreuDBR7R02XL16TfQYptbb71J14y5yur++QX55oR+fn6exWtGAMH347/W6MuuUuKBA3rr7ffM5XTe3l765OMPFBnZsIJ+KjiS2HjLgIAQfw/Vre1VLf0BAAAAgKq2ffsOM3OekaFvV8IupWdkmNn/GjeKUu/eF+iGsdcpIiKCCwMAAAAAcGgEBNRQxmR/u7Zt9MGHn2jRosVKOnJEfn5+6tAhWjffeEO5ah62atVSixfNNb/4mDZ9prZs2ar09HR5enqoYcOG6t3rArOUAMEAZ6es3Hxt3HvUoj06MkhOTk7V0icAAAAAqErv/+8jvfjSK8rLKx5In5aWprg1a83l0//7XK+/9oquvuoKLg4AAAAAwGE5FRYWWqkUjtLk5uZq2vQZWrhwsZmqPzMrSyphKM8/v7seuP9ehxjYgoICczEmd11cXGzax3ibVPZkcGBwuLlOTkqs1POgZKt2HtHtny2zaH94WBuN6kpGCAAAAABnt6+++kYPPPSo+bhWrVq6+OKL1LZNazM7wLFjx7RmzVpNnTpdx9PTzb+Tv/3mC108+KLq7vZZ7+R3Bgnx2+VMsDoAAAAAB1Bgzp9Kfr4+cmRkCCiDvXv36vIrr9GmTZtt3icwMFCOwtnZ2VzswZ3h53a5AENMlOO8hwEAAACgMqSlHdfzL75iPr548CB98L93FRAQYLHdoUOHdeNNt2rxkqV6/ImnNWjghTYH3AMAAAAAUJUICCiD68feXBQM0KFDjFq3alnqhH+b1q3KdoWAKrYmwTIgIMDbTZEhvlwLAAAAAGe1ufPmmVkAGjZsoM8/+0QeHh5WtwsNDdH4b79Ux87dtWfPXq1aHavzOneq8v4CAAAAAFAaAgLstH79Bq2OjTMff/rxBxo9epS9hwAcVl5+gdbuSrFobx8ZKGfnyi0ZAQAAAADVbevWbeb6kiEXnzEY4CSjnED/fn00afIv2rJlKwEBAAAAAACHZF/eeChh1y5zFNq1bUMwAM46m/cdU1ZuvkV7TCTlAgAAAACc/bKyssx1QIC/TdufLCeQmZlZqf0CAAAAAKCsCAiwk6/vibTpDRrUL/OgA44q1kq5AENMFAEBAAAAAM5+wcHB5nr9ho02bb9+wwZzHRISUqn9AgAAAACgrAgIsFOrli3l7OyshF27yzzogKNaYyUgwNvdRU3Dbbs7BgAAAABqsh7du5nrKVOmatnyFSVu++eUv7Rs2Qo5OTmpW9cuVdRDAAAAAADsQ0CAnUJDQzT4ooFav36DFi5cbO/ugMMqKChUXLxlQEDbhrXl6sJHBQAAAICzX9u2bcyggPz8fI2+7Eq99/4HOnTocLFt9u7dqxdfekU33TzOfD5i+DCFhdWpph4DAAAAAFAyp8LCwsJStsFpjC8DBg2+REePHtMrLz+v4cOGysPDg3Eqp8DgcHOdnJTIWFaDbYmpGvP+Qov22y5sprF9mnJNAAAAAJwT9uzZo0EXDVXigQNFbXVCQ+Xj46PUtFQlJR0pam/apLGm/vW7goKCqqm35953Bgnx2+Xs5FTd3QEAAAAAFRQWyvjzxM/Xx6FHg4CAMlq1OlaDLx6m3Nxcubu7m3UGXUq4i3rQwAv12qsvlfV05wQCAqrXpCUJevPPE/UvT/XJLd0UExVYLX0CAAAAgOpw8OAhPfb4U2ZZACNbwOmM7wEuv+xSPf/c0woICKiWPp5rCAgAAAAA4GgKakhAgGt1d6AmWrRoiS674mozGMCQk5Oj/fv3l7jPqXcQAI4oLsGyXIC7q7NaRfDlFgAAAIBzS506ofryi0/NwIAlS5dp165dSs/IkK+Pjxo3bqTu3boqMJDAaQAAAACA4yMgwE7GnQG333m3srKyzDsCRo4YplatWikwsHaJ+zVsUL881wmoVEblkFgrAQGtImrJw82F0QcAAABwzgYGjBg+tLq7AQAAAABAmREQYKe4NWu1d+8+ubq66vffJqvLeZ3LPvqAg9hzJENH0rIt2ikVAAAAAAAAAAAAANRcBATYKTEx0VxHR7cnGABnjbh46yUtoiNJgQkAAADg3LVjx04tWrzkRMmA9Az5+fmqcePG6nl+d0VERFR39wAAAAAAKBUBAXby8/Mz13VCQ+zdFXBYcQkpFm0uzk5q27DkUhgAAAAAcLYGAjz86OOaO3e+1dednZ01ZMhgvfLSCwoPD6vy/gEAAAAAYCsCAuzUvl1bs1zA5s1b7d0VcFixVjIENK/rLx8PPiIAAAAAnFtWrY7VyFGXKy0tzXzu4+Otpk2ayMfHR6lpadq2bbuysrL0xx9TtGL5Sv3x+89q0qRxdXcbAAAAAACrnK0340xq1aql0aNHacfOnfrpp8kMFGq8g0cztT8l06KdcgEAAAAAzjXZ2dm66ebbzGCA8LAwff7ZJ9q5fbP+njNDf/7xi+bPnaUd2zbq3XfeNL8fOHDwoG697Q4VFhZWd9cBAAAAALCK23/tVFBQoGeeekKbNm7SnXffpy1bt+qyyy5VRL0IubicOb7CxcVFbm5u9p4OqHRxCclW26OjAhl9AAAAAOeUWbPnaNeu3WZWACMAoFGjKIttvLy8dO01V6tN69YaNPgSxcatMbMKdOrYoVr6DAAAAABAScgQYKdff/tDLVq1U9yatcrLy9M77/5P3br3Uv2GjVU3IuqMy23j7rL3VECViI0/Q0BAQwICAAAAAJxbNmzYZK6HDx9mNRjgVB06RKt37wvMx+vXb6iS/gEAAAAAYC8CAoBznLUMAY3r+CnAx71a+gMAAAAA1ZkV0NAoKtKm7RtFnQgaKPx3PwAAAAAAHA0lA+zUu1dPTZ3ym90DHRQUZPc+QGVLOZ6t+EPHLdqjI2sz+AAAAADOOQ0bNjDX+/cn2rT9vn37zHWDf/cDAAAAAMDREBBQhol9JvdxtlizK8Vqe3QUASwAAAAAzj39+vaRh4eHfvn1dz304P0KDQ0547Y7duzUnL/nKTCwts7v0b1K+wkAAAAAgK0oGQCcw2LjLcsFGKIjA6u8LwAAAABQ3erUCdVTTz6mlJQUDR0+SstXrLS63d9z52n4yNHKzs7Wa6+8ZAYRAAAAAADgiMgQAJzD4hIsAwIiAr0VGuBZLf0BAAAAgOpkZAbYsGGjmRlg69ZtumjwUEVFRapVyxby8fFRamqa1q1fr3379pvbN2hQ3wwOMJbTjRgxTP379a2GnwIAAAAAgP8QEFAOmZmZWrhwsTZu2qRjx1KVl5d3xm3btW2j0aNHled0QIU6npWrrfuPWbS3jyI7AAAAAIBzU2xsnCZM/KlYW3x8grlYs3v3HnOxpkWLFgQEAAAAAACqHQEBZfTjT5P0xJPPKDnZeg32040YPoyAADiUdbtSVFBo2R5DuQAAAAAA56jo9u00+tKRFXKsFs2bVchxAAAAAAAoDwICymDKX1M17va7zccREfUUEBBgphQMDwtT8xbNlJCwy1wMfn5+6ta1i9q3a1uuCwVUtFgr5QIMMWQIAAAAAHCOGjVqhLkAAAAAAHC2cK7uDtREzz33krm++uorFbtque695y7zedeuXfTL5B+1+p9lmj7tTzVp3FhpaWnq1aun7r77jmruNVBcnJWAgBB/D9UL9GaoAAAAAAAAAAAAgLMAAQF22r59h3bs3CkvL08998yTcnFxsbrdeZ076fffJpvZA1548RXtT0ysiOsFVIis3Hxt3HPMor19ZKCcnJwYZQAAAAAAAAAAAOAsQECAneLjE8x1mzZtFBgYaD4+OYGaX5BfbNvw8DBdfdUVysrK0tSp0yvmigEVYOOeo8rNL7Boj4k88Z4GAAAAAAAAAAAAUPO5VncHaprsnGxzXSc0pKjNw8PdXBvlAU7XqlVLc71ly9Yq6yNQmth4y3IBhpioIAYPAAAAwDnhhwk/aurUaRVyrKuuvEKDBw+qkGMBAAAAAFCRCAiwU506dcx1cnJKUVtQ0IlJ1F0Juy22T01NNdfHjx8vz3UCKlRcgmVAgL+Xm6JCfRlpAAAAAOeETZs2a+q0GRVyrC5dulTIcQAAAAAAqGgEBNipYYMG5nrf/v3FsgC4urpqZ3y8Nm3eopYtmhe99tdfJ+42CAn5L6MAUJ3y8gu0bvd/AS0nRUcFytn5RPkLAAAAADjbnd+j+xlfmzT5Zx06dNgsERgT3V6tWrWSj6+3UlPTtG7deq1fv8HcLjKyoS4efJE6xLSvwp4DAAAAAGA7AgLsFBoaotatW2nDho3atWu3GjZsIH8/P/Xv11fTZ8zUNdeM1cMP3S9fX19N+vkXLV6y1NxvQP9+9p4KqBRb9qcqMyffoj06MpARBwAAAHDOGDhwgLmc7tXX3jSDAaLbt9NHH72vFs3/C/o/adXqWI0bd5e279ihxo0bqUcJwQUAAAAAAFQn52o9ew1lRP8bJv/8S1Hbc88+pYCAADNLwG2336Ux147V77//ab42Yvgw9ezZo9r6C5wqNv6I1QGJISAAAAAAwDnOyAb49jvvmTcD/PLzj1aDAQwdO8Tol58nysfHW888+4IyMjKqvK8AAAAAANiCgIAyePSRB5WclKgH7r+3qK1p0yaaMf1PDR06RIGBteXm5qYmjRvrqScf06effFCW0wCVIi7BslyAl7uLmtX1Z8QBAAAAnNPmzJmrvLw8DR82VLVq1Spx24iICPXr11dpaWlavPhEdkAAAAAAABwNJQMqULOmTfX1l59V5CGBClVQUKg1CckW7e0a1parC/FBAAAAAM5te/fuM9dGhgBb1AkNNdd79uyt1H4BAAAAAFBWzACWYN78BRow8GK99MprRW2pqanauGmzmUYQqGl2HkpTamauRXs05QIAAAAAQK6uJ+6b2LZtu02jsfXf7VxcXRg9AAAAAIBDIiCgBEeOJGvVqtXauSO+qG3W7L91fs8+evrp56vi+gAVKjbeMjuAISYqkJEGAAAAcM5r17aNOQa//f6nNm7cVOJ4LFq0RAsXLjIft2/X9pwfOwAAAACAY6JkQAlcXE5E+OfmWd5RDdREcVYCAtxcnNUqouTamAAAAABwLujXr4+aNmmsbdt3aOjwUXryicd06aiR8vX1Kdrm6NGj+v6HiXr1tTdUUFCgLl06Kzq6faX058CBg1qzZq2OHjuqkJAQde7USX5+vhV2/B07dio2Nk4ZmZnm86uvuqLou5Az+f2PKTp27FiJ29SuXUuXDLm4wvoJAAAAACg7AgJKEBwUZK63bt1WjiEGHENhYaHiEiwDAlrXryUPN9JbAgAAAICbm5u++PxTDR85WsnJKbr/gYf10MOPqWGDBvLx9THLCO7Zs9cMBDDUrx+hTz/+sMIH7tChw3r40cc1ZcrUonMZPD09ddONY/XE44/Iw8OjTMf+7vsJmjFjppavWKmkpCPFXrts9KhSAwJefvlVM2CiJC1aNCcgAAAAAAAcBAEBJWjXvq28vDzNgICRl15uRuKfrCO4ZetWvfnWOzYPtPHH8JCLB5f/igFltPdIhpLSsi3aoyNrM6YAAAAA8K82bVpr3t8z9fiTz2jatBnKz8/Xzvj/Sgka3N3dNWrUCD3/7FMK+vdmgoqSnJysS4aOMCfdnZyc1K1rF0VE1NPGTZu1YcNGffDhx9q5c6e+/eZLOTvbXwnyyy+/VtyatebjRlFR8vbx1vr1G+w+jpEZoWmTplZfCw8Ps/t4AAAAAIDKQUBACfz9/PTA/ffqxZde1bx5C8zlJKOWYGn1BE81YvgwAgJQrWKtZAcwxERV7JdXAAAAAFDTRURE6NuvvzBT9i9dtlwJCQnKyMiQr6+vGjdupO7duiowMLBSzv30sy+YwQBGNoAJP3yrXhf0LHrt/z77Qo8+9qSmTpuhb8d/r+uvu8bu44+5+io98MC9Oq9zZ4WEBOuzz7/UI48+YfdxLrt0lMaOvc7u/QAAAAAAVYuAgFLcf989at2qlX759Tft3btPBw8eMu8MCAysraioKJsHulFj27cFKkNcvGVAgLOT1LYhGQIAAAAAwJqwsDoaMXxolQ3O/sRETZz4k/n4vnvvKhYMYLjl5hs1f/5CTZs+Q++8+76uu3aMmUXAHjfcwCQ+AAAAAJxLCAiwwcCBA8zF8PMvv+nmW8ap1wUX6IvPP6ns6wNUmDgrGQKa1w2QjwcfAwAAAADgCKZOna6CggJzkv+6a63f/T927LVmQMCePXu1OjZOHTvEVHk/AQAAAAA1BzOBdvLwcDezA/j5+VbOFQEqwcFjmdqXnGHRHh1ZOSkuAQAAAAD2W7Vqtblu2rSJQkNDrG7TrWtXOTs7m4EDq1fHVltAQGpamub8PVeHDx+Wt7e3mjZtqhbNm9mdsQAAAAAAULkICLDTkIsHmwtQ08sFGGKiCAgAAAAAgNMZ5QJ/mDBRK1eu0qHDh5WTk1PiIN0+7hZdcfll5R7Ibdu2m+tGJZQo9PHxVlhYmPbv31+0fXV47vmXLNrq14/QA/ffq2uvubpa+gQAAAAAsERAAHCOlgswtCdDAAAAAAAUM3fefI294RalpqbaPDKHDx+pkFE8evSYuQ4KDipxu6CgQDMg4OjRo6oOLi4uatGiuRrUr29mUNy1e7dWrYo1yxjce9+DZqaD9959y65jBgaH27TdgcMnxggAAAAAHEF4aIAcHQEBwDkaENCojq9q+bhXS38AAAAAwBEZQQA33nSbuXZzc9MlQy5Ws2ZNSy0b2L1b1wo5f2Zmprn2cC/5bzVPT09znZFhWRqusj34wH3q27e3goKKBy3s3bdPd919v+bPX6Dx3/2gLl3O01VXXl7l/QMAAAAAFEdAAHCWO5qeo50Hj1u0x5AdAAAAAACKmTZ9hnnXvZeXp2ZO/0utW7eq0hFy9zgRCJCbm1vidjnZ2ebaw+NEYEBVGj16lNX2iHr1NOH7b9Srd39t275DH3z4sV0BAclJiTZlEAgLCZCzk5OdvQYAAACAildQWKiawLm6OwCgcq2hXAAAAAAA2GTHjnhzPXLkiCoPBjD4+/ub62OllCs4+XppmQuqmpG54JprxpiPN2/eUm0lDQAAAAAA/yEgADjLxcZblgswREcFVnlfAAAAAMCRubi4mOvIhg2q5fxRUZHmeveu3WfcJi8vT/v27TcfN2rUSI6mYcP6RY+PHLH+9ygAAAAAoOoQEACc5eKsZAioF+itOgFe1dIfAAAAAHBUTRqfmGA/fDipWs7ftk1rc71h4yalp2dY3SY2bk1RSYG2bU9s70iOJB0peuzn51etfQEAAAAAEBAAnNXSs/O0Zf8xi3ayAwAAAACApQED+plp+/+cMlWZmZlVPkQXDRporo0J/99+/8PqNj/9NNlcG/3s0b2bHM0vv/5ursPDwhQaGlLd3QEAAACAcx4ZAoCz2LpdKSootGyPjqRcAAAAAACczphkf/ml55WYmKixN9yio0ePVukgtWrVUj3P72E+fvHFV7R3375iry9dukzfjv/efHzjDdfJ3d3d6oS8sc3fc+dVeP82btyktLTjVl/Lz8/X0888r0WLl5jPr776ygo/PwAAAADAfq5l2AenOHjwkPnHbkJCglJT09SmdSuNHj3KfK2goEA5OTlmDUI3NzfGDVUuNv6/VI2niiEgAAAAAACsTqYvXrxEYXXqaOas2WrbvqO6du2ikOBgOTk5nXHERowYpv79+lbIiL766ksadNElOnjokPr0vVBXXXmF6tePMCfjJ/44ycwe0LRpE91zz11W93/u+Re1Z89eXTigv/r26W3xunGcf1atLnq+cuU/RY8nTPhRLq7/fVV01ZWXy/WU5x9+9Il+/e0P9bqgpxo3bqSwsDB5eXlq167d+mvqNMXHJ5jbdegQo3vvubNCxgMAAAAAUD4EBJSRcZfA4088rck//6q8vLyi9hHDhxUFBGzatFk9e/VTmzattWDe7HJeKsB+cQkpFm3Bfh6KCPJmOAEAAADgNLGxcZow8aei5+npGZozZ26p49SiRYsKCwho2aK5Jv30g24bd6cSEnbpfx98VOz1rl3P0/99+pH8/fzKdPw5f8/TM88+b/W1Bx56tNjzkSOGy9f3v6+OjO83pk6boRkzZ1nd38hYYAQRPPfs0/L25u9OAAAAAHAEBASUwZEjRzT44mHatn1HUV08Xz9fbdu2vdh2rVu3UsOGDbR+/Qbt279f9erWrZirBtggOzdfG/ZYpreMjgos8c4WAAAAADhXRbdvp9GXjrR7vxbNm1VoP87r3ElLF8/X7Dl/a/XqWDMjYVBQkHqe313du3cr8W86YxL/yJFktWnTyurrrVu31Jirr7KpH25uxb82GnfbLbr5phu0dOlybdi4UYmJB5Senq5atQLUonlz9ep1gUJCgu38aQEAAAAAlcmpsLDQSoVxlOTW2+7QpMm/mCn73n7rdfXr20c///Kbbr5lnJkh4IvPPyna9r77H9I3336n/73/jq6+6goGtgSBweHmOjkpkXGqoHIBt/3fMov2B4e21uhukYwxAAAAAKDGfWeQEL9dzgS5AwAAAHAABYWFMv488fP1kSMjQ0AZSgUYNQVdXFw0ccJ3Zio/w5mi8+vVO5EVYPPmLeW9VoBdYuOTrbbHRAUykgAAAAAAAAAAAMA5gIAAO61Zu075+fnq0qVzUTBAScLCwsx1crL1yVmgKgMC/L3c1Ci0bHUmAQAAAOBclJeXp+TkFDM1fmBgbQUEBFR3lwAAAAAAsJmz7ZvCkJqaaq5DQ0OLDciZMgScbHdyZqhRdfLyC7Rud4pFe/vIQDk7n7nWJAAAAADghN//mKLhI0arYVRTtWjVTh07d9O3438oGp7Zc/7WHXfeY2YRBAAAAADAUZEhwE61AmqZ68TEAzZtv3PnTnMdGhJs76mAMtu6P1WZOfkW7dGRtRlVAAAAAChBTk6Obrr5Nk35a1qJ4xQcFKQJE3/S1m3bNXLEMMYUAAAAAOCQuG3dTm3btpaLi4vi4tZo9+49JWYIKCgo0JQpU83HnTt1Ku+1AmwWm2C9REVMVBCjCAAAAAAlePSxJ81gAFdXV91y8436efJEXX31lRbbRUe3V926dRUbG6fDh5MYUwAAAACAQyIgwE61atXShQP6mzUEb7jpVu1PTDzjtq+89oa2bd+hsDp11Ldv7/JeK8BmsfGWAQFe7i5qXtefUQQAAACAM9i1a7e+Hf+9eSPAz5Mm6tVXXlSf3r1UKyDA6vbNmjUxbwaIW7OGMQUAAAAAOCRKBpTBM888oUWLl2j16lid37OvLh01QoWFheZrR44c0U8/TdbEnyZp3rwFZtvzzz0tDw+Pir1ywBkUFBRqjZUMAW0b1JarCzFAAAAAAHAmc+fOMyf4hwwZrJ49e5SYFdBg3ABg2Ld3H4MKAAAAAHBIBASUQbOmTTXh+2809sZbzLSAn3/xVdFrCxYuMheDs7Oznnn6SV166ciKu2JAKeIPHVdqZq5Fe0xUIGMHAAAAACXYt3+/uW7frq1N4+QfcCILW1Z2NuMKAAAAAHBI3C5cRt27d9OSRfP0wAP3qlmzpsVeCwgI0PBhQzV75lTddee4irhOgM1i449YbY+OJCAAAAAAAEri5uZurrOzc4q1nylDQNLhI0XfAwAAAAAA4IjIEFAOQUFBeuKxR8wlKytLKSlH5enpoVq1ap3xywKgssVaKRfg5uKsVvVrMfgAAAAAUIKGDeub6xUrVpY6TkZpgWXLV5iPWzRvxrgCAAAAABwSGQIqiKenp8LDw1S7dm2CAVBtCgsLtcZKQECr+gHydHOplj4BAAAAQE3Rp3dvubm5maUAZ8/5u6jdWtD/d99P0P79+xUeFqZ2NpYYAAAAAACgqhEQAJxF9iVn6HCqZe3KGMoFAAAAAECpQkNDdN21Y8zHV119nV597U3t2bOn2DYZGRn65NPP9NDDj5nP77vvbrm4EIANAAAAAHBMToXGLcWwKjMzU8kpKRUyOt5eXmb2AJxZYHC4uU5OSmSYyujPf/boxZ/XWrS/e31ndWseyrgCAAAAQCmMkoCjLr1CS5ctL2pzd3dXTk6OgoIClZ6eYW5jGDF8mD7/7GMyBVbhdwYJ8dvlTJlGAAAAAA6goLBQxp8nfr4+cmSu1d0BRzZ12gzdfMu4CjmW8SXBF59/UiHHAs4k1kq5AGcnqW1DglEAAAAAwNaSgL/+8pNee/1NffbZlzqenm4GAxiOHDnxN5e/v7/uufsO3XP3nQQDAAAAAAAcGgEBwFlkTbxlQECzugHy9XSrlv4AAAAAQE1kZAR46snHde89d2vZsuXavGWrUtNS5efjq+bNm6lHj+7ydfA7QAAAAAAAMBAQUIKBFw7QPyuWVMg7xdfXl3ccKtWhY1nam5xh0R4TGcjIAwAAAEAZ+Pn5asCAfuYCAAAAAEBNREBACYxof1/fqKq7GkA5xFkpF2CIjiIgAAAAAAAAAAAAADgXOVd3BwBUjLj4I1bb2zeszRADAAAAAAAAAAAA5yACAuy0ZetWxcbGVc7VAMohLiHFoi0q1Fe1fT0YVwAAAAAAAAAAAOAcRMkAO61fv1E33zJO7dq20fXXXaNRo0aaNQWrU3p6ho4cOaKAAH8FBASU+1j79u+zefs6oaHlPifK71h6jnYcTLNoj6FcAAAAAAAAAAAAAHDOIiDATt5eXuZ67br1uv/BR/T0M89r5MjhZnBAdHR7VaW/pk7Tu+99oFWrVhe1NW7USDfdNFY333SDnJ3tTwCxaNFiXXn1tTZv//prL+umG8fafR5UrLhdyVbboyMDGWoAAAAAAAAAAADgHEVAgJ0uumigli6Zr/Hjf9BPkyYrKemIvh3/vblEt2+n64ysASNHyNfXR5Xp1dfe1OtvvGU+dnNzU1hYHTNLwI6dO/XY409p8eIl+vqrz+0OCvDx8VHTJo1L3ObQ4SQdO3bMfNy9W9dy/BSoKHHxBAQAAAAAAAAAAAAAKM6psLCw8LQ22CgnJ0dTp83Q+O++1/z5C1VQUGC2+/r66tJRI8ysAe3ata3w8Zw9529ddvnV5mMj+OC1V19UYGCgsrKy9MGHH+vlV143X3vm6Sd0z913Vvj5e/cZYGZI6NAhRrNnTq2w4wYGh5vr5KTECjvmueL6DxZp074TQRon1a3tpV8f7lttfQIAAAAAoKK/M0iI3y5nJycGFgAAAEC1KygslPHniV8l3yheXvbnlEcRd3d3DR92iX6eNFGxq5bpoQfvV716dXX8+HF9/c149e57ofr1H2RmD0hPz6iwkXv55dfMdbu2bfTxR++bwQAGT09PPfjAfbryysvN52+/876OH0+v0Cu2bt16MxjAMObqKyv02Cib9Ow8bU1MtWiPiQpiSAEAAAAAAAAAAIBzGAEBFaR+/fp67NGHtCZ2pX6c+J2GDBlspvKPjVuje+97UK3aROvBhx7Vxo2bynWeHTt2Km7NWvPxuHG3yNXVsurDPXffYa7T0tI0c9ZsVSQjuMHg4+NtZidA9Vu3K0X5BZaJPqKjTgSKAAAAAAAAAAAAADg3ERBQ0QPq7Kzo9u3VqWNHhYXVKWo3Jue//OobnX9BX4255nrt3bu3TMdfvGRp0eM+vXtb3aZZ06aKiKhnPl5yyvblZZQkmPzzr+bjYcOGys/Pt8KOjbKLS0i22h4dSUAAAAAAAAAAAAAAcC6zvL0cZVJQUKA5c+Zq/Pc/aMaMWcrNzTXba9Wqpcsvv1TdunbR5Mm/aOq0GeayenWcli6Zr4CAALvOs2XLVnNdu3ZthYaGnHG75s2bae/efUXbV4Q//piiY8dO1Km/ZsxVFXZclE9svGVAQJCfh+oHeTO0AAAAAHAG330/QVOmTK2Q8Rkz5koNuXgwYw0AAAAAcDgEBJTTrl279f0PE/XDhB+1f//+ovbOnTtp7PXXaPiwofL09DTbhl4yRGvWrNVVV1+nxAMH9O34H3TXnePsOl9SUpK5rlMntMTtwsLCzPXhf7evqC9LDM2aNVWX8zrbvX9gcLhN223d+d84omQ5eQXasCfFor1JiJe2xScyfAAAAEAFaNaoLuN4FjIC6CuqzF6PHt0r5DgAAAAAAFQ0AgLKIDs7W39Nna7x3/2gBQsWqrDwRP12Pz8/XTZ6lMZef61atWppdd/27dvp1ltv1rPPvaAtW+2/ez8jI8Nce/0bZHAm3l5e5vr48XRVhPj4hKJyBWOuJjuAo4g/nKHc/BPvv1M1D6OcAwAAAACU5PwKnMTvENOewQYAAAAAOCQCAuy0bNlyjbl2rJKT/7srOya6va677hqNGjlCPj6lp2mvV+/E3SWZGZn2nl5Ozs5FJQpKkpeXZ65dXV1UEb77/gcz8MHNzU1XXH5pmY6RnJRoUwYB7r6x3eJd26y2X9gpSk3D/e26PgAAAABwLhk4cIC5AAAAAABwNiMgwE779ieawQC+Pj4aOXK4mQ3AuOvfHi1bNNcD99+jVq1a2Xt6+fmeuPM7Pf1EpoAzSU8/kRnA99/tyyM/P18TJ04yHw8adKGCg4PLfUxUjNj4ZIs2P09XNa7jxxADAAAAAAAAAAAA5zgCAuxk3N3/5uuvavToUfLzK9tku1FO4EwlBUo/fz1zvW//PvOOfScnJ6vb7d27z1xH/Lt9ecyaNUeJBw6Yj68ZQ7kAR5GXX6B1u/7LVHFSdFSgnJ2tvy8AAAAAAAAAAAAAnDsICLBT1y7nmUt1ad36RFaBzMwsbdm6VS2aN7d6R/+69RvMx61atSj3Ocd/94O5joiop759epf7eKgY2xJTlZGTb9EeHRnIEAMAAABABTAC8ZOTk5WWdrzE0n1BQYEKCAhgzAEAAAAADoeAADstXbpM773/obp366q7776jwrcvTa8Lzpebm5tyc3P111/TrAYEzJu/QGlpaebjAf37let8Bw8e0qzZc8zHV115hZydnct1PFRuuQADAQEAAAAAUD7btm3XW2+/q5mz5ujo0aOlbv/cs0/rrjvHMewAAAAAAIfD7K6d9ice0MxZs7Vm7bpK2b40tWrV0sWDLzIff/zJ/ykx8UQq/5NycnL00kuvmo+bNm2iLlayGRj7bN22TTt3xpd6vgkTf1ReXp4ZCHD1VZdXyM+AihGbYBkQ4Onmohb1uCsFAAAAAMpq2fIV6tt/oH6a9LNNwQAAAAAAADgyAgIqWeG/KQUr8s76p558TL6+vkpOTtFFFw/VxB9/0rp16zV9+kwNHX6p4tasNc/38kvPWz3vo48/qa7dLtDgIcNKPdf3308017169VT9+vUr7GdA+RQUFGqNlYCAdg1ry9WFf9YAAAAAUBZGCb7b77hb6ekZ6tKls6ZO+U3XXTvGfO2BB+7VimWL9PVXn+mCnuebbY0bNdKiBX9r7PXXMuAAAAAAAIfEzGElO3jokLn29vaqsGNGRUXq+/FfKzCwtnbv3qPb77hHvfoM0FVjrtOKFSvl7u6ut958Tf369inXeRYvXqIdO3eaj68Zc3UF9R4VIeHwcR3LyLVop1wAAAAAAJTdkiXLlJCwS74+Pprw/bfq2rWLGZBv8PfzV5MmjTX0kiH67ddJuu3Wm82/md96+z35+vow7AAAAAAAh+Ra3R1wdEYK/rS0tKLnx48fN9e5uTk6cuTIGffLy8tXfHy8vv56vPm8cePGFdqvnj17aNmSBfp2/PdauGiJkpKS5O/npw4dYnTtNVeb5QLOJDw8TE2bNFZQcFCJ55i/YJG5nY+PjwZfNLBC+4/yiY23zA5giI4KZGgBAAAAoIyMjHuGwYMHmSX7TlVYWFjs+XPPPqU/p/ylX3/7XS++8Kz5tzYAAAAAAI6GgIBS/Dllqm6+ZZxF+5S/ppmLLYw79odecrEqWnBwsO6/7x5zscerL79o03aPP/awuaBmBAS4ujipdf3iX1gBAAAAAGx39GiKuW7YsOF/f2u5nvjqJDs7q9i2bm5uuuCCnpow4UctW75CI4YPZagBAAAAAA6HkgGVzLjD/usvP1Nk5H9fJgDlYdyVEpdgGRDQKqKWPN1cGFwAAAAAKCN/f/+iv7tO8vM7UTLg4METJQFP5enhYa6NrH0AAAAAADgiMgSUon+/Ppo/d1bR87/nztNzz7+kvn1765mnnjjjfm7ubgoJDlZQUMlp+QF77U/J1OHU4nemGGIoFwAAAAAA5VI3PPzE312JiUVtJ0sA/vPPKovt163fUJQtALBHQWaG8pMOqDArU06eXnIJDpOzlzeDCAAAAKDCERBQioCAALVtG1D0/OChQ2rRorlatWyptm3bVPwVAUoRG3/EantMZCBjBwAAAADl0KFDjLnevGlzUdv5PbqZZQPWrluv8d/9oGvGXGW2f/b5l0VBAjHR7Rl3lMrIPJGbsFUZ86Yq65+FUl7ufy+6usmzc0959xost8hmcnJyYkQBAAAAVAinwlPz4AHVKDD4xJ0YyUn/3YkBSy9MXqMpq/YWa3N2kmY9faF8PbkrBQAAAADKo1uPXtqyZatWrVyqqKhIs+2hhx/TF19+bT4ODQ1RdnaOjh07Zj7veX4P/f7bZAa9ir4zSIjfLucaOFlekJWhY1+8pey1K0rd1qPdeQq48QE5e5IxAAAAAHBkBYWFMv488fP1kSMjQ0AlOHDgoDZv2aLgoCC1adO6Mk6Bc1hcfLJFW9Nwf4IBAAAAAKACvPn6K9q6dZvy8vKK2l584VmlpBzVL7/+pkOHDhe1d+/WVZ9/9gnjjlKDAZLffkJ5u7bbNFJG0ICxfeD9LxEUAAAAAKDcyBBQBgsWLNKUv6aqV6+eunjwRcVee+XVN/T2O+8pPz/ffN6xYwd9P/5r8w4ClIwMAaU7nJqlIa/MsWi/okeU7hvSircYAAAAAFSi7dt3KC5ujXJyc9WyRXPFxEQz3lWkpmYIMBJzHv3oRZsyA1jLFFDr9icpHwAAAAA4qAIyBJy93nr7XS1ctFjDhg4p1j57zt964823i7WtWrVaN98yjvSBqBBxCZbZAQwxUYGMMAAAAABUsiZNGpsLYKvchK1lCgYwGPvlJmyTe1QzBhwAAABAmTmXfddz05EjR7Ro8RKFhASre/duxV775NPPzPWwYZdox7aNmjxpgry8PM3ggX9Wra6mHuNsEmulXIChfcPaVd4XAAAAAABQsox5U8s1RBnz/2KIAQAAAJQLAQF22rVrj5nuLTIysljKtszMTC1atMR8/MJzT6t27drq26e3Ro0cabYtWLCwfFcKMDIEWAkIiAz1VW1fD8YHAAAAAAAHUpCZoax/yvd9UNbKheZxAAAAAKCsXMu85znqwIED5rpOaEix9jVr1ionJ0fNmzdTREREUXv79m313fdSQsLuKu8rzi7HMnK042CaRXtMJOUCAAAAAKAiHTx4SD9MmKiVK1fp0OHD5t/7Jbl93C264vLLuAgoJj/pgJSXW75RyctVftJBOdePYnQBAAAAlAkBAXY6mRUgNbX4xOzyFSvNdceOHYq1e3t7m+v8/LyyXSHgX2sSUqyORUwUAQEAAAAAUFHmzpuvsTfcotTUVJv3OXz4CBcAFgqzMitkVAqzyRAAAAAAoOwICLBT/fon7v5fu269eYeAu7u7+Xza9JnmumuX84ptf/DgQXNdp05oOS4TIMUmWP+CKZoMAQAAAABQIYwggBtvus1cu7m56ZIhF6tZs6by8/Mtcb/u3bpyBWDBydOrQkbFyePEzSYAAAAAUBYEBNipZcsWCqtTRwcOHtR9Dzys2265SfPmL9SKFSvl6uqqCwf0L7b9vn37zXX9U8oIAGURF59s0RZe20t1alXMFwwAAAAAcK6bNn3G/7N3H+BNVW0cwP9Z3YvuFlpa9t57LwcuHJ8TBAVRcCMoinvhBDeggANwoYIIIiJbZO89Ci2rhdK926TJ95yTprQkHWnTJk3/v+e5z01vzr05vUnT5J73vC/S0tLg7u6G1av+RNu2bezdJarDVIGhgFpTvbIBGheoAkNs2S0iIiIiIqpnlPbuQF2jUqkwdeoUefvHH3/GwMHX4NXX3pA/j75/JIKDg0q137TpX7keMKC/HXpLziInX4fj8ebpKjszOwAREREREZHNnDoVK9e3334bgwGo2pTuHnDrVr3rQUpPb1E0gM8GERERERFVGQMCqmDM6FGY+eF7iIyMkD8HBQXiyScew9tvvV6q3alTp3Ey5hSaN2uKpk2bVP1Zonrv4NlUFOrNLwB0jvav9+eGiIiIiIjIlpMAhKjGkTypZBMeg26o1v76tGQkT38G2vgzfEaIiIiIiKhKWDKgih54YLRcdDqdLBVgSWhoKHbt2AJPT8+qPgyRtNdCuQChU3QAzxAREREREZGNNCsK5r98OYnnlGxCE9UCrh16IP/AjiofozAxHinvToHvmKfh1rUvnxkiIiIiIrIKMwRUU1nBAIKnpweaNIlGSEhwdR+G6rl9ceYBAf5erogI8LBLf4iIiIiIiJzRNdcMhY+PD5avWInc3Fx7d4ecgEKhgO+4yVA3blat4xjy85D21bvIXPodDPpCm/WPiIiIiIicHwMCbCQh4SL+/vsfHDhw0FaHJJIKdIU4fC7NYrkAcWGBiIiIiIiIbEMEA0x/+w0kJCTgwbEPIy3N/LsYkbWUbh7wf+ZtmSmgUlxcyrwre9WvSP3sdeizMvhEEBERERFRpbBkgI1s2boN4x+eiNtuHYH58+bw5Uc2c+R8Ogp0erPtnaP8eZaJiIiIiIhsaMnSZfjvvy0IDQnB6n/WoH3HrujVqyeCAgPLDci+7bYRGDZ0CJ8LKjcowO/Rl6CNO4mcjX8ib+e/gE57pYHGBe7d+sN94A1QBYUiff6HKDiy1+KxxPbk6ZPgN/FFaCKMZS6IiIiIiIjKwoAAIge3L9a8XIDQKZoBAURERERERLa0d+8+/PjT4uKfs7NzsHbt+gr3a9WqFQMCqEIiqMQluoVc9Hc/gsKkSzDk50Dh6gFVYAiU7lfKAjZ44lVkLfse2at+sXiswuREJL/3LHxHPwH3HoN49omIiIiIqEwMCCBycHstBAR4u6nRNMTbLv0hIiIiIiJyVp06dsCd/7vd6v1atWxRI/0h5yUG/5UR0WXer1Cq4H3baGgaN0X6tx/DkJ9n3khbgPT5M2TWAe87HoRCxct8RERERERkjt8UiByYrlCPA2fMAwI6RvlDqSw7XSURERERERFZ7447bpMLkaNw69IX6tAIpM5+G4WJ8Rbb5Kz9A9pzp+E3fipUPn613kciIiIiInJsSnt3gIjKdvJiJnIKCs22s1wAERERERERUf2gDo9EwLSZcO3Qo8w22hOHkDx9ErRxJ2q1b0RERERE5PgYEGClc+fO4efFv2DLlq0184wQlbAvNtni+egc5c/zRERERERERFRPKN094TfxRXjddF+ZbfSpSUj+4Hnk/PdPrfaNiIiIiIgcG0sGWGnnrj2Y+OiTuO3WEejTp3fx9n59+2Dxz98jNCTE1s8R1WN7Y83LBbhpVGjV0Ncu/SEiIiIiIqovYmJO4etvvsO/m//DmbgzyM7JgZeXF5o2icagQQMw9sExaNSokb27SfWIQqmE1833Qh3ZFOlfz4AhL8e8kU6LjAWfQnvmJHzuGg+FWmOPrhIRERERkQNhhgAreXt7yXWhvnQa95CQYAwbOgTt2rW13bND9Zpeb8C+OPOAgPaRflCr+KdLRERERERUUz79bBb69BuEOV/OxeHDR5CVnQ2DwYDMzEzs238AH3/yOXr27o/vf/iJTwLVOreOPWQJAXVYRJltcjf+hZSZL6Iw3fy6AhERERER1S/MEGCl6Kgoub5wIb4mng+iYnGXs5CeozU7I52iA3iWiIiIiIiIasg333yH115/U9728/PDjTcOR/t2bWV2gPT0dOzffwArV66SQQJPPvUM/Px8ceMNw/l8UK1ShzSE//MfIv27T5C/Z4vFNtpTR5H89iT4PfI8XJq25jNERERERFRPKQwixJ2s0rvvQJw8GYPN/65Dq5YtefZsxD8wTK5TkhJ4TgEs2X4G7/1+yOxczBrfC12bMCiAiIiIiIjI1jIzs9ChUzc58H/jDdfj888+hq+vecm2xMTLGPfQI/hvy1ZERDTCnl3boFKp+ITUwjWDuNgYKBUKnusi4rJe9t+/Iuv3heIHy+dFpYbP3ePhPmA4FDx3REREREQ2ozcYID5ie3t5wpEx73gVfPDeO9BoNBg56gHs2bPP9s8KEYC9seZp/dQqBdpG+PH8EBERERER1YD1GzbIYIDGjSMxb+4ci8EAQnBwEBYu+BoNGjTAuXPnsXvPXj4fZBdigN/r+jvR4MnXoPAwlrk0U6hDxg+zkbHwMxi0BbXdRSIiIiIisjOWDLDSrt178ONPPyM6OgrHjh3HsGuHo3XrVmjRojk83N3L3K9rly4YO3ZMdZ8vqkcR/pYCAto08oObhrNOiIiIiIiIasKJEyfl+uabboSrq2u5bUU5gWFDB+OXX5fg+PET6NG9G58UshvXNl0QMO0jpM2ZDt35WIttcv/7B7oLcfB75AWo/INqvY9ERERERGQfDAiw0pkzZ/HjT4tLbTt69JhcypOXl8+AAKq0hNRcXM7IM9veKcqfZ5GIiIiIiKiG5OUZv4f5+vpUqr0pg0Bubi6fE7I7dVAoAqa+j/SFnyNvx0aLbbRxJ5E8fRJ8x0+Fa8v2td5HIiIiIiKqfQwIsFJkZATu/N/tVp/o7pwpQFawlB1A6BzNgAAiIiIiIqKaEhgYKNeHDh+pVPtDhw/LdVAQZ1uTY1C4uMF37GRoGjdH5m9fA3q9WRt9ZjpSP34J3neMhcfQW2TZASIiIiIicl4MCLBS925d5UJUk/bGJZttUyqADo0b8MQTERERERHVkL59esv1ihUrsW37DvTq2aPMtstX/Ilt23bIwdTevXryOSGHIV6TnsNGQB3RBOlz35MBAGb0emT+Mg/aMyfhe//jMpCAiIiIiIick9LeHSCiymUIaB7mAy83DU8XERERERFRDWnfvp0MCigsLMSdd92LTz79HImJl0u1OX/+PN56+x08NH6i/Pm2W0cgNDSEzwk5HFESIGDaR1A3blZmG1FaIPn9qdAlXazVvhERERERUe1RGAwGA0949YhTmJqaioyMTHh4eCA4mKkCq8I/MEyuU5IS6vVLMikjDze+s9Zs+919ovDMzW3t0iciIiIiIqL64ty5c7h++C1IuHhlgDQkOBienp7IyMxAUtKVjG7NmzXFyj+XISAgwE69rX/XDOJiY6BkinurGLQFyPhhNnK3rCmzjcLTG34PTYFrmy7VfaqIiIiIiOoNvcEA8fXE28sTjowZAqph+46dGPPgQ2jSrDWatWiLLt164YVpLxfff/JkDB57/Ck5o4CosvbFmWcHEDpH+/MkEhERERER1bCIiAisW/s3bh1xC1Qqldx2KTERp2Nji4MBXFxccP+o+7D67z8ZDEAOT6Fxgc/oJ+Fz30RAZbl6qCE7E6mfvo6sVb/KiS9EREREROQ8LH8LoApNf+d9zJj5cblfkho1aohlfyyXtdsmPDIerq6uPLNUpXIBQqcoBgQQERERERHVhpCQYHw9/0tcupSILVu34cyZM8jOyYGXpyeaNm2CPr17wd+f39Go7hDXpjwG3gB1wyikffku9Bmp5o0MemQt/Q7aMzHwHfMklG4e9ugqERERERHZGAMCqmDBwu/x4YyP5O0bhl+HUSPvQ8yp03jl1ddLtXN3d8eggQOw8q+/sfm/LRg6ZLBtnjWqdxkCooI80cCLASVERERERES1HRhw26238KST03Bp1gYBL36EtK/eg/bUUYtt8vf8h5SEs/Cb+BLUIeG13kciIiIiIrItlgywkl6vxzvvvC9vv/nGq1i08Ftcf/21CAsLtdi+ZcsWcr1nz97qPldUD6TnFODUpUyz7Z2iWY+SiIiIiIiIiKpP5RcA/2fehvvA4WW20SWcQ/I7zyDvwA6eciIiIiKiOo4BAVY6cOCgrB0YGRmBRyc+Uir1miUhISFyff78heo8T1RPHDiTCktVKDqzXAARERERERER2YhCrYHvfY/CZ/STgNpyAlFDbjbSvngTWct/hEGv57knIiIiIqqjWDLAShfi4+W6fbu2ZQYBlOTr6yPX+fn5VXl+qJ7ZG2teLkDoHM3alERERERERLa06PsfsWLFSnl71Kh7cdONN5TaZg3T/kR1jUffa6AOb4y0L9+BPjXJYpusFT9AezYGvmOfgdLds9b7SERERERE1cOAACu5aFzkOr+goNT2soIDLl9OlmtfX9+qPUNUr+yzEBAQ5ueOED93u/SHiIiIiIjIWR0/fgKr/1kjb/ft28dsmzVM+9eE5ORkpKWlIygoED4+xkkHthQXdwY5ubnydutWLSs1+aE2+0c1zyW6BQKmfYS0ue9Be+KQxTb5B3Yg+Z3JaDBhGtThkXxaiIiIiIjqEAYEWCmycYRc7927DwUFBXBxMQYIlGXr1m1y3apli6o+R1RP5OTrcCw+3Wx7J2YHICIiIiIisrl+JQbxu3TuaLbNGqb9baWwsBCz58zF/K+/wZkzZ4u3d+zQHpMmPYlbbr6pysfes2cf/t28Gdu378SOnTuRkpJafF/8+Vi4ubnZtX9kHyofP/g//SYyf/sGOWv/sNim8NIFJL87Bb4PPAW3Ln1rvY9ERERERFQ1CoPBUsVyKk/nrj3lF95pLzyHKZMnyW2/L1uOseMexm23jsD8eXOKgwauvd74JXj3zq2IjDQGE5Bl/oFhcp2SlFAvT9GOmCQ8MX+72fZpt7fHiO6MviciIiIiIqoPdDodRt3/YHGmAi9PTwQFByE+PqG4HOGzU57BC88/W6XjDxl6HfbtP1D8s5jVn5GRUemAgJruX0XXDOJiY6C0MosBWSd3+wakL/wM0JbOjlmS5/V3wmvESCiUKp5eIiIiIqq39AYDxNcTby/HLq2ltHcH6iLxxVaY/s77ePSxJ3Hk6DGUjKsQkfLLV/yJu+8dJW/fddf/GAxAFdobaywvcbXOUf48e0RERERERPXEzI8+LR5sf/mlF3DyxGE5yeDYkf245+475fYPPpyJdes3VOn4Xbp0xlNPPo7vF36Lk8cP4cVpUx2qf2R/7j0HIWDqB1AFBJfZJnvVL0j97A3oszNrtW9ERERERGQ9ZgiooslTpuKbbxcU/yxKB4gSAt7e3vLnzEzjF6L27dthxR9L4e3tVdWHqjfqe4aAiV9txZ7YlFLbGni54K9pw6yu4UhERERERETWO37iBOJiz6BlyxaIimps8/YVycjMRLt2nZGVnY1RI+/Dp5/MKHW/mHRwzbU3yBn+nTt1xNo1q6r9mHPnfY2pz79YqQwB9uifCTME1D59VgbS5n2AgqP7ymyjCgyB34QXoYmIrtW+ERERERE5Aj0zBDi3GR++h5kz3kdYaKj8WQQDmAIBxKLRaDBm9Cj8ufx3BgNQhQp0hTh0Ls1idgAGAxAREREREdWORYt+xL0jR2P5ipU10r4if69aLQfbhccfn2B2v0qlwsQJD8vbe/ftx6lTp23yuM7SP7ItpZcPGjz5Gjyvu6PMNoVJl5D83hTk7tjI009ERERE5KDU9u5AXfbAmPsx8r57sHPnLhw4eAgpKalwc3NF48hIDBjQH0FBgfbuItURR8+no0CnN9veOZrlAoiIiIiIiOqLrdu2y3XDhuFo0by5xTZDhgwq1b5p0ybsH9UYhVIF79sfgKZxc6R/9zEM+XnmjbQFSJ//IbRnYmRbhUrFZ4SIiIiIyIEwIKCaRCaAPn16y4WoqvbGlS4VYNIpOoAnlYiIiIiIyEFlZWXJtauri02Od/z4Cblu0cJyMIAQEBCAgAB/JCen4Nix46hNjt4/qjluXftCFdYIabOnozAx3mKbnDW/Q3fuNPzGPwelty+fDiIiIiIiB8GAACIHsC/WPCDA202NpiHedukPERERERERlU+n02Hb9h3ydnBwsE1OV1JSklyHhoSU2y40NFQOuCcnJ9fq01ST/fMPDKtUu4uX0yt9TLIxtS/w0CtQ/DoHihP7LDYpOH4Al958CoZ7nwQa1l72CiIiIiIiewkLdvxgWAYEVFNi4mVs2vQvjp84gYyMTLi7uyMiohF69+qJNm1a2+ZZIqdWqDdg/5lUs+0dGvtDpVTYpU9ERERERET1wU8/L8Zfq1YX/3z0yDG5/nnxL9i1e3eZ++Xn5ePwkSO4cCEeKpUKvXr2sEl/snNy5VpcWyiP6X5ThoLa4uj9o1rg7gnDyEnAht+hWL/UYhNFejIw7y0Ybn4A6DKATwsRERERkZ0xIKCKUlNT8cprb2Lx4l+h1WottunevRs+eG86OnRoX53niJzcyYQM5OTrzLZ3jva3S3+IiIiIiIjqi8OHj2L58j/Nth85clQulTH1uckIDS1/xnxlqVRKuS4sLCy3XaHO+B1Spa7dyzo12b+UpIRKZRAIDfKFUsHgebu7ZyzyWrdF+tczYcjLMbtbodNCsXQuPFIuwPuuh6BQa+zSTSIiIiKimqQ3GFAXMCCgCi5evISbb7kdp06flj9rNBo0a9YU/g0aIDc3FzGnTiMjIwM7d+7CdcNvxsIFX2PY0CG2fu7ISey1UC5A6MSAACIiIiIiohrVvXtXPDDm/uKfd+3eg0OHDqNbt65o17aNxX0UCgVcXF3QMLwhhgweaNPsgF5eXnKdlZVdbrus7OxS7WuLo/ePapdbx55QvzADqXOmozDhnMU2ORtXQns+Fn6PPA+VLyc+EBERERHZAwMCquCZyc/JYAB3dzdMe2EqRt8/Ct7eV77k6vV6rF27HtNefEW2mzDxcezYthn+/vziQ+b2xZnXVHTTqNAq3PFrjhAREREREdVlt9x8k1xMXn7ldRkQcPNNN+KJxyfWen8aNWyIo0eP4fyF8+W2u3DhglxHNGqE2uTo/aPapw5thIDnP0T6tx8jf+9Wi220p44i+e1J8HvkBbg0bVXrfSQiIiIiqu+Mud6o0s6fP49VfxvrC86f+yUee3RCqWAAeVKVSlxzzVD8tXIZQoKDkZKSiiVLl/EskxmDwYB9calm29tF+kGj5p8nERERERFRbRr/0FisXPE77rjjVruceFO2AVHKQFeUdv9qx44fR05OblH72h1cdfT+kX0o3TzkYL/XraNFCg2LbfTpKUiZ8QJyNv0lr4UQEREREVHt4YijlY4cOSbXbdu2wfXXX1tu28DAQNx//0h5W8wwILpa3OUspGUXmG3vHMVsEkRERERERLUtMjICvXr1RHiYsV59bRs2dLBcZ2VlYf2GjRbbLF/+p1y7uLhg4ID+7B85BFFKw2v4nWjw+KtQeJRRKqJQh4zvZyFj4WcwaM2vhRARERERUc1gQICVRDkAITo6qlLtmzQxttPrGf1M5vbGplg8LZ2iGRBARERERERkD0ePHceatetwIT6+3HaxsXGy3enTsTZ77N69e6F5s6by9ttvv4v8/PxS94s+zflynrw94pab4OPjY3aMmJhTOCLS+p8vP62/vfpHzs21XVcETPsI6kZlXzfL/e8fpHz4PApTLtdq34iIiIiI6isGBFgpsnGkXMfHJ1Sq/YULxgsIjRtHWPtQVA/ssxAQoFYp0C6igV36Q0REREREVN+NGTMOd909Enm5eeW2u3jxomz31NOTbfbYogTh22+/IdcHDh7CjTffhuUr/sS+ffvxw48/Y/gNtyA1NRW+vr546cXnLR7jjjvvQb/+gzHl2Rcs3p+SkiIDBkzLpUuXiu87fvxEqftMkyJs2T9yfuqgUPg/9wHcug8os4027iSSp09CwYmDtdo3IiIiIqL6SGFg4S6rdeveB7Fxcfhr5R/o0b1bme2ys3PQf+AQnD17Dpv/XYdWLVtW79lycv6BxpSMKUmVC7ao68Sf3i3vrUNieumLTO0j/TBvYl+79YuIiIiIiKi+2rFzF64ffjN69uyOv/78o8L2Xbv3RlzcGezdvV2WG7CV7xYswvMvvGQ2A18ICgrEd9/Mk6UNLOnYuTvOnTuPa68Zhp9+XGh2/2efz8arr71RqX6cjYuBl5enTftX3WsGcbExUJZRp54c77pHztplyPztG5E603IjpRLe/xsHjyE3y7IDRERERER1id5ggPgY623he5MjUdu7A3XRjBnv4e57RuHe+0Zjxofv4Zabb5TR8SUdOXIUT02aIi8MPP7YRAYDkJmEtFyzYAChc3QAzxYREREREZEdHD50WK7btmlTqfZtWreSpQOOHj1m04CAMaNHoX+/vli46Afs2bMXGRkZCAgMkNvuH3Uf/P3LLjPXrFlTeHp6IiKikcX7AwL80apV5SYsqFRKm/eP6g8xwO857FaoI5og7av3YMjKMG+k1yNz8VyZMcD3/segcHGzR1eJiIiIiJwaAwKstGv3Hixe/Cuio6NkKr2x4x5GcHAQOnbogAYN/JCbl4cTJ07K+wQvLy8kJyfjscefMjtW1y5dMHbsGNs8k+QU5QKETlG8cEJERERERGQP8QnGjHXh4cbZ6BUJDw8vVS7Qlpo0icarr7xo9X6//fJTufffd+/dcrFX/6j+cW3ZAYEvfoTU2e9AdzbGYpu8HRugSzgLvwnToA4MqfU+EhERERE5MwYEWOnMmbP48afFpbYlJl7GP2vWWmyflZVl1t4kLy+fAQH12F4LAQEirUjHqAZ26Q8REREREVF95+rqKtfp6RZmMluQnp4u1yq1qkb7RVTXqfyDEfDsu8j4YTZyt1q+hqY7dxrJ0yfB76Fn4dqmc633kYiIiIjIWTEgwEoiBeCd/7vdJie/e/duNjkOOU9AQPNQH3i5aezSHyIiIiIiovouOjparjds3FRhW51Oh83/bZW3o6Ia13jfiOo6hYsrfMY8BU1Uc2T8PBfQF5q1MWRnIvXT1+B122h4Xnu7LDtARERERETVw4AAK3Xv1lUuRNWRnJmHc8nZZts7RbNcABERERERkb0MHNAPLi4uOHjwEBYu+gH3j7qvzLYff/IZ4uPj4e3tjZ49utdqP4nqKjHA7zHoRqgbRSHty/egz0g1b2TQI2vJt9CdOQmf0U9B6eZuj64SERERETkNpb07QFQf7Yuz8IUXQGcGBBAREREREdlNYGAgRo28V96e9MyzePmV13H+/PlSbWJiTuHpSVMw/Z335c+PPzYBbm5udukvUV3l0qwtAl78CJomrcpsk7f7P6S8NwW6xPha7RsRERERkbNRGAwGg707QST4B4bJdUpSgtOfkA//OIRftp4x2/7Xi8Pg72WsWUlERERERES1LycnB7eMuAN79u4r3hYYGCAzAaSlpSM19UqA9zXDhuKH77+DSqXiU1VL1wziYmOgZBp5p2HQapGx+CvkblpVZhuFuyd8x02GW3tm4iAiIiIix6I3GCC+nnh7ecKRsWSADaSnpyM9PUPWDyyLl5cXgoODbPFw5AT2xqaYbYsK8mQwABERERERkZ15eHhg+R9L8MZb0/Hdd4uQl5eHpKRkuZiI4IDHHp2Ayc88xWAAompQaDTwHfkYNI2bI+PH2YCFa2uG3GykffEmvG66F5433A2FkglPiYiIiIiswQwBVZSSkoKZH32K35ctlzUDK3LbrSMwf96cqj5cvVBfMgRk5Gpx7ZurcXVujhHdIzDt9g726hYRERERERFdJS0tDf9t2YpTMaeRmZ0FH28ftGrZAr1794KXg88AcTbMEOD8CmJPIG3OdOjTrgTfXM21Y0/4PjgJSnf+/RERERGR/emZIcB5JSRcxHXDb8L58xfs3RWqgw7EpZgFAwido/3t0R0iIiIiIiIqg5+fH268YTjPD1EtcIlugYAXP0LaV+9Be/KwxTb5+7cj+Z3JaDDxRajDIvi8EBERERFVAnNsVcHz016SwQCRkRH4YdF3ePedt+T24ddfhz27tuG3X3/CPXffCYVCIdMIip8//OCdqjwUOaG9ceblAoTO0QG13hciIiIiIiIqnygPmJh4GbGxcbJkIBHVHJVPA/hPegseQ24ps03hpQsyKCBvzxY+FURERERElcCAACuJL/9//vmXvP3Vl7Nw/fXXIiDAOJDr5uaGqKjGGDxoIGZ98Slmf/EpMjMz8cK0l+Hl5WXtQ5GT2htrHhAQ5ueOUD93u/SHiIiIiIiIzC37YwVuve1ONI5ujlZtOqBr995YsPCH4vvXrF2Hxx5/CkuWLuPpI7IhhUoNn7vHw/fBZwCNi8U2hvxcpH35DjJ/XwCDvpDnn4iIiIioHAwIsNLBg4eh1+vRvHkz9OjerdR9hqvywN911/9w7TXDcOLESaxdu97ahyInlFugw7EL5jNKOkaxXAAREREREZEjKCgowOgxY/Hg2PHY9O9m5ObmWWwXGBCAH39ajNlzvqr1PhLVB+69BiPgufehDAgus032X78g9fM3oM/OrNW+ERERERHVJQwIsFJqWqpcRzVuXLxNrVbLdX5+vln7YcOGyPXWbdur8zyRkzh0Ng2F+tKBI0LnaAYEEBEREREROYLnX3gJK/78S37Xf3j8OFkGcOTIe83aderUEeHh4di7dx8uX06yS1+JnJ0msikCp82ES+tOZbYpOLwHydOfgfZ8bK32jYiIiIiormBAgJV8fHzk2oArg7re3sZyAJcuXTJr7+rqKtdJSbw4QJbLBQgMCCAiIiIiIrK/M2fOYsHC76FSqfDbLz/h3XfekmUB/Xx9LbZv0aKZzCK4b//+Wu8rUX2h9PJFgydeg+e1d5TZpjDpIlLeexa5OzfVat+IiIiIiOoCBgRYKTwsTK7j4xOKtzVr2lSujx47huzsnFLtDx06LNcajaa6zxU5gb1xyWbbGni5IDLQ0y79ISIiIiIioivWr98gB/iHD78O/fv3Ld6uUCgsnqbQkBC5vnD+Ak8jUQ1SqFTwvuMB+I5/DgpXN4ttDAX5SJ/3ATJ+nQ9DYSGfDyIiIiKiIgwIsFKTJtFo0KAB4uLikJubK7dFRkagaZMmsq7gG2++DZ1OJ7dv2rQZi77/oTiVINVvBbpCHD6bZra9U5R/mReXiIiIiIiIqPZciI+X644d2leqvY+vMYtgnoUSgkRke+7d+sN/6odQBRkn7FiS88/vSP3kFegz0/kUEBGRU9Hn5kB77jQKTh6Wa/EzEVFlqCvVioqJtIHXXTsMP/38C1b9/Q9uu/UWuf3pp5/AE09Owtx5X+Pnxb/C3c0NlxIT5X1hoaG44/bbeBbruWMX0pGv05tt7xzlb5f+EBERERERUWkajYtc5+cXlNpeVhB30mVjFjjfMkoKEJHtaRo2RsC0mUifPwP5h3ZZbFNw/ACSpk9CgwnToGncjE8DERHVWQaDAdq4E8jZsBJ5u/4FdNord6o1cOveHx4Db4AmqgUnHhJRmRgQUAVPPvkYunfrirBQY2pAYeR99+D8+QuYMfNjZGRkyEWIjo7Cd9/Mg7e3F2pCQUEBDh46jKTLSfD19UGbtm3g4+1t08cQ6RKPHTuO+IQEuLm6ISq6MRo1bGjTx6gP9samWNzeOZoBAURERERERI6gceMIud6xY2elvitv275D3m7VskWN942IrlB6eMHvsZeRteJHZP/5k8VTo0+5jOT3n4PvqMfg3nsoTx8REdU5+rwcYwDcAeNnTjM6LfK2rpOLa4ce8B03GUo3j9ruJhHVAQwIqIJWLVvK5WpTn5uMB8bcLy8IZGZmonFkJHr16gGNRgNbE2UJPv7kM8ya/RXS0q6koXd1dcXdd/0Pb7z+Cnx8jKkLq0qURPjk0y/w7XcLkJh4udR9bdu2wYRHxstACKp6QICXmxpNQ6v3PBEREREREZFtDB40SH6H3/TvZqxZuw7Dhg4pM0PAou9/RHx8vMwK2KGSJQaIyHYUSiW8bxkJTWRTpH8zE4Y8Y2nPUnRapH/7MbRxJ+F95zgo1La/RkdERFRTwQApM1+E7kxMpdqLoAHR3v+ZtxkUQERmGBBg5SD8rt17EBNzCtqCAoSHh8sB/5KpAUNCgjHilptQ0yliJkx8AkuW/i5/johohNatWuH8hQs4cuQoFiz8Hvv3H8DyP5bCy8uzSo+RlJSE2/93Dw4dOix/btgwHC1btoBapcbp07E4fPgI5s//hgEBlVSoN+DAmVSz7R0aN4BKaTn1JBEREREREdWu4OAgjBk9CvPmf4P7Ro7BM5Oewsj77i7VJicnR37vfvW1N+XPkyY9KcsLEpF9uHXqBfULM5A6ezoKL5632CZnw5/Qno+F38PPQ+XboNb7SEREZO0YkMgMUNlgABPRXuzn9+hLLB9ARKUoDOKdhSq0fsNGTHrmWZw9e67Udnd3Nzz91BOYMnlSrb3Bfv/DT3jiyUny9vNTn8WUyU9DqVTKn/9c+RfGjnsEWq0WDz88Du9Of8vq4xcWFuL6G27B7t175MWQzz/7uHhWhMmx48ex5b9tGDt2jI1+K8A/MEyuU5IS4GyOx6dj9GebzbY/dn0rjB7Y1C59IiIiIiIiInN5eXm443/3YOu27cXbXFxcZMm+gAB/ZGfnyDbCbbeOwLy5s3nBtRaYrhnExcZAWUvXX6hu0efmyGwA+fu2ltlG6ecPv0degEuTVrXaNyIiImsUxB5HyrtTqnzS/J+fAZdolrQiqg16gwHi64l3FSdo1xbjKDKVa+eu3bj7nlFmwQBCbm4e3nn3A7nUlhkzP5brwYMH4rlnnykOBhBuvGE4Hn9sgrz9zTcL5Ex/a301d74MBhAXPJb8+rNZMIAgSibYMhigPpYLEDpH+dd6X4iIiIiIiKhsbm5uWLpkMSY9/QS8PI0XdUQwgJCcnCKDAUSJvpdfegFzv5rFYAAiB6F094DfI8/Da8T9os6HxTb6tBSkfPgCcjatqvX+ERERVVbOhpXVOlk5G//kySaiUpghoBJuvOlWOTNA1BF8dOIjGDRoADw9PXHo4CF88OFHSLh4Ud53cP9uOaO+Ju3btx9Dhl0vb3+/8FsMH36dWZuEhIto276zvP3RzA9kusPK0uv16NKtlwx+ePCB0Zjx4XuoLc6cIWDqot3YcPhiqW2uGiXWvnIdNGrG5RARERERETmizMwsbNu2HceOn0BGZga8Pb1kOb2+fftUuUQfVQ0zBJA18g/tQtr8D2HIyS6zjXu/a+FzzwQoNBqeXCIicqiMN4lTRgE6bdUPotYg+MNFMliOiGpWXckQoLZ3Bxzd5ctJxWkCv5zzBW4dcXPxfd26dsHw4dejV58BSE9Px6q/V2P0/SNrtD+7du8pvt23b2+LbcLCQtG8eTOcPBkj21sTEHDgwMHiTAh33H6rXIssA4ePHEV+Xj4aNWqI1q1bcQaEFURVjn1x5hkC2kc2YDAAERERERGRA3nv/RmY//U3mPrcFIwb+wC8vb1wzTVD5UJEdYdru24ImPYR0mZPh+5CnMU2uZtXQ3fhjMwqoGoQWOt9JCIiKjmGUJh0EdpTR5G3f3v1ggEEnRaFSZegjIjmSSYiiQEBFTh69JhcN4mOLhUMYBISEoxRI+/FF7Pm4MjRo6hpJ06clGuRiUCkKCxL0yZNZECAqX1l7dmzT65FGYLmzZvj8ScnYfHiX6HT6YrbhIWFyVIF1gQa1Gdxl7OQlm1ML1lSJ5YLICIiIiIicihabQGSkpKRk5Nr764QUTWpg8LgP/UDZCz8DHk7N1lso409juS3J8Hv4alwadGO55yIiGqFQaeF9uwpaE8dQ8GpIzIQQJ+RZtPHKLwcDw0DAoioCAMCKpCWbnwTFjPuy9KiRXNj21TbvmFbklr0GIGB5UcuBwUZ709LTbXq+PEJ8XLt6+uL0Q+MxfbtOxEYGIBOnTpCq9Vh967dSEhIwKRnnsWpU6fxxuuvWJ3eryInThv74CzWHU2yuD3Q1eB0vysRERERkTNq0STc3l2gWmL6rp2VlcVzTuQElK5u8B03BZrGzZD527eAQW/WRp+ZhpSPXoL3nWPhMfhmZsUkIiKb02dloODUMWhPH0VBzFFoz5wEtOaTCG0p7ct34dK6E9z7DINbp15QuLjW6OMRkWNjQEAFxCC44OFRdq0V032mtjUpNzdHrt1cy3/zdnNzk+usbGN7a+ojCqmpqTIY4KFxD+LNN16Fa9HjpaWl4eEJj2HNmnX4/IvZuO7aYbJ2IpXt+EXzC0kqBdAsxLHriRAREREREdU3vXr2kOttRaUDiajuUygU8LzmNqgjmiBt7vswZGWYN9IXIvPnudCeiYHvyMc4aEJERNVL/3/pAgpOHZUz/8W68OJ5u5zRgqP75JLh7gm37v1lcIAmqgWD34jqIQYE1DEaFxe51pZI4W+JVmusMePqamxfWWr1lZdEy5YtMP3tN0pt8/Pzw6zPP0G3Hn2RkZGB+V9/V+mAgJSkhEplEHCm2Tfin3/MYvNSEm0i/NC+RSO79ImIiIiIiIgsE9nx+vXtg383/4fffluKO+64jaeKyEm4tuqIwGkfIXXOdOjOnrLYJm/beugunIHfhGlQB4bUeh+JiKjuMWgL5Ix/OfP/tCgBcNRy8JkdGXKzkbtplVxUYRFw7z0U7j0HQeUXYO+uEVEtYUBAJWVnZ+P06ViL912+fLnCNl5eXggODkJ1eXt5y7UYjC9PRkamsb23t3XHL9H+f3fcVioYoGQKxaFDBmPp78uwa/duq45f3ySk5SIxPc9se6cof7v0h4iIiIiIiMp26VIiJk9+GidPxsjseKv+/gc333wDIiMi4FJOpr7QkGD4+/N7HpGjUwUEI+DZ95D+/SzkbVtnsY3u3GkkT58Ev/HPwbV1p1rvIxERObbCjFRoT4mB/yPQiiAAEWRWaMPs0QoFVAEhKEy6iJpQmHAOWUu+RdbSBXBt20VmDXDt0AMKjaZGHo+IHAMDAipp9T9r5FLVNrfdOgLz581BdUVFRcp1fHwCCgsLoVKpLLY7e+5cUfvGVh2/SXRU8e3GkZEV9iM5Odmq49c3+2JTLG7vFM0LRURERERERI5GlMb7YtaV7+6/LVkql4q8/toreOLxiTXcOyKyBVFD2feBp6GJao7MxfNkuYCrGbIzkfrJq/C+bQw8rr2NqZWJiOopg14P3cVzcuDfVAKg8HL5mZCr8n9JE90Smqat4dK0NTRNWkLh7om0WW8h/8COKhxQIVIXV9zOoEf+oV1yUXh6w737QLj3GQp1ZFP+3yNyQgwIqGPatW1bXBJg//6D6NLFPFI5Pz8fhw4dLmrfxqrjd+jYvvh2corlwWwhKckYCODp6WnV8eubfXEpFv8fd2zMgAAiIiIiIiIiIntQKBTwHHwTNI2ikfbVu9BnpJk3MuiRueQbmQbaZ/STULq526OrRERUi/T5edDGnYT21BFjAMDpYzDkZNv0MZQNAo0D/01bwaVpG6gbRUNhYeKn77jJSJn5InRnYip9bHXjZrLsTcGh3cjdsgba2OOV2k8EwuVsWCEXdcMoGRjg1mMQVD5+Vv1uROS4FAZR5JzKdCE+Hrt27an2GWrYMBzdunap9nFyc3PRolU7ZGfn4NGJj+CtN18za/Prr0tkakNh04Y1aNfOGERQWd179MWp06dx0003YMG3883u1+v16NNvEE6cOImBA/pj6ZLFsAX/wDC5TkmybYSdPd05YwPOJpX+wNAizAcLn+xvtz4RERERERGRZZmZWcjJybH69Hh7e8HDw4OntQaZrhnExcZAKSLtiWykMDUZaV++U+6giTq8MfwmToM6OJznnYjIyf4HyNT/RSUAdOdiLWaOqTKFEupGUXLgXwYANGsNlX9wpXfX5+Ugff6MSmUKEGn/RRCB0u3KZ1KR3SB3y1rkblsPfXrZE0AtUqrg2r6bDA5wbd8dChXnFxNZojcY5ERgby/HnkDNgIA6aOrzL2LuvK/h5uaGlSt+R6dOHYvvS0pKwpBh1+P8+Qvo1asHVq5YZrb/zl27ZckBN1dXXHfdNWb3z5v/DZ6bOk3e/vWXHzFk8KBS94v0iS+/8rrx9uef4N577rLJ7+VsAQHJmXm4Yfpas+139Y7C5FusC9IgIiIiIiIiqs8YEEA1yaDVIuPnL5H7799ltlF4eMJv7BQ5OEJERHWPQV8I3YUzKIgRM/+NJQD0yYk2fQyFmzs0TVoVZQBoDU10i1ID9FUh5vSKrAU5G/9E3s5/AZ32yp0aF7h36w/3gTfIUjgiA47FYxQWouDoXpk1IG//dkCns6oPSm9fuPUQJQWGyew6RHQFAwKoxiQnJ2Pw0OvkoL+XpycefHAM2rZpLbMZfP3Nd7hwIR4eHu74688/0L59O7P9xzz4EJYv/xPBwUE4duSA2f06nQ43j7gd27fvhIuLixzwF8EFWq0Oa9auwx9/rJDt+vfriyW//QyVhXQ2VeFsAQFrDyZg2g/m2SWm39cFQ9sbf1ciIiIiIiIiqhgDAqg25Gz+Gxk/zil7oEShgNfNI+E5/E4olEo+KUREDkzMrteePm5M/S+W2OMw5OXa9DFUAcHQNG0jZ/5rmrSGumEkFErbjJdYos/NQWHSJRjyc6Bw9YAqMARKd+sCDvTZmcjdsUkGB+jOVr4cgYk6sincew+Fe4+BUHr5WL0/kbPRM0MA1aSYmFN4cNzDOHz4iNl9oSEhmDP7cwwY0M/ivhUFBAhpaWmY+OiT+Hv1PxbvHzHiZnz68UyZFtFWnC0gYMYfh7F4a5zZ9pXThiHA29UufSIiIiIiIiKqixgQQLWlIPY40ua8A31acpltXDv2hO+Dz1g9CENERDVDzKLXp1w2pv+PMc7+F9kAYNDb7kGUKmgim8iZ/6YSACq/ANRl2gtxsqRA3vYN0GemWbezSg3Xjj1k1gDXNl2gsNHEUaK6Rs+AAKppWq0Wa9asw7+b/5OlAnx8fNClS2fcfNON5Q7Uf/7FHOzctQt+vr745OMZ5T7Gjp27sHr1PzLrgEg3ExUVheuvuwYdOrS3+e/jbAEBoz79FycTMkptaxzkicXPlC7BQERERERERLUvNjZOftcVoqIbo1HDhqW2WcO0P9UcBgRQbSrMSEXal+9BG3O4zDaqkIZo8OiLUIdG1GrfiIhIpMDXQXcutmj2/xEUnDpWbiBXVYhSMS5NjKn/ZQYAkZLfxc1pz2f+od0ya0D+gZ2AvtCq/ZU+DeDea7AMDlCH8f8i1S96BgQQ1d+AgMxcLa55czUMhtLbR3SPwLTbO9irW0RERERERFTk5Vdexxez5sjbr7/2Cp54fGKpbdYw7U81hwEBZI/Bkcxfv0bOuuXl1or2fXAS3Dr1rtW+ERHVN/rsLGhjj6Egpij9f9wJGArybfoYquBwOetfzP53adoaqtBG9bI8jD4zHbnbNyB36xrozptnQK6IJqqFDAxw694fSg/bZZgmclT6OhIQoLZ3B4ic0f4zKWbBAEKnKH97dIeIiIiIiIiIiKygUKnhc/fD0DRuhvRFXwDaArM2ohZ12uzp8Bx+F7xuua9G60YTEdUXIv1/4eUEaE8dM5YAEOn/48/a9kHUamgaN4emSSvj7P8mraHy8bPtY9RRSm9feA4bIRft2VMya0Dujo0wZGdWan8RrCGWjMVz4da5N9z7DIVLq478H0lkZwqDeHclcgDOlCHg87+OYuGm02bbf39uMMIasL4cERERERERkTWYIYDsSXs2Bqlz3oE+ObHMNi7tusJv7BQoPTkbkojIGgatVg48m1L/a08fhT7Dynr2FVB4+chZ/zL9v1g3bgaFxoVPlBXPUf7BHcjdshb5h3cDer1V507ZINBYUqD3UKhDWGaLnIu+jmQIYEAAOQxnCggYN+s/HDpX+kNLqJ87lk0dYrc+EREREREREdVVDAgge9NnpSNt7gcoOLa/zDaqoDD4TZwGTcOoWu0bEVFdez+VA/8xR1FwWqT/PwnotDZ9DFVYRKkAAFEOQCFG7KjaCtNTkLdtA3K2rkFhwjmr9xfPiSwp0LUflO6cPEl1n54BAUT1MyAgt0CHoa+vRqG+dPKN6zs1xOt3d7Jbv4iIiIiIiIjqKgYEkCMwFBYi6/cFyF69pMw2ChdX+Ix+Cu7d+9dq34iIHDb9/6XzKIg5KlP/F5w6isJLF2z7IBoXaKKaw6VpG2iatYZLdEsovXxs+xhk8bkVwRy5W9cgb+cmGHKyrTpL4v+la5c+MmuAS4v2UCiVPMtUJ+nrSECA2t4dIHI2h86mmQUDCJ2i/e3SHyIiIiIiIrJOSkoK9u0/gJTkFGRlZ8Pb2xtBgYHo3LkTvL2ZDpyovlKoVPC+40GoI5shY8EnMBTkm7UR29LnvQ/tmZPwvm2M3IeIqL4Q74HaMzEoOHWkKAPAsUrXnq8spU8D48C/zADQBpqIaCjUGps+BlVMZFxwiW4hF587H0Levu3I3bIGBUf3imiBSr1W8ratl4sqIBhuvYfCvfcQqANDefqJagBLBpDDcJYMAXPXnMC8tSfNtv88aSCignnhiIiIiIiIyFFnOf2+bDk+++wL7D9wUP58NZVKhV49e+Dpp5/A0CGD7dLP+ooZAsjRaC/EIW32dBReLvs6lkurjvAb/yyUXr612jciotpSmJ5aPPNfrLVnTwGFOts9gEIBdXjj4tT/IhBAFRDC9P8OrDA1Cbnb1svggMLEeKv3F9kC3PsMhWuXvlC6utVIH4nqY4YABgSQw3CWgIBH527D7tPJpbY18HTBXy8O4wcVIiIiIiIiB5STk4OHH3kUK//6u9L7PPjAaLz/3nQZJEA1jwEB5Ij02VlI+/pDFBzaXWYbZUAwGkx4AZrIZrXaNyIiWzPo9dAlnL0SABBzFIVJF236GApXN2iiW0LTtJWxBECTllC6O/YgG5VTUuDUUeRuXYu8Xf/CkJdr1alSuLrDrWtfuPcZBk2zNhxbIYelZ0AAUf0LCNDq9Bj6+t/I1+lLbR/cLhTvjuxqt34RERERERFR2R4c9zCWLVsub/v6+uL220bITABhYWHw9PRAZmYWzp0/jy1bt+H335chNzdPtn3s0Ql4841XeWprAQMCyFEZ9IXIWv4jslf+XHYjjQt8Rz4mUyETEdUV+vw8aGOPQ3vqmLEEwOnjMORaVye+IsoGgXBpJgb+W8GlWWuoG0az1IqTvpby9241lhQ4fsDq/VVBYXAvKimg8g+qkT4SVRUDAojqYUDAgTMpGD9nq9n2STe1wT19o+3SJyIiIiIiIirbqlWrcd+oMfL2nf+7HR9+8B68vcsu95aUlIQJjz6Bdes2QKlUYu0/f6Fjxw48xTWMAQHk6PL2bUX6Nx+VOwPSY/BN8L5zHBQqda32jYiosqneC2KOQnv6qFzrzp8G9KUnvlWLQgl1RLQx9X9RCQAO7tY/uqRLyNu2TmYOKEy6ZN3OCoUsxyNKCrh16g2Fi2tNdZOo0hgQQFQPAwIWbDyFL1YdM9/+RD+0DGe9OCIiIiIiIkfzv7vulYP71wwbip9+XFipdKQFBQW4fvjN2Lf/AEaNvA+ffjKjVvpanzEggOoC3cVzSJ31NgovXSizjaZZW/g9PBUq3wa12jciopIMhYXQXYgzpv4vKgGgT7ls05OkcPMonvmvadIamugWULq584kg42tQr4c25jBytqxB/u7/YCjIt/r15da9v7GkQHRLlhQgu9GzZABR/QsImPTtDmw5XvqDk6erGv+8ci1UyoovKhEREREREVHtycjIQJNmraHX67F1y0a0bNGi0vtu3PQvbrv9Lvj4+CD21DFehKxhDAigukKfm4P0bz9C/r5tZbZR+vnD75EX4NKkVa32jYjq93uTNvaYMQOACAKIPQFDvnU13SuiCgwpmvnfBpqmraAOj4RCqbLpY5Bz0uflIG/3FllSQAQJWEsV2shYUqDXYKj8Amqkj0RlYUAAUT0LCCjUG3DNG6uRna8rtb1PyyB89EAPu/WLiIiIiIiILPvvvy24ecQdaN++HTau/8fq09S6TUdcSkzEzu3/oWnTJjzNNYgBAVTXZj1m//ULspZ/DxgMlhup1fC5ZwI8+l9X290jIidnMBhQmJxYNPP/iFzrLpwp+/2oKpQqaCKbGgMARAYAkf7f1992x6d6S5cYj9ytxpIC+tQk63ZWKOHStjM8+gyDa4eeUGg0NdVNojoXEMCCVUQ2EnMxwywYQOgUxQ9CREREREREjuj48ZNy3blTxyrt36lTR/y9+h8cP36CAQFEVEyhVMLrxruhadwUafM/hCEn2/zs6HTIWPQ5tHEn4XPPIxy0IKIqMxTqoDt3Ws7+lyUATh+FPi3FpmdU4eEFl6atoGnaBi5NW0MT1QwKFzebPgaRoA4Oh/eIUfC6+T4UHD8gswbk7d0KaAsqPkEGPQoO7ZaLeM269xgoSwqoI5symxfVewwIILKRfbGWP2R1jmZAABERERERkSNKS0+T65CQkCrtHxwcVHScdJv2i4icg2u7bgh4YSbSZk+HLv6MxTa5m/+WdbxFCQFVA6Y5JqKK6bOzoD19TM7+lwEAsScqN1hqBVVIQ1nWRNPMWAJA/CyCnYhqi3i9ubbuJBd9bjbydv4rswaI135lGHKykLPhT7mowxvLwAC3noOg8vGr8b4TOSIGBBDZyN4484AAV7USrRvyHwwREREREZEjysrKkmtPz6qld/T29pbrzMxMm/aLiJxrpqP/1A+QseBT5O3ebLGNNvY4kqc/Db+Hn4dL87a13kcicvD0/4kJRan/j0F76gh0Ceds+yBqNTSNm8uBf03TVjIDgNLb17aPQVQNSndPeAy4Xi66i+eMJQW2rat0JgwRlJf563xkLvkWru27wb3PUBm0p1CzpADVHwwIILLRBzNLGQLaRTaARs3ISSIiIiIiIkek1RrLvilE0ccqMO1XUKC1ab+IyLko3dzhO/45aKKaI3PJdzKl8dX0GWlImfkivO96CB6DbmRqY6J6yqDVQns2BlqR/v/0URkEoM80ZjSyFTHYr2naGi5NWssMAJrIZixbQnWGOjQC3reNgdcto1BwdC9yt6xF3v5tshRPhfSFyN+/XS4KLx+49xwE997DoImIro2uE9kVAwKIbODM5WykZpunZWK5ACIiIiIiIiIiEgFEntfeDnVEE6TNfR+GbAuZRfSFyPzpS2jjTsJ35KNQuLjyxBE5OX1mujHt/6mjxvWZk5Ub2LSCOiwCmuLZ/22gCg5j0BHVeQqVSs7yF4s+OxN5OzchZ8sa6M7EVGp/Q1YGctb+IRfxv1mUFHDvMQBKL2bHIOfEgAAiG9hnoVyA0CnKn+eXiIiIiIjIwa1a9TfiE+Kt3m/b1u010h8icl6iFnLAtI+QNmc6dOdOW2yTt22dTG/cYMI0qAKCa72PRFQzDHo9Ci9dMKb/lxkAjsmfbUrjAk10C5n2X5YAaNISSk9jiSMiZyVe4yK7jli0F84gd+sa5G3bUOnsGuL/cebPXyHz16/h2rEH3HsPhWvbrjLogMhZMCCAyAb2WigXoFIq0C7Sj+eXiIiIiIjIwW3dtl0uRES1QR0YgoDn3kf697Pk4L8lurOnkPT20/B7eCpcW3XkE0NUBxkK8qCNiynKAHAEBaePW84OUg1KX39j+n+xNGstZzorVBz2ofpL07AxNP8bJ8sK5B/ag9wta5B/YIfMwlOhQh3y92yRi9KnAdx7DZbBAerwyNroOlGN4n8GohrKENC6oS/cXfgnRkRERERE5Ki8vb0RHBxU7eN4enjYpD9EVH+IcgC+DzwNTeNmyPxlvsWBCjFwmPrxK/C+fQw8rrmNKb6JbECfm4PCpIsw5OVC4eYOVWAolO62+T9emJ5iTP0fYywBoD17qnKDkJWlUEAtBjtNs/+btpZZRERJEiK66s9FpYZbxx5yEaU5cndslMEBuvOxlTpV+oxUZK9eIhdNVAu49xkKt24DoPT04qmmOklhMBgM9u4EkeAfGCbXKUkJdeqEJKTm4Nb315ttv39AEzw+vLVd+kRERERERETkjNcM4mJjoOTABzmZghOHkPbVe+WmNnbr1h8+o5+E0tWtVvtG5AzEEIg27gRyNqxE3q5/AZ32yp1qDdy694fHwBvkoF9lB9cN+kLo4s8aAwBkBoCjKEy6ZNN+K1zdoIluaQwAaNYamuhWNgteIKqvtOdOy8CA3O0brM/YId4vOveWWQNcWneEQsmSAgToDQYRrwVvL0+HPh0MCCCHUVcDAv7aex6vLd5vtn3G6G7o1zrELn0iIiIiIiIiciYMCCBnV5iajLQv34E29niZbdQNo+A3cRrUQcZraERUMX1eDtLnzzCmDK+Aa4ce8B03GUo380F3fV4utLEnjKn/Tx2D9vQxGPJybPoUKP2DZOp/UwkA8TfPGuZENcOg0yL/wE5jSYHDuwG93qr9lX4BcO81RGYOUIc05NNUj+kZEEBUPwICpi85gGU7z5XaJqKBVr98LXzcNXbrFxEREREREZGzYEAA1QcGrRYZP32J3M1/l9lG4eEJv3FT4NquW632jaiuBgOkzHwRujMxld5H3bgZ/J95G4acbOPM/5ijKDh91Jhm3MoBw3IplVA3amKc+d/EmAFA1SDQdscnokorTE9F3vb1xpICCaXHeipDBPHIkgJd+zOLRz2kZ0AAUf0ICLhr5gacuZxdalvzMB8serK/3fpERERERERE5EwYEED1Sc6/fyPjpzmATme5gUIBr1tGwvP6O6FQKmu7e0R1pkxA2qy3KpUZwIzGBdAW2LQ/CndPaJq0hEvTNtA0bSXLEyjd3G36GERU/fcN3ZmTyNmyBnk7N8nAIKtoXODWpQ/c+wyDS4v2/B9dT+jrSECA2t4dIKrLkjPzzYIBhM5R/nbpDxERERERERER1W0e/a+DumFjWUJAn5Zi3sBgQNayRdCeiYHvA5M4G5HIAm3ciaoFA8idqx8MoAoMhaaZMfW/mD2sDovk4CCRg1MoFDJYxzeqBXzufAh5+7Yjd+saFBzZBxgqkSFEW4C87RvkogwINpYU6D0U6qDQ2ug+UbkUBhHyQuQA6mKGgLUHEzDthz1m26ff1wVD27OeGxEREREREZEtMEMA1dcUxmlfvQttzJEy26hCG6HBxGlQh0bUat+IHF3avA/kDN9aoVJDE9lUDvybAgBUvg1q57GJqMYVpiYjd9s65G5di8JLF6zeX9OiHTz6DINr5z7MDOKE9HUkQwADAshh1MWAgBnLD2Pxljiz7SunDUWAt5td+kRERERERETkbBgQQPWVQadF5i9fI2fDijLbKNzc4fvgM3Dr1KtW+0Zkb/q8HBQmJkCXGC/XhYnx0F1OgO7SBRgy02vscRWe3nBp0qooA0AbaBo3g8LFtcYej4gcg5hfrT19DLlb1iJv1yYY8nKt2l/h6g63rn1lSQFNszYyIwHVfXoGBBA5f0DA/Z/+ixMJGaW2RQZ64pfJg+zWJyIiIiIiIiJnw4AAqu/ErMT072eVm8rc88a74XXTfUxLTk5Fn5uDwsvx0F1KMK6LB/8ToM9Mq5U+qEIaFs/8d2nWGqqQRhzII6rnDAV5yNuzVf5/Lji23+r9VUFhspyAe+/BUPkH10gfqXboGRBA5NwBAZm5Wlzz5mpRtq2UEd0jMO32DvbqFhEREREREZHTYUAAEaA9E4PUOdOhT7lc5ulwbdcNvmMnQ+npxVNGdYY+N7vUTH/d5dof9LfE67bR8Oh3LZRevnbrAxE5vsLkRGNJgS1rUZh00bqdFQq4tOoI9z5D4dapN7ON1EF6BgQQOXdAwOZjlzD5u11m21+9syNu6NLILn0iIiIiIiIickYMCCAy0memI23u+yg4fqDcWYd+E1+EpmFjnjZyGPqcrKLB/qLU/kUp/gsvi0H/mkvvXx0BL30KTUS0vbtBRHWEQa+HNuawsaTAnv9gyM+zan+FmwfcuveHe+9h0DRpyUwkdYSeAQFEzh0Q8MWqY1iw8ZTZ9qXPDUZ4Aw+79ImIiIiIiIjIGTEggOgKQ2EhMpd+h5x/lpZ5WkQ9c58xT8G9W3+eOqrlQf8rg/1y8P+ScW3IKl121eFpXBD8wUIo3Xmdl4isp8/LlUEBuVvWQHvysNX7q0IbGUsK9BoMlV8AnwIHpq8jAQFqe3eAqK7aG5tsti3E1w1hfu526Q8RERERERERETk/hUoFn/+NhaZxM2Qs+BSGgnyzNmJb+tz3oTtzCl633i/3IbIFfXaWMbW/SOt/6Up6f7HNkJ1p15MsZteqgsOhDgmHLv4sdBfiqnwst279GAxARFWmdHOHR59hchFBUblb1yJ367pyy/6UVHjxPLKWfoes3xfCpW1nGRzg1rEnFBoXPitUJQwIIKqCvIJCHDlvnsqqc7Q/07gQEREREREREVGNc+8+AOqwCKTNnl5mzeLs1b9Be+4U/B6awjroVGn67MwrKf2LBvtFan+HGPR394QqOAzq4HDjOkisw6EODoPCy6f42mxB7HGkvDulyo/jMfBGG/aaiOozdVAYvG8ZBa+b7kPB8YMya0De3i2AtqDinQ16FBzaLZcMDy+49xgogwPUjZtxLIqsojAYDAbrdiGqGXWpZMCuU0l4bN52s+3P39Yet/WItEufiIiIiIiIiJwVSwYQlT94mzb/QxQc3lNmG2VAMBpMmAZNZFOeSjK+brIySqX0Lzn4b8jJsutZUnh4Ggf8g8KKB/uLB/09rwz6l0cMe6TNegv5B3ZY/fiuHXrA79GXONhGRDVGn5uNvF2bjSUFTh+zen91eGO49xkKt56DoPJpUCN9JOcqGcCAAHIYdSkgYN6aE5i79qTZ9p8mDUB0sLdd+kRERERERETkrBgQQFQ+g74QWX/8gOy/FpfdSOMC31GPwb3XEJ7OekAMiBuyM4pn+sv15Su37T/o71U8y18O9ovB/xDjWunlY5PH0OflIGXmi9Cdian0PmLWrf8zb0Pp5mGTPhARVUR38byxpMC2ddCnpVh3wpRKuLbrBvc+w+DavhsUag1PeC3TMyCAyHkDAh6btw27TiWX2ubn6YJVLw5j5CgRERERERGRjTEggKhy8vZuRfo3H8GQn1tmG48hN8P7f2OhULGarFMM+ouZ/nKwXwz0l07xb8jJtmv/FJ7eJWb6l0jzHxwOpWftTKoSQQHp82dUKlOAyAzgO24ygwGIyG7BfQVH9hlLCuzfBuh0Vu0vyqa49xgkgwM0EdE11k8qjQEBRE4aEKDV6TH0jb+Rr9WX2j6obSjeG9XVbv0iIiIiIiIiclYMCCCqPF3COaTOfhuFly6U2UbTvC38Hp7KNMN1atC/9GC/7lLRoH+ugwz6i4H+oHCoQsKgCjKm96+tQf/KnENt3EnkbPwTeTv/BXTaK3dqXODerT/cB94ATVRzTvYiIocpB5S3c5PMHCDev6yljmgiSwq49xgIpZdvjfSRjBgQQOSkAQEHz6TioTlbzLZPuqkN7unLqCsiIiIiIiIiW2NAAJF19Lk5SP9mJvL3by+zjdIvAH4TpsElugVPrwMMWOsz02U6/5KD/aZ0/4a8HLv2T8w6LZnSX6b4F6n+g8RMfy/Utb+NwqRLMOTnQOHqAVVgCJTuLA9ARI5Le+EMcreuQd62DdBnplm3s0oN1w7djSUF2naFQqWqqW7WW3qWDCByzoCAhRtP4fNVx8y2f/d4P7RqyEgrIiIiIiIiIltjQACR9Qx6PbL/Woys5T+IEWfLjdRq+Nw7AR79ruMprpVB/7Qrs/yLBvt1l8U6we6D/kpv36LU/qbB/isp/pUedWvQn4jIGRkKdcg/tEeWFJBlUPSFVu2v9PGDW8/B8OgzDOrwyBrrZ32jZ0AAkXMGBDzz7U78dzyx1DYPVzXWvHItVEqF3fpFRERERERE5KwYEEBUdfkHdyFt/oflppZ3738dfO5+BAqNhqe6uoP+GWkovBwP3aUEuZaD/mLwX6T3z8u1/6C/GOQvMdgv10GhHPQnIqpDRFaZ3B0bZUkB3bnTVu8vSqSIrAFu3QbUuUwvjkbPgAAi5wsIKNQbcO2bq5GVpyu1vXeLIHz8YA+79YuIiIiIiIjImTEggKh6xIz0tNnToYs/U2YbTXRL+E14ASq/AJ7uCgf9U0vP9BcBAHLGfwIM+fYe9PeTA/1XBvuLZvyLmf7unnbtGxER2Z723GnkblmL3O3rYcjOtG5ntQZunXrJ4ACX1h2hULKkgLUYEEDkhAEBJ+LTcf9nm822P3pdS4wZ1MwufSIiIiIiIiJydgwIIKo+fV4uMhZ8grzd/5WbTtjvkefh0qxtvT7lxYP+l0wp/U0D/vHGmf75eXbtn3ieZGp/meK/ZJr/cCjdPezaNyIisg+DTov8Aztl1oD8Q7sAvd6q/ZV+AXDvNQTufYZCHdKwxvrpbPTMEEDkfAEBi7fEYsbyI2bbv3qkNzpG+dulT0RERERERETOjgEBRLYb6M5ZvRSZS78DDGUMFChV8L5rPDwG3QCFQuHcg/7pKaUG+02D/3Kmf0G+Xfun9GlQYpZ/GNQhxrWc6e/GQX8iIipbYXoq8nZsQO6WNdDFn7X6VGmatoZ776Fw69afgWYVYEAAkRMGBLzw/W6sO3Sx1DZXtRJrXr0WLmqmUiEiIiIiIiKqCQwIILKt/CN7kTbvg3JTC7v1HgLf+x6FwsW1zp5+g14PfXqqMbX/ZeNAv/F2gmMM+vv6lxrsl4P/cqZ/KAf9iYjIJsFvujMnjSUFdm6EISfbugNoXODWpQ/cew+DS8v2UCiVfFauwoAAIicLCBBvnMOnr0FqVkGp7V2a+GP2+N526xcRERERERGRs2NAAJHt6ZIuIW3OdOjOnS6zjTqyGRpMeAGqgODibfrcHBQmXYQhLxcKN3eoAkPtOnvQOOifciWlf4lBf7GGtvS1vNqm9Csa9C8a7FcHiXV40aC/u137RkRE9YdBW4C8/dtl1oCCI/vKzhRUBqV/ENx7D5HBAeqg0BrrZ12jZ8kAIucKCDhzOQt3zdxotn3ckOZ4+JoWdukTEREREREROacdO3fhm2++w549e5GWno6goCD069cHEx4ej6ioxnY7/rBrhiPmVNmDh0LLli3w91/LYUsMCCCqGYaCPKQv+gJ52zeU2Ubh5QPfh56Vg9c5G1Yib9e/gE57pYFaA7fu/eEx8AZoolrUSJkBOeiflmxM6X/pymC/HPy/nOAYg/7B4VDLlP7hUItZ/kWp/pWubnbtGxER0dUKU5ORu32dzBxQeOmC1SdI06KdsaRAl76VDm5ztIBCW2FAAJGTBQT8vuMs3ll60Gz7Z+N6okezQLv0iYiIiIiIiJzPhzM+wjvvfiAz1V3N09MDc7+cjeuvv9Yux+/Zqx9Oxpwq9/itWrXEls1lDy5WBQMCiGqOeC/IWb8cmb/MB/TWzRa8mmuHHvAdN7lK6e6Ng/5JxTP95Vqm9o+H7vJFBxj0D7iS0r948F+k9+egPxER1d3PANrTx2XWgLxdm+RgvTUUrm5w69pPBgdomrc1CwqUx487YbeAwtqgZ4YAIucKCHht8T78tbd0pJRKqcDaV6+Fu4vabv0iIiIiIiIi57Fk6TI8NH6CvH3dtddgypRJaNSwIY4cPYpXX3sThw4dhru7G9avW40WzZvX+vFNAQFvvfkaRt53j8XHUCpV8Pb2gi0xIICo5hWcOIi0r96HPjOtWsdRN24G/2fethgUUDzof0kM9scXz/IvHvQvOVBgB8oGgcWz/GV6/+I0/6FQuHCmPxEROXfWoLy924wlBY4fEKP5Vu0vZvy79xkqywqo/IOhz8tB+vwZyD+wo0YDCu1Nz4AAIucKCLj1vXVISCsdHdU2wg9fP9rXbn0iIiIiIiIi56HVatGlWy9cuBCPfn374Pelv0CpVBbfn5aWhr79hyAhIQE3DL8OixZ+W+vHNwUEzPjgXTz44BjUFgYEENWOwtQkpM15R87mqw6XVh3hcd0d0F++aBz0N6X4d5RB/+KB/nCoQsQs//CiQX9Xu/aNiIjIERQmJyJ3W1FJgaSL1u2sUEDTvB30KYkoTLpkk4BCR6avIwEBnNZMVAkJqTlmwQBC52h/nj8iIiKq9y5dSkRiYiIiIhrBz8/PYc9HUlISEhMvo7CwEI2jGsPH29thz11dOadEZFub/t0sB+uFF55/ttRgvSDeDx579BG89PJr+Hv1GiQnJyMgIMBhjk9EdZ+qQSD8p7yDjJ++RO7m1VU+TsGx/XKxC4Xiykz/EFNq/6IAgEAO+hMREVVEFRAMrxvvgecNd0N78jByt65F3u7NMOTnVXzyRJmAE+bltyuiOxMjMwr4PfpSnS0f4MhKf/MjIov2xaVY3N45igEBREREzkAMFB88eEguqampZbY7fuKEbFNQYN/6pY5m3vyvMXDwNVi9eg0c0fnz5zH8xlvQolV79BswRPZ165ZtcORz5+jnlIhqxvr1G4sH5nv27GGxzQ3Dr5drEdy0YeO/DnV8InIOCo0LfO9/AprolnBYYtDfP0hmInAfcD28/zcWfhNfROCrXyDks18R/M7Xcpah78jH4Hnt7XDr1Aua8MbMAEBERGTVv1sFXFq0g++YpxD0/gL4jHkKmhbtauwcivIC2riTfI5qADMEEFXCvjjzgQERoNSBAQFEREQWGfSFyNm/E+lr/kDeicPQ5+ZA6e4BtxZt4TvsFnh07A6FUuUwZ++XX5fgxZdelbeHDh2MX37+wWK7+0aOQWxsHHbt2IImTaJhbwkJF2UwQ2RkBHx9fe3Wj5CQELRr1xYNGjSAI3r8iUnYvn0nPD09EBkZCZVKBR8f+2cHqAvnjohq19Fjx+S6bZvWZrP3TaKiGsPb2xuZmZk4VtTeHsf//oefMO/rb3H58mV4eHigefNmuGbYUNx37z3wcvB0mURUMfH5XXvutEMM+sv0/kFhV9L8i3VgiAxcICIiotqhdHOHR59hctFdTkDu1nUyc4A+5bJNHydn459wiW5h02MSAwKIKmVfbLLZtqYh3vBx1/AMEhERXaUg/hwSPnoF2vizpbbrc7KQs2+7XDThkQib9AZcwiMc7vytXbse//77H/r37wtHN2v2l/hi1hzM/Wo27rj9Vrv146FxD8rFEYmMDyJFdmBgALZv/dfhBt4d+dwRUe0zpfMPDw8rt524//jxTMQnXLTb8ffs3Vfip2ScPXtO/g/99LNZ+Obrr9C9W1er+kZEjkXWC9Zpa/6BFEqo/AOvpPSXg//hUAeHQSXS+2t47Y2IiMjRiHI83reMhNdN96Lg+EHkbl2DvD1bAG31M2rm7fwX+rsfkROLyHaYIYCoAilZ+Yi7nG22vXM0ywUQERFZCgY4//qT0GdllHtyRLDA+TeeQqNXP4FLmOMEBTRt0gSnTp/Ga6+/iTX//MWaZU7g3Lnzct2xYweHCwYgIrpadrbxu6enZ/kz7D09jBfHsrKyav344eHhuOWWm9CnT29ERkTIbAJnzp7FH3+swNx5XyM+Ph533T0S69asQnR0VKX75h9YfpCCycXL6ZU+JhFVQ8Jlm9WaNYg0m36BgH8IEBACQ4BYhxp/bhAEvVoDi6EHqebX44iIiMjBBDQGbhoHDLsX+O8vKDf8Xr3j6bS4eOIkENYYdUVYsP2ydlYWAwKIKrAvLsXi9s7RATx3REREV5UJEJkBKgoGMNFnpiNh5iuIfG+ew5QPGDx4IEJCgrFl6zYs/f0P3H7bCKuPodfrceHCBWTn5CA0JETWab7ahfh4pCSnICoqCt7eXqX2PXz4iLzdtGkTmYLZRKvV4tix43IQR5QrOHLkKJKTjVmMzp8/j4MHDxW3bdKkiUyPX1JOTg7i4xNkiuhGjRrCxcVyilVT3xpHNYaPt7esIX3+/AX5+CKNtFpt/hXi0qVEJCYmIiKikcXfV8jMzEJ8Qjy8vLzQMDy8zPNXlccvizgnpvTY+Xn5xefI3d0dzZo1tUn/dDqd7J9KpUTDhg3NUnCLDAWJly8jLCxMtq/KuTM5cfKk/D1atGgOV1dXi21ESQsxgBcdHV3plN3id7h48SK0Wp18bWgqmIlnMBjkecjNyZXtxfksT1Vfe+LvQQwspqWly9/56v0yMjJw8dIluGhc5PkTpSCInKlWZ7n3F73XGPT6Wj/+kt9+Nts/ODhIZgQYfv21uO2Ou5Geno63p7+HeXNnV6l/ROQAXN1schj9vU8DLToCVnyGIyIiojrIzQNo2g6obkCAUJBnix5RCfwkRlSBfbGWAwI6RXGGGREROY/LC79A/plT1TpGYWaGWZmAioj2Z6c9ApWXT7Ue27VxUwTd/xhs4dVXX8J119+Et6e/i5tvuqHCwVGTtLQ0TH/nffzy6xI5ECKIAZMuXTrj9VdfkjMpTcQsyhdfehWvv/YKnnh8YvH2Xbv34PrhN8vbH3/0IUbfP7L4vg0bN+Hue0bh/lH34ZOPZ+CGm26VA6LC62+8LReTlSt+R69ePeXtmJhTeOXVN7B23Xo5qC54eLhjxC0347VXX0ZQUGCp32PGjI/x7XcL8eP3C5Bw8SLef3+GHHQVfHx8MGXyJDz+2IRS+8yb/zVmzPwEc2Z9hrvu+l/x9osXL8n7xDkxzdQ3DRw9PH4cnn7qCbMB9Ko8flmD3AMHX1P88+b/thT/3KljB6xb+3e1+yeySXz08adITjZ+XhQzYT/7ZKZ8rsXg/eTJU/Hflq3yPhHIMGb0KLwz/c1SQQ1lnTtL5s37BvPmf4MP338XY8eOMbs/Kysbg4ZcK193B/fvrvAcxcWdwVtvv4s/lq+Q50sQv2+vnj3w1FOPy1rgV7/G333/Q/zyyxIZ6CCIx+rRoxuee3YyBg8aWKp9dV57sXFx+OSTz3EpMVHet3f3djRuHClvi+O99/4M7N69RwYnCGKG8n333Y2Xpr1gFgxDVJeYAsFyc3MrDLQRRBBTbR+/vGAC8f537z13YcHC7/H36tXyb7+y/0dTkhIqlUEgNMgXygoCGoio+vTeLkhUa6pXNkDjgtCevZnyl4iIqJ7Q5gfBvAC39YJCg6EJLn/ShKPQF12XcHQMCCCqQoaAiABPBHjbJlKaiIjIEYhggLyj++3y2NpzsZZThNqJmOF40003YMWKlXJwcvxDYyvcJykpCdcPvwWnY2PlgKqYDe7l6YGEhIty0HLEbXfih++/Kx5gFZkIhPUbNpQKCFi/fqNci2Os37CxVECA6b5BRYOubdq0kgOuSUnJcna0r++V9GSmVNDHjh+X/TIFDog0zwUF+XKfH39aLDMhrFm9EgEB5pmPvpo3Xz6mm5ubLKUgBmbFcV559XWEBAfhzjvvqPC8rP5nDWZ+9Km8HRDgD39/f1y+nITExMtyIFrMjn/v3SuBDLZ8fDFg1a5dWzmLXQzciwFj04CyKTtAdfo3e85X2PTvZjnALfonZreL2fn33Hs/fv31J7kWgSHiucnPz5fHnP/1tzJo4NGJj6AqRJCCOMb8b761GBDwyy+/IjMzE489OqFU5glLRJ9G3PY/GQghzpXop5urK86dvyBfF2IwsGRAgDgXw2+8RQYRCGLQPSw0TGZV2L59J2bO/KRUQEB1XnuzZn+Jfzf/JzMCNG/eTGZDUGuMX11FQMTU51+UgQBenp4IDQ1FTm6uzHDw5ZfzsGfPPixf9luZWQiIHF1IcDBOnoyR/z/KY7o/ODjYoY4v9OvbRwYEZGfnyL/NiAjHKQ1ERJUn6va6deuPvG3rqnza3Lr1YzAAERFRPaIKDAVsEFCoCgyxZbdIfLbjWSAqW1aeFicSzNMed47252kjIiJyYi+/+IKcxf3BhzNlKvmKPDt1mgwGePCB0Th0YA8OH9yD7ds241TMUXw08wM54Prscy8Uz2Zu1bKlHCDdtm1HqVmaGzZuRFhoqAwY2LjxX5ky/cp9m2SgwKCB/eXPK1csw9133Slvv/Lyi9i0YU3x0r59O7ldzFAXA7Jdu3bB7p1bcejAbpw4dgir/louB4DPnDmLN96cbvF32rBhE95841WcjTuJnTv+w6mTR4qDI+bO/6ZS5zEsLBRvv/W63Pfk8cPYvvVfeXvZ0l/lLPyvv/kO5y9cqJHHF+njxbmYNcs44N+/X5/i8/PVl7Oq3T+RceCD99/B2bgY2b+jh/ehV68eyMrOxi0j7kCH9u2wf99O7N+7E8eOHMDMGe/L/b74Yg6qSgQyDBs6BEePHsOWoswDJX397QL5ez88vuIglr1798lgADHgvn/vDtlP8Zq9cO40/lr5B665Zlip9pOnPCeDAZo3a4qlSxbj3JlT2LF9s1yv/HNZcZBLcftqvPZEMMC0F57DuTMx8jkRz5ko4yACYKa9+IrMLCCzCJw+Lvsgjr1n1zYM6N8PO3fuwqJFP1p9bokcRevWreTaVO6krMF6kbFDaNWqhUMdX1CVyIJSWFi1kgZE5Bg8Bt1Qvf0H3mizvhAREVHdCSisDgYU1gwGBBCVY39cKixl+2BAABERkXMTg6SjRt4rZzN//kX59Y9TUlKwfPmfcpBz3LgHkZKaiiNHjsrlxImT6Nqls0zBfvbsObnNZNCgAcjLy5MzpYWMzEzs3r0XgwYPlDOtxWDMnr37igdnjh07LlPdN2hQubJFYiB767btcHd3wzdffyVnppv06N4Nsz7/RN5eunRZcbr4kkbed6+caW5Kby9SPr/+2styfejQ4Ur1QcwwnzjhYdlnMfNezBoX+/r5+WL49dehsLAQW7cYf/+aePya7J8o3TBu7APFJQVEhoZJTz0pb6vVKsyfNweNGjYsbv/AmPvRJDpalkEwzZqvikceeUiu583/ttT2rVu34fDhIzK7RWVm4/oUZZRo364dGjVqVLxdBK/07NEdLzz/bPE2kd3gr1Wr5Uz93379CQMH9C/VXry+n5n0lM1ee+J3EKUhrk4zvuj7H2V7cd4jIiNw/PgJ+Tclfm+RGWF8USDEqtWrK/z9iRxVv359iv/u9u8/YLGNyG5i+vvr16+vQx1fEJlxBJGpIzSUM3uI6jJNVAu4duhRpX3Ffpqo5jbvExERETk2BhQ6JpYMILKyXIDQKYoZAoiIiJzd1Oem4Jdff8Os2XMw9sExCAmxnDZ5/4GDcia/mG3dr//gco8pBoPbtm0jbw8ZPAg//PCTTIs/dMhg/PvvZjnYOWTQQLQparN+/QZ069pFlg8Qrp6FXR4xi1zo2LFDqYFpk759+8DfvwFSUlJlsEKTJtGl7h/Q33wQSKTvF7PqRfuCgoIK07KLNiIlvxjIjY+Pt9jmUuJli9tt8fgVqU7/RErsqzWKMA6st2rVymIqfDGILTJJiNeBj49PlfosXjctW7bAnyv/wsWLl4oH2+Z//Z1cT3hkfKWO07pVS1x37TVYsvR3ZGdny+CI9h3aoV3bNnB3dy/V9uChQzK7Ra9ePUsFD9TUa0/8jpbs22csa/LOux/IpSzivBDVVeL/gQhSSk1NxYyPPsGCb+eXul8Eks2aZcw00qd3L4t/Y/Y8/vETJ7BgwSJ5u3//vvJ9m4jqLhEY5DtuMlJmvgjdmZhK76du3EzuJ/YnIiKi+hlQmH9gh9X7MqCw5jAggMjKgIBgXzeENSh9kZSIiKiuc21srKleHQXnTkOflWn1fkovb7hENLF7/68mAgAmTHgYM2Z8jPc/mIEZH75nsZ2YmWyaIS6yBJTH08Oj+LZI/S9ml69bv0H+LAIDxEVTkTlADCaHhYXJ+56d8oy8TyhZo70iplIEgRYGpk3E44hB2ZJlC0y8vb0t7iNS0gslyxmUZeKjT2Lp78uKjydqV7u6ucrfMzk5BQkJCdCVUVfOFo9fk/3z8vKy0DdjtgBvC/eVvL+6KbQfGT8Oz0yZiu8WLMLU5ybLmb4r/lyJLl06y9n9lSF+x+8XfYtff10i933/wxnyOCLIQgwYigwB7dq1lW1zcnLkuoGfX6289kTZjPL+1kTZAtdyBhlLZiQgqms8PDzw7JRJsjzGihUrZbmZ556dLEtlnD4di+een4aTMafk/4+XX55m8Rj9BgzB+fMX5N+yyFZiy+O/9fY7yM7JwU03DEfTpk3lfuJ9Wbx//LF8hQzWEaVTxHvJtOefq7HzRES1R+nmAf9n3kb6/BmVurAvLuSLYACxHxEREdU/DCh0TAwIICpDXkEhjpw31k0sqXOUPyOciYjI6QTd/1i1j5G9dxsSPnzR6v1CJr4Az0494YiefPwxfPvtAixc9INMLW9JcFCQXItgAFHrvLL8/f3RsUN77N23H/EJCTILgCgJYJpZLgIDfvnlN6Snp2Pjpk3w8vRE9+7dKn1802BszKnTFu/XarUyq4FsGxgIWxO/kxhsFzPBFy38VqaVL0kMGn3w4UybP66z9K88d931P7z59rtyFu7kZ57CgoWLZLaDsl6jZREDfuJYYhEuXUrExo2b8PKrr+OWW/+H//5dLzMyBAcbs2OcOHnSrq+9oKK/teeem4I7br+10vsR1TWPPPwQDh0+IrPIzP/6W7mImfZi9r7pb/e9d9+WJTjKCp4RpUlE9g9bH1+UsPnxp8X48st58mcRDODiokFurnFfU4DVrC8+QefOnWxyPojI/sTgvt+jL0EbdxI5G/9E3s5/gZJBkxoXuHfrD/eBN8gyAcwMQEREVL8xoNDxGKeoEJGZQ+dSoSs0mG3vFM1yAURERJZ4dOwOTXikVSdHtPfoUPlB7trm7e2Fyc88LVP5v/n2OxbbiAEPkf5d1DFf9seKMo+VlWU+MGMqAfDttwsRGxtXqiSAKB0gHvfzWXOQlJQs06xfXVPd1dWYMt/SoE/Hjh1lDfdjx47j77//Mbv/i1lz5OCPmE1dVjmE6hCDRqbzc/Vge0Zmpqwfb0+O3r/yiBm+o+8fKUsPiNecyBQQHh6OEbfcVOljZGfnyDIAJYnXgQgOuPmmG5GWlibLWAidO3WUGTCOHDmKJWWcl5Iz/WvqtTdwYH+5/uyzL2T/y/vdiOoyMZD2+acfYe6Xs9CzZ3c52178zYjAMFHqY8XypRg39gG7HP/ll6ZhxgfvyjIj4n1HHEsEA4hjdGjfTgYpbduyCTfeMLwaZ4CIHJH4e3eJbgG/ByYh+MNFCHjpU/g/+65cB3+wEL4PPC3vZzAAERERlQwo9H9+Btx6DwHUpa9pyYDC3kPl/aIdswvVLGYIICrDvrhUi9s7RTEggIiIyBKFUoWwSW/g/OtPQp+VUeFJUnr7IuyZN+R+jmzsg2Pw5VfzsHz5nxZrIbu6umLK5El45dXX8fAjj+Lvv1fj+uuvlSn/xQxNMRN67dp1MgWzGCQpSZQAEDXsZ82eY1Y7XWQIEBdUZ8/+0ti2RLCASUREhFwvWPg9IiMjEOBv/JzSpEkTeHp6YMzo+zHny7l4YOx4PPH4o7LufX5BPlatWo1vv1so2z7+6ATUhKjGkXLmqCh38OZb02XqavH7iEHi2XPmIjYurkYe11n6V5Fx4x6QA+vPTZ0ma4G/9spLUKsr//Xuzz9X4p33PpAz7du2bYtGjRpCW1CAXbv2YPHiX2UbUWdcEAN9k55+Eq+9/ibGPzwR//yzBtdff53MHnDhQjw2bNiIC/Hx+HXxj7J9Tb32Rt8/Sv4tHjh4CP0HDpEDlm3atIanpyfi4xNw9Ogx/PbbUjz55GMyYIKorrvjjtvkYgq6cXevXOm6fzetg0Gvh/rqC242OH5oaAgefHCMXEzlW0QwgQhUIqL6Q+nuAWVEtL27QURERHUkoFAs+rsfQWHSJRjyc6Bw9YAqMER+pqDawYAAojLsi0022+bn6YLoYMs1YYmIiAhwCY9Ao1c/RcJHr0Abf7bczAAiGMAlzDig7cjEYOiLL0zFwxMeK06nfLXHH5uAlJRkfPLpF/jp51/kcrX27duZbevRo7uckSnqLV9dEkCUDhAlBfbtP1AcPHC14ddfh1defQN79uzF7XfcXbx95Yrf0atXT7zy8jSZ5n3dug34cMZHcinpgTH3Fw/q2Jro/2OPTsCnn32Bjz7+TC4mDRuG4/HHJuKTTz+vkcd2hv5VpFHDhrjxxuFYtmy5HIAfPdq6AXBPL0+cPXtOBqRYIl5bQ4ZcCVB54vGJiE+Ix1dfzcfPi3+VS0nDhg0p9XNNvPbE7/nLzz9g1OgHcfJkDF5+5fUy2nladVyiuqCywQCCj7d3jR6/JFFegMEARERERERU4XcHBhTaFQMCiCzQ6vQ4cNY8Q0CnqAZMfUZERFSJoIDI9+Yh58AupP+zDHknDkOflyNTf7m1aAvfa0bIMgGOlBlA1Dxv164twsPDLN4vZlAu/f0PnDtvrHvuUpSqv6RXXn5Rplv/+edfsf/AAWSkZ8A/wB8RjRph2NAhZgOmgigBIPbZsXMXevboblYSQDyurrBQzvxv3ryZ2f7BwUFY9ddyzJ07H0ePHUNOTq5MA28aEBUZDRb/9D2Wr1iJFStW4szZs3LwRhzrzjtux4AB/cyOKQbDxbnw8bE8oNSyRQt5fHEck5CQELmPaUa5yWuvvoTevXril1+X4Oy5c/Dy8kSf3r3w0LgHsW79RrmPqS58dR6/PJ4eHvJ4kZHm5Sxs3T83Vzd5n0iFb0l0VJS8371Epomyzl1Z20sSqf1FQMC999wNPz8/WEOk8963Z7ssAbB//0Gcv3BBntfIiEa47bYRGDigf6nPveL2u9Pfwp3/u0NmEBAlMrQ6HSIjImQ2izv/d3vpc1EDrz1B7P/vxrX4/fc/sHbdepw5e864b3g42rRphdtvu7XM809EREREREREVB8pDFcXjiSyE/9A4wX4lKQEuz8HB8+m4qHZW8y2P31jG9zbjynRiIiIiMj+7r1vNP5e/Q+2bd2EFs2b27s7RES1cs0gLjYGyhIBS0RERERERPaiNxggvp54ezl2tkJmCCCyYF9sisXz0jnaWJeXiIiIiMgeRBr+zMwsOUNeBAOImfwMBiAiIiIiIiIiorIwIIDIgn1x5gEBHq5qNA/z4fkiIiIiIru5//4HcTLmlLytVqvx8kvT+GwQEdVB2fk6JKTmIqegEB4uKoQ1cIenKy/TERERERGR7fGbBtFVCvUGiwEBHRs3gErJtIREREREZD8tWjSHu7s7IiMjMHHCw+jSpROfDiKiOkJU7TwWn4Flu+Ox4UgitIX64vs0KiUGtw3GLV3C0SrcBwqWRSAiqhEMyCIiovqIAQFEVzl1KRNZeTqz89KJ5QKIiIiIyM4WLvjG3l0gIqIqyMnXYfqyI9h6Mtni/SI4YPWBi3Lp3TwA00a0kZkKiYio+hiQRURE9R2/WRBdZV+s5S/nnaP8ea6IiIiIiIiIyOpggCnf78PxhMxKtRdBA6L9hyM7MSiAiKiaGJBFREQEKHkSiErbF5dqdkpc1Eq0buTLU0VEREREREREVs1KFZkBKhsMYCLai/3E/kREVL2ArLKys5QVkCX2IyIiciYMCCAqQXzR3hubYnZO2kX4wUWt4rkiIiIiIiIioko7Fp9R6YGoq4n9jsdbF0hARERGDMgiIiK6ggEBRCWcS8pGSla+2TnpFM1yAURERERERERknWW746t1yn7ffZ6nnIioChiQRUREdIW6xG2iem9vnHl2AKFzdEC9PzdEREREREREVHnZ+TpsOJJYrVP2z8FL+O94EnzcNfByU8vF200DT7lWl9rmVepnsdbIEohERM5AV6iX76uZeTpkFS3iZ9Nt46JFVtG26mZY+XrjaTxxXQsE+7jCVcPMsUREVLcxIICohH0WygWolApZMoCIiIiIiIiIqLISUnOhLdRX+4TlFBTKBenW7ysCAkoGDoggAS9LwQSuani5lw4s8HBRQaFQVLv/RERCod5w1QD+lcF7Obgv1iUG/E0/m+7P0xbW6oncHZuKB+Zsl7f9PDQI9nFDsK+rXAf5uCLE100GC4ifG3i5QMn3SyIicmAMCKjjzl+4gM2b/8Ply8nw9fVB1y6d0bZtm2odc+XKVThy9GiF7SY9/SRUKpXTZwhoFe4LD1f+qRARERERERFR5clBfDsr0OmRnFUgF2spFSjKRHAlYECsZTCByFhQdNuUreDqzAVqFbMTEDkTvcGAnJID+uJ2bulBe9NtMZifWTTgLwf283QO8Z5YVWk5WrmcuGg564BaqZBBAiWDBkrfduX1ZSIisiuOctZRGRkZePa5F/Drb0thMBhK3de7V0988fkniIpqXKVjL/tjOX75dUmF7R5/bKJTBQRcTMuV0ftX6xTtb5f+EBEREREREVHdJWbY12V6A5CZq5NLVbhpVGaZCCpb6sBNo2R2AiIbE9eQxaD81en25cC9hRn5Vw/4i2CA0lehyUSnNyAhLU8uZRHvcaaMAnLtWzpoINDbBSolA6mIyHmJ/ztiDE78LxKfk8MauMOTk3FrDQMC6qD8/Hzcfe8obN++U345GjRoANq2aSOzBaxatRpbt23HzSNuxz9/r0RoaEiVH6d9+3a49pqhZd6vVqudvlyA0JkBAURERERERERkJXGRU6NS2qRsQF0k0nuL5XJmvtX7itm2XuVkH7g6mKDkbXFhWZR/JHLGAX3xN3X1bPwrM/JLz9DPyjcO9JcMABCBPmQfpufhdGK2xfvF21aAlwgUMGUacDMLIBDvgSzlQkR17X/XsfgMLNsdjw1HEkt9Lhafkwe3DcYtXcLRKtyH7281zLlGdOuJOV/OLQ4G+OrLWbjj9luL7zt48BBuuuV2XLgQj5defg3z5s6u8uN07NABL057HvXFPgvlAoQOjRvUel+IiIiIiIiIqG4TA9OD2gTjn4MXq3yMJsGeaB/hVzRTV3tlwK9o1q4oCeCss21NKbqrwtNVJTMNVKrUgbtGPlemYANXTd3O7FAbOMOv6oMi4m8286oZ+lcG+EsP4JdMt28a6C/kiH6FZU7E37i7iwqxidl1KqOBeGpFAJVYDiOjzMwrImAgxMfNrERBiK/IMuAKFzWzDBCRYxCZZaYvO4KtJ5Mt3i+CA1YfuCiX3s0DMG1EG5ZXqUEMCKhjCgsLMWv2l/K2CAQoGQxgmtU/9bnJMhhg6e/L8Oor0xAREWGn3tYtey0EBDQL9Yavh4td+kNEREQkHD58BHFnzqB7t24IDg5yuserioKCAuw/cBDJScko1BeiT+9eaNDA/kGcZZ27unBOiYioZozoGl6tgIDJN7RCq4Y+Zd5foCuUKf1LzhSW6b+LtpkGHrPyjMEExbOIiwYjnVV2fqFcLlVhXzFbrWQmAsulDSyXOvBwVUGpcM7sBJzhZyQG9E1/P6ZU+xbT7V89wF80uK8trEtD1LVL/OWYBvRNGUJMt68sRYE+JTKCmP4GRRBAydnz7/5xtFrvv12iGsigrsSMPCRm5CMx3bi+nJFnt+dRZIg4m5Qjl7I08HQpUZKgdNCAWPw8NU77PkVEjhUMMOX7fTiekFmp9iJoQLT/cGQnBgXUEAYE1DHbt+/A5ctJ8vaokfdZbDPyvnvw6mtvyuCBFX/+hYkTHq7lXtY9KVn5iEvMMtveKcrfLv0hIiKi2hUbG4cjR4+iUcOG6Nixg8U2e/bsQ8LFBKhVagwbNgQqVe3MHvtuwSLMm/8Nfvx+Aa677hqnezxr7dy1Gw888BASLl65uLdyxe/o1asn7K2sc+fo55SIiGqOSH8qZjyVNTOqPGK/luHe5bZxUasQ4C0WV6uPL2Yal5yhXHJw09LPJbdlOvFMZTFbLSW7QC5VmqFcYrCyolIHV/8sghEckTPN8BN9tTh4X2IAv+T9pkAa06C+s2blsBVRE7rUAL6r8W/Ay+Lgfult4jVjy4Hq6gZkjRvUxGJAlt5gQFq2tihQIA+J6flmQQOpVXj/sBXx2GIpaxBOvM+IQIGgq4IGRIYBU9YBEVxBRFSdIELxuaGywQAmor3Y780727N8QA1wzE9mVKa9+/bLtVKpRPfuXS228fX1RevWrXDo0GHsK2pfFWnpaVj6+x84f/4CXFw0iGjUCL169YC/v/MNku8vo1xA52jn+12JiIhqg7hAvPVEIpZsO4sDZ1LkxWZxcbRDY3/c3isSvVsEO1Rt11V/r8aLL72Ke++5C198/onZ/QsWfo/JU6ZCrVZj7lezai0YwB7atm2DG4Zf55Az2cWXyokTn5DBANHRUWjZogWUSgUa+Ns/O4CjnzsiIrIPMVtVDI5aM0NKaBnmLferyVrR4rOYj7tGLlWrZa4vlX2gVF1zs/IGRT8XZS7ILSiEMxIxEuL3FEtVuGmUxvIForRB0WCpt/uVWdHitqm8QXGpg6KSCFfPjnbWGX6FevG6ExkgrmS/kNkwcq9KwV9025gVo2igP18nX7dUNpGSvqwBe3Hb86pAlpIBMKJUh0qpdPqALBG04O/lIhfxGGVlb7ksAgTkUjJo4ErggL1eiyIo5kJqrlzKIt5XRFkCU3aBoBJBAyKAwN/L1aG+zxORYzkWn1Gl915B7Hc8PrPcDFlUNQwIqGNOnTot16GhoXB3dy+znbhAKgICYmJOVfmxVqxYKZeSXFxccM/dd+KNN16Fj3f5Uep1yb64VIvbmSGAiIjIemcuZ+G5RbvNsu+IC6P/HU+US1SwF94f1RWNg7wc/hR/8unneP2Nt+Hl5YVFC77BgAH94MzGjB4lF0d0MiYGp2Nj0bJlC2zetM7hAjMc+dwREZH9iEFRMTha3gzrkhx9hrUgBp7FALRYxECRtXRilrappEFxeYPKlToQi5ih64zEAGGetgDJWdbPLhaDc1cP4F6djeDqbaZSB15ulgdya2KGnwgcFkEGJWfol56RrzWfwZ9/5TXgrMEktuKqVpql2zdlqrh6hr4puKTkz2oHzVJR1wKyRPaWhv4ecrFE/G2J17Mpo4BcZ5oyDBgDCJKz8mWQkT2IAJvM3CzEXDLPqGsKigj0dpEZBkJKlSQQwQMicMBVvp5qMqiNiOxDvH/lF5XPKQ7MK5FRR6zXH6lK0aYrlu25wICAGuC43yzIovT0DLn2r2AWVAM/P7nOyLDuA3vJgf+uXTojKjoKgQEBSExMxKZNm+VsLDFDbvuOnfjrz2XwK3qcyvAPDKtUuxOn41Hbth03Tx8V4uOKlKQUpBgrNBAREVElJKTl4Y0/TiArv/wLdSJYYNys//Dyzc0R5udm93N7Odn4GSs9M6fUZ5HPPv0Y3y9aKD/zfPzJ5wht1KTWP6ukZWTL9YWLyXb5nORIdu4+LNeNo5rg1JnqfcGsTXwO674WTcLt3QUiquPE4L4YHBUznsRFzvWHE+UsTRMXtRKD2wTjli4N5axUZx9EEYOOvh4ucqnKheicgsJSF6JLBguYBpRNM/VLzhAXi7iI7YzEQHt6jlYu1U31bhpAFrPxt8dYzqpZERH8MmnhXjlwWHLGvggGcM5wDtvQqERgx5UMESUH900ZIsxn71+ZrS/eS8jxA7LEe7wpQ0uzUO8yA6dEcFCpDAPpebiUkY/LRZkGxN+UPYigLGP2g3wcQnqZ7ymmkgQySKBkiQJfNwR6uzpsmRQiZ2fKtmMazC8ZhGepZJSpjekzlrawZv+Ti8/Jj1/bXP5fI9vh2axj8vLy5NpFU346Nzc344X1nNyyU/+U5YEx9+P996bL0gMl6XQ6zPzoU7z73gc4fvwEXpj2MmbP+gx1nfgSeSbZ/Dy1DPW0S3+IiIjqKr3egI//ia0wGMBEXKAV7d+5o5VM++5ICgsL8c70t7Bi+R8yM9Mnn32Bxo2jymyfnJyMuNjTyC8oQHBwMJo0aSpLPF3t6JEjSEy8hE6du8jPWklJl3H69Gk5071Vq9bw9Kza54+qPn5aWipOnTqF7Kws9OnbF2q1BidPnkT8hfNo174DAgICzI6Rm5uL8+fO4XLSZZk1oVmz5vDwsDzz5erHS01NRczJkzDAgBYtWsDPr3Kp/rVaLbb8txknThw3/r5JSdi4Yb283cDfHx06dLRJ/8RxT50+JYNjW7VqBTc391KfhU+eOIHUtFQ0ahSByMhIs+NVdO5K2r59G/Jyc9GzV69Sj1PSrp07kJ2djW7de1T6tXHhwnlcvHhRjJYgLCwcYeHh5Q4qpaelyddgfn4ewhs2QqNGjSy+dkzi4mJxMSFBls+Iio5GYKDl8giVea2V/Hs7feqUfM5cXV3RrGkz+FoReExEVFeI92OR/lQs4iLnxbQ85BTo4OGiRqifGy96WnEexQVisYSUvnRVKaIGvMVSBxbLH2jlTNmSs9SddTBbXB8Tixjgs5WD5ywPFDozkalBzLr3LCPdfskMDZYG9101jpUByxnU1YAsETglUvSLBRGW24hMK6I0waX0vKISBVcyDIi12KazU5oB8X4SdzlbLpaIsyzKLpjKEhjXbgj2vhI44OuhcZjng8iRGEs3FVr4HFM6MPLKQH/pQX7x9+nIxHu0+JzcNMTxs4rWJQwIqGPEBTKhQKutVOCAe1FggDV69+5lcbu46Pfcs8/g7Llz+OGHn/Drb0sx/e030KBB5S7kpiQlVCqDQG3PvtlyPFFcLzUzqEMEZwIREVG9MXP5YZxMMM6Sr6r0nALEpxk/g1SWaP/GipgqzQ4rqXmYD565uW2V9w8KMNYm8/X2QOOGAXho/AT8uXIVWrRojt9+/QkNwy1/Pjl+4gSef+FlbNy4qdT2yMgIvP3W67jxhuGltr83/Q0s/X2ZPOa3X3+Jn3/+BXq9vjig8+mnnsCzUyaVuujh52McCG4YGmD22aSqj7/kt5/x/YL5+OHHn+VAt3A65qjMhDDvy88xb/43+PH7BejdvX3xvkeOHMX7H87E33//g/z8/FKfTx944H68/urLciDd0uMtW/orfvvle3zzzQI5uG/6bPn4YxPwyssvojIBD1Ofm1L88+7du+QiDBzQH/9bsrha/Vu6ZDEWfjsPP/z4U/HzITJyzfr8U1x77TD8s2Ytnp70LBISrnyeHTHiZnw5+/NSxyzr3Fl6Dr+avQNff/MdZs54XwbkXu38hQt46snHERHRCLt2bCl3kF7YvHkLXnr5VRw4eKjU9mZNm2Lq1Cm44/ZbzV470158BRs2bJIXE0yaNmmCl19+AbfcfFOp9uvWb8ALL7yEk1eVJBsyZBA+mvE+IiIirH6ticed8+VcfPTxp0hKujJjS/yut464Be+/9zb8/f3L/b2JiOoqMRDIi5z2IQb/TPW/qzILP7egKPtAUc16ceG9+HZRyQMZWFB8+8rF+JqeUUfVJ+KUi2fkm2beWxjc93IvPUPfNLjvplFyANMBOWtAlgyOClIjKsizzJn8qaYsA0WBA4mmDANFQQNpVcwqUl3i3VBkQBDL0fiy369lRoGicgTGQIHSJQoYREN1lRj0Llk6R87MF58bLJRPunqmvliLzyTOTLxHk23Vzf909Zivr/FitZhdVZ60dGMEro+P5ZRD1XH/qPtkQICYybN7z14MGzoEddneWMupzzpH8+IjERHVHyIYYE8Z/xNr2qky6hLaQ2ZWFu66eyT+3fwfunTpjMU/LSpzQFIMQA+/cQQyMzPl4HHLFi3g7uGO2Ng4uYweMw4LvptvNigvvPzK63L/JtHRiIiMkDOnz5+/IDMxiUHTaS88V2Ffq/v4hw8fkY/fpGm0zD6lUpX/1WDtug34448V8rHatm2DBg38kJBwUfbjyy/nIT8vXw5uW/LKq69j/4GDaN6sKRpFNMKZuLM4HRsryzC0bNkCd991Z7mP7eLiihuGX4fLScnYuXMXGjYMR8cOxgH3tm3bVrt/4nwcOnQYrVq1RGhoCI4dPY6Lly5h7EMP44vPP5UBIn5+vujfry+ysrKwb/8BLFu2HN27dcWjEx9BVTzy8EP45tsFmP/1txYDAr79doH8vC3aVRQMkJSUhPtGjkZWdracjd++XVuoNWqcOWM8z4sW/VAqIODAgYO46ebbZHuNRoNmzZrK3/vc2fOy/eLFv5YKCBABEfeNHCP7I47frm0beR6OHjuOdes24Prht2Dd2r8REhJs1WttyrPPy3MgtG7dCmFhocjKysahQ4ewZOnviImJwd+rVhQHRRMRETnC7G9jenYNwvyqX3P36lIHV26blzpw9Nl8jkKE1ZoN4JeYoV+cYv/q+4vauLuoOKDv5OpTQJYo2RHg7SqX1g0tt8nXGjODmMoQmMoSmEoUiCwD9iq1IjK6nE/JlUtZRBaB4qABU0mCEkEDIvhLnAciWxMBNzn5hUUBgUWD+WXN1L8qLb/4DJCndc4SRrYiArbItnhG65imTZvKtbi4KWY+lXVxLC42Tq7FxT1baxhunMkvpKWmoa7bF2c++CHqGoU1sJy6lYiIiJzXihUr5VpkBvh9yS/w8io7TfuTTz0j07m/9+7bckBXDKwWH+fPlRj/8KN46eXXLA7Ii/JLc7+chTvuuE3+bJop/eJLr+LjTz7DmDGjysxKYIvHP3kyBosWfIMbbri+kmcGaN++LX7+cRGGDRtS6iKpGBS+8677sHDRD3IWv6VB4ZMxMfhl8Q8YOmRw8e/75lvTZUDAokU/VhgQ4O3thUULv8WatetkwMaA/v3wxeef2Kx/4rPz8mW/oW/fPsXZtu65935s+nczHhw7HqPvH4l3pr8Jd3fj58PflvyO8Q9PxNx5X1c5IKB582Zydv3ateuxbdt29OrVs/i+goIC2V8fHx/cd+89FR5rx45dcnBfBCws/vn7Ut8RRHDIf1u2Fv8szv0TTz0j2w8aNAAfz/xQZpQwOXXqNHbv3lP8s8iYMPX5F2UwwO233YqPP/qw+O/ixMmTGDXqQcScOoV33n1f3lfZ19qmTZtlMEC7dm3xzfyv0LRpk+L70tPTMfHRJ7Hq79X48afFFgMmiIiI6hrx+cRNo5KLqJ1dnXq/V6cINqv3e1WpA3FbDFzUFZ6uqqvS6WuumpFfOt1+8Ux+VzU8XFUc/COygphhHxHgIRdLxPeHjFwtLhVlFCiZYeBSUdBASlaB3cqppOdo5XLyouWJBmqlAkE+rnIxZhUonWFABBHUpQwRYvA5ITVXBol5uKjkGEZd6r+jKdCJ/6slZ+OXHrQ3/Q81lQ0q+f9WPBdOPknfbkR2EJG9hWyL7xR1TKeOHYovzO3atbv4omVJGZmZOHzkqLzdoYOxvS0lXLxUfNvXrwrF2hyIqLNy5HyaxewArE9ERERU/zRuHCln6otBzF9++RUPPjjGYrtjx49jz959cnZ7ZESEnCUtLpSYUq8rFUoZmClmRosB2ejoKLOMS6ZgAEF87pg44WGZvl3Mxl65chXGPzS2zH5W9/HHjX3AqmAAYdDAAXKdmZklHz81JRVanTG9pJit/9eqeDmQbOm4IvW9KRjA9PtOfmaSDAgQqettoVr9e+rxUp+rRfmGsWPHyICAsNBQvP/e9FKlAcRs+1defQPnzp2XJRBKBmNYQ8z+FwEB87/+rlRAgMh0cPlyEh57dIIMhqhIaGho0TrELGBYPPcln3/xmjh48BCCggKx8Ltv4OlZ+sKfGJgvOTi/f/8BxMWdQUhwMD75eEap9i2aN8dHM9/HzSPuwPIVK/HRzA/MPkOX9Vr78aef5Xr49dchJuaU/JsTTK/hPn16y4CADRs3MSCAiIhIZidQwtdDLJpq1Rq+Ut7gymxGS6UOkrPykZBqXTkwS8RM7CBvVwuz8TVmg/vebmJAXy0zMRCRYxCf70WJP7G0CPMuM/V5UqYIFDCVJbhSksC0zV5ZTnR6AxLS8uQCGLMqX028B5mCBEJk8MCVoIEQXzcEeLlArSo/a1tNEu/hx+IzsGx3PDYcSZTn20SjUmJw22Dc0iUcrcJ96t2Yhkibn1Mivb6plE/poLmrBvNLpOUXWSio7PI5MuDOrExO6WC8UuV0irbNXHkc/xy8WOVTO6hNMANdagADAuqYXr16yDSoKSmpsg6npYCAn35aLGfwCDfdaD4jrLpEuQBBpC7t0rkT6rLD59Kgs1C/jeUCiIiI6qc+vXth6NAhmDDxcUx+9nnoCgstDswfPny0eKb/vSNHl3vMy0lJZgPyAwb0t9h2wIB+MiBADJCWp7qP37v3lcHnyhJp6ac+/5LMPiAGwS22Sb5SB76krl27mG0TA8sNGjSQKeJtoTr9E+UhyhpkFzPYSwYDmIj09gkJCUhKSpa3q0IESYhMAX8sX4G3E19HcHCQ3D7/m2+hUqnw8Piyg0JK978T7vzf7fjl1yVyYH3w4IFo3749unXtjEaNGpVqe/ToMbkeOKC/WTCAJaaB+u7du1psLwbuPTzcZUkzcS5EoEFlXmumAOYPPpxZ7uMnXU6qsI9ERERUPjFA5O4i0uGrEWysRlohMahyx0f/lRp4qsoMv4/u78yL+kROTgxKh/m5y6UsYiDWVIZAliYoUaLAmHUg326ZTMT7XWyiWLLLHBwN8CrKMlBUliCkqESBKfOAj7u6RgbjxWD39GVHsPWk5e+y4j169YGLcundPADTRrSRgVV1hamcTnGw2tUZb65OvV88U7+onE6+zm7ZKRydyEjkbQq8Kwq6K1k2x9vdGJBXanvRbZF9ojqv5xFdw6sVEDCiSxk1Tqha6s47A0lqtVrOJHrn3Q/w08+/yNk2JdPAipSo4j7hpptuQFRUY7MzJy44njhxEp6ennImWklHxAVCgwFt2rQ2209kJfj889n4bsEi+bOoKxoQEFCnn5m9ZdRK7hRluVYwERGRs2oeVskrg+WIuZgpUwlay8ddg2ahlmca1Gb/TW6/bQTUapVMuS9Spet0OrPPTCKlvBAR0UjWay+Pr69538oqReDl5VWcMr481X38QCs/w4kv6SJV/779B+RseDFILgZ+3VzdIL4jxpw6LT9fFup0Fvf3KEq1fzWxr2lGeHVUt3/ubuap6Exfft3cLaepM92vN1T9Irk4xiPjH8KU557HgoWLMGXyJDmDf/v2nRgx4mZERFxJ5V+RL+d8gfvuu0dmlxCZJmbPmStfJ507dcRbb76G3r17yXYFRcESpvIHFTG1N702Lf0O4ntFTk4u8gvyK/1ay8s1voZF2YKyXh+CyIJBREREtU8MEogZepzhR0S2YBxo9EKTYK8yZ3qL0gPGQIErGQaK1xn5VbreYAsiLfxlkQEhMx9HLmRYbOOmUZYqR2AKFAgpCiAQP7uoVVY9rhjsnvL9PhxPyKxUexE0INp/OLJTrQYFGEvaXJmNXzxTX87C15rN1C8udVM0U19kcSBzIluOd9FgvmkAv2R2HbOZ+lfN5LdnVguRrUIEqJQVyFIesV/L8OpdIyTLGBBQBz3+2ESsWrUae/ftx5gHHsK11wxD27atceFCvBzsFxfjRErP6W+9bnF/UfN0+fI/5Qykqy9u//ffFnnhu1nTpmjbro2sserr44vExESZrvPMmbOyXZPoaLz7zluo6/bHmQcEiNRr0WV8MCEiInJWz9xc/qByZWw+dgmTv9tl9X6v3dUJfVuZ13W3JxH4qJ6vxtiHHsGLL70KrVaHJ594tPh+04zw4OBgWdveWseOncCwoUPMtx8/Xmp2elmq+/jWEinmxWC7+Iz4x7LfZGr6kp6Z/JwccLcXR+9fee6++068Nf1dfPvdIkx6+knMm/+N3H715/TKELP+xSKILAlbtm7Do48+iXvuG40d2zbLz/YNG4YXn7PKEPuUzCxwtcTEy7K8gQhctibQRLyGY06dkiUFSgY4ExERkePgDD8iqs3BTzFoLpa2sFymOLegEJdNmQVKBQuYbudXK6tJdeRp9TibnCOXsvh5aoyZBa4KHDBmG3CFn6cLlEWB5yLoXWQGqGwwgIloL/Z78872lZ7hLR5LnFsxQG+aqV88aF9W6v0SM/XFvmSZp6uqRFkczVUz9a/M1r8yuH9luwgyqaslIES/RbYKawJahJZh3nK/uvp7OzoGBNRBYjbP4p+/x6RnnsWKP/+StTXFYiJmAc2e/ZlZetDKaNumtayxuv/AQXmB7moiXeqdd96BN157WaZ4rct0hXocOJNqMTsA33CIiIis17tFMKKCvRCXmFXpfUT7Xi2MadIdjcjEtODb+Rjz4EN47fU3UViokwO2Qq+ePeDj4yNr0v/402Lce89dFo8hgikbN4402z57zlcYNfIe+Pn5FW87d+4cvl/0o7w9oH/fcvtW3ce3linVfqvWLc0G22Nj47DsjxWwJ0fvX3lEGv77R92Hzz6fJTOA/frbElnCoEf3bpU+xsWLl+Dn5wu3EpkORKYEERzQo2d3LFu2XL5WxGtaHFe8dkQAhcj8NWb0KLPjJSRcLA466dmjuzyu+H7w+7LluHXEzaUuHL3+5tvytjhuycevyDXXDMO/m//DW2+/i759epf6WzAR5STy8nIRGFi6DAERERHVDs7wIyJH4u6iQmSgp1wsEd9P0nK0pcoSXErPk+UITEEDKdnlZ+OrSWnZWrmUNUCqUYmgCGNGAVFyZccpy9mNKyJmZS/ZeR4NPF1KpdrPyjUO5JeeqW9c26tcg6MTz0nJVPpXZuqXTrFvNltfzOx3VUGltN8sfXsTWSpEtorySl6UVBdLXtQ1PLN1lEjVv+C7r2V92c2b/5O1YcWFPXHxsHu3rhXOeGvRvJnFtJ+iBuj6dasRn5CAPXv2youBKSmpMq1t0yZN0LNn9zofCGBy7EI68rTm0Wudo1kugIiIqKoR/e+P6orxc7YgPafiVH4i+v2DUV3lfo7q2muHYdHCb3D/6LF48613ZPmAZ6c8Aw8PD7w4barMrPTY40/hl19/kzP+Q0JCkJ6WjrPnzuHv1f/IVPTr1v5tdty0tFT07T8E48aOQWREBE7GnMLceV8jKzsbvXr1KE7vXpbqPr61WrdqJWvar1ixEo8/OQn9+/WRF1sOHjyMhYt+gF5v3xkBjt6/iox/6EHMmv0lnpv6AnJz86zODrB8xZ94e/p7uPGG69GqVSuZBUCUC9i6bTv+KAqGaNSoYfFr5/mpUzDtxVdkgPGyP5Zj6JDBCA0Jwbnz5/HPP2vh798ACxcYMxWI7xgPjXsQn38xGw+Nn4D16zegZ88eyM7OllnHNv+3RQbTTp78tFV9fvCB0ViwYBGOHz+Brt37yKCWFi2ay/IBF+LjZemEv1b9jc8/+wQjbrnJqmMTERGRbXCGHxHVtfcsMQgulpbGxGhmCnR6JGVelWGgKIDgUtE2S2MGtUFbaEB8aq5cqmvWPzE26VNdJ642mVLulxy09yw5I79Eqn1vd42c0W+aqS8CMzh5tOrE4L7IVnE8PhPL9lzA+sOJpbJ4iPM7uE0wbunSUJYJ4LmuWQwIqOOaNWsqF2vccfutFbYJDwtD+I1hcGZ7LZQLEDpFW1dTl4iIiK5oHOSFuRP64LlFu8vNFCAyA4hggMggxy/TIwZLf/j+O4wcNQbvvPuBLB8w7YXnMP6hscjLy8f0d96TNdvFcrVbR9xi8ZhvvP4q3n3vAzk7uiQxIDr3q9mV6ld1Ht9aYrb4c88+g3ff+xA//PCTXExkAEOvnvjo489s8ljO2L+KiMxeYva+GGAPDw+3egBcZEXQagtktoirKZVKPDPpSXTo0L5424RHxiMjIxMffDjT4mtHBACU9NKLzyM+PgFLlv4uAyzEUjITwfS338DgQQOtzoyw5LefMG78ROzcuUsGRFxNBDAHBfKzORERkT1xhh8RORMxABnewF0ulojAcjFjXgYIyECB0hkGxFoEFLDsfe1xVSuvmolfNAu/aODemIa/9Gx904C++B9mKsNA9iEG+Vs19JHL49c2x8W0POQU6ODhokaon5sMwKDawTNN9dZ+CwEB4h9E81Bvu/SHiIjImYICfnhqALaduIzftp3BgTMpyCkohIeLCh0a++OOXo1lmQBHygwQHRWFG4ZfV2rQtKRBAwfg5x+/x5wvv8KRI0ewefMW9OvXB088PhF33/U/OctazEbPzMpEUGAgIiIicN11w9CiefMyyzRt3rQeP/z4k6zNLuqv9+jRHffcfadZ2vW2bdvIvgUHm5dWsPbxO3fuhPz8PDTwLzvjU1mPJzIjDB0yRD7W+fMX4Ovrg379+srB6+UrVsp9Iq8qT1DR410zbCjy8vNRWcFBQWU+T7buXwM/P7lP186dLfZFpLkPCQ6SWRgqOnflPYcmgwb0lwEBDz80Vr4erHHzTTdi0MCB+OuvVTh0+IgcvPf29pLlIm6/7VZERkaY7SMCKMRr5/dlf+DYseMoLCyU7YcOHSJLUlxdNmze3Nl46KEHsWrVapw7dx5qtQqtWrXEHbffZvH4lXmtiUCIv/9ajk2bNmPDxo04d+4CVCqlzHDQtm1bDL/+WlkujYiIiOyLM/yIqD4NXopZ4mJpGmJ5AkOhXmQZKMBlESRQHDiQLzMNmIIHRCp+MhKXfooH7UvMxi8r1X7xLP6iNiKIg5yDeE7L+ruimqcwiJAnIgfgH2jMSJCSlFDjj6XXG3Dtm6vN/jH3ah6ET8aWvgBKREREZCvjHpqApb8vw8oVv6NXr548sSSJUhSDh14ny4EdObTXaUp0ERHVxDWDuNgYzvQisrPsfB1n+BERlSMn35hlwJRZQAQPXCr+2Rg4oKtDaQbcNKriWffGwf0Ss/Vlqn11qVT7xbP4xSx9FxVTwZNT0xsMEIkovL084ciYIYDqpVOXMi1G6XWO9rdLf4iIiIio/lmzdh3S0zPwyy+/4fDhIxg58l4GAxAREZHD4ww/IqKKM6tEBYnFs8wBxLTsAhkscElmGjAFDuTjbHI2ziTl2PQUiwyNpvT6pgF8L9fSs/JLzdS/aia/WsVZ+kR1HQMCqF7aF2teLkDoxIAAIiIiIqoljz/xNBITL8vbIivA81On8NwTERERERE5OVHX3t/LVS6itvrVWVju+Og/aAv1VT6+RqXAzFGdEeTjKmfru2mUnKVPVM8xIIDqpX1x5gEBohZNm0a+dukPERER1Q+VqatO9cfQoUOQmZmJqMaNMf6hB9EwPNzeXSIiIiIiIiI7Z2EZ1CYY/xy8WOVjDG4bwrEOIiqFAQFU7xgMBuy1EBDQNsIPLmqVXfpERERE9cPjj02QC5HwxWcf80QQERERERFRKSO6hlcrIGBEl4Y8o0RUCgt/UL1zLjkHyZn5Zts7RfnbpT9ERERERERERERERERCq3Af9G4eUKWTIfZrGe7NE0lEpTAggOqNQr0Bm49dwgvf77Z4f8fGTN1LRERERERERERERET2o1AoMG1EG7QMs25gX7QX+4n9iYhKYkAA1QtnLmfhvk82YfJ3uxBzMdNim49WHJHtiIiIiIiIiIiIiIiI7MXDVY0PR3aqdKYA0U60F/sREV1NYRAF1YkcgH9gmFynJCXY9LhikH/8nC1Iz9FW2NbP0wVzH+mNyCAvm/aBiIiIiIiIiKp/zSAuNgZKznojIiKiekIM4R2Pz8SyPRew/nAitIX64vtc1EoMbhOMW7o0lGUCmBmAqPbpDQaIryfeXp4OffoZEEBOHRAgygSIzABxiZWf+R8V7IUfnhoAlZJpdYiIiIiIiIgcAQMCiIiIqL7LztfhYloecgp08HBRI9TPDZ7MCEBkV/o6EhDA3CHk1LaeSLQqGEAQ7beduIy+rYJrrF9EREREREREZP8Zdxs2bMS69Rtw7vx5FBQUIDg4CL169sSNNwyHt3fFdXuzs7Mx5sFx0Ov1ePCBMbj5phuxevU/mPPV3Er14ZlJT6Ff3742+G3qvk2b/sXHn35W/HPPHj0w9bkpdu0TVd+4hx5Balpq8c9zv5yNgIDKpb+muovPu23x/dE5X8cVHb+s+5uGOFZ2Y/69E9UNDAggp7Zk29kq7ffbtjMMCCAiIiIiIiJyUhcuxOOxx5/Enr17ze5bsuR3fPDBDLz//rsYOmRwucdZv2EjduzYKW+/+87bcn0p8TJ27dpdqX6kJKdUqf/OKCk5udR582/QwK79obJ9t2Ahlv2xvPjn++69B/+743aLbfft24fLSUnFP4vAG3J+NfW8W/PacybO/v7oqM9rTb9/VXT8iu53lPPG93miuoEBAeTUDpxJqdX9iIiIiIiIiMixpaWl4a6775VZAcoiLsA//MhEfDN/LgYM6F9mO5ENQIiKaowWzZvXSH+JHM25c+dKDU4OGjjArv2h+oOvPefE55XnjYhqHgMCyOlr6lRFTkGhzftCRERERERERPb31tvvlAoGiIyMxJTJk+Dn64uFi37AP2vWyO1arRbPPf8C1q/9B+7u7mbH0el0styAcN2115T5eIsWfgc3NzeL9zVr2sQGvxERkWOZP+8rFGi1xT+zTATVRfZ+Hdv78YnIuTAggJyap6samXnWBwV4uKhqpD9EREREREREZD/JyclY+vuyUtu+nP0F/t/eXUC3cWwBGL5hx2FmZmbGhpmbNm2YGZs0nLwwMzNz0zAzMzOjw8zod2ZcKZIt2bIkY/7vHB3JWtDs7Gqt3blzJ0OG9Pp1gQL5pViJUnL7tscQhG5uD2T9ho0WU/AePHRYXr9+rV+X8iYgIEf2bBIhQgSnbsepU6dly9atcu3adV2G8K6uEjdOHEmWLKnkyZ1bMmfOJCFChLC47OvXb2Td+vVy/PgJefz4sXx3d9fLFipUUMqVLSNhw4b19rMdXX7Dxk2yefMWefT4scSIHl2KFi0iVatU9vPt9snHjx9l0+YtcvToMbnv5iafPn2SBPHjS/r06aRK5UoSPXp0H8dM/v7dXZYsXSqnT5+Rl69eScMG9XWdmGanWLtug5w4cUKePHkq375/k5gxYkiWLFmkQvmyEjduXKdvuzPrzJCe+t69+2bvL16yVHbt3mP8u9gvRaV1q5ZW1/P27VtZsnS5HDlyRF6/eSMJEySQypUrSaGCBfzsuLPG0n4MGTKkLFm6TE6cOCnv3r+XpEmSSPVqVSVHjuw2Le/TcWDvtvjnZxls2rRZNqrv66NH+vtapHBhqVatihw4cFDGjBtvnE8dS393+cv49/gJk3wce903x6Yjx15Qqm9Hzo/eqVuvgbx9985sW1T6+fkLFsq5c+clTJiwkjNndvmjVi2JEiWynuf2nTuyaNESuXjxov5OqPNUvbq1vZwLDdS+2bV7t16fm5ubfPz4SVxdw0uCBAn0d6dM6VLi6upqtkxg36+2HMf2bLetrH2+b+otderUMmXqNON7pUqWkObNmlrMeDRl2nTj36rcTZs0Fnu9ePHC5vOoo/Voz3cV+BkREIBgLXOS6LL/8mO7lgMAAEDAUzfjZ82eq2+I1axZI6CLAwAI4nbs2Kl7/huohidDMIASJkwYfdN56rQZxvdU44ylgICtWz2GC4gZM4bkyG75Brezubu7S5e/u8nSZcu9nS9lypSyY9tmL+8vWLhIBg0eqhtkPVu+4h8ZMXK0TJk0QTJmzGBxvY4sr27uN2/R0phVwWDtuvUye85cqValip9tt09UkEjf//XXDRiWqG3+Z8VSyZI5s9Uxk/fu2y+9eveVV69eGd8rX66s8fWs2XNk2PCR8v79ey/rVw07Q4YOk+bNmkiH9u0kVKhQDm+7X9SZ57TeBvfvu+mHgWr4sebs2XPSs3dfefjwodn7y5av0Jk62rZp7fTj1jue96MK9OnVu488e/ZjONF9+/bLwkWLpU3rlvJXp47eLu/TceDItvjnZ6nf4C1btTVmTDH9vs6ZN083Uns3pr13Y4rbc2zae+wFlfp25PxoC9Uoq4JvDHbv2Su9e/c1e0/t64WLlsjSxQvl+PHj8leXrjpQykCVTX0P1LkwSeLEZutv3aadrFm7zurnq8CDWDFjyrhxo6VA/vzG9wP7fvXuOHZku21l7fN9U2+1a/+py2nYlzdv3pRGDRvo3zumlixbbrbOzp7Odb5x/MRJX51HHa1H335XgZ9VyIAuAOCXquU1/3Fiq+p5rV+4AAAAwP+oGxc9evaRMeMmUO2e6mXrtu0ye/ZcWb78H7nnzTjYtrhx46Zez8xZc/TNmOfPn/t7GQDAP5w9d87s71QpU3qZJ1XKVN4uY6DOgUqJEsV170lr+g0YKHXq1pdaf9bRN70nT5nqpVefrdat3+BjI5ohE4JnU6dNl+49ellsQDG4c+eO/FbrD/1/wdnL9+zV20tjl4HqEThk2HA/2W6fzJk7T9q172g1GMDQCPP+ndeGfFN/df7brPHB0PCpjJ8wUQccWAoGMP2MceMnSp++/Zyy7X5ZZ45o1bqtl2AAg1Gjx8qVq1edetz5VvsOncwasUz3pdo/PtWpd8eBs7fFLz+rV5++XoIBTL+vQ4eNEHv517EZlOrbkfOjPVRAhmkwgGkZGzZqIh06dTYLBjBQPfH79Pmfhfef+PiZqsG2SdMWVr//gXG/+sQ/t9teajikypUqGv9W57dt23eYzaPqcu/efca/kyRJLHnz5vG386iz69GRfQoEZ2QIQLCWL3VsSRo7otx6bP0Hgmdq/rypY/lpuQAAAAB7bdmyTdq066BTDRuodKq1/6wlI4YP8dLbwzvq5ku79p1k8xaPXq4Gah2dOraXLp07+nkZAMA/PXz4yOxvS6mPo0U37+n66JHXzIMqSMDQC69USevDBSiLFy81+1sFXqme4k0aN5Kuf3f2NpjAs/37D5j93aJ5M8mfL68+Bz94+FBu3botu3bt1q9N3bp920sDXrasWaVRw/oSJmxYmT5jprFn4Js3b6Xz313ln+VLnbb8pUuXdQ9wU/ny5tE9F5X58xfKocOHnb7dPrlz964MGDjY7L2oUaNK40YNJH369LqR/tq1a7J6jfWeiwZq3uzZsskftX7XjSkhQoaUxIkT6QYp1dBtSqVDr1P7D53SesU/K2XL1h8Nr/PmL5CKFStInty5HNp2v6izenXrSqlSpWTevPlmvTlr1fpNqlf7kUUjVkzr41x/+vxZypcvJ1UrV5I7d+7KsBEjjQ2P379/l7Vr1+vfIM447uyh9uPvv9XUw4A8f/Zcxk2YqBsXDVQmBzWERLhw4Xx1HPjFtvjVZ12+ckWWLFlmtnyuXDmlXt06xiAaS72TbWXPsenbYy8o1bej50d7qG1RKdQLFy4omzZt0andDS5euqSfVXr3ChXK6+Eh1DYY7Ny1Ww9/os6VBmpkB7XNJUsWl3jx4kns2LF1lgm1bTNnzTI2DquGZ9W739BDPDDvV1vYu92O8m29qe+uaSO8el22TGmz7Emq3Aa/1qhu9/A79pxHnV2PjuxTIDgjIADBWqiQIWRY7RzSZMoBefX+R0pAa6JGCCvDa+fQywEAAACBjUq/WLd+I32TI02a1PpmoWqoUr1U5y9YpOcZO2akTetSKbOr//q7nD9/QTdI/FK0iMSLF1c3juzevVeGDB0uoUKFNN6U94syAIB/Mx1DWbE0xnA4T+99+/ZNPnz4IOHDhzcba1dR49kWLGB93HNr1DrVmL7fv3+Tnj2627yc6XAHqjytW7WQSJEimc2jxvE2DdhSli5dLl+/fjUbKmHpkkXi4uJxM179DyhctLix593Ro8d00EOmjBmdsrxKiW9KLb9wwTwJHdrj1qQapuGX4qXMGgycsd0+WbJkqVkK6EiRIsqmDWslfvz4ZvOpsatNG0ssUWMcr1i2xCzdvzJ4yDC9vw1SJE8uixfN/7HtZUpLzd/+MGvwW7R4iTEgwN5t94s6S5QooX5s2bLF7P0E8eNL7lw5bVqHOlYmT/wx9vyr169lrMlY9KYZAhw97uxRrVoVGTb0R5BIwYL59WcYjhPVMKXSUZcoXsxXx4FqxHT2tvjVZ61evcZsfYkSJZLFC+cbz5elS5WUosVKmKUm9w17jk3fHnt+cez4WX07eH60hxoGp2+fXvq1SsH+z8p/zfZLgQL5ZfSoEcZx6Ndv2CBubg+MPa2vXrsmuXL+qPcpkydKNE/DRijqe5I6VUpp3LS58T21/UFhv9rC3u12lG/rTQ2dkCN7Nn0dp+zevUcePnokcePE0X+v37jJOK8KUrQ0TJJfnkedXY+O7FMgOCMgAMFeklgRZXrz/NJlwXFvMwWozAAqGCBxrIj+Wj4AAADAVmosRHUj5dca1WTSxHHGmxxqHNAav9aSBQsXS5PGDW0aQ3flv6t0MED06NF040fKlCmM006dOi0VK1eTkaPG6p4m8ePF85MyAIB/C+spg4lpQ63B128/GhsMPGc+MWRWKVKksLEhwlT8+PGkeLFikjZtWkmUMIFuTD556rQsWLDQLE2zGqqlbt06kjiRbT3XsmbJosdHVlSQQr78hSRT5kx6nGDV0KxeZ8uaRWLFimm2nOfevKrnnmm5XVxcpGSJ4nqcXgPVK9TQiOLo8uc8DbtQqWJFY2OXoX6rVqkkY60MEWTvdvvk2LETZn//8UctL8EAhgYS04AQS5o1aWyx8UGN3e25ocR025Vff61uFhBw8uRJh7fdr+rMUYZezwbJkycz+9s0Dbijx509VM9YU+p4KJA/n+4VbXD27DmrAQHWjgO/2Ba/+iyVot6U+m6aBk+pXr3VqlaR8RMmiT3849gMWvXt2PnRHlWqVDbbn7FjxzIL8KhmMl31FE+SOLExIEB542m4AdWYq3pzq1T0V69e1Q2+Hz991Fk/Prz/YDavbwO3Amq/2sK/ttsZ6tWrawwIUL99VqxYqYNxVIYWlZHDoFDBAhb/D/rledTZ9ejIPgWCMwIC8NMEBSxqV1gOXXki/xy6LWduP5f3n7+Ja9hQkjlJdKmeN4keJoDMAAAA/Jz27Nkn5y9ckHJly+iUcmfOnJUzZ88Zo8vTpU3j4zKXLl/WjagvX76SP/74XSKb9HJR49cdPHhYHjx4oFMZpk+XTrJnz2q1PPfu35czp8/qMRqjRY8uKVMklwwZ0lud39b1q8aIWbPnSozo0aVmzRr64l/1BFc3f6LHiC6FCxWwmDrZQDVgHD58RM8fwdVV9w7PnDmTw+Xyjbdv38nuPXvk0cPHEjduHClcuJBEjBjB4ryq0frEyVNy+/ZtfSMhQYIEeixE1fvPlrpR+1iN8ZwocUJ9YymgqbS6hw4d0TftBg3sZ3aTo0jhQlKtamVZvmKlLFv+j02N8UePetxQq/X7b2bBAErWrFmkUsUKsnjJMlm5crW0btXcT8oAAP4tSpQoZn9bGoNY/a8xFTFiRLPGGZVJRd24NvSU9UydP//843cvQwGULl1KypYtLVWq1jAGIqhn9b9YpY+3xa+/1pBVa9YYe8ip/80q/bZpCm51Y71tm1bSqGED43vPnpuP5avO1Sqziyk3N/Pevup/oLOWf/HypZeACc9UmmBnb7dPPG9X6lSpxF4pPP0vtfYZlhpaVK9Oa2On27vtflVnjkqaNInZ36oBz5RqAHLWcWcPz/vC0rH54uULh48DZ2yLX33W8xfm26d+Q3tm6T1b+cexGZTq29HzozOOc89DYCRMmNDs71Cegpi+f/8xHrvqsd/l7256+BNbGIYICez71Sf+ud3OoO5b9O8/UJ489WhQX75ihQ4I2LFzlw7MMahZ81eHP8s351G/qEd79ykQ3BEQgJ+GauwvkDa2fgAAAJhatXqNzJk7X49V93fXHmbjuCpqfLuJE8aY9QwzLBMnThzp2auPrN/wI82eGo9PBQSom/wqTeykydO8XLhmypRRpk6ZIGnT/Ag2UBfiHTp2ln9WrvLSYzFrlswyadI4s/l9u341T4+efSRt2jSSIEF8adykhTx6/GNc5IgRIsiUyROkXLkyZutSF+kqffyUqdPlvacIfVWuGdOnmPXu8m25bLV163Zp2ryVDjQwUL3bx48drRtYTA0cPFRmz54rz5+b39BU6Uj/17eX1K/nMQaqpbpRwREtWrYxjlWo9n9gCAg4cuSoflZpIGPE8Do2b9myZfRNsSM2pqM0pAUNG9a816vn3rCHDx82BgQ4uwwA4N9SeWrwve+p4cBSY4LnRuItmz2yA6gggWLFfvGyfJQoka1+fpbMmSV58uS6B5zBw4c/el36RPWEXLZkkaxfv0FnKTh95qzcv3/f7HfDixcv5H/9BkjcuHGlfLmy+r3w4c0bXa9du+bjZ5lmMnB0ec+NTe88BV1YC85wdLt94jm7gxoX217qd5Qtn/HO07AVlrbdxSW8w9vuV3XmKM/1FNKbcaodPe7s8cZikJD5e56PZ1uOA7/YFr/6LFu+r557iPuGfxybwa2+vTs/2sPV1TzjSQgx/x66RnA1+1sNE2DN7DlzzRpzVbB8i+bN9HOYMGHlxo0busHXGfxzv/rEP7fbGVSWD5X5bdz4ifrvmzdv6WD/jSbDBUSNGlVKlSzh8Gf55jzqF/Vo7z4FgjsCAgAAAID/qJtOqvd7wQL59XiEt27dln37D+jGf3dxl9kzp1lcRvU6UMukSpVSwoYLa+yB3rpNe1m6bIXu+VSiRDEdKa8a/Y8eO65T5FWtWlP27tkuMWN6pMMcO26i7lmtLo6LFi2s0we/fv1GNxqcOn1GLl++ataQ7tv1Gzx58kRq/VlPIkeOLFWrVBaX8C66R47q/d28RWs5feqo2Rh+zVu00enlFdXrW2VMUL0eVe9IVa4bN2+aBQTYWy7vqGwJDRs3lYgRIsovlStJ6NCh5NDhI7ru6zVoLBvWr5acObIb51+5cpV8+fJVChcqKIkTJ5Zv37/JpYuXdLrmjp26SOLEifR4mJY+p0HDJhI5UmSpXLmizkJga9rZ1WvWeWlE8onqVZ8+fTqb5r1+46Z+Tp3acu9FlbFBUTdNbGH4XNWA37JFM7MG/nv37sn6DRvNPtcvygAA/i1PHo9x2Q3U0Cnv378XV1dXLxlUDHLlNh+P1xA4mDt3LonqKeOALcFY6v+wKVdX3924VtlZKlWqqB+GwD113v531RoZPWascb4NGzYaG9KSJU2q/wcbqJvtxa2kPDeIafJ/wdHl1W8a03F/T50+7WV+lWnJ2dvtk+TJkplt15Yt26RJ40biTKruTFOwq5TNdevUNptHZTQyWyZZUqdsu1/UmSGFuK2NhY5w9Lizx6mTp81++6mMBWfOnjWbJ3GixIF6Wxz9LJW636fvq+ehMHzL3mPT1mMvKNW3M86PAWmDSYOyMqDf//RwOga3b93ycR2Bcb/6x3Y7yrfn4j//qCWTJk/V3zdFDa2wc9cu4/QqlSt6G/DkF+fRwFCPwM+CgAAAAACY2bR1p2zZutPHWsmUMZ00qFvL7L2efQd76UFuSctmDSRlih8NyMdPnpGFi1f4uFzcuLGlS8fWfrbHHj58JMuWLpTiJr39du3eIzV/+1NWr14rJ1qd8pLy/vHjJ7JuzUrJly+v2fsq3bxqFFdDDixeONes8VtdqPfu008mTpoiU6fPlB7d/tbvHzvu0QCxYP5sszIo6saHCjZwZP0Gqud79WpVZdzYkcasB6qHfPkKVXSD+cZNW+SPWr/p97fv2KmDAVQvEpU9oEL5cl5uTpmmX3akXN5RPf1V4/ncuTONwzGoIINmzVvJuvUbZcCAwbLq3+XG+Xv36qHr0PNwAqrRXjX4T54yzWJAgPqcMqVLyfRpkyWCp54xPpkxY5bsP3DQV8uMHD7E5oCA169f6+eoUS03Phkapd68sa0HUc1fq8uIkaN1UEXe/IX1MaECIO7evScr/vlXp8hWXr167WdlAAD/litnTt3YqnrGGf6XjBw1Rnr26KZvrO8/cEB27PzxO0i9ZzoWruq1evTYMavDBaje3/0GDJRiRYtKwYIFJIJJLzWVBr5P335eeqFnz2b7cDrqxrkqe8mSxY2ZC1SmgqRJk0quXDnM5jU9f6sef2vWrjP+vW79BilfvqxkzmQ+9I/avr379svevfukf7++Tlte1cU/K/812w5Vz8V+8fi9o8YN3rhps9O32ydlypSW1WvWGv8+fOSI9O77P+napbMxSEQNK6QCNnPlzKEzCflWyZIlZO269ca/165dJxUrlDeOnXz8+AmZv2CB2TKm49Pbu+1+VWeeMxgo16/7TSCgo8edPSZOniz58+eTFCmS678nTJykg4RNzwmFCuYP1Nvi6GcVKlRQlq/4x+xY2rlzl/zy329n9V1VPfvt5cixaeuxF5Tq29HzY0BTAeymVMOvoUFXBZAPGzHKx3UExv3qH9vtKN+ei1XafvU/yZAVwLQulZq/Oj5cgG/Po4GhHoGfBQEBAAAAMKN6yT39L1W6dyw1+D17/kLevXtvc6pyA3Wj1ZbP9Jxy1dlUI7jnhviiRQrrcX1nz5knGzdv9hIQUK9ebS/BAIrhpo66cax6uhii9Q3PhpvMhw4eNi6TInly2bFjl8Vx8VSqfUfXb6BuuI0cOdRsCATVm//332vqgADT3t0r/12tn9u2ae0lGMAw1ryzyuWTUSOHGYMBFFX+kSOGyZat23UmB5UO0jC9cqUK+rjat++A3Lx1Sx/XhjFp1bae9NQTz9TIEUN9HQygVKpUQTJmyuCrZdJnSO/rzxErqXUNY1Wbjr3rHZUFYtmShVK/YRMdBDBt+kzjNJUBoGP7ttK8ZRs/LQMABIRePXtIw0ZNjH9PnzFTNmzcKFEiR5GLly6Z9bD77bdfzYYM2LZtuzGtdamSXgMCvn79JosXL9UPdcM7RozoEjdOXP2//c7du/L582ez+bNmySJ58uS2ueyqEW3osOH6oXrxqeGOYkSPrtN3q4w9plKajKFboUJ5mTJturGn+t27d6VCxSoSL15cvQ71+01lyTEEfil9+/Ry2vLly5WTYcNHyIMHD/+rp69Sv0FjnRJYVfedO3f8ZLttGVM5W9ascvLUj98Fc+bMk8WLlkjSZEn1b1b1P1I9L128UOyhGv8nTZ6iGzYM266Ov0QJE+oUzup3iun/TVWndWr/6fC2+1WdKaaZoRSVTUs14kSPHl3/3atHd8nmi0AXaxw97uzh5vZASpYuqxuyVKCo54weahgp1XAdmLfF0c9S34vhI0bp5Yzf14aNdYYtNXa84X17OXJs2nrsBaX6dvT8GNDUPjIdBkcdOyqgxJDu3fNQeJYExv3qH9vtKHvOxfXq1DYbJsAgQ/r0OhugM/jmPBoY6hH4WRAQAAAAADOqwTZmDI8LSO8Y0uKbihE9moR3MR/Xz7uxyQ3UjSBbPtNar2RnUal/LVE9VVRAwG2TqHaDbJ4axA2u/jee4cKFi8W728cvTHoJduzQTvcwr1uvkWTNklmnKFap9tRwBOqGkKPrN0iSOLFZw7qBuomimGZ5MPQyUEMY2MKRcnknduxYXtLnKrFixZSkSZPIlStX5d7de8be9upm/v/6D5JXr15ZXJ/nBhmDeHHj6htK9mjSuKH4JUOP/TeeelEYGG58WfpuWqNuEB09vF+2bdshZ86ek8+fP0n6dOmkYsXyujFLUY1ZflkGAPBvqvd1l85/6QYYAzVkkHqYUr3b/tent8XhAtRN8wQJ4nv7OSqw4OnTZ/phiQoEVNl3DMFUvqUC31RjiKXGORX01bjRj/9L6jNmzZgmtevW1/8zDVQDlKERyjuOLq+COseMGil16zfU5Ta4fdujoUsFT6hhfnbv2evU7faJ+twZ06dKvfoN5dz5H2n9P33+LJcvXxFnUKnR1WfUrlPPrIfk3Xv3vMwbK1YsmTVjullmCWdsuzPrTFE9xdVvSdOxuW/cuKkfirXfX77l6HFnj1+KFpGdu3Zb3P/qOz9gQL9Avy2OfpYKVBkzeoTUrlNfZ1ExnM/s+b76xLfHpq3HXlCqb2eeHwNCy+bNZPv2HWbXV6bnOpXlzaeyB8b96h/b7Sh7zsXqt40K/jatP6VmzRoBch4NDPUI/CwICAAAAICZMiV/0Q97DOjbza7lcmTLrB8BLXSoUBbfV9HpiuoR41nUKFEtLqPGr1eqVqkssePEsvqZcePEMb6OEye27N65VV8879q1R/d8WLJkuW5kVWnzJk8cp1O627t+4/aENQ/I8Mxdfmynocda6FC2XTo4Ui7vhPLm89VNS9OyqrSaHf/yGI4gS+ZM+oaHGtYgVGiP/btgwSKrmSyiOBB0ooYjcHMzb0zyibrBYeuQAYagkGvXr1ucfu3adeO4r76h6q9cuTL6YWrvvgP6OaNJFgO/KgMA+LfWrVpI1qyZZfSYcTplu2kPbXWuq1enjtSrV8csiFH18t+zd5/V7ACKGqpm2NDBsmfPXjlw8JA8f+41A1LKFCmkRo3q0rBBPZ21xjdUamTVYKTWf/rMGS8951RAlkoH3LFDe0mYMIHZtLhx48q6Natk9py5smzZCrlukhHINDiwQP58UiB/frNMQs5YXmVUWrJogfTq09fYu9PQw7Fnj+769461m/6ObLdPVHDhqn9X6LGUlyxdphtJTLNEqG2qUb2apEuXVuylxghfv3a1zsaz4p9/vASfxIwZQypXqiStWjY3G27JkW33yzpTQwRNnzZFuvXoaWx48iuOHne+NWjgAFm7bp1MmTrd+P1VjZDFixWT/v36+Po3bEBti6OfpYZXWbZkkfTs3UdOnz7j5ft6+/Zts++rIQuYLRw5Nn1z7AWl+nbk/BjQsmTJLHPnzJRevfqaXSPEihlTWrVqIXly5/ax7IF1v/r1djvK3nNx3Tq1pWevPmbXg+r63Vl8cx4NDPUI/CxCuJv+wgUCUPSY8fTz86cP2A8AAMBfdezURebMnS8tmjeVgQP+52V6n779ZfyESdK2TSvp26en2TKLF86T0qW9Ngo0atxc/l21WoYNHSSNGzWwu2zqBtniJcukbbuOUrZMaVm4YI7d61c9BJKlSKvT+R/Yt8tig3aDhk2kWbPGMnhgf/1ek6Yt9TAAql5U/fjEWdvtucyqZ8zF86d1pgBTb9++k7TpM+msBteunNfpEVu1bqfrzFKZ1dABSZKl1vVq+rvTp7qxRcVK1XSGB98YOXyINGhQz6Z5L1+5IvnyF5GIESLIhfOndaOTqU5//a0zWah6V/XviPtubpI7TwH58OGjzJwxVapWqeTvZQAAS/cMbt28JiGtDFtiLzVGtQro+vzls8SOFUuPsWuJyg7QuEkz/XrzxvU2NRCrFNhPnz6Vly9f6cb/+PHjS5QokZ1SbpVWWq378ZMn4v7dXaJFjyYJEySwOeOAGmP54cNHumFOLRszRgyrPdOdvbyq7ydPnurlVGO58uzZM7lu0qARLVpUSZUypdO32ycvX72Shw8eyqfPnyR+vPg6YMCSU6dOy2eTYbBUdidDkKJPHj56pFMoq0CUGNFj2Nwgb++2+2Wd3bt3X2/Ll68eQaFKmtSpjce5T/X08uVLuXLVI8OUEiVyJEmTJo2fHbee5ciZR548fWr8+/DBffocoH4rqtT2796/08eo6q3u7OPAt9vin59l6sGDB/L48ROz72vzlq1lw4aNxnlaNG8m3bp28XVZHTk2fTr2gmp9O3J+tObEiZPy1STwwvO2nD13Tv/uN8iQPp1ZeS9fviyvTDKEqYBr1RjtmRoa59nTZzoYW2VxU/tRXX+dO3/BOE+4cGElS+bMQWK/2jqvvdvt0/p9U1bf1Nvr128kU5ZsxuC38uXLyeSJ48Ve1spp63nUr+sR8Gvf3d31qIqRPN0fCWzIEAAAAAD8Z+68+fLnn7UkvckNftUAOmu2RyN8sV+K2lxXKuW6ahgfMnS4Tstnuk6De/fvy+dPn41j/x06dFiyZ89mdvGq0swWK+bxuceOH3do/fZQPXhUQMDIUWMkX948ktXTEAnq5ou6kWBIs+9X5VKfoXoxTJ40XteJ4b1+/QfqYIDs2bIax0p8++6dflbjnJpSN937/m+An41DWKlSBcmYyXfjLqY36X3vE3VDJ0OG9HL+/AUZOmyE7l1hcOHCRd2rUalW1bx3x/oNG+XOnbu6l0zmzJnMpqkeSCoIInToH5eGKuVks2at9E3B5MmSSYXyZR0uAwAEZupmuS2N9Fu2bNXPiRIlsrm3eKRIkfTDL6hzt+opqR72UDfmfbo571fLq8AI9TAVI0YM/fDr7faJauSy1NDlmeffRL6hekfa09Pc3m33yzpTwQzeBTT4VE9Ro0aV3Lly+ttxayv1e9Pz+PXOPg58uy3++Vnqt972HTukapUqkihRQmOg1JcvX2TBwkVmwQCGrFf2lNWRY9OnYy8o1bezzo/WqGtM76hh6rzjXZCOKdXoawhiMM0e4ZvveGDar7bOa+92+7R+35TVN/W2es1as0w4tX6rKY6wVk5bz6N+XY8APBAQAAAAAPwnXDgXKVGyrFSrVkWSJ0sqN2/dlpUr/9UNowUL5JfChQvaXFeVK1XQaf53794jRYqWkJIlikv69Gl1bwU3twdy8eIlOXT4iIwaOczYMK7S3D969FiKFiksSZIk0sMRPHj0UNasWa+nq7HdHVm/PSpVLC+FChaQvfv2S4lS5aRM6ZKSLn06CRkipFy8dEm2bNkmC+bPNgYE+FW5VGPKqtVr5dLlK1K82C8SOnQo2bV7r07zrPz991/GedUNg7Vr10uLlm2lRvWqOn296vm1ddt2PT6pq2t4HUTgbE0a+278XXv06d1Dfvu9tkycNEXXvzouVS/DxYuX6eO0TOlSkjdvHrNlVI/9HTt26YwJngMCRo8ZL8dPnNB1qgIo1Nibq1evlUePH+t6mjx5vFm6bHvLAADBQYP69aRmzV8luj80RgJAQHr+4oWMGDlaP1TQhuq1LyE8xvZ++/at2bwqaFgFAgMI3J0fVCCASuFvOrxAypQppWDBAgFaNgD+g4AAAAAA4D9qOAA1tuuiRUvM6iRHjuwya+ZUX9WTSnG/YN5s6dq9pyxevFQ2bd6iH6ZUBH8Kk0bx/PnyysJFS3QPe88yZ8ooY0aPcGj99lBp+ubPny3t2/8lq1avkQ0bN+uHQby4cSW+SWplvypXggTxpVnTxtK5SzezcTVVNgXVS10FHhioMZl37tqtG8HVsA4GESNGlGlTJ0mXv3v4SUCAfyhRvJiMHDFUuvforbdPPQyKFi0sU6ZM8NX6MmfOKOvWb9BBA57Htx4/frTkypnDz8sAAEGFypACAD8bNayDeliSKVNGmTyJ335AYKcC448d+5Fx0HCt37dPL6cNuQMgcAvhbpobBAgE4wGajuUKAADgHzp26qIbjhcvnKcbNDdt3irnzns0OufMnl1Klizu5SJZ9VY/fOSI1KtbW9L6kEJRXXzv3LVH7ty5o/9OED++7mWfJ3cu3YBuSo1lr+a9efOmHnc4Tpw4OgWemtfR9X/48EH6DRikU9S2a9vay3pUQ/vCxUt0avkK5ct5ma6GT9i1a4/uRa5SK6v08SVKFLM6Pp9vttsaz2VWYxBu2LhJj6sZJ05sKV+urJehAQx27d4jJ0+e0vWYJEkSKVe2jB4HeMjQEfLq9SsZPLC/zXUT2Lg9eCAbN27WY0VGiOCqg0ms9cyaM2eeXL56VSqUKysFCuT3Mv2+m5ts375Tbt26pYMmsmXLqrNCmA4j4GgZAMBZ9wxu3bwmIW38HwIAPsmRM4/OJGVw+OA+Y3r8n5kal11dH61dt16uXbvmJQ24CpCq+WsN+aPW7z7+ZgQQ8AYMHKQ7PxjEjx9P+vTuJWXLlA7QcgHBwXd3d1GXJ5EiRpDAjIAABBoEBAAAgMAQEFC6dEl2BAAAgQwBAQD8wqlTp+Xzly/Gv7NmyWw12PVn9f79ez30lwqyjRgpoiRKmFBcXFwCulgAfOHu3Xvy4OFD3WipOh2oYUDIDAD8XAEBhO8BAAAAAAAAAH46KhMXvOfq6iopU6agmoAgLFGihPoB4OfF4CAAAAAAAAAAAAAAAARDZAgAAADAT69w4UISziWcJEma+KevCwAAAAAAAADBRwh3d3f3gC4EYDoe4POnD6gQAAAAAADg5Z7BrZvXJKQapBMAAAAAAth3d3dRlyeRIkaQwIwhAwAAAAAAAAAAAAAACIYICAAAAAAAAAAAAAAAIBgiIAAAAAAAAAAAAAAAgGCIgAAAAAAAAAAAAAAAAIIhAgIAAAAAAAAAAAAAAAiGCAgAAAAAAAAAAAAAACAYIiAAAAAAAAAAAAAAAIBgiIAAAAAAAAAAAAAAAACCIQICAAAAAAAAAAAAAAAIhggIAAAAAAAAAAAAAAAgGAod0AUAAAAAAACAuZcvX8qq1WvlxIlT8vLVS4kdK5YULFhAypUtLWHDhg3w9ft1+QAAAAAAzhHC3d3d3UnrAhwSPWY8/fz86QNqEgAAAADw09q2fYe0bNVWnj595mVa2rRpZO7sGZIqVcoAW79fl8+7ewa3bl6TkCFCOHXdAAAAAGCP7+7uoi5PIkWMIIEZAQEINAgIAAAAAAD87FSP+wqVqsrHjx8lceJE0qRxQ0mYMKFcuHBRpk2fKa9evZJEiRLKzu2bJXr06P6+fr8unzUEBAAAAAAIbL4TEAD4DgEBAAAAAICfXYlS5eTEiZOSNGkS2b51o0SLFs04TTW6lyxdTj58+ChNmzaSIYMG+Pv6/bp81hAQAAAAACCw+R5EAgJCBnQBAAAAAAAAIHLy5Cnd2K706tndrLFdSZ8+nTRu1FC/XrhwsXz48MFf1+/X5QMAAAAAOB8BAQAAAAAAAIHA5i3b9LOLi4uUK1va4jzVqlbWz+/evZd9+w746/r9unwAAAAAAOcjIAAAAAAAACAQOH/+vLGnfbhw4SzOkylTRuO0c//N71/r9+vyAQAAAACcj4AAAAAAAACAQODW7Tv6OXGiRFbnCRkypCRMkEC/vnnztr+u36/LBwAAAABwvtB+sE7AIdFjxqMGAQAAAAQqz58+COgi4Cfw5s0b/Rw5ciRv54sUKaJ+fvv2rb+u3y/LZ+u9gKTJUtq8TgAAAADwD4H9ngEZAgAAAAAAAAKBL1++6ufQob3vvxEmbFj9/PnzJ39dv1+XDwAAAADgfGQIQJCLnqlYqZp+Xrtmpd2fZeh5ENgjduA99qPzvhMBJTCWPaCOK/+oC7/6DGevl/M8DDjP+8137GcvP+d53+M8D/gf1/Dh9fPHT943pH/8+FE/R4gQwV/X75fl+xmvz/mtg6CM4xdBGccvgjKOXwRlHL8BhwwBAAAAAAAAgUC06NH085PHT7yd7/Gjx2bz+9f6/bp8AAAAAADnIyAAAAAAAAAgEEidOpV+vn79htV5Xr95I4+feDTIp0mVyl/X79flAwAAAAA4HwEBAAAAAAAAgUCunDn0842bN+Xe/fsW59m7d5+4u7t7zJ8rp7+u36/LBwAAAABwvhDuhqs04CfCOCXBA/sRHFfg/BC8cZ4HxxU4P+Bn8+TJU8mYObt8+fJF2rRuKf/r28vLPFWq/ip79u6TlClSyJHD+/x1/X5dvp8Nv3UQlHH8Iijj+EVQxvGLoIzjN+CQIQAAAAAAACAQiBUrpjSoX1e/njxlmvzzz7/Gad++fZOBg4boxnalS+eOFtfRpl1H+b1WHRk2fJTT1++M8gEAAAAA/BcZAvBTIgopeGA/guMKnB+CN87z4LgC5wf8jN6+fSeVKleTU6fP6L9VT/sECRPIlctX5MHDh/q9Wr/XlIkTxlpcPku2XHL37j0pVbKELFk83+nrd3R5/MBvHQRlHL8Iyjh+EZRx/CIo4/gNOGQIAAAAAAAACCQiRowgq1atkEYN64ura3i5dv267N69Rze2x4wZQ/r26SXjxo4KsPX7dfkAAAAAAM5FhgAAAAAAAIBA6P3793Lx0mV5/fq1xIwRQ9KlSyuhQ4f2dpk9e/bJhw8fJFasWJI9e1anr9+ZywMAAAAA/B4BAQAAAAAAAAAAAAAABEMMGQAAAAAAAAAAAAAAQDBEQAAAAAAAAAAAAAAAAMEQAQEAAAAAAAAAAAAAAARDBAQAAAAAAAAAAAAAABAMERAAAAAAAAAAAAAAAEAwREAAAAAAAAAAAAAAAADBEAEBAAAAAAAAAAAAAAAEQ6EDugCAf7l585YcPnJEDh8+Kg8ePNTvNWxQT0qVKsFOCAK+f/8uJ0+dloMHD8u9+/fk4cNHEjpUaEmcOKEUKlRQihYpLCFChAjoYiKIuX37jvzdtYeP89WsWUOqVa3sL2WCdffu3dPn8MNHjsrdu/fE3d1dalSvKjVqVLO52g4dOiwbN23Ry4cNG0ZSpUop1apWkWTJklL1fkztr7Nnz8n+Awd1/T94+FBChggpCRLEl0IFC0ixYkUlVKhQPq7n69evsmXLNtm1e488evxYIkWKJFmzZJaqVSpJjBgx2I8/mSdPnkqbth18nK9ChXJS+89a3s5z48ZNWfnvKrl27bp8/vxFEiVKKOXKlZE8uXM5scQ/N7cHD/R5/MjRo3Lr5m19XihbtrTUq1vb5nUcP3FS1q/fILdv35VQoUJKihQppEqVipImdWp/WR4AHHX16jU5cvSYPh8+fvxYv9e6VQspWDA/lYtATf1G2rt3n9y8dVvfV/vy9YvEjRtHcufKJeXKlhYXF5eALiJg1bt372Xfvv363qKb2wN58eK5vpZMmTKFlCxRXDJlykjtIUjZuWu3TJ06Q792Ce8ic2ZND+giAV7cd3OTTp3+9rFm1H13df8dfouAAAR7mzZtkfYd/5LHj594mVa8+C8BUib4jmr4ad6yjbx8+dLi9DFjJ0jGjBlk6pSJki5tGqoXNnv9+rVs2brNx/ly5sxOrQagAwcOSpNmreTBgwdepmXNmsXmi//mLVrJ+g2bvEwbNnyUdP37L+nQvq1TygvL+7Beg8by7Nlzi9UzYeJkSZUyhUyZPEGyZcvqbRBP/QaN5fSZs2bvL1q0RAYNHibjxo6UCuXLsQt+Ih8+fLDpPK6Cf7yjzgMjRo7WASemxk+YJJUrV5RJE8ZK+PDhHS7vz+rMmbNSp15DHQzkWbLktgVkffr0Sdq17yTLlv/jZdrwEaOkXdtW0qtndz9bHgActWLFSunWo5fF30MEHyMwu3v3rpSvWFXu3btvcfq0aTMlduxYMnb0SClduqS/lw/wydhxE2TI0BH696AlAwYOkVIlS8ikiWMlevToVCgCvddv3kibth3Fzc1N/x0hgmtAFwmw6N27dzbds8mUKQM16A8ICECwpxqQVDBA0qRJdA8v1dDQtVvPgC4WfOHho0fGYIA8eXLpH+nJkiWTly9eyL79B+XfVavl3LnzUqlyNdm5Y4skTJCA+oWvzZg+RSK4utrVkAS/9eTpM30uT5gwge59os4Dffr2l48fP9q8jsZNmsvmLVt1JpFatX6TX4oW0csvWbJM91jvP2CwRIwYUZo0buin2/Iz70PDze/s2bJKmTKldK/cN2/eyOHDR2TpshVy9dp1qVKtpmzbssHid05d8Nb4tZZcv3FDXF3DS9MmjSRz5sy6Z93MmbP18o0aN5d//1kq+fPnC4CtREAbN3aUxIoZ0+K0pMmSWF1u/ITJMmTocP26YIH88ttvv+oebqrHxeLFS2X16rU6U9Hc2R69L+B7z1+80MEA8eLFk9y5c0ruXDll5Kgx8vz5C5vX0bZdR1m+YqV+Xb1aVSlTuqTumbjin39lx45dMnrMeB208VenDn6yPAA46t79+/r3UMoUKSRX7pw6M0nf//WnYhHovXn7zhgMoIJ4VealdGnTytdvX+XU6TMyf/5Cfd9NBf8tXbJAX2sBgYkKLI8YMYKULVNa0qdPKwkSJNC/99V9hnXrN8ihQ0d0g1XN32vL5o1rbcpcBwSkvn3762AAFYxlqRMkEBhNmTReokSJYnFa8uTJ/L08PyV3IJhzc3vg/ujRY+PfHz58cI8WI65+TJs+M0BQ/HlnAAA5Z0lEQVTLBtvMnbfAvVLl6u4nT56yOH3L1m3uMWLF1/u0bbuOVCtsdubMWeP54OXLl9RcIPXkyRP3+25uZu8lTJxc77fBQ4b7uPzadeuN+3nWrDlm0759++beoGFTPS1RkpTujx8/cXr54e6+avVa95Kly7sfPHTYYnUcOHDQPU68xHo/1GvQ2OI8/QcM0tNjx03kfvjIUbNpb968dc9fsKierp7VfsXP4fbtO8bvt3rtW+rcEj9hUr184yYt3L9//242ffqMWcb1q98bsM/z58/d79wx3z/pM2bT9dq1e08fl9+zZ59xP4weM87LdPX7T02LGz+J+61bt52+PAA4w91799yfPn1q/Pvhw0fGc9PSpcupZARa5y9cdM+ZK7/7+vUbvfxWUq5fv+GeKk0G429xILC5e/eu+9evX61O792nn/F8vGv3Hn8tG+Bbe/fud48eM54+3xruk6h7ZEBgdPnKFeP5Vf32RcAKGdABCYBfixcvro6WQ9BVqWJ5Wb1qhdXU4GqsL9XLS1FjSgMIXmLGjCnx48Wze/mZM+fo58yZMkqDBvXMpoUMGVIGD+ovYcKEkbdv38riJcscLi+8KlqkkO5pkTdPbovVky9fXqlerYp+vWuX1/P4t2/fZM7c+fp1rd9r6t7FplRvj/79+ujXFy9ekv37D7IbYBM13MSHDx8lXLhwMmhgP51FxFTjRg0kffp0+vWMGbOpVTtFixZNEiVKZHf9zZjlUffJkiWVtm1aeZmuvv8RI0TQaWDnL1jo9OUBwBlUJrsYMWJQmQhykiZJLPv27pBy5cp4+a1k6NXXskUz42/xhw8fBUApAesSJkzoba//Jk1+ZAq8eeMmVYlAPWReuw6d9Ll4zOgREjp0mIAuEoAghIAAAIFe1KhRfZwnefLk+vnVq9f+UCIAQcXbt+/0kABK1aqVLc4TJ05sKVDAI8X85s1b/LV8PwuVEszSzUNL6cHUMAIqPbupo0ePGVOLW9uPKjVp9OjR9OtN7EfYaPMWj7HsChbML7FiWR5uwDCu8+49e/UNGPgvFRC0Y8dO/bpypQo6kMuzyJEjS/ESxfTrTZu3OnV5AAB+dq6urjp40jumqX5fv+G+DIKWFybDWCVJan2oMSCgDRg4RG7evCWNGtaXXDlzBHRxAAQxoQO6AADgDFeuXNXPiRPb3/sMP7ep02bKjRs35P2HDxI9WjSdkaJC+bK6dzqCrkuXL8vXr1/16+zZslmdL2eOHLpn+rnzF/yxdLB0Hk+YMIGXBjvT/WJtP6qAg+zZs8m2bTvkPPvxpzRv/gJxc3ugs31EjRpNsmTJJOXLlZW4ceNYnN/d3V0uXrxo0/lB+fz5s1y9ek0yZ87kR1sAS27cuCnv3r3Xr9V33JqcObLL6tVr9blE7auwYcM6ZXkAAGD7b/nQoUNLvLj2Z3cD/NutW7elQ8fO+nXWLJmlcKGC7AQESseOn5Cp02ZI/PjxpWePbgFdHMDXZs2eK3fu3JF3797pLILqnFu+fDmye/sjAgIABHkXLl6SHTt36ddVKlcM6OIgiBoydLjZ3/PmL5QePXvLX506SPt2bXzs3YzA6fat28bX3gUMGaap3unPnj0jnas/u337jqxbv0G/rlK5ksWbNIq6YIgUKaLV9ST+LyX5zVu3/KysCLxGjR5n9rfK/N6jZx9p3aq5dOvaxUua0EePHsv79x9sPj8oN2/dJiDAn926bXIeT+TzflJBYPfu3Tf2VHR0eQAA4HNWtjlzF+jXJYoX8/b3OhDQfq9VRz9/+vxZHj16JJcvX9EB6ZUqVZBRI4Z6O7QAEFBUwHKbth10NsVhQwZynkWQNHzEKLO/5y9YJN179tH33Tv/1cFiNj84FwEBAII01eOrRcs2+uatupHbrGmTgC4SgphIkSJJ6VIlJGOGDJIocSL5/u2bnDl7TpYuWy6PHz+R/gMG61TlhvHJEbSoBn6DyJEjeXscmN7QYnxX/72wbd6ytR7HPU7s2NK+XWur+9G7fWi6H9U+xM8jQgRXKVGiuGTJnMk4Tr3q+b9k6Qpxc3PTgQKPHz+VcWNH2nl++HFTW2UfgP968+atWWp/287jb522PAAA8F7nLl31by4XFxfp3bs71YVAbctWjyHDTBUtWliaNWkk0aNHD5AyAT4ZPnK0Dl6pWLG8lCtXhgpDkBIxQgQpVaqkZMqUQd+zcf/+Xc5fuCBLl66QBw8fytBhI3TnrGFDBwV0UYM9AgIABFlqTNimzVrK2bPn9IXn7JnTdKMAYKtkyZLJuTMnvETWVq9eVTp1bCf16jfWY0ZPmjxVjyGdLVtWKjeI+fLfcAFKqNDWf/aEDRPG+PrT509+Xi78SNnetl1HOXz4qE4vOm3qJJ0FwDPDsA+hQ3n/0zXMf/vxM/vwpxE7diw5e/q4RI0a1dOUKtKhfTv9O2Hjps2yYOEiqV69ihQpXMji+cG7YyuMSer4z584P/i3r1++GF+HDh3KxvP4Z6ctDwAAvO/tt3TZCv16yOABkjZNGqoLgdrihfP089t373Tq6n9XrZHt23fqR+e/Okq3rh7DBwCBxblz52XcuIk6uHno4IEBXRzAVxImSCDnzp7wEpyv7r2rezYNGzfV598ZM2fre+958+ahhv0QORgABNlggGbNW+ub/OHChZO5c2bQWAtfixgxgtU0W+qHimqcDB/eRTdaLlm6nBoOgsKHD298/emj9Ya8Dx8/Gl9HiBDBz8sFj2CAjp26yLLl/+i0jOr7VqhQAW/348dPP/aTJR//24/sw5+HCgj0GgzgQQUJTp483jh98eKlZtNdTc4PH71p6P/4gfNDQArvarKf7DiPO7o8AACwbOKkKTJ4iMfQe716dpO6df6kqhDolS5dUj+qV1MBxG1l986t+vg1BLioTiFAYKE6R6ihAr58+SJ9e/eQuHHjBHSRAF9xdXW1mqlP3ZOfNmWiRIzocW9+8ZJl1K4fIyAAQJAMBmjeoo2s/HeVhA0bVubNmSklSxQP6GIhGIoVK6bkzp3bGJGLoCe6SW/zJ0+eWJ3v8ePH+jlEiBASNYrlxkU4Nxig019/y9x5C3QwwNQpE6VK5YpW548W3WM/Pnv2XC/r0360lGUAP6fIkSJJ4cIF9etz5y+YTYv+33Fl6/nB9FhEYDyPP7G4jKPLAwAAy8EAvXr/T7/u0f1v3bAKBEXqHoA6ftOnT6f/njN3fkAXCTA7154+c1by5s0t9erVoWYQ7Kj7dwXy59Ovz3u6ZwPnY8gAAEEuMlJlBvh31eofwQAlCQaA34kSxSOK8f3791RzEJQ6dSrj62vXrxsv8j27fv2Gfk6YMAFDj/gx1aDfoWNnmTd/oQ4GmDJ5gk4L5p00qVIZMwDcu3fPOE68Z9f+24+m+x2IEtnyeVxFqceNE0cePnpkPAd4d1zpYzF1airUn6U2qXO1L/Lly2txvuvXr//YryY9ZxxdHgAAmBs/YbL06dtPv+7erYt06tieKkKQlyVLZrlw4aK31wWAf9u1a49+fvfuvdT6o66X6YbjVWVC+72WR8BAhQrlpPaftfy5pIDj997fce/dz5EhAECQCgZo3LSFWTBAqVIlArpYCOYMP65jx44d0EWBHZInTyYxY8bQr/fu3W91vj3/pQXMlTMn9eyHvn//Lm3adTQLBlCpGn2SK9eP/bLHyn58+fKlnDlz1mN+9iNsPI/nzJXjv+Nqn4/nBxU8kChRQuo2ALL1JE2aRL/e681+2r3HY1qu//aps5YHAAA/jBk73iwY4K9OHageBAuvXr7Uz2pYUiCwOXv2nGzZus3L4/qNG8Zsuob3Ll++EtDFBXzF0AkjDvfe/RwBAQCCBDVWUsNGTWXNmnX6xznBAPAPW7dtN6YrKlAgP5UeBIUMGVIqlC+nX6/451958eKFl3l27NwlV6959AytUsV62no4HgzQuk17WbRoiXGYAFuCAZQkSRJL1iyZ9etZs+bodXk2a/ZcHTim9nmliuXZXdAOHzkqBw8d1q8LFvBIQ2eqciWP77y6abLnvwZhU8+ePZN/Vq7SrytVrqBTisL/GfbTuvUb5cGDh16mHz9xUo4fP6FfV6lcyenLAwAAkREjR0u//oOMwwQQDIDgwu3BA9n9XxBwjuzZAro4gFGPHl1l8cJ5Vh/Vq1XV87m4uBjfq12b7AAIOlTnrRMnTurXBSzcs4FzERAAIND7/PmzNGjYRN/E1cEAc8kMAOfoP2CQHPuvAcCUiqxdsnSZNG7SwjjOdL26f1LtQVS7tq11VpFXr15Jw0bNdE9ygwsXL0nbdp3064wZM0i5smUCsKTBl/pOtWzVVpYsXS6hQ4eWaVMn+ThMgGed/+qon0+eOi3duvfSgWIGmzdvlREjx+jXv/9eUxIntjykAIKfIUNHyKFDh/VQFKZU0Miq1Wvlz9r19LSIESJI40YNvSxfpXJF4xATrdu21+cEAxVApM4Zb968kfDhXaRN65b+sEWwpEXzpnofqmFD6jdsIk+ePDVOu3HjpjRr1kq/TpYsqfxao5rTlwcA4Gc3bPgoGTR4mH7dq2c3hglAkPHo0WMdzHL16jWL0w8dPiLVqv+mU7KHCRNGGjas5+9lBKzJmSO7lC5d0uojRYrker5QoUIa32OYOwQmAwcPlSNHj1m8Z/PPP/9K3fqNjEP3NajvdVgMOFcId897Aghm1A+6Ro2bGf/+7v5dtm3boV+nTZtGEpuMQ1yvbm0pW7Z0gJQT3qekM0Shq/G906ezPAa4wcwZUxkDHDaJlyCpfPr0Sf/oiB8/nk5NpHoYqwYhQ0/ySJEiydLF8yVv3jzUagD6s3Z93ahssH3HTv13iuTJjRdAimpkrlmzhpflFyxcLG3beTQoR4jgKlmzZJEPHz/KqVOn9Y/QqFGjyob1qyRtmjT+tEU/l9mz50qnzl2NadczZ87k7fzjx43Wab4969ylm8ycNUe/VtPV/wM1/rshJZ76v75x/WqJEiWKn2wHAp+06TPL48dPJGLEiPo8ro4v9Z2+dPmyPH36TM/j6hpe5syeISWKF7OafrFCpWq64V9lmMiaNYuEd3GRU6dP69+RKivA1MkTpAYNxQ5p2qylvH79xvi3GqZBNdCrDCCmN61KlyohDRp4vRG7es06/Zte7V/VAyZ7tqzy5etXOXnylP7frc7ta1b9I9myZbX4+Y4uDwCOUsFIbdr+SK/+6fNn2b3bY2zgTJkySry4cY3TWrRoKkUKF6LSESjs23dAKlWprl+r31z58+X1dv5uXTvr8diBwEAFf+bM7ZHxUQ0nGDduXH0t+eXzFz202IOHHtmjVOD6xPFj5NdfPY51IKgEyA8bPlJfy9y97ZH5EghMkiZPI69fv9b31w33bNT198VLl+T5c4977yp4f8H8OVK4cMGALm6wFzqgCwD4ta9fv+jxcyy5dOmyfhgUKcIFd2D07t074+t79+7rh0/7HLBF3z49Zf36jToi3PP5QN3oUGmDu3TuIAkTMmZ0QFPncdOAAAM1XpphzDQlU6YMFpev/WctHfDRu28/3Xi8/8BB/b5q/CtWrKgMHTzQLLAAzvX23Xvja9WA/3DrI2/n//Dhg8X3hw0dpHtzjx49Tq9n9xOPtI6qca969arS/3+9CQb4yXTr2kVWr1kr+/cflCtXruqHgQoEUEOGdOncSZInT2Z1HaoRZtuWDfJ3tx562ABDujpDkMmA/n2l2C9F/Xxbgjs1PIvhgt/U7dt39MPAWoaPypUqSIyVy6VHrz46iOPAwUP6fRWwUSB/Phk6dJCkT5fW6uc7ujwAOEr9vrF2b0Kdl9TDoFKlClQ4AuU9mbdv31o9jg0aN27gD6UCbBMnThwdpKKyyqlsc4agYQOVCaxM6dLSqVN7fgsCgJP17tld1qxdp4dyVPdjDR16FBXIUqliBX3PRnUUgN8jQwCCPRVxtH37TpvmVTd9OfkEPiqtl4rotVXx4r/oyF7AVu/fv5d79+/LwwcejZSx48SSVClT6nHOEThs3brd4rjxnqlGv1SpUno7jzqfqMCisGHDSIoUKSz2RIdz3bp12+xHv09UVHD48OGtTtc9wC9dlkePH+soY9W7OFKkiE4qLYJqI8v9+256fHiVDSpWzJg6eMS3vwdUtoHr16/Lly9fJVGihDqFPJwXEKB6YvkkcZLEki6t99la7ty5q4MIVGrM5MmTS9y4cXxVFkeXBwB7/1epwDNbZMyUQRLEj09FI9BktzANmPRJjhzZJGZMrrEQ+Lx+80ZfMzx69EhChQwlMWPFlFQpU3APEUHWtWvXdaaLUKFDWc2IBwSWe+/q/Pvw4SM9fIA6/6ZJnYp77/6MgAAAAAAAAAAAAAAAAIKhkAFdAAAAAAAAAAAAAAAA4HwEBAAAAAAAAAAAAAAAEAwREAAAAAAAAAAAAAAAQDBEQAAAAAAAAAAAAAAAAMEQAQEAAAAAAAAAAAAAAARDBAQAAAAAAAAAAAAAABAMERAAAAAAAAAAAAAAAEAwREAAAAAAAAAAAAAAAADBEAEBAAAAAAAAAAAAAAAEQwQEAAAAAAAAAAAAAAAQDBEQAAAAAAAAAAAAAABAMERAAAAAAAAAAAAAAAAAwRABAQAAAAAAAAAAAAAABEMEBAAAAAAAAAAAAAAAEAwREAAAwE9m2PBR8nutOrJg4WL5GXXv0Vtv/+o16yQ4li+w7d/AVN+BrW4AAAAAIDj4/v27vtZSj0uXLweZdcP+fXH16jWqDwCCkNABXQAAQPD17ds3OXrsuOzbt1/u3LknL1++EFdXV0mcOLEULJBfChbMLyFDBp7YNFXWkSPHiEt4F5kza7oENv36D5QLFy5JtaqVpWbNGnav58SJk7Jl6zZJlSqlBCe21s+hQ4fl1Okzkjdvbn8pV5e/u8udO3eld6/ukj59Oh/nd7R8gW3/+nd9B6W6AQAAAADf6NX7f3Y3xBYsWEBat2ruZw3F6lpLad+udZBZN+zfF506taf6ACAIISAAAOAnVG/ggQOHyLXr1y1OHzFytCRPlky6desi1atVCRR74fHjx/rCJkIEVwmMjh49LvsPHJRMmTIEdFECpcBYP48fP5GZs+ZI+PAukixZ0oAuDgAAAAAgCDt0+IgcP37CrmWjRIns9PIAAICggYAAAIDT9ejZRyZPmaZfR4wQQSpUKCe5cuaQGDFjyJs3b+XChYvyz8p/5cbNm9KkaQt58+aN1K9Xhz2BYGfzlq3i7u4uRQoXlvDhwwd0cX56XTp3kgb160rSZEl++roAAAAAEPT079dHXr185eX9Y8ePy8hRY/Xr4cMGS8IECbzMEz9+PD8rV6hQoWTxwnn6ddq0aYLMugEA+FkQEAAAcKpx4yYagwHKlysjY0aPkBgxYniZr0/vHjJ8xCgZM3aCvHz5kr2AYGnz5i36uUyZUgFdFIhI9uxZqQcAAAAAQVbePJaHYvv67avxdb58eSV9urT+WCqRECFCSOnSJYPcugEA+FkQEAAAcBo1TvqAQUP066JFC8vcOTMlZMiQFucNGzas9OjeVTJmzCh3796zOM/+/Qdk67YderrqZZ0oUUIpXuwXKVy4oMX59+07IBMmTpaoUaPIlMkT5NmzZ7Ly39Vy6tRpefP2rcSNE0dfRKp1eFa/YRO5e+eufv3x4yf5vZZ5xoLSpUpIgwb1LG7zuvUb5PyFi/Lm9WuJHj265MmTW6pUruilR/jESVNk7979Et41vIwbM0oiRYroZX0XL12Wfv0G6u1t3LiBlCheTHbs3CXTps2UCxcv6Xn+/XeNnD173mw5FXgRN24ccRb1+epzd+/eK/fvu+m/kyVLIuXKlZUc2bNZXKZ7j95y48ZNqVXrN6lcqYIcPnJUNmzYJHfu3pVQIUNJ+vRppdbvv0m8eHG9/Wy1jmXL/9HjIqrjJ3nyZFK5ckV9Q2PY8FF6HHj1d63fa+r5Ha0fe8vpk48fP8ruPXv1zYtSJUvYvZ6du3bL1q3bxe3BAwnv4iI5cmSXmr9Wl8iR7U/3+OrVKz2sh0o1+eLFC4kUObJkyphBKleq6ON2q2NBbdeePXvl7t378u3bN/3dzJ49m5QtU0p/t33j0uXLMmDAYPn69Zuvx7S87+Ymq1ev1d+/169eSbRo0XWvl/z58krBgvm9nH8Mx4/KWlL7z1rG90eOGqOHnLClZ8rCBXOc8n0BAAAAAP/w/PlzadmqnX49cuRQiRE9uqxbt0EPP/D4yROJFDGiTJzgkV1AuXXrtmzdtl1u3rwlDx4+1NfJiRMnlF+KFpVChQpYHVv+jz897pn07dtT0qZJY/XzY8WMKWvXbdD3fJ4+fSqRo0TR13A1qle1eD3pl+s2tWv3Htm0aYu+9lbX21mzZJZqVStL1KhRjZ+vMjSkSpVSfOvY8RM6g+DNG7fky9cv+v5UwoQJpVzZ0pIiRXKry71+/VrWrd8ox44dl6fPnkkEV1fJmDGDVKtaxcdrd0eWVfeu1m/Y6KUuHLkPAQAIWAQEAACcZtLkqfL161fdCDdy+FCrwQCmVMPxu3fvzd5TDfmNm7TQjY6ejZ8wSQrkzyezZk6TWLFimk1zc3OTLVu3SezYsWTjxs3Sqk17L9kHZsycLdWrVZVpUyfqhlqD7dt3GMuhGjjVekwlTpzI7G81z//6DZQpU6frbTY1b/5CGThoqMyZPV1y5shufF997thxE+Tp02cSLmxYHbTguQG5cZPmcvHiJcmTJ5f8UrSIfv/evftm5VFDLaiHqffvzevQEZevXNH1f/78BS/TRo8ZL7/WqCbjxo6ScOHCmU07dOiwnDp9RjcMN2naUg8LYUr9OWbMeJk/f7YUKVzI4mdPmz5TevfpJ58/fzZ7XzXYdmjfRjf0q7pIZ9Lbwd76+fz5i93ltMWePfv0MaXqI06c2L5e/sOHj1Lz9z9l27YdZu8vXbZCRo8eJ/PmzbKrsXntuvXSvkNnHQhgarG6uTFgkPTs0U1aNG9qcVkVdNG8RWs5d8484MIgRozosn/vLv0dtIW6AaVurKjvaaVKFaRJ4wY2b8ecOfOkW4/e8unTJ4vTEySIL6dPHjU7D6lgAHWseL6Bc/LkKS/feWsBAc76vgAAAACAf/jw8aPxekcFQv+v3wC5ffuOcbpqnDaoWq2mxXsxisrwWKhgAZk1c6qXTJCq0d7wGe3btbb6+WdOn5W+/QboDgCmFi1aou8prVq5TGLGjOlv6zbci2narKVuPPe83JChw/W9G8NndOrUXnxD3dto0bKt/LtqtcXpffr2k0YN6+thHjxbumy5dO/Rx8u1u7onMHjIMBk4oJ/Uq1vb4nrtXdZaeVVdDB4yXKZMGm/TdgMAAh8CAgAATmO4QMqXN48kS5bU5uUiRHA1u/ioXuN3OXP2nG7IUz2hi/1SVEKEDKl73y5eslT2HzgolavWkO1bN1ocl/3ly1e6x3+sWLGkZYumkjp1Knn65JmsWLlSDh06ohuACxTIJ/Xr/cgCMHvWdDl8+Igec8/FxUVmz/QY9sAgcZLEZn+3at1O92JXSpcqqTMPxIwZQ2czUA2VV69dl2rVf5PdO7ca60L1UJ84fqz8/kcdvazKovD7bx693JUePfvoYIAoUaLItCkTjY2PxYoV1ePl9RswSE+vWqWyrhdTzsoOoHrnlylbSfcgjx49mtT+8w/JkiWz7vF84MBBWbBwsSxfsVK+f3eX6dMmWVzH+AkTdUN4mdKlpGzZ0hIpUiRdbjWUxNu3b6VJ0xZy4thhiRgxgtlyq1avla7dehrHBVQXp6q39+3bd3Wdqn3j6up1f9tbP/aW01ab/hsuQPWat8fESZPl/fsPkjdvbqn5aw29P86du6CDWlQvjV9r/iH79u6Q+PFsHwdy+46d0qBhU31DRTWYN27UQGdgePjwkQ5kUY3a6jhUx17TJo289OQvU7airpvw4V10mVTZwoVz0cf9iZMndSCOupliC5WVoUmzFjrwQZVjyOABNgURKWfPnpO/unTT25E9W1apVq2KxI8fXz5+/KADRA4eOqzPF2q6Levs1LG91Kn9p8VpKvinW49eehs9j1fpjO8LAAAAAPiX1m3aybdv36Vhg3r63k3EiBElnMuP4OWbt25JhgzppWSJYpIgQQLdEePZ02dy9NhxnYFx77790rhpS/n3n6V2fX7T5i09nps0kly5csqXL5/1tZtqqL5w4aJ0697b7msne9fdrn0nYzBAhfJlpVy5MuLiEl4HlM+aPUfqN2gs9lJBFKpxXXVIUT3zVYaFaNGiytMnT+XO3XuyYeMmi1kz1fV5+w5/6ddqf/xW81dJkiSRvt+l9sPu3XukQ8fOusd+1SqVnLZsx7/+NgYDqHtdFSuWF1dXVzly5KjMmTtfGjRqYnddAAACmDsAAE7w7Nkz92gx4upHv/4D7V7P2HETjev5d9UaL9M3btzsHj1mPD196LCRZtOWLl1uXLZI0RLuL1++NJv+7ds39woVq+rpvxQr5WXd69Zv0NMSJk7ubRlXrV5r/JxZs+Z4mf7u3Tv3YsVL6+l/1q7nZXq37r30tESJU7hfv37D7LOtbbdiKPuAgYPdHfHb77X1enr26utlWplyFfW0LNlyuT98+MjL9O07dhrLuXfvfrNpqk4N06ZMne5l2RMnThr3ndpXpj5//uyeLn0WPa1ipWruHz9+NJv+5s1b96K/lDSuv+//BthdP46U0zfSZ8ym13Hu3HlfLWdavpat2rp///7dbPrNm7fcU6ZOr6c3bdbS5v379etX98xZc+pp+QsWdX/x4oWXffDrb3/o6fESJHV//PiJxXKlz5DV/cqVqxbL/vTpU/cPHz5YXG70mHHG92bPmeceM3YC/f7wEaPcfUvtY8P3+MuXLxbnuXvvnpe68+7Yt+bvrj30MmnTZXa/e/eu074vAAAAAOAspvcUzl+4aDbt3v37xmlx4ydxP3L0mNX13L59x+q0M2fOusdPmFSv59DhI2bT1HWZ4TMOHjxk9fMTJ03lfv78BS/rHjBoiJ4eK05CL9eqfrnug4cOG5cfO3aCl2VPnTqtr48N83hXd5bkK1BELzdo8DCr86hrV8/bZPjMJk1b6Gt5z/7q3FVPT502o9n9E0eWPXrsuHE7hw03v9+mqG2PEy+x3XUBAAhYtnXDAgDAB0+ePjW+jhvX/rHX589fqJ/VGN9VKlf0Mr1MmVJSvVoV/XruvAVW1zN4UH/d096U6incqJFHSvJz5y94SfVvK5VqzhAt3aCBxzhyplT09JAhA/XrTZu36jHtTPXt01MyZ8oob9+900MEqPH52rbrpKfVqf2Hxe32D8dPnJTDh4/q1+PGjLKY5l5la1A98JVFi5dYXE+WzJmkWVOvEfTZsmXVUfrKydOnzabt2LFLHj56pF+PGDHES3p11UvfUKfOYk85bXXq1Gl58OCBJEqUUEfk20NlLBgyeKDZ0BZK0qRJpEtnj+Nl9Zp1elxAW6g6NvQ8GDFssB4H0VSYMGFk7OiR+ln18l+ydLlxmurtroaD0MsOH2J1zESVNlJl2PDO0GEjpWOnLvr1mNEj5K9OHcS31HdHUUNHhA5tOeFVwgQJvNSdb6lsDGoYC5URYcGCOXqMR2d/XwAAAADAv6hMfLly5rA63fNwiaYyZcooJUuW0K937dpj1+e3btVc0qdP5+X9Zv9lqFP3aVRmPP9a96JFHpkO0qRJLW3aeGQYMKUywDVp3FDs9e6/a9fMmTNanUddu5qaNWuOviZXQzmMHDHM4tB1fXr31EP2PXnyVLZu2+6UZRcsWKSfU6ZIobPoeaaOGzW8AQAgaCIgAADgFB8//EgTbu9Y2epi5PqNG/q1SqVmTY3q1fSzanA1HffOQDVI5smT2+KyyZImMV4I2tqQaur1mzdy/PgJ/bpy5QpW58uZI7seCkGlLFcNh6bChg0rM6ZPkYgRIuhG1iK/lNTjuqlGVhXIEFB27dqtn1Xqc5XGzhrDtGPHPOrBsyJFCltd1lD/L56bj2N3+MgR40V46lSpLC6bJ3cus7ENHWVPOW2lAkEUNRyBvX75pYhEihTR4rTKlSoah9jwfHxZc+jwYf0cL148yZcvr8V54sWLK/nz5/OY/5DH/MruPfv0sxoWQwXl2EOl3ldpCYcOG6Eb2OfNmSl161hO0++TdGnT6uc1a9fph1q3s6kbI92699JBBZMnjZcc2bP5yfcFAAAAAPxLiRLFbLrvsWzZCunavac0bNRMav1RV36vVUc/Tp48pee5e89rmntHrsNjxoyphy9Qnr947m/rNtyLKF+ujNWA8kqVrN/7sfXadfjwUXrYAlsYgi2KFf/F6j0B1WlCdWbwfK3pyLKHDnvURYUKZa0OvVfF0xADAICgw3KXKgAAfMm0t/Hr12/sqr/79+8bX6dObblR2NBobODm5iZJkiQ2mx45ciSrFy/hTcag//LF9xkC7ty+oxv5lYULl8i6dRv0a3d3j+lq7HDTZ+XRo8de1pMyZQoZOnSQtGrdTt68eaODKGZMm6yzCwSUGzdv6WdV9Dp1G1jdLkM2CEOPfs+iRjXPzGAqfPjwFuv+/n03/ZwyRXJvy5giRXKrn+tb9pTTVps3b9HPpUuXtLN0IqlSprA6LXbsWDqDgDp2DHXnE8N8qa307jdIkyaVHlNQfbcM7t69a7yZYW+v+/ETJusgHBUos3zZYslrJWjHFr/VrCFTp82QixcvSf0GTSRatGiSL29uyZkzhxQqVNBL471vXbh4SRo1bq4DDXr36i6VKlbws+8LAAAAAPiX+PHjezt9xYqV0vnv7vLq1Stv53v79q3Tr8NdXcPr9dp7HW7Pug3XvSlSWL/+9uk+hXe6de0su/fslTNnz0nBwsUkRfLkkidvbt3bvnixomZZ6Dxfa544cVJq16lv9Vrz0qXL+vUjk2tNR5Y13JNLmTKlXfcpAACBGwEBAACnUOmyVc931WP56tWrdq3j46dPxtcu3mQZME1J/uHjj8wE/sGQqlzZf+CgTcuodG3epY4zRGjHcWLvd3sYyqOyFWzYuNnu7bLHp8+f9XPYsN5nlwjnYl/2Cf/k9uCBnD5zVvdAKFggv93r8SnThuplrwICbN0Phu+Xj+t1Ce/lu2V4bQiUsEfsWLF0QMC7d+91lg1HAgLUNmxYt0pGjxkvS5cul0ePH+tj1nDcqpsUgwb1l+LFfvH1uh8/fiK1/qijbxb98cfv0r5dm0D3fQEAAAAAe4QO7TWFvIHKEtesRWvdYJwsWVIdGK06M6hOF2HDhNXzzJ4zT7Zs3WbWCSIo+/TJcC/CY/sssTcLpmHIge1bN8qwEaNky5ZtOiumeixatEQH25csUVwPm2g6bIDhWlM12hsa7r1jeu3uyLKGuvBue30aIhAAEHgREAAAcAp1UZA9e1Y5dOiIjn5Wveit9dK3JkqUH9Hcz54/l+TJk1mc79mzZxaX8Q+mEeejRg6TeHHj+riMGufcUg/k3n36GS+2nj17Li1bt5XlSxc5PO65vaL+V5fZsmYxjlHvHd/uX+9EjhRZP7946X2K/ufP7Esd6J82b/LIDlCsWFFvbyr45Lk3wxWonusvX74y228+iRI5svG75Z2n/32/TL9b0f7LAPLkyROx1x9//Kaf+/UfJL16/0++ff0mbdu2snt9qnx9+/TUj8tXruhUhwcOHNSN81evXddpLdeuWamHmrDVhw8f5I/a9eTu3XtSqGABGT1yWKD8vgAAAACAs02dPlM39OfOnUtW/7vcYsPwqtVrglXFq2AHde398uVLq/P4dA3tk/Tp08mcWdPl06dPcvLUaX3tumv3btm9e68OrqhcpYbs27PDGICv7js9ffpMmjRuKMV+KWpTBx0DR5Y11IUKeverugAABBwCAgAATlPz1xo6IODOnbuyes06qWrD2GIqo4BKnZYzR3ZJniypvuBUF0lHjx7TKdQsOXLkqLGBzdp48/YIIT43xCdPlkynPFe9nNUwCfakhFeNjo2bNNc9hvPlzSM9e3SVylV/lR07dsmkyVOlVcvmlsvnx4ECmTJl1M+PHj+RUqVK+GtggkpTr5w5c1Y3docK5bXXwvv37+XS5StW1xFQgRSebdq8VT+XcWC4AOX4iZNWp509e05/d5S0adPYtD7DfBcuXNDHrzqOvft+pTNZb6aMGfTz+QsX9Y0S0yFCfEP1tg8VKrT06dtP+vYbIN++f5MO7duKo9KkTq0ff/7xu755UbJUeblx86bMm7/Q5oAAdeOrZet2OrWiyjAwd84MCRMmTKD8vgAAAACAsxl6lNeoXtVqL3HVoB2cqOvIg4cO6+vARg09Uux7pqY5g6pTlSlPPVq3aq4D2itUqiY3b96SnTt3S7lyZfR8GTNmkF279uiONr695+TIsmnTpJEDBw/pjH6NG3kMi+eZCmYAAARNdFUCADjNH7V+k6RJk+jXnbt01b12vfP27Ttp2Kip7Nu333hxVKhQAf169ux5OjDAs69fv8q0GbP0a9WYHilSRKeV3yW8R+qzjx8/6UZpS1SP73JlPS7Sxo+fKF++fPH15/To2UdfaKtG1alTJ0q+fHmlS+eOelr/AYPl9Okz3pZPNeb6hbJlS+vtU2PoLV6yTPxT8eIeqd1VNPq//662OM/8BYu8Tbvu1/VjC/XZe/ft18EqKvWfI1RQzIkTpyxOm/7fdyBBgvi6t4EtShQvphutP3z4KHPmzrM4z9Zt2+Xq1Wv6dcmSP8pfukwp45Ago0aPE0e0ad1CBg74n/F4Hz5ilDhTtGjRJE8ejyCAZ09/ZBPxyYCBg2X16rUSI0Z0WbJ4gY9BDwH5fQEAAAAAv6J6mFuyefNWuXLFviEiAyvDvYi16zbo4eMsmTlzjp98dv78+STyf5n8DJn6lCqVPTrXLF22Qu7du+erdTqyrOEewLr1G/RQiJZMmzbDV+sEAAQeBAQAAJxGNY7NnT1DXF3D64bdMmUrydRpM+TNm7dm86lG9DVr10nhosW9jL3dvm1r3WipxlRr1LiZWdq212/eSNNmrYxR6x06ON6z2FTSJB7BDCoYYP/+g1bn+7vLX3p8eBUZ/1ut2sYGVM/buGv3Hhk02DzluLqwmjN3vn49ZvRw4zhxHTu0kwL58+kG1yZNW1ps1DaUT43rZ08ggk/ix4snLVs09ShPpy4yZep0nc3As4cPH+ltUOPfOYuKRDdciP/VpZsedsLUhg2bpF//gd6uw6/rxxYq7Z8KWsidO6fEiBHD4fU1aNRELly4aPxbRfmPGTve2ADdulULm1PRp0qVUsqXL6tfDxg4RP5Zucpsuqq3lq08vlMqyKBM6VJmx4ahh8CEiZOl/4BBXo7Rp0+fyvgJk/WzT1o0bypDh3jsz8FDhuuHb8ycNUdWrV7r5dxiyKyweYtHloYMGWwLlli0eKmMHjNen8Pmz52lx8sMzN8XAAAAAHC27NmyGgPQVfY+U5s2bZHmLdsEu0qvU/tP3Sj/9u1bqV23gdx3czNOU/dnuvfoLXv27rNr3er6XQ0VefDgIS+dTtTf6hry9evX+u8MGdIbp9X6vaa+JldlqlSlhr63ZC1z4NBhI80a7x1ZtvaftXRgvLrWr127vllAgeqw81fnrjqbAgAgaGLIAACAU6k02mtXr5Q69RrpnrPduvfS44WnS5dW97xVDXjXrl2XV688xj9PmDCBFCpU0CxCulvXzrohXQULZMiUTbJlzaobPU+eOmVshOzUsZ1N46H5RvLkyXQ5L168JDVq1pKsWbNI9GjR9LTSpUpIgwb1jPPNmT1d6jdoolOx5clXSFIkTy6JEieUL5+/6AZAtwduuid27NixpHu3Lno5dWHZrv1f+nX9enWkUsUKxs9W2zdlygQpXKSEXLt+Xf7u1kMmjBttVj7VmDtj5mw5dfqMZMmaS9KkSW1M4zdm9AiJGzeOw3XQo3tXuXfvvqz451994at6TadLl06iRIksz589l0ePHsvDR490evXevbrrVOnOMmrEUCldpqJef9VqNSV16lQSP348uXvnng4QUWPGJ0yYUAdghArltRHcP+rH5uECSv1oTLdXjhzZdWrCQkWKS5bMmSRqtKhy6eJlXT+KCqBQ4wL6to4vX76i67BJ0xZ6/6rGb7Vf1XGvxIoVU2ZMn+xl2Aa1v9V3V41xqBrPVbBPxowZJbyLi9y9e0/u3L2rM3hUrvTjuPaOKnuokKGk89/ddJaA79+/6ePPFlu3btflCB06tD5G4sWLKy4u4cXt/n25eu268dyiAg9soTKaKDGiR5cxYyeIqIcFqk4WLpgTKL4vAAAAAOBMrVu3lFWr1+hh2H4pXlqnn1f3cVRK+9u374iLi4tky5olWA0boK5/R40cJk2btZRjx45L9hx59b0g1/Dh9fCWqi5y5cqpM/gp6hrWNwEBKqBePSJGiCDx1LVr3Li6A4O67/PkiUcwffVqVSVH9mzG5dTQdYsXzpXqNWrp+apV/03ixI6tg/xDhQ4tjx49kgcPHhrvq1WtWskpy6pODWPHjJCGjZrp+yrZc+aTbNmy6mt+VReqw45pXQAAghYCAgAATqcuGA4d2COzZs2RxUuX6QZIFX1sSo3RXbv2n9Kgfl2JGDGC2bS/OnWQlClTyuAhw3TDpRrDzEA1vHf9+y+pXr2qn+y56VMnSdPmrXSvbHUxaJA4cSKz+VQwwu6dW2XY8JGydt163WCtHgaqp/EvvxQxNvqrC8FmzVrpi0nV0G1ImW4qQfz4Mm7sSKlTt6EsWrREf0a1qpWN04sULiQ9uv+te4irRkZDw7Dy/r1z0uSrBs9pUyfpdPfjJ06Wc+fO6/HjTMWPH18HSJQq5bvx6HySKFEi2bhhjXTq/LceP0+lIjSkI1TDQwwfNlgHmKhjQmVo8Mw/6sc7qtF361aPXuClyzheN+XLlZG2bVpKz1599cW4gboJowJKVAOzrdkBDGLGjCmbN67VGQKWLF2mb+qoh+HGgRqzsF/fXnpfeKaO6UUL5+reIhMnTdEN4UeOHDVOVzcZatasITFj2p4ZoWHDehIqdCjdw37kqLHy9es36dO7h4/LNW7cQFxdXWXHzl1y585d/TAIH95Fp0ns3auH3l5bfP7skVHiwcOH+mGN5yCJgPy+AAAAAIAzpUubRpYvXSTtO3TWjcmm93FUQ7C6j7Fs2YpgFRCgqPsuqsG+W49eOvjB0OBtuPbu1Km9ZMqcQ78XMZL5/SvvqOvF//XtLZs3b5EjR4/pexmmGSbjxYsnzZo0klatmntZVl2Tb9u2UcaNm6CHT3z0+LF+GKjMmlmzZJbSpUtJ/HjxnbZsxQrlZcni+dK1a099j8tQF6qzRe0//5C+fXpIytQZbK4DAEDgEcJd3b0GAMAPqahn1YP45auXuhFPpXa3tbf2rVu39bLq31WiRAm9TeWtUp2dPXNOwrmEk6JFClucR2UY2Ldvv35dtGhhYw9yzwwNpSr9u/rsxEkS64tjS1QaOTWMwbPnz3XkdJw4cf7rsewxpr2iIqkPHz5qTGOuerpbs2/fAXn37p1EjhxJ8uXL62W6KpPqzf38xQv5+uWrfq9QoQK6bm2hxqV/8uSJJE2WRNKkTu3tvGoMvRs3b+oG9ZgxYuhtixMntsV5Vcr5V69e64AHa/tJBVqo/anqJ3PmTN7uy+vXbkjIkCEkefLken4lfYasuqFfBW5YCwrxqX6cWU5TR48dl9JlKkjyZMnk2NEDYi9L5bt85YqO4ncJF04yZMggkSJ5DYjw7f5VKf/Udr54+VIHWKRLm9bb9Xp248ZNuX/fTWdrSJAgge6R77nB3Nr2eHbs+Al59t84lfny55XIkSLZVAaVkcDN7YHORvL+wwd9jKrPMf3u2VI3KuOACtrxiQrAMIyr6Oj3BQAAAACcRV2LnDx5yph50fTaTl0j797tMSxfwYIFJEIE7+8dqHsg6hpUXWupnvLJkiUzXtdcvHRZ7ty+o/9WPelNlzEMk5YnTy6det63n6/S23/6+ElfgxvuAfj1uj27cPGSPHz4UCJFiiTp06XT61PXq6VKl9fXg7duXPHSqcUW6l7Uvfv3dEZJRQ0fqbJPqsZ5n6jtV9n6DMvGjhNLBxPYct3syLJqXz948EDfL1B1obbbdF/kzZtbZ3IEAAQNBAQAAIAgYePGzfJnnfr6gvnUicMWe7EHJJUuftTocTpNvaUMEAAAAAAAIGhp3baDzuKohvLbuWNLQBcHAAC7+C7PLAAAgB9R4+iNGz9Jnj71GEfPczCAughXihf/JdAFAygbN3ncGChTulRAFwUAAAAAANjg+ImTeihIlUXPlMr8NmjwMB0MoNSrV4f6BAAEWWQIAAAAgYJK9Rc/YTKdhk8ND6FS6KkU9FeuXNXDBCixY8eSLZvWS+LEgSsgQKXNU2nn1bMKWAgdOnRAFwkAAAAAAPjgn5WrpEnTFuLqGl4SJ06sh7h8//6DnD9/Xqf6V9R1/tLFC/T9CgAAgiICAgAAQKCgxnDv13+QLF26XB49fmw2LWzYsFKxQnnp07u7JEyYMMDKCAAAAAAAgo/bt+9In//1ly1btumOCqZixowhjRs1lA7t20iYMGECrIwAADiKgAAAABCoqF72993c5MGDh/LmzRuJFjWqpEuXVlxcXAK6aAAAAAAAIBhSwQD37t2Xhw8f6Q4LceLGltSpUkmIECECumgAADiMgAAAAAAAAAAAAAAAAIIhBr0BAAAAAAAAAAAAACAYIiAAAAAAAAAAAAAAAIBgiIAAAAAAAAAAAAAAAACCIQICAAAAAAAAAAAAAAAIhggIAAAAAAAAAAAAAAAgGCIgAAAAAAAAAAAAAACAYIiAAAAAAAAAAAAAAAAAgiECAgAAAAAAAAAAAAAACIYICAAAAAAAAAAAAAAAIBgiIAAAAAAAAAAAAAAAgGCIgAAAAAAAAAAAAAAAAIIhAgIAAAAAAAAAAAAAAAiGCAgAAAAAAAAAAAAAACAYIiAAAAAAAAAAAAAAAIBgiIAAAAAAAAAAAAAAAACCIQICAAAAAAAAAAAAAAAIhggIAAAAAAAAAAAAAAAgGCIgAAAAAAAAAAAAAACAYIiAAAAAAAAAAAAAAAAAgiECAgAAAAAAAAAAAAAACIYICAAAAAAAAAAAAAAAIBgiIAAAAAAAAAAAAAAAgGCIgAAAAAAAAAAAAAAAAIIhAgIAAAAAAAAAAAAAAAiGCAgAAAAAAAAAAAAAACAYIiAAAAAAAAAAAAAAAIBgiIAAAAAAAAAAAAAAAACCIQICAAAAAAAAAAAAAAAIhggIAAAAAAAAAAAAAAAgGCIgAAAAAAAAAAAAAACAYIiAAAAAAAAAAAAAAAAAgiECAgAAAAAAAAAAAAAACIYICAAAAAAAAAAAAAAAIBgiIAAAAAAAAAAAAAAAgGCIgAAAAAAAAAAAAAAAAIIhAgIAAAAAAAAAAAAAAAiGCAgAAAAAAAAAAAAAACAYIiAAAAAAAAAAAAAAAIBgiIAAAAAAAAAAAAAAAACCIQICAAAAAAAAAAAAAAAIhggIAAAAAAAAAAAAAAAgGCIgAAAAAAAAAAAAAACAYIiAAAAAAAAAAAAAAAAAgiECAgAAAAAAAAAAAAAACIYICAAAAAAAAAAAAAAAIBgiIAAAAAAAAAAAAAAAAAl+/g/MRB+yyMC1rgAAAABJRU5ErkJggg==" alt="k3_crossover" style="max-width:100%;height:auto;" />
````


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_5b067cbf8f58", "created_at": "2026-08-12T13:45:12+00:00", "title": "K3 final machine-readable report", "artifact": "k3-public-evidence/k3-final-report:v0", "artifact_type": "run-record"}
-->
**📦 Artifact** `k3-public-evidence/k3-final-report:v0` · run-record

https://huggingface.co/buckets/chupilka/repro-from-kepler-to-newton-artifacts#k3-public-evidence/k3-final-report:v0


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_ee12c07946d4", "created_at": "2026-08-12T13:45:12+00:00", "title": "K3 five-seed endpoint table", "artifact": "k3-public-evidence/k3-seed-sensitivity:v0", "artifact_type": "dataset"}
-->
**📦 Artifact** `k3-public-evidence/k3-seed-sensitivity:v0` · dataset

https://huggingface.co/buckets/chupilka/repro-from-kepler-to-newton-artifacts#k3-public-evidence/k3-seed-sensitivity:v0


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_b94dd0639d72", "created_at": "2026-08-12T13:45:12+00:00", "title": "K3 final figure file", "artifact": "k3-public-evidence/k3-crossover-figure:v0", "artifact_type": "figure"}
-->
**📦 Artifact** `k3-public-evidence/k3-crossover-figure:v0` · figure

https://huggingface.co/buckets/chupilka/repro-from-kepler-to-newton-artifacts#k3-public-evidence/k3-crossover-figure:v0


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_0fc18ef3a90c", "created_at": "2026-08-12T13:45:12+00:00", "title": "K3 deterministic public evidence bundle", "artifact": "k3-public-evidence/k3-public-evidence-bundle:v0", "artifact_type": "evidence-bundle"}
-->
**📦 Artifact** `k3-public-evidence/k3-public-evidence-bundle:v0` · evidence-bundle

https://huggingface.co/buckets/chupilka/repro-from-kepler-to-newton-artifacts#k3-public-evidence/k3-public-evidence-bundle:v0


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_71dfd887e41d", "created_at": "2026-08-12T13:45:12+00:00", "title": "K3 final verdict — consistent non-support", "pinned": true, "pinned_at": "2026-08-12T13:45:13+00:00"}
-->
# K3 FINAL VERDICT — **INCONCLUSIVE**

**Classification: `consistent_non_support`.** The claimed direction appears, but its magnitude never reaches the preregistered support threshold.

The full seven-block curve was run at seed 1. Under the paper-style in-sample probe, the Newtonian family falls from R² `0.9995461566` at context 2 to `0.8793672112` at context 100, a directional gap of `0.1201789454`. The Keplerian family rises from `0.9612125080` to `0.9994287106`, a gap of `0.0382162026`. Both are below the sealed materiality threshold `0.20`.

The prospective sensitivity extension repeated **only contexts 2 and 100** across seeds 1–5. Every seed moved in the claimed direction, but Newtonian gaps ranged `0.0499287982`–`0.1201789454` and Keplerian gaps `0.0278236795`–`0.0382162026`. Seed classifications: **0 support / 0 refutation / 5 inconclusive**. The result is not seed-sensitive under this fixed set.

The final report was independently regenerated in two fresh CPU processes with exact byte agreement; ten endpoint bundles each passed 8 producer and 8 fresh-verifier checks. Frozen sensitivity config SHA-256: `94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d`. Authenticated sensitivity report SHA-256: `d9eebb677b47196d4fe822c8d988bbae2a330601e3c1dd66c1c60f570442bbb0`. Compact report SHA-256: `4ac828dbef0ef6584a8d50c0209a61edd2b4a98280757f876bc92e9deb302f89`.

**Scope.** The seven-point transition shape is seed 1 only; the five-seed extension covers endpoints only. The primary probe reproduces Figure 6c's fit-and-score-on-the-same-activations procedure and is not a causal or out-of-sample test. The stricter held-out probe remains secondary and non-verdict-bearing under the sealed protocol. Therefore K3 is neither supported nor refuted: the observed pattern is suggestive but too small for the preregistered claim.
