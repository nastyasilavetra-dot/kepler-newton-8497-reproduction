from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import zipfile
from argparse import Namespace
from pathlib import Path
from types import ModuleType

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "build_k3_public_evidence.py"
FIXTURE_ROOT = PROJECT_ROOT / "tests/fixtures/k3_public_evidence"
ORIGINAL_AGGREGATE = FIXTURE_ROOT / "original_aggregate.json"
SENSITIVITY_REPORT = FIXTURE_ROOT / "sensitivity_report.json"
FINAL_LEDGER = FIXTURE_ROOT / "final_ledger.json"
SENSITIVITY_CONFIG = PROJECT_ROOT / "configs/k3_seed_sensitivity.json"
PROTOCOL = PROJECT_ROOT / "references/k3_protocol.md"
PRODUCER_RECEIPT = FIXTURE_ROOT / "producer_receipt.json"
VERIFIER_RECEIPT = FIXTURE_ROOT / "verifier_receipt.json"
RECEIPTS_DIR = FIXTURE_ROOT / "receipts"

EXPECTED_CONFIG_SHA256 = (
    "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d"
)
EXPECTED_REPORT_SHA256 = (
    "d9eebb677b47196d4fe822c8d988bbae2a330601e3c1dd66c1c60f570442bbb0"
)
EXPECTED_PROTOCOL_DOCUMENT_SHA256 = (
    "630b438b86174797a0bf506ce2be3a9797b50ded56c1ebf48205707a5c0bbe7b"
)
EXPECTED_DECISION_CONTRACT_SHA256 = (
    "5d08b386060255ddb3515daa9820a0bc41d3550e9e769599bb227b38bd3c86dc"
)
EXPECTED_OUTPUTS = {
    "artifacts.json",
    "k3_crossover.png",
    "k3_final_report.json",
    "k3_public_evidence_bundle.zip",
    "k3_seed_sensitivity.csv",
}
EXPECTED_OUTPUT_SHA256 = {
    "artifacts.json": "85317ebc9e4008d3e68ded9e79cf87f3871ebb2bcbc26cef63c78d5e87a658f7",
    "k3_crossover.png": "bf2ab108095de2eb1224feefe493a88b82fe704369600a52db667e72b50e7256",
    "k3_final_report.json": "4ac828dbef0ef6584a8d50c0209a61edd2b4a98280757f876bc92e9deb302f89",
    "k3_public_evidence_bundle.zip": "7fa06511137266e4a131602b22c4420f3b1b3064e927c06a20fdce93a93655b7",
    "k3_seed_sensitivity.csv": "0f4f08a250a35c0dcf044bffa303e025be04f050edf70146a4dcae981b601b96",
}
EXPECTED_BUNDLE_MEMBERS = {
    "MANIFEST.json",
    "README.txt",
    "final_producer_receipt.json",
    "final_verifier_receipt.json",
    "k3_crossover.png",
    "k3_final_evidence_ledger.json",
    "k3_final_report.json",
    "k3_original_aggregate_summary.json",
    "k3_protocol.md",
    "k3_seed_sensitivity.csv",
    "k3_seed_sensitivity_config.json",
    "k3_seed_sensitivity_final.json",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_k3_public_evidence", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(output_dir: Path) -> Namespace:
    return Namespace(
        original_aggregate=ORIGINAL_AGGREGATE,
        sensitivity_report=SENSITIVITY_REPORT,
        final_ledger=FINAL_LEDGER,
        sensitivity_config=SENSITIVITY_CONFIG,
        protocol=PROTOCOL,
        producer_receipt=PRODUCER_RECEIPT,
        verifier_receipt=VERIFIER_RECEIPT,
        receipts_dir=RECEIPTS_DIR,
        output_dir=output_dir,
    )


def _run(
    output_dir: Path,
    *,
    original_aggregate: Path = ORIGINAL_AGGREGATE,
    final_ledger: Path = FINAL_LEDGER,
    producer_receipt: Path = PRODUCER_RECEIPT,
    verifier_receipt: Path = VERIFIER_RECEIPT,
    receipts_dir: Path = RECEIPTS_DIR,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--original-aggregate",
            str(original_aggregate),
            "--sensitivity-report",
            str(SENSITIVITY_REPORT),
            "--final-ledger",
            str(final_ledger),
            "--sensitivity-config",
            str(SENSITIVITY_CONFIG),
            "--protocol",
            str(PROTOCOL),
            "--producer-receipt",
            str(producer_receipt),
            "--verifier-receipt",
            str(verifier_receipt),
            "--receipts-dir",
            str(receipts_dir),
            "--output-dir",
            str(output_dir),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_public_k3_bundle_rejects_self_consistent_forged_parent(
    tmp_path: Path,
) -> None:
    forged_original = tmp_path / "summary.json"
    original = json.loads(ORIGINAL_AGGREGATE.read_text(encoding="utf-8"))
    original["untrusted_replacement"] = True
    forged_original.write_text(
        json.dumps(original, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    forged_ledger = tmp_path / "ledger.json"
    ledger = json.loads(FINAL_LEDGER.read_text(encoding="utf-8"))
    ledger["artifact_sha256"]["summary.json"] = _sha256(forged_original)
    forged_ledger.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    result = _run(
        tmp_path / "output",
        original_aggregate=forged_original,
        final_ledger=forged_ledger,
    )

    assert result.returncode == 2
    assert "original aggregate SHA-256 mismatch" in result.stderr
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    ("source", "argument", "expected_message"),
    [
        (FINAL_LEDGER, "final_ledger", "final ledger SHA-256 mismatch"),
        (PRODUCER_RECEIPT, "producer_receipt", "producer receipt SHA-256 mismatch"),
        (VERIFIER_RECEIPT, "verifier_receipt", "verifier receipt SHA-256 mismatch"),
    ],
)
def test_public_k3_bundle_rejects_unpinned_verification_records(
    tmp_path: Path,
    source: Path,
    argument: str,
    expected_message: str,
) -> None:
    replacement = tmp_path / source.name
    value = json.loads(source.read_text(encoding="utf-8"))
    value["untrusted_replacement"] = True
    replacement.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    result = _run(tmp_path / "output", **{argument: replacement})

    assert result.returncode == 2
    assert expected_message in result.stderr
    assert not (tmp_path / "output").exists()


def test_public_k3_bundle_rejects_replaced_point_receipt(tmp_path: Path) -> None:
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    for source in RECEIPTS_DIR.glob("*.json"):
        (receipts / source.name).write_bytes(source.read_bytes())

    target = receipts / "producer-s3-b100.json"
    value = json.loads(target.read_text(encoding="utf-8"))
    value["untrusted_replacement"] = True
    target.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    result = _run(tmp_path / "output", receipts_dir=receipts)

    assert result.returncode == 2
    assert "point receipt manifest SHA-256 mismatch" in result.stderr
    assert not (tmp_path / "output").exists()


def test_public_k3_bundle_uses_one_immutable_input_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder()
    authenticated_protocol = PROTOCOL.read_bytes()
    original_read_bytes = Path.read_bytes
    protocol_reads = 0

    def replace_after_first_read(path: Path) -> bytes:
        nonlocal protocol_reads
        if path == PROTOCOL:
            protocol_reads += 1
            if protocol_reads > 1:
                return b"poisoned after authentication\n"
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", replace_after_first_read)
    output = tmp_path / "output"
    builder.build(_args(output))

    assert protocol_reads == 1
    with zipfile.ZipFile(output / "k3_public_evidence_bundle.zip") as archive:
        assert archive.read("k3_protocol.md") == authenticated_protocol
    report = json.loads((output / "k3_final_report.json").read_text(encoding="utf-8"))
    assert (
        report["hashes"]["protocol_document_sha256"]
        == EXPECTED_PROTOCOL_DOCUMENT_SHA256
    )


def test_public_k3_bundle_rejects_semantically_wrong_pinned_decision_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder()
    ledger_path = tmp_path / "ledger.json"
    ledger = json.loads(FINAL_LEDGER.read_text(encoding="utf-8"))
    ledger["decision_rule"]["minimum_crossover_gap"] = 0.1
    ledger_path.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(builder, "EXPECTED_FINAL_LEDGER_SHA256", _sha256(ledger_path))
    args = _args(tmp_path / "output")
    args.final_ledger = ledger_path

    with pytest.raises(builder.PublicEvidenceError, match="decision rule drift"):
        builder.build(args)

    assert not (tmp_path / "output").exists()


def test_public_k3_bundle_is_complete_and_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"

    first_run = _run(first)
    second_run = _run(second)

    assert first_run.returncode == 0, first_run.stderr
    assert second_run.returncode == 0, second_run.stderr
    assert {path.name for path in first.iterdir()} == EXPECTED_OUTPUTS
    assert {path.name for path in second.iterdir()} == EXPECTED_OUTPUTS

    report = json.loads((first / "k3_final_report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == {
        "classification": "consistent_non_support",
        "primary_k3_verdict": "inconclusive",
        "support_count": 0,
        "refutation_count": 0,
        "inconclusive_count": 5,
        "seed_sensitive": False,
    }
    assert report["seeds"] == [1, 2, 3, 4, 5]
    assert report["hashes"]["sensitivity_config_sha256"] == EXPECTED_CONFIG_SHA256
    assert report["hashes"]["sensitivity_report_sha256"] == EXPECTED_REPORT_SHA256
    assert (
        report["hashes"]["protocol_document_sha256"]
        == EXPECTED_PROTOCOL_DOCUMENT_SHA256
    )
    assert (
        report["hashes"]["decision_contract_identifier_sha256"]
        == EXPECTED_DECISION_CONTRACT_SHA256
    )
    assert report["decision_rule"]["minimum_crossover_gap"] == 0.2
    assert len(report["seed_results"]) == 5
    assert all(row["verdict"] == "inconclusive" for row in report["seed_results"])

    with (first / "k3_seed_sensitivity.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["seed"]) for row in rows] == [1, 2, 3, 4, 5]
    assert {row["verdict"] for row in rows} == {"inconclusive"}

    figure = first / "k3_crossover.png"
    assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert figure.stat().st_size > 20_000
    with Image.open(figure).convert("RGB") as image:
        bottom_strip = image.crop((0, image.height - 4, image.width, image.height))
        assert set(bottom_strip.tobytes()) == {255}

    with zipfile.ZipFile(first / "k3_public_evidence_bundle.zip") as archive:
        assert set(archive.namelist()) == EXPECTED_BUNDLE_MEMBERS
        manifest = json.loads(archive.read("MANIFEST.json"))
        assert set(manifest["files"]) == EXPECTED_BUNDLE_MEMBERS - {"MANIFEST.json"}
        for name, metadata in manifest["files"].items():
            payload = archive.read(name)
            assert len(payload) == metadata["bytes"]
            assert hashlib.sha256(payload).hexdigest() == metadata["sha256"]

    first_hashes = {name: _sha256(first / name) for name in EXPECTED_OUTPUTS}
    second_hashes = {name: _sha256(second / name) for name in EXPECTED_OUTPUTS}
    assert first_hashes == second_hashes == EXPECTED_OUTPUT_SHA256

    artifacts = json.loads((first / "artifacts.json").read_text(encoding="utf-8"))
    assert set(artifacts["files"]) == EXPECTED_OUTPUTS - {"artifacts.json"}
    for name, metadata in artifacts["files"].items():
        path = first / name
        assert path.stat().st_size == metadata["bytes"]
        assert _sha256(path) == metadata["sha256"]
