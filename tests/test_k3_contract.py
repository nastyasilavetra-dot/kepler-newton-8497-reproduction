from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import replace
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).parents[1]
CONFIG = PROJECT_ROOT / "configs" / "k3_context.json"
PROTOCOL = PROJECT_ROOT / "references" / "k3_protocol.md"


def _contract_module():
    return importlib.import_module("kepler_newton_repro.k3_contract")


def test_contract_reconstructs_exact_fixed_confirmatory_training_run() -> None:
    run = (
        _contract_module()
        .load_k3_contract(CONFIG)
        .confirmatory_run(block_size=20, device="cuda")
    )

    assert run.run_kind == "confirmatory"
    assert run.block_size == 20
    assert run.device == "cuda"
    assert run.num_trajectories == 10000
    assert run.num_points_per_trajectory == 100
    assert run.noise_scale == 0.1
    assert (run.n_layer, run.n_head, run.n_embd) == (2, 1, 32)
    assert run.input_dim == 2
    assert run.attention_alpha == 0.0
    assert run.bias is True
    assert run.dropout == 0.0
    assert run.n_steps == 20001
    assert run.learning_rate == 0.001
    assert run.lr_drop_step == 10000
    assert run.lr_multiplier == 0.1
    assert run.probe_frequency == 100
    assert run.loss_mask == "all"
    assert run.base_batch_size == 128
    assert run.effective_batch_size == 640
    assert run.optimizer == "torch.optim.AdamW"
    assert run.optimizer_betas == (0.9, 0.999)
    assert run.optimizer_epsilon == 1e-8
    assert run.weight_decay == 0.0
    assert run.seed == 1


def test_contract_reconstructs_exact_non_verdict_smoke_run() -> None:
    run = _contract_module().load_k3_contract(CONFIG).smoke_run(device="cpu")

    assert run.run_kind == "smoke"
    assert run.block_size == 20
    assert run.device == "cpu"
    assert run.num_trajectories == 64
    assert run.num_points_per_trajectory == 100
    assert run.noise_scale == 0.1
    assert (run.n_layer, run.n_head, run.n_embd) == (2, 1, 32)
    assert run.input_dim == 2
    assert run.attention_alpha == 0.0
    assert run.bias is True
    assert run.dropout == 0.0
    assert run.n_steps == 51
    assert run.learning_rate == 0.001
    assert run.lr_drop_step == 25
    assert run.lr_multiplier == 0.1
    assert run.probe_frequency == 50
    assert run.loss_mask == "all"
    assert run.base_batch_size == 16
    assert run.effective_batch_size == 80
    assert run.optimizer == "torch.optim.AdamW"
    assert run.optimizer_betas == (0.9, 0.999)
    assert run.optimizer_epsilon == 1e-8
    assert run.weight_decay == 0.0
    assert run.seed == 1
    assert run.supports_claim_verdict is False


def test_contract_seals_grid_endpoints_and_thresholds() -> None:
    contract = _contract_module().load_k3_contract(CONFIG)

    assert contract.block_sizes == (1, 2, 5, 10, 20, 50, 100)
    assert contract.newtonian_endpoint == 2
    assert contract.keplerian_endpoint == 100
    assert contract.high_threshold == 0.90
    assert contract.absence_threshold == 0.50
    assert contract.crossover_gap_threshold == 0.20


def test_contract_seals_exact_config_to_upstream_probe_aliases() -> None:
    contract = _contract_module().load_k3_contract(CONFIG)

    assert dict(contract.probe_aliases) == {
        "force_magnitude": "F_magnitude",
        "force_x": "Fx",
        "force_y": "Fy",
        "semi_major_axis": "a",
        "semi_minor_axis": "b",
        "lrl_x": "LRL_x",
        "lrl_y": "LRL_y",
    }


def test_contract_seals_exact_thirteen_hook_inventory_for_two_layers() -> None:
    contract = _contract_module().load_k3_contract(CONFIG)

    assert contract.hook_inventory == (
        "block_0_attn_output",
        "block_0_after_attn_merge",
        "block_0_mlp_output",
        "block_0_after_mlp_merge",
        "block_0_mlp_hidden",
        "block_1_attn_output",
        "block_1_after_attn_merge",
        "block_1_mlp_output",
        "block_1_after_mlp_merge",
        "block_1_mlp_hidden",
        "input_embed",
        "after_pos_emb",
        "after_ln_f",
    )
    assert len(contract.hook_inventory) == 13


def test_contract_rejects_noncanonical_runtime_selectors() -> None:
    module = _contract_module()
    contract = module.load_k3_contract(CONFIG)

    with pytest.raises(module.K3ConfigError, match="canonical block size"):
        contract.confirmatory_run(block_size=3, device="cuda")
    for non_integer in (True, 1.0, 2.0):
        with pytest.raises(module.K3ConfigError, match="exact integer"):
            contract.confirmatory_run(block_size=non_integer, device="cuda")
    with pytest.raises(module.K3ConfigError, match="device must be 'cuda'"):
        contract.confirmatory_run(block_size=20, device="cpu")


def test_forged_contract_and_run_config_fail_authentication() -> None:
    module = _contract_module()
    contract = module.load_k3_contract(CONFIG)
    forged_contract = replace(
        contract,
        source_config_sha256="0" * 64,
        block_sizes=(3,),
    )

    with pytest.raises(module.K3ConfigError, match="contract authenticity"):
        forged_contract.confirmatory_run(block_size=3, device="cuda")

    class EqualityTrap:
        def __eq__(self, other: object) -> bool:
            return True

        def __contains__(self, item: object) -> bool:
            return True

    equality_forged_contract = replace(contract, block_sizes=EqualityTrap())
    with pytest.raises(module.K3ConfigError, match="contract authenticity"):
        equality_forged_contract.confirmatory_run(block_size=3, device="cuda")

    run = contract.confirmatory_run(block_size=20, device="cuda")
    for forged_run in (
        replace(run, block_size=3),
        replace(run, num_trajectories=10000.0),
        replace(run, bias=1),
    ):
        with pytest.raises(module.K3ConfigError, match="run config authentication"):
            module.authenticate_k3_run_config(forged_run, source_config_path=CONFIG)

    with pytest.raises(TypeError):
        replace(run, supports_claim_verdict=True)


def test_individual_confirmatory_run_cannot_issue_claim_verdict() -> None:
    run = (
        _contract_module()
        .load_k3_contract(CONFIG)
        .confirmatory_run(block_size=20, device="cuda")
    )

    assert run.supports_claim_verdict is False


def test_contract_seals_held_out_layer_selection_without_test_peeking() -> None:
    contract = _contract_module().load_k3_contract(CONFIG)

    assert contract.held_out_layer_selection == "training_r2_last"
    assert contract.held_out_layer_selection_uses_held_out_scores is False
    assert contract.held_out_role == "secondary_non_verdict_bearing"


def test_protocol_embeds_final_config_digest_and_verifier_boundary() -> None:
    config_sha256 = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    protocol = PROTOCOL.read_text()
    normalized_protocol = " ".join(protocol.split())

    assert f"**Canonical config SHA-256:** `{config_sha256}`" in protocol
    assert "Final-step probe tables are independently recomputed" in protocol
    assert "Historical probe curves are descriptive producer evidence" in protocol
    assert "no held-out score participates" in protocol
    assert "secondary and non-verdict-bearing" in protocol
    assert "complete run config is re-authenticated" in normalized_protocol
    assert "`supports_claim_verdict` is descriptive" in normalized_protocol
    assert "only the authenticated seven-source aggregate" in normalized_protocol
    assert "atomic no-replace rename" in normalized_protocol
    assert (
        "Euler-error arrays are retained as generator diagnostics"
        in normalized_protocol
    )
    assert "`dataset_manifest.json` and `preparation.json` seal" in normalized_protocol


def test_contract_rejects_byte_mutated_canonical_config(tmp_path: Path) -> None:
    module = _contract_module()
    mutated = json.loads(CONFIG.read_text())
    mutated["title"] = "tampered title"
    path = tmp_path / "k3_context.json"
    path.write_text(json.dumps(mutated, indent=2) + "\n")

    with pytest.raises(module.K3ConfigError, match="SHA-256"):
        module.load_k3_contract(path)


def test_sensitivity_contract_authorizes_only_five_endpoint_seed_runs() -> None:
    module = _contract_module()
    sensitivity_config = PROJECT_ROOT / "configs" / "k3_seed_sensitivity.json"

    contract = module.load_k3_sensitivity_contract(sensitivity_config)

    assert contract.block_sizes == (2, 100)
    assert contract.seeds == (1, 2, 3, 4, 5)
    assert contract.parent_run_id == "k3-confirmatory-20260811t105710z-65ed122"
    assert contract.parent_project_commit == "65ed122b8a5c89a61e6a33c978a2cc954b9d0712"
    assert contract.parent_project_bundle_sha256 == (
        "55f6d4cbe75699e89ec3bd1b0df567473358733ff8ee2deec3d4890172fab154"
    )
    parent_artifacts = dict(contract.parent_endpoint_artifact_sha256)
    assert dict(parent_artifacts[2]) == {
        "artifacts.json": "0c083116430ec28476a4083cf53499b5bdf9a1637d313238e4c304c41be15472",
        "checkpoint.pt": "2d62bed1877105cc2073914ac7671c24533bb4ab86e449e2280089d4c4a7e24d",
        "config.json": "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e",
        "diagnostic.png": "19e06bc441173b8ce695a44330d697fe725199782c6619695bb7c9f0d06f578d",
        "evidence.npz": "aa74f2c25aae3e887dc652f2d652aa14195b33f83ac7a0adc76ba352fde3591f",
        "summary.json": "1bf1e31db2d89e9ad23a346962b20c6890d8a7d76a39234314ead991ce043038",
    }
    run = contract.sensitivity_run(block_size=2, seed=3, device="cuda")
    assert run.run_kind == "sensitivity"
    assert run.block_size == 2
    assert run.seed == 3
    assert run.source_config_sha256 == hashlib.sha256(
        sensitivity_config.read_bytes()
    ).hexdigest()
    assert run.supports_claim_verdict is False


@pytest.mark.parametrize(
    ("block_size", "seed", "device"),
    [
        (1, 1, "cuda"),
        (20, 1, "cuda"),
        (2, 0, "cuda"),
        (2, 6, "cuda"),
        (True, 1, "cuda"),
        (2.0, 1, "cuda"),
        (2, True, "cuda"),
        (2, 1.0, "cuda"),
        (2, 1, "cpu"),
    ],
)
def test_sensitivity_contract_rejects_off_grid_selectors(
    block_size: object, seed: object, device: object
) -> None:
    module = _contract_module()
    contract = module.load_k3_sensitivity_contract(
        PROJECT_ROOT / "configs" / "k3_seed_sensitivity.json"
    )

    with pytest.raises(module.K3ConfigError):
        contract.sensitivity_run(
            block_size=block_size,
            seed=seed,
            device=device,
        )


def test_sensitivity_run_authenticates_only_against_its_sealed_source() -> None:
    module = _contract_module()
    sensitivity_config = PROJECT_ROOT / "configs" / "k3_seed_sensitivity.json"
    run = module.load_k3_sensitivity_contract(sensitivity_config).sensitivity_run(
        block_size=100, seed=4, device="cuda"
    )

    assert module.authenticate_k3_run_config(
        run, source_config_path=sensitivity_config
    ) == run
    with pytest.raises(module.K3ConfigError, match="authentication"):
        module.authenticate_k3_run_config(
            replace(run, seed=6), source_config_path=sensitivity_config
        )
