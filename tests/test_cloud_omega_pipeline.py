"""
Project Armstrong — Phase 4 Step 4.2 Cloud Omega RL & Gen-2/Gen-3 Cut Pipeline Test Suite.

Verifies:
  1. `bash -n scripts/11_launch_cloud_omega_rl.sh` syntax, executability, and compliance.
  2. `bash scripts/11_launch_cloud_omega_rl.sh --help` and `--dry-run` (brodmann & uniform128).
  3. `scripts/12_run_omega_train_and_cut.py --help` and strict rejection of `--seed 1969`.
  4. `scripts/12_run_omega_train_and_cut.py --synthetic-smoke` full 4-stage real-PyTorch run:
     - Stage 1: brain_v1 SFT (`obs_max_abs_grad == 0.0`, `#47467`-safe, `read_jsonl` round-trip)
     - Stage 2: AZR + Tree-GRPO/GiGPO RLVR (`obs_max_abs_grad == 0.0`, `#47467`-safe)
     - Stage 3: Full Proof-2 + `--enable-omega` (`CASE`, `MacroBlockRecurrentDepthEngine`,
       `EphemeralTaskLoRA`, `PooledEvolutionarySynthesizer`, 6-track `agi_gauntlet`, `seed=2027`)
     - Stage 4: Gen-2 & Gen-3 Iterative CHAP + SVD + Boundary Distillation + `.safetensors` /
       `ghost_receptors.safetensors` / `model.safetensors.index.json` packing + exact reload via
       `CorticalSubstrate.from_pruned_checkpoint(...)` with strict monotonic parameter reduction.
  5. Real Hugging Face `Qwen3_5MoeForCausalLM` `#47467` token-mixer-only checkpointing audit.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict

import pytest
import torch
from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.experimental.recurrent_depth import assert_no_moe_expert_checkpointing
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.training.tree_grpo_loss import configure_qwen35_moe_checkpointing

LAUNCHER_SH = REPO_ROOT / "scripts" / "11_launch_cloud_omega_rl.sh"
PIPELINE_PY = REPO_ROOT / "scripts" / "12_run_omega_train_and_cut.py"


def _subproc_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_SRC_DIR}:{existing_pp}" if existing_pp else str(_SRC_DIR)
    return env


def test_launcher_bash_syntax_and_compliance() -> None:
    assert LAUNCHER_SH.exists(), f"Missing launcher script: {LAUNCHER_SH}"
    assert os.access(LAUNCHER_SH, os.X_OK), f"Launcher script is not executable: {LAUNCHER_SH}"

    proc = subprocess.run(
        ["bash", "-n", str(LAUNCHER_SH)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bash -n failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    body = LAUNCHER_SH.read_text(encoding="utf-8")
    code_lines = "\n".join(
        line for line in body.splitlines() if not line.lstrip().startswith("#")
    )
    assert "set -euo pipefail" in code_lines
    assert "PYTORCH_CUDA_ALLOC_CONF" in code_lines
    assert "expandable_segments:True" in code_lines
    assert "apt install" not in code_lines
    assert "apt-get install" not in code_lines


def test_launcher_help_and_dry_run_variants() -> None:
    help_proc = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for flag in (
        "--variant",
        "--checkpoint-dir",
        "--output-dir",
        "--run-gen2-gen3",
        "--synthetic-smoke",
        "--dry-run",
        "--help",
    ):
        assert flag in help_proc.stdout

    dry_brod = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--dry-run"],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_brod.returncode == 0, f"dry-run failed:\n{dry_brod.stderr}"
    assert "checkpoints/armstrong-18b-a3b-brodmann" in dry_brod.stdout
    assert "12_run_omega_train_and_cut.py" in dry_brod.stdout
    assert "expandable_segments:True" in dry_brod.stdout

    dry_unif = subprocess.run(
        [
            "bash",
            str(LAUNCHER_SH),
            "--variant",
            "uniform128",
            "--run-gen2-gen3",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_unif.returncode == 0, f"uniform128 dry-run failed:\n{dry_unif.stderr}"
    assert "checkpoints/armstrong-18b-a3b-uniform128" in dry_unif.stdout
    assert "--enable-gen2-gen3-cut" in dry_unif.stdout

    bad_var = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--variant", "unknown_variant", "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_var.returncode != 0


def test_pipeline_help_and_seed_1969_rejection(tmp_path: Path) -> None:
    assert PIPELINE_PY.exists(), f"Missing pipeline script: {PIPELINE_PY}"
    assert os.access(PIPELINE_PY, os.X_OK), f"Pipeline script is not executable: {PIPELINE_PY}"

    help_proc = subprocess.run(
        [sys.executable, str(PIPELINE_PY), "--help"],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for flag in (
        "--checkpoint-dir",
        "--output-dir",
        "--synthetic-smoke",
        "--enable-gen2-gen3-cut",
        "--sft-steps",
        "--rlvr-steps",
        "--eval-per-track",
        "--seed",
        "--report-path",
    ):
        assert flag in help_proc.stdout

    bad_seed_proc = subprocess.run(
        [
            sys.executable,
            str(PIPELINE_PY),
            "--synthetic-smoke",
            "--seed",
            "1969",
            "--output-dir",
            str(tmp_path / "bad_seed_run"),
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_seed_proc.returncode != 0
    assert "1969" in (bad_seed_proc.stderr + bad_seed_proc.stdout)


def test_pipeline_synthetic_smoke_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "omega_smoke_out"
    report_path = out_dir / "omega_train_and_cut_report.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(PIPELINE_PY),
            "--synthetic-smoke",
            "--output-dir",
            str(out_dir),
            "--report-path",
            str(report_path),
            "--sft-steps",
            "2",
            "--rlvr-steps",
            "2",
            "--eval-per-track",
            "2",
            "--seed",
            "2027",
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"--synthetic-smoke failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    )
    assert report_path.exists(), f"Missing atomic JSON report at {report_path}"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["overall_passed"] is True
    assert report["eval_seed"] == 2027
    assert report["calibration_seed"] == 1969
    assert report["obs_max_abs_grad_summary"]["strict_zero_verified"] is True
    assert report["obs_max_abs_grad_summary"]["stage1_sft"] == 0.0
    assert report["obs_max_abs_grad_summary"]["stage2_rlvr"] == 0.0
    assert report["checkpointing_47467_summary"]["stage1_safe"] is True
    assert report["checkpointing_47467_summary"]["stage2_safe"] is True
    assert report["checkpointing_47467_summary"]["stage4_safe"] is True

    # Stage 1 checks
    s1 = report["stages"]["stage1_sft_brain_v1"]
    assert s1["passed"] is True
    assert s1["trajectories_verified"] == 4
    assert s1["steps_run"] == 2
    assert s1["obs_tokens_masked"] > 0
    assert s1["obs_max_abs_grad"] == 0.0
    assert s1["final_cortex_logit_grad_norm"] > 0.0
    assert Path(s1["jsonl_path"]).exists()

    # Stage 2 checks
    s2 = report["stages"]["stage2_azr_tree_grpo"]
    assert s2["passed"] is True
    assert s2["steps_run"] == 2
    assert s2["obs_tokens_masked"] > 0
    assert s2["obs_max_abs_grad"] == 0.0
    assert s2["buffer_sizes"]["B_ded"] >= 2
    assert s2["buffer_sizes"]["B_abd"] >= 2
    assert s2["buffer_sizes"]["B_ind"] >= 2

    # Stage 3 checks
    s3 = report["stages"]["stage3_omega_verification"]
    assert s3["passed"] is True
    assert s3["seed"] == 2027
    omega = s3["omega_verification"]
    for key in (
        "case_dynamic_k",
        "recurrent_depth",
        "ephemeral_task_lora",
        "pooled_evolutionary_synthesizer",
        "agi_gauntlet_omega",
    ):
        assert key in omega, f"Missing Omega verification section: {key}"
    assert omega["recurrent_depth"]["logits_finite"] is True
    assert omega["recurrent_depth"]["cache_isolated"] is True
    assert omega["ephemeral_task_lora"]["zero_residue_ok"] is True
    assert omega["pooled_evolutionary_synthesizer"]["rex_exact_solved"] is True
    assert omega["agi_gauntlet_omega"]["total_tasks"] == 12

    # Stage 4 Gen-2 & Gen-3 checks + physical safetensors reload verification
    s4 = report["stages"]["stage4_gen2_gen3_cut"]
    assert s4["passed"] is True
    assert s4["monotonic_param_reduction"] is True
    assert s4["gen1_total_params"] > s4["gen2_total_params"] > s4["gen3_total_params"]

    for gen_num, gen_key in ((2, "gen2"), (3, "gen3")):
        g_info = s4["generations"][gen_key]
        packed_dir = Path(g_info["packed_dir"])
        assert (packed_dir / "config.json").exists()
        assert (packed_dir / "ghost_receptors.safetensors").exists()
        assert (packed_dir / "model.safetensors.index.json").exists()
        assert (packed_dir / "armstrong_laminar_mask.json").exists()
        assert g_info["reloaded_logits_finite"] is True
        assert g_info["svd_compressed_projections"] > 0
        assert g_info["boundary_distillation"]["checkpointing_47467_audit"]["safe"] is True

        reloaded = CorticalSubstrate.from_pruned_checkpoint(
            packed_dir, device_map="cpu", dtype=torch.float32
        )
        assert reloaded.laminar_mask is not None
        assert reloaded.laminar_mask.surgery_generation == gen_num
        assert len(reloaded.ghost_router_weights) == 8
        # Original 32-expert full router vectors preserved intact!
        for l_idx, g_w in reloaded.ghost_router_weights.items():
            assert tuple(g_w.shape) == (32, 64), f"Layer {l_idx} ghost router shape changed: {g_w.shape}"


def test_hf_qwen35_moe_47467_checkpointing_invariant() -> None:
    """Verifies real Hugging Face Qwen3_5MoeForCausalLM complies strictly with transformers#47467."""
    hf_cfg = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        full_attention_interval=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
    )
    model = Qwen3_5MoeForCausalLM(hf_cfg)
    audit = configure_qwen35_moe_checkpointing(model, use_reentrant=False)
    assert_no_moe_expert_checkpointing(model)
    assert len(audit["wrapped_mixers"]) == 4
    assert len(audit["skipped_experts"]) >= 4
    for name, mod in model.named_modules():
        if "experts" in name.lower():
            assert not bool(getattr(mod, "gradient_checkpointing", False))


# =============================================================================
# v0.7.0 Cloud H100 Pre-Flight Tests (VRAM Safety, 40L Sentinel, Scripts 15 & 16)
# =============================================================================

SCRIPT_09 = REPO_ROOT / "scripts" / "09_verify_real_checkpoint.py"
SCRIPT_15 = REPO_ROOT / "scripts" / "15_run_real_checkpoint_pure_rsi.py"
SCRIPT_16 = REPO_ROOT / "scripts" / "16_launch_cloud_connectome_pure_rsi.sh"


def _load_py_module(path: Path, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_endogenous_rsi_cpu_offloaded_snapshots_and_sentinel_mute_preservation(tmp_path: Path) -> None:
    """Verifies CPU-offloaded target-scoped snapshots, bitwise-exact rollback, and tau=1.01 mute preservation."""
    with torch.random.fork_rng():
        torch.manual_seed(42)
        _run_endogenous_rsi_cpu_offloaded_snapshots_and_sentinel_mute_preservation(tmp_path)


def _run_endogenous_rsi_cpu_offloaded_snapshots_and_sentinel_mute_preservation(tmp_path: Path) -> None:
    from armstrong.config import ArmstrongConfig, SubstrateConfig
    from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
    from armstrong.experimental.connectome_3d import (
        Connectome3DTopology,
        FunctionalLobe,
        ThalamicGainConfig,
        ThalamicGainMode,
        ThalamicReticularController,
    )
    from armstrong.experimental.matryoshka_slicing import MatryoshkaSliceRuntime
    from armstrong.cortex.ridge_compensation import ClosedFormRidgeCompensator, RidgeCompensationConfig
    from armstrong.cortex.substrate import SyntheticQwen36MoE
    from armstrong.rsi.endogenous_rsi_runner import (
        EndogenousRsiConfig,
        EndogenousRsiRunner,
        RsiRung,
        topology_to_lobe_map,
    )
    from armstrong.rsi.error_book import ErrorBook
    from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
    from armstrong.experimental.cortical_plasticity import NullSpaceSleepConsolidator

    sub_cfg = SubstrateConfig(
        num_hidden_layers=4,
        hidden_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        full_attention_interval=4,
        mtp_num_hidden_layers=1,
        vocab_size=64,
    )
    model = SyntheticQwen36MoE(sub_cfg)
    substrate = CorticalSubstrate(model, sub_cfg)
    mask = BrodmannLaminarMask(
        model_id="synthetic_vram_test",
        num_layers=4,
        num_experts_per_layer=8,
        layers={
            l: LayerMaskSpec(
                layer_idx=l,
                active_experts=list(range(8)),
                super_experts=[0],
                outlier_experts=[],
                ghost_fact_experts=[],
                ghost_calc_experts=[],
                ghost_dormant_experts=[],
                chap_scores=[float(8 - i) for i in range(8)],
            )
            for l in range(4)
        },
    )
    topology = Connectome3DTopology.from_laminar_mask(mask, seed=1969)
    orch = ArmstrongBrainOrchestrator(ArmstrongConfig(substrate=sub_cfg, seed=2027), substrate, mask)
    # Mute layer 3 (e.g. noisy full-attention layer) to 1.01 and verify Rung-1 nudges keep it muted
    orch.acc.tau_fact[3] = 1.01
    orch.acc.tau_calc[3] = 1.01
    orch.acc.calibrate_layer_threshold(3, fact_delta=-0.20, calc_delta=-0.20)
    assert orch.acc.tau_fact[3] == 1.01
    assert orch.acc.tau_calc[3] == 1.01

    trn = ThalamicReticularController(topology, ThalamicGainConfig(), ThalamicGainMode.BALANCED, acc_monitor=orch.acc)
    mat = MatryoshkaSliceRuntime(mask, lobe_map=topology_to_lobe_map(topology), top_k=2, min_experts_per_layer=2)
    ridge = ClosedFormRidgeCompensator(RidgeCompensationConfig(target_mode="same_lobe_experts", calibration_seed=1969))
    ns = NullSpaceSleepConsolidator(energy_threshold=0.999999)
    eb = ErrorBook(ledger_dir=tmp_path)
    runner = EndogenousRsiRunner(
        substrate=substrate,
        orchestrator=orch,
        topology=topology,
        trn_controller=trn,
        matryoshka=mat,
        ridge_compensator=ridge,
        nullspace_consolidator=ns,
        error_book=eb,
        cfg=EndogenousRsiConfig(num_generations=1, candidates_per_generation=2),
    )

    # Scoped large-model snapshot (threshold=0 forces scoped mode): only layer 1 cloned on CPU; others fingerprinted
    scoped_snap = runner._snapshot_model_weights(target_layers=[1], large_model_threshold_bytes=0)
    assert scoped_snap["scoped"] is True
    assert list(scoped_snap["moe"].keys()) == [1]
    assert all(t.device.type == "cpu" for t in scoped_snap["moe"][1].values())
    assert set(scoped_snap["fingerprints"]["moe"].keys()) == {0, 2, 3}

    # Mutate layer 1 expert 2 and verify isolation audit + bitwise-exact restore
    target_w = model.layers[1]["mlp"].experts[2].down_proj.weight
    orig_clone = target_w.detach().clone()
    with torch.no_grad():
        target_w.add_(0.5)
    iso = runner._audit_weight_isolation(scoped_snap, FunctionalLobe.CODE_ALGORITHMIC)
    assert (iso["target_lobe_weight_delta"] + iso["off_lobe_weight_delta"] + iso["shared_backbone_weight_delta"]) > 0.0
    assert runner._restore_model_weights(scoped_snap) is True
    assert torch.equal(target_w.detach(), orig_clone)


def test_vram_safe_trainable_subset_selection_for_80gb_h100() -> None:
    """Verifies Script 12 freezes heavy 3D/ModuleList routed experts on large CUDA models & restores cleanly."""
    with torch.random.fork_rng():
        torch.manual_seed(43)
        _run_vram_safe_trainable_subset_selection_for_80gb_h100()


def _run_vram_safe_trainable_subset_selection_for_80gb_h100() -> None:
    from armstrong.config import SubstrateConfig
    from armstrong.cortex.substrate import SyntheticQwen36MoE

    mod12 = _load_py_module(PIPELINE_PY, "armstrong_test_s12_vram")
    sub_cfg = SubstrateConfig(
        num_hidden_layers=4,
        hidden_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        full_attention_interval=4,
        mtp_num_hidden_layers=1,
        vocab_size=64,
    )
    model = SyntheticQwen36MoE(sub_cfg)
    params, orig_req, audit = mod12.configure_vram_safe_trainable_params(
        model,
        torch.device("cuda"),
        freeze_threshold_bytes=0,
        max_trainable_params=1_200_000_000,
    )
    assert audit["vram_safe_subset_active"] is True
    assert orig_req is not None
    assert len(params) > 0
    assert audit["trainable_param_count"] < audit["total_param_count"]

    for name, p in model.named_parameters():
        low = name.lower()
        if ".experts." in low or "embed_tokens" in low or "lm_head" in low:
            assert p.requires_grad is False, f"Expected heavy param {name} to be frozen on H100."
        elif ".mlp.gate" in low or "shared_expert" in low or "mtp" in low:
            assert p.requires_grad is True, f"Expected boundary/routing param {name} to stay trainable."

    mod12.restore_trainable_params(model, orig_req)
    assert all(p.requires_grad for p in model.parameters())


def test_sentinel_ghost_calibration_mutes_noisy_layers_disjoint_seed_2026(tmp_path: Path) -> None:
    """Verifies build_sentinel_ghost_thresholds mutes noisy layers to 1.01 and Script 09 writes sentinel JSON."""
    from armstrong.subcortical.roc_calibration import (
        GhostAurocReport,
        RocCurveResult,
        build_sentinel_ghost_thresholds,
    )

    good_roc = RocCurveResult(auroc=0.96, fpr_at_85_tpr=0.05, optimal_threshold=0.22, optimal_tpr=0.92, optimal_fpr=0.04, youden_j=0.88)
    noisy_roc = RocCurveResult(auroc=0.62, fpr_at_85_tpr=0.42, optimal_threshold=0.14, optimal_tpr=0.60, optimal_fpr=0.25, youden_j=0.35)
    dummy_rep = GhostAurocReport(
        seed=2026,
        model_id="test_40l",
        num_layers=2,
        num_experts_per_layer=256,
        target_tpr=0.85,
        max_fpr=0.10,
        token_pooling="mean",
        mode="packed_ghost_receptors",
        split_counts={"reason": 10, "trivia": 10, "arith": 10},
        per_layer_fact={0: good_roc, 1: noisy_roc},
        per_layer_calc={0: noisy_roc, 1: good_roc},
        macro_blocks={},
        overall_fact=good_roc,
        overall_calc=good_roc,
        tau_fact={0: 0.22, 1: 0.14},
        tau_calc={0: 0.14, 1: 0.22},
        layer_ghost_counts={0: (16, 16), 1: (16, 16)},
    )
    thr = build_sentinel_ghost_thresholds(dummy_rep, min_youden_j=0.70, max_fpr_at_85_tpr=0.15, mute_tau=1.01, sentinel_filter=True)
    assert thr["tau_fact"]["0"] == 0.22
    assert thr["tau_fact"]["1"] == 1.01
    assert thr["tau_calc"]["0"] == 1.01
    assert thr["tau_calc"]["1"] == 0.22
    assert thr["muted_fact_layers"] == [1]
    assert thr["muted_calc_layers"] == [0]

    out_dir = tmp_path / "s09_sentinel"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_09),
            "--synthetic",
            "--seed",
            "2027",
            "--threshold-calibration-seed",
            "2026",
            "--per-track",
            "2",
            "--max-new-tokens",
            "8",
            "--sentinel-filter",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Script 09 sentinel smoke failed:\n{proc.stderr[-1500:]}"
    sentinel_file = out_dir / "sentinel_ghost_thresholds.json"
    assert sentinel_file.is_file()
    payload = json.loads(sentinel_file.read_text(encoding="utf-8"))
    assert payload["sentinel_filter_applied"] is True
    assert payload["seed"] == 2026
    assert payload["num_layers"] == 8
    for l_idx in payload["muted_fact_layers"]:
        assert payload["tau_fact"][str(l_idx)] == 1.01
    for l_idx in payload["muted_calc_layers"]:
        assert payload["tau_calc"][str(l_idx)] == 1.01


def test_script15_pure_rsi_synthetic_smoke_and_hf_validation(tmp_path: Path) -> None:
    """Verifies Script 15 air-gapped Pure RSI --synthetic-smoke, Vault McNemar, and HF checkpoint reload."""
    assert SCRIPT_15.is_file() and os.access(SCRIPT_15, os.X_OK)
    out_dir = tmp_path / "s15_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_15),
            "--synthetic-smoke",
            "--output-dir",
            str(out_dir),
            "--generations",
            "4",
            "--per-track",
            "2",
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Script 15 --synthetic-smoke failed:\n{proc.stderr[-2000:]}"
    rep_path = out_dir / "pure_rsi_real_checkpoint_report.json"
    assert rep_path.is_file()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["overall_passed"] is True
    assert rep["incumbent_profile"] == "meta_g513_11cace6d3b19"
    assert rep["airgap_guard"]["all_generations_airgapped"] is True
    assert rep["airgap_guard"]["total_airgap_blocks"] == 0
    assert rep["campaign"]["max_reason_nullspace_kl"] <= 1e-6
    assert rep["campaign"]["max_off_lobe_weight_delta"] == 0.0
    assert rep["accept_paired_mcnemar"]["mid_p"] <= 0.05
    assert rep["vault_before_vs_after"]["paired_mcnemar"]["paired_outcomes_available"] is False
    assert rep["vault_before_vs_after"]["after"]["ring0_promoted"] is True
    assert rep["final_checkpoint_validation"]["ready_for_hf_push"] is True

    final_ckpt = out_dir / "final_checkpoint"
    with torch.random.fork_rng():
        reloaded = CorticalSubstrate.from_pruned_checkpoint(final_ckpt, device_map="cpu", dtype=torch.float32)
        with torch.no_grad():
            out = reloaded.model(torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
            logits = out["logits"] if isinstance(out, dict) else out.logits
            assert bool(torch.isfinite(logits).all().item())


def test_script16_cloud_connectome_pure_rsi_launcher_dry_run_and_smoke(tmp_path: Path) -> None:
    """Verifies Script 16 bash syntax, --dry-run variants, and end-to-end --synthetic-smoke chaining."""
    assert SCRIPT_16.is_file() and os.access(SCRIPT_16, os.X_OK)
    chk = subprocess.run(["bash", "-n", str(SCRIPT_16)], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr

    body = SCRIPT_16.read_text(encoding="utf-8")
    code_lines = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith("#"))
    assert "PYTORCH_CUDA_ALLOC_CONF" in code_lines
    assert "expandable_segments:True" in code_lines
    assert "ARMSTRONG_PURE_RSI_AIRGAP=1" in code_lines
    assert "apt install" not in code_lines

    dry_brod = subprocess.run(
        ["bash", str(SCRIPT_16), "--variant", "brodmann", "--dry-run"],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
    )
    assert dry_brod.returncode == 0, dry_brod.stderr
    assert "09_verify_real_checkpoint.py" in dry_brod.stdout
    assert "12_run_omega_train_and_cut.py" in dry_brod.stdout
    assert "15_run_real_checkpoint_pure_rsi.py" in dry_brod.stdout
    assert "--sentinel-filter" in dry_brod.stdout
    assert "--enable-connectome" in dry_brod.stdout
    assert "ARMSTRONG_PURE_RSI_AIRGAP=1" in dry_brod.stdout

    dry_unif = subprocess.run(
        ["bash", str(SCRIPT_16), "--variant", "uniform128", "--run-gen2-gen3", "--dry-run"],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
    )
    assert dry_unif.returncode == 0, dry_unif.stderr
    assert "checkpoints/armstrong-18b-a3b-uniform128" in dry_unif.stdout
    assert "--enable-gen2-gen3-cut" in dry_unif.stdout

    smoke_dir = tmp_path / "s16_smoke"
    smoke = subprocess.run(
        ["bash", str(SCRIPT_16), "--synthetic-smoke", "--generations", "4", "--output-dir", str(smoke_dir)],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
    )
    assert smoke.returncode == 0, f"Script 16 --synthetic-smoke failed:\n{smoke.stderr[-2000:]}"
    assert (smoke_dir / "stage1_verify" / "sentinel_ghost_thresholds.json").is_file()
    assert (smoke_dir / "stage2_omega" / "omega_train_and_cut_report.json").is_file()
    assert (smoke_dir / "stage3_pure_rsi" / "pure_rsi_real_checkpoint_report.json").is_file()
    assert (smoke_dir / "stage3_pure_rsi" / "final_checkpoint" / "model.safetensors.index.json").is_file()
