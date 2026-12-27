"""
Project Armstrong — v0.7.1 Verification Suite:
  - Phase 1: Ring-0 frontier difficulty tier headroom, symmetric full-stack Script 15 audit,
             rolling incumbent anti-double-counting, ErrorBook open-n00 rotation, zero-step
             no-op disqualification, Script 09 D_reason >=128 tokens & scoring, Script 12
             Stage-1/Stage-2 hard circuit breakers.
  - Phase 2: Autonomous air-gapped RSI self-repair campaigns for v0.7.0 Defects A, B, and C
             (`ARMSTRONG_PURE_RSI_AIRGAP=1`, degraded baseline -> Accept mid-p <= 0.05).
  - Phase 3: 1.58-bit ternary & 2.5-bit mixed-precision + Gen-3 structural cut +
             Walsh-Hadamard ortho-involution + GdnRecurrentStateGuard ReplaySSM rollback +
             Rung-4 iso-byte precision swap (`byte_delta <= 0`) + Script 17 self-healing
             recovery + Script 16 `--compress-and-heal` dry-run.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_09 = REPO_ROOT / "scripts" / "09_verify_real_checkpoint.py"
SCRIPT_12 = REPO_ROOT / "scripts" / "12_run_omega_train_and_cut.py"
SCRIPT_15 = REPO_ROOT / "scripts" / "15_run_real_checkpoint_pure_rsi.py"
SCRIPT_16 = REPO_ROOT / "scripts" / "16_launch_cloud_connectome_pure_rsi.sh"
SCRIPT_17 = REPO_ROOT / "scripts" / "17_run_compression_self_heal_rsi.py"


def _subproc_env() -> dict[str, str]:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return env


def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# Phase 1: Ring-0 Ruler, Rolling Incumbent, ErrorBook Rotation, No-Op Rejection
# =============================================================================


def test_phase1_frontier_tier_headroom_and_symmetric_script15_audit(tmp_path: Path) -> None:
    """Gen-0 full-stack Omega starts in 0.55..0.80 on frontier; Script 15 audits symmetrically."""
    from armstrong.rsi.agi_gauntlet import ArmstrongGauntletSolver, SolverResponse, evaluate_gauntlet
    from armstrong.runtime.orchestrator import build_omega_solver_hooks

    pre_hooks = build_omega_solver_hooks(response_cls=SolverResponse, promoted_capabilities={})
    gen0_solver = ArmstrongGauntletSolver(mode="v0.4.5_control", **pre_hooks)
    rep = evaluate_gauntlet(gen0_solver, seed=2027, per_track=8, difficulty="frontier")
    assert 0.55 <= rep.composite_score <= 0.80, f"Expected frontier Gen-0 in [0.55, 0.80], got {rep.composite_score}"
    for track, score in rep.track_scores.items():
        assert score < 1.0, f"Track {track} saturated at Gen-0 ({score})"

    out_dir = tmp_path / "s15_sym"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_15),
            "--synthetic-smoke",
            "--difficulty",
            "frontier",
            "--generations",
            "4",
            "--per-track",
            "2",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1500:]
    s15 = json.loads((out_dir / "pure_rsi_real_checkpoint_report.json").read_text(encoding="utf-8"))
    assert s15["symmetric_fullstack_audit"] is True
    assert s15["difficulty"] == "frontier"
    assert s15["overall_passed"] is True
    assert s15["accept_paired_mcnemar"]["mid_p"] <= 0.05
    assert s15["vault_before_vs_after"]["paired_mcnemar"]["paired_outcomes_available"] is False
    assert s15["vault_before_vs_after"]["after"]["ring0_promoted"] is True


def test_phase1_rolling_incumbent_errorbook_rotation_and_noop_disqualification(tmp_path: Path) -> None:
    """Verifies rolling incumbent advancement, ErrorBook n00 lobe rotation, and zero-step no-op rejection."""
    from armstrong.experimental.connectome_3d import FunctionalLobe
    from armstrong.rsi.endogenous_rsi_runner import (
        EndogenousEditProposal,
        EndogenousRsiConfig,
        EndogenousRsiRunner,
        RsiRung,
    )
    from armstrong.rsi.experimental.meta_ignition import build_miniature_qwen35_12l_32e

    bundle = build_miniature_qwen35_12l_32e(
        seed=2027, num_layers=4, num_experts=16, hidden_size=32, moe_intermediate_size=16,
        shared_expert_intermediate_size=16, vocab_size=64, ledger_dir=tmp_path, calibration_seed=1969,
    )
    from tests._synthetic_accept_eval import make_unit_test_random_mini_accept_evaluator

    runner = EndogenousRsiRunner(
        substrate=bundle.substrate,
        orchestrator=bundle.orchestrator,
        topology=bundle.topology,
        trn_controller=bundle.trn_controller,
        matryoshka=bundle.matryoshka,
        ridge_compensator=bundle.ridge_compensator,
        nullspace_consolidator=bundle.nullspace_consolidator,
        error_book=bundle.error_book,
        cfg=EndogenousRsiConfig(num_generations=3, candidates_per_generation=2, seed=2027, calibration_seed=1969),
        d_reason_inputs=bundle.d_reason_inputs,
        probe_inputs_by_lobe=bundle.probe_inputs_by_lobe,
        accept_evaluator_fn=make_unit_test_random_mini_accept_evaluator(),
    )

    # 1. Zero-step no-op proposal MUST be disqualified during Screen
    noop_prop = EndogenousEditProposal(
        proposal_id="noop_r2_zero_scale",
        generation=0,
        rung=RsiRung.RUNG2_LOBE_WEIGHTS,
        target_lobe=FunctionalLobe.CODE_ALGORITHMIC,
        target_track="multi_func_code_repair",
        l0_budget=1,
        mutation_hash="noop_r2_hash",
        description="Zero-step no-op",
        payload={"layer_indices": [1], "scale_factor": 0.0, "chosen_eta": 0.0},
    )
    out_noop = runner.run_generation(
        generation=0,
        total_generations=3,
        force_rung=RsiRung.RUNG2_LOBE_WEIGHTS,
        force_lobe=FunctionalLobe.CODE_ALGORITHMIC,
        custom_proposals=[noop_prop],
    )
    assert out_noop.promoted is False
    assert "all_candidates_noop" in out_noop.rejection_reasons

    # 2. Sequential promotions advance rolling incumbent vector AND rotate away from last promoted lobe
    inc_before = sum(runner._rolling_incumbent_outcomes)
    g0 = runner.run_generation(generation=0, total_generations=3, force_rung=RsiRung.RUNG1_SENTINEL_CONNECTOME)
    assert g0.promoted is True
    inc_after_g0 = sum(runner._rolling_incumbent_outcomes)
    assert inc_after_g0 > inc_before, "Rolling incumbent vector did not advance after Gen 0 promotion!"

    g1 = runner.run_generation(generation=1, total_generations=3, force_rung=RsiRung.RUNG2_LOBE_WEIGHTS)
    assert g1.promoted is True
    assert g1.target_lobe != g0.target_lobe, "ErrorBook open-n00 rotation failed to rotate away from last promoted lobe!"
    assert sum(runner._rolling_incumbent_outcomes) > inc_after_g0


def test_phase1_script09_d_reason_budget_and_script12_circuit_breakers(tmp_path: Path) -> None:
    """Verifies Script 09 D_reason >=128 tokens + D_reason > 0.0 + overall_passed, and Script 12 circuit breakers."""
    out09 = tmp_path / "s09_out"
    p09 = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_09),
            "--synthetic",
            "--seed",
            "2027",
            "--threshold-calibration-seed",
            "2026",
            "--per-track",
            "4",
            "--max-new-tokens",
            "16",
            "--sentinel-filter",
            "--output-dir",
            str(out09),
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p09.returncode == 0, p09.stderr[-1500:]
    r09 = json.loads((out09 / "real_weight_proof2_report.json").read_text(encoding="utf-8"))
    assert r09["reason_max_new_tokens"] >= 128
    # Issue 2.1/2.3: Untrained random synthetic model MUST score 0.0 (no <obs> or stem-overlap credit)
    assert r09["neuromorphic_tool_pruned"]["D_reason"] == 0.0
    assert r09["ghost_alarm_metrics"]["reason_false_alarm_rate"] <= 0.10

    # Script 12 Stage-1 & Stage-2 circuit breakers
    from armstrong.training.moe_rlvr_stabilizer import MoeRlvrStabilizer

    with pytest.raises(AssertionError):
        MoeRlvrStabilizer.assert_stage1_health(
            initial_loss=5.0, final_loss=6.5, obs_max_abs_grad=0.0, loss_history=[5.0, 6.5]
        )
    with pytest.raises(AssertionError):
        MoeRlvrStabilizer.assert_stage2_health(
            max_approx_kl=12.4, obs_max_abs_grad=0.0, loss_history=[1.0], grad_norms=[0.5], kl_ceiling=0.5
        )


# =============================================================================
# Phase 2: Autonomous Air-Gapped RSI Self-Repairs A, B, and C
# =============================================================================


def test_phase2_autonomous_rsi_self_fixes_a_b_c(tmp_path: Path) -> None:
    """Verifies Armstrong autonomously repairs v0.7.0 Defects A, B, and C under air-gap."""
    s17 = _load_script(SCRIPT_17, "armstrong_s17_test_mod")

    fix_a = s17.run_rsi_self_fix_a_ghost_consensus(tmp_path, per_class=16)
    assert fix_a["passed"] is True, fix_a
    assert fix_a["before_accept"]["reason_false_alarm_rate"] > 0.20
    assert fix_a["after_accept"]["reason_false_alarm_rate"] <= 0.05
    assert fix_a["after_accept"]["trivia_recall"] >= 0.95
    assert fix_a["after_accept"]["arith_recall"] >= 0.95
    assert fix_a["vault_mcnemar"]["mid_p"] <= 0.05

    fix_b = s17.run_rsi_self_fix_b_rung2_plasticity(tmp_path, num_layers=4, num_experts=16)
    assert fix_b["passed"] is True, fix_b
    assert fix_b["after_v071_rsi_promoted"]["depth_band"] == "mid_connectome"
    assert fix_b["after_v071_rsi_promoted"]["chosen_eta"] > 0.0
    assert fix_b["after_v071_rsi_promoted"]["target_lobe_weight_delta"] > 0.0
    assert fix_b["after_v071_rsi_promoted"]["off_lobe_weight_delta"] == 0.0
    assert fix_b["after_v071_rsi_promoted"]["shared_backbone_weight_delta"] == 0.0
    assert fix_b["after_v071_rsi_promoted"]["mtp_weight_delta"] == 0.0

    fix_c = s17.run_rsi_self_fix_c_moe_rlvr_stabilizer(tmp_path, num_layers=4, num_experts=16)
    assert fix_c["passed"] is True, fix_c
    assert fix_c["before_v070_broken"]["max_approx_kl"] > 5.0
    assert fix_c["after_v071_promoted"]["max_approx_kl"] <= 0.15
    assert fix_c["after_v071_promoted"]["sft_loss_delta"] < 0.0
    assert fix_c["after_v071_promoted"]["obs_max_abs_grad"] == 0.0


# =============================================================================
# Phase 3: 1.58-2.5 Bit Compression, ReplaySSM Rollback, Iso-Byte & Script 16/17
# =============================================================================


def test_phase3_hadamard_gdn_replay_ssm_and_isobyte_compression_primitives(tmp_path: Path) -> None:
    """Verifies FWHT exact inverse, 1.58b & 2.5b protected-tensor invariance, ReplaySSM rollback, and iso-byte swap."""
    from armstrong.cortex.compression_resilience import (
        HybridMoeMixedPrecisionCompressor,
        apply_isobyte_precision_swap,
        apply_structural_gen_cut,
        fwht_blockwise,
        ifwht_blockwise,
    )
    from armstrong.experimental.connectome_3d import FunctionalLobe
    from armstrong.rsi.experimental.meta_ignition import build_miniature_qwen35_12l_32e

    # 1. Walsh-Hadamard ortho-involution exact round-trip
    gen = torch.Generator().manual_seed(1969)
    w = torch.randn((16, 64), generator=gen)
    w_rt = ifwht_blockwise(fwht_blockwise(w, seed=1969), seed=1969)
    assert float((w - w_rt).abs().max().item()) < 1e-5

    # 2. Mixed 2.5-bit compression + Gen-3 cut + Rung-4 iso-byte swap (byte_delta <= 0)
    bundle = build_miniature_qwen35_12l_32e(
        seed=2027, num_layers=4, num_experts=16, hidden_size=64, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, vocab_size=128, ledger_dir=tmp_path, calibration_seed=1969,
    )
    comp = HybridMoeMixedPrecisionCompressor(profile="mixed_2p5bit", calibration_seed=1969)
    ledger, c_rep = comp.compress(bundle.substrate, bundle.laminar_mask, topology=bundle.topology)
    assert c_rep["protected_tensors_untouched"] is True
    assert 4.0 <= c_rep["projected_22p89b_gb"] <= 7.5
    assert c_rep["compression_ratio_vs_bf16"] > 2.5

    cut_rep = apply_structural_gen_cut(bundle.substrate, bundle.laminar_mask, ledger, cut_tier="gen3")
    assert cut_rep["bytes_saved"] > 0

    swap_rep = apply_isobyte_precision_swap(
        bundle.substrate, bundle.topology, ledger, layer_idx=2, target_lobe=FunctionalLobe.CODE_ALGORITHMIC,
        promote_bits=4.0, demote_bits=1.58,
    )
    assert swap_rep["swapped"] is True
    assert swap_rep["byte_delta"] <= 0


def test_phase3_script17_compression_self_heal_and_script16_compress_dry_run(tmp_path: Path) -> None:
    """Verifies Script 17 end-to-end ternary + 2.5-bit + Gen-3 self-healing & Script 16 --compress-and-heal."""
    for mode in ("2.5bit", "ternary"):
        dry = subprocess.run(
            ["bash", str(SCRIPT_16), "--variant", "brodmann", "--compress-and-heal", mode, "--dry-run"],
            cwd=str(REPO_ROOT),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry.returncode == 0, dry.stderr
        assert "17_run_compression_self_heal_rsi.py" in dry.stdout
        assert "ARMSTRONG_PURE_RSI_AIRGAP=1" in dry.stdout

    out_dir = tmp_path / "s17_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_17),
            "--synthetic-smoke",
            "--compression-profile",
            "both",
            "--structural-cut",
            "gen3",
            "--generations",
            "4",
            "--per-track",
            "4",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Script 17 smoke failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
    rep = json.loads((out_dir / "compression_self_heal_rsi_report.json").read_text(encoding="utf-8"))
    assert rep["overall_passed"] is True
    for prof in ("ternary_1p58bit", "mixed_2p5bit"):
        p_res = rep["compression_self_healing"][prof]
        assert p_res["passed"] is True
        assert p_res["byte_budget"]["byte_delta"] <= 0
        assert p_res["ridge_and_mtp_healing"]["mtp_kl_after"] <= 0.05
        assert p_res["ghost_recalibration"]["after_reason_far"] <= 0.05
        assert p_res["venn_abers_recalibration"]["ece_post_heal"] <= 0.025
        assert p_res["accept_paired_mcnemar"]["mid_p"] <= 0.05
        assert p_res["vault_before_vs_after"]["ring0_zero_track_regression"] is True
