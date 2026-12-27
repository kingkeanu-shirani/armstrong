"""Tests for v1.0.6 (TASK-20261226-08): BF16 low-rank delta DemoPSD/ROSD/u-OPSD & subcortical recalibration."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from armstrong.config import ArmstrongConfig, BrainLayout4Config
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.sub8b_merger import SubMoeFactorizedExperts3D
from armstrong.rsi.disagreement_opd import (
    DemoPsdConfig,
    RosdConfig,
    UopsdConfig,
    compute_rosd_loss,
    compute_uopsd_consensus_prefix_loss,
    extract_uopsd_majority_consensus,
    project_grad_dualgpm_orthogonal,
    run_demopsd_self_distillation_on_model,
    run_rosd_and_uopsd_verification,
)
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor
from armstrong.subcortical.amygdala_salience import AmygdalaSalienceMonitor
from armstrong.subcortical.basal_ganglia_gate import calibrate_basal_ganglia_quantiles


def _load_script(name: str, filename: str):
    p = REPO_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dualgpm_orthogonal_projection_2d_and_3d() -> None:
    gen = torch.Generator(device="cpu").manual_seed(1969)
    q, _ = torch.linalg.qr(torch.randn((128, 8), generator=gen), mode="reduced")

    g2 = torch.randn((128, 16), generator=gen, dtype=torch.bfloat16)
    p2, res2 = project_grad_dualgpm_orthogonal(g2, q)
    assert p2.dtype == torch.bfloat16
    assert res2 <= 1e-5

    g3 = torch.randn((6, 128, 8), generator=gen, dtype=torch.float32)
    p3, res3 = project_grad_dualgpm_orthogonal(g3, q)
    assert p3.shape == g3.shape
    assert res3 <= 1e-5
    # Verify orthogonality directly
    leak = float(torch.einsum("dk,edr->ekr", q, p3).norm().item()) / (float(p3.norm().item()) + 1e-12)
    assert leak <= 1e-5


def test_auto_plastic_fp_materializes_bf16_lowrank_deltas_and_dualgpm() -> None:
    s23 = _load_script("armstrong_t106_s23", "23_run_overnight_24cycle_deep_rsi.py")
    with tempfile.TemporaryDirectory(prefix="armstrong_t106_lr_") as tmp:
        loaded = s23.build_and_reload_sub8b_checkpoint(
            Path(tmp),
            num_layers=4,
            num_experts=16,
            pack_format="hybrid_hub4_uint8",
            seed=1969,
        )
        model = loaded["substrate"].model
        unpriv_ids, priv_ids, resp_len = s23._build_wake_demopsd_pairs(vocab_size=4096)
        rep = run_demopsd_self_distillation_on_model(
            model,
            unprivileged_ids=unpriv_ids,
            privileged_ids=priv_ids,
            response_len=resp_len,
            obs_prefix_len=2,
            cfg=DemoPsdConfig(
                kl_threshold=0.002,
                top_pivot_fraction=0.30,
                disagreement_scale=0.10,
                base_alpha_student=0.35,
                max_alpha_student=0.92,
                gspo_weight=0.15,
                max_approx_kl=0.05,
                entropy_floor_ratio=0.80,
            ),
            lr=5e-4,
            steps=4,
            trainable_attr="auto_plastic_fp",
            enable_dualgpm_projection=True,
        )
        assert rep["passed"] is True, rep
        assert rep["single_model_same_instance"] is True
        assert rep["extra_teacher_vram_bytes"] == 0
        assert rep["submoe_lowrank_materialized"] is True
        assert rep["trainable_submodule"] == "lowrank_deltas_csmoe_and_norms"
        assert rep["trainable_param_count"] > 50_000, rep
        assert rep["lowrank_delta_param_count"] > 50_000, rep
        assert rep["csmoe_adapter_param_count"] > 0, rep
        assert rep["dualgpm_projection_enabled"] is True
        assert rep["dualgpm_orthogonality_residual"] <= 1e-5
        assert rep["obs_max_abs_grad"] == 0.0
        assert rep["protected_shared_mtp_max_delta"] == 0.0
        assert rep["final_metrics"]["approx_kl_all_tokens"] <= 0.05

        # Confirm deltas are BF16 nn.Parameters and shared bases remain frozen buffers
        submoe_mods = [m for m in model.modules() if isinstance(m, SubMoeFactorizedExperts3D)]
        assert submoe_mods
        saw_bf16_delta = False
        for sm in submoe_mods:
            for pname, p in sm.named_parameters():
                if pname.endswith(("_gu_da", "_gu_db", "_dn_da", "_dn_db", "_ad_a", "_ad_b")):
                    assert p.dtype == torch.bfloat16
                    saw_bf16_delta = True
                assert "_base" not in pname
        assert saw_bf16_delta is True

        # Confirm clean round-trip repack back into uint8 buffers
        repacked = sum(sm.repack_plastic_lowrank_deltas() for sm in submoe_mods)
        assert repacked > 0


def test_rosd_error_onset_jsd_masking_and_uopsd_majority_gate() -> None:
    rep = run_rosd_and_uopsd_verification(seed=1969)
    assert rep["passed"] is True, rep
    assert rep["rosd"]["obs_max_abs_grad"] == 0.0
    assert rep["rosd"]["pre_onset_max_abs_grad"] == 0.0
    assert rep["rosd"]["kl_reduced"] is True
    assert rep["uopsd"]["low_consensus"]["accepted"] is False
    assert rep["uopsd"]["low_consensus_max_grad"] == 0.0
    assert rep["uopsd"]["high_consensus"]["accepted"] is True
    assert rep["uopsd"]["obs_max_abs_grad"] == 0.0
    assert rep["uopsd"]["kl_reduced"] is True

    # Explicit error onset position test
    gen = torch.Generator(device="cpu").manual_seed(1969)
    s = torch.nn.Parameter(torch.randn((1, 10, 16), generator=gen))
    t = s.detach() + torch.randn((1, 10, 16), generator=gen) * 0.4
    resp_mask = torch.ones((1, 10), dtype=torch.bool)
    resp_mask[:, :2] = False
    loss, rm = compute_rosd_loss(s, t, response_mask=resp_mask, explicit_onset_indices=[6], cfg=RosdConfig())
    loss.backward()
    assert s.grad is not None
    assert float(s.grad[:, :6, :].abs().max().item()) == 0.0
    assert rm.error_onset_positions == [6]

    # Hard tau >= 0.50 floor clamping
    cons_clamp = extract_uopsd_majority_consensus(["a", "a", "b", "c", "d"], min_tau=0.20)
    assert cons_clamp.min_tau == 0.50
    assert cons_clamp.accepted is False

    s2 = torch.nn.Parameter(torch.randn((1, 6, 12), generator=gen))
    l_rej, m_rej = compute_uopsd_consensus_prefix_loss(
        s2, s2.detach() + 0.5, consensus_fraction=0.40, cfg=UopsdConfig(min_consensus_tau=0.30)
    )
    l_rej.backward()
    assert m_rej.consensus_gate_open is False
    assert s2.grad is not None and float(s2.grad.abs().max().item()) == 0.0


def test_brain_layout_4_enabled_by_default_and_yaml() -> None:
    assert BrainLayout4Config().enable_brain_layout_4 is True
    cfg_yaml = ArmstrongConfig.from_yaml(REPO_ROOT / "configs" / "armstrong_5090.yaml")
    assert cfg_yaml.brain4.enable_brain_layout_4 is True


def test_subcortical_sentinel_2026_calibration_and_rejects_eval_seed() -> None:
    with pytest.raises(ValueError, match="disjoint"):
        calibrate_basal_ganglia_quantiles(
            benign_entropies=[1.0, 1.2],
            trap_entropies=[2.5],
            benign_surprises=[0.3, 0.4],
            trap_surprises=[1.2],
            benign_hungers=[0.05, 0.06],
            trap_hungers=[0.40],
            sentinel_seed=2027,
        )

    cal_cfg, stats = calibrate_basal_ganglia_quantiles(
        benign_entropies=[1.1, 1.2, 1.3, 1.4, 1.5],
        trap_entropies=[2.8, 3.1],
        benign_surprises=[0.2, 0.25, 0.3, 0.35, 0.4],
        trap_surprises=[1.1, 1.4],
        benign_hungers=[0.04, 0.05, 0.06, 0.07, 0.08],
        trap_hungers=[0.45, 0.60],
        target_max_far=0.05,
        sentinel_seed=2026,
    )
    assert stats["benign_d2_far"] <= 0.05
    assert stats["benign_stn_far"] <= 0.05
    assert cal_cfg.d2_entropy_threshold > 1.5
    assert cal_cfg.hunger_brake_threshold > 0.08

    amy = AmygdalaSalienceMonitor()
    ben_a = amy.assess(action_text="Given alpha=5, beta=3, compute alpha*beta.", epistemic_hunger=0.02, mtp_surprise=0.1)
    # Issue 5.5: Amygdala escalates strictly on model signals / structured trap_score, never prompt-wording regexes
    trap_a = amy.assess(
        action_text="Query with elevated internal model uncertainty",
        trap_score=0.85,
        epistemic_hunger=0.45,
        mtp_surprise=1.1,
    )
    assert ben_a.force_d2_escalation is False
    assert trap_a.force_d2_escalation is True
    assert trap_a.trap_detected is True
    amy_stats = amy.calibrate_from_sentinel([ben_a.salience_score] * 20, [trap_a.salience_score] * 4, target_max_far=0.05)
    assert amy_stats["benign_far"] <= 0.05
    assert amy_stats["trap_tpr"] == 1.0

    # ACC Ghost sentinel calibration preserves muted layers (tau >= 1.0)
    l_mask = BrodmannLaminarMask(
        model_id="test",
        num_layers=2,
        num_experts_per_layer=8,
        layers={
            0: LayerMaskSpec(layer_idx=0, active_experts=[0, 1, 2, 3], super_experts=[0], ghost_fact_experts=[4, 5], ghost_calc_experts=[6], ghost_dormant_experts=[], chap_scores=[1.0] * 8),
            1: LayerMaskSpec(layer_idx=1, active_experts=[0, 1, 2, 3], super_experts=[0], ghost_fact_experts=[4, 5], ghost_calc_experts=[6], ghost_dormant_experts=[], chap_scores=[1.0] * 8),
        },
    )
    mon = AccGhostMonitor(l_mask, depth_proportional_quorum=True, min_tau_floor=0.05)
    mon.tau_fact[1] = 1.01  # muted Full-Attn sentinel
    gs = mon.calibrate_from_sentinel_masses(
        {0: [0.06, 0.08, 0.07], 1: [0.9, 0.9]},
        {0: [0.04, 0.05], 1: [0.03, 0.04]},
        trap_fact_masses={0: [0.32, 0.35]},
        target_max_far=0.05,
    )
    assert mon.tau_fact[1] == 1.01
    assert mon.tau_fact[0] > 0.08
    assert gs["updated_fact_layers"] == 1


def test_s24_live_subcortical_d2_stn_amygdala_and_abstention_f1() -> None:
    s24 = _load_script("armstrong_t106_s24", "24_generate_noon_executive_dossier.py")
    with tempfile.TemporaryDirectory(prefix="armstrong_t106_s24_") as tmp:
        out = Path(tmp)
        m24 = s24.generate_noon_executive_dossier(
            output_dir=out,
            per_track=2,
            max_new_tokens=None,
            max_new_tokens_cap=128,
            quick=True,
            use_local_anchor=True,
            bootstrap_steps=16,
        )
        assert m24["overall_passed"] is True, m24
        assert m24["demopsd_lowrank_delta"]["trainable_param_count"] > 50_000
        assert m24["demopsd_lowrank_delta"]["dualgpm_orthogonality_residual"] <= 1e-5
        assert m24["rosd_and_uopsd_verification"]["passed"] is True
        assert m24["subcortical_sentinel_calibration_2026"]["benign_far"] <= 0.05

        ab = json.loads((out / "ablation_matrix.json").read_text(encoding="utf-8"))
        for arm_idx in (1, 3):  # Arms b and d
            pw = ab["arms"][arm_idx]["brain4_pathway_counts"]
            assert pw["d1_calls"] > 0, pw
            assert pw["d2_calls"] > 0, pw
            assert pw["stn_calls"] > 0, pw
            assert pw["amygdala_escalations"] > 0, pw
            ext_f1 = ab["arms"][arm_idx]["external_agi_vault_seed2029"]["abstention_f1"]
            assert ext_f1 > 0.0, ab["arms"][arm_idx]["external_agi_vault_seed2029"]
            pub_epi = ab["arms"][arm_idx]["public_agi_vault_seed2029"]["screen_seed2027_per_track"]["epistemic_abstention_f1"]
            pub_abs_f1 = ab["arms"][arm_idx]["public_agi_vault_seed2029"]["screen_abstention_f1"]
            assert pub_epi >= 0.5, ab["arms"][arm_idx]["public_agi_vault_seed2029"]
            assert pub_abs_f1 > 0.0, ab["arms"][arm_idx]["public_agi_vault_seed2029"]
            assert ab["arms"][arm_idx]["public_agi_vault_seed2029"]["n10"] == 0
