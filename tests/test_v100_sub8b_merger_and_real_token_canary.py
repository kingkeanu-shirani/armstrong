"""Tests for Checkpoint Health Guard, Sub-8B Structural Merger (REAP + Sub-MoE + CS-MoE), and Ring-0/Ring-1."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from armstrong.config import SubstrateConfig
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.checkpoint_health_audit import (
    CheckpointHealthConfig,
    GhostPrefillHijackGuard,
    Stage2TrainingRollbackGuard,
    TrainingDivergenceRollbackError,
    audit_checkpoint_health,
    audit_checkpoint_report_files,
    audit_checkpoint_reports,
    probe_gdn_kernel_backend,
)
from armstrong.cortex.sub8b_merger import (
    Sub8BBudgetConfig,
    Sub8BStructuralMerger,
    build_csmoe_meta_expert,
    build_submoe_shared_basis,
    compute_linear_cka,
    compute_reap_saliency,
    compute_sub8b_parameter_budget,
    naive_hcsmoe_weight_average,
    recalibrate_router_kl,
)
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity


def _make_mini_substrate(num_layers: int = 8, num_experts: int = 16):
    torch.manual_seed(2027)
    cfg = SubstrateConfig(
        num_hidden_layers=num_layers,
        hidden_size=32,
        num_experts=num_experts,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        vocab_size=128,
    )
    model = SyntheticQwen36MoE(cfg)
    sub = CorticalSubstrate(model=model, cfg=cfg)
    mask = BrodmannLaminarMask(
        model_id="mini",
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
        layers={
            l: LayerMaskSpec(l, list(range(num_experts // 2)), [0], list(range(num_experts // 2, num_experts)), [], [], [1.0] * num_experts)
            for l in range(num_layers)
        },
    )
    return sub, mask


def test_flaw2_checkpoint_health_audit_catches_v070_and_kl_explosion(tmp_path: Path) -> None:
    # 1. Real v0.7.0 H100 forensic reports must trigger rollback & clean-base re-anchor
    #    (In clean clones where gitignored artifacts/v070_h100_brodmann is absent, also assert
    #     fail-closed behavior on missing files and validate against schema-identical fixtures.)
    s1 = REPO_ROOT / "artifacts/v070_h100_brodmann/stage1_verify/real_weight_proof2_report.json"
    s2 = REPO_ROOT / "artifacts/v070_h100_brodmann/stage2_omega/omega_train_and_cut_report.json"
    if not (s1.is_file() and s2.is_file()):
        rep_missing = audit_checkpoint_report_files(stage1_proof2_path=s1, stage2_omega_path=s2)
        assert rep_missing.healthy is False
        assert rep_missing.hard_rollback_triggered is True
        s1 = tmp_path / "real_weight_proof2_report.json"
        s2 = tmp_path / "omega_train_and_cut_report.json"
        s1.write_text(
            json.dumps(
                {
                    "ghost_alarm_metrics": {
                        "reason_false_alarm_rate": 0.95,
                        "counts_by_kind": {"NONE": 0},
                    },
                    "neuromorphic_tool_pruned": {
                        "prefill_skip_invocations": 18,
                        "D_reason": 0.05,
                    },
                }
            ),
            encoding="utf-8",
        )
        s2.write_text(
            json.dumps(
                {
                    "stages": {
                        "stage1_sft_brain_v1": {"initial_loss": 1.8, "final_loss": 3.4},
                        "stage2_azr_tree_grpo": {
                            "kl_history": [1_250_000.0],
                            "final_cortex_logit_grad_norm": 420.0,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
    rep = audit_checkpoint_report_files(stage1_proof2_path=s1, stage2_omega_path=s2)
    assert rep.healthy is False
    assert rep.hard_rollback_triggered is True
    assert rep.reanchor_recommended is True
    assert rep.prefill_skip_hijack_detected is True
    assert rep.recommended_anchor == "clean_base_qwen36"
    assert rep.rlvr_max_approx_kl is not None and rep.rlvr_max_approx_kl > 1e6

    # 2. Simulated KL explosion > 0.05 caught by online Stage2TrainingRollbackGuard
    tiny = torch.nn.Linear(8, 8)
    w_before = tiny.weight.detach().clone()
    guard = Stage2TrainingRollbackGuard(tiny, CheckpointHealthConfig(max_approx_kl=0.05))
    assert guard.check_sft_step(2.0) is True
    with pytest.raises(TrainingDivergenceRollbackError):
        guard.check_sft_step(4.5)
    assert torch.equal(tiny.weight.detach(), w_before)
    assert guard.rollbacks == 1

    with torch.no_grad():
        tiny.weight.add_(5.0)
    with pytest.raises(TrainingDivergenceRollbackError):
        guard.check_rlvr_step(0.12)
    assert torch.equal(tiny.weight.detach(), w_before)
    assert guard.rollbacks == 2

    # 3. Live base-vs-candidate health check detects divergence
    base = torch.nn.Linear(16, 16)
    cand = torch.nn.Linear(16, 16)
    cand.load_state_dict(base.state_dict())
    batches = [torch.randint(0, 16, (2, 8), generator=torch.Generator().manual_seed(1969))]
    # Wrap as token-embedding linear stub
    class _Stub(torch.nn.Module):
        def __init__(self, lin: torch.nn.Linear) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(16, 16)
            with torch.no_grad():
                self.emb.weight.copy_(torch.eye(16))
            self.lin = lin

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.lin(self.emb(input_ids))

    clean = audit_checkpoint_health(_Stub(cand), _Stub(base), batches)
    assert clean.healthy is True
    assert clean.mean_kl_vs_base == 0.0

    # 4. Ghost prefill-hijack circuit breaker vetoes saturated sentinels
    breaker = GhostPrefillHijackGuard(window_size=12, max_trigger_fraction=0.80, min_samples_before_trip=5)
    outcomes = [
        breaker.observe_and_filter("DUAL_GROUNDING", active_trigger_layers=list(range(35)), total_active_sentinels=40)[0]
        for _ in range(10)
    ]
    assert "NONE" in outcomes
    assert breaker.vetoes_issued >= 1

    # 5. Kernel backend probe returns honest status without crashing on CPU
    probe = probe_gdn_kernel_backend()
    assert probe["backend"] in {"fused_triton_cuda", "reference_pytorch_fallback"}
    assert "setup_script" in probe


def test_flaw3_sub8b_budget_and_structural_merger_beats_hcsmoe() -> None:
    budget = compute_sub8b_parameter_budget(Sub8BBudgetConfig())
    assert budget["evidence_class"] == "projection"
    assert budget["is_pass_gate"] is False
    assert float(budget["routed_delta_bpw_assumed"]) == 16.0
    assert float(budget["vit_keep_fraction_assumed"]) == 1.0
    assert int(budget["mtp_retained_experts_assumed"]) == 256

    # Also verify exact unit math on Sub-MoE vs naive HC-SMoE
    gen = torch.Generator().manual_seed(1969)
    weights = {i: torch.randn((32, 24), generator=gen) for i in range(4)}
    grp = build_submoe_shared_basis(weights, rank=6)
    hc = naive_hcsmoe_weight_average(weights)
    x = torch.randn((16, 24), generator=gen)
    sub_err = sum(float((x @ weights[i].T - grp.forward_expert(x, i)).pow(2).mean().item()) for i in range(4))
    hc_err = sum(float((x @ weights[i].T - x @ hc.T).pow(2).mean().item()) for i in range(4))
    assert sub_err < hc_err

    # REAP favors high activation-norm experts over low-norm noise
    rp = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    norms = torch.tensor([[10.0, 0.5], [10.0, 0.5]])
    sal = compute_reap_saliency(rp, norms)
    assert float(sal[0].item()) > float(sal[1].item()) * 10.0

    # CKA & CS-MoE cross-layer block
    a = torch.randn((12, 16), generator=gen)
    assert compute_linear_cka(a, a) > 0.999
    meta = build_csmoe_meta_expert({0: weights[0], 1: weights[1], 2: weights[2]}, adapter_rank=4)
    assert meta.physical_param_count() < meta.full_equivalent_param_count()

    # Router KL recalibration strictly reduces KL
    w_r = torch.randn((8, 16), generator=gen)
    x_h = torch.randn((32, 16), generator=gen)
    _wm, r_stats = recalibrate_router_kl(x_h, w_r, [[0, 1], [2, 3], [4, 5], [6, 7]], steps=40, lr=0.05)
    assert r_stats["kl_after"] <= r_stats["kl_before"]

    # End-to-end live substrate merge
    sub, mask = _make_mini_substrate(num_layers=8, num_experts=16)
    merger = Sub8BStructuralMerger(calibration_seed=1969, reap_keep_fraction=0.5, cluster_ratio=0.5, submoe_rank=4, csmoe_adapter_rank=4)
    rep = merger.merge_substrate(sub, laminar_mask=mask, calibration_tokens=16)
    assert rep.passed is True
    assert rep.submoe_beats_hcsmoe is True
    assert rep.ghost_receptors_preserved is True
    assert rep.shared_experts_preserved is True
    assert rep.live_params_after < rep.live_params_before


def test_ring0_and_ring1_ast_firewall_intact() -> None:
    hashes = verify_integrity(REPO_ROOT / "artifacts/ring0_sha256_manifest.json", repo_root=REPO_ROOT)
    assert len(hashes) == len(RING0_PROTECTED_FILES)
    ast_rep = audit_ring1_tree(REPO_ROOT / "src/armstrong")
    assert ast_rep.passed, ast_rep.summary()
