"""Phase 5 failing-first regression tests — Category 4 & 6.3 & 6.4 (Training & Self-Improvement).

Self-contained so every test runs directly on parent commit df11903 (failing for the exact
stated defect) and passes on the remediated commit inside a read-only clean clone.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_issue_4_1_4_2_6_3_fail_closed_health_audit_and_reject_diverged_v070(tmp_path: Path) -> None:
    """4.1, 4.2, 6.3: checkpoint_health_audit must FAIL CLOSED on missing artifacts; block diverged v070-rsi; include Rung-4 off-lobe delta."""
    from armstrong.cortex import checkpoint_health_audit

    # Missing report files MUST NOT fail open as healthy=True (Issue 6.3)!
    rep_missing = checkpoint_health_audit.audit_checkpoint_report_files(
        stage1_proof2_path=tmp_path / "does_not_exist_1.json",
        stage2_omega_path=tmp_path / "does_not_exist_2.json",
    )
    assert rep_missing.healthy is False, (
        "audit_checkpoint_report_files failed OPEN (healthy=True) when required audit artifacts were missing!"
    )
    assert rep_missing.hard_rollback_triggered is True

    # Diverged Stage-2 SFT (3.01 -> 10.96) + RLVR KL=4.38e8 MUST be unhealthy and blocked from promotion
    rep_div = checkpoint_health_audit.audit_checkpoint_reports(
        stage2_omega_report={
            "stages": {
                "stage1_sft_brain_v1": {"initial_loss": 3.007, "final_loss": 10.958},
                "stage2_azr_tree_grpo": {"kl_history": [4.38e8], "final_cortex_logit_grad_norm": 60257.6},
            }
        }
    )
    assert rep_div.healthy is False and rep_div.hard_rollback_triggered is True

    # Deprecated diverged v070-rsi anchor must be blocked in cloud launcher & default scripts
    s16_src = (REPO_ROOT / "scripts/16_launch_cloud_connectome_pure_rsi.sh").read_text(encoding="utf-8")
    assert 'HF_SOURCE_REPO="beyblado5/armstrong-18b-a3b-brodmann-v070-rsi"' not in s16_src, (
        "scripts/16 still defaults to deprecated diverged v070-rsi!"
    )


def test_issue_4_3_no_fabricated_paired_accept_outcomes() -> None:
    """4.3: Delete _build_default_paired_accept_outcomes that fabricated n01=5, n10=0 McNemar wins."""
    runner_src = (REPO_ROOT / "src/armstrong/rsi/endogenous_rsi_runner.py").read_text(encoding="utf-8")
    assert "def _build_default_paired_accept_outcomes" not in runner_src, (
        "endogenous_rsi_runner.py still contains fabricated _build_default_paired_accept_outcomes!"
    )
    assert "flips_applied < 5" not in runner_src, (
        "endogenous_rsi_runner.py still synthesizes fake n01=5 flips!"
    )


def test_issue_4_4_4_5_4_6_4_8_no_same_object_before_after_or_marginal_n10_zero() -> None:
    """4.4, 4.5, 4.6, 4.8: Require exact paired item outcomes, ban same-object before/after, and ban marginal n10=0 reconstruction."""
    from armstrong.rsi import statistical_gate

    assert hasattr(statistical_gate, "verify_distinct_paired_checkpoints_and_mcnemar"), (
        "statistical_gate missing verify_distinct_paired_checkpoints_and_mcnemar(before_ckpt, after_ckpt, inc_outcomes, cand_outcomes)"
    )
    # Same checkpoint SHA / same object MUST raise ValueError (Issue 4.6)
    raised_same = False
    try:
        statistical_gate.verify_distinct_paired_checkpoints_and_mcnemar(
            before_checkpoint_sha="abc123",
            after_checkpoint_sha="abc123",
            incumbent_outcomes=[0, 0, 1, 1],
            candidate_outcomes=[0, 0, 1, 1],
            num_hypotheses=1,
        )
    except ValueError:
        raised_same = True
    assert raised_same, "verify_distinct_paired_checkpoints_and_mcnemar allowed identical before/after checkpoint SHA!"

    # Real paired outcomes with n01=8, n10=0 on distinct checkpoints pass exact Holm-Bonferroni McNemar
    res = statistical_gate.verify_distinct_paired_checkpoints_and_mcnemar(
        before_checkpoint_sha="sha_gen0",
        after_checkpoint_sha="sha_gen1",
        incumbent_outcomes=[0] * 10 + [1] * 10,
        candidate_outcomes=[1] * 8 + [0] * 2 + [1] * 10,
        num_hypotheses=2,
    )
    assert res["n01"] == 8 and res["n10"] == 0
    assert res["holm_bonferroni_p"] < 0.05
    assert res["promoted"] is True


def test_issue_4_9_unclamped_kl_nonzero_grad_on_diverged_tokens_and_delta_only_guard() -> None:
    """4.9: Remove +-20 clamp killing KL gradients on diverged tokens; enforce FP32 delta-only lr<=2e-5 & H_select PPL abort guard."""
    from armstrong.training.tree_grpo_loss import TreeGrpoLoss

    loss_fn = TreeGrpoLoss(kl_beta=0.1, clip_eps=0.2, entropy_coef=0.0)
    # Diverged token where cur is 50 nats away from ref (previously clamped at +-20.0 -> ZERO gradient!)
    log_probs = torch.tensor([[-55.0, -52.0]], dtype=torch.float32, requires_grad=True)
    old_lp = torch.tensor([[-5.0, -5.0]], dtype=torch.float32)
    ref_lp = torch.tensor([[-5.0, -5.0]], dtype=torch.float32)
    adv = torch.tensor([0.0], dtype=torch.float32)
    mask = torch.ones_like(log_probs, dtype=torch.long)
    loss, _metrics = loss_fn(log_probs=log_probs, old_log_probs=old_lp, ref_log_probs=ref_lp, advantages=adv, obs_token_mask=mask)
    assert torch.isfinite(loss), f"KL loss must remain finite on diverged tokens, got {loss}"
    loss.backward()
    assert log_probs.grad is not None
    assert torch.isfinite(log_probs.grad).all(), f"Non-finite gradient on diverged token: {log_probs.grad}"
    assert float(log_probs.grad.abs().min().item()) > 1e-4, (
        f"KL gradient vanished ({log_probs.grad}) on diverged tokens due to +-20 log-ratio clamp!"
    )

    from armstrong.training import tree_grpo_loss

    assert hasattr(tree_grpo_loss, "enforce_delta_only_rsi_training_guard"), (
        "tree_grpo_loss missing enforce_delta_only_rsi_training_guard (FP32 deltas only, lr<=2e-5, grad_clip<=0.5, H_select PPL>5% abort)"
    )
    # Rising H_select PPL > 5% above Gen-0 MUST trigger immediate abort & rollback
    abort_res = tree_grpo_loss.enforce_delta_only_rsi_training_guard(
        trainable_param_names=["model.language_model.layers.0.mlp.experts.delta_A"],
        lr=1e-5,
        max_grad_norm=0.5,
        gen0_h_select_ppl=10.0,
        current_h_select_ppl=10.8,
        approx_kl=0.01,
    )
    assert abort_res["abort_and_rollback"] is True


def test_issue_6_4_sub8b_gen0_to_genn_cold_reload_rsi_loop_wired() -> None:
    """6.4: --create-sub8b-next-model must wire real cold-reloaded Gen-0 -> Gen-N (N in {1,2}) delta-only promotion loop."""
    s18_src = (REPO_ROOT / "scripts/18_run_v080_neuromorphic_hyper_rsi.py").read_text(encoding="utf-8")
    assert "run_sub8b_delta_only_gen_loop" in s18_src, (
        "scripts/18 --create-sub8b-next-model still evaluates Gen-0 only without a cold-reloaded Gen-0 -> Gen-N RSI loop!"
    )
