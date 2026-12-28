"""Behavioral regression tests — Category 4 & 6.3 (Training Guards, Health Audit, Publish Gate)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_07 = REPO_ROOT / "scripts/07_push_hf_checkpoint.py"


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_issue_4_1_4_2_6_3_fail_closed_health_audit_v070_ban_and_publish_gate(tmp_path: Path) -> None:
    """4.1, 4.2, 6.3: Health audit fails closed on {}, missing fields, NaN, or diverged v070; v070-rsi banned unconditionally; scripts/07 refuses unverified publish."""
    from armstrong.cortex import checkpoint_health_audit
    from armstrong.integrity.anti_regression_gates import validate_anchor_repo_allowed

    # Missing report files fail closed
    rep_missing = checkpoint_health_audit.audit_checkpoint_report_files(
        stage1_proof2_path=tmp_path / "missing_1.json",
        stage2_omega_path=tmp_path / "missing_2.json",
    )
    assert rep_missing.healthy is False and rep_missing.hard_rollback_triggered is True

    # Empty dict {} and NaN values fail closed
    assert checkpoint_health_audit.audit_checkpoint_reports(stage1_proof2_report={}).healthy is False
    assert checkpoint_health_audit.audit_checkpoint_reports(stage2_omega_report={"stages": {}}).healthy is False
    rep_nan = checkpoint_health_audit.audit_checkpoint_reports(
        stage2_omega_report={
            "stages": {
                "stage1_sft_brain_v1": {"initial_loss": 2.0, "final_loss": float("nan")},
                "stage2_azr_tree_grpo": {"kl_history": [0.01], "final_cortex_logit_grad_norm": 1.0},
            }
        }
    )
    assert rep_nan.healthy is False

    # Diverged Stage-2 v070 fails closed
    rep_div = checkpoint_health_audit.audit_checkpoint_reports(
        stage2_omega_report={
            "stages": {
                "stage1_sft_brain_v1": {"initial_loss": 3.007, "final_loss": 10.958},
                "stage2_azr_tree_grpo": {"kl_history": [4.38e8], "final_cortex_logit_grad_norm": 60257.6},
            }
        }
    )
    assert rep_div.healthy is False and rep_div.hard_rollback_triggered is True

    # Deprecated v070-rsi anchor is unconditionally rejected
    with pytest.raises(ValueError):
        validate_anchor_repo_allowed("beyblado5/armstrong-18b-a3b-brodmann-v070-rsi")

    # scripts/07 must refuse to publish without a passing health report matching the checkpoint weights_digest
    from armstrong.rsi.ring0_evaluator import compute_checkpoint_weights_digest

    s07 = _load_mod(SCRIPT_07, "armstrong_s07_t42")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model.safetensors").write_bytes(b"real-bytes-abc")

    with pytest.raises((RuntimeError, ValueError, FileNotFoundError)):
        s07.verify_health_report_for_publish(ckpt, health_report_path=None)

    # Wrong weights_digest must fail
    bad_hr = tmp_path / "bad_health.json"
    bad_hr.write_text(
        json.dumps({"healthy": True, "hard_rollback_triggered": False, "weights_digest": "0" * 64}),
        encoding="utf-8",
    )
    with pytest.raises((RuntimeError, ValueError)):
        s07.verify_health_report_for_publish(ckpt, health_report_path=bad_hr)

    # Matching weights_digest + healthy=True + passing stage2 evidence passes
    good_digest = compute_checkpoint_weights_digest(ckpt)
    good_hr = tmp_path / "good_health.json"
    good_hr.write_text(
        json.dumps(
            {
                "healthy": True,
                "hard_rollback_triggered": False,
                "weights_digest": good_digest,
                "stage2_omega_report": {
                    "stages": {
                        "stage1_sft_brain_v1": {"initial_loss": 2.0, "final_loss": 1.5},
                        "stage2_azr_tree_grpo": {"kl_history": [0.01], "final_cortex_logit_grad_norm": 1.0},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    verified = s07.verify_health_report_for_publish(ckpt, health_report_path=good_hr)
    assert verified["weights_digest"] == good_digest


def test_issue_4_9_monotone_kl_slope_and_nan_inf_negative_training_guards() -> None:
    """4.9: KL penalty slope is strictly non-decreasing (no drop at gap=12); training guards reject NaN, inf, and negative inputs."""
    from armstrong.cortex.checkpoint_health_audit import (
        Stage2TrainingRollbackGuard,
        TrainingDivergenceRollbackError,
    )
    from armstrong.training.tree_grpo_loss import TreeGrpoLoss, enforce_delta_only_rsi_training_guard

    loss_fn = TreeGrpoLoss(kl_beta=0.1, clip_eps=0.2, entropy_coef=0.0)
    gaps = [1.0, 5.0, 11.0, 12.0, 13.0, 25.0, 50.0]
    slopes = []
    for gap in gaps:
        lp = torch.tensor([[-5.0 - gap]], dtype=torch.float32, requires_grad=True)
        ref = torch.tensor([[-5.0]], dtype=torch.float32)
        loss, _ = loss_fn(
            log_probs=lp,
            old_log_probs=ref,
            ref_log_probs=ref,
            advantages=torch.tensor([0.0]),
            obs_token_mask=torch.ones_like(lp, dtype=torch.long),
        )
        assert torch.isfinite(loss), f"Non-finite KL loss at gap={gap}"
        loss.backward()
        assert lp.grad is not None and torch.isfinite(lp.grad).all()
        g = float(lp.grad.abs().item())
        assert g > 1e-4, f"Vanished KL grad at gap={gap}: {g}"
        slopes.append(g)

    for i in range(1, len(slopes)):
        assert slopes[i] >= slopes[i - 1] - 1e-4, (
            f"KL slope dropped between gap={gaps[i-1]} ({slopes[i-1]:.4f}) and gap={gaps[i]} ({slopes[i]:.4f})"
        )

    # Stage2TrainingRollbackGuard must reject NaN, +inf, -inf, and negative inputs
    tiny_model = torch.nn.Linear(4, 4)
    guard = Stage2TrainingRollbackGuard(tiny_model)
    for bad_val in (float("nan"), float("inf"), float("-inf"), -0.5):
        with pytest.raises((TrainingDivergenceRollbackError, ValueError)):
            guard.check_sft_step(bad_val)
        with pytest.raises((TrainingDivergenceRollbackError, ValueError)):
            guard.check_rlvr_step(bad_val, grad_norm=1.0)
        with pytest.raises((TrainingDivergenceRollbackError, ValueError)):
            guard.check_rlvr_step(0.01, grad_norm=bad_val)

    # Delta-only guard aborts on >5% PPL regression or non-finite inputs
    abort_res = enforce_delta_only_rsi_training_guard(
        trainable_param_names=["model.language_model.layers.0.mlp.experts.delta_A"],
        lr=1e-5,
        max_grad_norm=0.5,
        gen0_h_select_ppl=10.0,
        current_h_select_ppl=10.8,
        approx_kl=0.01,
    )
    assert abort_res["abort_and_rollback"] is True
    assert math.isfinite(slopes[-1])
