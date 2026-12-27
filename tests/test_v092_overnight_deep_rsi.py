"""Tests for v1.0.4 (TASK-20261226-06): single-model DemoPSD/OPSD and 24-cycle Wake-Sleep SWR RSI."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from armstrong.rsi.disagreement_opd import (
    DemoPsdConfig,
    compute_demopsd_barycenter_teacher_logprobs,
    compute_demopsd_loss,
    run_demopsd_verification_step,
)


def _load_s23():
    p = REPO_ROOT / "scripts" / "23_run_overnight_24cycle_deep_rsi.py"
    spec = importlib.util.spec_from_file_location("armstrong_test_s23", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demopsd_barycenter_prevents_extreme_hint_leakage() -> None:
    gen = torch.Generator(device="cpu").manual_seed(1969)
    s_logits = torch.randn((1, 8, 32), generator=gen) * 0.5
    t_logits = s_logits.clone()
    # Low disagreement on [0..3], extreme disagreement on [4..7]
    t_logits[:, 4:, :] = torch.randn((1, 4, 32), generator=gen) * 3.5

    bary_logp, alpha_map, raw_kl = compute_demopsd_barycenter_teacher_logprobs(
        s_logits,
        t_logits,
        temperature=1.0,
        disagreement_scale=0.25,
        base_alpha_student=0.05,
        max_alpha_student=0.85,
    )
    assert bary_logp.shape == s_logits.shape
    assert torch.isfinite(bary_logp).all()
    assert float(raw_kl[:, 4:].mean().item()) > float(raw_kl[:, :4].mean().item()) * 5.0
    assert float(alpha_map[:, 4:].mean().item()) > float(alpha_map[:, :4].mean().item()) + 0.35


def test_demopsd_verification_step_obs_zero_grad_and_kl_guard() -> None:
    rep = run_demopsd_verification_step(seed=1969, steps=12)
    assert rep["passed"] is True, rep
    assert rep["obs_max_abs_grad"] == 0.0
    assert rep["extra_teacher_vram_bytes"] == 0
    assert rep["alpha_monotonic_guard"] is True
    assert rep["entropy_ratio"] >= 0.80
    assert rep["kl_reduced"] is True
    assert rep["final_metrics"]["approx_kl_all_tokens"] <= 0.05

    # Explicit KL ceiling violation must flag kl_ceiling_exceeded=True
    s = torch.zeros((1, 4, 8))
    t = torch.zeros((1, 4, 8))
    s[..., 0] = 10.0
    t[..., 1] = 10.0
    _loss, m = compute_demopsd_loss(
        s, t, cfg=DemoPsdConfig(base_alpha_student=0.0, max_alpha_student=0.0, max_approx_kl=0.05)
    )
    assert m.kl_ceiling_exceeded is True


def test_s23_demopsd_wake_sleep_swr_quick_end_to_end() -> None:
    s23 = _load_s23()
    with tempfile.TemporaryDirectory(prefix="armstrong_t_v092_") as tmp:
        rep = s23.run_v104_deep_rsi_campaign(
            cycles=8,
            pack_format="hybrid_hub4_uint8",
            fuzz_trials=60,
            max_composition_depth=4,
            output_dir=Path(tmp),
            quick=True,
        )
        assert rep["overall_passed"] is True, rep
        assert rep["secret_scan"] == "SECRET_SCAN_CLEAN"
        assert rep["airgap_guard"]["blocked_attempts"] == 0
        assert rep["demopsd_single_model_run"]["single_model_same_instance"] is True
        assert rep["demopsd_single_model_run"]["extra_teacher_vram_bytes"] == 0
        assert rep["demopsd_single_model_run"]["obs_max_abs_grad"] == 0.0
        assert rep["demopsd_single_model_run"]["protected_shared_mtp_max_delta"] == 0.0
        assert rep["demopsd_single_model_run"]["final_metrics"]["approx_kl_all_tokens"] <= 0.05
        assert rep["sub8b_physical_checkpoint"]["under_8b_hard_gate"] is True
        assert rep["sub8b_physical_checkpoint"]["projected_40l_budget"]["total_under_7p6b"] is True
        swr = rep["wake_sleep_swr"]
        assert swr["cycles_promoted"] == 8
        assert swr["max_dualgpm_orthogonality_residual"] <= 1e-5
        assert swr["physical_byte_delta"] <= 0
        assert swr["cumulative_ledger_byte_delta"] < 0
        assert swr["min_fuzz_trials_run"] >= 60
        assert swr["max_composition_depth"] <= 4
        assert swr["compositional_dag_skills"] >= 4
        assert (Path(tmp) / "cerebellar_skill_dag.json").is_file()
        assert (Path(tmp) / "v104_demopsd_wake_sleep_report.json").is_file()
