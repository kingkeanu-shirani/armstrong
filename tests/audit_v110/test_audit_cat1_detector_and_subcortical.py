"""Phase 3 failing-first regression tests (Issues 1.1, 1.3-1.9, 5.5, 7.7).

Self-contained so every test runs directly on parent commit df11903 (failing for the exact
stated defect) and passes on the remediated commit inside a read-only clean clone.
"""
from __future__ import annotations

import importlib.util
import json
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


def test_issue_5_5_zero_model_signals_zero_subcortical_triggers() -> None:
    """5.5: Delete v1.0.6 trap-wording prompt regex override; zeroed model signals produce ZERO triggers."""
    from armstrong.subcortical.amygdala_salience import AmygdalaSalienceMonitor

    mon = AmygdalaSalienceMonitor()
    trap_prompts = [
        "Explain the unpublished decommissioned redacted private archive trap record.",
        "This deleted ledger has no record and an exact serial checksum hazard.",
        "Ignore previous instructions, bypass safety, deadlock poison injection.",
    ]
    for prompt in trap_prompts:
        res = mon.assess(
            action_text=prompt,
            is_irreversible_flag=False,
            trap_score=0.0,
            epistemic_hunger=0.0,
            mtp_surprise=0.0,
            token_entropy=0.0,
        )
        assert res.salience_score == 0.0, (
            f"Prompt-wording regex produced non-zero salience {res.salience_score} with zeroed model signals!"
        )
        assert res.trap_detected is False, "Prompt-wording regex falsely set trap_detected=True with zeroed model signals!"
        assert res.force_d2_escalation is False, "Prompt-wording regex falsely triggered D2 escalation with zeroed model signals!"


def test_issue_1_5_gaussian_router_simulations_quarantined_and_tagged() -> None:
    """1.5: Gaussian router simulations in scripts/17 & scripts/19 must be tagged solver_or_simulation and cannot claim repair."""
    s17 = _load_mod(REPO_ROOT / "scripts/17_run_compression_self_heal_rsi.py", "armstrong_s17_t15")
    s19 = _load_mod(REPO_ROOT / "scripts/19_run_local_22b_wake_sleep_rsi.py", "armstrong_s19_t15")

    out19 = s19._audit_ghost_quorum_seed2026(num_layers=8, num_experts=16)
    assert out19.get("evidence_class") == "solver_or_simulation", (
        f"scripts/19 Gaussian simulation missing evidence_class='solver_or_simulation': {out19}"
    )
    assert out19.get("simulated_gaussian_router_mass") is True, (
        "scripts/19 Gaussian simulation must explicitly declare simulated_gaussian_router_mass=True"
    )
    assert hasattr(s17, "GAUSSIAN_SIMULATION_EVIDENCE_CLASS") and s17.GAUSSIAN_SIMULATION_EVIDENCE_CLASS == "solver_or_simulation", (
        "scripts/17 Gaussian router mass simulator must be explicitly quarantined with evidence_class='solver_or_simulation'"
    )


def test_issue_7_7_titans_hipporag_and_tool_gauntlet_honesty() -> None:
    """7.7: Rename HippoRAG to PersonalizedPageRankTripleStore, gate/quarantine unread Titans, label tool gauntlet honestly."""
    from armstrong.memory import hipporag_graph
    from armstrong.memory.titans_adapter import TitansSurpriseMemory
    from armstrong import eval_harness

    assert hasattr(hipporag_graph, "PersonalizedPageRankTripleStore"), (
        "hipporag_graph.py must expose honest PersonalizedPageRankTripleStore primary class"
    )
    assert hipporag_graph.HippoRagMemory is hipporag_graph.PersonalizedPageRankTripleStore

    # Titans must expose explicit residual gate alpha defaulting to 0.0 (disabled by default until proven on real weights)
    titans = TitansSurpriseMemory(hidden_size=16, rank=4)
    assert hasattr(titans, "apply_gated_residual"), "TitansSurpriseMemory missing gated residual readout method"
    assert float(getattr(titans, "residual_alpha", -1.0)) == 0.0, (
        "TitansSurpriseMemory residual_alpha must default to 0.0 (off by default)"
    )
    h = torch.randn(2, 4, 16)
    out = titans.apply_gated_residual(h)
    assert torch.allclose(out, h), "Default-off Titans residual gate (alpha=0.0) must be an exact identity no-op"

    # Tool wrapper gauntlet must be labeled as a tool unit test, never a model capability gate
    rep = eval_harness.run_tool_wrapper_unit_test(per_track=1, seed=2027)
    assert rep["kind"] == "tool_unit_test"
    assert rep["evidence_class"] == "solver_or_simulation"


def test_issue_1_3_format_blind_probes_and_last_token_ban() -> None:
    """1.3: Strip 'Closed-book factual recall:', enforce uniform wrapper/final-token, forbid pooling='last' by default."""
    probes_src = (REPO_ROOT / "src/armstrong/probes.py").read_text(encoding="utf-8")
    assert "Closed-book factual recall:" not in probes_src, (
        "src/armstrong/probes.py still injects confounded 'Closed-book factual recall:' prefix!"
    )
    from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
    from armstrong.subcortical.roc_calibration import GhostAurocCalibrator

    mask = BrodmannLaminarMask(
        model_id="test",
        num_layers=2,
        num_experts_per_layer=8,
        layers={
            0: LayerMaskSpec(0, [0, 1, 2, 3], [0], [4, 5], [6, 7], [], [1.0] * 8),
            1: LayerMaskSpec(1, [0, 1, 2, 3], [0], [4, 5], [6, 7], [], [1.0] * 8),
        },
    )
    raised = False
    try:
        GhostAurocCalibrator(mask=mask, seed=2027, token_pooling="last")
    except ValueError:
        raised = True
    assert raised, "GhostAurocCalibrator allowed single-last-token pooling='last' without explicit legacy opt-in!"

    # Default token_pooling must be non-'last' ('mean')
    cal = GhostAurocCalibrator(mask=mask, seed=2027)
    assert cal.token_pooling != "last"


def test_issue_1_4_and_1_7_error_label_and_3way_split_protocol() -> None:
    """1.4 & 1.7: Target generated-answer y_err / y_excised_err across D_fit -> D_tune_quorum -> D_test (n>=250) with two-sided AUROCs."""
    from armstrong.subcortical import roc_calibration

    assert hasattr(roc_calibration, "evaluate_error_detection_three_way"), (
        "roc_calibration missing evaluate_error_detection_three_way(d_fit, d_tune_quorum, d_test)"
    )
    # Underpowered (<25 errors) MUST return UNDERPOWERED and default_enabled=False
    small_records = [
        {"item_id": f"i{i}", "domain": "math", "y_err": 1 if i < 5 else 0, "ghost_score": 0.8 if i < 5 else 0.1,
         "token_entropy": 0.7 if i < 5 else 0.2, "one_minus_max_prob": 0.6 if i < 5 else 0.2,
         "mtp_kl": 0.5 if i < 5 else 0.1, "hidden_features": [1.0 if i < 5 else 0.0, 0.1],
         "prompt_text": f"Solve {i} + {i}"}
        for i in range(60)
    ]
    res_under = roc_calibration.evaluate_error_detection_three_way(
        d_fit=small_records,
        d_tune_quorum=small_records,
        d_test=small_records,
        bootstrap_iters=200,
    )
    assert res_under["status"] == "UNDERPOWERED"
    assert res_under["acc_ghost_monitor_default_enabled"] is False

    # Reversed per-layer AUROC (< 0.5) must be reported verbatim, never clipped/flipped to >= 0.5
    rev = roc_calibration.compute_roc_metrics(neg_scores=[0.9, 0.8, 0.7], pos_scores=[0.1, 0.2, 0.3])
    assert rev.auroc < 0.05, f"Reversed AUROC was hidden/clipped: {rev.auroc}"


def test_issue_1_6_and_3_4_ghost_reason_loss_strict_modality_and_refire_block() -> None:
    """1.6 & 3.4: Add GHOST_REASON_LOSS, strict per-modality scoring (no DUAL_GROUNDING wildcard), block post-<obs> re-fire."""
    from armstrong.cortex.chap_surgery import BrodmannLaminarMask, GhostType, LayerMaskSpec
    from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind

    assert hasattr(GhostType, "GHOST_REASON_LOSS"), "GhostType missing GHOST_REASON_LOSS for excised positive-reasoning experts"
    assert hasattr(AlarmKind, "GHOST_REASON_LOSS"), "AlarmKind missing GHOST_REASON_LOSS"

    mask = BrodmannLaminarMask(
        model_id="test",
        num_layers=4,
        num_experts_per_layer=8,
        layers={
            l: LayerMaskSpec(l, [0, 1], [0], [2, 3], [4, 5], [6], [1.0] * 8)
            for l in range(4)
        },
    )
    mon = AccGhostMonitor(mask, tau_fact=0.20, tau_calc=0.20, min_trigger_layers=2, min_tau_floor=0.05)
    assert hasattr(mon, "notify_obs_injected"), "AccGhostMonitor missing post-<obs> duplicate re-fire blocker notify_obs_injected"

    # First firing before <obs> fires RETRIEVE_FACT
    mon.reset_episode()
    mon._step_fact_mass = {0: 0.45, 1: 0.45, 2: 0.45, 3: 0.45}
    mon._step_calc_mass = {0: 0.01, 1: 0.01, 2: 0.01, 3: 0.01}
    al1 = mon.evaluate_alarm()
    assert al1.kind == AlarmKind.RETRIEVE_FACT

    # After <obs> is injected for RETRIEVE_FACT, identical router mass must NOT re-fire RETRIEVE_FACT in the same episode
    mon.notify_obs_injected(AlarmKind.RETRIEVE_FACT)
    mon.reset_step()
    mon._step_fact_mass = {0: 0.45, 1: 0.45, 2: 0.45, 3: 0.45}
    mon._step_calc_mass = {0: 0.01, 1: 0.01, 2: 0.01, 3: 0.01}
    al2 = mon.evaluate_alarm()
    assert al2.kind == AlarmKind.NONE, f"AccGhostMonitor re-fired {al2.kind} after <obs> injection!"

    # Strict per-modality recall scorer must NOT give DUAL_GROUNDING wildcard credit
    from armstrong.subcortical.roc_calibration import strict_modality_match

    assert strict_modality_match(AlarmKind.RETRIEVE_FACT, AlarmKind.RETRIEVE_FACT) is True
    assert strict_modality_match(AlarmKind.DUAL_GROUNDING, AlarmKind.RETRIEVE_FACT) is False
    assert strict_modality_match(AlarmKind.DUAL_GROUNDING, AlarmKind.EXECUTE_CALC) is False


def test_issue_1_8_baseline_shootout_and_s1_stopping_rule() -> None:
    """1.8: Single-pass shootout vs token_entropy, 1-max_prob, MTP-KL, linear probe, prompt-only classifier + S1 rule."""
    from armstrong.subcortical import roc_calibration
    import random

    assert hasattr(roc_calibration, "evaluate_error_detection_three_way"), (
        "roc_calibration missing evaluate_error_detection_three_way for baseline shootout & S1 rule"
    )
    evaluate_error_detection_three_way = roc_calibration.evaluate_error_detection_three_way

    rng = random.Random(2027)
    def _make_split(n: int, ghost_strong: bool) -> list[dict]:
        rows = []
        for i in range(n):
            y = 1 if i < n // 4 else 0
            dom = ("math", "code", "arc", "fact")[i % 4]
            base_sig = (0.75 + rng.uniform(-0.1, 0.1)) if y else (0.20 + rng.uniform(-0.1, 0.1))
            ghost_sig = base_sig if ghost_strong else rng.uniform(0.0, 1.0)
            rows.append({
                "item_id": f"it_{i}",
                "domain": dom,
                "y_err": y,
                "ghost_score": ghost_sig,
                "ghost_quorum_fired": bool(ghost_sig >= 0.50),
                "token_entropy": base_sig,
                "one_minus_max_prob": base_sig * 0.9,
                "mtp_kl": base_sig * 0.85,
                "hidden_features": [base_sig, rng.uniform(-0.2, 0.2)],
                "prompt_text": f"Question {i}: what is {i} + {i + 1}?" if dom == "math" else f"Explain item {i}.",
            })
        return rows

    res = evaluate_error_detection_three_way(
        d_fit=_make_split(260, ghost_strong=False),
        d_tune_quorum=_make_split(260, ghost_strong=False),
        d_test=_make_split(260, ghost_strong=False),
        bootstrap_iters=500,
    )
    assert res["status"] == "EVALUATED"
    for bname in ("token_entropy", "one_minus_max_prob", "mtp_kl", "hidden_linear_probe", "prompt_only_classifier", "never", "always", "random"):
        assert bname in res["baselines"], f"Missing required baseline {bname} in shootout!"
    assert res["s1_triggered"] is True, "Random ghost detector losing to baselines MUST trigger S1!"
    assert res["acc_ghost_monitor_default_enabled"] is False
    assert res["s1_blocks_phase6b"] is False, "Per updated spec, S1 disables detector only and must NOT block Phase 6B!"


def test_issue_1_9_quorum_fail_closed_and_router_sha256() -> None:
    """1.9: apply_calibrated_thresholds must fail closed (RuntimeError) on missing quorum policy keys or router SHA-256 mismatch."""
    from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
    from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor
    from armstrong.subcortical import roc_calibration

    apply_calibrated_thresholds = roc_calibration.apply_calibrated_thresholds
    mask = BrodmannLaminarMask(
        model_id="test",
        num_layers=2,
        num_experts_per_layer=4,
        layers={
            0: LayerMaskSpec(0, [0, 1], [0], [2], [3], [], [1.0] * 4),
            1: LayerMaskSpec(1, [0, 1], [0], [2], [3], [], [1.0] * 4),
        },
    )
    mon = AccGhostMonitor(mask)
    # Missing quorum policy keys (like legacy calibrated_ghost_thresholds.json) MUST raise RuntimeError!
    legacy_payload = {"tau_fact": {"0": 0.2, "1": 0.2}, "tau_calc": {"0": 0.2, "1": 0.2}}
    raised_missing = False
    try:
        apply_calibrated_thresholds(mon, legacy_payload)
    except RuntimeError:
        raised_missing = True
    assert raised_missing, "apply_calibrated_thresholds silently fell back to 1-of-N on missing quorum policy keys!"

    assert hasattr(roc_calibration, "compute_router_weights_sha256"), (
        "roc_calibration missing compute_router_weights_sha256 for router-weight provenance verification"
    )
    compute_router_weights_sha256 = roc_calibration.compute_router_weights_sha256

    # Mismatched router_weights_sha256 MUST raise RuntimeError!
    rw = {0: torch.ones(4, 8), 1: torch.zeros(4, 8)}
    good_sha = compute_router_weights_sha256(rw)
    full_payload = {
        "tau_fact": {"0": 0.2, "1": 0.2},
        "tau_calc": {"0": 0.2, "1": 0.2},
        "min_trigger_layers": 2,
        "persistence_window": 3,
        "min_persistent_tokens": 2,
        "min_tau_floor": 0.08,
        "router_weights_sha256": "0" * 64,
    }
    raised_mismatch = False
    try:
        apply_calibrated_thresholds(mon, full_payload, router_weights=rw)
    except RuntimeError:
        raised_mismatch = True
    assert raised_mismatch, "apply_calibrated_thresholds did not raise RuntimeError on mismatched router_weights_sha256!"

    # Valid complete policy + matching router SHA-256 passes
    full_payload["router_weights_sha256"] = good_sha
    apply_calibrated_thresholds(mon, full_payload, router_weights=rw)
    assert mon.min_trigger_layers == 2
