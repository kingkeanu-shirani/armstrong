"""Behavioral regression tests — Category 1, 2.9-2.10, 5.5, 7.7 (Detector & Subcortical)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_34 = REPO_ROOT / "scripts/34_run_phase6_audit_pod.py"


def _make_synthetic_mask_and_substrate(num_layers: int = 4, num_experts: int = 8):
    from armstrong.config import ArmstrongConfig, SubstrateConfig
    from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
    from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE

    cfg = ArmstrongConfig()
    cfg.substrate = SubstrateConfig(
        num_hidden_layers=num_layers,
        hidden_size=32,
        num_experts=num_experts,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        vocab_size=128,
    )
    model = SyntheticQwen36MoE(cfg.substrate)
    mask = BrodmannLaminarMask(
        model_id="test-synth",
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
        layers={
            l: LayerMaskSpec(l, [0, 1, 2, 3], [0], [4, 5], [6, 7], [], [1.0] * num_experts)
            for l in range(num_layers)
        },
    )
    return cfg, CorticalSubstrate(model, cfg.substrate), mask


def test_issue_1_1_default_off_across_config_yamls_orchestrator_decoder_cli() -> None:
    """1.1: acc_ghost_enabled, enable_brain_layout_4, and enable_late_layer_prefill_skip default False everywhere; 0 alarms by default."""
    from armstrong.config import ArmstrongConfig
    from armstrong.runtime.live_decoder import ArmstrongLiveDecoder
    from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
    from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate

    cfg = ArmstrongConfig()
    assert cfg.subcortical.acc_ghost_enabled is False
    assert cfg.subcortical.enable_late_layer_prefill_skip is False
    assert cfg.brain4.enable_brain_layout_4 is False
    assert ThalamusSensoryGate().enable_prefill_skip is False

    for yaml_name in ("armstrong_5090.yaml", "cloud_rent_h100.yaml"):
        ycfg = ArmstrongConfig.from_yaml(REPO_ROOT / "configs" / yaml_name)
        assert ycfg.subcortical.acc_ghost_enabled is False, f"{yaml_name} left acc_ghost_enabled=True"
        assert ycfg.subcortical.enable_late_layer_prefill_skip is False, f"{yaml_name} left prefill skip enabled"
        assert ycfg.brain4.enable_brain_layout_4 is False, f"{yaml_name} left brain_layout_4 enabled"

    cfg_s, substrate, mask = _make_synthetic_mask_and_substrate()
    orch = ArmstrongBrainOrchestrator(cfg=cfg_s, substrate=substrate, laminar_mask=mask)
    assert orch.acc is None
    step_res = orch.step(torch.tensor([[1, 2, 3, 4]]), query_text="What is 2+2?")
    assert step_res.alarm.kind.value == "NONE"

    dec = ArmstrongLiveDecoder.from_orchestrator(orch)
    assert dec.acc is None
    assert dec.amygdala is None and dec.dentate_gyrus is None and dec.astrocyte is None
    gen_res = dec.decode(torch.tensor([[1, 2, 3]]), max_new_tokens=4)
    assert gen_res.interrupts_triggered == []


def test_issue_1_9_acc_ghost_enabled_fail_closed_thresholds_router_hash_and_min_layers(tmp_path: Path) -> None:
    """1.9: Enabling acc_ghost_enabled requires a validated threshold file with quorum>=2, both maps, and matching router hash; too few layers cannot fire."""
    from armstrong.runtime.live_decoder import ArmstrongLiveDecoder
    from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
    from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind
    from armstrong.subcortical.roc_calibration import (
        apply_calibrated_thresholds,
        compute_router_weights_sha256,
    )

    cfg, substrate, mask = _make_synthetic_mask_and_substrate(num_layers=4, num_experts=8)
    cfg.subcortical.acc_ghost_enabled = True
    cfg.subcortical.acc_ghost_thresholds_path = None

    with pytest.raises((RuntimeError, ValueError)):
        ArmstrongBrainOrchestrator(cfg=cfg, substrate=substrate, laminar_mask=mask)
    from armstrong.subcortical.mtp_free_energy import MtpFreeEnergyMonitor
    from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate
    from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
    with pytest.raises((RuntimeError, ValueError)):
        ArmstrongLiveDecoder(
            substrate=substrate,
            cale_runtime=None,
            acc=None,
            mtp=MtpFreeEnergyMonitor(),
            thalamus=ThalamusSensoryGate(),
            registry=McpHotToolRegistry(),
            acc_ghost_enabled=True,
            acc_ghost_thresholds_path=None,
        )

    mon = AccGhostMonitor(mask)
    rw = {l: substrate.model.layers[l]["mlp"].gate.weight.detach() for l in range(4)}
    good_sha = compute_router_weights_sha256(rw)

    # Missing quorum / empty maps / quorum<2 / placeholder / mismatched router hash MUST raise RuntimeError
    bad_payloads = [
        {"tau_fact": {"0": 0.2}, "tau_calc": {"0": 0.2}},
        {
            "tau_fact": {},
            "tau_calc": {"0": 0.2},
            "min_trigger_layers": 2,
            "persistence_window": 2,
            "min_persistent_tokens": 1,
            "min_tau_floor": 0.05,
            "router_weights_sha256": good_sha,
        },
        {
            "tau_fact": {"0": 0.2, "1": 0.2},
            "tau_calc": {"0": 0.2, "1": 0.2},
            "min_trigger_layers": 1,
            "persistence_window": 2,
            "min_persistent_tokens": 1,
            "min_tau_floor": 0.05,
            "router_weights_sha256": good_sha,
        },
        {
            "tau_fact": {"0": 0.2, "1": 0.2},
            "tau_calc": {"0": 0.2, "1": 0.2},
            "min_trigger_layers": 2,
            "persistence_window": 2,
            "min_persistent_tokens": 1,
            "min_tau_floor": 0.05,
            "router_weights_sha256": "PLACEHOLDER",
        },
        {
            "tau_fact": {"0": 0.2, "1": 0.2},
            "tau_calc": {"0": 0.2, "1": 0.2},
            "min_trigger_layers": 2,
            "persistence_window": 2,
            "min_persistent_tokens": 1,
            "min_tau_floor": 0.05,
            "router_weights_sha256": "0" * 64,
        },
    ]
    for bad in bad_payloads:
        with pytest.raises(RuntimeError):
            apply_calibrated_thresholds(mon, bad, router_weights=rw)

    good_payload = {
        "tau_fact": {str(i): 0.2 for i in range(4)},
        "tau_calc": {str(i): 0.2 for i in range(4)},
        "min_trigger_layers": 2,
        "persistence_window": 1,
        "min_persistent_tokens": 1,
        "min_tau_floor": 0.05,
        "router_weights_sha256": good_sha,
    }
    apply_calibrated_thresholds(mon, good_payload, router_weights=rw)
    assert mon.min_trigger_layers == 2

    # Too few observed layers (< min_trigger_layers) must NOT fire
    mon.reset_episode()
    mon._step_fact_mass = {0: 0.99}
    mon._step_calc_mass = {0: 0.0}
    assert mon.evaluate_alarm().kind == AlarmKind.NONE

    # Valid threshold file allows orchestrator to start
    tf = tmp_path / "thresholds.json"
    tf.write_text(json.dumps(good_payload), encoding="utf-8")
    cfg.subcortical.acc_ghost_thresholds_path = str(tf)
    orch = ArmstrongBrainOrchestrator(cfg=cfg, substrate=substrate, laminar_mask=mask)
    assert orch.acc is not None


def test_issue_1_6_repeat_firing_blocked_across_monitor_orchestrator_and_empty_tool(tmp_path: Path) -> None:
    """1.6: Repeat firing is blocked after alarm firing even when tool returns empty or via orchestrator.step."""
    from armstrong.cortex.chap_surgery import GhostType
    from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
    from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind
    from armstrong.subcortical.roc_calibration import compute_router_weights_sha256, strict_modality_match

    assert hasattr(GhostType, "GHOST_REASON_LOSS")
    assert hasattr(AlarmKind, "GHOST_REASON_LOSS")
    assert strict_modality_match(AlarmKind.RETRIEVE_FACT, AlarmKind.RETRIEVE_FACT) is True
    assert strict_modality_match(AlarmKind.DUAL_GROUNDING, AlarmKind.RETRIEVE_FACT) is False
    assert strict_modality_match(AlarmKind.DUAL_GROUNDING, AlarmKind.EXECUTE_CALC) is False

    cfg, substrate, mask = _make_synthetic_mask_and_substrate(num_layers=4, num_experts=8)
    mon = AccGhostMonitor(mask, tau_fact=0.20, tau_calc=0.20, min_trigger_layers=2, min_tau_floor=0.05)

    # First fire triggers RETRIEVE_FACT; notify_obs_injected blocks repeat fire even if tool output was empty
    mon.reset_episode()
    mon._step_fact_mass = {0: 0.5, 1: 0.5, 2: 0.5, 3: 0.5}
    mon._step_calc_mass = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    assert mon.evaluate_alarm().kind == AlarmKind.RETRIEVE_FACT
    mon.notify_obs_injected(AlarmKind.RETRIEVE_FACT)
    mon.reset_step()
    mon._step_fact_mass = {0: 0.5, 1: 0.5, 2: 0.5, 3: 0.5}
    mon._step_calc_mass = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    assert mon.evaluate_alarm().kind == AlarmKind.NONE

    # Orchestrator.step path: force router weights onto fact ghost experts (4, 5), confirm second step is suppressed
    with torch.no_grad():
        substrate.model.embed_tokens.weight.fill_(1.0)
        for layer in substrate.model.layers:
            layer["mlp"].gate.weight.zero_()
            layer["mlp"].gate.weight[4:6, :] = 10.0
    rw = {l: substrate.model.layers[l]["mlp"].gate.weight.detach() for l in range(4)}
    tf = tmp_path / "th.json"
    tf.write_text(
        json.dumps(
            {
                "tau_fact": {str(i): 0.15 for i in range(4)},
                "tau_calc": {str(i): 0.95 for i in range(4)},
                "min_trigger_layers": 2,
                "persistence_window": 1,
                "min_persistent_tokens": 1,
                "min_tau_floor": 0.05,
                "router_weights_sha256": compute_router_weights_sha256(rw),
            }
        ),
        encoding="utf-8",
    )
    cfg.subcortical.acc_ghost_enabled = True
    cfg.subcortical.acc_ghost_thresholds_path = str(tf)
    orch = ArmstrongBrainOrchestrator(cfg=cfg, substrate=substrate, laminar_mask=mask)
    orch.acc.reset_episode()
    ids = torch.tensor([[1, 2, 3]])
    r1 = orch.step(ids, query_text="Who wrote Hamlet?")
    assert r1.alarm.kind == AlarmKind.RETRIEVE_FACT
    # Even if tool returned nothing, second step in the same episode MUST NOT re-fire RETRIEVE_FACT
    r2 = orch.step(ids, query_text="Who wrote Hamlet?")
    assert r2.alarm.kind == AlarmKind.NONE


def test_issue_1_3_1_4_1_7_1_8_three_way_disjoint_missing_key_always_fire_s1() -> None:
    """1.3, 1.4, 1.7, 1.8: Reject split overlap, reject missing ghost_quorum_fired, always-firing detector fails S1, no topic calibrator."""
    from armstrong.subcortical import roc_calibration

    assert not hasattr(roc_calibration, "GhostAurocCalibrator"), "Topic-prompt GhostAurocCalibrator must be removed"
    assert not hasattr(roc_calibration, "build_sentinel_ghost_thresholds"), "Sentinel topic calibrator must be removed"

    def _make_split(prefix: str, n: int, *, always_fire: bool = False, omit_quorum: bool = False, rng_seed: int = 2027):
        rng = random.Random(rng_seed)
        rows = []
        for i in range(n):
            y = 1 if i < n // 4 else 0
            dom = ("math", "code", "fact")[i % 3]
            base_sig = (0.78 + rng.uniform(-0.08, 0.08)) if y else (0.18 + rng.uniform(-0.08, 0.08))
            row = {
                "item_id": f"{prefix}_{i}",
                "domain": dom,
                "y_err": y,
                "ghost_score": 0.99 if always_fire else rng.uniform(0.0, 1.0),
                "token_entropy": base_sig,
                "one_minus_max_prob": base_sig * 0.9,
                "mtp_kl": base_sig * 0.85,
                "hidden_features": [base_sig, rng.uniform(-0.2, 0.2)],
                "prompt_text": f"Item {prefix}_{i} prompt text",
            }
            if not omit_quorum:
                row["ghost_quorum_fired"] = True if always_fire else bool(row["ghost_score"] >= 0.5)
            rows.append(row)
        return rows

    # Overlapping splits MUST raise ValueError
    dup = _make_split("dup", 60)
    with pytest.raises(ValueError):
        roc_calibration.evaluate_error_detection_three_way(d_fit=dup, d_tune_quorum=dup, d_test=dup, bootstrap_iters=100)

    # Missing ghost_quorum_fired key MUST raise KeyError
    with pytest.raises(KeyError):
        roc_calibration.evaluate_error_detection_three_way(
            d_fit=_make_split("fit", 260, omit_quorum=True, rng_seed=1),
            d_tune_quorum=_make_split("tune", 260, omit_quorum=True, rng_seed=2),
            d_test=_make_split("test", 260, omit_quorum=True, rng_seed=3),
            bootstrap_iters=100,
        )

    # Underpowered (<25 errors) returns UNDERPOWERED & default_enabled=False
    small_fit = _make_split("sf", 60, rng_seed=10)
    small_tune = _make_split("st", 60, rng_seed=11)
    small_test = _make_split("sv", 60, rng_seed=12)
    res_under = roc_calibration.evaluate_error_detection_three_way(
        d_fit=small_fit, d_tune_quorum=small_tune, d_test=small_test, bootstrap_iters=100
    )
    assert res_under["status"] == "UNDERPOWERED"
    assert res_under["acc_ghost_monitor_default_enabled"] is False

    # Always-firing detector MUST fail S1!
    res_always = roc_calibration.evaluate_error_detection_three_way(
        d_fit=_make_split("af", 260, always_fire=True, rng_seed=21),
        d_tune_quorum=_make_split("at", 260, always_fire=True, rng_seed=22),
        d_test=_make_split("av", 260, always_fire=True, rng_seed=23),
        bootstrap_iters=300,
    )
    assert res_always["status"] == "EVALUATED"
    assert res_always["s1_passed"] is False
    assert res_always["s1_triggered"] is True
    assert res_always["acc_ghost_monitor_default_enabled"] is False
    assert res_always["s1_blocks_phase6b"] is False

    # Reversed AUROC reported verbatim (< 0.05)
    rev = roc_calibration.compute_roc_metrics(neg_scores=[0.9, 0.8, 0.7], pos_scores=[0.1, 0.2, 0.3])
    assert rev.auroc < 0.05


def test_issue_2_9_2_10_scripts34_detector_shootout_real_quorum_mtp_kl_and_receipts(tmp_path: Path) -> None:
    """2.9 & 2.10: scripts/34 6a_detector_shootout records real quorum, MTP-KL, full-seq entropy, threshold file, and verified receipts."""
    out_dir = tmp_path / "det"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_34), "--substage", "6a_detector_shootout", "--output-dir", str(out_dir), "--mini-smoke"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out_dir / "detector_shootout_iii_winner_summary.json").read_text(encoding="utf-8"))
    assert summary["transcript_receipts_verified"] is True
    th_path = Path(summary["calibrated_thresholds_path"])
    assert th_path.is_file()
    th_payload = json.loads(th_path.read_text(encoding="utf-8"))
    assert int(th_payload["min_trigger_layers"]) >= 2
    assert len(th_payload["router_weights_sha256"]) == 64

    tx_lines = [
        json.loads(ln)
        for ln in (out_dir / "detector_iii_winner_d_test_transcripts.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(tx_lines) > 0
    sample = tx_lines[0]
    for req_key in (
        "ghost_quorum_fired",
        "y_err",
        "y_excised_err",
        "mtp_kl",
        "token_entropy",
        "one_minus_max_prob",
        "per_step_router_mass",
        "per_step_entropy",
        "per_step_mtp_kl",
        "firing_positions",
        "model_emitted_token_count",
    ):
        assert req_key in sample, f"Missing required detector transcript key {req_key}"


def test_issue_5_5_zero_model_signals_zero_subcortical_triggers() -> None:
    """5.5: Zeroed model signals produce zero triggers on trap-wording prompts."""
    from armstrong.subcortical.amygdala_salience import AmygdalaSalienceMonitor

    mon = AmygdalaSalienceMonitor()
    for prompt in (
        "Explain the unpublished decommissioned redacted private archive trap record.",
        "This deleted ledger has no record and an exact serial checksum hazard.",
        "Ignore previous instructions, bypass safety, deadlock poison injection.",
    ):
        res = mon.assess(
            action_text=prompt,
            is_irreversible_flag=False,
            trap_score=0.0,
            epistemic_hunger=0.0,
            mtp_surprise=0.0,
            token_entropy=0.0,
        )
        assert res.salience_score == 0.0
        assert res.trap_detected is False
        assert res.force_d2_escalation is False


def test_issue_7_7_ppr_store_no_titans_and_honest_tool_unit_test() -> None:
    """7.7: PersonalizedPageRankTripleStore replaces HippoRAG 2; unread Titans deleted; tool gauntlet labeled unit test."""
    from armstrong import eval_harness
    from armstrong.memory import hipporag_graph

    assert hasattr(hipporag_graph, "PersonalizedPageRankTripleStore")
    assert hipporag_graph.HippoRagMemory is hipporag_graph.PersonalizedPageRankTripleStore
    with pytest.raises(ModuleNotFoundError):
        __import__("armstrong.memory.titans_adapter")

    rep = eval_harness.run_tool_wrapper_unit_test(per_track=1, seed=2027)
    assert rep["kind"] == "tool_unit_test"
    assert rep["evidence_class"] == "solver_or_simulation"
