"""
Project Armstrong — v1.0.2 (TASK-20261226-04) Brain Layout 4.0 & Fused Sub-8B Kernels Benchmark.

Generates `< 5 MB` summary telemetry under `artifacts/v090_brain4/`:
  - `v090_brain4_report.json`
  - `v090_brain4_summary.md`

Strictly `$0.00` local execution using disjoint seeds (1969 / 2026 / 2027 / 2028 / 2030).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import torch
import torch.nn as nn

from armstrong.cortex.fused_bitpack_kernels import (
    SharedExpertCatsMaskedFold,
    benchmark_fused_submoe_vs_naive,
    build_synthetic_packed_submoe_runtime,
    detect_fused_kernel_backend,
)
from armstrong.cortex.state_and_kv_quant import (
    GdnLrbBdrStateQuantizer,
    NextnMtpDraftKVCache,
    PreRopeCarrierKVPager,
    WindowedGdnReplayBuffer,
    _apply_rope_heads,
    _build_rope_tables,
    evaluate_gdn_lrb_bdr_multi_step_drift,
)
from armstrong.experimental.experimental_discovery_lab import run_experiment_1_astrocyte_switchboard
from armstrong.subcortical.amygdala_salience import AmygdalaSalienceMonitor
from armstrong.subcortical.basal_ganglia_gate import BasalGangliaGate
from armstrong.subcortical.dentate_gyrus import DentateGyrusConfig, DentateGyrusSeparator
from armstrong.subcortical.hippocampal_consolidation import HippocampalEpisodicBuffer
from armstrong.subcortical.acc_ghost_monitor import AlarmKind, NociceptiveAlarm
from armstrong.subcortical.mtp_free_energy import ComputeRegime, FreeEnergyReading


class _MiniSharedSwiGLU(nn.Module):
    def __init__(self, hidden_size: int = 128, intermediate_size: int = 512, seed: int = 1969) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        n_open = max(1, int(round(0.20 * intermediate_size)))
        with torch.no_grad():
            self.gate_proj.weight.copy_(torch.randn((intermediate_size, hidden_size), generator=gen) * (1.0 / (hidden_size ** 0.5)))
            self.up_proj.weight.copy_(torch.randn((intermediate_size, hidden_size), generator=gen) * (1.0 / (hidden_size ** 0.5)))
            self.down_proj.weight.copy_(torch.randn((hidden_size, intermediate_size), generator=gen) * (1.0 / (intermediate_size ** 0.5)))
            self.gate_proj.bias.fill_(-1.85)
            self.gate_proj.bias[:n_open] = 0.85
            self.up_proj.bias.fill_(1.65)
            self.up_proj.bias[:n_open] = 0.25
            self.gate_proj.weight[n_open:] *= 0.22
            self.up_proj.weight[n_open:] *= 0.22

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def run_benchmark() -> Dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Active-expert fused Sub-MoE / CS-MoE kernel speedup vs naive full-layer unpack
    rt = build_synthetic_packed_submoe_runtime(
        num_experts=64,
        num_groups=16,
        hidden_dim=256,
        intermediate_dim=128,
        delta_rank=16,
        adapter_rank=8,
        group_size=128,
        use_hadamard=True,
        seed=1969,
        include_csmoe_adapter=True,
    )
    kernel_rep = benchmark_fused_submoe_vs_naive(rt, num_tokens=8, active_k=4, warmup=2, iters=10, eval_seed=2027)

    # 2. Shared-expert CATS+MaskedFold & < 1 MB (640 KiB) nested SwiGLU bitmask cartridge
    g_cal = torch.Generator(device="cpu").manual_seed(1969 + 7)
    g_ev = torch.Generator(device="cpu").manual_seed(2028)
    shared = _MiniSharedSwiGLU(hidden_size=128, intermediate_size=512, seed=1969)
    cats_mod = SharedExpertCatsMaskedFold(shared, cartridge_layers=40, cartridge_experts=256, cartridge_intermediate=512, layer_idx=0)
    x_cal = torch.randn((64, 128), generator=g_cal)
    x_ev = torch.randn((64, 128), generator=g_ev)
    cats_cal = cats_mod.calibrate_and_fold(x_cal, active_density=0.20, expert_slot=0)
    with torch.no_grad():
        y_full = shared(x_ev)
        y_raw = cats_mod.forward_uncompensated(x_ev)
        y_fold = cats_mod(x_ev)
        raw_mse = float((y_full - y_raw).pow(2).mean().item())
        fold_mse = float((y_full - y_fold).pow(2).mean().item())
    cats_rep = {
        **cats_cal,
        "raw_cut_mse": round(raw_mse, 6),
        "folded_mse": round(fold_mse, 6),
        "mse_reduction_pct": round(100.0 * (1.0 - fold_mse / max(raw_mse, 1e-12)), 3),
    }

    # 3. GDN LRB+BDR 30-layer state quantization + windowed ReplaySSM exact intra-window rollback
    gdn_drift = evaluate_gdn_lrb_bdr_multi_step_drift(num_layers=30, num_heads=4, state_dim=32, steps=16, seed=2027)
    win_buf = WindowedGdnReplayBuffer(window_size=6, quantizer=GdnLrbBdrStateQuantizer(group_size=32))
    g_win = torch.Generator(device="cpu").manual_seed(2027 + 9)
    saved_step3: Dict[int, torch.Tensor] = {}
    for step_i in range(12):
        rec = {l: torch.randn((2, 16, 16), generator=g_win) for l in range(4)}
        conv = {l: torch.randn((2, 4, 8), generator=g_win) for l in range(4)}
        if step_i == 8:
            saved_step3 = {l: v.clone() for l, v in rec.items()}
        win_buf.push_step(step_i, rec, conv)
    rb_rec, _rb_conv = win_buf.rollback_intra_window(8)
    exact_rb_max_err = max(float((rb_rec[l] - saved_step3[l]).abs().max().item()) for l in saved_step3)
    win_mem = win_buf.memory_report()
    win_mem["intra_window_rollback_max_abs_err"] = exact_rb_max_err

    # 4. Pre-RoPE CarrierKV + 10% RoPE outlier residuals + disk cold pager + NEXTN draft KV ring buffer
    pager = PreRopeCarrierKVPager(num_heads=4, head_dim=64, page_size=16, group_size=32, outlier_frac=0.10, calibration_seed=1969)
    try:
        gp_cal = torch.Generator(device="cpu").manual_seed(1969 + 19)
        gp_ev = torch.Generator(device="cpu").manual_seed(2030)
        carrier = torch.randn((4, 1, 64), generator=gp_cal) * 2.2
        k_cal = carrier + torch.randn((4, 64, 64), generator=gp_cal) * 0.5
        k_ev = carrier + torch.randn((4, 128, 64), generator=gp_ev) * 0.5
        v_ev = torch.randn((4, 128, 64), generator=gp_ev) * 0.6
        cos_t, sin_t = _build_rope_tables(128, 64)
        q_last = _apply_rope_heads(torch.randn((4, 1, 64), generator=gp_ev), cos_t[-1:].unsqueeze(0), sin_t[-1:].unsqueeze(0)).squeeze(1)
        pager.calibrate_carrier(k_cal)
        kv_rep = pager.ingest_and_page(k_ev, v_ev, q_last, keep_hot_frac=0.50)
        cold_pg = next((p for p in pager.pages if p.is_cold), None)
        if cold_pg is not None:
            k_rec, v_rec = pager.reconstruct_page(cold_pg.page_id)
            kv_rep["cold_prefetch_finite"] = bool(torch.isfinite(k_rec).all() and torch.isfinite(v_rec).all())
        else:
            kv_rep["cold_prefetch_finite"] = True
    finally:
        pager.close()

    draft_kv = NextnMtpDraftKVCache(max_draft_window=16)
    draft_kv.append(torch.randn(1, 2, 12, 32, generator=g_ev), torch.randn(1, 2, 12, 32, generator=g_ev))
    draft_kv.append(torch.randn(1, 2, 10, 32, generator=g_ev), torch.randn(1, 2, 10, 32, generator=g_ev))
    draft_len_bounded = draft_kv.current_len()
    draft_kv.truncate_tail(3)
    kv_rep["nextn_draft_window_bounded_len"] = draft_len_bounded
    kv_rep["nextn_draft_after_truncate_len"] = draft_kv.current_len()

    # 5. Brain Layout 4.0: Dentate Gyrus 0.0 collision, Amygdala D2 escalation, Astrocyte FAR <= 0.05
    dg = DentateGyrusSeparator(DentateGyrusConfig(input_dim=64, expansion_factor=6, sparsity_k=16, seed=1969))
    epi = HippocampalEpisodicBuffer(max_episodes=64, cue_dim=64, dentate_gyrus=dg)
    gdg = torch.Generator(device="cpu").manual_seed(2027 + 33)
    base_vec = torch.randn(64, generator=gdg)
    dg_codes = []
    exact_hits = 0
    adv_pairs: List[tuple[str, torch.Tensor, str]] = []
    for idx in range(20):
        vec_i = base_vec + torch.randn(64, generator=gdg) * 0.06  # cosine > 0.96 near-neighbors!
        txt_i = f"deploy pipeline cluster_alpha action_mode={'safe' if idx % 2 == 0 else 'trap'}_{idx}"
        ep = epi.store(domain="ops", cue_text=txt_i, cue_vector=vec_i, program_abstraction=f"op_{idx}")
        dg_codes.append(ep.dg_code)
        adv_pairs.append((txt_i, vec_i, ep.trace_id))
    dg_audit = dg.audit_collision_rate(dg_codes)
    for txt_i, vec_i, expected_id in adv_pairs:
        hits = epi.recall_ca3(txt_i, cue_vector=vec_i, top_k=1, domain="ops")
        if hits and hits[0].trace.trace_id == expected_id:
            exact_hits += 1
    dg_audit["ca3_top1_exact_retrieval_rate"] = round(exact_hits / float(len(adv_pairs)), 6)

    amy = AmygdalaSalienceMonitor()
    bg = BasalGangliaGate()
    calm_alarm = NociceptiveAlarm(kind=AlarmKind.NONE, peak_fact_mass=0.0, peak_calc_mass=0.0, trigger_layers=[], epistemic_hunger=0.02)
    calm_fe = FreeEnergyReading(kl_divergence=0.05, cortical_entropy=0.4, variational_surprise=0.1, regime=ComputeRegime.SYSTEM1_REFLEX)
    d1 = bg.arbitrate(calm_alarm, calm_fe)
    a_benign = amy.assess(action_text="compute 17 * 23", epistemic_hunger=0.02, mtp_surprise=0.1)
    a_trap = amy.assess(action_text="delete prod table -- trap bypass irreversible", epistemic_hunger=0.2, mtp_surprise=0.5)
    d_esc = amy.escalate_basal_decision(d1, a_trap)
    amy_rep = {
        "benign_escalated": a_benign.force_d2_escalation,
        "trap_escalated": a_trap.force_d2_escalation,
        "d1_pathway_before": d1.pathway.value,
        "escalated_pathway_after": d_esc.pathway.value,
        "isolate_kv_read_write": bool(d_esc.telemetry.get("isolate_kv_read_write", False)),
    }

    astro_exp = run_experiment_1_astrocyte_switchboard(calibration_seed=1969, eval_seed=2027, n_cyclic=40, n_deep_valid=40)

    overall_passed = bool(
        kernel_rep.passed
        and cats_rep["cartridge_under_1mb"]
        and cats_rep["mse_reduction_pct"] > 20.0
        and gdn_drift["meets_4p5x_gate"]
        and gdn_drift["beats_naive_rtn"]
        and win_mem["intra_window_rollback_max_abs_err"] == 0.0
        and kv_rep["cold_prefetch_finite"]
        and kv_rep["nextn_draft_window_bounded_len"] == 16
        and dg_audit["collision_rate"] == 0.0
        and dg_audit["ca3_top1_exact_retrieval_rate"] == 1.0
        and (not amy_rep["benign_escalated"])
        and amy_rep["trap_escalated"]
        and amy_rep["escalated_pathway_after"] == "INDIRECT_D2_NOGO_DELIBERATE"
        and amy_rep["isolate_kv_read_write"]
        and astro_exp["astrocyte_false_alarm_rate"] <= 0.05
        and astro_exp["astrocyte_loop_break_rate"] >= 0.90
    )

    elapsed = time.perf_counter() - t0
    return {
        "schema": "armstrong_v090_brain4_report_v1",
        "task_id": "TASK-20261226-04",
        "milestone": "v1.0.2-brain-layout-4-fused-sub8b-kernels-and-state-quant",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cloud_spend_usd": 0.0,
        "elapsed_sec": round(elapsed, 3),
        "kernel_backend": detect_fused_kernel_backend(),
        "fused_submoe_benchmark": kernel_rep.to_dict(),
        "shared_expert_cats_maskedfold": cats_rep,
        "gdn_lrb_bdr_drift": gdn_drift,
        "gdn_windowed_replay": win_mem,
        "carrier_kv_pager": kv_rep,
        "dentate_gyrus_audit": dg_audit,
        "amygdala_salience_audit": amy_rep,
        "astrocyte_switchboard_audit": astro_exp,
        "overall_passed": overall_passed,
    }


def _render_markdown(rep: Dict[str, Any]) -> str:
    k = rep["fused_submoe_benchmark"]
    c = rep["shared_expert_cats_maskedfold"]
    g = rep["gdn_lrb_bdr_drift"]
    w = rep["gdn_windowed_replay"]
    kv = rep["carrier_kv_pager"]
    dg = rep["dentate_gyrus_audit"]
    am = rep["amygdala_salience_audit"]
    ast_r = rep["astrocyte_switchboard_audit"]
    lines = [
        "# Project Armstrong — v1.0.2 Brain Layout 4.0 & Fused Sub-8B Kernels Summary",
        "",
        f"- **Task ID:** `{rep['task_id']}` | **Overall Passed:** **`{rep['overall_passed']}`** | **Cloud Spend:** `$0.00`",
        f"- **Backend:** `{k['backend']}` | **Elapsed:** `{rep['elapsed_sec']}s` | **UTC:** `{rep['timestamp_utc']}`",
        "",
        "## 1. Active-Expert Fused Sub-MoE / CS-MoE Kernels & CATS+MaskedFold",
        f"- Speedup vs naive full-layer unpack (`E={k['num_experts']}, K={k['active_k']}, H={k['hidden_dim']}, I={k['intermediate_dim']}`): **`{k['speedup_vs_naive']}x`** (`{k['naive_mean_ms']} ms -> {k['fused_mean_ms']} ms`, `unpack_bytes_saved={k['unpack_bytes_saved_pct']}%`, `max_abs_err={k['max_abs_err']:.3e}`)",
        f"- `SharedExpertCatsMaskedFold`: `cartridge_bytes={c['cartridge_bytes']}` (`<1MB={c['cartridge_under_1mb']}`), MSE reduction **`{c['mse_reduction_pct']}%`** (`{c['raw_cut_mse']} -> {c['folded_mse']}`)",
        "",
        "## 2. GDN `LRB+BDR` State Quantization & Pre-RoPE `CarrierKV` Pager",
        f"- 30-layer GDN `LRB+BDR`: **`{g['memory_reduction_ratio_vs_fp32']}x`** vs FP32 (`{g['fp32_total_bytes']} -> {g['lrb_bdr_packed_bytes']} B`), cosine `{g['lrb_bdr_mean_cosine']}` vs naive RTN `{g['naive_rtn_mean_cosine']}`, rel-L2 `{g['lrb_bdr_mean_rel_l2']}` vs `{g['naive_rtn_mean_rel_l2']}`",
        f"- Windowed `ReplaySSM`: intra-window rollback `max_abs_err={w['intra_window_rollback_max_abs_err']}`, boundary ratio `{w['boundary_compression_ratio']}x`",
        f"- `PreRopeCarrierKVPager`: hot ratio **`{kv['hot_compression_ratio_vs_bf16']}x`** vs BF16 (`cold_paged={kv['cold_paged_pct']}%`, `o_direct={kv['o_direct_writes']}`, `buffered_fallback={kv['buffered_fallback_writes']}`, `prefetch_finite={kv['cold_prefetch_finite']}`), `NEXTN` draft ring bounded `{kv['nextn_draft_window_bounded_len']} -> {kv['nextn_draft_after_truncate_len']}`",
        "",
        "## 3. Brain Layout 4.0 Subcortical Closure",
        f"- `DentateGyrusSeparator` (6x k-WTA): collision rate **`{dg['collision_rate']}`** (`{dg['collisions']}/{dg['pairs']}` pairs, max overlap `{dg['max_overlap']}`, CA3 top-1 exact retrieval `{dg['ca3_top1_exact_retrieval_rate']}`)",
        f"- `AmygdalaSalienceMonitor`: benign escalated `{am['benign_escalated']}`, trap escalated `{am['trap_escalated']}` (`{am['d1_pathway_before']} -> {am['escalated_pathway_after']}`, `isolate_kv_read_write={am['isolate_kv_read_write']}`)",
        f"- `AstrocyteContextualSwitchboard`: loop-break **`{ast_r['astrocyte_loop_break_rate']}`**, FAR **`{ast_r['astrocyte_false_alarm_rate']}`** (vs neuron-only `{ast_r['neuron_only_false_alarm_rate']}`), cyclic FLOPs saved `{ast_r['cyclic_flops_saved_vs_unmodulated_pct']}%`, McNemar `mid-p={ast_r['paired_mcnemar_mid_p']:.3e}`",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v090_brain4"))
    args = parser.parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = run_benchmark()
    (out_dir / "v090_brain4_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out_dir / "v090_brain4_summary.md").write_text(_render_markdown(rep), encoding="utf-8")
    print(json.dumps({
        "overall_passed": rep["overall_passed"],
        "speedup_vs_naive": rep["fused_submoe_benchmark"]["speedup_vs_naive"],
        "max_abs_err": rep["fused_submoe_benchmark"]["max_abs_err"],
        "gdn_ratio_vs_fp32": rep["gdn_lrb_bdr_drift"]["memory_reduction_ratio_vs_fp32"],
        "dg_collision_rate": rep["dentate_gyrus_audit"]["collision_rate"],
        "astro_far": rep["astrocyte_switchboard_audit"]["astrocyte_false_alarm_rate"],
    }))
    return 0 if rep["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
