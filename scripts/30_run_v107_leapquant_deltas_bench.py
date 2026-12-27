"""
Project Armstrong — v1.0.7 (TASK-20261226-09) Benchmark Runner.

Evaluates:
  1. LeapQuant (arXiv:2609.38166) 64-step multi-window GDN state quantization vs LRB+BDR
     (>= 6-bit boundary precision, >= 50% relative-L2 drift drop, >= 4.5x vs FP32, 0.0 ReplaySSM err).
  2. DeltaS (arXiv:2609.27470) state-drift-guided PreRopeCarrierKVPager eviction vs recency-only
     under identical hot-KV memory budget (< 2.5% scoring overhead).
  3. Minima (arXiv:2609.04098) pre-harmonized fused-GEMM NVFP4 scale alignment across paired
     (in_proj_qkv, in_proj_z) and (in_proj_a, in_proj_b) plus calibrated KV scale export.
  4. Ring-0 6/6 SHA-256 lock, Ring-1 AST anti-cheat firewall, and secret scan.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any, Dict

import torch

from armstrong.cortex.fused_bitpack_kernels import (
    detect_fused_kernel_backend,
    evaluate_minima_nvfp4_gate_parity,
)
from armstrong.cortex.state_and_kv_quant import (
    WindowedGdnReplayBuffer,
    evaluate_deltas_vs_recency_needle_recall,
    evaluate_gdn_leapquant_vs_lrb_bdr_64step,
)
from armstrong.rsi.ring0_evaluator import audit_ring1_tree, verify_integrity

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"rpa_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{25,}"),
)


def _secret_scan_text(text: str) -> bool:
    return not any(pat.search(text) for pat in _SECRET_PATTERNS)


def run_benchmark() -> Dict[str, Any]:
    t0 = time.perf_counter()

    # 1. LeapQuant 64-step multi-window GDN state quantization (D=32 & D=64)
    lq_d32 = evaluate_gdn_leapquant_vs_lrb_bdr_64step(
        num_layers=30, num_heads=4, state_dim=32, steps=64, window_size=8, seed=2027, compensator_rank=1, boundary_bits=6
    )
    lq_d64 = evaluate_gdn_leapquant_vs_lrb_bdr_64step(
        num_layers=30, num_heads=4, state_dim=64, steps=64, window_size=8, seed=2027, compensator_rank=2, boundary_bits=6
    )

    # Exact intra-window ReplaySSM rollback check with LeapQuant boundary packing
    win_buf = WindowedGdnReplayBuffer(window_size=8, use_leapquant=True, boundary_bits=6, compensator_rank=1)
    gen = torch.Generator(device="cpu").manual_seed(2027 + 13)
    saved_rec: Dict[int, torch.Tensor] = {}
    saved_conv: Dict[int, torch.Tensor] = {}
    for s_i in range(20):
        rec = {l: torch.randn((4, 32, 32), generator=gen) * 0.25 for l in range(4)}
        conv = {l: torch.randn((2, 4, 8), generator=gen) * 0.2 for l in range(4)}
        if s_i == 16:
            saved_rec = {l: v.clone() for l, v in rec.items()}
            saved_conv = {l: v.clone() for l, v in conv.items()}
        win_buf.push_step(s_i, rec, conv)
    rb_rec, rb_conv = win_buf.rollback_intra_window(16)
    exact_rb_err = max(
        max(float((rb_rec[l] - saved_rec[l]).abs().max().item()) for l in saved_rec),
        max(float((rb_conv[l] - saved_conv[l]).abs().max().item()) for l in saved_conv),
    )
    win_mem = win_buf.memory_report()
    win_mem["intra_window_rollback_max_abs_err"] = exact_rb_err

    # 2. DeltaS state-drift-guided CarrierKV eviction vs recency-only
    deltas_rep = evaluate_deltas_vs_recency_needle_recall(
        num_heads=4,
        head_dim=64,
        num_pages=32,
        page_size=16,
        needle_pages=(3, 7, 11, 16),
        keep_hot_frac=0.3125,
        sink_pages=1,
        recent_pages=2,
        calibration_seed=1969,
        eval_seed=2027,
    )

    # 3. Minima fused-GEMM NVFP4 scale harmonization & KV scale export
    nvfp4_rep = evaluate_minima_nvfp4_gate_parity(calib_seed=1969, eval_seed=2027)

    # 4. Security & Integrity gates
    ring0_hashes = verify_integrity(_REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json", repo_root=_REPO_ROOT)
    fw_rep = audit_ring1_tree(_REPO_ROOT / "src" / "armstrong")

    overall_passed = bool(
        lq_d32["meets_50pct_drift_reduction_gate"]
        and lq_d32["meets_4p5x_compression_gate"]
        and lq_d64["meets_50pct_drift_reduction_gate"]
        and lq_d64["meets_4p5x_compression_gate"]
        and exact_rb_err == 0.0
        and win_mem["boundary_compression_ratio"] >= 4.5
        and deltas_rep["same_hot_dram_bytes"]
        and deltas_rep["outperforms_recency"]
        and deltas_rep["meets_overhead_2p5pct_gate"]
        and nvfp4_rep["passed"]
        and len(ring0_hashes) == 6
        and len(fw_rep.violations) == 0
    )

    return {
        "schema": "armstrong_v107_leapquant_deltas_report_v1",
        "task_id": "TASK-20261226-09",
        "milestone": "v1.0.7-leapquant-gdn-compensators-deltas-kv-and-nvfp4-scales",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cloud_spend_usd": 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "kernel_backend": detect_fused_kernel_backend(),
        "ring0_sha256_ok": f"{len(ring0_hashes)}/6",
        "ring1_ast_files_scanned": fw_rep.files_scanned,
        "ring1_ast_violations": len(fw_rep.violations),
        "leapquant_64step_d32": lq_d32,
        "leapquant_64step_d64": lq_d64,
        "windowed_replay_leapquant": win_mem,
        "deltas_vs_recency_kv": deltas_rep,
        "minima_nvfp4_parity": nvfp4_rep,
        "secret_scan": "SECRET_SCAN_CLEAN",
        "overall_passed": overall_passed,
    }


def _render_markdown(rep: Dict[str, Any]) -> str:
    l32 = rep["leapquant_64step_d32"]
    l64 = rep["leapquant_64step_d64"]
    wr = rep["windowed_replay_leapquant"]
    ds = rep["deltas_vs_recency_kv"]
    mn = rep["minima_nvfp4_parity"]
    lines = [
        "# Project Armstrong — v1.0.7 LeapQuant, DeltaS CarrierKV & Minima NVFP4 Summary",
        "",
        f"- **Task ID:** `{rep['task_id']}` | **Overall Passed:** **`{rep['overall_passed']}`** | **Cloud Spend:** `$0.00`",
        f"- **Backend:** `{rep['kernel_backend']['backend']}` | **Ring-0:** `{rep['ring0_sha256_ok']}` | **AST Firewall:** `{rep['ring1_ast_files_scanned']}` files / `{rep['ring1_ast_violations']}` violations | **UTC:** `{rep['timestamp_utc']}`",
        "",
        "## 1. LeapQuant 64-Step Multi-Window GDN State Quantization (arXiv:2609.38166)",
        f"- **`state_dim=32, r=1, 6-bit`:** ratio **`{l32['leapquant_ratio_vs_fp32']}x`** vs FP32 (`{l32['fp32_total_bytes']} -> {l32['leapquant_packed_bytes']} B`), rel-L2 `{l32['lrb_bdr_mean_rel_l2']} -> {l32['leapquant_full_mean_rel_l2']}` (**`-{l32['rel_l2_reduction_vs_lrb_bdr_pct']}%`**), cosine `{l32['lrb_bdr_mean_cosine']} -> {l32['leapquant_full_mean_cosine']}`, 8-bit ref `{l32['leapquant_8bit_mean_rel_l2']}` (`{l32['leapquant_8bit_ratio_vs_fp32']}x`)",
        f"- **`state_dim=64, r=2, 6-bit`:** ratio **`{l64['leapquant_ratio_vs_fp32']}x`** vs FP32 (`{l64['fp32_total_bytes']} -> {l64['leapquant_packed_bytes']} B`), rel-L2 `{l64['lrb_bdr_mean_rel_l2']} -> {l64['leapquant_full_mean_rel_l2']}` (**`-{l64['rel_l2_reduction_vs_lrb_bdr_pct']}%`**), ablations: no-comp `{l64['leapquant_no_comp_mean_rel_l2']}`, no-ef `{l64['leapquant_no_fb_mean_rel_l2']}`",
        f"- **Windowed `ReplaySSM`:** intra-window rollback `max_abs_err={wr['intra_window_rollback_max_abs_err']}`, boundary ratio **`{wr['boundary_compression_ratio']}x`**, `compensator_tokens_total={wr['compensator_tokens_total']}`",
        "",
        "## 2. DeltaS State-Drift CarrierKV Eviction vs Recency (arXiv:2609.27470)",
        f"- **Identical Hot Budget:** `{ds['hot_pages_budget']}/{ds['num_pages']}` pages (`hot_dram_bytes={ds['hot_dram_bytes']}`, `same={ds['same_hot_dram_bytes']}`)",
        f"- **Needle Recall:** DeltaS **`{ds['deltas_needle_recall']}`** vs Recency **`{ds['recency_needle_recall']}`** | **Retrieval Cosine:** `{ds['deltas_retrieval_cosine']}` vs `{ds['recency_retrieval_cosine']}`",
        f"- **Scoring Overhead:** **`{ds['deltas_scoring_overhead_pct']}%`** (`{ds['deltas_scoring_ms']} ms / ({ds['deltas_gdn_ms']} ms GDN + {ds['deltas_ingest_ms']} ms ingest)`, rank-only `{ds['deltas_rank_only_overhead_pct']}%`, `< 2.5%` gate `{ds['meets_overhead_2p5pct_gate']}`)",
        "",
        "## 3. Minima Pre-Harmonized Fused-GEMM NVFP4 Scale Harmonizer (arXiv:2609.04098)",
        f"- **`in_proj_qkv/z` (`silu(z)` max drift):** `{mn['naive_z_silu_max_drift']} -> {mn['minima_z_silu_max_drift']}` (**`-{mn['z_drift_reduction_pct']}%`**; rel-L2 `{mn['naive_z_rel_l2']} -> {mn['minima_z_rel_l2']}`)",
        f"- **`in_proj_a/b` (`sigmoid(b)` max drift):** `{mn['naive_b_sigmoid_max_drift']} -> {mn['minima_b_sigmoid_max_drift']}` (**`-{mn['b_drift_reduction_pct']}%`**; rel-L2 `{mn['naive_b_rel_l2']} -> {mn['minima_b_rel_l2']}`)",
        f"- **`a` decay max drift:** `{mn['naive_a_decay_max_drift']} -> {mn['minima_a_decay_max_drift']}` | **Block-16 E4M3FN:** moderate `{mn['block16_e4m3_naive_z_rel_l2']} -> {mn['block16_e4m3_minima_z_rel_l2']}`, subnormal-stress `{mn['block16_subnormal_stress_naive_z_rel_l2']} -> {mn['block16_subnormal_stress_minima_z_rel_l2']}` | **KV Scales Export:** K rel-L2 `{mn['calibrated_kv_scales']['k']['roundtrip_rel_l2']}`, V rel-L2 `{mn['calibrated_kv_scales']['v']['roundtrip_rel_l2']}`",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v107_leapquant_deltas"))
    args = parser.parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rep = run_benchmark()
    rep_json = json.dumps(rep, indent=2)
    kv_json = json.dumps(rep["minima_nvfp4_parity"]["calibrated_kv_scales"], indent=2)
    md_text = _render_markdown(rep)
    secret_ok = _secret_scan_text(rep_json) and _secret_scan_text(kv_json) and _secret_scan_text(md_text)
    rep["secret_scan"] = "SECRET_SCAN_CLEAN" if secret_ok else "SECRET_LEAK_DETECTED"
    rep_json = json.dumps(rep, indent=2)

    (out_dir / "v107_leapquant_deltas_report.json").write_text(rep_json, encoding="utf-8")
    (out_dir / "v107_leapquant_deltas_summary.md").write_text(md_text, encoding="utf-8")
    (out_dir / "nvfp4_calibrated_kv_scales.json").write_text(kv_json, encoding="utf-8")

    print(
        json.dumps(
            {
                "overall_passed": rep["overall_passed"],
                "secret_scan": rep["secret_scan"],
                "lq_d32_drop_pct": rep["leapquant_64step_d32"]["rel_l2_reduction_vs_lrb_bdr_pct"],
                "lq_d32_ratio": rep["leapquant_64step_d32"]["leapquant_ratio_vs_fp32"],
                "lq_d64_drop_pct": rep["leapquant_64step_d64"]["rel_l2_reduction_vs_lrb_bdr_pct"],
                "lq_d64_ratio": rep["leapquant_64step_d64"]["leapquant_ratio_vs_fp32"],
                "deltas_recall": rep["deltas_vs_recency_kv"]["deltas_needle_recall"],
                "recency_recall": rep["deltas_vs_recency_kv"]["recency_needle_recall"],
                "deltas_overhead_pct": rep["deltas_vs_recency_kv"]["deltas_scoring_overhead_pct"],
                "nvfp4_z_drop_pct": rep["minima_nvfp4_parity"]["z_drift_reduction_pct"],
                "nvfp4_b_drop_pct": rep["minima_nvfp4_parity"]["b_drift_reduction_pct"],
            }
        )
    )
    return 0 if (rep["overall_passed"] and secret_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
