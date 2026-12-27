"""
Project Armstrong — v1.0.8 (TASK-20261226-10) Benchmark Runner.

Evaluates head-to-head on disjoint seeds (calibration=1969, eval=2027):
  1. REAM (arXiv:2604.04356) neuron-permutation alignment to REAP-salient
     (arXiv:2510.13999) centroids + exact SwiGLU functional invariance +
     non-centroid gate-row slicing vs cluster-mean & tied-gate logit-sum distortion.
  2. Meta Expert (arXiv:2610.27598) MR75 + Loop2 + F2L2 (75% shared Meta across
     2 interleaved sub-pools + 25% layer-private Local + 2+2 Local-only prelude/coda)
     vs v1.0.1 uniform contiguous triplet tying on BOTH:
       - 40L physical parameter & Option-A uint8 byte budget (<= 6.15B, <= 2.28 GiB)
       - Live 8L/24E Qwen3_5MoeForCausalLM + NEXTN + ViT physical .safetensors export
         cold-reloaded via torch.device("meta") + safe_open (output MSE & generative logit KL).
  3. Plane-1/Plane-2 scout refresh (retired pre-v1.0.4 backlog items, fresh post-v1.0.8
     $0.00 local ROI tasks) and WSL2 /dev/nvidia* + CUDA 12.8 (sm_120, fla, causal_conv1d) probe.
  4. Ring-0 6/6 SHA-256 lock, Ring-1 AST anti-cheat firewall, and secret scan.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Dict

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.config import SubstrateConfig
from armstrong.cortex.sub8b_merger import (
    Sub8BBudgetConfig,
    Sub8BStructuralMerger,
    SubMoeFactorizedExperts3D,
    align_cluster_swiglu_ream,
    build_40l_physical_shard_manifest,
    compute_sub8b_parameter_budget,
    resolve_meta_expert_loop2_pools,
    slice_non_centroid_gate_rows,
)
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity

_SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"rpa_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{25,}"),
)


def _load_script_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _secret_scan_text(text: str) -> bool:
    return not any(pat.search(text) for pat in _SECRET_PATTERNS)


def _compute_logit_kl_and_mse(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> Dict[str, float]:
    rf = ref_logits.detach().float()
    cf = cand_logits.detach().float()
    p_ref = F.softmax(rf, dim=-1).clamp_min(1e-12)
    log_p_ref = p_ref.log()
    log_p_cand = F.log_softmax(cf, dim=-1)
    kl = float((p_ref * (log_p_ref - log_p_cand)).sum(dim=-1).mean().item())
    mse = float((rf - cf).pow(2).mean().item())
    rel_mse = mse / (float(rf.pow(2).mean().item()) + 1e-12)
    top1_agree = float((rf.argmax(dim=-1) == cf.argmax(dim=-1)).float().mean().item())
    return {
        "logit_kl": round(kl, 8),
        "logit_mse": round(mse, 8),
        "logit_rel_mse": round(rel_mse, 8),
        "top1_agreement": round(top1_agree, 6),
    }


def _run_ream_micro_audit() -> Dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(1969)
    h, inter = 64, 32
    base_gu = torch.randn((2 * inter, h), generator=gen) * 0.15
    base_dn = torch.randn((h, inter), generator=gen) * 0.15
    # Create 3 experts with permuted intermediate channels + small perturbation (realistic near-duplicate neurons)
    gu_w: Dict[int, torch.Tensor] = {0: base_gu.clone()}
    dn_w: Dict[int, torch.Tensor] = {0: base_dn.clone()}
    for eid in (1, 2):
        perm_true = torch.randperm(inter, generator=gen)
        gu_p = torch.cat([base_gu[:inter][perm_true], base_gu[inter:][perm_true]], dim=0) + 0.02 * torch.randn((2 * inter, h), generator=gen)
        dn_p = base_dn[:, perm_true] + 0.02 * torch.randn((h, inter), generator=gen)
        gu_w[eid] = gu_p
        dn_w[eid] = dn_p
    h_eval = torch.randn((24, h), generator=torch.Generator(device="cpu").manual_seed(2027))
    saliency = {0: 4.2, 1: 1.8, 2: 2.3}
    c_eid, al_gu, al_dn, ream_stats = align_cluster_swiglu_ream(gu_w, dn_w, saliency, h_in=h_eval)

    # Non-centroid gate-row slicing vs mean-tied & logit-sum
    w_router = torch.randn((6, h), generator=gen) * 0.35
    clusters = [[0, 1, 2], [3, 4, 5]]
    centroids = [0, 4]
    _w_sl, gate_stats = slice_non_centroid_gate_rows(w_router, clusters, centroids, hidden_states=h_eval)
    return {
        "centroid_selected": c_eid,
        "ream_stats": ream_stats,
        "gate_slicing_stats": gate_stats,
        "passed": bool(
            c_eid == 0
            and ream_stats["ream_mean_cosine_after"] > ream_stats["ream_mean_cosine_before"]
            and ream_stats["swiglu_invariance_max_abs_err"] < 1e-4
            and gate_stats["centroid_gate_max_abs_drift"] == 0.0
            and gate_stats["kl_sliced_vs_centroid"] < gate_stats["kl_mean_gate_vs_centroid"]
            and gate_stats["kl_mean_gate_vs_centroid"] < gate_stats["kl_logit_sum_vs_centroid"]
        ),
    }


def _build_8l_substrate(s19_mod: Any, seed: int = 2027) -> tuple[CorticalSubstrate, Any]:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=512,
        hidden_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=24,
        num_experts_per_tok=2,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        tie_word_embeddings=False,
    )
    wrapped = s19_mod.MetaSafeQwen35NextnVit(Qwen3_5MoeForCausalLM(cfg)).to(dtype=torch.float32)
    sub_cfg = SubstrateConfig(
        num_hidden_layers=8,
        hidden_size=128,
        num_experts=24,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        full_attention_interval=4,
        vocab_size=512,
    )
    return CorticalSubstrate(wrapped, sub_cfg), cfg


def run_benchmark() -> Dict[str, Any]:
    t0 = time.perf_counter()
    s19 = _load_script_mod(_REPO_ROOT / "scripts" / "19_run_local_22b_wake_sleep_rsi.py", "armstrong_s19_v108")
    p1 = _load_script_mod(_REPO_ROOT / "scripts" / "26_armstrong_24x7_daemon.py", "armstrong_p1_v108")
    p2 = _load_script_mod(_REPO_ROOT / "scripts" / "27_parallel_research_merge_scout.py", "armstrong_p2_v108")

    # 1. Exact 40L budget & manifest comparison (v1.0.8 vs v1.0.1)
    cfg_v108 = Sub8BBudgetConfig(csmoe_topology="mr75_loop2_f2l2")
    cfg_v101 = Sub8BBudgetConfig(csmoe_topology="uniform_triplet_v101")
    budget_v108 = compute_sub8b_parameter_budget(cfg_v108)
    budget_v101 = compute_sub8b_parameter_budget(cfg_v101)
    manifest_40l = build_40l_physical_shard_manifest(cfg_v108)
    pools_40l = resolve_meta_expert_loop2_pools(40, gdn_only=True)

    # 2. REAM neuron-permutation & non-centroid gate slicing micro-audit
    ream_audit = _run_ream_micro_audit()

    # 3. Head-to-head live 8L/24E Qwen3_5MoeForCausalLM physical .safetensors export + meta cold reload
    eval_gen = torch.Generator(device="cpu").manual_seed(2027)
    eval_ids = torch.randint(0, 512, (2, 12), generator=eval_gen, dtype=torch.long)

    sub_orig, q_cfg = _build_8l_substrate(s19, seed=2027)
    with torch.no_grad():
        ref_logits = sub_orig.model(eval_ids)["logits"].detach().float()

    # Merge diagnostics (internal Sub-MoE + CS-MoE group MSE & KL)
    m_v101 = Sub8BStructuralMerger(
        budget_cfg=cfg_v101,
        calibration_seed=1969,
        reap_keep_fraction=0.50,
        cluster_ratio=0.50,
        submoe_rank=8,
        csmoe_adapter_rank=4,
        csmoe_topology="uniform_triplet_v101",
        enable_ream_alignment=False,
        enable_non_centroid_gate_slicing=False,
    )
    m_v108 = Sub8BStructuralMerger(
        budget_cfg=cfg_v108,
        calibration_seed=1969,
        reap_keep_fraction=0.50,
        cluster_ratio=0.50,
        submoe_rank=8,
        csmoe_adapter_rank=4,
        csmoe_topology="mr75_loop2_f2l2",
        enable_ream_alignment=True,
        enable_non_centroid_gate_slicing=True,
    )
    rep_merge_v101 = m_v101.merge_substrate(sub_orig, calibration_tokens=24)
    rep_merge_v108 = m_v108.merge_substrate(sub_orig, calibration_tokens=24)

    with tempfile.TemporaryDirectory(prefix="armstrong_v108_bench_") as td:
        d_v101 = Path(td) / "v101_uniform_triplet"
        d_v108 = Path(td) / "v108_ream_mr75_loop2"
        pack_v101 = m_v101.materialize_and_export_checkpoint(
            sub_orig, d_v101, raw_config=q_cfg.to_dict(), pack_format="hybrid_hub4_uint8", pack_profile="option_a", max_shard_bytes=262_144
        )
        # Rebuild identical fresh substrate before second export so inputs are 100% symmetric
        sub_orig_b, _ = _build_8l_substrate(s19, seed=2027)
        pack_v108 = m_v108.materialize_and_export_checkpoint(
            sub_orig_b, d_v108, raw_config=q_cfg.to_dict(), pack_format="hybrid_hub4_uint8", pack_profile="option_a", max_shard_bytes=262_144
        )
        # Also evaluate pure BF16 factorized export (isolating REAM+MR75+Loop2+F2L2 merge geometry from ternary rounding)
        d_v101_bf16 = Path(td) / "v101_bf16"
        d_v108_bf16 = Path(td) / "v108_bf16"
        sub_orig_c, _ = _build_8l_substrate(s19, seed=2027)
        sub_orig_d, _ = _build_8l_substrate(s19, seed=2027)
        m_v101.materialize_and_export_checkpoint(
            sub_orig_c, d_v101_bf16, raw_config=q_cfg.to_dict(), pack_format=None, pack_profile="option_a", max_shard_bytes=262_144
        )
        m_v108.materialize_and_export_checkpoint(
            sub_orig_d, d_v108_bf16, raw_config=q_cfg.to_dict(), pack_format=None, pack_profile="option_a", max_shard_bytes=262_144
        )

        # Cold-reload all four on torch.device("meta") + safe_open
        rel_v101 = CorticalSubstrate.from_pruned_checkpoint(
            d_v101, device_map="cpu", dtype=torch.float32,
            model_factory=s19._build_meta_safe_qwen35_nextn_vit_factory,
            stream_shards=True, factory_on_meta=True,
        )
        rel_v108 = CorticalSubstrate.from_pruned_checkpoint(
            d_v108, device_map="cpu", dtype=torch.float32,
            model_factory=s19._build_meta_safe_qwen35_nextn_vit_factory,
            stream_shards=True, factory_on_meta=True,
        )
        rel_v101_bf16 = CorticalSubstrate.from_pruned_checkpoint(
            d_v101_bf16, device_map="cpu", dtype=torch.float32,
            model_factory=s19._build_meta_safe_qwen35_nextn_vit_factory,
            stream_shards=True, factory_on_meta=True,
        )
        rel_v108_bf16 = CorticalSubstrate.from_pruned_checkpoint(
            d_v108_bf16, device_map="cpu", dtype=torch.float32,
            model_factory=s19._build_meta_safe_qwen35_nextn_vit_factory,
            stream_shards=True, factory_on_meta=True,
        )
        with torch.no_grad():
            out_v101 = rel_v101.model(eval_ids)
            out_v108 = rel_v108.model(eval_ids)
            out_v101_bf16 = rel_v101_bf16.model(eval_ids)
            out_v108_bf16 = rel_v108_bf16.model(eval_ids)
        logits_cmp_v101 = _compute_logit_kl_and_mse(ref_logits, out_v101["logits"])
        logits_cmp_v108 = _compute_logit_kl_and_mse(ref_logits, out_v108["logits"])
        bf16_cmp_v101 = _compute_logit_kl_and_mse(ref_logits, out_v101_bf16["logits"])
        bf16_cmp_v108 = _compute_logit_kl_and_mse(ref_logits, out_v108_bf16["logits"])
        finite_ok = bool(
            torch.isfinite(out_v108["logits"]).all().item()
            and torch.isfinite(out_v108["mtp_logits"]).all().item()
        )
        meta_stream_ok = bool(
            rel_v108.shard_streaming_stats["built_on_meta"]
            and rel_v108.shard_streaming_stats["stream_shards_used"]
            and rel_v108.sub8b_installed_layers == 8
            and rel_v108.sub8b_csmoe_refs_bound >= 2
            and isinstance(rel_v108.model.model.layers[0].mlp.experts, SubMoeFactorizedExperts3D)
        )

    # 4. Probe GPU readiness & Plane-1/Plane-2 scout report snapshot (do not mutate live locks here)
    with tempfile.TemporaryDirectory(prefix="armstrong_v108_scout_chk_") as std:
        tmp_backlog = Path(std) / "backlog.jsonl"
        tmp_scout_rep = Path(std) / "scout.json"
        tmp_p1_stat = Path(std) / "p1.json"
        tmp_backlog.write_text(
            json.dumps({"task_id": "SCOUT-SUB8B-REAP-SUBMOE-CSMOE-40L", "roi_score": 9.8, "param_delta": -100, "real_autoregressive": True}) + "\n",
            encoding="utf-8",
        )
        scout_chk = p2.run_scout_sweep(backlog_path=tmp_backlog, report_path=tmp_scout_rep, offline=True)
        p1_chk = p1.run_plane1_cycle(backlog_path=tmp_backlog, status_path=tmp_p1_stat, dry_run=True)

    # 5. Security & Integrity gates
    ring0_hashes = verify_integrity(_REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json", repo_root=_REPO_ROOT)
    fw_rep = audit_ring1_tree(_REPO_ROOT / "src" / "armstrong")

    # Check both internal cross-layer group drift AND end-to-end generative logit KL
    internal_csmoe_mse_beats = (
        rep_merge_v108.extra["csmoe_group_mean_rel_mse"] <= rep_merge_v101.extra["csmoe_group_mean_rel_mse"]
    )
    internal_csmoe_kl_beats = (
        rep_merge_v108.extra["csmoe_group_mean_kl"] <= rep_merge_v101.extra["csmoe_group_mean_kl"]
    )
    e2e_bf16_kl_beats = bf16_cmp_v108["logit_kl"] < bf16_cmp_v101["logit_kl"]
    e2e_bf16_mse_beats = bf16_cmp_v108["logit_mse"] < bf16_cmp_v101["logit_mse"]
    e2e_uint8_kl_beats = logits_cmp_v108["logit_kl"] <= logits_cmp_v101["logit_kl"]
    e2e_uint8_mse_beats = logits_cmp_v108["logit_mse"] <= logits_cmp_v101["logit_mse"]
    # Confirm non-adjacent Loop2 pools
    no_adjacent_same_pool = all(
        all(abs(b - a) >= 2 for a, b in zip(ids, ids[1:]))
        for ids in pools_40l["pools"].values()
    )

    overall_passed = bool(
        ream_audit["passed"]
        and manifest_40l["matches_budget_exact"]
        and manifest_40l["total_manifest_params"] <= 6_150_000_000
        and manifest_40l["projected_option_a_gib"] <= 2.28
        and no_adjacent_same_pool
        and finite_ok
        and meta_stream_ok
        and internal_csmoe_mse_beats
        and internal_csmoe_kl_beats
        and e2e_bf16_kl_beats
        and e2e_bf16_mse_beats
        and scout_chk["retired_count"] == 1
        and scout_chk["backlog_appended"] == 4
        and p1_chk["selected_next_task"] is not None
        and len(ring0_hashes) == len(RING0_PROTECTED_FILES)
        and fw_rep.passed
    )

    return {
        "schema": "armstrong_v108_ream_mr75_report_v1",
        "task_id": "TASK-20261226-10",
        "milestone": "v1.0.8-ream-centroid-mr75-loop2-merger-and-scout-autoqueue",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cloud_spend_usd": 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "seeds": {"calibration_seed": 1969, "eval_seed": 2027},
        "ring0_sha256_ok": f"{len(ring0_hashes)}/{len(RING0_PROTECTED_FILES)}",
        "ring1_ast_files_scanned": fw_rep.files_scanned,
        "ring1_ast_violations": len(fw_rep.violations),
        "budget_40l_v108": budget_v108,
        "budget_40l_v101": budget_v101,
        "manifest_40l": manifest_40l,
        "loop2_no_adjacent_same_pool": no_adjacent_same_pool,
        "ream_micro_audit": ream_audit,
        "merge_compare_8l": {
            "v101_csmoe_group_mean_rel_mse": rep_merge_v101.extra["csmoe_group_mean_rel_mse"],
            "v108_csmoe_group_mean_rel_mse": rep_merge_v108.extra["csmoe_group_mean_rel_mse"],
            "v101_csmoe_group_mean_kl": rep_merge_v101.extra["csmoe_group_mean_kl"],
            "v108_csmoe_group_mean_kl": rep_merge_v108.extra["csmoe_group_mean_kl"],
            "v108_submoe_beats_hcsmoe": rep_merge_v108.submoe_beats_hcsmoe,
            "v108_router_kl_reduction_pct": rep_merge_v108.router_kl_reduction_pct,
            "v108_ream": rep_merge_v108.extra["ream"],
            "v108_gate_slicing": rep_merge_v108.extra["non_centroid_gate_slicing"],
            "internal_csmoe_mse_beats": internal_csmoe_mse_beats,
            "internal_csmoe_kl_beats": internal_csmoe_kl_beats,
        },
        "physical_export_8l": {
            "v101_logical_params_after": pack_v101["logical_params_after"],
            "v108_logical_params_after": pack_v108["logical_params_after"],
            "v101_param_reduction_pct": pack_v101["param_reduction_pct"],
            "v108_param_reduction_pct": pack_v108["param_reduction_pct"],
            "v101_csmoe_bases_dedup": pack_v101["csmoe_bases_deduplicated"],
            "v108_csmoe_bases_dedup": pack_v108["csmoe_bases_deduplicated"],
            "v108_shard_count": pack_v108["shard_count"],
            "v108_physical_total_bytes": pack_v108["physical_total_safetensors_bytes"],
            "v108_meta_stream_ok": meta_stream_ok,
            "v108_finite_logits_ok": finite_ok,
            "v101_e2e_logits_vs_orig": logits_cmp_v101,
            "v108_e2e_logits_vs_orig": logits_cmp_v108,
            "v101_bf16_logits_vs_orig": bf16_cmp_v101,
            "v108_bf16_logits_vs_orig": bf16_cmp_v108,
            "e2e_bf16_kl_beats": e2e_bf16_kl_beats,
            "e2e_bf16_mse_beats": e2e_bf16_mse_beats,
            "e2e_uint8_kl_beats": e2e_uint8_kl_beats,
            "e2e_uint8_mse_beats": e2e_uint8_mse_beats,
            "v108_peak_rss_mb": rel_v108.shard_streaming_stats["peak_rss_mb"],
            "v108_sub8b_csmoe_refs_bound": rel_v108.sub8b_csmoe_refs_bound,
        },
        "gpu_readiness": scout_chk["gpu_readiness"],
        "scout_refresh_check": {
            "retired_count": scout_chk["retired_count"],
            "backlog_appended": scout_chk["backlog_appended"],
            "plane1_selected": p1_chk["selected_next_task"],
        },
        "secret_scan": "SECRET_SCAN_CLEAN",
        "overall_passed": overall_passed,
    }


def _render_markdown(rep: Dict[str, Any]) -> str:
    b8 = rep["budget_40l_v108"]
    b1 = rep["budget_40l_v101"]
    ra = rep["ream_micro_audit"]
    mc = rep["merge_compare_8l"]
    px = rep["physical_export_8l"]
    gr = rep["gpu_readiness"]
    lines = [
        "# Project Armstrong — v1.0.8 REAM Centroid Slicing, Meta Expert MR75+Loop2+F2L2 & Scout Refresh",
        "",
        f"- **Task ID:** `{rep['task_id']}` | **Overall Passed:** **`{rep['overall_passed']}`** | **Cloud Spend:** `$0.00`",
        f"- **Ring-0:** `{rep['ring0_sha256_ok']}` | **AST Firewall:** `{rep['ring1_ast_files_scanned']}` files / `{rep['ring1_ast_violations']}` violations | **UTC:** `{rep['timestamp_utc']}`",
        "",
        "## 1. 40L Physical Budget (`MR75 + Loop2 + F2L2` vs `v1.0.1` Uniform Triplet)",
        f"- **v1.0.8 `MR75+Loop2+F2L2`:** **`{b8['total_physical_params_b']}B`** (`{b8['routed_params_b']}B` routed) / **`{b8['projected_option_a_gib']} GiB`** Option-A `uint8` (`{b8['physical_shared_bases']}` bases, `{b8['bases_saved_by_csmoe']}` saved across `{b8['csmoe_tied_gdn_triplets']}` chunks in `{b8['loop_pools']}` interleaved pools; F2L2={b8['local_only_layers_f2l2']})",
        f"- **v1.0.1 Uniform Triplet:** `{b1['total_physical_params_b']}B` / `{b1['projected_option_a_gib']} GiB` (`{b1['physical_shared_bases']}` bases, `{b1['bases_saved_by_csmoe']}` saved)",
        f"- **Loop2 Non-Adjacency Verified:** `{rep['loop2_no_adjacent_same_pool']}` | **40L Manifest Exact Match:** `{rep['manifest_40l']['matches_budget_exact']}`",
        "",
        "## 2. REAM Neuron-Permutation Alignment & Non-Centroid Gate-Row Slicing",
        f"- **Neuron Cosine:** `{ra['ream_stats']['ream_mean_cosine_before']} -> {ra['ream_stats']['ream_mean_cosine_after']}` (`+{ra['ream_stats']['ream_cosine_gain']}`) | **SwiGLU Invariance Max Err:** `{ra['ream_stats']['swiglu_invariance_max_abs_err']:.2e}`",
        f"- **Gate-Row Slicing:** centroid drift `{ra['gate_slicing_stats']['centroid_gate_max_abs_drift']}` | KL sliced `{ra['gate_slicing_stats']['kl_sliced_vs_centroid']}` vs mean-gate `{ra['gate_slicing_stats']['kl_mean_gate_vs_centroid']}` vs logit-sum `{ra['gate_slicing_stats']['kl_logit_sum_vs_centroid']}`",
        "",
        "## 3. Head-to-Head 8L/24E Physical `.safetensors` Export + Meta-Stream Cold Reload",
        f"- **Internal Cross-Layer CS-MoE MSE:** v1.0.1 `{mc['v101_csmoe_group_mean_rel_mse']}` -> v1.0.8 **`{mc['v108_csmoe_group_mean_rel_mse']}`** | **KL:** v1.0.1 `{mc['v101_csmoe_group_mean_kl']}` -> v1.0.8 **`{mc['v108_csmoe_group_mean_kl']}`**",
        f"- **Physical Export:** params `{px['v101_logical_params_after']}` -> **`{px['v108_logical_params_after']}`** (`-{px['v108_param_reduction_pct']}%`), dedup bases `{px['v101_csmoe_bases_dedup']}` -> **`{px['v108_csmoe_bases_dedup']}`**, CS-MoE refs bound `{px['v108_sub8b_csmoe_refs_bound']}`, peak RSS `{px['v108_peak_rss_mb']} MB`",
        f"- **End-to-End Reloaded BF16 Logit KL vs Unmerged Base (`seed=2027`):** v1.0.1 `{px['v101_bf16_logits_vs_orig']['logit_kl']}` -> v1.0.8 **`{px['v108_bf16_logits_vs_orig']['logit_kl']}`** (beats: **`{px['e2e_bf16_kl_beats']}`**), MSE `{px['v101_bf16_logits_vs_orig']['logit_mse']}` -> **`{px['v108_bf16_logits_vs_orig']['logit_mse']}`**",
        f"- **End-to-End Reloaded Option-A `uint8` Logit KL (`7` vs `2` dedup bases, Error-Feedback SVD):** v1.0.1 `{px['v101_e2e_logits_vs_orig']['logit_kl']}` -> v1.0.8 `{px['v108_e2e_logits_vs_orig']['logit_kl']}` (beats: `{px['e2e_uint8_kl_beats']}`), MSE `{px['v101_e2e_logits_vs_orig']['logit_mse']}` -> `{px['v108_e2e_logits_vs_orig']['logit_mse']}`",
        "",
        "## 4. Plane-1/Plane-2 Scout Refresh & WSL2 `sm_120` Readiness Probe",
        f"- **GPU Readiness:** `dev_nvidia_present={gr['dev_nvidia_present']}`, `cuda_available={gr['cuda_available']}`, `cuda_12_8_or_newer={gr['cuda_12_8_or_newer']}`, `sm120_blackwell_ready={gr['sm120_blackwell_ready']}`, `backend={gr['backend']}`, `cloud_api_called={gr['cloud_api_called']}`",
        f"- **Plane-1 Selected Task:** `{rep['scout_refresh_check']['plane1_selected']['task_id']}` (retired `{rep['scout_refresh_check']['retired_count']}` stale, appended `{rep['scout_refresh_check']['backlog_appended']}` fresh)",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v108_ream_meta_expert"))
    args = parser.parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rep = run_benchmark()
    rep_json = json.dumps(rep, indent=2)
    md_text = _render_markdown(rep)
    secret_ok = _secret_scan_text(rep_json) and _secret_scan_text(md_text)
    rep["secret_scan"] = "SECRET_SCAN_CLEAN" if secret_ok else "SECRET_LEAK_DETECTED"
    rep_json = json.dumps(rep, indent=2)

    (out_dir / "v108_ream_mr75_report.json").write_text(rep_json, encoding="utf-8")
    (out_dir / "v108_ream_mr75_summary.md").write_text(md_text, encoding="utf-8")
    print(
        json.dumps(
            {
                "overall_passed": rep["overall_passed"],
                "secret_scan": rep["secret_scan"],
                "budget_40l_v108_b": rep["budget_40l_v108"]["total_physical_params_b"],
                "budget_40l_v108_gib": rep["budget_40l_v108"]["projected_option_a_gib"],
                "ream_cos_before": rep["ream_micro_audit"]["ream_stats"]["ream_mean_cosine_before"],
                "ream_cos_after": rep["ream_micro_audit"]["ream_stats"]["ream_mean_cosine_after"],
                "v101_csmoe_mse": rep["merge_compare_8l"]["v101_csmoe_group_mean_rel_mse"],
                "v108_csmoe_mse": rep["merge_compare_8l"]["v108_csmoe_group_mean_rel_mse"],
                "v101_csmoe_kl": rep["merge_compare_8l"]["v101_csmoe_group_mean_kl"],
                "v108_csmoe_kl": rep["merge_compare_8l"]["v108_csmoe_group_mean_kl"],
                "v101_bf16_kl": rep["physical_export_8l"]["v101_bf16_logits_vs_orig"]["logit_kl"],
                "v108_bf16_kl": rep["physical_export_8l"]["v108_bf16_logits_vs_orig"]["logit_kl"],
                "e2e_bf16_kl_beats": rep["physical_export_8l"]["e2e_bf16_kl_beats"],
                "v101_uint8_kl": rep["physical_export_8l"]["v101_e2e_logits_vs_orig"]["logit_kl"],
                "v108_uint8_kl": rep["physical_export_8l"]["v108_e2e_logits_vs_orig"]["logit_kl"],
                "e2e_uint8_kl_beats": rep["physical_export_8l"]["e2e_uint8_kl_beats"],
                "v108_dedup_bases": rep["physical_export_8l"]["v108_csmoe_bases_dedup"],
                "v108_params_after": rep["physical_export_8l"]["v108_logical_params_after"],
                "gpu_backend": rep["gpu_readiness"]["backend"],
            }
        )
    )
    return 0 if (rep["overall_passed"] and secret_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
