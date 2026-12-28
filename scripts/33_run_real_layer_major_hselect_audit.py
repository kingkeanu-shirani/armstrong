#!/usr/bin/env python3
"""Phase 4 / Step 4 Real 40-Layer CPU Streamed Audit on ~/armstrong_recovery (Issues 3.2, 3.4-3.8).

Writes strictly to `artifacts/exploratory_pruning_v111/` by default and REFUSES to overwrite
locked masks in `artifacts/provenance/`. All newly derived masks are marked `EXPLORATORY`.

In `--step4-audit` mode, executes ONE single 40-layer pass (< 15 GB RAM, <= 4h on CPU) covering:
  - `3.6, 3.7`: Length-bucketed `chap_1969.jsonl` profiling up to `max_length=512` tokens/item
    saving exact per-item `(N, 40, 256)` scores (`per_item_reap_saliency_L512.npz`), running
    `>= 200` item-resampling bootstrap iterations with replacement, and measuring mask delta
    vs the locked `L=64` mask (`27,239 / 461,563` tokens, zero images in `image_text`).
  - `3.4, 3.5`: Simultaneous `H_select` (`n=256`, `L=64`) evaluation of:
      * `parent_35p95b`
      * `locked_winner_85_38_75_6092`
      * `schedule_55_63_58_6092` (from locked winner's saved `chap_scores` so only schedule changes)
      * `near_flat_6092` (from locked winner's saved `chap_scores` so only schedule changes)
      * `random_matched_winner_4101`, `4102`, `4103` (matched to winner's exact per-layer counts)
  - `3.8`: Layer-39 real `0.845B` `MTP` forward on `parent` and `locked_winner` using real
    40th-layer post-norm hidden states, plus `>= 3` real distinct RGB images (not random noise)
    through the real `0.447B` `model.visual` ViT.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from armstrong.cortex.chap_surgery import (
    BrodmannLaminarMask,
    LayerMaskSpec,
    build_laminar_85_38_75_mask,
    build_matched_random_mask,
)
from armstrong.cortex.layer_major_streamer import (
    _load_single_tensor,
    _load_tensors_for_prefix,
    _run_decoder_layer_attention_and_mlp,
    get_process_rss_gib,
    verify_real_vit_and_mtp_forward,
)
from armstrong.eval_harness import evaluate_heldout_perplexity_and_kl


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8", newline="\n") as fh:
        for ln in fh:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def _mask_to_active_map(mask: BrodmannLaminarMask) -> Dict[int, List[int]]:
    return {int(l): sorted(int(e) for e in spec.active_experts) for l, spec in mask.layers.items()}


def _git_head_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _build_schedule_mask_from_saved_scores(
    winner_mask: BrodmannLaminarMask,
    per_layer_counts: Mapping[int, int],
    *,
    label: str,
) -> BrodmannLaminarMask:
    """Builds a mask using ONLY `winner_mask`'s saved per-layer `chap_scores` with a new
    per-layer expert count schedule so ONLY the schedule changes (Issues 3.4, 3.5).
    """
    layers_out: Dict[int, LayerMaskSpec] = {}
    for l_idx in sorted(winner_mask.layers.keys()):
        w_spec = winner_mask.layers[l_idx]
        scores = list(w_spec.chap_scores)
        k = int(per_layer_counts[l_idx])
        ranked = sorted(range(len(scores)), key=lambda e: (-float(scores[e]), e))
        kept = sorted(ranked[:k])
        pruned = sorted(ranked[k:])
        layers_out[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=kept,
            super_experts=list(w_spec.super_experts),
            ghost_fact_experts=pruned[: len(pruned) // 2],
            ghost_calc_experts=pruned[len(pruned) // 2 :],
            ghost_dormant_experts=[],
            chap_scores=scores,
        )
    return BrodmannLaminarMask(
        model_id=f"{winner_mask.model_id}:{label}",
        num_layers=winner_mask.num_layers,
        num_experts_per_layer=winner_mask.num_experts_per_layer,
        layers=layers_out,
    )


def _schedule_55_63_58_counts(num_layers: int = 40, target_total: int = 6092) -> Dict[int, int]:
    """55% early (L0-11), 63% mid (L12-31), 58% late (L32-39) totaling exact `target_total=6092`."""
    counts: Dict[int, int] = {}
    for l in range(num_layers):
        if l < 12:
            counts[l] = 141
        elif l < 32:
            counts[l] = 161
        else:
            counts[l] = 148 if l < 36 else 147
    delta = target_total - sum(counts.values())
    idx = num_layers - 1
    while delta != 0:
        step = 1 if delta > 0 else -1
        counts[idx] += step
        delta -= step
        idx = (idx - 1) % num_layers
    assert sum(counts.values()) == target_total
    return counts


def _near_flat_counts(num_layers: int = 40, target_total: int = 6092) -> Dict[int, int]:
    base = target_total // num_layers
    rem = target_total - base * num_layers
    counts = {l: base + (1 if l < rem else 0) for l in range(num_layers)}
    assert sum(counts.values()) == target_total
    return counts


def _mask_jaccard_summary(mask_a: Mapping[int, Sequence[int]], mask_b: Mapping[int, Sequence[int]]) -> Dict[str, Any]:
    inter_tot = 0
    union_tot = 0
    per_block: Dict[str, List[float]] = {"early_0_11": [], "mid_12_31": [], "late_32_39": []}
    for l in sorted(mask_a.keys()):
        sa = set(int(e) for e in mask_a[l])
        sb = set(int(e) for e in mask_b[l])
        iv = len(sa & sb)
        uv = len(sa | sb)
        inter_tot += iv
        union_tot += uv
        j = iv / float(max(uv, 1))
        if l < 12:
            per_block["early_0_11"].append(j)
        elif l < 32:
            per_block["mid_12_31"].append(j)
        else:
            per_block["late_32_39"].append(j)
    return {
        "overall_jaccard": round(inter_tot / float(max(union_tot, 1)), 6),
        "shared_experts": int(inter_tot),
        "union_experts": int(union_tot),
        "changed_experts_symmetric_diff": int(union_tot - inter_tot),
        "mean_block_jaccard": {k: round(sum(v) / float(max(len(v), 1)), 6) for k, v in per_block.items()},
    }


def _select_stratified_chap(rows: Sequence[Dict[str, Any]], chap_n: int) -> List[Dict[str, Any]]:
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_dom.setdefault(str(r.get("domain", "other")), []).append(r)
    selected: List[Dict[str, Any]] = []
    dom_keys = sorted(by_dom.keys())
    per_dom = max(1, chap_n // max(len(dom_keys), 1))
    for dk in dom_keys:
        selected.extend(by_dom[dk][:per_dom])
    return selected[:chap_n]


def _run_200iter_item_bootstrap(
    per_item_sal: np.ndarray,
    per_item_hits: np.ndarray,
    per_layer_counts: Mapping[int, int],
    *,
    num_iters: int = 200,
    seed: int = 1969,
) -> Dict[str, Any]:
    """True item-resampling bootstrap with replacement (>= 200 iters) on `(N, L, E)` per-item REAP scores (Issue 3.6)."""
    n_items, n_layers, n_experts = per_item_sal.shape
    counts_arr = [int(per_layer_counts[l]) for l in range(n_layers)]
    eps = 1.0

    # Full-sample baseline binary mask [L, E]
    full_score = per_item_sal.sum(axis=0) / (per_item_hits.sum(axis=0) + eps)
    full_mask = np.zeros((n_layers, n_experts), dtype=bool)
    for l in range(n_layers):
        topk_idx = np.argsort(-full_score[l], kind="stable")[: counts_arr[l]]
        full_mask[l, topk_idx] = True

    rng = np.random.default_rng(int(seed))
    boot_masks = np.zeros((int(num_iters), n_layers, n_experts), dtype=bool)
    jacc_vs_full: List[float] = []
    for b in range(int(num_iters)):
        idx = rng.integers(0, n_items, size=n_items)
        b_sal = per_item_sal[idx].sum(axis=0)
        b_hits = per_item_hits[idx].sum(axis=0)
        b_score = b_sal / (b_hits + eps)
        inter = 0
        union = 0
        for l in range(n_layers):
            topk_idx = np.argsort(-b_score[l], kind="stable")[: counts_arr[l]]
            boot_masks[b, l, topk_idx] = True
            inter += int(np.logical_and(boot_masks[b, l], full_mask[l]).sum())
            union += int(np.logical_or(boot_masks[b, l], full_mask[l]).sum())
        jacc_vs_full.append(inter / float(max(union, 1)))

    # Pairwise Jaccard across 200 random pairs of bootstrap replicates
    pair_rng = random.Random(int(seed) + 7)
    pairwise_j: List[float] = []
    for _ in range(min(200, int(num_iters))):
        i1 = pair_rng.randrange(int(num_iters))
        i2 = (i1 + 1 + pair_rng.randrange(max(1, int(num_iters) - 1))) % int(num_iters)
        inter = int(np.logical_and(boot_masks[i1], boot_masks[i2]).sum())
        union = int(np.logical_or(boot_masks[i1], boot_masks[i2]).sum())
        pairwise_j.append(inter / float(max(union, 1)))

    j_arr = np.asarray(jacc_vs_full, dtype=np.float64)
    p_arr = np.asarray(pairwise_j, dtype=np.float64)
    return {
        "method": "true_item_resampling_with_replacement",
        "num_items": int(n_items),
        "num_bootstrap_iters": int(num_iters),
        "seed": int(seed),
        "jaccard_vs_full_mean": round(float(j_arr.mean()), 6),
        "jaccard_vs_full_std": round(float(j_arr.std()), 6),
        "jaccard_vs_full_ci95_low": round(float(np.quantile(j_arr, 0.025)), 6),
        "jaccard_vs_full_ci95_high": round(float(np.quantile(j_arr, 0.975)), 6),
        "pairwise_jaccard_mean": round(float(p_arr.mean()), 6),
        "pairwise_jaccard_ci95_low": round(float(np.quantile(p_arr, 0.025)), 6),
        "pairwise_jaccard_ci95_high": round(float(np.quantile(p_arr, 0.975)), 6),
        "pairwise_jaccard_min": round(float(p_arr.min()), 6),
    }


@torch.no_grad()
def run_step4_single_pass_audit(args: argparse.Namespace) -> Dict[str, Any]:
    """Executes Step 4 items 2–5 in ONE single 40-layer pass (< 15 GB RSS, <= 4h CPU)."""
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir).resolve()
    locked_dir = (REPO_ROOT / "artifacts/provenance").resolve()
    if out_dir == locked_dir:
        raise ValueError(
            f"Refusing to overwrite locked provenance folder {locked_dir}. "
            "Use artifacts/exploratory_pruning_v111 (the default)."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    parent_dir = Path(args.parent_dir)
    data_dir = Path(args.data_dir)
    locked_winner_path = locked_dir / "clean_laminar_85_38_75_6092_mask.json"
    winner_mask = BrodmannLaminarMask.load_json(locked_winner_path)
    winner_active = _mask_to_active_map(winner_mask)
    winner_counts = {l: len(v) for l, v in winner_active.items()}
    target_total = sum(winner_counts.values())  # 6,092

    # Build schedule controls strictly from winner's saved chap_scores (ONLY schedule changes)
    sched_55_63_58_counts = _schedule_55_63_58_counts(winner_mask.num_layers, target_total)
    near_flat_counts = _near_flat_counts(winner_mask.num_layers, target_total)
    mask_55_63_58 = _build_schedule_mask_from_saved_scores(
        winner_mask, sched_55_63_58_counts, label="EXPLORATORY_55_63_58_6092"
    )
    mask_near_flat = _build_schedule_mask_from_saved_scores(
        winner_mask, near_flat_counts, label="EXPLORATORY_near_flat_6092"
    )
    rand_winner_masks = {
        sd: build_matched_random_mask(winner_counts, num_experts_per_layer=256, seed=sd)
        for sd in (4101, 4102, 4103)
    }

    # Save exploratory schedule & winner-matched random masks to out_dir (NEVER artifacts/provenance/)
    mask_55_63_58.save_json(out_dir / "exploratory_schedule_55_63_58_6092_mask.json")
    mask_near_flat.save_json(out_dir / "exploratory_near_flat_6092_mask.json")
    for sd, rm in rand_winner_masks.items():
        rm.save_json(out_dir / f"exploratory_random_matched_winner_seed{sd}_mask.json")

    tokenizer = AutoTokenizer.from_pretrained(str(parent_dir), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Prepare H_select (256 items, L=64) for all 7 arms
    h_select_rows = _read_jsonl(data_dir / "h_select.jsonl")
    h_texts = [str(r.get("text") or r.get("prompt") or "") for r in h_select_rows]
    h_enc = tokenizer(h_texts, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
    h_ids = h_enc["input_ids"].long()
    h_attn = h_enc["attention_mask"].long()

    # 2. Prepare length-bucketed chap_1969 items up to max_length=512 (zero wasted pad compute)
    chap_all_rows = _read_jsonl(data_dir / "chap_1969.jsonl")
    selected_chap = _select_stratified_chap(chap_all_rows, int(args.chap_n))
    chap_texts = [str(r.get("prompt") or r.get("text") or "") for r in selected_chap]
    raw_enc_full = [tokenizer.encode(t, add_special_tokens=False) for t in chap_texts]
    total_tokens_untruncated = sum(len(x) for x in raw_enc_full)
    total_tokens_l64 = sum(min(len(x), 64) for x in raw_enc_full)
    chap_tok_lists = [x[: int(args.chap_max_len)] if x else [int(tokenizer.eos_token_id or 0)] for x in raw_enc_full]
    total_tokens_l512 = sum(len(x) for x in chap_tok_lists)
    image_text_rows = [r for r in selected_chap if str(r.get("domain", "")).lower() == "image_text"]
    image_text_has_images = any(bool(r.get("image") or r.get("images") or r.get("pixel_values")) for r in image_text_rows)

    # Group chap items into tight length buckets (<=64, <=128, <=256, <=512)
    bucket_bounds = (64, 128, 256, int(args.chap_max_len))
    buckets: List[Dict[str, Any]] = []
    for b_idx, hi in enumerate(bucket_bounds):
        lo = 0 if b_idx == 0 else bucket_bounds[b_idx - 1]
        item_indices = [i for i, seq in enumerate(chap_tok_lists) if lo < len(seq) <= hi]
        if not item_indices:
            continue
        b_max_l = max(len(chap_tok_lists[i]) for i in item_indices)
        pad_id = int(tokenizer.pad_token_id or 0)
        ids_t = torch.full((len(item_indices), b_max_l), pad_id, dtype=torch.long)
        attn_t = torch.zeros((len(item_indices), b_max_l), dtype=torch.long)
        for row_j, orig_i in enumerate(item_indices):
            s = chap_tok_lists[orig_i]
            ids_t[row_j, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn_t[row_j, : len(s)] = 1
        buckets.append({
            "name": f"len_le_{hi}",
            "orig_indices": item_indices,
            "input_ids": ids_t,
            "attention_mask": attn_t,
            "max_len": b_max_l,
        })

    cfg = AutoConfig.from_pretrained(str(parent_dir), trust_remote_code=True)
    text_cfg = cfg.text_config
    idx_data = json.loads((parent_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx_data["weight_map"]

    n_layers_total = int(text_cfg.num_hidden_layers)
    n_layers_run = int(args.pilot_layers) if args.pilot_layers > 0 else n_layers_total
    n_experts = int(text_cfg.num_experts)

    # Embed H_select and CHAP buckets once, then release embed_tokens
    embed_w = _load_single_tensor(parent_dir, weight_map, "model.language_model.embed_tokens.weight", dtype=torch.bfloat16)
    h_base_emb = F.embedding(h_ids, embed_w)
    h_arm_masks: Dict[str, Optional[Dict[int, List[int]]]] = {
        "parent_35p95b": None,
        "locked_winner_85_38_75_6092": winner_active,
        "schedule_55_63_58_6092": _mask_to_active_map(mask_55_63_58),
        "near_flat_6092": _mask_to_active_map(mask_near_flat),
        "random_matched_winner_4101": _mask_to_active_map(rand_winner_masks[4101]),
        "random_matched_winner_4102": _mask_to_active_map(rand_winner_masks[4102]),
        "random_matched_winner_4103": _mask_to_active_map(rand_winner_masks[4103]),
    }
    h_arm_hidden: Dict[str, torch.Tensor] = {k: h_base_emb.clone() for k in h_arm_masks}
    del h_base_emb

    chap_bucket_hidden: List[torch.Tensor] = [F.embedding(b["input_ids"], embed_w) for b in buckets]
    del embed_w
    gc.collect()

    per_item_sal_all = np.zeros((len(selected_chap), n_layers_run, n_experts), dtype=np.float32)
    per_item_hits_all = np.zeros((len(selected_chap), n_layers_run, n_experts), dtype=np.float32)

    peak_rss_gib = get_process_rss_gib()
    layer_times: List[float] = []
    print(
        f"[Step4] Starting single-pass CPU stream: layers={n_layers_run}/{n_layers_total}, "
        f"chap_n={len(selected_chap)} (tokens={total_tokens_l512:,} vs L64={total_tokens_l64:,}), "
        f"h_select_n={len(h_texts)} x {len(h_arm_masks)} arms, rss={peak_rss_gib:.2f} GiB",
        flush=True,
    )

    for l_idx in range(n_layers_run):
        t_l = time.perf_counter()
        prefix = f"model.language_model.layers.{l_idx}."
        layer_tensors = _load_tensors_for_prefix(parent_dir, weight_map, prefix, strip_prefix=prefix)

        # (a) Advance all 7 H_select arms in lockstep using the loaded layer shard
        h_layer_masks = {k: (None if m is None else m[l_idx]) for k, m in h_arm_masks.items()}
        h_arm_hidden, _ = _run_decoder_layer_attention_and_mlp(
            layer_idx=l_idx,
            text_cfg=text_cfg,
            layer_tensors=layer_tensors,
            arm_hidden=h_arm_hidden,
            arm_masks=h_layer_masks,
            attention_mask=h_attn,
            batch_chunk=int(args.batch_chunk),
            compute_dtype=torch.bfloat16,
            reap_arm=None,
            collect_per_item_reap=False,
        )

        # (b) Advance length-bucketed CHAP L<=512 items and collect exact per-item REAP saliency
        for b_i, bucket in enumerate(buckets):
            nxt_map, reap_b = _run_decoder_layer_attention_and_mlp(
                layer_idx=l_idx,
                text_cfg=text_cfg,
                layer_tensors=layer_tensors,
                arm_hidden={"chap": chap_bucket_hidden[b_i]},
                arm_masks={"chap": None},
                attention_mask=bucket["attention_mask"],
                batch_chunk=max(4, min(int(args.batch_chunk), 16 if bucket["max_len"] > 128 else 32)),
                compute_dtype=torch.bfloat16,
                reap_arm="chap",
                collect_per_item_reap=True,
            )
            chap_bucket_hidden[b_i] = nxt_map["chap"]
            if reap_b is not None and "per_item_sal" in reap_b:
                sal_np = reap_b["per_item_sal"].float().numpy()
                hits_np = reap_b["per_item_hits"].float().numpy()
                for row_j, orig_i in enumerate(bucket["orig_indices"]):
                    per_item_sal_all[orig_i, l_idx, :] = sal_np[row_j]
                    per_item_hits_all[orig_i, l_idx, :] = hits_np[row_j]

        del layer_tensors
        gc.collect()
        dt_l = time.perf_counter() - t_l
        layer_times.append(dt_l)
        cur_rss = get_process_rss_gib()
        peak_rss_gib = max(peak_rss_gib, cur_rss)
        if l_idx in (0, 1, 9, 19, 29, 39) or (l_idx + 1 == n_layers_run):
            mean_s = sum(layer_times) / len(layer_times)
            est_40 = mean_s * n_layers_total
            print(
                f"[Step4] layer {l_idx+1:02d}/{n_layers_run:02d}: dt={dt_l:.2f}s mean={mean_s:.2f}s/L "
                f"proj40L={est_40/60.0:.1f}m rss={cur_rss:.2f} GiB (peak={peak_rss_gib:.2f} GiB)",
                flush=True,
            )

    if args.pilot_layers > 0:
        mean_s = sum(layer_times) / max(len(layer_times), 1)
        pilot_out = {
            "mode": "pilot",
            "pilot_layers": int(args.pilot_layers),
            "chap_n": len(selected_chap),
            "chap_max_len": int(args.chap_max_len),
            "chap_tokens_l512": int(total_tokens_l512),
            "mean_sec_per_layer": round(mean_s, 3),
            "projected_40l_sec": round(mean_s * n_layers_total, 1),
            "projected_40l_minutes": round((mean_s * n_layers_total) / 60.0, 2),
            "within_4h_budget": bool((mean_s * n_layers_total) <= 14400.0),
            "peak_rss_gib": round(peak_rss_gib, 4),
            "within_15gb_ram": bool(peak_rss_gib < 15.0),
        }
        (out_dir / "step4_pilot_timing.json").write_text(json.dumps(pilot_out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(pilot_out, indent=2))
        return pilot_out

    # Free CHAP hidden states before final norm & lm_head
    del chap_bucket_hidden
    gc.collect()

    # Save exact per-item (N, 40, 256) REAP saliency arrays for >=200-iter bootstrap reproducibility
    npz_path = out_dir / "per_item_reap_saliency_L512.npz"
    np.savez_compressed(npz_path, per_item_sal=per_item_sal_all, per_item_hits=per_item_hits_all)

    # Final RMSNorm -> chunked FP32 lm_head H_select PPL & KL across all 7 arms
    final_norm_w = _load_single_tensor(parent_dir, weight_map, "model.language_model.norm.weight", dtype=torch.float32)
    final_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    final_ln.weight.copy_(final_norm_w)
    del final_norm_w

    normed_h: Dict[str, torch.Tensor] = {k: final_ln(v.float()) for k, v in h_arm_hidden.items()}
    del h_arm_hidden, final_ln
    gc.collect()

    lm_head_w = _load_single_tensor(parent_dir, weight_map, "lm_head.weight", dtype=torch.float32)
    parent_nh = normed_h["parent_35p95b"]
    h_select_metrics: Dict[str, Any] = {}
    per_seq_nll: Dict[str, List[float]] = {}
    for arm_name, nh in normed_h.items():
        m = evaluate_heldout_perplexity_and_kl(
            hidden_states=nh,
            lm_head_weight=lm_head_w,
            input_ids=h_ids,
            parent_hidden_states=None if arm_name == "parent_35p95b" else parent_nh,
            parent_lm_head_weight=lm_head_w,
            attention_mask=h_attn,
            chunk_tokens=64,
        )
        per_seq_nll[arm_name] = list(m["per_sequence_nll"])
        h_select_metrics[arm_name] = {
            "mean_nll": m["mean_nll"],
            "perplexity": m["perplexity"],
            "mean_kl_vs_parent": m["mean_kl_vs_parent"],
            "num_sequences": m["num_sequences"],
            "num_tokens": m["num_tokens"],
        }
    del lm_head_w
    gc.collect()

    # Save per-sequence H_select NLL JSONL for independent recomputation
    per_seq_path = out_dir / "step4_h_select_per_sequence_nll.jsonl"
    with per_seq_path.open("w", encoding="utf-8") as fh:
        for i, row in enumerate(h_select_rows):
            rec: Dict[str, Any] = {"seq_idx": i, "item_id": row.get("item_id", f"hs_{i}"), "domain": row.get("domain", "")}
            for arm_k, vals in per_seq_nll.items():
                rec[f"nll_{arm_k}"] = vals[i]
            fh.write(json.dumps(rec) + "\n")

    # Issue 3.8: Real ViT (3 real RGB images) + Real MTP on parent & locked_winner 40L post-norm hidden states
    n_mtp = min(32, int(h_ids.shape[0]))
    vit_mtp_res = verify_real_vit_and_mtp_forward(
        parent_dir,
        arm_post_norm_hidden={
            "parent_35p95b": normed_h["parent_35p95b"][:n_mtp],
            "locked_winner_85_38_75_6092": normed_h["locked_winner_85_38_75_6092"][:n_mtp],
        },
        input_ids=h_ids[:n_mtp],
        attention_mask=h_attn[:n_mtp],
    )
    del normed_h
    gc.collect()

    # Issue 3.6 & 3.7: Build EXPLORATORY L=512 mask + 200-iter true item bootstrap + mask delta vs locked L=64
    reap_l512 = torch.from_numpy(per_item_sal_all.sum(axis=0) / (per_item_hits_all.sum(axis=0) + 1.0)).float()
    exploratory_l512_mask = build_laminar_85_38_75_mask(
        reap_l512,
        target_total_experts=target_total,
        model_id="Qwen/Qwen3.6-35B-A3B:EXPLORATORY_L512_85_38_75",
    )
    l512_mask_path = out_dir / "exploratory_laminar_85_38_75_6092_L512_mask.json"
    exploratory_l512_mask.save_json(l512_mask_path)
    l512_delta_vs_locked = _mask_jaccard_summary(winner_active, _mask_to_active_map(exploratory_l512_mask))

    boot_200 = _run_200iter_item_bootstrap(
        per_item_sal_all,
        per_item_hits_all,
        winner_counts,
        num_iters=int(args.bootstrap_iters),
        seed=1969,
    )

    peak_rss_gib = max(peak_rss_gib, get_process_rss_gib(), float(vit_mtp_res.get("peak_rss_gib", 0.0)))
    summary = {
        "schema": "armstrong_step4_cpu_pruning_and_mtp_vit_audit_v1",
        "status": "EXPLORATORY",
        "note": "Locked winner clean_laminar_85_38_75_6092_mask.json remains the official result; all new masks/controls here are EXPLORATORY because H_test and VAULT_V2-A were already read.",
        "evidence_class": "real_weights_cpu",
        "actual_param_count": 35_952_000_000,
        "sample_size_n": len(h_texts),
        "token_cap": int(args.chap_max_len),
        "git_commit": _git_head_sha(),
        "chap_profiling_audit_3_7": {
            "chap_items_profiled": len(selected_chap),
            "chap_total_items_in_file": len(chap_all_rows),
            "prior_l64_tokens_profiled": int(total_tokens_l64),
            "total_untruncated_tokens_in_477_items": int(total_tokens_untruncated),
            "new_l512_tokens_profiled": int(total_tokens_l512),
            "image_text_item_count": len(image_text_rows),
            "image_text_contains_real_images": bool(image_text_has_images),
            "per_item_scores_npz": str(npz_path.relative_to(REPO_ROOT)),
            "exploratory_l512_mask_path": str(l512_mask_path.relative_to(REPO_ROOT)),
            "l512_vs_locked_l64_mask_delta": l512_delta_vs_locked,
        },
        "item_bootstrap_stability_3_6": boot_200,
        "h_select_schedule_and_random_controls_3_4_3_5": h_select_metrics,
        "per_sequence_nll_jsonl": str(per_seq_path.relative_to(REPO_ROOT)),
        "real_vit_and_mtp_3_8": vit_mtp_res,
        "peak_rss_gib": round(peak_rss_gib, 4),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    out_json = out_dir / "step4_cpu_pruning_and_mtp_vit_audit.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Step4 COMPLETE] saved={out_json} peak_rss={peak_rss_gib:.2f} GiB elapsed={summary['total_elapsed_sec']}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Armstrong CPU 40-Layer Pruning, Bootstrap, MTP & ViT Audit")
    parser.add_argument("--parent-dir", type=Path, default=Path.home() / "armstrong_recovery/models/Qwen3.6-35B-A3B")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/clean_v110")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/exploratory_pruning_v111")
    parser.add_argument("--chap-n", type=int, default=480)
    parser.add_argument("--chap-max-len", type=int, default=512)
    parser.add_argument("--batch-chunk", type=int, default=32)
    parser.add_argument("--bootstrap-iters", type=int, default=200)
    parser.add_argument("--pilot-layers", type=int, default=0, help="If >0, run only N layers to time pilot & RSS.")
    parser.add_argument("--step4-audit", action="store_true", default=True, help="Run Step 4 single-pass audit (default).")
    args = parser.parse_args()
    run_step4_single_pass_audit(args)


if __name__ == "__main__":
    main()
