#!/usr/bin/env python3
"""Project Armstrong v1.1.1a — Local CPU 4-Arm Step-3 Merge Repair Ablation on H_select ONLY.

Isolates and repairs the Phase 6B Step-3 quality collapse (H_select PPL 16.30 -> 281.97)
strictly on local WSL2 CPU ($0.00 cloud spend, 0 RunPod pods) using layer-major streaming
against ``~/armstrong_recovery/models/Qwen3.6-35B-A3B``.

Hard scientific hygiene:
  - Calibration: ONLY ``data/clean_v110/chap_1969.jsonl`` (seed=1969).
  - Selection:   ONLY ``data/clean_v110/h_select.jsonl`` (n=64 fast screen -> n=256 full confirmation).
  - NEVER reads ``h_test.jsonl`` or any Vault partition.
  - Keeps process RSS well under 12 GiB by streaming one decoder layer at a time.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from armstrong.cortex.layer_major_streamer import (
    _load_single_tensor,
    _load_tensors_for_prefix,
    get_process_rss_gib,
)
from armstrong.cortex.ream_meta_expert import slice_non_centroid_gate_rows
from armstrong.cortex.sub8b_merger import (
    _int4_g128_roundtrip,
    compute_exact_layer_reap_saliency,
    compute_q35_sub8b_exact_budget,
    fit_shared_expert_ridge_down_delta,
    merge_layer_step3_repaired,
)
from armstrong.eval_harness import evaluate_heldout_perplexity_and_kl


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _load_s35_module() -> Any:
    spec = importlib.util.spec_from_file_location("armstrong_s35", str(REPO_ROOT / "scripts/35_phase6b_sub8b_gen0.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _build_laminar_counts(total_target: int, ref_counts: Sequence[int]) -> List[int]:
    """Allocates ``total_target`` experts across 40 layers proportionally to the winning 85/38/75 laminar mask."""
    ref_sum = float(sum(ref_counts))
    raw = [max(8.0, float(c) * (float(total_target) / ref_sum)) for c in ref_counts]
    floors = [int(math.floor(v)) for v in raw]
    rem = int(total_target) - sum(floors)
    order = sorted(range(len(raw)), key=lambda i: (raw[i] - floors[i], ref_counts[i]), reverse=True)
    idx = 0
    while rem > 0:
        floors[order[idx % len(order)]] += 1
        rem -= 1
        idx += 1
    while rem < 0:
        cand = order[len(order) - 1 - ((-rem - 1) % len(order))]
        if floors[cand] > 8:
            floors[cand] -= 1
            rem += 1
        else:
            break
    return floors


def _build_uniform_counts(total_target: int, num_layers: int = 40) -> List[int]:
    base = total_target // num_layers
    rem = total_target - base * num_layers
    out = [base] * num_layers
    # Give +1 to early/deep layers symmetrically (prelude/coda first)
    for step in range(rem):
        lid = (step // 2) if (step % 2 == 0) else (num_layers - 1 - step // 2)
        out[lid] += 1
    return out


def _int8_g128_roundtrip_f32(tensor: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    orig_shape = list(tensor.shape)
    orig_numel = int(tensor.numel())
    flat = tensor.detach().float().reshape(-1)
    pad = (group_size - (orig_numel % group_size)) % group_size
    if pad:
        flat = F.pad(flat, (0, pad))
    groups = flat.view(-1, group_size)
    max_abs = groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    scales = (max_abs / 127.0).to(torch.float16).float()
    q = torch.round(groups / scales.clamp_min(1e-8)).clamp(-127.0, 127.0)
    return (q * scales).reshape(-1)[:orig_numel].view(orig_shape)


@torch.no_grad()
def _run_routed_moe_fast(
    h_2d: torch.Tensor,
    gate_w: torch.Tensor,
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    *,
    top_k: int = 8,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact token-grouped top-k SwiGLU MoE block forward pass."""
    num_tokens, hdim = int(h_2d.shape[0]), int(h_2d.shape[1])
    h_f = h_2d.to(dtype=compute_dtype)
    logits = F.linear(h_f, gate_w.to(dtype=compute_dtype))
    probs = F.softmax(logits.float(), dim=-1)
    k_eff = min(int(top_k), int(gate_w.shape[0]))
    tw, ti = torch.topk(probs, k=k_eff, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    out = torch.zeros((num_tokens, hdim), dtype=compute_dtype)
    flat_tok = torch.arange(num_tokens, dtype=torch.long).unsqueeze(1).expand(-1, k_eff).reshape(-1)
    flat_exp = ti.reshape(-1)
    flat_w = tw.reshape(-1)
    inter = int(dn_w.shape[2])

    for e_id in torch.unique(flat_exp).tolist():
        sel = flat_exp == int(e_id)
        t_ids = flat_tok[sel]
        w_e = flat_w[sel].to(dtype=compute_dtype).unsqueeze(1)
        x_e = h_f.index_select(0, t_ids)
        gu = F.linear(x_e, gu_w[int(e_id)].to(dtype=compute_dtype))
        act = F.silu(gu[:, :inter]) * gu[:, inter:]
        y_e = F.linear(act, dn_w[int(e_id)].to(dtype=compute_dtype))
        out.index_add_(0, t_ids, y_e * w_e)
    return out


@torch.no_grad()
def _run_shared_expert(
    h_2d: torch.Tensor,
    sh_gate: torch.Tensor,
    sh_up: torch.Tensor,
    sh_down: torch.Tensor,
    sh_router: torch.Tensor,
    *,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    hf = h_2d.to(dtype=compute_dtype)
    g = F.silu(F.linear(hf, sh_gate.to(dtype=compute_dtype)))
    u = F.linear(hf, sh_up.to(dtype=compute_dtype))
    y = F.linear(g * u, sh_down.to(dtype=compute_dtype))
    sig = torch.sigmoid(F.linear(hf, sh_router.to(dtype=compute_dtype)))
    return y * sig


@torch.no_grad()
def _run_attention_block(
    attn_mod: nn.Module,
    input_ln: nn.Module,
    layer_type: str,
    rotary_emb: Optional[nn.Module],
    h_all: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    batch_chunk: int = 16,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    n_seq, seq_len, _hdim = h_all.shape
    chunks: List[torch.Tensor] = []
    for s0 in range(0, n_seq, max(1, int(batch_chunk))):
        s1 = min(n_seq, s0 + max(1, int(batch_chunk)))
        hb = h_all[s0:s1].to(dtype=compute_dtype)
        bsz = int(hb.shape[0])
        am_b = attention_mask[s0:s1]
        h_norm = input_ln(hb)
        if layer_type == "linear_attention":
            ao = attn_mod(hidden_states=h_norm, attention_mask=am_b)
            if isinstance(ao, tuple):
                ao = ao[0]
        else:
            pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
            pos_emb = rotary_emb(h_norm, pos_ids) if rotary_emb is not None else None
            causal = torch.triu(torch.full((seq_len, seq_len), float("-inf"), dtype=compute_dtype), diagonal=1)
            m4 = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len).clone()
            pad_m = (am_b == 0).unsqueeze(1).unsqueeze(2)
            m4 = m4.masked_fill(pad_m, float("-inf"))
            ao = attn_mod(hidden_states=h_norm, position_embeddings=pos_emb, attention_mask=m4)
            if isinstance(ao, tuple):
                ao = ao[0]
        chunks.append((hb + ao).to(dtype=h_all.dtype))
    return torch.cat(chunks, dim=0)


def default_arm_specs(kept_counts_6092: Sequence[int]) -> List[Dict[str, Any]]:
    """Defines the controlled 4-arm ablation matrix + reference + legacy collapse control."""
    lam_1332 = _build_laminar_counts(1332, kept_counts_6092)
    lam_2048 = _build_laminar_counts(2048, kept_counts_6092)
    lam_3046 = _build_laminar_counts(3046, kept_counts_6092)
    unif_1340 = _build_uniform_counts(1340, 40)
    unif_1160 = _build_uniform_counts(1160, 40)
    lam_1160 = _build_laminar_counts(1160, kept_counts_6092)
    return [
        {
            "name": "ref_6092_laminar_bf16",
            "kind": "ref_6092",
            "desc": "Phase 6A winning 6,092E REAP laminar 85/38/75 mask (BF16)",
            "total_bases": 6092,
            "delta_params": 0,
            "int4_bases": False,
        },
        {
            "name": "b0_legacy_s7_c12_bf16",
            "kind": "legacy_s35",
            "desc": "Reproduced Phase 6B broken merge (7 sing + 12 zero-mean clusters = 760 bases, full 6,092E router)",
            "singletons": 7,
            "clusters": 12,
            "total_bases": 760,
            "delta_params": 0,
            "int4_bases": False,
        },
        {
            "name": "a1_local_1160b_redir_bf16",
            "kind": "a1_all_kept_local",
            "desc": "Arm A1: Layer-local 29 bases/layer (1,160B, 0 cross-layer tying), output-sketch REAM, full 6,092E redirected router",
            "bases_per_layer": 29,
            "sliced_router": False,
            "total_bases": 1160,
            "delta_params": 0,
            "int4_bases": False,
        },
        {
            "name": "a1_tied_mr75_1160b_bf16",
            "kind": "a1_cross_tied",
            "desc": "Arm A1 control: Cross-layer tied MR75 (previous-layer bases reused on interior GDN layers)",
            "bases_per_layer": 29,
            "total_bases": 1160,
            "delta_params": 0,
            "int4_bases": False,
        },
        {
            "name": "a2_local_1160b_sliced_bf16",
            "kind": "a2_sliced_router",
            "desc": "Arm A2: Identical 29 bases/layer to A1, but sliced 29-row centroid router (top-8 of 29)",
            "bases_per_layer": 29,
            "sliced_router": True,
            "total_bases": 1160,
            "delta_params": 0,
            "int4_bases": False,
        },
        {
            "name": "a3a_pure_1160_unif_int4",
            "kind": "pure_singletons",
            "desc": "Arm A3: Zero merging, top 29/layer (1,160) untouched REAP singletons, INT4 g128",
            "per_layer_counts": unif_1160,
            "total_bases": sum(unif_1160),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
        },
        {
            "name": "a3b_pure_1160_lam_int4",
            "kind": "pure_singletons",
            "desc": "Arm A3: Zero merging, laminar 1,160 untouched REAP singletons, INT4 g128",
            "per_layer_counts": lam_1160,
            "total_bases": sum(lam_1160),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
        },
        {
            "name": "a3c_pure_1340_unif_int4",
            "kind": "pure_singletons",
            "desc": "Arm A3: Zero merging, top 33-34/layer (1,340) untouched REAP singletons, INT4 g128 (<8.0B, <=5.5GB)",
            "per_layer_counts": unif_1340,
            "total_bases": sum(unif_1340),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
        },
        {
            "name": "a3d_pure_1332_lam_int4",
            "kind": "pure_singletons",
            "desc": "Arm A3: Zero merging, laminar 1,332 untouched REAP singletons, INT4 g128 (<8.0B, <=5.5GB)",
            "per_layer_counts": lam_1332,
            "total_bases": sum(lam_1332),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
        },
        {
            "name": "a3e_pure_1332_lam_shridge_int4",
            "kind": "pure_singletons",
            "desc": "Arm A3+Ridge: Laminar 1,332 untouched INT4 singletons + layer-cascaded FP64 shared_expert ridge healing (0 extra params)",
            "per_layer_counts": lam_1332,
            "total_bases": sum(lam_1332),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": True,
        },
        {
            "name": "a4a_sing19_t2to1_1120b_int4",
            "kind": "singleton_tail_merge",
            "desc": "Arm A4: Top 19 hubs untouched + next 18 merged 2:1 into 9 bases (1,120B, 1,480E logical), INT4 g128",
            "singletons": 19,
            "tail_keep": 18,
            "tail_clusters": 9,
            "max_cluster_size": 2,
            "eora_rank": 0,
            "total_bases": 1120,
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
        },
        {
            "name": "a4b_sing19_t2to1_shridge_int4",
            "kind": "singleton_tail_merge",
            "desc": "Arm A4+Ridge: Top 19 hubs + 18->9 (2:1) tail merge (1,120B) + cascaded shared_expert ridge healing, INT4 g128",
            "singletons": 19,
            "tail_keep": 18,
            "tail_clusters": 9,
            "max_cluster_size": 2,
            "eora_rank": 0,
            "total_bases": 1120,
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": True,
        },
        {
            "name": "a4c_sing19_t2to1_eora8_int4",
            "kind": "singleton_tail_merge",
            "desc": "Arm A4+EoRA: Top 19 hubs + 18->9 (2:1) tail merge (1,120B) + activation-aware rank-8 BF16 EoRA (gu+dn) + INT4 g128",
            "singletons": 19,
            "tail_keep": 18,
            "tail_clusters": 9,
            "max_cluster_size": 2,
            "eora_rank": 8,
            "total_bases": 1120,
            "delta_params": 1480 * 8 * (2048 + 1024 + 2048 + 512),
            "int4_bases": True,
            "shared_ridge": True,
        },
        {
            "name": "a4d_sing20_alltail_1200b_int4",
            "kind": "singleton_all_tail",
            "desc": "Arm A4-AllTail: Top 20 hubs + ALL remaining kept experts clustered into 10 bases (1,200B, full 6,092E router), INT4 g128",
            "singletons": 20,
            "tail_clusters": 10,
            "eora_rank": 0,
            "total_bases": 1200,
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
        },
        {
            "name": "a4e_sing19_t3to1_1120b_shridge_int4",
            "kind": "singleton_tail_merge",
            "desc": "Arm A4-3:1: Top 19 hubs + next 27 merged 3:1 into 9 bases (1,120B, 1,840E logical) + cascaded shared_expert ridge, INT4 g128",
            "singletons": 19,
            "tail_keep": 27,
            "tail_clusters": 9,
            "max_cluster_size": 3,
            "eora_rank": 0,
            "total_bases": 1120,
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": True,
        },
        {
            "name": "a3f_pure_1332_lam_bf16",
            "kind": "pure_singletons",
            "desc": "Diagnostic: Laminar 1,332 untouched REAP singletons in BF16 (isolates pruning loss vs INT4 quant loss)",
            "per_layer_counts": lam_1332,
            "total_bases": sum(lam_1332),
            "delta_params": 0,
            "int4_bases": False,
            "shared_ridge": False,
        },
        {
            "name": "a3g_pure_1332_lam_int4_k4",
            "kind": "pure_singletons",
            "desc": "Diagnostic: Laminar 1,332 untouched INT4 singletons with top_k=4 (0 extra bytes)",
            "per_layer_counts": lam_1332,
            "total_bases": sum(lam_1332),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
            "top_k_override": 4,
        },
        {
            "name": "a3h_pure_1332_lam_int4_k6",
            "kind": "pure_singletons",
            "desc": "Diagnostic: Laminar 1,332 untouched INT4 singletons with top_k=6 (0 extra bytes)",
            "per_layer_counts": lam_1332,
            "total_bases": sum(lam_1332),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
            "top_k_override": 6,
        },
        {
            "name": "a3i_pure_1332_lam_shridge_l1e2",
            "kind": "pure_singletons",
            "desc": "Diagnostic: Laminar 1,332 INT4 + stronger cascaded shared_expert ridge (lam=5e-3, tr=0.6)",
            "per_layer_counts": lam_1332,
            "total_bases": sum(lam_1332),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": True,
            "ridge_lambda": 5e-3,
            "trust_region_ratio": 0.60,
        },
        {
            "name": "pareto_2048_lam_int4",
            "kind": "pure_singletons",
            "desc": "Pareto curve: Laminar 2,048 untouched REAP singletons, INT4 g128 (~10.19B params, ~6.58 GB)",
            "per_layer_counts": lam_2048,
            "total_bases": sum(lam_2048),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
        },
        {
            "name": "pareto_3046_lam_int4",
            "kind": "pure_singletons",
            "desc": "Pareto curve: Laminar 3,046 untouched REAP singletons, INT4 g128 (~13.33B params, ~8.20 GB)",
            "per_layer_counts": lam_3046,
            "total_bases": sum(lam_3046),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
        },
        {
            "name": "pareto_4500_lam_int4",
            "kind": "pure_singletons",
            "desc": "Pareto curve: Laminar 4,500 untouched REAP singletons, INT4 g128 (~17.91B params, ~10.56 GB)",
            "per_layer_counts": _build_laminar_counts(4500, kept_counts_6092),
            "total_bases": 4500,
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
        },
        {
            "name": "pareto_6092_lam_int4",
            "kind": "pure_singletons",
            "desc": "Pareto curve: Full Phase 6A winner 6,092E quantized to INT4 g128 (isolates pure INT4 quant gap)",
            "per_layer_counts": list(kept_counts_6092),
            "total_bases": sum(kept_counts_6092),
            "delta_params": 0,
            "int4_bases": True,
            "shared_ridge": False,
        },
    ]


@torch.no_grad()
def run_ablation(args: argparse.Namespace) -> Dict[str, Any]:
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeAttention,
        Qwen3_5MoeGatedDeltaNet,
        Qwen3_5MoeRMSNorm,
        Qwen3_5MoeTextRotaryEmbedding,
    )

    t_start = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parent_dir = Path(args.model_dir)

    # Hard split guard: NEVER read h_test or vault!
    chap_path = REPO_ROOT / "data/clean_v110/chap_1969.jsonl"
    h_select_path = REPO_ROOT / "data/clean_v110/h_select.jsonl"
    lock_path = REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    mask_doc = json.loads((REPO_ROOT / lock["winning_mask_path"]).read_text(encoding="utf-8"))
    kept_map: Dict[int, List[int]] = {int(k): list(v["active_experts"]) for k, v in mask_doc["layers"].items()}
    kept_counts = [len(kept_map[l]) for l in range(40)]

    all_specs = default_arm_specs(kept_counts)
    if args.arms:
        want = {x.strip() for x in str(args.arms).split(",") if x.strip()}
        arm_specs = [s for s in all_specs if s["name"] in want]
        if not arm_specs:
            raise ValueError(f"No arm specs matched --arms={args.arms!r}")
    else:
        arm_specs = all_specs

    cfg = AutoConfig.from_pretrained(str(parent_dir), trust_remote_code=True)
    text_cfg = cfg.text_config
    tok = AutoTokenizer.from_pretrained(str(parent_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "right"

    idx_data = json.loads((parent_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx_data["weight_map"]

    # Tokenize strictly disjoint calibration (seed=1969) & H_select slices
    chap_rows = _read_jsonl(chap_path)
    stride_c = max(1, len(chap_rows) // int(args.chap_n))
    chap_texts = [str(r.get("text") or r.get("prompt") or "") for r in chap_rows[::stride_c][: int(args.chap_n)]]
    hsel_rows = _read_jsonl(h_select_path)[: int(args.hselect_n)]
    hsel_texts = [str(r.get("text") or r.get("prompt") or "") for r in hsel_rows]

    enc_c = tok(chap_texts, return_tensors="pt", padding=True, truncation=True, max_length=int(args.chap_seq_len))
    enc_h = tok(hsel_texts, return_tensors="pt", padding=True, truncation=True, max_length=int(args.seq_len))
    c_ids, c_am = enc_c["input_ids"].long(), enc_c["attention_mask"].long()
    h_ids, h_am = enc_h["input_ids"].long(), enc_h["attention_mask"].long()
    print(
        f"[v111a] Start ablation: arms={len(arm_specs)} chap_n={len(chap_texts)} (L={c_ids.shape[1]}) "
        f"h_select_n={len(hsel_texts)} (L={h_ids.shape[1]}) threads={torch.get_num_threads()} dtype={args.compute_dtype}",
        flush=True,
    )

    compute_dtype = torch.bfloat16 if args.compute_dtype == "bfloat16" else torch.float32
    storage_dtype = torch.bfloat16
    s35_mod = _load_s35_module() if any(s["kind"] == "legacy_s35" for s in arm_specs) else None

    # Embed once
    embed_w = _load_single_tensor(parent_dir, weight_map, "model.language_model.embed_tokens.weight", dtype=storage_dtype)
    if args.quantize_non_routed:
        _, _, embed_w = _int4_g128_roundtrip(embed_w.float(), group_size=128)
        embed_w = embed_w.to(storage_dtype)
    base_c = F.embedding(c_ids, embed_w)
    base_h = F.embedding(h_ids, embed_w)
    del embed_w
    gc.collect()

    # Keep reference hidden states + per-arm cascaded hidden states (BF16 = tiny RAM!)
    arm_h_chap: Dict[str, torch.Tensor] = {s["name"]: base_c.clone() for s in arm_specs}
    arm_h_hsel: Dict[str, torch.Tensor] = {s["name"]: base_h.clone() for s in arm_specs}
    del base_c, base_h

    # Remember previous layer's bases for cross-layer tying control arm
    prev_tied_bases: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    peak_rss = get_process_rss_gib()
    n_layers = int(args.max_layers) if args.max_layers is not None else int(text_cfg.num_hidden_layers)
    top_k = int(text_cfg.num_experts_per_tok)
    ridge_telemetry: Dict[str, List[Dict[str, Any]]] = {s["name"]: [] for s in arm_specs if s.get("shared_ridge")}
    arm_budget_check: Dict[str, Dict[str, Any]] = {
        s["name"]: compute_q35_sub8b_exact_budget(
            total_bases=int(s["total_bases"]),
            bf16_delta_params=int(s.get("delta_params", 0)),
            lm_head_bits=int(args.lm_head_bits),
        )
        for s in arm_specs
    }

    for l_idx in range(n_layers):
        t_l = time.perf_counter()
        prefix = f"model.language_model.layers.{l_idx}."
        lt = _load_tensors_for_prefix(parent_dir, weight_map, prefix, strip_prefix=prefix)
        ltype = text_cfg.layer_types[l_idx]

        input_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        input_ln.weight.copy_(lt["input_layernorm.weight"])
        input_ln.to(dtype=compute_dtype)
        post_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        post_ln.weight.copy_(lt["post_attention_layernorm.weight"])
        post_ln.to(dtype=compute_dtype)

        rotary_emb: Optional[nn.Module] = None
        if ltype == "linear_attention":
            attn_mod: nn.Module = Qwen3_5MoeGatedDeltaNet(text_cfg, layer_idx=l_idx)
            attn_sd = {k[len("linear_attn.") :]: v for k, v in lt.items() if k.startswith("linear_attn.")}
            if args.quantize_non_routed:
                attn_sd = {k: (_int8_g128_roundtrip_f32(v).to(v.dtype) if (k.endswith(".weight") and v.ndim == 2 and "norm" not in k) else v) for k, v in attn_sd.items()}
            attn_mod.load_state_dict(attn_sd, strict=True)
            attn_mod.to(dtype=compute_dtype).eval()
        else:
            attn_mod = Qwen3_5MoeAttention(text_cfg, layer_idx=l_idx)
            attn_sd = {k[len("self_attn.") :]: v for k, v in lt.items() if k.startswith("self_attn.")}
            if args.quantize_non_routed:
                attn_sd = {k: (_int8_g128_roundtrip_f32(v).to(v.dtype) if (k.endswith(".weight") and v.ndim == 2 and "norm" not in k) else v) for k, v in attn_sd.items()}
            attn_mod.load_state_dict(attn_sd, strict=True)
            attn_mod.to(dtype=compute_dtype).eval()
            rotary_emb = Qwen3_5MoeTextRotaryEmbedding(config=text_cfg)

        kept_ids = kept_map[l_idx]
        idx_k = torch.tensor(kept_ids, dtype=torch.long)
        gate_k = lt["mlp.gate.weight"].index_select(0, idx_k).float()
        gu_k = lt["mlp.experts.gate_up_proj"].index_select(0, idx_k).to(dtype=compute_dtype)
        dn_k = lt["mlp.experts.down_proj"].index_select(0, idx_k).to(dtype=compute_dtype)
        sh_gate = lt["mlp.shared_expert.gate_proj.weight"].float()
        sh_up = lt["mlp.shared_expert.up_proj.weight"].float()
        sh_down = lt["mlp.shared_expert.down_proj.weight"].float()
        sh_router = lt["mlp.shared_expert_gate.weight"].float()
        if args.quantize_non_routed:
            sh_gate = _int8_g128_roundtrip_f32(sh_gate)
            sh_up = _int8_g128_roundtrip_f32(sh_up)
            sh_down = _int8_g128_roundtrip_f32(sh_down)

        # Cache per-arm reference CHAP saliency computed strictly on ref_6092 (or first arm)
        ref_arm_name = "ref_6092_laminar_bf16" if "ref_6092_laminar_bf16" in arm_h_chap else arm_specs[0]["name"]
        ref_mid_c = _run_attention_block(
            attn_mod, input_ln, ltype, rotary_emb, arm_h_chap[ref_arm_name], c_am,
            batch_chunk=int(args.batch_chunk), compute_dtype=compute_dtype,
        )
        ref_mlp_in_c = post_ln(ref_mid_c).reshape(-1, int(text_cfg.hidden_size))
        ref_valid_c = c_am.reshape(-1).bool()
        ref_x_c = ref_mlp_in_c[ref_valid_c].float()
        # Subsample up to 2,048 valid calibration tokens for fast exact REAP / clustering / Gram
        if ref_x_c.shape[0] > 2048:
            st = max(1, int(ref_x_c.shape[0]) // 2048)
            ref_x_sub = ref_x_c[::st][:2048]
        else:
            ref_x_sub = ref_x_c
        reap_sal_ref = compute_exact_layer_reap_saliency(ref_x_sub, gate_k, gu_k, dn_k, top_k=top_k)
        gram_ref = (ref_x_sub.T @ ref_x_sub) / float(max(1, int(ref_x_sub.shape[0])))

        # Cache shared A1 clusters and A4 19+18->9 clusters to avoid duplicate alignment work
        cached_a1_merge: Optional[Dict[str, Any]] = None
        cached_tail_merges: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}

        def _get_a1_merge(bases_p_l: int) -> Dict[str, Any]:
            nonlocal cached_a1_merge
            if cached_a1_merge is None:
                cached_a1_merge = merge_layer_step3_repaired(
                    gu_k, dn_k, reap_sal_ref, x_in=ref_x_sub, gram_in=gram_ref,
                    num_singletons=0, tail_keep=len(kept_ids), tail_clusters=bases_p_l,
                    eora_rank=0, quantize_bases_int4=False,
                )
            return cached_a1_merge

        # Cache reference MoE output on valid calibration tokens ONLY if any arm uses shared_ridge
        any_ridge = any(bool(s.get("shared_ridge")) for s in arm_specs)
        ref_routed_sub: Optional[torch.Tensor] = None
        if any_ridge:
            ref_routed_sub = _run_routed_moe_fast(
                ref_x_sub, gate_k, gu_k, dn_k, top_k=top_k, compute_dtype=compute_dtype
            ).float()

        # Process each arm through layer l_idx
        for spec in arm_specs:
            t_arm = time.perf_counter()
            aname = spec["name"]
            kind = spec["kind"]
            if aname == ref_arm_name:
                mid_c = ref_mid_c
            else:
                mid_c = _run_attention_block(
                    attn_mod, input_ln, ltype, rotary_emb, arm_h_chap[aname], c_am,
                    batch_chunk=int(args.batch_chunk), compute_dtype=compute_dtype,
                )
            mid_h = _run_attention_block(
                attn_mod, input_ln, ltype, rotary_emb, arm_h_hsel[aname], h_am,
                batch_chunk=int(args.batch_chunk), compute_dtype=compute_dtype,
            )
            mlp_in_c = post_ln(mid_c).reshape(-1, int(text_cfg.hidden_size))
            mlp_in_h = post_ln(mid_h).reshape(-1, int(text_cfg.hidden_size))

            # Construct arm's effective (gate_eff, gu_eff, dn_eff) on layer l_idx
            sh_down_eff = sh_down
            if kind == "ref_6092":
                gate_eff, gu_eff, dn_eff = gate_k, gu_k, dn_k
            elif kind == "legacy_s35":
                assert s35_mod is not None
                leg = s35_mod.merge_layer_ream_submoe_eora(
                    gu_k, dn_k, reap_sal_ref, gram_ref,
                    num_singletons=int(spec["singletons"]), num_clusters=int(spec["clusters"]),
                    eora_rank=0, device=torch.device("cpu"),
                )
                gate_eff = gate_k
                gu_eff = leg["gu_step3"].to(dtype=compute_dtype)
                dn_eff = leg["dn_step3"].to(dtype=compute_dtype)
            elif kind == "a1_all_kept_local":
                m1 = _get_a1_merge(int(spec["bases_per_layer"]))
                gate_eff = gate_k
                gu_eff = m1["gu_step3_merged_bf16"].to(dtype=compute_dtype)
                dn_eff = m1["dn_step3_merged_bf16"].to(dtype=compute_dtype)
            elif kind == "a1_cross_tied":
                bpl = int(spec["bases_per_layer"])
                m1 = _get_a1_merge(bpl)
                is_interior_gdn = (2 <= l_idx <= 37) and ((l_idx + 1) % 4 != 0)
                if is_interior_gdn and (aname in prev_tied_bases):
                    prev_gu, prev_dn = prev_tied_bases[aname]
                    e2c = m1["expert_to_cluster"].clamp(max=prev_gu.shape[0] - 1)
                    gu_eff = prev_gu[e2c].to(dtype=compute_dtype)
                    dn_eff = prev_dn[e2c].to(dtype=compute_dtype)
                else:
                    gu_eff = m1["gu_step3_merged_bf16"].to(dtype=compute_dtype)
                    dn_eff = m1["dn_step3_merged_bf16"].to(dtype=compute_dtype)
                    if is_interior_gdn:
                        prev_tied_bases[aname] = (m1["gu_bases_bf16"].clone(), m1["dn_bases_bf16"].clone())
                gate_eff = gate_k
            elif kind == "a2_sliced_router":
                m1 = _get_a1_merge(int(spec["bases_per_layer"]))
                # Reconstruct cluster lists & highest-REAP centroid row per cluster
                clusters_l: List[List[int]] = m1["tail_clusters_members"]
                centroids_l = [cl[0] for cl in clusters_l]
                w_sliced, _ = slice_non_centroid_gate_rows(gate_k, clusters_l, centroids_l, hidden_states=ref_x_sub)
                gate_eff = w_sliced
                gu_eff = m1["gu_bases_bf16"].to(dtype=compute_dtype)
                dn_eff = m1["dn_bases_bf16"].to(dtype=compute_dtype)
            elif kind == "pure_singletons":
                k_keep = min(int(spec["per_layer_counts"][l_idx]), len(kept_ids))
                top_eids = sorted(torch.argsort(reap_sal_ref, descending=True)[:k_keep].tolist())
                idx_s = torch.tensor(top_eids, dtype=torch.long)
                gate_eff = gate_k.index_select(0, idx_s)
                gu_sel = gu_k.index_select(0, idx_s)
                dn_sel = dn_k.index_select(0, idx_s)
                if spec.get("int4_bases"):
                    _, _, gu_d = _int4_g128_roundtrip(gu_sel.float(), group_size=128)
                    _, _, dn_d = _int4_g128_roundtrip(dn_sel.float(), group_size=128)
                    gu_eff = gu_d.to(dtype=compute_dtype)
                    dn_eff = dn_d.to(dtype=compute_dtype)
                else:
                    gu_eff, dn_eff = gu_sel, dn_sel
            elif kind == "singleton_tail_merge":
                m_key = (
                    int(spec["singletons"]),
                    int(spec["tail_keep"]),
                    int(spec["tail_clusters"]),
                    int(spec.get("eora_rank", 0)),
                )
                if m_key not in cached_tail_merges:
                    cached_tail_merges[m_key] = merge_layer_step3_repaired(
                        gu_k, dn_k, reap_sal_ref, x_in=ref_x_sub, gram_in=gram_ref,
                        num_singletons=m_key[0],
                        tail_keep=m_key[1],
                        tail_clusters=m_key[2],
                        eora_rank=m_key[3],
                        quantize_bases_int4=bool(spec.get("int4_bases", True)),
                        max_tail_cluster_size=spec.get("max_cluster_size"),
                    )
                rep = cached_tail_merges[m_key]
                idx_sub = torch.tensor(rep["kept_expert_ids"], dtype=torch.long)
                gate_eff = gate_k.index_select(0, idx_sub)
                if int(spec.get("eora_rank", 0)) > 0:
                    gu_eff = rep["gu_step5_with_deltas"].to(dtype=compute_dtype)
                    dn_eff = rep["dn_step5_with_deltas"].to(dtype=compute_dtype)
                elif spec.get("int4_bases"):
                    gu_eff = rep["gu_step4_int4_no_deltas"].to(dtype=compute_dtype)
                    dn_eff = rep["dn_step4_int4_no_deltas"].to(dtype=compute_dtype)
                else:
                    gu_eff = rep["gu_step3_merged_bf16"].to(dtype=compute_dtype)
                    dn_eff = rep["dn_step3_merged_bf16"].to(dtype=compute_dtype)
            elif kind == "singleton_all_tail":
                rep = merge_layer_step3_repaired(
                    gu_k, dn_k, reap_sal_ref, x_in=ref_x_sub, gram_in=gram_ref,
                    num_singletons=int(spec["singletons"]),
                    tail_keep=len(kept_ids) - int(spec["singletons"]),
                    tail_clusters=int(spec["tail_clusters"]),
                    eora_rank=int(spec.get("eora_rank", 0)),
                    quantize_bases_int4=bool(spec.get("int4_bases", True)),
                )
                idx_sub = torch.tensor(rep["kept_expert_ids"], dtype=torch.long)
                gate_eff = gate_k.index_select(0, idx_sub)
                gu_eff = (rep["gu_step4_int4_no_deltas"] if spec.get("int4_bases") else rep["gu_step3_merged_bf16"]).to(dtype=compute_dtype)
                dn_eff = (rep["dn_step4_int4_no_deltas"] if spec.get("int4_bases") else rep["dn_step3_merged_bf16"]).to(dtype=compute_dtype)
            else:
                raise ValueError(f"Unknown arm kind: {kind}")

            arm_top_k = int(spec.get("top_k_override", top_k))
            # Optional layer-cascaded closed-form FP64 shared_expert ridge healing (0 added params!)
            if spec.get("shared_ridge") and ref_routed_sub is not None:
                arm_xc_valid = mlp_in_c[ref_valid_c].float()
                arm_xc_sub = arm_xc_valid[:: max(1, int(arm_xc_valid.shape[0]) // 2048)][:2048] if arm_xc_valid.shape[0] > 2048 else arm_xc_valid
                arm_routed_sub = _run_routed_moe_fast(
                    arm_xc_sub, gate_eff, gu_eff, dn_eff, top_k=arm_top_k, compute_dtype=compute_dtype
                ).float()
                n_cmp = min(int(ref_routed_sub.shape[0]), int(arm_routed_sub.shape[0]))
                target_res = ref_routed_sub[:n_cmp] - arm_routed_sub[:n_cmp]
                delta_dn, r_info = fit_shared_expert_ridge_down_delta(
                    x_in=arm_xc_sub[:n_cmp],
                    residual_target=target_res,
                    shared_gate_w=sh_gate,
                    shared_up_w=sh_up,
                    shared_down_w=sh_down,
                    shared_expert_gate_w=sh_router,
                    ridge_lambda=float(spec.get("ridge_lambda", 2e-2)),
                    trust_region_ratio=float(spec.get("trust_region_ratio", 0.35)),
                )
                sh_down_eff = sh_down + delta_dn
                ridge_telemetry[aname].append({"layer": l_idx, **r_info})

            # Advance CHAP and H_select hidden states
            rc = _run_routed_moe_fast(mlp_in_c, gate_eff, gu_eff, dn_eff, top_k=arm_top_k, compute_dtype=compute_dtype)
            sc = _run_shared_expert(mlp_in_c, sh_gate, sh_up, sh_down_eff, sh_router, compute_dtype=compute_dtype)
            arm_h_chap[aname] = (mid_c + (rc + sc).view(mid_c.shape)).to(dtype=storage_dtype)

            rh = _run_routed_moe_fast(mlp_in_h, gate_eff, gu_eff, dn_eff, top_k=arm_top_k, compute_dtype=compute_dtype)
            sh = _run_shared_expert(mlp_in_h, sh_gate, sh_up, sh_down_eff, sh_router, compute_dtype=compute_dtype)
            arm_h_hsel[aname] = (mid_h + (rh + sh).view(mid_h.shape)).to(dtype=storage_dtype)
            if l_idx == 0 or args.verbose_arms:
                print(f"  [L{l_idx}] {aname:34s} {time.perf_counter()-t_arm:.2f}s rss={get_process_rss_gib():.2f}G", flush=True)

        peak_rss = max(peak_rss, get_process_rss_gib())
        dt_l = time.perf_counter() - t_l
        if l_idx in (0, 1, 4, 9, 14, 19, 24, 29, 34, n_layers - 1):
            print(f"[v111a] layer {l_idx+1:2d}/{n_layers} ({ltype[:4]}) elapsed={dt_l:.2f}s rss={peak_rss:.2f} GiB", flush=True)
        del lt, attn_mod, input_ln, post_ln, rotary_emb, gate_k, gu_k, dn_k, cached_a1_merge
        cached_tail_merges.clear()
        gc.collect()

    # Final norm + chunked FP32 lm_head PPL/KL strictly on H_select
    final_norm_w = _load_single_tensor(parent_dir, weight_map, "model.language_model.norm.weight", dtype=torch.float32)
    final_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    final_ln.weight.copy_(final_norm_w)
    del final_norm_w, arm_h_chap
    gc.collect()

    lm_head_w = _load_single_tensor(parent_dir, weight_map, "lm_head.weight", dtype=torch.float32)
    if args.quantize_non_routed:
        if int(args.lm_head_bits) == 4:
            _, _, lm_head_w = _int4_g128_roundtrip(lm_head_w, group_size=128)
        else:
            lm_head_w = _int8_g128_roundtrip_f32(lm_head_w, group_size=128)

    normed_h: Dict[str, torch.Tensor] = {n: final_ln(t.float()) for n, t in arm_h_hsel.items()}
    del arm_h_hsel, final_ln
    gc.collect()

    ref_key = "ref_6092_laminar_bf16" if "ref_6092_laminar_bf16" in normed_h else None
    parent_h_ref = normed_h.get(ref_key) if ref_key else None
    results: Dict[str, Any] = {}
    for spec in arm_specs:
        aname = spec["name"]
        m = evaluate_heldout_perplexity_and_kl(
            hidden_states=normed_h[aname],
            lm_head_weight=lm_head_w,
            input_ids=h_ids,
            parent_hidden_states=parent_h_ref if (parent_h_ref is not None and aname != ref_key) else None,
            parent_lm_head_weight=lm_head_w,
            attention_mask=h_am,
            chunk_tokens=64,
        )
        results[aname] = {
            "desc": spec["desc"],
            "mean_nll": m["mean_nll"],
            "perplexity": m["perplexity"],
            "mean_kl_vs_ref6092": m["mean_kl_vs_parent"],
            "num_sequences": m["num_sequences"],
            "num_tokens": m["num_tokens"],
            "budget_40l": arm_budget_check[aname],
            "mean_shared_ridge_mse_red_pct": (
                round(sum(x["mse_reduction_pct"] for x in ridge_telemetry[aname]) / max(len(ridge_telemetry[aname]), 1), 3)
                if aname in ridge_telemetry and ridge_telemetry[aname]
                else None
            ),
            "per_sequence_nll": m["per_sequence_nll"],
        }
        print(
            f"[v111a] RESULT {aname:36s} PPL={m['perplexity']:8.4f} "
            f"KL={str(m['mean_kl_vs_parent']):>8s} "
            f"params={arm_budget_check[aname]['total_logical_params_b']:.3f}B "
            f"dir={arm_budget_check[aname]['total_dir_est_gb_decimal']:.3f}GB "
            f"fits={arm_budget_check[aname]['fits_physical_budget']}",
            flush=True,
        )

    del lm_head_w, normed_h
    gc.collect()

    # Write per-sequence NLL JSONL + compact summary JSON + Markdown table
    tag = str(args.run_tag)
    per_seq_path = out_dir / f"h_select_{tag}_per_sequence_nll.jsonl"
    with per_seq_path.open("w", encoding="utf-8") as fh:
        for i in range(len(hsel_rows)):
            rec = {"seq_idx": i, "item_id": hsel_rows[i].get("orig_id", f"hs_{i}"), "domain": hsel_rows[i].get("domain", "")}
            for aname, res_d in results.items():
                rec[f"nll_{aname}"] = res_d["per_sequence_nll"][i]
            fh.write(json.dumps(rec) + "\n")

    compact_results = {k: {fk: fv for fk, fv in v.items() if fk != "per_sequence_nll"} for k, v in results.items()}
    sub8b_eligible = [
        (k, v["perplexity"])
        for k, v in compact_results.items()
        if v["budget_40l"]["fits_physical_budget"]
    ]
    best_sub8b = min(sub8b_eligible, key=lambda kv: kv[1]) if sub8b_eligible else None

    summary = {
        "schema": "armstrong_v111a_step3_ablation_v1",
        "timestamp_utc": _utc_now(),
        "run_tag": tag,
        "evidence_class": "real_weights_cpu",
        "selection_split": "h_select",
        "h_test_touched": False,
        "vault_v2b_touched": False,
        "calibration_split": "chap_1969",
        "num_layers_streamed": n_layers,
        "chap_n": len(chap_texts),
        "chap_seq_len": int(c_ids.shape[1]),
        "sample_size_n": len(hsel_texts),
        "token_cap": int(h_ids.shape[1]),
        "actual_param_count": 35_952_000_000,
        "compute_dtype": str(args.compute_dtype),
        "quantize_non_routed": bool(args.quantize_non_routed),
        "lm_head_bits": int(args.lm_head_bits),
        "best_sub8b_arm": best_sub8b[0] if best_sub8b else None,
        "best_sub8b_hselect_ppl": best_sub8b[1] if best_sub8b else None,
        "passes_18p50_gate": bool(best_sub8b is not None and best_sub8b[1] <= 18.50),
        "peak_rss_gib": round(peak_rss, 4),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "arms": compact_results,
    }
    (out_dir / f"ablation_{tag}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# v1.1.1a Step-3 Merge Repair Ablation (`{tag}`)",
        "",
        f"- **Split:** `H_select` (`n={len(hsel_texts)}`, `L={int(h_ids.shape[1])}`) — `H_test` & `VAULT_V2-B` **UNTOUCHED**",
        f"- **Calibration:** `CHAP (1969)` (`n={len(chap_texts)}`, `L={int(c_ids.shape[1])}`)",
        f"- **Runtime:** `{summary['elapsed_sec']}s` | **Peak RSS:** `{summary['peak_rss_gib']} GiB` | **Dtype:** `{args.compute_dtype}` | **Non-routed quant:** `{bool(args.quantize_non_routed)}`",
        f"- **Best `<8.0B` / `<=5.50 GB` arm:** `{summary['best_sub8b_arm']}` (`PPL={summary['best_sub8b_hselect_ppl']}`, `<=18.50`: `{summary['passes_18p50_gate']}`)",
        "",
        "| Arm | `H_select` PPL | NLL | KL vs `ref_6092` | 40L Params (B) | Dir Est (GB) | Fits `<8B / 5.5GB` | Ridge MSE Red % |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for aname, v in sorted(compact_results.items(), key=lambda kv: kv[1]["perplexity"]):
        b = v["budget_40l"]
        md_lines.append(
            f"| `{aname}` | `{v['perplexity']:.4f}` | `{v['mean_nll']:.4f}` | "
            f"`{v['mean_kl_vs_ref6092'] if v['mean_kl_vs_ref6092'] is not None else '—'}` | "
            f"`{b['total_logical_params_b']:.3f}` | `{b['total_dir_est_gb_decimal']:.3f}` | "
            f"`{b['fits_physical_budget']}` | `{v['mean_shared_ridge_mse_red_pct'] if v['mean_shared_ridge_mse_red_pct'] is not None else '—'}` |"
        )
    (out_dir / f"ablation_{tag}_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(Path.home() / "armstrong_recovery/models/Qwen3.6-35B-A3B"))
    ap.add_argument("--output-dir", default=str(REPO_ROOT / "artifacts/v111a_step3_repair"))
    ap.add_argument("--run-tag", default="screen_n64")
    ap.add_argument("--arms", default="")
    ap.add_argument("--chap-n", type=int, default=64)
    ap.add_argument("--chap-seq-len", type=int, default=128)
    ap.add_argument("--hselect-n", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-chunk", type=int, default=16)
    ap.add_argument("--num-threads", type=int, default=16)
    ap.add_argument("--compute-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--quantize-non-routed", action="store_true")
    ap.add_argument("--lm-head-bits", type=int, default=8)
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--verbose-arms", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_ablation(parse_args())
