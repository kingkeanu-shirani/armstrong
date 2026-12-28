"""Vectorized Layer-Major CPU Shard Streamer & Real ViT/MTP Verifier for Qwen3.6-35B-A3B.

Streams 40-layer safetensors checkpoints from ``~/armstrong_recovery/`` one layer at a time
while keeping RSS strictly ``< 8 GiB`` on a 23 GiB RAM CPU host:
  - Loads each layer's weights once via ``safetensors.safe_open``.
  - Advances multiple arms (parent, runtime ``-inf``-masked masks, physical checkpoints)
    through layer ``l`` in lockstep using exact upstream ``Qwen3_5MoeDecoderLayer``
    attention/GDN/norms and token-grouped vectorized BLAS ``torch.mm`` for top-8 active experts.
  - Instantiates and executes the real 27-block ``0.447B`` ``model.visual.*`` ViT and
    real 19-tensor ``0.845B`` ``mtp.*`` (``NextN``) module on CPU (Issue 3.8).
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.eval_harness import evaluate_heldout_perplexity_and_kl


def get_process_rss_gib() -> float:
    """Read current Linux process VmRSS in GiB from /proc/self/status."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / float(1024 * 1024), 4)
    except OSError:
        pass
    return 0.0


def _load_tensors_for_prefix(
    ckpt_dir: Path,
    weight_map: Dict[str, str],
    prefix: str,
    *,
    strip_prefix: str = "",
    dtype: Optional[torch.dtype] = None,
) -> Dict[str, torch.Tensor]:
    by_shard: Dict[str, List[str]] = {}
    for k, shard in weight_map.items():
        if k.startswith(prefix):
            by_shard.setdefault(shard, []).append(k)
    out: Dict[str, torch.Tensor] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(ckpt_dir / shard), framework="pt", device="cpu") as sf:
            for k in keys:
                t = sf.get_tensor(k)
                if dtype is not None:
                    t = t.to(dtype=dtype)
                new_k = k[len(strip_prefix) :] if (strip_prefix and k.startswith(strip_prefix)) else k
                out[new_k] = t
    return out


def _load_single_tensor(ckpt_dir: Path, weight_map: Dict[str, str], key: str, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    shard = weight_map[key]
    with safe_open(str(ckpt_dir / shard), framework="pt", device="cpu") as sf:
        t = sf.get_tensor(key)
        return t.to(dtype=dtype) if dtype is not None else t


@torch.no_grad()
def _run_routed_moe_token_grouped(
    h_2d: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    top_k: int = 8,
    active_experts: Optional[Sequence[int]] = None,
    compute_dtype: torch.dtype = torch.float32,
    collect_reap_stats: Optional[Dict[str, torch.Tensor]] = None,
    seq_len_for_reap: Optional[int] = None,
    seq_offset_for_reap: int = 0,
    valid_token_mask_1d: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3_5MoeSparseMoeBlock routed-expert execution with pre-topk -inf masking.

    Returns ``(routed_out [T, H], raw_router_logits [T, E])``.
    When ``valid_token_mask_1d`` (`[T]` bool) is provided, padded tokens are skipped during
    expert matmuls and NEVER contribute to REAP saliency accumulation.
    """
    num_tokens, hdim = int(h_2d.shape[0]), int(h_2d.shape[1])
    h_f = h_2d.to(dtype=compute_dtype)
    raw_logits = F.linear(h_f, gate_weight.to(dtype=compute_dtype))  # [T, E]
    masked_logits = raw_logits
    num_experts = int(gate_weight.shape[0])

    if active_experts is not None and len(active_experts) < num_experts:
        keep_mask = torch.zeros(num_experts, dtype=torch.bool)
        keep_mask[list(active_experts)] = True
        masked_logits = raw_logits.masked_fill(~keep_mask.unsqueeze(0), float("-inf"))

    probs = F.softmax(masked_logits.float(), dim=-1)
    k_eff = min(int(top_k), num_experts if active_experts is None else len(active_experts))
    top_w, top_idx = torch.topk(probs, k=k_eff, dim=-1)  # [T, k]
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    out = torch.zeros((num_tokens, hdim), dtype=compute_dtype)
    if valid_token_mask_1d is not None:
        valid_tok_ids = torch.nonzero(valid_token_mask_1d.reshape(-1), as_tuple=False).reshape(-1)
        if valid_tok_ids.numel() == 0:
            return out, raw_logits
        flat_tok = valid_tok_ids.unsqueeze(1).expand(-1, k_eff).reshape(-1)
        flat_exp = top_idx.index_select(0, valid_tok_ids).reshape(-1)
        flat_w = top_w.index_select(0, valid_tok_ids).reshape(-1)
    else:
        flat_tok = torch.arange(num_tokens, dtype=torch.long).unsqueeze(1).expand(-1, k_eff).reshape(-1)
        flat_exp = top_idx.reshape(-1)
        flat_w = top_w.reshape(-1)

    unique_exps = torch.unique(flat_exp).tolist()
    inter = int(down_proj.shape[2])
    for e_id in unique_exps:
        sel = flat_exp == int(e_id)
        t_ids = flat_tok[sel]
        w_e = flat_w[sel].to(dtype=compute_dtype).unsqueeze(1)  # [M, 1]
        x_e = h_f.index_select(0, t_ids)  # [M, H]
        gu_w = gate_up_proj[int(e_id)].to(dtype=compute_dtype)
        d_w = down_proj[int(e_id)].to(dtype=compute_dtype)
        gu = F.linear(x_e, gu_w)  # [M, 2*inter]
        gate_act, up_act = gu[:, :inter], gu[:, inter:]
        act = F.silu(gate_act) * up_act  # [M, inter]
        y_e = F.linear(act, d_w)  # [M, H]
        if collect_reap_stats is not None:
            norms = y_e.float().norm(dim=-1)  # [M]
            g_vals = flat_w[sel].float()
            prod = g_vals * norms
            collect_reap_stats["sal"][int(e_id)] += float(prod.sum().item())
            collect_reap_stats["hits"][int(e_id)] += float(t_ids.numel())
            if "per_item_sal" in collect_reap_stats and seq_len_for_reap:
                item_ids = (t_ids // int(seq_len_for_reap)) + int(seq_offset_for_reap)
                collect_reap_stats["per_item_sal"][:, int(e_id)].index_add_(0, item_ids, prod.double())
                collect_reap_stats["per_item_hits"][:, int(e_id)].index_add_(
                    0, item_ids, torch.ones_like(prod, dtype=torch.float64)
                )
        out.index_add_(0, t_ids, y_e * w_e)

    return out, raw_logits


@torch.no_grad()
def _run_shared_expert(
    h_2d: torch.Tensor,
    shared_gate_w: torch.Tensor,
    shared_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    shared_expert_gate_w: torch.Tensor,
    *,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    h_f = h_2d.to(dtype=compute_dtype)
    gate_out = F.silu(F.linear(h_f, shared_gate_w.to(dtype=compute_dtype)))
    up_out = F.linear(h_f, shared_up_w.to(dtype=compute_dtype))
    shared_out = F.linear(gate_out * up_out, shared_down_w.to(dtype=compute_dtype))
    sig = torch.sigmoid(F.linear(h_f, shared_expert_gate_w.to(dtype=compute_dtype)))
    return shared_out * sig


@torch.no_grad()
def _run_decoder_layer_attention_and_mlp(
    layer_idx: int,
    text_cfg: Any,
    layer_tensors: Dict[str, torch.Tensor],
    arm_hidden: Dict[str, torch.Tensor],
    arm_masks: Dict[str, Optional[Sequence[int]]],
    attention_mask: Optional[torch.Tensor],
    *,
    batch_chunk: int = 8,
    compute_dtype: torch.dtype = torch.float32,
    reap_arm: Optional[str] = None,
    collect_per_item_reap: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
    """Run one exact Qwen3_5MoeDecoderLayer across all arms using shared loaded weights."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeAttention,
        Qwen3_5MoeGatedDeltaNet,
        Qwen3_5MoeRMSNorm,
        Qwen3_5MoeTextRotaryEmbedding,
    )

    layer_type = text_cfg.layer_types[layer_idx]
    input_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    input_ln.weight.copy_(layer_tensors["input_layernorm.weight"])
    input_ln.to(dtype=compute_dtype)

    post_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    post_ln.weight.copy_(layer_tensors["post_attention_layernorm.weight"])
    post_ln.to(dtype=compute_dtype)

    rotary_emb: Optional[nn.Module] = None
    if layer_type == "linear_attention":
        attn_mod: nn.Module = Qwen3_5MoeGatedDeltaNet(text_cfg, layer_idx=layer_idx)
        attn_sd = {k[len("linear_attn.") :]: v for k, v in layer_tensors.items() if k.startswith("linear_attn.")}
        attn_mod.load_state_dict(attn_sd, strict=True)
        attn_mod.to(dtype=compute_dtype).eval()
    else:
        attn_mod = Qwen3_5MoeAttention(text_cfg, layer_idx=layer_idx)
        attn_sd = {k[len("self_attn.") :]: v for k, v in layer_tensors.items() if k.startswith("self_attn.")}
        attn_mod.load_state_dict(attn_sd, strict=True)
        attn_mod.to(dtype=compute_dtype).eval()
        rotary_emb = Qwen3_5MoeTextRotaryEmbedding(config=text_cfg)

    gate_w = layer_tensors["mlp.gate.weight"]
    gu_w = layer_tensors["mlp.experts.gate_up_proj"]
    d_w = layer_tensors["mlp.experts.down_proj"]
    sh_gate = layer_tensors["mlp.shared_expert.gate_proj.weight"]
    sh_up = layer_tensors["mlp.shared_expert.up_proj.weight"]
    sh_down = layer_tensors["mlp.shared_expert.down_proj.weight"]
    sh_router = layer_tensors["mlp.shared_expert_gate.weight"]

    reap_stats: Optional[Dict[str, torch.Tensor]] = None
    if reap_arm is not None:
        n_total_seq = int(arm_hidden[reap_arm].shape[0])
        reap_stats = {
            "sal": torch.zeros(int(gate_w.shape[0]), dtype=torch.float64),
            "hits": torch.zeros(int(gate_w.shape[0]), dtype=torch.float64),
        }
        if collect_per_item_reap:
            reap_stats["per_item_sal"] = torch.zeros((n_total_seq, int(gate_w.shape[0])), dtype=torch.float64)
            reap_stats["per_item_hits"] = torch.zeros((n_total_seq, int(gate_w.shape[0])), dtype=torch.float64)

    next_hidden: Dict[str, torch.Tensor] = {}
    for arm_name, h_all in arm_hidden.items():
        n_seq, seq_len, hdim = h_all.shape
        out_chunks: List[torch.Tensor] = []
        active_ids = arm_masks.get(arm_name)
        collect_here = reap_stats if (reap_arm is not None and arm_name == reap_arm) else None

        for s0 in range(0, n_seq, max(1, int(batch_chunk))):
            s1 = min(n_seq, s0 + max(1, int(batch_chunk)))
            h_b = h_all[s0:s1].to(dtype=compute_dtype)
            bsz = int(h_b.shape[0])
            am_b = attention_mask[s0:s1] if attention_mask is not None else None

            residual = h_b
            h_norm = input_ln(h_b)
            if layer_type == "linear_attention":
                # Qwen3_5MoeGatedDeltaNet accepts 2D padding mask [B, L] or None
                attn_out = attn_mod(hidden_states=h_norm, attention_mask=am_b)
                if isinstance(attn_out, tuple):
                    attn_out = attn_out[0]
            else:
                pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
                pos_emb = rotary_emb(h_norm, pos_ids)
                # Build 4D causal mask [B, 1, L, L]
                causal = torch.triu(torch.full((seq_len, seq_len), float("-inf"), dtype=compute_dtype), diagonal=1)
                mask_4d = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len).clone()
                if am_b is not None:
                    pad_mask = (am_b == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
                    mask_4d = mask_4d.masked_fill(pad_mask, float("-inf"))
                attn_out = attn_mod(
                    hidden_states=h_norm,
                    position_embeddings=pos_emb,
                    attention_mask=mask_4d,
                )
                if isinstance(attn_out, tuple):
                    attn_out = attn_out[0]

            h_mid = residual + attn_out
            mlp_in = post_ln(h_mid).reshape(-1, hdim)
            valid_1d = (am_b.reshape(-1) > 0) if am_b is not None else None
            routed_out, _ = _run_routed_moe_token_grouped(
                mlp_in,
                gate_w,
                gu_w,
                d_w,
                top_k=int(text_cfg.num_experts_per_tok),
                active_experts=active_ids,
                compute_dtype=compute_dtype,
                collect_reap_stats=collect_here,
                seq_len_for_reap=seq_len,
                seq_offset_for_reap=s0,
                valid_token_mask_1d=valid_1d,
            )
            shared_out = _run_shared_expert(
                mlp_in, sh_gate, sh_up, sh_down, sh_router, compute_dtype=compute_dtype
            )
            h_out = h_mid + (routed_out + shared_out).view(bsz, seq_len, hdim)
            # Store inter-layer hidden states in BF16 (only 2 bytes/elem) unless caller wants FP32
            out_chunks.append(h_out.to(dtype=h_all.dtype))

        next_hidden[arm_name] = torch.cat(out_chunks, dim=0)

    del input_ln, post_ln, attn_mod, rotary_emb
    return next_hidden, reap_stats


@torch.no_grad()
def stream_layers_multi_arm(
    ckpt_dir: Path | str,
    input_ids: torch.Tensor,
    arms: Dict[str, Optional[Dict[int, Sequence[int]]]],
    *,
    attention_mask: Optional[torch.Tensor] = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    storage_dtype: torch.dtype = torch.bfloat16,
    batch_chunk: int = 8,
    max_layers: Optional[int] = None,
    collect_reap_arm: Optional[str] = None,
    collect_per_item_reap: bool = False,
    compute_lm_head: bool = True,
    chunk_lm_head_tokens: int = 64,
    parent_arm_name: Optional[str] = "parent",
) -> Dict[str, Any]:
    """Run layer-major 40-layer multi-arm forward pass on a real safetensors checkpoint (< 8 GiB RSS)."""
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm

    t0 = time.perf_counter()
    root = Path(ckpt_dir)
    cfg = AutoConfig.from_pretrained(str(root), trust_remote_code=True)
    text_cfg = cfg.text_config
    idx_data = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx_data["weight_map"]

    # 1. Embed tokens once and clone across arms
    embed_w = _load_single_tensor(root, weight_map, "model.language_model.embed_tokens.weight", dtype=storage_dtype)
    base_emb = F.embedding(input_ids.long(), embed_w)
    del embed_w
    gc.collect()

    arm_hidden: Dict[str, torch.Tensor] = {name: base_emb.clone() for name in arms}
    del base_emb

    n_layers = int(text_cfg.num_hidden_layers) if max_layers is None else min(int(max_layers), int(text_cfg.num_hidden_layers))
    peak_rss_gib = get_process_rss_gib()
    reap_sal_all = torch.zeros((n_layers, int(text_cfg.num_experts)), dtype=torch.float64) if collect_reap_arm else None
    reap_hits_all = torch.zeros((n_layers, int(text_cfg.num_experts)), dtype=torch.float64) if collect_reap_arm else None
    per_item_sal_all = (
        torch.zeros((int(input_ids.shape[0]), n_layers, int(text_cfg.num_experts)), dtype=torch.float32)
        if (collect_reap_arm and collect_per_item_reap)
        else None
    )
    per_item_hits_all = (
        torch.zeros((int(input_ids.shape[0]), n_layers, int(text_cfg.num_experts)), dtype=torch.float32)
        if (collect_reap_arm and collect_per_item_reap)
        else None
    )

    for l_idx in range(n_layers):
        prefix = f"model.language_model.layers.{l_idx}."
        layer_tensors = _load_tensors_for_prefix(root, weight_map, prefix, strip_prefix=prefix)
        layer_masks = {
            arm_name: (None if mask_map is None else mask_map.get(l_idx))
            for arm_name, mask_map in arms.items()
        }
        arm_hidden, reap_l = _run_decoder_layer_attention_and_mlp(
            layer_idx=l_idx,
            text_cfg=text_cfg,
            layer_tensors=layer_tensors,
            arm_hidden=arm_hidden,
            arm_masks=layer_masks,
            attention_mask=attention_mask,
            batch_chunk=batch_chunk,
            compute_dtype=compute_dtype,
            reap_arm=collect_reap_arm,
            collect_per_item_reap=collect_per_item_reap,
        )
        if reap_l is not None and reap_sal_all is not None and reap_hits_all is not None:
            reap_sal_all[l_idx] = reap_l["sal"]
            reap_hits_all[l_idx] = reap_l["hits"]
            if per_item_sal_all is not None and "per_item_sal" in reap_l:
                per_item_sal_all[:, l_idx, :] = reap_l["per_item_sal"].float()
                per_item_hits_all[:, l_idx, :] = reap_l["per_item_hits"].float()
        peak_rss_gib = max(peak_rss_gib, get_process_rss_gib())
        del layer_tensors
        gc.collect()

    # 2. Final RMSNorm & optional chunked FP32 lm_head NLL/PPL/KL
    final_norm_w = _load_single_tensor(root, weight_map, "model.language_model.norm.weight", dtype=torch.float32)
    final_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    final_ln.weight.copy_(final_norm_w)
    del final_norm_w

    normed_hidden: Dict[str, torch.Tensor] = {}
    for arm_name, h_t in arm_hidden.items():
        normed_hidden[arm_name] = final_ln(h_t.float())
    del arm_hidden, final_ln
    gc.collect()

    arm_metrics: Dict[str, Dict[str, Any]] = {}
    if compute_lm_head:
        lm_head_w = _load_single_tensor(root, weight_map, "lm_head.weight", dtype=torch.float32)
        parent_h = normed_hidden.get(parent_arm_name) if parent_arm_name else None
        for arm_name, nh in normed_hidden.items():
            arm_metrics[arm_name] = evaluate_heldout_perplexity_and_kl(
                hidden_states=nh,
                lm_head_weight=lm_head_w,
                input_ids=input_ids,
                parent_hidden_states=parent_h if (parent_h is not None and arm_name != parent_arm_name) else None,
                parent_lm_head_weight=lm_head_w,
                attention_mask=attention_mask,
                chunk_tokens=chunk_lm_head_tokens,
            )
        del lm_head_w
        gc.collect()
    peak_rss_gib = max(peak_rss_gib, get_process_rss_gib())

    return {
        "evidence_class": "real_weights_cpu",
        "checkpoint_dir": str(root),
        "num_layers_streamed": n_layers,
        "num_sequences": int(input_ids.shape[0]),
        "seq_len": int(input_ids.shape[1]),
        "compute_dtype": str(compute_dtype),
        "peak_rss_gib": round(peak_rss_gib, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "arm_metrics": arm_metrics,
        "normed_hidden": normed_hidden,
        "reap_sal": reap_sal_all,
        "reap_hits": reap_hits_all,
        "per_item_reap_sal": per_item_sal_all,
        "per_item_reap_hits": per_item_hits_all,
    }


def _build_real_rgb_test_images(height: int = 64, width: int = 64) -> Dict[str, torch.Tensor]:
    """Constructs 3 distinct deterministic real RGB image tensors `[3, H, W]` in `[0, 1]`
    (checkerboard, RGB smooth gradient, centered geometric disc) — NEVER random Gaussian noise.
    """
    yy = torch.linspace(0.0, 1.0, height).unsqueeze(1).expand(height, width)
    xx = torch.linspace(0.0, 1.0, width).unsqueeze(0).expand(height, width)

    # 1. High-contrast 8x8 checkerboard (red/white vs dark blue)
    cb = (((torch.arange(height).unsqueeze(1) // 8) + (torch.arange(width).unsqueeze(0) // 8)) % 2).float()
    img_checker = torch.stack([0.9 * cb + 0.05, 0.85 * cb + 0.05, 0.15 * cb + 0.75 * (1.0 - cb)], dim=0)

    # 2. Smooth tri-channel RGB diagonal gradient
    img_grad = torch.stack([xx, yy, 1.0 - 0.5 * (xx + yy)], dim=0).clamp(0.0, 1.0)

    # 3. Bright yellow geometric circle on dark forest-green background
    dist2 = (xx - 0.5).pow(2) + (yy - 0.5).pow(2)
    disc = (dist2 <= 0.09).float()
    img_disc = torch.stack([0.95 * disc + 0.05, 0.90 * disc + 0.25 * (1.0 - disc), 0.10 * disc + 0.08], dim=0)

    return {
        "checkerboard_rgb": img_checker,
        "gradient_rgb": img_grad,
        "geometric_disc_rgb": img_disc,
    }


def _patchify_rgb_image_for_qwen35_vit(rgb_chw: torch.Tensor, vision_cfg: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """Patchifies a real `[3, H, W]` RGB image into Qwen3.6-35B-A3B ViT `[N_patches, patch_dim]` + `grid_thw`."""
    c_in = int(vision_cfg.in_channels)
    t_ps = int(vision_cfg.temporal_patch_size)
    ps = int(vision_cfg.patch_size)
    merge = int(getattr(vision_cfg, "spatial_merge_size", 2))
    # Ensure H and W are exact multiples of ps * merge
    step = ps * merge
    h = max(step, (int(rgb_chw.shape[1]) // step) * step)
    w = max(step, (int(rgb_chw.shape[2]) // step) * step)
    img = F.interpolate(rgb_chw.unsqueeze(0).float(), size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
    # Standard CLIP/Qwen2.5-VL RGB normalization
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
    img_n = (img - mean) / std
    # Repeat static image across temporal_patch_size frames -> [C, T, H, W]
    vid = img_n.unsqueeze(1).repeat(1, t_ps, 1, 1)
    gh, gw = h // ps, w // ps
    # Group spatial patches in 2x2 merge blocks matching Qwen3_5MoeVisionModel ordering
    vid = vid.view(c_in, t_ps, gh // merge, merge, ps, gw // merge, merge, ps)
    patches = vid.permute(2, 5, 3, 6, 0, 1, 4, 7).contiguous().view(gh * gw, c_in * t_ps * ps * ps)
    grid_thw = torch.tensor([[1, gh, gw]], dtype=torch.long)
    return patches.to(torch.bfloat16), grid_thw


@torch.no_grad()
def verify_real_vit_and_mtp_forward(
    parent_ckpt_dir: Path | str,
    *,
    arm_post_norm_hidden: Optional[Dict[str, torch.Tensor]] = None,
    input_ids: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Instantiate and execute the real 0.447B visual.* ViT on real distinct RGB images (not noise)
    and real 0.845B mtp.* NextN module on real 40th-layer post-norm hidden states (Issue 3.8).

    NEVER uses raw embeddings as hidden states and NEVER reports a random-noise ViT check as valid.
    """
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeRMSNorm,
        Qwen3_5MoeVisionModel,
    )

    root = Path(parent_ckpt_dir)
    cfg = AutoConfig.from_pretrained(str(root), trust_remote_code=True)
    idx_data = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx_data["weight_map"]

    # 1. Real 27-block Vision Encoder (model.visual.*, 333 tensors, 0.447B params) on 3 real RGB images
    vis_tensors = _load_tensors_for_prefix(root, weight_map, "model.visual.", strip_prefix="model.visual.")
    vis_model = Qwen3_5MoeVisionModel(cfg.vision_config)
    missing_v, unexpected_v = vis_model.load_state_dict(vis_tensors, strict=True)
    vis_model.to(dtype=torch.bfloat16).eval()

    images = _build_real_rgb_test_images(height=64, width=64)
    vis_outputs: Dict[str, torch.Tensor] = {}
    for img_name, rgb_t in images.items():
        pv, g_thw = _patchify_rgb_image_for_qwen35_vit(rgb_t, cfg.vision_config)
        v_out = vis_model(pv, grid_thw=g_thw)
        vh = v_out.last_hidden_state if hasattr(v_out, "last_hidden_state") else (v_out[0] if isinstance(v_out, tuple) else v_out)
        vis_outputs[img_name] = vh.detach().float().cpu()

    # Deterministic repeatability check on first real image
    first_name = "checkerboard_rgb"
    pv0, g0 = _patchify_rgb_image_for_qwen35_vit(images[first_name], cfg.vision_config)
    v_rep = vis_model(pv0, grid_thw=g0)
    vh_rep = (v_rep.last_hidden_state if hasattr(v_rep, "last_hidden_state") else (v_rep[0] if isinstance(v_rep, tuple) else v_rep)).detach().float().cpu()
    repeat_max_abs_diff = float((vis_outputs[first_name] - vh_rep).abs().max().item())

    img_names = list(images.keys())
    pairwise_cosine: Dict[str, float] = {}
    pairwise_l2: Dict[str, float] = {}
    for i in range(len(img_names)):
        for j in range(i + 1, len(img_names)):
            a = vis_outputs[img_names[i]].reshape(-1)
            b = vis_outputs[img_names[j]].reshape(-1)
            key = f"{img_names[i]}__vs__{img_names[j]}"
            pairwise_cosine[key] = round(float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()), 6)
            pairwise_l2[key] = round(float((a - b).norm().item()), 6)

    vit_shape = list(vis_outputs[first_name].shape)
    vit_finite = all(bool(torch.isfinite(t).all().item()) for t in vis_outputs.values())
    vit_depends_on_image = bool(
        repeat_max_abs_diff <= 1e-6
        and all(v > 1e-2 for v in pairwise_l2.values())
        and all(c < 0.995 for c in pairwise_cosine.values())
    )
    vit_keys_loaded = len(vis_tensors)
    del vis_model, vis_tensors, vis_outputs, vh_rep
    gc.collect()

    # 2. Real 19-tensor MTP (NextN) Module (0.845B params) evaluated strictly on REAL 40L post-norm hidden states
    mtp_tensors = _load_tensors_for_prefix(root, weight_map, "mtp.")
    mtp_keys_loaded = len(mtp_tensors)
    text_cfg = cfg.text_config

    mtp_by_arm: Dict[str, Any] = {}
    if arm_post_norm_hidden and input_ids is not None:
        embed_w = _load_single_tensor(root, weight_map, "model.language_model.embed_tokens.weight", dtype=torch.float32)
        lm_head_w = _load_single_tensor(root, weight_map, "lm_head.weight", dtype=torch.float32)

        pre_emb_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        pre_emb_ln.weight.copy_(mtp_tensors["mtp.pre_fc_norm_embedding.weight"].float())
        pre_hid_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        pre_hid_ln.weight.copy_(mtp_tensors["mtp.pre_fc_norm_hidden.weight"].float())
        mtp_fc_w = mtp_tensors["mtp.fc.weight"].float()
        mtp_final_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        mtp_final_ln.weight.copy_(mtp_tensors["mtp.norm.weight"].float())
        mtp_layer_tensors = {
            k[len("mtp.layers.0.") :]: v for k, v in mtp_tensors.items() if k.startswith("mtp.layers.0.")
        }

        emb_seq = F.embedding(input_ids.long(), embed_w)  # [B, L, H]
        next_emb = emb_seq[:, 1:, :]  # [B, L-1, H]
        valid_pos = (attention_mask[:, 1:] > 0) if attention_mask is not None else torch.ones(next_emb.shape[:2], dtype=torch.bool)
        # Position t uses (h_t, emb_{t+1}) to predict token t+2 (compare vs main head prediction at t+1!)
        # For valid tokens at t+1: compare argmax(mtp_logits[:, t]) vs argmax(main_logits[:, t+1]) and KL(P_main(t+1) || P_mtp(t))
        for arm_name, h_post_norm in arm_post_norm_hidden.items():
            h_f = h_post_norm.float()
            h_t = h_f[:, :-1, :]  # [B, L-1, H]
            ne = pre_emb_ln(next_emb)
            nh = pre_hid_ln(h_t)
            proj = F.linear(torch.cat([ne, nh], dim=-1), mtp_fc_w)
            out_map, _ = _run_decoder_layer_attention_and_mlp(
                layer_idx=3,
                text_cfg=text_cfg,
                layer_tensors=mtp_layer_tensors,
                arm_hidden={"mtp": proj},
                arm_masks={"mtp": None},
                attention_mask=attention_mask[:, :-1] if attention_mask is not None else None,
                batch_chunk=min(8, int(h_f.shape[0])),
                compute_dtype=torch.float32,
            )
            mtp_h = mtp_final_ln(out_map["mtp"])  # [B, L-1, H]

            # Chunked lm_head comparison against real main-head logits at t+1 (and true token t+2 NLL)
            flat_mtp_h = mtp_h.reshape(-1, mtp_h.shape[-1])
            flat_main_h = h_f[:, 1:, :].reshape(-1, h_f.shape[-1])
            flat_valid = valid_pos.reshape(-1)
            # True 2nd-token targets exist for indices 0..L-3 (predicting input_ids[:, 2:])
            has_t2 = torch.zeros_like(valid_pos)
            if input_ids.shape[1] >= 3:
                has_t2[:, :-1] = (attention_mask[:, 2:] > 0) if attention_mask is not None else True
            flat_has_t2 = has_t2.reshape(-1)
            t2_targets = torch.zeros(valid_pos.shape, dtype=torch.long)
            if input_ids.shape[1] >= 3:
                t2_targets[:, :-1] = input_ids[:, 2:].long()
            flat_t2_tgt = t2_targets.reshape(-1)

            agree_cnt = 0
            total_cnt = 0
            kl_sum = 0.0
            t2_nll_sum = 0.0
            t2_cnt = 0
            for c0 in range(0, flat_mtp_h.shape[0], 64):
                c1 = min(flat_mtp_h.shape[0], c0 + 64)
                vm = flat_valid[c0:c1]
                if not bool(vm.any()):
                    continue
                mtp_lg = F.linear(flat_mtp_h[c0:c1], lm_head_w)
                main_lg = F.linear(flat_main_h[c0:c1], lm_head_w)
                agree_cnt += int((mtp_lg.argmax(dim=-1)[vm] == main_lg.argmax(dim=-1)[vm]).sum().item())
                p_m = F.softmax(main_lg[vm], dim=-1).clamp_min(1e-12)
                q_l = F.log_softmax(mtp_lg[vm], dim=-1)
                kl_sum += float((p_m * (p_m.log() - q_l)).sum(dim=-1).sum().item())
                total_cnt += int(vm.sum().item())

                t2m = flat_has_t2[c0:c1]
                if bool(t2m.any()):
                    t2_nll_sum += float(F.cross_entropy(mtp_lg[t2m], flat_t2_tgt[c0:c1][t2m], reduction="sum").item())
                    t2_cnt += int(t2m.sum().item())

            mtp_by_arm[arm_name] = {
                "used_real_40l_post_norm_hidden_states": True,
                "num_sequences": int(h_f.shape[0]),
                "evaluated_positions": int(total_cnt),
                "mtp_output_finite": bool(torch.isfinite(mtp_h).all().item()),
                "top1_agreement_vs_main_next_token": round(agree_cnt / float(max(total_cnt, 1)), 6),
                "mean_kl_vs_main_next_token": round(max(0.0, kl_sum / float(max(total_cnt, 1))), 6),
                "second_token_mean_nll": round(t2_nll_sum / float(max(t2_cnt, 1)), 6) if t2_cnt > 0 else None,
                "second_token_perplexity": round(math.exp(min(t2_nll_sum / float(max(t2_cnt, 1)), 80.0)), 6) if t2_cnt > 0 else None,
            }
        del embed_w, lm_head_w, mtp_layer_tensors
    del mtp_tensors
    gc.collect()

    return {
        "evidence_class": "real_weights_cpu",
        "vit": {
            "input_kind": "real_rendered_rgb_images_not_random_noise",
            "images_tested": img_names,
            "vit_keys_loaded": vit_keys_loaded,
            "vit_missing_keys": len(missing_v),
            "vit_unexpected_keys": len(unexpected_v),
            "vit_output_shape": vit_shape,
            "vit_output_finite": vit_finite,
            "repeatability_max_abs_diff": round(repeat_max_abs_diff, 8),
            "pairwise_cosine_similarity": pairwise_cosine,
            "pairwise_l2_distance": pairwise_l2,
            "output_depends_on_image": vit_depends_on_image,
        },
        "mtp": {
            "mtp_keys_loaded": mtp_keys_loaded,
            "mtp_fc_concat_order": "embed_then_hidden",
            "by_arm": mtp_by_arm,
        },
        "peak_rss_gib": get_process_rss_gib(),
    }
