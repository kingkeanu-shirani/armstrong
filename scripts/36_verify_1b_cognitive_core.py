#!/usr/bin/env python3
"""Wave 18A ($0.00 CPU): <=1.0B Cognitive Core Header Verifier & Iso-Param Looped Benchmark.

Verifies:
1. Exact binary .safetensors-header breakdown of Qwen3.6-35B-A3B on disk (when present)
   quantifying the non-routed skeleton floor (3.740B all / 2.448B text-only / 1.940B tied).
2. Meta-device / exact-shape tensor-count & disk-byte blueprints for Pathways A, B, and C,
   proving all three satisfy sum(numel) <= 1,000,000,000 with explicit headroom.
3. Miniature CPU iso-parameter empirical falsification experiment (Rule-8 random_mini_toy):
   - Non-looped hybrid GDN+Attention baseline vs weight-tied looped hybrid GDN+Attention core
     (R = 1, 2, 4, 8 latent steps, isolated per-loop FP32 GDN states, O(R*T) vs MELT O(T) KV).
   - Optional FastMCP external lookup/solver offloading with strict post-</obs> grading
     and mute-model canary == 0.0.
   - Instructionless interactive transition-graph discovery measuring ARC-AGI-3-style RHAE.
   - Exported .safetensors shards verified via compute_safetensors_header_stats().
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors.torch import save_file as safetensors_save_file
except ImportError as exc:  # pragma: no cover
    raise SystemExit("safetensors package is required") from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry  # noqa: E402
from armstrong.integrity import (  # noqa: E402
    compute_safetensors_header_stats,
    extract_strict_model_final_text,
    validate_evidence_record,
    verify_mute_model_canary,
    verify_non_empty_all_split_disjointness,
    verify_transcript_receipts,
)
from armstrong.memory.hipporag_graph import KnowledgeTriple, PersonalizedPageRankTripleStore  # noqa: E402

DTYPE_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "I32": 4,
    "U8": 1,
    "I8": 1,
    "BOOL": 1,
    "F8_E4M3": 1,
}
ONE_BILLION = 1_000_000_000
DEFAULT_PARENT_DIR = Path.home() / "armstrong_recovery" / "models" / "Qwen3.6-35B-A3B"


def _prod(shape: Sequence[int]) -> int:
    out = 1
    for d in shape:
        out *= int(d)
    return out


def audit_parent_safetensors_headers(model_dir: Path) -> Dict[str, Any]:
    """Read only binary .safetensors headers (0 weight bytes loaded) to measure exact counts."""
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {model_dir}")

    groups: Dict[str, Dict[str, int]] = {}
    mtp_routed = 0
    mtp_non_routed = 0
    total_params = 0
    total_tensor_bytes = 0
    total_file_bytes = 0
    per_gdn_layer = 0
    per_full_layer = 0
    per_shared_layer = 0
    per_router_layer = 0

    def _add(name: str, n: int, b: int) -> None:
        g = groups.setdefault(name, {"params": 0, "bytes": 0, "tensors": 0})
        g["params"] += n
        g["bytes"] += b
        g["tensors"] += 1

    for shard in shards:
        total_file_bytes += int(shard.stat().st_size)
        with open(shard, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        for key, entry in hdr.items():
            if key == "__metadata__" or not isinstance(entry, Mapping):
                continue
            n = _prod(entry["shape"])
            dt = str(entry["dtype"]).upper()
            b = n * DTYPE_BYTES[dt]
            total_params += n
            total_tensor_bytes += b
            if key.startswith("model.visual."):
                _add("visual_vit_27l", n, b)
            elif key.startswith("mtp."):
                _add("mtp_nextn_head", n, b)
                if ".mlp.experts." in key:
                    mtp_routed += n
                else:
                    mtp_non_routed += n
            elif "embed_tokens" in key:
                _add("embed_tokens", n, b)
            elif key.startswith("lm_head"):
                _add("lm_head", n, b)
            elif ".mlp.experts." in key:
                _add("routed_experts_256x40", n, b)
            elif ".mlp.shared_expert." in key or ".mlp.shared_expert_gate." in key:
                _add("shared_expert_40", n, b)
                if ".layers.0." in key:
                    per_shared_layer += n
            elif ".mlp.gate." in key:
                _add("router_gate_40", n, b)
                if ".layers.0." in key:
                    per_router_layer += n
            elif ".linear_attn." in key:
                _add("gdn_linear_attn_30", n, b)
                if ".layers.0." in key:
                    per_gdn_layer += n
            elif ".self_attn." in key:
                _add("full_attn_10", n, b)
                if ".layers.3." in key:
                    per_full_layer += n
            elif "norm" in key:
                _add("rmsnorms", n, b)
            else:
                _add("other", n, b)

    routed = groups["routed_experts_256x40"]["params"]
    vit = groups["visual_vit_27l"]["params"]
    mtp = groups["mtp_nextn_head"]["params"]
    lm_head = groups["lm_head"]["params"]
    non_routed_all = total_params - routed
    non_routed_no_vit = non_routed_all - vit
    non_routed_no_mtp = non_routed_all - mtp
    non_routed_text_only = non_routed_all - vit - mtp
    non_routed_text_tied = non_routed_text_only - lm_head

    return {
        "model_dir": str(model_dir),
        "shard_count": len(shards),
        "file_bytes_total": total_file_bytes,
        "tensor_bytes_total": total_tensor_bytes,
        "total_params": total_params,
        "groups": groups,
        "mtp_breakdown": {"routed_experts": mtp_routed, "non_routed": mtp_non_routed},
        "per_layer_parent_params": {
            "gdn_linear_attn": per_gdn_layer,
            "full_attention": per_full_layer,
            "shared_expert_plus_gate": per_shared_layer,
            "router_gate_256": per_router_layer,
        },
        "floors": {
            "non_routed_all": non_routed_all,
            "non_routed_no_vit": non_routed_no_vit,
            "non_routed_no_mtp": non_routed_no_mtp,
            "non_routed_text_only_untied": non_routed_text_only,
            "non_routed_text_only_tied": non_routed_text_tied,
            "ratio_tied_floor_to_1b": round(non_routed_text_tied / ONE_BILLION, 4),
        },
    }


def _manifest_totals(tensors: Sequence[Tuple[str, Tuple[int, ...], int]]) -> Dict[str, Any]:
    """Sum exact unique-tensor parameter counts and packed/BF16 byte sizes.

    Tuple format: (name, shape, bits_per_param). Tied tensors are listed only once.
    """
    seen = set()
    total_params = 0
    total_bits = 0
    groups: Dict[str, Dict[str, int]] = {}
    for name, shape, bits in tensors:
        if name in seen:
            raise ValueError(f"Duplicate tensor key in blueprint manifest: {name}")
        seen.add(name)
        n = _prod(shape)
        total_params += n
        total_bits += n * bits
        prefix = name.split(".", 1)[0]
        g = groups.setdefault(prefix, {"params": 0, "bits": 0, "tensors": 0})
        g["params"] += n
        g["bits"] += n * bits
        g["tensors"] += 1
    bf16_bytes = total_params * 2
    packed_bytes = (total_bits + 7) // 8
    return {
        "tensor_count": len(tensors),
        "total_params": total_params,
        "under_1b": total_params <= ONE_BILLION,
        "headroom_to_1b": ONE_BILLION - total_params,
        "bf16_bytes_decimal": bf16_bytes,
        "bf16_gb_decimal": round(bf16_bytes / 1e9, 4),
        "packed_weight_bytes_decimal": packed_bytes,
        "packed_mb_decimal": round(packed_bytes / 1e6, 2),
        "groups": {
            k: {
                "params": v["params"],
                "mb_packed": round(((v["bits"] + 7) // 8) / 1e6, 2),
                "tensors": v["tensors"],
            }
            for k, v in groups.items()
        },
    }


def _qwen36_gdn_mixer_tensors(prefix: str, h: int = 2048, bits: int = 4) -> List[Tuple[str, Tuple[int, ...], int]]:
    # Exact Qwen3.6-35B-A3B Gated DeltaNet layer shapes (33,718,464 params @ h=2048).
    return [
        (f"{prefix}.in_proj_qkv", (8192, h), bits),
        (f"{prefix}.in_proj_z", (4096, h), bits),
        (f"{prefix}.out_proj", (h, 4096), bits),
        (f"{prefix}.in_proj_a", (32, h), 16),
        (f"{prefix}.in_proj_b", (32, h), 16),
        (f"{prefix}.conv1d", (8192, 1, 4), 16),
        (f"{prefix}.A_log", (32,), 32),
        (f"{prefix}.dt_bias", (32,), 32),
        (f"{prefix}.norm", (128,), 16),
    ]


def _qwen36_full_attn_tensors(prefix: str, h: int = 2048, bits: int = 4) -> List[Tuple[str, Tuple[int, ...], int]]:
    # Exact Qwen3.6-35B-A3B Full Attention layer shapes (27,263,488 params @ h=2048).
    return [
        (f"{prefix}.q_proj", (8192, h), bits),
        (f"{prefix}.k_proj", (512, h), bits),
        (f"{prefix}.v_proj", (512, h), bits),
        (f"{prefix}.o_proj", (h, 4096), bits),
        (f"{prefix}.q_norm", (256,), 16),
        (f"{prefix}.k_norm", (256,), 16),
    ]


def build_1b_pathway_blueprints() -> Dict[str, Any]:
    """Construct exact layer-by-layer <=1.0B tensor manifests for Pathways A, B, and C."""
    h = 2048

    # Pathway A: Upcycled Looped Hybrid 3:1 GDN/Attention Core (Qwen3.6 H=2048, zero width projection).
    # 2 untied Prelude [GDN, GDN] + 6 weight-tied Loop [GDN, GDN, GDN, Full, GDN, Full] (R=4..16 -> 28..100 eff. layers)
    # + 2 untied Coda [GDN, Full]. Visual ViT externalized via FastMCP (0 params).
    # Tied core vocab V=65,536 (134.22M). Shared dense FFN d_ff=512 + 12 retained micro-experts (d_e=512) per layer
    # gives 10 * (12 * 3,145,728 + 3,147,776 + 12 * 2,048) = 409,210,880 FFN params.
    pw_a: List[Tuple[str, Tuple[int, ...], int]] = [
        ("vocab_tied.embed_tokens_eq_lm_head", (65536, h), 4),
        ("norm_final.weight", (h,), 16),
        ("halting_probe.weight", (1, h + 1), 16),
        ("loop_ctrl.depth_embeddings", (16, h), 16),
    ]
    # Exact 2 + 6 + 2 layer spec.
    layer_specs = [
        ("prelude", 0, "gdn"),
        ("prelude", 1, "gdn"),
        ("loop", 0, "gdn"),
        ("loop", 1, "gdn"),
        ("loop", 2, "gdn"),
        ("loop", 3, "full"),
        ("loop", 4, "gdn"),
        ("loop", 5, "full"),
        ("coda", 0, "gdn"),
        ("coda", 1, "full"),
    ]
    for stage, idx, kind in layer_specs:
        lp = f"{stage}_L{idx}"
        pw_a.append((f"norms.{lp}_in", (h,), 16))
        pw_a.append((f"norms.{lp}_post", (h,), 16))
        if kind == "gdn":
            pw_a.extend(_qwen36_gdn_mixer_tensors(f"mixers.{lp}_gdn", h=h, bits=4))
        else:
            pw_a.extend(_qwen36_full_attn_tensors(f"mixers.{lp}_full", h=h, bits=4))
            # MELT gated shared KV projection (constant O(T) KV across loops R=4..16).
            pw_a.append((f"melt_kv_gate.{lp}_k", (512, 512), 16))
            pw_a.append((f"melt_kv_gate.{lp}_v", (512, 512), 16))
        if stage == "loop":
            # Damped InputGate residual projection (Huginn / LT2 stability).
            pw_a.append((f"loop_ctrl.{lp}_input_gate", (h, 2 * h), 8))
        # Micro-MoE (12 experts @ d_e=512) + 1 shared expert (@ d_ff=512) + router gate (12 x H).
        pw_a.append((f"shared_ffn.{lp}_gate_up_down", (3 * 512, h), 4))
        pw_a.append((f"shared_ffn.{lp}_s_gate", (1, h), 16))
        pw_a.append((f"micro_moe.{lp}_experts_gate_up", (12, 1024, h), 4))
        pw_a.append((f"micro_moe.{lp}_experts_down", (12, h, 512), 4))
        pw_a.append((f"router.{lp}_gate", (12, h), 16))
    # Optional lightweight 1-layer non-routed self-speculative MTP projector (early-loop drafting uses 0 params).
    pw_a.append(("mtp_lite.fc", (h, 2 * h), 4))
    pw_a.append(("mtp_lite.pre_norms", (3, h), 16))
    pw_a_stats = _manifest_totals(pw_a)
    # Also compute exact 4-bit + BF16 control-plane + 1.1x metadata overhead disk estimate.
    pw_a_stats["effective_layers_by_R"] = {f"R={r}": 2 + 6 * r + 2 for r in (1, 2, 4, 8, 12, 16)}
    pw_a_stats["packed_plus_overhead_mb_est"] = round(pw_a_stats["packed_mb_decimal"] * 1.12, 2)
    pw_a_stats["kv_cache_scaling"] = "O(T) via MELT gated shared KV + O(R) small FP32 GDN states (4 * 32 * 128 * 128 * 4B = 8.39 MB/loop)"
    pw_a_stats["in_core_vit_params"] = 0
    pw_a_stats["weight_class_tag"] = "projection"
    pw_a_stats["source_anchor"] = "Qwen/Qwen3.6-35B-A3B (exact H=2048 upcycling, zero width projection)"

    # Pathway B: Native Sub-1B Hybrid Anchor (Qwen3.5-0.8B config: 24L = 6x(3 GDN + 1 Full), H=1024, d_ff=3584, tied V)
    # Vocab pruned 248,320 -> 65,536 (tied) frees 187.17M params vs native Qwen3.5-0.8B text-only (~0.752B -> ~0.565B),
    # enabling an optional 16-expert Micro-MoE reasoning bank or extra latent depth while remaining <= 1.0B.
    hb = 1024
    pw_b_core: List[Tuple[str, Tuple[int, ...], int]] = [
        ("vocab_tied.qwen35_core_65k", (65536, hb), 4),
        ("norm_final.weight", (hb,), 16),
    ]
    for li in range(24):
        pw_b_core.append((f"norms.L{li}_in_post", (2, hb), 16))
        if (li + 1) % 4 != 0:
            # 16 QK/V heads @ head_dim=128 (scaled proportionally for Qwen3.5-0.8B text backbone)
            pw_b_core.append((f"gdn.L{li}_qkv", (6144, hb), 4))
            pw_b_core.append((f"gdn.L{li}_z", (2048, hb), 4))
            pw_b_core.append((f"gdn.L{li}_out", (hb, 2048), 4))
            pw_b_core.append((f"gdn.L{li}_ab_conv_norm", (16 * 2 + 6144 * 4 + 128 + 32,), 16))
        else:
            # 8 Q heads, 2 KV heads, head_dim=256 (per published Qwen3.5-0.8B spec)
            pw_b_core.append((f"attn.L{li}_q", (4096, hb), 4))
            pw_b_core.append((f"attn.L{li}_kv", (1024, hb), 4))
            pw_b_core.append((f"attn.L{li}_o", (hb, 2048), 4))
            pw_b_core.append((f"attn.L{li}_qk_norm", (512,), 16))
        pw_b_core.append((f"ffn.L{li}_swiglu", (3 * 3584, hb), 4))
    pw_b_native_vocab = list(pw_b_core)
    pw_b_native_vocab[0] = ("vocab_tied.qwen35_native_248k", (248320, hb), 4)
    pw_b_micro_moe = list(pw_b_core) + [
        (f"micro_moe_bank.L{li}_8exp", (8, 3 * 512, hb), 4) for li in range(12, 24)
    ] + [
        (f"micro_moe_router.L{li}", (8, hb), 16) for li in range(12, 24)
    ]
    pw_b_stats = _manifest_totals(pw_b_micro_moe)
    pw_b_stats["native_248k_dense_text_estimate"] = _manifest_totals(pw_b_native_vocab)["total_params"]
    pw_b_stats["core_65k_dense_text_estimate"] = _manifest_totals(pw_b_core)["total_params"]
    pw_b_stats["candidate_anchors"] = [
        {"model": "Qwen/Qwen3.5-0.8B", "published_params_approx": 800_000_000, "arch": "24L 3:1 GDN+Full, H=1024, d_ff=3584, V=248320 tied, 256K ctx"},
        {"model": "Qwen/Qwen3-0.6B", "published_params_approx": 596_000_000, "arch": "28L dense GQA, H=1024, d_ff=3072, V=151936 tied, 32K ctx"},
        {"model": "facebook/MobileLLM-R1-950M", "published_params_approx": 949_000_000, "arch": "22L dense GQA, H=1536, d_ff=6144, V=128K, 4K ctx (arXiv:2509.24945)"},
        {"model": "LiquidAI/LFM2.5-1.2B", "published_params_approx": 1_170_000_000, "arch": "10 LIV conv + 6 GQA, V=65536, 32K ctx (requires ~180M prune for <=1.0B; arXiv:2511.23404)"},
        {"model": "ByteDance/Ouro-1.4B", "published_params_approx": 1_400_000_000, "arch": "LoopLM 4-step recurrent, 7.7T tokens (requires ~420M compress for <=1.0B; arXiv:2510.25741)"},
    ]
    pw_b_stats["distillation_stack"] = [
        "Cross-Capability Self-Influence data mixing (arXiv:2509.24945)",
        "Muted On-Policy Distillation (arXiv:2611.28445)",
        "SOD clipped step-wise divergence + AF-OPD + SCS-OPD (src/armstrong/rsi/delta_self_distill.py)",
    ]

    # Pathway C: Fixed <=1.0B Neural Core + Unbounded External Neurosymbolic Skill DAG & PPR Graph Memory.
    # Neural mass equals Pathway A (<=1.0B, frozen base + BF16 delta cap) or Pathway B; procedural intelligence grows externally.
    pw_c_stats = {
        "neural_core_ref": "pathway_a_looped_gdn_core",
        "total_params": pw_a_stats["total_params"],
        "under_1b": pw_a_stats["under_1b"],
        "headroom_to_1b": pw_a_stats["headroom_to_1b"],
        "neural_growth_per_new_skill_params": 0,
        "external_skill_compiler": "src/armstrong/cerebellum/skill_compiler.py (AST/fuzz-verified Python/SymPy/Z3 DAGs)",
        "external_memory_graph": "src/armstrong/memory/hipporag_graph.py (PersonalizedPageRankTripleStore)",
        "external_open_book_mcp": "src/armstrong/cerebellum/mcp_hot_registry.py (search_index, browse_doc, search_entity, traverse_graph, retrieve_entity)",
        "memory_distillation": "OPSDM <=545-token compact episodic summary (arXiv:2612.14993; zero inference overhead)",
        "vision_offload": "Callable FastMCP vision/OCR endpoint (0 in-core ViT params)",
        "literature": ["DreamCoder (arXiv:2006.08381)", "Voyager (arXiv:2305.16291)", "OPSDM (arXiv:2612.14993)"],
    }

    assert pw_a_stats["under_1b"], f"Pathway A exceeds 1.0B: {pw_a_stats['total_params']:,}"
    assert pw_b_stats["under_1b"], f"Pathway B exceeds 1.0B: {pw_b_stats['total_params']:,}"
    assert pw_c_stats["under_1b"], f"Pathway C exceeds 1.0B: {pw_c_stats['total_params']:,}"

    return {
        "pathway_a_upcycled_looped_gdn": pw_a_stats,
        "pathway_b_native_sub1b_distill_micro_moe": pw_b_stats,
        "pathway_c_fixed_1b_neurosymbolic_library": pw_c_stats,
    }


# ---------------------------------------------------------------------------
# Miniature Empirical Falsification Experiment (Rule-8: random_mini_toy)
# ---------------------------------------------------------------------------
class MiniGatedLinearAttention(nn.Module):
    """Lightweight Gated DeltaNet-style linear recurrence with isolated per-loop FP32 state."""

    def __init__(self, d_model: int, d_state: int = 16) -> None:
        super().__init__()
        self.d_state = d_state
        self.norm = nn.LayerNorm(d_model)
        self.proj_k = nn.Linear(d_model, d_state, bias=False)
        self.proj_v = nn.Linear(d_model, d_model, bias=False)
        self.proj_q = nn.Linear(d_model, d_state, bias=False)
        self.proj_decay = nn.Linear(d_model, d_state, bias=True)
        self.proj_beta = nn.Linear(d_model, 1, bias=True)
        self.proj_out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, prev_state: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = x.shape
        h = self.norm(x)
        k = F.normalize(self.proj_k(h), dim=-1)
        q = F.normalize(self.proj_q(h), dim=-1)
        v = self.proj_v(h)
        decay = torch.sigmoid(self.proj_decay(h))  # [B, T, d_state]
        beta = torch.sigmoid(self.proj_beta(h))  # [B, T, 1]

        state = (
            prev_state.to(torch.float32)
            if prev_state is not None
            else torch.zeros(bsz, self.d_state, x.shape[-1], device=x.device, dtype=torch.float32)
        )
        outs: List[torch.Tensor] = []
        for t in range(seqlen):
            kt = k[:, t, :].to(torch.float32)
            vt = v[:, t, :].to(torch.float32)
            qt = q[:, t, :].to(torch.float32)
            gt = decay[:, t, :].to(torch.float32).unsqueeze(-1)
            bt = beta[:, t, :].to(torch.float32).unsqueeze(-1)
            # Delta rule: erase old value along k_t, write new value scaled by beta_t.
            pred_v = torch.einsum("bs,bsd->bd", kt, state)
            err = vt - pred_v
            state = gt * state + bt * torch.einsum("bs,bd->bsd", kt, err)
            outs.append(torch.einsum("bs,bsd->bd", qt, state).to(x.dtype))
        y = torch.stack(outs, dim=1)
        return x + self.proj_out(y), state


class MiniCausalAttnBlock(nn.Module):
    """Causal attention supporting uncompressed per-loop KV O(R*T) vs MELT shared KV O(T)."""

    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.kv_gate = nn.Linear(d_model, d_model, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        shared_kv: Tuple[torch.Tensor, torch.Tensor] | None = None,
        use_melt_shared_kv: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seqlen, _ = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        if use_melt_shared_kv and shared_kv is not None:
            gate = torch.sigmoid(self.kv_gate(h))
            k = gate * k + (1.0 - gate) * shared_kv[0]
            v = gate * v + (1.0 - gate) * shared_kv[1]
        q_h = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k_h = k.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v_h = v.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=True)
        y = attn.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        return x + self.out(y), (k, v)


class MiniHybridLayer(nn.Module):
    def __init__(self, d_model: int, kind: str, d_ff: int) -> None:
        super().__init__()
        self.kind = kind
        if kind == "gdn":
            self.mixer: nn.Module = MiniGatedLinearAttention(d_model)
        else:
            self.mixer = MiniCausalAttnBlock(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        gdn_state: torch.Tensor | None = None,
        shared_kv: Tuple[torch.Tensor, torch.Tensor] | None = None,
        use_melt_shared_kv: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor | None, Tuple[torch.Tensor, torch.Tensor] | None]:
        if self.kind == "gdn":
            x, new_state = self.mixer(x, prev_state=gdn_state)
            new_kv = None
        else:
            x, new_kv = self.mixer(x, shared_kv=shared_kv, use_melt_shared_kv=use_melt_shared_kv)
            new_state = None
        x = x + self.w2(F.silu(self.w1(self.ffn_norm(x))))
        return x, new_state, new_kv


class MiniIsoParamHybridModel(nn.Module):
    """Unified miniature non-looped baseline or weight-tied looped hybrid core."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_ff: int,
        looped: bool,
        max_loops: int = 8,
    ) -> None:
        super().__init__()
        self.looped = looped
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(32, d_model)
        if looped:
            self.prelude = nn.ModuleList([MiniHybridLayer(d_model, "gdn", d_ff)])
            self.loop_block = nn.ModuleList([
                MiniHybridLayer(d_model, "gdn", d_ff),
                MiniHybridLayer(d_model, "full", d_ff),
            ])
            self.coda = nn.ModuleList([MiniHybridLayer(d_model, "gdn", d_ff)])
            self.input_gate = nn.Linear(2 * d_model, d_model, bias=True)
            self.depth_embed = nn.Embedding(max_loops, d_model)
        else:
            self.layers = nn.ModuleList([
                MiniHybridLayer(d_model, "gdn", d_ff),
                MiniHybridLayer(d_model, "gdn", d_ff),
                MiniHybridLayer(d_model, "full", d_ff),
                MiniHybridLayer(d_model, "gdn", d_ff),
            ])
        self.norm_out = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # tied embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        loops: int = 4,
        use_melt_shared_kv: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, int]]:
        bsz, seqlen = input_ids.shape
        pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos_embed(pos)
        kv_entries_bytes = 0
        gdn_state_bytes = 0

        if not self.looped:
            for layer in self.layers:
                x, st, kv = layer(x)
                if st is not None:
                    gdn_state_bytes += st.numel() * st.element_size()
                if kv is not None:
                    kv_entries_bytes += (kv[0].numel() + kv[1].numel()) * kv[0].element_size()
        else:
            for layer in self.prelude:
                x, st, _ = layer(x)
                if st is not None:
                    gdn_state_bytes += st.numel() * st.element_size()
            x_inj = x
            shared_kv: Tuple[torch.Tensor, torch.Tensor] | None = None
            cached_kv_loops: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for r in range(loops):
                d_emb = self.depth_embed(torch.tensor(min(r, self.depth_embed.num_embeddings - 1), device=x.device))
                gate = torch.sigmoid(self.input_gate(torch.cat([x, x_inj], dim=-1)))
                x = gate * x + (1.0 - gate) * x_inj + d_emb
                # Fresh per-loop isolated FP32 GDN state (prevents cross-loop state bleed).
                for layer in self.loop_block:
                    x, st, kv = layer(x, gdn_state=None, shared_kv=shared_kv, use_melt_shared_kv=use_melt_shared_kv)
                    if st is not None:
                        gdn_state_bytes += st.numel() * st.element_size()
                    if kv is not None:
                        if use_melt_shared_kv:
                            shared_kv = kv
                        else:
                            cached_kv_loops.append(kv)
            if use_melt_shared_kv and shared_kv is not None:
                kv_entries_bytes += (shared_kv[0].numel() + shared_kv[1].numel()) * shared_kv[0].element_size()
            else:
                for kv in cached_kv_loops:
                    kv_entries_bytes += (kv[0].numel() + kv[1].numel()) * kv[0].element_size()
            for layer in self.coda:
                x, st, _ = layer(x)
                if st is not None:
                    gdn_state_bytes += st.numel() * st.element_size()

        logits = self.lm_head(self.norm_out(x))
        return logits, {"kv_cache_bytes": kv_entries_bytes, "gdn_state_bytes": gdn_state_bytes}


# Compositional multi-hop state tracking dataset (strictly disjoint splits by seed & hash).
# Vocabulary: 0..7 = states/values, 8..15 = op codes (bijections/affine rules on Z_8), 16 = QUERY, 17 = PAD.
_MOD = 8
_NUM_OPS = 8
_VOCAB_SIZE = 20
_OP_FUNCS: Tuple[Callable[[int], int], ...] = (
    lambda v: (v + 1) % _MOD,
    lambda v: (v + 3) % _MOD,
    lambda v: (3 * v + 1) % _MOD,
    lambda v: (5 * v + 2) % _MOD,
    lambda v: (v ^ 5) % _MOD,
    lambda v: ((v + 2) * 3) % _MOD,
    lambda v: (7 - v) % _MOD,
    lambda v: ((v ^ 3) + 1) % _MOD,
)


def _eval_hop_chain(start: int, ops: Sequence[int]) -> int:
    val = start
    for op in ops:
        val = _OP_FUNCS[op](val)
    return val


def generate_multihop_split(
    seed: int,
    n_samples: int,
    hops_choices: Sequence[int],
    max_seq_len: int = 12,
    exclude_sigs: set[Tuple[int, ...]] | None = None,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    seen = set() if exclude_sigs is None else set(exclude_sigs)
    attempts = 0
    while len(items) < n_samples:
        attempts += 1
        if attempts > n_samples * 50:
            raise RuntimeError(f"Could not generate {n_samples} unique disjoint items for seed={seed}")
        hops = rng.choice(hops_choices)
        start = rng.randrange(_MOD)
        ops = tuple(rng.randrange(_NUM_OPS) for _ in range(hops))
        sig = (start,) + ops
        if sig in seen:
            continue
        seen.add(sig)
        target = _eval_hop_chain(start, ops)
        tokens = [start] + [8 + op for op in ops] + [16]
        pad_len = max_seq_len - len(tokens)
        if pad_len > 0:
            tokens = [17] * pad_len + tokens
        prompt_text = f"hop_chain_seed{seed}_k{hops}_s{start}_ops{'-'.join(str(o) for o in ops)}_q"
        items.append({
            "tokens": tokens,
            "target": target,
            "hops": hops,
            "start": start,
            "ops": list(ops),
            "sig": sig,
            "prompt": prompt_text,
        })
    return items


def _train_mini_model(
    model: MiniIsoParamHybridModel,
    train_items: Sequence[Dict[str, Any]],
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    train_loops: int = 4,
    use_melt_shared_kv: bool = False,
) -> float:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    model.train()
    last_loss = 0.0
    for _step in range(steps):
        batch = [train_items[rng.randrange(len(train_items))] for _ in range(batch_size)]
        x = torch.tensor([b["tokens"] for b in batch], dtype=torch.long)
        y = torch.tensor([b["target"] for b in batch], dtype=torch.long)
        loops_now = rng.choice([2, 4]) if model.looped else train_loops
        opt.zero_grad()
        logits, _ = model(x, loops=loops_now, use_melt_shared_kv=use_melt_shared_kv)
        loss = F.cross_entropy(logits[:, -1, :_MOD], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
    return round(last_loss, 5)


@torch.no_grad()
def _eval_mini_model(
    model: MiniIsoParamHybridModel,
    eval_items: Sequence[Dict[str, Any]],
    *,
    loops: int = 4,
    use_melt_shared_kv: bool = False,
) -> Dict[str, Any]:
    model.eval()
    x = torch.tensor([b["tokens"] for b in eval_items], dtype=torch.long)
    y = torch.tensor([b["target"] for b in eval_items], dtype=torch.long)
    logits, mem = model(x, loops=loops, use_melt_shared_kv=use_melt_shared_kv)
    last_logits = logits[:, -1, :_MOD]
    preds = last_logits.argmax(dim=-1)
    nll = float(F.cross_entropy(last_logits, y).item())
    correct_mask = (preds == y).tolist()
    by_hops: Dict[str, List[bool]] = {}
    for item, ok in zip(eval_items, correct_mask):
        by_hops.setdefault(str(item["hops"]), []).append(bool(ok))
    return {
        "accuracy": round(sum(correct_mask) / len(eval_items), 4),
        "nll": round(nll, 5),
        "perplexity": round(math.exp(min(nll, 20.0)), 4),
        "by_hops": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_hops.items())},
        "kv_cache_bytes_batch": int(mem["kv_cache_bytes"]),
        "gdn_state_bytes_batch": int(mem["gdn_state_bytes"]),
        "preds": [int(p) for p in preds.tolist()],
    }


def _save_and_measure_safetensors(model: MiniIsoParamHybridModel, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Deduplicate tied weights before safetensors serialization (matches HF standard).
    sd: Dict[str, torch.Tensor] = {}
    seen_ptrs = set()
    for name, param in model.named_parameters():
        ptr = param.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        sd[name] = param.detach().contiguous().cpu().to(torch.bfloat16)
    safetensors_save_file(sd, str(out_dir / "model-00001-of-00001.safetensors"))
    stats = compute_safetensors_header_stats(out_dir)
    return stats.to_dict()


def _eval_tool_offload_with_strict_canary(
    eval_items: Sequence[Dict[str, Any]],
    registry: McpHotToolRegistry,
    *,
    model_fn: Callable[[str], str],
) -> float:
    """Grade ONLY strict post-</obs> model output (zero credit for injected <obs> text)."""
    correct = 0
    for item in eval_items:
        # Execute real FastMCP calculator expression in <obs> to prove tool presence cannot leak score.
        expr = f"({item['start']} + 0)"
        for op in item["ops"]:
            if op == 0:
                expr = f"(({expr} + 1) % 8)"
            elif op == 1:
                expr = f"(({expr} + 3) % 8)"
            elif op == 2:
                expr = f"((3 * {expr} + 1) % 8)"
            elif op == 3:
                expr = f"((5 * {expr} + 2) % 8)"
            elif op == 4:
                expr = f"(({expr} ^ 5) % 8)"
            elif op == 5:
                expr = f"((({expr} + 2) * 3) % 8)"
            elif op == 6:
                expr = f"((7 - {expr}) % 8)"
            else:
                expr = f"((({expr} ^ 3) + 1) % 8)"
        if 4 in item["ops"] or 7 in item["ops"]:
            obs_val = str(registry.call("python_sandbox", code=f"print({expr})")).strip()
        else:
            obs_val = str(registry.call("sympy_calc", expression=expr)).strip()
        raw = model_fn(f"{item['prompt']} <obs>{obs_val}</obs>")
        final = extract_strict_model_final_text(raw).strip()
        if final == str(item["target"]):
            correct += 1
    return correct / max(len(eval_items), 1)


def run_instructionless_rhae_benchmark(seed: int = 2027, n_episodes: int = 24) -> Dict[str, Any]:
    """ARC-AGI-3-style instructionless transition-graph discovery measuring RHAE = (h_opt / a_agent)^2."""
    rng = random.Random(seed)
    n_nodes = 8
    n_actions = 3
    action_cap = 60

    def _shortest_path_len(adj: List[List[int]], start: int, goal: int) -> int:
        q = deque([(start, 0)])
        seen = {start}
        while q:
            u, d = q.popleft()
            if u == goal:
                return d
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append((v, d + 1))
        return action_cap

    random_rhaes: List[float] = []
    graph_model_rhaes: List[float] = []
    graph_l1_rhaes: List[float] = []
    graph_l2_rhaes: List[float] = []
    random_solved = 0
    graph_solved = 0

    for ep in range(n_episodes):
        # Random strongly connected directed graph with hidden transition rules (zero text hints).
        adj: List[List[int]] = []
        for u in range(n_nodes):
            ring = (u + 1) % n_nodes
            targets = [ring, rng.randrange(n_nodes), rng.randrange(n_nodes)]
            rng.shuffle(targets)
            adj.append(targets)
        start, goal = 0, rng.randrange(3, n_nodes)
        h_opt = max(1, _shortest_path_len(adj, start, goal))

        # Baseline 1: stateless random walker (no world model).
        pos, steps_r = start, 0
        while pos != goal and steps_r < action_cap:
            pos = adj[pos][rng.randrange(n_actions)]
            steps_r += 1
        if pos == goal:
            random_solved += 1
            random_rhaes.append(min(1.0, (h_opt / max(1, steps_r)) ** 2))
        else:
            random_rhaes.append(0.0)

        # Agent 2: on-the-fly external transition-graph world model (Pathway C PPR store + frontier BFS).
        # Must discover transitions empirically without seeing adj, then reuses learned edges for Level-2 goal!
        store = PersonalizedPageRankTripleStore()
        discovered: Dict[Tuple[int, int], int] = {}
        pos, steps_g = start, 0
        while pos != goal and steps_g < action_cap:
            unexplored = [a for a in range(n_actions) if (pos, a) not in discovered]
            if unexplored:
                act = unexplored[0]
            else:
                # BFS on discovered world model to nearest node with an unexplored action.
                q = deque([(pos, [])])
                vis = {pos}
                plan: List[int] = []
                while q and not plan:
                    u, path = q.popleft()
                    for a in range(n_actions):
                        if (u, a) not in discovered:
                            plan = path + [a]
                            break
                        nxt = discovered[(u, a)]
                        if nxt not in vis:
                            vis.add(nxt)
                            q.append((nxt, path + [a]))
                act = plan[0] if plan else rng.randrange(n_actions)
            nxt = adj[pos][act]
            discovered[(pos, act)] = nxt
            store.ingest_triple(KnowledgeTriple(subject=f"s{pos}", relation=f"act{act}", obj=f"s{nxt}", source=f"ep{ep}"))
            pos = nxt
            steps_g += 1
        # Level-2 reuse on the SAME hidden automaton using learned graph edges (true transfer efficiency).
        goal2 = (goal + 2) % n_nodes
        if goal2 == start:
            goal2 = (goal + 1) % n_nodes
        h_opt2 = max(1, _shortest_path_len(adj, start, goal2))
        pos2, steps_g2 = start, 0
        if pos == goal:
            # Plan shortest path in discovered graph if goal2 is already reachable, else explore.
            while pos2 != goal2 and steps_g2 < action_cap:
                q = deque([(pos2, [])])
                vis = {pos2}
                plan2: List[int] = []
                while q and not plan2:
                    u, path = q.popleft()
                    if u == goal2:
                        plan2 = path
                        break
                    for a in range(n_actions):
                        if (u, a) in discovered and discovered[(u, a)] not in vis:
                            vis.add(discovered[(u, a)])
                            q.append((discovered[(u, a)], path + [a]))
                if plan2:
                    act = plan2[0]
                else:
                    unexp = [a for a in range(n_actions) if (pos2, a) not in discovered]
                    act = unexp[0] if unexp else rng.randrange(n_actions)
                nxt2 = adj[pos2][act]
                discovered[(pos2, act)] = nxt2
                pos2 = nxt2
                steps_g2 += 1
        if pos == goal and pos2 == goal2:
            graph_solved += 1
            rhae_l1 = min(1.0, (h_opt / max(1, steps_g)) ** 2)
            rhae_l2 = min(1.0, (h_opt2 / max(1, steps_g2)) ** 2)
            graph_l1_rhaes.append(rhae_l1)
            graph_l2_rhaes.append(rhae_l2)
            graph_model_rhaes.append(0.5 * (rhae_l1 + rhae_l2))
        else:
            graph_l1_rhaes.append(0.0)
            graph_l2_rhaes.append(0.0)
            graph_model_rhaes.append(0.0)

    def _rhae_canary(fn: Callable[[str], str]) -> float:
        # Empty / gibberish / <obs>-spoofed action outputs score strictly 0.0.
        txt = extract_strict_model_final_text(fn("hidden_env_step"))
        return 1.0 if txt == "SOLVED_EXACT_ENV_SEQUENCE" else 0.0

    canary = verify_mute_model_canary(_rhae_canary)
    return {
        "evidence_class": "solver_or_simulation",
        "actual_param_count": 0,
        "sample_size_n": n_episodes,
        "token_cap": 0,
        "n_nodes": n_nodes,
        "n_actions": n_actions,
        "action_cap": action_cap,
        "stateless_random_solve_rate": round(random_solved / n_episodes, 4),
        "stateless_random_mean_rhae": round(sum(random_rhaes) / n_episodes, 4),
        "external_world_model_solve_rate": round(graph_solved / n_episodes, 4),
        "external_world_model_l1_explore_rhae": round(sum(graph_l1_rhaes) / n_episodes, 4),
        "external_world_model_l2_reuse_rhae": round(sum(graph_l2_rhaes) / n_episodes, 4),
        "external_world_model_mean_rhae_l1_l2": round(sum(graph_model_rhaes) / n_episodes, 4),
        "mute_model_canary": canary,
    }


def run_wave18a(
    *,
    out_dir: Path,
    parent_dir: Path = DEFAULT_PARENT_DIR,
    train_steps: int = 300,
    batch_size: int = 32,
    n_train: int = 1024,
    n_eval: int = 128,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact Qwen3.6-35B-A3B header audit (or explicit note if absent in clean clone).
    if parent_dir.is_dir() and list(parent_dir.glob("*.safetensors")):
        parent_audit: Dict[str, Any] = audit_parent_safetensors_headers(parent_dir)
    else:
        parent_audit = {"present": False, "model_dir": str(parent_dir)}

    # 2. Exact <=1.0B pathway tensor blueprints.
    blueprints = build_1b_pathway_blueprints()

    # 3. Disjoint multi-hop splits (train=1969, select=2028, eval_screen=2027; H_test & VAULT_V2 untouched).
    train_items = generate_multihop_split(1969, n_train, hops_choices=(2, 3, 4))
    excl = {it["sig"] for it in train_items}
    select_items = generate_multihop_split(2028, 64, hops_choices=(2, 3, 4, 6), exclude_sigs=excl)
    excl.update(it["sig"] for it in select_items)
    eval_items = generate_multihop_split(2027, n_eval, hops_choices=(2, 4, 6), exclude_sigs=excl)

    disjoint = verify_non_empty_all_split_disjointness(
        {
            "chap_1969": [{"text": it["prompt"]} for it in train_items],
            "select_2028": [{"text": it["prompt"]} for it in select_items],
            "screen_2027": [{"text": it["prompt"]} for it in eval_items],
        },
        n_gram=13,
    )
    if not disjoint["zero_overlap"]:
        raise RuntimeError(f"Split overlap detected: {disjoint}")

    # 4. Iso-parameter non-looped baseline vs weight-tied looped GDN+Attention core (<= 1% param diff).
    torch.manual_seed(1969)
    baseline = MiniIsoParamHybridModel(vocab_size=_VOCAB_SIZE, d_model=48, d_ff=118, looped=False)
    torch.manual_seed(1969)
    looped = MiniIsoParamHybridModel(vocab_size=_VOCAB_SIZE, d_model=48, d_ff=104, looped=True, max_loops=8)

    with tempfile.TemporaryDirectory(prefix="armstrong_18a_mini_") as td:
        base_hdr = _save_and_measure_safetensors(baseline, Path(td) / "non_looped_baseline")
        loop_hdr = _save_and_measure_safetensors(looped, Path(td) / "looped_gdn_core")

    base_loss = _train_mini_model(baseline, train_items, steps=train_steps, batch_size=batch_size, lr=2e-3, seed=1969)
    loop_loss = _train_mini_model(looped, train_items, steps=train_steps, batch_size=batch_size, lr=2e-3, seed=1969, use_melt_shared_kv=False)

    base_eval = _eval_mini_model(baseline, eval_items, loops=1)
    loop_by_r: Dict[str, Dict[str, Any]] = {}
    melt_by_r: Dict[str, Dict[str, Any]] = {}
    for r in (1, 2, 4, 8):
        ev_std = _eval_mini_model(looped, eval_items, loops=r, use_melt_shared_kv=False)
        ev_melt = _eval_mini_model(looped, eval_items, loops=r, use_melt_shared_kv=True)
        loop_by_r[f"R={r}"] = {k: v for k, v in ev_std.items() if k != "preds"}
        melt_by_r[f"R={r}"] = {k: v for k, v in ev_melt.items() if k != "preds"}
        if r == 4:
            r4_preds = ev_std["preds"]

    # 5. FastMCP strict post-</obs> grading & mute-model canary == 0.0.
    registry = McpHotToolRegistry()
    canary = verify_mute_model_canary(
        lambda fn: _eval_tool_offload_with_strict_canary(eval_items[:24], registry, model_fn=fn)
    )
    if not canary["passed"]:
        raise RuntimeError(f"Mute-model canary failed: {canary}")

    # Emit >= 24 raw transcript receipts verified by verify_transcript_receipts().
    tx_path = out_dir / "transcripts_sample.jsonl"
    tx_lines: List[str] = []
    for idx, (item, pred) in enumerate(zip(eval_items[:24], r4_preds[:24])):
        tx_lines.append(
            json.dumps(
                {
                    "task_id": f"mh_{idx:03d}",
                    "split": "screen_2027",
                    "prompt_ids": item["tokens"],
                    "generated_ids": [int(pred)],
                    "decoded_text": str(pred),
                    "target": str(item["target"]),
                    "observations": [],
                    "trigger_positions": [],
                    "trigger_layers": [],
                }
            )
        )
    tx_path.write_text("\n".join(tx_lines) + "\n", encoding="utf-8")
    tx_audit = verify_transcript_receipts(tx_path, min_prompts=20)

    # 6. Instructionless interactive transition-graph discovery (ARC-AGI-3 RHAE probe).
    rhae_report = run_instructionless_rhae_benchmark(seed=2027, n_episodes=24)

    # Rule-8 validated summary record (no banned claim tokens for random_mini!).
    mini_record = {
        "evidence_class": "random_mini",
        "weight_class": "random_mini_toy",
        "actual_param_count": int(loop_hdr["header_total_param_count"]),
        "sample_size_n": len(eval_items),
        "token_cap": 1,
        "held_out_perplexity": loop_by_r["R=4"]["perplexity"],
        "transcripts_sample_path": str(tx_path),
        "status": "measured_mini_cpu_toy",
        "summary": "Iso-parameter non-looped vs weight-tied looped GDN+Attention CPU falsification benchmark (random_mini_toy).",
    }
    validate_evidence_record(mini_record, require_transcripts=True, require_perplexity=True)

    ratio_pct = round(
        100.0 * abs(loop_hdr["header_total_param_count"] - base_hdr["header_total_param_count"])
        / max(1, base_hdr["header_total_param_count"]),
        2,
    )
    matrix: Dict[str, Any] = {
        "schema": "armstrong_1b_feasibility_matrix_v1",
        "task_id": "TASK-20261229-18A",
        "milestone": "v1.4.0-research-1b-cognitive-core-and-agi-architecture-blueprint",
        "cloud_spend_usd": 0.0,
        "active_pods": 0,
        "h_test_touched": False,
        "vault_v2b_touched": False,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "parent_safetensors_header_audit": parent_audit,
        "blueprints_under_1b": blueprints,
        "disjointness_audit": disjoint,
        "mini_empirical_falsification": {
            "record_validation": mini_record,
            "train_steps": train_steps,
            "batch_size": batch_size,
            "param_diff_pct": ratio_pct,
            "non_looped_baseline": {
                "safetensors_header": base_hdr,
                "final_train_loss": base_loss,
                "eval_screen_2027": {k: v for k, v in base_eval.items() if k != "preds"},
            },
            "looped_gdn_core": {
                "safetensors_header": loop_hdr,
                "final_train_loss": loop_loss,
                "standard_kv_by_R": loop_by_r,
                "melt_shared_kv_by_R": melt_by_r,
            },
            "tool_offload_mute_canary": canary,
            "transcripts_audit": tx_audit,
        },
        "instructionless_rhae_probe": rhae_report,
        "runpod_budget_estimates_usd": {
            "pathway_a_upcycle_stage1_20b_tok_a100_2p19hr": {"gpu_hours_est": [45, 75], "usd_est": [98.55, 164.25]},
            "pathway_b_qwen35_0p8b_distill_2b_tok_a100_2p19hr": {"gpu_hours_est": [6, 12], "usd_est": [13.14, 26.28]},
            "pathway_b_qwen35_0p8b_distill_200m_tok_pilot_a100_2p19hr": {"gpu_hours_est": [0.8, 1.8], "usd_est": [1.75, 3.94]},
            "pathway_c_external_skill_growth_local_cpu": {"gpu_hours_est": [0, 0], "usd_est": [0.0, 0.0]},
            "available_runpod_balance_usd": 46.6154,
            "note": "Estimates only (projection); no RunPod pods authorized or launched in TASK-20261229-18A.",
        },
    }
    out_path = out_dir / "armstrong_1b_feasibility_matrix.json"
    out_path.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    return matrix


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify <=1.0B Cognitive Core architectures and mini benchmark.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "v140_1b_cognitive_core",
    )
    parser.add_argument("--parent-dir", type=Path, default=DEFAULT_PARENT_DIR)
    parser.add_argument("--train-steps", type=int, default=300)
    args = parser.parse_args()

    matrix = run_wave18a(out_dir=args.out_dir, parent_dir=args.parent_dir, train_steps=args.train_steps)
    bp = matrix["blueprints_under_1b"]
    print(f"Pathway A params: {bp['pathway_a_upcycled_looped_gdn']['total_params']:,} (under_1b={bp['pathway_a_upcycled_looped_gdn']['under_1b']})")
    print(f"Pathway B params: {bp['pathway_b_native_sub1b_distill_micro_moe']['total_params']:,} (under_1b={bp['pathway_b_native_sub1b_distill_micro_moe']['under_1b']})")
    print(f"Pathway C params: {bp['pathway_c_fixed_1b_neurosymbolic_library']['total_params']:,} (under_1b={bp['pathway_c_fixed_1b_neurosymbolic_library']['under_1b']})")
    mini = matrix["mini_empirical_falsification"]
    print(f"Mini baseline params={mini['non_looped_baseline']['safetensors_header']['header_total_param_count']:,} acc={mini['non_looped_baseline']['eval_screen_2027']['accuracy']}")
    print(f"Mini looped params={mini['looped_gdn_core']['safetensors_header']['header_total_param_count']:,} std_R4_acc={mini['looped_gdn_core']['standard_kv_by_R']['R=4']['accuracy']} melt_R8_kv={mini['looped_gdn_core']['melt_shared_kv_by_R']['R=8']['kv_cache_bytes_batch']} vs std_R8_kv={mini['looped_gdn_core']['standard_kv_by_R']['R=8']['kv_cache_bytes_batch']}")
    print(f"Mute canary: {mini['tool_offload_mute_canary']}")
    print(f"RHAE probe: {matrix['instructionless_rhae_probe']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
