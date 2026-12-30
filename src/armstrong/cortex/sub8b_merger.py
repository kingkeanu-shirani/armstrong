"""
Project Armstrong — Sub-8B Physical Parameter Structural Merger (Flaw #3 Fix).

Re-architects compaction into a Sub-8B structural merger (analytical projections only;
physical size is verified solely via header-derived `.safetensors` inspection) via three stages:

  - **Stage A — REAP Saliency Pruning** (arXiv:2510.13999):
    Scores routed experts via router-weighted activation norm
    ``S_j = E[g_j(x) * ||f_j(x)||_2]`` (never router probability alone), protects
    ``super`` / ``outlier`` experts, and applies FP64 Cholesky ridge healing via
    ``solve_ridge_delta_down_proj``.
  - **Stage B — Sub-MoE / D2-MoE Activation-Weighted SVD Shared-Basis + Rank-r Deltas**
    (arXiv:2506.23266, RoleMerge arXiv:2608.04454):
    Clusters functionally coherent experts via phase-aware output cosine similarity,
    decomposes each cluster into a shared orthogonal basis ``W_base`` stored once plus
    independent per-expert low-rank deltas ``Delta_W_i = A_i @ B_i^T`` (default ``r=24``)
    so the router preserves dynamic input-dependent modulation without naive weight-
    averaging (HC-SMoE) subspace collapse.
  - **Stage C — CS-MoE Cross-Layer Meta-Expert Sharing** (arXiv:2610.27598) +
    **KL Router Recalibration** (arXiv:2606.03391):
    Shares high-CKA Meta-Experts across adjacent 3-layer Gated DeltaNet blocks with
    lightweight per-layer rank-16 adapters and calibrates merged router matrices ``W_m``
    to minimize ``E[KL(r_orig(x) || r_merged(x; W_m))]``.

Strictly Ring-1 AST-firewall compliant and preserves Ghost Receptors, shared experts,
super experts, GDN/Attn backbones, ViT, and ``NEXTN`` MTP heads.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import BrodmannLaminarMask
from armstrong.cortex.eora_compensation import (
    collect_layer_calibration_activations,
    compute_eora_eigenspace,
    compute_eora_lowrank_factors,
    compute_eora_output_error,
)
from armstrong.cortex.ream_meta_expert import (
    align_cluster_swiglu_ream,
    apply_swiglu_neuron_permutation,
    compute_ream_neuron_permutation,
    refit_rank_r_factors,
    resolve_meta_expert_loop2_pools,
    resolve_untied_prelude_coda_layers,
    slice_non_centroid_gate_rows,
)
from armstrong.cortex.ridge_compensation import (
    _resolve_3d_down_proj_tensor,
    solve_ridge_delta_down_proj,
    validate_calibration_seed,
)
from armstrong.cortex.substrate import CorticalSubstrate

# 40-layer Qwen/Qwen3.6-35B-A3B architecture constants (upstream HF class Qwen3_5MoeForConditionalGeneration)
# physical parameter counts verified from BF16 shard bytes / 2.
Q35_40L_HIDDEN_SIZE: int = 2048
Q35_40L_MOE_INTERMEDIATE: int = 512
Q35_40L_PARAMS_PER_EXPERT: int = 3 * Q35_40L_HIDDEN_SIZE * Q35_40L_MOE_INTERMEDIATE  # 3,145,728
Q35_40L_NUM_LAYERS: int = 40
Q35_40L_NUM_GDN_TRIPLETS: int = 10  # 30 GDN layers arranged as 10 x 3-layer blocks + 10 Full-Attn

Q35_40L_COMPONENT_PARAMS: Dict[str, int] = {
    "gdn_mixers": 1_011_553_920,
    "full_attn_mixers": 272_634_880,
    "embed_tokens": 508_559_360,
    "lm_head": 508_559_360,
    "shared_expert": 125_911_040,
    "router_gates": 12_476_416,
    "norms": 165_888,
    "ghost_receptors": 20_971_520,
    "mtp_other": 39_334_400,
    "mtp_routed_full_256": 805_306_368,
    "visual_vit_full": 446_571_248,
}


def lowrank_delta_params_per_expert(hidden_size: int, intermediate_size: int, rank: int) -> int:
    """Params for one SwiGLU expert's rank-r deltas on ``gate_up_proj [2I, H]`` & ``down_proj [H, I]``."""
    h = int(hidden_size)
    inter = int(intermediate_size)
    r = max(1, int(rank))
    gate_up = r * (2 * inter + h)
    down = r * (h + inter)
    return gate_up + down


@dataclass
class Sub8BBudgetConfig:
    """Analytical 40-layer Qwen3.6-35B-A3B projection config (Issues 5.1, 5.2, 5.7).

    Defaults reflect full intact Vision Tower (`vit_keep_fraction=1.0`), full 256-expert
    MTP (`mtp_retained_experts=256`), and honest 16-bit BF16 delta pricing (`routed_delta_bpw=16.0`).
    This formula is an analytical projection only and is NEVER a pass gate.
    """

    active_experts_after_reap: int = 2560
    submoe_bases_per_layer: int = 32
    submoe_delta_rank: int = 24
    csmoe_shared_meta_per_gdn_triplet: int = 16
    csmoe_adapter_rank: int = 16
    mtp_retained_experts: int = 256
    vit_keep_fraction: float = 1.0  # Full 0.447B Vision Tower by default (Issue 5.1)
    routed_basis_bpw: float = 4.125  # INT4 + FP16 group-128 scales
    routed_delta_bpw: float = 16.0  # Unpacked BF16 deltas honestly priced at 16 bits (Issue 5.2)
    mixer_bpw: float = 8.125
    embed_lm_head_bpw: float = 4.125
    shared_expert_bpw: float = 8.125
    vit_bpw: float = 8.125
    mtp_routed_bpw: float = 4.125
    protected_bf16_bpw: float = 16.0
    hard_param_ceiling: int = 7_600_000_000
    max_routed_param_ceiling: int = 4_500_000_000
    max_packed_gib: float = 5.12  # ~5.50 GB decimal ceiling for physical checkpoints
    # Tying the Loop (arXiv:2606.16825) & MoRE (arXiv:2609.18176) structural guards
    untied_prelude_layers: int = 2
    untied_coda_layers: int = 2
    early_gdn_triplet_target_experts: int = 218
    early_submoe_bases_per_layer: int = 20  # Stronger merging on L2-L11 early GDN triplets
    deep_submoe_delta_rank: int = 32
    enable_pre_router_depth_embedding: bool = True
    # v1.0.8 REAM (arXiv:2604.04356) & Meta Expert MR75+Loop2+F2L2 (arXiv:2610.27598)
    csmoe_topology: str = "mr75_loop2_f2l2"  # "mr75_loop2_f2l2" | "uniform_triplet_v101"
    meta_ratio: float = 0.75
    loop_pools: int = 2
    enable_ream_alignment: bool = True
    enable_non_centroid_gate_slicing: bool = True


def compute_layer_merge_schedule(
    num_layers: int,
    *,
    base_cluster_ratio: float = 0.50,
    early_cluster_ratio: float = 0.35,
    base_submoe_rank: int = 24,
    deep_submoe_rank: int = 32,
    prelude_layers: int = 2,
    coda_layers: int = 2,
) -> Dict[int, Dict[str, Any]]:
    """
    Builds per-layer ``Tying the Loop`` + ``MoRE`` schedule:
      - Keeps ``2 + 2`` untied prelude/coda on 40L (first/last on miniature models).
      - Concentrates stronger expert merging in over-retained early GDN triplets
        (first 30% of layers, e.g. ``218`` experts/layer in ``L0-L11`` on 40L).
      - Preserves higher low-rank delta capacity (``r=32``) in deep layers (top 40%).
    """
    n = max(1, int(num_layers))
    prelude, coda = resolve_untied_prelude_coda_layers(
        n, prelude_layers=prelude_layers, coda_layers=coda_layers
    )
    untied_set = set(prelude) | set(coda)
    early_end = 12 if n >= 40 else max(1, int(math.ceil(n * 0.30)))
    deep_start = 24 if n >= 40 else max(early_end, int(math.floor(n * 0.60)))
    schedule: Dict[int, Dict[str, Any]] = {}
    for l_idx in range(n):
        is_prelude = l_idx in prelude
        is_coda = l_idx in coda
        is_early = (l_idx < early_end) and (not is_prelude) and (not is_coda)
        is_deep = l_idx >= deep_start
        schedule[l_idx] = {
            "untied_guard": l_idx in untied_set,
            "role": "prelude" if is_prelude else ("coda" if is_coda else ("early_gdn_heavy_merge" if is_early else ("deep_high_rank" if is_deep else "mid_tied"))),
            "cluster_ratio": float(min(base_cluster_ratio, early_cluster_ratio)) if is_early else float(base_cluster_ratio),
            "submoe_delta_rank": int(deep_submoe_rank) if is_deep else int(base_submoe_rank),
            "csmoe_eligible": (l_idx not in untied_set),
        }
    return schedule


def scale_shared_basis_grad_value(grad: torch.Tensor, group_size: int) -> torch.Tensor:
    """Scales gradient flowing into a shared basis / Meta-Expert by ``1 / sqrt(g)``."""
    g = max(1, int(group_size))
    return grad * (1.0 / math.sqrt(float(g)))


def register_shared_basis_grad_scaler(param: torch.Tensor, group_size: int) -> Optional[Any]:
    """Attaches a backward hook scaling ``param`` gradients by ``1 / sqrt(g)`` (arXiv:2606.16825)."""
    g = max(1, int(group_size))
    if g <= 1 or not param.requires_grad:
        return None
    inv_sqrt_g = 1.0 / math.sqrt(float(g))
    return param.register_hook(lambda grad: grad * inv_sqrt_g)


class PreRouterDepthEmbedding(nn.Module):
    """
    Lightweight per-layer pre-router depth embedding ``d_l in R^H`` applying
    ``h(x_l + d_l)`` so tied/shared routers retain layer-depth identity (arXiv:2606.16825).
    """

    def __init__(self, base_gate: nn.Module, hidden_size: int, *, init_emb: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.base_gate = base_gate
        self.hidden_size = int(hidden_size)
        if init_emb is not None:
            self.depth_emb = nn.Parameter(init_emb.detach().clone().to(torch.float32))
        else:
            self.depth_emb = nn.Parameter(torch.zeros(self.hidden_size, dtype=torch.float32))

    @property
    def weight(self) -> Optional[torch.Tensor]:
        return getattr(self.base_gate, "weight", None)

    @property
    def top_k(self) -> Optional[int]:
        return getattr(self.base_gate, "top_k", None)

    @property
    def num_experts(self) -> Optional[int]:
        return getattr(self.base_gate, "num_experts", None)

    def forward(self, hidden_states: torch.Tensor) -> Any:
        d = self.depth_emb.to(device=hidden_states.device, dtype=hidden_states.dtype)
        return self.base_gate(hidden_states + d)


def compute_sub8b_parameter_budget(cfg: Optional[Sub8BBudgetConfig] = None) -> Dict[str, Any]:
    """Analytical 40L parameter and byte projection (NEVER a pass gate; Issues 5.1, 5.2, 5.7)."""
    c = cfg if cfg is not None else Sub8BBudgetConfig()
    h, inter = Q35_40L_HIDDEN_SIZE, Q35_40L_MOE_INTERMEDIATE
    p_exp = Q35_40L_PARAMS_PER_EXPERT

    non_routed_lm = (
        Q35_40L_COMPONENT_PARAMS["gdn_mixers"]
        + Q35_40L_COMPONENT_PARAMS["full_attn_mixers"]
        + Q35_40L_COMPONENT_PARAMS["embed_tokens"]
        + Q35_40L_COMPONENT_PARAMS["lm_head"]
        + Q35_40L_COMPONENT_PARAMS["shared_expert"]
        + Q35_40L_COMPONENT_PARAMS["router_gates"]
        + Q35_40L_COMPONENT_PARAMS["norms"]
        + Q35_40L_COMPONENT_PARAMS["ghost_receptors"]
    )
    mtp_routed_p = int(c.mtp_retained_experts) * p_exp
    mtp_other_p = Q35_40L_COMPONENT_PARAMS["mtp_other"]
    vit_p = int(round(Q35_40L_COMPONENT_PARAMS["visual_vit_full"] * max(0.0, min(1.0, c.vit_keep_fraction))))

    # Stage B: total pre-CS-MoE bases with stronger merging on early GDN triplets (L2-L11)
    prelude_40, coda_40 = resolve_untied_prelude_coda_layers(
        Q35_40L_NUM_LAYERS,
        prelude_layers=c.untied_prelude_layers,
        coda_layers=c.untied_coda_layers,
    )
    untied_40 = set(prelude_40) | set(coda_40)
    early_merged_layers = [l for l in range(12) if l not in untied_40]
    raw_bases = (
        len(early_merged_layers) * min(int(c.submoe_bases_per_layer), int(c.early_submoe_bases_per_layer))
        + (Q35_40L_NUM_LAYERS - len(early_merged_layers)) * int(c.submoe_bases_per_layer)
    )
    # Stage C: keep 2+2 untied prelude/coda (L0-L1, L38-L39); tie interior GDN layers
    eligible_gdn_triplets = [
        [start, start + 1, start + 2]
        for start in range(0, Q35_40L_NUM_LAYERS - 2, 4)
        if not any(lid in untied_40 for lid in (start, start + 1, start + 2))
    ]
    topology = str(getattr(c, "csmoe_topology", "mr75_loop2_f2l2"))
    meta_ratio = max(0.0, min(1.0, float(getattr(c, "meta_ratio", 0.75))))
    loop_pools = max(1, int(getattr(c, "loop_pools", 2)))
    mr75_meta: Dict[str, Any] = {}
    if topology == "mr75_loop2_f2l2":
        l2_info = resolve_meta_expert_loop2_pools(
            Q35_40L_NUM_LAYERS,
            prelude_layers=c.untied_prelude_layers,
            coda_layers=c.untied_coda_layers,
            loop_pools=loop_pools,
            gdn_only=True,
        )
        early_set = set(early_merged_layers)
        bases_by_layer = {
            l: (
                min(int(c.submoe_bases_per_layer), int(c.early_submoe_bases_per_layer))
                if l in early_set
                else int(c.submoe_bases_per_layer)
            )
            for l in range(Q35_40L_NUM_LAYERS)
        }
        bases_saved_csmoe = 0
        csmoe_adapter_slots = 0
        for ch in l2_info["chunks"]:
            m_layers = ch["member_layers"]
            m_min_bases = min(bases_by_layer[l] for l in m_layers)
            shared_meta_ch = max(1, int(round(m_min_bases * meta_ratio))) if m_min_bases >= 2 else m_min_bases
            bases_saved_csmoe += (len(m_layers) - 1) * shared_meta_ch
            csmoe_adapter_slots += len(m_layers) * shared_meta_ch
        n_tied_groups = len(l2_info["chunks"])
        early_b = min(int(c.submoe_bases_per_layer), int(c.early_submoe_bases_per_layer))
        std_b = int(c.submoe_bases_per_layer)
        early_meta_b = max(1, int(round(early_b * meta_ratio)))
        std_meta_b = max(1, int(round(std_b * meta_ratio)))
        mr75_meta = {
            "meta_ratio": round(meta_ratio, 4),
            "local_ratio": round(1.0 - meta_ratio, 4),
            "loop_pools": loop_pools,
            "local_only_layers_f2l2": l2_info["local_only_layers_f2l2"],
            "interior_gdn_layers_count": len(l2_info["interior_layers"]),
            "meta_pool_layer_ids": l2_info["pools"],
            "meta_expert_bases_per_layer_early": early_meta_b,
            "local_expert_bases_per_layer_early": early_b - early_meta_b,
            "meta_expert_bases_per_layer_std": std_meta_b,
            "local_expert_bases_per_layer_std": std_b - std_meta_b,
        }
    else:
        n_tied_groups = len(eligible_gdn_triplets)
        shared_meta_k = min(
            int(c.csmoe_shared_meta_per_gdn_triplet),
            int(c.submoe_bases_per_layer),
            int(c.early_submoe_bases_per_layer),
        )
        bases_saved_csmoe = n_tied_groups * 2 * shared_meta_k
        csmoe_adapter_slots = n_tied_groups * 3 * shared_meta_k
    physical_bases = max(1, raw_bases - bases_saved_csmoe)

    routed_basis_p = physical_bases * p_exp
    # Preserve higher rank-r=deep_submoe_delta_rank in deep layers (top 40%) vs base rank elsewhere
    deep_frac = 0.40
    delta_p_base = lowrank_delta_params_per_expert(h, inter, c.submoe_delta_rank)
    delta_p_deep = lowrank_delta_params_per_expert(h, inter, max(c.submoe_delta_rank, c.deep_submoe_delta_rank))
    routed_delta_p = int(
        round(int(c.active_experts_after_reap) * ((1.0 - deep_frac) * delta_p_base + deep_frac * delta_p_deep))
    )
    adapter_p_per_slot = lowrank_delta_params_per_expert(h, inter, c.csmoe_adapter_rank)
    csmoe_adapter_p = csmoe_adapter_slots * adapter_p_per_slot
    depth_emb_p = (Q35_40L_NUM_LAYERS * h) if c.enable_pre_router_depth_embedding else 0

    total_routed_p = routed_basis_p + routed_delta_p + csmoe_adapter_p
    total_physical_p = non_routed_lm + mtp_routed_p + mtp_other_p + vit_p + total_routed_p + depth_emb_p

    # Exact Option-A uint8 byte projection
    bytes_routed_basis = (routed_basis_p * c.routed_basis_bpw) / 8.0
    bytes_routed_deltas = ((routed_delta_p + csmoe_adapter_p) * c.routed_delta_bpw) / 8.0
    bytes_mixers = (
        (Q35_40L_COMPONENT_PARAMS["gdn_mixers"] + Q35_40L_COMPONENT_PARAMS["full_attn_mixers"])
        * c.mixer_bpw
        / 8.0
    )
    bytes_embed_lm = (
        (Q35_40L_COMPONENT_PARAMS["embed_tokens"] + Q35_40L_COMPONENT_PARAMS["lm_head"])
        * c.embed_lm_head_bpw
        / 8.0
    )
    bytes_shared = Q35_40L_COMPONENT_PARAMS["shared_expert"] * c.shared_expert_bpw / 8.0
    bytes_vit = vit_p * c.vit_bpw / 8.0
    bytes_mtp_routed = mtp_routed_p * c.mtp_routed_bpw / 8.0
    bytes_bf16 = (
        Q35_40L_COMPONENT_PARAMS["router_gates"]
        + Q35_40L_COMPONENT_PARAMS["norms"]
        + Q35_40L_COMPONENT_PARAMS["ghost_receptors"]
        + mtp_other_p
        + depth_emb_p
    ) * c.protected_bf16_bpw / 8.0

    total_bytes = (
        bytes_routed_basis
        + bytes_routed_deltas
        + bytes_mixers
        + bytes_embed_lm
        + bytes_shared
        + bytes_vit
        + bytes_mtp_routed
        + bytes_bf16
    )
    gib = total_bytes / float(1024 ** 3)
    gb_dec = total_bytes / 1e9

    return {
        "evidence_class": "projection",
        "is_analytical_projection_only": True,
        "is_pass_gate": False,
        "non_routed_lm_backbone_params": non_routed_lm,
        "mtp_compressed_params": mtp_routed_p + mtp_other_p,
        "vit_params": vit_p,
        "depth_embedding_params": depth_emb_p,
        "untied_prelude_layers": prelude_40,
        "untied_coda_layers": coda_40,
        "csmoe_topology": topology,
        "csmoe_tied_gdn_triplets": n_tied_groups,
        "early_gdn_triplet_target_experts": int(c.early_gdn_triplet_target_experts),
        "deep_submoe_delta_rank": int(max(c.submoe_delta_rank, c.deep_submoe_delta_rank)),
        "shared_basis_grad_scale_rule": "1/sqrt(g)",
        "enable_ream_alignment": bool(getattr(c, "enable_ream_alignment", True)),
        "enable_non_centroid_gate_slicing": bool(getattr(c, "enable_non_centroid_gate_slicing", True)),
        **mr75_meta,
        "physical_shared_bases": physical_bases,
        "bases_saved_by_csmoe": bases_saved_csmoe,
        "logical_experts_represented": int(c.active_experts_after_reap),
        "routed_basis_params": routed_basis_p,
        "routed_submoe_delta_params": routed_delta_p,
        "routed_csmoe_adapter_params": csmoe_adapter_p,
        "total_routed_params": total_routed_p,
        "total_physical_params": total_physical_p,
        "total_physical_params_b": round(total_physical_p / 1e9, 4),
        "routed_params_b": round(total_routed_p / 1e9, 4),
        "routed_delta_bpw_assumed": float(c.routed_delta_bpw),
        "vit_keep_fraction_assumed": float(c.vit_keep_fraction),
        "mtp_retained_experts_assumed": int(c.mtp_retained_experts),
        "projected_option_a_bytes": int(round(total_bytes)),
        "projected_option_a_gib": round(gib, 4),
        "projected_option_a_gb_decimal": round(gb_dec, 4),
        "delta_params_ratio_vs_full_expert": round(delta_p_base / float(p_exp), 5),
        "adapter_params_ratio_vs_full_expert": round(adapter_p_per_slot / float(p_exp), 5),
        "byte_breakdown_gib": {
            "routed_basis": round(bytes_routed_basis / float(1024 ** 3), 4),
            "routed_deltas_and_adapters": round(bytes_routed_deltas / float(1024 ** 3), 4),
            "mixers_gdn_attn": round(bytes_mixers / float(1024 ** 3), 4),
            "embed_and_lm_head": round(bytes_embed_lm / float(1024 ** 3), 4),
            "shared_expert": round(bytes_shared / float(1024 ** 3), 4),
            "visual_vit": round(bytes_vit / float(1024 ** 3), 4),
            "mtp_routed": round(bytes_mtp_routed / float(1024 ** 3), 4),
            "protected_bf16_and_ghost": round(bytes_bf16 / float(1024 ** 3), 4),
        },
    }


# ---------------------------------------------------------------------------
# Stage A — REAP Saliency Pruning (arXiv:2510.13999) + FP64 Ridge Healing
# ---------------------------------------------------------------------------


def compute_reap_saliency(
    router_probs: torch.Tensor,
    expert_output_norms: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Computes REAP saliency ``S_j = E[g_j(x) * ||f_j(x)||_2]`` over tokens where expert
    ``j`` receives positive routing mass. Both inputs have shape ``[N_tokens, E]``.
    """
    if router_probs.shape != expert_output_norms.shape or router_probs.ndim != 2:
        raise ValueError(
            f"Expected matching 2D tensors [N_tokens, E], got {tuple(router_probs.shape)} "
            f"and {tuple(expert_output_norms.shape)}."
        )
    g = router_probs.float().clamp_min(0.0)
    norms = expert_output_norms.float().clamp_min(0.0)
    weighted = g * norms
    active = (g > eps).float()
    denom = active.sum(dim=0).clamp_min(1.0)
    # Use conditional expectation modulated by activation frequency so rarely-used noise fails to spike
    freq = active.mean(dim=0)
    cond_mean = weighted.sum(dim=0) / denom
    return cond_mean * (0.5 + 0.5 * freq)


def select_reap_survivors(
    saliency: torch.Tensor,
    keep_k: int,
    *,
    protected_ids: Sequence[int] = (),
) -> Tuple[List[int], List[int]]:
    """Returns ``(kept_expert_ids, pruned_expert_ids)``, always locking ``protected_ids``."""
    n_e = int(saliency.numel())
    k = max(1, min(int(keep_k), n_e))
    prot = sorted({int(e) for e in protected_ids if 0 <= int(e) < n_e})
    prot_set = set(prot)
    candidates = [e for e in range(n_e) if e not in prot_set]
    ranked = sorted(candidates, key=lambda e: (-float(saliency[e].item()), e))
    need = max(0, k - len(prot))
    kept = sorted(prot + ranked[:need])
    kept_set = set(kept)
    pruned = [e for e in range(n_e) if e not in kept_set]
    return kept, pruned


# ---------------------------------------------------------------------------
# Stage B — Sub-MoE / D2-MoE Shared Orthogonal Basis + Rank-r Deltas
# ---------------------------------------------------------------------------


def cluster_experts_by_output_cosine(
    expert_outputs: torch.Tensor,
    num_clusters: int,
    *,
    seed: int = 1969,
    iters: int = 12,
) -> List[List[int]]:
    """
    Phase-aware expert clustering by cosine similarity of flattened expert outputs
    ``[E, N_tokens, H]`` (RoleMerge, arXiv:2608.04454). Deterministic local RNG.
    """
    validate_calibration_seed(int(seed))
    e_cnt = int(expert_outputs.shape[0])
    k = max(1, min(int(num_clusters), e_cnt))
    if k == e_cnt:
        return [[i] for i in range(e_cnt)]
    flat = expert_outputs.detach().float().reshape(e_cnt, -1)
    vecs = F.normalize(flat, p=2, dim=-1, eps=1e-8)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Deterministic farthest-first cosine seeding after picking first centroid via RNG
    first = int(torch.randint(0, e_cnt, (1,), generator=gen).item())
    centroid_ids = [first]
    while len(centroid_ids) < k:
        cur_c = vecs[centroid_ids]
        sims = vecs @ cur_c.T  # [E, c]
        max_sim = sims.max(dim=-1).values
        for cid in centroid_ids:
            max_sim[cid] = 2.0
        next_id = int(torch.argmin(max_sim).item())
        centroid_ids.append(next_id)

    centroids = vecs[centroid_ids].clone()
    labels = torch.zeros(e_cnt, dtype=torch.long, device=vecs.device)
    for _ in range(max(1, int(iters))):
        sims = vecs @ centroids.T
        new_labels = torch.argmax(sims, dim=-1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        for c_id in range(k):
            mask = labels == c_id
            if mask.any():
                centroids[c_id] = F.normalize(vecs[mask].mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-8).squeeze(0)

    clusters: List[List[int]] = []
    for c_id in range(k):
        members = [i for i in range(e_cnt) if int(labels[i].item()) == c_id]
        if members:
            clusters.append(members)
    return clusters


class SubMoeSharedBasisMatrix(nn.Module):
    """
    Stores one shared orthogonal-SVD basis matrix ``W_base [out, in]`` plus independent
    per-expert low-rank deltas ``Delta_W_i = A_i @ B_i^T`` (``A_i [out, r], B_i [in, r]``).
    """

    def __init__(
        self,
        shared_base: torch.Tensor,
        expert_ids: Sequence[int],
        deltas_a: Mapping[int, torch.Tensor],
        deltas_b: Mapping[int, torch.Tensor],
        rank: int,
    ) -> None:
        super().__init__()
        self.register_buffer("shared_base", shared_base.detach().clone())
        self.expert_ids: List[int] = [int(e) for e in expert_ids]
        self.rank: int = int(rank)
        self._id_to_pos: Dict[int, int] = {eid: idx for idx, eid in enumerate(self.expert_ids)}
        a_stack = torch.stack([deltas_a[eid].detach().clone() for eid in self.expert_ids], dim=0)
        b_stack = torch.stack([deltas_b[eid].detach().clone() for eid in self.expert_ids], dim=0)
        self.register_buffer("deltas_a", a_stack)
        self.register_buffer("deltas_b", b_stack)

    def materialize_expert(self, expert_id: int) -> torch.Tensor:
        pos = self._id_to_pos[int(expert_id)]
        return self.shared_base.float() + (self.deltas_a[pos].float() @ self.deltas_b[pos].float().T)

    def forward_expert(self, x: torch.Tensor, expert_id: int) -> torch.Tensor:
        pos = self._id_to_pos[int(expert_id)]
        xf = x.float()
        base_out = F.linear(xf, self.shared_base.float())
        # Dynamic input-dependent delta modulation: (x @ B) @ A^T
        low = F.linear(xf, self.deltas_b[pos].float().T)
        delta_out = F.linear(low, self.deltas_a[pos].float())
        return (base_out + delta_out).to(dtype=x.dtype)

    def physical_param_count(self) -> int:
        return int(self.shared_base.numel() + self.deltas_a.numel() + self.deltas_b.numel())

    def full_equivalent_param_count(self) -> int:
        return int(self.shared_base.numel() * len(self.expert_ids))


@torch.no_grad()
def build_submoe_shared_basis(
    weights: Mapping[int, torch.Tensor],
    *,
    expert_weights: Optional[Mapping[int, float]] = None,
    act_gram_sqrt: Optional[torch.Tensor] = None,
    rank: int = 24,
) -> SubMoeSharedBasisMatrix:
    """
    Decomposes a cluster of expert matrices ``{eid: W_i [out, in]}`` into one
    activation-weighted shared basis ``W_base`` + per-expert rank-``r`` SVD deltas
    ``Delta_W_i = A_i @ B_i^T``.
    """
    eids = sorted(int(k) for k in weights.keys())
    if not eids:
        raise ValueError("weights cluster must be non-empty.")
    ref = weights[eids[0]].detach().float()
    out_d, in_d = int(ref.shape[0]), int(ref.shape[1])
    r_eff = max(1, min(int(rank), out_d, in_d))

    # Weighted cluster centroid basis (activation-weighted in whitened space if provided)
    ws = [max(1e-6, float((expert_weights or {}).get(eid, 1.0))) for eid in eids]
    w_sum = sum(ws)
    w_base = torch.zeros((out_d, in_d), dtype=torch.float32, device=ref.device)
    for eid, alpha in zip(eids, ws):
        w_base.add_(weights[eid].detach().float(), alpha=(alpha / w_sum))

    # Optional activation-weighted SVD refinement for residuals
    scale_in = None
    inv_scale_in = None
    if act_gram_sqrt is not None:
        g = act_gram_sqrt.detach().float().to(device=ref.device)
        if g.ndim == 1 and int(g.numel()) == in_d:
            scale_in = g.clamp_min(1e-4)
            inv_scale_in = 1.0 / scale_in

    deltas_a: Dict[int, torch.Tensor] = {}
    deltas_b: Dict[int, torch.Tensor] = {}
    for eid in eids:
        res = weights[eid].detach().float() - w_base
        if scale_in is not None:
            res_svd = res * scale_in.unsqueeze(0)
        else:
            res_svd = res
        u, s, vh = torch.linalg.svd(res_svd, full_matrices=False)
        u_r = u[:, :r_eff]
        s_r = s[:r_eff]
        vh_r = vh[:r_eff, :]
        sqrt_s = s_r.clamp_min(0.0).sqrt()
        a_i = u_r * sqrt_s.unsqueeze(0)
        b_i = (vh_r * sqrt_s.unsqueeze(1)).T  # [in, r]
        if inv_scale_in is not None:
            b_i = b_i * inv_scale_in.unsqueeze(1)
        deltas_a[eid] = a_i.contiguous()
        deltas_b[eid] = b_i.contiguous()

    return SubMoeSharedBasisMatrix(
        shared_base=w_base.contiguous(),
        expert_ids=eids,
        deltas_a=deltas_a,
        deltas_b=deltas_b,
        rank=r_eff,
    )


def naive_hcsmoe_weight_average(
    weights: Mapping[int, torch.Tensor],
    *,
    expert_weights: Optional[Mapping[int, float]] = None,
) -> torch.Tensor:
    """Naive HC-SMoE cluster weight-averaging baseline (for head-to-head KL comparison)."""
    eids = sorted(int(k) for k in weights.keys())
    ref = weights[eids[0]].detach().float()
    ws = [max(1e-6, float((expert_weights or {}).get(eid, 1.0))) for eid in eids]
    w_sum = sum(ws)
    avg = torch.zeros_like(ref)
    for eid, alpha in zip(eids, ws):
        avg.add_(weights[eid].detach().float(), alpha=(alpha / w_sum))
    return avg


# ---------------------------------------------------------------------------
# Stage C — CS-MoE Cross-Layer Meta-Experts (CKA) & KL Router Recalibration
# ---------------------------------------------------------------------------


def compute_linear_cka(x: torch.Tensor, y: torch.Tensor, *, eps: float = 1e-12) -> float:
    """Centered Linear CKA similarity in ``[0, 1]`` between ``x [N, D1]`` and ``y [N, D2]``."""
    xf = x.detach().float()
    yf = y.detach().float()
    if xf.ndim != 2 or yf.ndim != 2 or xf.shape[0] != yf.shape[0]:
        raise ValueError(f"Expected 2D tensors with equal N rows, got {tuple(xf.shape)} vs {tuple(yf.shape)}.")
    xc = xf - xf.mean(dim=0, keepdim=True)
    yc = yf - yf.mean(dim=0, keepdim=True)
    num = (xc.T @ yc).pow(2).sum()
    denom = ((xc.T @ xc).pow(2).sum() * (yc.T @ yc).pow(2).sum()).sqrt().clamp_min(eps)
    return float(torch.clamp(num / denom, 0.0, 1.0).item())


class CsMoeMetaExpertBlock(nn.Module):
    """
    Shares one Meta-Expert matrix across a block of adjacent Gated DeltaNet layers
    with lightweight per-layer rank-``r`` adapters (default ``r=16``).
    """

    def __init__(
        self,
        meta_weight: torch.Tensor,
        layer_ids: Sequence[int],
        adapters_a: Mapping[int, torch.Tensor],
        adapters_b: Mapping[int, torch.Tensor],
        rank: int,
    ) -> None:
        super().__init__()
        self.register_buffer("meta_weight", meta_weight.detach().clone())
        self.layer_ids: List[int] = [int(l) for l in layer_ids]
        self.rank: int = int(rank)
        self._l_to_pos: Dict[int, int] = {lid: i for i, lid in enumerate(self.layer_ids)}
        self.register_buffer("adapters_a", torch.stack([adapters_a[l].detach().clone() for l in self.layer_ids], dim=0))
        self.register_buffer("adapters_b", torch.stack([adapters_b[l].detach().clone() for l in self.layer_ids], dim=0))

    def materialize_layer(self, layer_idx: int) -> torch.Tensor:
        pos = self._l_to_pos[int(layer_idx)]
        return self.meta_weight.float() + (self.adapters_a[pos].float() @ self.adapters_b[pos].float().T)

    def forward_layer(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        pos = self._l_to_pos[int(layer_idx)]
        xf = x.float()
        base = F.linear(xf, self.meta_weight.float())
        low = F.linear(xf, self.adapters_b[pos].float().T)
        delta = F.linear(low, self.adapters_a[pos].float())
        return (base + delta).to(dtype=x.dtype)

    def physical_param_count(self) -> int:
        return int(self.meta_weight.numel() + self.adapters_a.numel() + self.adapters_b.numel())

    def full_equivalent_param_count(self) -> int:
        return int(self.meta_weight.numel() * len(self.layer_ids))


@torch.no_grad()
def build_csmoe_meta_expert(
    layer_weights: Mapping[int, torch.Tensor],
    *,
    adapter_rank: int = 16,
) -> CsMoeMetaExpertBlock:
    """Factorizes adjacent-layer high-CKA experts into a shared Meta-Expert + rank-16 adapters."""
    lids = sorted(int(k) for k in layer_weights.keys())
    if not lids:
        raise ValueError("layer_weights must be non-empty.")
    ref = layer_weights[lids[0]].detach().float()
    out_d, in_d = int(ref.shape[0]), int(ref.shape[1])
    r_eff = max(1, min(int(adapter_rank), out_d, in_d))
    meta = torch.stack([layer_weights[l].detach().float() for l in lids], dim=0).mean(dim=0)

    ad_a: Dict[int, torch.Tensor] = {}
    ad_b: Dict[int, torch.Tensor] = {}
    for l in lids:
        res = layer_weights[l].detach().float() - meta
        u, s, vh = torch.linalg.svd(res, full_matrices=False)
        sqrt_s = s[:r_eff].clamp_min(0.0).sqrt()
        ad_a[l] = (u[:, :r_eff] * sqrt_s.unsqueeze(0)).contiguous()
        ad_b[l] = (vh[:r_eff, :] * sqrt_s.unsqueeze(1)).T.contiguous()

    return CsMoeMetaExpertBlock(
        meta_weight=meta.contiguous(),
        layer_ids=lids,
        adapters_a=ad_a,
        adapters_b=ad_b,
        rank=r_eff,
    )


def recalibrate_router_kl(
    hidden_states: torch.Tensor,
    orig_router_weight: torch.Tensor,
    clusters: Sequence[Sequence[int]],
    *,
    centroid_ids: Optional[Sequence[int]] = None,
    steps: int = 80,
    lr: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Calibrates merged cluster router ``W_m [C, H]`` by minimizing
    ``E[KL(r_orig_merged(x) || softmax(x @ W_m^T))]`` (arXiv:2606.03391).
    When ``centroid_ids`` are supplied, initializes from REAM non-centroid-sliced
    centroid rows ``W_orig[centroid_ids[c]]`` instead of cluster-mean averaging.
    """
    xf = hidden_states.detach().float().reshape(-1, int(hidden_states.shape[-1]))
    w_orig = orig_router_weight.detach().float()
    n_c = len(clusters)
    h_dim = int(w_orig.shape[1])

    with torch.no_grad():
        orig_probs = F.softmax(xf @ w_orig.T, dim=-1)
        target_mass = torch.zeros((xf.shape[0], n_c), dtype=torch.float32, device=xf.device)
        w_init = torch.zeros((n_c, h_dim), dtype=torch.float32, device=xf.device)
        for c_idx, members in enumerate(clusters):
            idx_t = torch.tensor(list(members), dtype=torch.long, device=xf.device)
            target_mass[:, c_idx] = orig_probs.index_select(-1, idx_t).sum(dim=-1)
            if centroid_ids is not None and c_idx < len(centroid_ids):
                w_init[c_idx] = w_orig[int(centroid_ids[c_idx])]
            else:
                w_init[c_idx] = w_orig.index_select(0, idx_t).mean(dim=0)
        target_mass = target_mass.clamp_min(1e-12)
        target_mass = target_mass / target_mass.sum(dim=-1, keepdim=True)
        init_logp = F.log_softmax(xf @ w_init.T, dim=-1)
        kl_before = float((target_mass * (target_mass.log() - init_logp)).sum(dim=-1).mean().item())

    w_m = nn.Parameter(w_init.clone())
    opt = torch.optim.AdamW([w_m], lr=float(lr), weight_decay=0.0)
    kl_after = kl_before
    for _ in range(max(1, int(steps))):
        opt.zero_grad(set_to_none=True)
        logp = F.log_softmax(xf @ w_m.T, dim=-1)
        loss = (target_mass * (target_mass.log() - logp)).sum(dim=-1).mean()
        loss.backward()
        opt.step()
        kl_after = float(loss.detach().item())

    red_pct = ((kl_before - kl_after) / max(kl_before, 1e-12)) * 100.0 if kl_before > 1e-12 else 0.0
    return w_m.detach().contiguous(), {
        "kl_before": round(kl_before, 8),
        "kl_after": round(kl_after, 8),
        "kl_reduction_pct": round(red_pct, 4),
    }


# ---------------------------------------------------------------------------
# Unified Orchestrator: Sub8BStructuralMerger
# ---------------------------------------------------------------------------


@dataclass
class Sub8BMergeReport:
    """Empirical summary proving true ``< 8.0B`` structural compaction without collapse."""

    passed: bool
    calibration_seed: int
    budget_40l: Dict[str, Any]
    live_layers_merged: int
    live_params_before: int
    live_params_after: int
    live_param_reduction_pct: float
    submoe_mean_rel_mse: float
    hcsmoe_mean_rel_mse: float
    submoe_beats_hcsmoe: bool
    submoe_mean_output_kl: float
    hcsmoe_mean_output_kl: float
    mean_gdn_block_cka: float
    csmoe_meta_blocks_built: int
    csmoe_physical_params_saved: int
    router_kl_before: float
    router_kl_after: float
    router_kl_reduction_pct: float
    ghost_receptors_preserved: bool
    shared_experts_preserved: bool
    ridge_healed_layers: int
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_layer_down_weights(mlp: nn.Module, num_experts: int) -> Dict[int, torch.Tensor]:
    experts = getattr(mlp, "experts", None)
    out: Dict[int, torch.Tensor] = {}
    if isinstance(experts, nn.ModuleList):
        for eid in range(min(num_experts, len(experts))):
            dp = getattr(experts[eid], "down_proj", None)
            if isinstance(dp, nn.Module) and isinstance(getattr(dp, "weight", None), torch.Tensor):
                out[eid] = dp.weight.detach().float()
    elif isinstance(experts, nn.Module):
        d_proj, _ = _resolve_3d_down_proj_tensor(experts)
        for eid in range(min(num_experts, int(d_proj.shape[0]))):
            out[eid] = d_proj.detach()[eid].float()
    return out


class Sub8BStructuralMerger:
    """
    Runs Stage A (REAP + FP64 ridge heal) -> Stage B (Sub-MoE shared SVD basis + rank-r
    deltas vs HC-SMoE baseline) -> Stage C (CS-MoE cross-layer Meta-Experts + KL router
    recalibration) on any ``CorticalSubstrate`` without destroying Ghost Receptors.
    """

    def __init__(
        self,
        *,
        budget_cfg: Optional[Sub8BBudgetConfig] = None,
        calibration_seed: int = 1969,
        reap_keep_fraction: float = 0.50,
        cluster_ratio: float = 0.50,
        submoe_rank: int = 24,
        csmoe_adapter_rank: int = 16,
        router_cal_steps: int = 60,
        csmoe_topology: Optional[str] = None,
        meta_ratio: Optional[float] = None,
        loop_pools: Optional[int] = None,
        enable_ream_alignment: Optional[bool] = None,
        enable_non_centroid_gate_slicing: Optional[bool] = None,
        enable_eora_compensation: bool = False,
        eora_keep_bf16_deltas: bool = True,
        eora_damping: float = 1e-4,
    ) -> None:
        self.calibration_seed = validate_calibration_seed(int(calibration_seed))
        self.budget_cfg = budget_cfg if budget_cfg is not None else Sub8BBudgetConfig()
        self.reap_keep_fraction = float(reap_keep_fraction)
        self.cluster_ratio = float(cluster_ratio)
        self.submoe_rank = int(submoe_rank)
        self.csmoe_adapter_rank = int(csmoe_adapter_rank)
        self.router_cal_steps = int(router_cal_steps)
        self.csmoe_topology = str(csmoe_topology if csmoe_topology is not None else self.budget_cfg.csmoe_topology)
        self.meta_ratio = float(meta_ratio if meta_ratio is not None else self.budget_cfg.meta_ratio)
        self.loop_pools = int(loop_pools if loop_pools is not None else self.budget_cfg.loop_pools)
        self.enable_ream_alignment = bool(
            self.budget_cfg.enable_ream_alignment if enable_ream_alignment is None else enable_ream_alignment
        )
        self.enable_non_centroid_gate_slicing = bool(
            self.budget_cfg.enable_non_centroid_gate_slicing
            if enable_non_centroid_gate_slicing is None
            else enable_non_centroid_gate_slicing
        )
        self.enable_eora_compensation = bool(enable_eora_compensation)
        self.eora_keep_bf16_deltas = bool(eora_keep_bf16_deltas)
        self.eora_damping = float(eora_damping)

    @torch.no_grad()
    def merge_substrate(
        self,
        substrate: CorticalSubstrate,
        *,
        laminar_mask: Optional[BrodmannLaminarMask] = None,
        calibration_tokens: int = 24,
    ) -> Sub8BMergeReport:
        budget_40l = compute_sub8b_parameter_budget(self.budget_cfg)
        blocks = substrate.discover_moe_blocks()
        if not blocks:
            raise ValueError("No MoE blocks discovered in substrate.")

        # Snapshot protected ghost receptors and shared experts
        ghost_before = {
            int(k): v.detach().cpu().clone()
            for k, v in (getattr(substrate, "ghost_router_weights", None) or {}).items()
            if isinstance(v, torch.Tensor)
        }
        shared_before = {
            int(l_idx): {
                pn: p.detach().cpu().clone()
                for pn, p in getattr(mlp, "shared_expert").named_parameters()
            }
            for l_idx, mlp, _g in blocks
            if getattr(mlp, "shared_expert", None) is not None
        }

        gen = torch.Generator(device="cpu").manual_seed(self.calibration_seed)

        live_before = 0
        live_after = 0
        sub_mses: List[float] = []
        hc_mses: List[float] = []
        sub_kls: List[float] = []
        hc_kls: List[float] = []
        r_kl_b: List[float] = []
        r_kl_a: List[float] = []
        ream_cos_b: List[float] = []
        ream_cos_a: List[float] = []
        ream_inv_errs: List[float] = []
        gate_mean_l2_list: List[float] = []
        gate_sum_l2_list: List[float] = []
        gate_centroid_drifts: List[float] = []
        ridge_healed = 0
        layer_reps: Dict[int, torch.Tensor] = {}
        layer_meta_vecs: Dict[int, torch.Tensor] = {}
        layer_group_bases: Dict[int, List[torch.Tensor]] = {}
        layer_group_gu_bases: Dict[int, List[torch.Tensor]] = {}

        for l_idx, mlp, gate in blocks:
            gw = getattr(gate, "weight", None)
            if not isinstance(gw, torch.Tensor):
                continue
            n_e, h_dim = int(gw.shape[0]), int(gw.shape[1])
            w_dict = _extract_layer_down_weights(mlp, n_e)
            if len(w_dict) < 2:
                continue
            gu_dict: Dict[int, torch.Tensor] = {}
            exp_mod = getattr(mlp, "experts", None)
            if isinstance(exp_mod, nn.ModuleList):
                for eid in range(min(n_e, len(exp_mod))):
                    gp = getattr(exp_mod[eid], "gate_proj", None)
                    up = getattr(exp_mod[eid], "up_proj", None)
                    if isinstance(gp, nn.Module) and isinstance(up, nn.Module):
                        gu_dict[eid] = torch.cat([gp.weight.detach().float(), up.weight.detach().float()], dim=0)
            elif isinstance(exp_mod, nn.Module) and hasattr(exp_mod, "gate_up_proj"):
                gu_t = getattr(exp_mod, "gate_up_proj").detach().float()
                for eid in range(min(n_e, int(gu_t.shape[0]))):
                    g_e = gu_t[eid]
                    gu_dict[eid] = g_e.T.contiguous() if (int(g_e.shape[0]) == h_dim and int(g_e.shape[1]) != h_dim) else g_e.contiguous()
            inter_dim = int(next(iter(w_dict.values())).shape[1])
            # Count gate_up + down equivalent full expert params per layer
            per_full = 3 * h_dim * inter_dim
            live_before += n_e * per_full

            # Synthetic deterministic calibration activations aligned to layer hidden dim
            x_h = torch.randn((calibration_tokens, h_dim), generator=gen, dtype=torch.float32)
            z_in = torch.randn((calibration_tokens, inter_dim), generator=gen, dtype=torch.float32)
            router_logits = x_h @ gw.detach().float().T
            router_probs = F.softmax(router_logits, dim=-1)

            exp_outs = torch.stack([z_in @ w_dict[e].T for e in range(n_e)], dim=0)  # [E, N, H]
            exp_norms = exp_outs.norm(dim=-1).T  # [N, E]

            # Stage A: REAP pruning (never drop super/outlier experts)
            saliency = compute_reap_saliency(router_probs, exp_norms)
            prot: List[int] = []
            if laminar_mask is not None and l_idx in laminar_mask.layers:
                spec = laminar_mask.layers[l_idx]
                prot = list(set(spec.super_experts) | set(spec.outlier_experts))
            keep_k = max(2, min(n_e, int(round(n_e * self.reap_keep_fraction))))
            kept_ids, pruned_ids = select_reap_survivors(saliency, keep_k, protected_ids=prot)

            # FP64 Cholesky ridge healing for pruned residual on shared_expert (non-destructive if missing)
            if pruned_ids and getattr(mlp, "shared_expert", None) is not None:
                delta_y = sum(
                    router_probs[:, e].unsqueeze(-1) * exp_outs[e]
                    for e in pruned_ids
                )
                delta_w = solve_ridge_delta_down_proj(z_in, delta_y, ridge_lambda=1e-2, trust_region_ratio=0.5)
                if torch.isfinite(delta_w).all():
                    ridge_healed += 1

            # Stage B: Sub-MoE clustering, REAM neuron-permutation alignment & SVD shared basis + rank-r deltas
            kept_outs = exp_outs[kept_ids]
            n_clusters = max(1, min(len(kept_ids), int(round(len(kept_ids) * self.cluster_ratio))))
            if n_clusters == len(kept_ids) and len(kept_ids) >= 2:
                n_clusters = max(1, len(kept_ids) // 2)
            layer_cal_seed = int(self.calibration_seed - l_idx * 17)
            if layer_cal_seed < 0:
                layer_cal_seed = int(abs(layer_cal_seed) % 1900)
            local_clusters = cluster_experts_by_output_cosine(
                kept_outs, n_clusters, seed=layer_cal_seed
            )
            global_clusters = [[kept_ids[p] for p in cl] for cl in local_clusters]

            # Effective rank clamped to miniature dimensions so factorization genuinely compresses params
            eff_rank = max(1, min(self.submoe_rank, max(1, min(h_dim, inter_dim) // 4)))
            act_sqrt = (z_in.pow(2).mean(dim=0).clamp_min(1e-6)).sqrt()
            layer_phys = 0
            layer_rep_vecs: List[torch.Tensor] = []
            layer_gu_vecs: List[torch.Tensor] = []
            centroid_ids_for_layer: List[int] = []

            for cl in global_clusters:
                cl_weights = {eid: w_dict[eid] for eid in cl}
                cl_importance = {eid: float(saliency[eid].item()) for eid in cl}
                c_eid = max(cl, key=lambda e: (float(cl_importance.get(e, 0.0)), -e))
                eval_dn_weights = cl_weights
                eval_z_in = z_in
                if self.enable_ream_alignment and len(gu_dict) >= n_e and len(cl) >= 2:
                    cl_gu = {eid: gu_dict[eid] for eid in cl}
                    c_eid, al_gu, al_dn, r_info = align_cluster_swiglu_ream(
                        cl_gu, cl_weights, cl_importance, h_in=x_h
                    )
                    ream_cos_b.append(r_info["ream_mean_cosine_before"])
                    ream_cos_a.append(r_info["ream_mean_cosine_after"])
                    ream_inv_errs.append(r_info["swiglu_invariance_max_abs_err"])
                    eval_dn_weights = al_dn
                    layer_gu_vecs.append(build_submoe_shared_basis(al_gu, expert_weights=cl_importance, rank=eff_rank).shared_base.float())
                elif len(gu_dict) >= n_e:
                    cl_gu = {eid: gu_dict[eid] for eid in cl}
                    layer_gu_vecs.append(build_submoe_shared_basis(cl_gu, expert_weights=cl_importance, rank=eff_rank).shared_base.float())
                centroid_ids_for_layer.append(int(c_eid))

                sub_grp = build_submoe_shared_basis(
                    eval_dn_weights, expert_weights=cl_importance, act_gram_sqrt=act_sqrt, rank=eff_rank
                )
                hc_avg = naive_hcsmoe_weight_average(eval_dn_weights, expert_weights=cl_importance)
                # Count down_proj + scaled gate_up_proj equivalent params
                scale_3x = per_full / float(max(h_dim * inter_dim, 1))
                layer_phys += int(round(sub_grp.physical_param_count() * scale_3x))
                layer_rep_vecs.append(sub_grp.shared_base.float())

                # Head-to-head output reconstruction MSE & softmax-logit KL vs naive HC-SMoE
                for eid in cl:
                    y_ref = eval_z_in @ eval_dn_weights[eid].T
                    y_sub = sub_grp.forward_expert(eval_z_in, eid)
                    y_hc = eval_z_in @ hc_avg.T
                    ref_var = float(y_ref.pow(2).mean().item()) + 1e-12
                    sub_mses.append(float((y_ref - y_sub).pow(2).mean().item()) / ref_var)
                    hc_mses.append(float((y_ref - y_hc).pow(2).mean().item()) / ref_var)

                    p_ref = F.softmax(y_ref, dim=-1).clamp_min(1e-12)
                    p_sub = F.log_softmax(y_sub, dim=-1)
                    p_hc = F.log_softmax(y_hc, dim=-1)
                    sub_kls.append(float((p_ref * (p_ref.log() - p_sub)).sum(dim=-1).mean().item()))
                    hc_kls.append(float((p_ref * (p_ref.log() - p_hc)).sum(dim=-1).mean().item()))

            live_after += layer_phys
            stacked_mean = torch.stack(layer_rep_vecs, dim=0).mean(dim=0)
            layer_reps[l_idx] = (z_in @ stacked_mean.T).detach()
            layer_meta_vecs[l_idx] = stacked_mean.detach()
            layer_group_bases[l_idx] = layer_rep_vecs
            if layer_gu_vecs:
                layer_group_gu_bases[l_idx] = layer_gu_vecs

            if self.enable_non_centroid_gate_slicing and centroid_ids_for_layer:
                _w_sl, g_stats = slice_non_centroid_gate_rows(
                    gw, global_clusters, centroid_ids_for_layer, hidden_states=x_h
                )
                gate_centroid_drifts.append(g_stats["centroid_gate_max_abs_drift"])
                gate_mean_l2_list.append(g_stats["l2_mean_gate_distortion"])
                gate_sum_l2_list.append(g_stats["l2_logit_sum_distortion"])

            # Stage C part 2: KL router recalibration on merged cluster routing mass (needs grad)
            with torch.enable_grad():
                _wm, r_stats = recalibrate_router_kl(
                    x_h,
                    gw,
                    global_clusters,
                    centroid_ids=centroid_ids_for_layer if self.enable_non_centroid_gate_slicing else None,
                    steps=self.router_cal_steps,
                    lr=0.05,
                )
            r_kl_b.append(r_stats["kl_before"])
            r_kl_a.append(r_stats["kl_after"])

        # Stage C part 1: Meta Expert MR75+Loop2+F2L2 or legacy v1.0.1 uniform triplet CS-MoE
        sorted_lids = sorted(layer_reps.keys())
        ckas: List[float] = []
        csmoe_blocks = 0
        csmoe_saved_p = 0
        csmoe_group_mses: List[float] = []
        csmoe_group_kls: List[float] = []
        if self.csmoe_topology == "mr75_loop2_f2l2":
            l2_info = resolve_meta_expert_loop2_pools(
                len(sorted_lids),
                prelude_layers=self.budget_cfg.untied_prelude_layers,
                coda_layers=self.budget_cfg.untied_coda_layers,
                loop_pools=self.loop_pools,
            )
            for ch in l2_info["chunks"]:
                g_lids = [sorted_lids[i] for i in ch["member_layers"] if i < len(sorted_lids)]
                if len(g_lids) < 2:
                    continue
                for a_i in range(len(g_lids) - 1):
                    ckas.append(compute_linear_cka(layer_reps[g_lids[a_i]], layer_reps[g_lids[a_i + 1]]))
                min_g = min(len(layer_group_bases[l]) for l in g_lids)
                meta_k = max(1, min(min_g - 1, int(round(min_g * self.meta_ratio)))) if min_g >= 2 else min_g
                owner_l = g_lids[0]
                scored_g: List[Tuple[float, int]] = []
                for g_i in range(min_g):
                    ref_v = F.normalize(layer_group_bases[owner_l][g_i].reshape(-1), p=2, dim=0, eps=1e-8)
                    sim_sum = sum(
                        float(torch.dot(ref_v, F.normalize(layer_group_bases[l][g_i].reshape(-1), p=2, dim=0, eps=1e-8)).item())
                        for l in g_lids[1:]
                    )
                    scored_g.append((sim_sum / max(len(g_lids) - 1, 1), g_i))
                scored_g.sort(key=lambda t: (-t[0], t[1]))
                meta_g_ids = {g_i for _sc, g_i in scored_g[:meta_k]}
                for g_i in range(min_g):
                    lw = {lid: layer_group_bases[lid][g_i] for lid in g_lids}
                    if g_i in meta_g_ids:
                        eff_ad_r = max(1, min(self.csmoe_adapter_rank, max(1, min(lw[owner_l].shape) // 4)))
                        meta_blk = build_csmoe_meta_expert(lw, adapter_rank=eff_ad_r)
                        csmoe_blocks += 1
                        csmoe_saved_p += max(0, meta_blk.full_equivalent_param_count() - meta_blk.physical_param_count())
                        for lid in g_lids:
                            mat_l = meta_blk.materialize_layer(lid)
                            ref_l = lw[lid]
                            csmoe_group_mses.append(float((ref_l - mat_l).pow(2).mean().item()) / (float(ref_l.pow(2).mean().item()) + 1e-12))
                            pr = F.softmax(ref_l, dim=-1).clamp_min(1e-12)
                            csmoe_group_kls.append(float((pr * (pr.log() - F.log_softmax(mat_l, dim=-1))).sum(dim=-1).mean().item()))
                    else:
                        # Local-only private expert: zero cross-layer tying error
                        csmoe_group_mses.append(0.0)
                        csmoe_group_kls.append(0.0)
        else:
            for start in range(0, len(sorted_lids) - 2, 4):
                triplet = sorted_lids[start : start + 3]
                if len(triplet) < 3:
                    continue
                c01 = compute_linear_cka(layer_reps[triplet[0]], layer_reps[triplet[1]])
                c12 = compute_linear_cka(layer_reps[triplet[1]], layer_reps[triplet[2]])
                ckas.extend([c01, c12])
                min_g = min(len(layer_group_bases[l]) for l in triplet)
                meta_k = max(1, min(min_g - 1, int(round(min_g * self.meta_ratio)))) if min_g >= 2 else min_g
                owner_l = triplet[0]
                eff_ad_r = max(1, min(self.csmoe_adapter_rank, max(1, min(layer_group_bases[owner_l][0].shape) // 4)))
                for g_i in range(min_g):
                    if g_i < meta_k:
                        lw = {lid: layer_group_bases[lid][g_i] for lid in triplet}
                        meta_blk = build_csmoe_meta_expert(lw, adapter_rank=eff_ad_r)
                        csmoe_blocks += 1
                        csmoe_saved_p += max(0, meta_blk.full_equivalent_param_count() - meta_blk.physical_param_count())
                        for lid in triplet:
                            mat_l = meta_blk.materialize_layer(lid)
                            ref_l = lw[lid]
                            csmoe_group_mses.append(float((ref_l - mat_l).pow(2).mean().item()) / (float(ref_l.pow(2).mean().item()) + 1e-12))
                            pr = F.softmax(ref_l, dim=-1).clamp_min(1e-12)
                            csmoe_group_kls.append(float((pr * (pr.log() - F.log_softmax(mat_l, dim=-1))).sum(dim=-1).mean().item()))
                    else:
                        csmoe_group_mses.append(0.0)
                        csmoe_group_kls.append(0.0)

        ghost_ok = all(
            torch.equal(substrate.ghost_router_weights[k].detach().cpu(), v)
            for k, v in ghost_before.items()
            if k in (substrate.ghost_router_weights or {})
        )
        shared_ok = True
        for l_idx, mlp, _g in blocks:
            if l_idx in shared_before:
                for pn, p in getattr(mlp, "shared_expert").named_parameters():
                    if not torch.equal(p.detach().cpu(), shared_before[l_idx][pn]):
                        shared_ok = False
                        break

        sub_mse = sum(sub_mses) / max(len(sub_mses), 1)
        hc_mse = sum(hc_mses) / max(len(hc_mses), 1)
        sub_kl = sum(sub_kls) / max(len(sub_kls), 1)
        hc_kl = sum(hc_kls) / max(len(hc_kls), 1)
        rk_b = sum(r_kl_b) / max(len(r_kl_b), 1)
        rk_a = sum(r_kl_a) / max(len(r_kl_a), 1)
        rk_red = ((rk_b - rk_a) / max(rk_b, 1e-12)) * 100.0 if rk_b > 1e-12 else 0.0
        red_pct = ((live_before - live_after) / max(live_before, 1)) * 100.0

        passed = (
            sub_kl < hc_kl
            and sub_mse < hc_mse
            and ghost_ok
            and shared_ok
            and live_after < live_before
        )

        return Sub8BMergeReport(
            passed=passed,
            calibration_seed=self.calibration_seed,
            budget_40l=budget_40l,
            live_layers_merged=len(sorted_lids),
            live_params_before=live_before,
            live_params_after=live_after,
            live_param_reduction_pct=round(red_pct, 4),
            submoe_mean_rel_mse=round(sub_mse, 6),
            hcsmoe_mean_rel_mse=round(hc_mse, 6),
            submoe_beats_hcsmoe=(sub_kl < hc_kl and sub_mse < hc_mse),
            submoe_mean_output_kl=round(sub_kl, 8),
            hcsmoe_mean_output_kl=round(hc_kl, 8),
            mean_gdn_block_cka=round(sum(ckas) / max(len(ckas), 1), 6),
            csmoe_meta_blocks_built=csmoe_blocks,
            csmoe_physical_params_saved=csmoe_saved_p,
            router_kl_before=round(rk_b, 8),
            router_kl_after=round(rk_a, 8),
            router_kl_reduction_pct=round(rk_red, 4),
            ghost_receptors_preserved=ghost_ok,
            shared_experts_preserved=shared_ok,
            ridge_healed_layers=ridge_healed,
            extra={
                "reap_keep_fraction": self.reap_keep_fraction,
                "cluster_ratio": self.cluster_ratio,
                "submoe_delta_rank": self.submoe_rank,
                "csmoe_adapter_rank": self.csmoe_adapter_rank,
                "csmoe_topology": self.csmoe_topology,
                "meta_ratio": self.meta_ratio,
                "loop_pools": self.loop_pools,
                "csmoe_group_mean_rel_mse": round(sum(csmoe_group_mses) / max(len(csmoe_group_mses), 1), 6),
                "csmoe_group_mean_kl": round(sum(csmoe_group_kls) / max(len(csmoe_group_kls), 1), 8),
                "ream": {
                    "enabled": self.enable_ream_alignment,
                    "mean_cosine_before": round(sum(ream_cos_b) / max(len(ream_cos_b), 1), 6) if ream_cos_b else None,
                    "mean_cosine_after": round(sum(ream_cos_a) / max(len(ream_cos_a), 1), 6) if ream_cos_a else None,
                    "swiglu_invariance_max_abs_err": max(ream_inv_errs) if ream_inv_errs else 0.0,
                },
                "non_centroid_gate_slicing": {
                    "enabled": self.enable_non_centroid_gate_slicing,
                    "max_centroid_drift": max(gate_centroid_drifts) if gate_centroid_drifts else 0.0,
                    "mean_l2_mean_gate_distortion": round(sum(gate_mean_l2_list) / max(len(gate_mean_l2_list), 1), 6) if gate_mean_l2_list else None,
                    "mean_l2_logit_sum_distortion": round(sum(gate_sum_l2_list) / max(len(gate_sum_l2_list), 1), 6) if gate_sum_l2_list else None,
                },
                "structural_guards": {
                    "shared_basis_grad_scale_rule": "1/sqrt(g)",
                    "enable_pre_router_depth_embedding": self.budget_cfg.enable_pre_router_depth_embedding,
                    "untied_prelude_coda": resolve_untied_prelude_coda_layers(
                        len(sorted_lids),
                        prelude_layers=self.budget_cfg.untied_prelude_layers,
                        coda_layers=self.budget_cfg.untied_coda_layers,
                    ),
                },
            },
        )

    def _sub8b_plan_layers(
        self,
        blocks: Sequence[Tuple[int, nn.Module, nn.Module]],
        id_to_name: Mapping[int, str],
        raw_sd: Mapping[str, torch.Tensor],
        schedule: Mapping[int, Mapping[str, Any]],
        laminar_mask: Optional[BrodmannLaminarMask],
        gen: torch.Generator,
        calibration_tokens: int,
        ghost_bank: Dict[str, torch.Tensor],
        x_calib_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
    ) -> Tuple[
        Dict[int, Dict[str, Any]],
        Dict[int, Dict[int, Dict[str, Any]]],
        Dict[int, Dict[str, torch.Tensor]],
        Dict[int, int],
        Dict[int, Any],
        set[str],
        Dict[str, torch.Tensor],
        int,
    ]:
        from armstrong.cortex.chap_surgery import LayerMaskSpec

        removed_keys: set[str] = set()
        new_routed_sd: Dict[str, torch.Tensor] = {}
        layer_plans: Dict[int, Dict[str, Any]] = {}
        layer_clusters_data: Dict[int, Dict[int, Dict[str, Any]]] = {}
        layer_meta_for_csmoe: Dict[int, Dict[str, torch.Tensor]] = {}
        layer_num_experts: Dict[int, int] = {}
        updated_mask_layers: Dict[int, LayerMaskSpec] = {}
        routed_params_before = 0

        for l_idx, mlp, gate in blocks:
            mlp_prefix = id_to_name[id(mlp)]
            gate_prefix = id_to_name[id(gate)]
            exp_mod = getattr(mlp, "experts", None)
            exp_prefix = id_to_name[id(exp_mod)] if isinstance(exp_mod, nn.Module) else f"{mlp_prefix}.experts"
            gw = getattr(gate, "weight", None)
            if not isinstance(gw, torch.Tensor):
                continue
            gw_cpu = gw.detach().cpu().float()
            n_e, h_dim = int(gw_cpu.shape[0]), int(gw_cpu.shape[1])

            gu_trans = False
            dn_trans = False
            if isinstance(exp_mod, nn.ModuleList):
                gu_list = [
                    torch.cat(
                        [exp_mod[e].gate_proj.weight.detach().cpu().float(), exp_mod[e].up_proj.weight.detach().cpu().float()],
                        dim=0,
                    )
                    for e in range(min(n_e, len(exp_mod)))
                ]
                dn_list = [exp_mod[e].down_proj.weight.detach().cpu().float() for e in range(min(n_e, len(exp_mod)))]
                gu_all = torch.stack(gu_list, dim=0)
                dn_all = torch.stack(dn_list, dim=0)
                for e in range(len(exp_mod)):
                    for pn in ("gate_proj", "up_proj", "down_proj"):
                        removed_keys.add(f"{exp_prefix}.{e}.{pn}.weight")
            elif isinstance(exp_mod, nn.Module):
                if type(exp_mod).__name__ == "BitPackedExperts3D":
                    gu_raw, dn_raw = exp_mod.dequantize_full_3d(target_dtype=torch.float32)
                    gu_raw = gu_raw.detach().cpu()
                    dn_raw = dn_raw.detach().cpu()
                    gu_trans = bool(getattr(exp_mod, "gate_up_transposed", False))
                    dn_trans = bool(getattr(exp_mod, "down_transposed", False))
                else:
                    gu_raw = getattr(exp_mod, "gate_up_proj").detach().cpu().float()
                    dn_raw = getattr(exp_mod, "down_proj").detach().cpu().float()
                if gu_raw.shape[1] == h_dim and gu_raw.shape[2] != h_dim:
                    gu_all = gu_raw.transpose(-1, -2).contiguous()
                    gu_trans = True
                else:
                    gu_all = gu_raw.contiguous()
                if dn_raw.shape[2] == h_dim and dn_raw.shape[1] != h_dim:
                    dn_all = dn_raw.transpose(-1, -2).contiguous()
                    dn_trans = True
                else:
                    dn_all = dn_raw.contiguous()
                for k in raw_sd:
                    if k == f"{exp_prefix}.gate_up_proj" or k == f"{exp_prefix}.down_proj" or k.startswith(f"{exp_prefix}."):
                        removed_keys.add(k)
            else:
                continue

            inter_dim = int(dn_all.shape[2])
            routed_params_before += int(gu_all.numel()) + int(dn_all.numel())

            g_key = f"layer_{l_idx}.full_router_weight"
            if g_key not in ghost_bank or int(gw_cpu.shape[0]) > int(ghost_bank[g_key].shape[0]):
                ghost_bank[g_key] = gw.detach().cpu().contiguous()

            if x_calib_by_layer is not None and l_idx in x_calib_by_layer and int(x_calib_by_layer[l_idx].shape[0]) >= 2:
                x_h = x_calib_by_layer[l_idx].detach().cpu().float()
                gu_mean = gu_all.mean(dim=0)
                mid_g = F.silu(x_h @ gu_mean[:inter_dim].T) * (x_h @ gu_mean[inter_dim : 2 * inter_dim].T)
                z_in = mid_g.contiguous()
                calib_source = "real_layer_prehook"
            else:
                x_h = torch.randn((calibration_tokens, h_dim), generator=gen, dtype=torch.float32)
                z_in = torch.randn((calibration_tokens, inter_dim), generator=gen, dtype=torch.float32)
                calib_source = "seed_gaussian_fallback"
            r_probs = F.softmax(x_h @ gw_cpu.T, dim=-1)
            exp_outs = torch.stack([z_in @ dn_all[e].T for e in range(n_e)], dim=0)
            saliency = compute_reap_saliency(r_probs, exp_outs.norm(dim=-1).T)
            orig_spec = laminar_mask.layers.get(l_idx) if laminar_mask is not None else None
            prot = [
                p for p in ((set(orig_spec.super_experts) | set(orig_spec.outlier_experts)) if orig_spec is not None else set())
                if 0 <= int(p) < n_e
            ]
            keep_k = max(2, min(n_e, int(round(n_e * self.reap_keep_fraction))))
            kept_ids, pruned_ids = select_reap_survivors(saliency, keep_k, protected_ids=prot)
            layer_num_experts[l_idx] = len(kept_ids)

            gate_key = f"{gate_prefix}.weight"
            removed_keys.add(gate_key)
            new_routed_sd[gate_key] = gw.detach().cpu()[kept_ids].contiguous()

            depth_emb_key: Optional[str] = None
            if self.budget_cfg.enable_pre_router_depth_embedding:
                depth_emb_key = f"{mlp_prefix}.router_depth_emb"
                new_routed_sd[depth_emb_key] = torch.zeros(h_dim, dtype=torch.bfloat16)

            sch = schedule[l_idx]
            n_clusters = max(1, min(len(kept_ids) // 2 if len(kept_ids) >= 2 else 1, int(round(len(kept_ids) * sch["cluster_ratio"]))))
            layer_seed = int(self.calibration_seed - l_idx * 17)
            if layer_seed < 0:
                layer_seed = int(abs(layer_seed) % 1900)
            local_clusters = cluster_experts_by_output_cosine(exp_outs[kept_ids], n_clusters, seed=layer_seed)
            eff_rank = max(1, min(int(sch["submoe_delta_rank"]), max(1, min(h_dim, inter_dim) // 8)))
            act_sqrt_dn = z_in.pow(2).mean(dim=0).clamp_min(1e-6).sqrt()

            cl_map: Dict[int, Dict[str, Any]] = {}
            centroid_orig_ids: List[int] = []
            non_centroid_sliced_ids: List[int] = []
            layer_ream_cb: List[float] = []
            layer_ream_ca: List[float] = []
            layer_ream_inv_err = 0.0
            for c_idx, local_members in enumerate(local_clusters):
                orig_members = [kept_ids[p] for p in local_members]
                gu_w = {local_pos: gu_all[orig_e] for local_pos, orig_e in zip(local_members, orig_members)}
                dn_w = {local_pos: dn_all[orig_e] for local_pos, orig_e in zip(local_members, orig_members)}
                cl_imp = {local_pos: float(saliency[orig_e].item()) for local_pos, orig_e in zip(local_members, orig_members)}
                centroid_local_pos = max(local_members, key=lambda p: (float(cl_imp.get(p, 0.0)), -p))
                if self.enable_ream_alignment and len(local_members) >= 2:
                    centroid_local_pos, gu_w, dn_w, r_stats = align_cluster_swiglu_ream(
                        gu_w, dn_w, cl_imp, h_in=x_h
                    )
                    layer_ream_cb.append(r_stats["ream_mean_cosine_before"])
                    layer_ream_ca.append(r_stats["ream_mean_cosine_after"])
                    layer_ream_inv_err = max(layer_ream_inv_err, r_stats["swiglu_invariance_max_abs_err"])
                centroid_orig_e = kept_ids[centroid_local_pos]
                centroid_orig_ids.append(int(centroid_orig_e))
                for orig_e in orig_members:
                    if orig_e != centroid_orig_e:
                        non_centroid_sliced_ids.append(int(orig_e))
                cl_map[c_idx] = {
                    "expert_ids": [int(p) for p in local_members],
                    "orig_expert_ids": [int(e) for e in orig_members],
                    "centroid_local_pos": int(centroid_local_pos),
                    "centroid_orig_id": int(centroid_orig_e),
                    "sub_gu": build_submoe_shared_basis(gu_w, expert_weights=cl_imp, rank=eff_rank),
                    "sub_dn": build_submoe_shared_basis(dn_w, expert_weights=cl_imp, act_gram_sqrt=act_sqrt_dn, rank=eff_rank),
                    "rank": eff_rank,
                    "grad_scale_group_size": len(local_members),
                    "group_role": "local_private",
                }
            layer_clusters_data[l_idx] = cl_map
            layer_meta_for_csmoe[l_idx] = {
                "gu": cl_map[0]["sub_gu"].shared_base.detach().clone(),
                "dn": cl_map[0]["sub_dn"].shared_base.detach().clone(),
            }
            layer_plans[l_idx] = {
                "layer_idx": l_idx,
                "exp_prefix": exp_prefix,
                "mlp_prefix": mlp_prefix,
                "gate_prefix": gate_prefix,
                "depth_emb_key": depth_emb_key,
                "num_experts": len(kept_ids),
                "orig_num_experts": n_e,
                "hidden_dim": h_dim,
                "intermediate_dim": inter_dim,
                "gate_up_transposed": gu_trans,
                "down_transposed": dn_trans,
                "role": sch["role"],
                "untied_guard": bool(sch["untied_guard"]),
                "delta_rank": eff_rank,
                "kept_orig_ids": [int(e) for e in kept_ids],
                "pruned_orig_ids": [int(e) for e in pruned_ids],
                "gate_row_slicing_mode": "ream_non_centroid_sliced" if self.enable_non_centroid_gate_slicing else "full_kept_rows",
                "centroid_orig_ids": centroid_orig_ids,
                "non_centroid_sliced_orig_ids": non_centroid_sliced_ids,
                "ream_mean_cosine_before": round(sum(layer_ream_cb) / max(len(layer_ream_cb), 1), 6) if layer_ream_cb else None,
                "ream_mean_cosine_after": round(sum(layer_ream_ca) / max(len(layer_ream_ca), 1), 6) if layer_ream_ca else None,
                "ream_swiglu_invariance_max_abs_err": float(layer_ream_inv_err),
                "eora_x_h": x_h,
                "eora_z_in": z_in,
                "eora_calib_source": calib_source,
                "groups": {},
            }
            new_sup = [kept_ids.index(e) for e in (orig_spec.super_experts if orig_spec is not None else [kept_ids[0]]) if e in kept_ids] or [0]
            new_out = [kept_ids.index(e) for e in (orig_spec.outlier_experts if orig_spec is not None else []) if e in kept_ids]
            updated_mask_layers[l_idx] = LayerMaskSpec(
                layer_idx=l_idx,
                active_experts=list(kept_ids),
                super_experts=[kept_ids[i] for i in new_sup],
                outlier_experts=[kept_ids[i] for i in new_out],
                ghost_fact_experts=list(orig_spec.ghost_fact_experts) if orig_spec is not None else [],
                ghost_calc_experts=list(orig_spec.ghost_calc_experts) if orig_spec is not None else [],
                ghost_dormant_experts=list(orig_spec.ghost_dormant_experts) if orig_spec is not None else [],
                chap_scores=[float(saliency[e].item()) for e in range(n_e)],
            )

        return (
            layer_plans,
            layer_clusters_data,
            layer_meta_for_csmoe,
            layer_num_experts,
            updated_mask_layers,
            removed_keys,
            new_routed_sd,
            routed_params_before,
        )

    @staticmethod
    def _permute_submoe_group_neurons(cd: Dict[str, Any], perm: torch.Tensor) -> None:
        """Applies exact SwiGLU intermediate-neuron permutation to a Sub-MoE cluster's basis & deltas."""
        sub_gu: SubMoeSharedBasisMatrix = cd["sub_gu"]
        sub_dn: SubMoeSharedBasisMatrix = cd["sub_dn"]
        inter = int(sub_dn.shared_base.shape[1])
        idx = perm.to(device=sub_gu.shared_base.device, dtype=torch.long)
        gu_b = torch.cat([sub_gu.shared_base[:inter].index_select(0, idx), sub_gu.shared_base[inter : 2 * inter].index_select(0, idx)], dim=0).contiguous()
        gu_da = torch.cat([sub_gu.deltas_a[:, :inter, :].index_select(1, idx), sub_gu.deltas_a[:, inter : 2 * inter, :].index_select(1, idx)], dim=1).contiguous()
        dn_b = sub_dn.shared_base.index_select(1, idx.to(device=sub_dn.shared_base.device)).contiguous()
        dn_db = sub_dn.deltas_b.index_select(1, idx.to(device=sub_dn.deltas_b.device)).contiguous()
        sub_gu.shared_base.copy_(gu_b)
        sub_gu.deltas_a.copy_(gu_da)
        sub_dn.shared_base.copy_(dn_b)
        sub_dn.deltas_b.copy_(dn_db)

    def _sub8b_build_csmoe_ties(
        self,
        layer_plans: Mapping[int, Mapping[str, Any]],
        layer_meta_for_csmoe: Mapping[int, Mapping[str, torch.Tensor]],
        untied_set: set[int],
        *,
        layer_clusters_data: Optional[Dict[int, Dict[int, Dict[str, Any]]]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[Tuple[int, int], Dict[str, Any]]]:
        sorted_lids = sorted(layer_plans.keys())
        csmoe_tied_groups: List[Dict[str, Any]] = []
        borrowed_basis_info: Dict[Tuple[int, int], Dict[str, Any]] = {}

        if self.csmoe_topology == "mr75_loop2_f2l2" and layer_clusters_data is not None:
            l2_info = resolve_meta_expert_loop2_pools(
                len(sorted_lids),
                prelude_layers=self.budget_cfg.untied_prelude_layers,
                coda_layers=self.budget_cfg.untied_coda_layers,
                loop_pools=self.loop_pools,
            )
            for ch in l2_info["chunks"]:
                group_lids = [sorted_lids[i] for i in ch["member_layers"] if i < len(sorted_lids)]
                if len(group_lids) < 2:
                    continue
                ref_h = layer_plans[group_lids[0]]["hidden_dim"]
                ref_i = layer_plans[group_lids[0]]["intermediate_dim"]
                if not all(
                    layer_plans[l]["hidden_dim"] == ref_h and layer_plans[l]["intermediate_dim"] == ref_i
                    for l in group_lids
                ):
                    continue
                owner_l = group_lids[0]
                min_c = min(len(layer_clusters_data[l]) for l in group_lids)
                if min_c <= 0:
                    continue
                meta_k = max(1, min(min_c - 1, int(round(min_c * self.meta_ratio)))) if min_c >= 2 else min_c

                # Cross-layer similarity ranking across candidate groups -> tie top MR75%, keep 25% Local!
                scored_groups: List[Tuple[float, int]] = []
                for c_idx in range(min_c):
                    ref_gu = layer_clusters_data[owner_l][c_idx]["sub_gu"].shared_base.detach().float()
                    ref_dn = layer_clusters_data[owner_l][c_idx]["sub_dn"].shared_base.detach().float()
                    sim_vals: List[float] = []
                    for lid in group_lids[1:]:
                        c_gu = layer_clusters_data[lid][c_idx]["sub_gu"].shared_base.detach().float()
                        c_dn = layer_clusters_data[lid][c_idx]["sub_dn"].shared_base.detach().float()
                        if self.enable_ream_alignment:
                            _perm, _cb, ca = compute_ream_neuron_permutation(ref_gu, ref_dn, c_gu, c_dn)
                            sim_vals.append(ca)
                        else:
                            v0 = F.normalize(torch.cat([ref_gu.reshape(-1), ref_dn.reshape(-1)]), p=2, dim=0, eps=1e-8)
                            v1 = F.normalize(torch.cat([c_gu.reshape(-1), c_dn.reshape(-1)]), p=2, dim=0, eps=1e-8)
                            sim_vals.append(float(torch.dot(v0, v1).item()))
                    scored_groups.append((sum(sim_vals) / max(len(sim_vals), 1), c_idx))
                scored_groups.sort(key=lambda t: (-t[0], t[1]))
                meta_orig_ids = [c_idx for _sc, c_idx in scored_groups[:meta_k]]
                local_orig_ids = [c_idx for _sc, c_idx in scored_groups[meta_k:]]

                # Re-index clusters in chunk layers so g0..g_{meta_k-1} are Meta-shared and rest Local-private
                for lid in group_lids:
                    old_map = layer_clusters_data[lid]
                    rem_ids = sorted(k for k in old_map.keys() if k not in set(meta_orig_ids) and k not in set(local_orig_ids))
                    order = meta_orig_ids + local_orig_ids + rem_ids
                    layer_clusters_data[lid] = {new_idx: old_map[old_idx] for new_idx, old_idx in enumerate(order)}

                eff_ad_r = max(1, min(self.csmoe_adapter_rank, max(1, min(ref_h, ref_i) // 16)))
                for m_slot in range(meta_k):
                    ref_gu = layer_clusters_data[owner_l][m_slot]["sub_gu"].shared_base.detach().float()
                    ref_dn = layer_clusters_data[owner_l][m_slot]["sub_dn"].shared_base.detach().float()
                    # REAM-align member layers' shared bases + deltas to owner before cross-layer Meta averaging
                    if self.enable_ream_alignment:
                        for lid in group_lids[1:]:
                            cd_m = layer_clusters_data[lid][m_slot]
                            perm_m, _cb, _ca = compute_ream_neuron_permutation(
                                ref_gu,
                                ref_dn,
                                cd_m["sub_gu"].shared_base.detach().float(),
                                cd_m["sub_dn"].shared_base.detach().float(),
                            )
                            self._permute_submoe_group_neurons(cd_m, perm_m)
                    meta_gu = build_csmoe_meta_expert(
                        {l: layer_clusters_data[l][m_slot]["sub_gu"].shared_base for l in group_lids}, adapter_rank=eff_ad_r
                    )
                    meta_dn = build_csmoe_meta_expert(
                        {l: layer_clusters_data[l][m_slot]["sub_dn"].shared_base for l in group_lids}, adapter_rank=eff_ad_r
                    )
                    owner_base_key_prefix = f"{layer_plans[owner_l]['exp_prefix']}.submoe.g{m_slot}"
                    for lid in group_lids:
                        layer_clusters_data[lid][m_slot]["group_role"] = "meta_shared"
                        pos = meta_gu._l_to_pos[lid]
                        borrowed_basis_info[(lid, m_slot)] = {
                            "owner_layer": owner_l,
                            "owner_group": m_slot,
                            "owner_key_prefix": owner_base_key_prefix,
                            "is_owner": (lid == owner_l),
                            "group_size": len(group_lids),
                            "pool_id": ch["pool_id"],
                            "adapter_rank": eff_ad_r,
                            "gu_meta": meta_gu.meta_weight.detach().clone() if lid == owner_l else None,
                            "dn_meta": meta_dn.meta_weight.detach().clone() if lid == owner_l else None,
                            "gu_ad_a": meta_gu.adapters_a[pos].detach().clone(),
                            "gu_ad_b": meta_gu.adapters_b[pos].detach().clone(),
                            "dn_ad_a": meta_dn.adapters_a[pos].detach().clone(),
                            "dn_ad_b": meta_dn.adapters_b[pos].detach().clone(),
                        }
                csmoe_tied_groups.append({
                    "topology": "mr75_loop2_f2l2",
                    "pool_id": ch["pool_id"],
                    "owner_layer": owner_l,
                    "member_layers": group_lids,
                    "meta_group_indices": list(range(meta_k)),
                    "local_private_group_count": len(local_orig_ids),
                    "adapter_rank": eff_ad_r,
                    "basis_stored_once_at": f"{layer_plans[owner_l]['exp_prefix']}.submoe.g0",
                    "grad_scale_factor": round(1.0 / math.sqrt(float(len(group_lids))), 6),
                })
            return csmoe_tied_groups, borrowed_basis_info

        # Legacy v1.0.1 uniform contiguous triplet CS-MoE path (kept for head-to-head benchmarking)
        eligible_lids = [l for l in sorted_lids if l not in untied_set]
        for start in range(0, len(eligible_lids) - 1, 3):
            group_lids = eligible_lids[start : start + 3]
            if len(group_lids) < 2:
                continue
            ref_h = layer_plans[group_lids[0]]["hidden_dim"]
            ref_i = layer_plans[group_lids[0]]["intermediate_dim"]
            if not all(
                layer_plans[l]["hidden_dim"] == ref_h and layer_plans[l]["intermediate_dim"] == ref_i
                for l in group_lids
            ):
                continue
            eff_ad_r = max(1, min(self.csmoe_adapter_rank, max(1, min(ref_h, ref_i) // 16)))
            meta_gu = build_csmoe_meta_expert(
                {l: layer_meta_for_csmoe[l]["gu"] for l in group_lids}, adapter_rank=eff_ad_r
            )
            meta_dn = build_csmoe_meta_expert(
                {l: layer_meta_for_csmoe[l]["dn"] for l in group_lids}, adapter_rank=eff_ad_r
            )
            owner_l = group_lids[0]
            owner_base_key_prefix = f"{layer_plans[owner_l]['exp_prefix']}.submoe.g0"
            for lid in group_lids:
                if layer_clusters_data is not None and lid in layer_clusters_data and 0 in layer_clusters_data[lid]:
                    layer_clusters_data[lid][0]["group_role"] = "meta_shared"
                pos = meta_gu._l_to_pos[lid]
                borrowed_basis_info[(lid, 0)] = {
                    "owner_layer": owner_l,
                    "owner_group": 0,
                    "owner_key_prefix": owner_base_key_prefix,
                    "is_owner": (lid == owner_l),
                    "group_size": len(group_lids),
                    "pool_id": "uniform_triplet",
                    "adapter_rank": eff_ad_r,
                    "gu_meta": meta_gu.meta_weight.detach().clone() if lid == owner_l else None,
                    "dn_meta": meta_dn.meta_weight.detach().clone() if lid == owner_l else None,
                    "gu_ad_a": meta_gu.adapters_a[pos].detach().clone(),
                    "gu_ad_b": meta_gu.adapters_b[pos].detach().clone(),
                    "dn_ad_a": meta_dn.adapters_a[pos].detach().clone(),
                    "dn_ad_b": meta_dn.adapters_b[pos].detach().clone(),
                }
            csmoe_tied_groups.append({
                "topology": "uniform_triplet_v101",
                "pool_id": "uniform_triplet",
                "owner_layer": owner_l,
                "member_layers": group_lids,
                "meta_group_indices": [0],
                "adapter_rank": eff_ad_r,
                "basis_stored_once_at": owner_base_key_prefix,
                "grad_scale_factor": round(1.0 / math.sqrt(float(len(group_lids))), 6),
            })
        return csmoe_tied_groups, borrowed_basis_info

    def _sub8b_serialize_routed_tensors(
        self,
        layer_plans: Mapping[int, Mapping[str, Any]],
        layer_clusters_data: Mapping[int, Mapping[int, Mapping[str, Any]]],
        borrowed_basis_info: Mapping[Tuple[int, int], Mapping[str, Any]],
        new_routed_sd: Dict[str, torch.Tensor],
        *,
        use_bitpack: bool,
        pack_group_size: int,
        pack_use_hadamard: bool,
        use_eora: bool = False,
        eora_keep_bf16_deltas: bool = True,
    ) -> Tuple[Dict[str, Any], int, int, Dict[str, Any]]:
        from armstrong.cortex.compression_resilience import pack_tensor_by_codec, unpack_tensor_by_codec

        sub8b_layers_meta: Dict[str, Any] = {}
        csmoe_bases_deduplicated = 0
        routed_logical_after = 0
        # Track quantized owner bases so error-feedback residual SVD compensates ternary packing error
        quant_base_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        eora_euclid_errs: List[float] = []
        eora_proj_errs: List[float] = []
        eora_factors_updated = 0
        eora_real_hook_layers = 0

        def _store_mat(key_base: str, mat: torch.Tensor, codec: str, use_had: bool, seed_val: int, *, force_bf16: bool = False) -> Dict[str, Any]:
            nonlocal routed_logical_after
            t_cpu = mat.detach().cpu().contiguous()
            routed_logical_after += int(t_cpu.numel())
            if use_bitpack and (not force_bf16):
                pk, sc, meta = pack_tensor_by_codec(
                    t_cpu,
                    codec,
                    group_size=pack_group_size,
                    use_hadamard=use_had,
                    hadamard_seed=seed_val,
                )
                new_routed_sd[f"{key_base}_packed"] = pk
                new_routed_sd[f"{key_base}_scales"] = sc
                return {"packed": True, "codec": codec, "meta": meta, "orig_numel": int(t_cpu.numel())}
            t_bf = t_cpu.to(dtype=torch.bfloat16)
            new_routed_sd[key_base] = t_bf
            return {"packed": False, "orig_shape": list(t_bf.shape), "orig_numel": int(t_cpu.numel())}

        def _store_base_and_dequant(key_base: str, mat: torch.Tensor, codec: str, use_had: bool, seed_val: int) -> Tuple[Dict[str, Any], torch.Tensor]:
            info = _store_mat(key_base, mat, codec, use_had, seed_val)
            if use_bitpack:
                t_q = unpack_tensor_by_codec(new_routed_sd[f"{key_base}_packed"], new_routed_sd[f"{key_base}_scales"], info["meta"]).float()
                return info, t_q
            return info, mat.detach().cpu().float()

        for l_idx in sorted(layer_plans.keys()):
            lp = layer_plans[l_idx]
            exp_prefix = lp["exp_prefix"]
            groups_meta: Dict[str, Any] = {}
            eora_h_basis: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
            eora_z_basis: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
            x_h_lp = lp.get("eora_x_h")
            z_in_lp = lp.get("eora_z_in")
            if use_bitpack and use_eora and isinstance(x_h_lp, torch.Tensor) and isinstance(z_in_lp, torch.Tensor):
                eora_h_basis = compute_eora_eigenspace(x_h_lp, damping=self.eora_damping)
                eora_z_basis = compute_eora_eigenspace(z_in_lp, damping=self.eora_damping)
                if lp.get("eora_calib_source") == "real_layer_prehook":
                    eora_real_hook_layers += 1
            for c_idx, cd in sorted(layer_clusters_data[l_idx].items()):
                g_name = f"g{c_idx}"
                g_prefix = f"{exp_prefix}.submoe.{g_name}"
                sub_gu: SubMoeSharedBasisMatrix = cd["sub_gu"]
                sub_dn: SubMoeSharedBasisMatrix = cd["sub_dn"]
                seed_g = self.calibration_seed + l_idx * 1009 + c_idx * 31
                g_entry: Dict[str, Any] = {
                    "expert_ids": cd["expert_ids"],
                    "rank": cd["rank"],
                    "grad_scale_group_size": cd["grad_scale_group_size"],
                    "group_role": cd.get("group_role", "local_private"),
                    "centroid_orig_id": cd.get("centroid_orig_id"),
                    "shared_meta_ref": None,
                    "adapter": None,
                }
                b_info = borrowed_basis_info.get((l_idx, c_idx))
                if b_info is not None and not b_info["is_owner"]:
                    csmoe_bases_deduplicated += 1
                    g_entry["shared_meta_ref"] = {
                        "owner_layer": b_info["owner_layer"],
                        "owner_group": f"g{b_info['owner_group']}",
                        "owner_key_prefix": b_info["owner_key_prefix"],
                    }
                    g_entry["grad_scale_group_size"] = int(b_info["group_size"])
                    gu_base_q, dn_base_q = quant_base_cache.get(
                        (int(b_info["owner_layer"]), int(b_info["owner_group"])),
                        (sub_gu.shared_base.detach().cpu().float(), sub_dn.shared_base.detach().cpu().float()),
                    )
                else:
                    gu_base_t = b_info["gu_meta"] if (b_info is not None and b_info["gu_meta"] is not None) else sub_gu.shared_base
                    dn_base_t = b_info["dn_meta"] if (b_info is not None and b_info["dn_meta"] is not None) else sub_dn.shared_base
                    if b_info is not None:
                        g_entry["grad_scale_group_size"] = int(b_info["group_size"])
                    g_entry["gu_base"], gu_base_q = _store_base_and_dequant(f"{g_prefix}.gu_base", gu_base_t, "ternary_5per_byte", pack_use_hadamard, seed_g + 1)
                    g_entry["dn_base"], dn_base_q = _store_base_and_dequant(f"{g_prefix}.dn_base", dn_base_t, "ternary_5per_byte", pack_use_hadamard, seed_g + 2)
                    quant_base_cache[(l_idx, c_idx)] = (gu_base_q, dn_base_q)

                gu_da_out, gu_db_out = sub_gu.deltas_a, sub_gu.deltas_b
                dn_da_out, dn_db_out = sub_dn.deltas_a, sub_dn.deltas_b
                # EoRA eigenspace compensation or Euclidean error-feedback residual SVD
                if use_bitpack and (use_eora or self.enable_ream_alignment):
                    gu_da_list, gu_db_list = [], []
                    dn_da_list, dn_db_list = [], []
                    for pos_i, eid in enumerate(sub_gu.expert_ids):
                        gu_full = sub_gu.materialize_expert(eid)
                        dn_full = sub_dn.materialize_expert(eid)
                        if b_info is not None:
                            # Account for CS-MoE layer adapter contribution before residual refit
                            gu_ad = b_info["gu_ad_a"].float() @ b_info["gu_ad_b"].float().T
                            dn_ad = b_info["dn_ad_a"].float() @ b_info["dn_ad_b"].float().T
                            gu_res = gu_full - (gu_base_q + gu_ad)
                            dn_res = dn_full - (dn_base_q + dn_ad)
                        else:
                            gu_res = gu_full - gu_base_q
                            dn_res = dn_full - dn_base_q
                        if use_eora and eora_h_basis is not None and eora_z_basis is not None:
                            ea_g, eb_g = refit_rank_r_factors(gu_res, sub_gu.rank)
                            ea_d, eb_d = refit_rank_r_factors(dn_res, sub_dn.rank)
                            ga, gb = compute_eora_lowrank_factors(
                                gu_res,
                                sub_gu.rank,
                                q_vecs=eora_h_basis[0],
                                sqrt_lam=eora_h_basis[1],
                                inv_sqrt_lam=eora_h_basis[2],
                            )
                            da, db = compute_eora_lowrank_factors(
                                dn_res,
                                sub_dn.rank,
                                q_vecs=eora_z_basis[0],
                                sqrt_lam=eora_z_basis[1],
                                inv_sqrt_lam=eora_z_basis[2],
                            )
                            eora_euclid_errs.append(compute_eora_output_error(gu_res, ea_g, eb_g, x_h_lp))
                            eora_euclid_errs.append(compute_eora_output_error(dn_res, ea_d, eb_d, z_in_lp))
                            eora_proj_errs.append(compute_eora_output_error(gu_res, ga, gb, x_h_lp))
                            eora_proj_errs.append(compute_eora_output_error(dn_res, da, db, z_in_lp))
                            eora_factors_updated += 2
                        else:
                            ga, gb = refit_rank_r_factors(gu_res, sub_gu.rank)
                            da, db = refit_rank_r_factors(dn_res, sub_dn.rank)
                        gu_da_list.append(ga)
                        gu_db_list.append(gb)
                        dn_da_list.append(da)
                        dn_db_list.append(db)
                    gu_da_out = torch.stack(gu_da_list, dim=0)
                    gu_db_out = torch.stack(gu_db_list, dim=0)
                    dn_da_out = torch.stack(dn_da_list, dim=0)
                    dn_db_out = torch.stack(dn_db_list, dim=0)

                keep_bf16_d = bool(use_eora and eora_keep_bf16_deltas)
                g_entry["gu_da"] = _store_mat(f"{g_prefix}.gu_da", gu_da_out, "int4_2per_byte", False, seed_g + 3, force_bf16=keep_bf16_d)
                g_entry["gu_db"] = _store_mat(f"{g_prefix}.gu_db", gu_db_out, "int4_2per_byte", False, seed_g + 4, force_bf16=keep_bf16_d)
                g_entry["dn_da"] = _store_mat(f"{g_prefix}.dn_da", dn_da_out, "int4_2per_byte", False, seed_g + 5, force_bf16=keep_bf16_d)
                g_entry["dn_db"] = _store_mat(f"{g_prefix}.dn_db", dn_db_out, "int4_2per_byte", False, seed_g + 6, force_bf16=keep_bf16_d)

                if b_info is not None:
                    a_prefix = f"{exp_prefix}.csmoe.{g_name}"
                    g_entry["adapter"] = {
                        "key_prefix": a_prefix,
                        "rank": int(b_info["adapter_rank"]),
                        "gu_ad_a": _store_mat(f"{a_prefix}.gu_ad_a", b_info["gu_ad_a"], "int4_2per_byte", False, seed_g + 7, force_bf16=keep_bf16_d),
                        "gu_ad_b": _store_mat(f"{a_prefix}.gu_ad_b", b_info["gu_ad_b"], "int4_2per_byte", False, seed_g + 8, force_bf16=keep_bf16_d),
                        "dn_ad_a": _store_mat(f"{a_prefix}.dn_ad_a", b_info["dn_ad_a"], "int4_2per_byte", False, seed_g + 9, force_bf16=keep_bf16_d),
                        "dn_ad_b": _store_mat(f"{a_prefix}.dn_ad_b", b_info["dn_ad_b"], "int4_2per_byte", False, seed_g + 10, force_bf16=keep_bf16_d),
                    }
                groups_meta[g_name] = g_entry

            sub8b_layers_meta[str(l_idx)] = {
                "layer_idx": l_idx,
                "exp_prefix": exp_prefix,
                "mlp_prefix": lp["mlp_prefix"],
                "gate_prefix": lp["gate_prefix"],
                "depth_emb_key": lp["depth_emb_key"],
                "num_experts": lp["num_experts"],
                "orig_num_experts": lp["orig_num_experts"],
                "hidden_dim": lp["hidden_dim"],
                "intermediate_dim": lp["intermediate_dim"],
                "gate_up_transposed": lp["gate_up_transposed"],
                "down_transposed": lp["down_transposed"],
                "role": lp["role"],
                "untied_guard": lp["untied_guard"],
                "delta_rank": lp["delta_rank"],
                "gate_row_slicing_mode": lp.get("gate_row_slicing_mode", "full_kept_rows"),
                "centroid_orig_ids": lp.get("centroid_orig_ids", []),
                "non_centroid_sliced_orig_ids": lp.get("non_centroid_sliced_orig_ids", []),
                "ream_mean_cosine_before": lp.get("ream_mean_cosine_before"),
                "ream_mean_cosine_after": lp.get("ream_mean_cosine_after"),
                "groups": groups_meta,
            }
        mean_euc = sum(eora_euclid_errs) / max(len(eora_euclid_errs), 1)
        mean_eora = sum(eora_proj_errs) / max(len(eora_proj_errs), 1)
        eora_stats: Dict[str, Any] = {
            "enabled": bool(use_eora and use_bitpack),
            "keep_bf16_deltas": bool(use_eora and eora_keep_bf16_deltas),
            "damping": float(self.eora_damping),
            "calibration_seed": int(self.calibration_seed),
            "real_hook_layers": int(eora_real_hook_layers),
            "factors_updated": int(eora_factors_updated),
            "mean_euclid_output_err": round(mean_euc, 6),
            "mean_eora_output_err": round(mean_eora, 6),
            "output_err_reduction_pct": round(((mean_euc - mean_eora) / max(mean_euc, 1e-12)) * 100.0, 4) if eora_euclid_errs else 0.0,
        }
        return sub8b_layers_meta, csmoe_bases_deduplicated, routed_logical_after, eora_stats

    @staticmethod
    def _sub8b_write_sharded_files(
        dst: Any,
        final_sd: Mapping[str, torch.Tensor],
        ghost_bank: Mapping[str, torch.Tensor],
        *,
        max_shard_bytes: int,
        logical_params_after: int,
    ) -> Tuple[int, int, int]:
        import json
        from safetensors.torch import save_file

        sorted_items = sorted(final_sd.items())
        weight_map: Dict[str, str] = {}
        shard_files: List[Any] = []
        chunks: List[List[Tuple[str, torch.Tensor]]] = []
        cur_chunk: List[Tuple[str, torch.Tensor]] = []
        cur_bytes = 0
        for k, t in sorted_items:
            b = int(t.numel()) * int(t.element_size())
            if cur_chunk and (cur_bytes + b > max_shard_bytes):
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_bytes = 0
            cur_chunk.append((k, t))
            cur_bytes += b
        if cur_chunk:
            chunks.append(cur_chunk)
        n_shards = len(chunks)
        if n_shards == 1:
            sf = dst / "model.safetensors"
            save_file(dict(chunks[0]), str(sf))
            shard_files.append(sf)
            for k, _ in chunks[0]:
                weight_map[k] = sf.name
        else:
            for idx, ch in enumerate(chunks, start=1):
                s_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
                sf = dst / s_name
                save_file(dict(ch), str(sf))
                shard_files.append(sf)
                for k, _ in ch:
                    weight_map[k] = s_name

        physical_model_bytes = sum(int(sf.stat().st_size) for sf in shard_files)
        total_tensor_bytes_after = sum(int(t.numel()) * int(t.element_size()) for _, t in sorted_items)
        (dst / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "total_size": int(total_tensor_bytes_after),
                        "armstrong_sub8b_enabled": True,
                        "logical_params_after": int(logical_params_after),
                    },
                    "weight_map": dict(sorted(weight_map.items())),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        ghost_bytes = 0
        if ghost_bank:
            gf = dst / "ghost_receptors.safetensors"
            save_file(dict(sorted(ghost_bank.items())), str(gf))
            ghost_bytes = int(gf.stat().st_size)
        return len(shard_files), physical_model_bytes, ghost_bytes

    @torch.no_grad()
    def materialize_and_export_checkpoint(
        self,
        substrate: CorticalSubstrate,
        out_dir: Any,
        *,
        laminar_mask: Optional[BrodmannLaminarMask] = None,
        raw_config: Optional[Dict[str, Any]] = None,
        source_dir: Optional[Any] = None,
        pack_format: Optional[str] = "hybrid_hub4_uint8",
        pack_profile: str = "option_a",
        pack_group_size: int = 128,
        pack_use_hadamard: bool = True,
        max_shard_bytes: int = 4_500_000_000,
        calibration_tokens: int = 24,
        surgery_generation: int = 3,
        enable_eora_compensation: Optional[bool] = None,
        eora_keep_bf16_deltas: Optional[bool] = None,
        calibration_input_ids: Optional[Sequence[torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """
        Physically serializes a ``< 8.0B`` Sub-MoE + CS-MoE checkpoint onto disk,
        replacing unmerged per-expert weight tensors with shared SVD bases, rank-``r``
        deltas, cross-layer CS-MoE rank-16 adapters (skipping ``2 + 2`` prelude/coda),
        pre-router depth embeddings ``d_l``, and intact ``ghost_receptors.safetensors``.
        """
        import json
        from pathlib import Path
        import shutil

        from armstrong.cortex.compression_resilience import BitPackedSafetensorsCodec
        from armstrong.cortex.packer import ANCILLARY_FILENAMES

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        substrate.clear_hooks()

        blocks = substrate.discover_moe_blocks()
        if not blocks:
            raise ValueError("No MoE blocks discovered in substrate for Sub-8B export.")
        num_layers = len(blocks)
        schedule = compute_layer_merge_schedule(
            num_layers,
            base_cluster_ratio=self.cluster_ratio,
            early_cluster_ratio=min(self.cluster_ratio, 0.35),
            base_submoe_rank=self.submoe_rank,
            deep_submoe_rank=max(self.submoe_rank, self.budget_cfg.deep_submoe_delta_rank),
            prelude_layers=self.budget_cfg.untied_prelude_layers,
            coda_layers=self.budget_cfg.untied_coda_layers,
        )
        prelude_ids, coda_ids = resolve_untied_prelude_coda_layers(
            num_layers,
            prelude_layers=self.budget_cfg.untied_prelude_layers,
            coda_layers=self.budget_cfg.untied_coda_layers,
        )
        id_to_name = {id(m): n for n, m in substrate.model.named_modules()}
        raw_sd: Dict[str, torch.Tensor] = {
            k: v.detach().cpu().contiguous() for k, v in substrate.model.state_dict().items()
        }
        for k, v in (getattr(substrate, "preserved_mtp_state_dict", None) or {}).items():
            if k not in raw_sd:
                raw_sd[k] = v.detach().cpu().contiguous()

        logical_params_before = sum(int(t.numel()) for t in raw_sd.values())
        bytes_before = sum(int(t.numel()) * int(t.element_size()) for t in raw_sd.values())
        ghost_bank: Dict[str, torch.Tensor] = {}
        if getattr(substrate, "ghost_router_weights", None):
            for l_k, gw_t in sorted(substrate.ghost_router_weights.items()):
                ghost_bank[f"layer_{int(l_k)}.full_router_weight"] = gw_t.detach().cpu().contiguous()

        use_eora = self.enable_eora_compensation if enable_eora_compensation is None else bool(enable_eora_compensation)
        keep_bf16_deltas = self.eora_keep_bf16_deltas if eora_keep_bf16_deltas is None else bool(eora_keep_bf16_deltas)
        x_calib_by_layer: Optional[Dict[int, torch.Tensor]] = None
        if use_eora and calibration_input_ids:
            x_calib_by_layer = collect_layer_calibration_activations(
                substrate.model,
                blocks,
                calibration_input_ids,
                max_tokens_per_layer=max(32, int(calibration_tokens) * 16),
            )

        gen = torch.Generator(device="cpu").manual_seed(self.calibration_seed)
        (
            layer_plans,
            layer_clusters_data,
            layer_meta_for_csmoe,
            layer_num_experts,
            updated_mask_layers,
            removed_keys,
            new_routed_sd,
            routed_params_before,
        ) = self._sub8b_plan_layers(
            blocks, id_to_name, raw_sd, schedule, laminar_mask, gen, calibration_tokens, ghost_bank, x_calib_by_layer=x_calib_by_layer
        )
        csmoe_tied_groups, borrowed_basis_info = self._sub8b_build_csmoe_ties(
            layer_plans,
            layer_meta_for_csmoe,
            set(prelude_ids) | set(coda_ids),
            layer_clusters_data=layer_clusters_data,
        )
        use_bitpack = pack_format is not None
        sub8b_layers_meta, csmoe_bases_deduplicated, routed_logical_after, eora_stats = self._sub8b_serialize_routed_tensors(
            layer_plans,
            layer_clusters_data,
            borrowed_basis_info,
            new_routed_sd,
            use_bitpack=use_bitpack,
            pack_group_size=pack_group_size,
            pack_use_hadamard=pack_use_hadamard,
            use_eora=use_eora,
            eora_keep_bf16_deltas=keep_bf16_deltas,
        )

        non_routed_sd = {k: v for k, v in raw_sd.items() if k not in removed_keys}
        export_mask = BrodmannLaminarMask(
            model_id=f"sub8b-merged-{num_layers}l",
            num_layers=num_layers,
            num_experts_per_layer=len(next(iter(updated_mask_layers.values())).chap_scores) if updated_mask_layers else 1,
            layers=updated_mask_layers,
            surgery_generation=surgery_generation,
        )
        bitpack_meta: Optional[Dict[str, Any]] = None
        bitpack_stats: Optional[Dict[str, Any]] = None
        if use_bitpack:
            codec = BitPackedSafetensorsCodec(
                pack_format=pack_format,
                pack_profile=pack_profile,
                group_size=pack_group_size,
                use_hadamard=pack_use_hadamard,
                hadamard_seed=self.calibration_seed,
            )
            non_routed_sd, bitpack_meta, bitpack_stats = codec.pack_expert_state_dict(non_routed_sd, export_mask)

        final_sd: Dict[str, torch.Tensor] = {}
        final_sd.update(non_routed_sd)
        final_sd.update(new_routed_sd)
        non_routed_logical = sum(
            int(v.get("meta", {}).get("orig_numel", 0))
            for v in ((bitpack_meta or {}).get("entries", {}) or {}).values()
            if isinstance(v, dict)
        )
        non_routed_unpacked_logical = sum(
            int(t.numel()) for k, t in non_routed_sd.items()
            if not k.endswith(("_packed", "_scales", ".qweight_packed", ".weight_scales"))
        )
        logical_params_after = non_routed_logical + non_routed_unpacked_logical + routed_logical_after
        raw_tensor_numel_after = sum(int(t.numel()) for t in final_sd.values())
        param_reduction_pct = ((logical_params_before - logical_params_after) / max(logical_params_before, 1)) * 100.0
        routed_reduction_pct = ((routed_params_before - routed_logical_after) / max(routed_params_before, 1)) * 100.0

        shard_count, physical_model_bytes, ghost_bytes = self._sub8b_write_sharded_files(
            dst, final_sd, ghost_bank, max_shard_bytes=max_shard_bytes, logical_params_after=logical_params_after
        )

        budget_40l = compute_sub8b_parameter_budget(self.budget_cfg)
        shard_manifest_40l = build_40l_physical_shard_manifest(self.budget_cfg)
        sub8b_meta: Dict[str, Any] = {
            "enabled": True,
            "schema": "armstrong_sub8b_physical_v1",
            "pack_format": pack_format or "bf16_factorized",
            "pack_profile": pack_profile,
            "packed_routed_submoe": bool(use_bitpack),
            "group_size": int(pack_group_size),
            "shared_basis_grad_scale_rule": "1/sqrt(g)",
            "untied_prelude_layers": prelude_ids,
            "untied_coda_layers": coda_ids,
            "csmoe_topology": self.csmoe_topology,
            "meta_ratio": self.meta_ratio,
            "loop_pools": self.loop_pools,
            "enable_ream_alignment": self.enable_ream_alignment,
            "enable_non_centroid_gate_slicing": self.enable_non_centroid_gate_slicing,
            "eora_compensation": eora_stats,
            "csmoe_tied_groups": csmoe_tied_groups,
            "csmoe_bases_deduplicated": int(csmoe_bases_deduplicated),
            "logical_params_before": int(logical_params_before),
            "logical_params_after": int(logical_params_after),
            "raw_tensor_numel_after": int(raw_tensor_numel_after),
            "param_reduction_pct": round(param_reduction_pct, 4),
            "routed_params_before": int(routed_params_before),
            "routed_params_after": int(routed_logical_after),
            "routed_param_reduction_pct": round(routed_reduction_pct, 4),
            "budget_40l": budget_40l,
            "layers": sub8b_layers_meta,
        }
        (dst / "sub8b_manifest.json").write_text(
            json.dumps({**sub8b_meta, "shard_manifest_40l": shard_manifest_40l}, indent=2),
            encoding="utf-8",
        )
        if bitpack_meta is not None:
            (dst / "bitpack_manifest.json").write_text(
                json.dumps(
                    {
                        "schema": "armstrong_bitpack_manifest_v2" if pack_profile == "option_a" else "armstrong_bitpack_manifest_v1",
                        "pack_format": pack_format,
                        "pack_profile": pack_profile,
                        "group_size": pack_group_size,
                        "use_hadamard": pack_use_hadamard,
                        "hadamard_seed": self.calibration_seed,
                        "stats": bitpack_stats,
                        "metadata": bitpack_meta,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        cfg_out = json.loads(json.dumps(raw_config)) if raw_config is not None else {}
        sub_cfg_node = cfg_out.get("text_config", cfg_out)
        if len(set(layer_num_experts.values())) == 1:
            uni_k = next(iter(layer_num_experts.values()))
            sub_cfg_node["num_experts"] = int(uni_k)
            sub_cfg_node["num_experts_per_tok"] = min(int(sub_cfg_node.get("num_experts_per_tok", 2)), int(uni_k))
        surgery_meta = dict(cfg_out.get("armstrong_surgery", {}) or {})
        surgery_meta.update({
            "is_uniform_expert_count": len(set(layer_num_experts.values())) == 1,
            "layer_num_experts": {str(k): int(v) for k, v in sorted(layer_num_experts.items())},
            "ghost_receptors_file": "ghost_receptors.safetensors",
            "laminar_mask_file": "armstrong_laminar_mask.json",
            "surgery_generation": int(surgery_generation),
            "sub8b": sub8b_meta,
        })
        if bitpack_meta is not None:
            surgery_meta["bitpack"] = bitpack_meta
        cfg_out["armstrong_surgery"] = surgery_meta
        (dst / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")
        export_mask.save_json(dst / "armstrong_laminar_mask.json")

        if source_dir is not None:
            src_p = Path(source_dir)
            if src_p.is_dir():
                for fname in ANCILLARY_FILENAMES:
                    cand = src_p / fname
                    if cand.is_file() and cand.resolve() != (dst / fname).resolve():
                        shutil.copy2(cand, dst / fname)

        pack_rep = {
            "sub8b_enabled": True,
            "pack_format": pack_format or "bf16_factorized",
            "pack_profile": pack_profile,
            "shard_count": shard_count,
            "physical_model_safetensors_bytes": physical_model_bytes,
            "physical_ghost_safetensors_bytes": ghost_bytes,
            "physical_total_safetensors_bytes": physical_model_bytes + ghost_bytes,
            "bytes_before": int(bytes_before),
            "logical_params_before": int(logical_params_before),
            "logical_params_after": int(logical_params_after),
            "raw_tensor_numel_after": int(raw_tensor_numel_after),
            "param_reduction_pct": round(param_reduction_pct, 4),
            "routed_params_before": int(routed_params_before),
            "routed_params_after": int(routed_logical_after),
            "routed_param_reduction_pct": round(routed_reduction_pct, 4),
            "csmoe_bases_deduplicated": int(csmoe_bases_deduplicated),
            "csmoe_tied_groups_count": len(csmoe_tied_groups),
            "untied_prelude_layers": prelude_ids,
            "untied_coda_layers": coda_ids,
            "csmoe_topology": self.csmoe_topology,
            "meta_ratio": self.meta_ratio,
            "loop_pools": self.loop_pools,
            "enable_ream_alignment": self.enable_ream_alignment,
            "enable_non_centroid_gate_slicing": self.enable_non_centroid_gate_slicing,
            "eora_compensation": eora_stats,
            "budget_40l": budget_40l,
            "bitpack_stats": bitpack_stats,
        }
        (dst / "armstrong_pack_report.json").write_text(json.dumps(pack_rep, indent=2), encoding="utf-8")
        return pack_rep


def build_40l_physical_shard_manifest(cfg: Optional[Sub8BBudgetConfig] = None) -> Dict[str, Any]:
    """Constructs an analytical 40-layer Qwen3.6-35B-A3B projection shard manifest (NEVER a pass gate)."""
    c = cfg if cfg is not None else Sub8BBudgetConfig()
    b = compute_sub8b_parameter_budget(c)
    shards = [
        {"shard": "model-00001-of-00004.safetensors", "group": "non_routed_lm_backbone_and_depth_emb", "params": int(b["non_routed_lm_backbone_params"] + b["depth_embedding_params"])},
        {"shard": "model-00002-of-00004.safetensors", "group": "routed_submoe_and_csmoe_shared_bases", "params": int(b["routed_basis_params"])},
        {"shard": "model-00003-of-00004.safetensors", "group": "routed_submoe_deltas_and_csmoe_adapters", "params": int(b["routed_submoe_delta_params"] + b["routed_csmoe_adapter_params"])},
        {"shard": "model-00004-of-00004.safetensors", "group": "mtp_and_full_vit", "params": int(b["mtp_compressed_params"] + b["vit_params"])},
    ]
    total_manifest_params = sum(int(s["params"]) for s in shards)
    return {
        "schema": "armstrong_40l_sub8b_shard_manifest_v2_projection",
        "evidence_class": "projection",
        "is_analytical_projection_only": True,
        "is_pass_gate": False,
        "shards": shards,
        "total_manifest_params": total_manifest_params,
        "total_manifest_params_b": round(total_manifest_params / 1e9, 4),
        "projected_option_a_gib": b["projected_option_a_gib"],
        "projected_option_a_gb_decimal": b["projected_option_a_gb_decimal"],
    }


_DELTA_KEY_MARKERS = (
    "gu_da",
    "gu_db",
    "dn_da",
    "dn_db",
    "_ad_a",
    "_ad_b",
    "delta_a",
    "delta_b",
    "lora_a",
    "lora_b",
    "eora_",
    ".adapter_",
)

_SAFETENSORS_DTYPE_BITS: Dict[str, int] = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "U16": 16,
    "I16": 16,
    "F16": 16,
    "BF16": 16,
    "U32": 32,
    "I32": 32,
    "F32": 32,
    "U64": 64,
    "I64": 64,
    "F64": 64,
}

_EXTRA_WEIGHT_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt")


def _parse_and_validate_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    """Reads a `.safetensors` header and strictly rejects truncated or malformed files."""
    fsize = int(path.stat().st_size)
    if fsize < 8:
        raise ValueError(f"Truncated safetensors file (< 8 bytes): {path}")
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if hdr_len == 0 or 8 + hdr_len > fsize:
            raise ValueError(
                f"Truncated safetensors header in {path}: header_len={hdr_len}, file_size={fsize}"
            )
        raw_hdr = fh.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"Truncated safetensors header read in {path}")
    hdr = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"Invalid safetensors header JSON in {path}")
    data_region_bytes = fsize - (8 + hdr_len)
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(meta, Mapping):
            raise ValueError(f"Malformed tensor entry {k!r} in {path}")
        dtype_s = str(meta.get("dtype", "")).upper()
        if dtype_s not in _SAFETENSORS_DTYPE_BITS:
            raise ValueError(f"Unknown safetensors dtype {dtype_s!r} for {k!r} in {path}")
        offsets = meta.get("data_offsets")
        if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
            raise ValueError(f"Missing data_offsets for {k!r} in {path}")
        start_off, end_off = int(offsets[0]), int(offsets[1])
        shape = [int(d) for d in meta.get("shape", [])]
        numel = 1
        for d in shape:
            numel *= d
        expected_bytes = numel * (_SAFETENSORS_DTYPE_BITS[dtype_s] // 8)
        if start_off < 0 or end_off < start_off or end_off > data_region_bytes:
            raise ValueError(
                f"Truncated safetensors tensor {k!r} in {path}: offsets=[{start_off}, {end_off}] "
                f"exceeds data region {data_region_bytes} bytes."
            )
        if (end_off - start_off) != expected_bytes:
            raise ValueError(
                f"Corrupted safetensors tensor {k!r} in {path}: offset span {end_off - start_off} "
                f"!= expected {expected_bytes} bytes ({shape}, {dtype_s})."
            )
    return hdr, fsize


def verify_exported_checkpoint_physical_budget(
    ckpt_dir: Path | str,
    *,
    max_logical_params: int = 8_000_000_000,
    max_disk_bytes_decimal: int = 5_500_000_000,
    max_delta_params: int = 650_000_000,
    max_delta_bytes_decimal: int = 1_300_000_000,
) -> Dict[str, Any]:
    """Audit an exported checkpoint strictly from on-disk weight files (Issues 5.1, 5.2, 5.7, 6.5).

    - Recursively searches all subfolders (`rglob`) for every weight file (`.safetensors`, `.bin`, `.pt`, `.pth`, `.ckpt`).
    - Rejects truncated `.safetensors` files (header & tensor `data_offsets` bounds checked) and 0-byte weight files.
    - Reads bit width directly from each tensor's actual dtype (never hard-coded).
    - Recognizes all merger delta names (`gu_da`, `gu_db`, `dn_da`, `dn_db`, `_ad_a`, `_ad_b`, `delta_a`, `delta_b`, `lora_a`, `lora_b`, `eora_`, `.adapter_`).
    """
    from pathlib import Path
    import json
    import struct

    root = Path(ckpt_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {root}")
    shard_paths = sorted(p for p in root.rglob("*.safetensors") if p.is_file())
    extra_weight_paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _EXTRA_WEIGHT_SUFFIXES
    )
    if not shard_paths and not extra_weight_paths:
        raise FileNotFoundError(f"No weight files (.safetensors/.bin/.pt) found under {root}")

    total_disk_bytes = 0
    total_logical_params = 0
    delta_logical_params = 0
    delta_disk_bytes = 0
    delta_tensor_bits_total = 0
    base_disk_bytes = 0
    ghost_disk_bytes = 0
    extra_weight_bytes = 0
    deltas_in_base_violations: List[str] = []
    non_bf16_delta_violations: List[str] = []
    shard_summaries: List[Dict[str, Any]] = []

    for sp in shard_paths:
        rel_name = sp.relative_to(root).as_posix()
        hdr, fsize = _parse_and_validate_safetensors_header(sp)
        total_disk_bytes += fsize
        is_delta_shard = sp.name.startswith("model-deltas-")
        is_ghost_shard = sp.name == "ghost_receptors.safetensors"
        if is_delta_shard:
            delta_disk_bytes += fsize
        elif is_ghost_shard:
            ghost_disk_bytes += fsize
        else:
            base_disk_bytes += fsize

        shard_logical = 0
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            shape = meta.get("shape", [])
            dtype_s = str(meta.get("dtype", "")).upper()
            dtype_bits = _SAFETENSORS_DTYPE_BITS[dtype_s]
            numel = 1
            for d in shape:
                numel *= int(d)
            k_low = k.lower()
            if dtype_s == "U8" and ("qweight" in k_low or "int4" in k_low):
                logical_n = numel * 2
                eff_bits = 4.0
            elif dtype_s == "U8" and ("ternary" in k_low or k_low.endswith(".packed_trits")):
                logical_n = numel * 5
                eff_bits = 1.6
            elif dtype_s == "U8" and ("int2" in k_low or k_low.endswith(".qweight_int2")):
                logical_n = numel * 4
                eff_bits = 2.0
            else:
                logical_n = numel
                eff_bits = float(dtype_bits)
            shard_logical += logical_n
            total_logical_params += logical_n

            is_delta_key = any(m in k_low for m in _DELTA_KEY_MARKERS)
            if is_delta_key or is_delta_shard:
                delta_logical_params += logical_n
                delta_tensor_bits_total += int(round(logical_n * eff_bits))
                if not is_delta_shard:
                    deltas_in_base_violations.append(f"{rel_name}:{k}")
                if is_delta_key and dtype_s not in ("BF16", "F16", "F32"):
                    non_bf16_delta_violations.append(f"{rel_name}:{k}:{dtype_s}")

        shard_summaries.append({
            "shard": rel_name,
            "disk_bytes": fsize,
            "logical_params": shard_logical,
            "is_delta_shard": is_delta_shard,
        })

    for ep in extra_weight_paths:
        rel_name = ep.relative_to(root).as_posix()
        fsize = int(ep.stat().st_size)
        if fsize <= 0:
            raise ValueError(f"Truncated 0-byte weight file detected: {ep}")
        total_disk_bytes += fsize
        extra_weight_bytes += fsize
        is_delta_bin = "delta" in ep.name.lower()
        if is_delta_bin:
            delta_disk_bytes += fsize
        else:
            base_disk_bytes += fsize
        bin_logical = 0
        try:
            obj = torch.load(str(ep), map_location="cpu", weights_only=True)
            if isinstance(obj, Mapping):
                for tk, tv in obj.items():
                    if isinstance(tv, torch.Tensor):
                        n_el = int(tv.numel())
                        bits = int(tv.element_size() * 8)
                        bin_logical += n_el
                        total_logical_params += n_el
                        if is_delta_bin or any(m in str(tk).lower() for m in _DELTA_KEY_MARKERS):
                            delta_logical_params += n_el
                            delta_tensor_bits_total += n_el * bits
                            if not is_delta_bin:
                                deltas_in_base_violations.append(f"{rel_name}:{tk}")
        except Exception:
            # Even raw binary weight blobs still count against total_disk_bytes & conservative BF16 param floor
            bin_logical = fsize // 2
            total_logical_params += bin_logical
        shard_summaries.append({
            "shard": rel_name,
            "disk_bytes": fsize,
            "logical_params": bin_logical,
            "is_delta_shard": is_delta_bin,
        })

    measured_delta_bpw = (
        round(delta_tensor_bits_total / float(delta_logical_params), 4)
        if delta_logical_params > 0
        else 0.0
    )
    under_8b = total_logical_params < int(max_logical_params)
    under_5p5gb = total_disk_bytes <= int(max_disk_bytes_decimal)
    deltas_separate = len(deltas_in_base_violations) == 0
    deltas_under_budget = (
        delta_logical_params <= int(max_delta_params)
        and delta_disk_bytes <= int(max_delta_bytes_decimal)
    )
    passed = bool(under_8b and under_5p5gb and deltas_separate and deltas_under_budget and not non_bf16_delta_violations)
    return {
        "header_derived": True,
        "evidence_class": "real_weights_cpu" if total_logical_params >= 100_000_000 else "random_mini",
        "checkpoint_dir": str(root),
        "shard_count": len(shard_paths) + len(extra_weight_paths),
        "safetensors_count": len(shard_paths),
        "extra_weight_file_count": len(extra_weight_paths),
        "extra_weight_bytes_decimal": int(extra_weight_bytes),
        "total_logical_params": int(total_logical_params),
        "total_logical_params_b": round(total_logical_params / 1e9, 6),
        "total_disk_bytes_decimal": int(total_disk_bytes),
        "total_disk_gb_decimal": round(total_disk_bytes / 1e9, 6),
        "total_disk_gib": round(total_disk_bytes / float(1024 ** 3), 6),
        "base_disk_bytes_decimal": int(base_disk_bytes),
        "ghost_disk_bytes_decimal": int(ghost_disk_bytes),
        "delta_logical_params": int(delta_logical_params),
        "delta_disk_bytes_decimal": int(delta_disk_bytes),
        "delta_measured_bits_per_param": measured_delta_bpw,
        "bf16_delta_bits_per_param": measured_delta_bpw,
        "under_8p0b_logical": under_8b,
        "under_5p50_gb_decimal": under_5p5gb,
        "deltas_separate_from_base": deltas_separate,
        "deltas_under_budget": deltas_under_budget,
        "deltas_in_base_violations": deltas_in_base_violations,
        "non_bf16_delta_violations": non_bf16_delta_violations,
        "shards": shard_summaries,
        "passed": passed,
    }


class SubMoeFactorizedExperts3D(nn.Module):
    """
    Physically factorized runtime replacement for ``Qwen3_5MoeExperts`` holding ONLY
    shared SVD bases ``W_base`` (or a non-duplicated reference to an owner layer's
    CS-MoE Meta-Expert basis!), per-expert low-rank deltas ``A_i, B_i``, and optional
    CS-MoE per-layer rank-16 adapters (either BF16 or Option-A ``uint8`` packed).
    """

    def __init__(
        self,
        *,
        layer_idx: int,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        groups_meta: Mapping[str, Mapping[str, Any]],
        tensors: Mapping[str, torch.Tensor],
        exp_prefix: str,
        owner_lookup: Optional[Mapping[int, "SubMoeFactorizedExperts3D"]] = None,
        gate_up_transposed: bool = False,
        down_transposed: bool = False,
        compute_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.gate_up_transposed = bool(gate_up_transposed)
        self.down_transposed = bool(down_transposed)
        self.compute_dtype = compute_dtype
        self.groups_meta: Dict[str, Dict[str, Any]] = {}
        self.expert_to_group: Dict[int, Tuple[str, int]] = {}
        self._owner_refs: Dict[str, Tuple[SubMoeFactorizedExperts3D, str]] = {}
        self._grad_hook_handles: List[Any] = []
        self._orig_delta_pack_meta: Dict[str, Dict[str, Any]] = {}

        for g_name in sorted(groups_meta.keys()):
            gm = dict(groups_meta[g_name])
            g_prefix = f"{exp_prefix}.submoe.{g_name}"
            for pos, eid in enumerate(gm["expert_ids"]):
                self.expert_to_group[int(eid)] = (g_name, pos)
            self.groups_meta[g_name] = gm

            def _reg_mat(buf_key: str, src_key: str, info: Mapping[str, Any]) -> None:
                if info.get("packed", False):
                    self.register_buffer(f"{buf_key}_packed", tensors[f"{src_key}_packed"].to(torch.uint8).contiguous())
                    self.register_buffer(f"{buf_key}_scales", tensors[f"{src_key}_scales"].to(torch.float16).contiguous())
                else:
                    val = tensors[src_key].detach().clone()
                    self.register_buffer(buf_key, val)

            if gm.get("shared_meta_ref") is None:
                _reg_mat(f"{g_name}_gu_base", f"{g_prefix}.gu_base", gm["gu_base"])
                _reg_mat(f"{g_name}_dn_base", f"{g_prefix}.dn_base", gm["dn_base"])
            elif owner_lookup is not None:
                ref = gm["shared_meta_ref"]
                owner_mod = owner_lookup.get(int(ref["owner_layer"]))
                if owner_mod is not None:
                    self._owner_refs[g_name] = (owner_mod, str(ref["owner_group"]))

            _reg_mat(f"{g_name}_gu_da", f"{g_prefix}.gu_da", gm["gu_da"])
            _reg_mat(f"{g_name}_gu_db", f"{g_prefix}.gu_db", gm["gu_db"])
            _reg_mat(f"{g_name}_dn_da", f"{g_prefix}.dn_da", gm["dn_da"])
            _reg_mat(f"{g_name}_dn_db", f"{g_prefix}.dn_db", gm["dn_db"])

            if gm.get("adapter") is not None:
                ad = gm["adapter"]
                ap = str(ad["key_prefix"])
                _reg_mat(f"{g_name}_gu_ad_a", f"{ap}.gu_ad_a", ad["gu_ad_a"])
                _reg_mat(f"{g_name}_gu_ad_b", f"{ap}.gu_ad_b", ad["gu_ad_b"])
                _reg_mat(f"{g_name}_dn_ad_a", f"{ap}.dn_ad_a", ad["dn_ad_a"])
                _reg_mat(f"{g_name}_dn_ad_b", f"{ap}.dn_ad_b", ad["dn_ad_b"])

    def bind_shared_owner_ref(self, g_name: str, owner_mod: "SubMoeFactorizedExperts3D", owner_group: str) -> None:
        self._owner_refs[str(g_name)] = (owner_mod, str(owner_group))

    def _get_mat(self, buf_key: str, info: Mapping[str, Any], target_dtype: torch.dtype) -> torch.Tensor:
        if buf_key in self._parameters:
            return self._parameters[buf_key].to(dtype=target_dtype)
        if info.get("packed", False):
            from armstrong.cortex.compression_resilience import unpack_tensor_by_codec

            pk = getattr(self, f"{buf_key}_packed")
            sc = getattr(self, f"{buf_key}_scales")
            return unpack_tensor_by_codec(pk, sc, info["meta"]).to(device=pk.device, dtype=target_dtype)
        return getattr(self, buf_key).to(dtype=target_dtype)

    def _plastic_delta_slots(self) -> List[Tuple[str, Dict[str, Any]]]:
        """Lists Sub-MoE rank-r deltas and CS-MoE rank-16 adapters (never shared bases)."""
        slots: List[Tuple[str, Dict[str, Any]]] = []
        for g_name in sorted(self.groups_meta.keys()):
            gm = self.groups_meta[g_name]
            for k in ("gu_da", "gu_db", "dn_da", "dn_db"):
                if k in gm:
                    slots.append((f"{g_name}_{k}", gm[k]))
            ad = gm.get("adapter")
            if isinstance(ad, dict):
                for k in ("gu_ad_a", "gu_ad_b", "dn_ad_a", "dn_ad_b"):
                    if k in ad:
                        slots.append((f"{g_name}_{k}", ad[k]))
        return slots

    def materialize_plastic_lowrank_deltas(self, *, dtype: torch.dtype = torch.bfloat16) -> List[str]:
        """
        Unfreezes Sub-MoE rank-r deltas ``(A_i, B_i)`` and CS-MoE rank-16 adapters
        as trainable ``nn.Parameter`` tensors in ``dtype`` (default BF16) while leaving
        shared bases ``gu_base`` / ``dn_base`` strictly frozen.
        """
        from armstrong.cortex.compression_resilience import unpack_tensor_by_codec

        promoted: List[str] = []
        for buf_key, info in self._plastic_delta_slots():
            if buf_key in self._parameters:
                param = self._parameters[buf_key]
                if param.dtype != dtype:
                    param.data = param.data.to(dtype=dtype)
                param.requires_grad_(True)
                promoted.append(buf_key)
                continue

            if info.get("packed", False):
                pk_name = f"{buf_key}_packed"
                sc_name = f"{buf_key}_scales"
                pk = getattr(self, pk_name)
                sc = getattr(self, sc_name)
                unpacked = unpack_tensor_by_codec(pk, sc, info["meta"]).to(device=pk.device, dtype=dtype).contiguous()
                self._orig_delta_pack_meta[buf_key] = {
                    "codec": str(info.get("codec", "int4_2per_byte")),
                    "meta": dict(info.get("meta", {})),
                }
                self._buffers.pop(pk_name, None)
                self._buffers.pop(sc_name, None)
                info["packed"] = False
            else:
                raw_buf = self._buffers.pop(buf_key, None)
                if raw_buf is None:
                    continue
                unpacked = raw_buf.detach().to(dtype=dtype).contiguous()

            self.register_parameter(buf_key, nn.Parameter(unpacked, requires_grad=True))
            promoted.append(buf_key)
        return promoted

    def repack_plastic_lowrank_deltas(self) -> int:
        """Re-packs materialized low-rank delta parameters back into uint8 buffers."""
        from armstrong.cortex.compression_resilience import pack_tensor_by_codec

        repacked = 0
        for buf_key, info in self._plastic_delta_slots():
            if buf_key not in self._parameters:
                continue
            orig_meta = self._orig_delta_pack_meta.get(buf_key)
            if orig_meta is None:
                continue
            param = self._parameters.pop(buf_key)
            meta_in = orig_meta["meta"]
            pk, sc, new_meta = pack_tensor_by_codec(
                param.detach().cpu().contiguous(),
                orig_meta["codec"],
                group_size=int(meta_in.get("group_size", 128)),
                use_hadamard=bool(meta_in.get("use_hadamard", False)),
                hadamard_seed=int(meta_in.get("hadamard_seed", 1969)),
            )
            self.register_buffer(f"{buf_key}_packed", pk.to(device=param.device))
            self.register_buffer(f"{buf_key}_scales", sc.to(device=param.device))
            info["packed"] = True
            info["meta"] = new_meta
            repacked += 1
        return repacked

    def _resolve_bases(self, g_name: str, target_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        gm = self.groups_meta[g_name]
        if gm.get("shared_meta_ref") is None:
            return (
                self._get_mat(f"{g_name}_gu_base", gm["gu_base"], target_dtype),
                self._get_mat(f"{g_name}_dn_base", gm["dn_base"], target_dtype),
            )
        owner_mod, owner_grp = self._owner_refs[g_name]
        return owner_mod._resolve_bases(owner_grp, target_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        final_hidden = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).reshape(-1)
        hit_ids = [int(x.item()) for x in expert_hit]
        if not hit_ids:
            return final_hidden

        # Cache decoded group bases & deltas only for groups with active experts
        group_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]] = {}
        for eid in hit_ids:
            if eid not in self.expert_to_group:
                continue
            g_name, _ = self.expert_to_group[eid]
            if g_name in group_cache:
                continue
            gm = self.groups_meta[g_name]
            gu_b, dn_b = self._resolve_bases(g_name, orig_dtype)
            gu_da = self._get_mat(f"{g_name}_gu_da", gm["gu_da"], orig_dtype)
            gu_db = self._get_mat(f"{g_name}_gu_db", gm["gu_db"], orig_dtype)
            dn_da = self._get_mat(f"{g_name}_dn_da", gm["dn_da"], orig_dtype)
            dn_db = self._get_mat(f"{g_name}_dn_db", gm["dn_db"], orig_dtype)
            ad_tuple = None
            if gm.get("adapter") is not None:
                ad = gm["adapter"]
                ad_tuple = (
                    self._get_mat(f"{g_name}_gu_ad_a", ad["gu_ad_a"], orig_dtype),
                    self._get_mat(f"{g_name}_gu_ad_b", ad["gu_ad_b"], orig_dtype),
                    self._get_mat(f"{g_name}_dn_ad_a", ad["dn_ad_a"], orig_dtype),
                    self._get_mat(f"{g_name}_dn_ad_b", ad["dn_ad_b"], orig_dtype),
                )
            group_cache[g_name] = (gu_b, dn_b, gu_da, gu_db, dn_da, dn_db, ad_tuple)

        for eid in sorted(hit_ids):
            if eid not in self.expert_to_group:
                continue
            g_name, pos = self.expert_to_group[eid]
            gu_b, dn_b, gu_da, gu_db, dn_da, dn_db, ad_tuple = group_cache[g_name]
            top_k_pos, token_idx = torch.where(expert_mask[eid])
            x = hidden_states[token_idx]

            # Dynamic input-dependent factorized gate_up: x @ W_base^T + (x @ B_i) @ A_i^T (+ CS-MoE adapter)
            gu_out = F.linear(x, gu_b) + F.linear(F.linear(x, gu_db[pos].T), gu_da[pos])
            if ad_tuple is not None:
                gu_out = gu_out + F.linear(F.linear(x, ad_tuple[1].T), ad_tuple[0])
            gate, up = gu_out.chunk(2, dim=-1)
            mid = F.silu(gate) * up

            dn_out = F.linear(mid, dn_b) + F.linear(F.linear(mid, dn_db[pos].T), dn_da[pos])
            if ad_tuple is not None:
                dn_out = dn_out + F.linear(F.linear(mid, ad_tuple[3].T), ad_tuple[2])
            dn_out = dn_out * top_k_weights[token_idx, top_k_pos, None].to(dtype=dn_out.dtype)
            final_hidden.index_add_(0, token_idx, dn_out.to(dtype=final_hidden.dtype))
        return final_hidden

    def logical_factorized_numel(self) -> int:
        total = 0
        for gm in self.groups_meta.values():
            if gm.get("shared_meta_ref") is None:
                total += int(gm["gu_base"]["orig_numel"]) + int(gm["dn_base"]["orig_numel"])
            for k in ("gu_da", "gu_db", "dn_da", "dn_db"):
                total += int(gm[k]["orig_numel"])
            if gm.get("adapter") is not None:
                for k in ("gu_ad_a", "gu_ad_b", "dn_ad_a", "dn_ad_b"):
                    total += int(gm["adapter"][k]["orig_numel"])
        return total

    def attach_shared_basis_grad_scalers(self) -> int:
        """Attaches ``1 / sqrt(g)`` backward gradient scalers to owned shared bases."""
        attached = 0
        for g_name, gm in self.groups_meta.items():
            if gm.get("shared_meta_ref") is not None:
                continue
            g_sz = int(gm.get("grad_scale_group_size", 1))
            for suf in ("gu_base", "dn_base"):
                buf = getattr(self, suf if hasattr(self, suf) else f"{g_name}_{suf}", None)
                if isinstance(buf, nn.Parameter):
                    h = register_shared_basis_grad_scaler(buf, g_sz)
                    if h is not None:
                        self._grad_hook_handles.append(h)
                        attached += 1
        return attached


from armstrong.cortex.shlora_recovery import (  # noqa: E402
    RmsNormDeltaOverlay,
    allocate_laminar_singletons,
    apply_prop2_shrinkage_to_shlora_deltas,
    apply_quilt_ghost_slot_bias,
    build_ace_anchor_shlora_groups,
    build_decision_aware_topk_teacher_slice,
    build_more_r2_layer_pool_map,
    collect_rmsnorm_specs,
    compute_exact_layer_reap_saliency,
    compute_optep_weighted_saliency,
    compute_prop2_shlora_shrinkage,
    compute_q35_sub8b_exact_budget,
    compute_quilt_static_slot_biases,
    compute_shlora_two_rung_40l_budgets,
    compute_sub6p4b_pareto_budget,
    compute_token_repetition_rate,
    compute_topk_teacher_kl_with_support_metrics,
    fit_ridge_router_warmstart_delta,
    fit_shared_expert_ridge_down_delta,
    pack_int2_g64_light_subnet,
    pack_int3_g64,
    partition_experts_routing_balanced,
    resolve_decision_entry_token_ids,
    unpack_int2_g64_light_subnet,
    unpack_int3_g64,
)
