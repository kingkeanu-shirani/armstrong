"""
Project Armstrong — Two-Rung H_select ShLoRA Recovery, Untouched-Singleton Budgeting,
MTP-64 Pruning & FP64 Shared-Expert Ridge Compensation (Wave 16B).

Ring-1 AST-firewall compliant (zero ``armstrong.rsi`` imports, zero global RNG mutations,
zero broad ``except:`` blocks).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Q35_40L_PARAMS_PER_EXPERT: int = 3 * 2048 * 512  # 3,145,728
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


def compute_q35_sub8b_exact_budget(
    *,
    total_bases: int,
    bf16_delta_params: int = 0,
    mtp_retained_experts: int = 64,
    lm_head_bits: int = 8,
    mixer_bits: int = 8,
    embed_bits: int = 4,
    shared_expert_bits: int = 8,
    visual_bits: int = 4,
    mtp_routed_bits: int = 4,
    routed_base_bits: int = 4,
    group_size: int = 128,
    reserve_non_safetensors_bytes: int = 25_000_000,
    max_logical_params: int = 8_000_000_000,
    max_dir_bytes_decimal: int = 5_500_000_000,
    max_delta_params: int = 650_000_000,
    max_delta_bytes_decimal: int = 1_300_000_000,
) -> Dict[str, Any]:
    """Exact 40-layer Qwen3.6-35B-A3B header-aligned physical param & decimal-byte budget."""
    scale_bpw = 16.0 / float(max(1, int(group_size)))

    def _q_bytes(n_params: int, bits: int) -> int:
        if bits >= 16:
            return int(n_params) * 2
        return int(math.ceil(float(n_params) * (float(bits) + scale_bpw) / 8.0))

    p = Q35_40L_COMPONENT_PARAMS
    routed_base_params = int(total_bases) * Q35_40L_PARAMS_PER_EXPERT
    delta_p = max(0, int(bf16_delta_params))
    mtp_k = max(1, min(256, int(mtp_retained_experts)))
    mtp_routed_params = mtp_k * Q35_40L_PARAMS_PER_EXPERT

    non_routed_lm_params = (
        p["gdn_mixers"]
        + p["full_attn_mixers"]
        + p["embed_tokens"]
        + p["lm_head"]
        + p["shared_expert"]
        + p["router_gates"]
        + p["norms"]
    )
    mtp_params = mtp_routed_params + p["mtp_other"]
    vit_params = p["visual_vit_full"]
    ghost_params = p["ghost_receptors"]
    total_logical_params = (
        non_routed_lm_params + mtp_params + vit_params + ghost_params + routed_base_params + delta_p
    )

    vit_1d_bf16_overhead = 8_000_000 if visual_bits < 16 else 0
    bytes_mixers = _q_bytes(p["gdn_mixers"] + p["full_attn_mixers"], mixer_bits)
    bytes_embed = _q_bytes(p["embed_tokens"], embed_bits)
    bytes_lm_head = _q_bytes(p["lm_head"], lm_head_bits)
    bytes_shared = _q_bytes(p["shared_expert"], shared_expert_bits)
    bytes_routers_norms = (p["router_gates"] + p["norms"]) * 2
    bytes_vit = _q_bytes(vit_params, visual_bits) + vit_1d_bf16_overhead
    bytes_mtp = _q_bytes(mtp_routed_params, mtp_routed_bits) + p["mtp_other"] * 2
    bytes_ghost = ghost_params * 2
    bytes_routed_bases = _q_bytes(routed_base_params, routed_base_bits)
    bytes_bf16_deltas = delta_p * 2

    total_sf_bytes = (
        bytes_mixers
        + bytes_embed
        + bytes_lm_head
        + bytes_shared
        + bytes_routers_norms
        + bytes_vit
        + bytes_mtp
        + bytes_ghost
        + bytes_routed_bases
        + bytes_bf16_deltas
    )
    total_dir_est = total_sf_bytes + int(reserve_non_safetensors_bytes)
    fits = bool(
        total_logical_params < int(max_logical_params)
        and total_sf_bytes <= int(max_dir_bytes_decimal)
        and total_dir_est <= int(max_dir_bytes_decimal)
        and delta_p <= int(max_delta_params)
        and bytes_bf16_deltas <= int(max_delta_bytes_decimal)
    )
    return {
        "total_bases": int(total_bases),
        "mtp_retained_experts": int(mtp_k),
        "routed_base_params": int(routed_base_params),
        "bf16_delta_params": int(delta_p),
        "bf16_delta_bytes_decimal": int(bytes_bf16_deltas),
        "total_logical_params": int(total_logical_params),
        "total_logical_params_b": round(total_logical_params / 1e9, 6),
        "total_safetensors_bytes_decimal": int(total_sf_bytes),
        "total_safetensors_gb_decimal": round(total_sf_bytes / 1e9, 6),
        "total_dir_est_bytes_decimal": int(total_dir_est),
        "total_dir_est_gb_decimal": round(total_dir_est / 1e9, 6),
        "headroom_params": int(max_logical_params) - int(total_logical_params),
        "headroom_bytes_decimal": int(max_dir_bytes_decimal) - int(total_dir_est),
        "fits_physical_budget": fits,
    }


def compute_shlora_two_rung_40l_budgets(
    *,
    total_singletons: int = 1_240,
    mtp_retained_experts: int = 64,
    num_layers: int = 40,
    hidden_size: int = 2048,
    moe_intermediate: int = 512,
    shared_intermediate: int = 512,
) -> Dict[str, Dict[str, Any]]:
    """Computes exact 40-layer frozen-base + two-rung BF16 ShLoRA delta budgets.

    Both rungs share byte-identical frozen ``model-base-*.safetensors`` and ``ghost_receptors.safetensors``:
      - Rung 1 (~0.117B BF16 deltas): 5 routing-share-balanced ShLoRA groups/layer (r=64) +
        shared_expert LoRA (r=128) + router LoRA (r=64).
      - Rung 2 (~0.351B BF16 deltas, triggered ONLY if Rung-1 H_select PPL > 18.50):
        5 ShLoRA groups/layer (r=128) + shared_expert LoRA (r=192) + router LoRA (r=64) +
        Gated DeltaNet / Full-Attn mixer LoRA (r=128).
    """
    shlora_per_group_unit = (2 * moe_intermediate + hidden_size) + (hidden_size + moe_intermediate)
    shared_per_layer_unit = 3 * (hidden_size + shared_intermediate)
    router_per_layer_unit = hidden_size + max(1, total_singletons // max(1, num_layers))

    r1_shlora = num_layers * 5 * shlora_per_group_unit * 64
    r1_shared = num_layers * shared_per_layer_unit * 128
    r1_router = num_layers * router_per_layer_unit * 64
    r1_deltas = r1_shlora + r1_shared + r1_router

    # Mixer LoRA across 30 GDN layers (in_proj_qkv 2048->8192 + out_proj 4096->2048) & 10 Full-Attn layers (q/k/v/o)
    gdn_mixer_unit = (2048 + 8192) + (4096 + 2048)
    full_mixer_unit = (2048 + 4096) + 2 * (2048 + 512) + (4096 + 2048)
    r2_mixer = (30 * gdn_mixer_unit + 10 * full_mixer_unit) * 224
    r2_shlora = num_layers * 5 * shlora_per_group_unit * 128
    r2_shared = num_layers * shared_per_layer_unit * 192
    r2_router = num_layers * router_per_layer_unit * 64
    r2_deltas = r2_shlora + r2_shared + r2_router + r2_mixer

    b1 = compute_q35_sub8b_exact_budget(
        total_bases=total_singletons,
        bf16_delta_params=r1_deltas,
        mtp_retained_experts=mtp_retained_experts,
        visual_bits=4,
    )
    b1["rung"] = 1
    b1["shlora_rank"] = 64
    b1["shared_lora_rank"] = 128
    b1["mixer_lora_rank"] = 0

    b2 = compute_q35_sub8b_exact_budget(
        total_bases=total_singletons,
        bf16_delta_params=r2_deltas,
        mtp_retained_experts=mtp_retained_experts,
        visual_bits=4,
    )
    b2["rung"] = 2
    b2["shlora_rank"] = 128
    b2["shared_lora_rank"] = 192
    b2["mixer_lora_rank"] = 224
    return {"rung1": b1, "rung2": b2}


def allocate_laminar_singletons(
    layer_expert_counts: Mapping[int, int],
    *,
    total_singletons: int = 1_240,
    min_per_layer: int = 1,
) -> Dict[int, int]:
    """Proportional laminar allocation of untouched INT4 singletons across layers nested in winning K_l."""
    layers = sorted(int(k) for k in layer_expert_counts.keys())
    if not layers:
        return {}
    caps = {l: int(layer_expert_counts[l]) for l in layers}
    total_cap = sum(caps.values())
    target = min(int(total_singletons), total_cap)
    alloc = {l: min(caps[l], max(1, int(min_per_layer))) for l in layers}
    cur = sum(alloc.values())
    if cur < target:
        rem = target - cur
        weights = {l: max(0, caps[l] - alloc[l]) for l in layers}
        w_sum = sum(weights.values())
        if w_sum > 0:
            fracs: List[Tuple[float, int]] = []
            for l in layers:
                raw = rem * (weights[l] / float(w_sum))
                add = min(weights[l], int(math.floor(raw)))
                alloc[l] += add
                fracs.append((raw - add, l))
            leftover = target - sum(alloc.values())
            for _f, l in sorted(fracs, key=lambda x: (-x[0], x[1])):
                if leftover <= 0:
                    break
                if alloc[l] < caps[l]:
                    alloc[l] += 1
                    leftover -= 1
    elif cur > target:
        excess = cur - target
        for l in sorted(layers, key=lambda idx: -alloc[idx]):
            if excess <= 0:
                break
            drop = min(excess, max(0, alloc[l] - 1))
            alloc[l] -= drop
            excess -= drop
    return alloc


def partition_experts_routing_balanced(
    routing_shares: torch.Tensor,
    *,
    min_group_size: int = 8,
    max_group_size: int = 16,
) -> torch.Tensor:
    """Partitions surviving experts into routing-share-balanced ShLoRA groups (8-16 experts/group when k >= 16)."""
    shares = routing_shares.detach().cpu().float().reshape(-1)
    k = int(shares.numel())
    if k <= 0:
        return torch.zeros(0, dtype=torch.long)
    lo = max(1, int(min_group_size))
    hi = max(lo, int(max_group_size))
    if k <= hi:
        n_groups = 1 if k < 2 * lo else 2
    else:
        n_groups = max(2, int(math.ceil(k / float(hi))))
        while n_groups > 1 and (k // n_groups) < lo:
            n_groups -= 1
    base_cap = k // n_groups
    rem = k % n_groups
    caps = [base_cap + (1 if g < rem else 0) for g in range(n_groups)]
    loads = [0.0 for _ in range(n_groups)]
    counts = [0 for _ in range(n_groups)]
    assign = torch.zeros(k, dtype=torch.long)
    order = torch.argsort(shares, descending=True).tolist()
    for eid in order:
        avail = [g for g in range(n_groups) if counts[g] < caps[g]]
        best_g = min(avail, key=lambda g: (loads[g], counts[g], g))
        assign[eid] = best_g
        loads[best_g] += float(shares[eid].item())
        counts[best_g] += 1
    return assign


@torch.no_grad()
def compute_exact_layer_reap_saliency(
    x_in: torch.Tensor,
    gate_w: torch.Tensor,
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    *,
    top_k: int = 8,
    active_experts: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Computes exact token-averaged activation-weighted REAP saliency ``E_x[g_j(x) * ||f_j(x)||_2]``."""
    xf = x_in.detach().float().reshape(-1, int(x_in.shape[-1]))
    n_tok = max(1, int(xf.shape[0]))
    e_cnt = int(gate_w.shape[0])
    logits = F.linear(xf, gate_w.detach().float())
    if active_experts is not None and len(active_experts) < e_cnt:
        keep_m = torch.zeros(e_cnt, dtype=torch.bool, device=logits.device)
        keep_m[list(active_experts)] = True
        logits = logits.masked_fill(~keep_m.unsqueeze(0), float("-inf"))
    k_eff = min(int(top_k), e_cnt if active_experts is None else len(active_experts))
    probs = F.softmax(logits, dim=-1)
    tw, ti = torch.topk(probs, k=k_eff, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    sal = torch.zeros(e_cnt, dtype=torch.float64, device=xf.device)
    inter = int(dn_w.shape[2])
    flat_tok = torch.arange(n_tok, dtype=torch.long, device=xf.device).unsqueeze(1).expand(-1, k_eff).reshape(-1)
    flat_exp = ti.reshape(-1)
    flat_w = tw.reshape(-1)

    for eid in torch.unique(flat_exp).tolist():
        sel = flat_exp == int(eid)
        t_ids = flat_tok[sel]
        xe = xf.index_select(0, t_ids)
        gu = F.linear(xe, gu_w[int(eid)].detach().float())
        mid = F.silu(gu[:, :inter]) * gu[:, inter:]
        ye = F.linear(mid, dn_w[int(eid)].detach().float())
        sal[int(eid)] += (flat_w[sel] * ye.norm(dim=-1)).double().sum()
    return (sal / float(n_tok)).float()


@torch.no_grad()
def fit_shared_expert_ridge_down_delta(
    *,
    x_in: torch.Tensor,
    residual_target: torch.Tensor,
    shared_gate_w: torch.Tensor,
    shared_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    shared_expert_gate_w: Optional[torch.Tensor] = None,
    ridge_lambda: float = 1e-2,
    trust_region_ratio: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Closed-form FP64 Tikhonov ridge compensation on dense ``shared_expert.down_proj`` (zero added params)."""
    xf = x_in.detach().float().reshape(-1, int(x_in.shape[-1]))
    r_tgt = residual_target.detach().float().reshape(-1, int(residual_target.shape[-1]))
    gate_act = F.silu(F.linear(xf, shared_gate_w.detach().float()))
    up_act = F.linear(xf, shared_up_w.detach().float())
    z = gate_act * up_act
    if shared_expert_gate_w is not None:
        z = z * torch.sigmoid(F.linear(xf, shared_expert_gate_w.detach().float()))

    mse_before = float(r_tgt.pow(2).mean().item())
    z64 = z.double()
    r64 = r_tgt.double()
    inter = int(z64.shape[1])
    gram = z64.T @ z64
    diag_mean = float(torch.diagonal(gram).mean().item())
    lam_eff = max(1e-8, float(ridge_lambda) * max(diag_mean, 1e-8))
    rhs = z64.T @ r64
    reg = gram + lam_eff * torch.eye(inter, dtype=torch.float64, device=z64.device)
    try:
        l_chol = torch.linalg.cholesky(reg)
        delta_t = torch.cholesky_solve(rhs, l_chol)
    except RuntimeError:
        delta_t = torch.linalg.lstsq(reg, rhs).solution
    delta = delta_t.T.float()

    base_fro = float(shared_down_w.detach().float().norm().item())
    del_fro = float(delta.norm().item())
    max_fro = float(trust_region_ratio) * max(base_fro, 1e-8)
    clamped = False
    if del_fro > max_fro and del_fro > 1e-12:
        delta = delta * (max_fro / del_fro)
        del_fro = max_fro
        clamped = True

    mse_after = float((r_tgt - F.linear(z, delta)).pow(2).mean().item())
    if not math.isfinite(mse_after) or mse_after > mse_before:
        delta = torch.zeros_like(delta)
        mse_after = mse_before
        del_fro = 0.0
    red_pct = ((mse_before - mse_after) / max(mse_before, 1e-12)) * 100.0
    return delta.contiguous(), {
        "mse_before": round(mse_before, 8),
        "mse_after": round(mse_after, 8),
        "mse_reduction_pct": round(red_pct, 4),
        "delta_fro_norm": round(del_fro, 6),
        "trust_region_clamped": clamped,
    }


def init_shlora_delta_bank(
    *,
    num_layers: int,
    layer_expert_counts: Mapping[int, int],
    layer_group_assignments: Mapping[int, torch.Tensor],
    hidden_size: int,
    moe_intermediate: int,
    shared_intermediate: int,
    rung: int = 1,
    shlora_rank: Optional[int] = None,
    shared_rank: Optional[int] = None,
    router_rank: Optional[int] = None,
    mixer_specs: Optional[Mapping[str, Tuple[int, int]]] = None,
    mixer_rank: Optional[int] = None,
    seed: int = 1969,
) -> Dict[str, torch.Tensor]:
    """Creates zero-initialized (A=0, B=small deterministic) BF16 ShLoRA + shared_expert + router (+ Rung-2 mixer) deltas.

    Every emitted tensor key contains ``lora_a`` or ``lora_b`` (matching ``_DELTA_TRAINABLE_TOKENS``)
    and has dtype ``torch.bfloat16``. Initial contribution ``A @ B == 0`` preserves exact Gen-0 weights.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(rung) * 17)
    r_sh = int(shlora_rank if shlora_rank is not None else (64 if rung == 1 else 128))
    r_se = int(shared_rank if shared_rank is not None else (128 if rung == 1 else 192))
    r_rt = int(router_rank if router_rank is not None else 64)
    r_mx = int(mixer_rank if mixer_rank is not None else (0 if rung == 1 else 128))

    out: Dict[str, torch.Tensor] = {}
    for l_idx in range(int(num_layers)):
        g_assign = layer_group_assignments[l_idx]
        n_groups = int(g_assign.max().item()) + 1 if g_assign.numel() > 0 else 1
        k_l = int(layer_expert_counts[l_idx])
        r_sh_eff = max(1, min(r_sh, moe_intermediate, hidden_size))
        r_se_eff = max(1, min(r_se, shared_intermediate, hidden_size))
        r_rt_eff = max(1, min(r_rt, k_l, hidden_size))

        out[f"layers.{l_idx}.shlora.gu_lora_a"] = torch.zeros((n_groups, 2 * moe_intermediate, r_sh_eff), dtype=torch.bfloat16)
        out[f"layers.{l_idx}.shlora.gu_lora_b"] = (
            torch.randn((n_groups, r_sh_eff, hidden_size), generator=gen, dtype=torch.float32) * (0.02 / math.sqrt(r_sh_eff))
        ).to(torch.bfloat16)
        out[f"layers.{l_idx}.shlora.dn_lora_a"] = torch.zeros((n_groups, hidden_size, r_sh_eff), dtype=torch.bfloat16)
        out[f"layers.{l_idx}.shlora.dn_lora_b"] = (
            torch.randn((n_groups, r_sh_eff, moe_intermediate), generator=gen, dtype=torch.float32) * (0.02 / math.sqrt(r_sh_eff))
        ).to(torch.bfloat16)

        for proj_name, out_d, in_d in (
            ("gate", shared_intermediate, hidden_size),
            ("up", shared_intermediate, hidden_size),
            ("down", hidden_size, shared_intermediate),
        ):
            out[f"layers.{l_idx}.shared_expert.{proj_name}_lora_a"] = torch.zeros((out_d, r_se_eff), dtype=torch.bfloat16)
            out[f"layers.{l_idx}.shared_expert.{proj_name}_lora_b"] = (
                torch.randn((r_se_eff, in_d), generator=gen, dtype=torch.float32) * (0.02 / math.sqrt(r_se_eff))
            ).to(torch.bfloat16)

        out[f"layers.{l_idx}.router.gate_lora_a"] = torch.zeros((k_l, r_rt_eff), dtype=torch.bfloat16)
        out[f"layers.{l_idx}.router.gate_lora_b"] = (
            torch.randn((r_rt_eff, hidden_size), generator=gen, dtype=torch.float32) * (0.02 / math.sqrt(r_rt_eff))
        ).to(torch.bfloat16)

    if rung >= 2 and r_mx > 0 and mixer_specs:
        for m_key, (out_d, in_d) in sorted(mixer_specs.items()):
            r_eff = max(1, min(r_mx, int(out_d), int(in_d)))
            out[f"mixer.{m_key}.lora_a"] = torch.zeros((int(out_d), r_eff), dtype=torch.bfloat16)
            out[f"mixer.{m_key}.lora_b"] = (
                torch.randn((r_eff, int(in_d)), generator=gen, dtype=torch.float32) * (0.02 / math.sqrt(r_eff))
            ).to(torch.bfloat16)

    return out


class LinearLoRAOverlay(nn.Module):
    """Wraps a frozen linear projection with plastic FP32/BF16 LoRA (A @ B) delta weights."""

    def __init__(self, base_linear: nn.Module, lora_a: nn.Parameter, lora_b: nn.Parameter) -> None:
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)
        self.lora_a = lora_a
        self.lora_b = lora_b

    @property
    def weight(self) -> torch.Tensor:
        return self.base_linear.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return getattr(self.base_linear, "bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_linear(x)
        delta = F.linear(F.linear(x.to(self.lora_b.dtype), self.lora_b), self.lora_a)
        return y + delta.to(y.dtype)


class ShLoRAExpertsOverlay(nn.Module):
    """Differentiable routing-share-balanced ShLoRA overlay around frozen INT4-reconstructed MoE experts."""

    def __init__(
        self,
        base_experts: nn.Module,
        expert_to_group: torch.Tensor,
        gu_lora_a: nn.Parameter,
        gu_lora_b: nn.Parameter,
        dn_lora_a: nn.Parameter,
        dn_lora_b: nn.Parameter,
    ) -> None:
        super().__init__()
        self.base_experts = base_experts
        for p in self.base_experts.parameters():
            p.requires_grad_(False)
        self.num_experts = int(getattr(base_experts, "num_experts", int(expert_to_group.numel())))
        self.register_buffer("expert_to_group", expert_to_group.long(), persistent=False)
        self.gu_lora_a = gu_lora_a
        self.gu_lora_b = gu_lora_b
        self.dn_lora_a = dn_lora_a
        self.dn_lora_b = dn_lora_b

    @property
    def gate_up_proj(self) -> torch.Tensor:
        return self.base_experts.gate_up_proj

    @property
    def down_proj(self) -> torch.Tensor:
        return self.base_experts.down_proj

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_grad_enabled() and float(self.gu_lora_a.detach().abs().max().item()) == 0.0 and float(self.dn_lora_a.detach().abs().max().item()) == 0.0:
            return self.base_experts(hidden_states, top_k_index, top_k_weights)
        orig_dtype = hidden_states.dtype
        final_hidden = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).reshape(-1)
        gu_base = self.base_experts.gate_up_proj
        dn_base = self.base_experts.down_proj
        for eid_t in expert_hit:
            eid = int(eid_t.item())
            gid = int(self.expert_to_group[eid].item())
            top_k_pos, token_idx = torch.where(expert_mask[eid])
            x = hidden_states[token_idx]
            gu_out = F.linear(x, gu_base[eid]) + F.linear(F.linear(x.to(self.gu_lora_b.dtype), self.gu_lora_b[gid]), self.gu_lora_a[gid]).to(orig_dtype)
            gate, up = gu_out.chunk(2, dim=-1)
            mid = F.silu(gate) * up
            dn_out = F.linear(mid, dn_base[eid]) + F.linear(F.linear(mid.to(self.dn_lora_b.dtype), self.dn_lora_b[gid]), self.dn_lora_a[gid]).to(orig_dtype)
            dn_out = dn_out * top_k_weights[token_idx, top_k_pos, None].to(dn_out.dtype)
            final_hidden.index_add_(0, token_idx, dn_out.to(final_hidden.dtype))
        return final_hidden


class RouterGateLoRAOverlay(nn.Module):
    """Wraps a frozen Qwen3_5MoeTopKRouter gate with plastic LoRA delta weights."""

    def __init__(self, base_gate: nn.Module, lora_a: nn.Parameter, lora_b: nn.Parameter) -> None:
        super().__init__()
        self.base_gate = base_gate
        for p in self.base_gate.parameters():
            p.requires_grad_(False)
        self.num_experts = int(getattr(base_gate, "num_experts", base_gate.weight.shape[0]))
        self.top_k = int(getattr(base_gate, "top_k", 8))
        self.hidden_dim = int(getattr(base_gate, "hidden_dim", base_gate.weight.shape[1]))
        self.lora_a = lora_a
        self.lora_b = lora_b

    @property
    def weight(self) -> torch.Tensor:
        return self.base_gate.weight

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hs = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(hs, self.base_gate.weight)
        delta = F.linear(F.linear(hs.to(self.lora_b.dtype), self.lora_b), self.lora_a)
        logits = logits + delta.to(logits.dtype)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        top_v, top_i = torch.topk(probs, k=min(self.top_k, self.num_experts), dim=-1)
        top_v = (top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(logits.dtype)
        return logits, top_v, top_i


def collect_mixer_linear_specs(layers: Sequence[nn.Module]) -> Dict[str, Tuple[int, int]]:
    """Collects (out_features, in_features) for Rung-2 mixer LoRA targets across decoder layers."""
    specs: Dict[str, Tuple[int, int]] = {}
    for l_idx, layer in enumerate(layers):
        for blk_name, projs in (
            ("linear_attn", ("in_proj_qkv", "out_proj")),
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
        ):
            blk = getattr(layer, blk_name, None)
            if blk is None:
                continue
            for p_name in projs:
                mod = getattr(blk, p_name, None)
                if isinstance(mod, LinearLoRAOverlay):
                    mod = mod.base_linear
                if isinstance(mod, nn.Linear):
                    specs[f"layers.{l_idx}.{blk_name}.{p_name}"] = (int(mod.out_features), int(mod.in_features))
    return specs


def attach_shlora_deltas_to_model(
    model: nn.Module,
    layers: Sequence[nn.Module],
    delta_tensors: Mapping[str, torch.Tensor],
    layer_group_assignments: Mapping[int, torch.Tensor],
    *,
    device: torch.device,
    trainable: bool = False,
) -> Dict[str, nn.Parameter]:
    """Attaches ShLoRA + shared_expert + router (+ Rung-2 mixer) deltas onto a frozen model.

    Returns ``{canonical_delta_key: nn.Parameter}`` with FP32 master weights when ``trainable=True``
    and BF16 weights when ``trainable=False``. All base weights remain strictly ``requires_grad=False``.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    p_dtype = torch.float32 if trainable else torch.bfloat16
    delta_params: Dict[str, nn.Parameter] = {}

    def _mk(k: str) -> nn.Parameter:
        p = nn.Parameter(delta_tensors[k].detach().to(device=device, dtype=p_dtype).clone(), requires_grad=trainable)
        delta_params[k] = p
        return p

    for l_idx, layer in enumerate(layers):
        mlp = layer.mlp
        base_exp = mlp.experts.base_experts if isinstance(mlp.experts, ShLoRAExpertsOverlay) else mlp.experts
        k_ga = f"layers.{l_idx}.shlora.gu_lora_a"
        if k_ga in delta_tensors:
            mlp.experts = ShLoRAExpertsOverlay(
                base_exp,
                layer_group_assignments[l_idx].to(device=device),
                _mk(k_ga),
                _mk(f"layers.{l_idx}.shlora.gu_lora_b"),
                _mk(f"layers.{l_idx}.shlora.dn_lora_a"),
                _mk(f"layers.{l_idx}.shlora.dn_lora_b"),
            )
        se = getattr(mlp, "shared_expert", None)
        if se is not None:
            for p_short, attr in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
                ka = f"layers.{l_idx}.shared_expert.{p_short}_lora_a"
                if ka in delta_tensors and hasattr(se, attr):
                    cur = getattr(se, attr)
                    base_lin = cur.base_linear if isinstance(cur, LinearLoRAOverlay) else cur
                    setattr(se, attr, LinearLoRAOverlay(base_lin, _mk(ka), _mk(f"layers.{l_idx}.shared_expert.{p_short}_lora_b")))
        k_ra = f"layers.{l_idx}.router.gate_lora_a"
        if k_ra in delta_tensors:
            base_g = mlp.gate.base_gate if isinstance(mlp.gate, RouterGateLoRAOverlay) else mlp.gate
            mlp.gate = RouterGateLoRAOverlay(base_g, _mk(k_ra), _mk(f"layers.{l_idx}.router.gate_lora_b"))

        for blk_name, projs in (
            ("linear_attn", ("in_proj_qkv", "out_proj")),
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
        ):
            blk = getattr(layer, blk_name, None)
            if blk is None:
                continue
            for p_name in projs:
                ka = f"mixer.layers.{l_idx}.{blk_name}.{p_name}.lora_a"
                if ka in delta_tensors and hasattr(blk, p_name):
                    cur = getattr(blk, p_name)
                    base_lin = cur.base_linear if isinstance(cur, LinearLoRAOverlay) else cur
                    setattr(
                        blk,
                        p_name,
                        LinearLoRAOverlay(base_lin, _mk(ka), _mk(f"mixer.layers.{l_idx}.{blk_name}.{p_name}.lora_b")),
                    )
    return delta_params


def extract_shlora_delta_state_dict(delta_params: Mapping[str, nn.Parameter]) -> Dict[str, torch.Tensor]:
    """Serializes all plastic delta parameters to strictly BF16 CPU tensors for model-deltas-*.safetensors."""
    return {k: p.detach().to(dtype=torch.bfloat16).cpu().contiguous() for k, p in sorted(delta_params.items())}


__all__ = [
    "LinearLoRAOverlay",
    "Q35_40L_COMPONENT_PARAMS",
    "Q35_40L_PARAMS_PER_EXPERT",
    "RouterGateLoRAOverlay",
    "ShLoRAExpertsOverlay",
    "allocate_laminar_singletons",
    "attach_shlora_deltas_to_model",
    "collect_mixer_linear_specs",
    "compute_exact_layer_reap_saliency",
    "compute_q35_sub8b_exact_budget",
    "compute_shlora_two_rung_40l_budgets",
    "extract_shlora_delta_state_dict",
    "fit_shared_expert_ridge_down_delta",
    "init_shlora_delta_bank",
    "partition_experts_routing_balanced",
]
