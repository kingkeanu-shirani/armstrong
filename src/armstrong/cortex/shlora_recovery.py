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
    token_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Computes exact token-averaged activation-weighted REAP saliency ``E_x[g_j(x) * ||f_j(x)||_2]`` (or OptEP(w) when ``token_weights`` is passed)."""
    xf = x_in.detach().float().reshape(-1, int(x_in.shape[-1]))
    n_tok = max(1, int(xf.shape[0]))
    e_cnt = int(gate_w.shape[0])
    tw_tok: Optional[torch.Tensor] = None
    denom_tok = float(n_tok)
    if token_weights is not None:
        raw_tw = token_weights.detach().float().reshape(-1).to(device=xf.device)
        if int(raw_tw.numel()) != int(xf.shape[0]):
            raise ValueError(f"token_weights length {raw_tw.numel()} != n_tok={xf.shape[0]}")
        valid_m = raw_tw > 0.0
        n_valid = int(valid_m.sum().item())
        if n_valid == 0:
            return torch.zeros(e_cnt, dtype=torch.float32, device=xf.device)
        mean_v = raw_tw[valid_m].mean().clamp_min(1e-6)
        tw_tok = torch.where(valid_m, raw_tw / mean_v, torch.zeros_like(raw_tw))
        denom_tok = float(n_valid)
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
        prod = flat_w[sel] * ye.norm(dim=-1)
        if tw_tok is not None:
            prod = prod * tw_tok.index_select(0, t_ids)
        sal[int(eid)] += prod.double().sum()
    return (sal / denom_tok).float()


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
    joint_step0: bool = False,
    rmsnorm_specs: Optional[Mapping[str, int]] = None,
    quilt_layer_ids: Optional[Sequence[int]] = None,
    tilted_rank: int = 4,
    seed: int = 1969,
) -> Dict[str, torch.Tensor]:
    """Creates zero-initialized (A=0, B=small deterministic) BF16 ShLoRA + shared_expert + router (+ Rung-2/step-0 mixer, router row-KD, RMSNorm & rank-4 tilted-novice) deltas.

    Every emitted tensor key contains ``lora_a``, ``lora_b``, or ``delta_a`` (matching ``_DELTA_TRAINABLE_TOKENS``)
    and has dtype ``torch.bfloat16``. Initial contribution ``A @ B == 0`` preserves exact Gen-0 weights.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(rung) * 17)
    r_sh = int(shlora_rank if shlora_rank is not None else (128 if (rung >= 2 or joint_step0) else 64))
    r_se = int(shared_rank if shared_rank is not None else (192 if rung >= 2 else 128))
    r_rt = int(router_rank if router_rank is not None else 64)
    r_mx = int(mixer_rank if mixer_rank is not None else (128 if joint_step0 else (0 if rung == 1 else 128)))
    r_tl = max(1, min(int(tilted_rank), int(hidden_size)))
    quilt_set = {int(x) for x in (quilt_layer_ids or ())}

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

        if joint_step0:
            out[f"layers.{l_idx}.router.row_kd_delta_a"] = torch.zeros((k_l, hidden_size), dtype=torch.bfloat16)
            if l_idx in quilt_set:
                out[f"layers.{l_idx}.quilt_tilted.lora_a"] = torch.zeros((hidden_size, r_tl), dtype=torch.bfloat16)
                out[f"layers.{l_idx}.quilt_tilted.lora_b"] = (
                    torch.randn((r_tl, hidden_size), generator=gen, dtype=torch.float32) * (0.02 / math.sqrt(r_tl))
                ).to(torch.bfloat16)

    if joint_step0 and rmsnorm_specs:
        for n_key, n_dim in sorted(rmsnorm_specs.items()):
            out[f"rmsnorm.{n_key}.delta_a"] = torch.zeros((int(n_dim),), dtype=torch.bfloat16)

    if (rung >= 2 or joint_step0) and r_mx > 0 and mixer_specs:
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


class RmsNormDeltaOverlay(nn.Module):
    """Wraps a frozen 1D RMSNorm layer with a plastic additive scale delta ``(1 + delta_a)``."""

    def __init__(self, base_norm: nn.Module, delta_a: nn.Parameter) -> None:
        super().__init__()
        self.base_norm = base_norm
        for p in self.base_norm.parameters():
            p.requires_grad_(False)
        self.delta_a = delta_a

    @property
    def weight(self) -> Optional[torch.Tensor]:
        return getattr(self.base_norm, "weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_norm(x)
        return y * (1.0 + self.delta_a.to(device=y.device, dtype=y.dtype))


class ShLoRAExpertsOverlay(nn.Module):
    """Differentiable group-batched routing-share-balanced ShLoRA overlay with optional Prop-2 shrinkage ``w_g``."""

    def __init__(
        self,
        base_experts: nn.Module,
        expert_to_group: torch.Tensor,
        gu_lora_a: nn.Parameter,
        gu_lora_b: nn.Parameter,
        dn_lora_a: nn.Parameter,
        dn_lora_b: nn.Parameter,
        group_shrinkage: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.base_experts = base_experts
        for p in self.base_experts.parameters():
            p.requires_grad_(False)
        self.num_experts = int(getattr(base_experts, "num_experts", int(expert_to_group.numel())))
        n_groups = int(gu_lora_a.shape[0])
        self.register_buffer("expert_to_group", expert_to_group.long(), persistent=False)
        self.register_buffer(
            "group_shrinkage",
            (group_shrinkage.detach().float().clone() if group_shrinkage is not None else torch.ones((n_groups,), dtype=torch.float32)),
            persistent=False,
        )
        self.register_buffer("group_token_counts", torch.zeros((n_groups,), dtype=torch.float64), persistent=False)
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

    def reset_group_token_counts(self) -> None:
        self.group_token_counts.zero_()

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
        g_scale = self.group_shrinkage.to(device=hidden_states.device, dtype=orig_dtype)
        # Group-batched ShLoRA dispatch: compute group delta once per active expert-group slice
        by_group: Dict[int, List[Tuple[int, torch.Tensor, torch.Tensor]]] = {}
        for eid_t in expert_hit:
            eid = int(eid_t.item())
            gid = int(self.expert_to_group[eid].item())
            top_k_pos, token_idx = torch.where(expert_mask[eid])
            if token_idx.numel() > 0:
                by_group.setdefault(gid, []).append((eid, top_k_pos, token_idx))
        for gid, entries in by_group.items():
            wg = g_scale[gid]
            all_tok = torch.cat([t for _, _, t in entries], dim=0)
            if self.training:
                with torch.no_grad():
                    self.group_token_counts[gid] += float(all_tok.numel())
            x_g = hidden_states[all_tok]
            gu_delta_g = (F.linear(F.linear(x_g.to(self.gu_lora_b.dtype), self.gu_lora_b[gid]), self.gu_lora_a[gid]).to(orig_dtype)) * wg
            mids: List[torch.Tensor] = []
            all_pos_w: List[torch.Tensor] = []
            offset = 0
            for eid, top_k_pos, token_idx in entries:
                n_e = int(token_idx.numel())
                x_e = x_g[offset : offset + n_e]
                gu_out = F.linear(x_e, gu_base[eid]) + gu_delta_g[offset : offset + n_e]
                gate, up = gu_out.chunk(2, dim=-1)
                mids.append(F.silu(gate) * up)
                all_pos_w.append(top_k_weights[token_idx, top_k_pos, None].to(orig_dtype))
                offset += n_e
            mid_g = torch.cat(mids, dim=0)
            dn_delta_g = (F.linear(F.linear(mid_g.to(self.dn_lora_b.dtype), self.dn_lora_b[gid]), self.dn_lora_a[gid]).to(orig_dtype)) * wg
            offset = 0
            for idx_e, (eid, _top_k_pos, token_idx) in enumerate(entries):
                n_e = int(token_idx.numel())
                dn_out = (F.linear(mids[idx_e], dn_base[eid]) + dn_delta_g[offset : offset + n_e]) * all_pos_w[idx_e]
                final_hidden.index_add_(0, token_idx, dn_out.to(final_hidden.dtype))
                offset += n_e
        return final_hidden


class RouterGateLoRAOverlay(nn.Module):
    """Wraps a frozen Qwen3_5MoeTopKRouter gate with plastic LoRA + optional BF16 row-wise KD delta."""

    def __init__(
        self,
        base_gate: nn.Module,
        lora_a: nn.Parameter,
        lora_b: nn.Parameter,
        row_kd_delta_a: Optional[nn.Parameter] = None,
    ) -> None:
        super().__init__()
        self.base_gate = base_gate
        for p in self.base_gate.parameters():
            p.requires_grad_(False)
        self.num_experts = int(getattr(base_gate, "num_experts", base_gate.weight.shape[0]))
        self.top_k = int(getattr(base_gate, "top_k", 8))
        self.hidden_dim = int(getattr(base_gate, "hidden_dim", base_gate.weight.shape[1]))
        self.lora_a = lora_a
        self.lora_b = lora_b
        self.row_kd_delta_a = row_kd_delta_a

    @property
    def weight(self) -> torch.Tensor:
        return self.base_gate.weight

    def compute_delta_logits(self, hs: torch.Tensor) -> torch.Tensor:
        delta = F.linear(F.linear(hs.to(self.lora_b.dtype), self.lora_b), self.lora_a)
        if self.row_kd_delta_a is not None:
            delta = delta + F.linear(hs.to(self.row_kd_delta_a.dtype), self.row_kd_delta_a)
        return delta

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hs = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(hs, self.base_gate.weight)
        delta = self.compute_delta_logits(hs)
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


def collect_rmsnorm_specs(layers: Sequence[nn.Module]) -> Dict[str, int]:
    """Collects hidden dimensions for 1D RMSNorm scale deltas across decoder layers."""
    specs: Dict[str, int] = {}
    for l_idx, layer in enumerate(layers):
        for attr in ("input_layernorm", "post_attention_layernorm"):
            mod = getattr(layer, attr, None)
            if isinstance(mod, RmsNormDeltaOverlay):
                mod = mod.base_norm
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 1:
                specs[f"layers.{l_idx}.{attr}"] = int(w.numel())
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
    """Attaches ShLoRA + shared_expert + router/row-KD + RMSNorm + QUILT tilted-novice (+ mixer) deltas onto a frozen model.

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
            k_rkd = f"layers.{l_idx}.router.row_kd_delta_a"
            rkd_p = _mk(k_rkd) if k_rkd in delta_tensors else None
            mlp.gate = RouterGateLoRAOverlay(base_g, _mk(k_ra), _mk(f"layers.{l_idx}.router.gate_lora_b"), row_kd_delta_a=rkd_p)

        k_ta = f"layers.{l_idx}.quilt_tilted.lora_a"
        if isinstance(mlp, QuiltMlpOverlay) and k_ta in delta_tensors and f"layers.{l_idx}.quilt_tilted.lora_b" in delta_tensors:
            mlp.attach_tilted_novice_lora(_mk(k_ta), _mk(f"layers.{l_idx}.quilt_tilted.lora_b"))

        for n_attr in ("input_layernorm", "post_attention_layernorm"):
            kn = f"rmsnorm.layers.{l_idx}.{n_attr}.delta_a"
            if kn in delta_tensors and hasattr(layer, n_attr):
                cur_n = getattr(layer, n_attr)
                base_n = cur_n.base_norm if isinstance(cur_n, RmsNormDeltaOverlay) else cur_n
                setattr(layer, n_attr, RmsNormDeltaOverlay(base_n, _mk(kn)))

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
    "QuiltMlpOverlay",
    "RmsNormDeltaOverlay",
    "RouterGateLoRAOverlay",
    "ShLoRAExpertsOverlay",
    "accumulate_quilt_slot_bias_stats",
    "allocate_laminar_singletons",
    "apply_prop2_shrinkage_to_shlora_deltas",
    "apply_quilt_ghost_slot_bias",
    "attach_shlora_deltas_to_model",
    "build_ace_anchor_shlora_groups",
    "build_decision_aware_topk_teacher_slice",
    "build_more_r2_layer_pool_map",
    "collect_mixer_linear_specs",
    "collect_rmsnorm_specs",
    "compute_exact_layer_reap_saliency",
    "compute_optep_weighted_saliency",
    "compute_prop2_shlora_shrinkage",
    "compute_q35_sub8b_exact_budget",
    "compute_quilt_static_slot_biases",
    "compute_shlora_two_rung_40l_budgets",
    "compute_sub6p4b_pareto_budget",
    "compute_token_repetition_rate",
    "compute_topk_teacher_kl_with_support_metrics",
    "extract_shlora_delta_state_dict",
    "fit_ridge_router_warmstart_delta",
    "fit_shared_expert_ridge_down_delta",
    "init_shlora_delta_bank",
    "pack_int2_g64_light_subnet",
    "pack_int3_g64",
    "partition_experts_routing_balanced",
    "resolve_decision_entry_token_ids",
    "unpack_int2_g64_light_subnet",
    "unpack_int3_g64",
]


def compute_optep_weighted_saliency(
    reap_per_token: torch.Tensor,
    token_rare_weights: torch.Tensor,
    *,
    rare_power: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """OptEP(w) / PEEP rare-token-weighted expert saliency (``rare_power=0`` == baseline REAP)."""
    rpt = reap_per_token.detach().float()
    if rpt.ndim != 2:
        raise ValueError(f"reap_per_token must be [T, E], got {tuple(rpt.shape)}")
    tw = token_rare_weights.detach().float().reshape(-1).clamp_min(eps)
    if int(tw.numel()) != int(rpt.shape[0]):
        raise ValueError(f"token_rare_weights length {tw.numel()} != T={rpt.shape[0]}")
    w = tw.pow(float(rare_power)) if float(rare_power) != 0.0 else torch.ones_like(tw)
    w = w / w.mean().clamp_min(eps)
    return (rpt * w.unsqueeze(1)).mean(dim=0)


@torch.no_grad()
def compute_quilt_static_slot_biases(
    x_in: torch.Tensor,
    gate_w: torch.Tensor,
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    pruned_experts: Sequence[int],
    *,
    top_k: int = 8,
) -> torch.Tensor:
    """Computes QUILT calibration-mean static slot biases ``b_e = E_x[f_e(x) | e routed]``."""
    xf = x_in.detach().float().reshape(-1, int(x_in.shape[-1]))
    pruned = [int(e) for e in pruned_experts]
    h_dim = int(xf.shape[1])
    if not pruned or int(xf.shape[0]) == 0:
        return torch.zeros((len(pruned), h_dim), dtype=torch.bfloat16, device=xf.device)

    logits = F.linear(xf, gate_w.detach().float())
    probs = F.softmax(logits, dim=-1)
    _, top_i = torch.topk(probs, k=min(int(top_k), int(gate_w.shape[0])), dim=-1)
    inter = int(dn_w.shape[2])
    biases = torch.zeros((len(pruned), h_dim), dtype=torch.float32, device=xf.device)

    for out_j, eid in enumerate(pruned):
        tok_m, _pos_m = torch.where(top_i == eid)
        if tok_m.numel() == 0:
            continue
        xe = xf.index_select(0, tok_m)
        gu = F.linear(xe, gu_w[eid].detach().float())
        mid = F.silu(gu[:, :inter]) * gu[:, inter:]
        ye = F.linear(mid, dn_w[eid].detach().float())
        biases[out_j] = ye.mean(dim=0)
    return biases.to(dtype=torch.bfloat16).contiguous()


@torch.no_grad()
def accumulate_quilt_slot_bias_stats(
    x_in: torch.Tensor,
    gate_w: torch.Tensor,
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    sum_buf: torch.Tensor,
    cnt_buf: torch.Tensor,
    *,
    top_k: int = 8,
    valid_mask: Optional[torch.Tensor] = None,
) -> None:
    """Accumulates per-expert output sum/count under full unmasked router logits for QUILT static biases."""
    xf = x_in.detach().float().reshape(-1, int(x_in.shape[-1]))
    if valid_mask is not None:
        vm = valid_mask.detach().reshape(-1).bool().to(device=xf.device)
        if int(vm.numel()) != int(xf.shape[0]):
            raise ValueError(f"valid_mask length {vm.numel()} != n_tok={xf.shape[0]}")
        xf = xf[vm]
    if int(xf.shape[0]) == 0:
        return
    logits = F.linear(xf, gate_w.detach().float())
    probs = F.softmax(logits, dim=-1)
    _, top_i = torch.topk(probs, k=min(int(top_k), int(gate_w.shape[0])), dim=-1)
    inter = int(dn_w.shape[2])
    flat_tok = torch.arange(int(xf.shape[0]), dtype=torch.long, device=xf.device).unsqueeze(1).expand_as(top_i).reshape(-1)
    flat_exp = top_i.reshape(-1)
    for eid in torch.unique(flat_exp).tolist():
        eid_i = int(eid)
        t_ids = flat_tok[flat_exp == eid_i]
        xe = xf.index_select(0, t_ids)
        gu = F.linear(xe, gu_w[eid_i].detach().float())
        mid = F.silu(gu[:, :inter]) * gu[:, inter:]
        ye = F.linear(mid, dn_w[eid_i].detach().float())
        sum_buf[eid_i] += ye.double().sum(dim=0).cpu()
        cnt_buf[eid_i] += int(t_ids.numel())


class QuiltMlpOverlay(nn.Module):
    """Wraps a sliced ``Qwen3_5MoeSparseMoeBlock`` with intact full-router QUILT static slot-bias injection."""

    def __init__(
        self,
        base_mlp: nn.Module,
        full_router_weight: torch.Tensor,
        surviving_ids: Sequence[int],
        pruned_ids: Sequence[int],
        slot_biases: torch.Tensor,
        *,
        top_k: int = 8,
    ) -> None:
        super().__init__()
        self.base_mlp = base_mlp
        self.top_k = int(top_k)
        num_full = int(full_router_weight.shape[0])
        self.register_buffer("full_gate_w", full_router_weight.detach().clone(), persistent=False)
        self.register_buffer("slot_biases", slot_biases.detach().clone(), persistent=False)
        surv_list = [int(e) for e in surviving_ids]
        pruned_list = [int(e) for e in pruned_ids]
        o2l = torch.full((num_full,), -1, dtype=torch.long)
        for loc, orig in enumerate(surv_list):
            o2l[orig] = loc
        o2p = torch.full((num_full,), -1, dtype=torch.long)
        for b_idx, orig in enumerate(pruned_list):
            o2p[orig] = b_idx
        self.register_buffer("surviving_idx", torch.tensor(surv_list, dtype=torch.long), persistent=False)
        self.register_buffer("orig_to_local", o2l, persistent=False)
        self.register_buffer("orig_to_pruned", o2p, persistent=False)
        self.tilted_lora_a: Optional[nn.Parameter] = None
        self.tilted_lora_b: Optional[nn.Parameter] = None

    def attach_tilted_novice_lora(self, lora_a: nn.Parameter, lora_b: nn.Parameter) -> None:
        """Attaches plastic rank-r tilted-novice pruned-slot residual parameters ``(A, B)``."""
        self.tilted_lora_a = lora_a
        self.tilted_lora_b = lora_b

    @property
    def gate(self) -> nn.Module:
        return self.base_mlp.gate

    @gate.setter
    def gate(self, value: nn.Module) -> None:
        self.base_mlp.gate = value

    @property
    def experts(self) -> nn.Module:
        return self.base_mlp.experts

    @experts.setter
    def experts(self, value: nn.Module) -> None:
        self.base_mlp.experts = value

    @property
    def shared_expert(self) -> Optional[nn.Module]:
        return getattr(self.base_mlp, "shared_expert", None)

    @property
    def shared_expert_gate(self) -> Optional[nn.Module]:
        return getattr(self.base_mlp, "shared_expert_gate", None)

    @property
    def num_experts(self) -> int:
        return int(getattr(self.base_mlp, "num_experts", int(self.surviving_idx.numel())))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hs = hidden_states.reshape(-1, int(orig_shape[-1]))
        orig_dt = hs.dtype
        fg = self.full_gate_w.to(device=hs.device, dtype=orig_dt)
        logits = F.linear(hs, fg)
        gate_mod = self.base_mlp.gate
        if isinstance(gate_mod, RouterGateLoRAOverlay):
            delta = gate_mod.compute_delta_logits(hs)
            logits = logits.clone()
            logits.index_add_(1, self.surviving_idx.to(hs.device), delta.to(logits.dtype))
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        tw, ti = torch.topk(probs, k=min(self.top_k, int(fg.shape[0])), dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        o2l = self.orig_to_local.to(hs.device)
        o2p = self.orig_to_pruned.to(hs.device)
        loc_idx = o2l[ti]
        is_surv = loc_idx >= 0
        surv_idx = torch.where(is_surv, loc_idx, torch.zeros_like(loc_idx))
        surv_w = torch.where(is_surv, tw, torch.zeros_like(tw)).to(orig_dt)
        out = self.base_mlp.experts(hs, surv_idx, surv_w)

        pruned_idx = o2p[ti]
        is_pruned = pruned_idx >= 0
        if bool(is_pruned.any().item()):
            p_w = torch.where(is_pruned, tw, torch.zeros_like(tw))
            if int(self.slot_biases.shape[0]) > 0:
                sb = self.slot_biases.to(device=hs.device, dtype=torch.float32)
                p_safe = torch.where(is_pruned, pruned_idx, torch.zeros_like(pruned_idx))
                bias_out = (sb[p_safe] * p_w.unsqueeze(-1)).sum(dim=1)
                out = out + bias_out.to(orig_dt)
            if self.tilted_lora_a is not None and self.tilted_lora_b is not None:
                pruned_mass = p_w.sum(dim=1, keepdim=True).to(orig_dt)
                novice = F.linear(F.linear(hs.to(self.tilted_lora_b.dtype), self.tilted_lora_b), self.tilted_lora_a).to(orig_dt)
                out = out + pruned_mass * novice

        se = getattr(self.base_mlp, "shared_expert", None)
        if se is not None:
            se_out = se(hs)
            se_g = getattr(self.base_mlp, "shared_expert_gate", None)
            if se_g is not None:
                se_out = F.sigmoid(se_g(hs)) * se_out
            out = out + se_out
        return out.reshape(orig_shape)


@torch.no_grad()
def apply_quilt_ghost_slot_bias(
    h_in: torch.Tensor,
    full_gate_w: torch.Tensor,
    pruned_experts: Sequence[int],
    slot_biases: torch.Tensor,
    *,
    top_k: int = 8,
) -> torch.Tensor:
    """Evaluates QUILT static slot-bias injection under Qwen3_5Moe trained-scale gate semantics."""
    xf = h_in.detach().float().reshape(-1, int(h_in.shape[-1]))
    if len(pruned_experts) == 0 or int(slot_biases.shape[0]) == 0:
        return torch.zeros_like(xf)
    logits = F.linear(xf, full_gate_w.detach().float())
    probs = F.softmax(logits, dim=-1)
    tw, ti = torch.topk(probs, k=min(int(top_k), int(full_gate_w.shape[0])), dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    b_map = {int(e): i for i, e in enumerate(pruned_experts)}
    b_f = slot_biases.detach().float().to(device=xf.device)
    out = torch.zeros_like(xf)
    for eid in torch.unique(ti).tolist():
        bi = b_map.get(int(eid))
        if bi is None:
            continue
        tok_m, pos_m = torch.where(ti == int(eid))
        out.index_add_(0, tok_m, tw[tok_m, pos_m, None] * b_f[bi].unsqueeze(0))
    return out.view_as(h_in.float()).to(dtype=h_in.dtype)


def build_more_r2_layer_pool_map(
    num_layers: int = 40,
    *,
    start_layer: int = 2,
    end_layer: int = 7,
) -> Dict[int, int]:
    """Builds MoRE (R=2) adjacent-layer expert-pool reuse map (mixers/routers/norms stay untied)."""
    if start_layer < 0 or end_layer >= num_layers or start_layer >= end_layer:
        raise ValueError(f"Invalid MoRE range [{start_layer}, {end_layer}] for num_layers={num_layers}")
    pool_map: Dict[int, int] = {l: l for l in range(num_layers)}
    l_cur = int(start_layer)
    while l_cur + 1 <= int(end_layer):
        pool_map[l_cur + 1] = l_cur
        l_cur += 2
    return pool_map


def pack_int3_g64(w: torch.Tensor, *, group_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Packs tensor into symmetric group-64 signed 3-bit integers ([-3..+3], 3 bits/param logical)."""
    orig_shape = list(w.shape)
    flat = w.detach().float().reshape(-1)
    numel = int(flat.numel())
    g = max(1, int(group_size))
    pad = (g - (numel % g)) % g
    if pad:
        flat = F.pad(flat, (0, pad))
    groups = flat.view(-1, g)
    scales = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 3.0
    q = torch.clamp(torch.round(groups / scales), -3, 3).to(torch.int8) + 3
    q_flat = q.reshape(-1).to(torch.uint8)
    pad8 = (8 - (int(q_flat.numel()) % 8)) % 8
    if pad8:
        q_flat = F.pad(q_flat, (0, pad8))
    q8 = q_flat.view(-1, 8).to(torch.int32)
    packed_bits = (
        q8[:, 0] | (q8[:, 1] << 3) | (q8[:, 2] << 6) | (q8[:, 3] << 9)
        | (q8[:, 4] << 12) | (q8[:, 5] << 15) | (q8[:, 6] << 18) | (q8[:, 7] << 21)
    )
    packed = torch.stack([(packed_bits & 0xFF).to(torch.uint8), ((packed_bits >> 8) & 0xFF).to(torch.uint8), ((packed_bits >> 16) & 0xFF).to(torch.uint8)], dim=-1).reshape(-1).contiguous()
    return packed, scales.squeeze(-1).to(torch.float16).cpu().contiguous(), {
        "scheme": "int3_g64_sym", "group_size": g, "orig_shape": orig_shape, "logical_numel": numel, "padded_numel": int(q_flat.numel()),
    }


def unpack_int3_g64(
    packed: torch.Tensor,
    scales: torch.Tensor,
    meta: Dict[str, Any],
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    g, numel, padded_numel, orig_shape = int(meta["group_size"]), int(meta["logical_numel"]), int(meta["padded_numel"]), list(meta["orig_shape"])
    b = packed.to(device=device, dtype=torch.int32).view(-1, 3)
    bits = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    vals = torch.stack([(bits >> (3 * k)) & 0x7 for k in range(8)], dim=-1).reshape(-1)[:padded_numel]
    n_groups = int(scales.numel())
    g_vals = (vals[: n_groups * g].float() - 3.0).view(n_groups, g)
    deq = (g_vals * scales.to(device=device, dtype=torch.float32).unsqueeze(-1)).reshape(-1)[:numel]
    return deq.view(*orig_shape).to(dtype=dtype).contiguous()


def pack_int2_g64_light_subnet(
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    *,
    width_ratio: float = 0.5,
    group_size: int = 64,
    observed_mass_scale: float = 1.0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Exports a contiguous channel-permuted 2-bit Light Subnet (0.25x-0.50x FFN width + Observed Mass Rescaling)."""
    if not (0.125 <= float(width_ratio) <= 1.0):
        raise ValueError(f"width_ratio must be in [0.125, 1.0], got {width_ratio}")
    inter = int(dn_w.shape[-1])
    keep_i = max(1, min(inter, int(round(inter * float(width_ratio)))))
    gu_f, dn_f = gu_w.detach().float(), dn_w.detach().float()
    gate_slice, up_slice = gu_f[..., :inter, :], gu_f[..., inter:, :]
    ch_energy = gate_slice.norm(dim=-1) * up_slice.norm(dim=-1) * dn_f.norm(dim=-2)
    if ch_energy.ndim > 1:
        ch_energy = ch_energy.mean(dim=0)
    perm = torch.argsort(ch_energy, descending=True)[:keep_i].contiguous()
    gu_sub = torch.cat([gate_slice.index_select(-2, perm), up_slice.index_select(-2, perm)], dim=-2)
    dn_sub = dn_f.index_select(-1, perm) * float(observed_mass_scale)

    def _p2(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[int], int]:
        orig, flat, n, g = list(t.shape), t.reshape(-1), int(t.numel()), max(1, int(group_size))
        pad = (g - (n % g)) % g
        if pad:
            flat = F.pad(flat, (0, pad))
        grp = flat.view(-1, g)
        sc = grp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 1.5
        q = torch.clamp(torch.round(grp / sc + 1.5), 0, 3).to(torch.uint8).reshape(-1)
        pad4 = (4 - (int(q.numel()) % 4)) % 4
        if pad4:
            q = F.pad(q, (0, pad4))
        q4 = q.view(-1, 4)
        pk = (q4[:, 0] | (q4[:, 1] << 2) | (q4[:, 2] << 4) | (q4[:, 3] << 6)).contiguous()
        return pk.cpu(), sc.squeeze(-1).to(torch.float16).cpu().contiguous(), orig, n

    gu_pk, gu_sc, gu_orig, gu_n = _p2(gu_sub)
    dn_pk, dn_sc, dn_orig, dn_n = _p2(dn_sub)
    return {
        "gu.qweight_int2": gu_pk, "gu.scales_fp16": gu_sc,
        "dn.qweight_int2": dn_pk, "dn.scales_fp16": dn_sc,
        "channel_perm": perm.to(torch.int32).cpu().contiguous(),
    }, {
        "scheme": "int2_g64_light_subnet", "width_ratio": float(width_ratio), "kept_channels": int(keep_i),
        "orig_channels": int(inter), "group_size": int(group_size), "observed_mass_scale": float(observed_mass_scale),
        "gu_orig_shape": gu_orig, "dn_orig_shape": dn_orig, "gu_logical_numel": gu_n, "dn_logical_numel": dn_n,
    }


def unpack_int2_g64_light_subnet(
    tensors: Dict[str, torch.Tensor],
    meta: Dict[str, Any],
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = int(meta["group_size"])

    def _u2(pk: torch.Tensor, sc: torch.Tensor, orig: List[int], numel: int) -> torch.Tensor:
        pb = pk.to(device=device, dtype=torch.uint8).reshape(-1)
        vals = torch.stack([(pb >> (2 * k)) & 0x3 for k in range(4)], dim=-1).reshape(-1).float() - 1.5
        n_grp = int(sc.numel())
        deq = (vals[: n_grp * g].view(n_grp, g) * sc.to(device=device, dtype=torch.float32).unsqueeze(-1)).reshape(-1)[:numel]
        return deq.view(*orig).to(dtype=dtype).contiguous()

    return (
        _u2(tensors["gu.qweight_int2"], tensors["gu.scales_fp16"], meta["gu_orig_shape"], int(meta["gu_logical_numel"])),
        _u2(tensors["dn.qweight_int2"], tensors["dn.scales_fp16"], meta["dn_orig_shape"], int(meta["dn_logical_numel"])),
        tensors["channel_perm"].to(device=device, dtype=torch.long),
    )


def build_ace_anchor_shlora_groups(
    expert_signatures: torch.Tensor,
    routing_shares: torch.Tensor,
    *,
    min_group_size: int = 8,
    max_group_size: int = 16,
) -> torch.Tensor:
    """Groups surviving experts by functional cosine similarity using farthest-first ACE anchors."""
    sigs = F.normalize(expert_signatures.detach().cpu().float(), dim=-1)
    shares = routing_shares.detach().cpu().float().reshape(-1)
    k = int(sigs.shape[0])
    if k <= 0:
        return torch.zeros(0, dtype=torch.long)
    lo, hi = max(1, int(min_group_size)), max(max(1, int(min_group_size)), int(max_group_size))
    n_groups = (1 if k < 2 * lo else 2) if k <= hi else max(2, int(math.ceil(k / float(hi))))
    seed_idx = int(torch.argmax(shares).item())
    anchors: List[int] = [seed_idx]
    max_sim = sigs @ sigs[seed_idx]
    for _ in range(1, n_groups):
        nxt = int(torch.argmin(max_sim).item())
        anchors.append(nxt)
        max_sim = torch.maximum(max_sim, sigs @ sigs[nxt])
    return torch.argmax(sigs @ sigs[anchors].T, dim=-1).long()


def compute_prop2_shlora_shrinkage(group_token_counts: Sequence[float], *, kappa: float = 32.0) -> List[float]:
    """Proposition-2 closed-form post-hoc token-count shrinkage ``w_g = n_g / (n_g + kappa)``."""
    k = max(0.0, float(kappa))
    return [round(max(0.0, float(n)) / (max(0.0, float(n)) + k) if (max(0.0, float(n)) + k) > 0.0 else 0.0, 6) for n in group_token_counts]


def compute_sub6p4b_pareto_budget(
    *,
    exec_singletons: int = 440,
    light_subnet_experts: int = 640,
    light_width_ratio: float = 0.5,
    more_r2_saved_experts: int = 60,
    quilt_pruned_slots: int = 9000,
    bf16_delta_params: int = 117_000_000,
    exec_bits: int = 3,
    mixer_bits: int = 8,
    lm_head_bits: int = 4,
    embed_bits: int = 4,
    visual_bits: int = 4,
    mtp_retained_experts: int = 64,
) -> Dict[str, Any]:
    """Exact 40-layer budget for hybrid W3/W4 executive singletons + 2-bit Light Subnets + QUILT + MoRE(R=2)."""
    p = Q35_40L_COMPONENT_PARAMS
    eff_exec = max(0, int(exec_singletons) - int(more_r2_saved_experts))
    exec_params = eff_exec * Q35_40L_PARAMS_PER_EXPERT
    light_params = int(round(int(light_subnet_experts) * float(light_width_ratio) * Q35_40L_PARAMS_PER_EXPERT))
    quilt_params = int(quilt_pruned_slots) * 2048
    mtp_routed = max(1, min(256, int(mtp_retained_experts))) * Q35_40L_PARAMS_PER_EXPERT
    fixed_lm = sum(p[k] for k in ("gdn_mixers", "full_attn_mixers", "embed_tokens", "lm_head", "shared_expert", "router_gates", "norms"))
    total_params = fixed_lm + p["visual_vit_full"] + p["mtp_other"] + mtp_routed + p["ghost_receptors"] + quilt_params + exec_params + light_params + int(bf16_delta_params)

    def _qb(n: int, b: int, g: int = 128) -> int:
        return int(n) * 2 if b >= 16 else int(math.ceil(n * (b + 16.0 / g) / 8.0))

    total_bytes = (
        _qb(p["gdn_mixers"] + p["full_attn_mixers"], mixer_bits)
        + _qb(p["embed_tokens"], embed_bits)
        + _qb(p["lm_head"], lm_head_bits)
        + _qb(p["shared_expert"], 8)
        + (p["router_gates"] + p["norms"]) * 2
        + _qb(p["visual_vit_full"], visual_bits) + 8_000_000
        + _qb(mtp_routed, 4) + p["mtp_other"] * 2
        + (p["ghost_receptors"] + quilt_params) * 2
        + _qb(exec_params, exec_bits, g=64)
        + _qb(light_params, 2, g=64)
        + int(bf16_delta_params) * 2
    )
    dir_est = total_bytes + 25_000_000
    return {
        "addressable_routed_experts": int(exec_singletons + light_subnet_experts),
        "effective_full_width_experts": round((exec_params + light_params) / float(Q35_40L_PARAMS_PER_EXPERT), 2),
        "quilt_bias_mb_decimal": round((quilt_params * 2) / 1e6, 3),
        "total_logical_params": int(total_params),
        "total_logical_params_b": round(total_params / 1e9, 6),
        "total_safetensors_gb_decimal": round(total_bytes / 1e9, 6),
        "total_dir_est_gb_decimal": round(dir_est / 1e9, 6),
        "under_6p4b_target": bool(total_params <= 6_400_000_000),
        "under_4p50gb_target": bool(dir_est <= 4_500_000_000),
        "under_8b_and_5p50gb_cap": bool(total_params < 8_000_000_000 and dir_est <= 5_500_000_000),
    }


# ---------------------------------------------------------------------------
# Wave 19A: Step-0 Joint Recovery, Ridge Router Warm-Start, Prop-2 Shrinkage,
#           Decision-Entry Top-K Teacher-KL Support & Repetition Diagnostics
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_ridge_router_warmstart_delta(
    *,
    x_in: torch.Tensor,
    full_gate_w: torch.Tensor,
    surviving_ids: Sequence[int],
    base_gate_w: Optional[torch.Tensor] = None,
    ridge_lambda: float = 1e-2,
    trust_region_ratio: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Closed-form FP64 ridge warm-start delta ``Delta_W [K_l, H]`` for pruned router gates.

    Matches surviving experts' log-probability target ratios under the full unpruned router
    distribution (re-centering dropped-expert mass shift across surviving logits so top-k
    softmax routing matches the parent distribution closely from step 0).
    """
    xf = x_in.detach().float().reshape(-1, int(x_in.shape[-1]))
    w_full = full_gate_w.detach().float().to(device=xf.device)
    surv_idx = torch.tensor([int(i) for i in surviving_ids], dtype=torch.long, device=xf.device)
    w_base = (
        base_gate_w.detach().float().to(device=xf.device)
        if base_gate_w is not None
        else w_full.index_select(0, surv_idx)
    )
    if int(xf.shape[0]) == 0 or int(surv_idx.numel()) == 0:
        return torch.zeros_like(w_base, dtype=torch.bfloat16), {
            "kl_before": 0.0,
            "kl_after": 0.0,
            "kl_reduction_pct": 0.0,
            "delta_fro_norm": 0.0,
            "trust_region_clamped": False,
        }

    logits_full = xf @ w_full.T
    probs_full = F.softmax(logits_full, dim=-1)
    p_surv = probs_full.index_select(-1, surv_idx).clamp_min(1e-12)
    p_surv = p_surv / p_surv.sum(dim=-1, keepdim=True)
    # Match full-router logit scale + absorb per-token log-partition shift
    z_base = xf @ w_base.T
    z_target = p_surv.log()
    z_target = z_target + (z_base.mean(dim=-1, keepdim=True) - z_target.mean(dim=-1, keepdim=True))
    residual = (z_target - z_base).double()

    p_before = F.log_softmax(z_base, dim=-1)
    kl_before = float((p_surv * (p_surv.log() - p_before)).sum(dim=-1).mean().item())

    x64 = xf.double()
    h_dim = int(x64.shape[1])
    gram = x64.T @ x64
    diag_mean = float(torch.diagonal(gram).mean().item())
    lam_eff = max(1e-8, float(ridge_lambda) * max(diag_mean, 1e-8))
    reg = gram + lam_eff * torch.eye(h_dim, dtype=torch.float64, device=x64.device)
    rhs = x64.T @ residual
    try:
        chol = torch.linalg.cholesky(reg)
        dt = torch.cholesky_solve(rhs, chol)
    except RuntimeError:
        dt = torch.linalg.lstsq(reg, rhs).solution
    delta = dt.T.float()

    base_fro = float(w_base.norm().item())
    del_fro = float(delta.norm().item())
    max_fro = float(trust_region_ratio) * max(base_fro, 1e-8)
    clamped = False
    if del_fro > max_fro and del_fro > 1e-12:
        delta = delta * (max_fro / del_fro)
        del_fro = max_fro
        clamped = True

    p_after = F.log_softmax(z_base + (xf @ delta.T), dim=-1)
    kl_after = float((p_surv * (p_surv.log() - p_after)).sum(dim=-1).mean().item())
    if not math.isfinite(kl_after) or kl_after > kl_before + 1e-9:
        delta = torch.zeros_like(delta)
        kl_after = kl_before
        del_fro = 0.0
    red_pct = ((kl_before - kl_after) / max(kl_before, 1e-12)) * 100.0 if kl_before > 1e-12 else 0.0
    return delta.to(dtype=torch.bfloat16).contiguous(), {
        "kl_before": round(kl_before, 8),
        "kl_after": round(kl_after, 8),
        "kl_reduction_pct": round(red_pct, 4),
        "delta_fro_norm": round(del_fro, 6),
        "trust_region_clamped": bool(clamped),
    }


def apply_prop2_shrinkage_to_shlora_deltas(
    delta_params: Mapping[str, nn.Parameter],
    layer_group_token_counts: Mapping[int, Sequence[float]],
    *,
    kappa: float = 32.0,
) -> Dict[str, List[float]]:
    """Applies closed-form Prop-2 post-hoc shrinkage ``w_g = n_g / (n_g + kappa)`` to ShLoRA ``A`` matrices."""
    applied: Dict[str, List[float]] = {}
    with torch.no_grad():
        for l_idx, counts in sorted(layer_group_token_counts.items()):
            ws = compute_prop2_shlora_shrinkage(counts, kappa=float(kappa))
            applied[str(l_idx)] = ws
            for suf in ("gu_lora_a", "dn_lora_a"):
                key = f"layers.{int(l_idx)}.shlora.{suf}"
                param = delta_params.get(key)
                if param is None or int(param.shape[0]) != len(ws):
                    continue
                w_t = torch.tensor(ws, dtype=param.dtype, device=param.device).view(-1, 1, 1)
                param.data.mul_(w_t)
    return applied


def resolve_decision_entry_token_ids(
    tokenizer: Any,
    *,
    vocab_size: Optional[int] = None,
    extra_texts: Sequence[str] = ("<tool_call>", "</tool_call>", "[]", "[", "]"),
) -> List[int]:
    """Resolves deduplicated token IDs for ``<tool_call>``, ``</tool_call>``, ``[]``, and EOS decision boundaries."""
    seen: set[int] = set()
    out: List[int] = []

    def _add(tid: Any) -> None:
        if tid is None:
            return
        try:
            v = int(tid)
        except (TypeError, ValueError):
            return
        if v < 0:
            return
        if vocab_size is not None and v >= int(vocab_size):
            return
        if v not in seen:
            seen.add(v)
            out.append(v)

    _add(getattr(tokenizer, "eos_token_id", None))
    for txt in extra_texts:
        try:
            if hasattr(tokenizer, "convert_tokens_to_ids"):
                direct = tokenizer.convert_tokens_to_ids(txt)
                unk_id = getattr(tokenizer, "unk_token_id", None)
                if isinstance(direct, int) and direct >= 0 and (unk_id is None or direct != unk_id):
                    _add(direct)
            if callable(getattr(tokenizer, "encode", None)):
                enc = tokenizer.encode(txt, add_special_tokens=False)
                if isinstance(enc, (list, tuple)):
                    for t in enc:
                        _add(t)
        except (KeyError, ValueError, TypeError):
            continue
    return sorted(out)


@torch.no_grad()
def build_decision_aware_topk_teacher_slice(
    teacher_logits: torch.Tensor,
    *,
    top_k: int = 64,
    decision_token_ids: Sequence[int] = (),
) -> Dict[str, Any]:
    """Extracts top-K parent logits AND always appends exact logits for decision-entry tokens.

    Guarantees ``<tool_call>``, ``</tool_call>``, ``[]``, and EOS logits are NEVER dropped from
    cached top-K Teacher-KL target slices even when outside the global top-K.
    """
    if teacher_logits.ndim < 2:
        raise ValueError(f"teacher_logits must have ndim >= 2, got {tuple(teacher_logits.shape)}")
    vocab = int(teacher_logits.shape[-1])
    flat = teacher_logits.detach().float().reshape(-1, vocab)
    n_tok = int(flat.shape[0])
    k_eff = max(1, min(int(top_k), vocab))
    top_vals, top_idx = torch.topk(flat, k=k_eff, dim=-1)

    valid_dec = sorted({int(t) for t in decision_token_ids if 0 <= int(t) < vocab})
    appended_cnt = 0
    if valid_dec:
        dec_idx = torch.tensor(valid_dec, dtype=torch.long, device=flat.device).unsqueeze(0).expand(n_tok, -1)
        # Count positions where at least one decision token was absent from top_k
        in_topk = (top_idx.unsqueeze(-1) == dec_idx.unsqueeze(1)).any(dim=1)
        appended_cnt = int((~in_topk).sum().item())
        # Keep top-K exact and append deduplicated decision tokens (mask duplicate positions to -1)
        dec_vals = flat.gather(-1, dec_idx)
        keep_mask = ~in_topk
        # Build union width = k_eff + len(valid_dec); masked duplicate slots carry False valid_mask
        union_idx = torch.cat([top_idx, dec_idx], dim=-1)
        union_vals = torch.cat([top_vals, dec_vals], dim=-1)
        valid_mask = torch.cat([torch.ones_like(top_idx, dtype=torch.bool), keep_mask], dim=-1)
    else:
        union_idx = top_idx
        union_vals = top_vals
        valid_mask = torch.ones_like(top_idx, dtype=torch.bool)

    lse_full = torch.logsumexp(flat, dim=-1, keepdim=True)
    masked_vals = union_vals.masked_fill(~valid_mask, float("-inf"))
    p_support = torch.exp((masked_vals - lse_full).clamp_max(0.0)).sum(dim=-1).clamp(0.0, 1.0)
    outside_mass = (1.0 - p_support).clamp(0.0, 1.0)
    return {
        "indices": union_idx,
        "logits": union_vals,
        "valid_mask": valid_mask,
        "support_mass": p_support,
        "outside_topk_mass": outside_mass,
        "decision_tokens_appended": appended_cnt,
        "vocab_size": vocab,
    }


def compute_topk_teacher_kl_with_support_metrics(
    student_logits: torch.Tensor,
    topk_slice: Mapping[str, Any],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact forward KL over ``top-K U decision_entry_ids`` PLUS outside-support residual tail mass."""
    vocab = int(student_logits.shape[-1])
    s_flat = student_logits.float().reshape(-1, vocab)
    u_idx = topk_slice["indices"].to(device=s_flat.device, dtype=torch.long)
    t_vals = topk_slice["logits"].to(device=s_flat.device, dtype=torch.float32)
    valid = topk_slice["valid_mask"].to(device=s_flat.device, dtype=torch.bool)
    p_tail_t = topk_slice["outside_topk_mass"].to(device=s_flat.device, dtype=torch.float32).clamp(0.0, 1.0)

    log_ps_full = F.log_softmax(s_flat, dim=-1)
    log_ps_sub = log_ps_full.gather(-1, u_idx)
    p_sup_s = torch.exp(log_ps_sub.masked_fill(~valid, float("-inf"))).sum(dim=-1).clamp(0.0, 1.0)
    p_tail_s = (1.0 - p_sup_s).clamp(1e-12, 1.0)

    t_masked = t_vals.masked_fill(~valid, float("-inf"))
    log_pt_sup = t_masked - torch.logsumexp(t_masked, dim=-1, keepdim=True)
    p_in_t = (1.0 - p_tail_t).clamp(0.0, 1.0).unsqueeze(-1)
    p_pt_sub = torch.where(valid, torch.exp(log_pt_sup) * p_in_t, torch.zeros_like(log_pt_sup))
    log_pt_sub = torch.where(valid, log_pt_sup + p_in_t.clamp_min(1e-12).log(), torch.zeros_like(log_pt_sup))

    kl_in = torch.where(valid, p_pt_sub * (log_pt_sub - log_ps_sub), torch.zeros_like(log_ps_sub)).sum(dim=-1)
    kl_tail = torch.where(
        p_tail_t > 1e-12,
        p_tail_t * (p_tail_t.clamp_min(1e-12).log() - p_tail_s.log()),
        torch.zeros_like(p_tail_t),
    )
    loss = (kl_in + kl_tail).clamp_min(0.0).mean()
    with torch.no_grad():
        mass_drift = float((p_tail_s - p_tail_t).abs().mean().item())
        outside_mean = float(p_tail_t.mean().item())
    return loss, {
        "outside_topk_support_mass_mean": round(outside_mean, 6),
        "outside_topk_mass_drift": round(mass_drift, 6),
        "decision_tokens_appended": int(topk_slice.get("decision_tokens_appended", 0)),
    }


def compute_token_repetition_rate(token_ids: Sequence[int], *, ngram: int = 4) -> float:
    """Computes fraction of repeated n-grams in a token sequence (0.0 = unique, -> 1.0 = looping)."""
    ids = [int(t) for t in token_ids]
    n = max(2, int(ngram))
    if len(ids) < n + 1:
        return 0.0
    total = len(ids) - n + 1
    seen: set[Tuple[int, ...]] = set()
    repeats = 0
    for i in range(total):
        ng = tuple(ids[i : i + n])
        if ng in seen:
            repeats += 1
        else:
            seen.add(ng)
    return round(float(repeats) / float(total), 6)
