"""
Project Armstrong — v1.1.1a Step-3 Merge Collapse Repair Primitives (Arms A1-A4).

Extracted cleanly from ``sub8b_merger.py`` to keep Ring-1 AST complexity below 25,000 nodes:
  - Exact 40-layer Qwen3.6-35B-A3B header-aligned physical parameter & decimal-byte budget.
  - True activation-weighted REAP saliency ``E_x[g_j(x) * ||f_j(x)||_2]``.
  - Activation-aware EoRA SVD on both ``gate_up_proj`` (``gram_in``) and ``down_proj`` (``gram_mid``).
  - Closed-form FP64 Tikhonov ridge compensation on dense ``shared_expert.down_proj``.
  - Singleton-preserving layer-local tail merging (balanced 2:1 / 3:1) and router KL comparison.

Strictly Ring-1 AST-firewall compliant.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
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

# ---------------------------------------------------------------------------
# v1.1.1a Step-3 Merge Collapse Repair Primitives (Arms A1-A4)
# ---------------------------------------------------------------------------

def _int4_g128_roundtrip(tensor: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric group-128 INT4 pack + FP16 scales + dequantized float32 tensor."""
    orig_shape = list(tensor.shape)
    orig_numel = int(tensor.numel())
    flat = tensor.detach().float().reshape(-1)
    pad_len = (group_size - (orig_numel % group_size)) % group_size
    if pad_len:
        flat = F.pad(flat, (0, pad_len))
    groups = flat.view(-1, group_size)
    max_abs = groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    scales = (max_abs / 7.0).to(torch.float16).squeeze(1)
    scales_f = scales.float().unsqueeze(1).clamp_min(1e-8)
    q = torch.round(groups / scales_f).clamp(-8.0, 7.0).to(torch.int16).reshape(-1)
    if q.numel() % 2 != 0:
        q = F.pad(q, (0, 1))
    u = (q + 8).to(torch.uint8)
    packed = (u[0::2] & 0x0F) | ((u[1::2] & 0x0F) << 4)
    # Exact dequantization
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    un = torch.stack((lo, hi), dim=-1).reshape(-1)[: int(scales.numel()) * group_size]
    deq = (un.view(-1, group_size).float() * scales.float().unsqueeze(1)).reshape(-1)[:orig_numel].view(orig_shape)
    return packed.contiguous(), scales.contiguous(), deq.contiguous()


def compute_q35_sub8b_exact_budget(
    *,
    total_bases: int,
    bf16_delta_params: int = 0,
    lm_head_bits: int = 8,
    mixer_bits: int = 8,
    embed_bits: int = 4,
    shared_expert_bits: int = 8,
    visual_bits: int = 8,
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

    non_routed_lm_params = (
        p["gdn_mixers"]
        + p["full_attn_mixers"]
        + p["embed_tokens"]
        + p["lm_head"]
        + p["shared_expert"]
        + p["router_gates"]
        + p["norms"]
    )
    mtp_params = p["mtp_routed_full_256"] + p["mtp_other"]
    vit_params = p["visual_vit_full"]
    ghost_params = p["ghost_receptors"]

    total_logical_params = non_routed_lm_params + mtp_params + vit_params + ghost_params + routed_base_params + delta_p

    # Exact byte model matching scripts/35_phase6b_sub8b_gen0.py (+~8 MB ViT 1D BF16 allowance)
    vit_1d_bf16_overhead = 8_000_000 if visual_bits < 16 else 0
    bytes_mixers = _q_bytes(p["gdn_mixers"] + p["full_attn_mixers"], mixer_bits)
    bytes_embed = _q_bytes(p["embed_tokens"], embed_bits)
    bytes_lm_head = _q_bytes(p["lm_head"], lm_head_bits)
    bytes_shared = _q_bytes(p["shared_expert"], shared_expert_bits)
    bytes_routers_norms = (p["router_gates"] + p["norms"]) * 2
    bytes_vit = _q_bytes(vit_params, visual_bits) + vit_1d_bf16_overhead
    bytes_mtp = _q_bytes(p["mtp_routed_full_256"], mtp_routed_bits) + p["mtp_other"] * 2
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
        "byte_breakdown_gb_decimal": {
            "mixers": round(bytes_mixers / 1e9, 4),
            "embed_tokens": round(bytes_embed / 1e9, 4),
            "lm_head": round(bytes_lm_head / 1e9, 4),
            "shared_expert": round(bytes_shared / 1e9, 4),
            "routers_norms": round(bytes_routers_norms / 1e9, 4),
            "visual_vit": round(bytes_vit / 1e9, 4),
            "mtp_nextn": round(bytes_mtp / 1e9, 4),
            "ghost_receptors": round(bytes_ghost / 1e9, 4),
            "routed_bases": round(bytes_routed_bases / 1e9, 4),
            "bf16_deltas": round(bytes_bf16_deltas / 1e9, 4),
        },
    }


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
        norms = ye.norm(dim=-1)
        sal[int(eid)] += (flat_w[sel] * norms).double().sum()
    return (sal / float(n_tok)).float()


@torch.no_grad()
def fit_activation_aware_svd_factors(
    residual_w: torch.Tensor,
    gram_x: Optional[torch.Tensor],
    *,
    rank: int,
    damping_ratio: float = 1e-2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form EoRA SVD returning ``(A [out, r], B [r, in])`` minimizing ``||(R - A @ B) X^T||_F``."""
    res_f = residual_w.detach().float()
    out_d, in_d = int(res_f.shape[0]), int(res_f.shape[1])
    r_eff = max(1, min(int(rank), out_d, in_d))

    def _unweighted() -> Tuple[torch.Tensor, torch.Tensor]:
        if min(out_d, in_d) <= 256:
            u, s, vh = torch.linalg.svd(res_f, full_matrices=False)
        else:
            u, s, v = torch.svd_lowrank(res_f, q=min(r_eff + 6, out_d, in_d), niter=2)
            vh = v.T
        sq = s[:r_eff].clamp_min(0.0).sqrt()
        return (u[:, :r_eff] * sq.unsqueeze(0)).contiguous(), (vh[:r_eff, :] * sq.unsqueeze(1)).contiguous()

    if gram_x is None or tuple(gram_x.shape) != (in_d, in_d):
        return _unweighted()
    g_dev = gram_x.detach().to(device=res_f.device, dtype=torch.float32)
    g_dev = 0.5 * (g_dev + g_dev.T)
    diag_mean = float(g_dev.diag().mean().item())
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        return _unweighted()
    g_damped = g_dev + (float(damping_ratio) * diag_mean) * torch.eye(in_d, device=res_f.device, dtype=torch.float32)
    try:
        l_mat = torch.linalg.cholesky(g_damped)
        mat = res_f @ l_mat
        if min(out_d, in_d) <= 256:
            u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            v_r = vh[:r_eff, :].T
        else:
            u, s, v = torch.svd_lowrank(mat, q=min(r_eff + 6, out_d, in_d), niter=2)
            v_r = v[:, :r_eff]
        sq = s[:r_eff].clamp_min(0.0).sqrt()
        a_fac = u[:, :r_eff] * sq.unsqueeze(0)
        v_scaled = v_r * sq.unsqueeze(0)
        b_t = torch.linalg.solve_triangular(l_mat.T, v_scaled, upper=True)
        b_fac = b_t.T
        if torch.isfinite(a_fac).all() and torch.isfinite(b_fac).all():
            return a_fac.contiguous(), b_fac.contiguous()
    except RuntimeError:
        pass
    return _unweighted()


@torch.no_grad()
def fit_shared_expert_ridge_down_delta(
    *,
    x_in: torch.Tensor,
    residual_target: torch.Tensor,
    shared_gate_w: torch.Tensor,
    shared_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    shared_expert_gate_w: torch.Tensor,
    ridge_lambda: float = 1e-2,
    trust_region_ratio: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Solves closed-form FP64 Tikhonov ridge delta on dense ``shared_expert.down_proj`` (zero added params)."""
    xf = x_in.detach().float().reshape(-1, int(x_in.shape[-1]))
    r_tgt = residual_target.detach().float().reshape(-1, int(residual_target.shape[-1]))
    gate_act = F.silu(F.linear(xf, shared_gate_w.detach().float()))
    up_act = F.linear(xf, shared_up_w.detach().float())
    sig = torch.sigmoid(F.linear(xf, shared_expert_gate_w.detach().float()))
    z = (gate_act * up_act) * sig  # [N, I]

    mse_before = float(r_tgt.pow(2).mean().item())
    z64 = z.double()
    r64 = r_tgt.double()
    inter = int(z64.shape[1])
    gram = z64.T @ z64
    diag_mean = float(torch.diagonal(gram).mean().item())
    lam_eff = max(1e-8, float(ridge_lambda) * max(diag_mean, 1e-8))
    rhs = z64.T @ r64
    try:
        l_chol = torch.linalg.cholesky(gram + lam_eff * torch.eye(inter, dtype=torch.float64, device=z64.device))
        delta_t = torch.cholesky_solve(rhs, l_chol)  # [I, H]
    except RuntimeError:
        delta_t = torch.linalg.lstsq(gram + lam_eff * torch.eye(inter, dtype=torch.float64, device=z64.device), rhs).solution
    delta = delta_t.T.float()  # [H, I]

    base_fro = float(shared_down_w.detach().float().norm().item())
    del_fro = float(delta.norm().item())
    max_fro = float(trust_region_ratio) * max(base_fro, 1e-8)
    clamped = False
    if del_fro > max_fro and del_fro > 1e-12:
        delta = delta * (max_fro / del_fro)
        del_fro = max_fro
        clamped = True

    pred_res = F.linear(z, delta)
    mse_after = float((r_tgt - pred_res).pow(2).mean().item())
    if mse_after > mse_before:
        delta = torch.zeros_like(delta)
        mse_after = mse_before
        del_fro = 0.0
    red_pct = ((mse_before - mse_after) / max(mse_before, 1e-12)) * 100.0
    return delta.contiguous(), {
        "mse_before": round(mse_before, 8),
        "mse_after": round(mse_after, 8),
        "mse_reduction_pct": round(red_pct, 4),
        "delta_fro_norm": round(del_fro, 6),
        "base_fro_norm": round(base_fro, 6),
        "trust_region_clamped": clamped,
    }


def _cluster_tail_experts_balanced(
    descriptors: torch.Tensor,
    saliency: torch.Tensor,
    num_clusters: int,
    *,
    max_cluster_size: Optional[int] = None,
) -> List[List[int]]:
    """Deterministic cosine clustering with optional capacity cap for gentle 2:1 / 3:1 tail merges."""
    m_cnt = int(descriptors.shape[0])
    k = max(1, min(int(num_clusters), m_cnt))
    if k == m_cnt:
        return [[i] for i in range(m_cnt)]
    feats = F.normalize(descriptors.detach().float(), dim=-1, eps=1e-8)
    # Farthest-first deterministic seeding from highest-REAP tail expert
    start_idx = int(torch.argmax(saliency).item())
    seeds = [start_idx]
    max_sim = feats @ feats[start_idx]
    while len(seeds) < k:
        cand = max_sim.clone()
        for sid in seeds:
            cand[sid] = 2.0
        nxt = int(torch.argmin(cand).item())
        seeds.append(nxt)
        max_sim = torch.maximum(max_sim, feats @ feats[nxt])
    centroids = feats[seeds].clone()

    cap = max_cluster_size if max_cluster_size is not None else int(math.ceil(m_cnt / float(k))) + 1
    cap = max(cap, int(math.ceil(m_cnt / float(k))))

    for _ in range(4):
        sims = feats @ centroids.T  # [M, K]
        # Greedy highest-similarity assignment respecting cluster capacity cap
        order = torch.argsort(saliency, descending=True).tolist()
        buckets: List[List[int]] = [[] for _ in range(k)]
        for i in order:
            pref = torch.argsort(sims[i], descending=True).tolist()
            placed = False
            for c_i in pref:
                if len(buckets[c_i]) < cap:
                    buckets[c_i].append(i)
                    placed = True
                    break
            if not placed:
                buckets[int(pref[0])].append(i)
        for c_i in range(k):
            if buckets[c_i]:
                idx_t = torch.tensor(buckets[c_i], dtype=torch.long, device=feats.device)
                w = saliency[idx_t].clamp_min(1e-8).unsqueeze(1)
                centroids[c_i] = F.normalize((feats[idx_t] * w).sum(dim=0, keepdim=True), dim=-1, eps=1e-8).squeeze(0)
    return [sorted(b, key=lambda idx: -float(saliency[idx].item())) for b in buckets if b]


def _greedy_ream_channel_perm(ref_sig: torch.Tensor, cand_sig: torch.Tensor) -> torch.Tensor:
    """Fast deterministic bijective permutation aligning candidate SwiGLU neurons onto reference frame."""
    ref_n = F.normalize(ref_sig.float(), dim=-1, eps=1e-8)
    cand_n = F.normalize(cand_sig.float(), dim=-1, eps=1e-8)
    sim = ref_n @ cand_n.T  # [I, I]
    inter = int(sim.shape[0])
    perm = torch.empty(inter, dtype=torch.long, device=sim.device)
    used = torch.zeros(inter, dtype=torch.bool, device=sim.device)
    order = torch.argsort(sim.max(dim=1).values, descending=True).tolist()
    neg_inf = torch.tensor(float("-inf"), dtype=sim.dtype, device=sim.device)
    for j in order:
        row = sim[j].masked_fill(used, neg_inf)
        best_k = int(torch.argmax(row).item())
        perm[j] = best_k
        used[best_k] = True
    return perm


@torch.no_grad()
def merge_layer_step3_repaired(
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    reap_sal: torch.Tensor,
    *,
    x_in: Optional[torch.Tensor] = None,
    gram_in: Optional[torch.Tensor] = None,
    num_singletons: int = 20,
    tail_keep: int = 20,
    tail_clusters: int = 10,
    eora_rank: int = 0,
    quantize_bases_int4: bool = False,
    max_tail_cluster_size: Optional[int] = None,
    enable_ream_alignment: bool = True,
) -> Dict[str, Any]:
    """Repaired Step-3 layer compressor (Arms A1/A3/A4).

    Eliminates Phase 6B's three collapse triggers:
      1. Preserves top ``num_singletons`` REAP hubs 100% untouched (zero merging distortion).
      2. Clusters ONLY ``tail_keep`` lower-traffic experts using activation-output cosine sketches
         (never zero-canceled ``weight.mean()``) with optional balanced 2:1/3:1 capacity cap.
      3. Fits activation-aware EoRA on BOTH ``gate_up_proj`` (``gram_in``) and ``down_proj``
         (``gram_mid`` from real SwiGLU intermediate activations).
    """
    k_exp = int(gu_w.shape[0])
    two_i, h_dim = int(gu_w.shape[1]), int(gu_w.shape[2])
    inter = int(dn_w.shape[2])
    gu_f = gu_w.detach().float()
    dn_f = dn_w.detach().float()
    sal = reap_sal.detach().float().clamp_min(1e-8)

    n_sing = min(max(0, int(num_singletons)), k_exp)
    sorted_all = torch.argsort(sal, descending=True).tolist()
    singleton_eids = sorted_all[:n_sing]
    rem_all = sorted_all[n_sing:]

    n_tail = min(max(0, int(tail_keep)), len(rem_all))
    tail_eids = rem_all[:n_tail]
    kept_eids = singleton_eids + tail_eids
    n_kept = len(kept_eids)

    n_tclust = min(max(1, int(tail_clusters)), n_tail) if n_tail > 0 else 0
    total_bases = n_sing + n_tclust

    # Build output-space sketch descriptors on deterministic activation slice (max 32 tokens)
    x_sketch: Optional[torch.Tensor] = None
    if x_in is not None and x_in.numel() > 0:
        xf = x_in.detach().float().reshape(-1, h_dim)
        stride = max(1, int(xf.shape[0]) // 32)
        x_sketch = xf[::stride][:32]

    cluster_members_global: List[List[int]] = [[eid] for eid in singleton_eids]
    tail_clusters_members: List[List[int]] = []
    if n_tail > 0 and n_tclust > 0:
        if n_tclust == n_tail:
            tail_clusters_members = [[e] for e in tail_eids]
        else:
            descs: List[torch.Tensor] = []
            if x_sketch is not None:
                for eid in tail_eids:
                    gh = F.linear(x_sketch, gu_f[eid])
                    mid = F.silu(gh[:, :inter]) * gh[:, inter:]
                    ye = F.linear(mid, dn_f[eid])
                    descs.append(ye.reshape(-1))
            else:
                # SVD-free spectral energy descriptor (never mean-canceled!)
                for eid in tail_eids:
                    descs.append(
                        torch.cat(
                            [
                                dn_f[eid].norm(dim=0),
                                gu_f[eid, :inter, :].norm(dim=1),
                                gu_f[eid, inter:, :].norm(dim=1),
                            ],
                            dim=0,
                        )
                    )
            desc_mat = torch.stack(descs, dim=0)
            tail_sal = sal[torch.tensor(tail_eids, dtype=torch.long, device=sal.device)]
            buckets = _cluster_tail_experts_balanced(
                desc_mat, tail_sal, n_tclust, max_cluster_size=max_tail_cluster_size
            )
            tail_clusters_members = [[tail_eids[i] for i in b] for b in buckets]
        cluster_members_global.extend(tail_clusters_members)

    total_bases = len(cluster_members_global)
    base_dtype = gu_f.dtype if (n_kept <= 64) else torch.bfloat16
    gu_bases = torch.zeros((total_bases, two_i, h_dim), dtype=base_dtype, device=gu_f.device)
    dn_bases = torch.zeros((total_bases, h_dim, inter), dtype=base_dtype, device=dn_f.device)
    need_aligned_kept = (int(eora_rank) > 0)
    gu_aligned_kept = torch.zeros((n_kept, two_i, h_dim), dtype=base_dtype, device=gu_f.device) if need_aligned_kept else None
    dn_aligned_kept = torch.zeros((n_kept, h_dim, inter), dtype=base_dtype, device=dn_f.device) if need_aligned_kept else None
    eid_to_kept_pos = {eid: pos for pos, eid in enumerate(kept_eids)}
    expert_to_cluster = torch.zeros(n_kept, dtype=torch.long, device=gu_f.device)

    for c_idx, members in enumerate(cluster_members_global):
        ref_e = members[0]
        ref_gu = gu_f[ref_e]
        ref_dn = dn_f[ref_e]
        p_ref = eid_to_kept_pos[ref_e]
        if gu_aligned_kept is not None and dn_aligned_kept is not None:
            gu_aligned_kept[p_ref] = ref_gu.to(dtype=base_dtype)
            dn_aligned_kept[p_ref] = ref_dn.to(dtype=base_dtype)
        expert_to_cluster[p_ref] = c_idx

        if len(members) == 1:
            gu_bases[c_idx] = ref_gu.to(dtype=base_dtype)
            dn_bases[c_idx] = ref_dn.to(dtype=base_dtype)
            continue

        mem_t = torch.tensor(members, dtype=torch.long, device=sal.device)
        w_mem = sal[mem_t]
        w_mem = w_mem / w_mem.sum().clamp_min(1e-8)
        gu_acc = ref_gu * float(w_mem[0].item())
        dn_acc = ref_dn * float(w_mem[0].item())

        if enable_ream_alignment:
            ref_parts = [ref_gu[:inter, :], ref_gu[inter:, :], ref_dn.T]
            if x_sketch is not None:
                rg = F.linear(x_sketch, ref_gu)
                ref_mid = (F.silu(rg[:, :inter]) * rg[:, inter:]).T
                ref_parts.append(ref_mid)
            ref_sig = torch.cat(ref_parts, dim=-1)
        for m_pos, mem_e in enumerate(members[1:], start=1):
            p_m = eid_to_kept_pos[mem_e]
            c_gu = gu_f[mem_e]
            c_dn = dn_f[mem_e]
            if enable_ream_alignment:
                c_parts = [c_gu[:inter, :], c_gu[inter:, :], c_dn.T]
                if x_sketch is not None:
                    cg = F.linear(x_sketch, c_gu)
                    c_mid = (F.silu(cg[:, :inter]) * cg[:, inter:]).T
                    c_parts.append(c_mid)
                perm = _greedy_ream_channel_perm(ref_sig, torch.cat(c_parts, dim=-1))
                c_gu = torch.cat([c_gu[:inter].index_select(0, perm), c_gu[inter:].index_select(0, perm)], dim=0)
                c_dn = c_dn.index_select(1, perm)
            if gu_aligned_kept is not None and dn_aligned_kept is not None:
                gu_aligned_kept[p_m] = c_gu.to(dtype=base_dtype)
                dn_aligned_kept[p_m] = c_dn.to(dtype=base_dtype)
            expert_to_cluster[p_m] = c_idx
            alpha = float(w_mem[m_pos].item())
            gu_acc.add_(c_gu, alpha=alpha)
            dn_acc.add_(c_dn, alpha=alpha)

        gu_bases[c_idx] = gu_acc.to(dtype=base_dtype)
        dn_bases[c_idx] = dn_acc.to(dtype=base_dtype)

    # Verify bitwise exact singleton preservation before quantization
    sing_max_err = 0.0
    for c_idx in range(n_sing):
        eid = singleton_eids[c_idx]
        sing_max_err = max(sing_max_err, float((gu_bases[c_idx].float() - gu_f[eid]).abs().max().item()))
        sing_max_err = max(sing_max_err, float((dn_bases[c_idx].float() - dn_f[eid]).abs().max().item()))

    if quantize_bases_int4:
        gu_pk, gu_sc, gu_bases_deq = _int4_g128_roundtrip(gu_bases.float(), group_size=128)
        dn_pk, dn_sc, dn_bases_deq = _int4_g128_roundtrip(dn_bases.float(), group_size=128)
        gu_bases_deq_bf16 = gu_bases_deq.to(torch.bfloat16)
        dn_bases_deq_bf16 = dn_bases_deq.to(torch.bfloat16)
    else:
        gu_pk, gu_sc, gu_bases_deq = None, None, gu_bases.float()
        dn_pk, dn_sc, dn_bases_deq = None, None, dn_bases.float()
        gu_bases_deq_bf16 = gu_bases.to(torch.bfloat16)
        dn_bases_deq_bf16 = dn_bases.to(torch.bfloat16)

    # Optional activation-aware EoRA on BOTH gate_up_proj (gram_in) and down_proj (gram_mid!)
    r_eff = min(max(0, int(eora_rank)), inter, h_dim)
    gu_step3_bf16 = gu_bases.to(torch.bfloat16)[expert_to_cluster]
    dn_step3_bf16 = dn_bases.to(torch.bfloat16)[expert_to_cluster]
    gu_step4_bf16 = gu_bases_deq_bf16[expert_to_cluster] if quantize_bases_int4 else gu_step3_bf16
    dn_step4_bf16 = dn_bases_deq_bf16[expert_to_cluster] if quantize_bases_int4 else dn_step3_bf16
    gu_step5_bf16 = gu_step4_bf16.clone() if r_eff > 0 else gu_step4_bf16
    dn_step5_bf16 = dn_step4_bf16.clone() if r_eff > 0 else dn_step4_bf16

    eora_gu_a = torch.zeros((n_kept, two_i, r_eff), dtype=torch.bfloat16) if r_eff > 0 else None
    eora_gu_b = torch.zeros((n_kept, r_eff, h_dim), dtype=torch.bfloat16) if r_eff > 0 else None
    eora_dn_a = torch.zeros((n_kept, h_dim, r_eff), dtype=torch.bfloat16) if r_eff > 0 else None
    eora_dn_b = torch.zeros((n_kept, r_eff, inter), dtype=torch.bfloat16) if r_eff > 0 else None

    if r_eff > 0 and gu_aligned_kept is not None and dn_aligned_kept is not None:
        for pos in range(n_kept):
            c_idx = int(expert_to_cluster[pos].item())
            res_gu = gu_aligned_kept[pos].float() - gu_bases_deq[c_idx]
            res_dn = dn_aligned_kept[pos].float() - dn_bases_deq[c_idx]
            if float(res_gu.abs().max().item()) > 0.0:
                ag, bg = fit_activation_aware_svd_factors(res_gu, gram_in, rank=r_eff)
                eora_gu_a[pos] = ag.to(torch.bfloat16)
                eora_gu_b[pos] = bg.to(torch.bfloat16)
                gu_step5_bf16[pos] = (gu_step4_bf16[pos].float() + (eora_gu_a[pos].float() @ eora_gu_b[pos].float())).to(torch.bfloat16)
            if float(res_dn.abs().max().item()) > 0.0:
                gram_mid: Optional[torch.Tensor] = None
                if x_in is not None and x_in.numel() > 0:
                    xf_all = x_in.detach().float().reshape(-1, h_dim)
                    g_act = F.linear(xf_all, gu_aligned_kept[pos].float())
                    z_mid = F.silu(g_act[:, :inter]) * g_act[:, inter:]
                    gram_mid = (z_mid.T @ z_mid) / float(max(1, int(z_mid.shape[0])))
                ad, bd = fit_activation_aware_svd_factors(res_dn, gram_mid, rank=r_eff)
                eora_dn_a[pos] = ad.to(torch.bfloat16)
                eora_dn_b[pos] = bd.to(torch.bfloat16)
                dn_step5_bf16[pos] = (dn_step4_bf16[pos].float() + (eora_dn_a[pos].float() @ eora_dn_b[pos].float())).to(torch.bfloat16)

    return {
        "kept_expert_ids": kept_eids,
        "singleton_expert_ids": singleton_eids,
        "tail_expert_ids": tail_eids,
        "tail_clusters_members": tail_clusters_members,
        "expert_to_cluster": expert_to_cluster,
        "num_singletons": int(n_sing),
        "num_bases": int(total_bases),
        "num_tail_clusters": int(len(tail_clusters_members)),
        "eora_rank": int(r_eff),
        "singleton_bf16_max_abs_err": float(sing_max_err),
        "gu_bases_bf16": gu_bases.to(torch.bfloat16),
        "dn_bases_bf16": dn_bases.to(torch.bfloat16),
        "gu_bases_int4": gu_pk,
        "gu_bases_scales": gu_sc,
        "dn_bases_int4": dn_pk,
        "dn_bases_scales": dn_sc,
        "eora_gu_delta_a": eora_gu_a,
        "eora_gu_delta_b": eora_gu_b,
        "eora_dn_delta_a": eora_dn_a,
        "eora_dn_delta_b": eora_dn_b,
        "gu_step3_merged_bf16": gu_step3_bf16,
        "dn_step3_merged_bf16": dn_step3_bf16,
        "gu_step4_int4_no_deltas": gu_step4_bf16,
        "dn_step4_int4_no_deltas": dn_step4_bf16,
        "gu_step5_with_deltas": gu_step5_bf16,
        "dn_step5_with_deltas": dn_step5_bf16,
    }


@torch.no_grad()
def compare_layer_local_vs_cross_layer_tying(
    *,
    x_in: torch.Tensor,
    layer_pair: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    bases_per_layer: int = 8,
    top_k: int = 4,
) -> Dict[str, float]:
    """Arm A1 helper: compares strictly layer-local bases vs cross-layer tied bases on a layer pair."""
    if len(layer_pair) != 2:
        raise ValueError("layer_pair must contain exactly 2 layers.")

    def _moe_out(x: torch.Tensor, gw: torch.Tensor, gu: torch.Tensor, dn: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(F.linear(x.float(), gw.float()), dim=-1)
        tw, ti = torch.topk(probs, k=min(int(top_k), int(gw.shape[0])), dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        inter = int(dn.shape[2])
        out = torch.zeros_like(x, dtype=torch.float32)
        for t in range(x.shape[0]):
            xt = x[t : t + 1].float()
            acc = torch.zeros((1, x.shape[1]), dtype=torch.float32)
            for j in range(tw.shape[1]):
                eid = int(ti[t, j].item())
                h = F.linear(xt, gu[eid].float())
                mid = F.silu(h[:, :inter]) * h[:, inter:]
                acc = acc + float(tw[t, j].item()) * F.linear(mid, dn[eid].float())
            out[t] = acc.squeeze(0)
        return out

    local_mses: List[float] = []
    tied_mses: List[float] = []
    rep_l0: Optional[Dict[str, Any]] = None
    for li, (gw, gu, dn) in enumerate(layer_pair):
        y_ref = _moe_out(x_in, gw, gu, dn)
        sal = compute_exact_layer_reap_saliency(x_in, gw, gu, dn, top_k=top_k)
        rep = merge_layer_step3_repaired(
            gu, dn, sal, x_in=x_in, num_singletons=0, tail_keep=int(gu.shape[0]), tail_clusters=bases_per_layer, eora_rank=0
        )
        y_loc = _moe_out(x_in, gw, rep["gu_step3_merged_bf16"], rep["dn_step3_merged_bf16"])
        local_mses.append(float((y_ref - y_loc).pow(2).mean().item()))
        if li == 0:
            rep_l0 = rep
            tied_mses.append(local_mses[-1])
        else:
            assert rep_l0 is not None
            # Force layer 1 to reuse layer 0's tied bases (cross-layer weight tying)
            gu_tied = rep_l0["gu_bases_bf16"][rep["expert_to_cluster"]]
            dn_tied = rep_l0["dn_bases_bf16"][rep["expert_to_cluster"]]
            y_tied = _moe_out(x_in, gw, gu_tied, dn_tied)
            tied_mses.append(float((y_ref - y_tied).pow(2).mean().item()))

    return {
        "layer_local_mse": round(sum(local_mses) / 2.0, 8),
        "cross_layer_tied_mse": round(sum(tied_mses) / 2.0, 8),
        "layer1_local_mse": round(local_mses[1], 8),
        "layer1_tied_mse": round(tied_mses[1], 8),
    }


@torch.no_grad()
def evaluate_cluster_redirected_vs_sliced_router(
    *,
    hidden_states: torch.Tensor,
    orig_router_weight: torch.Tensor,
    clusters: Sequence[Sequence[int]],
    centroid_ids: Sequence[int],
    top_k: int = 8,
) -> Dict[str, float]:
    """Arm A2 helper: quantifies exact 0.0 KL drift of full kept-expert redirected routing vs centroid slicing."""
    from armstrong.cortex.ream_meta_expert import slice_non_centroid_gate_rows

    xf = hidden_states.detach().float().reshape(-1, int(hidden_states.shape[-1]))
    w_orig = orig_router_weight.detach().float()
    orig_probs = F.softmax(xf @ w_orig.T, dim=-1).clamp_min(1e-12)
    orig_topk = torch.topk(orig_probs, k=min(int(top_k), int(w_orig.shape[0])), dim=-1).indices

    # Full kept-expert router keeps every row unchanged and maps selected eid -> cluster base
    redir_probs = F.softmax(xf @ w_orig.T, dim=-1).clamp_min(1e-12)
    redir_topk = torch.topk(redir_probs, k=min(int(top_k), int(w_orig.shape[0])), dim=-1).indices
    kl_redir = float((orig_probs * (orig_probs.log() - redir_probs.log())).sum(dim=-1).mean().item())
    exact_match = float((orig_topk == redir_topk).all(dim=-1).float().mean().item())

    _w_s, s_metrics = slice_non_centroid_gate_rows(w_orig, clusters, centroid_ids, hidden_states=xf)
    return {
        "redirected_router_kl_vs_orig": round(max(0.0, kl_redir), 8),
        "redirected_top8_exact_match_rate": round(exact_match, 6),
        "sliced_router_kl_vs_unmerged_cluster_sum": float(s_metrics["kl_sliced_vs_unmerged_cluster_sum"]),
        "num_orig_experts": int(w_orig.shape[0]),
        "num_clusters": int(len(clusters)),
    }
