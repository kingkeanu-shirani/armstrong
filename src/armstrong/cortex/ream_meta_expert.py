"""
Project Armstrong — REAM Neuron-Permutation Alignment, Non-Centroid Gate-Row Slicing
& Meta Expert MR75 + Loop2 + F2L2 Pool Topology.

Extracted cleanly from ``sub8b_merger.py`` to keep Ring-1 AST complexity low:
  - **REAM** (arXiv:2604.04356) & **REAP** (arXiv:2510.13999) cluster centroids:
    Aligns SwiGLU intermediate neurons ``(gate, up, down)`` across cluster members
    to the REAP-salient centroid with exact functional invariance, and slices exact
    centroid router rows (eliminating tied-gate logit-sum distortion).
  - **Meta Expert MR75 + Loop2 + F2L2** (arXiv:2610.27598):
    Splits interior layers round-robin across ``2`` interleaved sub-pools (no adjacent
    layers share a Meta sub-pool), keeping ``2 + 2`` prelude/coda Local-only (``F2L2``)
    and ``75%`` Meta / ``25%`` layer-private Local inside every interior pool layer.

Strictly Ring-1 AST-firewall compliant (zero ``armstrong.rsi`` imports, zero
blind-seed literals, zero global RNG mutations).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def resolve_untied_prelude_coda_layers(
    num_layers: int,
    *,
    prelude_layers: int = 2,
    coda_layers: int = 2,
) -> Tuple[List[int], List[int]]:
    """
    Returns ``(prelude_ids, coda_ids)`` kept untied across layers (``2 + 2`` = ``L0-L1``
    and ``L38-L39`` on 40L; ``first + last`` on miniature checkpoints < 8 layers).
    """
    n = max(1, int(num_layers))
    if n >= 8:
        p_n = min(int(prelude_layers), max(1, n // 4))
        c_n = min(int(coda_layers), max(1, n // 4))
    elif n >= 2:
        p_n, c_n = 1, 1
    else:
        return [0], []
    prelude = list(range(p_n))
    coda = [idx for idx in range(n - c_n, n) if idx not in set(prelude)]
    return prelude, coda


def _split_pool_into_chunks(pool_layers: Sequence[int], max_chunk: int = 3) -> List[List[int]]:
    """Splits a Loop2 pool into size 2-3 chunks, avoiding orphan singletons when len >= 2."""
    items = [int(x) for x in pool_layers]
    n = len(items)
    if n <= 1:
        return [items] if items else []
    chunks: List[List[int]] = []
    i = 0
    while i < n:
        rem = n - i
        if rem == 4:
            chunks.append(items[i : i + 2])
            chunks.append(items[i + 2 : i + 4])
            break
        take = min(max_chunk, rem)
        chunks.append(items[i : i + take])
        i += take
    return chunks


def resolve_meta_expert_loop2_pools(
    num_layers: int,
    *,
    prelude_layers: int = 2,
    coda_layers: int = 2,
    gdn_interval: int = 4,
    loop_pools: int = 2,
    gdn_only: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Constructs Meta Expert ``MR75 + Loop2 + F2L2`` cross-layer sharing pools (arXiv:2610.27598).
    """
    n = max(1, int(num_layers))
    prelude, coda = resolve_untied_prelude_coda_layers(
        n, prelude_layers=prelude_layers, coda_layers=coda_layers
    )
    untied_set = set(prelude) | set(coda)
    use_gdn_only = (n >= 12) if gdn_only is None else bool(gdn_only)
    interior = [
        l_idx
        for l_idx in range(n)
        if (l_idx not in untied_set)
        and ((not use_gdn_only) or ((l_idx + 1) % max(2, int(gdn_interval)) != 0))
    ]
    n_pools = min(max(1, int(loop_pools)), max(1, len(interior) // 2))
    pools: Dict[str, List[int]] = {f"pool_{p}": [] for p in range(n_pools)}
    pool_chunks: List[Dict[str, Any]] = []
    for idx, l_idx in enumerate(interior):
        pools[f"pool_{idx % n_pools}"].append(l_idx)
    for p_idx in range(n_pools):
        p_name = f"pool_{p_idx}"
        for c_id, ch in enumerate(_split_pool_into_chunks(pools[p_name], max_chunk=3)):
            if len(ch) >= 2:
                pool_chunks.append({
                    "pool_id": p_name,
                    "pool_index": p_idx,
                    "chunk_index": c_id,
                    "member_layers": ch,
                })
    return {
        "untied_prelude_layers": prelude,
        "untied_coda_layers": coda,
        "local_only_layers_f2l2": sorted(untied_set),
        "interior_layers": interior,
        "gdn_only": use_gdn_only,
        "loop_pools": n_pools,
        "pools": pools,
        "chunks": pool_chunks,
    }


def _swiglu_neuron_signatures(
    gate_up: torch.Tensor,
    down: torch.Tensor,
    *,
    mid_act: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Builds L2-normalized per-intermediate-neuron feature vectors ``[I, D_sig]``."""
    gu_f = gate_up.detach().float()
    dn_f = down.detach().float()
    inter = int(dn_f.shape[1])
    parts = [
        F.normalize(gu_f[:inter], p=2, dim=-1, eps=1e-8),
        F.normalize(gu_f[inter : 2 * inter], p=2, dim=-1, eps=1e-8),
        F.normalize(dn_f.T, p=2, dim=-1, eps=1e-8),
    ]
    if mid_act is not None:
        m = mid_act.detach().float().reshape(-1, inter).T
        parts.append(F.normalize(m, p=2, dim=-1, eps=1e-8))
    return F.normalize(torch.cat(parts, dim=-1), p=2, dim=-1, eps=1e-8)


def _solve_max_cosine_bijection(sim: torch.Tensor, *, max_two_opt_passes: int = 8) -> torch.Tensor:
    """
    Deterministic max-similarity bijection ``perm[j] = i`` mapping candidate neuron ``i``
    to reference neuron ``j`` (greedy seeding + monotonic 2-opt, never worse than identity).
    """
    n = int(sim.shape[0])
    if n <= 1:
        return torch.arange(n, dtype=torch.long, device=sim.device)
    s_cpu = sim.detach().cpu().float()
    id_score = float(torch.diagonal(s_cpu).sum().item())

    flat_order = torch.argsort(s_cpu.reshape(-1), descending=True)
    used_ref = [False] * n
    used_cand = [False] * n
    perm_list = [-1] * n
    assigned = 0
    for idx_t in flat_order.tolist():
        cand_i = idx_t // n
        ref_j = idx_t % n
        if (not used_ref[ref_j]) and (not used_cand[cand_i]):
            perm_list[ref_j] = cand_i
            used_ref[ref_j] = True
            used_cand[cand_i] = True
            assigned += 1
            if assigned == n:
                break

    if sum(float(s_cpu[perm_list[j], j].item()) for j in range(n)) < id_score:
        perm_list = list(range(n))

    for _ in range(max(0, int(max_two_opt_passes))):
        improved = False
        for i in range(n - 1):
            pi = perm_list[i]
            s_ii = float(s_cpu[pi, i].item())
            for j in range(i + 1, n):
                pj = perm_list[j]
                gain = (float(s_cpu[pj, i].item()) + float(s_cpu[pi, j].item())) - (s_ii + float(s_cpu[pj, j].item()))
                if gain > 1e-6:
                    perm_list[i], perm_list[j] = pj, pi
                    pi = pj
                    s_ii = float(s_cpu[pi, i].item())
                    improved = True
        if not improved:
            break

    return torch.tensor(perm_list, dtype=torch.long, device=sim.device)


def compute_ream_neuron_permutation(
    ref_gate_up: torch.Tensor,
    ref_down: torch.Tensor,
    cand_gate_up: torch.Tensor,
    cand_down: torch.Tensor,
    *,
    ref_mid_act: Optional[torch.Tensor] = None,
    cand_mid_act: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float, float]:
    """
    Computes REAM (arXiv:2604.04356) SwiGLU neuron permutation ``perm`` mapping
    candidate expert channels onto the REAP-salient reference centroid frame.
    """
    ref_sig = _swiglu_neuron_signatures(ref_gate_up, ref_down, mid_act=ref_mid_act)
    cand_sig = _swiglu_neuron_signatures(cand_gate_up, cand_down, mid_act=cand_mid_act)
    sim = cand_sig @ ref_sig.T
    cos_before = float(torch.diagonal(sim).mean().item())
    perm = _solve_max_cosine_bijection(sim)
    cos_after = float(sim[perm, torch.arange(int(sim.shape[1]), device=sim.device)].mean().item())
    return perm, cos_before, cos_after


def apply_swiglu_neuron_permutation(
    gate_up: torch.Tensor,
    down: torch.Tensor,
    perm: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies intermediate-neuron bijection ``perm`` to SwiGLU ``(gate_up [2I, H], down [H, I])``.
    Exact functional invariance: ``down[:, perm](silu(gate[perm] x) * (up[perm] x)) == expert(x)``.
    """
    inter = int(down.shape[1])
    idx = perm.to(device=gate_up.device, dtype=torch.long)
    gu_p = torch.cat([gate_up[:inter].index_select(0, idx), gate_up[inter : 2 * inter].index_select(0, idx)], dim=0).contiguous()
    dn_p = down.index_select(1, idx.to(device=down.device)).contiguous()
    return gu_p, dn_p


@torch.no_grad()
def align_cluster_swiglu_ream(
    gu_weights: Mapping[int, torch.Tensor],
    dn_weights: Mapping[int, torch.Tensor],
    saliency_weights: Mapping[int, float],
    *,
    h_in: Optional[torch.Tensor] = None,
) -> Tuple[int, Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[str, Any]]:
    """
    Selects REAP-salient centroid ``e* = argmax S_e`` and REAM-aligns non-centroid
    SwiGLU experts to ``e*`` while preserving per-expert input-output equivalence.
    """
    eids = sorted(int(e) for e in gu_weights.keys())
    if not eids:
        raise ValueError("Cluster weights must be non-empty for REAM alignment.")
    centroid_eid = max(eids, key=lambda e: (float(saliency_weights.get(e, 0.0)), -e))
    ref_gu = gu_weights[centroid_eid].detach().float()
    ref_dn = dn_weights[centroid_eid].detach().float()
    inter = int(ref_dn.shape[1])

    ref_mid: Optional[torch.Tensor] = None
    if h_in is not None:
        h_f = h_in.detach().float()
        ref_mid = F.silu(F.linear(h_f, ref_gu[:inter])) * F.linear(h_f, ref_gu[inter : 2 * inter])

    aligned_gu: Dict[int, torch.Tensor] = {centroid_eid: ref_gu.contiguous()}
    aligned_dn: Dict[int, torch.Tensor] = {centroid_eid: ref_dn.contiguous()}
    cos_b_list: List[float] = []
    cos_a_list: List[float] = []
    max_inv_err = 0.0

    for eid in eids:
        if eid == centroid_eid:
            continue
        c_gu = gu_weights[eid].detach().float()
        c_dn = dn_weights[eid].detach().float()
        c_mid: Optional[torch.Tensor] = None
        if h_in is not None:
            h_f = h_in.detach().float()
            c_mid = F.silu(F.linear(h_f, c_gu[:inter])) * F.linear(h_f, c_gu[inter : 2 * inter])
        perm, cb, ca = compute_ream_neuron_permutation(
            ref_gu, ref_dn, c_gu, c_dn, ref_mid_act=ref_mid, cand_mid_act=c_mid
        )
        gu_p, dn_p = apply_swiglu_neuron_permutation(c_gu, c_dn, perm)
        if h_in is not None and c_mid is not None:
            h_f = h_in.detach().float()
            y_orig = F.linear(c_mid, c_dn)
            y_perm = F.linear(F.silu(F.linear(h_f, gu_p[:inter])) * F.linear(h_f, gu_p[inter : 2 * inter]), dn_p)
            max_inv_err = max(max_inv_err, float((y_orig - y_perm).abs().max().item()))
        aligned_gu[eid] = gu_p
        aligned_dn[eid] = dn_p
        cos_b_list.append(cb)
        cos_a_list.append(ca)

    mean_cb = sum(cos_b_list) / max(len(cos_b_list), 1) if cos_b_list else 1.0
    mean_ca = sum(cos_a_list) / max(len(cos_a_list), 1) if cos_a_list else 1.0
    return centroid_eid, aligned_gu, aligned_dn, {
        "centroid_expert_id": int(centroid_eid),
        "non_centroid_aligned_count": len(cos_b_list),
        "ream_mean_cosine_before": round(mean_cb, 6),
        "ream_mean_cosine_after": round(mean_ca, 6),
        "ream_cosine_gain": round(mean_ca - mean_cb, 6),
        "swiglu_invariance_max_abs_err": float(max_inv_err),
    }


def slice_non_centroid_gate_rows(
    orig_router_weight: torch.Tensor,
    clusters: Sequence[Sequence[int]],
    centroid_ids: Sequence[int],
    *,
    hidden_states: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    REAM non-centroid gate-row slicing: keeps exact centroid router rows ``W_orig[e*_c]``
    and discards non-centroid rows, eliminating tied-gate logit-sum distortion.
    """
    w_orig = orig_router_weight.detach().float()
    c_idx_t = torch.tensor([int(e) for e in centroid_ids], dtype=torch.long, device=w_orig.device)
    w_sliced = w_orig.index_select(0, c_idx_t).contiguous()
    w_mean = torch.zeros_like(w_sliced)
    w_sum = torch.zeros_like(w_sliced)
    for c_i, members in enumerate(clusters):
        m_t = torch.tensor([int(e) for e in members], dtype=torch.long, device=w_orig.device)
        w_mean[c_i] = w_orig.index_select(0, m_t).mean(dim=0)
        w_sum[c_i] = w_orig.index_select(0, m_t).sum(dim=0)

    if hidden_states is None:
        gen = torch.Generator(device="cpu").manual_seed(1969)
        xf = torch.randn((32, int(w_orig.shape[1])), generator=gen, dtype=torch.float32).to(w_orig.device)
    else:
        xf = hidden_states.detach().float().reshape(-1, int(w_orig.shape[1]))

    orig_logits = xf @ w_orig.T
    p_orig_full = F.softmax(orig_logits, dim=-1)
    # Cluster-summed probability mass from the unmerged 256-expert router (true pre-merge target, Issue 5.8)
    p_unmerged_cluster = torch.zeros((xf.shape[0], len(clusters)), dtype=torch.float32, device=w_orig.device)
    for c_i, members in enumerate(clusters):
        m_t = torch.tensor([int(e) for e in members], dtype=torch.long, device=w_orig.device)
        p_unmerged_cluster[:, c_i] = p_orig_full.index_select(1, m_t).sum(dim=1)
    p_unmerged_cluster = p_unmerged_cluster.clamp_min(1e-12)

    ref_logits = xf @ w_sliced.T
    mean_logits = xf @ w_mean.T
    sum_logits = xf @ w_sum.T
    p_ref = F.softmax(ref_logits, dim=-1).clamp_min(1e-12)
    kl_sliced_vs_unmerged = float(
        (p_unmerged_cluster * (p_unmerged_cluster.log() - F.log_softmax(ref_logits, dim=-1))).sum(dim=-1).mean().item()
    )
    kl_mean_vs_unmerged = float(
        (p_unmerged_cluster * (p_unmerged_cluster.log() - F.log_softmax(mean_logits, dim=-1))).sum(dim=-1).mean().item()
    )
    kl_sum_vs_unmerged = float(
        (p_unmerged_cluster * (p_unmerged_cluster.log() - F.log_softmax(sum_logits, dim=-1))).sum(dim=-1).mean().item()
    )
    kl_mean = float((p_ref * (p_ref.log() - F.log_softmax(mean_logits, dim=-1))).sum(dim=-1).mean().item())
    kl_sum = float((p_ref * (p_ref.log() - F.log_softmax(sum_logits, dim=-1))).sum(dim=-1).mean().item())
    return w_sliced, {
        "num_clusters": float(len(clusters)),
        "centroid_gate_max_abs_drift": float((w_sliced - w_orig.index_select(0, c_idx_t)).abs().max().item()),
        "kl_sliced_vs_unmerged_cluster_sum": round(max(0.0, kl_sliced_vs_unmerged), 8),
        "kl_mean_gate_vs_unmerged_cluster_sum": round(max(0.0, kl_mean_vs_unmerged), 8),
        "kl_logit_sum_vs_unmerged_cluster_sum": round(max(0.0, kl_sum_vs_unmerged), 8),
        "kl_mean_gate_vs_centroid": round(kl_mean, 8),
        "kl_logit_sum_vs_centroid": round(kl_sum, 8),
        "l2_mean_gate_distortion": round(float((ref_logits - mean_logits).norm(dim=-1).mean().item()), 6),
        "l2_logit_sum_distortion": round(float((ref_logits - sum_logits).norm(dim=-1).mean().item()), 6),
    }


def refit_rank_r_factors(target_residual: torch.Tensor, rank_r: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Error-feedback rank-``r`` SVD factorization ``A @ B^T ≈ target_residual``."""
    u, s, vh = torch.linalg.svd(target_residual.float(), full_matrices=False)
    r_eff = max(1, min(int(rank_r), int(s.numel())))
    sqrt_s = s[:r_eff].clamp_min(0.0).sqrt()
    return (u[:, :r_eff] * sqrt_s.unsqueeze(0)).contiguous(), (vh[:r_eff, :] * sqrt_s.unsqueeze(1)).T.contiguous()
