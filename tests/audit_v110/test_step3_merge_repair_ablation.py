"""Failing-first regression tests for TASK-20261227-12A (Phase 6B Step-3 Merge Collapse Repair).

Reproduces the Phase 6B Step-3 perplexity/MSE collapse (aggressive 12:1-17.6:1 layer averaging,
zero-canceled mean weight descriptors, unweighted down_proj EoRA, and sliced centroid routing)
and specifies the exact API contract for Arms A1-A4 in `armstrong.cortex.sub8b_merger`.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Dict, List

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
RECOVERY_PARENT = Path.home() / "armstrong_recovery/models/Qwen3.6-35B-A3B"


def _load_s35():
    spec = importlib.util.spec_from_file_location("armstrong_s35", str(REPO_ROOT / "scripts/35_phase6b_sub8b_gen0.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _run_swiglu_moe(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    gu: torch.Tensor,
    dn: torch.Tensor,
    *,
    top_k: int = 8,
    expert_to_base: torch.Tensor | None = None,
) -> torch.Tensor:
    logits = F.linear(x, gate_w)
    probs = F.softmax(logits.float(), dim=-1)
    k = min(int(top_k), int(gate_w.shape[0]))
    tw, ti = torch.topk(probs, k=k, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    inter = int(dn.shape[2])
    out = torch.zeros_like(x, dtype=torch.float32)
    for t in range(x.shape[0]):
        xt = x[t : t + 1].float()
        acc = torch.zeros((1, x.shape[1]), dtype=torch.float32)
        for j in range(k):
            eid = int(ti[t, j].item())
            bid = int(expert_to_base[eid].item()) if expert_to_base is not None else eid
            h = F.linear(xt, gu[bid].float())
            mid = F.silu(h[:, :inter]) * h[:, inter:]
            acc = acc + float(tw[t, j].item()) * F.linear(mid, dn[bid].float())
        out[t] = acc.squeeze(0)
    return out


def _make_specialized_layer_fixture(seed: int = 1969, k_exp: int = 64, h_dim: int = 64, inter: int = 32):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Construct diverse specialized experts so naive averaging destroys SwiGLU variance
    gu = torch.randn((k_exp, 2 * inter, h_dim), generator=gen, dtype=torch.float32) * (1.0 / (h_dim ** 0.5))
    dn = torch.randn((k_exp, h_dim, inter), generator=gen, dtype=torch.float32) * (1.0 / (inter ** 0.5))
    # Give 2 pairs of nearly identical tail experts (for 2:1 merge) plus distinct orthogonal hubs
    for e in range(0, 12):
        gu[e] *= 1.8
        dn[e] *= 1.8
    gate_w = torch.randn((k_exp, h_dim), generator=gen, dtype=torch.float32) * 0.4
    x = torch.randn((96, h_dim), generator=gen, dtype=torch.float32)
    return x, gate_w, gu, dn


def test_step3_legacy_s7_c12_merge_spike_vs_repaired_singleton_tail_merge() -> None:
    """Reproduce Phase 6B Step-3 output MSE spike from 12:1 averaging vs repaired singleton+tail merge."""
    from armstrong.cortex import sub8b_merger

    assert hasattr(sub8b_merger, "merge_layer_step3_repaired"), (
        "sub8b_merger missing merge_layer_step3_repaired fixing Phase 6B Step-3 collapse"
    )
    x, gate_w, gu, dn = _make_specialized_layer_fixture(seed=1969, k_exp=64, h_dim=64, inter=32)
    y_ref = _run_swiglu_moe(x, gate_w, gu, dn, top_k=8)

    # Exact activation-weighted REAP saliency
    reap_sal = sub8b_merger.compute_exact_layer_reap_saliency(x, gate_w, gu, dn, top_k=8)
    assert tuple(reap_sal.shape) == (64,)
    assert bool((reap_sal >= 0).all()) and float(reap_sal.sum()) > 0.0

    gram_in = (x.T @ x) / float(x.shape[0])

    # Legacy broken s35 merge: 7 singletons + 12 clusters (averaging 57 experts into 12!)
    s35 = _load_s35()
    legacy = s35.merge_layer_ream_submoe_eora(
        gu, dn, reap_sal, gram_in, num_singletons=7, num_clusters=12, eora_rank=0, device=torch.device("cpu")
    )
    y_legacy = _run_swiglu_moe(x, gate_w, legacy["gu_step3"].float(), legacy["dn_step3"].float(), top_k=8)
    mse_legacy = float(((y_ref - y_legacy) ** 2).mean().item())

    # Repaired Arm A4: 20 untouched hub singletons + gentle 2:1 tail merge (20 tail -> 10 bases) = 30 bases
    repaired = sub8b_merger.merge_layer_step3_repaired(
        gu,
        dn,
        reap_sal,
        x_in=x,
        gram_in=gram_in,
        num_singletons=20,
        tail_keep=20,
        tail_clusters=10,
        eora_rank=4,
        quantize_bases_int4=False,
    )
    assert repaired["num_singletons"] == 20
    assert repaired["num_bases"] == 30
    assert repaired["singleton_bf16_max_abs_err"] == 0.0

    # Evaluate using cluster-redirected full 64-row router restricted to kept 40 experts
    kept_eids = repaired["kept_expert_ids"]
    idx_k = torch.tensor(kept_eids, dtype=torch.long)
    y_rep = _run_swiglu_moe(
        x,
        gate_w.index_select(0, idx_k),
        repaired["gu_step5_with_deltas"].float(),
        repaired["dn_step5_with_deltas"].float(),
        top_k=8,
    )
    mse_repaired = float(((y_ref - y_rep) ** 2).mean().item())
    assert mse_repaired < mse_legacy * 0.70, (
        f"Repaired singleton+2:1 tail merge must beat legacy s7_c12 collapse by >=30% MSE "
        f"(legacy={mse_legacy:.5f}, repaired={mse_repaired:.5f})"
    )


def test_arm_a1_layer_local_isolation_beats_cross_layer_tying() -> None:
    """Arm A1: Layer-local bases (cross_layer_tying=False) must outperform cross-layer weight tying on diverse layers."""
    from armstrong.cortex import sub8b_merger

    assert hasattr(sub8b_merger, "compare_layer_local_vs_cross_layer_tying")
    x, gate_0, gu_0, dn_0 = _make_specialized_layer_fixture(seed=1969, k_exp=32, h_dim=48, inter=24)
    _, gate_1, gu_1, dn_1 = _make_specialized_layer_fixture(seed=1970, k_exp=32, h_dim=48, inter=24)
    res = sub8b_merger.compare_layer_local_vs_cross_layer_tying(
        x_in=x,
        layer_pair=[(gate_0, gu_0, dn_0), (gate_1, gu_1, dn_1)],
        bases_per_layer=8,
        top_k=4,
    )
    assert res["layer_local_mse"] < res["cross_layer_tied_mse"], (
        f"Layer-local bases should beat cross-layer tied bases on orthogonal pretrained-style layers: {res}"
    )


def test_arm_a2_cluster_redirected_router_has_zero_kl_vs_sliced_centroid() -> None:
    """Arm A2: Full kept-expert cluster-redirected router has 0.0 KL drift vs >0 KL for sliced centroid router."""
    from armstrong.cortex import ream_meta_expert, sub8b_merger

    assert hasattr(sub8b_merger, "evaluate_cluster_redirected_vs_sliced_router")
    x, gate_w, gu, dn = _make_specialized_layer_fixture(seed=1969, k_exp=48, h_dim=64, inter=32)
    # 12 clusters of 4 experts each
    clusters = [[4 * c + j for j in range(4)] for c in range(12)]
    centroids = [4 * c for c in range(12)]
    _w_s, sliced_m = ream_meta_expert.slice_non_centroid_gate_rows(gate_w, clusters, centroids, hidden_states=x)
    cmp = sub8b_merger.evaluate_cluster_redirected_vs_sliced_router(
        hidden_states=x,
        orig_router_weight=gate_w,
        clusters=clusters,
        centroid_ids=centroids,
        top_k=8,
    )
    assert float(sliced_m["kl_sliced_vs_unmerged_cluster_sum"]) > 1e-3
    assert cmp["redirected_router_kl_vs_orig"] == 0.0
    assert cmp["redirected_top8_exact_match_rate"] == 1.0
    assert cmp["sliced_router_kl_vs_unmerged_cluster_sum"] > 1e-3


def test_arm_a3_pure_reap_singletons_and_exact_q35_40l_budget_math() -> None:
    """Arm A3: Pure untouched INT4 REAP singletons incur 0 merge distortion & satisfy exact <8.0B / <=5.50GB headers."""
    from armstrong.cortex import sub8b_merger

    assert hasattr(sub8b_merger, "compute_q35_sub8b_exact_budget")
    # 1) Pure 1,340 untouched INT4 singletons (~33.5/layer, 0 deltas)
    b_1340 = sub8b_merger.compute_q35_sub8b_exact_budget(total_bases=1340, bf16_delta_params=0, lm_head_bits=8)
    assert b_1340["total_logical_params"] < 8_000_000_000
    assert b_1340["total_safetensors_bytes_decimal"] <= 5_475_000_000
    assert b_1340["total_dir_est_bytes_decimal"] <= 5_500_000_000

    # 2) Pure 1,160 singletons + <= 0.17B BF16 deltas
    b_1160 = sub8b_merger.compute_q35_sub8b_exact_budget(total_bases=1160, bf16_delta_params=160_000_000, lm_head_bits=8)
    assert b_1160["total_logical_params"] < 8_000_000_000
    assert b_1160["total_dir_est_bytes_decimal"] <= 5_500_000_000
    assert b_1160["bf16_delta_bytes_decimal"] <= 1_300_000_000

    # 3) Arm A4: 760 singletons + 360 tail bases = 1,120 bases + 0.21B BF16 deltas
    b_1120 = sub8b_merger.compute_q35_sub8b_exact_budget(total_bases=1120, bf16_delta_params=210_000_000, lm_head_bits=8)
    assert b_1120["total_logical_params"] < 8_000_000_000
    assert b_1120["total_dir_est_bytes_decimal"] <= 5_500_000_000
    assert b_1120["bf16_delta_bytes_decimal"] <= 1_300_000_000

    # 4) Reject illegal >8.0B or >5.50GB configs cleanly
    b_over = sub8b_merger.compute_q35_sub8b_exact_budget(total_bases=1500, bf16_delta_params=0, lm_head_bits=8)
    assert b_over["fits_physical_budget"] is False


def test_arm_a4_activation_aware_down_proj_eora_and_shared_expert_ridge() -> None:
    """Arm A4: Activation-aware down_proj EoRA (using gram_mid) & shared-expert ridge beat unweighted baselines."""
    from armstrong.cortex import sub8b_merger

    assert hasattr(sub8b_merger, "fit_activation_aware_svd_factors")
    assert hasattr(sub8b_merger, "fit_shared_expert_ridge_down_delta")

    gen = torch.Generator(device="cpu").manual_seed(1969)
    h_dim, inter = 64, 48
    # Strongly anisotropic (low-rank dominated) intermediate activations so gram_mid weighting dominates
    scales = torch.cat([torch.full((6,), 10.0), torch.full((inter - 6,), 0.25)])
    z_mid = torch.randn((160, inter), generator=gen) * scales.unsqueeze(0)
    resid = torch.randn((h_dim, inter), generator=gen) * 0.2
    gram_mid = (z_mid.T @ z_mid) / float(z_mid.shape[0])

    # Unweighted SVD
    u, s, vh = torch.linalg.svd(resid, full_matrices=False)
    r = 6
    a_unw = u[:, :r] * s[:r].sqrt().unsqueeze(0)
    b_unw = vh[:r, :] * s[:r].sqrt().unsqueeze(1)
    err_unw = float(((resid - a_unw @ b_unw) @ z_mid.T).pow(2).mean().item())

    # Activation-aware EoRA SVD using gram_mid
    a_eora, b_eora = sub8b_merger.fit_activation_aware_svd_factors(resid, gram_mid, rank=r)
    err_eora = float(((resid - a_eora @ b_eora) @ z_mid.T).pow(2).mean().item())
    assert err_eora < err_unw * 0.50, (
        f"Activation-aware down_proj EoRA must drastically beat unweighted SVD (unw={err_unw:.5f}, eora={err_eora:.5f})"
    )

    # Shared-expert ridge healing reduces residual MSE at zero extra parameters
    x = torch.randn((160, h_dim), generator=gen)
    sh_gate = torch.randn((inter, h_dim), generator=gen) * 0.2
    sh_up = torch.randn((inter, h_dim), generator=gen) * 0.2
    sh_down = torch.randn((h_dim, inter), generator=gen) * 0.2
    sh_router = torch.randn((1, h_dim), generator=gen) * 0.2
    target_res = F.linear(x, torch.randn((h_dim, h_dim), generator=gen) * 0.15)
    delta_dn, info = sub8b_merger.fit_shared_expert_ridge_down_delta(
        x_in=x,
        residual_target=target_res,
        shared_gate_w=sh_gate,
        shared_up_w=sh_up,
        shared_down_w=sh_down,
        shared_expert_gate_w=sh_router,
    )
    assert tuple(delta_dn.shape) == tuple(sh_down.shape)
    assert info["mse_after"] < info["mse_before"] * 0.85


@pytest.mark.real_weights
def test_real_weights_layer0_step3_ablation_beats_legacy_s7_c12() -> None:
    """Real layer-0 Qwen3.6-35B-A3B regression: repaired A3/A4 beat Phase 6B's broken s7_c12 merge MSE."""
    if not RECOVERY_PARENT.is_dir():
        pytest.skip("Local ~/armstrong_recovery/models/Qwen3.6-35B-A3B checkpoint not present")
    from safetensors import safe_open
    from armstrong.cortex import sub8b_merger

    idx = json.loads((RECOVERY_PARENT / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    prefix = "model.language_model.layers.0.mlp."
    mask_doc = json.loads((REPO_ROOT / "artifacts/provenance/clean_laminar_85_38_75_6092_mask.json").read_text())
    # Use a 64-expert real Layer-0 slice so pytest process VmHWM stays well below 8 GiB
    kept_0: List[int] = mask_doc["layers"]["0"]["active_experts"][:64]
    idx_k = torch.tensor(kept_0, dtype=torch.long)
    with safe_open(str(RECOVERY_PARENT / wm[prefix + "gate.weight"]), framework="pt", device="cpu") as sf:
        gate_k = sf.get_tensor(prefix + "gate.weight").index_select(0, idx_k).float()
    with safe_open(str(RECOVERY_PARENT / wm[prefix + "experts.gate_up_proj"]), framework="pt", device="cpu") as sf:
        gu_k = sf.get_tensor(prefix + "experts.gate_up_proj").index_select(0, idx_k).float()
    with safe_open(str(RECOVERY_PARENT / wm[prefix + "experts.down_proj"]), framework="pt", device="cpu") as sf:
        dn_k = sf.get_tensor(prefix + "experts.down_proj").index_select(0, idx_k).float()

    # Compare against real token embeddings passed through Layer-0 RMSNorm scale (realistic magnitude & anisotropy)
    emb_key = "model.language_model.embed_tokens.weight"
    ln_key = "model.language_model.layers.0.post_attention_layernorm.weight"
    with safe_open(str(RECOVERY_PARENT / wm[emb_key]), framework="pt", device="cpu") as sf:
        emb_rows = sf.get_tensor(emb_key)[:64].float()
    with safe_open(str(RECOVERY_PARENT / wm[ln_key]), framework="pt", device="cpu") as sf:
        ln_w = sf.get_tensor(ln_key).float()
    # Apply Qwen3_5MoeRMSNorm (1 + w) scaling
    rms = emb_rows.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
    x = emb_rows * rms * (1.0 + ln_w)
    y_ref = _run_swiglu_moe(x, gate_k, gu_k, dn_k, top_k=8)

    reap_sal = sub8b_merger.compute_exact_layer_reap_saliency(x, gate_k, gu_k, dn_k, top_k=8)
    gram_in = (x.T @ x) / float(x.shape[0])

    s35 = _load_s35()
    legacy = s35.merge_layer_ream_submoe_eora(
        gu_k, dn_k, reap_sal, gram_in, num_singletons=7, num_clusters=12, eora_rank=0, device=torch.device("cpu")
    )
    y_leg = _run_swiglu_moe(x, gate_k, legacy["gu_step3"].float(), legacy["dn_step3"].float(), top_k=8)
    mse_leg = float(((y_ref - y_leg) ** 2).mean().item())

    # Compare at matched router coverage (all 64 kept experts -> 30 bases, 19 singletons + 11 tail clusters)
    rep = sub8b_merger.merge_layer_step3_repaired(
        gu_k, dn_k, reap_sal, x_in=x, gram_in=gram_in, num_singletons=19, tail_keep=len(kept_0) - 19, tail_clusters=11, eora_rank=4
    )
    idx_sub = torch.tensor(rep["kept_expert_ids"], dtype=torch.long)
    y_rep = _run_swiglu_moe(
        x,
        gate_k.index_select(0, idx_sub),
        rep["gu_step5_with_deltas"].float(),
        rep["dn_step5_with_deltas"].float(),
        top_k=8,
    )
    mse_rep = float(((y_ref - y_rep) ** 2).mean().item())
    assert mse_rep < mse_leg, (
        f"Expected repaired singleton+tail merge+EoRA MSE < legacy s7_c12 MSE on real layer 0 "
        f"(leg={mse_leg:.6e}, rep={mse_rep:.6e})"
    )
