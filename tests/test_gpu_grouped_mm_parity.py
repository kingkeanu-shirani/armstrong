"""Project Armstrong MoE `grouped_mm` parity tests (Audit Issue 7.4).

Compares the project's OWN `ChapSaliencyProfiler._compute_active_expert_swiglu_norms_grouped_mm`
against an independent per-expert SwiGLU reference loop on both CPU and CUDA BF16.
The CUDA test is marked `@pytest.mark.gpu` and reported as `UNTESTED_NO_CUDA` on CPU hosts
(Issue 7.4 remains PENDING_GPU until run on a CUDA GPU).
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import ChapSaliencyProfiler, _get_grouped_mm_fn


class _Mini3DExperts(nn.Module):
    def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(2027)
        self.gate_up_proj = nn.Parameter(
            (torch.randn((num_experts, 2 * inter_dim, hidden_dim), generator=gen) * 0.05).to(device=device, dtype=dtype)
        )
        self.down_proj = nn.Parameter(
            (torch.randn((num_experts, hidden_dim, inter_dim), generator=gen) * 0.05).to(device=device, dtype=dtype)
        )
        self.act_fn = F.silu


class _MiniMoeBlock(nn.Module):
    def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.experts = _Mini3DExperts(num_experts, hidden_dim, inter_dim, dtype=dtype, device=device)


def _independent_per_expert_swiglu_norms(
    moe_block: _MiniMoeBlock,
    hidden_flat: torch.Tensor,
    topk_indices: torch.Tensor,
) -> torch.Tensor:
    """Independent per-expert FP32 reference loop (zero calls to grouped_mm)."""
    h_f = hidden_flat.detach().float()
    gu_w = moe_block.experts.gate_up_proj.detach().float()  # [E, 2I, H]
    dn_w = moe_block.experts.down_proj.detach().float()     # [E, H, I]
    n_tok, top_k = topk_indices.shape
    ref = torch.zeros((n_tok, top_k), device=h_f.device, dtype=torch.float32)
    for t in range(n_tok):
        x = h_f[t : t + 1]
        for k in range(top_k):
            e = int(topk_indices[t, k].item())
            gu = F.linear(x, gu_w[e])
            gate, up = gu.chunk(2, dim=-1)
            mid = F.silu(gate) * up
            y = F.linear(mid, dn_w[e])
            ref[t, k] = y.norm(dim=-1).item()
    return ref


def test_cpu_chap_grouped_mm_matches_independent_per_expert_loop() -> None:
    """CPU parity check of `ChapSaliencyProfiler._compute_active_expert_swiglu_norms_grouped_mm`."""
    if _get_grouped_mm_fn() is None:
        pytest.skip("PyTorch grouped_mm unavailable in this build")

    device = torch.device("cpu")
    moe = _MiniMoeBlock(num_experts=6, hidden_dim=32, inter_dim=16, dtype=torch.float32, device=device)
    gen = torch.Generator(device="cpu").manual_seed(2027)
    x = torch.randn((24, 32), generator=gen, dtype=torch.float32)
    topk = torch.randint(0, 6, (24, 2), generator=gen, dtype=torch.long)

    norms_gmm, _meta = ChapSaliencyProfiler._compute_active_expert_swiglu_norms_grouped_mm(moe, x, topk)
    norms_ref = _independent_per_expert_swiglu_norms(moe, x, topk)

    assert torch.isfinite(norms_gmm).all()
    max_abs = float((norms_gmm.float() - norms_ref).abs().max().item())
    assert max_abs <= 1e-4, f"CPU grouped_mm diverged from per-expert loop: max_abs={max_abs}"


@pytest.mark.gpu
def test_gpu_bf16_grouped_mm_moe_dispatch_parity() -> None:
    """Verify project's own `ChapSaliencyProfiler._compute_active_expert_swiglu_norms_grouped_mm`
    on CUDA BF16 matches the independent per-expert FP32 loop (Issue 7.4 GPU tier).
    """
    if not torch.cuda.is_available():
        pytest.skip("UNTESTED_NO_CUDA: requires active CUDA GPU")

    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    assert (major, minor) >= (2, 9), f"Requires torch >= 2.9 for CUDA _grouped_mm, got {torch.__version__}"
    assert _get_grouped_mm_fn() is not None, "torch._grouped_mm unavailable in installed PyTorch build"

    device = torch.device("cuda")
    moe = _MiniMoeBlock(num_experts=8, hidden_dim=128, inter_dim=64, dtype=torch.bfloat16, device=device)
    gen = torch.Generator(device="cpu").manual_seed(2027)
    x = torch.randn((64, 128), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    topk = torch.randint(0, 8, (64, 2), generator=gen, dtype=torch.long).to(device=device)

    norms_gmm, _meta = ChapSaliencyProfiler._compute_active_expert_swiglu_norms_grouped_mm(moe, x, topk)
    norms_ref = _independent_per_expert_swiglu_norms(moe, x, topk)

    assert torch.isfinite(norms_gmm).all(), "Non-finite output from project grouped_mm path"
    max_abs_diff = float((norms_gmm.float() - norms_ref).abs().max().item())
    cos_sim = float(F.cosine_similarity(norms_gmm.float().flatten().unsqueeze(0), norms_ref.flatten().unsqueeze(0)).item())
    assert max_abs_diff <= 5e-2, f"CUDA BF16 project grouped_mm max_abs_diff too high: {max_abs_diff}"
    assert cos_sim >= 0.999, f"CUDA BF16 project grouped_mm cosine similarity too low: {cos_sim}"
