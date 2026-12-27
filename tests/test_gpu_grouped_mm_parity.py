"""GPU-tier MoE grouped_mm dispatch parity tests (Audit Issue 7.4 GPU tier).

Skipped on CPU hosts and explicitly reported by tests/conftest.py as UNTESTED_NO_CUDA.
Executed in Phase 6A via `pytest -m gpu -v` before downloading 35.952B weights.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.gpu
def test_gpu_bf16_grouped_mm_moe_dispatch_parity() -> None:
    """Verify torch >= 2.9 GPU BF16 torch._grouped_mm matches FP32 per-expert reference."""
    if not torch.cuda.is_available():
        pytest.skip("UNTESTED_NO_CUDA: requires active CUDA GPU")

    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    assert (major, minor) >= (2, 9), f"Phase 6 requires torch >= 2.9 for A100/H100 _grouped_mm, got {torch.__version__}"
    assert hasattr(torch, "_grouped_mm"), "torch._grouped_mm unavailable in installed PyTorch build"

    gen = torch.Generator(device="cuda").manual_seed(2027)
    num_experts = 4
    counts = [16, 16, 16, 16]
    total_tokens = sum(counts)
    in_dim, out_dim = 128, 64

    x_fp32 = torch.randn((total_tokens, in_dim), device="cuda", dtype=torch.float32, generator=gen)
    w_fp32 = torch.randn((num_experts, in_dim, out_dim), device="cuda", dtype=torch.float32, generator=gen) * 0.05

    offs = torch.tensor([16, 32, 48, 64], device="cuda", dtype=torch.int32)
    out_grouped = torch._grouped_mm(x_fp32.to(torch.bfloat16), w_fp32.to(torch.bfloat16), offs=offs).float()

    ref_chunks = []
    start = 0
    for e_idx, cnt in enumerate(counts):
        ref_chunks.append(x_fp32[start : start + cnt] @ w_fp32[e_idx])
        start += cnt
    out_ref = torch.cat(ref_chunks, dim=0)

    assert torch.isfinite(out_grouped).all(), "Non-finite output from torch._grouped_mm"
    max_abs_diff = float((out_grouped - out_ref).abs().max().item())
    cos_sim = float(F.cosine_similarity(out_grouped.flatten().unsqueeze(0), out_ref.flatten().unsqueeze(0)).item())
    assert max_abs_diff <= 5e-2, f"BF16 grouped_mm max_abs_diff too high: {max_abs_diff}"
    assert cos_sim >= 0.999, f"BF16 grouped_mm cosine similarity too low: {cos_sim}"
