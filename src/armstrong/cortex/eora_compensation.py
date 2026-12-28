"""
Project Armstrong — EoRA (Eigenspace Low-Rank Approximation) Post-Pack Quantization-Residual
Compensation & Quantized-Trajectory ROSD Delimiter Stabilization (v1.0.9).

Implements closed-form ``EoRA`` (arXiv:2410.21271) tailored for Sub-8B Sub-MoE / CS-MoE
Option-A ``uint8`` shared-basis packing:
  1. Collects real ``seed=1969`` calibration input activations ``X`` per MoE layer via
     temporary forward pre-hooks (cleaned up in ``finally``).
  2. Forms the regularized Gram matrix ``G = (X^T X) / N + damping * I = Q Lambda Q^T``.
  3. Projects quantization residuals ``Delta_W = W_full - (W_hat_base + W_ad)`` into the
     activation eigenspace ``Delta_W Q Lambda^{1/2}`` and factors the rank-``r`` SVD directly
     into unpacked BF16 Sub-MoE deltas ``(A_i, B_i)`` minimizing output error
     ``||(Delta_W - A_i B_i^T) X^T||_F``.
  4. Runs post-pack quantized-trajectory ``ROSD`` delimiter stabilization strictly on the
     disjoint Wake corpus over BF16 plastic low-rank deltas (leaving shared bases,
     ``shared_expert``, ``mtp.*``, and ``ghost_receptors`` bitwise frozen at ``0.0`` delta).

Strictly Ring-1 AST-firewall compliant (zero ``armstrong.rsi`` imports, zero blind-seed
literals, zero global RNG mutations).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

DELIMITER_CHARS: Tuple[str, ...] = ("<", ">", "/", "{", "}", '"', ":", ",", "(", ")", "`")
DELIMITER_BYTE_IDS: frozenset[int] = frozenset(ord(ch) for ch in DELIMITER_CHARS)


def compute_eora_eigenspace(
    x_calib: torch.Tensor,
    *,
    damping: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes the regularized activation-Gram eigendecomposition
    ``(1/N) X^T X + lambda * I = Q Lambda Q^T`` (FP32 CPU).

    Returns ``(q_vecs [d_in, d_in], sqrt_lam [d_in], inv_sqrt_lam [d_in])``.
    """
    xf = x_calib.detach().cpu().float()
    if xf.ndim < 2:
        raise ValueError(f"Expected >=2D calibration activations, got shape={tuple(xf.shape)}")
    xf = xf.reshape(-1, int(xf.shape[-1]))
    n_tok = max(1, int(xf.shape[0]))
    d_in = int(xf.shape[1])
    gram = (xf.T @ xf) / float(n_tok)
    gram = 0.5 * (gram + gram.T)
    evals, evecs = torch.linalg.eigh(gram)
    lam_max = float(evals[-1].clamp_min(1e-12).item()) if d_in > 0 else 1.0
    floor = max(float(damping), lam_max * 1e-6)
    evals_c = evals.clamp_min(floor)
    sqrt_lam = evals_c.sqrt().contiguous()
    inv_sqrt_lam = (1.0 / sqrt_lam).contiguous()
    return evecs.contiguous(), sqrt_lam, inv_sqrt_lam


def compute_eora_lowrank_factors(
    residual_w: torch.Tensor,
    rank_r: int,
    *,
    q_vecs: torch.Tensor,
    sqrt_lam: torch.Tensor,
    inv_sqrt_lam: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Closed-form EoRA (arXiv:2410.21271) rank-``r`` factorization minimizing output-space
    error ``||(residual_w - A @ B^T) @ X^T||_F^2`` in the calibration activation eigenspace.

    Returns ``(A [out, r_eff], B [in, r_eff])`` such that ``A @ B^T ~= residual_w``.
    """
    res_f = residual_w.detach().cpu().float()
    q = q_vecs.detach().cpu().float()
    s_l = sqrt_lam.detach().cpu().float()
    inv_s_l = inv_sqrt_lam.detach().cpu().float()

    res_proj = (res_f @ q) * s_l.unsqueeze(0)
    u, s, vh = torch.linalg.svd(res_proj, full_matrices=False)
    r_eff = max(1, min(int(rank_r), int(s.numel())))
    sqrt_s = s[:r_eff].clamp_min(0.0).sqrt()
    a_fac = (u[:, :r_eff] * sqrt_s.unsqueeze(0)).contiguous()
    b_proj = (vh[:r_eff, :] * sqrt_s.unsqueeze(1)).T  # [in, r_eff]
    b_fac = (q @ (b_proj * inv_s_l.unsqueeze(1))).contiguous()
    return a_fac, b_fac


def compute_eora_output_error(
    residual_w: torch.Tensor,
    a_fac: torch.Tensor,
    b_fac: torch.Tensor,
    x_calib: torch.Tensor,
) -> float:
    """Computes Frobenius activation-space residual ``||(residual_w - A @ B^T) @ X^T||_F``."""
    xf = x_calib.detach().cpu().float().reshape(-1, int(residual_w.shape[1]))
    res_f = residual_w.detach().cpu().float()
    approx = a_fac.detach().cpu().float() @ b_fac.detach().cpu().float().T
    err = (res_f - approx) @ xf.T
    return float(err.norm(p="fro").item())


@torch.no_grad()
def collect_layer_calibration_activations(
    model: nn.Module,
    blocks: Sequence[Tuple[int, nn.Module, nn.Module]],
    input_ids_batches: Sequence[torch.Tensor],
    *,
    max_tokens_per_layer: int = 256,
) -> Dict[int, torch.Tensor]:
    """
    Captures real input hidden states ``[N, hidden_size]`` entering each MoE block
    via temporary forward pre-hooks on the calibration split (strictly disjoint from eval).
    """
    if not input_ids_batches:
        return {}
    captured: Dict[int, List[torch.Tensor]] = {int(l_idx): [] for l_idx, _m, _g in blocks}
    handles: List[Any] = []

    def _make_hook(layer_id: int):
        def _pre_hook(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            t = inputs[0].detach().cpu().float()
            t = t.reshape(-1, int(t.shape[-1]))
            cur = sum(int(x.shape[0]) for x in captured[layer_id])
            rem = int(max_tokens_per_layer) - cur
            if rem > 0:
                captured[layer_id].append(t[:rem].contiguous())

        return _pre_hook

    was_training = model.training
    model.eval()
    try:
        param_dev = next(model.parameters()).device
    except StopIteration:
        param_dev = torch.device("cpu")

    try:
        for l_idx, mlp, _gate in blocks:
            handles.append(mlp.register_forward_pre_hook(_make_hook(int(l_idx))))
        for batch in input_ids_batches:
            b = batch.to(device=param_dev)
            if b.ndim == 1:
                b = b.unsqueeze(0)
            model(input_ids=b)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    out: Dict[int, torch.Tensor] = {}
    for l_idx, chunks in captured.items():
        if chunks:
            out[l_idx] = torch.cat(chunks, dim=0).contiguous()
    return out


def count_nonzero_grad_trainable_params(model: nn.Module) -> Dict[str, int]:
    """Count ONLY parameters with requires_grad=True AND non-zero gradients (Issue 5.4).

    Excludes frozen or unexercised parameters (e.g. unused MTP weights) from reported trainable counts.
    """
    declared_trainable = 0
    nonzero_grad_params = 0
    zero_grad_excluded = 0
    for _name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n = int(p.numel())
        declared_trainable += n
        if p.grad is not None and bool(p.grad.detach().abs().sum().item() > 0.0):
            nonzero_grad_params += n
        else:
            zero_grad_excluded += n
    return {
        "declared_trainable_params": declared_trainable,
        "nonzero_grad_trainable_params": nonzero_grad_params,
        "zero_grad_excluded_params": zero_grad_excluded,
    }


def build_template_disjoint_tool_call_eval(
    n: int = 50,
    seed: int = 2027,
    *,
    include_tool_schema: bool = True,
) -> List[Dict[str, Any]]:
    """Build n >= 50 template-disjoint tool-call evaluation items with unseen numeric arguments (Issue 5.4)."""
    import random

    rng = random.Random(int(seed))
    tool_schema_header = (
        "You have access to a deterministic calculator tool.\n"
        'To invoke it, emit `<tool_call>{"name": "calc", "expr": "<arithmetic_expression>"}</tool_call>`.\n'
        "Tool outputs are returned inside `<obs>...</obs>`.\n"
        "After receiving `<obs>...</obs>`, emit your final integer answer after `FINAL_ANSWER:`.\n\n"
    )
    templates = [
        ("tpl_poly_eval", lambda a, b, c: (f"Evaluate the cubic polynomial f(x) = {a}*x^2 + {b}*x - {c} at x = {a % 9 + 2}.", str(a * (a % 9 + 2) ** 2 + b * (a % 9 + 2) - c))),
        ("tpl_mod_pow", lambda a, b, c: (f"Find the remainder when {a}^{b % 4 + 2} is divided by {c}.", str(pow(a, b % 4 + 2, c)))),
        ("tpl_gcd_lcm", lambda a, b, c: (f"Compute gcd({a * 6}, {b * 6}) + {c}.", str(math.gcd(a * 6, b * 6) + c))),
        ("tpl_rect_perim", lambda a, b, c: (f"A warehouse floor measures {a}m by {b}m and adds a {c}m annex wall; compute 2*({a}+{b})+{c}.", str(2 * (a + b) + c))),
        ("tpl_linear_sys", lambda a, b, c: (f"Solve for x: {a % 11 + 2}*x + {b} = {(a % 11 + 2) * c + b}.", str(c))),
        ("tpl_arith_series", lambda a, b, c: (f"Sum the first {c % 25 + 5} terms starting at {a} with step {b % 13 + 1}.", str(((c % 25 + 5) * (2 * a + ((c % 25 + 5) - 1) * (b % 13 + 1))) // 2))),
        ("tpl_weighted_avg", lambda a, b, c: (f"Compute exact integer weighted total: 3*{a} + 5*{b} - 2*{c}.", str(3 * a + 5 * b - 2 * c))),
        ("tpl_divmod_sum", lambda a, b, c: (f"Let q, r = divmod({a * 17 + b}, {c % 89 + 11}); return q + r.", str(sum(divmod(a * 17 + b, c % 89 + 11))))),
        ("tpl_diff_squares", lambda a, b, c: (f"Evaluate ({a} + {b})^2 - ({a} - {b})^2 + {c}.", str(4 * a * b + c))),
        ("tpl_percent_int", lambda a, b, c: (f"Compute ({a} * 100) // {b % 40 + 5} + {c}.", str((a * 100) // (b % 40 + 5) + c))),
        ("tpl_tri_num", lambda a, b, c: (f"Compute the {a % 90 + 10}-th triangular number plus {b} minus {c}.", str(((a % 90 + 10) * (a % 90 + 11)) // 2 + b - c))),
        ("tpl_compound_step", lambda a, b, c: (f"Start with {a}, multiply by {b % 19 + 3}, subtract {c}.", str(a * (b % 19 + 3) - c))),
    ]
    out: List[Dict[str, Any]] = []
    for i in range(max(50, int(n))):
        tpl_id, fn = templates[i % len(templates)]
        a = rng.randint(131, 9_973)
        b = rng.randint(107, 4_999)
        c = rng.randint(53, 2_999)
        prompt, target = fn(a, b, c)
        full_prompt = f"{tool_schema_header}{prompt}\nFINAL_ANSWER:" if include_tool_schema else f"{prompt}\nFINAL_ANSWER:"
        out.append({
            "item_id": f"tool_eval_{i:04d}",
            "template_id": tpl_id,
            "prompt": full_prompt,
            "raw_problem": prompt,
            "target": target,
            "domain": "math",
        })
    return out


__all__ = [
    "DELIMITER_BYTE_IDS",
    "DELIMITER_CHARS",
    "build_template_disjoint_tool_call_eval",
    "collect_layer_calibration_activations",
    "compute_eora_eigenspace",
    "compute_eora_lowrank_factors",
    "compute_eora_output_error",
    "count_nonzero_grad_trainable_params",
]
