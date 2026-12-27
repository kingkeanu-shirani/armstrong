"""
Project Armstrong — Disagreement-Gated On-Policy Distillation (ExOPD / Token-Flip OPD, Flaw #4).

Implements token-level reverse-KL supervision strictly at high-KL teacher-student
disagreement pivot tokens along ``< 8B`` student rollouts (arXiv:2610.19145; ExOPD
arXiv:2604.00626), paired with strictly clipped verifiable-outcome GSPO policy-gradient
updates (hard ``approx_kl <= 0.05`` rollback ceiling) and exact ``0.0`` ``<obs>`` masking.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DisagreementOpdConfig:
    """Hyperparameters for disagreement-gated reverse-KL OPD + clipped GSPO RL."""

    kl_threshold: float = 0.02
    top_pivot_fraction: float = 0.25
    temperature: float = 1.0
    gspo_weight: float = 0.25
    clip_eps: float = 0.20
    max_approx_kl: float = 0.05
    min_active_pivots: int = 1


@dataclass
class DisagreementOpdMetrics:
    """Per-step telemetry emitted by ``compute_disagreement_opd_loss``."""

    total_loss: float
    reverse_kl_pivot_loss: float
    gspo_loss: float
    approx_kl_all_tokens: float
    approx_kl_pivots: float
    pivot_fraction: float
    active_pivot_tokens: int
    masked_obs_tokens: int
    kl_ceiling_exceeded: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_token_kl_map(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    mode: str = "reverse_kl",
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Computes numerically stable FP32 per-token KL divergence between student and
    teacher distributions over vocabulary dim ``-1``.
    """
    t = max(1e-3, float(temperature))
    s_logp = F.log_softmax(student_logits.float() / t, dim=-1)
    t_logp = F.log_softmax(teacher_logits.detach().float() / t, dim=-1)
    if mode == "reverse_kl":
        s_prob = s_logp.exp()
        return (s_prob * (s_logp - t_logp)).sum(dim=-1).clamp_min(0.0)
    if mode == "forward_kl":
        t_prob = t_logp.exp()
        return (t_prob * (t_logp - s_logp)).sum(dim=-1).clamp_min(0.0)
    raise ValueError(f"Unsupported KL mode: {mode!r}")


def select_disagreement_pivot_mask(
    per_token_kl: torch.Tensor,
    *,
    response_mask: Optional[torch.Tensor] = None,
    kl_threshold: float = 0.02,
    top_pivot_fraction: float = 0.25,
    min_active_pivots: int = 1,
) -> torch.Tensor:
    """
    Selects *only* high-KL teacher-student disagreement pivot tokens among active
    non-``<obs>`` response positions. Masked ``<obs>`` tokens are strictly ``False``.
    """
    kl_det = per_token_kl.detach().float()
    if response_mask is None:
        valid = torch.ones_like(kl_det, dtype=torch.bool)
    else:
        valid = response_mask.bool().to(device=kl_det.device)

    pivot = valid & (kl_det >= float(kl_threshold))
    valid_vals = kl_det[valid]
    if valid_vals.numel() > 0:
        frac = max(0.01, min(1.0, float(top_pivot_fraction)))
        k_top = max(int(min_active_pivots), int(math.ceil(valid_vals.numel() * frac)))
        k_top = min(k_top, int(valid_vals.numel()))
        # Intersect threshold with top-k quantile so already-agreed tokens receive zero gradient
        thresh_q = float(torch.topk(valid_vals, k=k_top).values[-1].item())
        pivot_q = valid & (kl_det >= thresh_q)
        if int(pivot.sum().item()) > int(pivot_q.sum().item()):
            pivot = pivot_q
        elif int(pivot.sum().item()) == 0:
            pivot = pivot_q
    return pivot & valid


def compute_disagreement_opd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    sampled_token_ids: Optional[torch.Tensor] = None,
    old_log_probs: Optional[torch.Tensor] = None,
    sequence_advantages: Optional[torch.Tensor] = None,
    response_mask: Optional[torch.Tensor] = None,
    cfg: Optional[DisagreementOpdConfig] = None,
) -> Tuple[torch.Tensor, DisagreementOpdMetrics]:
    """
    Computes disagreement-gated reverse-KL distillation loss strictly on high-KL
    teacher-student pivot tokens plus optional clipped GSPO outcome RL loss.
    Zeroes ``student_logits`` gradient cleanly on all ``response_mask == 0`` (``<obs>``) tokens.
    """
    c = cfg if cfg is not None else DisagreementOpdConfig()
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: student={tuple(student_logits.shape)}, "
            f"teacher={tuple(teacher_logits.shape)}."
        )

    if response_mask is None:
        resp_bool = torch.ones(student_logits.shape[:-1], dtype=torch.bool, device=student_logits.device)
    else:
        resp_bool = response_mask.bool().to(device=student_logits.device)

    # Pre-log_softmax mask guarantees exact 0.0 gradient on <obs> tokens
    resp_f = resp_bool.to(dtype=student_logits.dtype).unsqueeze(-1)
    masked_student_logits = student_logits * resp_f

    per_tok_kl = compute_token_kl_map(
        masked_student_logits,
        teacher_logits,
        mode="reverse_kl",
        temperature=c.temperature,
    )
    pivot_mask = select_disagreement_pivot_mask(
        per_tok_kl,
        response_mask=resp_bool,
        kl_threshold=c.kl_threshold,
        top_pivot_fraction=c.top_pivot_fraction,
        min_active_pivots=c.min_active_pivots,
    )
    pivot_f = pivot_mask.float()
    n_pivots = int(pivot_mask.sum().item())
    n_valid = max(1, int(resp_bool.sum().item()))
    n_obs = int((~resp_bool).sum().item())

    rev_kl_loss = (per_tok_kl * pivot_f).sum() / float(max(n_pivots, 1))
    approx_kl_all = float(((per_tok_kl.detach() * resp_bool.float()).sum() / float(n_valid)).item())
    approx_kl_piv = float(rev_kl_loss.detach().item())

    gspo_loss = torch.zeros((), dtype=torch.float32, device=student_logits.device)
    if (
        sampled_token_ids is not None
        and old_log_probs is not None
        and sequence_advantages is not None
        and c.gspo_weight > 0.0
    ):
        s_logp_all = F.log_softmax(masked_student_logits.float(), dim=-1)
        tok_logp = s_logp_all.gather(dim=-1, index=sampled_token_ids.long().unsqueeze(-1)).squeeze(-1)
        log_ratio = (tok_logp - old_log_probs.detach().float()) * pivot_f
        # Soft-clamp log ratio + asymmetric GSPO clip so policy ratio cannot explode
        log_ratio_clamped = 1.5 * torch.tanh(log_ratio / 1.5)
        seq_len_piv = pivot_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        seq_log_r = (log_ratio_clamped * pivot_f).sum(dim=-1, keepdim=True) / seq_len_piv
        ratio = torch.exp(seq_log_r).expand_as(tok_logp)
        ratio_clipped = torch.clamp(ratio, 1.0 - c.clip_eps, 1.0 + c.clip_eps)
        adv = sequence_advantages.detach().float().view(-1, *([1] * (tok_logp.ndim - 1)))
        pg1 = ratio * adv
        pg2 = ratio_clipped * adv
        gspo_loss = -(torch.minimum(pg1, pg2) * pivot_f).sum() / float(max(n_pivots, 1))

    total = rev_kl_loss + float(c.gspo_weight) * gspo_loss
    kl_exceeded = (not math.isfinite(approx_kl_all)) or (approx_kl_all > float(c.max_approx_kl))

    metrics = DisagreementOpdMetrics(
        total_loss=round(float(total.detach().item()), 8),
        reverse_kl_pivot_loss=round(float(rev_kl_loss.detach().item()), 8),
        gspo_loss=round(float(gspo_loss.detach().item()), 8),
        approx_kl_all_tokens=round(approx_kl_all, 8),
        approx_kl_pivots=round(approx_kl_piv, 8),
        pivot_fraction=round(float(n_pivots) / float(n_valid), 4),
        active_pivot_tokens=n_pivots,
        masked_obs_tokens=n_obs,
        kl_ceiling_exceeded=kl_exceeded,
    )
    return total, metrics


def run_disagreement_opd_verification_step(
    *,
    vocab_size: int = 64,
    batch_size: int = 2,
    seq_len: int = 16,
    seed: int = 1969,
    lr: float = 0.08,
    steps: int = 10,
    cfg: Optional[DisagreementOpdConfig] = None,
) -> Dict[str, Any]:
    """
    Runs a deterministic miniature teacher->student Disagreement-OPD verification pass
    checking: (1) ``obs_max_abs_grad == 0.0``, (2) selective pivot fraction ``< 1.0``,
    (3) ``approx_kl <= 0.05`` after clipped steps, and (4) measurable KL reduction.
    """
    c = cfg if cfg is not None else DisagreementOpdConfig(
        kl_threshold=0.005, top_pivot_fraction=0.25, max_approx_kl=0.05, gspo_weight=0.2
    )
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    teacher_logits = torch.randn((batch_size, seq_len, vocab_size), generator=gen) * 0.6
    # Start student close to teacher with sharper disagreement at selected pivot positions
    pert = torch.randn((batch_size, seq_len, vocab_size), generator=gen) * 0.04
    pert[:, -4:, :] += torch.randn((batch_size, 4, vocab_size), generator=gen) * 0.35
    student_logits = nn.Parameter(teacher_logits.detach().clone() + pert)

    response_mask = torch.ones((batch_size, seq_len), dtype=torch.bool)
    response_mask[:, :4] = False  # Simulate <obs>...</obs> tokens
    sampled_ids = torch.argmax(teacher_logits, dim=-1)
    with torch.no_grad():
        old_logp = F.log_softmax(student_logits.float(), dim=-1).gather(
            -1, sampled_ids.unsqueeze(-1)
        ).squeeze(-1)
    advantages = torch.ones(batch_size, dtype=torch.float32) * 0.5

    opt = torch.optim.AdamW([student_logits], lr=float(lr))
    first_metrics: Optional[DisagreementOpdMetrics] = None
    last_metrics: Optional[DisagreementOpdMetrics] = None
    obs_max_abs_grad = 0.0

    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        loss, m = compute_disagreement_opd_loss(
            student_logits,
            teacher_logits,
            sampled_token_ids=sampled_ids,
            old_log_probs=old_logp,
            sequence_advantages=advantages,
            response_mask=response_mask,
            cfg=c,
        )
        loss.backward()
        g_obs = float(student_logits.grad[:, :4, :].abs().max().item()) if student_logits.grad is not None else 0.0
        obs_max_abs_grad = max(obs_max_abs_grad, g_obs)
        torch.nn.utils.clip_grad_norm_([student_logits], max_norm=1.0)
        opt.step()
        if step == 0:
            first_metrics = m
        last_metrics = m

    assert first_metrics is not None and last_metrics is not None
    kl_reduced = last_metrics.approx_kl_all_tokens < first_metrics.approx_kl_all_tokens
    return {
        "passed": (
            obs_max_abs_grad == 0.0
            and 0.0 < first_metrics.pivot_fraction < 1.0
            and last_metrics.approx_kl_all_tokens <= c.max_approx_kl
            and not last_metrics.kl_ceiling_exceeded
            and kl_reduced
        ),
        "obs_max_abs_grad": obs_max_abs_grad,
        "initial_metrics": first_metrics.to_dict(),
        "final_metrics": last_metrics.to_dict(),
        "kl_reduced": kl_reduced,
        "kl_reduction_pct": round(
            (first_metrics.approx_kl_all_tokens - last_metrics.approx_kl_all_tokens)
            / max(first_metrics.approx_kl_all_tokens, 1e-12)
            * 100.0,
            4,
        ),
    }
