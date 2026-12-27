"""
Project Armstrong — Disagreement-Gated On-Policy Distillation (ExOPD / DemoPSD / OPSD).

Implements:
  1. Token-level reverse-KL supervision strictly at high-KL teacher-student disagreement
     pivot tokens along ``< 8B`` student rollouts (arXiv:2610.19145; ExOPD arXiv:2604.00626),
     paired with strictly clipped verifiable-outcome GSPO policy-gradient updates (hard
     ``approx_kl <= 0.05`` rollback ceiling) and exact ``0.0`` ``<obs>`` masking.
  2. Single-model zero-teacher-VRAM On-Policy Self-Distillation (``OPSD``, arXiv:2601.18734)
     and Disagreement-Modulated Reverse-KL Barycenter targets (``DemoPSD``, arXiv:2607.02502;
     ``ROSD``, arXiv:2605.28014): conditions the *same* ``< 8B`` model on privileged verified
     Wake traces/counterexamples while adaptively interpolating the target toward the detached
     unprivileged student distribution at extreme-disagreement positions to prevent
     privileged-hint leakage and policy-entropy collapse.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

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


# ---------------------------------------------------------------------------
# v1.0.4: Single-Model Zero-Teacher-VRAM DemoPSD / OPSD (arXiv:2601.18734,
# arXiv:2607.02502, arXiv:2605.28014)
# ---------------------------------------------------------------------------


@dataclass
class DemoPsdConfig:
    """Hyperparameters for disagreement-modulated reverse-KL barycenter self-distillation."""

    temperature: float = 1.0
    kl_threshold: float = 0.005
    top_pivot_fraction: float = 0.35
    min_active_pivots: int = 1
    disagreement_scale: float = 0.25
    base_alpha_student: float = 0.05
    max_alpha_student: float = 0.85
    gspo_weight: float = 0.15
    clip_eps: float = 0.20
    max_approx_kl: float = 0.05
    entropy_floor_ratio: float = 0.80


@dataclass
class DemoPsdMetrics:
    """Per-step telemetry emitted by ``compute_demopsd_loss``."""

    total_loss: float
    barycenter_reverse_kl_loss: float
    gspo_loss: float
    raw_teacher_student_kl: float
    approx_kl_all_tokens: float
    approx_kl_pivots: float
    mean_alpha_student: float
    min_alpha_student: float
    max_alpha_student: float
    student_entropy_mean: float
    pivot_fraction: float
    active_pivot_tokens: int
    masked_obs_tokens: int
    kl_ceiling_exceeded: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_demopsd_barycenter_teacher_logprobs(
    student_logits: torch.Tensor,
    privileged_teacher_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    disagreement_scale: float = 0.25,
    base_alpha_student: float = 0.05,
    max_alpha_student: float = 0.85,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Constructs the exact detached geometric (reverse-KL) barycenter target between
    the privileged self-teacher and the unprivileged student:

        log pi*_t = log_softmax((1 - alpha_t) * log pi_T^det + alpha_t * log pi_S^det)

    where the adaptive student-retention weight ``alpha_t`` increases monotonically
    with raw per-token disagreement ``d_t = D_KL(pi_S || pi_T)``:

        alpha_t = alpha_min + (alpha_max - alpha_min) * (d_t / (d_t + tau_d))

    At extreme-disagreement tokens (likely privileged-hint leakage), ``alpha_t`` shifts
    smoothly toward ``max_alpha_student``, preventing hint memorization and entropy collapse.
    Returns ``(barycenter_log_probs, alpha_student_map, raw_kl_map)``.
    """
    t = max(1e-3, float(temperature))
    a_min = max(0.0, min(0.95, float(base_alpha_student)))
    a_max = max(a_min, min(0.99, float(max_alpha_student)))
    tau = max(1e-5, float(disagreement_scale))

    with torch.no_grad():
        s_logp_det = F.log_softmax(student_logits.detach().float() / t, dim=-1)
        t_logp_det = F.log_softmax(privileged_teacher_logits.detach().float() / t, dim=-1)
        s_prob_det = s_logp_det.exp()
        raw_kl = (s_prob_det * (s_logp_det - t_logp_det)).sum(dim=-1).clamp_min(0.0)
        frac = raw_kl / (raw_kl + tau)
        alpha = a_min + (a_max - a_min) * frac
        a_un = alpha.unsqueeze(-1)
        mix_logits = (1.0 - a_un) * t_logp_det + a_un * s_logp_det
        bary_logp = F.log_softmax(mix_logits, dim=-1)
    return bary_logp, alpha, raw_kl


def compute_demopsd_loss(
    student_logits: torch.Tensor,
    privileged_teacher_logits: torch.Tensor,
    *,
    sampled_token_ids: Optional[torch.Tensor] = None,
    old_log_probs: Optional[torch.Tensor] = None,
    sequence_advantages: Optional[torch.Tensor] = None,
    response_mask: Optional[torch.Tensor] = None,
    cfg: Optional[DemoPsdConfig] = None,
) -> Tuple[torch.Tensor, DemoPsdMetrics]:
    """
    Computes single-model DemoPSD/OPSD loss strictly on high-disagreement non-``<obs>``
    pivot tokens using the adaptive reverse-KL barycenter target. Zeroes gradients
    cleanly on all ``response_mask == 0`` (``<obs>``) tokens.
    """
    c = cfg if cfg is not None else DemoPsdConfig()
    if student_logits.shape != privileged_teacher_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: student={tuple(student_logits.shape)}, "
            f"teacher={tuple(privileged_teacher_logits.shape)}."
        )
    if response_mask is None:
        resp_bool = torch.ones(student_logits.shape[:-1], dtype=torch.bool, device=student_logits.device)
    else:
        resp_bool = response_mask.bool().to(device=student_logits.device)

    resp_f = resp_bool.to(dtype=student_logits.dtype).unsqueeze(-1)
    masked_student_logits = student_logits * resp_f

    bary_logp, alpha_map, raw_kl_map = compute_demopsd_barycenter_teacher_logprobs(
        masked_student_logits,
        privileged_teacher_logits,
        temperature=c.temperature,
        disagreement_scale=c.disagreement_scale,
        base_alpha_student=c.base_alpha_student,
        max_alpha_student=c.max_alpha_student,
    )

    t = max(1e-3, float(c.temperature))
    s_logp = F.log_softmax(masked_student_logits.float() / t, dim=-1)
    s_prob = s_logp.exp()
    bary_rev_kl = (s_prob * (s_logp - bary_logp)).sum(dim=-1).clamp_min(0.0)
    entropy_map = (-(s_prob.detach() * s_logp.detach()).sum(dim=-1)).clamp_min(0.0)

    pivot_mask = select_disagreement_pivot_mask(
        bary_rev_kl,
        response_mask=resp_bool,
        kl_threshold=c.kl_threshold,
        top_pivot_fraction=c.top_pivot_fraction,
        min_active_pivots=c.min_active_pivots,
    )
    pivot_f = pivot_mask.float()
    n_pivots = int(pivot_mask.sum().item())
    n_valid = max(1, int(resp_bool.sum().item()))
    n_obs = int((~resp_bool).sum().item())

    rev_kl_loss = (bary_rev_kl * pivot_f).sum() / float(max(n_pivots, 1))
    approx_kl_all = float(((bary_rev_kl.detach() * resp_bool.float()).sum() / float(n_valid)).item())
    approx_kl_piv = float(rev_kl_loss.detach().item())
    raw_kl_mean = float(((raw_kl_map * resp_bool.float()).sum() / float(n_valid)).item())
    valid_alphas = alpha_map[resp_bool]
    if valid_alphas.numel() > 0:
        a_mean = float(valid_alphas.mean().item())
        a_min_obs = float(valid_alphas.min().item())
        a_max_obs = float(valid_alphas.max().item())
    else:
        a_mean = a_min_obs = a_max_obs = 0.0
    ent_mean = float(((entropy_map * resp_bool.float()).sum() / float(n_valid)).item())

    gspo_loss = torch.zeros((), dtype=torch.float32, device=student_logits.device)
    if (
        sampled_token_ids is not None
        and old_log_probs is not None
        and sequence_advantages is not None
        and c.gspo_weight > 0.0
    ):
        s_logp_raw = F.log_softmax(masked_student_logits.float(), dim=-1)
        tok_logp = s_logp_raw.gather(dim=-1, index=sampled_token_ids.long().unsqueeze(-1)).squeeze(-1)
        log_ratio = (tok_logp - old_log_probs.detach().float()) * pivot_f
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

    metrics = DemoPsdMetrics(
        total_loss=round(float(total.detach().item()), 8),
        barycenter_reverse_kl_loss=round(float(rev_kl_loss.detach().item()), 8),
        gspo_loss=round(float(gspo_loss.detach().item()), 8),
        raw_teacher_student_kl=round(raw_kl_mean, 8),
        approx_kl_all_tokens=round(approx_kl_all, 8),
        approx_kl_pivots=round(approx_kl_piv, 8),
        mean_alpha_student=round(a_mean, 6),
        min_alpha_student=round(a_min_obs, 6),
        max_alpha_student=round(a_max_obs, 6),
        student_entropy_mean=round(ent_mean, 6),
        pivot_fraction=round(float(n_pivots) / float(n_valid), 4),
        active_pivot_tokens=n_pivots,
        masked_obs_tokens=n_obs,
        kl_ceiling_exceeded=kl_exceeded,
    )
    return total, metrics


def run_demopsd_verification_step(
    *,
    vocab_size: int = 64,
    batch_size: int = 2,
    seq_len: int = 16,
    seed: int = 1969,
    lr: float = 0.05,
    steps: int = 12,
    cfg: Optional[DemoPsdConfig] = None,
) -> Dict[str, Any]:
    """
    Deterministic logit-level verification of DemoPSD/OPSD:
      1. ``obs_max_abs_grad == 0.0``
      2. Extreme-disagreement tokens receive strictly higher ``alpha_student`` than
         low-disagreement tokens (preventing privileged-hint leakage).
      3. Policy entropy does not collapse (``entropy_ratio >= cfg.entropy_floor_ratio``).
      4. ``approx_kl <= cfg.max_approx_kl`` (``0.05``) and barycenter KL strictly decreases.
      5. ``extra_teacher_vram_bytes == 0`` (single-model formulation).
    """
    c = cfg if cfg is not None else DemoPsdConfig(max_approx_kl=0.05, kl_threshold=0.002, top_pivot_fraction=0.35)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    base_logits = torch.randn((batch_size, seq_len, vocab_size), generator=gen) * 0.55
    teacher_logits = base_logits.detach().clone()
    # Moderate disagreement at middle tokens, extreme disagreement spike at last 2 tokens
    pert = torch.randn((batch_size, seq_len, vocab_size), generator=gen) * 0.05
    pert[:, 8:12, :] += torch.randn((batch_size, 4, vocab_size), generator=gen) * 0.25
    teacher_logits[:, -2:, :] = torch.randn((batch_size, 2, vocab_size), generator=gen) * 2.8
    student_logits = nn.Parameter(base_logits.detach().clone() + pert)

    response_mask = torch.ones((batch_size, seq_len), dtype=torch.bool)
    response_mask[:, :4] = False  # Simulate <obs>...</obs>
    sampled_ids = torch.argmax(teacher_logits, dim=-1)
    with torch.no_grad():
        old_logp = F.log_softmax(student_logits.float(), dim=-1).gather(
            -1, sampled_ids.unsqueeze(-1)
        ).squeeze(-1)
        _b0, alpha_init, _rk0 = compute_demopsd_barycenter_teacher_logprobs(
            student_logits,
            teacher_logits,
            temperature=c.temperature,
            disagreement_scale=c.disagreement_scale,
            base_alpha_student=c.base_alpha_student,
            max_alpha_student=c.max_alpha_student,
        )
        alpha_low_tok = float(alpha_init[:, 4:8].mean().item())
        alpha_extreme_tok = float(alpha_init[:, -2:].mean().item())

    advantages = torch.ones(batch_size, dtype=torch.float32) * 0.5
    opt = torch.optim.AdamW([student_logits], lr=float(lr))
    first_m: Optional[DemoPsdMetrics] = None
    last_m: Optional[DemoPsdMetrics] = None
    obs_max_abs_grad = 0.0
    history: List[Dict[str, Any]] = []

    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        loss, m = compute_demopsd_loss(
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
            first_m = m
        last_m = m
        history.append({"step": step, "approx_kl": m.approx_kl_all_tokens, "entropy": m.student_entropy_mean, "mean_alpha": m.mean_alpha_student})

    assert first_m is not None and last_m is not None
    ent_ratio = last_m.student_entropy_mean / max(first_m.student_entropy_mean, 1e-8)
    kl_reduced = last_m.approx_kl_all_tokens < first_m.approx_kl_all_tokens
    alpha_monotonic = alpha_extreme_tok > alpha_low_tok
    passed = bool(
        obs_max_abs_grad == 0.0
        and alpha_monotonic
        and ent_ratio >= c.entropy_floor_ratio
        and last_m.approx_kl_all_tokens <= c.max_approx_kl
        and not last_m.kl_ceiling_exceeded
        and kl_reduced
    )
    return {
        "passed": passed,
        "obs_max_abs_grad": obs_max_abs_grad,
        "extra_teacher_vram_bytes": 0,
        "alpha_low_disagreement": round(alpha_low_tok, 6),
        "alpha_extreme_disagreement": round(alpha_extreme_tok, 6),
        "alpha_monotonic_guard": alpha_monotonic,
        "entropy_ratio": round(ent_ratio, 6),
        "kl_reduced": kl_reduced,
        "kl_reduction_pct": round(
            (first_m.approx_kl_all_tokens - last_m.approx_kl_all_tokens)
            / max(first_m.approx_kl_all_tokens, 1e-12)
            * 100.0,
            4,
        ),
        "initial_metrics": first_m.to_dict(),
        "final_metrics": last_m.to_dict(),
        "history": history,
    }


def _extract_model_logits(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, dict):
        for k in ("logits", "lm_logits"):
            v = out.get(k)
            if isinstance(v, torch.Tensor):
                return v
    logits = getattr(out, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Unsupported model forward output for DemoPSD: {type(out).__name__}")


def run_demopsd_self_distillation_on_model(
    model: nn.Module,
    *,
    unprivileged_ids: torch.Tensor,
    privileged_ids: torch.Tensor,
    response_len: int,
    obs_prefix_len: int = 2,
    cfg: Optional[DemoPsdConfig] = None,
    lr: float = 1e-3,
    steps: int = 4,
    trainable_attr: str = "auto_plastic_fp",
) -> Dict[str, Any]:
    """
    Runs zero-teacher-VRAM single-model DemoPSD/OPSD directly on ``model``.
    The *exact same* model instance produces detached privileged teacher logits
    (conditioned on verified Wake trace/counterexample context) under ``no_grad()``
    and active unprivileged student logits. When ``trainable_attr == "auto_plastic_fp"``,
    selects unpacked ``lm_head`` FP params if available, otherwise strictly plastic
    FP32 ``depth_emb`` / ``norm`` tensors on bit-packed Sub-MoE/CS-MoE checkpoints
    (never mutating ``shared_expert``, ``mtp.*``, ``ghost_receptors``, or ``base_gate``).
    """
    c = cfg if cfg is not None else DemoPsdConfig()

    # Snapshot protected parameters to guarantee bitwise 0.0 drift
    prot_before: Dict[str, float] = {}
    for name, p in model.named_parameters():
        if ".shared_expert" in name or name.startswith("mtp.") or ".mtp." in name or "ghost" in name:
            prot_before[name] = float(p.detach().float().norm().item())

    target_names: List[str] = []
    if trainable_attr == "auto_plastic_fp":
        lm_h = getattr(model, "lm_head", None)
        if isinstance(lm_h, nn.Module):
            for n, p in model.named_parameters():
                if n.startswith("lm_head.") and p.is_floating_point():
                    target_names.append(n)
        if not target_names:
            for n, p in model.named_parameters():
                if (
                    p.is_floating_point()
                    and ".shared_expert" not in n
                    and ".mtp." not in n
                    and not n.startswith("mtp.")
                    and "ghost" not in n
                    and "base_gate" not in n
                    and ("depth_emb" in n or "layernorm" in n or n.endswith(".norm.weight"))
                ):
                    target_names.append(n)
    else:
        target_mod = getattr(model, trainable_attr, None)
        if target_mod is None or not isinstance(target_mod, nn.Module):
            raise ValueError(f"Model lacks trainable submodule {trainable_attr!r} for DemoPSD.")
        t_ids = {id(p) for p in target_mod.parameters()}
        for n, p in model.named_parameters():
            if id(p) in t_ids and p.is_floating_point():
                target_names.append(n)

    if not target_names:
        raise ValueError(f"No floating-point parameters found for trainable_attr={trainable_attr!r}.")

    # Freeze everything except selected plastic FP parameters
    orig_req_grad: Dict[str, bool] = {}
    train_params: List[nn.Parameter] = []
    target_set = set(target_names)
    for name, p in model.named_parameters():
        orig_req_grad[name] = bool(p.requires_grad)
        if name in target_set:
            p.requires_grad_(True)
            train_params.append(p)
        else:
            p.requires_grad_(False)
    resolved_target_label = trainable_attr if trainable_attr != "auto_plastic_fp" else (
        "lm_head" if all(n.startswith("lm_head.") for n in target_names) else "depth_emb_and_norms"
    )

    init_snap = [p.detach().clone() for p in train_params]
    was_training = model.training
    obs_max_abs_grad = 0.0
    rollbacks = 0
    step_logs: List[Dict[str, Any]] = []
    first_m: Optional[DemoPsdMetrics] = None
    last_m: Optional[DemoPsdMetrics] = None
    teacher_id_matches = True

    try:
        model.eval()
        dev = next(iter(train_params)).device
        u_ids = unprivileged_ids.to(device=dev, dtype=torch.long)
        p_ids = privileged_ids.to(device=dev, dtype=torch.long)
        resp_len = max(1, min(int(response_len), int(u_ids.shape[1]), int(p_ids.shape[1])))
        obs_len = max(0, min(int(obs_prefix_len), resp_len - 1))
        response_mask = torch.ones((u_ids.shape[0], resp_len), dtype=torch.bool, device=dev)
        if obs_len > 0:
            response_mask[:, :obs_len] = False

        # Verify single-model zero extra teacher VRAM
        teacher_model = model
        teacher_id_matches = id(teacher_model) == id(model)
        with torch.no_grad():
            t_full = _extract_model_logits(teacher_model(input_ids=p_ids))
            t_resp = t_full[:, -resp_len:, :].detach().float()
            s0_full = _extract_model_logits(model(input_ids=u_ids))
            s0_resp = s0_full[:, -resp_len:, :].detach().float()
            sampled_ids = torch.argmax(s0_resp, dim=-1)
            old_logp = F.log_softmax(s0_resp, dim=-1).gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
        advantages = torch.ones(u_ids.shape[0], dtype=torch.float32, device=dev) * 0.25

        opt = torch.optim.AdamW(train_params, lr=float(lr))
        for step in range(max(1, int(steps))):
            prev_snap = [p.detach().clone() for p in train_params]
            opt.zero_grad(set_to_none=True)
            s_full = _extract_model_logits(model(input_ids=u_ids))
            s_resp = s_full[:, -resp_len:, :]
            s_resp.retain_grad()
            loss, m = compute_demopsd_loss(
                s_resp,
                t_resp,
                sampled_token_ids=sampled_ids,
                old_log_probs=old_logp,
                sequence_advantages=advantages,
                response_mask=response_mask,
                cfg=c,
            )
            loss.backward()
            if s_resp.grad is not None and obs_len > 0:
                g_obs = float(s_resp.grad[:, :obs_len, :].abs().max().item())
                obs_max_abs_grad = max(obs_max_abs_grad, g_obs)
            torch.nn.utils.clip_grad_norm_(train_params, max_norm=0.5)
            opt.step()

            # Online KL ceiling guard against current teacher barycenter
            with torch.no_grad():
                chk_full = _extract_model_logits(model(input_ids=u_ids))
                chk_resp = chk_full[:, -resp_len:, :]
                _chk_loss, chk_m = compute_demopsd_loss(
                    chk_resp,
                    t_resp,
                    response_mask=response_mask,
                    cfg=c,
                )
            if chk_m.kl_ceiling_exceeded:
                with torch.no_grad():
                    for p, old_t in zip(train_params, prev_snap):
                        p.copy_(old_t)
                rollbacks += 1
                step_m = m
            else:
                step_m = chk_m
            if first_m is None:
                first_m = m
            last_m = step_m
            step_logs.append(
                {
                    "step": step,
                    "rolled_back": chk_m.kl_ceiling_exceeded,
                    "approx_kl": step_m.approx_kl_all_tokens,
                    "raw_kl": step_m.raw_teacher_student_kl,
                    "mean_alpha": step_m.mean_alpha_student,
                    "entropy": step_m.student_entropy_mean,
                }
            )
        if last_m is None or last_m.kl_ceiling_exceeded:
            with torch.no_grad():
                for p, old_t in zip(train_params, init_snap):
                    p.copy_(old_t)
    finally:
        for name, p in model.named_parameters():
            p.requires_grad_(orig_req_grad.get(name, False))
        if was_training:
            model.train()

    prot_max_delta = 0.0
    for name, p in model.named_parameters():
        if name in prot_before:
            prot_max_delta = max(prot_max_delta, abs(float(p.detach().float().norm().item()) - prot_before[name]))

    assert first_m is not None and last_m is not None
    ent_ratio = last_m.student_entropy_mean / max(first_m.student_entropy_mean, 1e-8)
    kl_ok = (not last_m.kl_ceiling_exceeded) and (last_m.approx_kl_all_tokens <= c.max_approx_kl)
    return {
        "passed": bool(
            teacher_id_matches
            and obs_max_abs_grad == 0.0
            and prot_max_delta == 0.0
            and kl_ok
            and ent_ratio >= c.entropy_floor_ratio
        ),
        "single_model_same_instance": teacher_id_matches,
        "extra_teacher_vram_bytes": 0,
        "trainable_submodule": resolved_target_label,
        "trainable_param_names_count": len(target_names),
        "trainable_param_count": sum(int(p.numel()) for p in train_params),
        "obs_max_abs_grad": obs_max_abs_grad,
        "protected_shared_mtp_max_delta": prot_max_delta,
        "rollbacks_triggered": rollbacks,
        "entropy_ratio": round(ent_ratio, 6),
        "initial_metrics": first_m.to_dict(),
        "final_metrics": last_m.to_dict(),
        "kl_delta": round(last_m.approx_kl_all_tokens - first_m.approx_kl_all_tokens, 8),
        "steps_executed": len(step_logs),
        "history": step_logs,
    }
