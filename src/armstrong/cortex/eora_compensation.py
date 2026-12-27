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
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cortex.local_anchor_loader import (
    _encode_byte_pair,
    _extract_model_logits,
    _make_batched_tensors,
)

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


@torch.no_grad()
def capture_teacher_logits_on_corpus(
    model: nn.Module,
    corpus_examples: Sequence[Mapping[str, str]],
    *,
    vocab_size: int = 4096,
    max_seq_len: int = 192,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Captures pre-pack BF16 reference logits on the disjoint Wake corpus so post-pack
    quantized-trajectory ROSD can compute exact error-onset JSD against the pre-pack model.
    Returns list of ``(input_ids [1, S], labels [1, S], teacher_logits [1, S, V])`` on CPU.
    """
    was_training = model.training
    model.eval()
    try:
        dev = next(model.parameters()).device
    except StopIteration:
        dev = torch.device("cpu")

    cache: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    try:
        for ex in corpus_examples:
            seq, lbl = _encode_byte_pair(
                str(ex["prompt"]),
                str(ex["target"]),
                vocab_size=int(vocab_size),
                max_seq_len=int(max_seq_len),
            )
            inp_t, lbl_t = _make_batched_tensors([(seq, lbl)], pad_id=0, device=dev)
            logits = _extract_model_logits(model(input_ids=inp_t)).detach().cpu().to(dtype=torch.float16)
            cache.append((inp_t.detach().cpu(), lbl_t.detach().cpu(), logits))
    finally:
        if was_training:
            model.train()
    return cache


def _is_protected_param_name(name: str) -> bool:
    low = name.lower()
    return (
        ".shared_expert" in low
        or low.startswith("mtp.")
        or ".mtp." in low
        or "nextn" in low
        or "ghost_receptor" in low
        or "full_router_weight" in low
        or "_base" in low
    )


def _compute_rosd_delimiter_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    teacher_logits: Optional[torch.Tensor] = None,
    delimiter_weight: float = 3.0,
    jsd_weight: float = 0.50,
    ce_weight: float = 1.0,
    onset_boost: float = 2.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Quantized-trajectory ROSD error-onset JSD + delimiter-weighted CE loss.
    Prompt tokens (``shift_labels == -100``) receive strictly ``0.0`` gradient.
    """
    shift_s = student_logits[:, :-1, :].float()
    shift_lbl = labels[:, 1:]
    valid = shift_lbl != -100
    if not bool(valid.any().item()):
        zero = torch.zeros((), dtype=torch.float32, device=student_logits.device)
        return zero, {"ce": 0.0, "jsd": 0.0, "valid_tokens": 0.0, "delimiter_tokens": 0.0}

    safe_lbl = shift_lbl.clamp_min(0)
    per_tok_ce = F.cross_entropy(
        shift_s.reshape(-1, shift_s.shape[-1]),
        safe_lbl.reshape(-1),
        reduction="none",
    ).reshape(shift_lbl.shape)

    # Identify structural delimiter tokens (<, >, /, {, }, ", :, etc.) for extra stabilization
    del_mask = torch.zeros_like(valid)
    for b_id in DELIMITER_BYTE_IDS:
        del_mask = del_mask | (safe_lbl == b_id)
    tok_w = torch.where(del_mask & valid, torch.full_like(per_tok_ce, float(delimiter_weight)), torch.ones_like(per_tok_ce))

    # Error-onset weighting: boost tokens from the student's first argmax mismatch onward
    with torch.no_grad():
        pred_ids = shift_s.argmax(dim=-1)
        mismatch = valid & (pred_ids != safe_lbl)
        bsz, slen = mismatch.shape
        onset_mask = torch.zeros_like(valid)
        for bi in range(bsz):
            m_pos = torch.nonzero(mismatch[bi], as_tuple=False).reshape(-1)
            if m_pos.numel() > 0:
                first_err = int(m_pos[0].item())
                onset_mask[bi, first_err:] = valid[bi, first_err:]
    tok_w = torch.where(onset_mask, tok_w * float(onset_boost), tok_w)
    tok_w = tok_w * valid.float()
    w_sum = tok_w.sum().clamp_min(1.0)
    ce_loss = (per_tok_ce * tok_w).sum() / w_sum

    jsd_loss = torch.zeros((), dtype=torch.float32, device=student_logits.device)
    if teacher_logits is not None and float(jsd_weight) > 0.0:
        shift_t = teacher_logits[:, :-1, :].detach().float().to(device=shift_s.device)
        s_logp = F.log_softmax(shift_s, dim=-1)
        t_logp = F.log_softmax(shift_t, dim=-1)
        s_p = s_logp.exp()
        t_p = t_logp.exp()
        m_p = 0.5 * (s_p + t_p)
        m_logp = m_p.clamp_min(1e-12).log()
        kl_sm = (s_p * (s_logp - m_logp)).sum(dim=-1).clamp_min(0.0)
        kl_tm = (t_p * (t_logp - m_logp)).sum(dim=-1).clamp_min(0.0)
        per_tok_jsd = 0.5 * (kl_sm + kl_tm)
        # Apply JSD strictly on active valid tokens (and stronger after first error onset)
        jsd_w = torch.where(onset_mask, tok_w, valid.float())
        jsd_loss = (per_tok_jsd * jsd_w).sum() / jsd_w.sum().clamp_min(1.0)

    total = float(ce_weight) * ce_loss + float(jsd_weight) * jsd_loss
    return total, {
        "ce": float(ce_loss.detach().item()),
        "jsd": float(jsd_loss.detach().item()),
        "valid_tokens": float(valid.sum().item()),
        "delimiter_tokens": float((del_mask & valid).sum().item()),
    }


def run_quantized_trajectory_rosd_stabilization(
    model: nn.Module,
    corpus_examples: Sequence[Mapping[str, str]],
    *,
    vocab_size: int = 4096,
    steps: int = 36,
    batch_size: int = 6,
    lr: float = 4e-3,
    max_seq_len: int = 192,
    seed: int = 1969,
    delimiter_weight: float = 3.0,
    jsd_weight: float = 0.50,
    ce_weight: float = 1.0,
    max_grad_norm: float = 1.0,
    teacher_cache: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    include_non_protected_fp_params: bool = True,
) -> Dict[str, Any]:
    """
    Post-pack quantized-trajectory ROSD delimiter stabilization executed strictly on
    disjoint Wake examples.

    Materializes BF16 Sub-MoE low-rank deltas & CS-MoE adapters (keeping shared bases,
    ``shared_expert``, ``mtp.*``, and ``ghost_receptors`` bitwise frozen at ``0.0`` delta)
    and optionally tunes remaining non-protected floating-point scalars/norms/depth_embs
    (and never alters packed ``uint8`` buffers).
    """
    t0 = time.perf_counter()
    if not corpus_examples:
        raise ValueError("corpus_examples must be non-empty for ROSD delimiter stabilization.")

    try:
        dev = next(model.parameters()).device
    except StopIteration:
        dev = torch.device("cpu")

    # Materialize Sub-MoE low-rank deltas in BF16 (skipping already-BF16 unpacked deltas)
    materialized_names: List[str] = []
    for _mn, mod in model.named_modules():
        fn = getattr(mod, "materialize_plastic_lowrank_deltas", None)
        if callable(fn):
            promoted = fn(dtype=torch.bfloat16)
            materialized_names.extend(promoted)

    # Snapshot protected parameters before training to prove bitwise 0.0 drift
    protected_snap = {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if _is_protected_param_name(n)
    }

    was_training = model.training
    prev_requires = {n: p.requires_grad for n, p in model.named_parameters()}
    prev_dtypes: Dict[str, torch.dtype] = {}
    trainable: List[nn.Parameter] = []
    delta_param_count = 0
    for n, p in model.named_parameters():
        is_delta = any(n.endswith(suf) for suf in ("_gu_da", "_gu_db", "_dn_da", "_dn_db", "_ad_a", "_ad_b"))
        want_train = p.is_floating_point() and (not _is_protected_param_name(n)) and (
            is_delta or include_non_protected_fp_params
        )
        if want_train:
            if p.dtype != torch.float32:
                prev_dtypes[n] = p.dtype
                p.data = p.data.to(dtype=torch.float32)
            p.requires_grad_(True)
            trainable.append(p)
            if is_delta:
                delta_param_count += int(p.numel())
        else:
            p.requires_grad_(False)

    if not trainable:
        return {
            "passed": False,
            "reason": "no_plastic_parameters_found",
            "trainable_params": 0,
            "delta_params": 0,
            "protected_shared_mtp_max_delta": 0.0,
        }

    encoded: List[Tuple[List[int], List[int]]] = [
        _encode_byte_pair(str(ex["prompt"]), str(ex["target"]), vocab_size=int(vocab_size), max_seq_len=int(max_seq_len))
        for ex in corpus_examples
    ]
    eval_n = min(8, len(encoded))
    eval_inp, eval_lbl = _make_batched_tensors(encoded[:eval_n], pad_id=0, device=dev)

    # Focus sampling on tool_call / py_tag examples when present alongside Wake prompts
    use_teacher_cache = teacher_cache is not None and len(teacher_cache) == len(encoded)
    model.eval()
    with torch.no_grad():
        eval_t = None
        if use_teacher_cache and teacher_cache is not None:
            max_l = int(eval_inp.shape[1])
            padded_t: List[torch.Tensor] = []
            for idx in range(eval_n):
                tl = teacher_cache[idx][2].to(device=dev, dtype=torch.float32)
                if int(tl.shape[1]) < max_l:
                    pad_t = torch.zeros((1, max_l - int(tl.shape[1]), int(tl.shape[2])), dtype=torch.float32, device=dev)
                    tl = torch.cat([tl, pad_t], dim=1)
                else:
                    tl = tl[:, :max_l, :]
                padded_t.append(tl)
            eval_t = torch.cat(padded_t, dim=0)
        l_before, m_before = _compute_rosd_delimiter_loss(
            _extract_model_logits(model(input_ids=eval_inp)),
            eval_lbl,
            teacher_logits=eval_t,
            delimiter_weight=delimiter_weight,
            jsd_weight=jsd_weight if eval_t is not None else 0.0,
            ce_weight=ce_weight,
        )
        loss_before = float(l_before.item())

    model.train()
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.0)
    eff_steps = max(1, int(steps))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eff_steps, eta_min=float(lr) * 0.1)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3_313)
    n_ex = len(encoded)
    eff_bs = max(1, min(int(batch_size), n_ex))
    loss_curve: List[float] = []

    for step_i in range(eff_steps):
        perm = torch.randperm(n_ex, generator=gen)[:eff_bs].tolist()
        batch_enc = [encoded[idx] for idx in perm]
        b_inp, b_lbl = _make_batched_tensors(batch_enc, pad_id=0, device=dev)
        b_t = None
        if use_teacher_cache and teacher_cache is not None:
            max_l = int(b_inp.shape[1])
            t_rows: List[torch.Tensor] = []
            for idx in perm:
                tl = teacher_cache[idx][2].to(device=dev, dtype=torch.float32)
                if int(tl.shape[1]) < max_l:
                    pad_t = torch.zeros((1, max_l - int(tl.shape[1]), int(tl.shape[2])), dtype=torch.float32, device=dev)
                    tl = torch.cat([tl, pad_t], dim=1)
                else:
                    tl = tl[:, :max_l, :]
                t_rows.append(tl)
            b_t = torch.cat(t_rows, dim=0)

        opt.zero_grad(set_to_none=True)
        loss, _step_m = _compute_rosd_delimiter_loss(
            _extract_model_logits(model(input_ids=b_inp)),
            b_lbl,
            teacher_logits=b_t,
            delimiter_weight=delimiter_weight,
            jsd_weight=jsd_weight if b_t is not None else 0.0,
            ce_weight=ce_weight,
        )
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, float(max_grad_norm))
        opt.step()
        sched.step()
        if step_i == 0 or step_i == eff_steps - 1 or (step_i + 1) % max(1, eff_steps // 4) == 0:
            loss_curve.append(round(float(loss.item()), 6))

    model.eval()
    with torch.no_grad():
        l_after, m_after = _compute_rosd_delimiter_loss(
            _extract_model_logits(model(input_ids=eval_inp)),
            eval_lbl,
            teacher_logits=eval_t,
            delimiter_weight=delimiter_weight,
            jsd_weight=jsd_weight if eval_t is not None else 0.0,
            ce_weight=ce_weight,
        )
        loss_after = float(l_after.item())

    # Restore parameter dtypes / requires_grad flags
    for n, p in model.named_parameters():
        if n in prev_dtypes:
            p.data = p.data.to(dtype=prev_dtypes[n])
        if n in prev_requires:
            p.requires_grad_(prev_requires[n])
    if not was_training:
        model.eval()

    prot_max_delta = 0.0
    for n, ref_t in protected_snap.items():
        cur_p = dict(model.named_parameters()).get(n)
        if cur_p is not None:
            d = float((cur_p.detach().cpu().float() - ref_t.float()).abs().max().item())
            prot_max_delta = max(prot_max_delta, d)

    loss_reduced = bool(math.isfinite(loss_after) and loss_after < loss_before)
    return {
        "passed": bool(loss_reduced and prot_max_delta == 0.0),
        "steps": eff_steps,
        "batch_size": eff_bs,
        "lr": float(lr),
        "delimiter_weight": float(delimiter_weight),
        "jsd_weight": float(jsd_weight if use_teacher_cache else 0.0),
        "used_prepack_teacher_logits": bool(use_teacher_cache),
        "materialized_delta_slots": len(materialized_names),
        "trainable_params": sum(int(p.numel()) for p in trainable),
        "delta_params": int(delta_param_count),
        "loss_before": round(loss_before, 6),
        "loss_after": round(loss_after, 6),
        "loss_reduction_pct": round(((loss_before - loss_after) / max(loss_before, 1e-9)) * 100.0, 3),
        "ce_before": round(m_before["ce"], 6),
        "ce_after": round(m_after["ce"], 6),
        "jsd_before": round(m_before["jsd"], 6),
        "jsd_after": round(m_after["jsd"], 6),
        "delimiter_tokens_per_eval_batch": int(m_after["delimiter_tokens"]),
        "protected_shared_mtp_max_delta": float(prot_max_delta),
        "loss_curve_sample": loss_curve,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "seed": int(seed),
    }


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


def build_template_disjoint_tool_call_eval(n: int = 50, seed: int = 2027) -> List[Dict[str, Any]]:
    """Build n >= 50 template-disjoint tool-call evaluation items with unseen numeric arguments (Issue 5.4)."""
    import random

    rng = random.Random(int(seed))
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
        out.append({
            "item_id": f"tool_eval_{i:04d}",
            "template_id": tpl_id,
            "prompt": f"{prompt}\nFINAL_ANSWER:",
            "target": target,
            "domain": "math",
        })
    return out


__all__ = [
    "DELIMITER_BYTE_IDS",
    "DELIMITER_CHARS",
    "build_template_disjoint_tool_call_eval",
    "capture_teacher_logits_on_corpus",
    "collect_layer_calibration_activations",
    "compute_eora_eigenspace",
    "compute_eora_lowrank_factors",
    "compute_eora_output_error",
    "count_nonzero_grad_trainable_params",
    "run_quantized_trajectory_rosd_stabilization",
]
