from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import functools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint


__all__ = [
    "TreeBranchSample",
    "GigpoAdvantageResult",
    "compute_gigpo_advantages",
    "build_token_advantage_tensor",
    "build_brain_v1_obs_mask",
    "TreeGrpoLoss",
    "configure_qwen35_moe_checkpointing",
]

_EXCLUDED_PATH_SEGMENTS = frozenset(
    {
        "mtp",
        "nextn",
        "visual",
        "vision_tower",
        "vision_model",
        "multi_modal_projector",
    }
)
_MOE_EXPERT_CLASS_TOKENS: Tuple[str, ...] = (
    "MoeExperts",
    "Qwen3_5MoeExperts",
    "SparseMoeBlock",
)
_MIXER_ATTR_NAMES = frozenset({"self_attn", "linear_attn", "mixer_proj"})
_MIXER_CLASS_NAMES = frozenset({"Qwen3_5MoeAttention", "Qwen3_5MoeGatedDeltaNet"})


def _is_excluded_module_path(name: str) -> bool:
    if not name:
        return False
    for seg in name.lower().split("."):
        if seg in _EXCLUDED_PATH_SEGMENTS or seg.startswith(("mtp_", "nextn_")):
            return True
    return False


def _normalize_group(values: Sequence[float], eps: float) -> List[float]:
    n = len(values)
    if n <= 1:
        return [0.0] * n
    mean = sum(values) / float(n)
    var = sum((v - mean) ** 2 for v in values) / float(n)
    if var <= 0.0:
        return [0.0] * n
    std = math.sqrt(var)
    if std <= 1e-12:
        return [0.0] * n
    denom = std + eps
    return [(v - mean) / denom for v in values]


def _resolve_branch_step_nodes(sample: "TreeBranchSample") -> List[str]:
    if sample.step_nodes:
        return list(sample.step_nodes)
    if sample.step_node_ids_per_token:
        seen: set[str] = set()
        ordered: List[str] = []
        for node_id in sample.step_node_ids_per_token:
            if node_id and node_id not in seen:
                seen.add(node_id)
                ordered.append(node_id)
        return ordered
    return []


@dataclass
class TreeBranchSample:
    """
    Single tree-rollout trajectory sample for critic-free Tree-GRPO + GiGPO training.

    Attributes:
        prompt_id: Identifier of the root prompt group (isolates outcome and anchor-node
            normalization so identical anchor names across different prompts never collide).
        branch_id: Unique trajectory/branch identifier within the rollout tree.
        outcome_reward: Scalar terminal reward for the completed branch.
        step_nodes: Ordered anchor-state IDs along the branch (e.g. ``["root", "s1_a", "s2_x"]``).
        step_node_ids_per_token: Optional explicit per-token anchor-state ID mapping aligned
            with sequence length ``T``; if absent, falls back to ``token_step_ids`` or
            broadcasts the branch outcome advantage.
        step_rewards: Optional per-step immediate rewards aligned with ``step_nodes``.
            When omitted, discounted/raw ``outcome_reward`` is propagated as the
            Monte-Carlo return for each step.
        token_step_ids: Optional per-token integer step index mapping into ``step_nodes``
            (negative indices denote unmapped/masked tokens).
    """

    prompt_id: str
    branch_id: str
    outcome_reward: float
    step_nodes: List[str] = field(default_factory=list)
    step_node_ids_per_token: Optional[List[str]] = None
    step_rewards: Optional[List[float]] = None
    token_step_ids: Optional[List[int]] = None


@dataclass
class GigpoAdvantageResult:
    """
    Output of ``compute_gigpo_advantages`` containing episode-level outcome advantages,
    per-anchor step/subtree advantages, and their weighted combination per branch.
    """

    outcome_advantages: List[float]
    step_advantages_by_branch: List[Dict[str, float]]
    combined_advantages_by_branch: List[Dict[str, float]]
    token_advantages: Optional[torch.Tensor] = None


def compute_gigpo_advantages(
    samples: Sequence[TreeBranchSample],
    *,
    outcome_weight: float = 0.5,
    step_weight: float = 0.5,
    eps: float = 1e-6,
    gamma: float = 1.0,
) -> GigpoAdvantageResult:
    """
    Computes critic-free Tree-GRPO + GiGPO (Group-in-Group Policy Optimization) advantages:

    1. Outcome group normalization: groups branches by ``prompt_id`` and computes
       ``A_out_i = (r_i - mean(r_g)) / (std(r_g) + eps)`` (0.0 for singleton or zero-variance groups).
    2. Anchor-state step/subtree normalization: groups branch step occurrences by
       ``(prompt_id, anchor_node_id)`` (preventing cross-prompt collisions), computes the
       Monte-Carlo return ``G_{i, u}`` from anchor ``u`` onward (using ``step_rewards`` if
       provided, else propagating ``outcome_reward`` with discount ``gamma``), and computes
       ``A_step_{i, u} = (G_{i, u} - mean_u) / (std_u + eps)`` (0.0 for singletons or zero variance).
    3. Combines both levels: ``A_{i, u} = outcome_weight * A_out_i + step_weight * A_step_{i, u}``.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    num_samples = len(samples)
    if num_samples == 0:
        return GigpoAdvantageResult(
            outcome_advantages=[],
            step_advantages_by_branch=[],
            combined_advantages_by_branch=[],
            token_advantages=None,
        )

    # 1. Episode/outcome-level GRPO normalization grouped by prompt_id
    prompt_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        prompt_to_indices[sample.prompt_id].append(idx)

    outcome_advantages: List[float] = [0.0] * num_samples
    for indices in prompt_to_indices.values():
        rewards = [float(samples[i].outcome_reward) for i in indices]
        norm_advs = _normalize_group(rewards, eps=eps)
        for i, adv in zip(indices, norm_advs):
            outcome_advantages[i] = adv

    # 2. Anchor-state step-level Monte-Carlo returns grouped by (prompt_id, anchor_node_id)
    anchor_occurrences: Dict[Tuple[str, str], List[Tuple[int, float]]] = defaultdict(list)
    resolved_nodes_by_branch: List[List[str]] = []

    for idx, sample in enumerate(samples):
        nodes = _resolve_branch_step_nodes(sample)
        resolved_nodes_by_branch.append(nodes)
        num_steps = len(nodes)

        if sample.step_rewards is not None:
            if len(sample.step_rewards) != num_steps:
                raise ValueError(
                    f"Branch '{sample.branch_id}' has {len(sample.step_rewards)} step_rewards "
                    f"but {num_steps} step_nodes."
                )
            returns = [0.0] * num_steps
            running = 0.0
            for k in range(num_steps - 1, -1, -1):
                running = float(sample.step_rewards[k]) + gamma * running
                returns[k] = running
        else:
            terminal = float(sample.outcome_reward)
            if gamma == 1.0:
                returns = [terminal] * num_steps
            else:
                returns = [(gamma ** (num_steps - 1 - k)) * terminal for k in range(num_steps)]

        for node_id, mc_return in zip(nodes, returns):
            anchor_occurrences[(sample.prompt_id, node_id)].append((idx, mc_return))

    step_adv_accum: List[Dict[str, List[float]]] = [defaultdict(list) for _ in range(num_samples)]
    for (_prompt_id, node_id), entries in anchor_occurrences.items():
        mc_values = [val for _, val in entries]
        norm_step_advs = _normalize_group(mc_values, eps=eps)
        for (branch_idx, _), step_adv in zip(entries, norm_step_advs):
            step_adv_accum[branch_idx][node_id].append(step_adv)

    # 3. Assemble per-branch step and combined advantage maps
    step_advantages_by_branch: List[Dict[str, float]] = []
    combined_advantages_by_branch: List[Dict[str, float]] = []

    for idx in range(num_samples):
        a_out = outcome_advantages[idx]
        branch_step_map: Dict[str, float] = {}
        branch_combined_map: Dict[str, float] = {}
        for node_id in resolved_nodes_by_branch[idx]:
            if node_id in branch_step_map:
                continue
            vals = step_adv_accum[idx].get(node_id)
            a_step = (sum(vals) / float(len(vals))) if vals else 0.0
            branch_step_map[node_id] = a_step
            branch_combined_map[node_id] = outcome_weight * a_out + step_weight * a_step
        step_advantages_by_branch.append(branch_step_map)
        combined_advantages_by_branch.append(branch_combined_map)

    return GigpoAdvantageResult(
        outcome_advantages=outcome_advantages,
        step_advantages_by_branch=step_advantages_by_branch,
        combined_advantages_by_branch=combined_advantages_by_branch,
        token_advantages=None,
    )


def build_token_advantage_tensor(
    samples: Sequence[TreeBranchSample],
    gigpo_result: GigpoAdvantageResult,
    seq_len: int,
    *,
    obs_token_mask: Optional[torch.Tensor] = None,
    device: Optional[Union[torch.device, str]] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Constructs a ``[B, T]`` token-level advantage tensor aligned with each branch's
    ``step_node_ids_per_token`` (or ``token_step_ids`` into ``step_nodes``). When neither
    per-token map is supplied for a branch, broadcasts ``gigpo_result.outcome_advantages[i]``.
    Positions where ``obs_token_mask <= 0`` are strictly zeroed out.
    """
    batch_size = len(samples)
    if batch_size != len(gigpo_result.outcome_advantages) or batch_size != len(
        gigpo_result.combined_advantages_by_branch
    ):
        raise ValueError(
            f"samples length ({batch_size}) must match gigpo_result length "
            f"({len(gigpo_result.outcome_advantages)})."
        )
    if seq_len < 0:
        raise ValueError(f"seq_len must be non-negative, got {seq_len}.")

    target_device = (
        torch.device(device)
        if device is not None
        else (obs_token_mask.device if obs_token_mask is not None else torch.device("cpu"))
    )

    adv_tensor = torch.zeros((batch_size, seq_len), dtype=dtype, device="cpu")

    for i, sample in enumerate(samples):
        out_adv = float(gigpo_result.outcome_advantages[i])
        combined_map = gigpo_result.combined_advantages_by_branch[i]

        if sample.step_node_ids_per_token is not None:
            per_tok = sample.step_node_ids_per_token
            if len(per_tok) > seq_len:
                raise ValueError(
                    f"Branch '{sample.branch_id}' has step_node_ids_per_token length "
                    f"{len(per_tok)} > seq_len {seq_len}."
                )
            for t, node_id in enumerate(per_tok):
                if not node_id:
                    adv_tensor[i, t] = 0.0
                else:
                    adv_tensor[i, t] = float(combined_map.get(node_id, out_adv))
        elif sample.token_step_ids is not None:
            tok_steps = sample.token_step_ids
            if len(tok_steps) > seq_len:
                raise ValueError(
                    f"Branch '{sample.branch_id}' has token_step_ids length "
                    f"{len(tok_steps)} > seq_len {seq_len}."
                )
            nodes = _resolve_branch_step_nodes(sample)
            for t, step_idx in enumerate(tok_steps):
                if step_idx is None or step_idx < 0 or step_idx >= len(nodes):
                    adv_tensor[i, t] = 0.0
                else:
                    node_id = nodes[step_idx]
                    adv_tensor[i, t] = float(combined_map.get(node_id, out_adv))
        else:
            adv_tensor[i, :] = out_adv

    adv_tensor = adv_tensor.to(device=target_device, dtype=dtype)

    if obs_token_mask is not None:
        if tuple(obs_token_mask.shape) != (batch_size, seq_len):
            raise ValueError(
                f"obs_token_mask shape {tuple(obs_token_mask.shape)} does not match "
                f"expected {(batch_size, seq_len)}."
            )
        active = obs_token_mask.to(device=target_device) > 0
        adv_tensor = torch.where(active, adv_tensor, torch.zeros_like(adv_tensor))

    return adv_tensor


def build_brain_v1_obs_mask(
    texts: Sequence[str],
    token_id_batches: Union[torch.Tensor, Sequence[Sequence[int]]],
    tokenizer: Optional[Any] = None,
    device: Optional[Union[torch.device, str]] = None,
) -> torch.Tensor:
    """
    Constructs a ``[B, T]`` binary ``<obs>...</obs>`` exclusion mask aligned to
    ``token_id_batches`` using ``cognitive_grammar.build_obs_token_mask``:
      - ``0`` on every token overlapping any ``<obs ...>...</obs>`` span (and any right padding),
      - ``1`` on every cortex/policy token.
    """
    from armstrong.subcortical.thalamus_gate import build_obs_token_mask

    is_tensor = isinstance(token_id_batches, torch.Tensor)
    if is_tensor:
        assert isinstance(token_id_batches, torch.Tensor)
        if token_id_batches.ndim == 1:
            rows: List[List[int]] = [token_id_batches.detach().cpu().tolist()]
        elif token_id_batches.ndim == 2:
            rows = token_id_batches.detach().cpu().tolist()
        else:
            raise ValueError(
                f"token_id_batches tensor must be 1D or 2D, got {tuple(token_id_batches.shape)}."
            )
        inferred_device = token_id_batches.device
    else:
        rows = [
            (r.detach().cpu().tolist() if isinstance(r, torch.Tensor) else [int(x) for x in r])
            for r in token_id_batches
        ]
        inferred_device = torch.device("cpu")

    if len(texts) != len(rows):
        raise ValueError(
            f"texts length ({len(texts)}) must match token_id_batches batch size ({len(rows)})."
        )

    target_device = torch.device(device) if device is not None else inferred_device
    batch_size = len(rows)
    seq_len = max((len(r) for r in rows), default=0)
    mask = torch.zeros((batch_size, seq_len), dtype=torch.long)

    for i, (text, row_ids) in enumerate(zip(texts, rows)):
        if not row_ids:
            continue
        row_mask = build_obs_token_mask(text, token_ids=row_ids, tokenizer=tokenizer)
        usable = min(len(row_mask), len(row_ids), seq_len)
        if usable > 0:
            mask[i, :usable] = torch.tensor(row_mask[:usable], dtype=torch.long)

    return mask.to(device=target_device)


class TreeGrpoLoss(nn.Module):
    """
    Search-R1 / Tree-GRPO clipped policy optimization loss with strict ``<obs>...</obs>``
    loss masking and unbiased Schulman ``k3`` KL regularization.

    Guarantees exact ``0.0`` gradients on ``log_probs`` (and upstream ``logits`` via
    ``compute_from_logits``) at every position where ``obs_token_mask <= 0`` (or
    ``response_mask <= 0``), even if masked positions contain arbitrary, huge, ``inf``,
    or ``NaN`` values.
    """

    def __init__(
        self,
        *,
        clip_eps: float = 0.2,
        kl_beta: float = 0.04,
        entropy_coef: float = 0.0,
    ) -> None:
        super().__init__()
        if clip_eps < 0.0:
            raise ValueError(f"clip_eps must be non-negative, got {clip_eps}.")
        if kl_beta < 0.0:
            raise ValueError(f"kl_beta must be non-negative, got {kl_beta}.")
        if entropy_coef < 0.0:
            raise ValueError(f"entropy_coef must be non-negative, got {entropy_coef}.")
        self.clip_eps = float(clip_eps)
        self.kl_beta = float(kl_beta)
        self.entropy_coef = float(entropy_coef)

    @staticmethod
    def _build_effective_mask(
        obs_token_mask: torch.Tensor,
        response_mask: Optional[torch.Tensor],
        expected_shape: Tuple[int, ...],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if tuple(obs_token_mask.shape) != expected_shape:
            raise ValueError(
                f"obs_token_mask shape {tuple(obs_token_mask.shape)} != expected {expected_shape}."
            )
        obs_active = obs_token_mask.to(device=device) > 0
        if response_mask is not None:
            if tuple(response_mask.shape) != expected_shape:
                raise ValueError(
                    f"response_mask shape {tuple(response_mask.shape)} != expected {expected_shape}."
                )
            effective_mask = obs_active & (response_mask.to(device=device) > 0)
        else:
            effective_mask = obs_active
        return effective_mask, obs_active

    def forward(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        ref_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        obs_token_mask: torch.Tensor,
        *,
        response_mask: Optional[torch.Tensor] = None,
        entropies: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if log_probs.ndim != 2:
            raise ValueError(f"log_probs must have shape [B, T], got {tuple(log_probs.shape)}.")
        expected_shape = tuple(log_probs.shape)
        if tuple(old_log_probs.shape) != expected_shape:
            raise ValueError(
                f"old_log_probs shape {tuple(old_log_probs.shape)} != {expected_shape}."
            )
        if tuple(ref_log_probs.shape) != expected_shape:
            raise ValueError(
                f"ref_log_probs shape {tuple(ref_log_probs.shape)} != {expected_shape}."
            )

        if advantages.ndim == 1:
            if advantages.shape[0] != expected_shape[0]:
                raise ValueError(
                    f"1D advantages length {advantages.shape[0]} != batch size {expected_shape[0]}."
                )
            adv_2d = advantages.unsqueeze(-1).expand(expected_shape)
        elif advantages.ndim == 2:
            if tuple(advantages.shape) != expected_shape:
                raise ValueError(
                    f"2D advantages shape {tuple(advantages.shape)} != {expected_shape}."
                )
            adv_2d = advantages
        else:
            raise ValueError(
                f"advantages must have shape [B] or [B, T], got {tuple(advantages.shape)}."
            )

        device = log_probs.device
        dtype = log_probs.dtype
        effective_mask, obs_active = self._build_effective_mask(
            obs_token_mask=obs_token_mask,
            response_mask=response_mask,
            expected_shape=expected_shape,
            device=device,
        )

        # Sanitize all inputs BEFORE any arithmetic/nonlinearities so masked positions
        # (even if inf/NaN/extreme) can never produce 0 * inf = NaN gradients in backward.
        zero = torch.zeros((), device=device, dtype=dtype)
        safe_log_probs = torch.where(effective_mask, log_probs, zero)
        safe_old_log_probs = torch.where(
            effective_mask, old_log_probs.to(device=device, dtype=dtype).detach(), zero
        )
        safe_ref_log_probs = torch.where(
            effective_mask, ref_log_probs.to(device=device, dtype=dtype).detach(), zero
        )
        safe_advantages = torch.where(
            effective_mask, adv_2d.to(device=device, dtype=dtype).detach(), zero
        )

        # Clipped PPO/GRPO policy surrogate loss (smooth bounded log-ratio preserving gradient flow)
        log_ratio = 20.0 * torch.tanh((safe_log_probs - safe_old_log_probs) / 20.0)
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
        surr1 = ratio * safe_advantages
        surr2 = clipped_ratio * safe_advantages
        per_token_policy_loss = -torch.minimum(surr1, surr2)
        masked_policy_loss = torch.where(effective_mask, per_token_policy_loss, zero)

        denom = effective_mask.to(dtype=dtype).sum().clamp_min(1.0)
        policy_loss = masked_policy_loss.sum() / denom

        # Unclamped smooth C^2 convex KL penalty against reference policy (Audit Issue 4.9):
        # Never flat-clamps log_ref_minus_cur at +-20 (which killed restoring gradients on diverged tokens!).
        # For d <= d_cap: exact Schulman k3(d) = exp(d) - d - 1 (convex, finite for all d <= d_cap).
        # For d > d_cap: exact second-order Taylor continuation at d_cap so value, first derivative
        # (exp(d_cap) - 1 + exp(d_cap)*(d - d_cap)), and second derivative (exp(d_cap)) are continuous
        # and strictly non-decreasing everywhere — never dropping slope at d_cap.
        raw_d = safe_ref_log_probs - safe_log_probs
        d_cap = 12.0
        exp_cap = math.exp(d_cap)
        excess = (raw_d - d_cap).clamp_min(0.0)
        d_exp = torch.minimum(raw_d, torch.full_like(raw_d, d_cap))
        per_token_kl = (
            (torch.exp(d_exp) - d_exp - 1.0)
            + (exp_cap - 1.0) * excess
            + 0.5 * exp_cap * excess.pow(2)
        )
        masked_kl = torch.where(effective_mask, per_token_kl, zero)
        kl_loss = masked_kl.sum() / denom

        # Approx KL against old rollout policy (k3 estimator with matching C^2 convex tail)
        with torch.no_grad():
            raw_old_d = safe_old_log_probs - safe_log_probs
            old_excess = (raw_old_d - d_cap).clamp_min(0.0)
            old_d_exp = torch.minimum(raw_old_d, torch.full_like(raw_old_d, d_cap))
            per_token_approx_kl = (
                (torch.exp(old_d_exp) - old_d_exp - 1.0)
                + (exp_cap - 1.0) * old_excess
                + 0.5 * exp_cap * old_excess.pow(2)
            )
            approx_kl = torch.where(effective_mask, per_token_approx_kl, zero).sum() / denom
            clipped = ((ratio - 1.0).abs() > self.clip_eps).to(dtype=dtype)
            clip_fraction = torch.where(effective_mask, clipped, zero).sum() / denom

        # Optional entropy regularization (negative entropy bonus added to loss)
        if entropies is not None:
            if tuple(entropies.shape) != expected_shape:
                raise ValueError(
                    f"entropies shape {tuple(entropies.shape)} != {expected_shape}."
                )
            safe_entropies = torch.where(
                effective_mask, entropies.to(device=device, dtype=dtype), zero
            )
            mean_entropy = safe_entropies.sum() / denom
            entropy_loss = -self.entropy_coef * mean_entropy
        else:
            entropy_loss = zero.clone()

        total_loss = policy_loss + self.kl_beta * kl_loss + entropy_loss

        metrics: Dict[str, torch.Tensor] = {
            "policy_loss": policy_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "entropy_loss": entropy_loss.detach(),
            "approx_kl": approx_kl.detach(),
            "clip_fraction": clip_fraction.detach(),
            "active_tokens": effective_mask.sum().detach(),
            "masked_obs_tokens": (~obs_active).sum().detach(),
        }
        return total_loss, metrics

    def compute_from_logits(
        self,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        old_log_probs: torch.Tensor,
        ref_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        obs_token_mask: torch.Tensor,
        *,
        response_mask: Optional[torch.Tensor] = None,
        compute_entropy: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Convenience entry point that computes token log-probabilities (and optional entropies)
        from raw ``[B, T, V]`` model logits while sanitizing masked ``<obs>`` positions *before*
        ``log_softmax`` so ``logits.grad`` is guaranteed exact ``0.0`` at every masked position
        even when raw masked logits contain ``inf`` or ``NaN``.
        """
        if logits.ndim != 3:
            raise ValueError(f"logits must have shape [B, T, V], got {tuple(logits.shape)}.")
        bsz, seq_len, _vocab = logits.shape
        expected_2d = (bsz, seq_len)
        if tuple(target_ids.shape) != expected_2d:
            raise ValueError(
                f"target_ids shape {tuple(target_ids.shape)} != expected {expected_2d}."
            )

        device = logits.device
        effective_mask, _ = self._build_effective_mask(
            obs_token_mask=obs_token_mask,
            response_mask=response_mask,
            expected_shape=expected_2d,
            device=device,
        )

        # Mask raw logits BEFORE log_softmax so NaN/inf logits at obs_token_mask == 0
        # never poison softmax/log_softmax backward with 0 * NaN.
        zero_logit = torch.zeros((), device=device, dtype=logits.dtype)
        safe_logits = torch.where(effective_mask.unsqueeze(-1), logits, zero_logit)
        work_logits = (
            safe_logits.float()
            if safe_logits.dtype in (torch.float16, torch.bfloat16)
            else safe_logits
        )
        log_probs_vocab = F.log_softmax(work_logits, dim=-1)

        safe_targets = torch.where(
            effective_mask,
            target_ids.to(device=device, dtype=torch.long),
            torch.zeros(expected_2d, device=device, dtype=torch.long),
        )
        gathered_log_probs = log_probs_vocab.gather(
            dim=-1, index=safe_targets.unsqueeze(-1)
        ).squeeze(-1)

        entropies: Optional[torch.Tensor] = None
        if compute_entropy or self.entropy_coef > 0.0:
            probs_vocab = torch.exp(log_probs_vocab)
            entropies = -(probs_vocab * log_probs_vocab).sum(dim=-1)

        return self.forward(
            log_probs=gathered_log_probs,
            old_log_probs=old_log_probs.to(dtype=gathered_log_probs.dtype),
            ref_log_probs=ref_log_probs.to(dtype=gathered_log_probs.dtype),
            advantages=advantages.to(dtype=gathered_log_probs.dtype),
            obs_token_mask=obs_token_mask,
            response_mask=response_mask,
            entropies=entropies,
        )

    def compute_from_brain_v1_logits(
        self,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        old_log_probs: torch.Tensor,
        ref_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        texts: Sequence[str],
        tokenizer: Optional[Any] = None,
        *,
        token_id_batches: Optional[Union[torch.Tensor, Sequence[Sequence[int]]]] = None,
        response_mask: Optional[torch.Tensor] = None,
        compute_entropy: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Computes Tree-GRPO policy + k3 KL loss directly from raw ``[B, T, V]`` logits and
        ``brain_v1`` rollout transcripts, automatically masking every ``<obs>...</obs>``
        token via ``build_brain_v1_obs_mask`` for exact ``0.0`` gradient on observation tokens.
        """
        ids_for_mask = target_ids if token_id_batches is None else token_id_batches
        obs_token_mask = build_brain_v1_obs_mask(
            texts=texts,
            token_id_batches=ids_for_mask,
            tokenizer=tokenizer,
            device=logits.device,
        )
        return self.compute_from_logits(
            logits=logits,
            target_ids=target_ids,
            old_log_probs=old_log_probs,
            ref_log_probs=ref_log_probs,
            advantages=advantages,
            obs_token_mask=obs_token_mask,
            response_mask=response_mask,
            compute_entropy=compute_entropy,
        )


def _is_writable_attr(obj: Any, attr_name: str) -> bool:
    cls_attr = getattr(type(obj), attr_name, None)
    if isinstance(cls_attr, property):
        return cls_attr.fset is not None
    return True


def _clear_gradient_checkpointing_flag(mod: nn.Module) -> None:
    if _is_writable_attr(mod, "gradient_checkpointing") and hasattr(mod, "gradient_checkpointing"):
        setattr(mod, "gradient_checkpointing", False)
    if _is_writable_attr(mod, "is_gradient_checkpointing") and hasattr(
        mod, "is_gradient_checkpointing"
    ):
        setattr(mod, "is_gradient_checkpointing", False)


def _is_moe_expert_module(name: str, mod: nn.Module) -> bool:
    cls_name = type(mod).__name__
    if any(tok in cls_name for tok in _MOE_EXPERT_CLASS_TOKENS):
        return True
    leaf = name.rsplit(".", 1)[-1] if name else ""
    if leaf == "experts" and isinstance(mod, (nn.ModuleList, nn.Module)):
        return True
    return False


def _is_decoder_layer_with_moe(mod: nn.Module) -> bool:
    cls_name = type(mod).__name__
    if "DecoderLayer" in cls_name:
        return True
    if isinstance(mod, nn.ModuleDict) and "mlp" in mod and (
        "mixer_proj" in mod or "self_attn" in mod or "linear_attn" in mod
    ):
        return True
    return False


def _is_token_mixer_module(name: str, mod: nn.Module) -> bool:
    if not name or _is_excluded_module_path(name):
        return False
    leaf = name.rsplit(".", 1)[-1]
    if leaf in _MIXER_ATTR_NAMES:
        return True
    if type(mod).__name__ in _MIXER_CLASS_NAMES:
        return True
    return False


def _wrap_mixer_for_checkpointing(mixer: nn.Module, *, use_reentrant: bool) -> None:
    if getattr(mixer, "_armstrong_mixer_ckpt_wrapped", False):
        setattr(mixer, "_armstrong_mixer_ckpt_use_reentrant", bool(use_reentrant))
        return

    orig_forward = mixer.forward
    setattr(mixer, "_armstrong_mixer_ckpt_orig_forward", orig_forward)
    setattr(mixer, "_armstrong_mixer_ckpt_use_reentrant", bool(use_reentrant))

    @functools.wraps(orig_forward)
    def _checkpointed_mixer_forward(*args: Any, **kwargs: Any) -> Any:
        has_cache = (
            kwargs.get("cache", None) is not None
            or kwargs.get("past_key_values", None) is not None
            or kwargs.get("layer_past", None) is not None
        )
        if not (mixer.training and torch.is_grad_enabled()) or has_cache:
            return orig_forward(*args, **kwargs)

        reentrant = bool(getattr(mixer, "_armstrong_mixer_ckpt_use_reentrant", False))
        if not reentrant:
            return torch_checkpoint.checkpoint(
                orig_forward,
                *args,
                use_reentrant=False,
                **kwargs,
            )

        kw_keys = tuple(kwargs.keys())
        kw_vals = tuple(kwargs[k] for k in kw_keys)
        n_pos = len(args)

        def _reentrant_forward(*flat_args: Any) -> Any:
            pos_args = flat_args[:n_pos]
            rec_kwargs = dict(zip(kw_keys, flat_args[n_pos:]))
            return orig_forward(*pos_args, **rec_kwargs)

        return torch_checkpoint.checkpoint(
            _reentrant_forward,
            *args,
            *kw_vals,
            use_reentrant=True,
        )

    mixer.forward = _checkpointed_mixer_forward  # type: ignore[method-assign]
    setattr(mixer, "_armstrong_mixer_ckpt_wrapped", True)


def configure_qwen35_moe_checkpointing(
    model: nn.Module,
    *,
    use_reentrant: bool = False,
) -> Dict[str, Any]:
    """
    Configures selective gradient checkpointing for ``Qwen3_5Moe`` / ``SyntheticQwen36MoE``
    models in strict compliance with the ``transformers#47467`` invariant:

    1. Disables full-layer activation/gradient checkpointing across every
       ``Qwen3_5MoeDecoderLayer`` and every routed MoE / ``Qwen3_5MoeExperts`` /
       ``SparseMoeBlock`` module (never checkpointing fused 3D routed expert dispatch).
    2. Idempotently wraps *only* token-mixer sublayers (``self_attn``, ``linear_attn``,
       or ``mixer_proj``) with ``torch.utils.checkpoint.checkpoint``, active only when
       ``mixer.training and torch.is_grad_enabled()`` and no KV/recurrent cache is passed.

    Returns:
        Structured audit dict with keys ``disabled_moe_layers``, ``skipped_experts``,
        ``wrapped_mixers``, and ``use_reentrant``.
    """
    # Disable any HF-level model activation checkpointing cleanly (avoiding deprecated alias warning)
    if callable(getattr(model, "activation_checkpointing_disable", None)):
        model.activation_checkpointing_disable()
    elif callable(getattr(model, "gradient_checkpointing_disable", None)):
        model.gradient_checkpointing_disable()

    _clear_gradient_checkpointing_flag(model)

    # Disable default use_cache on HF configs so training forward passes do not allocate
    # DynamicCache and bypass mixer checkpointing unless a caller explicitly passes cache/use_cache=True.
    model_cfg = getattr(model, "config", None)
    if model_cfg is not None:
        if hasattr(model_cfg, "use_cache"):
            model_cfg.use_cache = False
        text_cfg = getattr(model_cfg, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = False

    disabled_moe_layers: List[str] = []
    skipped_experts: List[str] = []
    wrapped_mixers: List[str] = []

    for name, mod in model.named_modules():
        if _is_excluded_module_path(name):
            continue

        if _is_decoder_layer_with_moe(mod):
            if hasattr(mod, "gradient_checkpointing") and _is_writable_attr(
                mod, "gradient_checkpointing"
            ):
                setattr(mod, "gradient_checkpointing", False)
            else:
                setattr(mod, "gradient_checkpointing", False)
            disabled_moe_layers.append(name)
            continue

        if _is_moe_expert_module(name, mod):
            if _is_writable_attr(mod, "gradient_checkpointing"):
                setattr(mod, "gradient_checkpointing", False)
            skipped_experts.append(name)
            continue

        # Ensure no other ancestor or submodule accidentally retains gradient_checkpointing=True
        if getattr(mod, "gradient_checkpointing", False):
            _clear_gradient_checkpointing_flag(mod)

        if _is_token_mixer_module(name, mod):
            _wrap_mixer_for_checkpointing(mod, use_reentrant=use_reentrant)
            wrapped_mixers.append(name)

    return {
        "disabled_moe_layers": disabled_moe_layers,
        "skipped_experts": skipped_experts,
        "wrapped_mixers": wrapped_mixers,
        "use_reentrant": bool(use_reentrant),
    }


_DELTA_TRAINABLE_TOKENS = ("delta_a", "delta_b", "lora_a", "lora_b", "eora_", ".adapter_")


def enforce_delta_only_rsi_training_guard(
    *,
    trainable_param_names: Sequence[str],
    lr: float,
    max_grad_norm: float,
    gen0_h_select_ppl: float,
    current_h_select_ppl: float,
    approx_kl: float,
    max_lr: float = 2e-5,
    max_grad_clip: float = 0.5,
    max_ppl_rise_ratio: float = 1.05,
    max_approx_kl: float = 0.05,
) -> Dict[str, Any]:
    """Enforces Audit Issue 4.9 online delta-only stability & immediate H_select PPL/KL rollback."""
    reasons: List[str] = []
    non_delta = [
        n for n in trainable_param_names
        if not any(tok in str(n).lower() for tok in _DELTA_TRAINABLE_TOKENS)
    ]
    if non_delta:
        reasons.append(f"non_delta_trainable_params:{len(non_delta)}")
    if not trainable_param_names:
        reasons.append("empty_trainable_params")
    if float(lr) > float(max_lr) + 1e-12:
        reasons.append(f"lr={lr}>{max_lr}")
    if float(max_grad_norm) > float(max_grad_clip) + 1e-12:
        reasons.append(f"max_grad_norm={max_grad_norm}>{max_grad_clip}")
    if (not math.isfinite(current_h_select_ppl)) or current_h_select_ppl > float(gen0_h_select_ppl) * float(max_ppl_rise_ratio):
        reasons.append(
            f"h_select_ppl_degraded:{current_h_select_ppl:.4f}>{float(gen0_h_select_ppl) * float(max_ppl_rise_ratio):.4f}"
        )
    if (not math.isfinite(approx_kl)) or float(approx_kl) > float(max_approx_kl):
        reasons.append(f"approx_kl={approx_kl}>{max_approx_kl}")
    return {
        "abort_and_rollback": bool(reasons),
        "reasons": reasons,
        "non_delta_violations": non_delta,
        "ppl_ratio_vs_gen0": round(float(current_h_select_ppl) / max(float(gen0_h_select_ppl), 1e-9), 6)
        if math.isfinite(current_h_select_ppl)
        else float("inf"),
    }
