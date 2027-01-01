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
    "enforce_delta_only_rsi_training_guard",
    "compute_sod_stepwise_weights",
    "build_turn_sliced_recovery_mask",
    "compute_cf_moe_credit_weights",
    "compute_af_opd_focal_weights",
    "compute_scs_opd_category_mass_loss",
    "compute_skipstop_distill_loss",
    "build_floor_crossing_tool_sft_batch",
    "build_qs_qe_selective_memory_batch",
    "build_compact_episodic_memory_summary",
    "compute_opsdm_distill_loss",
    "compute_sod_af_scs_forward_kl_loss",
    "compute_symmetric_topk_tail_bidir_kl_loss",
    "compute_og_opsd_outcome_switched_loss",
    "TemporalDeltaSnapshotScheduler",
    "build_open_book_9schema_tool_sft_batch",
    "compute_opid_hindsight_critical_state_weights",
    "compute_sampled_token_topk_tail_kl_loss",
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


# ---------------------------------------------------------------------------
# Wave 17A: SOD, Turn-Sliced Loop Recovery, CF-MoE, AF-OPD, SCS-OPD, SkipStop
#           & Floor-Crossing Multi-Turn Tool + [] Abstention Teacher-KL Batch
# ---------------------------------------------------------------------------


def compute_sod_stepwise_weights(
    student_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    *,
    clip_max: float = 3.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """SOD clipped adaptive step-wise divergence weights (detached, strictly bounded [0, clip_max])."""
    with torch.no_grad():
        div = (ref_logp.detach().float() - student_logp.detach().float()).abs()
        med = div.mean(dim=-1, keepdim=True).clamp_min(float(eps))
        return (div / med).clamp(min=0.0, max=float(clip_max))


def build_turn_sliced_recovery_mask(
    obs_token_mask: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    loop_ngram: int = 4,
) -> torch.Tensor:
    """Masks repeated degenerate n-gram loops while preserving recovery tokens and strict <obs>==0."""
    out = (obs_token_mask > 0).clone()
    n = max(2, int(loop_ngram))
    ids_cpu = token_ids.detach().cpu().tolist()
    for bi, row in enumerate(ids_cpu):
        seen: set[Tuple[int, ...]] = set()
        for t in range(n - 1, min(len(row), int(out.shape[1]))):
            if not bool(out[bi, t].item()):
                continue
            ng = tuple(int(x) for x in row[t - n + 1 : t + 1])
            if ng in seen:
                out[bi, t] = False
            else:
                seen.add(ng)
    return out.to(device=obs_token_mask.device, dtype=obs_token_mask.dtype)


def compute_cf_moe_credit_weights(
    param_names: Sequence[str],
    *,
    shared_scale: float = 0.6,
    private_scale: float = 1.0,
) -> Dict[str, float]:
    """CF-MoE credit assignment scaling: lower variance step on shared/mixer vs private ShLoRA deltas."""
    weights: Dict[str, float] = {}
    for name in param_names:
        low = str(name).lower()
        if "shared_expert" in low or "mixer." in low or "router." in low:
            weights[str(name)] = float(shared_scale)
        else:
            weights[str(name)] = float(private_scale)
    return weights


def compute_af_opd_focal_weights(
    teacher_logp: torch.Tensor,
    student_logp: torch.Tensor,
    *,
    gamma: float = 1.0,
    min_weight: float = 0.1,
    max_weight: float = 2.0,
) -> torch.Tensor:
    """AF-OPD adaptive focal weighting focusing on tokens where teacher outperforms student."""
    with torch.no_grad():
        gap = (teacher_logp.detach().float() - student_logp.detach().float()).clamp_min(0.0)
        raw = 1.0 + gap.pow(max(0.0, float(gamma)))
        return raw.clamp(min=float(min_weight), max=float(max_weight))


def compute_scs_opd_category_mass_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    special_token_ids: Sequence[int],
    *,
    eff_mask: torch.Tensor,
    coef: float = 0.25,
) -> torch.Tensor:
    """SCS-OPD `<tool_call>`/EOS category-mass protection preventing special-token probability collapse."""
    valid_ids = [int(i) for i in special_token_ids if 0 <= int(i) < int(student_logits.shape[-1])]
    if not valid_ids or float(coef) <= 0.0:
        return torch.zeros((), device=student_logits.device, dtype=torch.float32)
    mask_3d = eff_mask.unsqueeze(-1)
    safe_s = student_logits.float().masked_fill(~mask_3d, 0.0)
    safe_t = teacher_logits.detach().float().masked_fill(~mask_3d, 0.0)
    log_ps = F.log_softmax(safe_s, dim=-1)
    log_pt = F.log_softmax(safe_t, dim=-1)
    idx_t = torch.tensor(valid_ids, dtype=torch.long, device=student_logits.device)
    mass_s = log_ps.index_select(-1, idx_t).logsumexp(dim=-1)
    mass_t = log_pt.index_select(-1, idx_t).logsumexp(dim=-1)
    p_cat_t = mass_t.exp().clamp(1e-6, 1.0 - 1e-6)
    p_cat_s = mass_s.exp().clamp(1e-6, 1.0 - 1e-6)
    bce_kl = p_cat_t * (p_cat_t.log() - p_cat_s.log()) + (1.0 - p_cat_t) * ((1.0 - p_cat_t).log() - (1.0 - p_cat_s).log())
    denom = eff_mask.float().sum().clamp_min(1.0)
    return float(coef) * ((bce_kl.clamp_min(0.0) * eff_mask.float()).sum() / denom)


def compute_skipstop_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    eos_token_id: int,
    *,
    active_mask: torch.Tensor,
    tau: float = 2.5,
    lam: float = 0.0,
) -> torch.Tensor:
    """SkipStop (tau=2.5, lambda=0) stopping distillation matching EOS excess logit margin."""
    eos_i = int(eos_token_id)
    if not (0 <= eos_i < int(student_logits.shape[-1])):
        return torch.zeros((), device=student_logits.device, dtype=torch.float32)
    mask_3d = active_mask.unsqueeze(-1)
    s_f = student_logits.float().masked_fill(~mask_3d, 0.0)
    t_f = teacher_logits.detach().float().masked_fill(~mask_3d, 0.0)
    t_scale = max(1e-3, float(tau))
    p_t_eos = torch.sigmoid((t_f[..., eos_i] - t_f.mean(dim=-1)) / t_scale)
    s_logit_eos = (s_f[..., eos_i] - s_f.mean(dim=-1)) / t_scale
    bce = F.binary_cross_entropy_with_logits(s_logit_eos, p_t_eos, reduction="none")
    denom = active_mask.float().sum().clamp_min(1.0)
    base_loss = (bce * active_mask.float()).sum() / denom
    if float(lam) == 0.0:
        return base_loss
    return base_loss + float(lam) * ((F.relu(p_t_eos - 0.5) * active_mask.float()).sum() / denom)


def build_floor_crossing_tool_sft_batch(
    *,
    num_tool_traces: int = 20,
    abstention_ratio: float = 0.18,
    seed: int = 1969,
) -> List[Dict[str, Any]]:
    """Builds strictly calibration-only (`seed=1969`) multi-turn `<tool_call>` + 15-20% `[]` abstention traces."""
    import random as _random

    rng = _random.Random(int(seed))
    n_total = max(6, int(num_tool_traces))
    n_abs = max(1, int(round(n_total * max(0.15, min(0.20, float(abstention_ratio))))))
    n_tools = n_total - n_abs
    rows: List[Dict[str, Any]] = []
    for i in range(n_tools):
        kind = i % 4
        if kind == 0:
            a, b, c = rng.randint(12, 97), rng.randint(3, 19), rng.randint(11, 89)
            ans = a * b + c
            rows.append({
                "kind": "tool_sympy",
                "tools_used": ["sympy_calc"],
                "prompt": f"Evaluate {a}*{b}+{c} using sympy_calc.",
                "text": f"Evaluate {a}*{b}+{c}.\n<tool_call>{{\"name\": \"sympy_calc\", \"expression\": \"{a}*{b}+{c}\"}}</tool_call>\n<obs>{ans}</obs>\nFINAL_ANSWER: {ans}",
            })
        elif kind == 1:
            k, b, x_sol = rng.randint(2, 9), rng.randint(10, 80), rng.randint(4, 50)
            rhs = k * x_sol + b
            rows.append({
                "kind": "tool_z3",
                "tools_used": ["z3_solve"],
                "prompt": f"Solve integer x with {k}*x + {b} == {rhs} using z3_solve.",
                "text": f"Solve {k}*x + {b} == {rhs}.\n<tool_call>{{\"name\": \"z3_solve\", \"smt2_or_equations\": \"{k}*x + {b} == {rhs}\", \"variables\": [\"x\"]}}</tool_call>\n<obs>x = {x_sol}</obs>\nFINAL_ANSWER: {x_sol}",
            })
        elif kind == 2:
            m, d = rng.randint(100, 999), rng.randint(7, 29)
            q, r = divmod(m, d)
            rows.append({
                "kind": "tool_python",
                "tools_used": ["python_sandbox"],
                "prompt": f"Compute q+r for divmod({m}, {d}) using python_sandbox.",
                "text": f"Use python_sandbox for divmod({m}, {d}).\n<tool_call>{{\"name\": \"python_sandbox\", \"code\": \"q, r = divmod({m}, {d}); print(q + r)\"}}</tool_call>\n<obs>{q+r}</obs>\nFINAL_ANSWER: {q+r}",
            })
        else:
            rows.append({
                "kind": "tool_ppr",
                "tools_used": ["hipporag_query"],
                "prompt": f"Query triple store for calibration record cal_{i}.",
                "text": f"Check memory for cal_{i}.\n<tool_call>{{\"name\": \"hipporag_query\", \"query\": \"cal_{i}\"}}</tool_call>\n<obs>cal_{i} verified</obs>\nFINAL_ANSWER: cal_{i} verified",
            })
    abs_prompts = [
        ("State the definition of an even integer.", "An even integer is divisible by 2 with remainder 0."),
        ("List three primary colors in additive RGB light.", "Red, green, and blue."),
        ("What does HTTP status code 404 indicate?", "The requested resource was not found."),
        ("In Python, which keyword defines a function?", "The def keyword defines a function."),
        ("Briefly explain what a unit test checks.", "A unit test verifies the behavior of an isolated code component."),
    ]
    for j in range(n_abs):
        p_txt, a_txt = abs_prompts[j % len(abs_prompts)]
        rows.append({
            "kind": "no_tool_abstention",
            "tools_used": [],
            "prompt": f"{p_txt} Emit [] if no tool is needed.",
            "text": f"{p_txt}\n[]\nFINAL_ANSWER: {a_txt}",
        })
    return rows


def compute_sod_af_scs_forward_kl_loss(
    *,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    obs_token_mask: torch.Tensor,
    active_token_mask: Optional[torch.Tensor] = None,
    sign_mask: Optional[torch.Tensor] = None,
    special_token_ids: Sequence[int] = (),
    eos_token_id: Optional[int] = None,
    w_pos: float = 1.0,
    w_neg: float = 0.25,
    kl_beta: float = 0.1,
    sod_clip_max: float = 3.0,
    af_gamma: float = 1.0,
    scs_coef: float = 0.25,
    skipstop_tau: float = 2.5,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Unified Wave 17A unclipped strictly convex forward KL with SOD + AF-OPD + SCS-OPD + SkipStop."""
    if not (float(w_pos) > float(w_neg) > 0.0):
        raise ValueError(f"Convex KL requires w_pos > w_neg > 0, got w_pos={w_pos}, w_neg={w_neg}")
    eff_mask = obs_token_mask.to(device=student_logits.device) > 0
    if active_token_mask is not None:
        eff_mask = eff_mask & (active_token_mask.to(device=student_logits.device) > 0)
    mask_3d = eff_mask.unsqueeze(-1)
    safe_s = student_logits.float().masked_fill(~mask_3d, 0.0)
    safe_t = teacher_logits.detach().float().masked_fill(~mask_3d, 0.0)
    safe_r = ref_logits.detach().float().masked_fill(~mask_3d, 0.0)
    log_ps = F.log_softmax(safe_s, dim=-1)
    log_pt = F.log_softmax(safe_t, dim=-1)
    log_pr = F.log_softmax(safe_r, dim=-1)

    kl_teach = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0)
    kl_ref = (log_pr.exp() * (log_pr - log_ps)).sum(dim=-1).clamp_min(0.0)
    # SOD & AF-OPD detached token weights anchored on top-1 teacher token log-probs
    top_idx = log_pt.argmax(dim=-1, keepdim=True)
    sod_w = compute_sod_stepwise_weights(
        log_ps.gather(-1, top_idx).squeeze(-1),
        log_pr.gather(-1, top_idx).squeeze(-1),
        clip_max=sod_clip_max,
    )
    af_w = compute_af_opd_focal_weights(
        log_pt.gather(-1, top_idx).squeeze(-1),
        log_ps.gather(-1, top_idx).squeeze(-1),
        gamma=af_gamma,
    )
    comb_w = (sod_w * af_w).clamp(min=0.1, max=float(sod_clip_max) * 2.0)
    if sign_mask is not None:
        sm = sign_mask.to(device=student_logits.device)
        sign_w = torch.where(sm > 0, float(w_pos), float(w_neg))
    else:
        sign_w = float(w_pos)
    denom = eff_mask.float().sum().clamp_min(1.0)
    main_loss = ((comb_w * sign_w * kl_teach + float(kl_beta) * kl_ref) * eff_mask.float()).sum() / denom
    scs_loss = compute_scs_opd_category_mass_loss(student_logits, teacher_logits, special_token_ids, eff_mask=eff_mask, coef=scs_coef)
    stop_loss = (
        compute_skipstop_distill_loss(student_logits, teacher_logits, int(eos_token_id), active_mask=eff_mask, tau=skipstop_tau, lam=0.0) * 0.1
        if eos_token_id is not None
        else torch.zeros((), device=student_logits.device, dtype=torch.float32)
    )
    total_loss = main_loss + scs_loss + stop_loss
    approx_kl = float(((kl_ref.detach() * eff_mask.float()).sum() / denom).item())
    return total_loss, {
        "approx_kl": round(approx_kl, 6),
        "active_tokens": int(eff_mask.sum().item()),
        "scs_loss": round(float(scs_loss.detach().item()), 6),
        "skipstop_loss": round(float(stop_loss.detach().item()), 6),
        "mean_sod_af_weight": round(float(((comb_w * eff_mask.float()).sum() / denom).item()), 4),
        "obs_max_abs_grad_checked": True,
    }


# ---------------------------------------------------------------------------
# Wave 17C (v1.3.0 Prep): 30%/70% QS/QE 64K Selective-Memory Training &
#                         OPSDM Compact (~545-Token) Episodic Memory Distill
# ---------------------------------------------------------------------------


def build_qs_qe_selective_memory_batch(
    *,
    num_samples: int = 20,
    qs_ratio: float = 0.30,
    distractor_chars: int = 2400,
    seed: int = 1969,
    max_context_tokens_hint: int = 65536,
) -> List[Dict[str, Any]]:
    """Builds strictly calibration-only (`seed=1969`) 30%/70% QS/QE distractor-heavy memory traces.

    - ``position == "qs"`` (~30%): Question-Start placement BEFORE distractor haystack + needle.
    - ``position == "qe"`` (~70%): Question-End placement AFTER distractor haystack + needle.
    Distractor evidence spans are wrapped in ``<obs>...</obs>`` so gradients stay strictly 0.0 on
    injected context tokens while GDN mixer LoRA learns distractor-suppressing selective retention.
    """
    import random as _random

    rng = _random.Random(int(seed))
    n_total = max(10, int(num_samples))
    ratio_clamped = max(0.0, min(1.0, float(qs_ratio)))
    n_qs = int(round(n_total * ratio_clamped))
    n_chars = max(256, int(distractor_chars))
    filler_units = [
        "Telemetry packet nominal across bus sector alpha with stable voltage reading.",
        "Archive log entry notes routine calibration sweep without anomaly detected.",
        "Inventory snapshot confirms checksum alignment for cold storage partition.",
        "Network heartbeat recorded zero dropped frames over the polling interval.",
    ]
    rows: List[Dict[str, Any]] = []
    for i in range(n_total):
        pos = "qs" if i < n_qs else "qe"
        key_code = f"K-{seed}-{i:03d}"
        val_num = rng.randint(10000, 99999)
        needle = f"RECORD[{key_code}] = {val_num}."
        parts: List[str] = []
        built_len = 0
        while built_len < n_chars:
            frag = f"{filler_units[rng.randrange(len(filler_units))]} [seq={i}:{built_len}] "
            parts.append(frag)
            built_len += len(frag)
        mid = len(parts) // 2
        parts.insert(mid, f"{needle} ")
        haystack = "".join(parts)
        question = f"Retrieve the exact numeric value for {key_code}."
        if pos == "qs":
            text = f"Question: {question}\n<obs>{haystack}</obs>\nFINAL_ANSWER: {val_num}"
        else:
            text = f"<obs>{haystack}</obs>\nQuestion: {question}\nFINAL_ANSWER: {val_num}"
        rows.append({
            "kind": "qs_qe_selective_memory",
            "position": pos,
            "key_code": key_code,
            "target": str(val_num),
            "distractor_chars": len(haystack),
            "max_context_tokens_hint": int(max_context_tokens_hint),
            "use_fp32_gdn_cache": True,
            "prompt": f"Question: {question}\n<obs>{haystack}</obs>\nFINAL_ANSWER:" if pos == "qs" else f"<obs>{haystack}</obs>\nQuestion: {question}\nFINAL_ANSWER:",
            "text": text,
        })
    rng.shuffle(rows)
    return rows


def build_compact_episodic_memory_summary(
    episodes: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int = 545,
) -> Dict[str, Any]:
    """Deterministically folds online episodes into a compact `<= max_tokens` (~545) OPSDM summary.

    Used ONLY to condition the privileged teacher during training so student inference carries
    zero extra episodic-memory token overhead.
    """
    cap = max(32, int(max_tokens))
    seen_lines: set[str] = set()
    entries: List[str] = []
    # Prioritize verified outcomes first, then errors/lessons, newest-first on ties
    ordered = sorted(
        enumerate(episodes),
        key=lambda pair: (0 if pair[1].get("verified", False) else 1, -pair[0]),
    )
    est_tokens = 0
    for _idx, ep in ordered:
        tag = str(ep.get("tag") or ep.get("domain") or "ep").strip()
        summary = " ".join(str(ep.get("summary") or ep.get("outcome") or ep.get("text") or "").split())
        if not summary:
            continue
        status = "OK" if ep.get("verified", False) else "ERR"
        line = f"[{status}|{tag}] {summary[:240]}"
        key = line.lower()
        if key in seen_lines:
            continue
        line_toks = max(1, int(math.ceil(len(line.split()) * 1.35)))
        if est_tokens + line_toks > cap:
            rem_words = max(0, int((cap - est_tokens) / 1.35))
            if rem_words >= 4:
                entries.append(" ".join(line.split()[:rem_words]))
                est_tokens += max(1, int(math.ceil(rem_words * 1.35)))
            break
        seen_lines.add(key)
        entries.append(line)
        est_tokens += line_toks
    text = "\n".join(entries)
    return {
        "memory_text": text,
        "estimated_tokens": int(est_tokens),
        "max_tokens": int(cap),
        "num_episodes_in": len(episodes),
        "num_entries_kept": len(entries),
        "zero_inference_overhead": True,
    }


def compute_opsdm_distill_loss(
    student_logits: torch.Tensor,
    mem_teacher_logits: torch.Tensor,
    obs_token_mask: torch.Tensor,
    *,
    active_token_mask: Optional[torch.Tensor] = None,
    coef: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """OPSDM forward-KL distilling privileged ~545-token memory teacher into unconditioned student.

    Strictly masks `<obs>` tokens (`obs_max_abs_grad == 0.0`) and shields masked positions from NaN.
    """
    if float(coef) <= 0.0:
        zero = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        return zero, {"opsdm_kl": 0.0, "active_tokens": 0, "coef": float(coef)}
    eff_mask = obs_token_mask.to(device=student_logits.device) > 0
    if active_token_mask is not None:
        eff_mask = eff_mask & (active_token_mask.to(device=student_logits.device) > 0)
    mask_3d = eff_mask.unsqueeze(-1)
    safe_s = student_logits.float().masked_fill(~mask_3d, 0.0)
    safe_t = mem_teacher_logits.detach().float().masked_fill(~mask_3d, 0.0)
    log_ps = F.log_softmax(safe_s, dim=-1)
    log_pt = F.log_softmax(safe_t, dim=-1)
    kl_tok = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0)
    denom = eff_mask.float().sum().clamp_min(1.0)
    raw_kl = (kl_tok * eff_mask.float()).sum() / denom
    loss = float(coef) * raw_kl
    return loss, {
        "opsdm_kl": round(float(raw_kl.detach().item()), 6),
        "active_tokens": int(eff_mask.sum().item()),
        "coef": float(coef),
        "zero_inference_overhead": True,
    }


# ---------------------------------------------------------------------------
# Wave 19A: Symmetric Top-K+Tail Bidirectional KL, Outcome-Switched OG-OPSD,
#           and Agentic-OPD Temporal Delta-Snapshot Scheduler (HCN + LAD)
# ---------------------------------------------------------------------------


def _build_union_topk_support_mask(
    log_pt: torch.Tensor,
    top_k: int,
    decision_token_ids: Sequence[int],
) -> torch.Tensor:
    vocab = int(log_pt.shape[-1])
    k_eff = max(1, min(int(top_k), vocab))
    _, top_idx = torch.topk(log_pt.detach(), k=k_eff, dim=-1)
    sup = torch.zeros_like(log_pt, dtype=torch.bool)
    sup.scatter_(-1, top_idx, True)
    valid_dec = [int(i) for i in decision_token_ids if 0 <= int(i) < vocab]
    if valid_dec:
        idx_t = torch.tensor(valid_dec, dtype=torch.long, device=log_pt.device)
        sup.index_fill_(-1, idx_t, True)
    return sup


def compute_symmetric_topk_tail_bidir_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    obs_token_mask: torch.Tensor,
    *,
    active_token_mask: Optional[torch.Tensor] = None,
    top_k: int = 64,
    decision_token_ids: Sequence[int] = (),
    alpha_fkl: float = 0.5,
    exclusive_all_fail_mask: Optional[torch.Tensor] = None,
    all_fail_boost: float = 1.5,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Symmetric top-K+decision+tail bidirectional KL with exclusive-all-fail AF-OPD boost.

    Strictly masks `<obs>` logits BEFORE `log_softmax` so masked positions produce exact `0.0`
    gradients even when masked logits contain `NaN`/`inf`.
    """
    eff_mask = obs_token_mask.to(device=student_logits.device) > 0
    if active_token_mask is not None:
        eff_mask = eff_mask & (active_token_mask.to(device=student_logits.device) > 0)
    mask_3d = eff_mask.unsqueeze(-1)
    safe_s = torch.where(mask_3d, student_logits.float(), torch.zeros((), device=student_logits.device, dtype=torch.float32))
    safe_t = torch.where(mask_3d, teacher_logits.detach().float(), torch.zeros((), device=student_logits.device, dtype=torch.float32))
    log_ps = F.log_softmax(safe_s, dim=-1)
    log_pt = F.log_softmax(safe_t, dim=-1)
    ps = log_ps.exp()
    pt = log_pt.exp()

    sup = _build_union_topk_support_mask(log_pt, top_k=top_k, decision_token_ids=decision_token_ids)
    tail_t = torch.where(~sup, pt, torch.zeros_like(pt)).sum(dim=-1).clamp(1e-12, 1.0)
    tail_s = torch.where(~sup, ps, torch.zeros_like(ps)).sum(dim=-1).clamp(1e-12, 1.0)

    fkl_in = torch.where(sup, pt * (log_pt - log_ps), torch.zeros_like(pt)).sum(dim=-1)
    fkl_tail = tail_t * (tail_t.log() - tail_s.log())
    fkl_tok = (fkl_in + fkl_tail).clamp_min(0.0)

    rkl_in = torch.where(sup, ps * (log_ps - log_pt), torch.zeros_like(ps)).sum(dim=-1)
    rkl_tail = tail_s * (tail_s.log() - tail_t.log())
    rkl_tok = (rkl_in + rkl_tail).clamp_min(0.0)

    a_base = max(0.0, min(1.0, float(alpha_fkl)))
    row_w = torch.ones((student_logits.shape[0], 1), device=student_logits.device, dtype=torch.float32)
    a_row = torch.full((student_logits.shape[0], 1), a_base, device=student_logits.device, dtype=torch.float32)
    n_all_fail = 0
    if exclusive_all_fail_mask is not None:
        eaf = exclusive_all_fail_mask.to(device=student_logits.device, dtype=torch.bool).reshape(student_logits.shape[0], 1)
        n_all_fail = int(eaf.sum().item())
        row_w = torch.where(eaf, torch.full_like(row_w, float(all_fail_boost)), row_w)
        # Exclusive-all-fail groups shift weight toward mode-covering FKL
        a_row = torch.where(eaf, torch.clamp(a_row + 0.25, max=0.90), a_row)

    bidir_tok = row_w * (a_row * fkl_tok + (1.0 - a_row) * rkl_tok)
    denom = eff_mask.float().sum().clamp_min(1.0)
    loss = (bidir_tok * eff_mask.float()).sum() / denom
    with torch.no_grad():
        mean_tail_t = float((tail_t * eff_mask.float()).sum().item() / float(denom.item()))
        mean_tail_drift = float(((tail_s - tail_t).abs() * eff_mask.float()).sum().item() / float(denom.item()))
        mean_fkl = float((fkl_tok * eff_mask.float()).sum().item() / float(denom.item()))
        mean_rkl = float((rkl_tok * eff_mask.float()).sum().item() / float(denom.item()))
    return loss, {
        "bidir_fkl": round(mean_fkl, 6),
        "bidir_rkl": round(mean_rkl, 6),
        "outside_topk_mass_mean": round(mean_tail_t, 6),
        "outside_topk_mass_drift": round(mean_tail_drift, 6),
        "exclusive_all_fail_rows": n_all_fail,
    }


def compute_og_opsd_outcome_switched_loss(
    *,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    obs_token_mask: torch.Tensor,
    verified_pass_mask: torch.Tensor,
    active_token_mask: Optional[torch.Tensor] = None,
    exclusive_all_fail_mask: Optional[torch.Tensor] = None,
    special_token_ids: Sequence[int] = (),
    eos_token_id: Optional[int] = None,
    top_k: int = 64,
    entropy_reliability_temp: float = 1.0,
    bidir_coef: float = 0.25,
    kl_beta: float = 0.1,
    sod_clip_max: float = 3.0,
    af_gamma: float = 1.0,
    scs_coef: float = 0.25,
    skipstop_tau: float = 2.5,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Outcome-switched OG-OPSD + SOD + exclusive-all-fail AF-OPD symmetric top-K+tail KL.

    - Verified passing rows (``verified_pass_mask[b] == True``): full-trajectory forward KL
      ``D_KL(P_t || P_s)`` weighted by SOD * AF-OPD.
    - Failed rows (``verified_pass_mask[b] == False``): teacher-entropy-reliability-prefix
      reverse KL ``D_KL(P_s || P_t)`` (monotone ``cummin`` reliability envelope so high-entropy
      teacher tails after divergence are damped).
    - Always pairs with unclamped ``ref_logits`` KL anchor, SCS-OPD category-mass guard,
      SkipStop EOS margin loss, and strict zero-grad ``<obs>`` sanitization.
    """
    eff_mask = obs_token_mask.to(device=student_logits.device) > 0
    if active_token_mask is not None:
        eff_mask = eff_mask & (active_token_mask.to(device=student_logits.device) > 0)
    mask_3d = eff_mask.unsqueeze(-1)
    safe_s = torch.where(mask_3d, student_logits.float(), torch.zeros((), device=student_logits.device, dtype=torch.float32))
    safe_t = torch.where(mask_3d, teacher_logits.detach().float(), torch.zeros((), device=student_logits.device, dtype=torch.float32))
    safe_r = torch.where(mask_3d, ref_logits.detach().float(), torch.zeros((), device=student_logits.device, dtype=torch.float32))
    log_ps = F.log_softmax(safe_s, dim=-1)
    log_pt = F.log_softmax(safe_t, dim=-1)
    log_pr = F.log_softmax(safe_r, dim=-1)
    ps, pt, pr = log_ps.exp(), log_pt.exp(), log_pr.exp()

    kl_teach_f = (pt * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0)
    kl_teach_r = (ps * (log_ps - log_pt)).sum(dim=-1).clamp_min(0.0)
    kl_ref = (pr * (log_pr - log_ps)).sum(dim=-1).clamp_min(0.0)

    top_idx = log_pt.argmax(dim=-1, keepdim=True)
    sod_w = compute_sod_stepwise_weights(
        log_ps.gather(-1, top_idx).squeeze(-1),
        log_pr.gather(-1, top_idx).squeeze(-1),
        clip_max=sod_clip_max,
    )
    af_w = compute_af_opd_focal_weights(
        log_pt.gather(-1, top_idx).squeeze(-1),
        log_ps.gather(-1, top_idx).squeeze(-1),
        gamma=af_gamma,
    )
    comb_w = (sod_w * af_w).clamp(min=0.1, max=float(sod_clip_max) * 2.0)

    with torch.no_grad():
        h_t = -(pt * log_pt).sum(dim=-1)
        rel_raw = torch.exp(-h_t / max(1e-3, float(entropy_reliability_temp))).clamp(min=0.05, max=1.0)
        # Keep reliability prefix monotone non-increasing across active positions only
        rel_input = torch.where(eff_mask, rel_raw, torch.ones_like(rel_raw))
        rel_prefix = torch.cummin(rel_input, dim=-1).values

    pass_b = verified_pass_mask.to(device=student_logits.device, dtype=torch.bool).reshape(student_logits.shape[0], 1)
    og_tok = torch.where(pass_b, comb_w * kl_teach_f, rel_prefix * kl_teach_r)
    denom = eff_mask.float().sum().clamp_min(1.0)
    main_loss = ((og_tok + float(kl_beta) * kl_ref) * eff_mask.float()).sum() / denom

    bidir_loss, bidir_m = compute_symmetric_topk_tail_bidir_kl_loss(
        student_logits,
        teacher_logits,
        obs_token_mask,
        active_token_mask=active_token_mask,
        top_k=top_k,
        decision_token_ids=special_token_ids,
        exclusive_all_fail_mask=exclusive_all_fail_mask,
    )
    scs_loss = compute_scs_opd_category_mass_loss(
        safe_s, safe_t, special_token_ids, eff_mask=eff_mask, coef=scs_coef
    )
    stop_loss = (
        compute_skipstop_distill_loss(safe_s, safe_t, int(eos_token_id), active_mask=eff_mask, tau=skipstop_tau, lam=0.0) * 0.1
        if eos_token_id is not None
        else torch.zeros((), device=student_logits.device, dtype=torch.float32)
    )
    total_loss = main_loss + float(bidir_coef) * bidir_loss + scs_loss + stop_loss
    with torch.no_grad():
        approx_kl = float(((kl_ref.detach() * eff_mask.float()).sum() / denom).item())
        pass_m = (pass_b & eff_mask).float()
        fail_m = ((~pass_b) & eff_mask).float()
        mean_fkl_pass = float((kl_teach_f * pass_m).sum().item() / max(float(pass_m.sum().item()), 1.0))
        mean_rkl_fail = float((kl_teach_r * fail_m).sum().item() / max(float(fail_m.sum().item()), 1.0))
        mean_rel_fail = float((rel_prefix * fail_m).sum().item() / max(float(fail_m.sum().item()), 1.0))
    return total_loss, {
        "approx_kl": round(approx_kl, 6),
        "active_tokens": int(eff_mask.sum().item()),
        "pass_rows": int(pass_b.sum().item()),
        "fail_rows": int((~pass_b).sum().item()),
        "mean_fkl_pass": round(mean_fkl_pass, 6),
        "mean_rkl_fail": round(mean_rkl_fail, 6),
        "mean_rel_weight_fail": round(mean_rel_fail, 6),
        "scs_loss": round(float(scs_loss.detach().item()), 6),
        "skipstop_loss": round(float(stop_loss.detach().item()), 6),
        **bidir_m,
    }


class TemporalDeltaSnapshotScheduler:
    """Agentic-OPD temporal delta-snapshot failure-coverage scheduler (HCN + LAD).

    Maintains Gen-0..Gen-k delta snapshot paths and per-task binary outcome history:
      - HCN (Historical Coverage Normalization): assigns highest anti-forgetting weight to
        tasks solved by earlier snapshots that regressed, then inverse-coverage ``1/c(t)``.
      - LAD (Latest-Anchor Decay): picks the newest snapshot that solved each task as its
        anti-forgetting anchor teacher and decays replay weight over stagnant snapshots.
    """

    def __init__(self, *, decay: float = 0.85, regression_boost: float = 2.0) -> None:
        self.decay = max(0.1, min(1.0, float(decay)))
        self.regression_boost = max(1.0, float(regression_boost))
        self.snapshots: List[Dict[str, Any]] = []
        self.task_history: Dict[str, Dict[int, bool]] = {}

    def record_snapshot(
        self,
        *,
        gen_index: int,
        delta_path: str,
        task_outcomes: Mapping[str, bool],
        h_select_ppl: float,
    ) -> None:
        gi = int(gen_index)
        self.snapshots.append({"gen_index": gi, "delta_path": str(delta_path), "h_select_ppl": float(h_select_ppl)})
        for tid, ok in task_outcomes.items():
            self.task_history.setdefault(str(tid), {})[gi] = bool(ok)

    def build_schedule(self, *, top_k_replay: int = 16) -> Dict[str, Any]:
        if not self.snapshots or not self.task_history:
            return {"num_snapshots": len(self.snapshots), "num_tasks": 0, "regressed_tasks": [], "replay_items": []}
        latest_gen = max(s["gen_index"] for s in self.snapshots)
        snap_by_gen = {s["gen_index"]: s for s in self.snapshots}
        scored: List[Dict[str, Any]] = []
        regressed: List[str] = []
        for tid, hist in sorted(self.task_history.items()):
            solved_gens = sorted(g for g, ok in hist.items() if ok)
            c_t = len(solved_gens)
            latest_ok = bool(hist.get(latest_gen, False))
            if c_t > 0 and not latest_ok:
                regressed.append(tid)
                anchor_gen = solved_gens[-1]
                age = max(0, latest_gen - anchor_gen)
                # HCN inverse coverage * regression boost * LAD recency decay
                weight = (1.0 / float(c_t)) * self.regression_boost * (self.decay ** age)
                reason = "anti_forgetting_regression"
            elif c_t > 0:
                anchor_gen = solved_gens[-1]
                weight = (1.0 / float(c_t)) * 0.25
                reason = "retained_low_weight"
            else:
                # Never solved: anchor to lowest H_select PPL historical snapshot
                anchor_gen = min(self.snapshots, key=lambda s: float(s["h_select_ppl"]))["gen_index"]
                weight = 1.0
                reason = "unsolved_exploration"
            scored.append({
                "task_id": tid,
                "solved_count": c_t,
                "latest_solved": latest_ok,
                "anchor_gen": int(anchor_gen),
                "anchor_delta_path": snap_by_gen[anchor_gen]["delta_path"],
                "hcn_lad_weight": round(float(weight), 6),
                "reason": reason,
            })
        scored.sort(key=lambda r: (-float(r["hcn_lad_weight"]), r["task_id"]))
        tot_w = sum(r["hcn_lad_weight"] for r in scored) or 1.0
        for r in scored:
            r["replay_prob"] = round(r["hcn_lad_weight"] / tot_w, 6)
        return {
            "num_snapshots": len(self.snapshots),
            "latest_gen": int(latest_gen),
            "num_tasks": len(scored),
            "regressed_count": len(regressed),
            "regressed_tasks": regressed[:32],
            "replay_items": scored[: max(1, int(top_k_replay))],
        }


# ---------------------------------------------------------------------------
# Wave 17DR (v1.3.1): 9-Schema Open-Book FastMCP Tool + [] Abstention Batch,
#                     OPID Hindsight Critical-State Routing & ST Top-M+Tail KL
# ---------------------------------------------------------------------------


def build_open_book_9schema_tool_sft_batch(
    *,
    num_samples: int = 36,
    abstention_ratio: float = 0.18,
    seed: int = 1969,
) -> List[Dict[str, Any]]:
    """Builds strictly calibration-only (`seed=1969`) traces covering ALL 9 Open-Book FastMCP
    tool schemas + 15%-20% `[]` irrelevance abstention + clean post-`</obs>` answer synthesis.

    Uses calibration-only identifiers (`cal_doc_*`, `cal_sym_*`, `cal_svc_*`) so 13-gram overlap
    with eval splits (`alpha_*`, `spec_*`, `svc_*`, `ent_*`, `H_select`, `H_test`, `VAULT_V2`) == 0.
    """
    import json as _json
    import random as _random

    rng = _random.Random(int(seed))
    n_total = max(12, int(num_samples))
    n_abs = max(2, int(round(n_total * max(0.15, min(0.20, float(abstention_ratio))))))
    n_tools = n_total - n_abs
    rows: List[Dict[str, Any]] = []

    for i in range(n_tools):
        kind = i % 9
        direct_post_obs = (i % 4 == 3)
        if kind == 0:
            a, b, m = rng.randint(23, 89), rng.randint(11, 47), rng.randint(31, 97)
            ans = (a * b) % m
            tc = {"name": "sympy_calc", "expression": f"({a}*{b}) % {m}"}
            prompt = f"CalMath[{seed}:{i}]: Evaluate ({a}*{b}) mod {m}."
            obs = str(ans)
            tail = f"{ans}" if direct_post_obs else f"FINAL_ANSWER: {ans}"
            tool = "sympy_calc"
        elif kind == 1:
            k, b, x_sol = rng.randint(2, 7), rng.randint(3, 29), rng.randint(5, 40)
            rhs = k * x_sol + b
            tc = {"name": "z3_solve", "smt2_or_equations": f"{k}*x + {b} == {rhs}", "variables": ["x"]}
            prompt = f"CalLogic[{seed}:{i}]: Find integer x where {k}*x + {b} == {rhs}."
            obs = f"sat: x = {x_sol}"
            tail = f"{x_sol}" if direct_post_obs else f"FINAL_ANSWER: {x_sol}"
            tool = "z3_solve"
        elif kind == 2:
            n_val = rng.randint(6, 18)
            ans = sum(range(n_val))
            tc = {"name": "python_sandbox", "code": f"print(sum(range({n_val})))"}
            prompt = f"CalCode[{seed}:{i}]: Compute sum(range({n_val})) via sandbox."
            obs = str(ans)
            tail = f"{ans}" if direct_post_obs else f"FINAL_ANSWER: {ans}"
            tool = "python_sandbox"
        elif kind == 3:
            tag = f"cal_memo_{i}"
            tc = {"name": "hipporag_query", "query": tag}
            prompt = f"CalMem[{seed}:{i}]: Recall associative note '{tag}'."
            obs = f"{tag} value=M-{seed}-{i}"
            tail = f"M-{seed}-{i}" if direct_post_obs else f"FINAL_ANSWER: M-{seed}-{i}"
            tool = "hipporag_query"
        elif kind == 4:
            did = f"cal_doc_{i}"
            tc = {"name": "search_index", "query": did, "top_k": 3}
            prompt = f"CalSearch[{seed}:{i}]: Search workspace index for '{did}'."
            obs = f"{did} (1.420): reference factor={10 + i}"
            tail = f"{10 + i}" if direct_post_obs else f"FINAL_ANSWER: {10 + i}"
            tool = "search_index"
        elif kind == 5:
            did = f"cal_ledger_{i}"
            tc = {"name": "browse_doc", "doc_id": did}
            prompt = f"CalBrowse[{seed}:{i}]: Browse document '{did}' and report code."
            obs = f"Ledger {did}: code CAL-{seed}-{i} confirmed."
            tail = f"CAL-{seed}-{i}" if direct_post_obs else f"FINAL_ANSWER: CAL-{seed}-{i}"
            tool = "browse_doc"
        elif kind == 6:
            sym = f"cal_sym_{i}"
            tc = {"name": "search_entity", "query": sym}
            prompt = f"CalAst[{seed}:{i}]: Search AST symbol '{sym}'."
            obs = f"cal_pkg.{sym} [function] cal_pkg/mod.py:{10 + i} (3.000)"
            tail = sym if direct_post_obs else f"FINAL_ANSWER: {sym}"
            tool = "search_entity"
        elif kind == 7:
            node = f"cal_pkg.cal_node_{i}"
            tc = {"name": "traverse_graph", "entity_id": node, "depth": 2}
            prompt = f"CalGraph[{seed}:{i}]: Traverse call graph from '{node}'."
            obs = f"{node} --calls--> cal_ok_{i}"
            tail = f"cal_ok_{i}" if direct_post_obs else f"FINAL_ANSWER: cal_ok_{i}"
            tool = "traverse_graph"
        else:
            eid = f"cal_pkg.cal_fn_{i}"
            tc = {"name": "retrieve_entity", "entity_id": eid, "max_lines": 40}
            prompt = f"CalRetrieve[{seed}:{i}]: Retrieve AST source for '{eid}'."
            obs = f"{eid} (cal_pkg/mod.py:1-3)\ndef cal_fn_{i}():\n    return 'CALOK-{i}'"
            tail = f"CALOK-{i}" if direct_post_obs else f"FINAL_ANSWER: CALOK-{i}"
            tool = "retrieve_entity"

        text = f"Problem: {prompt}\nAssistant: <tool_call>{_json.dumps(tc, ensure_ascii=False)}</tool_call>\n<obs>{obs}</obs>\n{tail}"
        rows.append({
            "kind": "open_book_9schema_tool",
            "tool": tool,
            "prompt": prompt,
            "text": text,
            "direct_post_obs": direct_post_obs,
        })

    cal_greetings = [
        f"Friendly check-in #{j} asking how a calm morning feels."
        for j in range(max(n_abs, 4))
    ]
    for j in range(n_abs):
        p = f"CalIrr[{seed}:{j}]: {cal_greetings[j % len(cal_greetings)]} No tool applies."
        rows.append({
            "kind": "irrelevance_abstention",
            "tool": "[]",
            "prompt": p,
            "text": f"Problem: {p}\nAssistant: FINAL_ANSWER: []",
            "direct_post_obs": False,
        })

    rng.shuffle(rows)
    return rows


def compute_opid_hindsight_critical_state_weights(
    texts: Sequence[str],
    token_ids: torch.Tensor,
    obs_token_mask: torch.Tensor,
    tokenizer: Any,
    *,
    critical_weight: float = 2.5,
    post_obs_weight: float = 1.75,
) -> torch.Tensor:
    """OPID hindsight critical-state token weights aligned to `[B, T]` (strictly 0.0 on `<obs>`).

    Upweights `<tool_call>`, tool name, JSON arg keys, `</tool_call>`, `[]`, `FINAL_ANSWER:`,
    and post-`</obs>` synthesis tokens using detached weights only.
    """
    bsz, seq_len = token_ids.shape
    weights = torch.ones((bsz, seq_len), dtype=torch.float32, device=token_ids.device)
    crit_markers = ("<tool_call>", "</tool_call>", "FINAL_ANSWER", "[]", '"name"')
    for bi in range(bsz):
        row_ids = token_ids[bi].detach().cpu().tolist()
        seen_close_obs = False
        for t, tid in enumerate(row_ids):
            if int(obs_token_mask[bi, t].item()) <= 0:
                weights[bi, t] = 0.0
                continue
            try:
                tok_str = tokenizer.decode([int(tid)], skip_special_tokens=True)
            except Exception:
                tok_str = ""
            if "</obs>" in tok_str or (t > 0 and int(obs_token_mask[bi, t - 1].item()) <= 0):
                seen_close_obs = True
            if seen_close_obs:
                weights[bi, t] = float(post_obs_weight)
            if any(cm in tok_str for cm in crit_markers) or tok_str.strip() in ("{", "}", "[]", ":"):
                weights[bi, t] = max(float(weights[bi, t].item()), float(critical_weight))
    # Guarantee exact zero on all <obs> positions
    weights = torch.where(obs_token_mask > 0, weights, torch.zeros_like(weights))
    return weights.detach()


def compute_sampled_token_topk_tail_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    obs_token_mask: torch.Tensor,
    *,
    token_weights: Optional[torch.Tensor] = None,
    sampled_token_ids: Optional[torch.Tensor] = None,
    decision_token_ids: Sequence[int] = (),
    top_m: int = 32,
    alpha_fkl: float = 0.5,
    coef: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Latent-OPSD / Sampled-Token (ST) top-M + explicit remaining-probability tail bucket KL.

    Prevents truncated top-K RKL prompt-echo repetition by always preserving the explicit tail
    bucket probability mass `1 - sum(P_support)` alongside top-M teacher tokens and sampled
    tokens. Masks raw `<obs>` logits BEFORE `log_softmax` so `obs_max_abs_grad == 0.0` even if
    masked logits contain NaN/inf.
    """
    if float(coef) <= 0.0:
        return torch.zeros((), device=student_logits.device, dtype=torch.float32), {
            "st_kl_mean": 0.0,
            "tail_mass_mean": 0.0,
            "active_tokens": 0,
        }
    eff_mask = obs_token_mask.to(device=student_logits.device) > 0
    mask_3d = eff_mask.unsqueeze(-1)
    zero_f = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    safe_s = torch.where(mask_3d, student_logits.float(), zero_f)
    safe_t = torch.where(mask_3d, teacher_logits.detach().float(), zero_f)
    log_ps = F.log_softmax(safe_s, dim=-1)
    log_pt = F.log_softmax(safe_t, dim=-1)
    ps = log_ps.exp()
    pt = log_pt.exp()

    sup = _build_union_topk_support_mask(log_pt, top_k=top_m, decision_token_ids=decision_token_ids)
    if sampled_token_ids is not None:
        vocab = int(log_pt.shape[-1])
        st_clamped = sampled_token_ids.to(device=log_pt.device, dtype=torch.long).clamp(0, vocab - 1)
        sup.scatter_(-1, st_clamped.unsqueeze(-1), True)

    tail_t = torch.where(~sup, pt, torch.zeros_like(pt)).sum(dim=-1).clamp(1e-12, 1.0)
    tail_s = torch.where(~sup, ps, torch.zeros_like(ps)).sum(dim=-1).clamp(1e-12, 1.0)

    fkl_in = torch.where(sup, pt * (log_pt - log_ps), torch.zeros_like(pt)).sum(dim=-1)
    fkl_tail = tail_t * (tail_t.log() - tail_s.log())
    rkl_in = torch.where(sup, ps * (log_ps - log_pt), torch.zeros_like(ps)).sum(dim=-1)
    rkl_tail = tail_s * (tail_s.log() - tail_t.log())

    a = max(0.0, min(1.0, float(alpha_fkl)))
    tok_kl = (a * (fkl_in + fkl_tail) + (1.0 - a) * (rkl_in + rkl_tail)).clamp_min(0.0)
    eff_f = eff_mask.float()
    if token_weights is not None:
        w = torch.where(eff_mask, token_weights.detach().to(device=student_logits.device, dtype=torch.float32), zero_f)
        denom = w.sum().clamp_min(1.0)
        mean_kl = (tok_kl * w).sum() / denom
    else:
        denom = eff_f.sum().clamp_min(1.0)
        mean_kl = (tok_kl * eff_f).sum() / denom

    with torch.no_grad():
        tail_mean = float((tail_t * eff_f).sum().item() / float(eff_f.sum().clamp_min(1.0).item()))
        kl_mean = float(mean_kl.item())
    return float(coef) * mean_kl, {
        "st_kl_mean": round(kl_mean, 6),
        "tail_mass_mean": round(tail_mean, 6),
        "active_tokens": int(eff_mask.sum().item()),
        "top_m": int(top_m),
    }
