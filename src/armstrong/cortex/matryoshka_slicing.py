from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.ridge_compensation import (
    ClosedFormRidgeCompensator,
    ModelRidgeHealReport,
    RidgeCompensationConfig,
    _get_block_num_experts_and_topk,
    _resolve_3d_down_proj_tensor,
    _run_model_forward,
    validate_calibration_seed,
)
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor


class MatryoshkaSliceTier(str, Enum):
    """Nested elastic capacity tiers over a single packed/masked Armstrong checkpoint."""

    SLICE_FAST_9P5B = "SLICE_FAST_9P5B"
    SLICE_MID_12B = "SLICE_MID_12B"
    SLICE_FULL_22P9B = "SLICE_FULL_22P9B"

    @property
    def default_retention_fraction(self) -> float:
        return DEFAULT_TIER_RETENTION_FRACTIONS[self]

    @property
    def approx_params_b(self) -> float:
        return DEFAULT_TIER_APPROX_PARAMS_B[self]


DEFAULT_TIER_RETENTION_FRACTIONS: Dict[MatryoshkaSliceTier, float] = {
    MatryoshkaSliceTier.SLICE_FAST_9P5B: 0.50,
    MatryoshkaSliceTier.SLICE_MID_12B: 0.68,
    MatryoshkaSliceTier.SLICE_FULL_22P9B: 1.00,
}

DEFAULT_TIER_APPROX_PARAMS_B: Dict[MatryoshkaSliceTier, float] = {
    MatryoshkaSliceTier.SLICE_FAST_9P5B: 9.5,
    MatryoshkaSliceTier.SLICE_MID_12B: 12.0,
    MatryoshkaSliceTier.SLICE_FULL_22P9B: 22.89,
}


@dataclass
class MatryoshkaSliceSpec:
    """Materialized nested prefix slice specification across all MoE layers."""

    tier_key: str
    retention_fraction: float
    approx_params_b: float
    layer_active_experts: Dict[int, List[int]] = field(default_factory=dict)
    layer_deactivated_experts: Dict[int, List[int]] = field(default_factory=dict)

    @property
    def total_active_experts(self) -> int:
        return sum(len(v) for v in self.layer_active_experts.values())

    @property
    def total_deactivated_experts(self) -> int:
        return sum(len(v) for v in self.layer_deactivated_experts.values())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier_key": str(self.tier_key),
            "retention_fraction": round(float(self.retention_fraction), 6),
            "approx_params_b": round(float(self.approx_params_b), 4),
            "total_active_experts": int(self.total_active_experts),
            "total_deactivated_experts": int(self.total_deactivated_experts),
            "layer_active_experts": {str(k): [int(e) for e in v] for k, v in sorted(self.layer_active_experts.items())},
            "layer_deactivated_experts": {
                str(k): [int(e) for e in v] for k, v in sorted(self.layer_deactivated_experts.items())
            },
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "MatryoshkaSliceSpec":
        return cls(
            tier_key=str(raw["tier_key"]),
            retention_fraction=float(raw["retention_fraction"]),
            approx_params_b=float(raw["approx_params_b"]),
            layer_active_experts={int(k): [int(e) for e in v] for k, v in raw.get("layer_active_experts", {}).items()},
            layer_deactivated_experts={
                int(k): [int(e) for e in v] for k, v in raw.get("layer_deactivated_experts", {}).items()
            },
        )


@dataclass
class MatryoshkaTelemetry:
    """Zero-GEMM sentinel dispatch telemetry for Matryoshka elastic slicing."""

    total_tokens: int = 0
    total_possible_expert_evals: int = 0
    total_active_expert_evals: int = 0
    skipped_expert_evals: int = 0
    per_tier_calls: Dict[str, int] = field(default_factory=dict)
    per_layer_skipped_evals: Dict[int, int] = field(default_factory=dict)

    @property
    def compute_savings_ratio(self) -> float:
        if self.total_possible_expert_evals <= 0:
            return 0.0
        return float(self.skipped_expert_evals) / float(self.total_possible_expert_evals)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_tokens": int(self.total_tokens),
            "total_possible_expert_evals": int(self.total_possible_expert_evals),
            "total_active_expert_evals": int(self.total_active_expert_evals),
            "skipped_expert_evals": int(self.skipped_expert_evals),
            "compute_savings_ratio": round(self.compute_savings_ratio, 6),
            "per_tier_calls": {str(k): int(v) for k, v in sorted(self.per_tier_calls.items())},
            "per_layer_skipped_evals": {str(k): int(v) for k, v in sorted(self.per_layer_skipped_evals.items())},
        }


@torch.no_grad()
def _eval_active_expert_outputs(
    mlp: nn.Module,
    x_flat: torch.Tensor,
    active_ids: Sequence[int],
) -> torch.Tensor:
    """Evaluates routed expert outputs `f_j(x)` (`[M, N, H]`) for ModuleList & 3D fused experts."""
    experts = mlp.experts
    n_tok, h_dim = int(x_flat.shape[0]), int(x_flat.shape[1])
    if not active_ids or n_tok == 0:
        return torch.zeros((len(active_ids), n_tok, h_dim), device=x_flat.device, dtype=torch.float32)

    if isinstance(experts, nn.ModuleList):
        outs: List[torch.Tensor] = []
        for e_id in active_ids:
            exp = experts[e_id]
            w_ref = exp.down_proj.weight
            x_in = x_flat.to(device=w_ref.device, dtype=w_ref.dtype if w_ref.is_floating_point() else x_flat.dtype)
            outs.append(exp(x_in).float())
        return torch.stack(outs, dim=0)

    gu_attr = getattr(experts, "gate_up_proj")
    gu_proj = gu_attr.weight if isinstance(gu_attr, nn.Module) else gu_attr
    d_proj, d_trans = _resolve_3d_down_proj_tensor(experts)
    act_fn = getattr(experts, "act_fn", F.silu)
    idx_t = torch.tensor(list(active_ids), device=gu_proj.device, dtype=torch.long)
    x_in = x_flat.to(device=gu_proj.device, dtype=gu_proj.dtype if gu_proj.is_floating_point() else x_flat.dtype)

    gu_w = gu_proj.index_select(0, idx_t)
    if int(gu_w.shape[2]) == h_dim:
        gu_out = torch.einsum("nh,mih->mni", x_in, gu_w)
    else:
        gu_out = torch.einsum("nh,mhi->mni", x_in, gu_w)
    g_p, u_p = gu_out.chunk(2, dim=-1)
    phi = act_fn(g_p) * u_p

    d_w = d_proj.index_select(0, idx_t).to(device=phi.device, dtype=phi.dtype)
    if d_trans:
        f_all = torch.einsum("mni,mih->mnh", phi, d_w)
    else:
        f_all = torch.einsum("mni,mhi->mnh", phi, d_w)
    return f_all.float()


@torch.no_grad()
def compute_razor_consensus_salience(
    substrate: CorticalSubstrate,
    calibration_input_ids: Union[torch.Tensor, Sequence[torch.Tensor]],
    *,
    laminar_mask: Optional[BrodmannLaminarMask] = None,
    calibration_seed: int = 1969,
    max_calibration_tokens: Optional[int] = 128,
    eps: float = 1e-6,
) -> Dict[int, List[float]]:
    """
    RAZOR Consensus-Residual Expert Salience (`arXiv:2609.30465v4`, §2.1 Eq. 2).

    For each MoE layer `l` on calibration hidden states `X` (strictly rejecting eval
    seeds `>= 2027`), computes every routed expert's output `f_j(x)`, routing-weighted
    consensus `c(x) = sum_j p_j(x) f_j(x)`, residual uniqueness `r_j(x) = f_j(x) - c(x)`,
    and redundancy-penalized salience:
        razor_score_{l,j} = E_x[ p_{l,j}(x) * ||r_{l,j}(x)||_2 ] / (mean_cosine_redundancy_{l,j} + eps)
    """
    eff_seed = validate_calibration_seed(calibration_seed)
    if isinstance(calibration_input_ids, torch.Tensor):
        batches = [calibration_input_ids if calibration_input_ids.ndim >= 2 else calibration_input_ids.unsqueeze(0)]
    else:
        batches = [t if t.ndim >= 2 else t.unsqueeze(0) for t in calibration_input_ids]
    if not batches:
        raise ValueError("calibration_input_ids must contain at least one batch.")

    blocks = substrate.discover_moe_blocks()
    captured: Dict[int, List[torch.Tensor]] = {l_idx: [] for l_idx, _, _ in blocks}
    pre_handles: List[torch.utils.hooks.RemovableHandle] = []

    for l_idx, mlp, _ in blocks:
        def _make_pre(lid: int):
            def _pre(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
                h = inputs[0]
                captured[lid].append(h.detach().reshape(-1, h.shape[-1]))
            return _pre
        pre_handles.append(mlp.register_forward_pre_hook(_make_pre(l_idx)))

    first_p = next(substrate.model.parameters(), None)
    dev = first_p.device if first_p is not None else torch.device("cpu")
    try:
        for batch in batches:
            _run_model_forward(substrate.model, batch.to(device=dev))
    finally:
        for h in pre_handles:
            h.remove()

    gen = torch.Generator().manual_seed(eff_seed)
    salience_by_layer: Dict[int, List[float]] = {}

    for l_idx, mlp, gate in blocks:
        num_e, top_k = _get_block_num_experts_and_topk(mlp, gate)
        scores = [0.0] * num_e
        chunks = captured.get(l_idx, [])
        if not chunks or num_e <= 0:
            salience_by_layer[int(l_idx)] = scores
            continue

        x_flat = torch.cat(chunks, dim=0)
        if max_calibration_tokens is not None and int(x_flat.shape[0]) > int(max_calibration_tokens):
            perm = torch.randperm(int(x_flat.shape[0]), generator=gen)[: int(max_calibration_tokens)]
            x_flat = x_flat[perm.to(device=x_flat.device)]

        if laminar_mask is not None and l_idx in laminar_mask.layers:
            active_ids = sorted({int(e) for e in laminar_mask.layers[l_idx].active_experts if 0 <= int(e) < num_e})
        else:
            active_ids = list(range(num_e))
        if not active_ids:
            salience_by_layer[int(l_idx)] = scores
            continue

        gate_w = getattr(gate, "weight", None)
        if isinstance(gate_w, torch.Tensor):
            gate_b = getattr(gate, "bias", None)
            x_gate = x_flat.to(
                device=gate_w.device,
                dtype=gate_w.dtype if gate_w.is_floating_point() else x_flat.dtype,
            )
            raw_logits = F.linear(x_gate, gate_w, gate_b).detach().reshape(int(x_flat.shape[0]), -1).float()
        else:
            gate_p = next(gate.parameters(), None)
            x_gate = x_flat.to(
                device=gate_p.device if gate_p is not None else x_flat.device,
                dtype=gate_p.dtype if (gate_p is not None and gate_p.is_floating_point()) else x_flat.dtype,
            )
            g_out = gate(x_gate)
            raw_logits = g_out[0] if isinstance(g_out, tuple) else g_out
            raw_logits = raw_logits.detach().reshape(int(x_flat.shape[0]), -1).float()

        act_idx = torch.tensor(active_ids, device=raw_logits.device, dtype=torch.long)
        act_logits = raw_logits.index_select(-1, act_idx)  # [N, M]
        full_probs = F.softmax(act_logits, dim=-1)
        k_eff = min(int(top_k), len(active_ids))
        top_w, top_pos = torch.topk(full_probs, k=k_eff, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p_act = torch.zeros_like(full_probs)
        p_act.scatter_(-1, top_pos, top_w)

        f_all = _eval_active_expert_outputs(mlp, x_flat, active_ids)  # [M, N, H]
        p_act = p_act.to(device=f_all.device, dtype=torch.float32)

        consensus = torch.einsum("nm,mnh->nh", p_act, f_all)  # [N, H]
        residuals = f_all - consensus.unsqueeze(0)  # [M, N, H]
        res_norms = torch.linalg.vector_norm(residuals, ord=2, dim=-1)  # [M, N]
        expected_weighted_res = (p_act.T * res_norms).mean(dim=-1)  # [M]

        n_tok = max(int(f_all.shape[1]), 1)
        f_unit = F.normalize(f_all, p=2, dim=-1, eps=1e-12)
        cos_mat = (torch.einsum("mnh,knh->mk", f_unit, f_unit) / float(n_tok)).clamp_min(0.0)
        mean_cos_red = cos_mat.mean(dim=-1)  # [M], bounded in [1/M, 1.0]
        razor_vals = expected_weighted_res / (mean_cos_red + float(eps))
        razor_vals = torch.nan_to_num(razor_vals, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)

        for pos, e_id in enumerate(active_ids):
            scores[e_id] = float(razor_vals[pos].item())
        salience_by_layer[int(l_idx)] = scores

    return salience_by_layer


def build_nested_order(
    laminar_mask: BrodmannLaminarMask,
    lobe_map: Optional[Dict[int, Dict[str, Sequence[int]]]] = None,
    salience_override: Optional[Dict[int, Sequence[float]]] = None,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """
    Constructs a lobe-balanced nested Matryoshka expert ordering per layer:
      - Tier 0 (innermost, never sliced out): locked `super_experts` + `outlier_experts`.
      - Tier 1..K: if `lobe_map` (`Dict[layer_idx, Dict[lobe_name, List[expert_id]]]`) is provided,
        interleaves `(intra_column_rank = 0, 1, ...)` round-robin across functional lobes so every
        prefix `S_9.5B ⊂ S_12B ⊂ S_22.89B` preserves balanced lobe coverage; otherwise orders by
        descending `salience_override` (if given, e.g. RAZOR) or `chap_scores`.

    Returns `(nested_order_per_layer, locked_tier0_per_layer)`.
    """
    nested_order: Dict[int, List[int]] = {}
    locked_order: Dict[int, List[int]] = {}

    for l_idx, spec in sorted(laminar_mask.layers.items()):
        active_set = {int(e) for e in spec.active_experts}
        scores = (
            salience_override[l_idx]
            if (salience_override is not None and l_idx in salience_override)
            else spec.chap_scores
        )

        def _score(e_id: int) -> float:
            return float(scores[e_id]) if 0 <= e_id < len(scores) else 0.0

        super_ids = sorted({int(e) for e in spec.super_experts if int(e) in active_set}, key=lambda e: (-_score(e), e))
        super_set = set(super_ids)
        outlier_ids = sorted(
            {int(e) for e in spec.outlier_experts if int(e) in active_set and int(e) not in super_set},
            key=lambda e: (-_score(e), e),
        )
        tier0 = super_ids + outlier_ids
        locked_set = set(tier0)
        remaining = active_set - locked_set

        ordered_rem: List[int] = []
        seen: set[int] = set(locked_set)

        layer_lobes = lobe_map.get(l_idx) if lobe_map is not None else None
        if layer_lobes:
            columns: List[List[int]] = []
            for lobe_name in sorted(layer_lobes.keys()):
                col = sorted(
                    {int(e) for e in layer_lobes[lobe_name] if int(e) in remaining},
                    key=lambda e: (-_score(e), e),
                )
                if col:
                    columns.append(col)

            max_depth = max((len(c) for c in columns), default=0)
            for rank in range(max_depth):
                for col in columns:
                    if rank < len(col):
                        cand = col[rank]
                        if cand not in seen:
                            ordered_rem.append(cand)
                            seen.add(cand)

            leftover = sorted(remaining - seen, key=lambda e: (-_score(e), e))
            ordered_rem.extend(leftover)
        else:
            ordered_rem = sorted(remaining, key=lambda e: (-_score(e), e))

        nested_order[int(l_idx)] = tier0 + ordered_rem
        locked_order[int(l_idx)] = tier0

    return nested_order, locked_order


def _approx_params_for_fraction(fraction: float) -> float:
    f = min(max(float(fraction), 0.0), 1.0)
    # Piecewise linear interpolation across canonical Armstrong Qwen3.6-35B-A3B milestones
    if f <= 0.50:
        return round(4.0 + (9.5 - 4.0) * (f / 0.50), 3)
    if f <= 0.68:
        return round(9.5 + (12.0 - 9.5) * ((f - 0.50) / 0.18), 3)
    return round(12.0 + (22.89 - 12.0) * ((f - 0.68) / 0.32), 3)


class MatryoshkaSliceRuntime:
    """
    Elastic Matryoshka Rank-Ordered Expert Slicing Runtime (`~9.5B ⊂ ~12B ⊂ 22.89B`).

    Features:
      1. Lobe-balanced nested prefix ordering preserving `SUPER` & `outlier` experts in Tier 0
         and enforcing `active_count_l >= min(total_active_l, max(top_k, min_experts_per_layer))`.
      2. `< 1 ms` zero-reload tier switching (`set_slice`) flipping a precomputed mask index
         pointer with zero weight copies or disk reloads.
      3. Pre-mask `AccGhostMonitor` invariant: raw unmasked router logits are delivered to ACC
         before `-inf` suffix masking, REAP surviving log-mass renormalization, and Zero-GEMM
         sentinel dispatch (`expert_id = num_experts, weight = 0.0`).
      4. Optional precomputed per-slice closed-form ridge compensation on `shared_expert.down_proj`
         with bit-exact restoration on `SLICE_FULL_22P9B` and `detach()`.
    """

    def __init__(
        self,
        laminar_mask: BrodmannLaminarMask,
        *,
        lobe_map: Optional[Dict[int, Dict[str, Sequence[int]]]] = None,
        top_k: int = 8,
        min_experts_per_layer: int = 8,
        tier_fractions: Optional[Dict[MatryoshkaSliceTier, float]] = None,
        use_sentinel_dispatch: bool = True,
        initial_tier: MatryoshkaSliceTier = MatryoshkaSliceTier.SLICE_FULL_22P9B,
        nested_order_override: Optional[Dict[int, List[int]]] = None,
        locked_order_override: Optional[Dict[int, List[int]]] = None,
        salience_override: Optional[Dict[int, Sequence[float]]] = None,
    ) -> None:
        self.laminar_mask = laminar_mask
        self.lobe_map: Optional[Dict[int, Dict[str, List[int]]]] = (
            {
                int(l_idx): {str(b): [int(e) for e in ids] for b, ids in lobes.items()}
                for l_idx, lobes in lobe_map.items()
            }
            if lobe_map is not None
            else None
        )
        self.top_k = max(1, int(top_k))
        self.min_experts_per_layer = max(1, int(min_experts_per_layer))
        self.use_sentinel_dispatch = bool(use_sentinel_dispatch)

        self.tier_fractions: Dict[MatryoshkaSliceTier, float] = dict(DEFAULT_TIER_RETENTION_FRACTIONS)
        if tier_fractions is not None:
            for k, v in tier_fractions.items():
                tier_enum = k if isinstance(k, MatryoshkaSliceTier) else MatryoshkaSliceTier(str(k))
                self.tier_fractions[tier_enum] = float(v)

        self.salience_override: Optional[Dict[int, List[float]]] = (
            {int(k): [float(x) for x in v] for k, v in salience_override.items()}
            if salience_override is not None
            else None
        )
        if nested_order_override is not None:
            self.nested_order = {int(k): [int(e) for e in v] for k, v in nested_order_override.items()}
            if locked_order_override is not None:
                self.locked_experts = {int(k): [int(e) for e in v] for k, v in locked_order_override.items()}
            else:
                _, self.locked_experts = build_nested_order(
                    laminar_mask, self.lobe_map, salience_override=self.salience_override
                )
        else:
            self.nested_order, self.locked_experts = build_nested_order(
                laminar_mask, self.lobe_map, salience_override=self.salience_override
            )

        self._slice_specs: Dict[str, MatryoshkaSliceSpec] = {}
        self._bool_masks_cpu: Dict[str, Dict[int, torch.Tensor]] = {}
        self._additive_masks_cpu: Dict[str, Dict[int, torch.Tensor]] = {}
        self._device_mask_cache: Dict[Tuple[str, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

        # Precompute canonical tiers (`SLICE_FAST_9P5B`, `SLICE_MID_12B`, `SLICE_FULL_22P9B`)
        for tier in (
            MatryoshkaSliceTier.SLICE_FAST_9P5B,
            MatryoshkaSliceTier.SLICE_MID_12B,
            MatryoshkaSliceTier.SLICE_FULL_22P9B,
        ):
            self._register_tier_masks(
                tier_key=tier.value,
                retention_fraction=self.tier_fractions[tier],
                approx_params_b=tier.approx_params_b,
            )

        self._active_tier_key: str = initial_tier.value
        self.telemetry = MatryoshkaTelemetry()
        self.latest_sentinel_decisions: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        # Attachment & optional ridge delta state
        self._substrate: Optional[CorticalSubstrate] = None
        self._acc_monitor: Optional[AccGhostMonitor] = None
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._patched_mlp_forwards: List[Tuple[nn.Module, Callable[..., Any]]] = []
        self._patched_ep_flags: List[Tuple[nn.Module, bool]] = []
        self._ridge_deltas: Dict[str, Dict[int, torch.Tensor]] = {}
        self._base_shared_down: Dict[int, torch.Tensor] = {}
        self._applied_ridge_tier: Optional[str] = None

    @staticmethod
    def build_nested_order(
        laminar_mask: BrodmannLaminarMask,
        lobe_map: Optional[Dict[int, Dict[str, Sequence[int]]]] = None,
        salience_override: Optional[Dict[int, Sequence[float]]] = None,
    ) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
        return build_nested_order(laminar_mask, lobe_map=lobe_map, salience_override=salience_override)

    @classmethod
    def from_substrate_razor(
        cls,
        substrate: CorticalSubstrate,
        laminar_mask: BrodmannLaminarMask,
        calibration_input_ids: Union[torch.Tensor, Sequence[torch.Tensor]],
        *,
        lobe_map: Optional[Dict[int, Dict[str, Sequence[int]]]] = None,
        top_k: int = 8,
        min_experts_per_layer: int = 8,
        tier_fractions: Optional[Dict[MatryoshkaSliceTier, float]] = None,
        use_sentinel_dispatch: bool = True,
        initial_tier: MatryoshkaSliceTier = MatryoshkaSliceTier.SLICE_FULL_22P9B,
        calibration_seed: int = 1969,
        max_calibration_tokens: Optional[int] = 128,
        eps: float = 1e-6,
    ) -> "MatryoshkaSliceRuntime":
        """Builds a RAZOR consensus-residual ordered `MatryoshkaSliceRuntime` from calibration data."""
        razor_salience = compute_razor_consensus_salience(
            substrate=substrate,
            calibration_input_ids=calibration_input_ids,
            laminar_mask=laminar_mask,
            calibration_seed=calibration_seed,
            max_calibration_tokens=max_calibration_tokens,
            eps=eps,
        )
        return cls(
            laminar_mask=laminar_mask,
            lobe_map=lobe_map,
            top_k=top_k,
            min_experts_per_layer=min_experts_per_layer,
            tier_fractions=tier_fractions,
            use_sentinel_dispatch=use_sentinel_dispatch,
            initial_tier=initial_tier,
            salience_override=razor_salience,
        )

    @property
    def active_tier_key(self) -> str:
        return self._active_tier_key

    @property
    def active_spec(self) -> MatryoshkaSliceSpec:
        return self._slice_specs[self._active_tier_key]

    def get_slice_spec(self, tier_or_key: Union[MatryoshkaSliceTier, str]) -> MatryoshkaSliceSpec:
        key = tier_or_key.value if isinstance(tier_or_key, MatryoshkaSliceTier) else str(tier_or_key)
        if key not in self._slice_specs:
            raise KeyError(f"Unknown Matryoshka slice tier: {key!r}")
        return self._slice_specs[key]

    def get_active_experts_map(
        self, tier_or_key: Optional[Union[MatryoshkaSliceTier, str]] = None
    ) -> Dict[int, List[int]]:
        spec = self.active_spec if tier_or_key is None else self.get_slice_spec(tier_or_key)
        return {l_idx: list(ids) for l_idx, ids in spec.layer_active_experts.items()}

    def _register_tier_masks(
        self,
        tier_key: str,
        retention_fraction: float,
        approx_params_b: float,
    ) -> MatryoshkaSliceSpec:
        if not (0.0 < retention_fraction <= 1.0):
            raise ValueError(f"retention_fraction must be in (0, 1], got {retention_fraction}.")

        num_e = int(self.laminar_mask.num_experts_per_layer)
        layer_active: Dict[int, List[int]] = {}
        layer_deact: Dict[int, List[int]] = {}
        bool_map: Dict[int, torch.Tensor] = {}
        add_map: Dict[int, torch.Tensor] = {}

        for l_idx, ordered in sorted(self.nested_order.items()):
            total_active_l = len(ordered)
            locked_count = len(self.locked_experts.get(l_idx, []))
            min_floor = min(total_active_l, max(self.top_k, self.min_experts_per_layer, locked_count))
            target_count = int(math.ceil(float(retention_fraction) * total_active_l))
            active_count_l = max(min_floor, min(total_active_l, target_count))

            active_ids = ordered[:active_count_l]
            deact_ids = ordered[active_count_l:]
            layer_active[l_idx] = active_ids
            layer_deact[l_idx] = deact_ids

            b_mask = torch.zeros((num_e,), dtype=torch.bool)
            a_mask = torch.full((num_e,), float("-inf"), dtype=torch.float32)
            valid_active = [e for e in active_ids if 0 <= e < num_e]
            if valid_active:
                b_mask[valid_active] = True
                a_mask[valid_active] = 0.0
            bool_map[l_idx] = b_mask
            add_map[l_idx] = a_mask

        spec = MatryoshkaSliceSpec(
            tier_key=tier_key,
            retention_fraction=float(retention_fraction),
            approx_params_b=float(approx_params_b),
            layer_active_experts=layer_active,
            layer_deactivated_experts=layer_deact,
        )
        self._slice_specs[tier_key] = spec
        self._bool_masks_cpu[tier_key] = bool_map
        self._additive_masks_cpu[tier_key] = add_map
        return spec

    def _get_device_masks(self, tier_key: str, layer_idx: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_key = (tier_key, layer_idx, str(device))
        cached = self._device_mask_cache.get(cache_key)
        if cached is not None:
            return cached
        b_cpu = self._bool_masks_cpu[tier_key][layer_idx]
        a_cpu = self._additive_masks_cpu[tier_key][layer_idx]
        pair = (b_cpu.to(device=device), a_cpu.to(device=device))
        self._device_mask_cache[cache_key] = pair
        return pair

    @torch.no_grad()
    def _sync_ridge_compensation_weights(self) -> None:
        """Applies or cleanly restores precomputed per-slice shared-expert ridge deltas."""
        if self._substrate is None:
            return
        target_tier = self._active_tier_key
        has_target_delta = target_tier in self._ridge_deltas and bool(self._ridge_deltas[target_tier])
        if self._applied_ridge_tier is None and not has_target_delta:
            return
        if self._applied_ridge_tier == target_tier:
            return

        blocks = {l_idx: mlp for l_idx, mlp, _ in self._substrate.discover_moe_blocks()}
        # Restore previously modified layers bit-identically first
        if self._applied_ridge_tier is not None:
            prev_layers = self._ridge_deltas.get(self._applied_ridge_tier, {})
            for l_idx in prev_layers:
                if l_idx in self._base_shared_down and l_idx in blocks:
                    w = blocks[l_idx].shared_expert.down_proj.weight
                    w.data.copy_(self._base_shared_down[l_idx].to(device=w.device, dtype=w.dtype))
            self._applied_ridge_tier = None

        if has_target_delta:
            deltas = self._ridge_deltas[target_tier]
            for l_idx, delta_w in deltas.items():
                if l_idx not in blocks or not hasattr(blocks[l_idx], "shared_expert"):
                    continue
                w = blocks[l_idx].shared_expert.down_proj.weight
                if l_idx not in self._base_shared_down:
                    self._base_shared_down[l_idx] = w.detach().cpu().clone()
                base = self._base_shared_down[l_idx].to(device=w.device, dtype=torch.float32)
                updated = base + delta_w.to(device=w.device, dtype=torch.float32)
                w.data.copy_(updated.to(device=w.device, dtype=w.dtype))
            self._applied_ridge_tier = target_tier

    def set_slice(self, tier_or_fraction: Union[MatryoshkaSliceTier, str, float]) -> MatryoshkaSliceSpec:
        """
        Switches active Matryoshka slice tier in `< 1 ms` by flipping the precomputed
        mask index pointer (zero weight copies, zero disk reloads).
        """
        if isinstance(tier_or_fraction, MatryoshkaSliceTier):
            key = tier_or_fraction.value
        elif isinstance(tier_or_fraction, str):
            key = tier_or_fraction
            if key not in self._slice_specs:
                raise KeyError(f"Unknown Matryoshka slice tier: {key!r}")
        elif isinstance(tier_or_fraction, (int, float)) and not isinstance(tier_or_fraction, bool):
            frac = float(tier_or_fraction)
            if not (0.0 < frac <= 1.0):
                raise ValueError(f"Slice fraction must be in (0, 1], got {frac}.")
            key = f"SLICE_CUSTOM_{frac:.6f}" if frac < 1e-3 else f"SLICE_CUSTOM_{round(frac, 4):.4f}"
            if key not in self._slice_specs:
                self._register_tier_masks(
                    tier_key=key,
                    retention_fraction=frac,
                    approx_params_b=_approx_params_for_fraction(frac),
                )
        else:
            raise TypeError(f"Unsupported slice selector: {type(tier_or_fraction).__name__}")

        self._active_tier_key = key
        self._sync_ridge_compensation_weights()
        return self._slice_specs[key]

    def register_slice_ridge_compensation(
        self,
        tier: Union[MatryoshkaSliceTier, str],
        shared_down_deltas: Dict[int, torch.Tensor],
    ) -> None:
        """Registers precomputed per-layer `shared_expert.down_proj` ridge compensation deltas."""
        key = tier.value if isinstance(tier, MatryoshkaSliceTier) else str(tier)
        self._ridge_deltas[key] = {int(l_idx): dw.detach().cpu().clone() for l_idx, dw in shared_down_deltas.items()}
        if self._substrate is not None and self._active_tier_key == key:
            self._applied_ridge_tier = None
            self._sync_ridge_compensation_weights()

    def calibrate_slice_ridge(
        self,
        substrate: CorticalSubstrate,
        calibration_input_ids: Union[torch.Tensor, Sequence[torch.Tensor]],
        *,
        tiers: Sequence[MatryoshkaSliceTier] = (
            MatryoshkaSliceTier.SLICE_FAST_9P5B,
            MatryoshkaSliceTier.SLICE_MID_12B,
        ),
        ridge_cfg: Optional[RidgeCompensationConfig] = None,
    ) -> Dict[str, ModelRidgeHealReport]:
        """
        Computes and registers lightweight closed-form `shared_expert.down_proj` ridge
        compensation offsets for each requested sub-slice against `SLICE_FULL_22P9B`.
        Leaves substrate weights untouched (restored bit-identically).
        """
        cfg = ridge_cfg if ridge_cfg is not None else RidgeCompensationConfig(target_mode="shared_expert")
        if cfg.target_mode != "shared_expert":
            cfg = RidgeCompensationConfig(
                target_mode="shared_expert",
                ridge_lambda=cfg.ridge_lambda,
                trust_region_ratio=cfg.trust_region_ratio,
                dead_channel_eps=cfg.dead_channel_eps,
                calibration_seed=cfg.calibration_seed,
                sequential_layerwise=cfg.sequential_layerwise,
                logit_kl_tolerance=cfg.logit_kl_tolerance,
                mtp_kl_tolerance=cfg.mtp_kl_tolerance,
                step_sizes=cfg.step_sizes,
            )
        comp = ClosedFormRidgeCompensator(cfg)
        full_active = self.get_active_experts_map(MatryoshkaSliceTier.SLICE_FULL_22P9B)
        reports: Dict[str, ModelRidgeHealReport] = {}

        for tier in tiers:
            target_active = self.get_active_experts_map(tier)
            report, deltas = comp.compute_shared_expert_deltas_non_destructive(
                substrate,
                reference_mask_or_fn=full_active,
                target_mask_or_fn=target_active,
                calibration_input_ids=calibration_input_ids,
            )
            self.register_slice_ridge_compensation(tier, deltas)
            reports[tier.value] = report
        return reports

    def reset_telemetry(self) -> None:
        self.telemetry = MatryoshkaTelemetry()
        self.latest_sentinel_decisions.clear()

    def _compute_masked_routing(
        self,
        layer_idx: int,
        raw_logits: torch.Tensor,
        top_k: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Applies active slice masking + REAP log-mass renormalization and optional Zero-GEMM
        sentinel rewriting (`expert_id = num_experts, weight = 0.0`) on deactivated suffix slots.
        Returns `(renorm_logits, routing_weights, selected_experts)`.
        """
        logits_2d = raw_logits.reshape(-1, raw_logits.shape[-1])
        num_tokens, num_e = int(logits_2d.shape[0]), int(logits_2d.shape[1])
        device = logits_2d.device
        tier_key = self._active_tier_key
        k_eff = min(int(top_k), num_e)

        if layer_idx not in self._bool_masks_cpu[tier_key]:
            probs = F.softmax(logits_2d.float(), dim=-1)
            top_w, top_i = torch.topk(probs, k=k_eff, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            return logits_2d, top_w, top_i

        active_bool, active_add = self._get_device_masks(tier_key, layer_idx, device)
        if int(active_bool.shape[0]) > num_e:
            active_bool = active_bool[:num_e]
            active_add = active_add[:num_e]
        elif int(active_bool.shape[0]) < num_e:
            pad_len = num_e - int(active_bool.shape[0])
            active_bool = torch.cat([active_bool, torch.zeros((pad_len,), device=device, dtype=torch.bool)], dim=0)
            active_add = torch.cat([active_add, torch.full((pad_len,), float("-inf"), device=device, dtype=torch.float32)], dim=0)

        f_logits = torch.nan_to_num(logits_2d.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        if not bool(active_bool.any().item()):
            active_bool = torch.ones((num_e,), device=device, dtype=torch.bool)
            active_add = torch.zeros((num_e,), device=device, dtype=torch.float32)

        full_lp = F.log_softmax(f_logits, dim=-1)
        masked_lp = full_lp + active_add.unsqueeze(0)
        surviving_log_z = torch.logsumexp(masked_lp, dim=-1, keepdim=True)
        renorm_logits = masked_lp - surviving_log_z

        if not self.use_sentinel_dispatch:
            probs = F.softmax(renorm_logits, dim=-1)
            top_w, top_i = torch.topk(probs, k=k_eff, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            possible = num_tokens * k_eff
            self.telemetry.total_tokens += num_tokens
            self.telemetry.total_possible_expert_evals += possible
            self.telemetry.total_active_expert_evals += possible
            self.telemetry.per_tier_calls[tier_key] = self.telemetry.per_tier_calls.get(tier_key, 0) + 1
            return renorm_logits, top_w, top_i

        # Zero-GEMM Sentinel Dispatch: evaluate full-tier top-k routing, replace deactivated suffix
        # slots with sentinel `expert_id = num_experts, weight = 0.0`, and renormalize surviving mass.
        _, full_add = self._get_device_masks(MatryoshkaSliceTier.SLICE_FULL_22P9B.value, layer_idx, device)
        if int(full_add.shape[0]) > num_e:
            full_add = full_add[:num_e]
        elif int(full_add.shape[0]) < num_e:
            pad_len = num_e - int(full_add.shape[0])
            full_add = torch.cat([full_add, torch.full((pad_len,), float("-inf"), device=device, dtype=torch.float32)], dim=0)
        if bool(torch.isneginf(full_add).all().item()):
            full_add = torch.zeros((num_e,), device=device, dtype=torch.float32)
        full_tier_logits = f_logits + full_add.unsqueeze(0)
        full_probs = F.softmax(full_tier_logits, dim=-1)
        raw_w, raw_idx = torch.topk(full_probs, k=k_eff, dim=-1)

        in_slice = active_bool[raw_idx]  # [T, k_eff]
        # Guarantee every token retains at least 1 active expert (rescue from renorm_logits if needed)
        none_active = ~in_slice.any(dim=-1)
        if bool(none_active.any().item()):
            rescue_ids = torch.argmax(renorm_logits[none_active], dim=-1)
            raw_idx = raw_idx.clone()
            raw_w = raw_w.clone()
            in_slice = in_slice.clone()
            raw_idx[none_active, 0] = rescue_ids
            raw_w[none_active, 0] = 1.0
            in_slice[none_active, 0] = True

        kept_w = torch.where(in_slice, raw_w, torch.zeros_like(raw_w))
        denom = kept_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        renorm_w = torch.where(in_slice, kept_w / denom, torch.zeros_like(kept_w))
        sentinel = torch.full_like(raw_idx, num_e)
        selected_experts = torch.where(in_slice, raw_idx, sentinel)

        possible = num_tokens * k_eff
        active_evals = int(in_slice.sum().item())
        skipped = possible - active_evals
        self.telemetry.total_tokens += num_tokens
        self.telemetry.total_possible_expert_evals += possible
        self.telemetry.total_active_expert_evals += active_evals
        self.telemetry.skipped_expert_evals += skipped
        self.telemetry.per_tier_calls[tier_key] = self.telemetry.per_tier_calls.get(tier_key, 0) + 1
        self.telemetry.per_layer_skipped_evals[layer_idx] = (
            self.telemetry.per_layer_skipped_evals.get(layer_idx, 0) + skipped
        )

        return renorm_logits, renorm_w, selected_experts

    def make_router_interceptor(
        self,
        acc_monitor: Optional[AccGhostMonitor] = None,
    ) -> Callable[[int, torch.Tensor], torch.Tensor]:
        """Returns a pure logit-masking interceptor (AccGhostMonitor pre-mask + REAP renorm)."""
        monitor = acc_monitor if acc_monitor is not None else self._acc_monitor

        def _intercept(layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
            if monitor is not None:
                monitor.observe_layer_logits(layer_idx, router_logits)
            renorm_logits, _, _ = self._compute_masked_routing(layer_idx, router_logits, self.top_k)
            return renorm_logits.to(dtype=router_logits.dtype)

        return _intercept

    def attach(
        self,
        substrate: CorticalSubstrate,
        acc_monitor: Optional[AccGhostMonitor] = None,
    ) -> None:
        """
        Attaches Matryoshka elastic slicing + Zero-GEMM sentinel dispatch hooks to `substrate`.
        Delivers raw pre-mask router logits to `acc_monitor` BEFORE applying `-inf` masking
        or sentinel substitution.
        """
        self.detach()
        self._substrate = substrate
        self._acc_monitor = acc_monitor

        blocks = substrate.discover_moe_blocks()
        for l_idx, mlp, gate in blocks:
            layer_top_k = int(
                getattr(gate, "top_k", getattr(mlp, "top_k", getattr(mlp, "num_experts_per_tok", self.top_k)))
            )

            def _make_gate_hook(layer_id: int, k_val: int):
                def _hook(_mod: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> Any:
                    if isinstance(output, tuple) and len(output) == 3 and isinstance(output[0], torch.Tensor):
                        raw_logits = output[0]
                        substrate.latest_router_logits[layer_id] = raw_logits.detach()
                        if self._acc_monitor is not None:
                            self._acc_monitor.observe_layer_logits(layer_id, raw_logits)
                        renorm_logits, renorm_w, sel_idx = self._compute_masked_routing(layer_id, raw_logits, k_val)
                        self.latest_sentinel_decisions[layer_id] = (sel_idx, renorm_w)
                        return (
                            renorm_logits.to(dtype=raw_logits.dtype),
                            renorm_w.to(dtype=raw_logits.dtype),
                            sel_idx,
                        )

                    if isinstance(output, torch.Tensor):
                        raw_logits = output
                        substrate.latest_router_logits[layer_id] = raw_logits.detach()
                        if self._acc_monitor is not None:
                            self._acc_monitor.observe_layer_logits(layer_id, raw_logits)
                        renorm_logits, renorm_w, sel_idx = self._compute_masked_routing(layer_id, raw_logits, k_val)
                        self.latest_sentinel_decisions[layer_id] = (sel_idx, renorm_w)
                        return renorm_logits.to(dtype=raw_logits.dtype)
                    return output

                return _hook

            self._handles.append(gate.register_forward_hook(_make_gate_hook(l_idx, layer_top_k)))

            experts = getattr(mlp, "experts", None)
            if (
                self.use_sentinel_dispatch
                and experts is not None
                and not isinstance(experts, nn.ModuleList)
                and hasattr(experts, "_is_expert_parallel")
            ):
                orig_ep = bool(getattr(experts, "_is_expert_parallel", False))
                self._patched_ep_flags.append((experts, orig_ep))
                setattr(experts, "_is_expert_parallel", True)

            if (
                self.use_sentinel_dispatch
                and isinstance(experts, nn.ModuleList)
                and hasattr(mlp, "shared_expert")
                and hasattr(mlp, "shared_expert_gate")
            ):
                orig_forward = mlp.forward
                self._patched_mlp_forwards.append((mlp, orig_forward))

                def _make_sentinel_mlp_forward(layer_id: int, moe_mod: nn.Module):
                    def _matryoshka_mlp_forward(hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                        orig_shape = hidden_states.shape
                        flat = hidden_states.reshape(-1, orig_shape[-1])
                        router_logits = moe_mod.gate(flat)  # Triggers Matryoshka gate hook
                        dec = self.latest_sentinel_decisions.get(layer_id)
                        num_e = len(moe_mod.experts)
                        if dec is not None and int(dec[0].shape[0]) == int(flat.shape[0]):
                            top_indices, top_weights = dec[0], dec[1].to(dtype=flat.dtype)
                        else:
                            probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
                            k_eff = min(int(getattr(moe_mod, "top_k", self.top_k)), num_e)
                            top_weights, top_indices = torch.topk(probs, k=k_eff, dim=-1)
                            top_weights = (
                                top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                            ).to(dtype=flat.dtype)

                        out = torch.zeros_like(flat)
                        k_slots = int(top_indices.shape[1])
                        for k_pos in range(k_slots):
                            expert_ids = top_indices[:, k_pos]
                            weights = top_weights[:, k_pos].unsqueeze(-1)
                            for exp_id in torch.unique(expert_ids).tolist():
                                if exp_id < 0 or exp_id >= num_e:
                                    # Zero-GEMM Sentinel skipped!
                                    continue
                                token_mask = (expert_ids == exp_id) & (weights.squeeze(-1) > 0)
                                if bool(token_mask.any().item()):
                                    out[token_mask] += weights[token_mask] * moe_mod.experts[exp_id](
                                        flat[token_mask]
                                    )

                        shared_out = torch.sigmoid(moe_mod.shared_expert_gate(flat)) * moe_mod.shared_expert(flat)
                        combined = (out + shared_out).reshape(orig_shape)
                        return combined, router_logits

                    return _matryoshka_mlp_forward

                mlp.forward = _make_sentinel_mlp_forward(l_idx, mlp)  # type: ignore[method-assign]

        self._sync_ridge_compensation_weights()

    def detach(self) -> None:
        """Removes all hooks, restores `_is_expert_parallel` & patched forwards, and restores ridge deltas."""
        if self._substrate is not None and self._applied_ridge_tier is not None:
            blocks = {l_idx: mlp for l_idx, mlp, _ in self._substrate.discover_moe_blocks()}
            for l_idx, base_w in self._base_shared_down.items():
                if l_idx in blocks and hasattr(blocks[l_idx], "shared_expert"):
                    w = blocks[l_idx].shared_expert.down_proj.weight
                    w.data.copy_(base_w.to(device=w.device, dtype=w.dtype))
            self._applied_ridge_tier = None
        self._base_shared_down.clear()

        for h in self._handles:
            h.remove()
        self._handles.clear()

        for mlp, orig_forward in self._patched_mlp_forwards:
            mlp.forward = orig_forward  # type: ignore[method-assign]
        self._patched_mlp_forwards.clear()

        for experts_mod, orig_ep in self._patched_ep_flags:
            setattr(experts_mod, "_is_expert_parallel", orig_ep)
        self._patched_ep_flags.clear()

        self._substrate = None
        self._acc_monitor = None

    def export_metadata(self) -> Dict[str, Any]:
        """Exports JSON-serializable Matryoshka metadata for `CheckpointSurgicalPacker`."""
        return {
            "schema": "armstrong_matryoshka_slice_v1",
            "model_id": str(self.laminar_mask.model_id),
            "num_layers": int(self.laminar_mask.num_layers),
            "num_experts_per_layer": int(self.laminar_mask.num_experts_per_layer),
            "top_k": int(self.top_k),
            "min_experts_per_layer": int(self.min_experts_per_layer),
            "active_tier": str(self._active_tier_key),
            "use_sentinel_dispatch": bool(self.use_sentinel_dispatch),
            "tier_fractions": {t.value: float(f) for t, f in self.tier_fractions.items()},
            "nested_order": {str(k): [int(e) for e in v] for k, v in sorted(self.nested_order.items())},
            "locked_experts": {str(k): [int(e) for e in v] for k, v in sorted(self.locked_experts.items())},
            "slices": {k: spec.to_dict() for k, spec in sorted(self._slice_specs.items())},
            "lobe_map": (
                {str(k): {str(b): [int(e) for e in ids] for b, ids in lobes.items()} for k, lobes in self.lobe_map.items()}
                if self.lobe_map is not None
                else None
            ),
        }

    @classmethod
    def from_metadata(
        cls,
        metadata: Dict[str, Any],
        laminar_mask: Optional[BrodmannLaminarMask] = None,
    ) -> "MatryoshkaSliceRuntime":
        """Reconstructs a `MatryoshkaSliceRuntime` from `export_metadata()` output."""
        nested_raw = {int(k): [int(e) for e in v] for k, v in metadata.get("nested_order", {}).items()}
        locked_raw = {int(k): [int(e) for e in v] for k, v in metadata.get("locked_experts", {}).items()}

        if laminar_mask is None:
            num_layers = int(metadata["num_layers"])
            num_experts = int(metadata["num_experts_per_layer"])
            layers_map: Dict[int, LayerMaskSpec] = {}
            for l_idx, ordered in nested_raw.items():
                locked = locked_raw.get(l_idx, [])
                scores = [0.0] * num_experts
                for pos, e_id in enumerate(ordered):
                    if 0 <= e_id < num_experts:
                        scores[e_id] = float(len(ordered) - pos)
                layers_map[l_idx] = LayerMaskSpec(
                    layer_idx=l_idx,
                    active_experts=list(ordered),
                    super_experts=list(locked),
                    outlier_experts=[],
                    ghost_fact_experts=[],
                    ghost_calc_experts=[],
                    ghost_dormant_experts=[e for e in range(num_experts) if e not in set(ordered)],
                    chap_scores=scores,
                )
            laminar_mask = BrodmannLaminarMask(
                model_id=str(metadata.get("model_id", "unknown")),
                num_layers=num_layers,
                num_experts_per_layer=num_experts,
                layers=layers_map,
            )

        tier_fracs_raw = metadata.get("tier_fractions", {})
        tier_fracs = {MatryoshkaSliceTier(k): float(v) for k, v in tier_fracs_raw.items()}
        lobe_raw = metadata.get("lobe_map")
        lobe_map = (
            {int(k): {str(b): [int(e) for e in ids] for b, ids in lobes.items()} for k, lobes in lobe_raw.items()}
            if isinstance(lobe_raw, dict)
            else None
        )

        active_tier_str = str(metadata.get("active_tier", MatryoshkaSliceTier.SLICE_FULL_22P9B.value))
        initial_tier = (
            MatryoshkaSliceTier(active_tier_str)
            if active_tier_str in {t.value for t in MatryoshkaSliceTier}
            else MatryoshkaSliceTier.SLICE_FULL_22P9B
        )

        rt = cls(
            laminar_mask=laminar_mask,
            lobe_map=lobe_map,
            top_k=int(metadata.get("top_k", 8)),
            min_experts_per_layer=int(metadata.get("min_experts_per_layer", 8)),
            tier_fractions=tier_fracs if tier_fracs else None,
            use_sentinel_dispatch=bool(metadata.get("use_sentinel_dispatch", True)),
            initial_tier=initial_tier,
            nested_order_override=nested_raw,
            locked_order_override=locked_raw,
        )
        # Restore any custom slice specs if present
        for k, s_dict in metadata.get("slices", {}).items():
            if k not in rt._slice_specs:
                rt._register_tier_masks(
                    tier_key=str(k),
                    retention_fraction=float(s_dict["retention_fraction"]),
                    approx_params_b=float(s_dict["approx_params_b"]),
                )
        if active_tier_str in rt._slice_specs:
            rt.set_slice(active_tier_str)
        return rt


__all__ = [
    "MatryoshkaSliceTier",
    "DEFAULT_TIER_RETENTION_FRACTIONS",
    "DEFAULT_TIER_APPROX_PARAMS_B",
    "MatryoshkaSliceSpec",
    "MatryoshkaTelemetry",
    "MatryoshkaSliceRuntime",
    "build_nested_order",
    "compute_razor_consensus_salience",
]
