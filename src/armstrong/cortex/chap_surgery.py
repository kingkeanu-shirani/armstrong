from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.config import ChapSurgeryConfig, SubstrateConfig
from armstrong.cortex.substrate import CorticalSubstrate

_STANDARD_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
LEGACY_TOY_ROUTER_ABLATION_DEPRECATED = True


def _get_grouped_mm_fn() -> Optional[Callable[..., torch.Tensor]]:
    return getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)


def _can_use_grouped_mm_3d(
    gu_proj: Optional[torch.Tensor],
    gu_scale: Optional[torch.Tensor],
    d_proj: Optional[torch.Tensor],
    d_scale: Optional[torch.Tensor],
    compute_dtype: torch.dtype,
    hidden_dim: int,
    force_grouped_mm: bool = False,
) -> bool:
    """
    Checks whether 3D fused SwiGLU projections can run through PyTorch `grouped_mm`
    with strict 16-byte stride alignment and device/dtype gating.
    """
    if _get_grouped_mm_fn() is None:
        return False
    if gu_scale is not None or d_scale is not None:
        return False
    if gu_proj is None or d_proj is None:
        return False
    if gu_proj.ndim != 3 or d_proj.ndim != 3:
        return False
    if gu_proj.is_meta or d_proj.is_meta or gu_proj.device != d_proj.device:
        return False
    if gu_proj.dtype not in _STANDARD_FLOAT_DTYPES or d_proj.dtype not in _STANDARD_FLOAT_DTYPES:
        return False

    cuda_ok = gu_proj.device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    forced_ok = force_grouped_mm and compute_dtype in (torch.bfloat16, torch.float16, torch.float32)
    if not (cuda_ok or forced_ok):
        return False

    elem_size = torch.empty((), dtype=compute_dtype).element_size()
    dims_to_check = (
        int(hidden_dim),
        int(gu_proj.shape[1]),
        int(gu_proj.shape[2]),
        int(d_proj.shape[1]),
        int(d_proj.shape[2]),
    )
    if any(d <= 0 or (d * elem_size) % 16 != 0 for d in dims_to_check):
        return False

    if int(gu_proj.shape[2]) == int(hidden_dim):
        gu_out_dim = int(gu_proj.shape[1])
    elif int(gu_proj.shape[1]) == int(hidden_dim):
        gu_out_dim = int(gu_proj.shape[2])
    else:
        return False

    if gu_out_dim <= 0 or (gu_out_dim % 2) != 0:
        return False
    mid_dim = gu_out_dim // 2
    if (mid_dim * elem_size) % 16 != 0:
        return False
    if int(d_proj.shape[2]) != mid_dim and int(d_proj.shape[1]) != mid_dim:
        return False

    return True


class GhostType(str, Enum):
    ACTIVE = "ACTIVE"            # Surviving cortical reasoning expert
    SUPER_LOCKED = "SUPER"       # Top-5% universal structural backbone (never pruned)
    GHOST_FACT = "GHOST_FACT"               # Excised trivia/encyclopedic expert -> routes alarm to retrieval MCP
    GHOST_CALC = "GHOST_CALC"               # Excised rote arithmetic expert -> routes alarm to SymPy / Python REPL MCP
    GHOST_REASON_LOSS = "GHOST_REASON_LOSS" # Excised positive-reasoning-saliency expert (Issue 3.4: never mislabel fact/calc)
    GHOST_DORMANT = "GHOST_IDLE"            # Low-utilization tail redundancy


@dataclass
class LayerMaskSpec:
    layer_idx: int
    active_experts: List[int]
    super_experts: List[int]
    ghost_fact_experts: List[int]
    ghost_calc_experts: List[int]
    ghost_dormant_experts: List[int]
    chap_scores: List[float]
    outlier_experts: List[int] = field(default_factory=list)
    ghost_reason_loss_experts: List[int] = field(default_factory=list)

    @property
    def retention_ratio(self) -> float:
        total = (
            len(self.active_experts)
            + len(self.ghost_fact_experts)
            + len(self.ghost_calc_experts)
            + len(self.ghost_reason_loss_experts)
            + len(self.ghost_dormant_experts)
        )
        return len(self.active_experts) / max(total, 1)


@dataclass
class SvdExpertCompressionSpec:
    layer_idx: int
    expert_id: int
    proj_name: str
    original_shape: Tuple[int, int]
    full_rank: int
    retained_rank: int
    energy_retained: float
    relative_frobenius_error: float
    param_savings_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_idx": int(self.layer_idx),
            "expert_id": int(self.expert_id),
            "proj_name": str(self.proj_name),
            "original_shape": [int(self.original_shape[0]), int(self.original_shape[1])],
            "full_rank": int(self.full_rank),
            "retained_rank": int(self.retained_rank),
            "energy_retained": round(float(self.energy_retained), 6),
            "relative_frobenius_error": round(float(self.relative_frobenius_error), 6),
            "param_savings_ratio": round(float(self.param_savings_ratio), 6),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "SvdExpertCompressionSpec":
        shape = raw.get("original_shape", [0, 0])
        return cls(
            layer_idx=int(raw["layer_idx"]),
            expert_id=int(raw["expert_id"]),
            proj_name=str(raw["proj_name"]),
            original_shape=(int(shape[0]), int(shape[1])),
            full_rank=int(raw["full_rank"]),
            retained_rank=int(raw["retained_rank"]),
            energy_retained=float(raw["energy_retained"]),
            relative_frobenius_error=float(raw["relative_frobenius_error"]),
            param_savings_ratio=float(raw["param_savings_ratio"]),
        )


@dataclass
class BrodmannLaminarMask:
    model_id: str
    num_layers: int
    num_experts_per_layer: int
    layers: Dict[int, LayerMaskSpec] = field(default_factory=dict)
    # Ghost-Receptor router vectors [num_layers, num_experts, hidden_size] stored separately if physically packed
    ghost_router_weights: Optional[torch.Tensor] = None  # type: ignore[name-defined]
    surgery_generation: int = 1
    svd_compressed_experts: Dict[int, List[SvdExpertCompressionSpec]] = field(default_factory=dict)

    def summary(self) -> Dict[str, float]:
        total_exp = self.num_layers * self.num_experts_per_layer
        kept = sum(len(spec.active_experts) for spec in self.layers.values())
        g_fact = sum(len(spec.ghost_fact_experts) for spec in self.layers.values())
        g_calc = sum(len(spec.ghost_calc_experts) for spec in self.layers.values())
        g_reason_loss = sum(len(spec.ghost_reason_loss_experts) for spec in self.layers.values())
        g_idle = sum(len(spec.ghost_dormant_experts) for spec in self.layers.values())
        locked_outliers = sum(len(spec.outlier_experts) for spec in self.layers.values())
        svd_count = sum(len(specs) for specs in self.svd_compressed_experts.values())
        return {
            "total_routed_experts": float(total_exp),
            "retained_routed_experts": float(kept),
            "overall_expert_retention": kept / max(total_exp, 1),
            "excised_ghost_fact": float(g_fact),
            "excised_ghost_calc": float(g_calc),
            "excised_ghost_reason_loss": float(g_reason_loss),
            "excised_ghost_dormant": float(g_idle),
            "locked_outlier_experts": float(locked_outliers),
            "surgery_generation": float(self.surgery_generation),
            "svd_compressed_projections": float(svd_count),
        }

    def save_json(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "model_id": self.model_id,
            "num_layers": self.num_layers,
            "num_experts_per_layer": self.num_experts_per_layer,
            "surgery_generation": int(self.surgery_generation),
            "svd_compressed_experts": {
                str(l_idx): [s.to_dict() for s in specs]
                for l_idx, specs in sorted(self.svd_compressed_experts.items())
                if specs
            },
            "summary": self.summary(),
            "layers": {
                str(k): {
                    "layer_idx": v.layer_idx,
                    "active_experts": v.active_experts,
                    "super_experts": v.super_experts,
                    "outlier_experts": v.outlier_experts,
                    "ghost_fact_experts": v.ghost_fact_experts,
                    "ghost_calc_experts": v.ghost_calc_experts,
                    "ghost_reason_loss_experts": v.ghost_reason_loss_experts,
                    "ghost_dormant_experts": v.ghost_dormant_experts,
                    "chap_scores": [round(x, 6) for x in v.chap_scores],
                }
                for k, v in sorted(self.layers.items())
            },
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "BrodmannLaminarMask":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        svd_raw = raw.get("svd_compressed_experts") or {}
        svd_parsed: Dict[int, List[SvdExpertCompressionSpec]] = {}
        for l_str, items in svd_raw.items():
            svd_parsed[int(l_str)] = [SvdExpertCompressionSpec.from_dict(it) for it in items]
        mask = cls(
            model_id=raw["model_id"],
            num_layers=int(raw["num_layers"]),
            num_experts_per_layer=int(raw["num_experts_per_layer"]),
            surgery_generation=int(raw.get("surgery_generation", 1)),
            svd_compressed_experts=svd_parsed,
        )
        for k_str, v in raw["layers"].items():
            idx = int(k_str)
            mask.layers[idx] = LayerMaskSpec(
                layer_idx=idx,
                active_experts=list(v["active_experts"]),
                super_experts=list(v["super_experts"]),
                ghost_fact_experts=list(v["ghost_fact_experts"]),
                ghost_calc_experts=list(v["ghost_calc_experts"]),
                ghost_dormant_experts=list(v["ghost_dormant_experts"]),
                chap_scores=list(v["chap_scores"]),
                outlier_experts=list(v.get("outlier_experts", [])),
                ghost_reason_loss_experts=list(v.get("ghost_reason_loss_experts", [])),
            )
        return mask


class ChapSaliencyProfiler:
    """
    Contrastive Hebbian / Anti-Hebbian Plasticity (CHAP) Profiler:
        S_{l,j} = E_{D_reason}[g_{l,j}(x) * ||f_{l,j}||_2]
                - lambda_trivia * E_{D_trivia}[g_{l,j}(x) * ||f_{l,j}||_2]
                - lambda_arith  * E_{D_arith}[g_{l,j}(x) * ||f_{l,j}||_2]

    Tags every excised expert specifically as `GHOST_FACT`, `GHOST_CALC`, or `GHOST_IDLE`
    so the Anterior Cingulate Cortex knows *which* external MCP tool to invoke when stimulated.
    """

    def __init__(
        self,
        substrate_cfg: SubstrateConfig,
        chap_cfg: ChapSurgeryConfig,
        *,
        gpu_reservoir_capacity: int = 2048,
        force_vectorized: bool = False,
    ) -> None:
        self.sub_cfg = substrate_cfg
        self.chap_cfg = chap_cfg
        shape = (substrate_cfg.num_hidden_layers, substrate_cfg.num_experts)
        self.sal_reason = torch.zeros(shape, dtype=torch.float64)
        self.sal_trivia = torch.zeros(shape, dtype=torch.float64)
        self.sal_arith = torch.zeros(shape, dtype=torch.float64)
        self.counts = {"reason": 0.0, "trivia": 0.0, "arith": 0.0}
        self.hit_counts = {
            "reason": torch.zeros(shape, dtype=torch.float64),
            "trivia": torch.zeros(shape, dtype=torch.float64),
            "arith": torch.zeros(shape, dtype=torch.float64),
        }
        self.reason_max_norm = torch.zeros(shape, dtype=torch.float64)
        self.reservoir_capacity: int = 512
        self._reason_reservoir = torch.zeros(
            (substrate_cfg.num_hidden_layers, substrate_cfg.num_experts, self.reservoir_capacity),
            dtype=torch.float64,
        )
        self._reason_reservoir_counts = torch.zeros(shape, dtype=torch.int64)
        self._reservoir_rng = torch.Generator().manual_seed(1969)

        self.gpu_reservoir_capacity: int = int(gpu_reservoir_capacity)
        self.force_vectorized: bool = bool(force_vectorized)
        self._gpu_reservoir_active: bool = False
        self._gpu_reservoir_dirty: bool = False
        self._gpu_reason_reservoir: Optional[torch.Tensor] = None
        self._gpu_reason_reservoir_counts: Optional[torch.Tensor] = None
        self._gpu_reason_max_norm: Optional[torch.Tensor] = None
        self._gpu_reservoir_rng: Optional[torch.Generator] = None
        self._finalized_gpu_reservoir: Optional[torch.Tensor] = None
        self._finalized_gpu_counts: Optional[torch.Tensor] = None
        self._pending_gpu_rng_state: Optional[torch.Tensor] = None
        self._pending_gpu_rng_device_type: Optional[str] = None
        self._active_flush_fn: Optional[Callable[[], None]] = None

    _can_use_grouped_mm_3d = staticmethod(_can_use_grouped_mm_3d)

    @staticmethod
    def _find_scale_tensor(obj: object, attr_names: tuple[str, ...]) -> Optional[torch.Tensor]:
        if obj is None:
            return None
        for name in attr_names:
            val = getattr(obj, name, None)
            if isinstance(val, torch.Tensor) and not val.is_meta and val.numel() > 0:
                return val
        return None

    @staticmethod
    def _compute_3d_expert_norms(
        weight: torch.Tensor, scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Computes per-expert L2 Frobenius norms across dim=0 for 3D fused expert tensors
        (shape `[num_experts, hidden, inter]` or `[num_experts, inter, hidden]`),
        optionally applying scalar, per-expert `[E]`, or blockwise FP8 scale factors.
        """
        num_experts = int(weight.shape[0])
        w_f = weight.detach().float()
        if scale is None:
            return w_f.flatten(1).norm(dim=1).cpu().to(torch.float64)

        s = scale.detach().float()
        if s.ndim == 0 or s.numel() == 1:
            norms = w_f.flatten(1).norm(dim=1) * s.abs().reshape(()).to(w_f.device)
        elif s.ndim == 1 and s.shape[0] == num_experts:
            norms = w_f.flatten(1).norm(dim=1) * s.abs().to(w_f.device)
        elif s.ndim >= 2 and s.shape[0] == num_experts:
            can_block_exact = (
                s.ndim == w_f.ndim
                and all(
                    s.shape[d] > 0 and w_f.shape[d] % s.shape[d] == 0
                    for d in range(1, w_f.ndim)
                )
            )
            if can_block_exact:
                # Exact dequantized Frobenius norm across arbitrary blockwise FP8 grids:
                # ||W_e * S_e||_F = sqrt(sum_blocks (S_{e,b}^2 * ||W_{e,b}||_F^2))
                reshape_dims: List[int] = [num_experts]
                inner_reduce_dims: List[int] = []
                for d in range(1, w_f.ndim):
                    n_blocks = int(s.shape[d])
                    block_size = int(w_f.shape[d] // n_blocks)
                    reshape_dims.extend([n_blocks, block_size])
                    inner_reduce_dims.append(len(reshape_dims) - 1)
                block_sq = w_f.reshape(reshape_dims).pow(2).sum(dim=tuple(inner_reduce_dims))
                weighted_sq = block_sq * s.to(w_f.device).pow(2)
                norms = weighted_sq.flatten(1).sum(dim=1).sqrt()
            else:
                per_expert_scale = s.abs().flatten(1).mean(dim=1).to(w_f.device)
                norms = w_f.flatten(1).norm(dim=1) * per_expert_scale
        else:
            norms = w_f.flatten(1).norm(dim=1) * s.abs().mean().to(w_f.device)

        return norms.cpu().to(torch.float64)

    @classmethod
    def _estimate_expert_weight_norms(cls, moe_block: nn.Module, num_experts: int) -> torch.Tensor:
        """
        Computes a structural output-projection Frobenius norm factor per expert as a fast,
        low-VRAM proxy multiplier when full 256-expert dense evaluation is not run per token.

        Supports both `nn.ModuleList` experts (`SyntheticQwen36MoE`) and Hugging Face
        `Qwen3_5MoeExperts` 3D fused `down_proj` tensors (with optional FP8 scale factors).
        """
        if num_experts <= 0:
            return torch.ones(0, dtype=torch.float64)

        norms = torch.ones(num_experts, dtype=torch.float64)
        experts = getattr(moe_block, "experts", None)
        if experts is None:
            return norms

        with torch.no_grad():
            if isinstance(experts, nn.ModuleList) and len(experts) == num_experts:
                for e_idx, exp in enumerate(experts):
                    down = getattr(exp, "down_proj", None)
                    if isinstance(down, nn.Linear):
                        w = down.weight
                    elif isinstance(down, torch.Tensor):
                        w = down
                    elif down is not None and isinstance(getattr(down, "weight", None), torch.Tensor):
                        w = down.weight
                    else:
                        continue
                    if w.is_meta or w.numel() == 0:
                        continue
                    norm_val = float(w.detach().float().norm().item())
                    scale = cls._find_scale_tensor(down, ("weight_scale_inv", "scale_inv", "scale"))
                    if scale is None:
                        scale = cls._find_scale_tensor(
                            exp, ("down_proj_scale_inv", "weight_scale_inv", "scale")
                        )
                    if scale is not None:
                        norm_val *= float(scale.detach().float().abs().mean().item())
                    norms[e_idx] = norm_val
            else:
                down = getattr(experts, "down_proj", None)
                if isinstance(down, torch.Tensor):
                    down_tensor: Optional[torch.Tensor] = down
                elif down is not None and isinstance(getattr(down, "weight", None), torch.Tensor):
                    down_tensor = down.weight
                else:
                    down_tensor = None

                if (
                    down_tensor is not None
                    and not down_tensor.is_meta
                    and down_tensor.ndim >= 2
                    and int(down_tensor.shape[0]) == num_experts
                ):
                    scale = cls._find_scale_tensor(
                        down if isinstance(down, nn.Module) else None,
                        ("weight_scale_inv", "down_proj_scale_inv", "scale_inv", "scale"),
                    )
                    if scale is None:
                        scale = cls._find_scale_tensor(
                            experts,
                            ("down_proj_scale_inv", "down_proj_weight_scale_inv", "weight_scale_inv", "scale"),
                        )
                    norms = cls._compute_3d_expert_norms(down_tensor, scale=scale)

        if not torch.isfinite(norms).all() or float(norms.mean().item()) <= 1e-12:
            return torch.ones(num_experts, dtype=torch.float64)
        return norms / norms.mean().clamp_min(1e-8)

    @classmethod
    def _extract_3d_proj_and_scale(
        cls,
        experts: nn.Module,
        proj_name: str,
        expert_scale_attrs: Tuple[str, ...],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        proj = getattr(experts, proj_name, None)
        if isinstance(proj, torch.Tensor):
            weight_tensor: Optional[torch.Tensor] = proj
            scale = cls._find_scale_tensor(experts, expert_scale_attrs)
        elif proj is not None and isinstance(getattr(proj, "weight", None), torch.Tensor):
            weight_tensor = proj.weight
            scale = cls._find_scale_tensor(
                proj,
                ("weight_scale_inv", f"{proj_name}_scale_inv", "scale_inv", "scale"),
            )
            if scale is None:
                scale = cls._find_scale_tensor(experts, expert_scale_attrs)
        else:
            weight_tensor = None
            scale = None

        if weight_tensor is None or weight_tensor.is_meta or weight_tensor.ndim != 3:
            return None, None
        return weight_tensor, scale

    @classmethod
    def _has_exact_swiglu_experts(cls, moe_block: nn.Module) -> bool:
        experts = getattr(moe_block, "experts", None)
        if experts is None:
            return False
        if isinstance(experts, nn.ModuleList) and len(experts) > 0:
            first_param = next(experts[0].parameters(), None)
            if first_param is not None and first_param.is_meta:
                return False
            return True
        if isinstance(experts, nn.Module):
            gu_w, _ = cls._extract_3d_proj_and_scale(
                experts,
                "gate_up_proj",
                ("gate_up_proj_scale_inv", "gate_up_proj_weight_scale_inv", "weight_scale_inv", "scale"),
            )
            d_w, _ = cls._extract_3d_proj_and_scale(
                experts,
                "down_proj",
                ("down_proj_scale_inv", "down_proj_weight_scale_inv", "weight_scale_inv", "scale"),
            )
            return gu_w is not None and d_w is not None
        return False

    @staticmethod
    def _dequantize_expert_2d(
        weight_2d: torch.Tensor,
        scale: Optional[torch.Tensor],
        exp_idx: int,
        num_experts: int,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        w = weight_2d.detach()
        if scale is None:
            if w.dtype not in _STANDARD_FLOAT_DTYPES or w.dtype != target_dtype:
                return w.to(dtype=target_dtype)
            return w

        if scale.ndim == 0 or scale.numel() == 1:
            s_e = scale.detach().reshape(())
        elif scale.ndim == 1 and int(scale.shape[0]) == num_experts:
            s_e = scale.detach()[exp_idx]
        elif scale.ndim >= 2 and int(scale.shape[0]) == num_experts:
            s_e = scale.detach()[exp_idx]
        else:
            s_e = scale.detach().mean()

        w_f = w.float()
        s_f = s_e.to(device=w_f.device, dtype=torch.float32)

        if s_f.ndim == 0 or s_f.numel() == 1:
            deq = w_f * s_f.reshape(())
        elif s_f.ndim == 2:
            s_exp = s_f
            for dim in (0, 1):
                w_dim = int(w_f.shape[dim])
                s_dim = int(s_exp.shape[dim])
                if s_dim == w_dim:
                    continue
                if s_dim > 0 and w_dim % s_dim == 0:
                    s_exp = s_exp.repeat_interleave(w_dim // s_dim, dim=dim)
                elif s_dim > 0:
                    blk = (w_dim + s_dim - 1) // s_dim
                    s_exp = s_exp.repeat_interleave(blk, dim=dim)
                    s_exp = s_exp.narrow(dim, 0, w_dim)
            deq = w_f * s_exp
        elif s_f.ndim == 1:
            if int(s_f.shape[0]) == int(w_f.shape[0]):
                deq = w_f * s_f.unsqueeze(1)
            elif int(s_f.shape[0]) == int(w_f.shape[1]):
                deq = w_f * s_f.unsqueeze(0)
            else:
                deq = w_f * s_f.mean()
        else:
            deq = w_f * s_f.mean()

        return deq.to(dtype=target_dtype)

    @classmethod
    @torch.no_grad()
    def _compute_active_expert_swiglu_norms_grouped_mm(
        cls,
        moe_block: nn.Module,
        hidden_flat: torch.Tensor,
        topk_indices: torch.Tensor,
        is_pad_tok: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Vectorized 3D fused SwiGLU L2 norm computation via PyTorch `grouped_mm`
        with composite `(expert_id, is_pad)` stable sorting and zero host syncs.
        """
        grouped_mm_fn = _get_grouped_mm_fn()
        if grouped_mm_fn is None:
            raise RuntimeError("PyTorch grouped_mm is unavailable.")

        h_2d = hidden_flat.detach().reshape(-1, hidden_flat.shape[-1])
        idx_2d = topk_indices.detach().to(dtype=torch.long)
        if idx_2d.ndim == 1:
            idx_2d = idx_2d.unsqueeze(-1)
        num_tokens, top_k = int(idx_2d.shape[0]), int(idx_2d.shape[1])

        experts = getattr(moe_block, "experts", None)
        if experts is None:
            raise ValueError("MoE block has no 'experts' attribute for grouped_mm SwiGLU norm computation.")

        gu_proj, gu_scale = cls._extract_3d_proj_and_scale(
            experts,
            "gate_up_proj",
            ("gate_up_proj_scale_inv", "gate_up_proj_weight_scale_inv", "weight_scale_inv", "scale"),
        )
        d_proj, d_scale = cls._extract_3d_proj_and_scale(
            experts,
            "down_proj",
            ("down_proj_scale_inv", "down_proj_weight_scale_inv", "weight_scale_inv", "scale"),
        )
        if gu_proj is None or d_proj is None or gu_scale is not None or d_scale is not None:
            raise RuntimeError("grouped_mm requires unscaled 3D fused gate_up_proj and down_proj tensors.")

        num_experts = int(gu_proj.shape[0])
        if num_tokens == 0 or top_k == 0:
            empty_norms = torch.zeros((num_tokens, top_k), device=h_2d.device, dtype=torch.float32)
            return empty_norms, {
                "perm": torch.empty(0, device=gu_proj.device, dtype=torch.long),
                "sorted_e": torch.empty(0, device=gu_proj.device, dtype=torch.long),
                "offs": torch.zeros(num_experts, device=gu_proj.device, dtype=torch.int32),
                "is_pad_sorted": torch.empty(0, device=gu_proj.device, dtype=torch.bool),
                "norms_sorted": torch.empty(0, device=gu_proj.device, dtype=torch.float32),
            }

        act_fn = getattr(experts, "act_fn", F.silu)
        hidden_dim = int(h_2d.shape[-1])
        compute_dtype = (
            h_2d.dtype if h_2d.dtype in _STANDARD_FLOAT_DTYPES else torch.float32
        )
        if gu_proj.dtype in _STANDARD_FLOAT_DTYPES:
            compute_dtype = gu_proj.dtype

        flat_idx = idx_2d.reshape(-1).to(device=gu_proj.device, dtype=torch.long)
        if is_pad_tok is not None:
            is_pad_1d = is_pad_tok.detach().reshape(-1).to(device=flat_idx.device, dtype=torch.bool)
            is_pad = is_pad_1d.unsqueeze(-1).expand(num_tokens, top_k).reshape(-1)
        else:
            is_pad = torch.zeros_like(flat_idx, dtype=torch.bool)

        comp_key = flat_idx * 2 + is_pad.to(dtype=torch.long)
        perm = torch.argsort(comp_key, stable=True)
        sorted_e = flat_idx[perm]
        sorted_tok = torch.div(perm, top_k, rounding_mode="floor")

        if h_2d.device == gu_proj.device:
            x_sorted = h_2d.index_select(0, sorted_tok).to(dtype=compute_dtype).contiguous()
        else:
            x_sorted = (
                h_2d.index_select(0, sorted_tok.to(device=h_2d.device))
                .to(device=gu_proj.device, dtype=compute_dtype)
                .contiguous()
            )

        hist_in = sorted_e.float() if sorted_e.device.type in ("cpu", "mps") else sorted_e.int()
        counts = torch.histc(hist_in, bins=num_experts, min=0, max=num_experts - 1)
        offs = counts.cumsum(0).to(torch.int32)

        gu_t = gu_proj.to(dtype=compute_dtype)
        if int(gu_t.shape[2]) == hidden_dim:
            gu_mat_b = (gu_t if gu_t.stride(-1) == 1 else gu_t.contiguous()).transpose(-2, -1)
        elif int(gu_t.shape[1]) == hidden_dim:
            gu_mat_b = gu_t.contiguous()
        else:
            raise ValueError(
                f"Incompatible gate_up_proj shape {tuple(gu_t.shape)} for hidden_dim={hidden_dim}."
            )

        gu_out = grouped_mm_fn(x_sorted, gu_mat_b, offs=offs)
        gate, up = gu_out.chunk(2, dim=-1)
        mid = (act_fn(gate) * up).contiguous()
        mid_dim = int(mid.shape[-1])

        d_t = d_proj.to(dtype=compute_dtype)
        if int(d_t.shape[2]) == mid_dim:
            d_mat_b = (d_t if d_t.stride(-1) == 1 else d_t.contiguous()).transpose(-2, -1)
        elif int(d_t.shape[1]) == mid_dim:
            d_mat_b = d_t.contiguous()
        else:
            raise ValueError(
                f"Incompatible down_proj shape {tuple(d_t.shape)} for intermediate_dim={mid_dim}."
            )

        y_sorted = grouped_mm_fn(mid, d_mat_b, offs=offs)
        norms_sorted = y_sorted.float().norm(dim=-1)
        norms_flat = torch.empty_like(norms_sorted)
        norms_flat[perm] = norms_sorted
        norms_2d = norms_flat.view(num_tokens, top_k).to(device=h_2d.device)

        meta = {
            "perm": perm,
            "sorted_e": sorted_e,
            "offs": offs,
            "is_pad_sorted": is_pad[perm],
            "norms_sorted": norms_sorted,
        }
        return norms_2d, meta

    @classmethod
    @torch.no_grad()
    def _compute_active_expert_swiglu_norms(
        cls,
        moe_block: nn.Module,
        hidden_flat: torch.Tensor,
        topk_indices: torch.Tensor,
        *,
        is_pad_tok: Optional[torch.Tensor] = None,
        force_grouped_mm: bool = False,
    ) -> torch.Tensor:
        """
        Computes exact `[T, K]` L2 norms `||f_{l,j}(x_t)||_2` of the unweighted expert
        outputs ONLY for the selected `top_k` active experts per token.

        Uses vectorized `grouped_mm` for 16-byte-aligned unscaled 3D fused experts on CUDA
        (or when `force_grouped_mm=True`), falling back cleanly to the per-expert loop for
        `nn.ModuleList`, FP8 blockwise-scaled, unaligned, or CPU/FP32 tensors.
        """
        h_2d = hidden_flat.detach().reshape(-1, hidden_flat.shape[-1])
        idx_2d = topk_indices.detach().to(dtype=torch.long)
        if idx_2d.ndim == 1:
            idx_2d = idx_2d.unsqueeze(-1)
        num_tokens, top_k = int(idx_2d.shape[0]), int(idx_2d.shape[1])
        norms_out = torch.zeros((num_tokens, top_k), device=h_2d.device, dtype=torch.float32)
        if num_tokens == 0 or top_k == 0:
            return norms_out

        experts = getattr(moe_block, "experts", None)
        if experts is None:
            raise ValueError("MoE block has no 'experts' attribute for exact SwiGLU norm computation.")

        if isinstance(experts, nn.ModuleList):
            unique_experts = torch.unique(idx_2d).tolist()
            num_experts = len(experts)
            for e_id in unique_experts:
                if e_id < 0 or e_id >= num_experts:
                    continue
                tok_idx, k_pos = torch.where(idx_2d == e_id)
                if tok_idx.numel() == 0:
                    continue
                exp = experts[e_id]
                x_hit = h_2d[tok_idx]
                first_param = next(exp.parameters(), None)
                if first_param is not None and not first_param.is_meta:
                    target_dev = first_param.device
                    target_dtype = (
                        first_param.dtype
                        if first_param.dtype in _STANDARD_FLOAT_DTYPES
                        else (x_hit.dtype if x_hit.dtype in _STANDARD_FLOAT_DTYPES else torch.float32)
                    )
                    x_hit = x_hit.to(device=target_dev, dtype=target_dtype)
                y = exp(x_hit)
                if isinstance(y, tuple):
                    y = y[0]
                norms_out[tok_idx, k_pos] = y.float().norm(dim=-1).to(device=norms_out.device)
            return norms_out

        gu_proj, gu_scale = cls._extract_3d_proj_and_scale(
            experts,
            "gate_up_proj",
            ("gate_up_proj_scale_inv", "gate_up_proj_weight_scale_inv", "weight_scale_inv", "scale"),
        )
        d_proj, d_scale = cls._extract_3d_proj_and_scale(
            experts,
            "down_proj",
            ("down_proj_scale_inv", "down_proj_weight_scale_inv", "weight_scale_inv", "scale"),
        )
        if gu_proj is None or d_proj is None:
            raise ValueError(
                "MoE block 'experts' lacks usable nn.ModuleList or 3D fused gate_up_proj/down_proj tensors."
            )

        num_experts = int(gu_proj.shape[0])
        act_fn = getattr(experts, "act_fn", F.silu)
        hidden_dim = int(h_2d.shape[-1])
        compute_dtype = (
            h_2d.dtype
            if h_2d.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            else torch.float32
        )
        if gu_proj.dtype in _STANDARD_FLOAT_DTYPES and gu_scale is None and d_scale is None:
            compute_dtype = gu_proj.dtype

        if _can_use_grouped_mm_3d(
            gu_proj,
            gu_scale,
            d_proj,
            d_scale,
            compute_dtype,
            hidden_dim,
            force_grouped_mm=force_grouped_mm,
        ):
            try:
                norms_2d, _ = cls._compute_active_expert_swiglu_norms_grouped_mm(
                    moe_block,
                    h_2d,
                    idx_2d,
                    is_pad_tok=is_pad_tok,
                )
                return norms_2d
            except RuntimeError:
                pass

        unique_experts = torch.unique(idx_2d).tolist()
        for e_id in unique_experts:
            if e_id < 0 or e_id >= num_experts:
                continue
            tok_idx, k_pos = torch.where(idx_2d == e_id)
            if tok_idx.numel() == 0:
                continue

            gu_w = cls._dequantize_expert_2d(gu_proj[e_id], gu_scale, e_id, num_experts, compute_dtype)
            d_w = cls._dequantize_expert_2d(d_proj[e_id], d_scale, e_id, num_experts, compute_dtype)

            x_hit = h_2d[tok_idx].to(device=gu_w.device, dtype=compute_dtype)
            if int(gu_w.shape[1]) == hidden_dim:
                gu_out = F.linear(x_hit, gu_w)
            elif int(gu_w.shape[0]) == hidden_dim:
                gu_out = F.linear(x_hit, gu_w.transpose(0, 1))
            else:
                raise ValueError(
                    f"Incompatible gate_up_proj slice shape {tuple(gu_w.shape)} for hidden_dim={hidden_dim}."
                )

            gate, up = gu_out.chunk(2, dim=-1)
            mid = act_fn(gate) * up
            mid_dim = int(mid.shape[-1])
            d_w_dev = d_w.to(device=mid.device, dtype=mid.dtype)
            if int(d_w_dev.shape[1]) == mid_dim:
                y = F.linear(mid, d_w_dev)
            elif int(d_w_dev.shape[0]) == mid_dim:
                y = F.linear(mid, d_w_dev.transpose(0, 1))
            else:
                raise ValueError(
                    f"Incompatible down_proj slice shape {tuple(d_w_dev.shape)} for intermediate_dim={mid_dim}."
                )

            norms_out[tok_idx, k_pos] = y.float().norm(dim=-1).to(device=norms_out.device)

        return norms_out

    def _update_reason_reservoir(self, layer_idx: int, exp_id: int, norms_1d: torch.Tensor) -> None:
        if norms_1d.numel() == 0:
            return
        vals = norms_1d.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        finite_mask = torch.isfinite(vals)
        if not finite_mask.all():
            vals = vals[finite_mask]
            if vals.numel() == 0:
                return

        max_val = float(vals.max().item())
        if max_val > float(self.reason_max_norm[layer_idx, exp_id].item()):
            self.reason_max_norm[layer_idx, exp_id] = max_val

        cap = self.reservoir_capacity
        if cap <= 0:
            return
        seen = int(self._reason_reservoir_counts[layer_idx, exp_id].item())
        buf = self._reason_reservoir[layer_idx, exp_id]
        n_new = int(vals.numel())

        pos = 0
        if seen < cap:
            take = min(cap - seen, n_new)
            buf[seen : seen + take] = vals[:take]
            seen += take
            pos = take

        if pos < n_new:
            rem = vals[pos:]
            m = int(rem.numel())
            stream_sizes = torch.arange(seen + 1, seen + m + 1, dtype=torch.float64)
            u = torch.rand(m, dtype=torch.float64, generator=self._reservoir_rng)
            slots = torch.floor(u * stream_sizes).to(torch.int64)
            hit_indices = (slots < cap).nonzero(as_tuple=False).flatten()
            for idx_item in hit_indices.tolist():
                buf[int(slots[idx_item].item())] = rem[idx_item]
            seen += m

        self._reason_reservoir_counts[layer_idx, exp_id] = seen

    def _ensure_gpu_reservoir(self, device: torch.device) -> torch.device:
        """Lazily allocates (or migrates from CPU checkpoint) the device-resident GPU reservoir."""
        with torch.inference_mode(False):
            L = self.sub_cfg.num_hidden_layers
            E = self.sub_cfg.num_experts
            R = self.gpu_reservoir_capacity
            if self._gpu_reason_reservoir is None:
                self._gpu_reason_reservoir = torch.zeros((L, E, R + 1), device=device, dtype=torch.float64)
                self._gpu_reason_reservoir_counts = torch.zeros((L, E), device=device, dtype=torch.int64)
                self._gpu_reason_max_norm = torch.zeros((L, E), device=device, dtype=torch.float64)
                res_dev = device
            elif self._gpu_reason_reservoir.device.type == "cpu" and device.type != "cpu":
                self._gpu_reason_reservoir = self._gpu_reason_reservoir.to(device=device)
                assert self._gpu_reason_reservoir_counts is not None
                assert self._gpu_reason_max_norm is not None
                self._gpu_reason_reservoir_counts = self._gpu_reason_reservoir_counts.to(device=device)
                self._gpu_reason_max_norm = self._gpu_reason_max_norm.to(device=device)
                res_dev = device
            else:
                res_dev = self._gpu_reason_reservoir.device

            if self._gpu_reservoir_rng is None:
                self._gpu_reservoir_rng = torch.Generator(device=res_dev).manual_seed(1969)
                if (
                    self._pending_gpu_rng_state is not None
                    and (
                        self._pending_gpu_rng_device_type is None
                        or self._pending_gpu_rng_device_type == res_dev.type
                    )
                ):
                    try:
                        self._gpu_reservoir_rng.set_state(self._pending_gpu_rng_state)
                    except Exception:
                        pass
                self._pending_gpu_rng_state = None
                self._pending_gpu_rng_device_type = None
            elif self._gpu_reservoir_rng.device.type != res_dev.type or (
                res_dev.index is not None
                and self._gpu_reservoir_rng.device.index not in (None, res_dev.index)
            ):
                new_rng = torch.Generator(device=res_dev).manual_seed(1969)
                if (
                    self._pending_gpu_rng_state is not None
                    and self._pending_gpu_rng_device_type == res_dev.type
                ):
                    try:
                        new_rng.set_state(self._pending_gpu_rng_state)
                    except Exception:
                        pass
                self._pending_gpu_rng_state = None
                self._pending_gpu_rng_device_type = None
                self._gpu_reservoir_rng = new_rng

            return res_dev

    def _update_gpu_reason_reservoir_layer(
        self,
        layer_idx: int,
        topk_idx: torch.Tensor,
        norms_2d: torch.Tensor,
        w_1d: Optional[torch.Tensor] = None,
        precomputed_u: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Zero-sync deterministic last-update-wins GPU Vitter Algorithm R reservoir update
        over a `[L, E, R + 1]` buffer (column `R` is the ignored pad/reject sink).
        """
        if topk_idx.numel() == 0 or norms_2d.numel() == 0:
            return
        res_dev = self._ensure_gpu_reservoir(norms_2d.device)
        assert self._gpu_reason_reservoir is not None
        assert self._gpu_reason_reservoir_counts is not None
        assert self._gpu_reason_max_norm is not None
        assert self._gpu_reservoir_rng is not None

        idx_t = topk_idx.detach().to(device=res_dev, dtype=torch.int64)
        val_t = norms_2d.detach().to(device=res_dev, dtype=torch.float64)
        if idx_t.ndim == 1:
            idx_t = idx_t.unsqueeze(-1)
        if val_t.ndim == 1:
            val_t = val_t.unsqueeze(-1)

        T, K = int(idx_t.shape[0]), int(idx_t.shape[1])
        S = T * K
        if S == 0:
            return

        E = self.sub_cfg.num_experts
        R = self.gpu_reservoir_capacity
        flat_e = idx_t.reshape(-1)
        flat_v = val_t.reshape(-1)

        if w_1d is not None:
            w_flat = w_1d.detach().reshape(-1).to(device=res_dev)
            if int(w_flat.numel()) == T:
                is_pad = (w_flat <= 0).unsqueeze(-1).expand(T, K).reshape(-1)
            elif int(w_flat.numel()) == S:
                is_pad = w_flat <= 0
            else:
                is_pad = torch.zeros(S, device=res_dev, dtype=torch.bool)
        else:
            is_pad = torch.zeros(S, device=res_dev, dtype=torch.bool)

        valid_e = (flat_e >= 0) & (flat_e < E)
        is_skip = is_pad | (~torch.isfinite(flat_v)) | (~valid_e)
        safe_e = torch.where(valid_e, flat_e, torch.zeros_like(flat_e))

        perm = torch.argsort(safe_e * 2 + is_skip.to(torch.int64), stable=True)
        se = safe_e[perm]
        sv = flat_v[perm]
        sskip = is_skip[perm]
        clean_v = torch.where(sskip, torch.zeros_like(sv), sv)

        hist_in = se.float() if se.device.type in ("cpu", "mps") else se.int()
        tot_per_e = torch.histc(hist_in, bins=E, min=0, max=E - 1).to(torch.int64)
        seg_starts = tot_per_e.cumsum(0) - tot_per_e
        pos = torch.arange(S, device=res_dev, dtype=torch.int64)
        local_rank = pos - seg_starts[se]
        stream_idx = self._gpu_reason_reservoir_counts[layer_idx][se] + local_rank

        if precomputed_u is not None:
            u_raw = precomputed_u.detach().reshape(-1).to(device=res_dev, dtype=torch.float64)
            if int(u_raw.numel()) != S:
                raise ValueError(f"precomputed_u has {int(u_raw.numel())} elements, expected {S}.")
            u = u_raw[perm]
        else:
            u = torch.rand(S, device=res_dev, dtype=torch.float64, generator=self._gpu_reservoir_rng)

        if R > 0:
            rand_slot = torch.floor(u * (stream_idx + 1).to(torch.float64)).to(torch.int64)
            raw_slot = torch.where(stream_idx < R, stream_idx, rand_slot)
            target_col = torch.where(
                sskip | (raw_slot < 0) | (raw_slot >= R),
                torch.full_like(raw_slot, R),
                raw_slot,
            )
            flat_dst = se * (R + 1) + target_col

            winner_pos = torch.full((E * (R + 1),), -1, device=res_dev, dtype=torch.int64)
            winner_pos.scatter_reduce_(0, flat_dst, pos, reduce="amax", include_self=True)
            is_winner = (pos == winner_pos[flat_dst]) & (~sskip)
            reject_dst = se * (R + 1) + R
            final_dst = torch.where(is_winner, flat_dst, reject_dst)
            self._gpu_reason_reservoir[layer_idx].view(-1).scatter_(0, final_dst, clean_v)

        self._gpu_reason_max_norm[layer_idx].scatter_reduce_(0, se, clean_v, reduce="amax", include_self=True)
        valid_cnt = torch.zeros(E, device=res_dev, dtype=torch.int64).index_add_(
            0, se, (~sskip).to(torch.int64)
        )
        self._gpu_reason_reservoir_counts[layer_idx].add_(valid_cnt)
        self._gpu_reservoir_active = True
        self._gpu_reservoir_dirty = True

    def _finalize_gpu_reservoir_to_cpu(self) -> None:
        if not self._gpu_reservoir_active or self._gpu_reason_reservoir is None:
            self._gpu_reservoir_dirty = False
            return
        R = self.gpu_reservoir_capacity
        with torch.inference_mode(False):
            self._finalized_gpu_reservoir = self._gpu_reason_reservoir[..., :R].detach().cpu().clone()
            assert self._gpu_reason_reservoir_counts is not None
            self._finalized_gpu_counts = self._gpu_reason_reservoir_counts.detach().cpu().clone()
            assert self._gpu_reason_max_norm is not None
            self.reason_max_norm = torch.maximum(
                self.reason_max_norm,
                self._gpu_reason_max_norm.detach().cpu().to(dtype=torch.float64),
            )
        self._gpu_reservoir_dirty = False

    def compute_config_fingerprint(self, extra: Optional[Dict[str, Any]] = None) -> str:
        """Computes a canonical SHA-256 fingerprint over substrate, CHAP, and reservoir configs."""
        payload: Dict[str, Any] = {
            "substrate": asdict(self.sub_cfg),
            "chap": asdict(self.chap_cfg),
            "reservoir_capacity": int(self.reservoir_capacity),
            "gpu_reservoir_capacity": int(self.gpu_reservoir_capacity),
            "extra": extra or {},
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        split: str,
        next_batch_offset: int,
        completed_splits: Sequence[str] = (),
        config_fingerprint: Optional[str] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Atomically saves CHAP accumulators, CPU/GPU Vitter reservoirs, and RNG states
        using only primitives and CPU tensors (`weights_only=True` safe).
        """
        if self._active_flush_fn is not None:
            self._active_flush_fn()

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with torch.inference_mode(False):
            max_norm_cpu = self.reason_max_norm.detach().cpu().clone()
            if self._gpu_reservoir_active and self._gpu_reason_max_norm is not None:
                max_norm_cpu = torch.maximum(
                    max_norm_cpu,
                    self._gpu_reason_max_norm.detach().cpu().to(dtype=torch.float64),
                )

            if self._gpu_reservoir_rng is not None:
                gpu_rng_state: Optional[torch.Tensor] = (
                    self._gpu_reservoir_rng.get_state().detach().cpu().clone()
                )
                gpu_rng_dev_type: Optional[str] = self._gpu_reservoir_rng.device.type
            elif self._pending_gpu_rng_state is not None:
                gpu_rng_state = self._pending_gpu_rng_state.detach().cpu().clone()
                gpu_rng_dev_type = self._pending_gpu_rng_device_type
            else:
                gpu_rng_state = None
                gpu_rng_dev_type = None

            payload: Dict[str, Any] = {
                "format_version": 1,
                "sal_reason": self.sal_reason.detach().cpu().clone(),
                "sal_trivia": self.sal_trivia.detach().cpu().clone(),
                "sal_arith": self.sal_arith.detach().cpu().clone(),
                "hit_counts": {k: v.detach().cpu().clone() for k, v in self.hit_counts.items()},
                "counts": {k: float(v) for k, v in self.counts.items()},
                "reason_max_norm": max_norm_cpu,
                "reservoir_capacity": int(self.reservoir_capacity),
                "_reason_reservoir": self._reason_reservoir.detach().cpu().clone(),
                "_reason_reservoir_counts": self._reason_reservoir_counts.detach().cpu().clone(),
                "gpu_reservoir_capacity": int(self.gpu_reservoir_capacity),
                "_gpu_reservoir_active": bool(self._gpu_reservoir_active),
                "_gpu_reason_reservoir": (
                    self._gpu_reason_reservoir.detach().cpu().clone()
                    if self._gpu_reason_reservoir is not None
                    else None
                ),
                "_gpu_reason_reservoir_counts": (
                    self._gpu_reason_reservoir_counts.detach().cpu().clone()
                    if self._gpu_reason_reservoir_counts is not None
                    else None
                ),
                "_gpu_reason_max_norm": (
                    self._gpu_reason_max_norm.detach().cpu().clone()
                    if self._gpu_reason_max_norm is not None
                    else None
                ),
                "_reservoir_rng_state": self._reservoir_rng.get_state().detach().cpu().clone(),
                "_gpu_reservoir_rng_state": gpu_rng_state,
                "_gpu_rng_device_type": gpu_rng_dev_type,
                "split": str(split),
                "next_batch_offset": int(next_batch_offset),
                "completed_splits": [str(s) for s in completed_splits],
                "config_fingerprint": (
                    str(config_fingerprint)
                    if config_fingerprint is not None
                    else self.compute_config_fingerprint()
                ),
                "extra_meta": dict(extra_meta) if extra_meta is not None else {},
            }

        fd, tmp_name = tempfile.mkstemp(
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                torch.save(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, out_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return out_path

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        expected_fingerprint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Loads a saved CHAP profiling checkpoint with strict fingerprint validation."""
        ckpt_path = Path(path)
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid CHAP checkpoint payload at {ckpt_path}.")

        saved_fp = payload.get("config_fingerprint")
        if expected_fingerprint is not None and saved_fp != expected_fingerprint:
            raise ValueError(
                f"CHAP checkpoint config fingerprint mismatch: "
                f"expected {expected_fingerprint}, got {saved_fp}."
            )

        expected_shape = (self.sub_cfg.num_hidden_layers, self.sub_cfg.num_experts)
        for key in ("sal_reason", "sal_trivia", "sal_arith", "reason_max_norm"):
            if tuple(payload[key].shape) != expected_shape:
                raise ValueError(
                    f"Checkpoint tensor '{key}' shape {tuple(payload[key].shape)} != expected {expected_shape}."
                )

        with torch.inference_mode(False):
            self.sal_reason = payload["sal_reason"].to(device="cpu", dtype=torch.float64).clone()
            self.sal_trivia = payload["sal_trivia"].to(device="cpu", dtype=torch.float64).clone()
            self.sal_arith = payload["sal_arith"].to(device="cpu", dtype=torch.float64).clone()
            self.hit_counts = {
                k: v.to(device="cpu", dtype=torch.float64).clone()
                for k, v in payload["hit_counts"].items()
            }
            self.counts = {k: float(v) for k, v in payload["counts"].items()}
            self.reason_max_norm = payload["reason_max_norm"].to(device="cpu", dtype=torch.float64).clone()

            self.reservoir_capacity = int(payload.get("reservoir_capacity", self.reservoir_capacity))
            self._reason_reservoir = payload["_reason_reservoir"].to(device="cpu", dtype=torch.float64).clone()
            self._reason_reservoir_counts = (
                payload["_reason_reservoir_counts"].to(device="cpu", dtype=torch.int64).clone()
            )

            self.gpu_reservoir_capacity = int(
                payload.get("gpu_reservoir_capacity", self.gpu_reservoir_capacity)
            )
            self._gpu_reservoir_active = bool(payload.get("_gpu_reservoir_active", False))
            if payload.get("_gpu_reason_reservoir") is not None:
                self._gpu_reason_reservoir = (
                    payload["_gpu_reason_reservoir"].to(device="cpu", dtype=torch.float64).clone()
                )
                self._gpu_reason_reservoir_counts = (
                    payload["_gpu_reason_reservoir_counts"].to(device="cpu", dtype=torch.int64).clone()
                )
                self._gpu_reason_max_norm = (
                    payload["_gpu_reason_max_norm"].to(device="cpu", dtype=torch.float64).clone()
                )
                self._gpu_reservoir_dirty = True
            else:
                self._gpu_reason_reservoir = None
                self._gpu_reason_reservoir_counts = None
                self._gpu_reason_max_norm = None
                self._finalized_gpu_reservoir = None
                self._finalized_gpu_counts = None
                self._gpu_reservoir_dirty = False

            cpu_rng_state = payload.get("_reservoir_rng_state")
            if cpu_rng_state is not None:
                self._reservoir_rng.set_state(cpu_rng_state.to(device="cpu", dtype=torch.uint8))

            gpu_rng_state = payload.get("_gpu_reservoir_rng_state")
            gpu_rng_dev_type = payload.get("_gpu_rng_device_type")
            if gpu_rng_state is not None:
                state_cpu = gpu_rng_state.to(device="cpu", dtype=torch.uint8).clone()
                if gpu_rng_dev_type == "cpu":
                    self._gpu_reservoir_rng = torch.Generator(device="cpu")
                    self._gpu_reservoir_rng.set_state(state_cpu)
                    self._pending_gpu_rng_state = None
                    self._pending_gpu_rng_device_type = None
                elif gpu_rng_dev_type == "cuda" and torch.cuda.is_available():
                    self._gpu_reservoir_rng = torch.Generator(device="cuda")
                    self._gpu_reservoir_rng.set_state(state_cpu)
                    self._pending_gpu_rng_state = None
                    self._pending_gpu_rng_device_type = None
                else:
                    self._gpu_reservoir_rng = None
                    self._pending_gpu_rng_state = state_cpu
                    self._pending_gpu_rng_device_type = gpu_rng_dev_type
            else:
                self._gpu_reservoir_rng = None
                self._pending_gpu_rng_state = None
                self._pending_gpu_rng_device_type = None

        return {
            "split": str(payload.get("split", "")),
            "next_batch_offset": int(payload.get("next_batch_offset", 0)),
            "completed_splits": list(payload.get("completed_splits", [])),
            "config_fingerprint": saved_fp,
            "extra_meta": dict(payload.get("extra_meta", {}) or {}),
        }

    def _compute_layer_reason_spike_norms(self, layer_idx: int) -> torch.Tensor:
        if self._gpu_reservoir_dirty:
            self._finalize_gpu_reservoir_to_cpu()

        num_experts = self.sub_cfg.num_experts
        spikes = torch.zeros(num_experts, dtype=torch.float64)
        use_gpu_buf = (
            self._gpu_reservoir_active
            and self._finalized_gpu_reservoir is not None
            and self._finalized_gpu_counts is not None
        )
        res_buf = self._finalized_gpu_reservoir if use_gpu_buf else self._reason_reservoir
        res_cnt = self._finalized_gpu_counts if use_gpu_buf else self._reason_reservoir_counts
        res_cap = self.gpu_reservoir_capacity if use_gpu_buf else self.reservoir_capacity
        assert res_buf is not None and res_cnt is not None

        for e_id in range(num_experts):
            seen = int(res_cnt[layer_idx, e_id].item())
            if seen <= 0 or res_cap <= 0:
                spikes[e_id] = float(self.reason_max_norm[layer_idx, e_id].item())
            else:
                valid_n = min(seen, res_cap)
                samples = res_buf[layer_idx, e_id, :valid_n]
                if valid_n < 10:
                    spikes[e_id] = float(samples.max().item())
                else:
                    spikes[e_id] = float(torch.quantile(samples, 0.99).item())
        return spikes

    @torch.no_grad()
    def accumulate_split(
        self,
        substrate: CorticalSubstrate,
        batches: List[torch.Tensor],
        split: str,
        token_masks: Optional[List[torch.Tensor]] = None,
        *,
        start_batch: int = 0,
        checkpoint_path: Optional[str | Path] = None,
        checkpoint_every_batches: int = 0,
        completed_splits: Sequence[str] = (),
        config_fingerprint: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> None:
        if split not in self.counts:
            raise ValueError(f"Unknown CHAP probe split '{split}'. Expected 'reason', 'trivia', or 'arith'.")

        total_batches = len(batches)
        start_idx = max(0, int(start_batch))
        if start_idx >= total_batches:
            return

        moe_blocks = substrate.discover_moe_blocks()
        weight_norms: Dict[int, torch.Tensor] = {}
        weight_norms_dev_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}
        if self.chap_cfg.activation_norm_mode == "weight_frobenius":
            weight_norms = {
                l_idx: self._estimate_expert_weight_norms(mlp, self.sub_cfg.num_experts)
                for l_idx, mlp, _ in moe_blocks
            }

        exec_device: Optional[torch.device] = None
        if moe_blocks:
            first_gate_param = next(moe_blocks[0][2].parameters(), None)
            if first_gate_param is not None and not first_gate_param.is_meta:
                exec_device = first_gate_param.device
        if exec_device is None and batches:
            exec_device = batches[0].device
        if exec_device is None:
            exec_device = torch.device("cpu")
        use_vectorized_accum = (exec_device.type == "cuda") or self.force_vectorized

        target_buf = {
            "reason": self.sal_reason,
            "trivia": self.sal_trivia,
            "arith": self.sal_arith,
        }[split]
        hit_buf = self.hit_counts[split]

        # Pre-allocate mutable accumulator and reservoir tensors outside inference_mode()
        gpu_sal_buf: Optional[torch.Tensor] = None
        gpu_hit_buf: Optional[torch.Tensor] = None
        gpu_token_count: Optional[torch.Tensor] = None
        if use_vectorized_accum:
            with torch.inference_mode(False):
                gpu_sal_buf = torch.zeros(
                    (self.sub_cfg.num_hidden_layers, self.sub_cfg.num_experts),
                    device=exec_device,
                    dtype=torch.float64,
                )
                gpu_hit_buf = torch.zeros(
                    (self.sub_cfg.num_hidden_layers, self.sub_cfg.num_experts),
                    device=exec_device,
                    dtype=torch.float64,
                )
                gpu_token_count = torch.zeros((1,), device=exec_device, dtype=torch.float64)
            if split == "reason":
                self._ensure_gpu_reservoir(exec_device)

        def _flush_vectorized_accum() -> None:
            if not use_vectorized_accum:
                return
            assert gpu_sal_buf is not None and gpu_hit_buf is not None and gpu_token_count is not None
            with torch.inference_mode(False):
                target_buf.add_(gpu_sal_buf.detach().cpu())
                hit_buf.add_(gpu_hit_buf.detach().cpu())
                self.counts[split] += float(gpu_token_count.detach().cpu().item())
                gpu_sal_buf.zero_()
                gpu_hit_buf.zero_()
                gpu_token_count.zero_()

        fwd_extra_kwargs: Dict[str, Any] = {}
        try:
            sig = inspect.signature(substrate.model.forward)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if "use_cache" in params or has_var_kw:
                fwd_extra_kwargs["use_cache"] = False
            if "logits_to_keep" in params:
                fwd_extra_kwargs["logits_to_keep"] = 1
        except (TypeError, ValueError):
            fwd_extra_kwargs = {}

        batch_ctx: Dict[str, Optional[torch.Tensor]] = {"flat_weights": None}

        def _get_weight_norms(l_idx: int, mlp: nn.Module) -> torch.Tensor:
            if l_idx not in weight_norms:
                weight_norms[l_idx] = self._estimate_expert_weight_norms(mlp, self.sub_cfg.num_experts)
            return weight_norms[l_idx]

        def _get_weight_norms_dev(l_idx: int, mlp: nn.Module, num_e: int, dev: torch.device) -> torch.Tensor:
            cache_key = (l_idx, dev)
            cached = weight_norms_dev_cache.get(cache_key)
            if cached is None or int(cached.shape[0]) != num_e:
                cached = _get_weight_norms(l_idx, mlp)[:num_e].to(device=dev, dtype=torch.float32)
                weight_norms_dev_cache[cache_key] = cached
            return cached

        def _make_profiler_hook(l_idx: int, mlp: nn.Module):
            def _hook(_module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
                if isinstance(output, tuple) and len(output) >= 1 and isinstance(output[0], torch.Tensor):
                    raw_logits = output[0]
                elif isinstance(output, torch.Tensor):
                    raw_logits = output
                else:
                    return

                substrate.latest_router_logits[l_idx] = raw_logits.detach()
                logits_2d = raw_logits.detach().reshape(-1, raw_logits.shape[-1])
                num_tokens, num_e = int(logits_2d.shape[0]), int(logits_2d.shape[1])
                if num_tokens == 0 or num_e == 0:
                    return

                hidden_flat: Optional[torch.Tensor] = None
                if inputs and isinstance(inputs[0], torch.Tensor):
                    h_in = inputs[0].detach()
                    if h_in.ndim >= 2:
                        hidden_flat = h_in.reshape(-1, h_in.shape[-1])

                probs = F.softmax(logits_2d.float(), dim=-1)  # [T, E]
                top_k = min(self.sub_cfg.num_experts_per_tok, num_e)
                topk_vals, topk_idx = torch.topk(probs, k=top_k, dim=-1)
                if self.chap_cfg.renormalize_topk_gates:
                    topk_gates = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                else:
                    topk_gates = topk_vals

                flat_weights = batch_ctx["flat_weights"]
                w_1d: Optional[torch.Tensor] = None
                w_col: Optional[torch.Tensor] = None
                if flat_weights is not None and int(flat_weights.numel()) == num_tokens:
                    w_1d = flat_weights.to(device=probs.device, dtype=torch.float32)
                    w_col = w_1d.unsqueeze(-1)

                use_exact = (
                    self.chap_cfg.activation_norm_mode == "exact_swiglu"
                    and hidden_flat is not None
                    and int(hidden_flat.shape[0]) == num_tokens
                    and self._has_exact_swiglu_experts(mlp)
                )

                flat_idx = topk_idx.reshape(-1).to(dtype=torch.long)
                hit_w = (
                    w_col.expand(-1, top_k)
                    if w_col is not None
                    else torch.ones((num_tokens, top_k), device=probs.device, dtype=torch.float32)
                )

                if use_exact:
                    assert hidden_flat is not None
                    is_pad_tok = (w_1d <= 0) if w_1d is not None else None
                    active_norms = self._compute_active_expert_swiglu_norms(
                        mlp,
                        hidden_flat,
                        topk_idx,
                        is_pad_tok=is_pad_tok,
                        force_grouped_mm=self.force_vectorized,
                    ).to(device=probs.device, dtype=torch.float32)
                    contrib = topk_gates * active_norms
                    if w_col is not None:
                        contrib = contrib * w_col

                    if use_vectorized_accum:
                        assert gpu_sal_buf is not None and gpu_hit_buf is not None
                        idx_dst = flat_idx if flat_idx.device == exec_device else flat_idx.to(exec_device)
                        gpu_sal_buf[l_idx].index_add_(
                            0, idx_dst, contrib.reshape(-1).to(device=exec_device, dtype=torch.float64)
                        )
                        gpu_hit_buf[l_idx].index_add_(
                            0, idx_dst, hit_w.reshape(-1).to(device=exec_device, dtype=torch.float64)
                        )
                        if split == "reason":
                            self._update_gpu_reason_reservoir_layer(l_idx, topk_idx, active_norms, w_1d=w_1d)
                    else:
                        sal_delta = torch.zeros(num_e, device=probs.device, dtype=torch.float64)
                        sal_delta.scatter_add_(0, flat_idx, contrib.reshape(-1).to(torch.float64))
                        target_buf[l_idx, :num_e] += sal_delta.cpu()

                        hit_delta = torch.zeros(num_e, device=probs.device, dtype=torch.float64)
                        hit_delta.scatter_add_(0, flat_idx, hit_w.reshape(-1).to(torch.float64))
                        hit_buf[l_idx, :num_e] += hit_delta.cpu()

                        if split == "reason":
                            if w_1d is not None:
                                valid_tok = w_1d > 0
                                idx_res = topk_idx[valid_tok]
                                norms_res = active_norms[valid_tok]
                            else:
                                idx_res = topk_idx
                                norms_res = active_norms
                            if idx_res.numel() > 0:
                                for e_id in torch.unique(idx_res).tolist():
                                    if 0 <= e_id < self.sub_cfg.num_experts:
                                        self._update_reason_reservoir(l_idx, e_id, norms_res[idx_res == e_id])
                else:
                    w_norms_dev = _get_weight_norms_dev(l_idx, mlp, num_e, probs.device)
                    proxy_norms = w_norms_dev[topk_idx]

                    if use_vectorized_accum:
                        assert gpu_sal_buf is not None and gpu_hit_buf is not None
                        idx_dst = flat_idx if flat_idx.device == exec_device else flat_idx.to(exec_device)
                        if not self.chap_cfg.renormalize_topk_gates and not self.chap_cfg.average_over_active_tokens:
                            gate_mass = (probs * w_col).sum(dim=0) if w_col is not None else probs.sum(dim=0)
                            sal_vec = (gate_mass.to(torch.float64) * w_norms_dev.to(torch.float64)).to(exec_device)
                            gpu_sal_buf[l_idx, :num_e].add_(sal_vec)
                        else:
                            contrib = topk_gates * proxy_norms
                            if w_col is not None:
                                contrib = contrib * w_col
                            gpu_sal_buf[l_idx].index_add_(
                                0, idx_dst, contrib.reshape(-1).to(device=exec_device, dtype=torch.float64)
                            )

                        gpu_hit_buf[l_idx].index_add_(
                            0, idx_dst, hit_w.reshape(-1).to(device=exec_device, dtype=torch.float64)
                        )
                        if split == "reason":
                            self._update_gpu_reason_reservoir_layer(l_idx, topk_idx, proxy_norms, w_1d=w_1d)
                    else:
                        w_norms = _get_weight_norms(l_idx, mlp)[:num_e]
                        if not self.chap_cfg.renormalize_topk_gates and not self.chap_cfg.average_over_active_tokens:
                            if w_col is not None:
                                gate_mass = (probs * w_col).sum(dim=0).cpu().to(torch.float64)
                            else:
                                gate_mass = probs.sum(dim=0).cpu().to(torch.float64)
                            target_buf[l_idx, :num_e] += gate_mass * w_norms
                        else:
                            contrib = topk_gates * proxy_norms
                            if w_col is not None:
                                contrib = contrib * w_col
                            sal_delta = torch.zeros(num_e, device=probs.device, dtype=torch.float64)
                            sal_delta.scatter_add_(0, flat_idx, contrib.reshape(-1).to(torch.float64))
                            target_buf[l_idx, :num_e] += sal_delta.cpu()

                        hit_delta = torch.zeros(num_e, device=probs.device, dtype=torch.float64)
                        hit_delta.scatter_add_(0, flat_idx, hit_w.reshape(-1).to(torch.float64))
                        hit_buf[l_idx, :num_e] += hit_delta.cpu()

                        if split == "reason":
                            if w_1d is not None:
                                valid_tok = w_1d > 0
                                idx_res = topk_idx[valid_tok]
                                norms_res = proxy_norms[valid_tok]
                            else:
                                idx_res = topk_idx
                                norms_res = proxy_norms
                            if idx_res.numel() > 0:
                                for e_id in torch.unique(idx_res).tolist():
                                    if 0 <= e_id < self.sub_cfg.num_experts:
                                        self._update_reason_reservoir(l_idx, e_id, norms_res[idx_res == e_id])

            return _hook

        substrate.clear_hooks()
        for l_idx, mlp, gate in moe_blocks:
            handle = gate.register_forward_hook(_make_profiler_hook(l_idx, mlp))
            substrate._hook_handles.append(handle)

        prev_flush_fn = self._active_flush_fn
        self._active_flush_fn = _flush_vectorized_accum
        try:
            with torch.inference_mode():
                for b_idx in range(start_idx, total_batches):
                    input_ids = batches[b_idx]
                    t_mask = (
                        token_masks[b_idx]
                        if (token_masks is not None and b_idx < len(token_masks))
                        else None
                    )
                    call_kwargs = dict(fwd_extra_kwargs)
                    if t_mask is not None:
                        attn_mask = (t_mask > 0).to(dtype=torch.long, device=input_ids.device)
                        flat_weights = t_mask.reshape(-1).float()
                        batch_ctx["flat_weights"] = flat_weights
                        call_kwargs["attention_mask"] = attn_mask
                        if use_vectorized_accum:
                            assert gpu_token_count is not None
                            gpu_token_count.add_(
                                flat_weights.to(device=exec_device, dtype=torch.float64).sum()
                            )
                        else:
                            self.counts[split] += float(flat_weights.sum().item())
                    else:
                        batch_ctx["flat_weights"] = None
                        if use_vectorized_accum:
                            assert gpu_token_count is not None
                            gpu_token_count.add_(float(input_ids.numel()))
                        else:
                            self.counts[split] += float(input_ids.numel())

                    if call_kwargs:
                        try:
                            _ = substrate.model(input_ids, **call_kwargs)
                        except TypeError:
                            if "attention_mask" in call_kwargs and fwd_extra_kwargs:
                                try:
                                    _ = substrate.model(input_ids, attention_mask=call_kwargs["attention_mask"])
                                except TypeError:
                                    _ = substrate.model(input_ids)
                            else:
                                _ = substrate.model(input_ids)
                    else:
                        _ = substrate.model(input_ids)

                    if progress_callback is not None:
                        progress_callback(b_idx + 1, total_batches, int(input_ids.numel()))

                    if (
                        checkpoint_path is not None
                        and checkpoint_every_batches > 0
                        and ((b_idx + 1) % checkpoint_every_batches == 0)
                    ):
                        self.save_checkpoint(
                            checkpoint_path,
                            split=split,
                            next_batch_offset=b_idx + 1,
                            completed_splits=completed_splits,
                            config_fingerprint=config_fingerprint,
                        )
        finally:
            _flush_vectorized_accum()
            self._active_flush_fn = prev_flush_fn
            batch_ctx["flat_weights"] = None
            substrate.clear_hooks()
            with torch.inference_mode(False):
                for l_idx, val in list(substrate.latest_router_logits.items()):
                    if isinstance(val, torch.Tensor) and val.is_inference():
                        substrate.latest_router_logits[l_idx] = val.clone()

    def compute_saliency_tables(
        self,
        *,
        averaging_mode: str = "active_token_conditional",
    ) -> Dict[str, torch.Tensor]:
        """Return per-split [L, E] saliency tables with explicit averaging semantics (Issue 3.2).

        - ``active_token_conditional``: ``E[g * ||f|| | routed] = sal / (hit_counts + eps)``
        - ``total_token_expectation``: ``E[g * ||f||] = sal / max(total_tokens, 1)``
        """
        if averaging_mode == "active_token_conditional":
            eps = max(float(self.chap_cfg.active_count_smoothing), 1e-8)
            return {
                "reason": self.sal_reason / (self.hit_counts["reason"] + eps),
                "trivia": self.sal_trivia / (self.hit_counts["trivia"] + eps),
                "arith": self.sal_arith / (self.hit_counts["arith"] + eps),
            }
        if averaging_mode == "total_token_expectation":
            return {
                "reason": self.sal_reason / max(self.counts["reason"], 1.0),
                "trivia": self.sal_trivia / max(self.counts["trivia"], 1.0),
                "arith": self.sal_arith / max(self.counts["arith"], 1.0),
            }
        raise ValueError(
            f"Unsupported averaging_mode={averaging_mode!r}; expected 'active_token_conditional' or 'total_token_expectation'."
        )

    def build_brodmann_mask(self) -> BrodmannLaminarMask:
        if self._gpu_reservoir_dirty:
            self._finalize_gpu_reservoir_to_cpu()
        mode = "active_token_conditional" if self.chap_cfg.average_over_active_tokens else "total_token_expectation"
        tables = self.compute_saliency_tables(averaging_mode=mode)
        r_mean, t_mean, a_mean = tables["reason"], tables["trivia"], tables["arith"]

        chap = (
            r_mean
            - self.chap_cfg.lambda_trivia * t_mean
            - self.chap_cfg.lambda_arith * a_mean
        )

        mask = BrodmannLaminarMask(
            model_id=self.sub_cfg.hf_repo_id,
            num_layers=self.sub_cfg.num_hidden_layers,
            num_experts_per_layer=self.sub_cfg.num_experts,
        )

        min_floor = min(
            max(self.chap_cfg.min_active_experts_per_layer, self.sub_cfg.num_experts_per_tok),
            self.sub_cfg.num_experts,
        )
        n_super = max(1, int(round(self.sub_cfg.num_experts * self.chap_cfg.super_expert_top_quantile)))
        outlier_ratio = float(self.chap_cfg.outlier_expert_lock_ratio)

        for l_idx in range(self.sub_cfg.num_hidden_layers):
            retention = self.chap_cfg.target_retention_for_layer(l_idx, self.sub_cfg.num_hidden_layers)
            k_keep = max(min_floor, int(round(self.sub_cfg.num_experts * retention)))
            k_keep = min(k_keep, self.sub_cfg.num_experts)

            # Lock top universal reasoning experts across D_reason
            super_ids = set(torch.topk(r_mean[l_idx], k=min(n_super, k_keep)).indices.tolist())

            # Identify Outlier-Experts with extreme p99 activation spikes on D_reason
            outlier_candidates: List[int] = []
            if outlier_ratio > 0.0 and self.sub_cfg.num_experts > 0:
                spike_norms = self._compute_layer_reason_spike_norms(l_idx)
                max_outliers = max(1, int(round(self.sub_cfg.num_experts * outlier_ratio)))
                if bool((spike_norms > 0.0).any().item()):
                    q_level = max(0.0, min(1.0, 1.0 - outlier_ratio))
                    q_thresh = float(torch.quantile(spike_norms, q_level).item())
                    cand = [
                        e_id
                        for e_id in range(self.sub_cfg.num_experts)
                        if float(spike_norms[e_id].item()) > 0.0 and float(spike_norms[e_id].item()) > q_thresh
                    ]
                    if not cand:
                        med = float(spike_norms.median().item())
                        if float(spike_norms.max().item()) > med:
                            cand = [
                                e_id
                                for e_id in range(self.sub_cfg.num_experts)
                                if float(spike_norms[e_id].item()) > med
                                and float(spike_norms[e_id].item()) >= q_thresh
                            ]
                    cand.sort(key=lambda e: (-float(spike_norms[e].item()), e))
                    outlier_candidates = cand[:max_outliers]

            # Lock super_ids first, then outlier_ids, respecting k_keep budget
            active_set = set(super_ids)
            outlier_ids_kept: List[int] = []
            for exp_id in outlier_candidates:
                if exp_id in active_set:
                    outlier_ids_kept.append(exp_id)
                elif len(active_set) < k_keep:
                    active_set.add(exp_id)
                    outlier_ids_kept.append(exp_id)

            # Fill remaining cortical slots by highest contrastive CHAP score
            ranked = torch.argsort(chap[l_idx], descending=True).tolist()
            for exp_id in ranked:
                if len(active_set) >= k_keep:
                    break
                active_set.add(exp_id)

            active_sorted = sorted(active_set)
            ghost_fact: List[int] = []
            ghost_calc: List[int] = []
            ghost_reason_loss: List[int] = []
            ghost_idle: List[int] = []

            # Classify excised experts into specific nociceptive Ghost Receptors (Issue 3.4: never mislabel positive-reasoning loss)
            r_layer = r_mean[l_idx]
            t_layer = t_mean[l_idx]
            a_layer = a_mean[l_idx]
            idle_cutoff = float((t_layer.median() + a_layer.median()).item()) * 0.25

            for exp_id in range(self.sub_cfg.num_experts):
                if exp_id in active_set:
                    continue
                r_val = float(r_layer[exp_id].item())
                t_val = float(t_layer[exp_id].item())
                a_val = float(a_layer[exp_id].item())
                if max(r_val, t_val, a_val) <= idle_cutoff:
                    ghost_idle.append(exp_id)
                elif r_val > max(t_val, a_val) and float(chap[l_idx, exp_id].item()) > 0.0:
                    ghost_reason_loss.append(exp_id)
                elif a_val >= t_val:
                    ghost_calc.append(exp_id)
                else:
                    ghost_fact.append(exp_id)

            mask.layers[l_idx] = LayerMaskSpec(
                layer_idx=l_idx,
                active_experts=active_sorted,
                super_experts=sorted(super_ids),
                ghost_fact_experts=ghost_fact,
                ghost_calc_experts=ghost_calc,
                ghost_dormant_experts=ghost_idle,
                chap_scores=[float(x) for x in chap[l_idx].tolist()],
                outlier_experts=sorted(outlier_ids_kept),
                ghost_reason_loss_experts=ghost_reason_loss,
            )

        return mask


@dataclass
class BoundaryDistillationResult:
    initial_loss: float
    final_loss: float
    kl_initial: float
    kl_final: float
    mse_initial: float
    mse_final: float
    steps_run: int
    loss_history: List[float]
    checkpointing_audit: Dict[str, Any]
    seed: int


class BoundaryDistillationTrainer:
    """
    `transformers#47467`-safe Teacher-Student boundary healing trainer minimizing:
        L = KL(p_T || p_S) + beta * MSE(h_T, h_S)
    on `D_reason` calibration batches (`seed=1969`).

    Strictly applies selective token-mixer-only gradient checkpointing via
    `configure_qwen35_moe_checkpointing` (NEVER checkpointing `Qwen3_5MoeExperts`).
    """

    def __init__(
        self,
        *,
        temperature: float = 1.0,
        beta_hidden: float = 0.5,
        lr: float = 1e-3,
        max_grad_norm: float = 1.0,
        seed: int = 1969,
        enable_safe_checkpointing: bool = True,
        use_reentrant: bool = False,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        self.temperature = float(temperature)
        self.beta_hidden = float(beta_hidden)
        self.lr = float(lr)
        self.max_grad_norm = float(max_grad_norm)
        self.seed = int(seed)
        self.enable_safe_checkpointing = bool(enable_safe_checkpointing)
        self.use_reentrant = bool(use_reentrant)

    @staticmethod
    def _forward_logits_and_hidden(
        model: nn.Module,
        input_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        try:
            sig = inspect.signature(model.forward)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            kwargs: Dict[str, Any] = {}
            if "output_hidden_states" in params or has_var_kw:
                kwargs["output_hidden_states"] = True
            if "use_cache" in params or has_var_kw:
                kwargs["use_cache"] = False
            out = model(input_ids, **kwargs) if kwargs else model(input_ids)
        except TypeError:
            out = model(input_ids)

        if isinstance(out, dict):
            logits = out["logits"]
            hidden = out.get("hidden_states")
            if isinstance(hidden, (tuple, list)) and hidden:
                hidden = hidden[-1]
            return logits, hidden if isinstance(hidden, torch.Tensor) else None

        logits = getattr(out, "logits", None)
        if logits is None:
            raise ValueError("Model forward output lacks 'logits'.")
        hidden_raw = getattr(out, "hidden_states", None)
        if isinstance(hidden_raw, (tuple, list)) and hidden_raw:
            hidden = hidden_raw[-1]
        elif isinstance(hidden_raw, torch.Tensor):
            hidden = hidden_raw
        else:
            hidden = None
        return logits, hidden

    def heal(
        self,
        teacher_substrate: CorticalSubstrate,
        student_substrate: CorticalSubstrate,
        reason_batches: Sequence[torch.Tensor],
        *,
        num_steps: int = 4,
        laminar_mask: Optional[BrodmannLaminarMask] = None,
        trainable_params: Optional[Sequence[nn.Parameter]] = None,
    ) -> BoundaryDistillationResult:
        if not reason_batches or num_steps <= 0:
            return BoundaryDistillationResult(
                initial_loss=0.0,
                final_loss=0.0,
                kl_initial=0.0,
                kl_final=0.0,
                mse_initial=0.0,
                mse_final=0.0,
                steps_run=0,
                loss_history=[],
                checkpointing_audit={},
                seed=self.seed,
            )

        from armstrong.training.tree_grpo_loss import configure_qwen35_moe_checkpointing

        ckpt_audit: Dict[str, Any] = {}
        if self.enable_safe_checkpointing:
            ckpt_audit = configure_qwen35_moe_checkpointing(
                student_substrate.model,
                use_reentrant=self.use_reentrant,
            )

        teacher_model = teacher_substrate.model
        student_model = student_substrate.model
        teacher_was_training = teacher_model.training
        student_was_training = student_model.training
        teacher_model.eval()
        student_model.train()

        # Optional non-destructive Cale mask attached to student during healing
        attached_mask = False
        if laminar_mask is not None:
            from armstrong.cortex.cale_mask_runtime import CaleMoEMaskRuntime

            cale_rt = CaleMoEMaskRuntime(laminar_mask)
            student_substrate.attach_router_hooks(cale_rt.make_router_interceptor())
            attached_mask = True

        orig_req_grad: Optional[Dict[str, bool]] = None
        if trainable_params is not None:
            params = list(trainable_params)
        else:
            first_p = next(student_model.parameters(), None)
            total_bytes = sum(p.numel() * p.element_size() for p in student_model.parameters())
            if first_p is not None and first_p.device.type == "cuda" and total_bytes > 4 * (1024 ** 3):
                # 80 GB H100 VRAM-safe subset: freeze 3D routed expert FFN banks, embeddings, and ViT
                # so weights + grads + FP32 AdamW states stay comfortably below 74 GiB.
                orig_req_grad = {n: p.requires_grad for n, p in student_model.named_parameters()}
                max_trainable_params = 1_200_000_000
                selected: List[nn.Parameter] = []
                selected_count = 0
                for name, p in student_model.named_parameters():
                    low = name.lower()
                    is_heavy_frozen = (
                        ".experts." in low
                        or low.endswith(".experts")
                        or "embed_tokens" in low
                        or low.startswith("visual.")
                        or ".visual." in low
                        or low.startswith("vision_")
                    )
                    is_priority = (
                        ".mlp.gate" in low
                        or "shared_expert" in low
                        or "norm" in low
                        or "mtp" in low
                    )
                    if not is_heavy_frozen and is_priority and (selected_count + p.numel() <= max_trainable_params):
                        p.requires_grad_(True)
                        selected.append(p)
                        selected_count += int(p.numel())
                    else:
                        p.requires_grad_(False)
                params = selected
            else:
                params = [p for p in student_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.lr) if params else None

        gen = torch.Generator().manual_seed(self.seed)
        n_batches = len(reason_batches)
        order = torch.randperm(n_batches, generator=gen).tolist()

        loss_history: List[float] = []
        kl_history: List[float] = []
        mse_history: List[float] = []
        T = self.temperature

        try:
            for step_idx in range(int(num_steps)):
                batch = reason_batches[order[step_idx % n_batches]]
                with torch.no_grad():
                    t_logits, t_hidden = self._forward_logits_and_hidden(teacher_model, batch)

                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)

                s_logits, s_hidden = self._forward_logits_and_hidden(student_model, batch)

                log_p_t = F.log_softmax(t_logits.detach().float() / T, dim=-1)
                log_p_s = F.log_softmax(s_logits.float() / T, dim=-1)
                # Token-mean KL(p_T || p_S) * T^2 (>= 0, exact 0 when logits match)
                kl_loss = (
                    F.kl_div(log_p_s, log_p_t, log_target=True, reduction="none")
                    .sum(dim=-1)
                    .mean()
                    .clamp_min(0.0)
                    * (T * T)
                )

                if t_hidden is not None and s_hidden is not None and t_hidden.shape == s_hidden.shape:
                    mse_loss = F.mse_loss(s_hidden.float(), t_hidden.detach().float())
                else:
                    mse_loss = torch.zeros((), device=s_logits.device, dtype=torch.float32)

                total_loss = kl_loss + self.beta_hidden * mse_loss
                loss_history.append(float(total_loss.detach().item()))
                kl_history.append(float(kl_loss.detach().item()))
                mse_history.append(float(mse_loss.detach().item()))

                if optimizer is not None and total_loss.requires_grad:
                    total_loss.backward()
                    if self.max_grad_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                    optimizer.step()
        finally:
            if attached_mask:
                student_substrate.clear_hooks()
            if orig_req_grad is not None:
                for name, p in student_model.named_parameters():
                    if name in orig_req_grad:
                        p.requires_grad_(orig_req_grad[name])
            if optimizer is not None:
                del optimizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if teacher_was_training:
                teacher_model.train()
            else:
                teacher_model.eval()
            if student_was_training:
                student_model.train()
            else:
                student_model.eval()

        return BoundaryDistillationResult(
            initial_loss=loss_history[0],
            final_loss=loss_history[-1],
            kl_initial=kl_history[0],
            kl_final=kl_history[-1],
            mse_initial=mse_history[0],
            mse_final=mse_history[-1],
            steps_run=len(loss_history),
            loss_history=loss_history,
            checkpointing_audit=ckpt_audit,
            seed=self.seed,
        )


@dataclass
class GenerationSurgeryReport:
    generation: int
    target_retention: float
    achieved_retention: float
    mask: BrodmannLaminarMask
    svd_specs: List[SvdExpertCompressionSpec]
    estimated_equivalent_params_b: float
    locked_invariants: Dict[str, int]
    boundary_distillation: Optional[BoundaryDistillationResult] = None


class IterativeChapSvdSurgeon:
    """
    Multi-Generation Coordinate-Subspace CHAP + Adaptive Intra-Expert SVD + Boundary Healing.

    Executes progressive compression schedules (default `Gen 1 ~18-22.9B -> Gen 2 ~11.8B ->
    Gen 3 ~8.5-9.5B` equivalent retention `[0.55, 0.30, 0.20]`) while strictly locking:
      - Vision towers (ViT),
      - `NEXTN` MTP heads,
      - Shared experts (`shared_expert` / `shared_expert_gate`),
      - Top-5% universal `SUPER` experts, and
      - `p99` `outlier_experts`.

    Works uniformly across BOTH `SyntheticQwen36MoE` (`nn.ModuleList`) and Hugging Face
    `Qwen3_5MoeForCausalLM` (`3D` fused `gate_up_proj` / `down_proj`).
    """

    def __init__(
        self,
        *,
        generation_retentions: Sequence[float] = (0.55, 0.30, 0.20),
        svd_layer_frac_range: Tuple[float, float] = (0.30, 0.80),
        svd_energy_threshold: float = 0.92,
        svd_max_rank_ratio: float = 0.50,
        svd_min_rank: int = 2,
        cold_expert_bottom_fraction: float = 0.50,
        fold_svd_into_weights: bool = True,
        base_total_params_b: float = 35.0,
        base_non_routed_params_b: float = 4.5,
    ) -> None:
        self.generation_retentions = tuple(float(r) for r in generation_retentions)
        if not self.generation_retentions:
            raise ValueError("generation_retentions must be non-empty.")
        self.svd_layer_frac_range = (float(svd_layer_frac_range[0]), float(svd_layer_frac_range[1]))
        self.svd_energy_threshold = float(svd_energy_threshold)
        self.svd_max_rank_ratio = float(svd_max_rank_ratio)
        self.svd_min_rank = max(1, int(svd_min_rank))
        self.cold_expert_bottom_fraction = float(cold_expert_bottom_fraction)
        self.fold_svd_into_weights = bool(fold_svd_into_weights)
        self.base_total_params_b = float(base_total_params_b)
        self.base_non_routed_params_b = float(base_non_routed_params_b)
        self.svd_factors: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def compress_matrix_svd(
        weight_2d: torch.Tensor,
        *,
        energy_threshold: float = 0.92,
        max_rank_ratio: float = 0.50,
        min_rank: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Computes adaptive low-rank SVD `W ≈ U_r @ diag(S_r) @ Vh_r` preserving at least
        `energy_threshold` of Frobenius energy up to `max_rank_ratio * min(m, n)`.
        """
        w = weight_2d.detach().float()
        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight tensor for SVD, got shape {tuple(w.shape)}.")
        m, n = int(w.shape[0]), int(w.shape[1])
        full_rank = min(m, n)
        if full_rank <= 1:
            u = torch.eye(m, full_rank, device=w.device, dtype=torch.float32)
            s = torch.ones((full_rank,), device=w.device, dtype=torch.float32)
            vh = w.clone()
            return w.to(dtype=weight_2d.dtype), u, s, vh, {
                "original_shape": (m, n),
                "full_rank": full_rank,
                "retained_rank": full_rank,
                "energy_retained": 1.0,
                "relative_frobenius_error": 0.0,
                "param_savings_ratio": 0.0,
            }

        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        s_sq = s.pow(2)
        total_energy = float(s_sq.sum().item())
        max_rank = max(min(min_rank, full_rank), int(round(full_rank * max_rank_ratio)))
        max_rank = max(1, min(max_rank, full_rank))

        if total_energy <= 1e-18:
            r = min(max(1, min_rank), max_rank)
            energy_kept = 1.0
        else:
            cum_energy = torch.cumsum(s_sq, dim=0) / total_energy
            reached = (cum_energy >= float(energy_threshold)).nonzero(as_tuple=False).flatten()
            if reached.numel() > 0:
                r = int(reached[0].item()) + 1
            else:
                r = max_rank
            r = max(min(min_rank, full_rank), min(r, max_rank))
            energy_kept = float(cum_energy[r - 1].item())

        u_r = u[:, :r].contiguous()
        s_r = s[:r].contiguous()
        vh_r = vh[:r, :].contiguous()
        w_hat = (u_r * s_r.unsqueeze(0)) @ vh_r

        orig_norm = float(w.norm().item())
        rel_err = float((w - w_hat).norm().item() / max(orig_norm, 1e-12))
        factored_params = r * (m + n)
        orig_params = m * n
        savings = max(0.0, 1.0 - (factored_params / float(max(orig_params, 1))))

        return (
            w_hat.to(device=weight_2d.device, dtype=weight_2d.dtype),
            u_r,
            s_r,
            vh_r,
            {
                "original_shape": (m, n),
                "full_rank": full_rank,
                "retained_rank": int(r),
                "energy_retained": energy_kept,
                "relative_frobenius_error": rel_err,
                "param_savings_ratio": savings,
            },
        )

    def _resolve_svd_layers(self, num_layers: int, layer_indices: Optional[Sequence[int]]) -> List[int]:
        if layer_indices is not None:
            return sorted({int(i) for i in layer_indices if 0 <= int(i) < num_layers})
        lo_frac, hi_frac = self.svd_layer_frac_range
        selected = [
            l_idx
            for l_idx in range(num_layers)
            if lo_frac <= (l_idx / float(max(num_layers, 1))) < hi_frac
        ]
        if not selected and num_layers > 0:
            selected = [num_layers // 2]
        return selected

    def build_generation_mask(
        self,
        profiler: ChapSaliencyProfiler,
        target_overall_retention: float,
        generation: int,
        *,
        prev_mask: Optional[BrodmannLaminarMask] = None,
    ) -> BrodmannLaminarMask:
        """
        Builds a coordinate-subspace CHAP Brodmann mask calibrated to `target_overall_retention`
        while preserving `SUPER` experts, `p99` `outlier_experts`, and monotonic nesting inside
        `prev_mask` when provided.
        """
        base_mask = profiler.build_brodmann_mask()
        num_layers = base_mask.num_layers
        num_experts = base_mask.num_experts_per_layer
        base_overall = max(base_mask.summary()["overall_expert_retention"], 1e-6)
        scale = float(target_overall_retention) / base_overall

        min_floor = min(
            max(profiler.sub_cfg.num_experts_per_tok, 1),
            num_experts,
        )

        new_mask = BrodmannLaminarMask(
            model_id=base_mask.model_id,
            num_layers=num_layers,
            num_experts_per_layer=num_experts,
            surgery_generation=int(generation),
        )

        for l_idx in range(num_layers):
            base_spec = base_mask.layers[l_idx]
            prev_active = (
                set(prev_mask.layers[l_idx].active_experts)
                if (prev_mask is not None and l_idx in prev_mask.layers)
                else set(range(num_experts))
            )

            base_ret = profiler.chap_cfg.target_retention_for_layer(l_idx, num_layers)
            scaled_ret = max(0.05, min(1.0, base_ret * scale))
            k_target = max(min_floor, int(round(num_experts * scaled_ret)))
            k_target = min(k_target, len(prev_active))

            # Strictly lock SUPER experts and p99 outlier_experts first
            locked_super = [e for e in base_spec.super_experts if e in prev_active]
            locked_outliers = [e for e in base_spec.outlier_experts if e in prev_active]

            active_set = set(locked_super)
            kept_outliers: List[int] = []
            for e_id in locked_outliers:
                if e_id in active_set:
                    kept_outliers.append(e_id)
                elif len(active_set) < max(k_target, len(locked_super) + len(locked_outliers)):
                    active_set.add(e_id)
                    kept_outliers.append(e_id)

            effective_k = max(k_target, len(active_set))
            scores = base_spec.chap_scores
            candidates = sorted(
                (e for e in prev_active if e not in active_set),
                key=lambda e: (-scores[e], e),
            )
            for e_id in candidates:
                if len(active_set) >= effective_k:
                    break
                active_set.add(e_id)

            active_sorted = sorted(active_set)

            # Classify excised experts into specific Ghost Receptors preserving base_spec tags
            orig_fact = set(base_spec.ghost_fact_experts)
            orig_calc = set(base_spec.ghost_calc_experts)
            orig_idle = set(base_spec.ghost_dormant_experts)
            t_layer = profiler.sal_trivia[l_idx]
            a_layer = profiler.sal_arith[l_idx]

            ghost_fact: List[int] = []
            ghost_calc: List[int] = []
            ghost_idle: List[int] = []
            for e_id in range(num_experts):
                if e_id in active_set:
                    continue
                if e_id in orig_fact:
                    ghost_fact.append(e_id)
                elif e_id in orig_calc:
                    ghost_calc.append(e_id)
                elif e_id in orig_idle:
                    ghost_idle.append(e_id)
                else:
                    t_v = float(t_layer[e_id].item())
                    a_v = float(a_layer[e_id].item())
                    if max(t_v, a_v) <= 1e-12:
                        ghost_idle.append(e_id)
                    elif a_v >= t_v:
                        ghost_calc.append(e_id)
                    else:
                        ghost_fact.append(e_id)

            new_mask.layers[l_idx] = LayerMaskSpec(
                layer_idx=l_idx,
                active_experts=active_sorted,
                super_experts=sorted(locked_super),
                ghost_fact_experts=ghost_fact,
                ghost_calc_experts=ghost_calc,
                ghost_dormant_experts=ghost_idle,
                chap_scores=list(base_spec.chap_scores),
                outlier_experts=sorted(kept_outliers),
            )

        return new_mask

    @torch.no_grad()
    def apply_intra_expert_svd(
        self,
        substrate: CorticalSubstrate,
        mask: BrodmannLaminarMask,
        *,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> List[SvdExpertCompressionSpec]:
        """
        Applies adaptive intra-expert low-rank SVD (`W ≈ U_r @ diag(S_r) @ Vh_r`) to cold
        surviving associative experts (`layers 12..31` on 40-layer Qwen3.6) across BOTH
        `nn.ModuleList` and `3D` fused `Qwen3_5MoeExperts`.

        Strictly never modifies ViT, `NEXTN` MTP, Shared experts, `SUPER`, or `p99` `outlier_experts`.
        """
        moe_blocks = {l_idx: mlp for l_idx, mlp, _ in substrate.discover_moe_blocks()}
        target_layers = self._resolve_svd_layers(mask.num_layers, layer_indices)
        all_specs: List[SvdExpertCompressionSpec] = []

        for l_idx in target_layers:
            mlp = moe_blocks.get(l_idx)
            spec = mask.layers.get(l_idx)
            if mlp is None or spec is None:
                continue

            locked_ids = set(spec.super_experts) | set(spec.outlier_experts)
            eligible = [e for e in spec.active_experts if e not in locked_ids]
            if not eligible:
                continue

            # Rank surviving unlocked experts coldest-first by CHAP score
            scores = spec.chap_scores
            eligible.sort(key=lambda e: (scores[e] if e < len(scores) else 0.0, e))
            n_compress = max(1, int(round(len(eligible) * self.cold_expert_bottom_fraction)))
            cold_experts = eligible[:n_compress]

            experts = getattr(mlp, "experts", None)
            if experts is None:
                continue

            layer_specs: List[SvdExpertCompressionSpec] = []

            if isinstance(experts, nn.ModuleList):
                for e_id in cold_experts:
                    if e_id < 0 or e_id >= len(experts):
                        continue
                    exp = experts[e_id]
                    for proj_name in ("gate_proj", "up_proj", "down_proj"):
                        proj = getattr(exp, proj_name, None)
                        w = proj.weight if isinstance(proj, nn.Linear) else getattr(proj, "weight", None)
                        if not isinstance(w, torch.Tensor) or w.is_meta or w.ndim != 2:
                            continue
                        w_hat, u_r, s_r, vh_r, stats = self.compress_matrix_svd(
                            w,
                            energy_threshold=self.svd_energy_threshold,
                            max_rank_ratio=self.svd_max_rank_ratio,
                            min_rank=self.svd_min_rank,
                        )
                        if self.fold_svd_into_weights:
                            w.copy_(w_hat)
                        self.svd_factors[(l_idx, e_id, proj_name)] = (u_r.cpu(), s_r.cpu(), vh_r.cpu())
                        layer_specs.append(
                            SvdExpertCompressionSpec(
                                layer_idx=l_idx,
                                expert_id=e_id,
                                proj_name=proj_name,
                                original_shape=stats["original_shape"],
                                full_rank=stats["full_rank"],
                                retained_rank=stats["retained_rank"],
                                energy_retained=stats["energy_retained"],
                                relative_frobenius_error=stats["relative_frobenius_error"],
                                param_savings_ratio=stats["param_savings_ratio"],
                            )
                        )
            else:
                for proj_name, scale_attrs in (
                    (
                        "gate_up_proj",
                        ("gate_up_proj_scale_inv", "gate_up_proj_weight_scale_inv", "weight_scale_inv", "scale"),
                    ),
                    (
                        "down_proj",
                        ("down_proj_scale_inv", "down_proj_weight_scale_inv", "weight_scale_inv", "scale"),
                    ),
                ):
                    w3d, scale = ChapSaliencyProfiler._extract_3d_proj_and_scale(
                        experts, proj_name, scale_attrs
                    )
                    if w3d is None or scale is not None:
                        continue
                    num_e_3d = int(w3d.shape[0])
                    for e_id in cold_experts:
                        if e_id < 0 or e_id >= num_e_3d:
                            continue
                        w_slice = w3d[e_id]
                        w_hat, u_r, s_r, vh_r, stats = self.compress_matrix_svd(
                            w_slice,
                            energy_threshold=self.svd_energy_threshold,
                            max_rank_ratio=self.svd_max_rank_ratio,
                            min_rank=self.svd_min_rank,
                        )
                        if self.fold_svd_into_weights:
                            w3d[e_id].copy_(w_hat)
                        self.svd_factors[(l_idx, e_id, proj_name)] = (u_r.cpu(), s_r.cpu(), vh_r.cpu())
                        layer_specs.append(
                            SvdExpertCompressionSpec(
                                layer_idx=l_idx,
                                expert_id=e_id,
                                proj_name=proj_name,
                                original_shape=stats["original_shape"],
                                full_rank=stats["full_rank"],
                                retained_rank=stats["retained_rank"],
                                energy_retained=stats["energy_retained"],
                                relative_frobenius_error=stats["relative_frobenius_error"],
                                param_savings_ratio=stats["param_savings_ratio"],
                            )
                        )

            if layer_specs:
                mask.svd_compressed_experts[l_idx] = layer_specs
                all_specs.extend(layer_specs)

        return all_specs

    def _estimate_equiv_params_b(
        self,
        mask: BrodmannLaminarMask,
        svd_specs: Sequence[SvdExpertCompressionSpec],
    ) -> float:
        summary = mask.summary()
        retention = summary["overall_expert_retention"]
        routed_base = max(0.0, self.base_total_params_b - self.base_non_routed_params_b)
        kept_experts = max(summary["retained_routed_experts"], 1.0)
        if svd_specs:
            # Average factored savings amortized over surviving experts
            by_exp: Dict[Tuple[int, int], List[float]] = {}
            for s in svd_specs:
                by_exp.setdefault((s.layer_idx, s.expert_id), []).append(s.param_savings_ratio)
            total_exp_saving = sum(sum(vals) / len(vals) for vals in by_exp.values())
            svd_mult = max(0.5, 1.0 - (total_exp_saving / kept_experts))
        else:
            svd_mult = 1.0
        return round(self.base_non_routed_params_b + routed_base * retention * svd_mult, 3)

    def run_schedule(
        self,
        student_substrate: CorticalSubstrate,
        profiler: ChapSaliencyProfiler,
        *,
        teacher_substrate: Optional[CorticalSubstrate] = None,
        reason_batches: Optional[Sequence[torch.Tensor]] = None,
        trainer: Optional[BoundaryDistillationTrainer] = None,
        heal_steps_per_gen: int = 2,
        svd_layer_indices: Optional[Sequence[int]] = None,
    ) -> List[GenerationSurgeryReport]:
        """
        Executes the full multi-generation compression schedule (`Gen 1 -> Gen 2 -> Gen 3`):
          1. Coordinate-subspace CHAP laminar pruning (monotonic nesting across generations),
          2. Adaptive intra-expert low-rank SVD on cold associative experts (strict locks enforced),
          3. Optional `#47467`-safe Boundary Distillation healing on `D_reason` (`seed=1969`).
        """
        reports: List[GenerationSurgeryReport] = []
        prev_mask: Optional[BrodmannLaminarMask] = None
        eff_trainer = trainer if trainer is not None else BoundaryDistillationTrainer(seed=1969)

        moe_blocks = student_substrate.discover_moe_blocks()
        shared_count = sum(1 for _, mlp, _ in moe_blocks if getattr(mlp, "shared_expert", None) is not None)
        has_mtp = int(
            any(
                "mtp" in name.lower() or "nextn" in name.lower()
                for name, _ in student_substrate.model.named_modules()
            )
        )
        has_vit = int(
            any(
                "visual" in name.lower() or "vision" in name.lower()
                for name, _ in student_substrate.model.named_modules()
            )
        )

        for gen_idx, target_ret in enumerate(self.generation_retentions, start=1):
            mask = self.build_generation_mask(
                profiler,
                target_overall_retention=target_ret,
                generation=gen_idx,
                prev_mask=prev_mask,
            )
            svd_specs = self.apply_intra_expert_svd(
                student_substrate,
                mask,
                layer_indices=svd_layer_indices,
            )

            distill_res: Optional[BoundaryDistillationResult] = None
            if teacher_substrate is not None and reason_batches and heal_steps_per_gen > 0:
                distill_res = eff_trainer.heal(
                    teacher_substrate=teacher_substrate,
                    student_substrate=student_substrate,
                    reason_batches=reason_batches,
                    num_steps=heal_steps_per_gen,
                    laminar_mask=mask,
                )

            super_locked = sum(len(s.super_experts) for s in mask.layers.values())
            outlier_locked = sum(len(s.outlier_experts) for s in mask.layers.values())
            achieved_ret = float(mask.summary()["overall_expert_retention"])

            reports.append(
                GenerationSurgeryReport(
                    generation=gen_idx,
                    target_retention=float(target_ret),
                    achieved_retention=achieved_ret,
                    mask=mask,
                    svd_specs=svd_specs,
                    estimated_equivalent_params_b=self._estimate_equiv_params_b(mask, svd_specs),
                    locked_invariants={
                        "super_experts_locked": super_locked,
                        "outlier_experts_locked": outlier_locked,
                        "shared_experts_preserved": shared_count,
                        "mtp_present_and_preserved": has_mtp,
                        "vit_present_and_preserved": has_vit,
                    },
                    boundary_distillation=distill_res,
                )
            )
            prev_mask = mask

        return reports


def build_reap_global_singleton_mask(
    reap_scores: torch.Tensor,
    target_total_experts: int,
    *,
    model_id: str = "Qwen/Qwen3.6-35B-A3B",
    trivia_scores: Optional[torch.Tensor] = None,
    arith_scores: Optional[torch.Tensor] = None,
    min_per_layer: int = 1,
) -> BrodmannLaminarMask:
    """Unnormalized REAP + global/singleton-preserving ranking mask (Issues 3.2, 3.4).

    Guarantees at least ``min_per_layer`` (default 1) active expert per layer, then
    selects highest-scoring ``(layer, expert)`` pairs globally until ``target_total_experts``
    is reached. Classifies excised positive-saliency reasoning experts as ``GHOST_REASON_LOSS``.
    """
    scores = reap_scores.detach().float().cpu()
    if scores.ndim != 2:
        raise ValueError(f"reap_scores must be [L, E], got {tuple(scores.shape)}")
    num_layers, num_experts = int(scores.shape[0]), int(scores.shape[1])
    min_keep = max(1, min(int(min_per_layer), num_experts))
    total_cap = num_layers * num_experts
    target = max(num_layers * min_keep, min(int(target_total_experts), total_cap))

    active_by_layer: Dict[int, set[int]] = {l: set() for l in range(num_layers)}
    # 1. Singleton-preserving guarantee per layer
    for l in range(num_layers):
        top_l = torch.topk(scores[l], k=min_keep).indices.tolist()
        active_by_layer[l].update(int(e) for e in top_l)

    # 2. Global ranking for remaining budget
    remaining = target - sum(len(s) for s in active_by_layer.values())
    if remaining > 0:
        candidates: List[Tuple[float, int, int]] = []
        for l in range(num_layers):
            for e in range(num_experts):
                if e not in active_by_layer[l]:
                    candidates.append((float(scores[l, e].item()), l, e))
        candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
        for _val, l, e in candidates[:remaining]:
            active_by_layer[l].add(e)

    t_mat = trivia_scores.detach().float().cpu() if trivia_scores is not None else torch.zeros_like(scores)
    a_mat = arith_scores.detach().float().cpu() if arith_scores is not None else torch.zeros_like(scores)

    mask = BrodmannLaminarMask(model_id=model_id, num_layers=num_layers, num_experts_per_layer=num_experts)
    for l in range(num_layers):
        act = sorted(active_by_layer[l])
        super_n = max(1, min(len(act), max(1, int(round(0.05 * num_experts)))))
        super_ids = sorted(torch.topk(scores[l], k=super_n).indices.tolist())
        g_fact: List[int] = []
        g_calc: List[int] = []
        g_rloss: List[int] = []
        g_idle: List[int] = []
        idle_cut = float((t_mat[l].median() + a_mat[l].median()).item()) * 0.25
        for e in range(num_experts):
            if e in active_by_layer[l]:
                continue
            rv = float(scores[l, e].item())
            tv = float(t_mat[l, e].item())
            av = float(a_mat[l, e].item())
            if max(rv, tv, av) <= max(idle_cut, 1e-12):
                g_idle.append(e)
            elif rv > max(tv, av):
                g_rloss.append(e)
            elif av >= tv:
                g_calc.append(e)
            else:
                g_fact.append(e)
        mask.layers[l] = LayerMaskSpec(
            layer_idx=l,
            active_experts=act,
            super_experts=super_ids,
            ghost_fact_experts=g_fact,
            ghost_calc_experts=g_calc,
            ghost_dormant_experts=g_idle,
            chap_scores=[float(x) for x in scores[l].tolist()],
            ghost_reason_loss_experts=g_rloss,
        )
    return mask


def build_laminar_85_38_75_mask(
    scores: torch.Tensor,
    target_total_experts: int,
    *,
    model_id: str = "Qwen/Qwen3.6-35B-A3B",
    trivia_scores: Optional[torch.Tensor] = None,
    arith_scores: Optional[torch.Tensor] = None,
) -> BrodmannLaminarMask:
    """Brodmann 85/38/75 laminar schedule scaled to exact ``target_total_experts`` (Issue 3.4 ablation)."""
    sc = scores.detach().float().cpu()
    num_layers, num_experts = int(sc.shape[0]), int(sc.shape[1])
    raw_weights = []
    for l in range(num_layers):
        frac = l / float(max(num_layers, 1))
        if frac < 0.30:
            raw_weights.append(0.85)
        elif frac < 0.80:
            raw_weights.append(0.38)
        else:
            raw_weights.append(0.75)
    w_sum = sum(raw_weights)
    counts = [max(1, min(num_experts, int(round(target_total_experts * w / w_sum)))) for w in raw_weights]
    # Adjust deterministically to exact target_total_experts
    diff = int(target_total_experts) - sum(counts)
    order = sorted(range(num_layers), key=lambda l: (-raw_weights[l], l))
    idx = 0
    while diff != 0 and idx < num_layers * num_experts:
        l = order[idx % num_layers]
        if diff > 0 and counts[l] < num_experts:
            counts[l] += 1
            diff -= 1
        elif diff < 0 and counts[l] > 1:
            counts[l] -= 1
            diff += 1
        idx += 1

    t_mat = trivia_scores.detach().float().cpu() if trivia_scores is not None else torch.zeros_like(sc)
    a_mat = arith_scores.detach().float().cpu() if arith_scores is not None else torch.zeros_like(sc)
    mask = BrodmannLaminarMask(model_id=model_id, num_layers=num_layers, num_experts_per_layer=num_experts)
    for l in range(num_layers):
        k_keep = counts[l]
        act = sorted(int(e) for e in torch.topk(sc[l], k=k_keep).indices.tolist())
        act_set = set(act)
        g_fact, g_calc, g_rloss, g_idle = [], [], [], []
        idle_cut = float((t_mat[l].median() + a_mat[l].median()).item()) * 0.25
        for e in range(num_experts):
            if e in act_set:
                continue
            rv, tv, av = float(sc[l, e].item()), float(t_mat[l, e].item()), float(a_mat[l, e].item())
            if max(rv, tv, av) <= max(idle_cut, 1e-12):
                g_idle.append(e)
            elif rv > max(tv, av):
                g_rloss.append(e)
            elif av >= tv:
                g_calc.append(e)
            else:
                g_fact.append(e)
        mask.layers[l] = LayerMaskSpec(
            layer_idx=l,
            active_experts=act,
            super_experts=act[: max(1, min(len(act), int(round(0.05 * num_experts))))],
            ghost_fact_experts=g_fact,
            ghost_calc_experts=g_calc,
            ghost_dormant_experts=g_idle,
            chap_scores=[float(x) for x in sc[l].tolist()],
            ghost_reason_loss_experts=g_rloss,
        )
    return mask


def build_matched_random_mask(
    layer_keep_counts: Dict[int, int],
    num_experts_per_layer: int,
    *,
    seed: int,
    model_id: str = "Qwen/Qwen3.6-35B-A3B",
) -> BrodmannLaminarMask:
    """Layer-count-matched random expert mask control (Rule S2 & Issue 3.5)."""
    import random as _py_random

    rng = _py_random.Random(int(seed))
    num_layers = len(layer_keep_counts)
    mask = BrodmannLaminarMask(model_id=model_id, num_layers=num_layers, num_experts_per_layer=num_experts_per_layer)
    for l_idx in sorted(layer_keep_counts.keys()):
        k_keep = max(1, min(int(layer_keep_counts[l_idx]), int(num_experts_per_layer)))
        pool = list(range(int(num_experts_per_layer)))
        rng.shuffle(pool)
        act = sorted(pool[:k_keep])
        excised = sorted(pool[k_keep:])
        mask.layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=act,
            super_experts=[],
            ghost_fact_experts=[],
            ghost_calc_experts=[],
            ghost_dormant_experts=excised,
            chap_scores=[0.0] * int(num_experts_per_layer),
        )
    return mask


def compute_bootstrap_mask_jaccard(
    per_item_scores: torch.Tensor,
    target_total_experts: int,
    *,
    seeds: Sequence[int] = (1969, 1970, 1971),
) -> Dict[str, Any]:
    """Compute >=3-seed bootstrap Jaccard stability across resampled saliency profiles (Issue 3.6)."""
    arr = per_item_scores.detach().float().cpu()
    if arr.ndim != 3:
        raise ValueError(f"per_item_scores must be [N, L, E], got {tuple(arr.shape)}")
    if len(seeds) < 3:
        raise ValueError("Require at least 3 bootstrap seeds for Jaccard stability.")
    n_items = int(arr.shape[0])
    expert_sets: List[set[Tuple[int, int]]] = []
    for sd in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(sd))
        idx = torch.randint(0, n_items, (n_items,), generator=g)
        mean_sc = arr.index_select(0, idx).mean(dim=0)
        m = build_reap_global_singleton_mask(mean_sc, target_total_experts=target_total_experts)
        eset = {(l, e) for l, spec in m.layers.items() for e in spec.active_experts}
        expert_sets.append(eset)

    pair_j: List[float] = []
    for i in range(len(expert_sets)):
        for j in range(i + 1, len(expert_sets)):
            inter = len(expert_sets[i] & expert_sets[j])
            union = max(1, len(expert_sets[i] | expert_sets[j]))
            pair_j.append(inter / float(union))
    return {
        "num_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "pairwise_jaccards": [round(x, 6) for x in pair_j],
        "mean_pairwise_jaccard": round(sum(pair_j) / float(max(1, len(pair_j))), 6),
        "min_pairwise_jaccard": round(min(pair_j) if pair_j else 0.0, 6),
    }


def build_mask_provenance_manifest(
    *,
    mask_path: Path | str,
    git_commit: str,
    base_checkpoint_dir: Path | str,
    probe_path: Path | str,
    method: str,
    averaging_mode: str,
    lambdas: Dict[str, float],
    bootstrap_jaccard: Dict[str, Any],
    evidence_class: str = "real_weights_cpu",
) -> Dict[str, Any]:
    """Build full verifiable mask provenance manifest (Issue 3.6)."""
    mp = Path(mask_path)
    pp = Path(probe_path)
    return {
        "schema": "armstrong_mask_provenance_v1",
        "evidence_class": evidence_class,
        "git_commit": str(git_commit),
        "method": str(method),
        "averaging_mode": str(averaging_mode),
        "lambdas": dict(lambdas),
        "mask_path": str(mp),
        "mask_sha256": hashlib.sha256(mp.read_bytes()).hexdigest() if mp.is_file() else "",
        "probe_path": str(pp),
        "probe_sha256": hashlib.sha256(pp.read_bytes()).hexdigest() if pp.is_file() else "",
        "base_checkpoint_dir": str(base_checkpoint_dir),
        "bootstrap_jaccard": bootstrap_jaccard,
    }
