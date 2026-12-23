from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.config import ChapSurgeryConfig, SubstrateConfig
from armstrong.cortex.substrate import CorticalSubstrate

_STANDARD_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


class GhostType(str, Enum):
    ACTIVE = "ACTIVE"            # Surviving cortical reasoning expert
    SUPER_LOCKED = "SUPER"       # Top-5% universal structural backbone (never pruned)
    GHOST_FACT = "GHOST_FACT"    # Excised trivia/encyclopedic expert -> routes alarm to HippoRAG / Web MCP
    GHOST_CALC = "GHOST_CALC"    # Excised rote arithmetic expert -> routes alarm to SymPy / Python REPL MCP
    GHOST_DORMANT = "GHOST_IDLE" # Low-utilization tail redundancy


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

    @property
    def retention_ratio(self) -> float:
        total = (
            len(self.active_experts)
            + len(self.ghost_fact_experts)
            + len(self.ghost_calc_experts)
            + len(self.ghost_dormant_experts)
        )
        return len(self.active_experts) / max(total, 1)


@dataclass
class BrodmannLaminarMask:
    model_id: str
    num_layers: int
    num_experts_per_layer: int
    layers: Dict[int, LayerMaskSpec] = field(default_factory=dict)
    # Ghost-Receptor router vectors [num_layers, num_experts, hidden_size] stored separately if physically packed
    ghost_router_weights: Optional[torch.Tensor] = None  # type: ignore[name-defined]

    def summary(self) -> Dict[str, float]:
        total_exp = self.num_layers * self.num_experts_per_layer
        kept = sum(len(spec.active_experts) for spec in self.layers.values())
        g_fact = sum(len(spec.ghost_fact_experts) for spec in self.layers.values())
        g_calc = sum(len(spec.ghost_calc_experts) for spec in self.layers.values())
        g_idle = sum(len(spec.ghost_dormant_experts) for spec in self.layers.values())
        locked_outliers = sum(len(spec.outlier_experts) for spec in self.layers.values())
        return {
            "total_routed_experts": float(total_exp),
            "retained_routed_experts": float(kept),
            "overall_expert_retention": kept / max(total_exp, 1),
            "excised_ghost_fact": float(g_fact),
            "excised_ghost_calc": float(g_calc),
            "excised_ghost_dormant": float(g_idle),
            "locked_outlier_experts": float(locked_outliers),
        }

    def save_json(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": self.model_id,
            "num_layers": self.num_layers,
            "num_experts_per_layer": self.num_experts_per_layer,
            "summary": self.summary(),
            "layers": {
                str(k): {
                    "layer_idx": v.layer_idx,
                    "active_experts": v.active_experts,
                    "super_experts": v.super_experts,
                    "outlier_experts": v.outlier_experts,
                    "ghost_fact_experts": v.ghost_fact_experts,
                    "ghost_calc_experts": v.ghost_calc_experts,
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
        mask = cls(
            model_id=raw["model_id"],
            num_layers=int(raw["num_layers"]),
            num_experts_per_layer=int(raw["num_experts_per_layer"]),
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

    def __init__(self, substrate_cfg: SubstrateConfig, chap_cfg: ChapSurgeryConfig) -> None:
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
    def _compute_active_expert_swiglu_norms(
        cls,
        moe_block: nn.Module,
        hidden_flat: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes exact `[T, K]` L2 norms `||f_{l,j}(x_t)||_2` of the unweighted expert
        outputs ONLY for the selected `top_k` active experts per token, grouped by
        `torch.unique(topk_indices)` so unselected experts are never evaluated.

        Supports both `nn.ModuleList` of `SwiGLUExpert` (`SyntheticQwen36MoE`) and
        3D fused `Qwen3_5MoeExperts` (`gate_up_proj` + `down_proj` with optional FP8 scales).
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

        unique_experts = torch.unique(idx_2d).tolist()

        if isinstance(experts, nn.ModuleList):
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

    def _compute_layer_reason_spike_norms(self, layer_idx: int) -> torch.Tensor:
        num_experts = self.sub_cfg.num_experts
        spikes = torch.zeros(num_experts, dtype=torch.float64)
        for e_id in range(num_experts):
            seen = int(self._reason_reservoir_counts[layer_idx, e_id].item())
            if seen <= 0:
                spikes[e_id] = float(self.reason_max_norm[layer_idx, e_id].item())
            else:
                valid_n = min(seen, self.reservoir_capacity)
                samples = self._reason_reservoir[layer_idx, e_id, :valid_n]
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
    ) -> None:
        if split not in self.counts:
            raise ValueError(f"Unknown CHAP probe split '{split}'. Expected 'reason', 'trivia', or 'arith'.")

        moe_blocks = substrate.discover_moe_blocks()
        weight_norms: Dict[int, torch.Tensor] = {}
        if self.chap_cfg.activation_norm_mode == "weight_frobenius":
            weight_norms = {
                l_idx: self._estimate_expert_weight_norms(mlp, self.sub_cfg.num_experts)
                for l_idx, mlp, _ in moe_blocks
            }

        target_buf = {
            "reason": self.sal_reason,
            "trivia": self.sal_trivia,
            "arith": self.sal_arith,
        }[split]
        hit_buf = self.hit_counts[split]

        batch_ctx: Dict[str, Optional[torch.Tensor]] = {"flat_weights": None}

        def _get_weight_norms(l_idx: int, mlp: nn.Module) -> torch.Tensor:
            if l_idx not in weight_norms:
                weight_norms[l_idx] = self._estimate_expert_weight_norms(mlp, self.sub_cfg.num_experts)
            return weight_norms[l_idx]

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
                    active_norms = self._compute_active_expert_swiglu_norms(
                        mlp, hidden_flat, topk_idx
                    ).to(device=probs.device, dtype=torch.float32)
                    contrib = topk_gates * active_norms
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
                            norms_res = active_norms[valid_tok]
                        else:
                            idx_res = topk_idx
                            norms_res = active_norms
                        if idx_res.numel() > 0:
                            for e_id in torch.unique(idx_res).tolist():
                                if 0 <= e_id < self.sub_cfg.num_experts:
                                    self._update_reason_reservoir(l_idx, e_id, norms_res[idx_res == e_id])
                else:
                    w_norms = _get_weight_norms(l_idx, mlp)[:num_e]
                    w_norms_dev = w_norms.to(device=probs.device, dtype=torch.float32)
                    proxy_norms = w_norms_dev[topk_idx]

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

        try:
            for b_idx, input_ids in enumerate(batches):
                t_mask = token_masks[b_idx] if (token_masks is not None and b_idx < len(token_masks)) else None
                if t_mask is not None:
                    attn_mask = (t_mask > 0).to(dtype=torch.long, device=input_ids.device)
                    flat_weights = t_mask.reshape(-1).float()
                    active_tokens = float(flat_weights.sum().item())
                    batch_ctx["flat_weights"] = flat_weights
                    try:
                        _ = substrate.model(input_ids, attention_mask=attn_mask)
                    except TypeError:
                        _ = substrate.model(input_ids)
                else:
                    batch_ctx["flat_weights"] = None
                    active_tokens = float(input_ids.numel())
                    _ = substrate.model(input_ids)

                self.counts[split] += active_tokens
        finally:
            batch_ctx["flat_weights"] = None
            substrate.clear_hooks()

    def build_brodmann_mask(self) -> BrodmannLaminarMask:
        if self.chap_cfg.average_over_active_tokens:
            eps = max(float(self.chap_cfg.active_count_smoothing), 1e-8)
            r_mean = self.sal_reason / (self.hit_counts["reason"] + eps)
            t_mean = self.sal_trivia / (self.hit_counts["trivia"] + eps)
            a_mean = self.sal_arith / (self.hit_counts["arith"] + eps)
        else:
            r_mean = self.sal_reason / max(self.counts["reason"], 1)
            t_mean = self.sal_trivia / max(self.counts["trivia"], 1)
            a_mean = self.sal_arith / max(self.counts["arith"], 1)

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
            ghost_idle: List[int] = []

            # Classify excised experts into specific nociceptive Ghost Receptors
            t_layer = t_mean[l_idx]
            a_layer = a_mean[l_idx]
            idle_cutoff = float((t_layer.median() + a_layer.median()).item()) * 0.25

            for exp_id in range(self.sub_cfg.num_experts):
                if exp_id in active_set:
                    continue
                t_val = float(t_layer[exp_id].item())
                a_val = float(a_layer[exp_id].item())
                if max(t_val, a_val) <= idle_cutoff:
                    ghost_idle.append(exp_id)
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
            )

        return mask
