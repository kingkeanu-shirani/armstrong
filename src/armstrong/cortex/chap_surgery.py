from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.config import ChapSurgeryConfig, SubstrateConfig
from armstrong.cortex.substrate import CorticalSubstrate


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
        return {
            "total_routed_experts": float(total_exp),
            "retained_routed_experts": float(kept),
            "overall_expert_retention": kept / max(total_exp, 1),
            "excised_ghost_fact": float(g_fact),
            "excised_ghost_calc": float(g_calc),
            "excised_ghost_dormant": float(g_idle),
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
        self.counts = {"reason": 0, "trivia": 0, "arith": 0}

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
        weight_norms = {
            l_idx: self._estimate_expert_weight_norms(mlp, self.sub_cfg.num_experts)
            for l_idx, mlp, _ in moe_blocks
        }
        substrate.attach_router_hooks()
        target_buf = {
            "reason": self.sal_reason,
            "trivia": self.sal_trivia,
            "arith": self.sal_arith,
        }[split]

        try:
            for b_idx, input_ids in enumerate(batches):
                t_mask = token_masks[b_idx] if (token_masks is not None and b_idx < len(token_masks)) else None
                if t_mask is not None:
                    attn_mask = (t_mask > 0).to(dtype=torch.long, device=input_ids.device)
                    try:
                        _ = substrate.model(input_ids, attention_mask=attn_mask)
                    except TypeError:
                        _ = substrate.model(input_ids)
                    flat_weights = t_mask.reshape(-1).float()
                    active_tokens = float(flat_weights.sum().item())
                else:
                    _ = substrate.model(input_ids)
                    flat_weights = None
                    active_tokens = float(input_ids.numel())

                for l_idx, logits in substrate.latest_router_logits.items():
                    probs = F.softmax(logits.float(), dim=-1)  # [T, E]
                    if flat_weights is not None and flat_weights.numel() == probs.shape[0]:
                        w = flat_weights.to(probs.device).unsqueeze(-1)
                        gate_mass = (probs * w).sum(dim=0).cpu().to(torch.float64)
                    else:
                        gate_mass = probs.sum(dim=0).sum_to_size((probs.shape[-1],)) if False else probs.sum(dim=0).cpu().to(torch.float64)
                    target_buf[l_idx] += gate_mass * weight_norms[l_idx]
                self.counts[split] += active_tokens
        finally:
            substrate.clear_hooks()

    def build_brodmann_mask(self) -> BrodmannLaminarMask:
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

        for l_idx in range(self.sub_cfg.num_hidden_layers):
            retention = self.chap_cfg.target_retention_for_layer(l_idx, self.sub_cfg.num_hidden_layers)
            k_keep = max(min_floor, int(round(self.sub_cfg.num_experts * retention)))
            k_keep = min(k_keep, self.sub_cfg.num_experts)

            # Lock top universal reasoning experts across D_reason
            super_ids = set(torch.topk(r_mean[l_idx], k=min(n_super, k_keep)).indices.tolist())

            # Fill remaining cortical slots by highest contrastive CHAP score
            ranked = torch.argsort(chap[l_idx], descending=True).tolist()
            active_set = set(super_ids)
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
            )

        return mask
