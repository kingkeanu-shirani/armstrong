from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import BrodmannLaminarMask
from armstrong.cortex.substrate import CorticalSubstrate

_EVAL_SEED_FLOOR: int = 2027


def resolve_effective_max_nullspace_kl(
    dtype: Optional[torch.dtype],
    base_max_kl: float = 1e-6,
    *,
    bfloat16_floor: float = 5e-5,
) -> float:
    """
    Returns dtype-aware DualGPM D_reason nullspace KL ceiling:
      - ``torch.bfloat16`` -> ``max(base_max_kl, 5e-5)`` (accounts for 7-bit mantissa rounding)
      - ``torch.float32`` / ``torch.float64`` -> ``base_max_kl`` (default ``1e-6``)
    """
    base = max(0.0, float(base_max_kl))
    if dtype == torch.bfloat16:
        return max(base, float(bfloat16_floor))
    if dtype == torch.float16:
        return max(base, 2e-5)
    return base


class _StopAtLayerCapture(Exception):
    """Internal control-flow signal halting forward pass right after capturing a layer's inputs."""


def validate_calibration_seed(seed: int) -> int:
    """Enforces strict separation between calibration seeds and held-out evaluation seeds (>= 2027)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Calibration seed must be an integer, got {type(seed).__name__}.")
    if seed < 0:
        raise ValueError(f"Calibration seed must be non-negative, got {seed}.")
    if seed >= _EVAL_SEED_FLOOR:
        raise ValueError("Calibration seed must not be an evaluation seed (>= 2027)")
    return seed


@dataclass
class RidgeCompensationConfig:
    """Configuration for zero-SGD closed-form Tikhonov ridge pruning compensation."""

    target_mode: Literal["shared_expert", "same_lobe_experts"] = "shared_expert"
    ridge_lambda: float = 1e-2
    trust_region_ratio: float = 0.5
    dead_channel_eps: float = 1e-12
    calibration_seed: int = 1969
    sequential_layerwise: bool = True
    logit_kl_tolerance: float = 1e-3
    mtp_kl_tolerance: float = 1e-3
    step_sizes: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.0)
    max_joint_experts: int = 16
    max_calibration_tokens: Optional[int] = None
    condition_aware_damping: bool = True

    def __post_init__(self) -> None:
        validate_calibration_seed(self.calibration_seed)
        if self.target_mode not in ("shared_expert", "same_lobe_experts"):
            raise ValueError(f"Invalid target_mode: {self.target_mode!r}.")
        if (
            not math.isfinite(float(self.ridge_lambda))
            or float(self.ridge_lambda) < 0.0
            or not math.isfinite(float(self.trust_region_ratio))
            or float(self.trust_region_ratio) < 0.0
            or not math.isfinite(float(self.dead_channel_eps))
            or float(self.dead_channel_eps) < 0.0
            or self.max_joint_experts < 1
        ):
            raise ValueError("Finite ridge_lambda >= 0, trust_region_ratio >= 0, dead_channel_eps >= 0, max_joint_experts >= 1 required.")


@dataclass
class LayerRidgeHealReport:
    """Per-layer closed-form ridge compensation telemetry."""

    layer_idx: int
    target_mode: str
    healed_expert_ids: List[int]
    tokens_used: int
    residual_mse_before: float
    residual_mse_after: float
    mse_reduction_pct: float
    delta_weight_fro_norm: float
    base_weight_fro_norm: float
    trust_region_clamped: bool
    dead_channels_clamped: int
    solver_used: str
    lambda_eff: float
    nullspace_projected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelRidgeHealReport:
    """Full-model closed-form ridge healing and NEXTN MTP alignment report."""

    target_mode: str
    calibration_seed: int
    layer_reports: Dict[int, LayerRidgeHealReport] = field(default_factory=dict)
    chosen_step_size: float = 1.0
    mean_residual_mse_before: float = 0.0
    mean_residual_mse_after: float = 0.0
    residual_mse_reduction_pct: float = 0.0
    logit_kl_before: float = 0.0
    logit_kl_after: float = 0.0
    logit_kl_reduction_pct: float = 0.0
    mtp_kl_before: Optional[float] = None
    mtp_kl_after: Optional[float] = None
    mtp_kl_preserved: bool = True

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["layers"] = {str(k): v.to_dict() for k, v in sorted(self.layer_reports.items())}
        out.pop("layer_reports", None)
        return out


def _project_orthogonal_anchor_fp64(delta_w: torch.Tensor, u_anchor: torch.Tensor) -> torch.Tensor:
    """Projects delta_W [H, I] orthogonal to DualGPM anchor basis U [I, k] in FP64."""
    u = torch.nan_to_num(u_anchor.detach().to(device=delta_w.device, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if u.ndim == 1:
        u = u.unsqueeze(-1)
    if u.ndim != 2 or int(u.shape[0]) != int(delta_w.shape[1]) or int(u.shape[1]) == 0:
        raise ValueError(f"U_anchor shape {tuple(u.shape)} incompatible with delta_W shape {tuple(delta_w.shape)}.")
    eye_k = torch.eye(int(u.shape[1]), dtype=torch.float64, device=u.device)
    if float((u.T @ u - eye_k).norm().item()) > 1e-4:
        q, r = torch.linalg.qr(u, mode="reduced")
        keep = torch.diagonal(r).abs() > 1e-10
        if not bool(keep.any().item()):
            return delta_w
        u = q[:, keep]
    return delta_w - (delta_w @ u) @ u.T


@torch.no_grad()
def solve_ridge_delta_down_proj(
    Z: torch.Tensor,
    delta_Y: torch.Tensor,
    ridge_lambda: float = 1e-2,
    trust_region_ratio: float = 0.5,
    base_weight_norm: Optional[float] = None,
    *,
    U_anchor: Optional[torch.Tensor] = None,
    dead_channel_eps: float = 1e-12,
    condition_aware_damping: bool = True,
    return_stats: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """
    Numerically bulletproof FP64 closed-form Tikhonov ridge solver for `down_proj`:
        min_{delta_W} || Z @ delta_W.T - delta_Y ||_F^2 + lam_eff * || delta_W ||_F^2
    Optionally scales Tikhonov damping via trace/max-diagonal anisotropy when `G` is
    poorly conditioned (`condition_aware_damping=True`).
    """
    lam_val = float(ridge_lambda)
    if not math.isfinite(lam_val) or lam_val < 0.0:
        raise ValueError(f"ridge_lambda must be finite and >= 0, got {ridge_lambda!r}.")
    if trust_region_ratio is not None:
        tr_val = float(trust_region_ratio)
        if not math.isfinite(tr_val) or tr_val < 0.0:
            raise ValueError(f"trust_region_ratio must be finite and >= 0, got {trust_region_ratio!r}.")
    if base_weight_norm is not None:
        bw_val = float(base_weight_norm)
        if not math.isfinite(bw_val) or bw_val < 0.0:
            raise ValueError(f"base_weight_norm must be finite and >= 0, got {base_weight_norm!r}.")

    z_2d = Z.detach().reshape(-1, Z.shape[-1])
    dy_2d = delta_Y.detach().reshape(-1, delta_Y.shape[-1])
    if int(z_2d.shape[0]) != int(dy_2d.shape[0]):
        raise ValueError(f"Row mismatch: Z={tuple(z_2d.shape)}, delta_Y={tuple(dy_2d.shape)}.")

    n_tokens, inter_dim = int(z_2d.shape[0]), int(z_2d.shape[1])
    hidden_dim = int(dy_2d.shape[1])
    out_dtype = Z.dtype if Z.is_floating_point() else torch.float32
    stats: Dict[str, Any] = {
        "dead_channels_clamped": 0,
        "lambda_eff": 0.0,
        "diag_anisotropy": 1.0,
        "condition_damping_scale": 1.0,
        "solver_used": "noop",
        "trust_region_clamped": False,
        "nullspace_projected": False,
        "delta_fro_norm": 0.0,
    }
    if n_tokens == 0 or inter_dim == 0 or hidden_dim == 0:
        zero_w = torch.zeros((hidden_dim, inter_dim), device=Z.device, dtype=out_dtype)
        return (zero_w, stats) if return_stats else zero_w

    z64 = torch.nan_to_num(z_2d.to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    dy64 = torch.nan_to_num(dy_2d.to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)

    G = z64.T @ z64
    B = z64.T @ dy64
    G = 0.5 * (G + G.T)

    diag_g = torch.diagonal(G)
    dead = (diag_g <= float(dead_channel_eps)) | (~torch.isfinite(diag_g))
    G = torch.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
    B = torch.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)
    dead_count = int(dead.sum().item())
    stats["dead_channels_clamped"] = dead_count
    if dead_count > 0:
        G[dead, :] = 0.0
        G[:, dead] = 0.0
        G[dead, dead] = 1.0
        B[dead, :] = 0.0

    diag_live = torch.diagonal(G)[~dead] if dead_count < inter_dim else torch.diagonal(G)
    mean_diag = float(diag_live.mean().item()) if diag_live.numel() > 0 else 1e-8
    max_diag = float(diag_live.max().item()) if diag_live.numel() > 0 else mean_diag
    min_diag = float(diag_live.min().item()) if diag_live.numel() > 0 else mean_diag
    anisotropy = (
        max_diag / max(mean_diag, 1e-12)
        if (math.isfinite(mean_diag) and math.isfinite(max_diag) and mean_diag > 0.0)
        else 1.0
    )
    cond_scale = 1.0
    if condition_aware_damping and anisotropy > 1.0:
        spread_ratio = max_diag / max(min_diag, 1e-12) if (math.isfinite(min_diag) and min_diag > 0.0) else anisotropy
        spread_term = math.log1p(max(0.0, spread_ratio - 1.0))
        cond_scale = min(10.0, 1.0 + 0.15 * (anisotropy - 1.0) + 0.05 * max(0.0, spread_term - 1.0))
    lam_eff = lam_val * max(mean_diag if math.isfinite(mean_diag) else 1e-8, 1e-8) * cond_scale
    if not math.isfinite(lam_eff):
        lam_eff = lam_val
    stats["diag_anisotropy"] = anisotropy
    stats["condition_damping_scale"] = cond_scale
    stats["lambda_eff"] = lam_eff
    G_reg = torch.nan_to_num(G + lam_eff * torch.eye(inter_dim, dtype=torch.float64, device=G.device), nan=0.0, posinf=0.0, neginf=0.0)

    X: Optional[torch.Tensor] = None
    solver_used = "cholesky_fp64"
    L, info = torch.linalg.cholesky_ex(G_reg)
    if int(info.item()) == 0 and bool(torch.isfinite(L).all().item()):
        cand = torch.cholesky_solve(B, L)
        if bool(torch.isfinite(cand).all().item()):
            X = cand

    if X is None:
        solver_used = "lstsq_svd_fallback"
        try:
            X = torch.linalg.lstsq(G_reg, B, driver="gelsd" if G_reg.device.type == "cpu" else None).solution
        except RuntimeError:
            X = None
        if X is None or not bool(torch.isfinite(X).all().item()):
            try:
                X = torch.linalg.pinv(G_reg) @ B
            except RuntimeError:
                X = torch.zeros((inter_dim, hidden_dim), dtype=torch.float64, device=G.device)
        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    if dead_count > 0:
        X[dead, :] = 0.0

    delta_W = X.T.contiguous()
    stats["solver_used"] = solver_used

    if U_anchor is not None and U_anchor.numel() > 0:
        delta_W = _project_orthogonal_anchor_fp64(delta_W, U_anchor)
        stats["nullspace_projected"] = True

    dw_norm = float(delta_W.norm().item())
    if not math.isfinite(dw_norm):
        delta_W = torch.zeros_like(delta_W)
        dw_norm = 0.0

    if base_weight_norm is not None and trust_region_ratio is not None:
        max_norm = float(trust_region_ratio) * max(float(base_weight_norm), 1e-6)
        if dw_norm > max_norm > 0.0:
            delta_W = delta_W * (max_norm / dw_norm)
            stats["trust_region_clamped"] = True

    delta_W = torch.nan_to_num(delta_W, nan=0.0, posinf=0.0, neginf=0.0)
    if out_dtype in (torch.float16, torch.bfloat16, torch.float32):
        fmax = float(torch.finfo(out_dtype).max)
        delta_W = delta_W.clamp(min=-fmax, max=fmax)
    stats["delta_fro_norm"] = float(delta_W.norm().item())
    result = torch.nan_to_num(delta_W.to(device=Z.device, dtype=out_dtype), nan=0.0, posinf=0.0, neginf=0.0)
    return (result, stats) if return_stats else result


MaskSpecType = Union[
    None,
    BrodmannLaminarMask,
    Dict[int, Sequence[int]],
    Dict[int, torch.Tensor],
    Callable[[int, torch.Tensor], Optional[torch.Tensor]],
    Any,
]


def _resolve_router_interceptor(
    mask_or_fn: MaskSpecType,
    layer_num_experts: Dict[int, int],
) -> Tuple[Optional[Callable[[int, torch.Tensor], Optional[torch.Tensor]]], Optional[Dict[int, List[int]]]]:
    if mask_or_fn is None:
        return None, None
    if callable(mask_or_fn):
        return mask_or_fn, None
    if callable(getattr(mask_or_fn, "make_router_interceptor", None)):
        get_act = getattr(mask_or_fn, "get_active_experts_map", None)
        act_map = get_act() if callable(get_act) else None
        return mask_or_fn.make_router_interceptor(), act_map

    additive_masks: Dict[int, torch.Tensor] = {}
    if isinstance(mask_or_fn, BrodmannLaminarMask):
        for l_idx, spec in mask_or_fn.layers.items():
            n_e = layer_num_experts.get(l_idx, mask_or_fn.num_experts_per_layer)
            m = torch.full((n_e,), float("-inf"), dtype=torch.float32)
            valid = [int(e) for e in spec.active_experts if 0 <= int(e) < n_e]
            if valid:
                m[valid] = 0.0
            additive_masks[int(l_idx)] = m
    elif isinstance(mask_or_fn, dict):
        for k, val in mask_or_fn.items():
            l_idx = int(k)
            if isinstance(val, torch.Tensor):
                t = val.detach().cpu()
                additive_masks[l_idx] = (
                    torch.where(t, torch.zeros(t.shape), torch.full(t.shape, float("-inf")))
                    if t.dtype == torch.bool
                    else t.float()
                )
            else:
                ids = [int(e) for e in val]
                n_e = layer_num_experts.get(l_idx, max(ids) + 1 if ids else 0)
                m = torch.full((n_e,), float("-inf"), dtype=torch.float32)
                valid = [e for e in ids if 0 <= e < n_e]
                if valid:
                    m[valid] = 0.0
                additive_masks[l_idx] = m
    else:
        raise TypeError(f"Unsupported mask_or_fn type: {type(mask_or_fn).__name__}")

    active_ids = {l_idx: torch.nonzero(torch.isfinite(m), as_tuple=False).reshape(-1).tolist() for l_idx, m in additive_masks.items()}

    def _intercept(layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
        mask = additive_masks.get(layer_idx)
        if mask is None:
            return router_logits
        masked_lp = F.log_softmax(router_logits.float(), dim=-1) + mask.to(device=router_logits.device).unsqueeze(0)
        return (masked_lp - torch.logsumexp(masked_lp, dim=-1, keepdim=True)).to(dtype=router_logits.dtype)

    return _intercept, active_ids


def _run_model_forward(model: nn.Module, input_ids: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    try:
        out = model(input_ids, use_cache=False)
    except TypeError:
        out = model(input_ids)
    if isinstance(out, dict):
        return out["logits"], out.get("mtp_logits")
    return getattr(out, "logits"), getattr(out, "mtp_logits", None)


@torch.no_grad()
def _compute_kl_divergence(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> float:
    r2 = ref_logits.detach().reshape(-1, ref_logits.shape[-1]).to(dtype=torch.float64)
    c2 = cand_logits.detach().reshape(-1, cand_logits.shape[-1]).to(dtype=torch.float64)
    if r2.shape[0] == 0:
        return 0.0
    val = float(F.kl_div(F.log_softmax(c2, dim=-1), F.log_softmax(r2, dim=-1), log_target=True, reduction="batchmean").item())
    return max(0.0, val) if math.isfinite(val) else float("inf")


def _get_block_num_experts_and_topk(mlp: nn.Module, gate: nn.Module) -> Tuple[int, int]:
    experts = getattr(mlp, "experts", None)
    num_e = len(experts) if isinstance(experts, nn.ModuleList) else int(getattr(experts, "num_experts", 0))
    if num_e <= 0 and hasattr(gate, "weight"):
        num_e = int(gate.weight.shape[0])
    top_k = int(getattr(gate, "top_k", getattr(mlp, "top_k", getattr(mlp, "num_experts_per_tok", min(8, max(num_e, 1))))))
    return num_e, min(top_k, max(num_e, 1))


def _resolve_3d_down_proj_tensor(experts: nn.Module) -> Tuple[torch.Tensor, bool]:
    """Returns `(down_proj_tensor, is_transposed)` for 3D fused experts (`[E,H,I]` vs `[E,I,H]`)."""
    attr = getattr(experts, "down_proj", None)
    tensor = attr.weight if isinstance(attr, nn.Module) else attr
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
        raise ValueError("Expected 3D down_proj tensor on fused experts module.")
    h_dim, i_dim = getattr(experts, "hidden_dim", None), getattr(experts, "intermediate_dim", None)
    if h_dim is not None and i_dim is not None:
        if int(tensor.shape[1]) == int(h_dim) and int(tensor.shape[2]) == int(i_dim):
            return tensor, False
        if int(tensor.shape[1]) == int(i_dim) and int(tensor.shape[2]) == int(h_dim):
            return tensor, True
    gu_attr = getattr(experts, "gate_up_proj", None)
    gu_t = gu_attr.weight if isinstance(gu_attr, nn.Module) else gu_attr
    if isinstance(gu_t, torch.Tensor) and gu_t.ndim == 3:
        d1, d2, g1, g2 = int(tensor.shape[1]), int(tensor.shape[2]), int(gu_t.shape[1]), int(gu_t.shape[2])
        if g1 == 2 * d2 and g2 == d1:
            return tensor, False
        if g2 == 2 * d1 and g1 == d2:
            return tensor, True
        if g2 == 2 * d1 or g1 == 2 * d1:
            return tensor, True
    return tensor, False


def _compute_shared_expert_swiglu_z(mlp: nn.Module, x_flat: torch.Tensor) -> torch.Tensor:
    shared, s_gate = mlp.shared_expert, mlp.shared_expert_gate
    act_fn = getattr(shared, "act_fn", F.silu)
    w_p = shared.down_proj.weight
    x_in = x_flat.to(device=w_p.device, dtype=w_p.dtype if w_p.is_floating_point() else x_flat.dtype)
    return torch.sigmoid(s_gate(x_in)) * (act_fn(shared.gate_proj(x_in)) * shared.up_proj(x_in))


def _compute_routed_expert_swiglu_z(
    mlp: nn.Module,
    x_flat: torch.Tensor,
    cut_router_logits: torch.Tensor,
    expert_ids: Sequence[int],
    top_k: int,
) -> Tuple[List[torch.Tensor], List[float]]:
    experts = mlp.experts
    n_tok, h_dim = int(x_flat.shape[0]), int(x_flat.shape[1])
    logits_f = cut_router_logits.detach().reshape(n_tok, -1).float()
    probs = F.softmax(logits_f, dim=-1)
    top_w, top_idx = torch.topk(probs, k=min(top_k, int(logits_f.shape[1])), dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

    z_list: List[torch.Tensor] = []
    base_norms: List[float] = []

    if isinstance(experts, nn.ModuleList):
        for e_id in expert_ids:
            exp = experts[e_id]
            d_w = exp.down_proj.weight
            base_norms.append(float(d_w.detach().float().norm().item()))
            z_e = torch.zeros((n_tok, int(d_w.shape[1])), device=d_w.device, dtype=torch.float32)
            tok_idx, k_pos = torch.where(top_idx == e_id)
            if tok_idx.numel() > 0:
                x_hit = x_flat[tok_idx].to(device=d_w.device, dtype=d_w.dtype)
                phi = getattr(exp, "act_fn", F.silu)(exp.gate_proj(x_hit)) * exp.up_proj(x_hit)
                w_hit = top_w[tok_idx, k_pos].to(device=d_w.device).unsqueeze(-1)
                z_e.index_add_(0, tok_idx.to(device=d_w.device), w_hit * phi.float())
            z_list.append(z_e)
        return z_list, base_norms

    gu_attr = getattr(experts, "gate_up_proj")
    gu_proj = gu_attr.weight if isinstance(gu_attr, nn.Module) else gu_attr
    d_proj, d_trans = _resolve_3d_down_proj_tensor(experts)
    act_fn = getattr(experts, "act_fn", F.silu)
    inter_dim = int(d_proj.shape[1] if d_trans else d_proj.shape[2])

    for e_id in expert_ids:
        base_norms.append(float(d_proj[e_id].detach().float().norm().item()))
        z_e = torch.zeros((n_tok, inter_dim), device=d_proj.device, dtype=torch.float32)
        tok_idx, k_pos = torch.where(top_idx == e_id)
        if tok_idx.numel() > 0:
            x_hit = x_flat[tok_idx].to(device=d_proj.device, dtype=gu_proj.dtype)
            gu_w = gu_proj[e_id]
            gu_out = F.linear(x_hit, gu_w) if int(gu_w.shape[1]) == h_dim else (x_hit @ gu_w)
            g_p, u_p = gu_out.chunk(2, dim=-1)
            phi = act_fn(g_p) * u_p
            w_hit = top_w[tok_idx, k_pos].to(device=d_proj.device).unsqueeze(-1)
            z_e.index_add_(0, tok_idx.to(device=d_proj.device), w_hit * phi.float())
        z_list.append(z_e)
    return z_list, base_norms


def _eval_single_mlp(
    mlp: nn.Module,
    gate: nn.Module,
    layer_idx: int,
    x_flat: torch.Tensor,
    interceptor: Optional[Callable[[int, torch.Tensor], Optional[torch.Tensor]]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    captured: List[torch.Tensor] = []

    def _gate_hook(_mod: nn.Module, _inp: Tuple[Any, ...], output: Any) -> Any:
        is_tup = isinstance(output, tuple) and len(output) >= 1 and isinstance(output[0], torch.Tensor)
        raw = output[0] if is_tup else output
        eff = interceptor(layer_idx, raw) if interceptor is not None else raw
        eff = raw if eff is None else eff
        captured.append(eff.detach())
        if not is_tup:
            return eff
        if len(output) == 3:
            probs = F.softmax(eff.float(), dim=-1)
            k_eff = min(int(getattr(gate, "top_k", output[2].shape[-1])), int(probs.shape[-1]))
            top_v, top_i = torch.topk(probs, k=k_eff, dim=-1)
            top_v = (top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(eff.dtype)
            return (eff, top_v, top_i)
        return (eff,) + output[1:]

    handle = gate.register_forward_hook(_gate_hook)
    try:
        out = mlp(x_flat.unsqueeze(0))
        y = out[0] if isinstance(out, tuple) else out
        y_flat = y.reshape(-1, x_flat.shape[-1])
    finally:
        handle.remove()
    return y_flat.detach(), captured[-1]


class ClosedFormRidgeCompensator:
    """
    Zero-SGD Closed-Form Tikhonov Ridge Compensator for post-pruning MoE healing.

    Supports `shared_expert` and `same_lobe_experts` across 3D fused `Qwen3_5MoeExperts`
    and `nn.ModuleList` `SwiGLUExpert`, sequential layerwise `OptEP-EWU` healing, and
    `NEXTN` MTP alignment line-check.
    """

    def __init__(self, cfg: Optional[RidgeCompensationConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else RidgeCompensationConfig()
        validate_calibration_seed(self.cfg.calibration_seed)

    @staticmethod
    def _normalize_batches(calibration_input_ids: Union[torch.Tensor, Sequence[torch.Tensor]]) -> List[torch.Tensor]:
        if isinstance(calibration_input_ids, torch.Tensor):
            return [calibration_input_ids if calibration_input_ids.ndim >= 2 else calibration_input_ids.unsqueeze(0)]
        batches = [t if t.ndim >= 2 else t.unsqueeze(0) for t in calibration_input_ids]
        if not batches:
            raise ValueError("calibration_input_ids must contain at least one batch.")
        return batches

    @torch.no_grad()
    def _collect_model_outputs(
        self,
        substrate: CorticalSubstrate,
        batches: Sequence[torch.Tensor],
        interceptor: Optional[Callable[[int, torch.Tensor], Optional[torch.Tensor]]],
    ) -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]]]:
        substrate.attach_router_hooks(interceptor)
        first_p = next(substrate.model.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cpu")
        logits_list: List[torch.Tensor] = []
        mtp_list: List[Optional[torch.Tensor]] = []
        try:
            for batch in batches:
                lg, mtp = _run_model_forward(substrate.model, batch.to(device=dev))
                logits_list.append(lg.detach().cpu())
                mtp_list.append(None if mtp is None else mtp.detach().cpu())
        finally:
            substrate.clear_hooks()
        return logits_list, mtp_list

    @torch.no_grad()
    def _capture_layer_inputs(
        self,
        substrate: CorticalSubstrate,
        batches: Sequence[torch.Tensor],
        target_interceptor: Optional[Callable[[int, torch.Tensor], Optional[torch.Tensor]]],
        target_layer_idx: Optional[int],
    ) -> Dict[int, torch.Tensor]:
        captured: Dict[int, List[torch.Tensor]] = {}
        pre_handles: List[torch.utils.hooks.RemovableHandle] = []
        for l_idx, mlp, _ in substrate.discover_moe_blocks():
            if target_layer_idx is not None and l_idx != target_layer_idx:
                continue
            captured[l_idx] = []

            def _make_pre(lid: int, stop_here: bool):
                def _pre(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
                    h = inputs[0]
                    captured[lid].append(h.detach().reshape(-1, h.shape[-1]))
                    if stop_here:
                        raise _StopAtLayerCapture()
                return _pre

            pre_handles.append(mlp.register_forward_pre_hook(_make_pre(l_idx, target_layer_idx is not None)))

        substrate.attach_router_hooks(target_interceptor)
        first_p = next(substrate.model.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cpu")
        try:
            for batch in batches:
                try:
                    _run_model_forward(substrate.model, batch.to(device=dev))
                except _StopAtLayerCapture:
                    pass
        finally:
            substrate.clear_hooks()
            for h in pre_handles:
                h.remove()

        gen = torch.Generator().manual_seed(int(self.cfg.calibration_seed))
        result: Dict[int, torch.Tensor] = {}
        for l_idx, chunks in captured.items():
            if not chunks:
                continue
            cat = torch.cat(chunks, dim=0)
            if self.cfg.max_calibration_tokens is not None and int(cat.shape[0]) > int(self.cfg.max_calibration_tokens):
                perm = torch.randperm(int(cat.shape[0]), generator=gen)[: int(self.cfg.max_calibration_tokens)]
                cat = cat[perm.to(device=cat.device)]
            result[l_idx] = cat
        return result

    @staticmethod
    def _apply_layer_delta(mlp: nn.Module, target_mode: str, delta_spec: Dict[str, Any], eta: float) -> None:
        if target_mode == "shared_expert":
            w = mlp.shared_expert.down_proj.weight
            upd = delta_spec["base"].float() + float(eta) * delta_spec["delta"].float()
            w.data.copy_(upd.to(device=w.device, dtype=w.dtype))
            return

        experts = mlp.experts
        if isinstance(experts, nn.ModuleList):
            for e_id in delta_spec["expert_ids"]:
                w = experts[e_id].down_proj.weight
                upd = delta_spec["base_map"][e_id].float() + float(eta) * delta_spec["delta_map"][e_id].float()
                w.data.copy_(upd.to(device=w.device, dtype=w.dtype))
        else:
            d_proj, d_trans = _resolve_3d_down_proj_tensor(experts)
            for e_id in delta_spec["expert_ids"]:
                dw = delta_spec["delta_map"][e_id].float()
                dw = dw.T if d_trans else dw
                upd = delta_spec["base_map"][e_id].float() + float(eta) * dw
                d_proj.data[e_id].copy_(upd.to(device=d_proj.device, dtype=d_proj.dtype))

    @torch.no_grad()
    def _solve_single_layer(
        self,
        layer_idx: int,
        mlp: nn.Module,
        gate: nn.Module,
        x_flat: torch.Tensor,
        ref_interceptor: Optional[Callable[[int, torch.Tensor], Optional[torch.Tensor]]],
        target_interceptor: Optional[Callable[[int, torch.Tensor], Optional[torch.Tensor]]],
        heal_ids: List[int],
        anchor_basis: Optional[torch.Tensor],
    ) -> Tuple[Dict[str, Any], LayerRidgeHealReport]:
        y_ref, _ = _eval_single_mlp(mlp, gate, layer_idx, x_flat, ref_interceptor)
        y_cut, cut_logits = _eval_single_mlp(mlp, gate, layer_idx, x_flat, target_interceptor)
        delta_y = (y_ref - y_cut).float()
        mse_b = float(delta_y.pow(2).mean().item())
        n_tok = int(x_flat.shape[0])

        if self.cfg.target_mode == "shared_expert":
            base_w = mlp.shared_expert.down_proj.weight.detach().clone()
            base_norm = float(base_w.float().norm().item())
            z_shared = _compute_shared_expert_swiglu_z(mlp, x_flat)
            delta_w, stats = solve_ridge_delta_down_proj(
                z_shared,
                delta_y.to(device=z_shared.device),
                ridge_lambda=self.cfg.ridge_lambda,
                trust_region_ratio=self.cfg.trust_region_ratio,
                base_weight_norm=base_norm,
                U_anchor=anchor_basis,
                dead_channel_eps=self.cfg.dead_channel_eps,
                condition_aware_damping=self.cfg.condition_aware_damping,
                return_stats=True,
            )
            d_spec: Dict[str, Any] = {"base": base_w, "delta": delta_w.detach().clone(), "y_ref": y_ref, "x_flat": x_flat, "mse_before": mse_b}
            self._apply_layer_delta(mlp, "shared_expert", d_spec, eta=1.0)
            y_h, _ = _eval_single_mlp(mlp, gate, layer_idx, x_flat, target_interceptor)
            mse_a = float((y_ref - y_h).float().pow(2).mean().item())
            rep = LayerRidgeHealReport(
                layer_idx=layer_idx,
                target_mode="shared_expert",
                healed_expert_ids=[],
                tokens_used=n_tok,
                residual_mse_before=mse_b,
                residual_mse_after=mse_a,
                mse_reduction_pct=100.0 * (mse_b - mse_a) / max(mse_b, 1e-12) if mse_b > 0.0 else 0.0,
                delta_weight_fro_norm=float(stats["delta_fro_norm"]),
                base_weight_fro_norm=base_norm,
                trust_region_clamped=bool(stats["trust_region_clamped"]),
                dead_channels_clamped=int(stats["dead_channels_clamped"]),
                solver_used=str(stats["solver_used"]),
                lambda_eff=float(stats["lambda_eff"]),
                nullspace_projected=bool(stats["nullspace_projected"]),
            )
            return d_spec, rep

        _, top_k = _get_block_num_experts_and_topk(mlp, gate)
        z_list, base_norms = _compute_routed_expert_swiglu_z(mlp, x_flat, cut_logits, heal_ids, top_k)
        experts = mlp.experts
        if isinstance(experts, nn.ModuleList):
            base_map = {e: experts[e].down_proj.weight.detach().clone() for e in heal_ids}
            d_dev = experts[heal_ids[0]].down_proj.weight.device if heal_ids else x_flat.device
        else:
            d_proj, _ = _resolve_3d_down_proj_tensor(experts)
            base_map = {e: d_proj[e].detach().clone() for e in heal_ids}
            d_dev = d_proj.device

        delta_map: Dict[int, torch.Tensor] = {}
        residual_dy = delta_y.to(device=d_dev, dtype=torch.float32).clone()
        total_dead, any_clamped, any_proj, solver_used, lam_eff = 0, False, False, "noop", 0.0

        for start in range(0, len(heal_ids), int(self.cfg.max_joint_experts)):
            sub_ids = heal_ids[start : start + int(self.cfg.max_joint_experts)]
            sub_z = z_list[start : start + int(self.cfg.max_joint_experts)]
            sub_norms = base_norms[start : start + int(self.cfg.max_joint_experts)]
            z_joint = torch.cat(sub_z, dim=-1)
            joint_norm = math.sqrt(sum(n * n for n in sub_norms))
            sub_anchor = anchor_basis if (anchor_basis is not None and int(anchor_basis.shape[0]) == int(z_joint.shape[1])) else None
            dw_joint, stats = solve_ridge_delta_down_proj(
                z_joint,
                residual_dy,
                ridge_lambda=self.cfg.ridge_lambda,
                trust_region_ratio=self.cfg.trust_region_ratio,
                base_weight_norm=joint_norm,
                U_anchor=sub_anchor,
                dead_channel_eps=self.cfg.dead_channel_eps,
                condition_aware_damping=self.cfg.condition_aware_damping,
                return_stats=True,
            )
            total_dead += int(stats["dead_channels_clamped"])
            any_clamped = any_clamped or bool(stats["trust_region_clamped"])
            any_proj = any_proj or bool(stats["nullspace_projected"])
            solver_used, lam_eff = str(stats["solver_used"]), float(stats["lambda_eff"])

            col = 0
            for e_id, z_e, b_norm in zip(sub_ids, sub_z, sub_norms):
                w_c = int(z_e.shape[1])
                dw_e = dw_joint[:, col : col + w_c].contiguous()
                col += w_c
                if anchor_basis is not None and sub_anchor is None and int(anchor_basis.shape[0]) == w_c:
                    dw_e = _project_orthogonal_anchor_fp64(dw_e.double(), anchor_basis).to(dtype=dw_e.dtype)
                    any_proj = True
                e_max = float(self.cfg.trust_region_ratio) * max(b_norm, 1e-6)
                e_n = float(dw_e.float().norm().item())
                if e_n > e_max > 0.0:
                    dw_e = dw_e * (e_max / e_n)
                    any_clamped = True
                delta_map[e_id] = dw_e.detach().clone()
                residual_dy = residual_dy - (z_e.float() @ dw_e.float().T)

        d_spec = {"expert_ids": list(heal_ids), "base_map": base_map, "delta_map": delta_map, "y_ref": y_ref, "x_flat": x_flat, "mse_before": mse_b}
        self._apply_layer_delta(mlp, "same_lobe_experts", d_spec, eta=1.0)
        y_h, _ = _eval_single_mlp(mlp, gate, layer_idx, x_flat, target_interceptor)
        mse_a = float((y_ref - y_h).float().pow(2).mean().item())
        rep = LayerRidgeHealReport(
            layer_idx=layer_idx,
            target_mode="same_lobe_experts",
            healed_expert_ids=list(heal_ids),
            tokens_used=n_tok,
            residual_mse_before=mse_b,
            residual_mse_after=mse_a,
            mse_reduction_pct=100.0 * (mse_b - mse_a) / max(mse_b, 1e-12) if mse_b > 0.0 else 0.0,
            delta_weight_fro_norm=math.sqrt(sum(float(dw.float().norm().item()) ** 2 for dw in delta_map.values())),
            base_weight_fro_norm=math.sqrt(sum(n * n for n in base_norms)),
            trust_region_clamped=any_clamped,
            dead_channels_clamped=total_dead,
            solver_used=solver_used,
            lambda_eff=lam_eff,
            nullspace_projected=any_proj,
        )
        return d_spec, rep

    @torch.no_grad()
    def heal_model(
        self,
        substrate: CorticalSubstrate,
        reference_mask_or_fn: MaskSpecType,
        target_mask_or_fn: MaskSpecType,
        calibration_input_ids: Union[torch.Tensor, Sequence[torch.Tensor]],
        *,
        heal_expert_ids: Optional[Dict[int, Sequence[int]]] = None,
        lobe_map: Optional[Dict[int, Dict[str, Sequence[int]]]] = None,
        target_lobe: Optional[str] = None,
        anchor_bases: Optional[Dict[int, torch.Tensor]] = None,
        layer_indices: Optional[Sequence[int]] = None,
        calibration_seed: Optional[int] = None,
        return_deltas: bool = False,
    ) -> Union[ModelRidgeHealReport, Tuple[ModelRidgeHealReport, Dict[int, Any]]]:
        eff_seed = validate_calibration_seed(self.cfg.calibration_seed if calibration_seed is None else calibration_seed)
        batches = self._normalize_batches(calibration_input_ids)
        blocks = substrate.discover_moe_blocks()
        layer_num_e = {l: _get_block_num_experts_and_topk(m, g)[0] for l, m, g in blocks}
        block_map = {l: (m, g) for l, m, g in blocks}

        ref_fn, _ = _resolve_router_interceptor(reference_mask_or_fn, layer_num_e)
        tgt_fn, tgt_active = _resolve_router_interceptor(target_mask_or_fn, layer_num_e)

        ref_lg, ref_mtp = self._collect_model_outputs(substrate, batches, ref_fn)
        pre_lg, pre_mtp = self._collect_model_outputs(substrate, batches, tgt_fn)
        kl_before = sum(_compute_kl_divergence(r, c) for r, c in zip(ref_lg, pre_lg)) / len(batches)
        mtp_pairs_pre = [(r, c) for r, c in zip(ref_mtp, pre_mtp) if r is not None and c is not None]
        mtp_kl_before = (sum(_compute_kl_divergence(r, c) for r, c in mtp_pairs_pre) / len(mtp_pairs_pre)) if mtp_pairs_pre else None

        selected = set(layer_indices) if layer_indices is not None else {l for l, _, _ in blocks}
        pre_cap = None if self.cfg.sequential_layerwise else self._capture_layer_inputs(substrate, batches, tgt_fn, None)
        layer_reports: Dict[int, LayerRidgeHealReport] = {}
        layer_deltas: Dict[int, Dict[str, Any]] = {}

        for l_idx, mlp, gate in blocks:
            if l_idx not in selected:
                continue
            x_flat = (
                self._capture_layer_inputs(substrate, batches, tgt_fn, l_idx).get(l_idx)
                if self.cfg.sequential_layerwise
                else (pre_cap.get(l_idx) if pre_cap is not None else None)
            )
            if x_flat is None or int(x_flat.shape[0]) == 0:
                continue

            heal_ids: List[int] = []
            if self.cfg.target_mode == "same_lobe_experts":
                surv = set(tgt_active[l_idx]) if (tgt_active is not None and l_idx in tgt_active) else set(range(layer_num_e[l_idx]))
                if heal_expert_ids is not None and l_idx in heal_expert_ids:
                    heal_ids = sorted({int(e) for e in heal_expert_ids[l_idx] if 0 <= int(e) < layer_num_e[l_idx]})
                elif lobe_map is not None and l_idx in lobe_map and target_lobe is not None:
                    heal_ids = sorted({int(e) for e in lobe_map[l_idx].get(target_lobe, []) if int(e) in surv})
                else:
                    heal_ids = sorted(surv)
                if not heal_ids:
                    continue

            d_spec, l_rep = self._solve_single_layer(
                l_idx, mlp, gate, x_flat, ref_fn, tgt_fn, heal_ids, anchor_bases.get(l_idx) if anchor_bases else None
            )
            layer_deltas[l_idx], layer_reports[l_idx] = d_spec, l_rep

        # NEXTN MTP & Logit KL Alignment Line-Check
        steps = list(self.cfg.step_sizes) + ([0.0] if 0.0 not in self.cfg.step_sizes else [])
        chosen_eta, kl_after, mtp_kl_after, mtp_ok_final = 0.0, kl_before, mtp_kl_before, True

        if layer_deltas:
            for idx_s, eta in enumerate(steps):
                if idx_s > 0 or abs(float(eta) - 1.0) > 1e-12:
                    for l_idx, d_spec in layer_deltas.items():
                        self._apply_layer_delta(block_map[l_idx][0], self.cfg.target_mode, d_spec, float(eta))
                post_lg, post_mtp = self._collect_model_outputs(substrate, batches, tgt_fn)
                cand_kl = sum(_compute_kl_divergence(r, c) for r, c in zip(ref_lg, post_lg)) / len(batches)
                pairs = [(r, c) for r, c in zip(ref_mtp, post_mtp) if r is not None and c is not None]
                cand_mtp = (sum(_compute_kl_divergence(r, c) for r, c in pairs) / len(pairs)) if pairs else None
                logit_ok = cand_kl <= kl_before + float(self.cfg.logit_kl_tolerance)
                mtp_ok = True if (mtp_kl_before is None or cand_mtp is None) else (cand_mtp <= mtp_kl_before + float(self.cfg.mtp_kl_tolerance))
                if logit_ok and mtp_ok:
                    chosen_eta, kl_after, mtp_kl_after, mtp_ok_final = float(eta), cand_kl, cand_mtp, mtp_ok
                    break

            if abs(chosen_eta - 1.0) > 1e-12:
                for l_idx, d_spec in layer_deltas.items():
                    mlp, gate = block_map[l_idx]
                    y_h, _ = _eval_single_mlp(mlp, gate, l_idx, d_spec["x_flat"], tgt_fn)
                    mse_b, mse_a = float(d_spec["mse_before"]), float((d_spec["y_ref"] - y_h).float().pow(2).mean().item())
                    rep = layer_reports[l_idx]
                    rep.residual_mse_after = mse_a
                    rep.mse_reduction_pct = 100.0 * (mse_b - mse_a) / max(mse_b, 1e-12) if mse_b > 0.0 else 0.0
                    rep.delta_weight_fro_norm *= abs(chosen_eta)

        mse_bs = [r.residual_mse_before for r in layer_reports.values()]
        mse_as = [r.residual_mse_after for r in layer_reports.values()]
        mean_b = sum(mse_bs) / len(mse_bs) if mse_bs else 0.0
        mean_a = sum(mse_as) / len(mse_as) if mse_as else 0.0
        model_rep = ModelRidgeHealReport(
            target_mode=self.cfg.target_mode,
            calibration_seed=eff_seed,
            layer_reports=layer_reports,
            chosen_step_size=chosen_eta,
            mean_residual_mse_before=mean_b,
            mean_residual_mse_after=mean_a,
            residual_mse_reduction_pct=100.0 * (mean_b - mean_a) / max(mean_b, 1e-12) if mean_b > 0.0 else 0.0,
            logit_kl_before=kl_before,
            logit_kl_after=kl_after,
            logit_kl_reduction_pct=100.0 * (kl_before - kl_after) / max(kl_before, 1e-12) if kl_before > 0.0 else 0.0,
            mtp_kl_before=mtp_kl_before,
            mtp_kl_after=mtp_kl_after,
            mtp_kl_preserved=mtp_ok_final,
        )
        if not return_deltas:
            return model_rep
        exported = {
            l_idx: (
                (ds["delta"].float() * chosen_eta).to(dtype=ds["delta"].dtype)
                if self.cfg.target_mode == "shared_expert"
                else {e: (dw.float() * chosen_eta).to(dtype=dw.dtype) for e, dw in ds["delta_map"].items()}
            )
            for l_idx, ds in layer_deltas.items()
        }
        return model_rep, exported

    @torch.no_grad()
    def compute_shared_expert_deltas_non_destructive(
        self,
        substrate: CorticalSubstrate,
        reference_mask_or_fn: MaskSpecType,
        target_mask_or_fn: MaskSpecType,
        calibration_input_ids: Union[torch.Tensor, Sequence[torch.Tensor]],
        *,
        anchor_bases: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Tuple[ModelRidgeHealReport, Dict[int, torch.Tensor]]:
        if self.cfg.target_mode != "shared_expert":
            raise ValueError("compute_shared_expert_deltas_non_destructive requires target_mode='shared_expert'.")
        blocks = substrate.discover_moe_blocks()
        orig = {l: m.shared_expert.down_proj.weight.detach().clone() for l, m, _ in blocks if hasattr(m, "shared_expert")}
        try:
            return self.heal_model(substrate, reference_mask_or_fn, target_mask_or_fn, calibration_input_ids, anchor_bases=anchor_bases, return_deltas=True)
        finally:
            for l, m, _ in blocks:
                if l in orig:
                    m.shared_expert.down_proj.weight.data.copy_(orig[l])


__all__ = [
    "RidgeCompensationConfig",
    "LayerRidgeHealReport",
    "ModelRidgeHealReport",
    "ClosedFormRidgeCompensator",
    "solve_ridge_delta_down_proj",
    "validate_calibration_seed",
]
