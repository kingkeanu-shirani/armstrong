from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import ChapSaliencyProfiler
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.subcortical.mtp_free_energy import ComputeRegime


@dataclass
class CaseDynamicKConfig:
    k_min: int = 4
    k_max: int = 8
    eta_case: float = 0.80
    escalation_threshold: float = 0.70
    norm_proxy_mode: Literal["frobenius", "spectral", "ema"] = "frobenius"
    ema_decay: float = 0.95
    spectral_power_iters: int = 4
    use_sentinel_masking: bool = True
    seed: int = 1969


@dataclass
class CaseRoutingDecision:
    layer_idx: int
    selected_experts: torch.Tensor       # [T, k_max] int64 (sentinel = num_experts on skipped slots)
    routing_weights: torch.Tensor        # [T, k_max] float32 (0.0 on skipped slots, sum == 1.0)
    masked_logits: torch.Tensor          # [T, E] float32 (-inf on skipped/unselected experts)
    active_k_per_token: torch.Tensor     # [T] int64 in [k_min_eff, k_max_eff]
    escalated: bool
    escalation_reason: Optional[str]
    mean_active_k: float
    flop_savings_ratio: float


@dataclass
class CaseTelemetry:
    total_tokens: int = 0
    total_possible_expert_evals: int = 0
    total_active_expert_evals: int = 0
    escalation_calls: int = 0
    s1_calls: int = 0
    per_layer_tokens: Dict[int, int] = field(default_factory=dict)
    per_layer_active_evals: Dict[int, int] = field(default_factory=dict)
    per_layer_possible_evals: Dict[int, int] = field(default_factory=dict)

    @property
    def total_skipped_expert_evals(self) -> int:
        return max(0, self.total_possible_expert_evals - self.total_active_expert_evals)

    @property
    def mean_active_k(self) -> float:
        if self.total_tokens <= 0:
            return 0.0
        return self.total_active_expert_evals / float(self.total_tokens)

    @property
    def flop_savings_ratio(self) -> float:
        if self.total_possible_expert_evals <= 0:
            return 0.0
        return self.total_skipped_expert_evals / float(self.total_possible_expert_evals)

    def estimated_active_params_b(
        self,
        base_active_params_b: float = 3.0,
        non_routed_params_b: float = 0.75,
    ) -> float:
        routed_b = max(0.0, base_active_params_b - non_routed_params_b)
        active_frac = 1.0 - self.flop_savings_ratio
        return non_routed_params_b + routed_b * active_frac

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_tokens": int(self.total_tokens),
            "total_possible_expert_evals": int(self.total_possible_expert_evals),
            "total_active_expert_evals": int(self.total_active_expert_evals),
            "total_skipped_expert_evals": int(self.total_skipped_expert_evals),
            "mean_active_k": round(self.mean_active_k, 4),
            "flop_savings_ratio": round(self.flop_savings_ratio, 6),
            "estimated_active_params_b": round(self.estimated_active_params_b(), 4),
            "escalation_calls": int(self.escalation_calls),
            "s1_calls": int(self.s1_calls),
            "per_layer_mean_k": {
                str(l_idx): round(
                    self.per_layer_active_evals.get(l_idx, 0) / max(toks, 1),
                    4,
                )
                for l_idx, toks in sorted(self.per_layer_tokens.items())
            },
        }


def _power_iteration_spectral_norm_2d(
    weight_2d: torch.Tensor,
    n_iters: int,
    gen: torch.Generator,
) -> float:
    """Deterministic calibration-free top singular value estimate via power iteration."""
    w = weight_2d.detach().float()
    if w.ndim != 2 or w.numel() == 0:
        return 1.0
    m, n = int(w.shape[0]), int(w.shape[1])
    v = torch.randn((n,), generator=gen, dtype=torch.float32).to(device=w.device)
    v = v / v.norm().clamp_min(1e-12)
    sigma = 0.0
    for _ in range(max(1, n_iters)):
        u = torch.mv(w, v)
        u_norm = float(u.norm().item())
        if u_norm <= 1e-12:
            return 0.0
        u = u / u_norm
        v = torch.mv(w.transpose(0, 1), u)
        v_norm = float(v.norm().item())
        if v_norm <= 1e-12:
            return 0.0
        v = v / v_norm
        sigma = v_norm
    return sigma


class CaseDynamicKRouter:
    """
    Contribution-Aware Expert Skipping (CASE + ACE) Dynamic-K Router:
      1. Estimates calibration-free per-expert output norm proxies `nu_{l,j}` across BOTH
         3D fused `Qwen3_5MoeExperts` (`gate_up_proj` / `down_proj`) and `nn.ModuleList`
         (`SyntheticQwen36MoE`), with optional online EMA activation refinement.
      2. Scores top-`k_max` router candidates by `c_{l,j}(x) = p_{l,j}(x) * nu_{l,j}`,
         sorts descending by contribution, and selects minimal `K(x) in [k_min, k_max]`
         (`k_min=4` hard capability floor, `k_max=8`) reaching cumulative contribution
         threshold `eta_case`.
      3. Instant Escalation: forces `K(x) = k_max` whenever `free_energy_regime == SYSTEM2_DELIBERATE`,
         `ghost_alarm_active` is True, or `epistemic_hunger >= escalation_threshold`.
      4. Zero-GEMM Sentinel Masking: skipped slots receive `expert_id = num_experts` and
         `weight = 0.0` (skipped natively by HF `Qwen3_5MoeExperts` and `grouped_mm_experts_forward`),
         plus closed-form top-K gate renormalization over surviving experts.
    """

    def __init__(
        self,
        cfg: Optional[CaseDynamicKConfig] = None,
        expert_norm_proxies: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else CaseDynamicKConfig()
        if self.cfg.k_min < 1:
            raise ValueError(f"k_min must be >= 1, got {self.cfg.k_min}.")
        if self.cfg.k_max < self.cfg.k_min:
            raise ValueError(f"k_max ({self.cfg.k_max}) must be >= k_min ({self.cfg.k_min}).")

        self.expert_norm_proxies: Dict[int, torch.Tensor] = {}
        if expert_norm_proxies is not None:
            for l_idx, vec in expert_norm_proxies.items():
                self.expert_norm_proxies[int(l_idx)] = vec.detach().float().cpu().clone()

        self.free_energy_regime: ComputeRegime = ComputeRegime.SYSTEM1_REFLEX
        self.ghost_alarm_active: bool = False
        self.epistemic_hunger: float = 0.0

        self.telemetry = CaseTelemetry()
        self.latest_decisions: Dict[int, CaseRoutingDecision] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._patched_mlp_forwards: List[Tuple[nn.Module, Callable[..., Any]]] = []
        self._patched_ep_flags: List[Tuple[nn.Module, bool]] = []

    def set_cognitive_state(
        self,
        *,
        free_energy_regime: Optional[Union[ComputeRegime, str]] = None,
        ghost_alarm_active: Optional[bool] = None,
        epistemic_hunger: Optional[float] = None,
    ) -> None:
        if free_energy_regime is not None:
            if isinstance(free_energy_regime, ComputeRegime):
                self.free_energy_regime = free_energy_regime
            else:
                self.free_energy_regime = ComputeRegime(str(free_energy_regime))
        if ghost_alarm_active is not None:
            self.ghost_alarm_active = bool(ghost_alarm_active)
        if epistemic_hunger is not None:
            self.epistemic_hunger = float(epistemic_hunger)

    def reset_telemetry(self) -> None:
        self.telemetry = CaseTelemetry()
        self.latest_decisions.clear()

    def telemetry_report(self) -> Dict[str, Any]:
        return self.telemetry.to_dict()

    @classmethod
    def _estimate_layer_norm_proxy(
        cls,
        mlp: nn.Module,
        layer_idx: int,
        mode: str = "frobenius",
        spectral_power_iters: int = 4,
        seed: int = 1969,
    ) -> torch.Tensor:
        experts = getattr(mlp, "experts", None)
        gate = getattr(mlp, "gate", None)
        num_experts = 0
        if isinstance(experts, nn.ModuleList):
            num_experts = len(experts)
        elif experts is not None:
            d_w, _ = ChapSaliencyProfiler._extract_3d_proj_and_scale(
                experts,
                "down_proj",
                ("down_proj_scale_inv", "down_proj_weight_scale_inv", "weight_scale_inv", "scale"),
            )
            if d_w is not None:
                num_experts = int(d_w.shape[0])
        if num_experts <= 0 and gate is not None:
            w = getattr(gate, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                num_experts = int(w.shape[0])
        if num_experts <= 0:
            return torch.ones(0, dtype=torch.float32)

        norms = torch.ones(num_experts, dtype=torch.float32)
        if experts is None:
            return norms

        gen = torch.Generator().manual_seed(int(seed) + int(layer_idx) * 31)

        with torch.no_grad():
            if isinstance(experts, nn.ModuleList) and len(experts) == num_experts:
                for e_idx, exp in enumerate(experts):
                    down = getattr(exp, "down_proj", None)
                    gate_p = getattr(exp, "gate_proj", None)
                    up_p = getattr(exp, "up_proj", None)
                    d_w = down.weight if isinstance(down, nn.Linear) else getattr(down, "weight", None)
                    g_w = gate_p.weight if isinstance(gate_p, nn.Linear) else getattr(gate_p, "weight", None)
                    u_w = up_p.weight if isinstance(up_p, nn.Linear) else getattr(up_p, "weight", None)
                    if not isinstance(d_w, torch.Tensor) or d_w.is_meta:
                        continue
                    if mode == "spectral":
                        d_norm = _power_iteration_spectral_norm_2d(d_w, spectral_power_iters, gen)
                        in_norm = 1.0
                        if isinstance(g_w, torch.Tensor) and not g_w.is_meta:
                            in_norm = _power_iteration_spectral_norm_2d(g_w, spectral_power_iters, gen)
                            if isinstance(u_w, torch.Tensor) and not u_w.is_meta:
                                u_norm = _power_iteration_spectral_norm_2d(u_w, spectral_power_iters, gen)
                                in_norm = 0.5 * (in_norm + u_norm)
                        norms[e_idx] = float(d_norm * (max(in_norm, 1e-8) ** 0.5))
                    else:
                        d_norm = float(d_w.detach().float().norm().item())
                        if isinstance(g_w, torch.Tensor) and isinstance(u_w, torch.Tensor) and not g_w.is_meta:
                            gu_norm = float(
                                (g_w.detach().float().norm().pow(2) + u_w.detach().float().norm().pow(2))
                                .sqrt()
                                .item()
                            )
                            norms[e_idx] = float(d_norm * (max(gu_norm, 1e-8) ** 0.5))
                        else:
                            norms[e_idx] = d_norm
            else:
                d_w, d_scale = ChapSaliencyProfiler._extract_3d_proj_and_scale(
                    experts,
                    "down_proj",
                    ("down_proj_scale_inv", "down_proj_weight_scale_inv", "weight_scale_inv", "scale"),
                )
                gu_w, gu_scale = ChapSaliencyProfiler._extract_3d_proj_and_scale(
                    experts,
                    "gate_up_proj",
                    ("gate_up_proj_scale_inv", "gate_up_proj_weight_scale_inv", "weight_scale_inv", "scale"),
                )
                if d_w is not None and int(d_w.shape[0]) == num_experts:
                    if mode == "spectral" and d_scale is None:
                        vals = torch.zeros(num_experts, dtype=torch.float32)
                        for e_idx in range(num_experts):
                            d_s = _power_iteration_spectral_norm_2d(d_w[e_idx], spectral_power_iters, gen)
                            if gu_w is not None and int(gu_w.shape[0]) == num_experts and gu_scale is None:
                                gu_s = _power_iteration_spectral_norm_2d(gu_w[e_idx], spectral_power_iters, gen)
                                vals[e_idx] = float(d_s * (max(gu_s, 1e-8) ** 0.5))
                            else:
                                vals[e_idx] = d_s
                        norms = vals
                    else:
                        d_norms = ChapSaliencyProfiler._compute_3d_expert_norms(d_w, scale=d_scale).float()
                        if gu_w is not None and int(gu_w.shape[0]) == num_experts:
                            gu_norms = ChapSaliencyProfiler._compute_3d_expert_norms(
                                gu_w, scale=gu_scale
                            ).float()
                            norms = d_norms * gu_norms.clamp_min(1e-8).sqrt()
                        else:
                            norms = d_norms

        if not torch.isfinite(norms).all() or float(norms.mean().item()) <= 1e-12:
            return torch.ones(num_experts, dtype=torch.float32)
        return (norms / norms.mean().clamp_min(1e-8)).to(dtype=torch.float32)

    def estimate_expert_norm_proxies(
        self,
        substrate: CorticalSubstrate,
        *,
        mode: Optional[Literal["frobenius", "spectral", "ema"]] = None,
    ) -> Dict[int, torch.Tensor]:
        eff_mode = mode if mode is not None else self.cfg.norm_proxy_mode
        if eff_mode == "ema":
            eff_mode = "frobenius"
        proxies: Dict[int, torch.Tensor] = {}
        for l_idx, mlp, _gate in substrate.discover_moe_blocks():
            vec = self._estimate_layer_norm_proxy(
                mlp,
                layer_idx=l_idx,
                mode=eff_mode,
                spectral_power_iters=self.cfg.spectral_power_iters,
                seed=self.cfg.seed,
            )
            self.expert_norm_proxies[l_idx] = vec
            proxies[l_idx] = vec
        return proxies

    def update_ema_norms(
        self,
        layer_idx: int,
        expert_ids: torch.Tensor,
        output_norms: torch.Tensor,
        *,
        num_experts: Optional[int] = None,
    ) -> torch.Tensor:
        """Online EMA calibration of per-expert output norms `nu_{l,j}`."""
        e_ids = expert_ids.detach().reshape(-1).to(dtype=torch.long, device="cpu")
        norms = output_norms.detach().reshape(-1).to(dtype=torch.float32, device="cpu")
        if e_ids.numel() != norms.numel():
            raise ValueError("expert_ids and output_norms must have equal number of elements.")

        cur = self.expert_norm_proxies.get(layer_idx)
        if cur is None:
            n_e = int(num_experts) if num_experts is not None else (int(e_ids.max().item()) + 1 if e_ids.numel() else 0)
            cur = torch.ones(n_e, dtype=torch.float32)
        else:
            cur = cur.clone()

        n_e = int(cur.shape[0])
        if n_e == 0 or e_ids.numel() == 0:
            self.expert_norm_proxies[layer_idx] = cur
            return cur

        valid = (e_ids >= 0) & (e_ids < n_e) & torch.isfinite(norms)
        if not bool(valid.any().item()):
            self.expert_norm_proxies[layer_idx] = cur
            return cur

        v_ids = e_ids[valid]
        v_norms = norms[valid]
        sums = torch.zeros(n_e, dtype=torch.float32)
        cnts = torch.zeros(n_e, dtype=torch.float32)
        sums.index_add_(0, v_ids, v_norms)
        cnts.index_add_(0, v_ids, torch.ones_like(v_norms))

        hit = cnts > 0
        means = torch.zeros_like(sums)
        means[hit] = sums[hit] / cnts[hit]
        decay = float(self.cfg.ema_decay)
        cur[hit] = decay * cur[hit] + (1.0 - decay) * means[hit]
        cur_mean = float(cur.mean().item())
        if cur_mean > 1e-12 and torch.isfinite(cur).all():
            cur = cur / cur_mean
        self.expert_norm_proxies[layer_idx] = cur
        return cur

    def should_escalate(
        self,
        *,
        free_energy_regime: Optional[Union[ComputeRegime, str]] = None,
        ghost_alarm_active: Optional[bool] = None,
        epistemic_hunger: Optional[float] = None,
    ) -> Tuple[bool, Optional[str]]:
        regime = self.free_energy_regime if free_energy_regime is None else free_energy_regime
        if isinstance(regime, str):
            regime_str = regime
        else:
            regime_str = regime.value
        if regime_str == ComputeRegime.SYSTEM2_DELIBERATE.value:
            return (True, "SYSTEM2_DELIBERATE")

        ghost = self.ghost_alarm_active if ghost_alarm_active is None else bool(ghost_alarm_active)
        if ghost:
            return (True, "GHOST_ALARM_ACTIVE")

        hunger = self.epistemic_hunger if epistemic_hunger is None else float(epistemic_hunger)
        if hunger >= float(self.cfg.escalation_threshold):
            return (True, "EPISTEMIC_HUNGER")

        return (False, None)

    def _get_norm_proxy_vec(self, layer_idx: int, num_experts: int, device: torch.device) -> torch.Tensor:
        vec = self.expert_norm_proxies.get(layer_idx)
        if vec is None or int(vec.shape[0]) != num_experts:
            return torch.ones(num_experts, device=device, dtype=torch.float32)
        return vec.to(device=device, dtype=torch.float32).clamp_min(1e-8)

    def select_experts(
        self,
        layer_idx: int,
        router_logits: torch.Tensor,
        *,
        free_energy_regime: Optional[Union[ComputeRegime, str]] = None,
        ghost_alarm_active: Optional[bool] = None,
        epistemic_hunger: Optional[float] = None,
        record_telemetry: bool = True,
    ) -> CaseRoutingDecision:
        """
        Executes Contribution-Aware Expert Skipping (`CASE + ACE`) over `router_logits` `[..., E]`.
        """
        logits_2d = router_logits.reshape(-1, router_logits.shape[-1])
        num_tokens, num_experts = int(logits_2d.shape[0]), int(logits_2d.shape[1])
        device = logits_2d.device

        k_max_eff = min(int(self.cfg.k_max), num_experts)
        k_min_eff = min(int(self.cfg.k_min), k_max_eff)

        if num_tokens == 0 or num_experts == 0:
            empty_idx = torch.empty((num_tokens, k_max_eff), device=device, dtype=torch.long)
            empty_w = torch.empty((num_tokens, k_max_eff), device=device, dtype=torch.float32)
            empty_k = torch.empty((num_tokens,), device=device, dtype=torch.long)
            return CaseRoutingDecision(
                layer_idx=layer_idx,
                selected_experts=empty_idx,
                routing_weights=empty_w,
                masked_logits=logits_2d.float(),
                active_k_per_token=empty_k,
                escalated=False,
                escalation_reason=None,
                mean_active_k=0.0,
                flop_savings_ratio=0.0,
            )

        logits_f = logits_2d.float()
        probs = F.softmax(logits_f, dim=-1)
        top_probs, top_ids = torch.topk(probs, k=k_max_eff, dim=-1)  # [T, k_max]

        nu = self._get_norm_proxy_vec(layer_idx, num_experts, device=device)
        cand_nu = nu[top_ids]  # [T, k_max]
        contrib = top_probs * cand_nu

        # Sort top-k_max candidates by contribution descending
        c_sorted, order = torch.sort(contrib, dim=-1, descending=True)
        p_sorted = top_probs.gather(-1, order)
        id_sorted = top_ids.gather(-1, order)

        escalated, esc_reason = self.should_escalate(
            free_energy_regime=free_energy_regime,
            ghost_alarm_active=ghost_alarm_active,
            epistemic_hunger=epistemic_hunger,
        )

        # Count finite experts available per token (in case CaleMoEMaskRuntime masked some to -inf)
        finite_per_tok = torch.isfinite(logits_f).sum(dim=-1).clamp(min=1, max=k_max_eff)

        if escalated or k_min_eff >= k_max_eff:
            active_k = finite_per_tok.clone()
        else:
            total_c = c_sorted.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            cum_frac = torch.cumsum(c_sorted, dim=-1) / total_c
            reached = cum_frac >= float(self.cfg.eta_case)
            any_reached = reached.any(dim=-1)
            first_idx = torch.argmax(reached.to(dtype=torch.int64), dim=-1)
            k_needed = torch.where(
                any_reached,
                first_idx + 1,
                torch.full_like(first_idx, k_max_eff),
            )
            eff_floor = torch.minimum(
                torch.full_like(k_needed, k_min_eff),
                finite_per_tok,
            )
            active_k = torch.maximum(k_needed, eff_floor)
            active_k = torch.minimum(active_k, finite_per_tok)

        slot_idx = torch.arange(k_max_eff, device=device, dtype=torch.long).unsqueeze(0)
        keep_mask = slot_idx < active_k.unsqueeze(1)  # [T, k_max]

        # Closed-form top-K gate renormalization over surviving slots
        kept_probs = torch.where(keep_mask, p_sorted, torch.zeros_like(p_sorted))
        denom = kept_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        renorm_weights = torch.where(keep_mask, kept_probs / denom, torch.zeros_like(kept_probs))

        # Zero-GEMM Sentinel Masking: skipped slots get expert_id = num_experts, weight = 0.0
        if self.cfg.use_sentinel_masking:
            sentinel = torch.full_like(id_sorted, num_experts)
            selected_experts = torch.where(keep_mask, id_sorted, sentinel)
        else:
            selected_experts = id_sorted

        # Closed-form renormalized masked logits (for nn.Linear router compatibility)
        full_log_probs = F.log_softmax(logits_f, dim=-1)
        selected_bool = torch.zeros((num_tokens, num_experts), device=device, dtype=torch.bool)
        selected_bool.scatter_(1, id_sorted, keep_mask)
        neg_inf = torch.full_like(full_log_probs, float("-inf"))
        masked_lp = torch.where(selected_bool, full_log_probs, neg_inf)
        surviving_log_z = torch.logsumexp(masked_lp, dim=-1, keepdim=True)
        masked_logits = masked_lp - surviving_log_z

        active_sum = int(active_k.sum().item())
        possible_sum = num_tokens * k_max_eff
        mean_k = active_sum / float(num_tokens)
        savings = max(0.0, 1.0 - (active_sum / float(max(possible_sum, 1))))

        decision = CaseRoutingDecision(
            layer_idx=layer_idx,
            selected_experts=selected_experts,
            routing_weights=renorm_weights,
            masked_logits=masked_logits,
            active_k_per_token=active_k,
            escalated=escalated,
            escalation_reason=esc_reason,
            mean_active_k=mean_k,
            flop_savings_ratio=savings,
        )
        self.latest_decisions[layer_idx] = decision

        if record_telemetry:
            self.telemetry.total_tokens += num_tokens
            self.telemetry.total_possible_expert_evals += possible_sum
            self.telemetry.total_active_expert_evals += active_sum
            self.telemetry.per_layer_tokens[layer_idx] = (
                self.telemetry.per_layer_tokens.get(layer_idx, 0) + num_tokens
            )
            self.telemetry.per_layer_active_evals[layer_idx] = (
                self.telemetry.per_layer_active_evals.get(layer_idx, 0) + active_sum
            )
            self.telemetry.per_layer_possible_evals[layer_idx] = (
                self.telemetry.per_layer_possible_evals.get(layer_idx, 0) + possible_sum
            )
            if escalated:
                self.telemetry.escalation_calls += 1
            else:
                self.telemetry.s1_calls += 1

        return decision

    def attach_to_substrate(
        self,
        substrate: CorticalSubstrate,
        *,
        precompute_proxies: bool = True,
        skip_zero_weight_modulelist: bool = True,
    ) -> None:
        """
        Attaches CASE dynamic-K hooks cleanly to BOTH Hugging Face `Qwen3_5MoeForCausalLM`
        (`Qwen3_5MoeTopKRouter` -> Zero-GEMM Sentinel Masking) and `SyntheticQwen36MoE`
        (`nn.Linear` gate + `nn.ModuleList` Zero-GEMM skip).
        """
        self.detach()
        blocks = substrate.discover_moe_blocks()
        if precompute_proxies:
            missing_any = any(l_idx not in self.expert_norm_proxies for l_idx, _, _ in blocks)
            if missing_any:
                self.estimate_expert_norm_proxies(substrate)

        for l_idx, mlp, gate in blocks:
            def _make_gate_hook(layer_id: int):
                def _hook(_mod: nn.Module, _inputs: Tuple[Any, ...], output: Any):
                    if isinstance(output, tuple) and len(output) == 3 and isinstance(output[0], torch.Tensor):
                        raw_logits = output[0]
                        substrate.latest_router_logits[layer_id] = raw_logits.detach()
                        decision = self.select_experts(layer_id, raw_logits)
                        return (
                            raw_logits,
                            decision.routing_weights.to(dtype=raw_logits.dtype),
                            decision.selected_experts,
                        )
                    if isinstance(output, torch.Tensor):
                        substrate.latest_router_logits[layer_id] = output.detach()
                        decision = self.select_experts(layer_id, output)
                        return decision.masked_logits.to(dtype=output.dtype)
                    return output

                return _hook

            handle = gate.register_forward_hook(_make_gate_hook(l_idx))
            self._handles.append(handle)

            experts = getattr(mlp, "experts", None)
            if (
                self.cfg.use_sentinel_masking
                and experts is not None
                and not isinstance(experts, nn.ModuleList)
                and hasattr(experts, "_is_expert_parallel")
            ):
                orig_ep = bool(getattr(experts, "_is_expert_parallel", False))
                self._patched_ep_flags.append((experts, orig_ep))
                setattr(experts, "_is_expert_parallel", True)

            if (
                skip_zero_weight_modulelist
                and isinstance(experts, nn.ModuleList)
                and hasattr(mlp, "shared_expert")
                and hasattr(mlp, "shared_expert_gate")
            ):
                orig_forward = mlp.forward
                self._patched_mlp_forwards.append((mlp, orig_forward))

                def _make_sparse_mlp_forward(
                    layer_id: int,
                    moe_mod: nn.Module,
                ):
                    def _case_mlp_forward(hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                        orig_shape = hidden_states.shape
                        flat = hidden_states.reshape(-1, orig_shape[-1])
                        router_logits = moe_mod.gate(flat)  # Triggers CASE gate hook
                        decision = self.latest_decisions.get(layer_id)
                        num_e = len(moe_mod.experts)
                        if decision is not None and decision.selected_experts.shape[0] == flat.shape[0]:
                            top_indices = decision.selected_experts
                            top_weights = decision.routing_weights.to(dtype=flat.dtype)
                        else:
                            probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
                            top_k = min(int(getattr(moe_mod, "top_k", self.cfg.k_max)), num_e)
                            top_weights, top_indices = torch.topk(probs, k=top_k, dim=-1)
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

                    return _case_mlp_forward

                mlp.forward = _make_sparse_mlp_forward(l_idx, mlp)  # type: ignore[method-assign]

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for mlp, orig_forward in self._patched_mlp_forwards:
            mlp.forward = orig_forward  # type: ignore[method-assign]
        self._patched_mlp_forwards.clear()
        for experts_mod, orig_ep in self._patched_ep_flags:
            setattr(experts_mod, "_is_expert_parallel", orig_ep)
        self._patched_ep_flags.clear()


__all__ = [
    "CaseDynamicKConfig",
    "CaseRoutingDecision",
    "CaseTelemetry",
    "CaseDynamicKRouter",
]
