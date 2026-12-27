"""
Project Armstrong — Ring-1 MoE SFT/RLVR Stabilizer (`v0.7.1`).

Addresses Stage-2 BF16 MoE SFT/RLVR divergence via an evolvable Ring-1
`# EVOLVE-BLOCK: moe_rlvr_policy` covering:
  1. 1D RMSNorm freezing (`freeze_rmsnorm_1d=True`) to stop BF16 variance drift.
  2. Warmed decoupled router (`5e-6`) vs. boundary (`2e-5`) AdamW learning rates.
  3. Gradient norm clipping (`clip_grad_norm_(1.0)`) and FP32 logit `log_softmax`.
  4. `GSPO-token` length-normalized sequence importance ratios with `tanh` log-ratio
     soft-clamping and asymmetric `[1 - eps_low, 1 + eps_high]` clipping.
  5. Rollout Routing Replay (`R3RoutingReplayLock`) locking MoE top-K expert support
     to the rollout routing mask during policy-gradient updates.
  6. Exact `0.0` `<obs>...</obs>` token gradient masking (pre-`log_softmax` zeroing).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cortex.substrate import CorticalSubstrate


def resolve_moe_rlvr_policy(variant: str = "gspo_r3_stabilized") -> Dict[str, Any]:
    """
    Returns typed Stage-1/Stage-2 MoE SFT & RLVR stabilization hyperparameters.
    Wrapped in a Ring-1 `# EVOLVE-BLOCK: moe_rlvr_policy` so air-gapped Rung-3 RSI
    can evolve, verify, and promote the stabilizer genome endogenously.
    """
    # EVOLVE-BLOCK-START: moe_rlvr_policy
    key = str(variant).strip().lower()
    if key == "v070_broken_baseline":
        return {
            "policy_name": "v070_broken_baseline",
            "freeze_rmsnorm_1d": False,
            "use_decoupled_lrs": False,
            "router_lr": 3e-3,
            "boundary_lr": 3e-3,
            "warmup_steps": 0,
            "max_grad_norm": 0.0,
            "fp32_log_softmax": False,
            "fp32_master_weights": False,
            "ratio_mode": "token_raw",
            "seq_mix_weight": 0.0,
            "log_ratio_clamp": 0.0,
            "clip_eps_low": 8.0,
            "clip_eps_high": 8.0,
            "kl_beta": 0.04,
            "use_r3_routing_replay": False,
        }
    if key == "gspo_r3_conservative":
        return {
            "policy_name": "gspo_r3_conservative",
            "freeze_rmsnorm_1d": True,
            "use_decoupled_lrs": True,
            "router_lr": 2e-6,
            "boundary_lr": 8e-6,
            "warmup_steps": 2,
            "max_grad_norm": 1.0,
            "fp32_log_softmax": True,
            "fp32_master_weights": True,
            "ratio_mode": "gspo_token",
            "seq_mix_weight": 0.80,
            "log_ratio_clamp": 1.0,
            "clip_eps_low": 0.18,
            "clip_eps_high": 0.24,
            "kl_beta": 0.08,
            "use_r3_routing_replay": True,
        }
    return {
        "policy_name": "gspo_r3_stabilized",
        "freeze_rmsnorm_1d": True,
        "use_decoupled_lrs": True,
        "router_lr": 3e-6,
        "boundary_lr": 1.2e-5,
        "warmup_steps": 2,
        "max_grad_norm": 1.0,
        "fp32_log_softmax": True,
        "fp32_master_weights": True,
        "ratio_mode": "gspo_token",
        "seq_mix_weight": 0.75,
        "log_ratio_clamp": 1.5,
        "clip_eps_low": 0.20,
        "clip_eps_high": 0.28,
        "kl_beta": 0.08,
        "use_r3_routing_replay": True,
    }
    # EVOLVE-BLOCK-END


@dataclass
class MoeRlvrPolicyConfig:
    policy_name: str = "gspo_r3_stabilized"
    freeze_rmsnorm_1d: bool = True
    use_decoupled_lrs: bool = True
    router_lr: float = 5e-6
    boundary_lr: float = 2e-5
    warmup_steps: int = 2
    max_grad_norm: float = 1.0
    fp32_log_softmax: bool = True
    fp32_master_weights: bool = True
    ratio_mode: str = "gspo_token"
    seq_mix_weight: float = 0.75
    log_ratio_clamp: float = 1.5
    clip_eps_low: float = 0.20
    clip_eps_high: float = 0.28
    kl_beta: float = 0.04
    use_r3_routing_replay: bool = True

    @classmethod
    def from_variant(cls, variant: str = "gspo_r3_stabilized") -> "MoeRlvrPolicyConfig":
        return cls(**resolve_moe_rlvr_policy(variant))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MoeRlvrPolicyConfig":
        valid = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**valid)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_1d_rmsnorm_param(name: str, param: nn.Parameter) -> bool:
    """Identifies 1D normalization & GDN recurrence-decay vectors (`*norm*`, `a_log`, `dt_bias`)."""
    if param.ndim != 1:
        return False
    low = name.lower()
    return (
        ("norm" in low)
        or ("ln_" in low)
        or low.endswith(".ln")
        or ("a_log" in low)
        or ("dt_bias" in low)
    )


def is_router_gate_param(name: str) -> bool:
    low = name.lower()
    return (".mlp.gate" in low) or low.endswith(".gate.weight") or low.endswith(".gate.bias")


class R3RoutingReplayLock:
    """
    Rollout Routing Replay (R3) for sparse MoE RLVR:
      1. During rollout log-prob capture, records each MoE layer's top-K routed expert mask
         for the batch (`shape [N_tok, E]`).
      2. During subsequent policy-gradient forward passes, suppresses non-rollout experts
         with a large negative logit bias (`-1e4` in FP32 / `-1e3` in BF16) while keeping
         exact router logit gradients on the locked top-K support.
    """

    def __init__(self, top_k: int = 4) -> None:
        self.top_k = max(1, int(top_k))
        self.captured_topk_masks: Dict[int, torch.Tensor] = {}
        self.captured_topk_indices: Dict[int, torch.Tensor] = {}
        self.replay_hits: int = 0
        self.capture_hits: int = 0

    def reset(self) -> None:
        self.captured_topk_masks.clear()
        self.captured_topk_indices.clear()
        self.replay_hits = 0
        self.capture_hits = 0

    @contextmanager
    def capture_rollout(self, substrate: CorticalSubstrate) -> Iterator["R3RoutingReplayLock"]:
        self.reset()
        blocks = substrate.discover_moe_blocks()
        handles: List[torch.utils.hooks.RemovableHandle] = []

        for l_idx, mlp, gate in blocks:
            k_layer = int(getattr(mlp, "top_k", getattr(mlp, "num_experts_per_tok", self.top_k)))

            def _make_capture(lid: int, k_eff: int):
                def _hook(_mod: nn.Module, _inp: Tuple[Any, ...], out: Any) -> Any:
                    if (
                        isinstance(out, tuple)
                        and len(out) >= 3
                        and isinstance(out[0], torch.Tensor)
                        and isinstance(out[2], torch.Tensor)
                    ):
                        lg = out[0]
                        flat = lg.detach().reshape(-1, lg.shape[-1])
                        topk_idx = out[2].detach().reshape(-1, out[2].shape[-1]).long()
                    else:
                        lg = out[0] if isinstance(out, tuple) else out
                        if not isinstance(lg, torch.Tensor) or lg.ndim < 2:
                            return out
                        flat = lg.detach().reshape(-1, lg.shape[-1])
                        k_use = max(1, min(k_eff, int(flat.shape[-1])))
                        _, topk_idx = torch.topk(flat.float(), k=k_use, dim=-1)
                    mask = torch.zeros_like(flat, dtype=torch.bool)
                    mask.scatter_(dim=-1, index=topk_idx, value=True)
                    self.captured_topk_masks[lid] = mask.cpu()
                    self.captured_topk_indices[lid] = topk_idx.cpu()
                    self.capture_hits += 1
                    return out

                return _hook

            handles.append(gate.register_forward_hook(_make_capture(l_idx, k_layer)))

        try:
            yield self
        finally:
            for h in handles:
                h.remove()

    @contextmanager
    def replay_locked(
        self,
        substrate: CorticalSubstrate,
        *,
        enabled: bool = True,
    ) -> Iterator["R3RoutingReplayLock"]:
        if not enabled or not self.captured_topk_masks:
            yield self
            return

        blocks = substrate.discover_moe_blocks()
        handles: List[torch.utils.hooks.RemovableHandle] = []

        for l_idx, _mlp, gate in blocks:
            if l_idx not in self.captured_topk_masks:
                continue

            def _make_replay(lid: int):
                def _hook(_mod: nn.Module, _inp: Tuple[Any, ...], out: Any) -> Any:
                    lg = out[0] if isinstance(out, tuple) else out
                    if not isinstance(lg, torch.Tensor) or lg.ndim < 2:
                        return out
                    saved_mask = self.captured_topk_masks.get(lid)
                    if saved_mask is None:
                        return out
                    flat = lg.reshape(-1, lg.shape[-1])
                    if tuple(flat.shape) != tuple(saved_mask.shape):
                        return out
                    m_dev = saved_mask.to(device=lg.device)
                    penalty = -1000.0 if lg.dtype in (torch.float16, torch.bfloat16) else -1.0e4
                    locked_flat = torch.where(
                        m_dev,
                        flat,
                        flat.detach() * 0.0 + torch.tensor(penalty, device=lg.device, dtype=lg.dtype),
                    )
                    locked = locked_flat.reshape_as(lg)
                    # Hugging Face Qwen3_5MoeTopKRouter returns (router_logits, router_scores, router_indices)
                    # and Qwen3_5MoeSparseMoeBlock unpacks `_, routing_weights, selected_experts = self.gate(...)`!
                    if (
                        isinstance(out, tuple)
                        and len(out) >= 3
                        and lid in self.captured_topk_indices
                    ):
                        saved_idx = self.captured_topk_indices[lid].to(device=lg.device)
                        probs = F.softmax(flat, dtype=torch.float32, dim=-1)
                        vals = probs.gather(dim=-1, index=saved_idx)
                        locked_scores = (
                            vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                        ).to(dtype=lg.dtype)
                        self.replay_hits += 1
                        return (locked, locked_scores, saved_idx) + out[3:]
                    self.replay_hits += 1
                    if isinstance(out, tuple):
                        return (locked,) + out[1:]
                    return locked

                return _hook

            handles.append(gate.register_forward_hook(_make_replay(l_idx)))

        try:
            yield self
        finally:
            for h in handles:
                h.remove()


class MoeRlvrStabilizer:
    """
    Production Ring-1 MoE SFT & RLVR stabilization controller wired into
    `scripts/12_run_omega_train_and_cut.py` and evolved via air-gapped Rung-3 RSI.
    """

    def __init__(
        self,
        cfg: Optional[MoeRlvrPolicyConfig] = None,
        *,
        variant: Optional[str] = None,
    ) -> None:
        if cfg is not None:
            self.cfg = cfg
        elif variant is not None:
            self.cfg = MoeRlvrPolicyConfig.from_variant(variant)
        else:
            self.cfg = MoeRlvrPolicyConfig.from_variant("gspo_r3_stabilized")
        self._fp32_master_pairs: List[Tuple[nn.Parameter, nn.Parameter]] = []

    def build_optimizer(
        self,
        model: nn.Module,
        candidate_params: Sequence[nn.Parameter],
        *,
        lr_override: Optional[float] = None,
    ) -> Tuple[torch.optim.AdamW, List[nn.Parameter], List[str], Dict[str, Any]]:
        """
        Builds AdamW with optional 1D RMSNorm freeze, FP32 master weights for BF16/FP16
        trainable subsets (eliminating BF16 ULP rounding jumps), and decoupled router/boundary LRs.
        """
        self._fp32_master_pairs = []
        cand_ids = {id(p) for p in candidate_params}
        router_params: List[nn.Parameter] = []
        boundary_params: List[nn.Parameter] = []
        frozen_norms: List[str] = []

        for name, param in model.named_parameters():
            if id(param) not in cand_ids:
                continue
            if self.cfg.freeze_rmsnorm_1d and is_1d_rmsnorm_param(name, param):
                param.requires_grad_(False)
                frozen_norms.append(name)
                continue
            if is_router_gate_param(name):
                router_params.append(param)
            else:
                boundary_params.append(param)

        eff_params = router_params + boundary_params
        if not eff_params:
            eff_params = list(candidate_params)
            for p in eff_params:
                p.requires_grad_(True)
            boundary_params = list(eff_params)
            router_params = []

        def _wrap_master(p_list: List[nn.Parameter]) -> List[nn.Parameter]:
            if not self.cfg.fp32_master_weights:
                return p_list
            wrapped: List[nn.Parameter] = []
            for p in p_list:
                if p.dtype in (torch.bfloat16, torch.float16):
                    m = nn.Parameter(p.detach().float().clone(), requires_grad=True)
                    self._fp32_master_pairs.append((p, m))
                    wrapped.append(m)
                else:
                    wrapped.append(p)
            return wrapped

        opt_router = _wrap_master(router_params)
        opt_boundary = _wrap_master(boundary_params)
        opt_all = opt_router + opt_boundary

        if self.cfg.use_decoupled_lrs:
            r_lr = float(self.cfg.router_lr)
            b_lr = float(self.cfg.boundary_lr)
            if lr_override is not None and lr_override > 0:
                scale = min(1.0, float(lr_override) / max(b_lr, 1e-12)) if float(lr_override) < b_lr else 1.0
                r_lr = r_lr * scale
                b_lr = b_lr * scale
            param_groups: List[Dict[str, Any]] = []
            if opt_router:
                param_groups.append({"params": opt_router, "lr": r_lr, "base_lr": r_lr, "group": "router"})
            if opt_boundary:
                param_groups.append({"params": opt_boundary, "lr": b_lr, "base_lr": b_lr, "group": "boundary"})
        else:
            flat_lr = float(lr_override) if (lr_override is not None and lr_override > 0) else float(self.cfg.boundary_lr)
            param_groups = [{"params": opt_all, "lr": flat_lr, "base_lr": flat_lr, "group": "unified"}]

        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.0)
        summary = {
            "policy_name": self.cfg.policy_name,
            "freeze_rmsnorm_1d": bool(self.cfg.freeze_rmsnorm_1d),
            "frozen_rmsnorm_count": len(frozen_norms),
            "fp32_master_weights": bool(self.cfg.fp32_master_weights),
            "fp32_master_tensors": len(self._fp32_master_pairs),
            "router_param_tensors": len(router_params),
            "boundary_param_tensors": len(boundary_params),
            "router_lr": float(param_groups[0]["lr"]) if opt_router else 0.0,
            "boundary_lr": float(param_groups[-1]["lr"]),
            "warmup_steps": int(self.cfg.warmup_steps),
            "use_r3_routing_replay": bool(self.cfg.use_r3_routing_replay),
        }
        return optimizer, eff_params, frozen_norms, summary

    def clip_and_step(
        self,
        optimizer: torch.optim.Optimizer,
        trainable_params: Sequence[nn.Parameter],
    ) -> float:
        """Copies gradients into FP32 masters when active, clips grad norm, steps AdamW, and syncs back."""
        if self._fp32_master_pairs:
            master_params: List[nn.Parameter] = []
            for model_p, master_p in self._fp32_master_pairs:
                if model_p.grad is not None:
                    master_p.grad = model_p.grad.detach().float()
                else:
                    master_p.grad = None
                master_params.append(master_p)
            # Include any natively-FP32 params already in optimizer
            master_ids = {id(m) for _, m in self._fp32_master_pairs}
            all_opt_params = list(master_params)
            for grp in optimizer.param_groups:
                for p in grp["params"]:
                    if id(p) not in master_ids:
                        all_opt_params.append(p)
            g_norm = self.clip_gradients(all_opt_params)
            optimizer.step()
            with torch.no_grad():
                for model_p, master_p in self._fp32_master_pairs:
                    model_p.data.copy_(master_p.data.to(device=model_p.device, dtype=model_p.dtype))
                    model_p.grad = None
            return g_norm

        g_norm = self.clip_gradients(trainable_params)
        optimizer.step()
        return g_norm

    def apply_warmup(self, optimizer: torch.optim.Optimizer, step_idx: int) -> float:
        w_steps = max(0, int(self.cfg.warmup_steps))
        factor = 1.0 if w_steps <= 0 else min(1.0, float(step_idx + 1) / float(w_steps))
        for group in optimizer.param_groups:
            base_lr = float(group.get("base_lr", group["lr"]))
            group["lr"] = base_lr * factor
        return factor

    def clip_gradients(self, trainable_params: Sequence[nn.Parameter]) -> float:
        max_norm = float(self.cfg.max_grad_norm)
        if max_norm > 0.0:
            gn = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm)
            return float(gn.item()) if isinstance(gn, torch.Tensor) else float(gn)
        sq = 0.0
        for p in trainable_params:
            if p.grad is not None:
                sq += float(p.grad.detach().float().pow(2).sum().item())
        return math.sqrt(sq)

    def compute_stabilized_grpo_loss(
        self,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        old_log_probs: torch.Tensor,
        ref_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        obs_mask: torch.Tensor,
        response_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Computes `<obs>`-masked MoE RLVR loss with FP32 `log_softmax`, `GSPO-token`
        length-normalized sequence ratios, soft-clamping, and exact Schulman k3 `approx_kl`.
        """
        active_bool = obs_mask > 0
        if response_mask is not None:
            active_bool = active_bool & (response_mask > 0)
        active_f = active_bool.float()
        denom = active_f.sum().clamp_min(1.0)

        # Exact 0.0 gradient on <obs> tokens: zero out inactive logits BEFORE log_softmax!
        zero_val = torch.zeros((), device=logits.device, dtype=logits.dtype)
        safe_logits = torch.where(active_bool.unsqueeze(-1), logits, zero_val)
        safe_targets = torch.where(active_bool, target_ids, torch.zeros_like(target_ids))

        logits_for_lsm = safe_logits.float() if self.cfg.fp32_log_softmax else safe_logits
        log_probs_vocab = F.log_softmax(logits_for_lsm, dim=-1)
        cur_lp = log_probs_vocab.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1).float()

        old_lp = old_log_probs.float()
        ref_lp = ref_log_probs.float()
        adv = torch.where(active_bool, advantages.float(), torch.zeros_like(cur_lp))

        raw_log_ratio = torch.where(active_bool, cur_lp - old_lp, torch.zeros_like(cur_lp))
        if self.cfg.ratio_mode == "gspo_token":
            seq_counts = active_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            seq_mean_log_ratio = raw_log_ratio.sum(dim=-1, keepdim=True) / seq_counts
            mix = min(max(float(self.cfg.seq_mix_weight), 0.0), 1.0)
            eff_log_ratio = torch.where(
                active_bool,
                mix * seq_mean_log_ratio + (1.0 - mix) * raw_log_ratio,
                torch.zeros_like(raw_log_ratio),
            )
        else:
            eff_log_ratio = raw_log_ratio

        clamp_val = float(self.cfg.log_ratio_clamp)
        if clamp_val > 0.0:
            eff_log_ratio = clamp_val * torch.tanh(eff_log_ratio / clamp_val)
        else:
            eff_log_ratio = 20.0 * torch.tanh(eff_log_ratio / 20.0)

        ratio = torch.exp(eff_log_ratio)
        eps_lo = float(self.cfg.clip_eps_low)
        eps_hi = float(self.cfg.clip_eps_high)
        clipped_ratio = torch.clamp(ratio, 1.0 - eps_lo, 1.0 + eps_hi)

        surr1 = ratio * adv
        surr2 = clipped_ratio * adv
        pg_per_tok = -torch.minimum(surr1, surr2)
        pg_loss = (pg_per_tok * active_f).sum() / denom

        # Unclamped smooth C^1 Schulman k3 KL penalty against reference policy (Audit Issue 4.9):
        # Never flat-clamps ref_diff at +-15 (which kills restoring gradients on diverged tokens).
        d_cap = 12.0
        ref_diff = torch.where(active_bool, ref_lp - cur_lp, torch.zeros_like(cur_lp))
        ref_excess = (ref_diff - d_cap).clamp_min(0.0)
        ref_exp = torch.minimum(ref_diff, torch.full_like(ref_diff, d_cap))
        kl_per_tok = (torch.exp(ref_exp) - ref_exp - 1.0) + (100.0 * ref_excess + 0.5 * ref_excess.pow(2))
        kl_loss = (kl_per_tok * active_f).sum() / denom

        # Approximate PPO/GRPO KL divergence against rollout old_log_probs (smooth unclamped tail)
        old_diff = torch.where(active_bool, old_lp - cur_lp, torch.zeros_like(cur_lp))
        old_excess = (old_diff - d_cap).clamp_min(0.0)
        old_exp = torch.minimum(old_diff, torch.full_like(old_diff, d_cap))
        approx_kl_tok = (torch.exp(old_exp) - old_exp - 1.0) + (100.0 * old_excess + 0.5 * old_excess.pow(2))
        approx_kl = (approx_kl_tok * active_f).sum() / denom

        total_loss = pg_loss + float(self.cfg.kl_beta) * kl_loss
        metrics = {
            "total_loss": total_loss.detach(),
            "pg_loss": pg_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "approx_kl": approx_kl.detach(),
            "mean_ratio": ((ratio * active_f).sum() / denom).detach(),
            "active_token_count": active_f.sum().detach(),
            "masked_obs_token_count": (
                ((obs_mask == 0) & (response_mask > 0)).float().sum().detach()
                if response_mask is not None
                else (obs_mask == 0).float().sum().detach()
            ),
        }
        return total_loss, metrics

    @staticmethod
    def assert_stage1_health(
        *,
        initial_loss: float,
        final_loss: float,
        obs_max_abs_grad: float,
        loss_history: Sequence[float],
    ) -> Dict[str, Any]:
        """Stage-1 SFT hard circuit breakers."""
        all_finite = all(math.isfinite(float(x)) for x in loss_history)
        loss_ok = float(final_loss) <= float(initial_loss) * 1.05 + 1e-6
        obs_ok = float(obs_max_abs_grad) == 0.0
        if not all_finite:
            raise AssertionError(f"Stage 1 SFT circuit breaker: non-finite loss history {loss_history}")
        if not obs_ok:
            raise AssertionError(f"Stage 1 SFT circuit breaker: obs_max_abs_grad={obs_max_abs_grad} != 0.0")
        if not loss_ok:
            raise AssertionError(
                f"Stage 1 SFT circuit breaker: final_sft_loss={final_loss:.6f} > "
                f"initial_sft_loss*1.05 ({initial_loss * 1.05:.6f})"
            )
        return {
            "all_losses_finite": True,
            "sft_loss_bounded": True,
            "obs_zero_grad_verified": True,
            "circuit_breakers_passed": True,
        }

    @staticmethod
    def assert_stage2_health(
        *,
        max_approx_kl: float,
        obs_max_abs_grad: float,
        loss_history: Sequence[float],
        grad_norms: Sequence[float],
        kl_ceiling: float = 0.5,
    ) -> Dict[str, Any]:
        """Stage-2 AZR/Tree-GRPO hard circuit breakers."""
        all_finite = all(math.isfinite(float(x)) for x in loss_history) and all(
            math.isfinite(float(g)) for g in grad_norms
        )
        kl_ok = math.isfinite(float(max_approx_kl)) and float(max_approx_kl) <= float(kl_ceiling)
        obs_ok = float(obs_max_abs_grad) == 0.0
        if not all_finite:
            raise AssertionError("Stage 2 RLVR circuit breaker: non-finite loss or gradient norm detected.")
        if not obs_ok:
            raise AssertionError(f"Stage 2 RLVR circuit breaker: obs_max_abs_grad={obs_max_abs_grad} != 0.0")
        if not kl_ok:
            raise AssertionError(
                f"Stage 2 RLVR circuit breaker: max_approx_kl={max_approx_kl:.6f} > {kl_ceiling:.6f}"
            )
        return {
            "all_losses_and_grads_finite": True,
            "approx_kl_bounded": True,
            "max_approx_kl": round(float(max_approx_kl), 6),
            "kl_ceiling": float(kl_ceiling),
            "obs_zero_grad_verified": True,
            "circuit_breakers_passed": True,
        }
