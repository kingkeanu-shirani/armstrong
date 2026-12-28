"""
Project Armstrong — Checkpoint Gradient-Damage Audit, Ghost Prefill-Hijack Guard
& FlashQLA/FLA Kernel Probe (Flaw #2 Fix).

Prevents silent checkpoint corruption observed in v0.7.0 H100 logs:
  - Stage 1 Proof-2: ``D_reason`` false-alarm rate = ``1.0`` (``NONE: 0/120``,
    ``prefill_skip_invocations: 120``).
  - Stage 2 SFT: loss tripled (``3.007 -> 10.958``).
  - Stage 2 AZR RLVR: ``approx_kl`` exploded to ``4.38e+08`` (``grad_norm = 60,257.6``).
  - Gated DeltaNet fallback: missing ``flash-linear-attention`` / ``causal-conv1d``
    forced 10-50x slower reference PyTorch recurrence loops.

Strictly Ring-1 AST-firewall compliant (zero ``armstrong.rsi`` imports, zero
blind-seed literals, zero global RNG mutations).
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import asdict, dataclass, field
import importlib
import json
import math
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrainingDivergenceRollbackError(RuntimeError):
    """Raised when Stage-2 SFT/RLVR exceeds hard loss or KL divergence ceilings."""


@dataclass
class CheckpointHealthConfig:
    """Hard rollback and re-anchoring thresholds for real-weight checkpoint audits."""

    max_approx_kl: float = 0.05
    max_perplexity_ratio: float = 1.15
    max_sft_loss_delta: float = 0.0
    max_sft_loss_ratio: float = 1.05
    max_reason_far: float = 0.05
    min_reason_none_count: int = 1
    max_grad_norm_alert: float = 50.0


@dataclass
class CheckpointHealthReport:
    """Unified health report covering live KL/PPL, Stage-1 Ghost FAR, and Stage-2 SFT/RLVR."""

    healthy: bool
    reanchor_recommended: bool
    hard_rollback_triggered: bool
    recommended_anchor: str
    reasons: List[str] = field(default_factory=list)
    base_perplexity: Optional[float] = None
    candidate_perplexity: Optional[float] = None
    perplexity_ratio: Optional[float] = None
    mean_kl_vs_base: Optional[float] = None
    max_kl_vs_base: Optional[float] = None
    sft_initial_loss: Optional[float] = None
    sft_final_loss: Optional[float] = None
    sft_loss_delta: Optional[float] = None
    rlvr_max_approx_kl: Optional[float] = None
    rlvr_max_grad_norm: Optional[float] = None
    reason_false_alarm_rate: Optional[float] = None
    reason_none_count: Optional[int] = None
    prefill_skip_invocations: Optional[int] = None
    prefill_skip_hijack_detected: bool = False
    d_reason_accuracy: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _forward_logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=input_ids)
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, dict):
        for key in ("logits", "lm_logits"):
            val = out.get(key)
            if isinstance(val, torch.Tensor):
                return val
    logits = getattr(out, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Unsupported model output type: {type(out).__name__}")


@torch.no_grad()
def compute_model_ppl_and_kl(
    base_model: nn.Module,
    candidate_model: nn.Module,
    eval_batches: Sequence[torch.Tensor],
) -> Dict[str, float]:
    """
    Computes exact FP32 autoregressive perplexity of ``base_model`` and ``candidate_model``
    plus token-level forward KL ``KL(P_base || P_candidate)``.
    """
    if not eval_batches:
        raise ValueError("eval_batches must be non-empty.")

    was_b = base_model.training
    was_c = candidate_model.training
    base_model.eval()
    candidate_model.eval()
    try:
        base_nll_sum = 0.0
        cand_nll_sum = 0.0
        kl_sum = 0.0
        kl_max = 0.0
        total_toks = 0

        for seq in eval_batches:
            if seq.ndim == 1:
                seq = seq.unsqueeze(0)
            if seq.shape[1] < 2:
                continue
            b_logits = _forward_logits(base_model, seq)[:, :-1, :].float()
            c_logits = _forward_logits(candidate_model, seq)[:, :-1, :].float()
            targets = seq[:, 1:].long()

            if not torch.isfinite(c_logits).all():
                return {
                    "base_perplexity": float("inf"),
                    "candidate_perplexity": float("inf"),
                    "perplexity_ratio": float("inf"),
                    "mean_kl_vs_base": float("inf"),
                    "max_kl_vs_base": float("inf"),
                    "tokens_evaluated": float(total_toks),
                }

            b_logp = F.log_softmax(b_logits, dim=-1)
            c_logp = F.log_softmax(c_logits, dim=-1)
            b_prob = b_logp.exp()

            b_nll = F.nll_loss(b_logp.reshape(-1, b_logp.shape[-1]), targets.reshape(-1), reduction="sum")
            c_nll = F.nll_loss(c_logp.reshape(-1, c_logp.shape[-1]), targets.reshape(-1), reduction="sum")
            tok_kl = (b_prob * (b_logp - c_logp)).sum(dim=-1).clamp_min(0.0)

            n_t = int(targets.numel())
            base_nll_sum += float(b_nll.item())
            cand_nll_sum += float(c_nll.item())
            kl_sum += float(tok_kl.sum().item())
            kl_max = max(kl_max, float(tok_kl.max().item()))
            total_toks += n_t

        if total_toks == 0:
            raise ValueError("eval_batches must contain sequences with length >= 2.")

        base_ppl = math.exp(min(base_nll_sum / total_toks, 80.0))
        cand_ppl = math.exp(min(cand_nll_sum / total_toks, 80.0))
        return {
            "base_perplexity": round(base_ppl, 6),
            "candidate_perplexity": round(cand_ppl, 6),
            "perplexity_ratio": round(cand_ppl / max(base_ppl, 1e-12), 6),
            "mean_kl_vs_base": round(kl_sum / total_toks, 8),
            "max_kl_vs_base": round(kl_max, 8),
            "tokens_evaluated": float(total_toks),
        }
    finally:
        if was_b:
            base_model.train()
        if was_c:
            candidate_model.train()


def audit_checkpoint_reports(
    *,
    stage1_proof2_report: Optional[Mapping[str, Any]] = None,
    stage2_omega_report: Optional[Mapping[str, Any]] = None,
    live_metrics: Optional[Mapping[str, float]] = None,
    cfg: Optional[CheckpointHealthConfig] = None,
) -> CheckpointHealthReport:
    """
    Fail-closed auditor for live base-vs-candidate metrics plus Stage-1 / Stage-2 reports (Issues 4.1, 4.2, 6.3).
    Fails closed on empty `{}` reports, missing required fields, and any `NaN`/`inf` metric.
    """
    c = cfg if cfg is not None else CheckpointHealthConfig()
    reasons: List[str] = []
    rollback = False
    reanchor = False
    hijack = False

    rep = CheckpointHealthReport(
        healthy=False,
        reanchor_recommended=False,
        hard_rollback_triggered=False,
        recommended_anchor="clean_base_qwen36",
    )

    if stage1_proof2_report is None and stage2_omega_report is None and live_metrics is None:
        reasons.append("no_audit_evidence_provided")
        rollback = True
        reanchor = True

    if live_metrics is not None:
        req_live = ("base_perplexity", "candidate_perplexity", "perplexity_ratio", "mean_kl_vs_base", "max_kl_vs_base")
        if not isinstance(live_metrics, Mapping) or not live_metrics:
            reasons.append("empty_live_metrics")
            rollback = True
            reanchor = True
        else:
            missing_l = [k for k in req_live if k not in live_metrics or live_metrics[k] is None]
            if missing_l:
                reasons.append(f"missing_live_metrics_fields:{missing_l}")
                rollback = True
                reanchor = True
            else:
                rep.base_perplexity = float(live_metrics["base_perplexity"])
                rep.candidate_perplexity = float(live_metrics["candidate_perplexity"])
                rep.perplexity_ratio = float(live_metrics["perplexity_ratio"])
                rep.mean_kl_vs_base = float(live_metrics["mean_kl_vs_base"])
                rep.max_kl_vs_base = float(live_metrics["max_kl_vs_base"])
                for k_name, v_num in (
                    ("base_perplexity", rep.base_perplexity),
                    ("candidate_perplexity", rep.candidate_perplexity),
                    ("perplexity_ratio", rep.perplexity_ratio),
                    ("mean_kl_vs_base", rep.mean_kl_vs_base),
                    ("max_kl_vs_base", rep.max_kl_vs_base),
                ):
                    if not math.isfinite(v_num) or v_num < 0.0:
                        reasons.append(f"invalid_live_metric:{k_name}={v_num}")
                        rollback = True
                        reanchor = True
                if math.isfinite(rep.perplexity_ratio) and rep.perplexity_ratio > c.max_perplexity_ratio:
                    reasons.append(
                        f"perplexity_ratio={rep.perplexity_ratio:.4f} > {c.max_perplexity_ratio:.4f}"
                    )
                    rollback = True
                    reanchor = True
                if math.isfinite(rep.mean_kl_vs_base) and rep.mean_kl_vs_base > c.max_approx_kl:
                    reasons.append(f"mean_kl_vs_base={rep.mean_kl_vs_base:.6f} > {c.max_approx_kl:.6f}")
                    rollback = True
                    reanchor = True

    if stage1_proof2_report is not None:
        if not isinstance(stage1_proof2_report, Mapping) or not stage1_proof2_report:
            reasons.append("empty_stage1_proof2_report")
            rollback = True
            reanchor = True
        else:
            ghost = stage1_proof2_report.get("ghost_alarm_metrics")
            tool = stage1_proof2_report.get("neuromorphic_tool_pruned")
            if not isinstance(ghost, Mapping) or "reason_false_alarm_rate" not in ghost or ghost["reason_false_alarm_rate"] is None:
                reasons.append("missing_stage1_reason_false_alarm_rate")
                rollback = True
            else:
                far_v = float(ghost["reason_false_alarm_rate"])
                rep.reason_false_alarm_rate = far_v
                if (not math.isfinite(far_v)) or far_v < 0.0 or far_v > c.max_reason_far:
                    reasons.append(f"reason_false_alarm_rate={far_v} invalid or > {c.max_reason_far:.4f}")
                    rollback = True
            counts = (ghost.get("counts_by_kind") if isinstance(ghost, Mapping) else None) or {}
            none_cnt = counts.get("NONE") if isinstance(counts, Mapping) else None
            prefill_skips = tool.get("prefill_skip_invocations") if isinstance(tool, Mapping) else None
            d_reason = tool.get("D_reason") if isinstance(tool, Mapping) else None

            if none_cnt is not None:
                rep.reason_none_count = int(none_cnt)
            if prefill_skips is not None:
                rep.prefill_skip_invocations = int(prefill_skips)
            if d_reason is not None:
                dr_v = float(d_reason)
                rep.d_reason_accuracy = dr_v
                if not math.isfinite(dr_v):
                    reasons.append(f"non_finite_d_reason_accuracy={dr_v}")
                    rollback = True

            if (
                rep.reason_none_count is not None
                and rep.reason_none_count < c.min_reason_none_count
                and (rep.prefill_skip_invocations or 0) > 0
            ):
                hijack = True
                reasons.append(
                    f"ghost_prefill_hijack: NONE={rep.reason_none_count}, "
                    f"prefill_skip_invocations={rep.prefill_skip_invocations}"
                )
                rollback = True

    if stage2_omega_report is not None:
        if not isinstance(stage2_omega_report, Mapping) or not stage2_omega_report:
            reasons.append("empty_stage2_omega_report")
            rollback = True
            reanchor = True
        else:
            stages = stage2_omega_report.get("stages", stage2_omega_report)
            if not isinstance(stages, Mapping) or not stages:
                reasons.append("empty_stage2_stages")
                rollback = True
                reanchor = True
            else:
                sft = stages.get("stage1_sft_brain_v1")
                rlvr = stages.get("stage2_azr_tree_grpo")
                has_any_stage_metric = False
                if isinstance(sft, Mapping) and ("initial_loss" in sft or "final_loss" in sft):
                    if "initial_loss" not in sft or "final_loss" not in sft:
                        reasons.append("incomplete_sft_loss_fields")
                        rollback = True
                        reanchor = True
                    else:
                        has_any_stage_metric = True
                        init_l = float(sft["initial_loss"])
                        fin_l = float(sft["final_loss"])
                        delta_l = float(sft.get("loss_delta", fin_l - init_l))
                        rep.sft_initial_loss = init_l
                        rep.sft_final_loss = fin_l
                        rep.sft_loss_delta = delta_l
                        if (
                            (not math.isfinite(init_l))
                            or (not math.isfinite(fin_l))
                            or (not math.isfinite(delta_l))
                            or init_l < 0.0
                            or fin_l < 0.0
                            or delta_l > c.max_sft_loss_delta
                            or (init_l > 0.0 and fin_l > init_l * c.max_sft_loss_ratio)
                        ):
                            reasons.append(
                                f"sft_loss_degraded_or_invalid: {init_l} -> {fin_l} (delta={delta_l})"
                            )
                            rollback = True
                            reanchor = True

                if isinstance(rlvr, Mapping) and rlvr:
                    kl_hist = [float(x) for x in (rlvr.get("kl_history") or [])]
                    fin_metrics = rlvr.get("final_metrics", {}) or {}
                    if "approx_kl" in fin_metrics:
                        kl_hist.append(float(fin_metrics["approx_kl"]))
                    if kl_hist:
                        has_any_stage_metric = True
                        if any((not math.isfinite(x)) or x < 0.0 for x in kl_hist):
                            rep.rlvr_max_approx_kl = float("nan")
                            reasons.append("rlvr_approx_kl_non_finite_or_negative")
                            rollback = True
                            reanchor = True
                        else:
                            max_kl = max(kl_hist)
                            rep.rlvr_max_approx_kl = max_kl
                            if max_kl > c.max_approx_kl:
                                reasons.append(f"rlvr_approx_kl_explosion: max={max_kl:.6g} > {c.max_approx_kl}")
                                rollback = True
                                reanchor = True

                    gn = rlvr.get("final_cortex_logit_grad_norm")
                    if gn is not None:
                        has_any_stage_metric = True
                        gn_v = float(gn)
                        rep.rlvr_max_grad_norm = gn_v
                        if (not math.isfinite(gn_v)) or gn_v < 0.0 or gn_v > c.max_grad_norm_alert:
                            reasons.append(
                                f"rlvr_grad_norm_invalid_or_spike={gn_v} > {c.max_grad_norm_alert:.4f}"
                            )
                            rollback = True
                            reanchor = True

                if not has_any_stage_metric:
                    reasons.append("stage2_report_missing_required_metrics")
                    rollback = True
                    reanchor = True

    rep.prefill_skip_hijack_detected = hijack
    rep.hard_rollback_triggered = rollback
    rep.reanchor_recommended = reanchor
    rep.healthy = not rollback
    rep.reasons = reasons
    rep.recommended_anchor = "clean_base_qwen36" if reanchor else ("recalibrate_ghost_sentinels" if rollback else "keep_candidate")
    return rep


def audit_checkpoint_report_files(
    *,
    stage1_proof2_path: Optional[Path | str] = None,
    stage2_omega_path: Optional[Path | str] = None,
    cfg: Optional[CheckpointHealthConfig] = None,
) -> CheckpointHealthReport:
    """Fail-closed checkpoint report file auditor (Issues 4.1, 4.2, 6.3).

    NEVER fails open as ``healthy=True`` when required audit artifacts are missing.
    """
    missing: List[str] = []
    s1 = None
    s2 = None
    if stage1_proof2_path is not None:
        p1 = Path(stage1_proof2_path)
        if p1.is_file():
            s1 = json.loads(p1.read_text(encoding="utf-8"))
        else:
            missing.append(f"missing_stage1_proof2_report:{p1}")
    if stage2_omega_path is not None:
        p2 = Path(stage2_omega_path)
        if p2.is_file():
            s2 = json.loads(p2.read_text(encoding="utf-8"))
        else:
            missing.append(f"missing_stage2_omega_report:{p2}")
    if s1 is None and s2 is None:
        if not missing:
            missing.append("no_audit_reports_provided")
        return CheckpointHealthReport(
            healthy=False,
            reanchor_recommended=True,
            hard_rollback_triggered=True,
            recommended_anchor="clean_base_qwen36",
            reasons=missing,
        )
    rep = audit_checkpoint_reports(stage1_proof2_report=s1, stage2_omega_report=s2, cfg=cfg)
    if missing:
        rep.reasons.extend(missing)
        rep.healthy = False
        rep.hard_rollback_triggered = True
        rep.reanchor_recommended = True
        rep.recommended_anchor = "clean_base_qwen36"
    return rep


def audit_checkpoint_health(
    candidate_model: nn.Module,
    base_model: nn.Module,
    eval_batches: Sequence[torch.Tensor],
    *,
    stage1_proof2_report: Optional[Mapping[str, Any]] = None,
    stage2_omega_report: Optional[Mapping[str, Any]] = None,
    cfg: Optional[CheckpointHealthConfig] = None,
) -> CheckpointHealthReport:
    """Live base-vs-candidate perplexity/KL health gate with optional Stage-1/Stage-2 reports."""
    live = compute_model_ppl_and_kl(base_model, candidate_model, eval_batches)
    return audit_checkpoint_reports(
        stage1_proof2_report=stage1_proof2_report,
        stage2_omega_report=stage2_omega_report,
        live_metrics=live,
        cfg=cfg,
    )


class Stage2TrainingRollbackGuard:
    """
    Online SFT/RLVR watchdog enforcing hard rollback whenever SFT loss rises or
    RLVR ``approx_kl > max_approx_kl`` (default ``0.05``).
    """

    def __init__(self, model: nn.Module, cfg: Optional[CheckpointHealthConfig] = None) -> None:
        self.model = model
        self.cfg = cfg if cfg is not None else CheckpointHealthConfig()
        self._snapshot: Dict[str, torch.Tensor] = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        self.initial_sft_loss: Optional[float] = None
        self.rollbacks: int = 0
        self.last_reason: str = ""

    @torch.no_grad()
    def rollback(self, reason: str) -> None:
        cur_sd = self.model.state_dict()
        for k, saved in self._snapshot.items():
            if k in cur_sd:
                cur_sd[k].copy_(saved.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype))
        self.rollbacks += 1
        self.last_reason = str(reason)

    def check_sft_step(self, loss_value: float, *, raise_on_rollback: bool = True) -> bool:
        val = float(loss_value)
        if (not math.isfinite(val)) or val < 0.0:
            reason = f"invalid_sft_loss={val}"
            self.rollback(reason)
            if raise_on_rollback:
                raise TrainingDivergenceRollbackError(reason)
            return False
        if self.initial_sft_loss is None:
            self.initial_sft_loss = val
            return True
        max_ok = max(self.initial_sft_loss + self.cfg.max_sft_loss_delta, self.initial_sft_loss * self.cfg.max_sft_loss_ratio)
        if val > max_ok:
            reason = f"sft_loss_increase: initial={self.initial_sft_loss:.4f}, current={val:.4f} > {max_ok:.4f}"
            self.rollback(reason)
            if raise_on_rollback:
                raise TrainingDivergenceRollbackError(reason)
            return False
        return True

    def check_rlvr_step(
        self,
        approx_kl: float,
        *,
        grad_norm: Optional[float] = None,
        raise_on_rollback: bool = True,
    ) -> bool:
        kl = float(approx_kl)
        if (not math.isfinite(kl)) or kl < 0.0 or kl > self.cfg.max_approx_kl:
            reason = f"rlvr_approx_kl_invalid_or_exceeded: {kl:.6g} (allowed [0, {self.cfg.max_approx_kl:.6g}])"
            self.rollback(reason)
            if raise_on_rollback:
                raise TrainingDivergenceRollbackError(reason)
            return False
        if grad_norm is not None:
            gn = float(grad_norm)
            if (not math.isfinite(gn)) or gn < 0.0 or gn > self.cfg.max_grad_norm_alert:
                reason = f"rlvr_grad_norm_invalid_or_exceeded: {gn:.4f} (allowed [0, {self.cfg.max_grad_norm_alert:.4f}])"
                self.rollback(reason)
                if raise_on_rollback:
                    raise TrainingDivergenceRollbackError(reason)
                return False
        return True


class GhostPrefillHijackGuard:
    """
    40-layer Ghost prefill-hijack circuit breaker preventing saturated sentinels from
    hijacking 100% of ``D_reason`` prompts (as in v0.7.0 Proof-2: ``NONE=0/120``).
    """

    def __init__(
        self,
        *,
        window_size: int = 32,
        max_trigger_fraction: float = 0.85,
        min_samples_before_trip: int = 8,
    ) -> None:
        self.window_size = max(4, int(window_size))
        self.max_trigger_fraction = float(max_trigger_fraction)
        self.min_samples_before_trip = max(2, int(min_samples_before_trip))
        self._history: Deque[bool] = deque(maxlen=self.window_size)
        self.vetoes_issued: int = 0
        self.circuit_open: bool = False

    def observe_and_filter(
        self,
        alarm_kind: str,
        *,
        active_trigger_layers: Sequence[int] = (),
        total_active_sentinels: int = 40,
        astrocyte_futility_veto: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:
        raw_kind = str(alarm_kind).upper()
        triggered = raw_kind != "NONE"
        self._history.append(triggered)

        trigger_rate = sum(1 for x in self._history if x) / max(len(self._history), 1)
        layer_saturation = len(active_trigger_layers) / max(int(total_active_sentinels), 1)

        if len(self._history) >= self.min_samples_before_trip and trigger_rate >= self.max_trigger_fraction:
            self.circuit_open = True
        elif trigger_rate <= (self.max_trigger_fraction * 0.55):
            self.circuit_open = False

        veto = False
        reason = "pass"
        if triggered and astrocyte_futility_veto:
            veto = True
            reason = "astrocyte_futility_veto"
        elif triggered and self.circuit_open and layer_saturation >= 0.75:
            veto = True
            reason = "sentinel_saturation_hijack_breaker"

        if veto:
            self.vetoes_issued += 1
            return "NONE", {
                "vetoed": True,
                "raw_kind": raw_kind,
                "reason": reason,
                "rolling_trigger_rate": round(trigger_rate, 4),
                "layer_saturation": round(layer_saturation, 4),
                "circuit_open": self.circuit_open,
            }

        return raw_kind, {
            "vetoed": False,
            "raw_kind": raw_kind,
            "reason": reason,
            "rolling_trigger_rate": round(trigger_rate, 4),
            "layer_saturation": round(layer_saturation, 4),
            "circuit_open": self.circuit_open,
        }


def probe_gdn_kernel_backend() -> Dict[str, Any]:
    """
    Probes runtime availability of fused Triton/TileLang/CUDA Gated DeltaNet kernels
    (``flash-linear-attention`` / FlashQLA and ``causal-conv1d``) vs reference PyTorch loops.
    """
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = None
    compute_cap = None
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        gpu_name = str(props.name)
        compute_cap = f"sm_{props.major}{props.minor}"

    modules: Dict[str, Dict[str, Any]] = {}
    for mod_name, attrs in (
        ("fla", ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")),
        ("fla.ops.gated_delta_rule", ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")),
        ("causal_conv1d", ("causal_conv1d_fn", "causal_conv1d_update")),
        ("triton", ("__version__",)),
    ):
        try:
            mod = importlib.import_module(mod_name)
            found = {a: hasattr(mod, a) for a in attrs}
            modules[mod_name] = {
                "installed": True,
                "version": str(getattr(mod, "__version__", "unknown")),
                "symbols": found,
            }
        except (ImportError, OSError, RuntimeError) as exc:
            modules[mod_name] = {
                "installed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "symbols": {a: False for a in attrs},
            }

    has_fla = bool(
        modules["fla.ops.gated_delta_rule"]["installed"]
        and modules["fla.ops.gated_delta_rule"]["symbols"].get("chunk_gated_delta_rule")
    ) or bool(
        modules["fla"]["installed"]
        and modules["fla"]["symbols"].get("chunk_gated_delta_rule")
    )
    has_cc1d = bool(
        modules["causal_conv1d"]["installed"]
        and modules["causal_conv1d"]["symbols"].get("causal_conv1d_fn")
    )

    fused_active = bool(cuda_ok and has_fla and has_cc1d)
    backend = "fused_triton_cuda" if fused_active else "reference_pytorch_fallback"
    return {
        "backend": backend,
        "fused_gdn_ready": fused_active,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "compute_capability": compute_cap,
        "torch_version": str(torch.__version__),
        "has_flash_linear_attention": has_fla,
        "has_causal_conv1d": has_cc1d,
        "has_triton": bool(modules["triton"]["installed"]),
        "sm120_blackwell_profile": compute_cap == "sm_120",
        "setup_script": "scripts/setup_flashqla_kernels.sh",
        "modules": modules,
    }
