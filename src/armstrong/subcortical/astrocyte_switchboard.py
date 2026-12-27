"""
Project Armstrong — Tripartite Neuron-Astrocyte-Dendritic Contextual Switchboard (Ring-1).

Synthesizes three cellular/dendritic neuroscience mechanisms into a fast, zero-SGD
subcortical controller compatible with ``AccGhostMonitor`` and ``BasalGangliaGate``:

  1. **Slow Astrocyte Calcium / Evidence Accumulator** (Neural-Astrocyte Hybrid Automata):
     Maintains a slow intracellular calcium/evidence state ``ca_level`` that integrates
     prediction error, cyclic-loop repetition, and epistemic hunger across steps, turning
     short-horizon oscillation into a low-variance futility modulation signal.
  2. **Astromorphic Hebbian Context Compression & Calcium-Gated Replay** (RMAAT):
     Updates a bounded rank-stabilized associative context matrix ``hebbian_context``
     *only* when calcium crosses ``ca_write_threshold`` (preventing noise saturation)
     and prioritizes high-calcium salient traces during SWR replay gating.
  3. **Two-Compartment Dendritic Spiking & Inhibitory Perturbation Recovery** (DS-VLA):
     Separates bottom-up basal sensory drive from top-down apical predictive feedback,
     damping apical reverberation via astrocyte futility modulation and raising a
     low-false-alarm inhibitory loop-break signal (``GLIAL_PERTURB_ESCAPE``) when
     cyclic repetition persists.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import torch


@dataclass
class AstrocyteConfig:
    """Hyperparameters for the slow glial-dendritic switchboard."""

    context_dim: int = 16
    ca_decay: float = 0.82
    ca_error_gain: float = 0.45
    ca_repeat_gain: float = 0.90
    ca_hunger_gain: float = 0.35
    ca_progress_clearance: float = 0.55
    ca_write_threshold: float = 0.30
    ca_replay_threshold: float = 0.42
    hebbian_decay: float = 0.94
    hebbian_lr: float = 0.15
    hebbian_max_norm: float = 4.0
    futility_break_threshold: float = 0.58
    futility_gain: float = 1.60
    min_persist_steps: int = 2
    apical_min_gain: float = 0.15
    inhibitory_slope: float = 6.0
    inhibitory_midpoint: float = 0.52
    history_window: int = 16
    neuron_step_flops: float = 1.0
    astro_overhead_flops: float = 0.04


@dataclass
class DendriticBranchState:
    """Snapshot of the two-compartment dendritic membrane variables."""

    basal_drive: float
    apical_drive: float
    apical_gain: float
    inhibitory_coeff: float
    somatic_potential: float
    spike_active: bool


@dataclass
class AstrocyteStepOutput:
    """Per-step decision and telemetry emitted by ``AstrocyteContextualSwitchboard``."""

    break_loop: bool
    recommended_mode: str
    calcium_level: float
    futility_score: float
    evidence_accumulator: float
    replay_gate_open: bool
    context_novelty: float
    repeat_count: int
    dendritic: DendriticBranchState
    estimated_step_flops: float
    rationale: str


@dataclass
class CalciumTaggedTrace:
    """Compact replay candidate tagged by peak glial calcium salience."""

    trace_id: str
    calcium_tag: float
    novelty: float
    verified: bool
    payload_bytes: int
    metadata: Dict[str, Any] = field(default_factory=dict)


def _sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


class AstrocyteContextualSwitchboard:
    """
    Slow glial calcium/evidence accumulator modulating fast two-compartment dendritic
    gates and branch-wise inhibitory coefficients to break cyclic reasoning/tool loops
    at lower FLOPs and lower false-alarm rates than neuron-only recurrence.
    """

    def __init__(self, cfg: Optional[AstrocyteConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else AstrocyteConfig()
        d = max(4, int(self.cfg.context_dim))
        self.context_dim: int = d
        self.ca_level: float = 0.0
        self.evidence_accumulator: float = 0.0
        self.futility_score: float = 0.0
        self.persistent_high_steps: int = 0
        self.step_count: int = 0
        self.loop_breaks: int = 0
        self.replay_opens: int = 0
        self.inhibitory_recoveries: int = 0
        self.hebbian_context: torch.Tensor = torch.zeros((d, d), dtype=torch.float32)
        self._recent_states: Deque[str] = deque(maxlen=max(4, int(self.cfg.history_window)))
        self._last_state_key: Optional[str] = None
        self._last_vec: torch.Tensor = torch.zeros(d, dtype=torch.float32)
        self._ca_history: List[float] = []
        self._futility_history: List[float] = []

    def reset_episode(self, *, keep_hebbian: bool = False) -> None:
        """Resets fast dendritic/calcium state while optionally preserving Hebbian context."""
        self.ca_level = 0.0
        self.evidence_accumulator = 0.0
        self.futility_score = 0.0
        self.persistent_high_steps = 0
        self.step_count = 0
        self._recent_states.clear()
        self._last_state_key = None
        self._last_vec.zero_()
        self._ca_history.clear()
        self._futility_history.clear()
        if not keep_hebbian:
            self.hebbian_context.zero_()
            self.loop_breaks = 0
            self.replay_opens = 0
            self.inhibitory_recoveries = 0

    def _normalize_vec(self, context_vec: Optional[torch.Tensor]) -> torch.Tensor:
        if context_vec is None:
            return torch.zeros(self.context_dim, dtype=torch.float32)
        v = context_vec.detach().float().reshape(-1).cpu()
        if v.numel() == 0:
            return torch.zeros(self.context_dim, dtype=torch.float32)
        if v.numel() > self.context_dim:
            v = v[: self.context_dim]
        elif v.numel() < self.context_dim:
            padded = torch.zeros(self.context_dim, dtype=torch.float32)
            padded[: v.numel()] = v
            v = padded
        norm = float(v.norm().item())
        if norm > 1e-8:
            v = v / norm
        return v

    @torch.no_grad()
    def _update_hebbian_memory(self, cur_vec: torch.Tensor, prev_vec: torch.Tensor) -> float:
        """Calcium-gated Hebbian context update returning novelty score in [0, 2]."""
        has_signal = float(cur_vec.norm().item()) > 1e-8
        if not has_signal:
            self.hebbian_context.mul_(self.cfg.hebbian_decay)
            return 0.0
        pred = self.hebbian_context @ prev_vec if float(prev_vec.norm().item()) > 1e-8 else torch.zeros_like(cur_vec)
        novelty = float((cur_vec - pred).norm().item())
        self.hebbian_context.mul_(self.cfg.hebbian_decay)
        if self.ca_level >= self.cfg.ca_write_threshold and float(prev_vec.norm().item()) > 1e-8:
            outer = torch.outer(cur_vec, prev_vec)
            self.hebbian_context.add_(outer, alpha=float(self.cfg.hebbian_lr) * min(1.5, self.ca_level))
            h_norm = float(self.hebbian_context.norm().item())
            if h_norm > self.cfg.hebbian_max_norm:
                self.hebbian_context.mul_(self.cfg.hebbian_max_norm / h_norm)
        return novelty

    def step(
        self,
        *,
        state_key: str,
        prediction_error: float,
        basal_signal: float,
        apical_signal: float,
        progressed: bool = False,
        epistemic_hunger: float = 0.0,
        context_vec: Optional[torch.Tensor] = None,
        perturbation_spike: float = 0.0,
    ) -> AstrocyteStepOutput:
        """
        Advances the neuron-astrocyte-dendritic hybrid automaton by one reasoning/tool step.

        When genuine forward progress occurs (``progressed=True``), slow calcium clears
        proportionally and resets persistence so deep non-cyclic reasoning never triggers
        false-alarm aborts.
        """
        self.step_count += 1
        sk = str(state_key)
        prior_exact = self._recent_states.count(sk)
        immediate_repeat = 1.0 if (self._last_state_key is not None and sk == self._last_state_key) else 0.0
        cycle_density = min(1.5, 0.55 * float(prior_exact) + 0.65 * immediate_repeat)
        self._recent_states.append(sk)
        self._last_state_key = sk

        err_pos = max(0.0, min(2.0, float(prediction_error)))
        hunger_pos = max(0.0, min(1.5, float(epistemic_hunger)))
        pert_pos = max(0.0, min(2.0, float(perturbation_spike)))

        # Slow glial calcium / evidence accumulation (clears on verified progress)
        drive = (
            self.cfg.ca_error_gain * err_pos
            + self.cfg.ca_repeat_gain * cycle_density
            + self.cfg.ca_hunger_gain * hunger_pos
            + 0.45 * pert_pos
        )
        lam = float(self.cfg.ca_decay)
        ca_next = lam * self.ca_level + (1.0 - lam) * drive
        if progressed and cycle_density == 0.0:
            ca_next *= max(0.0, 1.0 - float(self.cfg.ca_progress_clearance))
            self.evidence_accumulator = max(0.0, self.evidence_accumulator - 0.65)
            self.persistent_high_steps = 0
        elif progressed:
            ca_next *= 0.80
        self.ca_level = max(0.0, min(2.0, ca_next))

        # Evidence accumulator responds specifically to *sustained* unproductive repetition/error
        if (cycle_density > 0.0 or (err_pos > 0.65 and not progressed)) and not (progressed and prior_exact == 0):
            ev_inc = (0.45 * cycle_density) + (0.25 * max(0.0, err_pos - 0.25)) + (0.20 * hunger_pos)
            self.evidence_accumulator = min(3.0, self.evidence_accumulator + ev_inc)
        else:
            self.evidence_accumulator = max(0.0, 0.78 * self.evidence_accumulator)

        # Update calcium-gated astromorphic Hebbian context memory
        cur_vec = self._normalize_vec(context_vec)
        novelty = self._update_hebbian_memory(cur_vec, self._last_vec)
        self._last_vec = cur_vec

        # Futility modulation integrates calcium level and persistent evidence
        fut_raw = float(self.cfg.futility_gain) * (0.55 * self.ca_level + 0.30 * min(2.0, self.evidence_accumulator) - 0.42)
        self.futility_score = _sigmoid(fut_raw)

        # Two-compartment dendritic gating + inhibitory perturbation recovery
        inh_coeff = _sigmoid(float(self.cfg.inhibitory_slope) * (self.ca_level - float(self.cfg.inhibitory_midpoint)))
        if pert_pos > 0.5:
            # Boost branch-wise inhibition immediately on sensory/tool perturbation
            inh_coeff = min(0.99, inh_coeff + 0.25 * min(1.0, pert_pos))
            self.inhibitory_recoveries += 1

        apical_gain = max(
            float(self.cfg.apical_min_gain),
            min(1.0, 1.0 - (1.0 - float(self.cfg.apical_min_gain)) * self.futility_score),
        )
        b_drive = float(basal_signal)
        a_drive = float(apical_signal)
        somatic = b_drive + apical_gain * a_drive - inh_coeff * (0.6 * cycle_density + 0.35 * max(0.0, a_drive))
        spike_active = somatic >= 0.45

        if self.futility_score >= float(self.cfg.futility_break_threshold) and (prior_exact >= 1 or immediate_repeat > 0.0):
            self.persistent_high_steps += 1
        elif progressed and prior_exact == 0:
            self.persistent_high_steps = 0
        else:
            self.persistent_high_steps = max(0, self.persistent_high_steps - 1)

        break_loop = bool(self.persistent_high_steps >= int(self.cfg.min_persist_steps))
        replay_open = bool(self.ca_level >= float(self.cfg.ca_replay_threshold) or novelty >= 0.85)
        if replay_open:
            self.replay_opens += 1

        if break_loop:
            self.loop_breaks += 1
            mode = "GLIAL_PERTURB_ESCAPE"
            rationale = (
                f"Astrocyte futility {self.futility_score:.3f} >= {self.cfg.futility_break_threshold:.2f} "
                f"with persist={self.persistent_high_steps} (repeats={prior_exact}, ca={self.ca_level:.3f})."
            )
            # Partial calcium refractory reset after issuing an escape perturbation
            self.ca_level *= 0.45
            self.evidence_accumulator *= 0.40
            self.persistent_high_steps = 0
        elif inh_coeff >= 0.65 and not progressed:
            mode = "DENDRITIC_INHIBIT_DAMP"
            rationale = f"Apical gain damped to {apical_gain:.3f} via inhibition {inh_coeff:.3f}."
        else:
            mode = "TRIPARTITE_STEADY"
            rationale = f"Steady evidence integration (ca={self.ca_level:.3f}, fut={self.futility_score:.3f})."

        est_flops = float(self.cfg.neuron_step_flops) * (0.35 + 0.65 * apical_gain) + float(self.cfg.astro_overhead_flops)
        self._ca_history.append(self.ca_level)
        self._futility_history.append(self.futility_score)

        return AstrocyteStepOutput(
            break_loop=break_loop,
            recommended_mode=mode,
            calcium_level=round(self.ca_level, 6),
            futility_score=round(self.futility_score, 6),
            evidence_accumulator=round(self.evidence_accumulator, 6),
            replay_gate_open=replay_open,
            context_novelty=round(novelty, 6),
            repeat_count=int(prior_exact),
            dendritic=DendriticBranchState(
                basal_drive=round(b_drive, 6),
                apical_drive=round(a_drive, 6),
                apical_gain=round(apical_gain, 6),
                inhibitory_coeff=round(inh_coeff, 6),
                somatic_potential=round(somatic, 6),
                spike_active=spike_active,
            ),
            estimated_step_flops=round(est_flops, 6),
            rationale=rationale,
        )

    def calcium_gated_replay(
        self,
        traces: Sequence[CalciumTaggedTrace],
        *,
        max_traces: int = 8,
        byte_budget: Optional[int] = None,
    ) -> Tuple[List[CalciumTaggedTrace], Dict[str, Any]]:
        """
        RMAAT-inspired calcium-gated replay selector: keeps verified traces whose
        calcium tag clears ``ca_replay_threshold`` (plus high-novelty exceptions) and
        packs them under an optional byte budget.
        """
        eligible = [
            tr
            for tr in traces
            if tr.verified
            and (tr.calcium_tag >= float(self.cfg.ca_replay_threshold) or tr.novelty >= 0.85)
        ]
        eligible.sort(key=lambda t: (-(t.calcium_tag + 0.35 * t.novelty), t.payload_bytes, t.trace_id))
        selected: List[CalciumTaggedTrace] = []
        used_bytes = 0
        for tr in eligible:
            if len(selected) >= max(1, int(max_traces)):
                break
            if byte_budget is not None and (used_bytes + tr.payload_bytes) > int(byte_budget):
                continue
            selected.append(tr)
            used_bytes += int(tr.payload_bytes)
        total_bytes = sum(int(t.payload_bytes) for t in traces)
        comp_ratio = float(total_bytes) / float(max(1, used_bytes)) if used_bytes > 0 else 0.0
        return selected, {
            "total_candidates": len(traces),
            "eligible_count": len(eligible),
            "selected_count": len(selected),
            "total_bytes": total_bytes,
            "retained_bytes": used_bytes,
            "compression_ratio": round(comp_ratio, 4),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "step_count": int(self.step_count),
            "loop_breaks": int(self.loop_breaks),
            "replay_opens": int(self.replay_opens),
            "inhibitory_recoveries": int(self.inhibitory_recoveries),
            "peak_calcium": round(max(self._ca_history) if self._ca_history else 0.0, 6),
            "mean_futility": round(
                (sum(self._futility_history) / float(len(self._futility_history))) if self._futility_history else 0.0,
                6,
            ),
            "hebbian_norm": round(float(self.hebbian_context.norm().item()), 6),
        }


__all__ = [
    "AstrocyteConfig",
    "AstrocyteContextualSwitchboard",
    "AstrocyteStepOutput",
    "CalciumTaggedTrace",
    "DendriticBranchState",
]
