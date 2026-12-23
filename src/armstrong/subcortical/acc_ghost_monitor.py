from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional
import torch
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import BrodmannLaminarMask


class AlarmKind(str, Enum):
    NONE = "NONE"
    RETRIEVE_FACT = "RETRIEVE_FACT"   # Missing trivia/entity memory -> query HippoRAG / Web Search MCP
    EXECUTE_CALC = "EXECUTE_CALC"     # Missing arithmetic/numeric circuit -> fire SymPy / Python REPL MCP
    DUAL_GROUNDING = "DUAL_GROUNDING" # Both factual lookup and calculation required


@dataclass
class NociceptiveAlarm:
    kind: AlarmKind
    peak_fact_mass: float
    peak_calc_mass: float
    trigger_layers: List[int]
    epistemic_hunger: float


class AccGhostMonitor:
    """
    Anterior Cingulate Cortex (ACC) — Ghost-Receptor Nociception.

    Monitors pre-mask router probability mass flowing into the preserved 2048-dim router vectors
    of excised experts (`GHOST_FACT` and `GHOST_CALC`). When the cortex reaches for knowledge
    or mental arithmetic that was developmentally pruned, receptor energy crosses `tau_l` and
    interrupts decoding *before* surviving logic experts confabulate an answer.
    """

    def __init__(
        self,
        laminar_mask: BrodmannLaminarMask,
        tau_fact: float = 0.22,
        tau_calc: float = 0.18,
    ) -> None:
        self.mask = laminar_mask
        self.tau_fact: Dict[int, float] = {l: tau_fact for l in laminar_mask.layers}
        self.tau_calc: Dict[int, float] = {l: tau_calc for l in laminar_mask.layers}
        self._step_fact_mass: Dict[int, float] = {}
        self._step_calc_mass: Dict[int, float] = {}

    def reset_step(self) -> None:
        self._step_fact_mass.clear()
        self._step_calc_mass.clear()

    @torch.no_grad()
    def observe_layer_logits(self, layer_idx: int, raw_router_logits: torch.Tensor) -> None:
        spec = self.mask.layers.get(layer_idx)
        if spec is None:
            return
        # Focus on the latest generated/prefill query token position
        last_token_logits = raw_router_logits.reshape(-1, raw_router_logits.shape[-1])[-1].float()
        probs = F.softmax(last_token_logits, dim=-1)

        fact_mass = float(probs[spec.ghost_fact_experts].sum().item()) if spec.ghost_fact_experts else 0.0
        calc_mass = float(probs[spec.ghost_calc_experts].sum().item()) if spec.ghost_calc_experts else 0.0

        self._step_fact_mass[layer_idx] = fact_mass
        self._step_calc_mass[layer_idx] = calc_mass

    @torch.no_grad()
    def observe_packed_hidden_state(
        self,
        layer_idx: int,
        hidden_state: torch.Tensor,
        full_ghost_router_weight: torch.Tensor,
    ) -> None:
        """
        Used after physical safetensors packing: multiplies `hidden_state` [..., 2048] against
        `ghost_receptors.safetensors` [256, 2048] to sense missing experts even after their MLPs are deleted.
        """
        h_last = hidden_state.reshape(-1, hidden_state.shape[-1])[-1].float()
        raw_logits = F.linear(h_last, full_ghost_router_weight.float())
        self.observe_layer_logits(layer_idx, raw_logits.unsqueeze(0))

    def evaluate_alarm(self) -> NociceptiveAlarm:
        fact_triggers: List[int] = []
        calc_triggers: List[int] = []
        peak_fact = 0.0
        peak_calc = 0.0

        for l_idx in sorted(self.mask.layers.keys()):
            f_m = self._step_fact_mass.get(l_idx, 0.0)
            c_m = self._step_calc_mass.get(l_idx, 0.0)
            peak_fact = max(peak_fact, f_m)
            peak_calc = max(peak_calc, c_m)
            if f_m >= self.tau_fact[l_idx]:
                fact_triggers.append(l_idx)
            if c_m >= self.tau_calc[l_idx]:
                calc_triggers.append(l_idx)

        if fact_triggers and calc_triggers:
            kind = AlarmKind.DUAL_GROUNDING
        elif calc_triggers:
            kind = AlarmKind.EXECUTE_CALC
        elif fact_triggers:
            kind = AlarmKind.RETRIEVE_FACT
        else:
            kind = AlarmKind.NONE

        triggers = sorted(set(fact_triggers + calc_triggers))
        return NociceptiveAlarm(
            kind=kind,
            peak_fact_mass=peak_fact,
            peak_calc_mass=peak_calc,
            trigger_layers=triggers,
            epistemic_hunger=max(peak_fact, peak_calc),
        )

    def calibrate_layer_threshold(self, layer_idx: int, fact_delta: float = 0.0, calc_delta: float = 0.0) -> None:
        """Called by the Sleep Consolidation Daemon to tighten or relax nociceptive sensitivity."""
        if layer_idx in self.tau_fact:
            self.tau_fact[layer_idx] = min(max(self.tau_fact[layer_idx] + fact_delta, 0.05), 0.85)
        if layer_idx in self.tau_calc:
            self.tau_calc[layer_idx] = min(max(self.tau_calc[layer_idx] + calc_delta, 0.05), 0.85)
