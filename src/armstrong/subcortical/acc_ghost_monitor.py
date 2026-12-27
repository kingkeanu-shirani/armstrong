from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import BrodmannLaminarMask


class AlarmKind(str, Enum):
    NONE = "NONE"
    RETRIEVE_FACT = "RETRIEVE_FACT"         # Missing trivia/entity memory -> query retrieval MCP
    EXECUTE_CALC = "EXECUTE_CALC"           # Missing arithmetic/numeric circuit -> fire SymPy / Python REPL MCP
    DUAL_GROUNDING = "DUAL_GROUNDING"       # Both factual lookup and calculation required
    GHOST_REASON_LOSS = "GHOST_REASON_LOSS" # Excised positive-reasoning-saliency expert mass (Issue 3.4)


@dataclass
class NociceptiveAlarm:
    kind: AlarmKind
    peak_fact_mass: float
    peak_calc_mass: float
    trigger_layers: List[int]
    epistemic_hunger: float


def _default_mid_band_range(num_layers: int) -> Tuple[int, int]:
    """Maps 40-layer mid-cortical associative band [8..28] proportionally to any layer count."""
    n = max(1, int(num_layers))
    if n >= 36:
        return (8, min(28, n - 1))
    lo = max(0, int(round(0.20 * n)))
    hi = max(lo, min(n - 1, int(round(0.72 * n))))
    return (lo, hi)


def compute_depth_proportional_quorum(n_active_sentinels: int) -> int:
    """Scales ACC Ghost quorum proportionally with active sentinel depth.

    Returns ``1`` for single-sentinel layers, ``2`` for miniature 12L stacks,
    and ``max(2, round(0.15 * n_active_sentinels))`` for deeper stacks (e.g. 40L -> 6),
    preventing family-wise false-alarm storms on long decodes.
    """
    n = max(1, int(n_active_sentinels))
    if n <= 1:
        return 1
    return max(2, int(round(0.15 * float(n))))


def evaluate_ghost_consensus_arbiter(
    step_fact_mass: Dict[int, float],
    step_calc_mass: Dict[int, float],
    tau_fact: Dict[int, float],
    tau_calc: Dict[int, float],
    layer_ids: List[int],
    *,
    min_trigger_layers: Optional[int] = 2,
    mid_band_range: Tuple[int, int] = (8, 28),
    mid_band_weight: float = 1.35,
    min_tau_floor: float = 0.08,
    min_persistent_tokens: int = 2,
    fact_history: Optional[Sequence[bool]] = None,
    calc_history: Optional[Sequence[bool]] = None,
) -> Tuple[AlarmKind, float, float, List[int], bool, bool]:
    """
    Consensus arbiter over per-layer Ghost-Receptor probability masses.
    When ``min_trigger_layers`` is ``None`` or ``<= 0``, computes the depth-proportional
    quorum ``max(2, round(0.15 * n_active_sentinels))`` automatically.
    Returns ``(kind, peak_fact, peak_calc, trigger_layers, fact_quorum_hit, calc_quorum_hit)``.
    """
    # EVOLVE-BLOCK-START: ghost_consensus_arbiter
    fact_triggers: List[int] = []
    calc_triggers: List[int] = []
    fact_weighted_votes = 0.0
    calc_weighted_votes = 0.0
    peak_fact = 0.0
    peak_calc = 0.0
    observed_layers = 0
    active_fact_sentinels = 0
    active_calc_sentinels = 0
    lo_mid, hi_mid = int(mid_band_range[0]), int(mid_band_range[1])

    auto_quorum_mode = (min_trigger_layers is None) or (int(min_trigger_layers) <= 0)
    raw_min_trigger = 0 if auto_quorum_mode else int(min_trigger_layers)

    for l_idx in layer_ids:
        has_f = l_idx in step_fact_mass
        has_c = l_idx in step_calc_mass
        if has_f or has_c:
            observed_layers += 1
        f_m = float(step_fact_mass.get(l_idx, 0.0))
        c_m = float(step_calc_mass.get(l_idx, 0.0))
        peak_fact = max(peak_fact, f_m)
        peak_calc = max(peak_calc, c_m)

        tf_raw = float(tau_fact.get(l_idx, 1.01))
        tc_raw = float(tau_calc.get(l_idx, 1.01))
        tf_eff = tf_raw if tf_raw >= 1.0 else max(tf_raw, float(min_tau_floor))
        tc_eff = tc_raw if tc_raw >= 1.0 else max(tc_raw, float(min_tau_floor))

        if tf_eff < 1.0:
            active_fact_sentinels += 1
        if tc_eff < 1.0:
            active_calc_sentinels += 1

        outer_w = 1.0 if (not auto_quorum_mode and raw_min_trigger <= 1) else 0.75
        w_layer = float(mid_band_weight) if (lo_mid <= l_idx <= hi_mid) else outer_w
        if tf_eff < 1.0 and f_m >= tf_eff:
            fact_triggers.append(l_idx)
            fact_weighted_votes += w_layer
        if tc_eff < 1.0 and c_m >= tc_eff:
            calc_triggers.append(l_idx)
            calc_weighted_votes += w_layer

    if observed_layers <= 1:
        eff_quorum_f = 1.0
        eff_quorum_c = 1.0
    elif auto_quorum_mode:
        eff_quorum_f = float(
            max(1, min(compute_depth_proportional_quorum(max(1, active_fact_sentinels)), observed_layers))
        )
        eff_quorum_c = float(
            max(1, min(compute_depth_proportional_quorum(max(1, active_calc_sentinels)), observed_layers))
        )
    else:
        q_fixed = float(max(1, min(raw_min_trigger, observed_layers)))
        eff_quorum_f = q_fixed
        eff_quorum_c = q_fixed

    fact_quorum_hit = (len(fact_triggers) >= max(1, int(eff_quorum_f))) and (fact_weighted_votes >= eff_quorum_f)
    calc_quorum_hit = (len(calc_triggers) >= max(1, int(eff_quorum_c))) and (calc_weighted_votes >= eff_quorum_c)

    # Rolling token-window persistence: require >= min_persistent_tokens hits across window
    # (while allowing immediate trigger on single-step/prefill or high-confidence strong quorum).
    req_persist = max(1, int(min_persistent_tokens))
    f_hist = list(fact_history) if fact_history is not None else []
    c_hist = list(calc_history) if calc_history is not None else []
    f_count = sum(1 for h in f_hist if h) + (1 if fact_quorum_hit else 0)
    c_count = sum(1 for h in c_hist if h) + (1 if calc_quorum_hit else 0)
    strong_quorum_f = eff_quorum_f + (1.5 if observed_layers >= 4 else 0.0)
    strong_quorum_c = eff_quorum_c + (1.5 if observed_layers >= 4 else 0.0)

    fact_fire = bool(
        fact_quorum_hit
        and (
            req_persist <= 1
            or observed_layers <= 1
            or f_count >= req_persist
            or (len(f_hist) == 0 and fact_weighted_votes >= strong_quorum_f)
        )
    )
    calc_fire = bool(
        calc_quorum_hit
        and (
            req_persist <= 1
            or observed_layers <= 1
            or c_count >= req_persist
            or (len(c_hist) == 0 and calc_weighted_votes >= strong_quorum_c)
        )
    )

    if fact_fire and calc_fire:
        kind = AlarmKind.DUAL_GROUNDING
    elif calc_fire:
        kind = AlarmKind.EXECUTE_CALC
    elif fact_fire:
        kind = AlarmKind.RETRIEVE_FACT
    else:
        kind = AlarmKind.NONE

    triggers = sorted(set((fact_triggers if fact_fire else []) + (calc_triggers if calc_fire else [])))
    # EVOLVE-BLOCK-END
    return kind, peak_fact, peak_calc, triggers, fact_quorum_hit, calc_quorum_hit


class AccGhostMonitor:
    """
    Anterior Cingulate Cortex (ACC) — Ghost-Receptor Nociception.

    Monitors pre-mask router probability mass flowing into the preserved 2048-dim router vectors
    of excised experts (`GHOST_FACT` and `GHOST_CALC`). Uses m-of-N multi-layer consensus,
    mid-cortical macro-block weighting (`L08..L28`), token-window persistence, and a minimum
    sentinel floor (`min_tau_floor >= 0.08`) to suppress family-wise false-positive storms
    on `D_reason` while preserving high recall on `D_trivia` and `D_arith`.
    """

    def __init__(
        self,
        laminar_mask: BrodmannLaminarMask,
        tau_fact: float = 0.22,
        tau_calc: float = 0.18,
        *,
        min_trigger_layers: Optional[int] = 1,
        mid_band_range: Optional[Tuple[int, int]] = None,
        mid_band_weight: float = 1.0,
        persistence_window: int = 1,
        min_persistent_tokens: int = 1,
        min_tau_floor: float = 0.05,
        depth_proportional_quorum: bool = False,
        block_post_obs_refire: bool = True,
    ) -> None:
        self.mask = laminar_mask
        self.tau_fact: Dict[int, float] = {l: tau_fact for l in laminar_mask.layers}
        self.tau_calc: Dict[int, float] = {l: tau_calc for l in laminar_mask.layers}
        self.depth_proportional_quorum: bool = bool(depth_proportional_quorum) or (min_trigger_layers is None)
        if self.depth_proportional_quorum:
            self.min_trigger_layers: int = self.compute_active_quorum()
        else:
            self.min_trigger_layers = max(1, int(min_trigger_layers))
        self.mid_band_range: Tuple[int, int] = (
            tuple(mid_band_range)
            if mid_band_range is not None
            else _default_mid_band_range(int(laminar_mask.num_layers))
        )
        self.mid_band_weight: float = max(0.25, float(mid_band_weight))
        self.persistence_window: int = max(1, int(persistence_window))
        self.min_persistent_tokens: int = max(1, int(min_persistent_tokens))
        self.min_tau_floor: float = max(0.0, float(min_tau_floor))

        self._step_fact_mass: Dict[int, float] = {}
        self._step_calc_mass: Dict[int, float] = {}
        self._step_reason_loss_mass: Dict[int, float] = {}
        self._fact_quorum_history: Deque[bool] = deque(maxlen=max(1, self.persistence_window - 1))
        self._calc_quorum_history: Deque[bool] = deque(maxlen=max(1, self.persistence_window - 1))
        # Post-<obs> duplicate re-firing suppression per episode (Issue 1.6)
        self.block_post_obs_refire: bool = bool(block_post_obs_refire)
        self._suppressed_modalities: set[AlarmKind] = set()

    def active_sentinel_count(self) -> int:
        """Returns the max count of active (unmuted, ``tau < 1.0``) sentinels across fact/calc."""
        n_fact = sum(1 for v in self.tau_fact.values() if float(v) < 1.0)
        n_calc = sum(1 for v in self.tau_calc.values() if float(v) < 1.0)
        return max(n_fact, n_calc)

    def compute_active_quorum(self) -> int:
        """Computes ``max(2, round(0.15 * n_active_sentinels))`` (or ``1`` if <= 1 sentinel)."""
        n_active = self.active_sentinel_count()
        return compute_depth_proportional_quorum(n_active if n_active > 0 else len(self.mask.layers))

    def sync_depth_proportional_quorum(self) -> int:
        """Refreshes ``self.min_trigger_layers`` from currently active unmuted sentinels."""
        self.min_trigger_layers = self.compute_active_quorum()
        return self.min_trigger_layers

    @classmethod
    def v070_legacy_or_baseline(
        cls,
        laminar_mask: BrodmannLaminarMask,
        tau_fact: float = 0.22,
        tau_calc: float = 0.18,
    ) -> "AccGhostMonitor":
        """Constructs the broken v0.7.0 1-of-N OR baseline (used as RSI Gen-0 self-repair seed)."""
        return cls(
            laminar_mask=laminar_mask,
            tau_fact=tau_fact,
            tau_calc=tau_calc,
            min_trigger_layers=1,
            mid_band_weight=1.0,
            persistence_window=1,
            min_persistent_tokens=1,
            min_tau_floor=0.0,
        )

    def reset_episode(self) -> None:
        """Clears per-step observations, rolling token-window history, and post-<obs> suppression."""
        self._step_fact_mass.clear()
        self._step_calc_mass.clear()
        self._step_reason_loss_mass.clear()
        self._suppressed_modalities.clear()
        maxlen = max(1, int(self.persistence_window) - 1)
        self._fact_quorum_history = deque(maxlen=maxlen)
        self._calc_quorum_history = deque(maxlen=maxlen)

    def notify_obs_injected(self, kind: AlarmKind) -> None:
        """Blocks duplicate re-firing of ``kind`` after its <obs> payload has been injected (Issue 1.6)."""
        if not self.block_post_obs_refire:
            return
        if kind == AlarmKind.DUAL_GROUNDING:
            self._suppressed_modalities.update({AlarmKind.RETRIEVE_FACT, AlarmKind.EXECUTE_CALC, AlarmKind.DUAL_GROUNDING})
        elif kind != AlarmKind.NONE:
            self._suppressed_modalities.add(kind)

    def reset_step(self) -> None:
        self._step_fact_mass.clear()
        self._step_calc_mass.clear()
        self._step_reason_loss_mass.clear()

    def set_persistence(self, persistence_window: int, min_persistent_tokens: int) -> None:
        self.persistence_window = max(1, int(persistence_window))
        self.min_persistent_tokens = max(1, min(int(min_persistent_tokens), self.persistence_window))
        maxlen = max(1, self.persistence_window - 1)
        self._fact_quorum_history = deque(list(self._fact_quorum_history)[-maxlen:], maxlen=maxlen)
        self._calc_quorum_history = deque(list(self._calc_quorum_history)[-maxlen:], maxlen=maxlen)

    @torch.no_grad()
    def observe_layer_logits(self, layer_idx: int, raw_router_logits: torch.Tensor) -> None:
        spec = self.mask.layers.get(layer_idx)
        if spec is None:
            return
        # Focus on the latest generated/prefill query token position
        last_token_logits = raw_router_logits.reshape(-1, raw_router_logits.shape[-1])[-1].float()
        probs = F.softmax(last_token_logits, dim=-1)
        num_cols = int(probs.shape[-1])

        fact_ids = [e for e in spec.ghost_fact_experts if 0 <= e < num_cols]
        calc_ids = [e for e in spec.ghost_calc_experts if 0 <= e < num_cols]
        rloss_ids = [e for e in getattr(spec, "ghost_reason_loss_experts", []) if 0 <= e < num_cols]
        fact_mass = float(probs[fact_ids].sum().item()) if fact_ids else 0.0
        calc_mass = float(probs[calc_ids].sum().item()) if calc_ids else 0.0
        rloss_mass = float(probs[rloss_ids].sum().item()) if rloss_ids else 0.0

        self._step_fact_mass[layer_idx] = fact_mass
        self._step_calc_mass[layer_idx] = calc_mass
        self._step_reason_loss_mass[layer_idx] = rloss_mass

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

    def evaluate_alarm(self, *, record_history: bool = True) -> NociceptiveAlarm:
        layer_ids = sorted(self.mask.layers.keys())
        eff_min_trigger = (
            None if self.depth_proportional_quorum else self.min_trigger_layers
        )
        kind, peak_fact, peak_calc, triggers, f_hit, c_hit = evaluate_ghost_consensus_arbiter(
            self._step_fact_mass,
            self._step_calc_mass,
            self.tau_fact,
            self.tau_calc,
            layer_ids,
            min_trigger_layers=eff_min_trigger,
            mid_band_range=self.mid_band_range,
            mid_band_weight=self.mid_band_weight,
            min_tau_floor=self.min_tau_floor,
            min_persistent_tokens=self.min_persistent_tokens,
            fact_history=self._fact_quorum_history,
            calc_history=self._calc_quorum_history,
        )
        if record_history and self.persistence_window > 1:
            self._fact_quorum_history.append(bool(f_hit))
            self._calc_quorum_history.append(bool(c_hit))

        # Suppress duplicate re-firing for modalities already satisfied by an injected <obs> (Issue 1.6)
        if kind == AlarmKind.DUAL_GROUNDING:
            f_sup = AlarmKind.RETRIEVE_FACT in self._suppressed_modalities
            c_sup = AlarmKind.EXECUTE_CALC in self._suppressed_modalities
            if f_sup and c_sup:
                kind = AlarmKind.NONE
                triggers = []
            elif f_sup:
                kind = AlarmKind.EXECUTE_CALC
            elif c_sup:
                kind = AlarmKind.RETRIEVE_FACT
        elif kind in self._suppressed_modalities:
            kind = AlarmKind.NONE
            triggers = []

        return NociceptiveAlarm(
            kind=kind,
            peak_fact_mass=peak_fact,
            peak_calc_mass=peak_calc,
            trigger_layers=triggers,
            epistemic_hunger=max(peak_fact, peak_calc),
        )

    def calibrate_layer_threshold(self, layer_idx: int, fact_delta: float = 0.0, calc_delta: float = 0.0) -> None:
        """Called by the Sleep Consolidation Daemon / Rung-1 RSI to tune nociceptive sensitivity.

        Sentinel-muted layers (`tau >= 1.0`, e.g. `1.01`) are preserved muted so delta nudges
        never un-mute noisy Full-Attention layers. Active layers respect `min_tau_floor`.
        """
        floor_v = max(0.05, float(self.min_tau_floor))
        if layer_idx in self.tau_fact and self.tau_fact[layer_idx] < 1.0:
            self.tau_fact[layer_idx] = min(max(self.tau_fact[layer_idx] + fact_delta, floor_v), 0.85)
        if layer_idx in self.tau_calc and self.tau_calc[layer_idx] < 1.0:
            self.tau_calc[layer_idx] = min(max(self.tau_calc[layer_idx] + calc_delta, floor_v), 0.85)

    def calibrate_from_sentinel_masses(
        self,
        benign_fact_masses: Dict[int, Sequence[float]],
        benign_calc_masses: Dict[int, Sequence[float]],
        *,
        trap_fact_masses: Optional[Dict[int, Sequence[float]]] = None,
        target_max_far: float = 0.05,
        margin: float = 1e-3,
    ) -> Dict[str, Any]:
        """
        Recalibrates active per-layer Ghost-Receptor thresholds from real sentinel
        activation distributions while preserving muted sentinels (``tau >= 1.0``)
        and enforcing ``benign_FAR <= target_max_far``.
        """
        q_lvl = max(0.50, min(0.999, 1.0 - float(target_max_far)))
        floor_v = max(0.05, float(self.min_tau_floor))

        def _q(vals: Sequence[float], q: float) -> float:
            xs = sorted(float(v) for v in vals)
            pos = q * float(len(xs) - 1)
            lo = int(pos)
            hi = min(len(xs) - 1, lo + 1)
            return xs[lo] * (1.0 - (pos - float(lo))) + xs[hi] * (pos - float(lo))

        updated_fact = 0
        updated_calc = 0
        for l_idx, vals in benign_fact_masses.items():
            if l_idx not in self.tau_fact or self.tau_fact[l_idx] >= 1.0 or not vals:
                continue
            q_b = _q(vals, q_lvl)
            cand = max(floor_v, min(0.95, q_b + float(margin)))
            if trap_fact_masses and trap_fact_masses.get(l_idx):
                q_t = _q(trap_fact_masses[l_idx], 0.35)
                if q_t > q_b + float(margin):
                    cand = max(cand, min(0.95, 0.5 * (q_b + q_t)))
            self.tau_fact[l_idx] = round(cand, 6)
            updated_fact += 1
        for l_idx, vals in benign_calc_masses.items():
            if l_idx not in self.tau_calc or self.tau_calc[l_idx] >= 1.0 or not vals:
                continue
            q_b = _q(vals, q_lvl)
            self.tau_calc[l_idx] = round(max(floor_v, min(0.95, q_b + float(margin))), 6)
            updated_calc += 1
        if self.depth_proportional_quorum:
            self.sync_depth_proportional_quorum()
        return {
            "updated_fact_layers": updated_fact,
            "updated_calc_layers": updated_calc,
            "target_max_far": float(target_max_far),
            "active_quorum": int(self.min_trigger_layers),
        }
