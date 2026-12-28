from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple
import torch
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import BrodmannLaminarMask


class AlarmKind(str, Enum):
    NONE = "NONE"
    RETRIEVE_FACT = "RETRIEVE_FACT"
    EXECUTE_CALC = "EXECUTE_CALC"
    DUAL_GROUNDING = "DUAL_GROUNDING"
    GHOST_REASON_LOSS = "GHOST_REASON_LOSS"


@dataclass
class NociceptiveAlarm:
    kind: AlarmKind
    peak_fact_mass: float
    peak_calc_mass: float
    trigger_layers: List[int]
    epistemic_hunger: float


def compute_router_weights_sha256(model_or_substrate: Any) -> str:
    """Computes a canonical deterministic SHA-256 over all MoE router gate weights.

    Accepts a `CorticalSubstrate`, `nn.Module`, `Mapping[int|str, Tensor]`, 3D `[L, E, H]`
    `Tensor`, or path to a `ghost_receptors.safetensors` file.
    """
    import re as _re

    h = hashlib.sha256()
    tensors: List[Tuple[int, torch.Tensor]] = []

    if isinstance(model_or_substrate, (str, Path)):
        from safetensors import safe_open

        p = Path(model_or_substrate)
        if not p.is_file():
            raise FileNotFoundError(f"Ghost router weights file not found: {p}")
        with safe_open(str(p), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                m = _re.match(r"^(?:layer_)?(\d+)(?:\..+)?$", str(k))
                if m:
                    tensors.append((int(m.group(1)), sf.get_tensor(k)))
    elif isinstance(model_or_substrate, torch.Tensor):
        if model_or_substrate.ndim != 3:
            raise ValueError(
                f"Expected router weight tensor [num_layers, num_experts, hidden_size], got {tuple(model_or_substrate.shape)}."
            )
        for l_idx in range(model_or_substrate.shape[0]):
            tensors.append((l_idx, model_or_substrate[l_idx]))
    elif isinstance(model_or_substrate, Mapping):
        for k, v in model_or_substrate.items():
            if not isinstance(v, torch.Tensor):
                continue
            if isinstance(k, int):
                tensors.append((k, v))
            elif isinstance(k, str):
                m = _re.match(r"^(?:layer_)?(\d+)(?:\..+)?$", k)
                if m:
                    tensors.append((int(m.group(1)), v))
    else:
        ghost_rw = getattr(model_or_substrate, "ghost_router_weights", None)
        if isinstance(ghost_rw, dict) and ghost_rw:
            for l_idx in sorted(int(k) for k in ghost_rw.keys()):
                t = ghost_rw[l_idx]
                if isinstance(t, torch.Tensor):
                    tensors.append((l_idx, t))

        if not tensors and hasattr(model_or_substrate, "discover_moe_blocks"):
            for l_idx, _mlp, gate in model_or_substrate.discover_moe_blocks():
                w = getattr(gate, "weight", None)
                if isinstance(w, torch.Tensor):
                    tensors.append((int(l_idx), w))

        if not tensors and hasattr(model_or_substrate, "named_parameters"):
            for name, p in sorted(model_or_substrate.named_parameters()):
                low = name.lower()
                if (".mlp.gate.weight" in low or low.endswith(".gate.weight")) and p.ndim == 2:
                    m = _re.search(r"layers\.(\d+)\.", name)
                    if m:
                        tensors.append((int(m.group(1)), p))

    if not tensors:
        raise ValueError("Cannot compute router_weights_sha256: no MoE router gate tensors found.")

    for l_idx, w in sorted(tensors, key=lambda kv: kv[0]):
        t = w.detach().cpu().to(torch.float32).contiguous()
        h.update(f"layer_{l_idx}:{tuple(t.shape)}:".encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _validate_threshold_map(raw: Any, name: str, min_trigger_layers: int) -> Dict[int, float]:
    if not isinstance(raw, Mapping) or len(raw) == 0:
        raise ValueError(f"Ghost threshold file must define a non-empty '{name}' map.")
    parsed: Dict[int, float] = {}
    active_count = 0
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Ghost threshold '{name}[{k}]' must be numeric, got {v!r}.")
        vf = float(v)
        if not math.isfinite(vf) or vf <= 0.0:
            raise ValueError(f"Ghost threshold '{name}[{k}]' must be finite and > 0, got {vf!r}.")
        li = int(k)
        parsed[li] = vf
        if vf < 1.0:
            active_count += 1
    if active_count < min_trigger_layers:
        raise ValueError(
            f"Ghost threshold map '{name}' has only {active_count} active layers (< 1.0), "
            f"which is fewer than required quorum min_trigger_layers={min_trigger_layers}."
        )
    return parsed


def load_validated_ghost_thresholds(
    thresholds_path: str | Path,
    *,
    expected_router_weights_sha256: str,
) -> Dict[str, Any]:
    """Fail-closed loader for calibrated ACC Ghost-Receptor thresholds (Issues 1.3, 1.4).

    Requires:
      - Existing JSON file,
      - No placeholder/synthetic/uncalibrated flags,
      - Integer `min_trigger_layers >= 2`,
      - Both `tau_fact` and `tau_calc` non-empty finite threshold maps with >= `min_trigger_layers` active layers,
      - 64-hex `router_weights_sha256` matching `expected_router_weights_sha256`.
    """
    p = Path(thresholds_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"ACC Ghost monitor enabled but threshold file does not exist: {p}"
        )
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in ghost threshold file {p}: {exc}") from exc

    if not isinstance(data, dict) or not data:
        raise ValueError(f"Ghost threshold file {p} must contain a non-empty JSON object.")

    for bad_flag in ("placeholder", "is_placeholder", "synthetic", "uncalibrated", "toy"):
        if bool(data.get(bad_flag, False)):
            raise ValueError(f"Ghost threshold file {p} is marked '{bad_flag}=True' and cannot be used.")
    ev_class = str(data.get("evidence_class", "")).lower()
    if any(tok in ev_class for tok in ("placeholder", "synthetic", "toy", "uncalibrated")):
        raise ValueError(f"Ghost threshold file {p} has disallowed evidence_class={ev_class!r}.")

    raw_quorum = data.get("min_trigger_layers")
    if isinstance(raw_quorum, bool) or not isinstance(raw_quorum, int) or raw_quorum < 2:
        raise ValueError(
            f"Ghost threshold file {p} must specify integer min_trigger_layers >= 2; got {raw_quorum!r}."
        )

    router_sha = str(data.get("router_weights_sha256", "")).strip().lower()
    if len(router_sha) != 64 or any(c not in "0123456789abcdef" for c in router_sha):
        raise ValueError(
            f"Ghost threshold file {p} missing valid 64-hex 'router_weights_sha256'; got {router_sha!r}."
        )
    if expected_router_weights_sha256.strip().lower() != router_sha:
        raise ValueError(
            f"Ghost threshold file {p} router_weights_sha256 mismatch: "
            f"file={router_sha} != loaded_model={expected_router_weights_sha256.strip().lower()}."
        )

    tau_fact = _validate_threshold_map(data.get("tau_fact"), "tau_fact", raw_quorum)
    tau_calc = _validate_threshold_map(data.get("tau_calc"), "tau_calc", raw_quorum)

    return {
        "min_trigger_layers": int(raw_quorum),
        "tau_fact": tau_fact,
        "tau_calc": tau_calc,
        "router_weights_sha256": router_sha,
        "mid_band_range": tuple(data["mid_band_range"]) if "mid_band_range" in data else None,
        "mid_band_weight": float(data.get("mid_band_weight", 1.0)),
        "persistence_window": int(data.get("persistence_window", 1)),
        "min_persistent_tokens": int(data.get("min_persistent_tokens", 1)),
        "min_tau_floor": float(data.get("min_tau_floor", 0.05)),
        "source_path": str(p),
    }


def _default_mid_band_range(num_layers: int) -> Tuple[int, int]:
    """Maps 40-layer mid-cortical associative band [8..28] proportionally to any layer count."""
    n = max(1, int(num_layers))
    if n >= 36:
        return (8, min(28, n - 1))
    lo = max(0, int(round(0.20 * n)))
    hi = max(lo, min(n - 1, int(round(0.72 * n))))
    return (lo, hi)


def compute_depth_proportional_quorum(n_active_sentinels: int) -> int:
    """Scales ACC Ghost quorum proportionally with active sentinel depth (always >= 2)."""
    n = max(2, int(n_active_sentinels))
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
    Never lowers quorum below required `min_trigger_layers` when too few layers were observed:
    if `observed_layers < required_quorum`, returns `AlarmKind.NONE`.
    """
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
    raw_min_trigger = 2 if auto_quorum_mode else max(1, int(min_trigger_layers))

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
        if has_f and tf_eff < 1.0 and f_m >= tf_eff:
            fact_triggers.append(l_idx)
            fact_weighted_votes += w_layer
        if has_c and tc_eff < 1.0 and c_m >= tc_eff:
            calc_triggers.append(l_idx)
            calc_weighted_votes += w_layer

    if auto_quorum_mode:
        req_q_f = compute_depth_proportional_quorum(max(2, active_fact_sentinels))
        req_q_c = compute_depth_proportional_quorum(max(2, active_calc_sentinels))
    else:
        req_q_f = raw_min_trigger
        req_q_c = raw_min_trigger

    # Fail-closed: with too few observed layers, never fire (do NOT shrink quorum!)
    fact_quorum_hit = (
        observed_layers >= req_q_f
        and len(fact_triggers) >= req_q_f
        and fact_weighted_votes >= float(req_q_f)
    )
    calc_quorum_hit = (
        observed_layers >= req_q_c
        and len(calc_triggers) >= req_q_c
        and calc_weighted_votes >= float(req_q_c)
    )

    req_persist = max(1, int(min_persistent_tokens))
    f_hist = list(fact_history) if fact_history is not None else []
    c_hist = list(calc_history) if calc_history is not None else []
    f_count = sum(1 for h in f_hist if h) + (1 if fact_quorum_hit else 0)
    c_count = sum(1 for h in c_hist if h) + (1 if calc_quorum_hit else 0)
    strong_quorum_f = float(req_q_f) + (1.5 if observed_layers >= 4 else 0.0)
    strong_quorum_c = float(req_q_c) + (1.5 if observed_layers >= 4 else 0.0)

    fact_fire = bool(
        fact_quorum_hit
        and (
            req_persist <= 1
            or f_count >= req_persist
            or (len(f_hist) == 0 and fact_weighted_votes >= strong_quorum_f)
        )
    )
    calc_fire = bool(
        calc_quorum_hit
        and (
            req_persist <= 1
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
    return kind, peak_fact, peak_calc, triggers, fact_quorum_hit, calc_quorum_hit


class AccGhostMonitor:
    """
    Anterior Cingulate Cortex (ACC) Ghost-Receptor monitor (disabled by default via
    `SubcorticalConfig.acc_ghost_enabled=False`). When enabled in production, must be
    constructed via `from_threshold_file(...)` with `min_trigger_layers >= 2` and a
    matching `router_weights_sha256`.
    """

    def __init__(
        self,
        laminar_mask: BrodmannLaminarMask,
        tau_fact: float = 0.22,
        tau_calc: float = 0.18,
        *,
        min_trigger_layers: Optional[int] = 2,
        mid_band_range: Optional[Tuple[int, int]] = None,
        mid_band_weight: float = 1.0,
        persistence_window: int = 1,
        min_persistent_tokens: int = 1,
        min_tau_floor: float = 0.05,
        depth_proportional_quorum: bool = False,
        block_post_obs_refire: bool = True,
        router_weights_sha256: Optional[str] = None,
    ) -> None:
        self.mask = laminar_mask
        self.tau_fact: Dict[int, float] = {l: float(tau_fact) for l in laminar_mask.layers}
        self.tau_calc: Dict[int, float] = {l: float(tau_calc) for l in laminar_mask.layers}
        self.depth_proportional_quorum: bool = bool(depth_proportional_quorum) or (min_trigger_layers is None)
        if self.depth_proportional_quorum:
            self.min_trigger_layers: int = self.compute_active_quorum()
        else:
            q_val = int(min_trigger_layers)
            if q_val < 2:
                raise ValueError(f"AccGhostMonitor requires min_trigger_layers >= 2; got {q_val}.")
            self.min_trigger_layers = q_val
        self.mid_band_range: Tuple[int, int] = (
            tuple(mid_band_range)
            if mid_band_range is not None
            else _default_mid_band_range(int(laminar_mask.num_layers))
        )
        self.mid_band_weight: float = max(0.25, float(mid_band_weight))
        self.persistence_window: int = max(1, int(persistence_window))
        self.min_persistent_tokens: int = max(1, int(min_persistent_tokens))
        self.min_tau_floor: float = max(0.0, float(min_tau_floor))
        self.router_weights_sha256: Optional[str] = router_weights_sha256

        self._step_fact_mass: Dict[int, float] = {}
        self._step_calc_mass: Dict[int, float] = {}
        self._step_reason_loss_mass: Dict[int, float] = {}
        self._fact_quorum_history: Deque[bool] = deque(maxlen=max(1, self.persistence_window - 1))
        self._calc_quorum_history: Deque[bool] = deque(maxlen=max(1, self.persistence_window - 1))
        self.block_post_obs_refire: bool = bool(block_post_obs_refire)
        self._suppressed_modalities: set[AlarmKind] = set()

    @classmethod
    def from_threshold_file(
        cls,
        laminar_mask: BrodmannLaminarMask,
        thresholds_path: str | Path,
        *,
        expected_router_weights_sha256: str,
        block_post_obs_refire: bool = True,
    ) -> "AccGhostMonitor":
        spec = load_validated_ghost_thresholds(
            thresholds_path,
            expected_router_weights_sha256=expected_router_weights_sha256,
        )
        mon = cls(
            laminar_mask=laminar_mask,
            tau_fact=1.01,
            tau_calc=1.01,
            min_trigger_layers=int(spec["min_trigger_layers"]),
            mid_band_range=spec["mid_band_range"],
            mid_band_weight=float(spec["mid_band_weight"]),
            persistence_window=int(spec["persistence_window"]),
            min_persistent_tokens=int(spec["min_persistent_tokens"]),
            min_tau_floor=float(spec["min_tau_floor"]),
            depth_proportional_quorum=False,
            block_post_obs_refire=block_post_obs_refire,
            router_weights_sha256=str(spec["router_weights_sha256"]),
        )
        for l_idx in mon.tau_fact:
            if l_idx in spec["tau_fact"]:
                mon.tau_fact[l_idx] = float(spec["tau_fact"][l_idx])
        for l_idx in mon.tau_calc:
            if l_idx in spec["tau_calc"]:
                mon.tau_calc[l_idx] = float(spec["tau_calc"][l_idx])
        return mon

    def active_sentinel_count(self) -> int:
        n_fact = sum(1 for v in self.tau_fact.values() if float(v) < 1.0)
        n_calc = sum(1 for v in self.tau_calc.values() if float(v) < 1.0)
        return max(n_fact, n_calc)

    def compute_active_quorum(self) -> int:
        n_active = self.active_sentinel_count()
        return compute_depth_proportional_quorum(n_active if n_active > 0 else len(self.mask.layers))

    def sync_depth_proportional_quorum(self) -> int:
        self.min_trigger_layers = self.compute_active_quorum()
        return self.min_trigger_layers

    def reset_episode(self) -> None:
        self._step_fact_mass.clear()
        self._step_calc_mass.clear()
        self._step_reason_loss_mass.clear()
        self._suppressed_modalities.clear()
        maxlen = max(1, int(self.persistence_window) - 1)
        self._fact_quorum_history = deque(maxlen=maxlen)
        self._calc_quorum_history = deque(maxlen=maxlen)

    def notify_obs_injected(self, kind: AlarmKind) -> None:
        """Blocks duplicate re-firing of ``kind`` after an alarm/dispatch cycle (Issue 1.6)."""
        if not self.block_post_obs_refire:
            return
        if kind == AlarmKind.DUAL_GROUNDING:
            self._suppressed_modalities.update(
                {AlarmKind.RETRIEVE_FACT, AlarmKind.EXECUTE_CALC, AlarmKind.DUAL_GROUNDING}
            )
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
        h_last = hidden_state.reshape(-1, hidden_state.shape[-1])[-1].float()
        raw_logits = F.linear(h_last, full_ghost_router_weight.float())
        self.observe_layer_logits(layer_idx, raw_logits.unsqueeze(0))

    def evaluate_alarm(self, *, record_history: bool = True) -> NociceptiveAlarm:
        layer_ids = sorted(self.mask.layers.keys())
        eff_min_trigger = None if self.depth_proportional_quorum else self.min_trigger_layers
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
