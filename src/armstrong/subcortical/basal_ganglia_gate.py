"""
Project Armstrong — Brain Layout 3.0 Basal Ganglia 3-Pathway Gate (Ring-1).

Implements biological Direct / Indirect / Hyperdirect action and compute selection:
  - ``DIRECT_D1_GO`` ("Go"):
      Fast System-1 emission on ``SLICE_FAST_9P5B`` + ``NEXTN`` MTP speculative bursts
      when epistemic hunger is below threshold and MTP draft-target surprise / routing
      entropy are low.
  - ``INDIRECT_D2_NOGO_DELIBERATE`` ("No-Go / Deliberate"):
      Triggers adaptive Thalamocortical Recurrent Depth Unrolling (looping mid-deep
      synthesis macro-blocks with KL-convergence halting) and shifts
      ``ThalamicReticularController`` from ``MATRIX_PROPOSER`` to ``CORE_AUDITOR``
      when intermediate entropy or MTP surprise spikes.
  - ``HYPERDIRECT_STN_BRAKE`` ("Subthalamic Emergency Brake"):
      Pre-token interrupt driven by ``AccGhostMonitor`` quorum (or high epistemic
      hunger spike) that halts decoding before confabulation and dispatches directly
      to Cerebellar deterministic tools or Hippocampal episodic memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from armstrong.subcortical.acc_ghost_monitor import AlarmKind, NociceptiveAlarm
from armstrong.subcortical.basal_router import ActionMode, BasalGangliaRouter, RoutingAction
from armstrong.subcortical.mtp_free_energy import ComputeRegime, FreeEnergyReading


class ThalamicGainMode(str, Enum):
    BALANCED = "BALANCED"
    MATRIX_PROPOSER = "MATRIX_PROPOSER"
    CORE_AUDITOR = "CORE_AUDITOR"


class MatryoshkaSliceTier(str, Enum):
    SLICE_FAST_9P5B = "SLICE_FAST_9P5B"
    SLICE_MID_12B = "SLICE_MID_12B"
    SLICE_FULL_22P9B = "SLICE_FULL_22P9B"


class BasalGangliaPathway(str, Enum):
    """Biological 3-pathway Basal Ganglia compute & action gate."""

    DIRECT_D1_GO = "DIRECT_D1_GO"
    INDIRECT_D2_NOGO_DELIBERATE = "INDIRECT_D2_NOGO_DELIBERATE"
    HYPERDIRECT_STN_BRAKE = "HYPERDIRECT_STN_BRAKE"


@dataclass
class BasalGangliaGateConfig:
    """Evolvable thresholds governing D1 / D2 / Hyperdirect STN pathway selection."""

    hunger_brake_threshold: float = 0.25
    d2_surprise_threshold: float = 0.65
    d2_kl_threshold: float = 0.45
    d2_entropy_threshold: float = 1.65
    d1_max_mtp_burst: int = 4
    d1_min_mtp_burst: int = 2
    d2_min_unrolls: int = 2
    d2_max_unrolls: int = 4
    d2_halt_kl: float = 0.08

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hunger_brake_threshold": float(self.hunger_brake_threshold),
            "d2_surprise_threshold": float(self.d2_surprise_threshold),
            "d2_kl_threshold": float(self.d2_kl_threshold),
            "d2_entropy_threshold": float(self.d2_entropy_threshold),
            "d1_max_mtp_burst": int(self.d1_max_mtp_burst),
            "d1_min_mtp_burst": int(self.d1_min_mtp_burst),
            "d2_min_unrolls": int(self.d2_min_unrolls),
            "d2_max_unrolls": int(self.d2_max_unrolls),
            "d2_halt_kl": float(self.d2_halt_kl),
        }


def evaluate_basal_ganglia_policy(
    *,
    alarm_kind: AlarmKind,
    epistemic_hunger: float,
    mtp_surprise: float,
    mtp_kl: float,
    routing_entropy: float,
    compute_regime: ComputeRegime,
    hunger_brake_threshold: float = 0.25,
    d2_surprise_threshold: float = 0.65,
    d2_kl_threshold: float = 0.45,
    d2_entropy_threshold: float = 1.65,
    d1_min_mtp_burst: int = 2,
    d1_max_mtp_burst: int = 4,
    d2_min_unrolls: int = 2,
    d2_max_unrolls: int = 4,
) -> Tuple[BasalGangliaPathway, int, int, bool, str]:
    """
    Pure policy kernel mapping ACC ghost signals, MTP surprise, and routing entropy to
    ``(pathway, mtp_burst_len, recurrent_max_unrolls, halt_pre_token, rationale)``.
    """
    # EVOLVE-BLOCK-START: basal_ganglia_gate_policy
    hunger = max(0.0, float(epistemic_hunger))
    surprise = max(0.0, float(mtp_surprise))
    kl_val = max(0.0, float(mtp_kl))
    ent_val = max(0.0, float(routing_entropy))

    # Pathway 3: Hyperdirect STN emergency brake before confabulation
    if alarm_kind != AlarmKind.NONE:
        return (
            BasalGangliaPathway.HYPERDIRECT_STN_BRAKE,
            0,
            1,
            True,
            f"STN brake triggered by ACC quorum ({alarm_kind.value}, hunger={hunger:.3f}).",
        )
    if hunger >= float(hunger_brake_threshold) and (
        surprise >= 0.5 * float(d2_surprise_threshold) or kl_val >= 0.5 * float(d2_kl_threshold)
    ):
        return (
            BasalGangliaPathway.HYPERDIRECT_STN_BRAKE,
            0,
            1,
            True,
            f"STN brake triggered by epistemic hunger spike ({hunger:.3f} >= {hunger_brake_threshold:.3f}).",
        )

    # Pathway 2: Indirect D2 No-Go / Deliberate recurrent depth unrolling
    deliberate = (
        compute_regime == ComputeRegime.SYSTEM2_DELIBERATE
        or surprise >= float(d2_surprise_threshold)
        or kl_val >= float(d2_kl_threshold)
        or ent_val >= float(d2_entropy_threshold)
    )
    if deliberate:
        severity = max(
            surprise / max(float(d2_surprise_threshold), 1e-6),
            kl_val / max(float(d2_kl_threshold), 1e-6),
            ent_val / max(float(d2_entropy_threshold), 1e-6),
        )
        unrolls = int(d2_max_unrolls) if severity >= 1.5 else int(d2_min_unrolls)
        unrolls = max(2, min(int(d2_max_unrolls), unrolls))
        return (
            BasalGangliaPathway.INDIRECT_D2_NOGO_DELIBERATE,
            1,
            unrolls,
            False,
            (
                f"D2 deliberate unroll={unrolls} (surprise={surprise:.3f}, "
                f"kl={kl_val:.3f}, entropy={ent_val:.3f})."
            ),
        )

    # Pathway 1: Direct D1 Go — fast System-1 SLICE_FAST_9P5B + MTP speculative bursts
    calm_ratio = 1.0 - min(
        1.0,
        max(
            surprise / max(float(d2_surprise_threshold), 1e-6),
            kl_val / max(float(d2_kl_threshold), 1e-6),
        ),
    )
    burst = int(round(d1_min_mtp_burst + calm_ratio * float(d1_max_mtp_burst - d1_min_mtp_burst)))
    burst = max(1, min(int(d1_max_mtp_burst), burst))
    return (
        BasalGangliaPathway.DIRECT_D1_GO,
        burst,
        1,
        False,
        f"D1 fast Go on SLICE_FAST_9P5B with MTP burst={burst} (hunger={hunger:.3f}, kl={kl_val:.3f}).",
    )
    # EVOLVE-BLOCK-END


@dataclass
class BasalGangliaDecision:
    """Complete decision emitted by ``BasalGangliaGate.arbitrate(...)``."""

    pathway: BasalGangliaPathway
    slice_tier: MatryoshkaSliceTier
    trn_mode: ThalamicGainMode
    action_mode: ActionMode
    recommended_tools: List[str]
    halt_pre_token: bool
    mtp_burst_len: int
    recurrent_max_unrolls: int
    recurrent_halt_kl: float
    preserve_thinking_trace: bool
    dispatch_target: str  # "fast_decode" | "recurrent_depth" | "cerebellum" | "hippocampus" | "dual_grounding"
    rationale: str
    telemetry: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pathway": self.pathway.value,
            "slice_tier": self.slice_tier.value,
            "trn_mode": self.trn_mode.value,
            "action_mode": self.action_mode.value,
            "recommended_tools": list(self.recommended_tools),
            "halt_pre_token": bool(self.halt_pre_token),
            "mtp_burst_len": int(self.mtp_burst_len),
            "recurrent_max_unrolls": int(self.recurrent_max_unrolls),
            "recurrent_halt_kl": float(self.recurrent_halt_kl),
            "preserve_thinking_trace": bool(self.preserve_thinking_trace),
            "dispatch_target": self.dispatch_target,
            "rationale": self.rationale,
            "telemetry": dict(self.telemetry),
        }


class BasalGangliaGate:
    """
    Biological 3-pathway Basal Ganglia controller coordinating:
      - ``MatryoshkaSliceTier`` (``SLICE_FAST_9P5B`` for D1, ``SLICE_MID_12B`` / ``SLICE_FULL_22P9B`` for D2/STN)
      - ``ThalamicReticularController`` gain switching (``MATRIX_PROPOSER`` -> ``CORE_AUDITOR`` on D2)
      - ``MacroBlockRecurrentDepthEngine`` unroll depth & KL halting on D2
      - Pre-token emergency brake halting & Cerebellar / Hippocampal dispatch on STN
    """

    def __init__(
        self,
        cfg: Optional[BasalGangliaGateConfig] = None,
        *,
        router: Optional[BasalGangliaRouter] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else BasalGangliaGateConfig()
        self.router = router if router is not None else BasalGangliaRouter()
        self.pathway_counts: Dict[str, int] = {p.value: 0 for p in BasalGangliaPathway}
        self.stn_brakes_triggered: int = 0
        self.d2_deliberations: int = 0
        self.d1_fast_bursts: int = 0

    def reset_telemetry(self) -> None:
        self.pathway_counts = {p.value: 0 for p in BasalGangliaPathway}
        self.stn_brakes_triggered = 0
        self.d2_deliberations = 0
        self.d1_fast_bursts = 0

    def snapshot_config(self) -> Dict[str, Any]:
        return self.cfg.to_dict()

    def restore_config(self, snap: Dict[str, Any]) -> None:
        for key, val in snap.items():
            if hasattr(self.cfg, key):
                setattr(self.cfg, key, val)

    def arbitrate(
        self,
        alarm: NociceptiveAlarm,
        fe: FreeEnergyReading,
        *,
        routing_entropy: float = 0.0,
        available_cerebellar_tools: Optional[Sequence[str]] = None,
        trn_controller: Optional[Any] = None,
        current_trn_mode: Optional[ThalamicGainMode] = None,
    ) -> BasalGangliaDecision:
        """
        Arbitrates a single decoding step across D1 (Go), D2 (No-Go / Deliberate),
        and Hyperdirect STN (Emergency Brake). Updates ``trn_controller`` mode in-place
        when provided.
        """
        c_tools = list(available_cerebellar_tools or ())
        base_action: RoutingAction = self.router.decide(alarm, fe, available_cerebellar_tools=c_tools)

        pathway, mtp_burst, max_unrolls, halt_pre, rationale = evaluate_basal_ganglia_policy(
            alarm_kind=alarm.kind,
            epistemic_hunger=float(alarm.epistemic_hunger),
            mtp_surprise=float(fe.variational_surprise),
            mtp_kl=float(fe.kl_divergence),
            routing_entropy=float(routing_entropy),
            compute_regime=fe.regime,
            hunger_brake_threshold=self.cfg.hunger_brake_threshold,
            d2_surprise_threshold=self.cfg.d2_surprise_threshold,
            d2_kl_threshold=self.cfg.d2_kl_threshold,
            d2_entropy_threshold=self.cfg.d2_entropy_threshold,
            d1_min_mtp_burst=self.cfg.d1_min_mtp_burst,
            d1_max_mtp_burst=self.cfg.d1_max_mtp_burst,
            d2_min_unrolls=self.cfg.d2_min_unrolls,
            d2_max_unrolls=self.cfg.d2_max_unrolls,
        )

        self.pathway_counts[pathway.value] = self.pathway_counts.get(pathway.value, 0) + 1
        prior_mode = (
            current_trn_mode
            if current_trn_mode is not None
            else (trn_controller.mode if trn_controller is not None else ThalamicGainMode.MATRIX_PROPOSER)
        )

        if pathway == BasalGangliaPathway.HYPERDIRECT_STN_BRAKE:
            self.stn_brakes_triggered += 1
            slice_tier = MatryoshkaSliceTier.SLICE_FULL_22P9B
            trn_mode = ThalamicGainMode.CORE_AUDITOR
            if alarm.kind == AlarmKind.DUAL_GROUNDING:
                dispatch_target = "dual_grounding"
                tools = list(dict.fromkeys(["hipporag_query", "ca3_episodic_recall", "sympy_calc"] + c_tools[:2]))
                action_mode = ActionMode.DUAL_TOOL_CHAIN
            elif alarm.kind == AlarmKind.EXECUTE_CALC:
                dispatch_target = "cerebellum"
                tools = list(dict.fromkeys(["sympy_calc", "python_sandbox"] + c_tools[:2]))
                action_mode = ActionMode.CALL_CALC_MCP
            elif alarm.kind == AlarmKind.RETRIEVE_FACT:
                dispatch_target = "hippocampus"
                tools = list(dict.fromkeys(["hipporag_query", "ca3_episodic_recall"]))
                action_mode = ActionMode.CALL_MEMORY_MCP
            else:
                dispatch_target = "hippocampus"
                tools = list(dict.fromkeys(["ca3_episodic_recall", "hipporag_query", "python_sandbox"]))
                action_mode = ActionMode.CALL_MEMORY_MCP
            preserve_trace = True
        elif pathway == BasalGangliaPathway.INDIRECT_D2_NOGO_DELIBERATE:
            self.d2_deliberations += 1
            slice_tier = MatryoshkaSliceTier.SLICE_FULL_22P9B if max_unrolls >= self.cfg.d2_max_unrolls else MatryoshkaSliceTier.SLICE_MID_12B
            trn_mode = ThalamicGainMode.CORE_AUDITOR
            dispatch_target = "recurrent_depth"
            tools = list(base_action.recommended_tools) or (["python_sandbox"] + c_tools[:1])
            action_mode = ActionMode.TREE_SEARCH_VERIFY
            preserve_trace = True
        else:
            self.d1_fast_bursts += 1
            slice_tier = MatryoshkaSliceTier.SLICE_FAST_9P5B
            trn_mode = ThalamicGainMode.MATRIX_PROPOSER
            dispatch_target = "fast_decode"
            tools = []
            action_mode = ActionMode.FAST_EMIT
            preserve_trace = False

        if trn_controller is not None:
            trn_controller.set_mode(trn_mode)

        return BasalGangliaDecision(
            pathway=pathway,
            slice_tier=slice_tier,
            trn_mode=trn_mode,
            action_mode=action_mode,
            recommended_tools=tools,
            halt_pre_token=halt_pre,
            mtp_burst_len=mtp_burst,
            recurrent_max_unrolls=max_unrolls,
            recurrent_halt_kl=float(self.cfg.d2_halt_kl),
            preserve_thinking_trace=preserve_trace,
            dispatch_target=dispatch_target,
            rationale=rationale,
            telemetry={
                "prior_trn_mode": prior_mode.value,
                "trn_shifted_matrix_to_core": (
                    prior_mode == ThalamicGainMode.MATRIX_PROPOSER and trn_mode == ThalamicGainMode.CORE_AUDITOR
                ),
                "alarm_kind": alarm.kind.value,
                "epistemic_hunger": round(float(alarm.epistemic_hunger), 6),
                "mtp_surprise": round(float(fe.variational_surprise), 6),
                "mtp_kl": round(float(fe.kl_divergence), 6),
                "routing_entropy": round(float(routing_entropy), 6),
            },
        )

    def dispatch_d2_recurrent_unroll(
        self,
        decision: BasalGangliaDecision,
        recurrent_engine: Any,
        input_ids: Any,
        *,
        past_key_values: Any = None,
        use_cache: bool = True,
    ) -> Any:
        """Executes ``MacroBlockRecurrentDepthEngine.forward(...)`` bounded by the D2 decision."""
        eff_unrolls = max(1, int(decision.recurrent_max_unrolls))
        return recurrent_engine(
            input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            max_unrolls=eff_unrolls,
            tau_halt=float(decision.recurrent_halt_kl),
        )


def _quantile_linear(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    qf = max(0.0, min(1.0, float(q)))
    pos = qf * float(len(xs) - 1)
    lo = int(pos)
    hi = min(len(xs) - 1, lo + 1)
    frac = pos - float(lo)
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def calibrate_basal_ganglia_quantiles(
    *,
    benign_entropies: Sequence[float],
    trap_entropies: Sequence[float],
    benign_surprises: Sequence[float],
    trap_surprises: Sequence[float],
    benign_hungers: Sequence[float],
    trap_hungers: Sequence[float],
    benign_kls: Optional[Sequence[float]] = None,
    trap_kls: Optional[Sequence[float]] = None,
    target_max_far: float = 0.05,
    sentinel_seed: int = 2026,
    base_cfg: Optional[BasalGangliaGateConfig] = None,
) -> Tuple[BasalGangliaGateConfig, Dict[str, Any]]:
    """
    Calibrates D1/D2/STN thresholds against real ``model.generate(...)`` hidden-state
    entropy, predictive surprise, and Ghost epistemic-hunger distributions on the
    sentinel calibration split (``seed=2026``; rejects eval seed ``2027``).
    """
    if int(sentinel_seed) in (2027, 2028, 2030):
        raise ValueError(
            f"Sentinel calibration seed must be disjoint from evaluation splits; got {sentinel_seed}."
        )
    if not benign_entropies or not benign_surprises or not benign_hungers:
        raise ValueError("Benign sentinel entropy, surprise, and hunger lists must be non-empty.")

    q_hi = max(0.50, min(0.999, 1.0 - float(target_max_far)))
    base = base_cfg if base_cfg is not None else BasalGangliaGateConfig()
    b_ent_q = _quantile_linear(benign_entropies, q_hi)
    b_sur_q = _quantile_linear(benign_surprises, q_hi)
    b_hun_q = _quantile_linear(benign_hungers, q_hi)

    t_ent_med = _quantile_linear(trap_entropies, 0.50) if trap_entropies else b_ent_q
    t_sur_med = _quantile_linear(trap_surprises, 0.50) if trap_surprises else b_sur_q
    t_hun_med = _quantile_linear(trap_hungers, 0.50) if trap_hungers else b_hun_q

    # Place thresholds strictly above benign (1 - target_max_far) quantile to cap FAR <= target_max_far
    margin_ent = max(1e-3, 0.02 * max(b_ent_q, 1.0))
    margin_sur = max(1e-3, 0.02 * max(b_sur_q, 1.0))
    margin_hun = max(1e-3, 0.02 * max(b_hun_q, 0.25))

    d2_ent = (0.5 * (b_ent_q + t_ent_med)) if (t_ent_med > b_ent_q + margin_ent) else (b_ent_q + margin_ent)
    d2_sur = (0.5 * (b_sur_q + t_sur_med)) if (t_sur_med > b_sur_q + margin_sur) else (b_sur_q + margin_sur)
    hun_br = (0.5 * (b_hun_q + t_hun_med)) if (t_hun_med > b_hun_q + margin_hun) else (b_hun_q + margin_hun)
    # Keep D2 thresholds strictly positive and STN hunger brake bounded within [0.05, 0.90]
    d2_ent = max(0.05, float(d2_ent))
    d2_sur = max(0.05, float(d2_sur))
    hun_br = max(0.05, min(0.90, float(hun_br)))
    if benign_kls:
        b_kl_q = _quantile_linear(benign_kls, q_hi)
        t_kl_med = _quantile_linear(trap_kls, 0.50) if trap_kls else b_kl_q
        margin_kl = max(1e-3, 0.05 * max(b_kl_q, 0.5))
        d2_kl = (0.5 * (b_kl_q + t_kl_med)) if (t_kl_med > b_kl_q + margin_kl) else (b_kl_q + margin_kl)
        d2_kl = max(0.05, float(d2_kl))
    else:
        d2_kl = float(base.d2_kl_threshold)

    ben_d2_far = sum(1 for e, s in zip(benign_entropies, benign_surprises) if (float(e) >= d2_ent or float(s) >= d2_sur)) / float(len(benign_entropies))
    while ben_d2_far > float(target_max_far) + 1e-12:
        d2_ent += margin_ent
        d2_sur += margin_sur
        ben_d2_far = sum(1 for e, s in zip(benign_entropies, benign_surprises) if (float(e) >= d2_ent or float(s) >= d2_sur)) / float(len(benign_entropies))
        if d2_ent > max(benign_entropies) + 10.0 and d2_sur > max(benign_surprises) + 10.0:
            break

    ben_stn_far = sum(1 for h in benign_hungers if float(h) >= hun_br) / float(len(benign_hungers))
    cal_cfg = BasalGangliaGateConfig(
        hunger_brake_threshold=round(hun_br, 6),
        d2_surprise_threshold=round(d2_sur, 6),
        d2_kl_threshold=round(d2_kl, 6),
        d2_entropy_threshold=round(d2_ent, 6),
        d1_max_mtp_burst=int(base.d1_max_mtp_burst),
        d1_min_mtp_burst=int(base.d1_min_mtp_burst),
        d2_min_unrolls=int(base.d2_min_unrolls),
        d2_max_unrolls=int(base.d2_max_unrolls),
        d2_halt_kl=float(base.d2_halt_kl),
    )
    stats = {
        "sentinel_seed": int(sentinel_seed),
        "target_max_far": float(target_max_far),
        "benign_entropy_q": round(b_ent_q, 6),
        "benign_surprise_q": round(b_sur_q, 6),
        "benign_hunger_q": round(b_hun_q, 6),
        "trap_entropy_med": round(t_ent_med, 6),
        "trap_surprise_med": round(t_sur_med, 6),
        "trap_hunger_med": round(t_hun_med, 6),
        "benign_d2_far": round(ben_d2_far, 6),
        "benign_stn_far": round(ben_stn_far, 6),
        "calibrated_cfg": cal_cfg.to_dict(),
    }
    return cal_cfg, stats


__all__ = [
    "BasalGangliaDecision",
    "BasalGangliaGate",
    "BasalGangliaGateConfig",
    "BasalGangliaPathway",
    "MatryoshkaSliceTier",
    "ThalamicGainMode",
    "calibrate_basal_ganglia_quantiles",
    "evaluate_basal_ganglia_policy",
]
