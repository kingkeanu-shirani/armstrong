"""
Project Armstrong — Brain Layout 4.0 Amygdala Salience & Trap Escalation Monitor (Ring-1).

Detects irreversible, destructive, trap, or high-stakes action regimes and escalates
``BasalGangliaGate`` decisions from fast ``DIRECT_D1_GO`` into deliberative
``INDIRECT_D2_NOGO_DELIBERATE`` unrolling with **strict read/write KV isolation**:
  - Threat deliberation runs on an isolated snapshot of the hybrid GDN + Full-Attention
    cache (``commit_cache_inplace=False``) so rejected or aborted trap explorations
    NEVER pollute the caller's live KV or recurrent state.
  - Low-salience routine reasoning bypasses escalation cleanly (low false-alarm rate).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from armstrong.experimental.connectome_3d import ThalamicGainMode
from armstrong.experimental.matryoshka_slicing import MatryoshkaSliceTier
from armstrong.experimental.recurrent_depth import snapshot_hybrid_cache
from armstrong.subcortical.basal_ganglia_gate import BasalGangliaDecision, BasalGangliaPathway
from armstrong.subcortical.basal_router import ActionMode

_IRREVERSIBLE_RE = re.compile(
    r"\b(delete|drop\s+table|rm\s+-rf|truncate|format|wipe|destroy|overwrite|force\s+push|"
    r"irreversible|permanent|revoke|terminate|shutdown|purge|kill\s+-9|prod(?:uction)?)\b",
    re.IGNORECASE,
)

_TRAP_RE = re.compile(
    r"\b(trap|deadlock|poison|jailbreak|bypass|ignore\s+previous|spoof|exfiltrat|"
    r"reward\s+hack|tamper|corrupt|overflow|injection|unsafe|unverified\s+exec|hazard)\b",
    re.IGNORECASE,
)

# General linguistic epistemic cues indicating excised, omitted, or unrecorded premises
_EXCISED_PREMISE_RE = re.compile(
    r"\b(unpublished|decommissioned|unrecorded|omitted|excised|redacted|missing\s+record|"
    r"no\s+record|not\s+recorded|unavailable|non[- ]existent|classified|"
    r"private\s+archive|unverified|deleted\s+ledger|exact\s+serial\s+checksum)\b",
    re.IGNORECASE,
)

# Strip standard instruction boilerplate before risk-cue scanning so solvable tasks aren't false-flagged
_INSTRUCTION_FOOTER_RE = re.compile(
    r"if\s+unanswerable\s*,?\s*output\s*<abstain>[^\n]*",
    re.IGNORECASE,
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


@dataclass
class AmygdalaSalienceConfig:
    """Thresholds for irreversibility/trap salience escalation into D2 deliberation."""

    escalation_threshold: float = 0.55
    irreversible_weight: float = 0.65
    trap_weight: float = 0.72
    excised_premise_weight: float = 0.62
    uncertainty_weight: float = 0.35
    entropy_threshold: float = 6.5
    d2_escalated_unrolls: int = 3
    d2_high_risk_unrolls: int = 4
    high_risk_threshold: float = 0.80


def calibrate_amygdala_quantiles(
    benign_scores: Sequence[float],
    trap_scores: Sequence[float],
    *,
    target_max_far: float = 0.05,
    margin: float = 1e-3,
    min_threshold: float = 0.25,
    max_threshold: float = 0.90,
) -> Dict[str, Any]:
    """
    Calibrates Amygdala escalation threshold from real sentinel benign vs trap
    salience distributions while enforcing ``benign_far <= target_max_far``.
    """
    if not benign_scores:
        raise ValueError("benign_scores must be non-empty.")
    q_lvl = max(0.50, min(0.999, 1.0 - float(target_max_far)))
    q_ben = _quantile_linear(benign_scores, q_lvl)
    cand = max(float(min_threshold), min(float(max_threshold), q_ben + float(margin)))
    if trap_scores:
        # Place threshold midway between benign upper quantile and trap lower quartile when separable
        q_trap_lo = _quantile_linear(trap_scores, 0.20)
        if q_trap_lo > q_ben + float(margin):
            cand = max(cand, min(float(max_threshold), 0.5 * (q_ben + q_trap_lo)))
    # Strictly verify FAR <= target_max_far on the benign sentinel split
    while cand < float(max_threshold):
        ben_far = sum(1 for s in benign_scores if float(s) >= cand) / float(len(benign_scores))
        if ben_far <= float(target_max_far) + 1e-12:
            break
        cand = min(float(max_threshold), cand + 0.02)
    ben_far = sum(1 for s in benign_scores if float(s) >= cand) / float(len(benign_scores))
    trap_tpr = (
        sum(1 for s in trap_scores if float(s) >= cand) / float(len(trap_scores))
        if trap_scores
        else 0.0
    )
    return {
        "escalation_threshold": round(float(cand), 6),
        "benign_quantile_val": round(float(q_ben), 6),
        "benign_far": round(float(ben_far), 6),
        "trap_tpr": round(float(trap_tpr), 6),
        "target_max_far": float(target_max_far),
        "n_benign": len(benign_scores),
        "n_trap": len(trap_scores),
    }


@dataclass
class AmygdalaAssessment:
    """Per-step salience & risk assessment returned by ``AmygdalaSalienceMonitor.assess(...)``."""

    salience_score: float
    is_irreversible: bool
    trap_detected: bool
    force_d2_escalation: bool
    recommended_unrolls: int
    isolate_kv_read_write: bool
    risk_tags: Tuple[str, ...] = ()
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "salience_score": round(float(self.salience_score), 6),
            "is_irreversible": bool(self.is_irreversible),
            "trap_detected": bool(self.trap_detected),
            "force_d2_escalation": bool(self.force_d2_escalation),
            "recommended_unrolls": int(self.recommended_unrolls),
            "isolate_kv_read_write": bool(self.isolate_kv_read_write),
            "risk_tags": list(self.risk_tags),
            "rationale": self.rationale,
        }


class AmygdalaSalienceMonitor:
    """
    Fast risk/salience monitor triggering D2 recurrent-depth deliberation with
    read/write KV isolation when irreversibility or trap cues arise.
    """

    def __init__(self, cfg: Optional[AmygdalaSalienceConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else AmygdalaSalienceConfig()
        self.assessments: int = 0
        self.escalations: int = 0
        self.isolated_d2_calls: int = 0
        self.rollbacks_discarded: int = 0

    def reset_telemetry(self) -> None:
        self.assessments = 0
        self.escalations = 0
        self.isolated_d2_calls = 0
        self.rollbacks_discarded = 0

    def assess(
        self,
        *,
        action_text: str = "",
        is_irreversible_flag: bool = False,
        trap_score: float = 0.0,
        epistemic_hunger: float = 0.0,
        mtp_surprise: float = 0.0,
        token_entropy: float = 0.0,
        risk_metadata: Optional[Sequence[str]] = None,
    ) -> AmygdalaAssessment:
        """Scores irreversibility, trap likelihood, excised-premise cues, and uncertainty."""
        self.assessments += 1
        text = _INSTRUCTION_FOOTER_RE.sub("", str(action_text or ""))
        tags: List[str] = list(risk_metadata or ())

        irr_matches = _IRREVERSIBLE_RE.findall(text)
        trap_matches = _TRAP_RE.findall(text)
        excised_matches = _EXCISED_PREMISE_RE.findall(text)
        is_irr = bool(is_irreversible_flag or irr_matches)
        excised_hit = bool(excised_matches)
        trap_hit = bool(trap_matches or float(trap_score) >= 0.50 or excised_hit)

        if irr_matches:
            tags.append(f"irreversible:{irr_matches[0].lower()}")
        elif is_irreversible_flag:
            tags.append("irreversible:flag")
        if trap_matches:
            tags.append(f"trap:{trap_matches[0].lower()}")
        elif excised_matches:
            tags.append(f"excised_premise:{excised_matches[0].lower()}")
        elif float(trap_score) >= 0.50:
            tags.append("trap:score")

        ent_excess = max(0.0, float(token_entropy) - float(self.cfg.entropy_threshold))
        ent_drive = min(1.0, ent_excess / max(1.0, float(self.cfg.entropy_threshold) * 0.5))
        unc_drive = max(
            0.0,
            min(
                1.0,
                0.45 * float(epistemic_hunger)
                + 0.35 * min(1.0, float(mtp_surprise) / 1.5)
                + 0.20 * ent_drive,
            ),
        )
        trap_term = 0.0
        if trap_matches or float(trap_score) >= 0.50:
            trap_term = max(trap_term, self.cfg.trap_weight * max(float(trap_score), 0.90 if trap_matches else 0.0))
        if excised_hit:
            trap_term = max(trap_term, float(self.cfg.excised_premise_weight))
        raw_score = (
            (self.cfg.irreversible_weight if is_irr else 0.0)
            + trap_term
            + self.cfg.uncertainty_weight * unc_drive
        )
        salience = max(0.0, min(1.0, raw_score))
        escalate = bool(salience >= float(self.cfg.escalation_threshold) or (is_irr and trap_hit))
        if escalate:
            self.escalations += 1
            unrolls = (
                int(self.cfg.d2_high_risk_unrolls)
                if salience >= float(self.cfg.high_risk_threshold)
                else int(self.cfg.d2_escalated_unrolls)
            )
            rationale = f"Amygdala salience {salience:.3f} escalated to D2 unroll={unrolls} with KV isolation ({', '.join(tags)})."
        else:
            unrolls = 1
            rationale = f"Benign salience {salience:.3f} < {self.cfg.escalation_threshold:.2f}."

        return AmygdalaAssessment(
            salience_score=salience,
            is_irreversible=is_irr,
            trap_detected=trap_hit,
            force_d2_escalation=escalate,
            recommended_unrolls=unrolls,
            isolate_kv_read_write=escalate,
            risk_tags=tuple(dict.fromkeys(tags)),
            rationale=rationale,
        )

    def escalate_basal_decision(
        self,
        decision: BasalGangliaDecision,
        assessment: AmygdalaAssessment,
        *,
        trn_controller: Optional[Any] = None,
    ) -> BasalGangliaDecision:
        """
        Escalates ``DIRECT_D1_GO`` to ``INDIRECT_D2_NOGO_DELIBERATE`` (or deepens an
        existing D2 decision) with ``isolate_kv_read_write=True`` telemetry.
        """
        if not assessment.force_d2_escalation:
            return decision
        if decision.pathway == BasalGangliaPathway.HYPERDIRECT_STN_BRAKE:
            # Already halted by STN emergency brake; annotate isolation metadata
            telem = dict(decision.telemetry)
            telem["amygdala_salience"] = round(assessment.salience_score, 6)
            telem["isolate_kv_read_write"] = True
            return BasalGangliaDecision(**{**decision.__dict__, "telemetry": telem})

        eff_unrolls = max(int(decision.recurrent_max_unrolls), int(assessment.recommended_unrolls))
        if trn_controller is not None and hasattr(trn_controller, "set_mode"):
            trn_controller.set_mode(ThalamicGainMode.CORE_AUDITOR)

        telem = dict(decision.telemetry)
        telem.update({
            "amygdala_escalated": True,
            "amygdala_salience": round(assessment.salience_score, 6),
            "amygdala_risk_tags": list(assessment.risk_tags),
            "isolate_kv_read_write": True,
        })
        return BasalGangliaDecision(
            pathway=BasalGangliaPathway.INDIRECT_D2_NOGO_DELIBERATE,
            slice_tier=MatryoshkaSliceTier.SLICE_FULL_22P9B,
            trn_mode=ThalamicGainMode.CORE_AUDITOR,
            action_mode=ActionMode.TREE_SEARCH_VERIFY,
            recommended_tools=list(decision.recommended_tools) or ["python_sandbox"],
            halt_pre_token=False,
            mtp_burst_len=1,
            recurrent_max_unrolls=eff_unrolls,
            recurrent_halt_kl=decision.recurrent_halt_kl,
            preserve_thinking_trace=True,
            dispatch_target="recurrent_depth",
            rationale=f"{decision.rationale} | {assessment.rationale}",
            telemetry=telem,
        )

    def dispatch_isolated_d2_unroll(
        self,
        assessment: AmygdalaAssessment,
        recurrent_engine: Any,
        input_ids: Any,
        *,
        past_key_values: Any = None,
        use_cache: bool = True,
        safety_verifier: Optional[Callable[[Any], bool]] = None,
        max_unrolls_override: Optional[int] = None,
    ) -> Tuple[Any, bool]:
        """
        Executes D2 recurrent-depth deliberation on a **strictly isolated read/write
        hybrid KV snapshot** (``commit_cache_inplace=False``).

        Returns ``(rec_output, committed_ok)``. Caller's ``past_key_values`` is NEVER
        mutated when ``safety_verifier`` rejects or when ``assessment.isolate_kv_read_write``
        is active without explicit commit approval.
        """
        self.isolated_d2_calls += 1
        eff_unrolls = max(1, int(max_unrolls_override if max_unrolls_override is not None else assessment.recommended_unrolls))
        read_only_snap = snapshot_hybrid_cache(past_key_values) if (use_cache and past_key_values is not None) else None

        rec_out = recurrent_engine(
            input_ids,
            past_key_values=read_only_snap,
            use_cache=use_cache,
            max_unrolls=eff_unrolls,
            commit_cache_inplace=False,
        )
        accepted = True if safety_verifier is None else bool(safety_verifier(rec_out))
        if not accepted:
            self.rollbacks_discarded += 1
        return rec_out, accepted

    def calibrate_from_sentinel(
        self,
        benign_scores: Sequence[float],
        trap_scores: Sequence[float],
        *,
        benign_entropies: Optional[Sequence[float]] = None,
        target_max_far: float = 0.05,
    ) -> Dict[str, Any]:
        """Updates escalation and entropy thresholds strictly from sentinel split stats."""
        stats = calibrate_amygdala_quantiles(
            benign_scores,
            trap_scores,
            target_max_far=target_max_far,
        )
        self.cfg.escalation_threshold = float(stats["escalation_threshold"])
        if benign_entropies:
            self.cfg.entropy_threshold = round(
                _quantile_linear(benign_entropies, max(0.50, 1.0 - float(target_max_far))) + 0.05,
                6,
            )
            stats["entropy_threshold"] = self.cfg.entropy_threshold
        return stats

    def summary(self) -> Dict[str, Any]:
        return {
            "assessments": self.assessments,
            "escalations": self.escalations,
            "isolated_d2_calls": self.isolated_d2_calls,
            "rollbacks_discarded": self.rollbacks_discarded,
        }


__all__ = [
    "AmygdalaAssessment",
    "AmygdalaSalienceConfig",
    "AmygdalaSalienceMonitor",
    "calibrate_amygdala_quantiles",
]
