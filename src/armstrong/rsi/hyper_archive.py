"""
Project Armstrong — Rung-5 Online Meta-Cognitive RSI: HyperArchive & Evolvable Meta-Proposer.

Inspired by HyperAgents (arXiv:2603.19461):
  1. ``HyperArchive``: Pareto stepping-stone archive tracking 5 objectives:
       - ``score`` (maximize)
       - ``byte_footprint`` (minimize)
       - ``calibration_ece`` (minimize)
       - ``ast_diversity`` (maximize)
       - ``lobe_coverage`` (maximize)
     Preserves diverse non-dominated intermediate stepping stones as future parents
     instead of greedy single-parent replacement.
  2. Bounded Ring-1 ``# EVOLVE-BLOCK: meta_proposer_policy`` governing:
       - Rung bandit allocation weights across Rungs 1..5
       - Online L0 edit budget scheduling
       - Mutation temperature
     strictly within safe bounds while keeping Ring-0 files immutable.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


DEFAULT_META_PROPOSER_SOURCE: str = '''"""Ring-1 online meta-proposer policy governing Rung bandit allocation, L0 budget, and temperature."""

def compute_meta_proposer_policy(
    rung_rewards: dict,
    rung_counts: dict,
    generation: int,
    total_generations: int,
    base_l0_budget: int,
    l0_min: int,
    l0_max: int,
    recent_promotions: int,
) -> dict:
    # EVOLVE-BLOCK-START: meta_proposer_policy
    rungs = list(rung_rewards.keys())
    n_r = max(1, len(rungs))
    total_pulls = sum(max(0, int(rung_counts.get(r, 0))) for r in rungs) + n_r
    raw_weights = {}
    for r in rungs:
        cnt = max(0, int(rung_counts.get(r, 0)))
        mean_r = float(rung_rewards.get(r, 0.0)) / float(max(1, cnt))
        ucb = mean_r + 0.35 * (total_pulls / float(cnt + 1)) ** 0.5
        raw_weights[r] = max(0.05, min(0.50, ucb))
    z = sum(raw_weights.values()) or 1.0
    weights = {r: round(v / z, 6) for r, v in raw_weights.items()}
    progress = float(generation) / float(max(1, total_generations - 1))
    temp = max(0.15, min(1.50, 0.95 - 0.45 * progress))
    sched_l0 = max(int(l0_min), min(int(l0_max), int(base_l0_budget)))
    return {
        "rung_weights": weights,
        "scheduled_l0_budget": sched_l0,
        "mutation_temperature": round(temp, 4),
    }
    # EVOLVE-BLOCK-END
'''

META_PROPOSER_VARIANTS: Tuple[Tuple[str, str], ...] = (
    (
        "ucb_diversity_annealed",
        "    rungs = list(rung_rewards.keys())\n"
        "    n_r = max(1, len(rungs))\n"
        "    total_pulls = sum(max(0, int(rung_counts.get(r, 0))) for r in rungs) + n_r\n"
        "    raw_weights = {}\n"
        "    for r in rungs:\n"
        "        cnt = max(0, int(rung_counts.get(r, 0)))\n"
        "        mean_r = float(rung_rewards.get(r, 0.0)) / float(max(1, cnt))\n"
        "        bonus = 0.50 * (total_pulls / float(cnt + 1)) ** 0.5\n"
        "        raw_weights[r] = max(0.05, min(0.50, mean_r + bonus + (0.08 if cnt == 0 else 0.0)))\n"
        "    z = sum(raw_weights.values()) or 1.0\n"
        "    weights = {r: round(v / z, 6) for r, v in raw_weights.items()}\n"
        "    progress = float(generation) / float(max(1, total_generations - 1))\n"
        "    temp = max(0.15, min(1.50, 1.10 - 0.55 * progress + (0.12 if recent_promotions == 0 else -0.05)))\n"
        "    sched_l0 = max(int(l0_min), min(int(l0_max), int(base_l0_budget) + (1 if recent_promotions == 0 else 0)))\n"
        "    return {\n"
        '        "rung_weights": weights,\n'
        '        "scheduled_l0_budget": sched_l0,\n'
        '        "mutation_temperature": round(temp, 4),\n'
        "    }\n",
    ),
    (
        "exploit_high_gain_sparse",
        "    rungs = list(rung_rewards.keys())\n"
        "    n_r = max(1, len(rungs))\n"
        "    total_pulls = sum(max(0, int(rung_counts.get(r, 0))) for r in rungs) + n_r\n"
        "    raw_weights = {}\n"
        "    for r in rungs:\n"
        "        cnt = max(0, int(rung_counts.get(r, 0)))\n"
        "        mean_r = float(rung_rewards.get(r, 0.0)) / float(max(1, cnt))\n"
        "        ucb = 1.25 * mean_r + 0.25 * (total_pulls / float(cnt + 1)) ** 0.5\n"
        "        raw_weights[r] = max(0.05, min(0.50, ucb + 0.05))\n"
        "    z = sum(raw_weights.values()) or 1.0\n"
        "    weights = {r: round(v / z, 6) for r, v in raw_weights.items()}\n"
        "    progress = float(generation) / float(max(1, total_generations - 1))\n"
        "    temp = max(0.15, min(1.50, 0.85 - 0.40 * progress))\n"
        "    sched_l0 = max(int(l0_min), min(int(l0_max), int(base_l0_budget)))\n"
        "    return {\n"
        '        "rung_weights": weights,\n'
        '        "scheduled_l0_budget": sched_l0,\n'
        '        "mutation_temperature": round(temp, 4),\n'
        "    }\n",
    ),
    (
        "adaptive_stall_reheat",
        "    rungs = list(rung_rewards.keys())\n"
        "    n_r = max(1, len(rungs))\n"
        "    total_pulls = sum(max(0, int(rung_counts.get(r, 0))) for r in rungs) + n_r\n"
        "    raw_weights = {}\n"
        "    for r in rungs:\n"
        "        cnt = max(0, int(rung_counts.get(r, 0)))\n"
        "        mean_r = float(rung_rewards.get(r, 0.0)) / float(max(1, cnt))\n"
        "        exp_term = 0.60 if recent_promotions <= 1 else 0.30\n"
        "        raw_weights[r] = max(0.05, min(0.50, mean_r + exp_term * (total_pulls / float(cnt + 1)) ** 0.5))\n"
        "    z = sum(raw_weights.values()) or 1.0\n"
        "    weights = {r: round(v / z, 6) for r, v in raw_weights.items()}\n"
        "    progress = float(generation) / float(max(1, total_generations - 1))\n"
        "    temp = max(0.15, min(1.50, 1.20 - 0.50 * progress))\n"
        "    sched_l0 = max(int(l0_min), min(int(l0_max), int(base_l0_budget) + (1 if progress < 0.5 else 0)))\n"
        "    return {\n"
        '        "rung_weights": weights,\n'
        '        "scheduled_l0_budget": sched_l0,\n'
        '        "mutation_temperature": round(temp, 4),\n'
        "    }\n",
    ),
)


def compute_ast_diversity(source_a: str, source_b: str) -> float:
    """Computes normalized token-shingle Jaccard distance in [0, 1] between two code sources."""
    def _shingles(src: str) -> set[str]:
        toks = src.replace("\n", " ").split()
        if len(toks) < 3:
            return set(toks)
        return {" ".join(toks[i : i + 3]) for i in range(len(toks) - 2)}

    sa = _shingles(source_a)
    sb = _shingles(source_b)
    if not sa and not sb:
        return 0.0
    union = sa | sb
    if not union:
        return 0.0
    return round(1.0 - (len(sa & sb) / float(len(union))), 6)


def _dominates(a: "HyperArchiveEntry", b: "HyperArchiveEntry", eps: float = 1e-9) -> bool:
    """
    Pareto dominance over 5 objectives:
      maximize (score, ast_diversity, lobe_coverage),
      minimize (byte_footprint, calibration_ece).
    """
    a_ge_b = (
        a.score >= b.score - eps
        and a.byte_footprint <= b.byte_footprint + eps
        and a.calibration_ece <= b.calibration_ece + eps
        and a.ast_diversity >= b.ast_diversity - eps
        and a.lobe_coverage >= b.lobe_coverage - eps
    )
    a_gt_b = (
        a.score > b.score + eps
        or a.byte_footprint < b.byte_footprint - eps
        or a.calibration_ece < b.calibration_ece - eps
        or a.ast_diversity > b.ast_diversity + eps
        or a.lobe_coverage > b.lobe_coverage + eps
    )
    return bool(a_ge_b and a_gt_b)


@dataclass
class HyperArchiveEntry:
    """Single stepping-stone variant retained in the Pareto HyperArchive."""

    variant_id: str
    parent_id: Optional[str]
    generation: int
    rung: str
    target_lobe: str
    score: float
    byte_footprint: float
    calibration_ece: float
    ast_diversity: float
    lobe_coverage: float
    promoted: bool = True
    meta_policy_snapshot: Dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def objective_tuple(self) -> Tuple[float, float, float, float, float]:
        return (
            float(self.score),
            -float(self.byte_footprint),
            -float(self.calibration_ece),
            float(self.ast_diversity),
            float(self.lobe_coverage),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "parent_id": self.parent_id,
            "generation": int(self.generation),
            "rung": self.rung,
            "target_lobe": self.target_lobe,
            "score": round(float(self.score), 6),
            "byte_footprint": float(self.byte_footprint),
            "calibration_ece": round(float(self.calibration_ece), 6),
            "ast_diversity": round(float(self.ast_diversity), 6),
            "lobe_coverage": round(float(self.lobe_coverage), 6),
            "promoted": bool(self.promoted),
            "meta_policy_snapshot": copy.deepcopy(self.meta_policy_snapshot),
            "description": self.description,
        }


class HyperArchive:
    """
    Pareto stepping-stone archive (HyperAgents-inspired) tracking:
      ``(score, byte_footprint, calibration_ece, ast_diversity, lobe_coverage)``
    plus bounded online meta-proposer bandit state.
    """

    def __init__(
        self,
        *,
        max_entries: int = 64,
        meta_policy_source: Optional[str] = None,
        seed: int = 2027,
    ) -> None:
        self.max_entries = max(4, int(max_entries))
        self.entries: List[HyperArchiveEntry] = []
        self.meta_policy_source: str = (
            meta_policy_source if meta_policy_source is not None else DEFAULT_META_PROPOSER_SOURCE
        )
        self.rung_rewards: Dict[str, float] = {}
        self.rung_counts: Dict[str, int] = {}
        self.mutation_temperature: float = 0.90
        self.last_policy_output: Dict[str, Any] = {}
        self._rng = random.Random(int(seed))
        self._visited_lobes: set[str] = set()

    def register_rungs(self, rung_names: Sequence[str]) -> None:
        for r in rung_names:
            self.rung_rewards.setdefault(str(r), 0.0)
            self.rung_counts.setdefault(str(r), 0)

    def record_rung_feedback(self, rung: str, reward: float) -> None:
        key = str(rung)
        self.rung_counts[key] = self.rung_counts.get(key, 0) + 1
        self.rung_rewards[key] = self.rung_rewards.get(key, 0.0) + float(reward)

    def add(self, entry: HyperArchiveEntry) -> bool:
        """
        Adds a stepping-stone variant to the archive.
        Never drops any non-dominated Pareto-front member unless archive exceeds
        ``max_entries`` (in which case only dominated, lowest-diversity members are pruned).
        """
        if entry.target_lobe:
            self._visited_lobes.add(entry.target_lobe)
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            front_ids = {e.variant_id for e in self.pareto_front()}
            dominated = [e for e in self.entries if e.variant_id not in front_ids]
            if dominated:
                # Evict lowest score+diversity dominated entry
                victim = min(dominated, key=lambda e: (e.score, e.ast_diversity, e.generation))
                self.entries.remove(victim)
            else:
                # Keep root (idx 0) and highest-score elite intact
                best_id = max(self.entries, key=lambda e: e.score).variant_id
                for idx in range(1, len(self.entries)):
                    if self.entries[idx].variant_id != best_id:
                        self.entries.pop(idx)
                        break
        return True

    def pareto_front(self) -> List[HyperArchiveEntry]:
        """Returns all non-dominated Pareto-optimal stepping stones."""
        front: List[HyperArchiveEntry] = []
        for cand in self.entries:
            if not any(_dominates(other, cand) for other in self.entries if other is not cand):
                front.append(cand)
        front.sort(key=lambda e: (-e.score, e.byte_footprint, e.calibration_ece, e.variant_id))
        return front

    def select_parent(self, rng: Optional[random.Random] = None) -> Optional[HyperArchiveEntry]:
        """
        Selects a stepping-stone parent from the Pareto front weighted by score,
        diversity, and lobe coverage (never purely greedy on top-1).
        """
        front = self.pareto_front()
        if not front:
            return None
        if len(front) == 1:
            return front[0]
        r = rng if rng is not None else self._rng
        scores = [
            max(0.05, e.score + 0.35 * e.ast_diversity + 0.25 * e.lobe_coverage - 0.15 * e.calibration_ece)
            for e in front
        ]
        # Temperature-scaled selection over Pareto stepping stones
        temp = max(0.15, float(self.mutation_temperature))
        scaled = [math.exp(min(20.0, s / temp)) for s in scores]
        tot = sum(scaled) or 1.0
        pick = r.random() * tot
        acc = 0.0
        for e, w in zip(front, scaled):
            acc += w
            if pick <= acc:
                return e
        return front[-1]

    def evaluate_meta_policy(
        self,
        *,
        generation: int,
        total_generations: int,
        base_l0_budget: int,
        l0_min: int,
        l0_max: int,
        recent_promotions: int,
        rung_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Executes the active bounded Ring-1 ``meta_proposer_policy`` source safely."""
        if rung_names:
            self.register_rungs(rung_names)
        ns: Dict[str, Any] = {}
        exec(compile(self.meta_policy_source, "<meta_proposer_policy>", "exec"), {"__builtins__": {
            "dict": dict, "list": list, "float": float, "int": int,
            "max": max, "min": min, "sum": sum, "len": len, "round": round,
        }}, ns)
        fn = ns["compute_meta_proposer_policy"]
        out = fn(
            dict(self.rung_rewards),
            dict(self.rung_counts),
            int(generation),
            int(total_generations),
            int(base_l0_budget),
            int(l0_min),
            int(l0_max),
            int(recent_promotions),
        )
        # Hard Ring-1 safety clamps
        raw_w = out.get("rung_weights", {}) or {}
        clamped_w = {str(k): max(0.05, min(0.50, float(v))) for k, v in raw_w.items()}
        z = sum(clamped_w.values()) or 1.0
        norm_w = {k: round(v / z, 6) for k, v in clamped_w.items()}
        sched_l0 = max(int(l0_min), min(int(l0_max), int(out.get("scheduled_l0_budget", base_l0_budget))))
        temp = max(0.15, min(1.50, float(out.get("mutation_temperature", 0.90))))
        self.mutation_temperature = temp
        result = {
            "rung_weights": norm_w,
            "scheduled_l0_budget": sched_l0,
            "mutation_temperature": round(temp, 4),
        }
        self.last_policy_output = result
        return result

    def policy_hash(self) -> str:
        return hashlib.blake2b(self.meta_policy_source.encode("utf-8"), digest_size=12).hexdigest()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "entries": copy.deepcopy(self.entries),
            "meta_policy_source": str(self.meta_policy_source),
            "rung_rewards": dict(self.rung_rewards),
            "rung_counts": dict(self.rung_counts),
            "mutation_temperature": float(self.mutation_temperature),
            "last_policy_output": copy.deepcopy(self.last_policy_output),
            "visited_lobes": set(self._visited_lobes),
        }

    def restore(self, snap: Mapping[str, Any]) -> None:
        self.entries = copy.deepcopy(list(snap["entries"]))
        self.meta_policy_source = str(snap["meta_policy_source"])
        self.rung_rewards = dict(snap["rung_rewards"])
        self.rung_counts = dict(snap["rung_counts"])
        self.mutation_temperature = float(snap["mutation_temperature"])
        self.last_policy_output = copy.deepcopy(dict(snap["last_policy_output"]))
        self._visited_lobes = set(snap["visited_lobes"])

    def summary(self) -> Dict[str, Any]:
        front = self.pareto_front()
        return {
            "total_entries": len(self.entries),
            "pareto_front_size": len(front),
            "best_score": round(max((e.score for e in self.entries), default=0.0), 6),
            "min_byte_footprint": min((e.byte_footprint for e in self.entries), default=0.0),
            "min_calibration_ece": round(min((e.calibration_ece for e in self.entries), default=0.0), 6),
            "max_ast_diversity": round(max((e.ast_diversity for e in self.entries), default=0.0), 6),
            "max_lobe_coverage": round(max((e.lobe_coverage for e in self.entries), default=0.0), 6),
            "mutation_temperature": round(float(self.mutation_temperature), 4),
            "policy_hash": self.policy_hash(),
            "rung_counts": dict(self.rung_counts),
            "rung_rewards": {k: round(v, 4) for k, v in self.rung_rewards.items()},
            "pareto_front": [e.to_dict() for e in front],
        }


__all__ = [
    "DEFAULT_META_PROPOSER_SOURCE",
    "HyperArchive",
    "HyperArchiveEntry",
    "META_PROPOSER_VARIANTS",
    "compute_ast_diversity",
]
