"""Explicit unit-test-only paired Accept evaluator fixture (evidence_class='random_mini').

Production ``EndogenousRsiRunner`` intentionally has NO default fabricated outcome generator
(Audit Issue 4.3). Legacy orchestration unit tests pass this explicit fixture to test
rung routing, rollback, ErrorBook rotation, and HyperArchive mechanics on random_mini models.
"""
from __future__ import annotations

from typing import Any, Dict


def make_unit_test_random_mini_accept_evaluator(flips_on_valid: int = 5):
    def _eval(proposal: Any, apply_info: Dict[str, Any], runner: Any) -> Dict[str, Any]:
        inc = list(runner._rolling_incumbent_outcomes)
        cand = list(runner._rolling_incumbent_outcomes)
        labels = list(runner._rolling_group_labels)
        ok = bool(apply_info.get("valid", False)) and not bool(apply_info.get("effective_diff_zero", False))
        flips = 0
        for idx, (lbl, cur_v) in enumerate(zip(labels, inc)):
            if lbl == proposal.target_lobe.value and ok and cur_v == 0 and flips < int(flips_on_valid):
                cand[idx] = 1
                flips += 1
        return {
            "evidence_class": "random_mini",
            "incumbent_outcomes": inc,
            "candidate_outcomes": cand,
            "group_labels": labels,
            "cost_ratio_delta": float(proposal.estimated_cost_ratio_delta),
        }

    return _eval
