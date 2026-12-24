from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "TitansSurpriseMemory": (".titans_adapter", "TitansSurpriseMemory"),
    "HippoRagMemory": (".hipporag_graph", "HippoRagMemory"),
    "KnowledgeTriple": (".hipporag_graph", "KnowledgeTriple"),
    "InPlaceTTTAdapter": (".ephemeral_ttt", "InPlaceTTTAdapter"),
    "UnifiedFastWeightCoordinator": (".ephemeral_ttt", "UnifiedFastWeightCoordinator"),
    "EphemeralTaskLoRA": (".ephemeral_ttt", "EphemeralTaskLoRA"),
    "D8_GROUP": (".ephemeral_ttt", "D8_GROUP"),
    "D8_INVERSE": (".ephemeral_ttt", "D8_INVERSE"),
    "apply_d8": (".ephemeral_ttt", "apply_d8"),
    "invert_d8": (".ephemeral_ttt", "invert_d8"),
    "apply_color_bijection": (".ephemeral_ttt", "apply_color_bijection"),
    "invert_color_bijection": (".ephemeral_ttt", "invert_color_bijection"),
    "sample_color_bijections": (".ephemeral_ttt", "sample_color_bijections"),
    "SymmetryTransform": (".ephemeral_ttt", "SymmetryTransform"),
    "GridRuleHypothesis": (".ephemeral_ttt", "GridRuleHypothesis"),
    "ConsensusPrediction": (".ephemeral_ttt", "ConsensusPrediction"),
    "score_rule_leave_one_out": (".ephemeral_ttt", "score_rule_leave_one_out"),
    "inverse_perspective_consensus_vote": (".ephemeral_ttt", "inverse_perspective_consensus_vote"),
    "GridRuleSymmetrySolver": (".ephemeral_ttt", "GridRuleSymmetrySolver"),
    "ast_alpha_rename": (".ephemeral_ttt", "ast_alpha_rename"),
    "permute_commutative_clauses": (".ephemeral_ttt", "permute_commutative_clauses"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
