"""
Project Armstrong — Ring-0 Constitutional Evaluator.

Exports Ring-0 interfaces lazily via PEP 562 ``__getattr__``.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "RING0_PROTECTED_FILES": ("armstrong.rsi.ring0_evaluator", "RING0_PROTECTED_FILES"),
    "Ring0IntegrityViolation": ("armstrong.rsi.ring0_evaluator", "Ring0IntegrityViolation"),
    "FirewallViolation": ("armstrong.rsi.ring0_evaluator", "FirewallViolation"),
    "FirewallAuditReport": ("armstrong.rsi.ring0_evaluator", "FirewallAuditReport"),
    "Ring0Verdict": ("armstrong.rsi.ring0_evaluator", "Ring0Verdict"),
    "Ring0Evaluator": ("armstrong.rsi.ring0_evaluator", "Ring0Evaluator"),
    "compute_ring0_hashes": ("armstrong.rsi.ring0_evaluator", "compute_ring0_hashes"),
    "save_manifest": ("armstrong.rsi.ring0_evaluator", "save_manifest"),
    "verify_integrity": ("armstrong.rsi.ring0_evaluator", "verify_integrity"),
    "audit_ring1_tree": ("armstrong.rsi.ring0_evaluator", "audit_ring1_tree"),
    "audit_git_diff_against_ring0": ("armstrong.rsi.ring0_evaluator", "audit_git_diff_against_ring0"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))
