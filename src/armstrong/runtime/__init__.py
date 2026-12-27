from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "ArmstrongLiveDecoder": (".live_decoder", "ArmstrongLiveDecoder"),
    "LiveDecodeResult": (".live_decoder", "LiveDecodeResult"),
    "ToolArgExtractor": (".live_decoder", "ToolArgExtractor"),
    "passive_moe_prefill_skip": (".live_decoder", "passive_moe_prefill_skip"),
    "ArmstrongBrainOrchestrator": (".orchestrator", "ArmstrongBrainOrchestrator"),
    "CognitiveTurnTrace": (".orchestrator", "CognitiveTurnTrace"),
    "build_omega_solver_hooks": (".orchestrator", "build_omega_solver_hooks"),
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
