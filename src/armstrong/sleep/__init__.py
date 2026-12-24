from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "SleepConsolidationDaemon": (".consolidation_loop", "SleepConsolidationDaemon"),
    "EpisodeRecord": (".consolidation_loop", "EpisodeRecord"),
    "SleepCycleReport": (".consolidation_loop", "SleepCycleReport"),
    "MemoryTimescale": (".cortical_plasticity", "MemoryTimescale"),
    "HebbianRouterEligibility": (".cortical_plasticity", "HebbianRouterEligibility"),
    "StemCellSlotState": (".cortical_plasticity", "StemCellSlotState"),
    "StemCellWakeResult": (".cortical_plasticity", "StemCellWakeResult"),
    "NascentStemCellLoRAPool": (".cortical_plasticity", "NascentStemCellLoRAPool"),
    "MemoryRoutingDecision": (".cortical_plasticity", "MemoryRoutingDecision"),
    "MemoryRoutingController": (".cortical_plasticity", "MemoryRoutingController"),
    "SleepReplayTrace": (".cortical_plasticity", "SleepReplayTrace"),
    "NullSpaceLtpReport": (".cortical_plasticity", "NullSpaceLtpReport"),
    "NullSpaceSleepConsolidator": (".cortical_plasticity", "NullSpaceSleepConsolidator"),
    "MitosisReport": (".cortical_plasticity", "MitosisReport"),
    "HomeostaticSvdMitosis": (".cortical_plasticity", "HomeostaticSvdMitosis"),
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
