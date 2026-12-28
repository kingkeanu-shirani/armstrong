from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "GigpoAdvantageResult": (".tree_grpo_loss", "GigpoAdvantageResult"),
    "TreeBranchSample": (".tree_grpo_loss", "TreeBranchSample"),
    "TreeGrpoLoss": (".tree_grpo_loss", "TreeGrpoLoss"),
    "build_token_advantage_tensor": (".tree_grpo_loss", "build_token_advantage_tensor"),
    "build_brain_v1_obs_mask": (".tree_grpo_loss", "build_brain_v1_obs_mask"),
    "compute_gigpo_advantages": (".tree_grpo_loss", "compute_gigpo_advantages"),
    "configure_qwen35_moe_checkpointing": (".tree_grpo_loss", "configure_qwen35_moe_checkpointing"),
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
