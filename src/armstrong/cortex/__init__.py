from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CorticalSubstrate": (".substrate", "CorticalSubstrate"),
    "SyntheticQwen36MoE": (".substrate", "SyntheticQwen36MoE"),
    "ChapSaliencyProfiler": (".chap_surgery", "ChapSaliencyProfiler"),
    "BrodmannLaminarMask": (".chap_surgery", "BrodmannLaminarMask"),
    "LayerMaskSpec": (".chap_surgery", "LayerMaskSpec"),
    "GhostType": (".chap_surgery", "GhostType"),
    "SvdExpertCompressionSpec": (".chap_surgery", "SvdExpertCompressionSpec"),
    "BoundaryDistillationResult": (".chap_surgery", "BoundaryDistillationResult"),
    "BoundaryDistillationTrainer": (".chap_surgery", "BoundaryDistillationTrainer"),
    "GenerationSurgeryReport": (".chap_surgery", "GenerationSurgeryReport"),
    "IterativeChapSvdSurgeon": (".chap_surgery", "IterativeChapSvdSurgeon"),
    "CaleMoEMaskRuntime": (".cale_mask_runtime", "CaleMoEMaskRuntime"),
    "CheckpointSurgicalPacker": (".packer", "CheckpointSurgicalPacker"),
    "CaseDynamicKConfig": (".case_dynamic_k", "CaseDynamicKConfig"),
    "CaseRoutingDecision": (".case_dynamic_k", "CaseRoutingDecision"),
    "CaseTelemetry": (".case_dynamic_k", "CaseTelemetry"),
    "CaseDynamicKRouter": (".case_dynamic_k", "CaseDynamicKRouter"),
    "assert_no_moe_expert_checkpointing": (".recurrent_depth", "assert_no_moe_expert_checkpointing"),
    "configure_safe_gradient_checkpointing": (".recurrent_depth", "configure_safe_gradient_checkpointing"),
    "snapshot_hybrid_cache": (".recurrent_depth", "snapshot_hybrid_cache"),
    "commit_hybrid_cache_inplace": (".recurrent_depth", "commit_hybrid_cache_inplace"),
    "clamp_swiglu_rms_spikes": (".recurrent_depth", "clamp_swiglu_rms_spikes"),
    "RecurrentDepthOutput": (".recurrent_depth", "RecurrentDepthOutput"),
    "resolve_macro_block_range": (".recurrent_depth", "resolve_macro_block_range"),
    "MacroBlockRecurrentDepthEngine": (".recurrent_depth", "MacroBlockRecurrentDepthEngine"),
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
