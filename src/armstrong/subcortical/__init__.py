from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING, Any, Dict, Tuple

if TYPE_CHECKING:
    from .acc_ghost_monitor import (
        AccGhostMonitor,
        AlarmKind,
        NociceptiveAlarm,
        compute_depth_proportional_quorum,
    )
    from .amygdala_salience import (
        AmygdalaAssessment,
        AmygdalaSalienceConfig,
        AmygdalaSalienceMonitor,
    )
    from .astrocyte_switchboard import (
        AstrocyteConfig,
        AstrocyteContextualSwitchboard,
        AstrocyteStepOutput,
        CalciumTaggedTrace,
        DendriticBranchState,
    )
    from .dentate_gyrus import (
        DentateGyrusConfig,
        DentateGyrusSeparator,
        DentateSparseCode,
        sparse_code_similarity,
        sparse_support_overlap,
    )
    from .basal_ganglia_gate import (
        BasalGangliaDecision,
        BasalGangliaGate,
        BasalGangliaGateConfig,
        BasalGangliaPathway,
        evaluate_basal_ganglia_policy,
    )
    from .basal_router import ActionMode, BasalGangliaRouter, RoutingAction
    from .hippocampal_consolidation import (
        Ca3RecallHit,
        EpisodicTrace,
        HippocampalEpisodicBuffer,
        SharpWaveRippleConsolidator,
        SwrConsolidationReport,
    )
    from .mtp_free_energy import ComputeRegime, FreeEnergyReading, MtpFreeEnergyMonitor
    from .roc_calibration import (
        CALIBRATION_SEED,
        DEFAULT_EVAL_SEED,
        RocCurveResult,
        apply_calibrated_thresholds,
        compute_roc_metrics,
        evaluate_error_detection_three_way,
        fit_error_thresholds_and_quorum,
        load_calibrated_thresholds,
        load_ghost_router_weights,
        macro_block_layer_ranges,
        validate_eval_seed,
    )
    from .thalamus_gate import ThalamusSensoryGate

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "AccGhostMonitor": (".acc_ghost_monitor", "AccGhostMonitor"),
    "NociceptiveAlarm": (".acc_ghost_monitor", "NociceptiveAlarm"),
    "AlarmKind": (".acc_ghost_monitor", "AlarmKind"),
    "compute_depth_proportional_quorum": (".acc_ghost_monitor", "compute_depth_proportional_quorum"),
    "AstrocyteConfig": (".astrocyte_switchboard", "AstrocyteConfig"),
    "AstrocyteContextualSwitchboard": (".astrocyte_switchboard", "AstrocyteContextualSwitchboard"),
    "AstrocyteStepOutput": (".astrocyte_switchboard", "AstrocyteStepOutput"),
    "CalciumTaggedTrace": (".astrocyte_switchboard", "CalciumTaggedTrace"),
    "DendriticBranchState": (".astrocyte_switchboard", "DendriticBranchState"),
    "AmygdalaSalienceConfig": (".amygdala_salience", "AmygdalaSalienceConfig"),
    "AmygdalaAssessment": (".amygdala_salience", "AmygdalaAssessment"),
    "AmygdalaSalienceMonitor": (".amygdala_salience", "AmygdalaSalienceMonitor"),
    "DentateGyrusConfig": (".dentate_gyrus", "DentateGyrusConfig"),
    "DentateSparseCode": (".dentate_gyrus", "DentateSparseCode"),
    "DentateGyrusSeparator": (".dentate_gyrus", "DentateGyrusSeparator"),
    "sparse_code_similarity": (".dentate_gyrus", "sparse_code_similarity"),
    "sparse_support_overlap": (".dentate_gyrus", "sparse_support_overlap"),
    "BasalGangliaPathway": (".basal_ganglia_gate", "BasalGangliaPathway"),
    "BasalGangliaGateConfig": (".basal_ganglia_gate", "BasalGangliaGateConfig"),
    "BasalGangliaDecision": (".basal_ganglia_gate", "BasalGangliaDecision"),
    "BasalGangliaGate": (".basal_ganglia_gate", "BasalGangliaGate"),
    "evaluate_basal_ganglia_policy": (".basal_ganglia_gate", "evaluate_basal_ganglia_policy"),
    "EpisodicTrace": (".hippocampal_consolidation", "EpisodicTrace"),
    "Ca3RecallHit": (".hippocampal_consolidation", "Ca3RecallHit"),
    "HippocampalEpisodicBuffer": (".hippocampal_consolidation", "HippocampalEpisodicBuffer"),
    "SwrConsolidationReport": (".hippocampal_consolidation", "SwrConsolidationReport"),
    "SharpWaveRippleConsolidator": (".hippocampal_consolidation", "SharpWaveRippleConsolidator"),
    "MtpFreeEnergyMonitor": (".mtp_free_energy", "MtpFreeEnergyMonitor"),
    "FreeEnergyReading": (".mtp_free_energy", "FreeEnergyReading"),
    "ComputeRegime": (".mtp_free_energy", "ComputeRegime"),
    "ThalamusSensoryGate": (".thalamus_gate", "ThalamusSensoryGate"),
    "BasalGangliaRouter": (".basal_router", "BasalGangliaRouter"),
    "RoutingAction": (".basal_router", "RoutingAction"),
    "ActionMode": (".basal_router", "ActionMode"),
    "CALIBRATION_SEED": (".roc_calibration", "CALIBRATION_SEED"),
    "DEFAULT_EVAL_SEED": (".roc_calibration", "DEFAULT_EVAL_SEED"),
    "RocCurveResult": (".roc_calibration", "RocCurveResult"),
    "compute_roc_metrics": (".roc_calibration", "compute_roc_metrics"),
    "evaluate_error_detection_three_way": (".roc_calibration", "evaluate_error_detection_three_way"),
    "fit_error_thresholds_and_quorum": (".roc_calibration", "fit_error_thresholds_and_quorum"),
    "macro_block_layer_ranges": (".roc_calibration", "macro_block_layer_ranges"),
    "load_ghost_router_weights": (".roc_calibration", "load_ghost_router_weights"),
    "load_calibrated_thresholds": (".roc_calibration", "load_calibrated_thresholds"),
    "apply_calibrated_thresholds": (".roc_calibration", "apply_calibrated_thresholds"),
    "validate_eval_seed": (".roc_calibration", "validate_eval_seed"),
}

# Modules that transitively reference armstrong.cortex.chap_surgery: ensure cortex
# initializes first to avoid the cortex.cale_mask_runtime <-> acc_ghost_monitor cycle.
_NEEDS_CORTEX_FIRST = frozenset({
    ".acc_ghost_monitor",
    ".amygdala_salience",
    ".basal_router",
    ".basal_ganglia_gate",
    ".hippocampal_consolidation",
})

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    rel_mod, attr_name = target
    if rel_mod in _NEEDS_CORTEX_FIRST and "armstrong.cortex" not in sys.modules:
        importlib.import_module("armstrong.cortex.chap_surgery")
    mod = importlib.import_module(rel_mod, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
