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
    "InformationGainTreeVerifier": (".tree_search", "InformationGainTreeVerifier"),
    "TreeBranchCandidate": (".tree_search", "TreeBranchCandidate"),
    "TreeSearchResult": (".tree_search", "TreeSearchResult"),
    "clone_past_key_values": (".tree_search", "clone_past_key_values"),
    "compute_ast_complexity": (".tree_search", "compute_ast_complexity"),
    "EvolutionaryCandidate": (".tree_search", "EvolutionaryCandidate"),
    "EvolutionarySynthesisResult": (".tree_search", "EvolutionarySynthesisResult"),
    "rex_union_coverage": (".tree_search", "rex_union_coverage"),
    "select_complementary_parent_pairs": (".tree_search", "select_complementary_parent_pairs"),
    "recombine_ast_guard_branch": (".tree_search", "recombine_ast_guard_branch"),
    "recombine_ast_pipeline": (".tree_search", "recombine_ast_pipeline"),
    "recombine_multi_func_modules": (".tree_search", "recombine_multi_func_modules"),
    "PooledEvolutionarySynthesizer": (".tree_search", "PooledEvolutionarySynthesizer"),
    "GrammarEventKind": (".cognitive_grammar", "GrammarEventKind"),
    "GrammarEvent": (".cognitive_grammar", "GrammarEvent"),
    "StreamingCognitiveParser": (".cognitive_grammar", "StreamingCognitiveParser"),
    "format_cortex_open": (".cognitive_grammar", "format_cortex_open"),
    "format_cortex_close": (".cognitive_grammar", "format_cortex_close"),
    "format_cortex_block": (".cognitive_grammar", "format_cortex_block"),
    "format_nocicept": (".cognitive_grammar", "format_nocicept"),
    "format_call": (".cognitive_grammar", "format_call"),
    "format_legacy_call": (".cognitive_grammar", "format_legacy_call"),
    "format_obs": (".cognitive_grammar", "format_obs"),
    "format_branch_open": (".cognitive_grammar", "format_branch_open"),
    "format_branch_close": (".cognitive_grammar", "format_branch_close"),
    "format_verify": (".cognitive_grammar", "format_verify"),
    "parse_tool_call_kwargs": (".cognitive_grammar", "parse_tool_call_kwargs"),
    "parse_cognitive_grammar": (".cognitive_grammar", "parse_cognitive_grammar"),
    "extract_obs_char_spans": (".cognitive_grammar", "extract_obs_char_spans"),
    "build_obs_token_mask": (".cognitive_grammar", "build_obs_token_mask"),
    "extract_verified_skill_traces": (".cognitive_grammar", "extract_verified_skill_traces"),
    "ActionTrajectory": (".frontier_graph", "ActionTrajectory"),
    "FrontierNode": (".frontier_graph", "FrontierNode"),
    "FrontierSolveResult": (".frontier_graph", "FrontierSolveResult"),
    "canonical_obs_hash": (".frontier_graph", "canonical_obs_hash"),
    "FrontierGraph": (".frontier_graph", "FrontierGraph"),
    "solve_interactive_env": (".frontier_graph", "solve_interactive_env"),
    "WildcardSolverOutput": (".wildcard_mechanisms", "WildcardSolverOutput"),
    "compute_calibration_metrics": (".wildcard_mechanisms", "compute_calibration_metrics"),
    "FalsifiabilityAudit": (".wildcard_mechanisms", "FalsifiabilityAudit"),
    "ConformalRoutingDecision": (".wildcard_mechanisms", "ConformalRoutingDecision"),
    "PlattAndIsotonicCalibrator": (".wildcard_mechanisms", "PlattAndIsotonicCalibrator"),
    "ConformalEpistemicCalibrator": (".wildcard_mechanisms", "ConformalEpistemicCalibrator"),
    "VarentropyGateMetrics": (".wildcard_mechanisms", "VarentropyGateMetrics"),
    "VarentropyDeepConfGate": (".wildcard_mechanisms", "VarentropyDeepConfGate"),
    "SymbolicAbductiveRepairEngine": (".wildcard_mechanisms", "SymbolicAbductiveRepairEngine"),
    "RankedCandidate": (".wildcard_mechanisms", "RankedCandidate"),
    "DraftFilterReport": (".wildcard_mechanisms", "DraftFilterReport"),
    "AdaptiveBucketAndDraftFilter": (".wildcard_mechanisms", "AdaptiveBucketAndDraftFilter"),
    "build_wildcard_solver_bundle": (".wildcard_mechanisms", "build_wildcard_solver_bundle"),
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
