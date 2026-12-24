"""
Project Armstrong — Ring-0 Constitutional Evaluator & Frontier AGI Gauntlet.

Exports public Ring-0 interfaces lazily via PEP 562 ``__getattr__`` so importing
``armstrong.rsi`` does not eagerly execute heavy dependencies or leak private
Ring-0 authorization primitives.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # agi_gauntlet
    "BANNED_CHAP_SEED": ("armstrong.rsi.agi_gauntlet", "BANNED_CHAP_SEED"),
    "OPEN_DEV_SEED": ("armstrong.rsi.agi_gauntlet", "OPEN_DEV_SEED"),
    "CALIBRATION_VAL_SEED": ("armstrong.rsi.agi_gauntlet", "CALIBRATION_VAL_SEED"),
    "BLIND_HOLDOUT_SEED": ("armstrong.rsi.agi_gauntlet", "BLIND_HOLDOUT_SEED"),
    "ALL_TRACKS": ("armstrong.rsi.agi_gauntlet", "ALL_TRACKS"),
    "GauntletTask": ("armstrong.rsi.agi_gauntlet", "GauntletTask"),
    "TaskEvalResult": ("armstrong.rsi.agi_gauntlet", "TaskEvalResult"),
    "TrackMetrics": ("armstrong.rsi.agi_gauntlet", "TrackMetrics"),
    "GauntletRunReport": ("armstrong.rsi.agi_gauntlet", "GauntletRunReport"),
    "SplitOverlapReport": ("armstrong.rsi.agi_gauntlet", "SplitOverlapReport"),
    "InteractiveFrontierEnv": ("armstrong.rsi.agi_gauntlet", "InteractiveFrontierEnv"),
    "SolverResponse": ("armstrong.rsi.agi_gauntlet", "SolverResponse"),
    "ArmstrongGauntletSolver": ("armstrong.rsi.agi_gauntlet", "ArmstrongGauntletSolver"),
    "validate_gauntlet_seed": ("armstrong.rsi.agi_gauntlet", "validate_gauntlet_seed"),
    "generate_gauntlet_tasks": ("armstrong.rsi.agi_gauntlet", "generate_gauntlet_tasks"),
    "evaluate_gauntlet": ("armstrong.rsi.agi_gauntlet", "evaluate_gauntlet"),
    "verify_zero_split_overlap": ("armstrong.rsi.agi_gauntlet", "verify_zero_split_overlap"),
    "compute_ece_and_brier": ("armstrong.rsi.agi_gauntlet", "compute_ece_and_brier"),
    # ring0_evaluator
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
    # evolve_engine
    "ALLOWED_EVOLUTION_SEEDS": ("armstrong.rsi.evolve_engine", "ALLOWED_EVOLUTION_SEEDS"),
    "META_OPERATORS": ("armstrong.rsi.evolve_engine", "META_OPERATORS"),
    "EvolveBlock": ("armstrong.rsi.evolve_engine", "EvolveBlock"),
    "EvolveBlockParser": ("armstrong.rsi.evolve_engine", "EvolveBlockParser"),
    "MutationValidationResult": ("armstrong.rsi.evolve_engine", "MutationValidationResult"),
    "FailureTraceArtifact": ("armstrong.rsi.evolve_engine", "FailureTraceArtifact"),
    "FailureArtifactChannel": ("armstrong.rsi.evolve_engine", "FailureArtifactChannel"),
    "MetaOperatorBandit": ("armstrong.rsi.evolve_engine", "MetaOperatorBandit"),
    "ArchiveIndividual": ("armstrong.rsi.evolve_engine", "ArchiveIndividual"),
    "DarwinGodelCvtArchive": ("armstrong.rsi.evolve_engine", "DarwinGodelCvtArchive"),
    "CerebellarSkillCompounder": ("armstrong.rsi.evolve_engine", "CerebellarSkillCompounder"),
    "CompiledSkillRecord": ("armstrong.rsi.evolve_engine", "CompiledSkillRecord"),
    "compute_bes_bucket_scores": ("armstrong.rsi.evolve_engine", "compute_bes_bucket_scores"),
    "compute_mad_dgm_weights": ("armstrong.rsi.evolve_engine", "compute_mad_dgm_weights"),
    "build_lloyd_cvt_centroids": ("armstrong.rsi.evolve_engine", "build_lloyd_cvt_centroids"),
    "build_4d_descriptor": ("armstrong.rsi.evolve_engine", "build_4d_descriptor"),
    "default_gen0_genome": ("armstrong.rsi.evolve_engine", "default_gen0_genome"),
    "mutate_genome": ("armstrong.rsi.evolve_engine", "mutate_genome"),
    "build_solver_from_genome": ("armstrong.rsi.evolve_engine", "build_solver_from_genome"),
    "evaluate_genome_dev_and_cal": ("armstrong.rsi.evolve_engine", "evaluate_genome_dev_and_cal"),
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
