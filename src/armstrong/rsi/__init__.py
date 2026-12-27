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
    "ALLOWED_EVOLUTION_SEEDS": ("armstrong.rsi.experimental.evolve_engine", "ALLOWED_EVOLUTION_SEEDS"),
    "META_OPERATORS": ("armstrong.rsi.experimental.evolve_engine", "META_OPERATORS"),
    "EvolveBlock": ("armstrong.rsi.experimental.evolve_engine", "EvolveBlock"),
    "EvolveBlockParser": ("armstrong.rsi.experimental.evolve_engine", "EvolveBlockParser"),
    "MutationValidationResult": ("armstrong.rsi.experimental.evolve_engine", "MutationValidationResult"),
    "FailureTraceArtifact": ("armstrong.rsi.experimental.evolve_engine", "FailureTraceArtifact"),
    "FailureArtifactChannel": ("armstrong.rsi.experimental.evolve_engine", "FailureArtifactChannel"),
    "MetaOperatorBandit": ("armstrong.rsi.experimental.evolve_engine", "MetaOperatorBandit"),
    "ArchiveIndividual": ("armstrong.rsi.experimental.evolve_engine", "ArchiveIndividual"),
    "DarwinGodelCvtArchive": ("armstrong.rsi.experimental.evolve_engine", "DarwinGodelCvtArchive"),
    "CerebellarSkillCompounder": ("armstrong.rsi.experimental.evolve_engine", "CerebellarSkillCompounder"),
    "CompiledSkillRecord": ("armstrong.rsi.experimental.evolve_engine", "CompiledSkillRecord"),
    "compute_bes_bucket_scores": ("armstrong.rsi.experimental.evolve_engine", "compute_bes_bucket_scores"),
    "compute_mad_dgm_weights": ("armstrong.rsi.experimental.evolve_engine", "compute_mad_dgm_weights"),
    "build_lloyd_cvt_centroids": ("armstrong.rsi.experimental.evolve_engine", "build_lloyd_cvt_centroids"),
    "build_4d_descriptor": ("armstrong.rsi.experimental.evolve_engine", "build_4d_descriptor"),
    "default_gen0_genome": ("armstrong.rsi.experimental.evolve_engine", "default_gen0_genome"),
    "mutate_genome": ("armstrong.rsi.experimental.evolve_engine", "mutate_genome"),
    "build_solver_from_genome": ("armstrong.rsi.experimental.evolve_engine", "build_solver_from_genome"),
    "evaluate_genome_dev_and_cal": ("armstrong.rsi.experimental.evolve_engine", "evaluate_genome_dev_and_cal"),
    # statistical_gate (v0.7.0 4-split McNemar mid-p)
    "SCREEN_SEED": ("armstrong.rsi.statistical_gate", "SCREEN_SEED"),
    "SELECT_SEED": ("armstrong.rsi.statistical_gate", "SELECT_SEED"),
    "ACCEPT_SEED": ("armstrong.rsi.statistical_gate", "ACCEPT_SEED"),
    "VAULT_SEED": ("armstrong.rsi.statistical_gate", "VAULT_SEED"),
    "RsiEvalSplit": ("armstrong.rsi.statistical_gate", "RsiEvalSplit"),
    "split_to_seed": ("armstrong.rsi.statistical_gate", "split_to_seed"),
    "seed_to_split": ("armstrong.rsi.statistical_gate", "seed_to_split"),
    "validate_rsi_split_seed": ("armstrong.rsi.statistical_gate", "validate_rsi_split_seed"),
    "generate_split_tasks": ("armstrong.rsi.statistical_gate", "generate_split_tasks"),
    "FourSplitOverlapReport": ("armstrong.rsi.statistical_gate", "FourSplitOverlapReport"),
    "verify_four_split_zero_overlap": ("armstrong.rsi.statistical_gate", "verify_four_split_zero_overlap"),
    "mcnemar_mid_p_from_counts": ("armstrong.rsi.statistical_gate", "mcnemar_mid_p_from_counts"),
    "McNemarMidPResult": ("armstrong.rsi.statistical_gate", "McNemarMidPResult"),
    "mcnemar_mid_p_one_sided": ("armstrong.rsi.statistical_gate", "mcnemar_mid_p_one_sided"),
    "PairedPromotionDecision": ("armstrong.rsi.statistical_gate", "PairedPromotionDecision"),
    "AcceptPairedReport": ("armstrong.rsi.statistical_gate", "AcceptPairedReport"),
    "StatisticalPromotionGate": ("armstrong.rsi.statistical_gate", "StatisticalPromotionGate"),
    "evaluate_accept_paired": ("armstrong.rsi.statistical_gate", "evaluate_accept_paired"),
    # error_book (v0.7.0 two-ledger ErrorBook)
    "compute_failure_signature": ("armstrong.rsi.error_book", "compute_failure_signature"),
    "OpenDiagnosticEntry": ("armstrong.rsi.error_book", "OpenDiagnosticEntry"),
    "BlindAuditEntry": ("armstrong.rsi.error_book", "BlindAuditEntry"),
    "ErrorBook": ("armstrong.rsi.error_book", "ErrorBook"),
    # airgap_guard (v0.7.0 air-gapped execution guard)
    "AirGapViolationError": ("armstrong.rsi.airgap_guard", "AirGapViolationError"),
    "AirGapReport": ("armstrong.rsi.airgap_guard", "AirGapReport"),
    "AirGappedExecutionGuard": ("armstrong.rsi.airgap_guard", "AirGappedExecutionGuard"),
    "is_airgap_active": ("armstrong.rsi.airgap_guard", "is_airgap_active"),
    "build_airgapped_subprocess_env": ("armstrong.rsi.airgap_guard", "build_airgapped_subprocess_env"),
    "assert_safe_airgap_command": ("armstrong.rsi.airgap_guard", "assert_safe_airgap_command"),
    # endogenous_rsi_runner (v0.7.0 4-rung endogenous RSI)
    "RsiRung": ("armstrong.rsi.endogenous_rsi_runner", "RsiRung"),
    "cosine_annealed_l0_budget": ("armstrong.rsi.endogenous_rsi_runner", "cosine_annealed_l0_budget"),
    "topology_to_lobe_map": ("armstrong.rsi.endogenous_rsi_runner", "topology_to_lobe_map"),
    "EndogenousRsiConfig": ("armstrong.rsi.endogenous_rsi_runner", "EndogenousRsiConfig"),
    "EndogenousEditProposal": ("armstrong.rsi.endogenous_rsi_runner", "EndogenousEditProposal"),
    "GenerationOutcome": ("armstrong.rsi.endogenous_rsi_runner", "GenerationOutcome"),
    "EndogenousCampaignResult": ("armstrong.rsi.endogenous_rsi_runner", "EndogenousCampaignResult"),
    "EndogenousRsiRunner": ("armstrong.rsi.endogenous_rsi_runner", "EndogenousRsiRunner"),
    # meta_ignition (v0.7.0 Wave 3 Meta-RSI ignition engine)
    "MetaRsiGenome": ("armstrong.rsi.experimental.meta_ignition", "MetaRsiGenome"),
    "Qwen35MoeWithMtpHead": ("armstrong.rsi.experimental.meta_ignition", "Qwen35MoeWithMtpHead"),
    "MiniatureArmstrongBundle": ("armstrong.rsi.experimental.meta_ignition", "MiniatureArmstrongBundle"),
    "build_miniature_qwen35_12l_32e": ("armstrong.rsi.experimental.meta_ignition", "build_miniature_qwen35_12l_32e"),
    "MetaGenomeSeedResult": ("armstrong.rsi.experimental.meta_ignition", "MetaGenomeSeedResult"),
    "evaluate_meta_genome_seed": ("armstrong.rsi.experimental.meta_ignition", "evaluate_meta_genome_seed"),
    "run_five_scaling_ablations_seed": ("armstrong.rsi.experimental.meta_ignition", "run_five_scaling_ablations_seed"),
    "summarize_mean_ci95": ("armstrong.rsi.experimental.meta_ignition", "summarize_mean_ci95"),
    "aggregate_ablation_pool": ("armstrong.rsi.experimental.meta_ignition", "aggregate_ablation_pool"),
    "MetaGenomeAggregateEval": ("armstrong.rsi.experimental.meta_ignition", "MetaGenomeAggregateEval"),
    "check_meta_promotion_gate": ("armstrong.rsi.experimental.meta_ignition", "check_meta_promotion_gate"),
    "MetaRsiIgnitionEngine": ("armstrong.rsi.experimental.meta_ignition", "MetaRsiIgnitionEngine"),
    # hyper_archive (v0.8.0 Rung-5 Pareto stepping-stone archive & meta-proposer)
    "DEFAULT_META_PROPOSER_SOURCE": ("armstrong.rsi.hyper_archive", "DEFAULT_META_PROPOSER_SOURCE"),
    "META_PROPOSER_VARIANTS": ("armstrong.rsi.hyper_archive", "META_PROPOSER_VARIANTS"),
    "HyperArchiveEntry": ("armstrong.rsi.hyper_archive", "HyperArchiveEntry"),
    "HyperArchive": ("armstrong.rsi.hyper_archive", "HyperArchive"),
    "compute_ast_diversity": ("armstrong.rsi.hyper_archive", "compute_ast_diversity"),
    # public_agi_benchmarks (v0.8.0 Ring-0 public AGI suite)
    "SENTINEL_CAL_SEED": ("armstrong.rsi.public_agi_benchmarks", "SENTINEL_CAL_SEED"),
    "PUBLIC_ACCEPT_SEED": ("armstrong.rsi.public_agi_benchmarks", "PUBLIC_ACCEPT_SEED"),
    "PUBLIC_ALL_TRACKS": ("armstrong.rsi.public_agi_benchmarks", "PUBLIC_ALL_TRACKS"),
    "PUBLIC_SIX_SEEDS": ("armstrong.rsi.public_agi_benchmarks", "PUBLIC_SIX_SEEDS"),
    "PublicTask": ("armstrong.rsi.public_agi_benchmarks", "PublicTask"),
    "PublicResponse": ("armstrong.rsi.public_agi_benchmarks", "PublicResponse"),
    "PublicTrackMetrics": ("armstrong.rsi.public_agi_benchmarks", "PublicTrackMetrics"),
    "PublicAgiReport": ("armstrong.rsi.public_agi_benchmarks", "PublicAgiReport"),
    "PublicOverlapReport": ("armstrong.rsi.public_agi_benchmarks", "PublicOverlapReport"),
    "PublicAgiSolver": ("armstrong.rsi.public_agi_benchmarks", "PublicAgiSolver"),
    "compute_abstention_f1": ("armstrong.rsi.public_agi_benchmarks", "compute_abstention_f1"),
    "generate_public_agi_tasks": ("armstrong.rsi.public_agi_benchmarks", "generate_public_agi_tasks"),
    "evaluate_public_agi_suite": ("armstrong.rsi.public_agi_benchmarks", "evaluate_public_agi_suite"),
    "evaluate_public_paired_blind": ("armstrong.rsi.public_agi_benchmarks", "evaluate_public_paired_blind"),
    "verify_public_six_seed_zero_overlap": ("armstrong.rsi.public_agi_benchmarks", "verify_public_six_seed_zero_overlap"),
    # external_benchmark_vault (v1.0.3 Ring-0 sealed unmodified external AGI vault)
    "EXTERNAL_ALL_TRACKS": ("armstrong.rsi.external_benchmark_vault", "EXTERNAL_ALL_TRACKS"),
    "EXTERNAL_CANARY_TRACKS": ("armstrong.rsi.external_benchmark_vault", "EXTERNAL_CANARY_TRACKS"),
    "EXTERNAL_EVAL_SEEDS": ("armstrong.rsi.external_benchmark_vault", "EXTERNAL_EVAL_SEEDS"),
    "EXTERNAL_ALL_PARTITION_KEYS": ("armstrong.rsi.external_benchmark_vault", "EXTERNAL_ALL_PARTITION_KEYS"),
    "WAKE_SPLIT": ("armstrong.rsi.external_benchmark_vault", "WAKE_SPLIT"),
    "ExternalProvenanceError": ("armstrong.rsi.external_benchmark_vault", "ExternalProvenanceError"),
    "ExternalVaultTask": ("armstrong.rsi.external_benchmark_vault", "ExternalVaultTask"),
    "ExternalTrackMetrics": ("armstrong.rsi.external_benchmark_vault", "ExternalTrackMetrics"),
    "ExternalVaultReport": ("armstrong.rsi.external_benchmark_vault", "ExternalVaultReport"),
    "ExternalOverlapReport": ("armstrong.rsi.external_benchmark_vault", "ExternalOverlapReport"),
    "compute_arc_cell_accuracy": ("armstrong.rsi.external_benchmark_vault", "compute_arc_cell_accuracy"),
    "compute_gsm_symbolic_variance": ("armstrong.rsi.external_benchmark_vault", "compute_gsm_symbolic_variance"),
    "compute_selective_risk_coverage_aurc": ("armstrong.rsi.external_benchmark_vault", "compute_selective_risk_coverage_aurc"),
    "save_external_provenance_manifest": ("armstrong.rsi.external_benchmark_vault", "save_external_provenance_manifest"),
    "verify_external_dataset_provenance": ("armstrong.rsi.external_benchmark_vault", "verify_external_dataset_provenance"),
    "validate_external_seed": ("armstrong.rsi.external_benchmark_vault", "validate_external_seed"),
    "load_external_vault_tasks": ("armstrong.rsi.external_benchmark_vault", "load_external_vault_tasks"),
    "verify_external_six_seed_zero_overlap": ("armstrong.rsi.external_benchmark_vault", "verify_external_six_seed_zero_overlap"),
    "require_real_autoregressive_solver": ("armstrong.rsi.external_benchmark_vault", "require_real_autoregressive_solver"),
    "evaluate_external_vault_suite": ("armstrong.rsi.external_benchmark_vault", "evaluate_external_vault_suite"),
    "evaluate_external_paired_blind": ("armstrong.rsi.external_benchmark_vault", "evaluate_external_paired_blind"),
    "run_external_vault_canary": ("armstrong.rsi.external_benchmark_vault", "run_external_vault_canary"),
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
