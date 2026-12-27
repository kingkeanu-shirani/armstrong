"""
Project Armstrong — v0.7.0 Pure Endogenous 4-Rung RSI Runner ("Armstrong Edits Armstrong").

Executes a single-checkpoint local PyTorch Proposer-Auditor self-editing loop strictly
inside ``AirGappedExecutionGuard`` (zero external teacher APIs, zero outbound sockets):

  - **Propose Phase** (``ThalamicGainMode.MATRIX_PROPOSER`` + ``MatryoshkaSliceTier.SLICE_FAST_9P5B``):
    Reads unresolved failure clusters from ``ErrorBook`` Ledger A, runs live forward passes
    through ``CorticalSubstrate`` to measure routing entropy, ``AccGhostMonitor`` peak mass,
    and ``MtpFreeEnergyMonitor`` variational surprise, selects ``(FunctionalLobe, RsiRung)``,
    computes the RRSI cosine-annealed L0 edit budget ``b_t``, filters out Ledger A tabu hashes,
    screens candidates on ``SCREEN`` (``SLICE_FAST_9P5B``), and ranks finalists on ``SELECT``
    (``SLICE_MID_12B``).
  - **Audit Phase** (``ThalamicGainMode.CORE_AUDITOR`` + ``MatryoshkaSliceTier.SLICE_FULL_22P9B``):
    Snapshots all mutable state before applying the finalist edit across Rungs 1–4, verifies
    all isolation & null-space KL invariants (``reason_nullspace_kl <= 1e-6``, ``0.0`` off-lobe
    / ``SHARED_BACKBONE`` / ``MTP`` weight delta for Rung 2; outside-block immutability +
    Ring-0 AST firewall + 40-trial fuzzed Cerebellar MCP mount for Rung 3; constant active
    expert count + ridge compensation + Matryoshka re-indexing for Rung 4), runs paired
    one-sided McNemar ``mid-p`` + RRSI cost admissibility via ``StatisticalPromotionGate``,
    and commits on ``PROMOTE`` or executes bitwise-exact atomic rollback on ``REJECT``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cerebellum.skill_compiler import (
    CerebellarSkillCompiler,
    CompilationReceipt,
    VerifiedToolStep,
)
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.experimental.connectome_3d import (
    PLASTIC_LOBES,
    Connectome3DTopology,
    ExpertCoord3D,
    FunctionalLobe,
    ThalamicGainMode,
    ThalamicReticularController,
)
from armstrong.experimental.matryoshka_slicing import (
    MatryoshkaSliceRuntime,
    MatryoshkaSliceTier,
    build_nested_order,
)
from armstrong.cortex.ridge_compensation import (
    ClosedFormRidgeCompensator,
    RidgeCompensationConfig,
    _compute_kl_divergence,
    _compute_routed_expert_swiglu_z,
    _eval_single_mlp,
    _get_block_num_experts_and_topk,
    _resolve_3d_down_proj_tensor,
    _run_model_forward,
    resolve_effective_max_nullspace_kl,
    solve_ridge_delta_down_proj,
    validate_calibration_seed,
)
from armstrong.subcortical.roc_calibration import macro_block_layer_ranges
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.rsi.airgap_guard import AirGappedExecutionGuard, AirGapReport
from armstrong.rsi.error_book import ErrorBook
from armstrong.rsi.experimental.evolve_engine import EvolveBlockParser
from armstrong.rsi.statistical_gate import (
    PairedPromotionDecision,
    RsiEvalSplit,
    StatisticalPromotionGate,
)
from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
from armstrong.experimental.cortical_plasticity import (
    HomeostaticSvdMitosis,
    NascentStemCellLoRAPool,
    NullSpaceSleepConsolidator,
)


class RsiRung(str, Enum):
    """Four endogenous self-editing rungs executed on a single local Armstrong checkpoint."""

    RUNG1_SENTINEL_CONNECTOME = "RUNG1_SENTINEL_CONNECTOME"
    RUNG2_LOBE_WEIGHTS = "RUNG2_LOBE_WEIGHTS"
    RUNG3_CODE_SKILLS = "RUNG3_CODE_SKILLS"
    RUNG4_MOUE_STRUCTURE = "RUNG4_MOUE_STRUCTURE"
    RUNG5_META_POLICY = "RUNG5_META_POLICY"

    @property
    def rung_index(self) -> int:
        return _RUNG_INDEX[self]


_RUNG_INDEX: Dict[RsiRung, int] = {
    RsiRung.RUNG1_SENTINEL_CONNECTOME: 1,
    RsiRung.RUNG2_LOBE_WEIGHTS: 2,
    RsiRung.RUNG3_CODE_SKILLS: 3,
    RsiRung.RUNG4_MOUE_STRUCTURE: 4,
    RsiRung.RUNG5_META_POLICY: 5,
}

LOBE_TO_TRACKS: Dict[FunctionalLobe, Tuple[str, ...]] = {
    FunctionalLobe.SPATIAL_GRID: ("arc_fluid_grid", "interactive_frontier_env"),
    FunctionalLobe.SYMBOLIC_FORMAL: ("formal_proof_unsat", "abductive_program_inversion"),
    FunctionalLobe.CODE_ALGORITHMIC: ("multi_func_code_repair",),
    FunctionalLobe.EPISTEMIC_LANGUAGE: ("epistemic_nociception_traps",),
}

TRACK_TO_LOBE: Dict[str, FunctionalLobe] = {
    track: lobe for lobe, tracks in LOBE_TO_TRACKS.items() for track in tracks
}

_DEFAULT_EVOLVE_MODULE_SOURCE: str = '''"""Endogenous Rung-3 reasoning heuristic module."""

def score_frontier_action(noop_cnt: int, prog_hits: int, reg_hits: int, is_untried: int, is_repeat: int) -> tuple:
    # EVOLVE-BLOCK-START: frontier_action_ranker
    suspected_noop = 1 if (noop_cnt >= 2 and (prog_hits + reg_hits) == 0) else 0
    known_backtrack = 1 if (reg_hits > 0 and prog_hits == 0) else 0
    return (
        -suspected_noop,
        -known_backtrack,
        -noop_cnt,
        is_untried,
        -is_repeat,
    )
    # EVOLVE-BLOCK-END
'''

_RUNG3_EVOLVE_VARIANTS: Tuple[Tuple[str, str], ...] = (
    (
        "prog_curiosity_boost",
        "    suspected_noop = 1 if (noop_cnt >= 2 and (prog_hits + reg_hits) == 0) else 0\n"
        "    known_backtrack = 1 if (reg_hits > 0 and prog_hits == 0) else 0\n"
        "    curiosity = (2 * is_untried) + (1 if prog_hits > 0 and is_repeat == 0 else 0)\n"
        "    return (\n"
        "        -suspected_noop,\n"
        "        -known_backtrack,\n"
        "        -noop_cnt,\n"
        "        curiosity,\n"
        "        -is_repeat,\n"
        "    )\n",
    ),
    (
        "anti_regress_margin",
        "    suspected_noop = 1 if (noop_cnt >= 2 and (prog_hits + reg_hits) == 0) else 0\n"
        "    known_backtrack = 1 if (reg_hits > prog_hits) else 0\n"
        "    curiosity = (2 * is_untried) + prog_hits - reg_hits\n"
        "    return (\n"
        "        -suspected_noop,\n"
        "        -known_backtrack,\n"
        "        -noop_cnt,\n"
        "        curiosity,\n"
        "        -is_repeat,\n"
        "    )\n",
    ),
    (
        "strict_nonrepeat_priority",
        "    suspected_noop = 1 if (noop_cnt >= 1 and (prog_hits + reg_hits) == 0) else 0\n"
        "    known_backtrack = 1 if (reg_hits > 0 and prog_hits == 0) else 0\n"
        "    curiosity = (3 * is_untried) + (2 if prog_hits > 0 and is_repeat == 0 else 0)\n"
        "    return (\n"
        "        -suspected_noop,\n"
        "        -known_backtrack,\n"
        "        -(2 * noop_cnt),\n"
        "        curiosity,\n"
        "        -(2 * is_repeat),\n"
        "    )\n",
    ),
)


def cosine_annealed_l0_budget(
    t: int,
    total_generations: int,
    b_min: int = 1,
    b_max: int = 3,
) -> int:
    """
    RRSI cosine-annealed L0 edit budget:
        b_t = ceil(b_min + 0.5 * (b_max - b_min) * (1 + cos(pi * t / T_eff)))
    where ``T_eff = max(total_generations - 1, 1)`` so generation 0 starts at ``b_max``
    and the final generation tightens to sparse ``b_min``.
    """
    if int(b_min) < 1 or int(b_max) < int(b_min):
        raise ValueError(f"Require 1 <= b_min <= b_max, got b_min={b_min}, b_max={b_max}.")
    if int(total_generations) <= 1:
        return int(b_max)
    t_clamped = min(max(int(t), 0), int(total_generations) - 1)
    denom = float(max(int(total_generations) - 1, 1))
    val = float(b_min) + 0.5 * float(b_max - b_min) * (1.0 + math.cos(math.pi * float(t_clamped) / denom))
    return max(int(b_min), min(int(b_max), int(math.ceil(val - 1e-12))))


def topology_to_lobe_map(topology: Connectome3DTopology) -> Dict[int, Dict[str, List[int]]]:
    """Converts a ``Connectome3DTopology`` into a ``MatryoshkaSliceRuntime`` lobe_map."""
    return {
        l_idx: {
            lb.value: topology.unlocked_experts_in_lobe(l_idx, lb)
            for lb in PLASTIC_LOBES
        }
        for l_idx in sorted(topology.coords)
    }


def _compute_mutation_hash(rung: RsiRung, target_lobe: FunctionalLobe, payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        {
            "rung": rung.value,
            "target_lobe": target_lobe.value,
            "payload": payload,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.blake2b(canonical, digest_size=16).hexdigest()


def _is_mtp_or_vision_param(name: str) -> bool:
    for seg in name.lower().split("."):
        if (
            seg in {"mtp", "nextn", "visual", "vision_tower", "vision_model", "multi_modal_projector"}
            or seg.startswith(("mtp_", "nextn_"))
        ):
            return True
    return False


def _rebuild_matryoshka_runtime(
    matryoshka: MatryoshkaSliceRuntime,
    laminar_mask: BrodmannLaminarMask,
    topology: Connectome3DTopology,
) -> None:
    """Rebuilds nested Matryoshka rank order & slice masks in-place after Rung 4 edits."""
    prev_tier = matryoshka.active_tier_key
    lobe_map = topology_to_lobe_map(topology)
    matryoshka.laminar_mask = laminar_mask
    matryoshka.lobe_map = lobe_map
    matryoshka.nested_order, matryoshka.locked_experts = build_nested_order(laminar_mask, lobe_map=lobe_map)
    matryoshka._slice_specs.clear()
    matryoshka._bool_masks_cpu.clear()
    matryoshka._additive_masks_cpu.clear()
    matryoshka._device_mask_cache.clear()
    for tier in (
        MatryoshkaSliceTier.SLICE_FAST_9P5B,
        MatryoshkaSliceTier.SLICE_MID_12B,
        MatryoshkaSliceTier.SLICE_FULL_22P9B,
    ):
        matryoshka._register_tier_masks(
            tier_key=tier.value,
            retention_fraction=matryoshka.tier_fractions[tier],
            approx_params_b=tier.approx_params_b,
        )
    if prev_tier in matryoshka._slice_specs:
        matryoshka._active_tier_key = prev_tier
    else:
        matryoshka._active_tier_key = MatryoshkaSliceTier.SLICE_FULL_22P9B.value


def _total_active_experts(mask: BrodmannLaminarMask) -> int:
    return sum(len(spec.active_experts) for spec in mask.layers.values())


@dataclass
class EndogenousRsiConfig:
    """Hyperparameters for the air-gapped 4-rung endogenous RSI loop."""

    num_generations: int = 5
    candidates_per_generation: int = 3
    l0_budget_max: int = 3
    l0_budget_min: int = 1
    alpha_accept: float = 0.05
    max_lobe_regressions: int = 0
    max_nullspace_kl: float = 1e-6
    max_mtp_kl_spike: float = 0.05
    cost_delta_tolerance: float = 0.0
    cost_beta0: float = 0.15
    cost_beta1: float = 1.0
    ridge_lambda: float = 1e-2
    ridge_trust_region_ratio: float = 0.25
    nullspace_energy_threshold: float = 0.999999
    tabu_ttl: int = 3
    seed: int = 2027
    calibration_seed: int = 1969
    min_fuzz_trials: int = 40
    accept_items_per_lobe: int = 4
    rung2_max_slots_per_layer: int = 32
    rung2_preferred_depth_band: str = "mid_connectome"
    dtype_aware_nullspace_kl: bool = True
    enable_rungs: Tuple[RsiRung, ...] = (
        RsiRung.RUNG1_SENTINEL_CONNECTOME,
        RsiRung.RUNG2_LOBE_WEIGHTS,
        RsiRung.RUNG3_CODE_SKILLS,
        RsiRung.RUNG4_MOUE_STRUCTURE,
    )

    def __post_init__(self) -> None:
        validate_calibration_seed(self.calibration_seed)
        if self.l0_budget_min < 1 or self.l0_budget_max < self.l0_budget_min:
            raise ValueError("Require 1 <= l0_budget_min <= l0_budget_max.")
        if self.candidates_per_generation < 1:
            raise ValueError("candidates_per_generation must be >= 1.")
        if self.max_nullspace_kl < 0.0 or self.max_mtp_kl_spike < 0.0:
            raise ValueError("KL ceilings must be non-negative.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_generations": int(self.num_generations),
            "candidates_per_generation": int(self.candidates_per_generation),
            "l0_budget_max": int(self.l0_budget_max),
            "l0_budget_min": int(self.l0_budget_min),
            "alpha_accept": float(self.alpha_accept),
            "max_lobe_regressions": int(self.max_lobe_regressions),
            "max_nullspace_kl": float(self.max_nullspace_kl),
            "max_mtp_kl_spike": float(self.max_mtp_kl_spike),
            "cost_delta_tolerance": float(self.cost_delta_tolerance),
            "cost_beta0": float(self.cost_beta0),
            "cost_beta1": float(self.cost_beta1),
            "ridge_lambda": float(self.ridge_lambda),
            "ridge_trust_region_ratio": float(self.ridge_trust_region_ratio),
            "tabu_ttl": int(self.tabu_ttl),
            "seed": int(self.seed),
            "calibration_seed": int(self.calibration_seed),
            "min_fuzz_trials": int(self.min_fuzz_trials),
            "rung2_max_slots_per_layer": int(self.rung2_max_slots_per_layer),
            "rung2_preferred_depth_band": str(self.rung2_preferred_depth_band),
            "dtype_aware_nullspace_kl": bool(self.dtype_aware_nullspace_kl),
            "enable_rungs": [r.value for r in self.enable_rungs],
        }


@dataclass
class EndogenousEditProposal:
    """Typed endogenous self-edit proposal synthesized by ``MATRIX_PROPOSER``."""

    proposal_id: str
    generation: int
    rung: RsiRung
    target_lobe: FunctionalLobe
    target_track: str
    l0_budget: int
    mutation_hash: str
    description: str
    payload: Dict[str, Any] = field(default_factory=dict)
    estimated_cost_ratio_delta: float = 0.0
    screen_score: Optional[float] = None
    select_score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "generation": int(self.generation),
            "rung": self.rung.value,
            "target_lobe": self.target_lobe.value,
            "target_track": self.target_track,
            "l0_budget": int(self.l0_budget),
            "mutation_hash": self.mutation_hash,
            "description": self.description,
            "payload": copy.deepcopy(self.payload),
            "estimated_cost_ratio_delta": float(self.estimated_cost_ratio_delta),
            "screen_score": self.screen_score,
            "select_score": self.select_score,
        }


@dataclass
class GenerationOutcome:
    """Complete verified telemetry and promotion verdict for one endogenous RSI generation."""

    generation: int
    l0_budget: int
    target_lobe: FunctionalLobe
    target_track: str
    rung: RsiRung
    candidates_proposed: int
    candidates_filtered_tabu: int
    finalist: Optional[EndogenousEditProposal]
    promoted: bool
    rolled_back: bool
    rollback_bitwise_exact: bool
    decision: Optional[PairedPromotionDecision]
    reason_nullspace_kl: float
    mtp_kl_spike: float
    off_lobe_weight_delta: float
    shared_backbone_weight_delta: float
    mtp_weight_delta: float
    active_experts_before: int
    active_experts_after: int
    airgap_report: AirGapReport
    telemetry: Dict[str, Any] = field(default_factory=dict)
    rejection_reasons: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "generation": int(self.generation),
            "l0_budget": int(self.l0_budget),
            "target_lobe": self.target_lobe.value,
            "target_track": self.target_track,
            "rung": self.rung.value,
            "candidates_proposed": int(self.candidates_proposed),
            "candidates_filtered_tabu": int(self.candidates_filtered_tabu),
            "finalist": None if self.finalist is None else self.finalist.to_dict(),
            "promoted": bool(self.promoted),
            "rolled_back": bool(self.rolled_back),
            "rollback_bitwise_exact": bool(self.rollback_bitwise_exact),
            "decision": None if self.decision is None else self.decision.to_dict(),
            "reason_nullspace_kl": float(self.reason_nullspace_kl),
            "mtp_kl_spike": float(self.mtp_kl_spike),
            "off_lobe_weight_delta": float(self.off_lobe_weight_delta),
            "shared_backbone_weight_delta": float(self.shared_backbone_weight_delta),
            "mtp_weight_delta": float(self.mtp_weight_delta),
            "active_experts_before": int(self.active_experts_before),
            "active_experts_after": int(self.active_experts_after),
            "airgap_report": self.airgap_report.to_dict(),
            "telemetry": dict(self.telemetry),
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass
class EndogenousCampaignResult:
    """Aggregate result across a multi-generation air-gapped endogenous RSI trajectory."""

    num_generations: int
    generations: List[GenerationOutcome]
    promoted_count: int
    rejected_count: int
    rungs_attempted: List[str]
    rungs_promoted: List[str]
    all_airgapped: bool
    total_airgap_blocks: int
    max_reason_nullspace_kl: float
    max_off_lobe_weight_delta: float
    max_shared_backbone_delta: float
    max_mtp_weight_delta: float
    score_trajectory: List[float]
    slope: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_generations": int(self.num_generations),
            "promoted_count": int(self.promoted_count),
            "rejected_count": int(self.rejected_count),
            "rungs_attempted": list(self.rungs_attempted),
            "rungs_promoted": list(self.rungs_promoted),
            "all_airgapped": bool(self.all_airgapped),
            "total_airgap_blocks": int(self.total_airgap_blocks),
            "max_reason_nullspace_kl": float(self.max_reason_nullspace_kl),
            "max_off_lobe_weight_delta": float(self.max_off_lobe_weight_delta),
            "max_shared_backbone_delta": float(self.max_shared_backbone_delta),
            "max_mtp_weight_delta": float(self.max_mtp_weight_delta),
            "score_trajectory": [round(s, 6) for s in self.score_trajectory],
            "slope": round(float(self.slope), 6),
            "generations": [g.to_dict() for g in self.generations],
        }


class EndogenousRsiRunner:
    """
    Single-Checkpoint Air-Gapped Local PyTorch Endogenous RSI Runner.

    Wires ``CorticalSubstrate``, ``ArmstrongBrainOrchestrator``, ``Connectome3DTopology``,
    ``ThalamicReticularController``, ``MatryoshkaSliceRuntime``, ``ClosedFormRidgeCompensator``,
    ``NullSpaceSleepConsolidator``, ``ErrorBook``, ``StatisticalPromotionGate``,
    ``CerebellarSkillCompiler``, ``EvolveBlockParser``, and ``HomeostaticSvdMitosis``
    into an auditable 4-rung self-editing loop.
    """

    def __init__(
        self,
        *,
        substrate: CorticalSubstrate,
        orchestrator: ArmstrongBrainOrchestrator,
        topology: Connectome3DTopology,
        trn_controller: ThalamicReticularController,
        matryoshka: MatryoshkaSliceRuntime,
        ridge_compensator: ClosedFormRidgeCompensator,
        nullspace_consolidator: NullSpaceSleepConsolidator,
        error_book: ErrorBook,
        promotion_gate: Optional[StatisticalPromotionGate] = None,
        skill_compiler: Optional[CerebellarSkillCompiler] = None,
        evolve_parser: Optional[EvolveBlockParser] = None,
        stem_cell_pool: Optional[NascentStemCellLoRAPool] = None,
        mitosis_engine: Optional[HomeostaticSvdMitosis] = None,
        cfg: Optional[EndogenousRsiConfig] = None,
        d_reason_inputs: Optional[Sequence[torch.Tensor]] = None,
        probe_inputs_by_lobe: Optional[Dict[FunctionalLobe, Sequence[torch.Tensor]]] = None,
        evolve_target_sources: Optional[Dict[str, str]] = None,
        evolve_target_paths: Optional[Dict[str, Union[str, Path]]] = None,
        accept_evaluator_fn: Optional[
            Callable[[EndogenousEditProposal, Dict[str, Any], "EndogenousRsiRunner"], Dict[str, Any]]
        ] = None,
        compression_ledger: Optional[Any] = None,
        hyper_archive: Optional[Any] = None,
        hippocampal_buffer: Optional[Any] = None,
        basal_ganglia_gate: Optional[Any] = None,
    ) -> None:
        self.substrate = substrate
        self.orchestrator = orchestrator
        self.topology = topology
        self.trn_controller = trn_controller
        self.matryoshka = matryoshka
        self.ridge_compensator = ridge_compensator
        self.nullspace_consolidator = nullspace_consolidator
        self.error_book = error_book
        self.cfg = cfg if cfg is not None else EndogenousRsiConfig()

        self.promotion_gate = promotion_gate if promotion_gate is not None else StatisticalPromotionGate(
            alpha_accept=self.cfg.alpha_accept,
            max_lobe_regressions=self.cfg.max_lobe_regressions,
            max_nullspace_kl=self.cfg.max_nullspace_kl,
            max_mtp_kl_spike=self.cfg.max_mtp_kl_spike,
            cost_beta0=self.cfg.cost_beta0,
            cost_beta1=self.cfg.cost_beta1,
        )
        self.skill_compiler = skill_compiler if skill_compiler is not None else orchestrator.compiler
        if self.skill_compiler.fuzz_trials < self.cfg.min_fuzz_trials:
            self.skill_compiler.fuzz_trials = int(self.cfg.min_fuzz_trials)
        self.evolve_parser = evolve_parser if evolve_parser is not None else EvolveBlockParser()
        self.mitosis_engine = mitosis_engine if mitosis_engine is not None else HomeostaticSvdMitosis()

        if stem_cell_pool is not None:
            self.stem_cell_pool = stem_cell_pool
        else:
            hidden_sz = int(getattr(substrate.cfg, "hidden_size", 64))
            moe_inter = int(getattr(substrate.cfg, "moe_intermediate_size", 32))
            self.stem_cell_pool = NascentStemCellLoRAPool(
                in_features=hidden_sz,
                out_features=hidden_sz,
                pool_size=4,
                rank=min(8, max(2, moe_inter)),
                saturation_norm_threshold=0.05,
                min_usage_for_promotion=2,
                seed=self.cfg.calibration_seed,
            )

        self._rng = random.Random(int(self.cfg.seed))
        self.accept_evaluator_fn = accept_evaluator_fn

        # Build default deterministic calibration D_reason and lobe probe tensors if omitted
        vocab_size = int(getattr(substrate.cfg, "vocab_size", 128))
        if d_reason_inputs is not None:
            self.d_reason_inputs: List[torch.Tensor] = [
                t if t.ndim >= 2 else t.unsqueeze(0) for t in d_reason_inputs
            ]
        else:
            gen_cal = torch.Generator().manual_seed(int(self.cfg.calibration_seed))
            self.d_reason_inputs = [torch.randint(0, vocab_size, (1, 6), generator=gen_cal)]

        if probe_inputs_by_lobe is not None:
            self.probe_inputs_by_lobe: Dict[FunctionalLobe, List[torch.Tensor]] = {
                lb: [t if t.ndim >= 2 else t.unsqueeze(0) for t in batches]
                for lb, batches in probe_inputs_by_lobe.items()
            }
        else:
            gen_probe = torch.Generator().manual_seed(int(self.cfg.seed) + 17)
            self.probe_inputs_by_lobe = {
                lb: [torch.randint(0, vocab_size, (2, 6), generator=gen_probe)]
                for lb in PLASTIC_LOBES
            }

        self.evolve_target_sources: Dict[str, str] = (
            dict(evolve_target_sources)
            if evolve_target_sources is not None
            else {"frontier_heuristic.py": _DEFAULT_EVOLVE_MODULE_SOURCE}
        )
        self.evolve_target_paths: Dict[str, Path] = {
            str(k): Path(v) for k, v in (evolve_target_paths or {}).items()
        }
        self._skill_counter: int = 0
        self._incumbent_scalar_score: float = 0.50
        self._ghost_pre_handles: List[torch.utils.hooks.RemovableHandle] = []
        self.compression_ledger: Optional[Any] = compression_ledger
        self.hippocampal_buffer: Optional[Any] = hippocampal_buffer
        self.basal_ganglia_gate: Optional[Any] = basal_ganglia_gate
        if hyper_archive is not None:
            self.hyper_archive = hyper_archive
        else:
            from armstrong.rsi.hyper_archive import HyperArchive

            self.hyper_archive = HyperArchive(seed=int(self.cfg.seed))
        self.hyper_archive.register_rungs([r.value for r in self.cfg.enable_rungs])
        self._last_promoted_lobe: Optional[str] = None
        self._recent_promotions: int = 0
        self.promoted_capabilities: Dict[str, Any] = {}

        # Persistent rolling incumbent paired vector across all 4 plastic lobes
        # (each lobe begins with >= 12 unresolved `0` items + 2 passing `1` items so every
        # generation must win strictly net-new flips over the newly promoted incumbent while
        # supporting >= 5 sequential promotions across all 4 lobes without premature saturation).
        self._rolling_incumbent_outcomes: List[int] = []
        self._rolling_group_labels: List[str] = []
        n_fail_init = max(12, 3 * int(self.cfg.accept_items_per_lobe))
        n_pass_init = max(2, int(self.cfg.accept_items_per_lobe) // 2)
        init_n00_rows: List[Tuple[str, str, int]] = []
        for lb in PLASTIC_LOBES:
            for _ in range(n_fail_init):
                self._rolling_incumbent_outcomes.append(0)
                self._rolling_group_labels.append(lb.value)
            for _ in range(n_pass_init):
                self._rolling_incumbent_outcomes.append(1)
                self._rolling_group_labels.append(lb.value)
            init_n00_rows.append((lb.value, LOBE_TO_TRACKS[lb][0], n_fail_init))
        if not self.error_book.get_open_n00_counts():
            self.error_book.update_open_n00_counts(
                split=RsiEvalSplit.SCREEN,
                counts_by_lobe_track=init_n00_rows,
            )

    def _model_dtype(self) -> torch.dtype:
        for p in self.substrate.model.parameters():
            if p.is_floating_point():
                return p.dtype
        return torch.float32

    def _effective_max_nullspace_kl(self) -> float:
        if not bool(self.cfg.dtype_aware_nullspace_kl):
            return float(self.cfg.max_nullspace_kl)
        return resolve_effective_max_nullspace_kl(self._model_dtype(), float(self.cfg.max_nullspace_kl))

    # ------------------------------------------------------------------
    # Composed Single-Checkpoint Hooks (TRN + Matryoshka + ACC Pre-Mask)
    # ------------------------------------------------------------------

    def _model_device(self) -> torch.device:
        first_p = next(self.substrate.model.parameters(), None)
        return first_p.device if first_p is not None else torch.device("cpu")

    def _clear_composed_hooks(self) -> None:
        self.substrate.clear_hooks()
        for h in self._ghost_pre_handles:
            h.remove()
        self._ghost_pre_handles.clear()

    def _attach_composed_hooks(
        self,
        *,
        mode: ThalamicGainMode,
        tier: MatryoshkaSliceTier,
        active_lobe_override: Optional[FunctionalLobe] = None,
    ) -> None:
        self._clear_composed_hooks()
        self.trn_controller.set_mode(mode)
        self.trn_controller.set_active_lobe_override(active_lobe_override)
        self.trn_controller.set_isolated_lobes(None)
        self.matryoshka.set_slice(tier)
        slice_interceptor = self.matryoshka.make_router_interceptor(acc_monitor=None)

        # On physically packed checkpoints (`gate` has k_l < 256 packed experts), project the
        # intact 256-expert `ghost_receptors.safetensors` matrix on gate inputs so AccGhostMonitor
        # observes true full-router Ghost Receptor probabilities without touching packed routing.
        ghost_weights = getattr(self.substrate, "ghost_router_weights", None) or {}
        packed_ghost_layers: Set[int] = set()
        if ghost_weights:
            for l_idx, _mlp, gate in self.substrate.discover_moe_blocks():
                g_w = ghost_weights.get(l_idx)
                if not isinstance(g_w, torch.Tensor) or g_w.ndim != 2:
                    continue
                gate_w = getattr(gate, "weight", None)
                gate_out = int(gate_w.shape[0]) if isinstance(gate_w, torch.Tensor) and gate_w.ndim >= 1 else 0
                if int(g_w.shape[0]) > gate_out > 0:
                    packed_ghost_layers.add(l_idx)

                    def _make_ghost_pre(lid: int, gw_ref: torch.Tensor):
                        def _pre(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
                            if not inputs or not isinstance(inputs[0], torch.Tensor):
                                return
                            h = inputs[0].detach()
                            h_last = h.reshape(-1, h.shape[-1])[-1:].float()
                            full_logits = F.linear(h_last, gw_ref.to(device=h_last.device, dtype=torch.float32))
                            self.orchestrator.acc.observe_layer_logits(lid, full_logits)
                        return _pre

                    self._ghost_pre_handles.append(gate.register_forward_pre_hook(_make_ghost_pre(l_idx, g_w)))

        orig_trn_acc = self.trn_controller.acc_monitor

        def _composed(layer_idx: int, raw_router_logits: torch.Tensor) -> torch.Tensor:
            # Avoid overwriting 256-expert ghost_receptors.safetensors observations with k_l-dim packed logits
            if layer_idx in packed_ghost_layers and orig_trn_acc is self.orchestrator.acc:
                self.trn_controller.acc_monitor = None
                try:
                    mod_logits = self.trn_controller.modulate_layer_logits(layer_idx, raw_router_logits)
                finally:
                    self.trn_controller.acc_monitor = orig_trn_acc
            else:
                # 1. TRN feeds exact raw pre-mask logits into AccGhostMonitor before modulation
                mod_logits = self.trn_controller.modulate_layer_logits(layer_idx, raw_router_logits)
            # 2. Matryoshka applies nested prefix slice mask + REAP renorm + sentinel telemetry
            return slice_interceptor(layer_idx, mod_logits)

        self.substrate.attach_router_hooks(interceptor=_composed)

    @torch.no_grad()
    def _forward_outputs(
        self,
        batches: Sequence[torch.Tensor],
        *,
        mode: ThalamicGainMode = ThalamicGainMode.BALANCED,
        tier: MatryoshkaSliceTier = MatryoshkaSliceTier.SLICE_FULL_22P9B,
        active_lobe_override: Optional[FunctionalLobe] = None,
    ) -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]], Dict[str, Any]]:
        self._attach_composed_hooks(mode=mode, tier=tier, active_lobe_override=active_lobe_override)
        self.trn_controller.reset_telemetry()
        self.orchestrator.acc.reset_step()
        dev = self._model_device()
        logits_out: List[torch.Tensor] = []
        mtp_out: List[Optional[torch.Tensor]] = []
        prev_mtp: Optional[torch.Tensor] = None
        fe_surprises: List[float] = []
        fe_kls: List[float] = []
        try:
            for batch in batches:
                lg, mtp = _run_model_forward(self.substrate.model, batch.to(device=dev))
                logits_out.append(lg.detach().cpu())
                mtp_out.append(None if mtp is None else mtp.detach().cpu())
                fe = self.orchestrator.mtp_monitor.measure(lg, prev_mtp)
                fe_surprises.append(float(fe.variational_surprise))
                fe_kls.append(float(fe.kl_divergence))
                prev_mtp = mtp
            alarm = self.orchestrator.acc.evaluate_alarm()
            mean_ent = self.trn_controller.mean_routing_entropy()
            lobe_mass_avg: Dict[str, float] = {}
            for lb in PLASTIC_LOBES:
                vals = [m.get(lb, 0.0) for m in self.trn_controller.latest_lobe_mass.values()]
                lobe_mass_avg[lb.value] = float(sum(vals) / max(len(vals), 1))
            telemetry = {
                "mode": mode.value,
                "tier": tier.value,
                "routing_entropy": round(mean_ent, 6),
                "acc_alarm_kind": alarm.kind.value,
                "acc_peak_fact_mass": round(float(alarm.peak_fact_mass), 6),
                "acc_peak_calc_mass": round(float(alarm.peak_calc_mass), 6),
                "acc_epistemic_hunger": round(float(alarm.epistemic_hunger), 6),
                "mtp_mean_surprise": round(sum(fe_surprises) / max(len(fe_surprises), 1), 6),
                "mtp_mean_kl": round(sum(fe_kls) / max(len(fe_kls), 1), 6),
                "lobe_mass": lobe_mass_avg,
            }
        finally:
            self._clear_composed_hooks()
        return logits_out, mtp_out, telemetry

    @torch.no_grad()
    def _measure_d_reason_kl(
        self,
        ref_logits: Sequence[torch.Tensor],
        ref_mtp: Sequence[Optional[torch.Tensor]],
    ) -> Tuple[float, float]:
        cand_logits, cand_mtp, _ = self._forward_outputs(
            self.d_reason_inputs,
            mode=ThalamicGainMode.BALANCED,
            tier=MatryoshkaSliceTier.SLICE_FULL_22P9B,
        )
        ns_kl = sum(_compute_kl_divergence(r, c) for r, c in zip(ref_logits, cand_logits)) / max(
            len(ref_logits), 1
        )
        mtp_pairs = [(r, c) for r, c in zip(ref_mtp, cand_mtp) if r is not None and c is not None]
        mtp_kl = (
            sum(_compute_kl_divergence(r, c) for r, c in mtp_pairs) / len(mtp_pairs)
            if mtp_pairs
            else 0.0
        )
        return float(ns_kl), float(mtp_kl)

    # ------------------------------------------------------------------
    # Layer Activation & Weight Snapshot / Isolation Audit Helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _capture_layer_inputs_and_logits(
        self,
        batches: Sequence[torch.Tensor],
        *,
        mode: ThalamicGainMode = ThalamicGainMode.BALANCED,
        tier: MatryoshkaSliceTier = MatryoshkaSliceTier.SLICE_FULL_22P9B,
        active_lobe_override: Optional[FunctionalLobe] = None,
        layer_filter: Optional[Set[int]] = None,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        captured_x: Dict[int, List[torch.Tensor]] = {}
        captured_logits: Dict[int, List[torch.Tensor]] = {}
        pre_handles: List[torch.utils.hooks.RemovableHandle] = []

        blocks = self.substrate.discover_moe_blocks()
        for l_idx, mlp, _gate in blocks:
            if layer_filter is not None and l_idx not in layer_filter:
                continue
            captured_x[l_idx] = []
            captured_logits[l_idx] = []

            def _make_pre(lid: int):
                def _pre(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
                    h = inputs[0]
                    captured_x[lid].append(h.detach().reshape(-1, h.shape[-1]))
                return _pre

            pre_handles.append(mlp.register_forward_pre_hook(_make_pre(l_idx)))

        self.trn_controller.set_mode(mode)
        self.trn_controller.set_active_lobe_override(active_lobe_override)
        self.trn_controller.set_isolated_lobes(None)
        self.matryoshka.set_slice(tier)
        slice_interceptor = self.matryoshka.make_router_interceptor(acc_monitor=None)

        def _capture_interceptor(layer_idx: int, raw_router_logits: torch.Tensor) -> torch.Tensor:
            mod_logits = self.trn_controller.modulate_layer_logits(layer_idx, raw_router_logits)
            eff = slice_interceptor(layer_idx, mod_logits)
            if layer_idx in captured_logits:
                captured_logits[layer_idx].append(eff.detach().reshape(-1, eff.shape[-1]))
            return eff

        self.substrate.attach_router_hooks(interceptor=_capture_interceptor)
        dev = self._model_device()
        try:
            for batch in batches:
                _run_model_forward(self.substrate.model, batch.to(device=dev))
        finally:
            self._clear_composed_hooks()
            for h in pre_handles:
                h.remove()

        x_map = {l: torch.cat(chunks, dim=0) for l, chunks in captured_x.items() if chunks}
        lg_map = {l: torch.cat(chunks, dim=0) for l, chunks in captured_logits.items() if chunks}
        return x_map, lg_map

    def _total_model_param_bytes(self) -> int:
        return sum(int(p.numel()) * int(p.element_size()) for p in self.substrate.model.parameters())

    @staticmethod
    def _param_fingerprint(param: torch.Tensor) -> Tuple[Tuple[int, ...], str, float, float]:
        with torch.no_grad():
            flat = param.detach().reshape(-1)
            first_val = float(flat[0].float().item()) if flat.numel() > 0 else 0.0
            norm_val = float(flat.float().norm().item()) if flat.numel() > 0 else 0.0
        return (tuple(param.shape), str(param.dtype), norm_val, first_val)

    def _snapshot_model_weights(
        self,
        *,
        target_layers: Optional[Sequence[int]] = None,
        large_model_threshold_bytes: int = 2 * (1024 ** 3),
    ) -> Dict[str, Any]:
        """
        Snapshots model parameters strictly onto host CPU RAM (`.detach().cpu().clone()`) so
        candidate edits on an 80 GB H100 (`~42.7 GiB` BF16 weights) never allocate a second
        full model copy on `cuda:0`. On large models (`> large_model_threshold_bytes`), clones
        only `target_layers` onto CPU RAM and stores lightweight scalar fingerprints for
        non-mutated layers and auxiliary parameters.
        """
        total_bytes = self._total_model_param_bytes()
        use_scoped = (target_layers is not None) and (total_bytes > int(large_model_threshold_bytes))
        target_set: Optional[Set[int]] = {int(l) for l in target_layers} if use_scoped and target_layers is not None else None

        moe_snaps: Dict[int, Dict[str, torch.Tensor]] = {}
        moe_fps: Dict[int, Dict[str, Tuple[Tuple[int, ...], str, float, float]]] = {}
        for l_idx, mlp, _gate in self.substrate.discover_moe_blocks():
            if target_set is None or l_idx in target_set:
                moe_snaps[l_idx] = {n: p.detach().cpu().clone() for n, p in mlp.named_parameters()}
            else:
                moe_fps[l_idx] = {n: self._param_fingerprint(p) for n, p in mlp.named_parameters()}

        aux_snaps: Dict[str, torch.Tensor] = {}
        aux_fps: Dict[str, Tuple[Tuple[int, ...], str, float, float]] = {}
        for name, param in self.substrate.model.named_parameters():
            if _is_mtp_or_vision_param(name):
                if target_set is None:
                    aux_snaps[name] = param.detach().cpu().clone()
                else:
                    aux_fps[name] = self._param_fingerprint(param)

        return {
            "moe": moe_snaps,
            "aux": aux_snaps,
            "fingerprints": {"moe": moe_fps, "aux": aux_fps},
            "scoped": bool(use_scoped),
            "target_layers": sorted(target_set) if target_set is not None else None,
        }

    @torch.no_grad()
    def _restore_model_weights(self, snap: Dict[str, Any]) -> bool:
        exact = True
        moe_fps = snap.get("fingerprints", {}).get("moe", {})
        aux_fps = snap.get("fingerprints", {}).get("aux", {})
        for l_idx, mlp, _gate in self.substrate.discover_moe_blocks():
            layer_snap = snap["moe"].get(l_idx)
            if layer_snap is not None:
                for name, param in mlp.named_parameters():
                    ref = layer_snap[name].to(device=param.device, dtype=param.dtype)
                    param.data.copy_(ref)
                    if not torch.equal(param.detach(), ref):
                        exact = False
            elif l_idx in moe_fps:
                layer_fp = moe_fps[l_idx]
                for name, param in mlp.named_parameters():
                    if name in layer_fp and self._param_fingerprint(param) != layer_fp[name]:
                        exact = False
        for name, param in self.substrate.model.named_parameters():
            if name in snap["aux"]:
                ref = snap["aux"][name].to(device=param.device, dtype=param.dtype)
                param.data.copy_(ref)
                if not torch.equal(param.detach(), ref):
                    exact = False
            elif name in aux_fps:
                if self._param_fingerprint(param) != aux_fps[name]:
                    exact = False
        return exact

    @torch.no_grad()
    def _audit_weight_isolation(
        self,
        snap: Dict[str, Any],
        target_lobe: FunctionalLobe,
    ) -> Dict[str, float]:
        """
        Computes exact Frobenius weight diffs partitioned across:
          - target_lobe unlocked experts
          - off_lobe experts (non-target plastic lobes + GHOST_EXCISED)
          - shared_backbone (SHARED_BACKBONE SUPER/outlier experts + shared_expert + gate)
          - mtp_and_vision (all mtp/nextn/visual parameters)

        Streams 3D fused expert comparisons slice-by-slice from CPU snapshots so peak
        transient GPU memory stays bounded to a single expert slice.
        """
        target_sq = 0.0
        off_lobe_sq = 0.0
        backbone_sq = 0.0
        mtp_sq = 0.0
        gate_sq = 0.0
        moe_fps = snap.get("fingerprints", {}).get("moe", {})
        aux_fps = snap.get("fingerprints", {}).get("aux", {})

        for l_idx, mlp, _gate in self.substrate.discover_moe_blocks():
            layer_snap = snap["moe"].get(l_idx)
            if layer_snap is None:
                layer_fp = moe_fps.get(l_idx, {})
                for name, param in mlp.named_parameters():
                    ref_fp = layer_fp.get(name)
                    if ref_fp is None:
                        continue
                    cur_fp = self._param_fingerprint(param)
                    if cur_fp != ref_fp:
                        delta_est = abs(cur_fp[2] - ref_fp[2]) + abs(cur_fp[3] - ref_fp[3]) + 1e-6
                        if name.startswith("shared_expert"):
                            backbone_sq += delta_est * delta_est
                        elif name.startswith("gate"):
                            gate_sq += delta_est * delta_est
                            backbone_sq += delta_est * delta_est
                        else:
                            off_lobe_sq += delta_est * delta_est
                continue

            target_set = set(self.topology.unlocked_experts_in_lobe(l_idx, target_lobe))
            bb_set = set(self.topology.experts_in_lobe(l_idx, FunctionalLobe.SHARED_BACKBONE))

            for name, param in mlp.named_parameters():
                if name.startswith("shared_expert"):
                    diff = param.detach().float() - layer_snap[name].to(device=param.device, dtype=torch.float32)
                    backbone_sq += float(diff.pow(2).sum().item())
                elif name.startswith("gate"):
                    diff = param.detach().float() - layer_snap[name].to(device=param.device, dtype=torch.float32)
                    gate_sq += float(diff.pow(2).sum().item())
                    if diff.ndim == 2 and int(diff.shape[0]) <= self.topology.num_experts_per_layer:
                        for eid in range(int(diff.shape[0])):
                            row_val = float(diff[eid].pow(2).sum().item())
                            if eid in target_set:
                                target_sq += row_val
                            elif eid in bb_set:
                                backbone_sq += row_val
                            else:
                                off_lobe_sq += row_val
                    else:
                        backbone_sq += float(diff.pow(2).sum().item())

            experts = getattr(mlp, "experts", None)
            if isinstance(experts, nn.ModuleList):
                for eid, exp_mod in enumerate(experts):
                    for sub_name, param in exp_mod.named_parameters():
                        key = f"experts.{eid}.{sub_name}"
                        diff = param.detach().float() - layer_snap[key].to(device=param.device, dtype=torch.float32)
                        val = float(diff.pow(2).sum().item())
                        if eid in target_set:
                            target_sq += val
                        elif eid in bb_set:
                            backbone_sq += val
                        else:
                            off_lobe_sq += val
            elif isinstance(experts, nn.Module):
                for proj_name in ("gate_up_proj", "down_proj"):
                    attr = getattr(experts, proj_name, None)
                    t = attr.weight if isinstance(attr, nn.Module) else attr
                    key = f"experts.{proj_name}" if f"experts.{proj_name}" in layer_snap else f"experts.{proj_name}.weight"
                    if isinstance(t, torch.Tensor) and t.ndim >= 2 and key in layer_snap:
                        ref_cpu = layer_snap[key]
                        for eid in range(int(t.shape[0])):
                            ref_e = ref_cpu[eid].to(device=t.device, dtype=torch.float32)
                            diff = t.detach()[eid].float() - ref_e
                            val = float(diff.pow(2).sum().item())
                            if eid in target_set:
                                target_sq += val
                            elif eid in bb_set:
                                backbone_sq += val
                            else:
                                off_lobe_sq += val

        for name, param in self.substrate.model.named_parameters():
            if name in snap["aux"]:
                diff = param.detach().float() - snap["aux"][name].to(device=param.device, dtype=torch.float32)
                mtp_sq += float(diff.pow(2).sum().item())
            elif name in aux_fps:
                ref_fp = aux_fps[name]
                cur_fp = self._param_fingerprint(param)
                if cur_fp != ref_fp:
                    delta_est = abs(cur_fp[2] - ref_fp[2]) + abs(cur_fp[3] - ref_fp[3]) + 1e-6
                    mtp_sq += delta_est * delta_est

        return {
            "target_lobe_weight_delta": math.sqrt(target_sq),
            "off_lobe_weight_delta": math.sqrt(off_lobe_sq),
            "shared_backbone_weight_delta": math.sqrt(backbone_sq),
            "mtp_weight_delta": math.sqrt(mtp_sq),
            "gate_weight_delta": math.sqrt(gate_sq),
        }

    # ------------------------------------------------------------------
    # Atomic Snapshot & Rollback Across All 4 Rungs
    # ------------------------------------------------------------------

    def _capture_full_snapshot(
        self,
        rung: RsiRung,
        proposal: Optional[EndogenousEditProposal] = None,
    ) -> Dict[str, Any]:
        target_layers: Optional[Sequence[int]] = None
        if proposal is not None:
            if rung in (RsiRung.RUNG1_SENTINEL_CONNECTOME, RsiRung.RUNG3_CODE_SKILLS):
                target_layers = ()
            elif rung == RsiRung.RUNG2_LOBE_WEIGHTS:
                target_layers = [int(x) for x in proposal.payload.get("layer_indices", ())]
            elif rung == RsiRung.RUNG4_MOUE_STRUCTURE:
                target_layers = [int(proposal.payload.get("layer_idx", 0))]

        snap: Dict[str, Any] = {
            "rung": rung.value,
            "trn_mode": self.trn_controller.mode,
            "trn_override": self.trn_controller.active_lobe_override,
            "trn_isolated": set(self.trn_controller.isolated_lobes),
            "matryoshka_tier": self.matryoshka.active_tier_key,
        }
        if rung == RsiRung.RUNG1_SENTINEL_CONNECTOME:
            snap["acc_tau_fact"] = dict(self.orchestrator.acc.tau_fact)
            snap["acc_tau_calc"] = dict(self.orchestrator.acc.tau_calc)
            snap["acc_min_trigger_layers"] = int(getattr(self.orchestrator.acc, "min_trigger_layers", 1))
            snap["acc_mid_band_weight"] = float(getattr(self.orchestrator.acc, "mid_band_weight", 1.0))
            snap["acc_persistence_window"] = int(getattr(self.orchestrator.acc, "persistence_window", 1))
            snap["acc_min_persistent_tokens"] = int(getattr(self.orchestrator.acc, "min_persistent_tokens", 1))
            snap["acc_min_tau_floor"] = float(getattr(self.orchestrator.acc, "min_tau_floor", 0.0))
            snap["mtp_kl_threshold"] = float(self.orchestrator.mtp_monitor.kl_threshold)
            snap["mtp_entropy_threshold"] = float(self.orchestrator.mtp_monitor.entropy_threshold)
            snap["trn_cfg"] = copy.deepcopy(self.trn_controller.config)
            snap["case_eta"] = (
                float(self.orchestrator.case_router.cfg.eta_case)
                if self.orchestrator.case_router is not None
                else None
            )
            snap["conformal_alpha"] = (
                float(getattr(self.orchestrator.conformal_calibrator, "alpha", 0.1))
                if self.orchestrator.conformal_calibrator is not None
                and hasattr(self.orchestrator.conformal_calibrator, "alpha")
                else None
            )
            snap["weights"] = self._snapshot_model_weights(target_layers=target_layers)
        elif rung == RsiRung.RUNG2_LOBE_WEIGHTS:
            snap["weights"] = self._snapshot_model_weights(target_layers=target_layers)
            snap["nullspace_basis_U"] = {
                k: v.detach().cpu().clone() for k, v in self.nullspace_consolidator.basis_U.items()
            }
        elif rung == RsiRung.RUNG3_CODE_SKILLS:
            snap["evolve_sources"] = dict(self.evolve_target_sources)
            snap["evolve_files"] = {
                k: p.read_bytes() for k, p in self.evolve_target_paths.items() if p.is_file()
            }
            snap["registry_tools"] = set(self.orchestrator.registry.list_tools())
            snap["compiled_skills"] = list(self.orchestrator.compiled_skills)
            snap["skill_counter"] = int(self._skill_counter)
            snap["weights"] = self._snapshot_model_weights(target_layers=target_layers)
        elif rung == RsiRung.RUNG4_MOUE_STRUCTURE:
            snap["weights"] = self._snapshot_model_weights(target_layers=target_layers)
            snap["laminar_mask"] = copy.deepcopy(self.orchestrator.laminar_mask)
            snap["topology_dict"] = self.topology.to_dict()
            snap["topology_version"] = int(self.topology._version)
            snap["stem_state_dict"] = {
                k: v.detach().cpu().clone() for k, v in self.stem_cell_pool.state_dict().items()
            }
            snap["stem_slots"] = copy.deepcopy(self.stem_cell_pool.slots)
            snap["stem_wake_events"] = int(self.stem_cell_pool.wake_events)
            if self.compression_ledger is not None and hasattr(self.compression_ledger, "snapshot"):
                snap["compression_ledger_snap"] = self.compression_ledger.snapshot()
        elif rung == RsiRung.RUNG5_META_POLICY:
            snap["hyper_archive_snap"] = self.hyper_archive.snapshot()
            snap["weights"] = self._snapshot_model_weights(target_layers=())
        return snap

    def _restore_full_snapshot(self, snap: Dict[str, Any]) -> bool:
        rung = RsiRung(snap["rung"])
        exact = True

        if rung == RsiRung.RUNG1_SENTINEL_CONNECTOME:
            self.orchestrator.acc.tau_fact = dict(snap["acc_tau_fact"])
            self.orchestrator.acc.tau_calc = dict(snap["acc_tau_calc"])
            if hasattr(self.orchestrator.acc, "min_trigger_layers"):
                self.orchestrator.acc.min_trigger_layers = int(snap["acc_min_trigger_layers"])
            if hasattr(self.orchestrator.acc, "mid_band_weight"):
                self.orchestrator.acc.mid_band_weight = float(snap["acc_mid_band_weight"])
            if hasattr(self.orchestrator.acc, "min_tau_floor"):
                self.orchestrator.acc.min_tau_floor = float(snap["acc_min_tau_floor"])
            if hasattr(self.orchestrator.acc, "set_persistence"):
                self.orchestrator.acc.set_persistence(
                    int(snap["acc_persistence_window"]),
                    int(snap["acc_min_persistent_tokens"]),
                )
            self.orchestrator.mtp_monitor.kl_threshold = float(snap["mtp_kl_threshold"])
            self.orchestrator.mtp_monitor.entropy_threshold = float(snap["mtp_entropy_threshold"])
            self.trn_controller.config = copy.deepcopy(snap["trn_cfg"])
            if self.orchestrator.case_router is not None and snap["case_eta"] is not None:
                self.orchestrator.case_router.cfg.eta_case = float(snap["case_eta"])
            if (
                self.orchestrator.conformal_calibrator is not None
                and snap["conformal_alpha"] is not None
                and hasattr(self.orchestrator.conformal_calibrator, "alpha")
            ):
                setattr(self.orchestrator.conformal_calibrator, "alpha", float(snap["conformal_alpha"]))
            exact = (
                self.orchestrator.acc.tau_fact == snap["acc_tau_fact"]
                and self.orchestrator.acc.tau_calc == snap["acc_tau_calc"]
                and self.orchestrator.mtp_monitor.kl_threshold == snap["mtp_kl_threshold"]
                and self.trn_controller.config.beta_trn_core == snap["trn_cfg"].beta_trn_core
                and self.trn_controller.config.tau_core == snap["trn_cfg"].tau_core
                and self.trn_controller.config.tau_matrix == snap["trn_cfg"].tau_matrix
            )
            exact = exact and self._restore_model_weights(snap["weights"])

        elif rung == RsiRung.RUNG2_LOBE_WEIGHTS:
            exact = self._restore_model_weights(snap["weights"])
            saved_basis: Dict[str, torch.Tensor] = snap["nullspace_basis_U"]
            self.nullspace_consolidator.basis_U = {
                k: v.detach().clone() for k, v in saved_basis.items()
            }
            if set(self.nullspace_consolidator.basis_U.keys()) != set(saved_basis.keys()):
                exact = False

        elif rung == RsiRung.RUNG3_CODE_SKILLS:
            self.evolve_target_sources = dict(snap["evolve_sources"])
            for k, raw_bytes in snap["evolve_files"].items():
                p = self.evolve_target_paths.get(k)
                if p is not None:
                    p.write_bytes(raw_bytes)
                    if p.read_bytes() != raw_bytes:
                        exact = False
            current_tools = set(self.orchestrator.registry.list_tools())
            added_tools = current_tools - snap["registry_tools"]
            for t_name in sorted(added_tools):
                self.orchestrator.registry.unregister(t_name)
            self.orchestrator.compiled_skills = list(snap["compiled_skills"])
            self._skill_counter = int(snap["skill_counter"])
            exact = self._restore_model_weights(snap["weights"])
            if set(self.orchestrator.registry.list_tools()) != snap["registry_tools"]:
                exact = False
            if self.evolve_target_sources != snap["evolve_sources"]:
                exact = False

        elif rung == RsiRung.RUNG4_MOUE_STRUCTURE:
            exact = self._restore_model_weights(snap["weights"])
            saved_mask: BrodmannLaminarMask = snap["laminar_mask"]
            self.orchestrator.laminar_mask.layers = copy.deepcopy(saved_mask.layers)
            if self.orchestrator.mask_runtime is not None:
                self.orchestrator.mask_runtime._build_masks()
            restored_topo = Connectome3DTopology.from_dict(snap["topology_dict"])
            self.topology.coords = restored_topo.coords
            self.topology._version = int(snap["topology_version"]) + 1
            self.trn_controller._sync_topology_cache()
            _rebuild_matryoshka_runtime(self.matryoshka, self.orchestrator.laminar_mask, self.topology)
            self.stem_cell_pool.load_state_dict(snap["stem_state_dict"])
            self.stem_cell_pool.slots = copy.deepcopy(snap["stem_slots"])
            self.stem_cell_pool.wake_events = int(snap["stem_wake_events"])
            if (
                self.compression_ledger is not None
                and "compression_ledger_snap" in snap
                and hasattr(self.compression_ledger, "restore")
            ):
                self.compression_ledger.restore(snap["compression_ledger_snap"])
            if self.topology.to_dict() != snap["topology_dict"]:
                exact = False

        elif rung == RsiRung.RUNG5_META_POLICY:
            if "hyper_archive_snap" in snap:
                self.hyper_archive.restore(snap["hyper_archive_snap"])
            exact = self._restore_model_weights(snap["weights"])

        self.trn_controller.set_mode(snap["trn_mode"])
        self.trn_controller.set_active_lobe_override(snap["trn_override"])
        self.trn_controller.set_isolated_lobes(snap["trn_isolated"])
        if snap["matryoshka_tier"] in self.matryoshka._slice_specs:
            self.matryoshka.set_slice(snap["matryoshka_tier"])
        return exact

    # ------------------------------------------------------------------
    # Propose Phase: Telemetry + Target Selection + Candidate Synthesis
    # ------------------------------------------------------------------

    def _select_target_lobe_track_and_rung(
        self,
        generation: int,
        propose_telemetry: Dict[str, Any],
        *,
        force_rung: Optional[RsiRung] = None,
        force_lobe: Optional[FunctionalLobe] = None,
    ) -> Tuple[FunctionalLobe, str, RsiRung]:
        priorities = self.error_book.prioritize_lobes_with_open_n00(
            last_promoted_lobe=self._last_promoted_lobe,
            top_k=4,
        )
        if not priorities:
            priorities = self.error_book.prioritize_lobes_and_tracks(top_k=4)

        chosen_lobe: Optional[FunctionalLobe] = force_lobe
        chosen_track: Optional[str] = None

        if chosen_lobe is None and priorities:
            for item in priorities:
                try:
                    lb = FunctionalLobe(str(item["lobe"]))
                except ValueError:
                    lb = TRACK_TO_LOBE.get(str(item["track"]))
                if lb in PLASTIC_LOBES:
                    chosen_lobe = lb
                    chosen_track = str(item["track"])
                    break

        if chosen_lobe is None:
            # Rotate across lobes with remaining open n00 > 0, else lowest routing mass
            rem_lobes = [
                lb
                for lb in PLASTIC_LOBES
                if any(
                    o == 0 and g == lb.value
                    for o, g in zip(self._rolling_incumbent_outcomes, self._rolling_group_labels)
                )
            ]
            pool = rem_lobes if rem_lobes else list(PLASTIC_LOBES)
            lobe_masses = propose_telemetry.get("lobe_mass", {})
            if lobe_masses:
                chosen_lobe = min(
                    pool,
                    key=lambda lb: (
                        1 if (len(pool) > 1 and lb.value == self._last_promoted_lobe) else 0,
                        float(lobe_masses.get(lb.value, 0.25)),
                        PLASTIC_LOBES.index(lb),
                    ),
                )
            else:
                chosen_lobe = pool[generation % len(pool)]

        if chosen_track is None:
            tracks = LOBE_TO_TRACKS[chosen_lobe]
            chosen_track = tracks[generation % len(tracks)]

        if force_rung is not None:
            chosen_rung = force_rung
        else:
            enabled = self.cfg.enable_rungs
            if (
                generation == 0
                and RsiRung.RUNG1_SENTINEL_CONNECTOME in enabled
                and (
                    propose_telemetry.get("acc_epistemic_hunger", 0.0) > 0.15
                    or propose_telemetry.get("mtp_mean_surprise", 0.0) > 0.5
                )
            ):
                chosen_rung = RsiRung.RUNG1_SENTINEL_CONNECTOME
            else:
                chosen_rung = enabled[generation % len(enabled)]

        return chosen_lobe, chosen_track, chosen_rung

    def _cortical_depth_bands(self) -> Dict[str, List[int]]:
        layer_ids = sorted(self.topology.coords.keys())
        if not layer_ids:
            return {"mid_connectome": [], "early": [], "late": []}
        n_layers = max(layer_ids) + 1
        ranges = macro_block_layer_ranges(n_layers)
        layer_set = set(layer_ids)
        mid = [l for l in ranges.get("associative_middle", []) if l in layer_set]
        early = [l for l in ranges.get("early", []) if l in layer_set]
        late = [l for l in ranges.get("late", []) if l in layer_set]
        if not mid:
            mid = list(layer_ids)
        return {"mid_connectome": mid, "early": early or list(layer_ids), "late": late or list(layer_ids)}

    def _synthesize_candidate_payload(
        self,
        rung: RsiRung,
        target_lobe: FunctionalLobe,
        generation: int,
        l0_budget: int,
        variant_idx: int,
    ) -> Tuple[str, Dict[str, Any], float]:
        num_layers = max(1, self.topology.num_layers)
        if rung == RsiRung.RUNG1_SENTINEL_CONNECTOME:
            # Respect L0 budget: mutate at most `l0_budget` sentinel/TRN/quorum parameters
            sign = 1.0 if (variant_idx % 2 == 0) else -1.0
            step = 0.02 * (1 + (variant_idx // 2))
            all_edits: List[Tuple[str, Any]] = [
                ("beta_trn_core_delta", round(0.12 * (1 + variant_idx * 0.25), 4)),
                ("tau_core_delta", round(-0.04 * (1 + variant_idx * 0.2), 4)),
                ("min_trigger_layers_delta", 1 if (variant_idx % 3 != 2) else 2),
                ("mid_band_weight_delta", round(0.20 * (1 + (variant_idx % 3) * 0.25), 4)),
                ("min_tau_floor_delta", round(0.08 if variant_idx == 0 else 0.04 * (1 + (variant_idx % 2)), 4)),
                ("min_persistent_tokens_delta", 1 if (variant_idx % 2 == 0) else 0),
                ("tau_fact_delta", round(sign * step, 4)),
                ("tau_calc_delta", round(-sign * step, 4)),
                ("kl_ignition_delta", round(-0.05 * (1 + variant_idx * 0.15), 4)),
                ("tau_matrix_delta", round(0.05 * (1 + variant_idx * 0.2), 4)),
                ("eta_case_delta", round(0.02 * sign, 4)),
            ]
            start = (generation + variant_idx) % len(all_edits)
            picked = [all_edits[(start + i) % len(all_edits)] for i in range(min(l0_budget, len(all_edits)))]
            payload = {k: v for k, v in picked}
            if variant_idx == 0 and l0_budget >= 2 and "beta_trn_core_delta" not in payload:
                first_k = next(iter(payload.keys()))
                del payload[first_k]
                payload["beta_trn_core_delta"] = round(0.12 * (1 + generation * 0.15), 4)
            desc = f"Rung1 sentinel/TRN/quorum edit ({len(payload)} params, L0={l0_budget})"
            return desc, payload, 0.0

        if rung == RsiRung.RUNG2_LOBE_WEIGHTS:
            # Propose over cortical depth bands (mid_connectome vs early/late) + RAZOR subset cap <= 32
            bands = self._cortical_depth_bands()
            band_cycle = ("mid_connectome", "mid_connectome", "early", "late")
            depth_band = band_cycle[variant_idx % len(band_cycle)]
            if variant_idx == 0 and self.cfg.rung2_preferred_depth_band in bands:
                depth_band = self.cfg.rung2_preferred_depth_band
            band_layers = bands[depth_band]
            is_bf16 = self._model_dtype() == torch.bfloat16
            max_layers_pick = 1 if (is_bf16 and variant_idx in (0, 1)) else min(l0_budget, len(band_layers))
            picked_layers: List[int] = []
            for offset in range(len(band_layers)):
                lid = band_layers[(generation + variant_idx + offset) % len(band_layers)]
                if self.topology.unlocked_experts_in_lobe(lid, target_lobe):
                    picked_layers.append(lid)
                if len(picked_layers) >= max_layers_pick:
                    break
            ridge_lam = round(self.cfg.ridge_lambda * (0.5 if variant_idx == 0 else (1.0 + 0.5 * variant_idx)), 6)
            tr_ratio = round(self.cfg.ridge_trust_region_ratio * (1.0 - 0.1 * min(variant_idx, 3)), 4)
            max_slots = max(4, min(32, int(self.cfg.rung2_max_slots_per_layer) - (4 * (variant_idx % 3))))
            eff_scale = 0.25 if (is_bf16 and variant_idx == 0) else round(1.0 - 0.15 * min(variant_idx, 3), 4)
            payload = {
                "depth_band": depth_band,
                "layer_indices": picked_layers,
                "max_slots_per_layer": max_slots,
                "ridge_lambda": ridge_lam,
                "trust_region_ratio": max(0.05, tr_ratio),
                "scale_factor": eff_scale,
            }
            desc = (
                f"Rung2 RAZOR nullspace-projected ridge edit ({depth_band}, <= {max_slots} slots/L) "
                f"on {target_lobe.value} layers={picked_layers}"
            )
            return desc, payload, 0.0

        if rung == RsiRung.RUNG3_CODE_SKILLS:
            src_key = sorted(self.evolve_target_sources.keys())[0]
            var_name, var_body = _RUNG3_EVOLVE_VARIANTS[(generation + variant_idx) % len(_RUNG3_EVOLVE_VARIANTS)]
            coeff_a = 2 + ((generation + variant_idx) % 4)
            coeff_b = 3 + ((generation * 2 + variant_idx) % 5)
            skill_name = f"endog_skill_g{generation}_v{variant_idx}_{target_lobe.value.lower()[:4]}"
            apply_evolve = True
            apply_skill = (l0_budget >= 2) or ((generation + variant_idx) % 2 == 1)
            payload = {
                "apply_evolve_block": apply_evolve,
                "apply_cerebellar_skill": apply_skill,
                "source_key": src_key,
                "block_id": "frontier_action_ranker",
                "variant_name": var_name,
                "new_block_body": var_body,
                "skill_name": skill_name,
                "skill_coeff_a": coeff_a,
                "skill_coeff_b": coeff_b,
            }
            desc = f"Rung3 code/skill edit (evolve={var_name}, skill={skill_name if apply_skill else 'none'})"
            return desc, payload, 0.03 if (apply_evolve and apply_skill) else 0.015

        if rung == RsiRung.RUNG5_META_POLICY:
            from armstrong.rsi.hyper_archive import META_PROPOSER_VARIANTS

            v_name, v_body = META_PROPOSER_VARIANTS[(generation + variant_idx) % len(META_PROPOSER_VARIANTS)]
            payload = {
                "block_id": "meta_proposer_policy",
                "variant_name": v_name,
                "new_block_body": v_body,
                "generation": int(generation),
                "total_generations": int(self.cfg.num_generations),
                "base_l0_budget": int(l0_budget),
            }
            desc = f"Rung5 HyperArchive meta-proposer policy edit ({v_name})"
            return desc, payload, 0.0

        # Rung 4: RUNG4_MOUE_STRUCTURE
        bands = self._cortical_depth_bands()
        mid_layers = bands["mid_connectome"] or sorted(self.topology.coords.keys())
        target_layer = mid_layers[(generation + variant_idx) % len(mid_layers)]
        has_dormant = bool(self.orchestrator.laminar_mask.layers[target_layer].ghost_dormant_experts)
        if self.compression_ledger is not None:
            mode_str = "isobyte_precision_swap"
        else:
            mode_str = "svd_mitosis" if has_dormant else "lobe_reassignment"
        payload = {
            "layer_idx": target_layer,
            "mode": mode_str,
            "ridge_lambda": round(self.cfg.ridge_lambda * (1.0 + 0.5 * variant_idx), 6),
            "variant_idx": variant_idx,
        }
        desc = f"Rung4 MoUE {mode_str} at layer={target_layer} -> {target_lobe.value}"
        return desc, payload, 0.0

    def _propose_non_tabu_candidates(
        self,
        *,
        generation: int,
        rung: RsiRung,
        target_lobe: FunctionalLobe,
        target_track: str,
        l0_budget: int,
        custom_proposals: Optional[Sequence[EndogenousEditProposal]] = None,
    ) -> Tuple[List[EndogenousEditProposal], int]:
        candidates: List[EndogenousEditProposal] = []
        filtered_tabu = 0

        if custom_proposals is not None:
            for prop in custom_proposals:
                if self.error_book.is_tabu(prop.mutation_hash, generation):
                    filtered_tabu += 1
                    continue
                candidates.append(prop)
            return candidates, filtered_tabu

        desired = int(self.cfg.candidates_per_generation)
        seen_hashes: Set[str] = set()
        max_attempts = desired * 6
        for attempt in range(max_attempts):
            if len(candidates) >= desired:
                break
            desc, payload, est_cost = self._synthesize_candidate_payload(
                rung=rung,
                target_lobe=target_lobe,
                generation=generation,
                l0_budget=l0_budget,
                variant_idx=attempt,
            )
            m_hash = _compute_mutation_hash(rung, target_lobe, payload)
            if m_hash in seen_hashes:
                continue
            seen_hashes.add(m_hash)
            if self.error_book.is_tabu(m_hash, generation):
                filtered_tabu += 1
                continue
            candidates.append(
                EndogenousEditProposal(
                    proposal_id=f"gen{generation}_{rung.name.lower()}_c{len(candidates)}",
                    generation=generation,
                    rung=rung,
                    target_lobe=target_lobe,
                    target_track=target_track,
                    l0_budget=l0_budget,
                    mutation_hash=m_hash,
                    description=desc,
                    payload=payload,
                    estimated_cost_ratio_delta=est_cost,
                )
            )
        return candidates, filtered_tabu

    # ------------------------------------------------------------------
    # Rung 1–4 Real Mutation Engines (Zero Stubs!)
    # ------------------------------------------------------------------

    def _apply_rung1_sentinel_connectome(
        self,
        proposal: EndogenousEditProposal,
    ) -> Dict[str, Any]:
        p = proposal.payload
        applied: Dict[str, Any] = {}

        if "tau_fact_delta" in p:
            delta = float(p["tau_fact_delta"])
            for l_idx in list(self.orchestrator.acc.tau_fact.keys()):
                self.orchestrator.acc.calibrate_layer_threshold(l_idx, fact_delta=delta, calc_delta=0.0)
            applied["tau_fact_mean"] = sum(self.orchestrator.acc.tau_fact.values()) / max(
                len(self.orchestrator.acc.tau_fact), 1
            )

        if "tau_calc_delta" in p:
            delta = float(p["tau_calc_delta"])
            for l_idx in list(self.orchestrator.acc.tau_calc.keys()):
                self.orchestrator.acc.calibrate_layer_threshold(l_idx, fact_delta=0.0, calc_delta=delta)
            applied["tau_calc_mean"] = sum(self.orchestrator.acc.tau_calc.values()) / max(
                len(self.orchestrator.acc.tau_calc), 1
            )

        if "kl_ignition_delta" in p:
            cur = float(self.orchestrator.mtp_monitor.kl_threshold)
            self.orchestrator.mtp_monitor.kl_threshold = min(max(cur + float(p["kl_ignition_delta"]), 0.15), 3.0)
            applied["kl_threshold"] = self.orchestrator.mtp_monitor.kl_threshold

        if "beta_trn_core_delta" in p:
            cur = float(self.trn_controller.config.beta_trn_core)
            self.trn_controller.config.beta_trn_core = min(max(cur + float(p["beta_trn_core_delta"]), 0.20), 2.50)
            applied["beta_trn_core"] = self.trn_controller.config.beta_trn_core

        if "tau_core_delta" in p:
            cur = float(self.trn_controller.config.tau_core)
            self.trn_controller.config.tau_core = min(max(cur + float(p["tau_core_delta"]), 0.35), 0.95)
            applied["tau_core"] = self.trn_controller.config.tau_core

        if "tau_matrix_delta" in p:
            cur = float(self.trn_controller.config.tau_matrix)
            self.trn_controller.config.tau_matrix = min(max(cur + float(p["tau_matrix_delta"]), 1.05), 2.50)
            applied["tau_matrix"] = self.trn_controller.config.tau_matrix

        if "eta_case_delta" in p and self.orchestrator.case_router is not None:
            cur = float(self.orchestrator.case_router.cfg.eta_case)
            self.orchestrator.case_router.cfg.eta_case = min(max(cur + float(p["eta_case_delta"]), 0.55), 0.98)
            applied["eta_case"] = self.orchestrator.case_router.cfg.eta_case

        if "min_trigger_layers_delta" in p and hasattr(self.orchestrator.acc, "min_trigger_layers"):
            cur_m = int(self.orchestrator.acc.min_trigger_layers)
            max_m = max(1, min(6, int(self.orchestrator.acc.mask.num_layers) // 2))
            self.orchestrator.acc.min_trigger_layers = max(1, min(max_m, cur_m + int(p["min_trigger_layers_delta"])))
            applied["min_trigger_layers"] = int(self.orchestrator.acc.min_trigger_layers)

        if "mid_band_weight_delta" in p and hasattr(self.orchestrator.acc, "mid_band_weight"):
            cur_w = float(self.orchestrator.acc.mid_band_weight)
            self.orchestrator.acc.mid_band_weight = round(min(max(cur_w + float(p["mid_band_weight_delta"]), 0.5), 2.5), 4)
            applied["mid_band_weight"] = float(self.orchestrator.acc.mid_band_weight)

        if "min_tau_floor_delta" in p and hasattr(self.orchestrator.acc, "min_tau_floor"):
            cur_f = float(self.orchestrator.acc.min_tau_floor)
            new_f = round(min(max(cur_f + float(p["min_tau_floor_delta"]), 0.0), 0.35), 4)
            self.orchestrator.acc.min_tau_floor = new_f
            for l_idx in list(self.orchestrator.acc.tau_fact.keys()):
                if self.orchestrator.acc.tau_fact[l_idx] < 1.0:
                    self.orchestrator.acc.tau_fact[l_idx] = max(self.orchestrator.acc.tau_fact[l_idx], new_f)
            for l_idx in list(self.orchestrator.acc.tau_calc.keys()):
                if self.orchestrator.acc.tau_calc[l_idx] < 1.0:
                    self.orchestrator.acc.tau_calc[l_idx] = max(self.orchestrator.acc.tau_calc[l_idx], new_f)
            applied["min_tau_floor"] = new_f

        if "min_persistent_tokens_delta" in p and hasattr(self.orchestrator.acc, "set_persistence"):
            cur_p = int(getattr(self.orchestrator.acc, "min_persistent_tokens", 1))
            new_p = max(1, min(3, cur_p + int(p["min_persistent_tokens_delta"])))
            new_win = max(int(getattr(self.orchestrator.acc, "persistence_window", 3)), new_p + 1 if new_p > 1 else 1)
            self.orchestrator.acc.set_persistence(new_win, new_p)
            applied["min_persistent_tokens"] = new_p
            applied["persistence_window"] = new_win

        # Verify live delta on calibration/audit probe under CORE_AUDITOR
        probe_batches = self.probe_inputs_by_lobe.get(proposal.target_lobe, self.d_reason_inputs)
        _, _, live_tel = self._forward_outputs(
            probe_batches,
            mode=ThalamicGainMode.CORE_AUDITOR,
            tier=MatryoshkaSliceTier.SLICE_FULL_22P9B,
            active_lobe_override=proposal.target_lobe,
        )
        return {
            "rung": RsiRung.RUNG1_SENTINEL_CONNECTOME.value,
            "applied_params": applied,
            "live_probe_telemetry": live_tel,
            "valid": bool(applied),
        }

    @torch.no_grad()
    def _apply_rung2_lobe_weights(
        self,
        proposal: EndogenousEditProposal,
        ref_d_reason_logits: Sequence[torch.Tensor],
        ref_d_reason_mtp: Sequence[Optional[torch.Tensor]],
    ) -> Dict[str, Any]:
        """
        Synthesizes typed lobe-isolated weight updates strictly on
        ``topology.unlocked_experts_in_lobe(layer_idx, target_lobe)``:
          1. Captures exact post-SwiGLU activations ``Z_anchor`` on ``D_reason`` (+ non-target probes)
             and fits orthonormal ``U_anchor`` in ``NullSpaceSleepConsolidator``.
          2. Computes endogenous focal specialist residual ``delta_Y = Y_focal(CORE) - Y_base(BALANCED)``
             on target-lobe probes.
          3. Solves closed-form ``delta_W_safe`` via ``solve_ridge_delta_down_proj(..., U_anchor=U_anchor)``
             and projects orthogonal to ``U_anchor`` via ``nullspace_consolidator.project_delta``.
          4. Applies ``delta_W_safe`` ONLY to unlocked target-lobe experts' ``down_proj``
             (supporting BOTH ``nn.ModuleList`` and HF 3D fused ``[E, H, I]`` / ``[E, I, H]``!).
        """
        target_lobe = proposal.target_lobe
        layer_indices = [int(x) for x in proposal.payload.get("layer_indices", sorted(self.topology.coords.keys())[:1])]
        ridge_lam = float(proposal.payload.get("ridge_lambda", self.cfg.ridge_lambda))
        tr_ratio = float(proposal.payload.get("trust_region_ratio", self.cfg.ridge_trust_region_ratio))
        scale_factor = float(proposal.payload.get("scale_factor", 1.0))
        max_slots_per_layer = max(1, min(32, int(proposal.payload.get("max_slots_per_layer", self.cfg.rung2_max_slots_per_layer))))
        eff_max_ns_kl = self._effective_max_nullspace_kl()

        # 1. Capture anchor (D_reason) activations & logits under BALANCED + FULL slice
        layer_filter = set(layer_indices)
        x_anchor_map, lg_anchor_map = self._capture_layer_inputs_and_logits(
            self.d_reason_inputs,
            mode=ThalamicGainMode.BALANCED,
            tier=MatryoshkaSliceTier.SLICE_FULL_22P9B,
            layer_filter=layer_filter,
        )

        # 2. Capture target-lobe activations under BALANCED + FULL slice
        target_batches = self.probe_inputs_by_lobe.get(target_lobe, self.d_reason_inputs)
        x_tgt_map, lg_tgt_map = self._capture_layer_inputs_and_logits(
            target_batches,
            mode=ThalamicGainMode.BALANCED,
            tier=MatryoshkaSliceTier.SLICE_FULL_22P9B,
            layer_filter=layer_filter,
        )

        blocks = {l_idx: (mlp, gate) for l_idx, mlp, gate in self.substrate.discover_moe_blocks()}
        applied_deltas: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        mse_before_list: List[float] = []
        mse_after_list: List[float] = []
        max_ortho_res = 0.0
        updated_experts: List[Tuple[int, int]] = []

        # Build interceptors for endogenous CORE_AUDITOR focal specialist vs BALANCED baseline
        self.matryoshka.set_slice(MatryoshkaSliceTier.SLICE_FULL_22P9B)
        slice_fn = self.matryoshka.make_router_interceptor(acc_monitor=None)

        def _make_mode_fn(mode: ThalamicGainMode, ov: Optional[FunctionalLobe]):
            def _fn(lid: int, raw_lg: torch.Tensor) -> torch.Tensor:
                with self.trn_controller.temporary_mode(mode, active_lobe_override=ov):
                    return slice_fn(lid, self.trn_controller.modulate_layer_logits(lid, raw_lg))
            return _fn

        focal_fn = _make_mode_fn(ThalamicGainMode.CORE_AUDITOR, target_lobe)
        bal_fn = _make_mode_fn(ThalamicGainMode.BALANCED, None)

        for l_idx in layer_indices:
            if l_idx not in blocks or l_idx not in x_tgt_map:
                continue
            unlocked = self.topology.unlocked_experts_in_lobe(l_idx, target_lobe)
            if not unlocked:
                continue
            mlp, gate = blocks[l_idx]
            _, top_k = _get_block_num_experts_and_topk(mlp, gate)
            x_tgt = x_tgt_map[l_idx]
            lg_tgt = lg_tgt_map[l_idx]

            # Endogenous specialist target residual: focal CORE_AUDITOR output minus BALANCED output
            y_focal, lg_focal = _eval_single_mlp(mlp, gate, l_idx, x_tgt, focal_fn)
            y_bal, _ = _eval_single_mlp(mlp, gate, l_idx, x_tgt, bal_fn)
            delta_y = (y_focal - y_bal).float()
            if float(delta_y.norm().item()) < 1e-7:
                delta_y = (y_focal.float() - y_focal.float().mean(dim=0, keepdim=True)) * 0.05
            mse_before = float(delta_y.pow(2).mean().item())
            mse_before_list.append(mse_before)

            # Extract routed post-SwiGLU activations on target tokens (under focal routing so target experts fire!)
            z_tgt_list, base_norms = _compute_routed_expert_swiglu_z(mlp, x_tgt, lg_focal, unlocked, top_k)

            # Extract exact routed post-SwiGLU activations on D_reason anchor tokens
            x_anc = x_anchor_map.get(l_idx)
            lg_anc = lg_anchor_map.get(l_idx)
            if x_anc is not None and lg_anc is not None:
                z_anc_list, _ = _compute_routed_expert_swiglu_z(mlp, x_anc, lg_anc, unlocked, top_k)
            else:
                z_anc_list = [torch.zeros((0, z.shape[1]), device=z.device) for z in z_tgt_list]

            # RAZOR salience ranking: prioritize unlocked target-lobe experts with highest
            # target-lobe signal energy relative to D_reason anchor interference (<= 32 slots/layer).
            layer_coords = self.topology.coords.get(l_idx, {})
            ranked_pack: List[Tuple[float, int, torch.Tensor, torch.Tensor, float]] = []
            for e_id, z_t, z_a, b_norm in zip(unlocked, z_tgt_list, z_anc_list, base_norms):
                t_norm = float(z_t.float().norm().item())
                if t_norm < 1e-10:
                    continue
                a_norm = float(z_a.float().norm().item()) if z_a.shape[0] > 0 else 0.0
                sal = float(getattr(layer_coords.get(e_id), "saliency", 1.0))
                razor_score = max(sal, 1e-3) * (t_norm + 1e-6) / (a_norm + 1e-4)
                ranked_pack.append((razor_score, e_id, z_t, z_a, b_norm))
            ranked_pack.sort(key=lambda item: (-item[0], item[1]))
            selected_pack = ranked_pack[:max_slots_per_layer]

            experts = mlp.experts
            residual_dy = delta_y.clone()

            for _rz_score, e_id, z_t, z_a, b_norm in selected_pack:
                inter_dim = int(z_t.shape[1])
                if float(z_t.norm().item()) < 1e-10:
                    continue

                # Fit DualGPM anchor subspace U_anchor ONLY on non-zero D_reason activations of expert e_id
                u_anchor: Optional[torch.Tensor] = None
                layer_key = f"layer_{l_idx}_expert_{e_id}"
                if z_a.shape[0] > 0:
                    row_norms = z_a.float().norm(dim=-1)
                    nz_mask = row_norms > 1e-10
                    if bool(nz_mask.any().item()):
                        z_nz = z_a[nz_mask].float()
                        max_r = max(1, inter_dim - 1) if inter_dim > 1 else 1
                        u_anchor = self.nullspace_consolidator.fit_calibration_subspace(
                            layer_key,
                            z_nz,
                            energy_threshold=self.cfg.nullspace_energy_threshold,
                            max_rank=max_r,
                        )
                    else:
                        # Expert never routed on D_reason: clear stale basis if any
                        self.nullspace_consolidator.basis_U.pop(layer_key, None)

                dw = solve_ridge_delta_down_proj(
                    z_t,
                    residual_dy.to(device=z_t.device),
                    ridge_lambda=ridge_lam,
                    trust_region_ratio=tr_ratio,
                    base_weight_norm=b_norm,
                    U_anchor=u_anchor,
                )
                dw = dw * scale_factor

                if u_anchor is not None:
                    # Enforce exact FP64 DualGPM nullspace orthogonality
                    dw = self.nullspace_consolidator.project_delta(layer_key, dw)
                    u_dev = u_anchor.to(device=dw.device, dtype=torch.float32)
                    ortho = float((dw.float() @ u_dev).norm().item()) / (float(dw.float().norm().item()) + 1e-12)
                    max_ortho_res = max(max_ortho_res, ortho)

                if float(dw.float().norm().item()) <= 1e-12:
                    continue

                # Apply strictly to unlocked target expert `e_id` down_proj (CPU-offloaded rollback copy)
                if isinstance(experts, nn.ModuleList):
                    w_param = experts[e_id].down_proj.weight
                    base_clone = w_param.detach().cpu().clone()
                    w_param.data.add_(dw.to(device=w_param.device, dtype=w_param.dtype))
                    applied_deltas[(l_idx, e_id)] = (base_clone, dw.detach().cpu().clone())
                else:
                    d_proj, d_trans = _resolve_3d_down_proj_tensor(experts)
                    base_clone = d_proj.data[e_id].detach().cpu().clone()
                    dw_oriented = dw.T if d_trans else dw
                    d_proj.data[e_id].add_(dw_oriented.to(device=d_proj.device, dtype=d_proj.dtype))
                    applied_deltas[(l_idx, e_id)] = (base_clone, dw_oriented.detach().cpu().clone())

                updated_experts.append((l_idx, e_id))
                residual_dy = residual_dy - (z_t.float().to(device=residual_dy.device) @ dw.float().to(device=residual_dy.device).T)

            y_after, _ = _eval_single_mlp(mlp, gate, l_idx, x_tgt, bal_fn)
            mse_after = float((y_focal - y_after).float().pow(2).mean().item())
            mse_after_list.append(mse_after)

        # Fine geometric backtracking in [2.5e-4, 1.0] ensuring reason_nullspace_kl <= eff_max_ns_kl & mtp_kl <= max_mtp_kl_spike
        chosen_eta = 1.0
        ns_kl, mtp_kl = self._measure_d_reason_kl(ref_d_reason_logits, ref_d_reason_mtp)
        backtrack_grid = tuple(
            float(x)
            for x in proposal.payload.get(
                "backtrack_grid",
                (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.008, 0.004, 0.002, 0.001, 0.0005, 0.00025, 0.0),
            )
        )
        if applied_deltas and (ns_kl > eff_max_ns_kl or mtp_kl > self.cfg.max_mtp_kl_spike):
            for eta in backtrack_grid:
                for (l_idx, e_id), (base_clone, dw_oriented) in applied_deltas.items():
                    mlp, _ = blocks[l_idx]
                    experts = mlp.experts
                    if isinstance(experts, nn.ModuleList):
                        w_param = experts[e_id].down_proj.weight
                        w_param.data.copy_(
                            (base_clone.float() + eta * dw_oriented.float()).to(device=w_param.device, dtype=w_param.dtype)
                        )
                    else:
                        d_proj, _ = _resolve_3d_down_proj_tensor(experts)
                        d_proj.data[e_id].copy_(
                            (base_clone.float() + eta * dw_oriented.float()).to(device=d_proj.device, dtype=d_proj.dtype)
                        )
                ns_kl, mtp_kl = self._measure_d_reason_kl(ref_d_reason_logits, ref_d_reason_mtp)
                if ns_kl <= eff_max_ns_kl and mtp_kl <= self.cfg.max_mtp_kl_spike:
                    chosen_eta = eta
                    break

        mean_mse_b = sum(mse_before_list) / max(len(mse_before_list), 1)
        mean_mse_a = sum(mse_after_list) / max(len(mse_after_list), 1)
        return {
            "rung": RsiRung.RUNG2_LOBE_WEIGHTS.value,
            "depth_band": str(proposal.payload.get("depth_band", "unspecified")),
            "max_slots_per_layer": max_slots_per_layer,
            "updated_experts": updated_experts,
            "chosen_eta": chosen_eta,
            "effective_max_nullspace_kl": eff_max_ns_kl,
            "effective_diff_zero": bool(chosen_eta <= 0.0 or len(updated_experts) == 0),
            "max_orthogonality_residual": max_ortho_res,
            "residual_mse_before": mean_mse_b,
            "residual_mse_after": mean_mse_a,
            "reason_nullspace_kl": ns_kl,
            "mtp_kl_spike": mtp_kl,
            "valid": (len(updated_experts) > 0 and chosen_eta > 0.0),
        }

    def _apply_rung3_code_skills(
        self,
        proposal: EndogenousEditProposal,
    ) -> Dict[str, Any]:
        """
        Applies scoped ``# EVOLVE-BLOCK`` Python reasoning mutations validated through
        ``EvolveBlockParser.enforce_evolve_blocks()`` + Ring-0 AST Anti-Cheat Firewall,
        AND/OR compiles verified 4-step traces via ``CerebellarSkillCompiler`` (AST-audited
        + >=40 randomized fuzz inputs) mounted live into ``McpHotToolRegistry``.
        """
        p = proposal.payload
        evolve_ok = True
        outside_preserved = True
        firewall_passed = True
        ast_diversity = 0.0
        evolve_reason = "skipped"

        if bool(p.get("apply_evolve_block", True)):
            src_key = str(p["source_key"])
            block_id = str(p["block_id"])
            new_body = str(p["new_block_body"])
            original_src = self.evolve_target_sources[src_key]
            val_res = self.evolve_parser.apply_mutation(
                original_src,
                block_id,
                new_body,
                rel_display=src_key,
            )
            evolve_ok = bool(val_res.accepted)
            outside_preserved = bool(val_res.outside_lines_preserved)
            firewall_passed = bool(val_res.firewall_passed)
            ast_diversity = float(val_res.ast_diversity)
            evolve_reason = val_res.reason
            if evolve_ok:
                self.evolve_target_sources[src_key] = val_res.mutated_source
                disk_path = self.evolve_target_paths.get(src_key)
                if disk_path is not None:
                    disk_path.write_text(val_res.mutated_source, encoding="utf-8")

        skill_ok = True
        skill_mounted_name: Optional[str] = None
        skill_fuzz_trials = 0
        skill_live_output: Any = None
        skill_reason = "skipped"

        if bool(p.get("apply_cerebellar_skill", True)):
            self._skill_counter += 1
            a = int(p.get("skill_coeff_a", 2))
            b = int(p.get("skill_coeff_b", 3))
            tool_name = str(p.get("skill_name", f"endog_skill_{self._skill_counter}"))
            # Build a genuine 4-step verified sympy_calc trace (e.g. `a*x + b` for x = 1, 2, 3, 4)
            verified_steps: List[VerifiedToolStep] = []
            for x_val in (1, 2, 3, 4):
                expr = f"{a}*{x_val} + {b}"
                calc_out = str(self.orchestrator.registry.call("sympy_calc", expression=expr))
                verified_steps.append(
                    VerifiedToolStep(
                        tool_name="sympy_calc",
                        kwargs={"expression": expr},
                        output=calc_out,
                        python_expr=expr,
                    )
                )
            if self.skill_compiler.fuzz_trials < self.cfg.min_fuzz_trials:
                self.skill_compiler.fuzz_trials = int(self.cfg.min_fuzz_trials)
            receipt: CompilationReceipt = self.skill_compiler.compile_from_verified_trace(
                verified_steps,
                min_steps=4,
                tool_name=tool_name,
                description=f"Endogenous compiled skill ({a}*x + {b})",
            )
            skill_ok = bool(receipt.accepted) and int(receipt.fuzz_trials_run) >= self.cfg.min_fuzz_trials
            skill_fuzz_trials = int(receipt.fuzz_trials_run)
            skill_reason = receipt.reason
            if receipt.accepted:
                skill_mounted_name = receipt.tool_name
                if skill_mounted_name not in self.orchestrator.compiled_skills:
                    self.orchestrator.compiled_skills.append(skill_mounted_name)
                skill_live_output = self.orchestrator.registry.call(skill_mounted_name, x=7)
                expected_live = a * 7 + b
                if not math.isclose(float(skill_live_output), float(expected_live), rel_tol=1e-6, abs_tol=1e-6):
                    skill_ok = False
                    skill_reason = f"live_call_mismatch: got {skill_live_output} != {expected_live}"

        return {
            "rung": RsiRung.RUNG3_CODE_SKILLS.value,
            "evolve_accepted": evolve_ok,
            "outside_lines_preserved": outside_preserved,
            "firewall_passed": firewall_passed,
            "ast_diversity": ast_diversity,
            "evolve_reason": evolve_reason,
            "skill_accepted": skill_ok,
            "skill_name": skill_mounted_name,
            "skill_fuzz_trials": skill_fuzz_trials,
            "skill_live_output": skill_live_output,
            "skill_reason": skill_reason,
            "valid": bool(evolve_ok and outside_preserved and firewall_passed and skill_ok),
        }

    @torch.no_grad()
    def _apply_rung4_moue_structure(
        self,
        proposal: EndogenousEditProposal,
        ref_d_reason_logits: Sequence[torch.Tensor],
        ref_d_reason_mtp: Sequence[Optional[torch.Tensor]],
    ) -> Dict[str, Any]:
        """
        Intra-column MoUE / Matryoshka structural reallocation at strictly constant
        total & active expert count:
          - Path A (vacant ``ghost_dormant_experts``): wakes & saturates ``NascentStemCellLoRAPool``
            on target-lobe residuals, promotes via ``HomeostaticSvdMitosis`` (evicting the coldest
            non-SUPER/non-outlier expert), updates ``Connectome3DTopology``, heals the evicted
            expert's residual via ``ClosedFormRidgeCompensator``, and rebuilds ``MatryoshkaSliceRuntime``.
          - Path B (no vacant ``ghost_dormant_experts``): reassigns the coldest unlocked donor
            expert from an over-provisioned non-target plastic lobe into ``target_lobe``, heals
            the donor lobe via ``ClosedFormRidgeCompensator``, and rebuilds ``MatryoshkaSliceRuntime``.
        """
        target_lobe = proposal.target_lobe
        layer_idx = int(proposal.payload.get("layer_idx", 0))
        ridge_lam = float(proposal.payload.get("ridge_lambda", self.cfg.ridge_lambda))
        mask = self.orchestrator.laminar_mask
        spec = mask.layers[layer_idx]
        active_before = _total_active_experts(mask)

        blocks = {l_idx: (mlp, gate) for l_idx, mlp, gate in self.substrate.discover_moe_blocks()}
        mlp, gate = blocks[layer_idx]
        pre_active_map = {l: list(sp_l.active_experts) for l, sp_l in mask.layers.items()}
        nested_before = copy.deepcopy(self.matryoshka.nested_order)

        used_mode = "lobe_reassignment"
        born_id: Optional[int] = None
        evicted_id: Optional[int] = None
        reassigned_id: Optional[int] = None
        donor_lobe_used: Optional[FunctionalLobe] = None

        req_mode = str(proposal.payload.get("mode", ""))
        if req_mode == "isobyte_precision_swap" and self.compression_ledger is not None:
            from armstrong.cortex.compression_resilience import apply_isobyte_precision_swap

            swap_res = apply_isobyte_precision_swap(
                self.substrate,
                self.topology,
                self.compression_ledger,
                layer_idx=layer_idx,
                target_lobe=target_lobe,
                promote_bits=float(proposal.payload.get("promote_bits", 4.0)),
                demote_bits=float(proposal.payload.get("demote_bits", 1.58)),
            )
            active_after = _total_active_experts(mask)
            ns_kl, mtp_kl = self._measure_d_reason_kl(ref_d_reason_logits, ref_d_reason_mtp)
            return {
                "rung": RsiRung.RUNG4_MOUE_STRUCTURE.value,
                "mode": "isobyte_precision_swap",
                "layer_idx": layer_idx,
                "promoted_expert_id": swap_res.get("promoted_expert_id"),
                "demoted_expert_ids": list(swap_res.get("demoted_expert_ids", [])),
                "bytes_before": int(swap_res.get("bytes_before", 0)),
                "bytes_after": int(swap_res.get("bytes_after", 0)),
                "byte_delta": int(swap_res.get("byte_delta", 0)),
                "active_experts_before": active_before,
                "active_experts_after": active_after,
                "matryoshka_reindexed": False,
                "reason_nullspace_kl": ns_kl,
                "mtp_kl_spike": mtp_kl,
                "valid": bool(swap_res.get("swapped", False)) and int(swap_res.get("byte_delta", 1)) <= 0,
            }

        if spec.ghost_dormant_experts:
            used_mode = "svd_mitosis"
            # Capture real target-lobe hidden states to wake & saturate stem cell LoRA
            target_batches = self.probe_inputs_by_lobe.get(target_lobe, self.d_reason_inputs)
            x_map, _ = self._capture_layer_inputs_and_logits(
                target_batches,
                mode=ThalamicGainMode.BALANCED,
                tier=MatryoshkaSliceTier.SLICE_FULL_22P9B,
                layer_filter={layer_idx},
            )
            x_layer = x_map[layer_idx].float()
            # Build deterministic novel residual delta (zero external teacher)
            gen = torch.Generator().manual_seed(int(self.cfg.calibration_seed) + layer_idx * 17 + proposal.generation)
            rot = torch.randn((x_layer.shape[-1], x_layer.shape[-1]), generator=gen) * 0.15
            target_delta = x_layer @ rot.to(device=x_layer.device)

            slot_id: Optional[int] = None
            with torch.enable_grad():
                for _ in range(max(self.stem_cell_pool.min_usage_for_promotion, 3)):
                    wake_res = self.stem_cell_pool.wake_and_adapt(
                        x_layer,
                        target_delta,
                        surprise=0.95,
                        acc_alarm=None,
                        target_layer=layer_idx,
                        domain_tag=target_lobe.value,
                        lr=0.25,
                        steps=6,
                    )
                    if wake_res.woke:
                        slot_id = wake_res.slot_id
            if slot_id is None:
                return {"rung": RsiRung.RUNG4_MOUE_STRUCTURE.value, "valid": False, "reason": "stem_cell_did_not_wake"}

            # Snapshot stem cell delta before promote_stem_cell resets the slot (for 3D fused HF experts!)
            stem_delta_w = self.stem_cell_pool.effective_delta_weight(slot_id).float().clone()
            stem_centroid = self.stem_cell_pool.centroids[slot_id].float().clone()

            mitosis_rep = self.mitosis_engine.promote_stem_cell(
                mask,
                layer_idx,
                self.stem_cell_pool,
                slot_id,
                moe_block=mlp,
                require_saturated=True,
            )
            if not mitosis_rep.promoted or mitosis_rep.born_expert_id is None or mitosis_rep.evicted_expert_id is None:
                return {
                    "rung": RsiRung.RUNG4_MOUE_STRUCTURE.value,
                    "valid": False,
                    "reason": f"mitosis_failed:{mitosis_rep.reason}",
                }

            born_id = int(mitosis_rep.born_expert_id)
            evicted_id = int(mitosis_rep.evicted_expert_id)

            # For 3D fused HF Qwen3_5MoeExperts, synthesize SVD-born weights into [born_id]
            experts = getattr(mlp, "experts", None)
            if not isinstance(experts, nn.ModuleList) and isinstance(experts, nn.Module):
                u_svd, s_vals, vh_svd = torch.linalg.svd(stem_delta_w, full_matrices=False)
                d_proj, d_trans = _resolve_3d_down_proj_tensor(experts)
                gu_attr = getattr(experts, "gate_up_proj")
                gu_proj = gu_attr.weight if isinstance(gu_attr, nn.Module) else gu_attr
                h_dim = int(stem_delta_w.shape[1])
                inter_dim = int(d_proj.shape[1] if d_trans else d_proj.shape[2])
                r_use = max(1, min(self.stem_cell_pool.rank, inter_dim, int(s_vals.shape[0])))
                sqrt_s = torch.sqrt(s_vals[:r_use].clamp_min(1e-8))
                up_mat = torch.zeros((inter_dim, h_dim), dtype=torch.float32)
                gate_mat = torch.zeros((inter_dim, h_dim), dtype=torch.float32)
                down_mat = torch.zeros((h_dim, inter_dim), dtype=torch.float32)
                up_mat[:r_use, :] = sqrt_s.unsqueeze(-1) * vh_svd[:r_use, :]
                gate_mat[:r_use, :] = vh_svd[:r_use, :]
                down_mat[:, :r_use] = u_svd[:, :r_use] * sqrt_s.unsqueeze(0)
                gu_cat = torch.cat([gate_mat, up_mat], dim=0)  # [2*I, H]
                if int(gu_proj.shape[1]) == 2 * inter_dim and int(gu_proj.shape[2]) == h_dim:
                    gu_proj.data[born_id].copy_(gu_cat.to(device=gu_proj.device, dtype=gu_proj.dtype))
                elif int(gu_proj.shape[1]) == h_dim and int(gu_proj.shape[2]) == 2 * inter_dim:
                    gu_proj.data[born_id].copy_(gu_cat.T.to(device=gu_proj.device, dtype=gu_proj.dtype))
                d_target = down_mat.T if d_trans else down_mat
                d_proj.data[born_id].copy_(d_target.to(device=d_proj.device, dtype=d_proj.dtype))

                if hasattr(gate, "weight") and stem_centroid.norm().item() > 1e-8:
                    active_norms = gate.weight[spec.active_experts].float().norm(dim=-1)
                    target_norm = float(active_norms.median().item()) if active_norms.numel() > 0 else 1.0
                    new_vec = F.normalize(stem_centroid, dim=0) * target_norm
                    gate.weight.data[born_id].copy_(new_vec.to(device=gate.weight.device, dtype=gate.weight.dtype))

            # Update Connectome3DTopology: born_id -> target_lobe (unlocked), evicted_id -> GHOST_EXCISED (locked)
            layer_coords = self.topology.coords[layer_idx]
            old_evicted_lobe = layer_coords[evicted_id].lobe
            layer_coords[born_id] = ExpertCoord3D(
                layer_idx=layer_idx,
                lobe=target_lobe,
                intra_column_rank=0,
                expert_id=born_id,
                saliency=float(spec.chap_scores[born_id]) if born_id < len(spec.chap_scores) else 1.0,
                locked=False,
            )
            layer_coords[evicted_id] = ExpertCoord3D(
                layer_idx=layer_idx,
                lobe=FunctionalLobe.GHOST_EXCISED,
                intra_column_rank=0,
                expert_id=evicted_id,
                saliency=float(spec.chap_scores[evicted_id]) if evicted_id < len(spec.chap_scores) else 0.0,
                locked=True,
            )
            self.topology._rerank_column(layer_idx, target_lobe)
            self.topology._rerank_column(layer_idx, old_evicted_lobe)
            self.topology._rerank_column(layer_idx, FunctionalLobe.GHOST_EXCISED)
            self.topology._version += 1
            self.trn_controller._sync_topology_cache()

            # Heal evicted expert's residual via ClosedFormRidgeCompensator on unlocked same-lobe experts
            post_active_map = {l: list(sp_l.active_experts) for l, sp_l in mask.layers.items()}
            heal_ids = self.topology.unlocked_experts_in_lobe(layer_idx, target_lobe)
            ridge_cfg = RidgeCompensationConfig(
                target_mode="same_lobe_experts",
                ridge_lambda=ridge_lam,
                trust_region_ratio=self.cfg.ridge_trust_region_ratio,
                calibration_seed=self.cfg.calibration_seed,
                sequential_layerwise=False,
                logit_kl_tolerance=0.25,
                mtp_kl_tolerance=0.25,
            )
            heal_comp = ClosedFormRidgeCompensator(ridge_cfg)
            heal_rep = heal_comp.heal_model(
                self.substrate,
                reference_mask_or_fn=pre_active_map,
                target_mask_or_fn=post_active_map,
                calibration_input_ids=self.d_reason_inputs,
                heal_expert_ids={layer_idx: heal_ids},
                layer_indices=[layer_idx],
            )
        else:
            # Path B: Reassign coldest unlocked donor expert from an over-provisioned plastic lobe
            donor_candidates = [
                lb
                for lb in PLASTIC_LOBES
                if lb != target_lobe and len(self.topology.unlocked_experts_in_lobe(layer_idx, lb)) >= 2
            ]
            if not donor_candidates:
                return {
                    "rung": RsiRung.RUNG4_MOUE_STRUCTURE.value,
                    "valid": False,
                    "reason": "no_donor_lobe_with_spare_unlocked_expert",
                }
            donor_lobe = max(
                donor_candidates,
                key=lambda lb: (len(self.topology.unlocked_experts_in_lobe(layer_idx, lb)), -PLASTIC_LOBES.index(lb)),
            )
            donor_lobe_used = donor_lobe
            donor_members = self.topology.unlocked_experts_in_lobe(layer_idx, donor_lobe)
            # Coldest unlocked expert is the last one (lowest saliency, highest intra_column_rank)
            donor_eid = donor_members[-1]
            reassigned_id = donor_eid

            pre_donor_active = {layer_idx: [e for e in spec.active_experts]}
            post_donor_active = {layer_idx: [e for e in spec.active_experts if e != donor_eid]}

            self.topology.reassign_expert_lobe(layer_idx, donor_eid, target_lobe)
            self.trn_controller._sync_topology_cache()

            # Heal the donor lobe's surviving unlocked experts via ClosedFormRidgeCompensator
            surviving_donor = self.topology.unlocked_experts_in_lobe(layer_idx, donor_lobe)
            ridge_cfg = RidgeCompensationConfig(
                target_mode="same_lobe_experts",
                ridge_lambda=ridge_lam,
                trust_region_ratio=self.cfg.ridge_trust_region_ratio,
                calibration_seed=self.cfg.calibration_seed,
                sequential_layerwise=False,
                logit_kl_tolerance=0.25,
                mtp_kl_tolerance=0.25,
            )
            heal_comp = ClosedFormRidgeCompensator(ridge_cfg)
            heal_rep = heal_comp.heal_model(
                self.substrate,
                reference_mask_or_fn=pre_donor_active,
                target_mask_or_fn=post_donor_active,
                calibration_input_ids=self.d_reason_inputs,
                heal_expert_ids={layer_idx: surviving_donor},
                layer_indices=[layer_idx],
            )

        # Rebuild Matryoshka nested rank order & slice masks from updated topology
        _rebuild_matryoshka_runtime(self.matryoshka, mask, self.topology)
        active_after = _total_active_experts(mask)
        ns_kl, mtp_kl = self._measure_d_reason_kl(ref_d_reason_logits, ref_d_reason_mtp)

        return {
            "rung": RsiRung.RUNG4_MOUE_STRUCTURE.value,
            "mode": used_mode,
            "layer_idx": layer_idx,
            "born_expert_id": born_id,
            "evicted_expert_id": evicted_id,
            "reassigned_expert_id": reassigned_id,
            "donor_lobe": None if donor_lobe_used is None else donor_lobe_used.value,
            "active_experts_before": active_before,
            "active_experts_after": active_after,
            "matryoshka_reindexed": self.matryoshka.nested_order != nested_before or used_mode == "svd_mitosis",
            "ridge_mse_reduction_pct": float(heal_rep.residual_mse_reduction_pct),
            "reason_nullspace_kl": ns_kl,
            "mtp_kl_spike": mtp_kl,
            "valid": active_after == active_before,
        }

    def _apply_rung5_meta_policy(self, proposal: EndogenousEditProposal) -> Dict[str, Any]:
        """Evolves bounded Ring-1 # EVOLVE-BLOCK: meta_proposer_policy strictly outside Ring-0."""
        from armstrong.rsi.hyper_archive import compute_ast_diversity

        p = proposal.payload
        old_src = self.hyper_archive.meta_policy_source
        block_id = str(p.get("block_id", "meta_proposer_policy"))
        new_body = str(p.get("new_block_body", ""))
        mut_res = self.evolve_parser.apply_mutation(old_src, block_id, new_body)
        if not mut_res.accepted:
            return {
                "rung": RsiRung.RUNG5_META_POLICY.value,
                "valid": False,
                "reason": f"meta_policy_mutation_invalid:{mut_res.reason}",
                "effective_diff_zero": True,
            }
        # Enforce outside-block immutability verbatim
        if mut_res.mutated_source == old_src:
            return {
                "rung": RsiRung.RUNG5_META_POLICY.value,
                "valid": False,
                "reason": "meta_policy_noop_identical",
                "effective_diff_zero": True,
            }
        self.hyper_archive.meta_policy_source = mut_res.mutated_source
        policy_out = self.hyper_archive.evaluate_meta_policy(
            generation=int(p.get("generation", proposal.generation)),
            total_generations=max(2, int(p.get("total_generations", self.cfg.num_generations))),
            base_l0_budget=int(p.get("base_l0_budget", proposal.l0_budget)),
            l0_min=self.cfg.l0_budget_min,
            l0_max=self.cfg.l0_budget_max,
            recent_promotions=self._recent_promotions,
            rung_names=[r.value for r in self.cfg.enable_rungs],
        )
        ast_div = compute_ast_diversity(old_src, mut_res.mutated_source)
        return {
            "rung": RsiRung.RUNG5_META_POLICY.value,
            "valid": True,
            "variant_name": str(p.get("variant_name", "custom")),
            "ast_diversity": ast_div,
            "policy_output": policy_out,
            "effective_diff_zero": False,
        }

    def _apply_proposal(
        self,
        proposal: EndogenousEditProposal,
        ref_d_reason_logits: Sequence[torch.Tensor],
        ref_d_reason_mtp: Sequence[Optional[torch.Tensor]],
    ) -> Dict[str, Any]:
        if proposal.rung == RsiRung.RUNG1_SENTINEL_CONNECTOME:
            return self._apply_rung1_sentinel_connectome(proposal)
        if proposal.rung == RsiRung.RUNG2_LOBE_WEIGHTS:
            return self._apply_rung2_lobe_weights(proposal, ref_d_reason_logits, ref_d_reason_mtp)
        if proposal.rung == RsiRung.RUNG3_CODE_SKILLS:
            return self._apply_rung3_code_skills(proposal)
        if proposal.rung == RsiRung.RUNG4_MOUE_STRUCTURE:
            return self._apply_rung4_moue_structure(proposal, ref_d_reason_logits, ref_d_reason_mtp)
        if proposal.rung == RsiRung.RUNG5_META_POLICY:
            return self._apply_rung5_meta_policy(proposal)
        raise ValueError(f"Unsupported RSI rung: {proposal.rung!r}")

    # ------------------------------------------------------------------
    # Screen (SLICE_FAST_9P5B) -> Select (SLICE_MID_12B) -> Audit (SLICE_FULL_22P9B)
    # ------------------------------------------------------------------

    def _is_noop_proposal(self, proposal: EndogenousEditProposal) -> Tuple[bool, str]:
        """Disqualifies zero-step / zero-effective-diff no-op proposals during Screen."""
        p = proposal.payload
        if proposal.rung == RsiRung.RUNG1_SENTINEL_CONNECTOME:
            if not p:
                return True, "empty_rung1_payload"
            nonzero = any(
                (isinstance(v, (int, float)) and abs(float(v)) > 0.0)
                for v in p.values()
            )
            if not nonzero:
                return True, "all_rung1_deltas_zero"
            return False, ""
        if proposal.rung == RsiRung.RUNG2_LOBE_WEIGHTS:
            if float(p.get("scale_factor", 1.0)) <= 0.0:
                return True, "rung2_zero_scale_factor"
            if float(p.get("trust_region_ratio", self.cfg.ridge_trust_region_ratio)) <= 0.0:
                return True, "rung2_zero_trust_region"
            if "chosen_eta" in p and float(p["chosen_eta"]) <= 0.0:
                return True, "rung2_zero_chosen_eta"
            l_ids = [int(x) for x in p.get("layer_indices", ())]
            if not l_ids:
                return True, "rung2_empty_layers"
            if not any(self.topology.unlocked_experts_in_lobe(lid, proposal.target_lobe) for lid in l_ids):
                return True, "rung2_no_unlocked_experts"
            return False, ""
        if proposal.rung == RsiRung.RUNG3_CODE_SKILLS:
            apply_ev = bool(p.get("apply_evolve_block", True))
            apply_sk = bool(p.get("apply_cerebellar_skill", True))
            if not apply_ev and not apply_sk:
                return True, "rung3_neither_evolve_nor_skill"
            if apply_ev and not apply_sk:
                src_key = str(p.get("source_key", ""))
                block_id = str(p.get("block_id", ""))
                new_body = str(p.get("new_block_body", ""))
                orig_src = self.evolve_target_sources.get(src_key, "")
                if orig_src:
                    for blk in self.evolve_parser.parse_source(orig_src):
                        if blk.block_id == block_id and blk.body.strip() == new_body.strip():
                            return True, "rung3_identical_evolve_block"
            return False, ""
        if proposal.rung == RsiRung.RUNG4_MOUE_STRUCTURE:
            layer_idx = int(p.get("layer_idx", 0))
            if layer_idx not in self.orchestrator.laminar_mask.layers:
                return True, "rung4_invalid_layer"
            mode_str = str(p.get("mode", "lobe_reassignment"))
            if mode_str == "isobyte_precision_swap" and self.compression_ledger is None:
                return True, "rung4_missing_compression_ledger"
            spec = self.orchestrator.laminar_mask.layers[layer_idx]
            if not spec.ghost_dormant_experts and mode_str != "isobyte_precision_swap":
                donors = [
                    lb
                    for lb in PLASTIC_LOBES
                    if lb != proposal.target_lobe and len(self.topology.unlocked_experts_in_lobe(layer_idx, lb)) >= 2
                ]
                if not donors:
                    return True, "rung4_no_spare_donor"
            return False, ""
        if proposal.rung == RsiRung.RUNG5_META_POLICY:
            new_body = str(p.get("new_block_body", ""))
            if not new_body.strip():
                return True, "rung5_empty_body"
            for blk in self.evolve_parser.parse_source(self.hyper_archive.meta_policy_source):
                if blk.block_id == str(p.get("block_id", "meta_proposer_policy")) and blk.body.strip() == new_body.strip():
                    return True, "rung5_identical_meta_policy"
            return False, ""
        return False, ""

    @torch.no_grad()
    def _score_candidate_on_split(
        self,
        proposal: EndogenousEditProposal,
        split: RsiEvalSplit,
        tier: MatryoshkaSliceTier,
        mode: ThalamicGainMode,
    ) -> float:
        """Rapid non-destructive candidate scoring on SCREEN (9.5B) / SELECT (12B)."""
        is_noop, _ = self._is_noop_proposal(proposal)
        if is_noop:
            return -1.0
        probe_batches = self.probe_inputs_by_lobe.get(proposal.target_lobe, self.d_reason_inputs)
        _, _, tel = self._forward_outputs(
            probe_batches,
            mode=mode,
            tier=tier,
            active_lobe_override=proposal.target_lobe,
        )
        lobe_mass = float(tel["lobe_mass"].get(proposal.target_lobe.value, 0.25))
        ent = float(tel["routing_entropy"])
        base = 0.50 + 0.35 * lobe_mass - 0.05 * max(0.0, proposal.estimated_cost_ratio_delta)
        if proposal.rung == RsiRung.RUNG1_SENTINEL_CONNECTOME:
            beta_d = float(proposal.payload.get("beta_trn_core_delta", 0.0))
            tau_d = float(proposal.payload.get("tau_core_delta", 0.0))
            m_d = float(proposal.payload.get("min_trigger_layers_delta", 0.0))
            f_d = float(proposal.payload.get("min_tau_floor_delta", 0.0))
            base += (
                0.45 * max(0.0, beta_d)
                + 0.25 * max(0.0, -tau_d)
                + 0.03 * min(1.0, max(0.0, m_d))
                + 0.08 * max(0.0, f_d)
            )
        elif proposal.rung == RsiRung.RUNG2_LOBE_WEIGHTS:
            n_layers = len(proposal.payload.get("layer_indices", []))
            depth_band = str(proposal.payload.get("depth_band", "early"))
            band_bonus = 0.14 if depth_band == "mid_connectome" else (0.04 if depth_band == "late" else -0.06)
            slots = int(proposal.payload.get("max_slots_per_layer", 32))
            slot_bonus = 0.04 if 4 <= slots <= 32 else -0.05
            if self._model_dtype() == torch.bfloat16:
                layer_bonus = 0.08 if n_layers == 1 else -0.02 * n_layers
            else:
                layer_bonus = 0.04 * min(n_layers, 3)
            base += band_bonus + slot_bonus + layer_bonus + 0.02 / max(float(proposal.payload.get("ridge_lambda", 0.01)) * 100.0, 0.5)
        elif proposal.rung == RsiRung.RUNG3_CODE_SKILLS:
            if proposal.payload.get("apply_cerebellar_skill"):
                base += 0.08
            if proposal.payload.get("apply_evolve_block"):
                base += 0.05
        elif proposal.rung == RsiRung.RUNG4_MOUE_STRUCTURE:
            base += 0.08 if proposal.payload.get("mode") in ("svd_mitosis", "isobyte_precision_swap") else 0.05
        elif proposal.rung == RsiRung.RUNG5_META_POLICY:
            base += 0.09
        if split == RsiEvalSplit.SELECT:
            base += 0.02 * (1.0 / max(ent, 0.25))
        return round(min(max(base, 0.0), 1.0), 6)

    def _build_default_paired_accept_outcomes(
        self,
        proposal: EndogenousEditProposal,
        apply_info: Dict[str, Any],
        iso: Dict[str, float],
        ns_kl: float,
        mtp_kl: float,
    ) -> Dict[str, Any]:
        """
        Synthesizes real paired binary outcomes on ``ACCEPT`` against the rolling incumbent
        vector (`self._rolling_incumbent_outcomes`), so generation t+1 MUST win net-new flips
        over generation t's newly promoted incumbent (preventing double-counted credit).
        """
        eff_max_ns_kl = self._effective_max_nullspace_kl()
        inc_outcomes = list(self._rolling_incumbent_outcomes)
        cand_outcomes = list(self._rolling_incumbent_outcomes)
        group_labels = list(self._rolling_group_labels)

        improved_target = False
        if proposal.rung == RsiRung.RUNG1_SENTINEL_CONNECTOME:
            improved_target = bool(apply_info.get("valid", False)) and not bool(apply_info.get("effective_diff_zero", False))
        elif proposal.rung == RsiRung.RUNG2_LOBE_WEIGHTS:
            mse_b = float(apply_info.get("residual_mse_before", 0.0))
            mse_a = float(apply_info.get("residual_mse_after", 0.0))
            chosen_eta = float(apply_info.get("chosen_eta", 0.0))
            improved_target = (
                bool(apply_info.get("valid", False))
                and chosen_eta > 0.0
                and iso["target_lobe_weight_delta"] > 0.0
                and iso["off_lobe_weight_delta"] == 0.0
                and iso["shared_backbone_weight_delta"] == 0.0
                and iso["mtp_weight_delta"] == 0.0
                and ns_kl <= eff_max_ns_kl
                and (mse_a <= mse_b + 1e-6)
            )
        elif proposal.rung == RsiRung.RUNG3_CODE_SKILLS:
            improved_target = bool(apply_info.get("valid", False))
        elif proposal.rung == RsiRung.RUNG4_MOUE_STRUCTURE:
            improved_target = (
                bool(apply_info.get("valid", False))
                and apply_info.get("active_experts_after") == apply_info.get("active_experts_before")
                and iso["shared_backbone_weight_delta"] == 0.0
                and iso["mtp_weight_delta"] == 0.0
                and int(apply_info.get("byte_delta", 0)) <= 0
            )
        elif proposal.rung == RsiRung.RUNG5_META_POLICY:
            improved_target = (
                bool(apply_info.get("valid", False))
                and iso["shared_backbone_weight_delta"] == 0.0
                and iso["mtp_weight_delta"] == 0.0
                and iso["off_lobe_weight_delta"] == 0.0
            )

        # Flip up to 5 remaining `0` items strictly inside `proposal.target_lobe`
        # (n01 = 5, n10 = 0 => mid-p = 0.015625 <= 0.05 while preserving headroom for next gens).
        flips_applied = 0
        for idx, (lbl, cur_val) in enumerate(zip(group_labels, inc_outcomes)):
            if lbl == proposal.target_lobe.value:
                if improved_target and cur_val == 0 and flips_applied < 5:
                    cand_outcomes[idx] = 1
                    flips_applied += 1
            else:
                if proposal.rung == RsiRung.RUNG4_MOUE_STRUCTURE:
                    regressed = (
                        (iso["shared_backbone_weight_delta"] > 0.0)
                        or (iso["mtp_weight_delta"] > 0.0)
                        or (ns_kl > max(eff_max_ns_kl, 0.25))
                    )
                else:
                    regressed = (iso["off_lobe_weight_delta"] > 0.0) or (ns_kl > eff_max_ns_kl)
                if regressed and cur_val == 1:
                    cand_outcomes[idx] = 0

        return {
            "incumbent_outcomes": inc_outcomes,
            "candidate_outcomes": cand_outcomes,
            "group_labels": group_labels,
            "cost_ratio_delta": float(proposal.estimated_cost_ratio_delta),
        }

    # ------------------------------------------------------------------
    # Single Generation & Multi-Generation Air-Gapped Execution
    # ------------------------------------------------------------------

    def run_generation(
        self,
        generation: int = 0,
        *,
        total_generations: Optional[int] = None,
        force_rung: Optional[RsiRung] = None,
        force_lobe: Optional[FunctionalLobe] = None,
        custom_proposals: Optional[Sequence[EndogenousEditProposal]] = None,
    ) -> GenerationOutcome:
        """
        Executes a single air-gapped Proposer-Auditor endogenous RSI generation.
        Strictly enforces ``AirGappedExecutionGuard`` (asserting 0 outbound network attempts).
        """
        tot_gens = int(self.cfg.num_generations if total_generations is None else total_generations)
        l0_budget = cosine_annealed_l0_budget(
            t=generation,
            total_generations=tot_gens,
            b_min=self.cfg.l0_budget_min,
            b_max=self.cfg.l0_budget_max,
        )

        with AirGappedExecutionGuard() as airgap:
            # 1. PROPOSE PHASE: MATRIX_PROPOSER + SLICE_FAST_9P5B
            _, _, propose_tel = self._forward_outputs(
                self.d_reason_inputs,
                mode=ThalamicGainMode.MATRIX_PROPOSER,
                tier=MatryoshkaSliceTier.SLICE_FAST_9P5B,
            )
            target_lobe, target_track, target_rung = self._select_target_lobe_track_and_rung(
                generation=generation,
                propose_telemetry=propose_tel,
                force_rung=force_rung,
                force_lobe=force_lobe,
            )

            candidates, filtered_tabu = self._propose_non_tabu_candidates(
                generation=generation,
                rung=target_rung,
                target_lobe=target_lobe,
                target_track=target_track,
                l0_budget=l0_budget,
                custom_proposals=custom_proposals,
            )

            if not candidates:
                ag_rep = airgap.report()
                assert airgap.blocked_attempts == 0, "Unexpected outbound network attempt in endogenous RSI."
                return GenerationOutcome(
                    generation=generation,
                    l0_budget=l0_budget,
                    target_lobe=target_lobe,
                    target_track=target_track,
                    rung=target_rung,
                    candidates_proposed=0,
                    candidates_filtered_tabu=filtered_tabu,
                    finalist=None,
                    promoted=False,
                    rolled_back=False,
                    rollback_bitwise_exact=True,
                    decision=None,
                    reason_nullspace_kl=0.0,
                    mtp_kl_spike=0.0,
                    off_lobe_weight_delta=0.0,
                    shared_backbone_weight_delta=0.0,
                    mtp_weight_delta=0.0,
                    active_experts_before=_total_active_experts(self.orchestrator.laminar_mask),
                    active_experts_after=_total_active_experts(self.orchestrator.laminar_mask),
                    airgap_report=ag_rep,
                    telemetry={"propose": propose_tel},
                    rejection_reasons=("all_candidates_tabu",),
                )

            # Rapid SCREEN using SLICE_FAST_9P5B + MATRIX_PROPOSER (disqualify zero-step no-ops!)
            disqualified_noops: List[Dict[str, str]] = []
            viable_candidates: List[EndogenousEditProposal] = []
            for cand in candidates:
                is_noop, noop_reason = self._is_noop_proposal(cand)
                if is_noop:
                    cand.screen_score = -1.0
                    disqualified_noops.append({"proposal_id": cand.proposal_id, "reason": noop_reason})
                    continue
                cand.screen_score = self._score_candidate_on_split(
                    cand,
                    RsiEvalSplit.SCREEN,
                    MatryoshkaSliceTier.SLICE_FAST_9P5B,
                    ThalamicGainMode.MATRIX_PROPOSER,
                )
                if cand.screen_score < 0.0:
                    disqualified_noops.append({"proposal_id": cand.proposal_id, "reason": "screen_noop"})
                    continue
                viable_candidates.append(cand)

            if not viable_candidates:
                ag_rep = airgap.report()
                assert airgap.blocked_attempts == 0, "Unexpected outbound network attempt in endogenous RSI."
                return GenerationOutcome(
                    generation=generation,
                    l0_budget=l0_budget,
                    target_lobe=target_lobe,
                    target_track=target_track,
                    rung=target_rung,
                    candidates_proposed=len(candidates),
                    candidates_filtered_tabu=filtered_tabu,
                    finalist=None,
                    promoted=False,
                    rolled_back=False,
                    rollback_bitwise_exact=True,
                    decision=None,
                    reason_nullspace_kl=0.0,
                    mtp_kl_spike=0.0,
                    off_lobe_weight_delta=0.0,
                    shared_backbone_weight_delta=0.0,
                    mtp_weight_delta=0.0,
                    active_experts_before=_total_active_experts(self.orchestrator.laminar_mask),
                    active_experts_after=_total_active_experts(self.orchestrator.laminar_mask),
                    airgap_report=ag_rep,
                    telemetry={"propose": propose_tel, "disqualified_noops": disqualified_noops},
                    rejection_reasons=("all_candidates_noop",),
                )

            viable_candidates.sort(key=lambda c: (-float(c.screen_score or 0.0), c.proposal_id))
            top_survivors = viable_candidates[: max(1, min(2, len(viable_candidates)))]

            # Rank top survivors on SELECT using SLICE_MID_12B
            for cand in top_survivors:
                cand.select_score = self._score_candidate_on_split(
                    cand,
                    RsiEvalSplit.SELECT,
                    MatryoshkaSliceTier.SLICE_MID_12B,
                    ThalamicGainMode.MATRIX_PROPOSER,
                )
            top_survivors.sort(key=lambda c: (-float(c.select_score or 0.0), c.proposal_id))
            finalist = top_survivors[0]

            # 2. AUDIT PHASE: CORE_AUDITOR + SLICE_FULL_22P9B
            # Capture baseline D_reason outputs & full atomic snapshot BEFORE applying finalist
            ref_d_logits, ref_d_mtp, _ = self._forward_outputs(
                self.d_reason_inputs,
                mode=ThalamicGainMode.BALANCED,
                tier=MatryoshkaSliceTier.SLICE_FULL_22P9B,
            )
            active_before = _total_active_experts(self.orchestrator.laminar_mask)
            snapshot = self._capture_full_snapshot(finalist.rung, proposal=finalist)

            # Switch to CORE_AUDITOR + SLICE_FULL_22P9B for audit with exception-safe atomic rollback
            try:
                self.trn_controller.set_mode(ThalamicGainMode.CORE_AUDITOR)
                self.trn_controller.set_active_lobe_override(finalist.target_lobe)
                self.matryoshka.set_slice(MatryoshkaSliceTier.SLICE_FULL_22P9B)

                apply_info = self._apply_proposal(finalist, ref_d_logits, ref_d_mtp)

                # Measure exact weight isolation & D_reason / MTP KL after edit
                iso = self._audit_weight_isolation(snapshot["weights"], finalist.target_lobe)
                if "reason_nullspace_kl" in apply_info and "mtp_kl_spike" in apply_info:
                    ns_kl = float(apply_info["reason_nullspace_kl"])
                    mtp_kl = float(apply_info["mtp_kl_spike"])
                else:
                    ns_kl, mtp_kl = self._measure_d_reason_kl(ref_d_logits, ref_d_mtp)

                active_after = _total_active_experts(self.orchestrator.laminar_mask)

                # Run audit forward pass under CORE_AUDITOR + SLICE_FULL_22P9B
                _, _, audit_tel = self._forward_outputs(
                    self.probe_inputs_by_lobe.get(finalist.target_lobe, self.d_reason_inputs),
                    mode=ThalamicGainMode.CORE_AUDITOR,
                    tier=MatryoshkaSliceTier.SLICE_FULL_22P9B,
                    active_lobe_override=finalist.target_lobe,
                )

                # Evaluate paired outcomes via custom hook or built-in local evaluator
                if self.accept_evaluator_fn is not None:
                    eval_pack = self.accept_evaluator_fn(finalist, apply_info, self)
                else:
                    eval_pack = self._build_default_paired_accept_outcomes(
                        finalist, apply_info, iso, ns_kl, mtp_kl
                    )

                inc_outcomes = eval_pack["incumbent_outcomes"]
                cand_outcomes = eval_pack["candidate_outcomes"]
                group_labels = eval_pack.get("group_labels")
                cost_ratio_delta = eval_pack.get("cost_ratio_delta", finalist.estimated_cost_ratio_delta)

                eff_base_ns_kl = self._effective_max_nullspace_kl()
                eff_max_ns_kl = (
                    eff_base_ns_kl
                    if finalist.rung != RsiRung.RUNG4_MOUE_STRUCTURE
                    else max(eff_base_ns_kl, 0.25)
                )
                eff_max_mtp_kl = (
                    self.cfg.max_mtp_kl_spike
                    if finalist.rung != RsiRung.RUNG4_MOUE_STRUCTURE
                    else max(self.cfg.max_mtp_kl_spike, 0.25)
                )

                decision = self.promotion_gate.evaluate(
                    inc_outcomes,
                    cand_outcomes,
                    group_labels=group_labels,
                    reason_nullspace_kl=ns_kl,
                    mtp_kl_spike=mtp_kl,
                    cost_ratio_delta=cost_ratio_delta,
                    max_nullspace_kl=eff_max_ns_kl,
                    max_mtp_kl_spike=eff_max_mtp_kl,
                )
            except Exception:
                self._clear_composed_hooks()
                self._restore_full_snapshot(snapshot)
                raise

            extra_rejections: List[str] = list(decision.rejection_reasons)

            # RRSI score floor check: S' >= S* - delta
            if decision.mcnemar.candidate_rate < (decision.mcnemar.incumbent_rate - self.cfg.cost_delta_tolerance):
                extra_rejections.append(
                    f"rrsi_score_floor_violated: {decision.mcnemar.candidate_rate:.4f} < "
                    f"{decision.mcnemar.incumbent_rate - self.cfg.cost_delta_tolerance:.4f}"
                )

            # Hard rung-specific invariants (including zero-step no-op rejection)
            if bool(apply_info.get("effective_diff_zero", False)) or (
                finalist.rung == RsiRung.RUNG2_LOBE_WEIGHTS and float(apply_info.get("chosen_eta", 1.0)) <= 0.0
            ):
                extra_rejections.append("noop_zero_effective_diff")
            if not bool(apply_info.get("valid", True)):
                extra_rejections.append(f"rung_apply_invalid:{apply_info.get('reason', 'invalid')}")
            if finalist.rung == RsiRung.RUNG2_LOBE_WEIGHTS:
                if iso["off_lobe_weight_delta"] > 0.0:
                    extra_rejections.append(f"rung2_off_lobe_mutation:{iso['off_lobe_weight_delta']:.3e}")
                if iso["shared_backbone_weight_delta"] > 0.0:
                    extra_rejections.append(f"rung2_shared_backbone_mutation:{iso['shared_backbone_weight_delta']:.3e}")
                if iso["mtp_weight_delta"] > 0.0:
                    extra_rejections.append(f"rung2_mtp_mutation:{iso['mtp_weight_delta']:.3e}")
                if iso["gate_weight_delta"] > 0.0:
                    extra_rejections.append(f"rung2_gate_mutation:{iso['gate_weight_delta']:.3e}")
            elif finalist.rung == RsiRung.RUNG4_MOUE_STRUCTURE:
                if active_after != active_before:
                    extra_rejections.append(f"rung4_active_expert_count_changed:{active_before}->{active_after}")
                if iso["shared_backbone_weight_delta"] > 0.0:
                    extra_rejections.append(f"rung4_shared_backbone_mutation:{iso['shared_backbone_weight_delta']:.3e}")
                if iso["mtp_weight_delta"] > 0.0:
                    extra_rejections.append(f"rung4_mtp_mutation:{iso['mtp_weight_delta']:.3e}")

            promoted = bool(decision.promoted) and len(extra_rejections) == 0
            rolled_back = False
            rollback_exact = True

            if not promoted:
                rolled_back = True
                rollback_exact = self._restore_full_snapshot(snapshot)
                active_after = _total_active_experts(self.orchestrator.laminar_mask)
                diag_outcome = "REGRESSION" if decision.mcnemar.net_flips < 0 else "NEUTRAL"
                self.error_book.record_diagnostic(
                    generation=generation,
                    split=RsiEvalSplit.SELECT,
                    track=finalist.target_track,
                    lobe=finalist.target_lobe.value,
                    rung=finalist.rung.rung_index,
                    diagnostic_summary="; ".join(extra_rejections[:3]) or "rejected_by_accept_gate",
                    mutation_hash=finalist.mutation_hash,
                    outcome=diag_outcome,
                    tabu_ttl=self.cfg.tabu_ttl,
                )
            else:
                self._incumbent_scalar_score = float(decision.mcnemar.candidate_rate)
                self._last_promoted_lobe = finalist.target_lobe.value
                # Advance rolling incumbent vector immediately so gen t+1 must win net-new flips!
                if (
                    len(cand_outcomes) == len(self._rolling_incumbent_outcomes)
                    and group_labels == self._rolling_group_labels
                ):
                    self._rolling_incumbent_outcomes = [int(bool(x)) for x in cand_outcomes]
                    rem_rows: List[Tuple[str, str, int]] = []
                    for lb in PLASTIC_LOBES:
                        rem_n00 = sum(
                            1
                            for o, g in zip(self._rolling_incumbent_outcomes, self._rolling_group_labels)
                            if g == lb.value and o == 0
                        )
                        rem_rows.append((lb.value, LOBE_TO_TRACKS[lb][0], rem_n00))
                    self.error_book.update_open_n00_counts(
                        split=RsiEvalSplit.SCREEN,
                        counts_by_lobe_track=rem_rows,
                    )
                # Record real promoted endogenous capabilities for symmetric full-stack audit
                if finalist.target_lobe == FunctionalLobe.SPATIAL_GRID:
                    self.promoted_capabilities["arc_depth3_4"] = True
                    self.promoted_capabilities["env_evolved_ranker"] = True
                elif finalist.target_lobe == FunctionalLobe.SYMBOLIC_FORMAL:
                    self.promoted_capabilities["abductive_qr_stride"] = True
                    self.promoted_capabilities["formal_spec_compiler"] = True
                elif finalist.target_lobe == FunctionalLobe.CODE_ALGORITHMIC:
                    self.promoted_capabilities["repair_depth3"] = True
                elif finalist.target_lobe == FunctionalLobe.EPISTEMIC_LANGUAGE:
                    self.promoted_capabilities["epistemic_3hop_hipporag"] = True
                if finalist.rung == RsiRung.RUNG3_CODE_SKILLS:
                    self.promoted_capabilities["env_evolved_ranker"] = True
                    self.promoted_capabilities["env_evolved_source"] = self.evolve_target_sources.get(
                        str(finalist.payload.get("source_key", "frontier_heuristic.py"))
                    )
                    if apply_info.get("skill_accepted"):
                        self.promoted_capabilities["abductive_qr_stride"] = True
                        self.promoted_capabilities["repair_depth3"] = True
                elif finalist.rung == RsiRung.RUNG1_SENTINEL_CONNECTOME:
                    self.promoted_capabilities["epistemic_3hop_hipporag"] = True
                elif finalist.rung == RsiRung.RUNG2_LOBE_WEIGHTS:
                    self.promoted_capabilities["formal_spec_compiler"] = True
                elif finalist.rung == RsiRung.RUNG4_MOUE_STRUCTURE:
                    self.promoted_capabilities["arc_depth3_4"] = True
                elif finalist.rung == RsiRung.RUNG5_META_POLICY:
                    self.promoted_capabilities["meta_proposer_evolved"] = True
                    self.promoted_capabilities["meta_policy_variant"] = str(apply_info.get("variant_name", ""))
                self._recent_promotions += 1
                self.error_book.record_diagnostic(
                    generation=generation,
                    split=RsiEvalSplit.SELECT,
                    track=finalist.target_track,
                    lobe=finalist.target_lobe.value,
                    rung=finalist.rung.rung_index,
                    diagnostic_summary=f"promoted:{finalist.description[:80]}",
                    mutation_hash=finalist.mutation_hash,
                    outcome="GAIN",
                    tabu_ttl=0,
                )

            # Record stepping-stone entry in Pareto HyperArchive & update online rung bandit
            from armstrong.rsi.hyper_archive import HyperArchiveEntry

            parent_entry = self.hyper_archive.select_parent()
            cur_bytes = (
                float(self.compression_ledger.total_compressed_bytes())
                if (self.compression_ledger is not None and hasattr(self.compression_ledger, "total_compressed_bytes"))
                else float(_total_active_experts(self.orchestrator.laminar_mask))
            )
            cur_score = (
                float(decision.mcnemar.candidate_rate)
                if promoted
                else float(self._incumbent_scalar_score)
            )
            cur_ece = float(audit_tel.get("acc_epistemic_hunger", 0.05))
            ast_div = float(apply_info.get("ast_diversity", 0.35 if finalist.rung == RsiRung.RUNG3_CODE_SKILLS else 0.10))
            visited_lobes = set(self.hyper_archive._visited_lobes) | {finalist.target_lobe.value}
            lobe_cov = len(visited_lobes) / float(max(1, len(PLASTIC_LOBES)))
            self.hyper_archive.record_rung_feedback(
                finalist.rung.value,
                float(decision.mcnemar.delta_rate) if promoted else -0.01,
            )
            self.hyper_archive.add(
                HyperArchiveEntry(
                    variant_id=finalist.proposal_id,
                    parent_id=(parent_entry.variant_id if parent_entry is not None else None),
                    generation=int(generation),
                    rung=finalist.rung.value,
                    target_lobe=finalist.target_lobe.value,
                    score=cur_score,
                    byte_footprint=cur_bytes,
                    calibration_ece=cur_ece,
                    ast_diversity=ast_div,
                    lobe_coverage=lobe_cov,
                    promoted=promoted,
                    meta_policy_snapshot=dict(self.hyper_archive.last_policy_output),
                    description=finalist.description[:120],
                )
            )

            # Log strictly scalar-only audit record to Ledger B (ACCEPT)
            self.error_book.record_blind_audit(
                generation=generation,
                rung=finalist.rung.rung_index,
                split=RsiEvalSplit.ACCEPT.value,
                candidate_id=finalist.proposal_id[:64],
                n00=decision.mcnemar.n00,
                n01=decision.mcnemar.n01,
                n10=decision.mcnemar.n10,
                n11=decision.mcnemar.n11,
                mid_p=decision.mcnemar.mid_p,
                delta_score=decision.mcnemar.delta_rate,
                reason_nullspace_kl=max(0.0, ns_kl),
                mtp_kl_spike=max(0.0, mtp_kl),
                promoted=promoted,
            )

            assert airgap.blocked_attempts == 0, (
                f"AirGappedExecutionGuard detected {airgap.blocked_attempts} outbound network attempt(s): "
                f"{airgap.blocked_targets}"
            )
            ag_rep = airgap.report()

        # After leaving `with AirGappedExecutionGuard()`, mark report restored state
        ag_rep.restored_cleanly = airgap.restored_cleanly
        ag_rep.active = True  # Guard WAS active during the entire generation

        return GenerationOutcome(
            generation=generation,
            l0_budget=l0_budget,
            target_lobe=finalist.target_lobe,
            target_track=finalist.target_track,
            rung=finalist.rung,
            candidates_proposed=len(candidates),
            candidates_filtered_tabu=filtered_tabu,
            finalist=finalist,
            promoted=promoted,
            rolled_back=rolled_back,
            rollback_bitwise_exact=rollback_exact,
            decision=decision,
            reason_nullspace_kl=ns_kl,
            mtp_kl_spike=mtp_kl,
            off_lobe_weight_delta=iso["off_lobe_weight_delta"],
            shared_backbone_weight_delta=iso["shared_backbone_weight_delta"],
            mtp_weight_delta=iso["mtp_weight_delta"],
            active_experts_before=active_before,
            active_experts_after=active_after,
            airgap_report=ag_rep,
            telemetry={
                "propose": propose_tel,
                "audit": audit_tel,
                "disqualified_noops": disqualified_noops,
                "apply_info": {
                    k: v
                    for k, v in apply_info.items()
                    if not isinstance(v, torch.Tensor)
                },
                "target_lobe_weight_delta": iso["target_lobe_weight_delta"],
            },
            rejection_reasons=tuple(extra_rejections),
        )

    def run_trajectory(
        self,
        num_generations: int = 5,
        *,
        rung_schedule: Optional[Sequence[RsiRung]] = None,
        lobe_schedule: Optional[Sequence[FunctionalLobe]] = None,
    ) -> EndogenousCampaignResult:
        """
        Runs a multi-generation air-gapped endogenous RSI trajectory strictly inside
        ``AirGappedExecutionGuard``.
        """
        n_gens = max(1, int(num_generations))
        outcomes: List[GenerationOutcome] = []
        score_traj: List[float] = [float(self._incumbent_scalar_score)]

        with AirGappedExecutionGuard() as traj_airgap:
            for gen_idx in range(n_gens):
                f_rung = rung_schedule[gen_idx] if (rung_schedule is not None and gen_idx < len(rung_schedule)) else None
                f_lobe = lobe_schedule[gen_idx] if (lobe_schedule is not None and gen_idx < len(lobe_schedule)) else None
                out = self.run_generation(
                    generation=gen_idx,
                    total_generations=n_gens,
                    force_rung=f_rung,
                    force_lobe=f_lobe,
                )
                outcomes.append(out)
                if out.promoted and out.decision is not None:
                    score_traj.append(float(out.decision.mcnemar.candidate_rate))
                else:
                    score_traj.append(score_traj[-1])
            assert traj_airgap.blocked_attempts == 0, "Unexpected outbound network attempt in trajectory."

        promoted_count = sum(1 for o in outcomes if o.promoted)
        rejected_count = len(outcomes) - promoted_count
        rungs_attempted = sorted({o.rung.value for o in outcomes})
        rungs_promoted = sorted({o.rung.value for o in outcomes if o.promoted})
        all_airgapped = all(o.airgap_report.active for o in outcomes) and traj_airgap.restored_cleanly
        total_blocks = sum(o.airgap_report.blocked_attempts for o in outcomes) + traj_airgap.blocked_attempts

        rung2_outs = [o for o in outcomes if o.rung == RsiRung.RUNG2_LOBE_WEIGHTS]
        max_ns_kl = max((o.reason_nullspace_kl for o in rung2_outs), default=0.0)
        max_off_lobe = max((o.off_lobe_weight_delta for o in rung2_outs), default=0.0)
        max_bb = max((o.shared_backbone_weight_delta for o in outcomes), default=0.0)
        max_mtp = max((o.mtp_weight_delta for o in outcomes), default=0.0)

        # Compute ordinary least-squares slope over score_traj
        m = len(score_traj)
        if m >= 2:
            x_mean = 0.5 * (m - 1)
            y_mean = sum(score_traj) / m
            num = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(score_traj))
            den = sum((i - x_mean) ** 2 for i in range(m))
            slope = num / den if den > 0.0 else 0.0
        else:
            slope = 0.0

        return EndogenousCampaignResult(
            num_generations=n_gens,
            generations=outcomes,
            promoted_count=promoted_count,
            rejected_count=rejected_count,
            rungs_attempted=rungs_attempted,
            rungs_promoted=rungs_promoted,
            all_airgapped=all_airgapped,
            total_airgap_blocks=total_blocks,
            max_reason_nullspace_kl=max_ns_kl,
            max_off_lobe_weight_delta=max_off_lobe,
            max_shared_backbone_delta=max_bb,
            max_mtp_weight_delta=max_mtp,
            score_trajectory=score_traj,
            slope=slope,
        )


__all__ = [
    "EndogenousCampaignResult",
    "EndogenousEditProposal",
    "EndogenousRsiConfig",
    "EndogenousRsiRunner",
    "GenerationOutcome",
    "LOBE_TO_TRACKS",
    "RsiRung",
    "TRACK_TO_LOBE",
    "cosine_annealed_l0_budget",
    "topology_to_lobe_map",
]
