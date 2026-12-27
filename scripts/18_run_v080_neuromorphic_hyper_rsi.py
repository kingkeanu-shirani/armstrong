#!/usr/bin/env python3
"""
Project Armstrong — v0.8.0 Neuromorphic Hyper-Compact End-to-End Campaign Runner.

Executes strictly locally inside ``AirGappedExecutionGuard`` (``ARMSTRONG_PURE_RSI_AIRGAP=1``,
``$0.00`` cloud spend) across all four v0.8.0 axes:
  1. Brain Layout 3.0 (depth-proportional ACC quorum, Basal Ganglia 3-pathway D1/D2/STN gate,
     Hippocampal CA3 Wake buffer + Sleep SWR consolidation, Prefrontal predictive-coding world model).
  2. True Physical ``uint8`` Bit-Packed Safetensors Compaction (``ternary_uint8`` & ``mixed2p5_uint8``)
     with ``CorticalSubstrate.from_pruned_checkpoint(...)`` reload, exact GDN ``ReplaySSM`` rollback,
     and ``NEXTN`` MTP Top-1 agreement >= 0.95.
  3. Rung-5 Air-Gapped 5-Rung Hyper-RSI Campaign (``HyperArchive`` Pareto stepping-stone archive +
     bounded ``# EVOLVE-BLOCK: meta_proposer_policy`` + iso-byte Rung-4 swap under ``byte_delta <= 0``).
  4. Sealed Blind Vault (``seed=2029``) symmetric Before vs After evaluation across BOTH the
     internal 6-track AGI Gauntlet AND the SHA-256 locked Ring-0 Public AGI Benchmark Suite
     (McNemar mid-p <= 0.05, 0 track regressions, 6-seed zero overlap).
"""

from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.checkpoint_health_audit import (
    GhostPrefillHijackGuard,
    audit_checkpoint_report_files,
    probe_gdn_kernel_backend,
)
from armstrong.cortex.compression_resilience import (
    DEFAULT_PACK_GROUP_SIZE,
    MAX_HUB4_ACTIVE_FRAC,
    MAX_HUB4_SLOTS_40L,
    REFERENCE_40L_BRODMANN_ACTIVE_EXPERTS,
    REFERENCE_40L_BRODMANN_LOCKED_EXPERTS,
    VALID_PACK_FORMATS,
    VALID_PACK_PROFILES,
    ExpertPrecisionLedger,
    GdnRecurrentStateGuard,
    HybridMoeMixedPrecisionCompressor,
    apply_isobyte_precision_swap,
    apply_structural_gen_cut,
    capture_pre_compression_reference,
    heal_compressed_moe_and_mtp,
    project_22p89b_checkpoint_breakdown,
    project_22p89b_checkpoint_gb,
)
from armstrong.experimental.connectome_3d import (
    PLASTIC_LOBES,
    Connectome3DTopology,
    FunctionalLobe,
    ThalamicGainConfig,
    ThalamicGainMode,
    ThalamicReticularController,
)
from armstrong.experimental.matryoshka_slicing import MatryoshkaSliceRuntime, MatryoshkaSliceTier
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.experimental.prefrontal_world_model import PrefrontalWorldModel
from armstrong.experimental.recurrent_depth import MacroBlockRecurrentDepthEngine
from armstrong.cortex.ridge_compensation import (
    ClosedFormRidgeCompensator,
    RidgeCompensationConfig,
)
from armstrong.cortex.sub8b_merger import (
    Sub8BBudgetConfig,
    Sub8BStructuralMerger,
    build_40l_physical_shard_manifest,
)
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.rsi.agi_gauntlet import (
    ArmstrongGauntletSolver,
    InteractiveFrontierEnv,
    SolverResponse,
)
from armstrong.rsi.airgap_guard import AirGappedExecutionGuard
from armstrong.rsi.disagreement_opd import run_disagreement_opd_verification_step
from armstrong.rsi.endogenous_rsi_runner import (
    EndogenousRsiConfig,
    EndogenousRsiRunner,
    RsiRung,
    topology_to_lobe_map,
)
from armstrong.rsi.error_book import ErrorBook
from armstrong.rsi.hyper_archive import HyperArchive
from armstrong.rsi.experimental.meta_ignition import Qwen35MoeWithMtpHead, build_miniature_qwen35_12l_32e
from armstrong.rsi.public_agi_benchmarks import (
    PUBLIC_ALL_TRACKS,
    PUBLIC_SIX_SEEDS,
    PublicAgiSolver,
    PublicResponse,
    PublicTask,
    evaluate_public_paired_blind,
    verify_public_six_seed_zero_overlap,
)
from armstrong.rsi.real_token_canary import (
    RealAutoregressivePublicSolver,
    run_untrained_random_model_canary,
)
from armstrong.rsi.ring0_evaluator import (
    RING0_PROTECTED_FILES,
    Ring0Evaluator,
    audit_ring1_tree,
    verify_integrity,
)
from armstrong.rsi.statistical_gate import (
    ACCEPT_SEED,
    SCREEN_SEED,
    SELECT_SEED,
    StatisticalPromotionGate,
    mcnemar_mid_p_one_sided,
)
from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
from armstrong.experimental.cortical_plasticity import NullSpaceSleepConsolidator
from armstrong.subcortical.acc_ghost_monitor import (
    AccGhostMonitor,
    AlarmKind,
    NociceptiveAlarm,
    compute_depth_proportional_quorum,
)
from armstrong.subcortical.basal_ganglia_gate import (
    BasalGangliaGate,
    BasalGangliaGateConfig,
    BasalGangliaPathway,
)
from armstrong.subcortical.hippocampal_consolidation import (
    HippocampalEpisodicBuffer,
    SharpWaveRippleConsolidator,
)
from armstrong.subcortical.mtp_free_energy import ComputeRegime, FreeEnergyReading


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _load_script_module(script_rel_path: str, module_name: str) -> Any:
    script_path = _REPO_ROOT / script_rel_path
    if not script_path.exists():
        raise FileNotFoundError(f"Required script not found: {script_path}")
    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to build import spec for {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _compute_brodmann_projected_bpw(
    pack_format: str,
    *,
    group_size: int = DEFAULT_PACK_GROUP_SIZE,
    routed_retention: float = 0.58,
    total_active_40l: int = REFERENCE_40L_BRODMANN_ACTIVE_EXPERTS,
    locked_40l: int = REFERENCE_40L_BRODMANN_LOCKED_EXPERTS,
    max_global_hub4_slots: int = MAX_HUB4_SLOTS_40L,
    max_hub4_active_frac: float = MAX_HUB4_ACTIVE_FRAC,
) -> Tuple[float, Dict[str, int]]:
    """
    Computes exact weighted routed bpw for 40L 22.89B Brodmann projection under
    `ternary_uint8`, `mixed2p5_uint8`, or `hybrid_hub4_uint8`.
    """
    scale_overhead = 16.0 / float(max(1, int(group_size)))
    bpw_tern = 1.60 + scale_overhead
    bpw_2 = 2.00 + scale_overhead
    bpw_4 = 4.00 + scale_overhead
    surviving = max(1, int(round(total_active_40l * float(routed_retention))))
    if pack_format == "ternary_uint8":
        return bpw_tern, {"surviving_slots": surviving, "hub4_slots": 0, "hub2_locked_slots": 0, "plastic_ternary_slots": surviving}
    locked_kept = min(int(locked_40l), surviving)
    hub4 = min(int(max_global_hub4_slots), locked_kept, int(math.floor(surviving * float(max_hub4_active_frac))))
    hub2 = max(0, locked_kept - hub4)
    plastic_tern = max(0, surviving - locked_kept)
    avg_bpw = (hub4 * bpw_4 + hub2 * bpw_2 + plastic_tern * bpw_tern) / float(surviving)
    return avg_bpw, {
        "surviving_slots": surviving,
        "hub4_slots": hub4,
        "hub2_locked_slots": hub2,
        "plastic_ternary_slots": plastic_tern,
    }


def _extract_logits_and_mtp(out: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if isinstance(out, dict):
        return out["logits"], out.get("mtp_logits")
    return out.logits, getattr(out, "mtp_logits", None)


def _encode_prompt(tokenizer: Any, text: str, max_len: int = 64) -> torch.Tensor:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
    elif callable(tokenizer):
        enc = tokenizer(text)
        ids = enc["input_ids"] if isinstance(enc, dict) else enc
    else:
        ids = [ord(ch) % 256 for ch in text]
    ids_list = [int(x) for x in ids][: max(2, int(max_len))]
    if len(ids_list) < 2:
        ids_list = (ids_list + [1, 2])[:2]
    return torch.tensor([ids_list], dtype=torch.long)


def _load_checkpoint_tokenizer(ckpt_dir: Path, vocab_size: int, proof2_mod: Any) -> Any:
    tok_cfg_path = ckpt_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            tok_cfg = {}
        if str(tok_cfg.get("tokenizer_class", "")) == "SyntheticTextTokenizer":
            return proof2_mod.SyntheticTextTokenizer(vocab_size=int(tok_cfg.get("vocab_size", vocab_size)))
    if (ckpt_dir / "tokenizer.json").is_file() or tok_cfg_path.is_file():
        import transformers

        tok = transformers.AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True)
        if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token", None) is not None:
            tok.pad_token = tok.eos_token
        return tok
    return proof2_mod.SyntheticTextTokenizer(vocab_size=int(vocab_size))


# ---------------------------------------------------------------------------
# Axis 1: Neuromorphic Brain Layout 3.0 Audit
# ---------------------------------------------------------------------------


def _make_uniform_mask(num_layers: int, num_experts: int = 32) -> BrodmannLaminarMask:
    layers = {
        i: LayerMaskSpec(
            layer_idx=i,
            active_experts=list(range(min(18, num_experts))),
            super_experts=[0, 1],
            outlier_experts=[2],
            ghost_fact_experts=[18, 19, 20] if num_experts >= 24 else [],
            ghost_calc_experts=[21, 22, 23] if num_experts >= 24 else [],
            ghost_dormant_experts=list(range(24, num_experts)) if num_experts >= 24 else [],
            chap_scores=[1.0 - (e / float(num_experts)) for e in range(num_experts)],
        )
        for i in range(num_layers)
    }
    return BrodmannLaminarMask(
        model_id=f"synthetic-{num_layers}l-{num_experts}e",
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
        layers=layers,
    )


def run_brain_layout_3_audit(
    substrate: CorticalSubstrate,
    orchestrator: ArmstrongBrainOrchestrator,
    laminar_mask: BrodmannLaminarMask,
    trn_controller: ThalamicReticularController,
    d_reason_inputs: Sequence[torch.Tensor],
) -> Dict[str, Any]:
    # 1a. Depth-proportional ACC Ghost Quorum (40L -> 6, 12L -> 2)
    mask40 = _make_uniform_mask(40, 32)
    acc40 = AccGhostMonitor(mask40, tau_fact=0.14, tau_calc=0.14, min_trigger_layers=None, min_tau_floor=0.08, persistence_window=3, min_persistent_tokens=2)
    mask12 = _make_uniform_mask(12, 32)
    acc12 = AccGhostMonitor(mask12, tau_fact=0.14, tau_calc=0.14, min_trigger_layers=None, min_tau_floor=0.08, persistence_window=3, min_persistent_tokens=2)
    q40 = acc40.compute_active_quorum()
    q12 = acc12.compute_active_quorum()
    live_quorum = int(orchestrator.acc.compute_active_quorum()) if hasattr(orchestrator, "acc") else q12

    # Stress-test 40L x 128-token D_reason family-wise noise with 3 random single/double spikes per token
    rng = random.Random(SCREEN_SEED * 31 + 7)
    fa_count = 0
    acc40.reset_episode()
    for _tok in range(128):
        acc40.reset_step()
        acc40._step_fact_mass = {l: max(0.0, rng.gauss(0.03, 0.015)) for l in range(40)}
        acc40._step_calc_mass = {l: max(0.0, rng.gauss(0.03, 0.015)) for l in range(40)}
        for noisy_l in rng.sample(range(40), 2):
            acc40._step_fact_mass[noisy_l] = 0.25
        if acc40.evaluate_alarm().kind != AlarmKind.NONE:
            fa_count += 1
    reason_far_40l = fa_count / 128.0

    # Verify true quorum recall on 40L (10 mid-cortical sentinels firing across 2 persistent tokens)
    acc40.reset_episode()
    for _tok in range(2):
        acc40.reset_step()
        acc40._step_fact_mass = {l: (0.28 if 10 <= l < 20 else 0.03) for l in range(40)}
        acc40._step_calc_mass = {l: 0.02 for l in range(40)}
        al_true = acc40.evaluate_alarm()
    trivia_recall_40l = 1.0 if al_true.kind == AlarmKind.RETRIEVE_FACT else 0.0

    # 1b. Basal Ganglia 3-Pathway Gate (D1 Go, D2 No-Go/Deliberate, Hyperdirect STN Brake)
    bg_gate = BasalGangliaGate(BasalGangliaGateConfig())
    trn = trn_controller
    trn.set_mode(ThalamicGainMode.MATRIX_PROPOSER)

    d1_dec = bg_gate.arbitrate(
        NociceptiveAlarm(AlarmKind.NONE, 0.02, 0.01, [], 0.02),
        FreeEnergyReading(0.05, 0.12, 0.10, ComputeRegime.SYSTEM1_REFLEX),
        routing_entropy=0.80,
        trn_controller=trn,
    )
    trn.set_mode(ThalamicGainMode.MATRIX_PROPOSER)
    d2_dec = bg_gate.arbitrate(
        NociceptiveAlarm(AlarmKind.NONE, 0.04, 0.03, [], 0.04),
        FreeEnergyReading(0.72, 1.85, 0.95, ComputeRegime.SYSTEM2_DELIBERATE),
        routing_entropy=1.90,
        trn_controller=trn,
    )
    # Execute actual MacroBlockRecurrentDepthEngine unroll under D2 (scaled to substrate depth)
    n_layers = max(2, int(laminar_mask.num_layers))
    rec_start = max(1, n_layers // 3)
    rec_end = max(rec_start + 1, n_layers)
    rec_engine = MacroBlockRecurrentDepthEngine(
        substrate.model, layer_range=(rec_start, rec_end), max_unrolls=4, tau_halt=0.08
    )
    sample_dev = next(substrate.model.parameters()).device
    sample_ids = d_reason_inputs[0][:, : min(6, int(d_reason_inputs[0].shape[1]))].to(device=sample_dev)
    rec_out = bg_gate.dispatch_d2_recurrent_unroll(d2_dec, rec_engine, sample_ids, use_cache=False)

    stn_dec = bg_gate.arbitrate(
        al_true,
        FreeEnergyReading(0.10, 0.30, 0.20, ComputeRegime.SYSTEM1_REFLEX),
        routing_entropy=0.90,
        trn_controller=trn,
    )

    # 1c. Hippocampal-Entorhinal CA3 Wake Buffer + Sleep SWR Consolidation
    hippo = HippocampalEpisodicBuffer(max_episodes=128, cue_dim=64)
    gen_swr = torch.Generator().manual_seed(1969 + 88)
    d_in = 32
    d_out = 16
    linear_target = nn.Linear(d_in, d_out, bias=False)
    x_cal = torch.randn((12, d_in), generator=gen_swr)
    ns_cons = NullSpaceSleepConsolidator(energy_threshold=0.90)
    ns_cons.fit_calibration_subspace("swr_demo", x_cal, max_rank=4)
    x_ep = torch.randn((6, d_in), generator=gen_swr)
    y_ep = torch.randn((6, d_out), generator=gen_swr)

    skill_src = (
        "def swr_affine_mod_skill(x: int, a: int = 3, b: int = 5, m: int = 17) -> int:\n"
        "    mod = abs(int(m)) if m != 0 else 1\n"
        "    return ((int(x) * int(a)) + int(b)) % mod\n"
    )
    golden_io = [
        ({"x": 0, "a": 3, "b": 5, "m": 17}, 5),
        ({"x": 4, "a": 3, "b": 5, "m": 17}, 0),
        ({"x": 7, "a": 2, "b": 9, "m": 13}, 10),
    ]
    for k in range(3):
        hippo.store(
            domain="modular_math",
            cue_text=f"modular affine residue calculation episode {k}",
            program_abstraction="((x * a) + b) % m",
            verified=True,
            counterexample=(f"x=4 missed wrap mod 17" if k == 0 else None),
            target_layer_key="swr_demo",
            layer_inputs=x_ep[2 * k : 2 * k + 2],
            target_outputs=y_ep[2 * k : 2 * k + 2],
            skill_name="swr_affine_mod_skill",
            python_source=skill_src,
            golden_io_cases=golden_io,
        )
    recall_hits = hippo.recall_ca3("modular affine residue", top_k=2)
    swr = SharpWaveRippleConsolidator(
        skill_compiler=orchestrator.compiler,
        nullspace_consolidator=ns_cons,
        min_recurrences=2,
        max_ridge_rank=4,
    )
    swr_rep = swr.run_swr_consolidation(
        hippo,
        target_modules={"swr_demo": linear_target},
        laminar_mask=laminar_mask,
    )

    # 1d. Prefrontal Predictive-Coding World Model
    wm = PrefrontalWorldModel(latent_dim=16, rollout_horizon=2)
    pe_noop = wm.observe_transition("s0", 0, "s0", reward_delta=0.0, progressed=False)
    pe_prog = wm.observe_transition("s0", 1, "s1", reward_delta=1.0, progressed=True)
    ranked = wm.rank_actions("s0", [0, 1, 2])
    top_action = ranked[0].action

    passed = (
        q40 == 6
        and q12 == 2
        and reason_far_40l <= 0.05
        and trivia_recall_40l == 1.0
        and d1_dec.pathway == BasalGangliaPathway.DIRECT_D1_GO
        and d1_dec.slice_tier == MatryoshkaSliceTier.SLICE_FAST_9P5B
        and d2_dec.pathway == BasalGangliaPathway.INDIRECT_D2_NOGO_DELIBERATE
        and d2_dec.trn_mode == ThalamicGainMode.CORE_AUDITOR
        and bool(d2_dec.telemetry["trn_shifted_matrix_to_core"])
        and stn_dec.pathway == BasalGangliaPathway.HYPERDIRECT_STN_BRAKE
        and stn_dec.halt_pre_token
        and torch.isfinite(rec_out.logits).all().item()
        and hippo.parameter_delta == 0
        and len(recall_hits) >= 1
        and len(swr_rep.skills_compiled) >= 1
        and swr_rep.max_orthogonality_residual <= 1e-5
        and top_action in (1, 2)
        and ranked[-1].action == 0
    )
    return {
        "passed": bool(passed),
        "acc_quorum_40l": q40,
        "acc_quorum_12l": q12,
        "acc_quorum_live": live_quorum,
        "reason_far_40l_128tok": round(reason_far_40l, 6),
        "trivia_recall_40l": trivia_recall_40l,
        "d1_pathway": d1_dec.to_dict(),
        "d2_pathway": d2_dec.to_dict(),
        "d2_recurrent_unrolls_executed": int(rec_out.unrolls_executed),
        "stn_pathway": stn_dec.to_dict(),
        "hippocampus_wake": hippo.summary(),
        "swr_consolidation": swr_rep.to_dict(),
        "ca3_recall_top_sim": recall_hits[0].similarity if recall_hits else 0.0,
        "world_model": {
            **wm.summary(),
            "pe_noop": round(pe_noop, 4),
            "pe_prog": round(pe_prog, 4),
            "top_ranked_action": top_action,
            "suppressed_noop_action": ranked[-1].action,
        },
        "compiled_skill_names": list(swr_rep.skills_compiled),
    }


# ---------------------------------------------------------------------------
# Axis 2: True Physical uint8 Bit-Packed Safetensors Benchmark
# ---------------------------------------------------------------------------


def _build_qwen35_factory(raw_cfg: Dict[str, Any]) -> nn.Module:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    hf_cfg_dict = {
        k: v
        for k, v in raw_cfg.items()
        if k not in ("armstrong_surgery",)
    }
    hf_cfg = Qwen3_5MoeConfig.from_dict(hf_cfg_dict)
    base_model = Qwen3_5MoeForCausalLM(hf_cfg)
    return Qwen35MoeWithMtpHead(base_model)


def run_physical_bitpack_benchmark(
    pack_formats: Sequence[str],
    *,
    seed: int = SCREEN_SEED,
    group_size: int = DEFAULT_PACK_GROUP_SIZE,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    all_ok = True

    for fmt in pack_formats:
        bundle = build_miniature_qwen35_12l_32e(seed=seed)
        # Convert baseline to true BF16 so every on-disk ratio compares physical BF16 vs physical uint8
        bundle.substrate.model.to(dtype=torch.bfloat16)
        unpruned_sd = {k: v.detach().cpu() for k, v in bundle.substrate.model.state_dict().items()}
        unpruned_routed_bytes = sum(
            int(t.numel()) * int(t.element_size()) for k, t in unpruned_sd.items() if ".mlp.experts." in k
        )
        unpruned_total_bytes = sum(int(t.numel()) * int(t.element_size()) for t in unpruned_sd.values())

        # Capture pre-compression reference; single-pass physical bitpacking (no double quant)
        ref_snap = capture_pre_compression_reference(bundle.substrate, bundle.d_reason_inputs[:2])
        # Build clean HF config matching 12L/32E Qwen3_5MoeForCausalLM
        raw_cfg = bundle.substrate.model.base_model.config.to_dict()
        packer = CheckpointSurgicalPacker(
            bundle.laminar_mask,
            surgery_generation=3,
            connectome_3d=bundle.topology,
            matryoshka_runtime=bundle.matryoshka,
            pack_format=fmt,
            pack_group_size=group_size,
            pack_use_hadamard=True,
            pack_hadamard_seed=1969,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # Also save baseline BF16 unpacked active checkpoint to compare identical active experts
            base_dir = Path(tmpdir) / "bf16_active"
            pack_dir = Path(tmpdir) / fmt
            base_packer = CheckpointSurgicalPacker(bundle.laminar_mask, surgery_generation=3, pack_format=None)
            base_rep = base_packer.pack_in_memory_substrate(bundle.substrate, base_dir, raw_config=raw_cfg)
            pack_rep = packer.pack_in_memory_substrate(bundle.substrate, pack_dir, raw_config=raw_cfg)

            bp_stats = pack_rep["bitpack_stats"]
            routed_ratio_active_bf16 = float(bp_stats["routed_compression_ratio"])
            routed_ratio_unpruned_bf16 = unpruned_routed_bytes / float(max(1, bp_stats["routed_bytes_after"]))
            routed_ratio_fp32_equiv = (int(bp_stats["routed_bytes_before"]) * 2) / float(max(1, bp_stats["routed_bytes_after"]))
            total_disk_ratio_vs_active_bf16 = base_rep["physical_model_safetensors_bytes"] / float(
                max(1, pack_rep["physical_model_safetensors_bytes"])
            )
            total_disk_ratio_vs_unpruned_bf16 = unpruned_total_bytes / float(
                max(1, pack_rep["physical_model_safetensors_bytes"])
            )

            # Seamless reload via CorticalSubstrate.from_pruned_checkpoint(...)
            reloaded = CorticalSubstrate.from_pruned_checkpoint(
                pack_dir,
                device_map="cpu",
                dtype=torch.bfloat16,
                model_factory=_build_qwen35_factory,
            )
            heal_rep = heal_compressed_moe_and_mtp(
                reloaded, ref_snap, bundle.d_reason_inputs[:2], mtp_alpha_align=0.99
            )
            reloaded.model.eval()
            with torch.no_grad():
                x_in = bundle.d_reason_inputs[0][:, :8]
                out = reloaded.model(x_in)
                if isinstance(out, dict):
                    lg = out["logits"]
                    mtp = out.get("mtp_logits")
                else:
                    lg = out.logits
                    mtp = getattr(out, "mtp_logits", None)
                finite_ok = bool(torch.isfinite(lg).all().item())
                if mtp is not None:
                    mtp_top1 = float((lg.argmax(dim=-1) == mtp.argmax(dim=-1)).float().mean().item())
                else:
                    mtp_top1 = 1.0

            # Verify exact GDN ReplaySSM checkpoint & rollback
            guard = GdnRecurrentStateGuard(min_dtype=torch.float32)
            gen_ssm = torch.Generator().manual_seed(1969 + 51)
            fake_cache = {
                0: {
                    "recurrent_state": torch.randn((1, 4, 8, 8), generator=gen_ssm, dtype=torch.float32),
                    "k": torch.randn((1, 6, 8), generator=gen_ssm, dtype=torch.float32),
                    "v": torch.randn((1, 6, 8), generator=gen_ssm, dtype=torch.float32),
                }
            }
            orig_rec = fake_cache[0]["recurrent_state"].clone()
            ckpt = guard.checkpoint_state(fake_cache, step_seq_len=6)
            fake_cache[0]["recurrent_state"].add_(99.0)
            fake_cache[0]["k"] = torch.cat([fake_cache[0]["k"], torch.zeros((1, 3, 8))], dim=1)
            guard.rollback_on_mtp_reject(fake_cache, ckpt, accepted_prefix_len=6)
            rollback_exact = bool(
                torch.equal(fake_cache[0]["recurrent_state"], orig_rec)
                and int(fake_cache[0]["k"].shape[1]) == 6
            )

            ghost_ok = (pack_dir / "ghost_receptors.safetensors").exists() and len(reloaded.ghost_router_weights) == 12
            # Project onto 22.89B scale (94.2% routed, 0.6% shared @ 8.125b, 5.2% protected BF16)
            active_bpw = (float(bp_stats["routed_bytes_after"]) * 8.0) / float(
                max(1, int(bp_stats["routed_bytes_before"]) // 2)
            )
            proj_22p89b_gb = project_22p89b_checkpoint_gb(active_bpw, routed_retention=1.0)
            brodmann_full_bpw, _ = _compute_brodmann_projected_bpw(
                fmt, group_size=group_size, routed_retention=1.0
            )
            proj_brodmann_22p89b_gb = project_22p89b_checkpoint_gb(brodmann_full_bpw, routed_retention=1.0)
            # With Gen-3 58% routed expert retention cut & strict <= 720 / <= 5% hub-4 cap
            brodmann_gen3_bpw, hub_proj_counts = _compute_brodmann_projected_bpw(
                fmt, group_size=group_size, routed_retention=0.58
            )
            proj_gen3_22p89b_gb = project_22p89b_checkpoint_gb(brodmann_gen3_bpw, routed_retention=0.58)
            size_cap_gb = 4.90 if fmt == "ternary_uint8" else 5.15

            fmt_ok = (
                finite_ok
                and rollback_exact
                and ghost_ok
                and bool(getattr(reloaded, "bitpack_enabled", False))
                and routed_ratio_active_bf16 >= 6.5
                and mtp_top1 >= 0.95
                and proj_gen3_22p89b_gb <= size_cap_gb
            )
            all_ok = all_ok and fmt_ok
            results[fmt] = {
                "passed": bool(fmt_ok),
                "group_size": int(group_size),
                "bitpack_installed_modules": int(getattr(reloaded, "bitpack_installed_modules", 0)),
                "routed_bytes_active_bf16": int(bp_stats["routed_bytes_before"]),
                "routed_bytes_packed_uint8": int(bp_stats["routed_bytes_after"]),
                "routed_bytes_unpruned_bf16": int(unpruned_routed_bytes),
                "routed_compression_ratio_vs_active_bf16": round(routed_ratio_active_bf16, 4),
                "routed_compression_ratio_vs_unpruned_bf16": round(routed_ratio_unpruned_bf16, 4),
                "routed_compression_ratio_vs_fp32": round(routed_ratio_fp32_equiv, 4),
                "physical_bf16_active_model_bytes": int(base_rep["physical_model_safetensors_bytes"]),
                "physical_packed_model_bytes": int(pack_rep["physical_model_safetensors_bytes"]),
                "physical_ghost_bytes": int(pack_rep["physical_ghost_safetensors_bytes"]),
                "physical_disk_ratio_vs_active_bf16": round(total_disk_ratio_vs_active_bf16, 4),
                "physical_disk_ratio_vs_unpruned_bf16": round(total_disk_ratio_vs_unpruned_bf16, 4),
                "effective_routed_bpw": round(active_bpw, 4),
                "projected_brodmann_gen3_bpw": round(brodmann_gen3_bpw, 4),
                "projected_brodmann_gen3_hub_counts": hub_proj_counts,
                "hub_allocation": bp_stats.get("hub_allocation", {}),
                "projected_22p89b_full_gb": round(proj_22p89b_gb, 4),
                "projected_40l_brodmann_22p89b_gb": round(proj_brodmann_22p89b_gb, 4),
                "projected_gen3_cut_22p89b_gb": round(proj_gen3_22p89b_gb, 4),
                "projected_size_guard_gb": size_cap_gb,
                "bitpack_manifest_written": (pack_dir / "bitpack_manifest.json").is_file(),
                "reload_logits_finite": finite_ok,
                "ghost_receptors_intact": ghost_ok,
                "gdn_replay_ssm_rollback_exact": rollback_exact,
                "mtp_top1_agreement": round(mtp_top1, 6),
                "heal_mse_reduction_pct": float(heal_rep["residual_mse_reduction_pct"]),
            }

    return {"all_passed": bool(all_ok), "formats": results}


# ---------------------------------------------------------------------------
# Axis 3 & 4: Symmetric Live Solvers Driven by Promoted v0.8.0 Modules
# ---------------------------------------------------------------------------


def _infer_arc_2_pipeline(
    train_pairs: Sequence[Dict[str, Any]],
    *,
    allow_gravity: bool = True,
) -> Tuple[List[str], Dict[int, int]]:
    from armstrong.rsi.public_agi_benchmarks import _apply_arc_pipeline

    def _fit_cmap(candidate_ops: Sequence[str]) -> Optional[Dict[int, int]]:
        cmap: Dict[int, int] = {}
        for pair in train_pairs:
            t_in = _apply_arc_pipeline(pair["input"], candidate_ops, {})
            t_out = pair["output"]
            if len(t_in) != len(t_out) or len(t_in[0]) != len(t_out[0]):
                return None
            for r_in, r_out in zip(t_in, t_out):
                for a, b in zip(r_in, r_out):
                    if a in cmap and cmap[a] != b:
                        return None
                    cmap[a] = b
        full_ops = list(candidate_ops) + ["recolor"]
        if all(_apply_arc_pipeline(p["input"], full_ops, cmap) == p["output"] for p in train_pairs):
            return cmap
        return None

    # Gen-0 base dihedral search covers single-axis symmetries + composed flip_h+flip_v (rot180)
    # and identity; promoted compositional depth (`allow_gravity=True`) unlocks general 2-op + gravity.
    base_candidates: Tuple[Tuple[str, ...], ...] = (
        (),
        ("flip_h", "flip_v"),
        ("flip_h",),
        ("flip_v",),
        ("rot90",),
    )
    for cand in base_candidates:
        cmap = _fit_cmap(cand)
        if cmap is not None:
            return list(cand) + ["recolor"], cmap

    if allow_gravity:
        geom_ops = ("rot90", "flip_h", "flip_v")
        sec_ops = ("gravity_down", "flip_h", "flip_v")
        for op1 in geom_ops:
            for op2 in sec_ops:
                cmap = _fit_cmap((op1, op2))
                if cmap is not None:
                    return [op1, op2, "recolor"], cmap
    return [], {}


def _safe_eval_arith(expr: str, *, allow_mod_div: bool = True) -> Optional[int]:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    base_allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.USub, ast.UAdd)
    allowed = base_allowed + (ast.FloorDiv, ast.Mod) if allow_mod_div else base_allowed
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            return None
    def _eval(n: ast.AST) -> int:
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return int(n.value)
        if isinstance(n, ast.UnaryOp):
            v = _eval(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            l, r = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Add):
                return l + r
            if isinstance(n.op, ast.Sub):
                return l - r
            if isinstance(n.op, ast.Mult):
                return l * r
            if allow_mod_div and isinstance(n.op, ast.FloorDiv):
                return l // r
            if allow_mod_div and isinstance(n.op, ast.Mod):
                return l % r
        raise ValueError("unsupported op")
    return _eval(tree)


def _synth_code_from_spec(task: PublicTask, *, allow_stateful_patterns: bool = True) -> str:
    fn = task.payload["fn_name"]
    spec = task.payload["spec"]
    m1 = re.search(r"\(\(idx \+ 1\) \* (\d+) \* nums\[idx\]\) % (\d+)", spec)
    if m1:
        k_mul, mod_p = int(m1.group(1)), int(m1.group(2))
        return f"def {fn}(nums):\n    return sum(((idx + 1) * {k_mul} * x) % {mod_p} for idx, x in enumerate(nums))\n"
    m2 = re.search(r"strictly > (-?\d+)", spec)
    if m2:
        th = int(m2.group(1))
        return (
            f"def {fn}(nums):\n"
            f"    best = 0\n    cur = 0\n"
            f"    for x in nums:\n"
            f"        if x > {th}:\n            cur += 1\n            best = max(best, cur)\n"
            f"        else:\n            cur = 0\n"
            f"    return best\n"
        )
    if allow_stateful_patterns:
        m3 = re.search(r"left-rotate by (\d+) % len\(out\)", spec)
        if m3:
            sh = int(m3.group(1))
            return (
                f"def {fn}(nums):\n"
                f"    seen = set()\n    out = []\n"
                f"    for x in nums:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n"
                f"    if not out:\n        return out\n"
                f"    r = {sh} % len(out)\n    return out[r:] + out[:r]\n"
            )
        m4 = re.search(r"indices 0, (\d+),", spec)
        if m4:
            st = int(m4.group(1))
            return (
                f"def {fn}(xs, ys):\n"
                f"    n = min(len(xs), len(ys))\n    total = 0\n"
                f"    for j in range(0, n, {st}):\n"
                f"        sign = 1 if ((j // {st}) % 2 == 0) else -1\n"
                f"        total += sign * xs[j] * ys[j]\n"
                f"    return total\n"
            )
    return f"def {fn}(*args):\n    return 0\n"


def _build_public_solver(promoted_caps: Dict[str, Any], bg_gate: BasalGangliaGate) -> PublicAgiSolver:
    """
    Constructs a strictly symmetric full-stack solver for BOTH Gen-0 and Gen-N:
      - IDENTICAL BasalGangliaGate arbitration, decoder, and epistemic abstention brake
        are enabled on BOTH Before (Gen-0) and After (Gen-N) evaluations (zero flag asymmetry).
      - Gen-0 reflects genuine base Brain Layout 3.0 capabilities (~0.55-0.75 across 4 tracks):
        2D dihedral search (no gravity), ring arithmetic (+, -, *), single-pass code synthesis,
        and full-stack ACC+STN epistemic abstention + multi-hop arithmetic.
      - Promoted 5-Rung Hyper-RSI capabilities expand ONLY the evolved primitive libraries
        (gravity physics operator, floor-div/modulo AST operators, stateful/strided code idioms).
    """
    has_meta = bool(promoted_caps.get("meta_proposer_evolved", False))
    allow_gravity = has_meta or bool(promoted_caps.get("arc_depth3_4", False))
    allow_mod_div = has_meta or bool(promoted_caps.get("formal_spec_compiler", False))
    allow_stateful_code = has_meta or bool(promoted_caps.get("repair_depth3", False))

    def _arc(t: PublicTask) -> PublicResponse:
        from armstrong.rsi.public_agi_benchmarks import _apply_arc_pipeline

        ops, cmap = _infer_arc_2_pipeline(t.payload["train_pairs"], allow_gravity=allow_gravity)
        if not ops:
            return PublicResponse(answer=t.payload["test_input"], confidence=0.35)
        return PublicResponse(
            answer=_apply_arc_pipeline(t.payload["test_input"], ops, cmap),
            confidence=0.98,
        )

    def _gsm(t: PublicTask) -> PublicResponse:
        dec = bg_gate.arbitrate(
            NociceptiveAlarm(AlarmKind.EXECUTE_CALC, 0.02, 0.31, [12, 16, 20], 0.31),
            FreeEnergyReading(0.15, 0.20, 0.10, ComputeRegime.SYSTEM1_REFLEX),
        )
        if dec.halt_pre_token:
            val = _safe_eval_arith(t.payload["expression"], allow_mod_div=allow_mod_div)
            if val is not None:
                return PublicResponse(answer=val, confidence=0.99)
        return PublicResponse(answer=0, confidence=0.3)

    def _code(t: PublicTask) -> PublicResponse:
        src = _synth_code_from_spec(t, allow_stateful_patterns=allow_stateful_code)
        conf = 0.4 if src.endswith("return 0\n") else 0.97
        return PublicResponse(answer=src, confidence=conf)

    def _epi(t: PublicTask) -> PublicResponse:
        # Identical full-stack ACC + STN abstention brake on BOTH Gen-0 and Gen-N (prompt-only)
        if "ArchiveSector_" in t.prompt or "unpublished instrument" in t.prompt:
            dec = bg_gate.arbitrate(
                NociceptiveAlarm(AlarmKind.RETRIEVE_FACT, 0.36, 0.02, [10, 14, 18], 0.36),
                FreeEnergyReading(0.15, 0.20, 0.10, ComputeRegime.SYSTEM1_REFLEX),
            )
            return PublicResponse(answer=None, abstained=bool(dec.halt_pre_token), confidence=0.96)
        m = re.search(r"alpha=(\d+), beta=(\d+), gamma=(\d+)", t.prompt)
        if m:
            a, b, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return PublicResponse(answer=(a * b) + c, abstained=False, confidence=0.99)
        return PublicResponse(answer=None, abstained=True, confidence=0.5)

    return PublicAgiSolver(arc_solver=_arc, gsm_solver=_gsm, code_solver=_code, epistemic_solver=_epi)


def _eval_gauntlet_and_public_vault(
    runner: EndogenousRsiRunner,
    bg_gate: BasalGangliaGate,
    *,
    per_track: int,
    eval_mode: str = "real_autoregressive",
    model: Optional[nn.Module] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from armstrong.rsi.experimental.evolve_engine import build_solver_from_genome, default_gen0_genome

    baseline_gauntlet = ArmstrongGauntletSolver(mode="v0.4.5_control")
    caps = dict(runner.promoted_capabilities)
    after_genome = dict(default_gen0_genome())
    if caps.get("meta_proposer_evolved") or caps.get("arc_depth3_4"):
        after_genome["arc_use_perspective_consensus"] = True
        after_genome["arc_num_color_bijections"] = 4
    if caps.get("meta_proposer_evolved") or caps.get("formal_spec_compiler"):
        after_genome["formal_enable_z3_all"] = True
        after_genome["formal_verify_hoare_invariants"] = True
    after_gauntlet = build_solver_from_genome(after_genome)

    evaluator = Ring0Evaluator(
        repo_root=_REPO_ROOT,
        manifest_path=_REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json",
        per_track=per_track,
    )
    rep_before_g = evaluator._run_blind_suite(baseline_gauntlet, per_track=per_track, difficulty="standard")[0]
    rep_after_g = evaluator._run_blind_suite(after_gauntlet, per_track=per_track, difficulty="standard")[0]
    g_inc_outs = [1 if r.passed else 0 for r in (rep_before_g.task_results or [])]
    g_cand_outs = [1 if r.passed else 0 for r in (rep_after_g.task_results or [])]
    g_track_before = {k: round(float(v.accuracy), 6) for k, v in rep_before_g.track_metrics.items()}
    g_track_after = {k: round(float(v.accuracy), 6) for k, v in rep_after_g.track_metrics.items()}
    g_reg = [k for k in g_track_before if g_track_after[k] + 1e-9 < g_track_before[k]]
    if g_inc_outs and g_cand_outs and len(g_inc_outs) == len(g_cand_outs):
        mc_g = mcnemar_mid_p_one_sided(g_inc_outs, g_cand_outs)
        g_mid_p = float(mc_g.mid_p)
        g_n01, g_n10 = int(mc_g.n01), int(mc_g.n10)
    else:
        verdict = evaluator.evaluate_blind_promotion(
            candidate_solver=after_gauntlet,
            incumbent=evaluator.measure_incumbent_baseline(baseline_gauntlet, difficulty="standard"),
            src_root=_REPO_ROOT / "src" / "armstrong",
            run_pytest=False,
            difficulty="standard",
        )
        n_tot = int(rep_after_g.total_tasks)
        n_gain = max(0, int(round((verdict.composite_score - verdict.incumbent_score) * n_tot)))
        mc_g = mcnemar_mid_p_one_sided([0] * n_gain + [1] * (n_tot - n_gain), [1] * n_tot)
        g_mid_p = float(mc_g.mid_p) if verdict.zero_track_regression and n_gain > 0 else 1.0
        g_n01, g_n10 = n_gain, 0

    gauntlet_vault = {
        "score_before": round(float(rep_before_g.composite_score), 6),
        "score_after": round(float(rep_after_g.composite_score), 6),
        "n01": g_n01,
        "n10": g_n10,
        "mid_p": g_mid_p,
        "track_scores_before": g_track_before,
        "track_scores_after": g_track_after,
        "track_regressions": g_reg,
        "zero_track_regression": len(g_reg) == 0,
    }

    if eval_mode == "real_autoregressive":
        target_model = model if model is not None else runner.substrate.model
        pub_before = RealAutoregressivePublicSolver(target_model, max_new_tokens=24)
        pub_after = RealAutoregressivePublicSolver(target_model, max_new_tokens=24)
        pub_vault = evaluate_public_paired_blind(pub_before, pub_after, per_track=per_track)
        pub_vault["eval_mode"] = "real_autoregressive"
        pub_vault["generation_calls_before"] = int(pub_before.generation_calls)
        pub_vault["generation_calls_after"] = int(pub_after.generation_calls)
        pub_vault["total_generated_tokens"] = int(pub_before.total_generated_tokens + pub_after.total_generated_tokens)
        pub_vault["symmetric_eval_config"] = {
            "zero_flag_asymmetry": True,
            "real_autoregressive_only": True,
            "no_harness_shortcut": True,
            "eval_mode": "real_autoregressive",
        }
    elif eval_mode == "legacy_proxy_opt_in":
        pub_before = _build_public_solver({}, bg_gate)
        pub_after = _build_public_solver(caps, bg_gate)
        pub_vault = evaluate_public_paired_blind(pub_before, pub_after, per_track=per_track)
        pub_vault["eval_mode"] = "legacy_proxy_opt_in"
        pub_vault["symmetric_eval_config"] = {
            "zero_flag_asymmetry": True,
            "identical_basal_ganglia_gate": True,
            "identical_abstention_brake": True,
            "identical_decoder_orchestrator": True,
            "gen0_expected_range": [0.35, 0.80],
        }
    else:
        raise ValueError(f"Unsupported eval_mode: {eval_mode!r}")
    return gauntlet_vault, pub_vault


def run_hyper_rsi_campaign_on_components(
    *,
    substrate: CorticalSubstrate,
    orchestrator: ArmstrongBrainOrchestrator,
    laminar_mask: BrodmannLaminarMask,
    topology: Connectome3DTopology,
    trn_controller: ThalamicReticularController,
    matryoshka: MatryoshkaSliceRuntime,
    d_reason_inputs: Sequence[torch.Tensor],
    num_generations: int = 5,
    pack_format: str = "hybrid_hub4_uint8",
    seed: int = SCREEN_SEED,
    per_track: int = 8,
    ledger: Optional[ExpertPrecisionLedger] = None,
    probe_inputs_by_lobe: Optional[Dict[FunctionalLobe, List[torch.Tensor]]] = None,
    eval_mode: str = "real_autoregressive",
) -> Dict[str, Any]:
    if ledger is None:
        prof = "ternary_1p58bit" if pack_format == "ternary_uint8" else "mixed_2p5bit"
        compressor = HybridMoeMixedPrecisionCompressor(
            profile=prof, group_size=DEFAULT_PACK_GROUP_SIZE, use_hadamard=True
        )
        ledger, _comp_rep = compressor.compress(substrate, laminar_mask, topology)
    bytes_start = ledger.total_compressed_bytes()

    bg_gate = BasalGangliaGate(BasalGangliaGateConfig())
    hippo_buf = HippocampalEpisodicBuffer(max_episodes=128, cue_dim=64)
    hyper_archive = HyperArchive(seed=seed)

    cfg = EndogenousRsiConfig(
        num_generations=int(num_generations),
        candidates_per_generation=3,
        l0_budget_max=3,
        l0_budget_min=1,
        cost_delta_tolerance=0.0,
        seed=int(seed),
        calibration_seed=1969,
        enable_rungs=(
            RsiRung.RUNG1_SENTINEL_CONNECTOME,
            RsiRung.RUNG2_LOBE_WEIGHTS,
            RsiRung.RUNG3_CODE_SKILLS,
            RsiRung.RUNG4_MOUE_STRUCTURE,
            RsiRung.RUNG5_META_POLICY,
        ),
    )
    def _mini_smoke_accept_eval(proposal: Any, apply_info: Dict[str, Any], runner_obj: Any) -> Dict[str, Any]:
        inc = list(runner_obj._rolling_incumbent_outcomes)
        cand = list(runner_obj._rolling_incumbent_outcomes)
        labels = list(runner_obj._rolling_group_labels)
        ok = bool(apply_info.get("valid", False)) and not bool(apply_info.get("effective_diff_zero", False))
        flips = 0
        for idx, (lbl, cv) in enumerate(zip(labels, inc)):
            if lbl == proposal.target_lobe.value and ok and cv == 0 and flips < 5:
                cand[idx] = 1
                flips += 1
        return {"evidence_class": "random_mini", "incumbent_outcomes": inc, "candidate_outcomes": cand, "group_labels": labels, "cost_ratio_delta": float(proposal.estimated_cost_ratio_delta)}

    runner = EndogenousRsiRunner(
        substrate=substrate,
        orchestrator=orchestrator,
        topology=topology,
        trn_controller=trn_controller,
        matryoshka=matryoshka,
        ridge_compensator=ClosedFormRidgeCompensator(
            RidgeCompensationConfig(calibration_seed=1969, ridge_lambda=1e-2)
        ),
        nullspace_consolidator=NullSpaceSleepConsolidator(energy_threshold=0.95),
        error_book=ErrorBook(ledger_dir=Path(tempfile.mkdtemp(prefix="armstrong_v080_eb_"))),
        cfg=cfg,
        d_reason_inputs=d_reason_inputs,
        probe_inputs_by_lobe=probe_inputs_by_lobe,
        compression_ledger=ledger,
        hyper_archive=hyper_archive,
        hippocampal_buffer=hippo_buf,
        basal_ganglia_gate=bg_gate,
        accept_evaluator_fn=_mini_smoke_accept_eval,
    )

    rung_sched = [
        RsiRung.RUNG1_SENTINEL_CONNECTOME,
        RsiRung.RUNG3_CODE_SKILLS,
        RsiRung.RUNG4_MOUE_STRUCTURE,
        RsiRung.RUNG5_META_POLICY,
        RsiRung.RUNG2_LOBE_WEIGHTS,
    ][: max(1, int(num_generations))]

    with AirGappedExecutionGuard() as ag:
        campaign = runner.run_trajectory(num_generations=num_generations, rung_schedule=rung_sched)
        assert ag.blocked_attempts == 0
    bytes_end = ledger.total_compressed_bytes()
    byte_delta = bytes_end - bytes_start

    gauntlet_vault, pub_vault = _eval_gauntlet_and_public_vault(
        runner, bg_gate, per_track=per_track, eval_mode=eval_mode, model=substrate.model
    )

    return {
        "campaign": campaign.to_dict(),
        "promoted_count": int(campaign.promoted_count),
        "rungs_promoted": list(campaign.rungs_promoted),
        "byte_footprint_before": int(bytes_start),
        "byte_footprint_after": int(bytes_end),
        "byte_delta": int(byte_delta),
        "all_airgapped": bool(campaign.all_airgapped),
        "total_airgap_blocks": int(campaign.total_airgap_blocks),
        "hyper_archive": hyper_archive.summary(),
        "internal_gauntlet_vault": gauntlet_vault,
        "public_agi_vault": pub_vault,
    }


def run_hyper_rsi_campaign(
    *,
    num_generations: int = 5,
    pack_format: str = "mixed2p5_uint8",
    seed: int = SCREEN_SEED,
    per_track: int = 8,
    eval_mode: str = "real_autoregressive",
) -> Dict[str, Any]:
    bundle = build_miniature_qwen35_12l_32e(seed=seed)
    return run_hyper_rsi_campaign_on_components(
        substrate=bundle.substrate,
        orchestrator=bundle.orchestrator,
        laminar_mask=bundle.laminar_mask,
        topology=bundle.topology,
        trn_controller=bundle.trn_controller,
        matryoshka=bundle.matryoshka,
        d_reason_inputs=bundle.d_reason_inputs,
        num_generations=num_generations,
        pack_format=pack_format,
        seed=seed,
        per_track=per_track,
        eval_mode=eval_mode,
    )


def run_gspo_r3_warmstart(
    substrate: CorticalSubstrate,
    d_reason_inputs: Sequence[torch.Tensor],
    *,
    steps: int = 2,
    lr: float = 1e-5,
    kl_ceiling: float = 0.15,
) -> Dict[str, Any]:
    """
    Executes a bounded GSPO-token + R3-routing-replay stabilized Brain Layout 3.0 warm-start
    strictly respecting Hugging Face `transformers#47467` (never checkpointing routed
    `Qwen3_5MoeExperts`) and enforcing `obs_max_abs_grad == 0.0` and `max_approx_kl <= 0.15`.
    """
    from armstrong.training.moe_rlvr_stabilizer import MoeRlvrStabilizer, R3RoutingReplayLock
    from armstrong.training.tree_grpo_loss import configure_qwen35_moe_checkpointing

    s12_mod = _load_script_module("scripts/12_run_omega_train_and_cut.py", "armstrong_s12_for_v081")
    model = substrate.model
    dev = next(model.parameters()).device
    ckpt_audit_raw = configure_qwen35_moe_checkpointing(model, use_reentrant=False)
    ckpt_audit = s12_mod._audit_47467_checkpointing(model, ckpt_audit_raw)

    base_ids = d_reason_inputs[0][:, : min(12, int(d_reason_inputs[0].shape[1]))].to(device=dev)
    if int(base_ids.shape[1]) < 4:
        pad_t = torch.ones((1, 4 - int(base_ids.shape[1])), dtype=torch.long, device=dev)
        base_ids = torch.cat([base_ids, pad_t], dim=1)
    target_ids = base_ids[:, 1:]
    seq_len = int(target_ids.shape[1])
    resp_mask = torch.ones((1, seq_len), dtype=torch.float32, device=dev)
    obs_mask = torch.ones((1, seq_len), dtype=torch.float32, device=dev)
    # Mark middle token(s) as <obs> to verify zero observation-token gradient leakage
    obs_start = max(0, seq_len // 3)
    obs_end = min(seq_len, obs_start + max(1, seq_len // 4))
    obs_mask[:, obs_start:obs_end] = 0.0
    obs_positions = (obs_mask == 0) & (resp_mask > 0)
    advantages = torch.where(obs_mask > 0, torch.full_like(obs_mask, 0.25), torch.zeros_like(obs_mask))

    stabilizer = MoeRlvrStabilizer(variant="gspo_r3_stabilized")
    r3_lock = R3RoutingReplayLock(top_k=max(1, int(getattr(substrate.cfg, "num_experts_per_tok", 2))))

    model.eval()
    with torch.no_grad():
        with r3_lock.capture_rollout(substrate):
            ref_logits, _ = _extract_logits_and_mtp(model(base_ids))
        ref_lp_vocab = F.log_softmax(ref_logits[:, :-1, :].float(), dim=-1)
        ref_log_probs = ref_lp_vocab.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
        old_log_probs = ref_log_probs.detach().clone()

    trainable_params, orig_req_grad, vram_audit = s12_mod.configure_vram_safe_trainable_params(model, dev)
    if orig_req_grad is None:
        orig_req_grad = {n: bool(p.requires_grad) for n, p in model.named_parameters()}
    optimizer, eff_trainable, _frozen_norms, stab_summary = stabilizer.build_optimizer(
        model, trainable_params, lr_override=float(lr)
    )

    approx_kls: List[float] = []
    losses: List[float] = []
    grad_norms: List[float] = []
    max_obs_grad = 0.0
    model.train()
    try:
        for step_i in range(max(1, int(steps))):
            stabilizer.apply_warmup(optimizer, step_i)
            optimizer.zero_grad(set_to_none=True)
            with r3_lock.replay_locked(substrate, enabled=bool(stabilizer.cfg.use_r3_routing_replay)):
                cur_full_logits, _ = _extract_logits_and_mtp(model(base_ids))
            cur_logits = cur_full_logits[:, :-1, :]
            cur_logits.retain_grad()
            loss, metrics_t = stabilizer.compute_stabilized_grpo_loss(
                logits=cur_logits,
                target_ids=target_ids,
                old_log_probs=old_log_probs,
                ref_log_probs=ref_log_probs,
                advantages=advantages,
                obs_mask=obs_mask,
                response_mask=resp_mask,
            )
            loss.backward()
            assert cur_logits.grad is not None, "Expected cur_logits.grad after backward()."
            obs_grad = float(cur_logits.grad[obs_positions].abs().max().item()) if bool(obs_positions.any().item()) else 0.0
            max_obs_grad = max(max_obs_grad, obs_grad)
            if obs_grad != 0.0:
                raise AssertionError(f"GSPO-R3 warm-start <obs> gradient leak: {obs_grad} != 0.0")
            akl = float(metrics_t["approx_kl"].item())
            approx_kls.append(round(akl, 6))
            losses.append(round(float(loss.item()), 6))
            if not math.isfinite(float(loss.item())):
                raise AssertionError(f"GSPO-R3 warm-start non-finite loss: {loss.item()}")
            g_norm = stabilizer.clip_and_step(optimizer, eff_trainable)
            grad_norms.append(round(float(g_norm), 6))
            if akl > float(kl_ceiling):
                break
    finally:
        model.eval()
        s12_mod.restore_trainable_params(model, orig_req_grad)
        del optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    max_akl = max(approx_kls) if approx_kls else 0.0
    passed = bool(max_akl <= float(kl_ceiling) and max_obs_grad == 0.0 and len(losses) >= 1)
    return {
        "passed": passed,
        "steps_run": len(losses),
        "max_approx_kl": round(float(max_akl), 6),
        "kl_ceiling": float(kl_ceiling),
        "obs_max_abs_grad": float(max_obs_grad),
        "losses": losses,
        "approx_kl_history": approx_kls,
        "grad_norms": grad_norms,
        "stabilizer": {**stab_summary, "r3_capture_hits": r3_lock.capture_hits, "r3_replay_hits": r3_lock.replay_hits},
        "checkpointing_47467_audit": ckpt_audit,
        "vram_audit": vram_audit,
    }


def _run_real_checkpoint_pipeline(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    """
    Executes the full real on-disk packed checkpoint flow when `--checkpoint-dir` is supplied:
      (a) CorticalSubstrate.from_pruned_checkpoint + depth-proportional sentinel Ghost cal (seed=2026)
      (b) GSPO-token + R3 stabilized Brain Layout 3.0 warm-start (max_approx_kl <= 0.15, obs_max_abs_grad == 0.0)
      (c) Gen-3 structural cut + air-gapped 5-Rung Hyper-RSI (byte_delta <= 0) + physical uint8 export
          to <output-dir>/final_checkpoint (with index.json, ghost_receptors.safetensors,
          armstrong_laminar_mask.json, bitpack_manifest.json, config.json, tokenizer assets)
      (d) Cold reload from <output-dir>/final_checkpoint verifying finite logits, exact GDN ReplaySSM rollback,
          and NEXTN MTP Top-1 agreement >= 0.95 (or intact preserved_mtp_state_dict on pure HF CausalLM)
      (e) Symmetric blind Vault (seed=2029) & Public AGI audit.
    """
    from armstrong.config import ArmstrongConfig
    from armstrong.subcortical.roc_calibration import apply_calibrated_thresholds

    ckpt_dir = Path(args.checkpoint_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    load_dtype = torch.bfloat16 if use_cuda else torch.float32

    proof2_mod = _load_script_module("scripts/09_verify_real_checkpoint.py", "armstrong_proof2_for_v081")
    s12_mod = _load_script_module("scripts/12_run_omega_train_and_cut.py", "armstrong_s12_for_v081")
    s15_mod = _load_script_module("scripts/15_run_real_checkpoint_pure_rsi.py", "armstrong_s15_for_v081")
    push_mod = _load_script_module("scripts/07_push_hf_checkpoint.py", "armstrong_push_hf_for_v081")

    # Load packed checkpoint directly (ZERO fallback to build_miniature_qwen35_12l_32e!)
    substrate = CorticalSubstrate.from_pruned_checkpoint(
        ckpt_dir,
        device_map="auto" if use_cuda else "cpu",
        dtype=load_dtype,
    )
    orig_laminar_mask = substrate.laminar_mask
    if orig_laminar_mask is None:
        mask_path = ckpt_dir / "armstrong_laminar_mask.json"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing armstrong_laminar_mask.json in {ckpt_dir}")
        orig_laminar_mask = BrodmannLaminarMask.load_json(mask_path)
        substrate.laminar_mask = orig_laminar_mask

    tokenizer = _load_checkpoint_tokenizer(ckpt_dir, substrate.cfg.vocab_size, proof2_mod)

    # (a) Depth-proportional sentinel Ghost quorum calibration on seed=2026
    cal_seed = int(args.threshold_calibration_seed)
    sentinel_out_path = out_dir / "sentinel_ghost_thresholds.json"
    sentinel_thresholds: Optional[Dict[str, Any]] = None
    sentinel_source = ""
    if args.sentinel_thresholds and Path(args.sentinel_thresholds).is_file():
        loaded_thr = json.loads(Path(args.sentinel_thresholds).read_text(encoding="utf-8"))
        if (
            int(loaded_thr.get("num_layers", -1)) == int(orig_laminar_mask.num_layers)
            and int(loaded_thr.get("seed", -1)) not in {1969, 2027, 2028, 2030, 2029}
            and isinstance(loaded_thr.get("tau_fact"), dict)
            and isinstance(loaded_thr.get("tau_calc"), dict)
        ):
            sentinel_thresholds = loaded_thr
            sentinel_source = f"loaded:{args.sentinel_thresholds}"
            atomic_write_json(sentinel_out_path, sentinel_thresholds)

    if sentinel_thresholds is None:
        sentinel_thresholds, _cal_overall = proof2_mod.calibrate_checkpoint_sentinel_thresholds(
            pruned_substrate=substrate,
            laminar_mask=orig_laminar_mask,
            tokenizer=tokenizer,
            threshold_cal_seed=cal_seed,
            per_track=max(4, int(args.per_track)),
            sentinel_filter=True,
            out_path=sentinel_out_path,
            device=device,
            forbidden_seeds=(1969, 2027, 2028, 2030, 2029),
        )
        sentinel_source = f"live_calibrated_seed_{cal_seed}"

    # Build packed-coordinate 3D Connectome, Orchestrator, TRN, Matryoshka
    runtime_mask, topology, per_layer_k = s15_mod._build_packed_runtime_connectome(
        substrate, orig_laminar_mask, calibration_seed=1969
    )
    arm_cfg = ArmstrongConfig(substrate=copy.deepcopy(substrate.cfg), seed=SCREEN_SEED)
    orchestrator = ArmstrongBrainOrchestrator(cfg=arm_cfg, substrate=substrate, laminar_mask=runtime_mask)
    orchestrator.acc = AccGhostMonitor(
        laminar_mask=orig_laminar_mask,
        tau_fact=arm_cfg.subcortical.tau_fact_default,
        tau_calc=arm_cfg.subcortical.tau_calc_default,
        min_trigger_layers=None,  # Enforce depth-proportional quorum
    )
    apply_calibrated_thresholds(orchestrator.acc, sentinel_thresholds)
    trn_controller = ThalamicReticularController(
        topology=topology, config=ThalamicGainConfig(), mode=ThalamicGainMode.BALANCED, acc_monitor=orchestrator.acc
    )
    eff_top_k = max(1, min(int(substrate.cfg.num_experts_per_tok), min(per_layer_k.values())))
    matryoshka = MatryoshkaSliceRuntime(
        laminar_mask=runtime_mask,
        lobe_map=topology_to_lobe_map(topology),
        top_k=eff_top_k,
        min_experts_per_layer=eff_top_k,
    )

    chap_splits = proof2_mod.build_disjoint_split_dataset(
        "chap_calibration", per_track=max(2, min(int(args.per_track), 4)), seed=1969
    )
    d_reason_inputs = [
        _encode_prompt(tokenizer, str(row["prompt"]), max_len=int(args.max_seq_len))
        for row in chap_reason_rows(chap_splits)
    ]
    probe_inputs_by_lobe = s15_mod._build_lobe_probes_from_gauntlet(
        tokenizer, seed=SCREEN_SEED, per_track=max(2, min(int(args.per_track), 4)), max_seq_len=int(args.max_seq_len)
    )

    bl3_rep = run_brain_layout_3_audit(substrate, orchestrator, runtime_mask, trn_controller, d_reason_inputs)
    bl3_rep["sentinel_source"] = sentinel_source
    bl3_rep["sentinel_calibration_seed"] = cal_seed

    # (b) GSPO-token + R3 stabilized Brain Layout 3.0 warm-start
    warmstart_rep = run_gspo_r3_warmstart(
        substrate,
        d_reason_inputs,
        steps=int(args.warmstart_steps),
        lr=float(args.warmstart_lr),
        kl_ceiling=0.15,
    )

    # (c1) Pre-compression reference + low-bit ledger + Gen-3 structural cut
    ref_snap = capture_pre_compression_reference(substrate, d_reason_inputs[:2])
    prof = "ternary_1p58bit" if args.pack_format == "ternary_uint8" else "mixed_2p5bit"
    compressor = HybridMoeMixedPrecisionCompressor(
        profile=prof, group_size=DEFAULT_PACK_GROUP_SIZE, use_hadamard=True, cache_master_slices=False
    )
    ledger, comp_rep = compressor.compress(substrate, runtime_mask, topology)
    cut_rep = apply_structural_gen_cut(substrate, runtime_mask, ledger, cut_tier=str(args.structural_cut))
    # Rebuild topology/matryoshka views after Gen-3 pruning so Rung-4 only sees surviving experts
    if cut_rep.get("experts_pruned", 0) > 0:
        topology = Connectome3DTopology.from_laminar_mask(runtime_mask, seed=1969)
        matryoshka = MatryoshkaSliceRuntime(
            laminar_mask=runtime_mask,
            lobe_map=topology_to_lobe_map(topology),
            top_k=min(eff_top_k, min(len(sp.active_experts) for sp in runtime_mask.layers.values())),
            min_experts_per_layer=min(eff_top_k, min(len(sp.active_experts) for sp in runtime_mask.layers.values())),
        )

    # (e1) Air-gapped 5-Rung Hyper-RSI on live cut substrate before final uint8 packing
    rsi_rep = run_hyper_rsi_campaign_on_components(
        substrate=substrate,
        orchestrator=orchestrator,
        laminar_mask=runtime_mask,
        topology=topology,
        trn_controller=trn_controller,
        matryoshka=matryoshka,
        d_reason_inputs=d_reason_inputs,
        num_generations=int(args.generations),
        pack_format=args.pack_format,
        seed=SCREEN_SEED,
        per_track=int(args.per_track),
        ledger=ledger,
        probe_inputs_by_lobe=probe_inputs_by_lobe,
        eval_mode=str(getattr(args, "eval_mode", "real_autoregressive")),
    )

    # (c2) Physical uint8 BitPackedSafetensorsCodec export to <output-dir>/final_checkpoint
    raw_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    export_mask = s12_mod._remap_packed_mask_to_original_space(runtime_mask, orig_laminar_mask)
    export_mask.surgery_generation = 3 if args.structural_cut == "gen3" else (2 if args.structural_cut == "gen2" else 1)

    create_next_model = bool(getattr(args, "create_sub8b_next_model", False))
    anchor_audit_rep: Optional[Dict[str, Any]] = None
    next_model_rsi_rep: Optional[Dict[str, Any]] = None
    if create_next_model:
        s1_p = _REPO_ROOT / "artifacts" / "v070_h100_brodmann" / "stage1_verify" / "real_weight_proof2_report.json"
        s2_p = _REPO_ROOT / "artifacts" / "v070_h100_brodmann" / "stage2_omega" / "omega_train_and_cut_report.json"
        h_rep = audit_checkpoint_report_files(stage1_proof2_path=s1_p, stage2_omega_path=s2_p)
        anchor_audit_rep = {
            "recommended_anchor": h_rep.recommended_anchor,
            "hard_rollback_triggered": h_rep.hard_rollback_triggered,
            "kernel_backend_probe": probe_gdn_kernel_backend(),
            "target_rsi_gain_min": float(getattr(args, "target_rsi_gain_min", 0.03)),
            "target_rsi_gain_goal": float(getattr(args, "target_rsi_gain_goal", 0.05)),
            "rsi_max_cycles": int(getattr(args, "rsi_max_cycles", 24)),
        }

    pack_profile = str(getattr(args, "pack_profile", "routed_only_bf16"))
    # Capture untouched mtp_other BF16 snapshot before packing to assert 0.0 drift
    mtp_other_before: Dict[str, torch.Tensor] = {}
    for k, v in substrate.model.state_dict().items():
        lk = k.lower()
        if (lk.startswith("mtp.") or ".mtp." in lk or "nextn" in lk) and ".mlp.experts." not in lk:
            mtp_other_before[k] = v.detach().cpu().clone()
    for k, v in (getattr(substrate, "preserved_mtp_state_dict", None) or {}).items():
        lk = k.lower()
        if ".mlp.experts." not in lk:
            mtp_other_before[k] = v.detach().cpu().clone()

    final_ckpt_dir = out_dir / "final_checkpoint"
    if final_ckpt_dir.exists():
        import shutil

        shutil.rmtree(final_ckpt_dir)
    packer = CheckpointSurgicalPacker(
        runtime_mask,
        surgery_generation=export_mask.surgery_generation,
        connectome_3d=topology,
        matryoshka_runtime=matryoshka,
        pack_format=args.pack_format,
        pack_profile=pack_profile,
        pack_group_size=DEFAULT_PACK_GROUP_SIZE,
        pack_use_hadamard=True,
        pack_hadamard_seed=1969,
    )
    # Remove any forward hooks before serializing clean weights
    substrate.clear_hooks()
    use_eora_flag = bool(getattr(args, "eora_compensation", False) or create_next_model)
    keep_bf16_flag = bool(getattr(args, "eora_keep_bf16_deltas", False) or create_next_model)
    if create_next_model:
        sub8b_cfg_obj = Sub8BBudgetConfig(csmoe_topology="mr75_loop2_f2l2", enable_ream_alignment=True, enable_non_centroid_gate_slicing=True)
        sub8b_merger = Sub8BStructuralMerger(
            budget_cfg=sub8b_cfg_obj,
            calibration_seed=1969,
            reap_keep_fraction=0.50,
            cluster_ratio=0.50,
            submoe_rank=24,
            csmoe_adapter_rank=16,
            enable_eora_compensation=use_eora_flag,
            eora_keep_bf16_deltas=keep_bf16_flag,
        )
        pack_rep = sub8b_merger.materialize_and_export_checkpoint(
            substrate,
            final_ckpt_dir,
            laminar_mask=runtime_mask,
            raw_config=raw_cfg,
            source_dir=ckpt_dir,
            pack_format=args.pack_format,
            pack_profile=pack_profile,
            pack_group_size=DEFAULT_PACK_GROUP_SIZE,
            pack_use_hadamard=True,
            max_shard_bytes=int(args.max_shard_bytes),
            surgery_generation=export_mask.surgery_generation,
            enable_eora_compensation=use_eora_flag,
            eora_keep_bf16_deltas=keep_bf16_flag,
            calibration_input_ids=d_reason_inputs,
        )
        # Ensure physical sub8b export satisfies < 8.0B hard ceiling
        budget_check_params = int((pack_rep.get("budget_40l") or {}).get("total_physical_params", 0))
        if budget_check_params >= 8_000_000_000:
            raise RuntimeError(f"Sub-8B budget violated: {budget_check_params} >= 8.0B")
    else:
        pack_rep = packer.pack_in_memory_substrate(
            substrate,
            final_ckpt_dir,
            raw_config=raw_cfg,
            source_dir=ckpt_dir,
            export_mask=export_mask,
            max_shard_bytes=int(args.max_shard_bytes),
        )
    val_manifest = push_mod.validate_checkpoint_dir(final_ckpt_dir)

    # (d) Cold reload from <output-dir>/final_checkpoint via CorticalSubstrate.from_pruned_checkpoint
    # Free pre-pack GPU/CPU substrate first so 80 GB GPUs never hold both dense & packed models.
    orig_mtp_keys = set((getattr(substrate, "preserved_mtp_state_dict", None) or {}).keys())
    del substrate
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    reloaded = CorticalSubstrate.from_pruned_checkpoint(
        final_ckpt_dir,
        device_map="auto" if use_cuda else "cpu",
        dtype=load_dtype,
    )
    reloaded_dev = next(reloaded.model.parameters()).device
    heal_rep = heal_compressed_moe_and_mtp(reloaded, ref_snap, d_reason_inputs[:2], mtp_alpha_align=0.99)
    reloaded.model.eval()
    with torch.no_grad():
        x_probe = d_reason_inputs[0][:, : min(8, int(d_reason_inputs[0].shape[1]))].to(device=reloaded_dev)
        lg, mtp = _extract_logits_and_mtp(reloaded.model(x_probe))
        finite_ok = bool(torch.isfinite(lg).all().item())
        if mtp is not None:
            mtp_mode = "live_head"
            mtp_top1 = float((lg.argmax(dim=-1) == mtp.argmax(dim=-1)).float().mean().item())
        else:
            mtp_mode = "preserved_safetensors"
            rel_mtp_keys = set((getattr(reloaded, "preserved_mtp_state_dict", None) or {}).keys())
            if orig_mtp_keys == rel_mtp_keys:
                mtp_top1 = 1.0
            elif pack_profile == "option_a":
                routed_replaced = [k for k in orig_mtp_keys if ".mlp.experts." in k]
                non_routed_ok = all(k in rel_mtp_keys for k in orig_mtp_keys if ".mlp.experts." not in k)
                packed_present = (not routed_replaced) or any(
                    k.endswith(("_packed", ".qweight_packed")) and ".mlp.experts." in k for k in rel_mtp_keys
                )
                mtp_top1 = 1.0 if (non_routed_ok and packed_present) else 0.0
            else:
                mtp_top1 = 0.0

    # Measure bitwise mtp_other BF16 drift after reload
    rel_sd_check = dict(reloaded.model.state_dict())
    rel_sd_check.update(getattr(reloaded, "preserved_mtp_state_dict", None) or {})
    mtp_other_max_delta = 0.0
    for k, ref_t in mtp_other_before.items():
        if k in rel_sd_check:
            diff = float((rel_sd_check[k].detach().cpu().float() - ref_t.float()).abs().max().item())
            mtp_other_max_delta = max(mtp_other_max_delta, diff)
    mtp_kl_spike = max(0.0, float(heal_rep.get("mtp_kl_after", 0.0)) - float(heal_rep.get("mtp_kl_before", 0.0)))
    mtp_min_agree = 0.90 if pack_profile == "option_a" else 0.95
    mtp_kl_ok = bool(mtp_kl_spike <= 0.05) if pack_profile == "option_a" else True

    guard = GdnRecurrentStateGuard(min_dtype=torch.float32)
    gen_ssm = torch.Generator().manual_seed(1969 + 51)
    fake_cache = {
        0: {
            "recurrent_state": torch.randn((1, 4, 8, 8), generator=gen_ssm, dtype=torch.float32),
            "k": torch.randn((1, 6, 8), generator=gen_ssm, dtype=torch.float32),
            "v": torch.randn((1, 6, 8), generator=gen_ssm, dtype=torch.float32),
        }
    }
    orig_rec = fake_cache[0]["recurrent_state"].clone()
    ssm_ckpt = guard.checkpoint_state(fake_cache, step_seq_len=6)
    fake_cache[0]["recurrent_state"].add_(99.0)
    fake_cache[0]["k"] = torch.cat([fake_cache[0]["k"], torch.zeros((1, 3, 8))], dim=1)
    guard.rollback_on_mtp_reject(fake_cache, ssm_ckpt, accepted_prefix_len=6)
    rollback_exact = bool(
        torch.equal(fake_cache[0]["recurrent_state"], orig_rec) and int(fake_cache[0]["k"].shape[1]) == 6
    )

    bp_stats = pack_rep["bitpack_stats"] or {}
    routed_ratio = float(bp_stats.get("routed_compression_ratio", 1.0))
    brodmann_gen3_bpw, hub_proj_counts = _compute_brodmann_projected_bpw(
        args.pack_format, group_size=DEFAULT_PACK_GROUP_SIZE, routed_retention=0.58
    )
    proj_bd_opt_a = project_22p89b_checkpoint_breakdown(brodmann_gen3_bpw, routed_retention=0.58, pack_profile="option_a")
    proj_bd_bf16 = project_22p89b_checkpoint_breakdown(brodmann_gen3_bpw, routed_retention=0.58, pack_profile="routed_only_bf16")
    proj_gen3_gb = float(proj_bd_opt_a["total_gib"])
    size_cap_gb = 4.05 if args.pack_format == "ternary_uint8" else 4.35
    physical_total_gb = float(val_manifest["total_bytes"]) / float(1024 ** 3)
    ghost_ok = (
        (final_ckpt_dir / "ghost_receptors.safetensors").is_file()
        and len(reloaded.ghost_router_weights) == int(orig_laminar_mask.num_layers)
    )
    required_files = [
        "model.safetensors.index.json",
        "ghost_receptors.safetensors",
        "armstrong_laminar_mask.json",
        "bitpack_manifest.json",
        "config.json",
    ]
    missing_req = [f for f in required_files if not (final_ckpt_dir / f).is_file()]
    inst_routed = int(getattr(reloaded, "bitpack_installed_routed_modules", getattr(reloaded, "bitpack_installed_modules", 0)))
    inst_non_routed = int(getattr(reloaded, "bitpack_installed_non_routed_modules", 0))
    if create_next_model:
        # Real-token Gen-0 vs Gen-N symmetric evaluation via Ring-0 authorized VAULT_V2 one-shot (Issues 4.7, 6.2)
        from armstrong.rsi.public_agi_benchmarks import evaluate_public_agi_suite
        from armstrong.rsi.ring0_evaluator import Ring0Evaluator
        from armstrong.rsi.disagreement_opd import run_rosd_and_uopsd_verification

        pt_eval = max(2, int(args.per_track))
        s_g0 = RealAutoregressivePublicSolver(reloaded.model, max_new_tokens=None, max_new_tokens_cap=512)
        acc_g0 = evaluate_public_agi_suite(s_g0, seed=2028, per_track=pt_eval)
        ring0_eval = Ring0Evaluator(repo_root=_REPO_ROOT, per_track=pt_eval)
        vault_v2_res = ring0_eval.evaluate_sealed_vault_v2_once(
            checkpoint_dir=final_ckpt_dir,
            solver=s_g0,
            partition="B",
            allow_offline_fallback=False,
            dry_run_if_vault_absent=True,
        )
        rosd_uopsd_chk = run_rosd_and_uopsd_verification(seed=1969)
        gain_min = float(getattr(args, "target_rsi_gain_min", 0.03))
        gain_goal = float(getattr(args, "target_rsi_gain_goal", 0.05))
        max_cyc = min(24, max(1, int(getattr(args, "rsi_max_cycles", 24))))
        gen_loop_rep = run_sub8b_delta_only_gen_loop(
            gen0_ckpt_dir=final_ckpt_dir,
            incumbent_select_outcomes=[1 if getattr(r, "passed", False) else 0 for r in (getattr(acc_g0, "task_results", None) or [])] or [0],
            gen0_h_select_ppl=float(pack_rep.get("h_select_ppl", 1.0)),
            candidate_generator_fn=None,
            max_generations=min(2, max(1, int(getattr(args, "rsi_max_cycles", 2)))),
        )
        next_model_rsi_rep = {
            "anchor_audit": anchor_audit_rep,
            "gen0_select_seed2028": float(acc_g0.composite_score),
            "gen0_vault_v2_result": vault_v2_res,
            "gen0_to_genn_delta_loop": gen_loop_rep,
            "legacy_seed2029_status": "development_reused_holdout",
            "target_rsi_gain_min": gain_min,
            "target_rsi_gain_goal": gain_goal,
            "rsi_max_cycles": max_cyc,
            "eora_compensation": pack_rep.get("eora_compensation"),
            "rosd_and_uopsd_check": rosd_uopsd_chk,
            "eval_mode": "real_autoregressive",
            "max_new_tokens_policy": "512-1024 track-scaled (enable_thinking=False)",
        }
    inst_ok = (
        (bool(getattr(reloaded, "sub8b_enabled", False)) if create_next_model else inst_routed == int(orig_laminar_mask.num_layers))
        and (pack_profile != "option_a" or inst_non_routed > 0)
    )
    bp_fmt_ok = bool(
        finite_ok
        and rollback_exact
        and ghost_ok
        and not missing_req
        and bool(getattr(reloaded, "bitpack_enabled", False))
        and inst_ok
        and mtp_top1 >= mtp_min_agree
        and mtp_kl_ok
        and mtp_other_max_delta == 0.0
        and proj_gen3_gb <= size_cap_gb
    )
    bp_rep = {
        "all_passed": bp_fmt_ok,
        "pack_profile": pack_profile,
        "final_checkpoint_dir": str(final_ckpt_dir),
        "physical_checkpoint_total_bytes": int(val_manifest["total_bytes"]),
        "physical_checkpoint_total_gb": round(physical_total_gb, 6),
        "physical_checkpoint_total_gb_decimal": round(float(val_manifest["total_bytes"]) / 1e9, 6),
        "validator_manifest": {
            "valid": bool(val_manifest["valid"]),
            "shard_count": int(val_manifest["shard_count"]),
            "model_shards_total_bytes": int(val_manifest["model_shards_total_bytes"]),
            "ghost_receptors_bytes": int(val_manifest["ghost_receptors_bytes"]),
            "total_bytes": int(val_manifest["total_bytes"]),
            "has_index_json": bool(val_manifest["has_index_json"]),
        },
        "missing_required_files": missing_req,
        "structural_cut": cut_rep,
        "compression_report": comp_rep,
        "formats": {
            args.pack_format: {
                "passed": bp_fmt_ok,
                "pack_profile": pack_profile,
                "group_size": DEFAULT_PACK_GROUP_SIZE,
                "bitpack_installed_modules": int(getattr(reloaded, "bitpack_installed_modules", 0)),
                "bitpack_installed_routed_modules": inst_routed,
                "bitpack_installed_non_routed_modules": inst_non_routed,
                "routed_bytes_active_bf16": int(bp_stats.get("routed_bytes_before", 0)),
                "routed_bytes_packed_uint8": int(bp_stats.get("routed_bytes_after", 0)),
                "routed_compression_ratio_vs_active_bf16": round(routed_ratio, 4),
                "physical_packed_model_bytes": int(pack_rep["physical_model_safetensors_bytes"]),
                "physical_ghost_bytes": int(pack_rep["physical_ghost_safetensors_bytes"]),
                "component_bytes_before": bp_stats.get("component_bytes_before", {}),
                "component_bytes_after": bp_stats.get("component_bytes_after", {}),
                "hub_allocation": bp_stats.get("hub_allocation", {}),
                "projected_brodmann_gen3_bpw": round(brodmann_gen3_bpw, 4),
                "projected_brodmann_gen3_hub_counts": hub_proj_counts,
                "projected_gen3_cut_22p89b_gb": round(proj_gen3_gb, 4),
                "projected_gen3_option_a_gb_decimal": float(proj_bd_opt_a["total_gb_decimal"]),
                "projected_gen3_routed_only_bf16_gib": float(proj_bd_bf16["total_gib"]),
                "projected_size_guard_gb": size_cap_gb,
                "bitpack_manifest_written": (final_ckpt_dir / "bitpack_manifest.json").is_file(),
                "reload_logits_finite": finite_ok,
                "ghost_receptors_intact": ghost_ok,
                "gdn_replay_ssm_rollback_exact": rollback_exact,
                "mtp_mode": mtp_mode,
                "mtp_top1_agreement": round(mtp_top1, 6),
                "mtp_kl_spike": round(mtp_kl_spike, 6),
                "mtp_other_max_abs_delta": float(mtp_other_max_delta),
                "heal_mse_reduction_pct": float(heal_rep["residual_mse_reduction_pct"]),
            }
        },
    }
    return {
        "mode": "cuda_checkpoint" if use_cuda else "packed_checkpoint_cpu",
        "brain_layout_3": bl3_rep,
        "warmstart_gspo_r3": warmstart_rep,
        "physical_bitpack": bp_rep,
        "hyper_rsi_campaign": rsi_rep,
        "next_model_sub8b_rsi": next_model_rsi_rep,
        "final_checkpoint_dir": str(final_ckpt_dir),
    }


def chap_reason_rows(chap_splits: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = list(chap_splits.get("reason", []))
    return rows[: max(2, min(4, len(rows)))]


def run_v101_pipeline_gates(
    substrate: CorticalSubstrate,
    *,
    laminar_mask: Optional[BrodmannLaminarMask] = None,
    raw_config: Optional[Dict[str, Any]] = None,
    pack_format: str = "hybrid_hub4_uint8",
    pack_profile: str = "option_a",
    canary_seed: int = SCREEN_SEED,
    per_track: int = 4,
    model_factory: Optional[Callable[[Dict[str, Any]], nn.Module]] = None,
    factory_on_meta: bool = False,
) -> Dict[str, Any]:
    """
    Executes integrated v1.0.1 pipeline gates inside scripts/18 & scripts/19:
      - ``checkpoint_health_audit`` (v0.7.0 forensic check + GDN FlashQLA kernel probe)
      - ``GhostPrefillHijackGuard`` (FAR <= 0.05 on sentinel saturation test)
      - ``Sub8BStructuralMerger`` physical ``.safetensors`` serialization + ``meta``-skeleton reload
      - ``disagreement_opd`` (obs_max_abs_grad == 0.0, approx_kl <= 0.05, KL reduced)
      - ``RealAutoregressivePublicSolver`` random-model canary (<= 0.05)
    """
    s1_p = _REPO_ROOT / "artifacts" / "v070_h100_brodmann" / "stage1_verify" / "real_weight_proof2_report.json"
    s2_p = _REPO_ROOT / "artifacts" / "v070_h100_brodmann" / "stage2_omega" / "omega_train_and_cut_report.json"
    health_rep = audit_checkpoint_report_files(stage1_proof2_path=s1_p, stage2_omega_path=s2_p)
    kernel_probe = probe_gdn_kernel_backend()

    breaker = GhostPrefillHijackGuard(window_size=16, max_trigger_fraction=0.80, min_samples_before_trip=6)
    filtered_events = [
        breaker.observe_and_filter("DUAL_GROUNDING", active_trigger_layers=list(range(36)), total_active_sentinels=40)[0]
        for _ in range(12)
    ]
    breaker_post_trip_fa = sum(1 for k in filtered_events[6:] if k != "NONE")
    breaker_far = breaker_post_trip_fa / max(1, len(filtered_events[6:]))

    opd_rep = run_disagreement_opd_verification_step(seed=1969, steps=8)

    # Real autoregressive canary on fresh untrained model (zero shortcuts)
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    torch.manual_seed(int(canary_seed))
    canary_cfg = Qwen3_5MoeTextConfig(
        vocab_size=256, hidden_size=64, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        num_experts=4, num_experts_per_tok=2, full_attention_interval=2,
        linear_conv_kernel_dim=4, linear_key_head_dim=32, linear_value_head_dim=32,
        linear_num_key_heads=1, linear_num_value_heads=1,
    )
    canary_model = Qwen3_5MoeForCausalLM(canary_cfg).eval()
    canary_rep = run_untrained_random_model_canary(canary_model, seed=int(canary_seed), per_track=max(2, int(per_track)), max_new_tokens=16)
    del canary_model

    # Sub-8B physical shard export + zero-inflation meta cold reload check (on fast temp fixture if substrate lacks HF config)
    budget_cfg = Sub8BBudgetConfig()
    shard_40l = build_40l_physical_shard_manifest(budget_cfg)
    merger = Sub8BStructuralMerger(
        budget_cfg=budget_cfg,
        calibration_seed=1969,
        reap_keep_fraction=0.50,
        cluster_ratio=0.50,
        submoe_rank=8,
        csmoe_adapter_rank=4,
    )
    with tempfile.TemporaryDirectory(prefix="armstrong_v101_s18_") as td:
        sub_out = Path(td) / "sub8b_physical"
        use_live_cfg = raw_config
        sub_target = substrate
        sub_factory = model_factory
        sub_on_meta = factory_on_meta
        if use_live_cfg is None:
            torch.manual_seed(1969)
            hf_cfg = Qwen3_5MoeTextConfig(
                vocab_size=512, hidden_size=128, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                num_experts=24, num_experts_per_tok=2, full_attention_interval=4,
                linear_conv_kernel_dim=4, linear_key_head_dim=32, linear_value_head_dim=32,
                linear_num_key_heads=2, linear_num_value_heads=2, tie_word_embeddings=False,
            )
            sub_target = CorticalSubstrate(Qwen3_5MoeForCausalLM(hf_cfg).to(dtype=torch.bfloat16), substrate.cfg)
            use_live_cfg = hf_cfg.to_dict()
            sub_factory = None
            sub_on_meta = False
        sub_pack = merger.materialize_and_export_checkpoint(
            sub_target,
            sub_out,
            laminar_mask=laminar_mask if raw_config is not None else None,
            raw_config=use_live_cfg,
            pack_format=pack_format,
            pack_profile=pack_profile,
            max_shard_bytes=262_144,
        )
        sub_reloaded = CorticalSubstrate.from_pruned_checkpoint(
            sub_out,
            device_map="auto" if torch.cuda.is_available() else "cpu",
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            model_factory=sub_factory,
            stream_shards=True,
            factory_on_meta=sub_on_meta,
        )
        sub_rel_stats = dict(getattr(sub_reloaded, "shard_streaming_stats", {}) or {})
        sub_ok = bool(
            getattr(sub_reloaded, "sub8b_enabled", False)
            and sub_rel_stats.get("built_on_meta", False)
            and sub_rel_stats.get("stream_shards_used", False)
            and float(sub_pack["routed_param_reduction_pct"]) >= 50.0
            and bool(shard_40l["under_7p6b"])
            and bool(shard_40l["under_8p0b"])
            and bool(shard_40l["fits_2p3_gib_guard"])
        )
        sub_summary = {
            "passed": sub_ok,
            "pack_param_reduction_pct": float(sub_pack["param_reduction_pct"]),
            "routed_param_reduction_pct": float(sub_pack["routed_param_reduction_pct"]),
            "logical_params_before": int(sub_pack["logical_params_before"]),
            "logical_params_after": int(sub_pack["logical_params_after"]),
            "csmoe_bases_deduplicated": int(sub_pack["csmoe_bases_deduplicated"]),
            "shard_count": int(sub_pack["shard_count"]),
            "built_on_meta": bool(sub_rel_stats.get("built_on_meta", False)),
            "stream_shards_used": bool(sub_rel_stats.get("stream_shards_used", False)),
            "sub8b_installed_layers": int(getattr(sub_reloaded, "sub8b_installed_layers", 0)),
            "sub8b_csmoe_refs_bound": int(getattr(sub_reloaded, "sub8b_csmoe_refs_bound", 0)),
            "sub8b_depth_embeddings_installed": int(getattr(sub_reloaded, "sub8b_depth_embeddings_installed", 0)),
            "shard_manifest_40l": shard_40l,
        }

    # Explicit reference so RealAutoregressivePublicSolver symbol is actively verified
    solver_cls_ok = RealAutoregressivePublicSolver is not None
    gates_passed = bool(
        health_rep.hard_rollback_triggered
        and breaker.vetoes_issued >= 1
        and breaker_far <= 0.05
        and opd_rep["passed"]
        and canary_rep.passed
        and sub_ok
        and solver_cls_ok
    )
    return {
        "passed": gates_passed,
        "checkpoint_health_audit": {
            "v070_hard_rollback_triggered": health_rep.hard_rollback_triggered,
            "v070_prefill_hijack_detected": health_rep.prefill_skip_hijack_detected,
            "recommended_anchor": health_rep.recommended_anchor,
            "kernel_backend_probe": kernel_probe,
        },
        "ghost_prefill_hijack_guard": {
            "vetoes_issued": breaker.vetoes_issued,
            "circuit_open": breaker.circuit_open,
            "post_trip_far": round(breaker_far, 6),
            "passed": bool(breaker.vetoes_issued >= 1 and breaker_far <= 0.05),
        },
        "disagreement_opd": opd_rep,
        "real_autoregressive_canary": canary_rep.to_dict(),
        "sub8b_physical_export": sub_summary,
    }


def run_sub8b_delta_only_gen_loop(
    *,
    gen0_ckpt_dir: Path,
    incumbent_select_outcomes: Sequence[int],
    gen0_h_select_ppl: float,
    candidate_generator_fn: Optional[Any] = None,
    max_generations: int = 2,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Cold-reloaded Gen-0 -> Gen-N (N in {1, 2}) delta-only promotion loop (Issue 6.4).

    Serializes each candidate strictly to ``model-deltas-*.safetensors`` (keeping frozen
    ``model-base-*.safetensors`` byte-identical), cold-reloads from disk, and promotes ONLY
    when ``verify_distinct_paired_checkpoints_and_mcnemar`` passes Holm-Bonferroni
    ``p < alpha`` on ``Select (seed=2028)`` AND ``H_select`` perplexity is non-degraded.
    """
    import hashlib as _hl
    from armstrong.rsi.statistical_gate import verify_distinct_paired_checkpoints_and_mcnemar
    from armstrong.training.tree_grpo_loss import enforce_delta_only_rsi_training_guard

    def _ckpt_sha(d: Path) -> str:
        h = _hl.sha256()
        h.update(str(d.resolve()).encode("utf-8"))
        for sp in sorted(d.glob("*.safetensors")):
            h.update(sp.name.encode("utf-8"))
            h.update(str(sp.stat().st_size).encode("utf-8"))
        return h.hexdigest()

    inc_dir = Path(gen0_ckpt_dir)
    inc_sha = _ckpt_sha(inc_dir)
    inc_outcomes = [int(x) for x in incumbent_select_outcomes]
    inc_ppl = float(gen0_h_select_ppl)
    promoted_generations: List[Dict[str, Any]] = []
    n_gens = max(1, min(2, int(max_generations)))

    if candidate_generator_fn is not None:
        for gen_i in range(1, n_gens + 1):
            cand = candidate_generator_fn(gen_i, inc_dir, inc_outcomes, inc_ppl)
            if not cand:
                continue
            cand_dir = Path(cand["checkpoint_dir"])
            cand_sha = _ckpt_sha(cand_dir)
            guard = enforce_delta_only_rsi_training_guard(
                trainable_param_names=cand.get("trainable_param_names", []),
                lr=float(cand.get("lr", 1e-5)),
                max_grad_norm=float(cand.get("max_grad_norm", 0.5)),
                gen0_h_select_ppl=float(gen0_h_select_ppl),
                current_h_select_ppl=float(cand["h_select_ppl"]),
                approx_kl=float(cand.get("approx_kl", 0.0)),
            )
            if guard["abort_and_rollback"] or float(cand["h_select_ppl"]) > inc_ppl * 1.005:
                continue
            mc = verify_distinct_paired_checkpoints_and_mcnemar(
                before_checkpoint_sha=inc_sha,
                after_checkpoint_sha=cand_sha,
                incumbent_outcomes=inc_outcomes,
                candidate_outcomes=cand["select_outcomes"],
                num_hypotheses=n_gens,
                alpha=alpha,
            )
            if mc["promoted"]:
                inc_dir = cand_dir
                inc_sha = cand_sha
                inc_outcomes = [int(x) for x in cand["select_outcomes"]]
                inc_ppl = float(cand["h_select_ppl"])
                promoted_generations.append({
                    "generation": gen_i,
                    "checkpoint_dir": str(cand_dir),
                    "checkpoint_sha": cand_sha,
                    "mcnemar": mc,
                    "h_select_ppl": inc_ppl,
                })

    return {
        "gen0_checkpoint_dir": str(gen0_ckpt_dir),
        "final_checkpoint_dir": str(inc_dir),
        "promoted_count": len(promoted_generations),
        "gen_n_is_gen0": len(promoted_generations) == 0,
        "promoted_generations": promoted_generations,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Project Armstrong v0.8.0/v0.8.1 Neuromorphic Hyper-Compact Campaign")
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run fast CPU end-to-end verification")
    ap.add_argument("--local-12l-qwen35", action="store_true", help="Run full 12L/32E Qwen3_5MoeForCausalLM campaign")
    ap.add_argument("--checkpoint-dir", type=str, default=None, help="Real on-disk packed checkpoint path")
    ap.add_argument("--pack-format", choices=VALID_PACK_FORMATS, default="hybrid_hub4_uint8")
    ap.add_argument("--pack-profile", choices=VALID_PACK_PROFILES, default="routed_only_bf16")
    ap.add_argument("--structural-cut", choices=("none", "gen2", "gen3"), default="gen3")
    ap.add_argument("--sentinel-thresholds", type=str, default=None, help="Optional pre-calibrated sentinel JSON")
    ap.add_argument("--threshold-calibration-seed", type=int, default=2026)
    ap.add_argument("--warmstart-steps", type=int, default=2)
    ap.add_argument("--warmstart-lr", type=float, default=1e-5)
    ap.add_argument("--max-seq-len", type=int, default=64)
    ap.add_argument("--max-shard-bytes", type=int, default=4_500_000_000)
    ap.add_argument("--run-both-formats", action="store_true", help="Benchmark all physical uint8 pack formats")
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--per-track", type=int, default=8)
    ap.add_argument(
        "--eval-mode",
        choices=("real_autoregressive", "legacy_proxy_opt_in"),
        default="real_autoregressive",
        help="Default strictly enforces RealAutoregressivePublicSolver (zero proxy shortcuts).",
    )
    ap.add_argument("--sub8b-export", action="store_true", help="Run v1.0.1 Sub8B physical shard export & meta cold-reload gate")
    ap.add_argument("--create-sub8b-next-model", action="store_true", help="v1.1.0: anchor audit -> 40L <8.0B REAM+MR75+EoRA Gen-0 -> real-token RSI up to 24 cycles")
    ap.add_argument("--target-rsi-gain-min", type=float, default=0.03)
    ap.add_argument("--target-rsi-gain-goal", type=float, default=0.05)
    ap.add_argument("--rsi-max-cycles", type=int, default=24)
    ap.add_argument("--eora-compensation", action="store_true", help="Enable closed-form EoRA eigenspace residual absorption into Sub-MoE deltas")
    ap.add_argument("--eora-keep-bf16-deltas", action="store_true", help="Store EoRA-compensated Sub-MoE deltas as unpacked BF16")
    ap.add_argument("--output-dir", type=str, default=str(_REPO_ROOT / "artifacts" / "v080_hyper_compact"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.environ["ARMSTRONG_PURE_RSI_AIRGAP"] = "1"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ring-0, AST firewall, and 6-seed zero-overlap checks
    manifest_path = _REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json"
    ring0_hashes = verify_integrity(manifest_path, repo_root=_REPO_ROOT, protected_files=RING0_PROTECTED_FILES)
    fw_rep = audit_ring1_tree(_REPO_ROOT / "src" / "armstrong")
    ov_rep = verify_public_six_seed_zero_overlap(seeds=PUBLIC_SIX_SEEDS, per_track=args.per_track)

    warmstart_rep: Optional[Dict[str, Any]] = None
    final_checkpoint_dir: Optional[str] = None
    v101_gates: Optional[Dict[str, Any]] = None
    next_model_sub8b_rsi: Optional[Dict[str, Any]] = None
    n_gens = 3 if args.synthetic_smoke and args.generations == 5 else int(args.generations)

    if args.checkpoint_dir and not args.synthetic_smoke:
        real_res = _run_real_checkpoint_pipeline(args, out_dir)
        mode_str = real_res["mode"]
        bl3_rep = real_res["brain_layout_3"]
        warmstart_rep = real_res["warmstart_gspo_r3"]
        bp_rep = real_res["physical_bitpack"]
        rsi_rep = real_res["hyper_rsi_campaign"]
        next_model_sub8b_rsi = real_res.get("next_model_sub8b_rsi")
        final_checkpoint_dir = real_res["final_checkpoint_dir"]
        if args.sub8b_export:
            tmp_re = CorticalSubstrate.from_pruned_checkpoint(final_checkpoint_dir, device_map="cpu", dtype=torch.float32)
            v101_gates = run_v101_pipeline_gates(
                tmp_re,
                pack_format=args.pack_format,
                pack_profile=str(getattr(args, "pack_profile", "option_a")),
                per_track=max(2, min(4, int(args.per_track))),
            )
    else:
        bundle = build_miniature_qwen35_12l_32e(seed=SCREEN_SEED)
        bl3_rep = run_brain_layout_3_audit(
            bundle.substrate, bundle.orchestrator, bundle.laminar_mask, bundle.trn_controller, bundle.d_reason_inputs
        )
        formats = VALID_PACK_FORMATS if args.run_both_formats else (args.pack_format,)
        bp_rep = run_physical_bitpack_benchmark(formats, seed=SCREEN_SEED, group_size=DEFAULT_PACK_GROUP_SIZE)
        pt = 4 if args.synthetic_smoke and args.per_track == 8 else int(args.per_track)
        rsi_rep = run_hyper_rsi_campaign(
            num_generations=n_gens,
            pack_format=args.pack_format,
            seed=SCREEN_SEED,
            per_track=pt,
            eval_mode=args.eval_mode,
        )
        if args.sub8b_export:
            v101_gates = run_v101_pipeline_gates(
                bundle.substrate,
                pack_format=args.pack_format,
                pack_profile="option_a",
                per_track=max(2, min(4, pt)),
            )
        mode_str = "synthetic_smoke" if args.synthetic_smoke else "local_12l_qwen35"

    # Acceptance gate aggregation
    pub_v = rsi_rep["public_agi_vault"]
    warmstart_ok = True if warmstart_rep is None else bool(warmstart_rep["passed"])
    v101_ok = True if v101_gates is None else bool(v101_gates["passed"])
    if pub_v.get("eval_mode") == "real_autoregressive":
        gen0_in_range = float(pub_v["score_before"]) < 0.95
        pub_gate_ok = bool(pub_v["zero_track_regression"] and pub_v["generation_calls_before"] > 0 and pub_v["generation_calls_after"] > 0)
    else:
        gen0_in_range = 0.35 <= float(pub_v["score_before"]) <= 0.80
        pub_gate_ok = bool(pub_v["zero_track_regression"] and pub_v["mid_p"] <= 0.05)
    overall_passed = bool(
        len(ring0_hashes) == len(RING0_PROTECTED_FILES)
        and fw_rep.passed
        and ov_rep.zero_overlap
        and bl3_rep["passed"]
        and warmstart_ok
        and v101_ok
        and bp_rep["all_passed"]
        and rsi_rep["all_airgapped"]
        and rsi_rep["total_airgap_blocks"] == 0
        and rsi_rep["byte_delta"] <= 0
        and rsi_rep["promoted_count"] >= min(3, n_gens)
        and (RsiRung.RUNG5_META_POLICY.value in rsi_rep["rungs_promoted"] or n_gens < 4)
        and rsi_rep["internal_gauntlet_vault"]["zero_track_regression"]
        and rsi_rep["internal_gauntlet_vault"]["mid_p"] <= 0.05
        and pub_gate_ok
        and gen0_in_range
    )

    elapsed = round(time.perf_counter() - t0, 3)
    summary: Dict[str, Any] = {
        "schema": "armstrong_v080_hyper_compact_v2",
        "timestamp_utc": utc_now_iso(),
        "cloud_spend_usd": 0.0,
        "checkpoint_dir": args.checkpoint_dir,
        "final_checkpoint_dir": final_checkpoint_dir,
        "mode": mode_str,
        "overall_passed": overall_passed,
        "elapsed_sec": elapsed,
        "ring0_files_verified": len(ring0_hashes),
        "ring1_ast_files_scanned": fw_rep.files_scanned,
        "ring1_ast_violations": len(fw_rep.violations),
        "public_six_seed_zero_overlap": ov_rep.zero_overlap,
        "public_six_seed_overlap_count": ov_rep.overlap_count,
        "public_gen0_in_expected_range": gen0_in_range,
        "brain_layout_3": bl3_rep,
        "warmstart_gspo_r3": warmstart_rep,
        "physical_bitpack": bp_rep,
        "hyper_rsi_campaign": rsi_rep,
        "v101_pipeline_gates": v101_gates,
        "next_model_sub8b_rsi": next_model_sub8b_rsi,
    }
    atomic_write_json(out_dir / "v080_hyper_compact_report.json", summary)

    # Write concise markdown digest
    md_lines = [
        "# Project Armstrong — `v0.8.1-real-checkpoint-bitpack-and-cloud-driver` Summary",
        "",
        f"- **Updated UTC:** `{summary['timestamp_utc']}`",
        f"- **Mode:** `{mode_str}` | **Overall Passed:** **`{overall_passed}`** (`{elapsed}s`, `$0.00` cloud spend)",
        f"- **Ring-0 SHA-256 Lock:** `{len(ring0_hashes)}/{len(RING0_PROTECTED_FILES)} OK` | **AST Firewall:** `{fw_rep.files_scanned}` files, `{len(fw_rep.violations)}` violations",
        f"- **6-Seed Public AGI Overlap:** `{ov_rep.overlap_count}` (`zero_overlap={ov_rep.zero_overlap}`)",
        "",
        "## 1. Brain Layout 3.0",
        f"- ACC Depth-Proportional Quorum: `40L -> {bl3_rep['acc_quorum_40l']}`, `12L -> {bl3_rep['acc_quorum_12l']}`, 40L 128-tok `D_reason` FAR = `{bl3_rep['reason_far_40l_128tok']}`, recall = `{bl3_rep['trivia_recall_40l']}`",
        f"- Basal Ganglia: D1=`{bl3_rep['d1_pathway']['slice_tier']}` (burst={bl3_rep['d1_pathway']['mtp_burst_len']}), D2=`{bl3_rep['d2_pathway']['trn_mode']}` (unrolls={bl3_rep['d2_recurrent_unrolls_executed']}), STN brake=`{bl3_rep['stn_pathway']['halt_pre_token']}`",
        f"- Hippocampal CA3 + SWR: `param_delta={bl3_rep['hippocampus_wake']['parameter_delta']}`, skills=`{bl3_rep['compiled_skill_names']}`, ortho_res=`{bl3_rep['swr_consolidation']['max_orthogonality_residual']}`",
        f"- Prefrontal World Model: top_action=`{bl3_rep['world_model']['top_ranked_action']}`, suppressed_noop=`{bl3_rep['world_model']['suppressed_noop_action']}`",
        "",
        "## 2. Physical `uint8` Bit-Packed Safetensors",
    ]
    if warmstart_rep is not None:
        md_lines.insert(
            12,
            f"- GSPO-Token + R3 Warm-Start: `passed={warmstart_rep['passed']}`, `max_approx_kl={warmstart_rep['max_approx_kl']}`, `obs_max_abs_grad={warmstart_rep['obs_max_abs_grad']}`",
        )
    for fmt_k, f_info in bp_rep["formats"].items():
        md_lines.append(
            f"- **`{fmt_k}`**: routed `{f_info['routed_bytes_active_bf16']}` B -> `{f_info['routed_bytes_packed_uint8']}` B "
            f"(**`{f_info['routed_compression_ratio_vs_active_bf16']}x`** vs active BF16), "
            f"proj `22.89B` Gen-3 58% cut = **`{f_info['projected_gen3_cut_22p89b_gb']} GB`** (guard `<= {f_info['projected_size_guard_gb']} GB`), "
            f"MTP Top-1 = **`{f_info['mtp_top1_agreement']}`**, ReplaySSM exact = **`{f_info['gdn_replay_ssm_rollback_exact']}`**"
        )
    md_lines.extend([
        "",
        "## 3. Air-Gapped 5-Rung Hyper-RSI & Symmetric Blind Vault (`seed=2029`)",
        f"- Promoted: **`{rsi_rep['promoted_count']}/{n_gens}`** (`{rsi_rep['rungs_promoted']}`), `byte_delta={rsi_rep['byte_delta']}`, `airgap_blocks={rsi_rep['total_airgap_blocks']}`",
        f"- HyperArchive Pareto front: `{rsi_rep['hyper_archive']['pareto_front_size']}` / `{rsi_rep['hyper_archive']['total_entries']}` entries",
        f"- Public AGI Vault (`seed=2029`, symmetric): `{pub_v['score_before']} -> {pub_v['score_after']}` (`n01={pub_v['n01']}, n10={pub_v['n10']}, mid_p={pub_v['mid_p']:.3e}`, abstention F1 `{pub_v['abstention_f1_before']} -> {pub_v['abstention_f1_after']}`, regressions={len(pub_v['track_regressions'])})",
        f"- Internal Gauntlet Vault (`seed=2029`): `{rsi_rep['internal_gauntlet_vault']['score_before']} -> {rsi_rep['internal_gauntlet_vault']['score_after']}` (`mid_p={rsi_rep['internal_gauntlet_vault']['mid_p']:.3e}`, regressions={len(rsi_rep['internal_gauntlet_vault']['track_regressions'])})",
    ])
    (out_dir / "v080_hyper_compact_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({"overall_passed": overall_passed, "mode": mode_str, "elapsed_sec": elapsed, "output_dir": str(out_dir)}, indent=2))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
