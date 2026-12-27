#!/usr/bin/env python3
"""
Project Armstrong — v0.7.0 Real-Weight 22.89B Air-Gapped Pure Endogenous RSI Runner.

Executes single-checkpoint air-gapped 4-rung endogenous self-improvement ("Armstrong Edits
Armstrong") on a physically packed Project Armstrong checkpoint (`checkpoints/armstrong-18b-a3b-brodmann`,
`checkpoints/armstrong-18b-a3b-uniform128`, or `--synthetic-smoke` CPU round-trip):

  1. Loads packed checkpoint via `CorticalSubstrate.from_pruned_checkpoint(...)`
     (`device_map="auto"` + `torch.bfloat16` on CUDA; `"cpu"` + `torch.float32` on CPU).
  2. Loads or live-calibrates 40-layer sentinel Ghost-Receptor thresholds directly from
     `ghost_receptors.safetensors` on strictly disjoint `--threshold-calibration-seed`
     (default `2026`, muting noisy layers with Youden J < 0.70 or FPR@85%TPR > 0.15 to `1.01`).
  3. Builds `Connectome3DTopology.from_laminar_mask`, `ThalamicReticularController`,
     `MatryoshkaSliceRuntime`, `ClosedFormRidgeCompensator`, `NullSpaceSleepConsolidator`,
     `ErrorBook`, and `EndogenousRsiRunner` defaulting to the promoted `v0.7.0` Meta-RSI
     incumbent `meta_g513_11cace6d3b19` (`num_generations=5`, `candidates_per_generation=8`,
     `l0_budget_max=4`, `l0_budget_min=1`, `ridge_lambda=0.001`, `tabu_ttl=6`,
     `alpha_accept=0.05`, `max_nullspace_kl=1e-6`).
  4. Runs real tokenized `d_reason_inputs` (`seed=1969`) and strictly disjoint 4-split
     `Screen (2027) / Select (2028) / Accept (2030) / Vault (2029)` evaluation inside
     `AirGappedExecutionGuard` (`ARMSTRONG_PURE_RSI_AIRGAP=1`), computes paired `Vault`
     before-vs-after McNemar `mid-p`, writes atomic `pure_rsi_real_checkpoint_report.json`,
     and exports a `07_push_hf_checkpoint.py`-validated packed checkpoint to
     `<output-dir>/final_checkpoint`.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.config import ArmstrongConfig, SubstrateConfig
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.experimental.connectome_3d import (
    PLASTIC_LOBES,
    Connectome3DTopology,
    FunctionalLobe,
    ThalamicGainConfig,
    ThalamicGainMode,
    ThalamicReticularController,
)
from armstrong.experimental.matryoshka_slicing import MatryoshkaSliceRuntime, MatryoshkaSliceTier
from armstrong.cortex.packer import ANCILLARY_FILENAMES
from armstrong.cortex.ridge_compensation import (
    ClosedFormRidgeCompensator,
    RidgeCompensationConfig,
)
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.rsi.agi_gauntlet import (
    BANNED_CHAP_SEED,
    ArmstrongGauntletSolver,
    SolverResponse,
    generate_gauntlet_tasks,
)
from armstrong.rsi.airgap_guard import AirGappedExecutionGuard
from armstrong.rsi.endogenous_rsi_runner import (
    LOBE_TO_TRACKS,
    EndogenousRsiConfig,
    EndogenousRsiRunner,
    topology_to_lobe_map,
)
from armstrong.rsi.error_book import ErrorBook
from armstrong.rsi.ring0_evaluator import Ring0Evaluator
from armstrong.rsi.statistical_gate import (
    ACCEPT_SEED,
    SCREEN_SEED,
    SELECT_SEED,
    VAULT_SEED,
    RsiEvalSplit,
    StatisticalPromotionGate,
    evaluate_accept_paired,
    mcnemar_mid_p_one_sided,
    verify_four_split_zero_overlap,
)
from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator, build_omega_solver_hooks
from armstrong.experimental.cortical_plasticity import NullSpaceSleepConsolidator
from armstrong.subcortical.roc_calibration import apply_calibrated_thresholds

# Promoted v0.7.0 Meta-RSI Incumbent (`meta_g513_11cace6d3b19`) defaults
PROMOTED_META_RSI_ID = "meta_g513_11cace6d3b19"
DEFAULT_THRESHOLD_CAL_SEED = 2026
TOTAL_CPU_THREADS_BUDGET = 32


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


def configure_cpu_threads(requested: Optional[int] = None) -> int:
    env_t = os.environ.get("OMP_NUM_THREADS") or os.environ.get("MKL_NUM_THREADS")
    if requested is not None and requested > 0:
        n_threads = min(int(requested), TOTAL_CPU_THREADS_BUDGET)
    elif env_t and env_t.isdigit():
        n_threads = min(max(1, int(env_t)), TOTAL_CPU_THREADS_BUDGET)
    else:
        n_threads = min(8, os.cpu_count() or 1)
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    torch.set_num_threads(n_threads)
    return n_threads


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


def _encode_prompt(tokenizer: Any, text: str, max_len: int) -> torch.Tensor:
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
    if not ids_list:
        ids_list = [1, 2]
    return torch.tensor([ids_list], dtype=torch.long)


def _validate_six_seed_hygiene(threshold_cal_seed: int) -> Dict[str, int]:
    """Enforces strict pairwise disjointness across all 6 campaign seeds."""
    cal_seed = int(threshold_cal_seed)
    seeds = {
        "chap_d_reason": int(BANNED_CHAP_SEED),
        "sentinel_threshold_cal": cal_seed,
        "screen": int(SCREEN_SEED),
        "select": int(SELECT_SEED),
        "accept": int(ACCEPT_SEED),
        "vault": int(VAULT_SEED),
    }
    if len(set(seeds.values())) != len(seeds):
        raise ValueError(f"Seeds must be pairwise disjoint; got {seeds}")
    return seeds


def _build_packed_runtime_connectome(
    substrate: CorticalSubstrate,
    orig_laminar_mask: BrodmannLaminarMask,
    *,
    calibration_seed: int = BANNED_CHAP_SEED,
) -> Tuple[BrodmannLaminarMask, Connectome3DTopology, Dict[int, int]]:
    """
    Constructs a packed-coordinate `runtime_laminar_mask` (`0..k_l-1` per layer) and
    `Connectome3DTopology` across ALL layers of both uniform (`uniform128`) and non-uniform
    (`brodmann`, e.g. `89..192` experts/layer) packed checkpoints, using
    `substrate.ghost_router_weights` projected onto each layer's surviving active experts
    when available (falling back to live `gate.weight`).
    """
    moe_blocks = substrate.discover_moe_blocks()
    if not moe_blocks:
        raise RuntimeError("No MoE blocks discovered on loaded substrate.")

    per_layer_k: Dict[int, int] = {}
    raw_router_by_layer: Dict[int, torch.Tensor] = {}
    ghost_weights = getattr(substrate, "ghost_router_weights", None) or {}

    for l_idx, mlp, gate in moe_blocks:
        w = getattr(gate, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            k_l = int(w.shape[0])
            per_layer_k[l_idx] = k_l
            orig_spec = orig_laminar_mask.layers.get(l_idx)
            g_w = ghost_weights.get(l_idx)
            if (
                isinstance(g_w, torch.Tensor)
                and g_w.ndim == 2
                and orig_spec is not None
                and len(orig_spec.active_experts) == k_l
                and max(orig_spec.active_experts, default=-1) < int(g_w.shape[0])
            ):
                raw_router_by_layer[l_idx] = g_w[orig_spec.active_experts].detach().cpu().float()
            else:
                raw_router_by_layer[l_idx] = w.detach().cpu().float()
        else:
            exps = getattr(mlp, "experts", None)
            k_l = len(exps) if isinstance(exps, nn.ModuleList) else int(orig_laminar_mask.num_experts_per_layer)
            per_layer_k[l_idx] = k_l

    max_k = max(per_layer_k.values())
    hidden_dim = next(
        (int(t.shape[1]) for t in raw_router_by_layer.values()),
        int(substrate.cfg.hidden_size),
    )

    padded_router_weights: Dict[int, torch.Tensor] = {}
    runtime_layers: Dict[int, LayerMaskSpec] = {}
    for l_idx, k_l in sorted(per_layer_k.items()):
        orig_spec = orig_laminar_mask.layers.get(l_idx)
        super_packed: List[int] = []
        outlier_packed: List[int] = []
        scores = [float(max_k - i) for i in range(max_k)]
        if orig_spec is not None:
            remap = {int(orig_e): idx for idx, orig_e in enumerate(orig_spec.active_experts) if idx < k_l}
            super_packed = sorted({remap[e] for e in orig_spec.super_experts if e in remap})
            outlier_packed = sorted(
                {remap[e] for e in orig_spec.outlier_experts if e in remap and remap[e] not in set(super_packed)}
            )
            for orig_e, new_i in remap.items():
                if 0 <= orig_e < len(orig_spec.chap_scores) and new_i < max_k:
                    scores[new_i] = float(orig_spec.chap_scores[orig_e])

        # Guarantee at least 4 unlocked plastic experts per layer (for 4-lobe connectome quorum)
        max_locked = max(0, k_l - 4)
        if len(super_packed) + len(outlier_packed) > max_locked:
            super_packed = super_packed[:max_locked]
            outlier_packed = outlier_packed[: max(0, max_locked - len(super_packed))]

        # Keep ghost_dormant_experts empty on physically packed checkpoints so Rung 4 uses
        # safe intra-column lobe reassignment over physical packed slots `0..k_l-1`.
        runtime_layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=list(range(k_l)),
            super_experts=super_packed,
            outlier_experts=outlier_packed,
            ghost_fact_experts=[],
            ghost_calc_experts=[],
            ghost_dormant_experts=[],
            chap_scores=scores,
        )

        if l_idx in raw_router_by_layer:
            rw = raw_router_by_layer[l_idx]
            if int(rw.shape[0]) == max_k:
                padded_router_weights[l_idx] = rw
            else:
                pad = torch.zeros((max_k, hidden_dim), dtype=torch.float32)
                pad[: int(rw.shape[0]), :] = rw
                padded_router_weights[l_idx] = pad

    runtime_mask = BrodmannLaminarMask(
        model_id=orig_laminar_mask.model_id,
        num_layers=len(per_layer_k),
        num_experts_per_layer=max_k,
        layers=runtime_layers,
        surgery_generation=int(getattr(orig_laminar_mask, "surgery_generation", 1)),
    )
    topology = Connectome3DTopology.from_laminar_mask(
        runtime_mask,
        router_weights=padded_router_weights if padded_router_weights else None,
        seed=calibration_seed,
    )
    return runtime_mask, topology, per_layer_k


def _build_synthetic_source_checkpoint(
    proof2_mod: Any,
    work_dir: Path,
    per_track: int = 4,
) -> Tuple[Path, Any]:
    """Builds and physically packs a miniature 8-layer SyntheticQwen36MoE checkpoint for --synthetic-smoke."""
    from safetensors.torch import save_file
    from armstrong.cortex.chap_surgery import ChapSaliencyProfiler
    from armstrong.cortex.packer import CheckpointSurgicalPacker

    tokenizer = proof2_mod.SyntheticTextTokenizer(vocab_size=4096)
    base_model, synth_cfg = proof2_mod.build_synthetic_qwen36_model(
        num_layers=8,
        num_experts=32,
        hidden_size=64,
        vocab_size=4096,
    )
    chap_splits = proof2_mod.build_disjoint_split_dataset(
        "chap_calibration", per_track=max(4, per_track), seed=BANNED_CHAP_SEED
    )

    base_sub = CorticalSubstrate(base_model, synth_cfg.substrate)
    profiler = ChapSaliencyProfiler(synth_cfg.substrate, synth_cfg.chap)
    for split_name in ("reason", "trivia", "arith"):
        batches = proof2_mod._encode_split_rows_to_batches(
            chap_splits[split_name], tokenizer=tokenizer, device=torch.device("cpu"), use_prompt_only=True
        )
        profiler.accumulate_split(base_sub, batches, split_name)
    laminar_mask = profiler.build_brodmann_mask()

    raw_dir = work_dir / "unpruned_synthetic"
    packed_dir = work_dir / "packed_synthetic"
    raw_dir.mkdir(parents=True, exist_ok=True)
    packed_dir.mkdir(parents=True, exist_ok=True)

    sd = {k: v.detach().cpu().contiguous() for k, v in base_model.state_dict().items()}
    save_file(sd, str(raw_dir / "model.safetensors"))
    raw_cfg = {
        "model_type": "synthetic_qwen36_moe",
        "architectures": ["SyntheticQwen36MoE"],
        "num_hidden_layers": synth_cfg.substrate.num_hidden_layers,
        "hidden_size": synth_cfg.substrate.hidden_size,
        "num_experts": synth_cfg.substrate.num_experts,
        "num_experts_per_tok": synth_cfg.substrate.num_experts_per_tok,
        "moe_intermediate_size": synth_cfg.substrate.moe_intermediate_size,
        "shared_expert_intermediate_size": synth_cfg.substrate.shared_expert_intermediate_size,
        "full_attention_interval": synth_cfg.substrate.full_attention_interval,
        "mtp_num_hidden_layers": synth_cfg.substrate.mtp_num_hidden_layers,
        "max_position_embeddings": synth_cfg.substrate.max_position_embeddings,
        "vocab_size": synth_cfg.substrate.vocab_size,
    }
    atomic_write_json(raw_dir / "config.json", raw_cfg)
    (raw_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "SyntheticTextTokenizer", "vocab_size": 4096}, indent=2),
        encoding="utf-8",
    )

    packer = CheckpointSurgicalPacker(laminar_mask)
    packer.pack_directory(raw_dir, packed_dir)
    return packed_dir, tokenizer


def _build_lobe_probes_from_gauntlet(
    tokenizer: Any,
    *,
    seed: int,
    per_track: int,
    max_seq_len: int,
) -> Dict[FunctionalLobe, List[torch.Tensor]]:
    tasks = generate_gauntlet_tasks(seed=int(seed), per_track=max(1, int(per_track)))
    by_track: Dict[str, List[str]] = {}
    for t in tasks:
        by_track.setdefault(str(t.track), []).append(str(t.prompt))

    probes: Dict[FunctionalLobe, List[torch.Tensor]] = {}
    for lobe in PLASTIC_LOBES:
        batches: List[torch.Tensor] = []
        for track in LOBE_TO_TRACKS[lobe]:
            for prompt in by_track.get(track, [])[:2]:
                batches.append(_encode_prompt(tokenizer, prompt, max_len=max_seq_len))
        if not batches:
            batches.append(_encode_prompt(tokenizer, f"Reasoning probe for {lobe.value}", max_len=max_seq_len))
        probes[lobe] = batches
    return probes


def _check_live_model_health_on_probes(
    runner: EndogenousRsiRunner,
    probe_batches: Sequence[torch.Tensor],
) -> Dict[str, Any]:
    logits_list, _mtp_list, fwd_tel = runner._forward_outputs(
        probe_batches,
        mode=ThalamicGainMode.CORE_AUDITOR,
        tier=MatryoshkaSliceTier.SLICE_FULL_22P9B,
    )
    all_finite = all(bool(torch.isfinite(lg).all().item()) for lg in logits_list)
    return {
        "logits_finite": bool(all_finite),
        "routing_entropy": float(fwd_tel.get("routing_entropy", 0.0)),
        "acc_epistemic_hunger": float(fwd_tel.get("acc_epistemic_hunger", 0.0)),
        "acc_peak_fact_mass": float(fwd_tel.get("acc_peak_fact_mass", 0.0)),
        "acc_peak_calc_mass": float(fwd_tel.get("acc_peak_calc_mass", 0.0)),
        "compiled_skills_count": len(runner.orchestrator.compiled_skills),
    }


def _vault_paired_mcnemar_from_ring0(
    incumbent_baseline: Any,
    post_baseline: Any,
    *,
    per_track: int,
) -> Dict[str, Any]:
    """
    Computes exact paired McNemar ONLY when real per-item paired outcomes are present.
    Never reconstructs n10=0 contingency tables from redacted aggregate track pass rates (Audit Issue 4.6).
    """
    inc_outcomes = getattr(incumbent_baseline, "per_item_outcomes", None)
    post_outcomes = getattr(post_baseline, "per_item_outcomes", None)
    if (
        isinstance(inc_outcomes, Sequence)
        and isinstance(post_outcomes, Sequence)
        and len(inc_outcomes) > 0
        and len(inc_outcomes) == len(post_outcomes)
    ):
        inc_vec = [1 if bool(v) else 0 for v in inc_outcomes]
        cand_vec = [1 if bool(v) else 0 for v in post_outcomes]
        out = mcnemar_mid_p_one_sided(inc_vec, cand_vec).to_dict()
        out["paired_outcomes_available"] = True
        return out

    tracks = sorted(set(incumbent_baseline.track_scores.keys()) | set(post_baseline.track_scores.keys()))
    per_track_rates = {
        tr: {
            "before_rate": round(float(incumbent_baseline.track_scores.get(tr, 0.0)), 6),
            "after_rate": round(float(post_baseline.track_scores.get(tr, 0.0)), 6),
            "per_track": int(per_track),
        }
        for tr in tracks
    }
    return {
        "paired_outcomes_available": False,
        "status": "REDACTED_AGGREGATE_ONLY_NO_MARGINAL_RECON",
        "evidence_class": "solver_or_simulation",
        "n00": 0,
        "n01": 0,
        "n10": 0,
        "n11": 0,
        "net_flips": 0,
        "mid_p": 1.0,
        "exact_p": 1.0,
        "delta_rate": round(float(post_baseline.composite_score) - float(incumbent_baseline.composite_score), 6),
        "significant": False,
        "per_track_rates": per_track_rates,
    }


def export_final_packed_checkpoint(
    substrate: CorticalSubstrate,
    *,
    source_ckpt_dir: Path,
    out_ckpt_dir: Path,
    orig_laminar_mask: BrodmannLaminarMask,
    topology: Connectome3DTopology,
    matryoshka: MatryoshkaSliceRuntime,
    rsi_summary: Dict[str, Any],
    max_shard_bytes: int = 4_500_000_000,
) -> Dict[str, Any]:
    """
    Exports the self-improved packed checkpoint to `out_ckpt_dir` (multi-shard `.safetensors`
    preserving source shard grouping, `model.safetensors.index.json`, `ghost_receptors.safetensors`,
    `armstrong_laminar_mask.json`, patched `config.json`, and tokenizer/processor assets),
    then validates it with `scripts/07_push_hf_checkpoint.py::validate_checkpoint_dir`.
    """
    from safetensors.torch import save_file

    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_sd = dict(substrate.model.state_dict())
    preserved_mtp = getattr(substrate, "preserved_mtp_state_dict", None) or {}
    for k, v in preserved_mtp.items():
        if k not in model_sd:
            model_sd[k] = v
    weight_map: Dict[str, str] = {}
    total_bytes = 0

    src_index_path = source_ckpt_dir / "model.safetensors.index.json"
    shard_groups: List[Tuple[str, List[str]]] = []
    if src_index_path.is_file():
        src_wm = json.loads(src_index_path.read_text(encoding="utf-8")).get("weight_map", {})
        by_shard: Dict[str, List[str]] = {}
        assigned: set[str] = set()
        for key, sname in sorted(src_wm.items()):
            if key in model_sd:
                by_shard.setdefault(str(sname), []).append(key)
                assigned.add(key)
        leftover = sorted(k for k in model_sd.keys() if k not in assigned)
        if by_shard:
            shard_groups = [(sname, keys) for sname, keys in sorted(by_shard.items())]
            if leftover:
                shard_groups[-1][1].extend(leftover)

    if not shard_groups:
        est_total = sum(int(t.numel()) * int(t.element_size()) for t in model_sd.values())
        if est_total <= max_shard_bytes:
            shard_groups = [("model.safetensors", sorted(model_sd.keys()))]
        else:
            chunks: List[List[str]] = []
            cur_chunk: List[str] = []
            cur_bytes = 0
            for k in sorted(model_sd.keys()):
                t = model_sd[k]
                b = int(t.numel()) * int(t.element_size())
                if cur_chunk and (cur_bytes + b > max_shard_bytes):
                    chunks.append(cur_chunk)
                    cur_chunk = []
                    cur_bytes = 0
                cur_chunk.append(k)
                cur_bytes += b
            if cur_chunk:
                chunks.append(cur_chunk)
            n_shards = len(chunks)
            shard_groups = [
                (f"model-{idx:05d}-of-{n_shards:05d}.safetensors", keys)
                for idx, keys in enumerate(chunks, start=1)
            ]

    for shard_name, keys in shard_groups:
        shard_sd: Dict[str, torch.Tensor] = {}
        for k in keys:
            t_cpu = model_sd[k].detach().cpu().contiguous()
            shard_sd[k] = t_cpu
            weight_map[k] = shard_name
            total_bytes += int(t_cpu.numel()) * int(t_cpu.element_size())
        save_file(shard_sd, str(out_ckpt_dir / shard_name))
        del shard_sd

    atomic_write_json(
        out_ckpt_dir / "model.safetensors.index.json",
        {
            "metadata": {"total_size": int(total_bytes)},
            "weight_map": dict(sorted(weight_map.items())),
        },
    )

    # Preserve exact 256-expert (or synthetic 32-expert) ghost_receptors.safetensors
    src_ghost = source_ckpt_dir / "ghost_receptors.safetensors"
    dst_ghost = out_ckpt_dir / "ghost_receptors.safetensors"
    if src_ghost.is_file():
        shutil.copy2(src_ghost, dst_ghost)
    elif substrate.ghost_router_weights:
        ghost_bank = {
            f"layer_{int(l_idx)}.full_router_weight": w.detach().cpu().contiguous()
            for l_idx, w in sorted(substrate.ghost_router_weights.items())
        }
        save_file(ghost_bank, str(dst_ghost))
    else:
        raise RuntimeError("Missing ghost_receptors.safetensors for final packed checkpoint export.")

    # Save intact armstrong_laminar_mask.json matching original global expert space
    orig_laminar_mask.save_json(out_ckpt_dir / "armstrong_laminar_mask.json")

    # Patch config.json preserving armstrong_surgery + updated Connectome / Matryoshka / RSI metadata
    src_cfg_path = source_ckpt_dir / "config.json"
    if src_cfg_path.is_file():
        cfg_data = json.loads(src_cfg_path.read_text(encoding="utf-8"))
    else:
        cfg_data = {}
    surgery_meta = dict(cfg_data.get("armstrong_surgery", {}) or {})
    per_layer_counts = {
        str(l_idx): len(spec.active_experts)
        for l_idx, spec in sorted(orig_laminar_mask.layers.items())
    }
    surgery_meta["is_uniform_expert_count"] = len(set(per_layer_counts.values())) == 1
    surgery_meta["layer_num_experts"] = per_layer_counts
    surgery_meta["ghost_receptors_file"] = "ghost_receptors.safetensors"
    surgery_meta["laminar_mask_file"] = "armstrong_laminar_mask.json"
    surgery_meta["connectome_3d"] = topology.to_dict()
    surgery_meta["matryoshka_order"] = matryoshka.export_metadata()
    surgery_meta["pure_rsi_v070"] = rsi_summary
    cfg_data["armstrong_surgery"] = surgery_meta
    atomic_write_json(out_ckpt_dir / "config.json", cfg_data)

    # Copy tokenizer / processor ancillary assets
    for fname in ANCILLARY_FILENAMES:
        src_asset = source_ckpt_dir / fname
        if src_asset.is_file():
            shutil.copy2(src_asset, out_ckpt_dir / fname)

    push_mod = _load_script_module("scripts/07_push_hf_checkpoint.py", "armstrong_push_hf_validator")
    validation_manifest = push_mod.validate_checkpoint_dir(out_ckpt_dir)
    return validation_manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Project Armstrong — Real-Weight 22.89B Air-Gapped Pure Endogenous RSI Runner "
            f"(defaults to promoted v0.7.0 Meta-RSI incumbent {PROMOTED_META_RSI_ID})."
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints/armstrong-18b-a3b-brodmann",
        help="Path to physically packed Armstrong checkpoint (default: checkpoints/armstrong-18b-a3b-brodmann).",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/pure_rsi_real_checkpoint",
        help="Output directory for sentinel thresholds, atomic RSI report, ErrorBook ledgers, and final_checkpoint.",
    )
    parser.add_argument(
        "--sentinel-thresholds",
        default=None,
        help="Optional pre-calibrated 40-layer sentinel_ghost_thresholds.json path (live-calibrates if omitted or mismatched).",
    )
    parser.add_argument(
        "--threshold-calibration-seed",
        type=int,
        default=DEFAULT_THRESHOLD_CAL_SEED,
        help=f"Disjoint seed for live sentinel Ghost calibration (default: {DEFAULT_THRESHOLD_CAL_SEED}; disjoint from 1969 and 2027..2030).",
    )
    parser.add_argument("--sentinel-min-youden-j", type=float, default=0.70, help="Sentinel filter minimum Youden J (default: 0.70).")
    parser.add_argument("--sentinel-max-fpr85", type=float, default=0.15, help="Sentinel filter max FPR@85%%TPR (default: 0.15).")
    parser.add_argument("--sentinel-mute-tau", type=float, default=1.01, help="Muted tau for noisy sentinel layers (default: 1.01).")

    # Promoted v0.7.0 Meta-RSI incumbent (`meta_g513_11cace6d3b19`) parameters
    parser.add_argument("--generations", "--num-generations", dest="num_generations", type=int, default=5, help="Endogenous RSI generations (default: 5).")
    parser.add_argument("--candidates-per-generation", type=int, default=8, help="Candidate proposals per generation (default: 8).")
    parser.add_argument("--l0-budget-max", type=int, default=4, help="Cosine-annealed L0 max budget (default: 4).")
    parser.add_argument("--l0-budget-min", type=int, default=1, help="Cosine-annealed L0 min budget (default: 1).")
    parser.add_argument("--ridge-lambda", type=float, default=0.001, help="Tikhonov ridge regularization lambda (default: 0.001).")
    parser.add_argument("--tabu-ttl", type=int, default=6, help="ErrorBook tabu TTL in generations (default: 6).")
    parser.add_argument("--alpha-accept", type=float, default=0.05, help="Paired one-sided McNemar mid-p threshold (default: 0.05).")
    parser.add_argument("--max-nullspace-kl", type=float, default=1e-6, help="Max D_reason nullspace KL on Rung 2 (default: 1e-6).")
    parser.add_argument("--nullspace-energy-threshold", type=float, default=0.999999, help="DualGPM energy threshold (default: 0.999999).")
    parser.add_argument("--per-track", type=int, default=None, help="Tasks per track for probes/Vault (default: 2 in --synthetic-smoke, 8 otherwise).")
    parser.add_argument("--max-seq-len", type=int, default=64, help="Max prompt token length for real forward passes (default: 64).")
    parser.add_argument(
        "--difficulty",
        choices=("standard", "frontier"),
        default="frontier",
        help="AGI Gauntlet difficulty tier for symmetric Accept/Vault audit (default: frontier).",
    )
    parser.add_argument("--cpu-threads", type=int, default=None, help="Explicit CPU thread cap (<= 32).")
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Packs a miniature 8-layer SyntheticQwen36MoE checkpoint and runs the full air-gapped RSI + export pipeline on CPU.",
    )
    return parser.parse_args(argv)


def run_real_checkpoint_pure_rsi(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Enforce strict 6-seed hygiene + 4-split zero overlap before touching weights
    seed_map = _validate_six_seed_hygiene(args.threshold_calibration_seed)
    difficulty = str(getattr(args, "difficulty", "frontier"))
    per_track = int(args.per_track) if args.per_track is not None else (2 if args.synthetic_smoke else 8)
    four_split_audit = verify_four_split_zero_overlap(
        per_track=max(2, min(per_track, 8)),
        repo_root=_REPO_ROOT,
        difficulty=difficulty,
    )
    if not four_split_audit.zero_overlap:
        raise RuntimeError(f"4-split zero-overlap verification failed: {four_split_audit.to_dict()}")

    use_cuda = (not bool(args.synthetic_smoke)) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    cpu_threads = configure_cpu_threads(args.cpu_threads) if device.type == "cpu" else 0

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    proof2_mod = _load_script_module("scripts/09_verify_real_checkpoint.py", "armstrong_proof2_for_rsi")

    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        # 2. Load packed checkpoint via CorticalSubstrate.from_pruned_checkpoint
        if args.synthetic_smoke:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="armstrong_s15_smoke_")
            source_ckpt_dir, tokenizer = _build_synthetic_source_checkpoint(
                proof2_mod, Path(tmp_ctx.name), per_track=per_track
            )
            mode_label = "synthetic_smoke_cpu"
        else:
            import transformers

            source_ckpt_dir = Path(args.checkpoint_dir)
            if not source_ckpt_dir.exists():
                raise FileNotFoundError(f"Packed checkpoint directory not found: {source_ckpt_dir}")
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(source_ckpt_dir), trust_remote_code=True
            )
            if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
            mode_label = f"real_checkpoint_{device.type}"

        substrate = CorticalSubstrate.from_pruned_checkpoint(
            source_ckpt_dir,
            device_map="auto" if device.type == "cuda" else "cpu",
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )
        orig_laminar_mask = substrate.laminar_mask
        if orig_laminar_mask is None:
            mask_path = source_ckpt_dir / "armstrong_laminar_mask.json"
            if not mask_path.is_file():
                raise FileNotFoundError(f"Missing armstrong_laminar_mask.json in {source_ckpt_dir}")
            orig_laminar_mask = BrodmannLaminarMask.load_json(mask_path)
            substrate.laminar_mask = orig_laminar_mask

        # 3. Load or live-calibrate 40-layer (or synthetic 8-layer) sentinel Ghost thresholds
        sentinel_out_path = output_dir / "sentinel_ghost_thresholds.json"
        sentinel_thresholds: Optional[Dict[str, Any]] = None
        sentinel_source = ""
        if args.sentinel_thresholds and Path(args.sentinel_thresholds).is_file():
            loaded_thr = json.loads(Path(args.sentinel_thresholds).read_text(encoding="utf-8"))
            if (
                int(loaded_thr.get("num_layers", -1)) == int(orig_laminar_mask.num_layers)
                and int(loaded_thr.get("seed", -1)) not in {BANNED_CHAP_SEED, SCREEN_SEED, SELECT_SEED, ACCEPT_SEED, VAULT_SEED}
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
                threshold_cal_seed=int(args.threshold_calibration_seed),
                per_track=max(4, per_track),
                sentinel_filter=True,
                min_youden_j=float(args.sentinel_min_youden_j),
                max_fpr_at_85_tpr=float(args.sentinel_max_fpr85),
                mute_tau=float(args.sentinel_mute_tau),
                out_path=sentinel_out_path,
                device=device,
                forbidden_seeds=(BANNED_CHAP_SEED, SCREEN_SEED, SELECT_SEED, ACCEPT_SEED, VAULT_SEED),
            )
            sentinel_source = f"live_calibrated_seed_{args.threshold_calibration_seed}"

        # 4. Build packed-coordinate 3D Connectome, TRN, Matryoshka, Ridge, DualGPM, ErrorBook & Orchestrator
        runtime_mask, topology, per_layer_k = _build_packed_runtime_connectome(
            substrate, orig_laminar_mask, calibration_seed=BANNED_CHAP_SEED
        )

        arm_cfg = ArmstrongConfig(
            substrate=copy.deepcopy(substrate.cfg),
            seed=SCREEN_SEED,
        )
        # Orchestrator uses runtime_mask for packed routing/Rung-4 safety while AccGhostMonitor
        # monitors the full 256-expert (or synthetic 32-expert) Ghost Receptors via orig_laminar_mask!
        orchestrator = ArmstrongBrainOrchestrator(
            cfg=arm_cfg,
            substrate=substrate,
            laminar_mask=runtime_mask,
        )
        from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor

        orchestrator.acc = AccGhostMonitor(
            laminar_mask=orig_laminar_mask,
            tau_fact=arm_cfg.subcortical.tau_fact_default,
            tau_calc=arm_cfg.subcortical.tau_calc_default,
        )
        apply_calibrated_thresholds(orchestrator.acc, sentinel_thresholds)

        trn_controller = ThalamicReticularController(
            topology=topology,
            config=ThalamicGainConfig(),
            mode=ThalamicGainMode.BALANCED,
            acc_monitor=orchestrator.acc,
        )
        eff_top_k = max(1, min(int(substrate.cfg.num_experts_per_tok), min(per_layer_k.values())))
        matryoshka = MatryoshkaSliceRuntime(
            laminar_mask=runtime_mask,
            lobe_map=topology_to_lobe_map(topology),
            top_k=eff_top_k,
            min_experts_per_layer=eff_top_k,
        )
        ridge_compensator = ClosedFormRidgeCompensator(
            RidgeCompensationConfig(
                target_mode="same_lobe_experts",
                ridge_lambda=float(args.ridge_lambda),
                calibration_seed=BANNED_CHAP_SEED,
            )
        )
        nullspace_consolidator = NullSpaceSleepConsolidator(
            energy_threshold=float(args.nullspace_energy_threshold),
        )
        error_book = ErrorBook(ledger_dir=output_dir)

        # 5. Tokenize real D_reason inputs (`seed=1969`) & Screen (`seed=2027`) per-lobe probes
        chap_reason_splits = proof2_mod.build_disjoint_split_dataset(
            "chap_calibration", per_track=max(2, min(per_track, 6)), seed=BANNED_CHAP_SEED
        )
        d_reason_inputs = [
            _encode_prompt(tokenizer, str(row["prompt"]), max_len=int(args.max_seq_len))
            for row in chap_reason_splits["reason"][: max(2, min(4, len(chap_reason_splits["reason"])))]
        ]
        probe_inputs_by_lobe = _build_lobe_probes_from_gauntlet(
            tokenizer,
            seed=SCREEN_SEED,
            per_track=max(2, min(per_track, 4)),
            max_seq_len=int(args.max_seq_len),
        )

        # Seed ErrorBook Ledger A with initial open SCREEN diagnostics (strictly Screen split only)
        error_book.record_diagnostic(
            generation=0,
            split=RsiEvalSplit.SCREEN,
            track="multi_func_code_repair",
            lobe=FunctionalLobe.CODE_ALGORITHMIC.value,
            rung=2,
            diagnostic_summary="initial_screen_diagnostic_lobe_focus",
            mutation_hash="seed_init_screen_0",
            outcome="NEUTRAL",
            tabu_ttl=0,
        )

        rsi_cfg = EndogenousRsiConfig(
            num_generations=int(args.num_generations),
            candidates_per_generation=int(args.candidates_per_generation),
            l0_budget_max=int(args.l0_budget_max),
            l0_budget_min=int(args.l0_budget_min),
            ridge_lambda=float(args.ridge_lambda),
            tabu_ttl=int(args.tabu_ttl),
            alpha_accept=float(args.alpha_accept),
            max_nullspace_kl=float(args.max_nullspace_kl),
            nullspace_energy_threshold=float(args.nullspace_energy_threshold),
            seed=SCREEN_SEED,
            calibration_seed=BANNED_CHAP_SEED,
        )

        def _smoke_random_mini_accept_eval(proposal: Any, apply_info: Dict[str, Any], runner_obj: Any) -> Dict[str, Any]:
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
            ridge_compensator=ridge_compensator,
            nullspace_consolidator=nullspace_consolidator,
            error_book=error_book,
            cfg=rsi_cfg,
            d_reason_inputs=d_reason_inputs,
            probe_inputs_by_lobe=probe_inputs_by_lobe,
            accept_evaluator_fn=_smoke_random_mini_accept_eval if bool(getattr(args, "synthetic_smoke", False)) else None,
        )

        # 6. Execute pre-RSI Ring-0 Vault, air-gapped 4-rung RSI trajectory, and post-RSI Ring-0 Vault + Accept McNemar
        select_probe_batches = [
            b
            for batches in _build_lobe_probes_from_gauntlet(
                tokenizer,
                seed=SELECT_SEED,
                per_track=max(1, min(per_track, 2)),
                max_seq_len=int(args.max_seq_len),
            ).values()
            for b in batches[:1]
        ]
        ring0_manifest = _REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json"
        ring0_eval = Ring0Evaluator(
            repo_root=_REPO_ROOT,
            manifest_path=ring0_manifest if ring0_manifest.is_file() else None,
            per_track=per_track,
        )
        # Symmetric Full-Stack Audit: BOTH Before (Gen-0) and After (Gen-N) execute with the
        # EXACT same ArmstrongBrainOrchestrator / Omega / TTT / Venn-Abers full stack; the ONLY
        # difference is `runner.promoted_capabilities` earned during air-gapped RSI generations.
        pre_hooks = runner.orchestrator.build_omega_solver_hooks(
            response_cls=SolverResponse,
            promoted_capabilities={},
        )
        incumbent_solver = ArmstrongGauntletSolver(mode="v0.4.5_control", **pre_hooks)

        prev_airgap_env = os.environ.get("ARMSTRONG_PURE_RSI_AIRGAP")
        os.environ["ARMSTRONG_PURE_RSI_AIRGAP"] = "1"
        try:
            with AirGappedExecutionGuard() as campaign_airgap:
                pre_health = _check_live_model_health_on_probes(runner, select_probe_batches)
                vault_before_baseline = ring0_eval.measure_incumbent_baseline(
                    incumbent_solver,
                    per_track=per_track,
                    difficulty=difficulty,
                )

                campaign_result = runner.run_trajectory(num_generations=int(args.num_generations))

                post_health = _check_live_model_health_on_probes(runner, select_probe_batches)
                post_hooks = runner.orchestrator.build_omega_solver_hooks(
                    response_cls=SolverResponse,
                    promoted_capabilities=dict(runner.promoted_capabilities),
                )
                post_solver = ArmstrongGauntletSolver(mode="v0.4.5_control", **post_hooks)
                vault_after_baseline = ring0_eval.measure_incumbent_baseline(
                    post_solver,
                    per_track=per_track,
                    difficulty=difficulty,
                )
                vault_ring0_verdict = StatisticalPromotionGate.evaluate_vault_via_ring0(
                    ring0_eval,
                    candidate_solver=post_solver,
                    incumbent=vault_before_baseline,
                    per_track=per_track,
                    manifest_path=ring0_manifest if ring0_manifest.is_file() else None,
                    difficulty=difficulty,
                )
                accept_paired = evaluate_accept_paired(
                    incumbent_solver,
                    post_solver,
                    per_track=per_track,
                    sub_seeds=(0,),
                    alpha_accept=float(args.alpha_accept),
                    reason_nullspace_kl=float(campaign_result.max_reason_nullspace_kl),
                    max_nullspace_kl=float(args.max_nullspace_kl),
                    difficulty=difficulty,
                )

                assert campaign_airgap.blocked_attempts == 0, (
                    f"AirGappedExecutionGuard blocked {campaign_airgap.blocked_attempts} network attempt(s): "
                    f"{campaign_airgap.blocked_targets}"
                )
                outer_airgap_report = campaign_airgap.report()
            outer_airgap_report.restored_cleanly = campaign_airgap.restored_cleanly
            outer_airgap_report.active = True
        finally:
            if prev_airgap_env is None:
                os.environ.pop("ARMSTRONG_PURE_RSI_AIRGAP", None)
            else:
                os.environ["ARMSTRONG_PURE_RSI_AIRGAP"] = prev_airgap_env

        # 7. Paired Vault (seed=2029) before-vs-after McNemar mid-p + Ledger B scalar record
        vault_mcnemar_dict = _vault_paired_mcnemar_from_ring0(
            vault_before_baseline,
            vault_after_baseline,
            per_track=per_track,
        )
        vault_before_summary = {
            "vault_seed": int(VAULT_SEED),
            "composite_score": round(float(vault_before_baseline.composite_score), 6),
            "jitter_mean_score": round(float(vault_before_baseline.jitter_mean_score), 6),
            "ece": round(float(vault_before_baseline.ece), 6),
            "brier": round(float(vault_before_baseline.brier), 6),
            "track_scores": dict(vault_before_baseline.track_scores),
            **pre_health,
        }
        vault_after_summary = {
            "vault_seed": int(VAULT_SEED),
            "composite_score": round(float(vault_after_baseline.composite_score), 6),
            "jitter_mean_score": round(float(vault_after_baseline.jitter_mean_score), 6),
            "ece": round(float(vault_after_baseline.ece), 6),
            "brier": round(float(vault_after_baseline.brier), 6),
            "track_scores": dict(vault_after_baseline.track_scores),
            "ring0_promoted": bool(vault_ring0_verdict.promoted),
            "ring0_sha256_verified": bool(vault_ring0_verdict.sha256_verified),
            "ring0_firewall_passed": bool(vault_ring0_verdict.firewall_passed),
            "ring0_zero_track_regression": bool(vault_ring0_verdict.zero_track_regression),
            **post_health,
        }
        error_book.record_blind_audit(
            generation=int(args.num_generations),
            rung=0,
            split=RsiEvalSplit.VAULT.value,
            candidate_id=f"pure_rsi_final_g{int(args.num_generations)}",
            n00=int(vault_mcnemar_dict["n00"]),
            n01=int(vault_mcnemar_dict["n01"]),
            n10=int(vault_mcnemar_dict["n10"]),
            n11=int(vault_mcnemar_dict["n11"]),
            mid_p=float(vault_mcnemar_dict["mid_p"]),
            delta_score=float(vault_mcnemar_dict["delta_rate"]),
            reason_nullspace_kl=float(campaign_result.max_reason_nullspace_kl),
            mtp_kl_spike=0.0,
            promoted=bool(vault_ring0_verdict.promoted and campaign_result.promoted_count > 0),
        )

        # 8. Export self-improved packed checkpoint & validate for scripts/07_push_hf_checkpoint.py
        final_ckpt_dir = output_dir / "final_checkpoint"
        rsi_meta_for_config = {
            "incumbent_profile": PROMOTED_META_RSI_ID,
            "num_generations": int(campaign_result.num_generations),
            "promoted_count": int(campaign_result.promoted_count),
            "rungs_promoted": list(campaign_result.rungs_promoted),
            "all_airgapped": bool(campaign_result.all_airgapped and outer_airgap_report.active),
            "max_reason_nullspace_kl": float(campaign_result.max_reason_nullspace_kl),
            "vault_mcnemar_mid_p": float(vault_mcnemar_dict["mid_p"]),
            "vault_net_flips": int(vault_mcnemar_dict["net_flips"]),
            "ring0_vault_promoted": bool(vault_ring0_verdict.promoted),
            "timestamp_utc": utc_now_iso(),
        }
        hf_validation = export_final_packed_checkpoint(
            substrate,
            source_ckpt_dir=source_ckpt_dir,
            out_ckpt_dir=final_ckpt_dir,
            orig_laminar_mask=orig_laminar_mask,
            topology=topology,
            matryoshka=matryoshka,
            rsi_summary=rsi_meta_for_config,
        )

        peak_vram_gib = (
            round(float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3), 4)
            if device.type == "cuda" and torch.cuda.is_available()
            else 0.0
        )

        report: Dict[str, Any] = {
            "pipeline": "armstrong_real_checkpoint_pure_rsi_v071",
            "incumbent_profile": PROMOTED_META_RSI_ID,
            "difficulty": difficulty,
            "symmetric_fullstack_audit": True,
            "promoted_capabilities": dict(runner.promoted_capabilities),
            "timestamp_utc": utc_now_iso(),
            "mode": mode_label,
            "device": str(device),
            "cpu_threads_enforced": int(cpu_threads),
            "peak_vram_gib": peak_vram_gib,
            "source_checkpoint_dir": str(source_ckpt_dir),
            "final_checkpoint_dir": str(final_ckpt_dir),
            "output_dir": str(output_dir),
            "seeds": seed_map,
            "four_split_zero_overlap": four_split_audit.to_dict(),
            "sentinel_ghost_calibration": {
                "source": sentinel_source,
                "path": str(sentinel_out_path),
                "num_layers": int(sentinel_thresholds.get("num_layers", orig_laminar_mask.num_layers)),
                "sentinel_filter_applied": bool(sentinel_thresholds.get("sentinel_filter_applied", True)),
                "muted_fact_layers": list(sentinel_thresholds.get("muted_fact_layers", [])),
                "muted_calc_layers": list(sentinel_thresholds.get("muted_calc_layers", [])),
                "active_fact_layers": list(sentinel_thresholds.get("active_fact_layers", [])),
                "active_calc_layers": list(sentinel_thresholds.get("active_calc_layers", [])),
            },
            "rsi_config": rsi_cfg.to_dict(),
            "airgap_guard": {
                "env_ARMSTRONG_PURE_RSI_AIRGAP": "1",
                "outer_guard": outer_airgap_report.to_dict(),
                "all_generations_airgapped": bool(campaign_result.all_airgapped),
                "total_airgap_blocks": int(campaign_result.total_airgap_blocks + outer_airgap_report.blocked_attempts),
            },
            "campaign": campaign_result.to_dict(),
            "accept_paired_mcnemar": accept_paired.to_dict(),
            "vault_before_vs_after": {
                "before": vault_before_summary,
                "after": vault_after_summary,
                "paired_mcnemar": vault_mcnemar_dict,
            },
            "final_checkpoint_validation": {
                "ready_for_hf_push": True,
                "num_layers": int(hf_validation["num_layers"]),
                "num_experts_per_layer": int(hf_validation["num_experts_per_layer"]),
                "shard_count": int(hf_validation["shard_count"]),
                "total_mb": float(hf_validation["total_mb"]),
                "files_verified": list(hf_validation["files_verified"]),
            },
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "overall_passed": bool(
                campaign_result.all_airgapped
                and outer_airgap_report.active
                and campaign_result.total_airgap_blocks == 0
                and campaign_result.max_reason_nullspace_kl <= float(args.max_nullspace_kl)
                and campaign_result.max_off_lobe_weight_delta == 0.0
                and campaign_result.max_shared_backbone_delta == 0.0
                and campaign_result.max_mtp_weight_delta == 0.0
                and vault_after_summary["logits_finite"]
                and vault_ring0_verdict.sha256_verified
                and vault_ring0_verdict.firewall_passed
            ),
        }

        report_path = output_dir / "pure_rsi_real_checkpoint_report.json"
        atomic_write_json(report_path, report)
        print(f"[Armstrong Pure RSI v0.7.0] Atomic report saved -> {report_path}")
        print(f"[Armstrong Pure RSI v0.7.0] Validated packed checkpoint -> {final_ckpt_dir}")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return report
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    report = run_real_checkpoint_pure_rsi(args)
    if not report.get("overall_passed", False):
        sys.exit(1)


if __name__ == "__main__":
    main()
