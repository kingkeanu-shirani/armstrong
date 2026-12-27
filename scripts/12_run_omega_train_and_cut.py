#!/usr/bin/env python3
"""
Project Armstrong — Phase 4 Cloud Omega 4-Stage Training, Verification & Gen-2/Gen-3 Cut Pipeline.

Executes four real, end-to-end PyTorch stages (NO phantom stubs) on either a physically packed
Gen-1 checkpoint (`checkpoints/armstrong-18b-a3b-brodmann` or `checkpoints/armstrong-18b-a3b-uniform128`)
or a miniature packed checkpoint in `--synthetic-smoke` mode:

  Stage 1 — `brain_v1` Cognitive-Grammar SFT Boundary Healing:
      Rewrites verifiable teacher trajectories via `DistillationTrajectoryRewriter(format_style="brain_v1")`,
      persists/reloads via `armstrong.probes.read_jsonl` (`newline="\\n"`), builds exact `<obs>` zero-loss
      masks via `build_obs_token_mask`, configures `#47467`-safe token-mixer-only gradient checkpointing
      via `configure_qwen35_moe_checkpointing`, and runs real masked cross-entropy SFT steps asserting
      exact `0.0` gradient on `<obs>...</obs>` token positions.

  Stage 2 — `AZR` + `Tree-GRPO`/`GiGPO` RLVR Self-Play Loop:
      Runs `AbsoluteZeroSelfPlayEngine` Proposer-Solver co-evolution across `B_ded`, `B_abd`, `B_ind`
      with `TRR++` + `GiGPO` advantages and `TreeGrpoLoss.compute_from_brain_v1_logits`, strictly
      asserting that `<obs>...</obs>` logits gradients are identically `0.0` and `#47467` holds.

  Stage 3 — Full Omega Verification (`09_verify_real_checkpoint.py --enable-omega`):
      Runs Proof-2 closed-book vs. Ghost-interrupted neuromorphic MCP evaluation plus all Phase-2
      Omega extensions (`CASE` dynamic-K, `MacroBlockRecurrentDepthEngine`, `EphemeralTaskLoRA`,
      `PooledEvolutionarySynthesizer`, and 6-track `agi_gauntlet` via `build_omega_solver_hooks`)
      on held-out `--seed` (default `2027`, strictly rejecting `1969`).

  Stage 4 — Optional Gen-2 (~11.8B equiv) & Gen-3 (~9B equiv) Iterative CHAP + SVD + Distillation:
      Runs `IterativeChapSvdSurgeon` + `#47467`-safe `BoundaryDistillationTrainer`, preserves ViT
      (`visual.*`), `NEXTN` MTP (`mtp.*`), all shared experts, `SUPER` experts, `p99` outlier experts,
      and intact full router vectors (`ghost_receptors.safetensors`), packs `.safetensors` +
      `ghost_receptors.safetensors` + `model.safetensors.index.json` via
      `CheckpointSurgicalPacker.pack_directory`, and verifies exact reload via
      `CorticalSubstrate.from_pruned_checkpoint(...)`.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.config import ArmstrongConfig, ChapSurgeryConfig, SubstrateConfig
from armstrong.cortex.chap_surgery import (
    BoundaryDistillationTrainer,
    BrodmannLaminarMask,
    ChapSaliencyProfiler,
    IterativeChapSvdSurgeon,
    LayerMaskSpec,
)
from armstrong.cortex.packer import ANCILLARY_FILENAMES, CheckpointSurgicalPacker
from armstrong.experimental.recurrent_depth import assert_no_moe_expert_checkpointing
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple
from armstrong.probes import read_jsonl
from armstrong.rsi.agi_gauntlet import (
    BANNED_CHAP_SEED,
    BLIND_HOLDOUT_SEED,
    OPEN_DEV_SEED,
    validate_gauntlet_seed,
)
from armstrong.experimental.cognitive_grammar import build_obs_token_mask
from armstrong.subcortical.roc_calibration import CALIBRATION_SEED
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate
from armstrong.experimental.azr_self_play import (
    AbsoluteZeroSelfPlayEngine,
    AzrRole,
    AzrTask,
    AzrTaskType,
)
from armstrong.training.distill_rewriter import DistillationTrajectoryRewriter
from armstrong.training.moe_rlvr_stabilizer import (
    MoeRlvrPolicyConfig,
    MoeRlvrStabilizer,
    R3RoutingReplayLock,
)
from armstrong.training.tree_grpo_loss import (
    TreeBranchSample,
    TreeGrpoLoss,
    build_brain_v1_obs_mask,
    build_token_advantage_tensor,
    compute_gigpo_advantages,
    configure_qwen35_moe_checkpointing,
)

TOTAL_CPU_THREADS_BUDGET: int = 32
DEFAULT_THRESHOLD_CAL_SEED: int = 2028


# =============================================================================
# 1. Utilities: CPU Thread Partitioning, Atomic JSON, Seed Validation, Loader
# =============================================================================


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def configure_cpu_threads(requested_threads: Optional[int] = None) -> int:
    """Enforces 32-thread CPU partitioning (OMP_NUM_THREADS, MKL_NUM_THREADS, torch.set_num_threads)."""
    env_omp = os.environ.get("OMP_NUM_THREADS")
    if requested_threads is not None:
        threads = int(requested_threads)
    elif env_omp is not None and env_omp.isdigit():
        threads = int(env_omp)
    else:
        threads = min(TOTAL_CPU_THREADS_BUDGET, os.cpu_count() or 1)
    threads = max(1, min(TOTAL_CPU_THREADS_BUDGET, threads))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    return threads


def atomic_write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    """Atomically writes JSON using tempfile.mkstemp + flush + os.fsync + os.replace."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def write_jsonl_physical(path: str | Path, rows: Sequence[Dict[str, Any]]) -> Path:
    """Writes JSONL records with strict physical LF (`newline='\\n'`) termination."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def validate_eval_seed_strict(seed: int) -> int:
    """Strictly rejects CHAP calibration seed (1969) and sealed holdout seed (2029)."""
    s = int(seed)
    if s == CALIBRATION_SEED or s == BANNED_CHAP_SEED:
        raise ValueError(
            f"Benchmark hygiene violation: --seed={s} equals CHAP calibration seed ({CALIBRATION_SEED}). "
            f"Evaluation must use a strictly disjoint seed (e.g., --seed {OPEN_DEV_SEED})."
        )
    if s == BLIND_HOLDOUT_SEED:
        raise PermissionError(
            f"Seed {BLIND_HOLDOUT_SEED} is sealed behind Ring-0 and cannot be used here."
        )
    return validate_gauntlet_seed(s)


def _load_proof2_module() -> Any:
    """Dynamically loads `scripts/09_verify_real_checkpoint.py` cleanly without package collisions."""
    script_path = _REPO_ROOT / "scripts" / "09_verify_real_checkpoint.py"
    if not script_path.exists():
        raise FileNotFoundError(f"Required verifier script not found: {script_path}")
    spec = importlib.util.spec_from_file_location("armstrong_proof2_verifier", str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to construct import spec for {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["armstrong_proof2_verifier"] = module
    spec.loader.exec_module(module)
    return module


def _extract_model_logits(model_out: Any) -> torch.Tensor:
    if isinstance(model_out, dict):
        return model_out["logits"]
    if hasattr(model_out, "logits"):
        return model_out.logits
    if isinstance(model_out, tuple) and model_out and isinstance(model_out[0], torch.Tensor):
        return model_out[0]
    raise TypeError(f"Unsupported model output type: {type(model_out).__name__}")


def _forward_model_logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    try:
        out = model(input_ids, use_cache=False)
    except TypeError:
        out = model(input_ids)
    return _extract_model_logits(out)


def _encode_text_ids(tokenizer: Any, text: str, max_len: int) -> List[int]:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
    elif callable(tokenizer):
        enc = tokenizer(text)
        ids = enc["input_ids"] if isinstance(enc, dict) else enc
    else:
        raise TypeError("Tokenizer must provide .encode(text) or be callable.")
    ids_list = [int(x) for x in ids]
    if not ids_list:
        ids_list = [1]
    return ids_list[: max(2, int(max_len))]


def _resolve_special_ids(tokenizer: Any) -> Tuple[int, int]:
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        bos_id = getattr(tokenizer, "eos_token_id", None)
    if bos_id is None:
        bos_id = 1
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0
    return int(bos_id), int(pad_id)


def _audit_47467_checkpointing(model: nn.Module, ckpt_audit: Dict[str, Any]) -> Dict[str, Any]:
    """Enforces transformers#47467 and returns a serializable audit summary."""
    assert_no_moe_expert_checkpointing(model)
    expert_ckpt_violations: List[str] = []
    for name, mod in model.named_modules():
        cls_low = type(mod).__name__.lower()
        if "moeexperts" in cls_low or name.endswith(".experts"):
            if bool(getattr(mod, "gradient_checkpointing", False)):
                expert_ckpt_violations.append(name)
    if expert_ckpt_violations:
        raise RuntimeError(
            f"transformers#47467 violation detected on MoE expert modules: {expert_ckpt_violations}"
        )
    return {
        "safe": True,
        "wrapped_mixers_count": len(ckpt_audit.get("wrapped_mixers", [])),
        "skipped_experts_count": len(ckpt_audit.get("skipped_experts", [])),
        "disabled_moe_layers_count": len(ckpt_audit.get("disabled_moe_layers", [])),
        "use_reentrant": bool(ckpt_audit.get("use_reentrant", False)),
        "expert_ckpt_violations": expert_ckpt_violations,
    }


def _inspect_structural_invariants(substrate: CorticalSubstrate) -> Dict[str, Any]:
    """Checks preservation of ViT, NEXTN MTP, shared experts, SUPER, and p99 outlier experts."""
    moe_blocks = substrate.discover_moe_blocks()
    shared_experts = sum(
        1 for _, mlp, _ in moe_blocks if getattr(mlp, "shared_expert", None) is not None
    )
    preserved_mtp = getattr(substrate, "preserved_mtp_state_dict", None) or {}
    mtp_keys = [
        k for k in list(substrate.model.state_dict().keys()) + list(preserved_mtp.keys())
        if k.startswith("mtp.") or ".mtp." in k or k.startswith("mtp_")
    ]
    vit_keys = [
        k for k in substrate.model.state_dict().keys()
        if k.startswith("visual.") or ".visual." in k or k.startswith("vision_") or ".vision_" in k
    ]
    super_locked = 0
    outlier_locked = 0
    active_experts_total = 0
    if substrate.laminar_mask is not None:
        for spec in substrate.laminar_mask.layers.values():
            super_locked += len(spec.super_experts)
            outlier_locked += len(spec.outlier_experts)
            active_experts_total += len(spec.active_experts)
    total_params = sum(int(p.numel()) for p in substrate.model.parameters())
    return {
        "num_layers": len(moe_blocks),
        "shared_experts_count": int(shared_experts),
        "mtp_tensor_count": len(mtp_keys),
        "vit_tensor_count": len(vit_keys),
        "super_experts_locked": int(super_locked),
        "outlier_experts_locked": int(outlier_locked),
        "active_experts_total": int(active_experts_total),
        "ghost_router_layers": len(substrate.ghost_router_weights),
        "total_params": int(total_params),
    }


def configure_vram_safe_trainable_params(
    model: nn.Module,
    device: torch.device,
    *,
    freeze_threshold_bytes: int = 4 * (1024 ** 3),
    max_trainable_params: int = 1_200_000_000,
) -> Tuple[List[nn.Parameter], Optional[Dict[str, bool]], Dict[str, Any]]:
    """
    80 GB H100 VRAM-safe trainable subset selector for Stage 1 SFT & Stage 2 AZR RLVR.

    When running on CUDA with a large real checkpoint (`total_param_bytes > freeze_threshold_bytes`,
    e.g. `22.89B` BF16 `~42.7 GiB`), freezes heavy 3D routed expert FFN blocks (`.experts.`),
    token embeddings, and vision tower weights so `AdamW` only attaches to routing-critical &
    boundary-healing parameters (`mlp.gate`, `shared_expert`, `shared_expert_gate`, norms, `mtp`,
    and late-layer mixers capped at `<= max_trainable_params`). Keeps total VRAM well under
    `74 GiB` on a single 80 GB H100 while leaving small synthetic/CPU models full-parameter.
    """
    total_params = sum(int(p.numel()) for p in model.parameters())
    total_bytes = sum(int(p.numel()) * int(p.element_size()) for p in model.parameters())
    weight_gib = total_bytes / float(1024 ** 3)

    if device.type != "cuda" or total_bytes <= int(freeze_threshold_bytes):
        params = [p for p in model.parameters() if p.requires_grad]
        t_count = sum(int(p.numel()) for p in params)
        # BF16/FP32 grads + FP32 AdamW (m + v) estimate
        est_vram_gib = weight_gib + (t_count * 10.0) / float(1024 ** 3)
        return params, None, {
            "vram_safe_subset_active": False,
            "trainable_param_count": int(t_count),
            "total_param_count": int(total_params),
            "trainable_fraction": round(t_count / max(total_params, 1), 6),
            "weights_gib": round(weight_gib, 3),
            "estimated_steady_state_vram_gib": round(est_vram_gib, 3),
        }

    orig_req_grad = {n: bool(p.requires_grad) for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    # Tier 1: Router gates, shared experts, norms, and NEXTN MTP head
    # Tier 2: Late-layer token-mixer projections (if budget remains within max_trainable_params)
    tier1: List[Tuple[str, nn.Parameter]] = []
    tier2: List[Tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        low = name.lower()
        is_heavy_frozen = (
            ".experts." in low
            or low.endswith(".experts")
            or "embed_tokens" in low
            or low.startswith("visual.")
            or ".visual." in low
            or low.startswith("vision_")
            or "lm_head" in low
        )
        if is_heavy_frozen:
            continue
        if (
            ".mlp.gate" in low
            or "shared_expert" in low
            or "norm" in low
            or "mtp" in low
        ):
            tier1.append((name, p))
        else:
            tier2.append((name, p))

    selected: List[nn.Parameter] = []
    selected_count = 0
    for _name, p in tier1:
        n_el = int(p.numel())
        if selected_count + n_el <= int(max_trainable_params):
            p.requires_grad_(True)
            selected.append(p)
            selected_count += n_el
    # Add late-layer mixers from deepest layer backwards while remaining under budget
    for _name, p in reversed(tier2):
        n_el = int(p.numel())
        if selected_count + n_el <= int(max_trainable_params):
            p.requires_grad_(True)
            selected.append(p)
            selected_count += n_el

    # BF16 grads (2B) + FP32 AdamW moments (8B) + ~5.5 GiB #47467-checkpointed activations
    est_vram_gib = weight_gib + (selected_count * 10.0) / float(1024 ** 3) + 5.5
    return selected, orig_req_grad, {
        "vram_safe_subset_active": True,
        "trainable_param_count": int(selected_count),
        "total_param_count": int(total_params),
        "trainable_fraction": round(selected_count / max(total_params, 1), 6),
        "weights_gib": round(weight_gib, 3),
        "estimated_steady_state_vram_gib": round(est_vram_gib, 3),
    }


def restore_trainable_params(model: nn.Module, orig_req_grad: Optional[Dict[str, bool]]) -> None:
    if orig_req_grad is None:
        return
    for name, p in model.named_parameters():
        if name in orig_req_grad:
            p.requires_grad_(orig_req_grad[name])


def _stage_substrate_to_dir(
    substrate: CorticalSubstrate,
    stage_dir: Path,
    *,
    source_ckpt_dir: Optional[Path] = None,
    raw_config_override: Optional[Dict[str, Any]] = None,
    max_shard_bytes: int = 4_500_000_000,
) -> Path:
    """
    Writes `substrate.model` weights + `model.safetensors.index.json` + `config.json` +
    `ghost_receptors.safetensors` + `armstrong_laminar_mask.json` + ancillary tokenizer assets
    to `stage_dir`. Streams multi-shard `.safetensors` files shard-by-shard to keep host RAM
    bounded on `22.89B` (`~42.7 GiB`) checkpoints.
    """
    from safetensors.torch import save_file

    stage_dir.mkdir(parents=True, exist_ok=True)
    model_sd = dict(substrate.model.state_dict())
    preserved_mtp = getattr(substrate, "preserved_mtp_state_dict", None) or {}
    for k, v in preserved_mtp.items():
        if k not in model_sd:
            model_sd[k] = v
    weight_map: Dict[str, str] = {}
    total_bytes = 0

    # Preserve source multi-shard grouping when available so each shard stays <= ~5 GiB
    src_index = source_ckpt_dir / "model.safetensors.index.json" if source_ckpt_dir is not None else None
    shard_groups: List[Tuple[str, List[str]]] = []
    if src_index is not None and src_index.is_file():
        src_wm = json.loads(src_index.read_text(encoding="utf-8")).get("weight_map", {})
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
        save_file(shard_sd, str(stage_dir / shard_name))
        del shard_sd

    index_payload = {
        "metadata": {"total_size": int(total_bytes)},
        "weight_map": dict(sorted(weight_map.items())),
    }
    atomic_write_json(stage_dir / "model.safetensors.index.json", index_payload)

    if raw_config_override is not None:
        atomic_write_json(stage_dir / "config.json", raw_config_override)
    elif source_ckpt_dir is not None and (source_ckpt_dir / "config.json").exists():
        shutil.copy2(source_ckpt_dir / "config.json", stage_dir / "config.json")
    elif hasattr(substrate.model, "config") and hasattr(substrate.model.config, "save_pretrained"):
        substrate.model.config.save_pretrained(str(stage_dir))
    else:
        raw_cfg = {
            "model_type": substrate.cfg.model_type,
            "architectures": [substrate.cfg.architecture],
            "num_hidden_layers": substrate.cfg.num_hidden_layers,
            "hidden_size": substrate.cfg.hidden_size,
            "num_experts": substrate.cfg.num_experts,
            "num_experts_per_tok": substrate.cfg.num_experts_per_tok,
            "moe_intermediate_size": substrate.cfg.moe_intermediate_size,
            "shared_expert_intermediate_size": substrate.cfg.shared_expert_intermediate_size,
            "full_attention_interval": substrate.cfg.full_attention_interval,
            "mtp_num_hidden_layers": substrate.cfg.mtp_num_hidden_layers,
            "max_position_embeddings": substrate.cfg.max_position_embeddings,
            "vocab_size": substrate.cfg.vocab_size,
        }
        atomic_write_json(stage_dir / "config.json", raw_cfg)

    if source_ckpt_dir is not None:
        for fname in ANCILLARY_FILENAMES:
            cand = source_ckpt_dir / fname
            if cand.exists():
                shutil.copy2(cand, stage_dir / fname)

    if substrate.ghost_router_weights:
        ghost_sd = {
            f"layer_{l_idx}.full_router_weight": t.detach().cpu().contiguous()
            for l_idx, t in sorted(substrate.ghost_router_weights.items())
        }
        save_file(ghost_sd, str(stage_dir / "ghost_receptors.safetensors"))

    if substrate.laminar_mask is not None:
        substrate.laminar_mask.save_json(stage_dir / "armstrong_laminar_mask.json")

    return stage_dir


def _build_synthetic_gen1_checkpoint(
    proof2_mod: Any,
    work_dir: Path,
) -> Tuple[CorticalSubstrate, Any, Dict[str, List[Dict[str, Any]]], Path, Dict[str, Any]]:
    """
    Constructs a miniature domain-aligned `SyntheticQwen36MoE` (8L/32E/H=64/V=4096),
    runs CHAP profiling on calibration seed=1969, packs a real Gen-1 `.safetensors`
    checkpoint with `model.safetensors.index.json` + `ghost_receptors.safetensors`,
    and reloads via `CorticalSubstrate.from_pruned_checkpoint(...)`.
    """
    from safetensors.torch import save_file

    tokenizer = proof2_mod.SyntheticTextTokenizer(vocab_size=4096)
    base_model, synth_cfg = proof2_mod.build_synthetic_qwen36_model(
        num_layers=8,
        num_experts=32,
        hidden_size=64,
        vocab_size=4096,
    )
    chap_splits = proof2_mod.build_disjoint_split_dataset(
        "chap_calibration", per_track=6, seed=CALIBRATION_SEED
    )

    device = torch.device("cpu")
    base_substrate = CorticalSubstrate(base_model, synth_cfg.substrate)
    profiler = ChapSaliencyProfiler(synth_cfg.substrate, synth_cfg.chap)
    for split_name in ("reason", "trivia", "arith"):
        batches = proof2_mod._encode_split_rows_to_batches(
            chap_splits[split_name], tokenizer=tokenizer, device=device, use_prompt_only=True
        )
        profiler.accumulate_split(base_substrate, batches, split_name)
    laminar_mask = profiler.build_brodmann_mask()

    unpruned_dir = work_dir / "synthetic_unpruned_src"
    gen1_dir = work_dir / "synthetic_gen1_packed"
    unpruned_dir.mkdir(parents=True, exist_ok=True)

    sd = {k: v.detach().cpu().contiguous() for k, v in base_model.state_dict().items()}
    save_file(sd, str(unpruned_dir / "model.safetensors"))
    total_bytes = sum(t.numel() * t.element_size() for t in sd.values())
    atomic_write_json(
        unpruned_dir / "model.safetensors.index.json",
        {
            "metadata": {"total_size": int(total_bytes)},
            "weight_map": {k: "model.safetensors" for k in sorted(sd.keys())},
        },
    )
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
    atomic_write_json(unpruned_dir / "config.json", raw_cfg)

    packer = CheckpointSurgicalPacker(laminar_mask, surgery_generation=1)
    pack_stats = packer.pack_directory(unpruned_dir, gen1_dir, num_workers=1)

    pruned_substrate = CorticalSubstrate.from_pruned_checkpoint(
        gen1_dir, device_map="cpu", dtype=torch.float32
    )
    del base_substrate, base_model
    gc.collect()
    return pruned_substrate, tokenizer, chap_splits, gen1_dir, pack_stats


# =============================================================================
# 2. Stage 1 — `brain_v1` Cognitive-Grammar SFT Boundary Healing
# =============================================================================


def _build_seed_sft_trajectories() -> List[str]:
    """Verifiable teacher CoT traces covering arithmetic, Z3 constraints, Python, and HippoRAG facts."""
    return [
        (
            "Step 1: Multiply the orbital constants <<17*19=323>> and add offset <<323+77=400>> "
            "to obtain the final verified count 400."
        ),
        (
            "Step 1: Solve the linear invariant system [Z3: x + y == 10; x - y == 4 => x=7, y=3] "
            "and verify the product <<7*3=21>>."
        ),
        (
            "Step 1: Execute deterministic sum check [PYTHON: print(sum(range(1, 11))) => 55] "
            "and confirm double value <<55*2=110>>."
        ),
        (
            "Step 1: Retrieve grounded mission fact [FACT: Project Armstrong launch year => 2026] "
            "and compute milestone horizon <<2026+1=2027>>."
        ),
    ]


def run_stage1_brain_v1_sft(
    substrate: CorticalSubstrate,
    tokenizer: Any,
    *,
    output_dir: Path,
    sft_steps: int,
    lr: float,
    max_seq_len: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Stage 1: Rewrites verified trajectories in `brain_v1` grammar, persists & reloads via
    `armstrong.probes.read_jsonl`, builds exact `<obs>` zero-loss masks via `build_obs_token_mask`,
    enables `#47467`-safe token-mixer checkpointing, and runs real masked cross-entropy SFT steps.
    """
    t0 = time.perf_counter()

    hippo = HippoRagMemory()
    hippo.ingest_triple(
        KnowledgeTriple(
            subject="Project Armstrong",
            relation="launch year",
            obj="2026",
            surprise=1.5,
            source="stage1_sft_reference",
        )
    )
    registry = McpHotToolRegistry(hipporag=hippo, sandbox_timeout_sec=3.0)
    thalamus = ThalamusSensoryGate(max_chars=256)
    rewriter = DistillationTrajectoryRewriter(
        registry=registry,
        thalamus=thalamus,
        strict_reject_unverified=True,
        format_style="brain_v1",
    )

    raw_traces = _build_seed_sft_trajectories()
    rewritten = rewriter.rewrite_batch(raw_traces, drop_rejected=True, format_style="brain_v1")
    if not rewritten:
        raise RuntimeError("Stage 1 SFT produced zero verified brain_v1 trajectories.")

    jsonl_path = output_dir / "stage1_brain_v1_sft.jsonl"
    write_jsonl_physical(jsonl_path, [tr.to_sft_record() for tr in rewritten])
    loaded_records = read_jsonl(jsonl_path)
    if len(loaded_records) != len(rewritten):
        raise RuntimeError(
            f"JSONL round-trip mismatch: wrote {len(rewritten)}, read {len(loaded_records)}."
        )

    texts = [str(rec["text"]) for rec in loaded_records]
    bos_id, pad_id = _resolve_special_ids(tokenizer)
    encoded_targets: List[List[int]] = []
    encoded_obs_masks: List[List[int]] = []

    for txt in texts:
        t_ids = _encode_text_ids(tokenizer, txt, max_len=max_seq_len)
        o_mask = build_obs_token_mask(txt, token_ids=t_ids, tokenizer=tokenizer)
        usable = min(len(t_ids), len(o_mask))
        t_ids = t_ids[:usable]
        o_mask = o_mask[:usable]
        if not any(m == 0 for m in o_mask):
            raise RuntimeError(f"Expected <obs> masked tokens (0) in brain_v1 trajectory: {txt[:120]}")
        encoded_targets.append(t_ids)
        encoded_obs_masks.append(o_mask)

    bsz = len(encoded_targets)
    seq_len = max(len(x) for x in encoded_targets)

    # Align inputs with a leading BOS token so logits[:, t, :] predicts target_ids[:, t] directly
    full_input_ids = torch.full((bsz, seq_len + 1), pad_id, dtype=torch.long, device=device)
    target_ids = torch.full((bsz, seq_len), pad_id, dtype=torch.long, device=device)
    obs_mask_t = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)
    resp_mask_t = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)

    for i, (t_ids, o_mask) in enumerate(zip(encoded_targets, encoded_obs_masks)):
        L = len(t_ids)
        full_input_ids[i, 0] = bos_id
        full_input_ids[i, 1 : 1 + L] = torch.tensor(t_ids, dtype=torch.long, device=device)
        target_ids[i, :L] = torch.tensor(t_ids, dtype=torch.long, device=device)
        obs_mask_t[i, :L] = torch.tensor(o_mask, dtype=torch.long, device=device)
        resp_mask_t[i, :L] = 1

    model = substrate.model
    ckpt_audit_raw = configure_qwen35_moe_checkpointing(model, use_reentrant=False)
    ckpt_audit = _audit_47467_checkpointing(model, ckpt_audit_raw)

    trainable_params, orig_req_grad, vram_audit = configure_vram_safe_trainable_params(model, device)
    stabilizer = MoeRlvrStabilizer(variant="gspo_r3_stabilized")
    if orig_req_grad is None:
        orig_req_grad = {n: bool(p.requires_grad) for n, p in model.named_parameters()}
    optimizer, eff_trainable_params, frozen_norms, stab_summary = stabilizer.build_optimizer(
        model,
        trainable_params,
        lr_override=float(lr),
    )

    effective_mask = (obs_mask_t > 0) & (resp_mask_t > 0)
    obs_positions = (obs_mask_t == 0) & (resp_mask_t > 0)
    if not bool(obs_positions.any().item()):
        raise RuntimeError("Stage 1 SFT has zero <obs> positions in batch.")

    loss_history: List[float] = []
    grad_norm_history: List[float] = []
    max_obs_grad_seen = 0.0
    last_cortex_grad_norm = 0.0

    model.train()
    try:
        for _step in range(max(1, int(sft_steps))):
            stabilizer.apply_warmup(optimizer, _step)
            optimizer.zero_grad(set_to_none=True)
            logits_full = _forward_model_logits(model, full_input_ids)
            pred_logits = logits_full[:, :-1, :]
            pred_logits.retain_grad()

            # Zero out masked positions BEFORE log_softmax/cross_entropy so <obs> gradients are exact 0.0
            zero_logit = torch.zeros((), device=pred_logits.device, dtype=pred_logits.dtype)
            safe_logits = torch.where(effective_mask.unsqueeze(-1), pred_logits, zero_logit)
            safe_targets = torch.where(
                effective_mask,
                target_ids,
                torch.zeros_like(target_ids),
            )
            per_tok_ce = F.cross_entropy(
                safe_logits.float().reshape(-1, safe_logits.shape[-1]),
                safe_targets.reshape(-1),
                reduction="none",
            ).view(bsz, seq_len)
            masked_ce = torch.where(effective_mask, per_tok_ce, torch.zeros_like(per_tok_ce))
            loss = masked_ce.sum() / effective_mask.float().sum().clamp_min(1.0)

            loss.backward()

            assert pred_logits.grad is not None, "Expected pred_logits.grad after backward()."
            obs_grad_max = float(pred_logits.grad[obs_positions].abs().max().item())
            cortex_grad_norm = float(pred_logits.grad[effective_mask].float().norm().item())
            max_obs_grad_seen = max(max_obs_grad_seen, obs_grad_max)
            last_cortex_grad_norm = cortex_grad_norm

            if obs_grad_max != 0.0:
                raise AssertionError(
                    f"Stage 1 <obs> loss leak detected: max abs grad = {obs_grad_max} != 0.0!"
                )
            if not math.isfinite(float(loss.item())) or cortex_grad_norm <= 0.0:
                raise AssertionError(
                    f"Stage 1 SFT invalid gradient flow: loss={loss.item()}, cortex_grad_norm={cortex_grad_norm}"
                )

            g_norm = stabilizer.clip_and_step(optimizer, eff_trainable_params)
            grad_norm_history.append(round(float(g_norm), 6))
            loss_history.append(round(float(loss.item()), 6))
    finally:
        model.eval()
        restore_trainable_params(model, orig_req_grad)
        del optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    s1_health = MoeRlvrStabilizer.assert_stage1_health(
        initial_loss=loss_history[0],
        final_loss=loss_history[-1],
        obs_max_abs_grad=max_obs_grad_seen,
        loss_history=loss_history,
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)
    return {
        "passed": True,
        "trajectories_verified": len(loaded_records),
        "jsonl_path": str(jsonl_path),
        "steps_run": len(loss_history),
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "loss_delta": round(loss_history[-1] - loss_history[0], 6),
        "loss_history": loss_history,
        "grad_norm_history": grad_norm_history,
        "stabilizer": stab_summary,
        "circuit_breakers": s1_health,
        "active_cortex_tokens": int(effective_mask.sum().item()),
        "obs_tokens_masked": int(obs_positions.sum().item()),
        "obs_max_abs_grad": float(max_obs_grad_seen),
        "final_cortex_logit_grad_norm": round(last_cortex_grad_norm, 6),
        "checkpointing_47467_audit": ckpt_audit,
        "vram_audit": vram_audit,
        "elapsed_sec": elapsed_sec,
    }


# =============================================================================
# 3. Stage 2 — `AZR` + `Tree-GRPO`/`GiGPO` RLVR Self-Play Loop
# =============================================================================


def _azr_mixed_solver(task: AzrTask, attempt_idx: int) -> Any:
    """
    Deterministic mixed-accuracy solver for Proposer-Solver co-evolution so `r_bar`
    spans `(0, 1)` and produces non-degenerate TRR++ & GiGPO advantage contrasts.
    """
    should_solve = (attempt_idx % 2) == 0
    if task.task_type == AzrTaskType.DEDUCTION:
        if should_solve:
            return task.expected_output
        return (task.expected_output + 7) if isinstance(task.expected_output, int) else "wrong"
    if task.task_type == AzrTaskType.ABDUCTION:
        if should_solve:
            return task.inputs
        return tuple((x + 13) if isinstance(x, int) else x for x in task.inputs)
    if task.task_type == AzrTaskType.INDUCTION:
        if should_solve:
            return task.program_source
        return f"def {task.fn_name}(x):\n    return 0\n"
    return None


def run_stage2_azr_tree_grpo(
    substrate: CorticalSubstrate,
    tokenizer: Any,
    *,
    output_dir: Path,
    rlvr_steps: int,
    lr: float,
    max_seq_len: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Stage 2: Invokes `AbsoluteZeroSelfPlayEngine` (Deduction / Abduction / Induction buffers)
    + `TRR++` + `GiGPO` + `TreeGrpoLoss.compute_from_brain_v1_logits` with strict assertion
    that `<obs>...</obs>` token gradients are identically `0.0` and `#47467` holds.
    """
    t0 = time.perf_counter()

    azr_engine = AbsoluteZeroSelfPlayEngine(
        registry=McpHotToolRegistry(sandbox_timeout_sec=3.0),
        seed=CALIBRATION_SEED,
        clip_eps=0.2,
        kl_beta=0.04,
    )
    proposals: List[Tuple[AzrTaskType, str, Optional[Tuple[Any, ...]]]] = [
        (AzrTaskType.DEDUCTION, "def f_ded(x):\n    return (x * 3) + 5\n", (4,)),
        (AzrTaskType.ABDUCTION, "def f_abd(x):\n    return (x * 2) - 1\n", (6,)),
        (AzrTaskType.INDUCTION, "def f_ind(x):\n    return x * x + 1\n", None),
    ]

    rollouts, proposer_rewards = azr_engine.build_self_play_rollouts(
        proposals=proposals,
        solver_fn=_azr_mixed_solver,
        solves_per_task=4,
    )
    if not rollouts:
        raise RuntimeError("Stage 2 AZR self-play produced zero rollouts.")

    # Save rollouts to JSONL & reload via armstrong.probes.read_jsonl
    rollouts_jsonl = output_dir / "stage2_azr_rollouts.jsonl"
    write_jsonl_physical(
        rollouts_jsonl,
        [
            {
                "rollout_id": r.rollout_id,
                "task_id": r.task_id,
                "task_type": r.task_type.value,
                "role": r.role.value,
                "reward": float(r.reward),
                "verified": bool(r.verified),
                "brain_v1_text": r.brain_v1_text,
            }
            for r in rollouts
        ],
    )
    reloaded_rollout_rows = read_jsonl(rollouts_jsonl)
    if len(reloaded_rollout_rows) != len(rollouts):
        raise RuntimeError("Stage 2 AZR rollout JSONL round-trip count mismatch.")

    # Compute TRR++ & GiGPO advantages
    trr = azr_engine.compute_trr_plus_advantages(rollouts)
    branch_samples: List[TreeBranchSample] = [
        TreeBranchSample(
            prompt_id=f"{r.task_type.value}:{r.role.value}",
            branch_id=r.rollout_id,
            outcome_reward=float(trr.advantages[idx]),
            step_nodes=list(r.step_nodes),
        )
        for idx, r in enumerate(rollouts)
    ]
    gigpo_res = compute_gigpo_advantages(branch_samples, outcome_weight=0.7, step_weight=0.3)

    # Encode brain_v1 rollout texts aligned 1:1 with target_ids (leading BOS for causal shift)
    texts = [r.brain_v1_text for r in rollouts]
    bos_id, pad_id = _resolve_special_ids(tokenizer)
    id_rows = [_encode_text_ids(tokenizer, txt, max_len=max_seq_len) for txt in texts]
    bsz = len(id_rows)
    seq_len = max(len(x) for x in id_rows)

    full_input_ids = torch.full((bsz, seq_len + 1), pad_id, dtype=torch.long, device=device)
    target_ids = torch.full((bsz, seq_len), pad_id, dtype=torch.long, device=device)
    resp_mask = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)
    for i, row_ids in enumerate(id_rows):
        L = len(row_ids)
        full_input_ids[i, 0] = bos_id
        full_input_ids[i, 1 : 1 + L] = torch.tensor(row_ids, dtype=torch.long, device=device)
        target_ids[i, :L] = torch.tensor(row_ids, dtype=torch.long, device=device)
        resp_mask[i, :L] = 1

    obs_mask_verify = build_brain_v1_obs_mask(
        texts=texts,
        token_id_batches=target_ids,
        tokenizer=tokenizer,
        device=device,
    )
    obs_positions = (obs_mask_verify == 0) & (resp_mask > 0)
    cortex_positions = (obs_mask_verify > 0) & (resp_mask > 0)
    if not bool(obs_positions.any().item()):
        raise RuntimeError("Stage 2 AZR batch has zero <obs> masked tokens.")
    if not bool(cortex_positions.any().item()):
        raise RuntimeError("Stage 2 AZR batch has zero active cortex tokens.")

    token_adv = build_token_advantage_tensor(
        branch_samples,
        gigpo_res,
        seq_len=seq_len,
        obs_token_mask=obs_mask_verify,
        device=device,
    )
    trr_vec = (
        torch.tensor(trr.advantages, dtype=token_adv.dtype, device=device)
        .unsqueeze(-1)
        .expand_as(token_adv)
    )
    combined_adv = torch.where(
        obs_mask_verify > 0,
        0.5 * token_adv + 0.5 * trr_vec,
        torch.zeros_like(token_adv),
    )

    model = substrate.model
    ckpt_audit_raw = configure_qwen35_moe_checkpointing(model, use_reentrant=False)
    ckpt_audit = _audit_47467_checkpointing(model, ckpt_audit_raw)

    # Snapshot initial reference & rollout log-probs AND R3 top-K routing masks before RL updates
    stabilizer = MoeRlvrStabilizer(variant="gspo_r3_stabilized")
    r3_lock = R3RoutingReplayLock(top_k=int(getattr(substrate.cfg, "num_experts_per_tok", 4)))
    model.eval()
    with torch.no_grad():
        with r3_lock.capture_rollout(substrate):
            ref_logits = _forward_model_logits(model, full_input_ids)[:, :-1, :].float()
        ref_lp_vocab = F.log_softmax(ref_logits, dim=-1)
        ref_log_probs = ref_lp_vocab.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
        old_log_probs = ref_log_probs.detach().clone()

    trainable_params, orig_req_grad, vram_audit = configure_vram_safe_trainable_params(model, device)
    if orig_req_grad is None:
        orig_req_grad = {n: bool(p.requires_grad) for n, p in model.named_parameters()}
    optimizer, eff_trainable_params, _frozen_norms, stab_summary = stabilizer.build_optimizer(
        model,
        trainable_params,
        lr_override=float(lr),
    )

    loss_history: List[float] = []
    kl_history: List[float] = []
    approx_kl_history: List[float] = []
    grad_norm_history: List[float] = []
    max_obs_grad_seen = 0.0
    last_cortex_grad_norm = 0.0
    last_metrics: Dict[str, float] = {}

    model.train()
    try:
        for _step in range(max(1, int(rlvr_steps))):
            stabilizer.apply_warmup(optimizer, _step)
            optimizer.zero_grad(set_to_none=True)
            with r3_lock.replay_locked(substrate, enabled=bool(stabilizer.cfg.use_r3_routing_replay)):
                cur_logits = _forward_model_logits(model, full_input_ids)[:, :-1, :]
            cur_logits.retain_grad()

            loss, metrics_t = stabilizer.compute_stabilized_grpo_loss(
                logits=cur_logits,
                target_ids=target_ids,
                old_log_probs=old_log_probs,
                ref_log_probs=ref_log_probs,
                advantages=combined_adv,
                obs_mask=obs_mask_verify,
                response_mask=resp_mask,
            )
            loss.backward()

            assert cur_logits.grad is not None, "Expected cur_logits.grad after backward()."
            obs_grad_max = float(cur_logits.grad[obs_positions].abs().max().item())
            cortex_grad_norm = float(cur_logits.grad[cortex_positions].float().norm().item())
            max_obs_grad_seen = max(max_obs_grad_seen, obs_grad_max)
            last_cortex_grad_norm = cortex_grad_norm

            if obs_grad_max != 0.0:
                raise AssertionError(
                    f"Stage 2 Tree-GRPO <obs> gradient leak: max abs grad = {obs_grad_max} != 0.0!"
                )
            if not math.isfinite(float(loss.item())):
                raise AssertionError(f"Stage 2 Tree-GRPO produced non-finite loss: {loss.item()}")

            g_norm = stabilizer.clip_and_step(optimizer, eff_trainable_params)
            grad_norm_history.append(round(float(g_norm), 6))

            loss_history.append(round(float(loss.item()), 6))
            kl_history.append(round(float(metrics_t["kl_loss"].item()), 6))
            approx_kl_history.append(round(float(metrics_t["approx_kl"].item()), 6))
            last_metrics = {k: round(float(v.item()), 6) for k, v in metrics_t.items()}
    finally:
        model.eval()
        restore_trainable_params(model, orig_req_grad)
        del optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    max_approx_kl = max(approx_kl_history) if approx_kl_history else 0.0
    s2_health = MoeRlvrStabilizer.assert_stage2_health(
        max_approx_kl=max_approx_kl,
        obs_max_abs_grad=max_obs_grad_seen,
        loss_history=loss_history,
        grad_norms=grad_norm_history,
        kl_ceiling=0.5,
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)
    return {
        "passed": True,
        "rollouts_count": len(rollouts),
        "rollouts_jsonl": str(rollouts_jsonl),
        "buffer_sizes": {
            "B_ded": len(azr_engine.B_ded),
            "B_abd": len(azr_engine.B_abd),
            "B_ind": len(azr_engine.B_ind),
        },
        "proposer_rewards": {k: round(float(v), 6) for k, v in proposer_rewards.items()},
        "steps_run": len(loss_history),
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "loss_delta": round(loss_history[-1] - loss_history[0], 6),
        "loss_history": loss_history,
        "kl_history": kl_history,
        "approx_kl_history": approx_kl_history,
        "max_approx_kl": round(float(max_approx_kl), 6),
        "grad_norm_history": grad_norm_history,
        "stabilizer": {**stab_summary, "r3_capture_hits": r3_lock.capture_hits, "r3_replay_hits": r3_lock.replay_hits},
        "circuit_breakers": s2_health,
        "final_metrics": last_metrics,
        "active_cortex_tokens": int(cortex_positions.sum().item()),
        "obs_tokens_masked": int(obs_positions.sum().item()),
        "obs_max_abs_grad": float(max_obs_grad_seen),
        "final_cortex_logit_grad_norm": round(last_cortex_grad_norm, 6),
        "checkpointing_47467_audit": ckpt_audit,
        "vram_audit": vram_audit,
        "elapsed_sec": elapsed_sec,
    }


# =============================================================================
# 4. Stage 3 — Full Omega Verification (`09_verify_real_checkpoint.py --enable-omega`)
# =============================================================================


def run_stage3_omega_verification(
    proof2_mod: Any,
    substrate: CorticalSubstrate,
    tokenizer: Any,
    *,
    synthetic_smoke: bool,
    source_ckpt_dir: Optional[Path],
    chap_splits: Optional[Dict[str, List[Dict[str, Any]]]],
    output_dir: Path,
    eval_seed: int,
    eval_per_track: int,
    device: torch.device,
    enable_connectome: bool = False,
    sentinel_thresholds: Optional[str] = None,
    save_trained_checkpoint: Optional[Path] = None,
    reload_substrate_after: bool = True,
) -> Dict[str, Any]:
    """
    Stage 3: Executes Proof-2 closed-book vs. Ghost-interrupted neuromorphic arm PLUS
    all Phase-2 Omega extensions (`CASE`, `MacroBlockRecurrentDepthEngine`, `EphemeralTaskLoRA`,
    `PooledEvolutionarySynthesizer`, and 6-track `agi_gauntlet` via `build_omega_solver_hooks`)
    on held-out `eval_seed` (strictly disjoint from `1969`).
    """
    t0 = time.perf_counter()
    validate_eval_seed_strict(eval_seed)
    threshold_cal_seed = DEFAULT_THRESHOLD_CAL_SEED if eval_seed != DEFAULT_THRESHOLD_CAL_SEED else (eval_seed + 2)
    proof2_mod.validate_proof2_seeds(eval_seed, threshold_cal_seed)

    stage3_report_path = output_dir / "stage3_proof2_omega_report.json"
    trained_ckpt_dir: Optional[Path] = None

    if not synthetic_smoke:
        stage2_ckpt_dir = (
            Path(save_trained_checkpoint)
            if save_trained_checkpoint is not None
            else (output_dir / "stage2_omega_rl_checkpoint")
        )
        _stage_substrate_to_dir(
            substrate,
            stage2_ckpt_dir,
            source_ckpt_dir=source_ckpt_dir,
        )
        trained_ckpt_dir = stage2_ckpt_dir
        proof2_argv = [
            "--checkpoint-dir",
            str(stage2_ckpt_dir),
            "--seed",
            str(eval_seed),
            "--threshold-calibration-seed",
            str(threshold_cal_seed),
            "--per-track",
            str(max(1, int(eval_per_track))),
            "--enable-omega",
            "--out-report",
            str(stage3_report_path),
        ]
        if sentinel_thresholds:
            proof2_argv.extend(["--thresholds", str(sentinel_thresholds)])
        if enable_connectome:
            proof2_argv.append("--enable-connectome")
        proof2_args = proof2_mod.parse_args(proof2_argv)

        # Offload in-process Stage-2 weights from GPU VRAM before Proof-2 loads stage2_ckpt_dir
        # so an 80 GB H100 never holds two 42.7 GiB copies simultaneously.
        offloaded_to_cpu = False
        if device.type == "cuda":
            substrate.model.to("cpu")
            offloaded_to_cpu = True
            gc.collect()
            torch.cuda.empty_cache()
        try:
            full_report = proof2_mod.run_proof2_verification(proof2_args)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if offloaded_to_cpu and reload_substrate_after:
                substrate.model.to(device)
    else:
        if save_trained_checkpoint is not None:
            _stage_substrate_to_dir(
                substrate,
                Path(save_trained_checkpoint),
                source_ckpt_dir=source_ckpt_dir,
            )
            trained_ckpt_dir = Path(save_trained_checkpoint)
        # Evaluate the EXACT Stage-2-trained synthetic checkpoint through 09_verify_real_checkpoint's
        # anti-leakage Proof-2 + --enable-omega pipeline!
        per_track = max(1, int(eval_per_track))
        eval_splits = proof2_mod.build_disjoint_split_dataset(
            "proof2_eval", per_track=per_track, seed=eval_seed
        )
        threshold_splits = proof2_mod.build_disjoint_split_dataset(
            "threshold_calibration", per_track=per_track, seed=threshold_cal_seed
        )
        hipporag = proof2_mod.build_independent_hipporag_corpus(corpus_jsonl=None)
        overlap_audit = proof2_mod.verify_zero_split_overlap(
            chap_splits=chap_splits,
            threshold_splits=threshold_splits,
            eval_splits=eval_splits,
            hipporag_memory=hipporag,
        )

        laminar_mask = substrate.laminar_mask
        if laminar_mask is None:
            raise RuntimeError("Stage 3 synthetic verification requires laminar_mask on substrate.")

        thresholds_dict, threshold_source, cal_auroc = proof2_mod._calibrate_or_load_thresholds(
            pruned_substrate=substrate,
            laminar_mask=laminar_mask,
            threshold_splits=threshold_splits,
            tokenizer=tokenizer,
            thresholds_path="",
            eval_seed=eval_seed,
            threshold_cal_seed=threshold_cal_seed,
            is_synthetic=True,
            device=device,
        )
        closed_book = proof2_mod._evaluate_closed_book_arm(
            substrate=substrate,
            laminar_mask=laminar_mask,
            eval_splits=eval_splits,
            tokenizer=tokenizer,
            max_new_tokens=16,
            device=device,
        )
        neuro_arm, ghost_metrics, perf = proof2_mod._evaluate_neuromorphic_arm(
            pruned_substrate=substrate,
            laminar_mask=laminar_mask,
            thresholds_dict=thresholds_dict,
            eval_splits=eval_splits,
            hipporag=hipporag,
            tokenizer=tokenizer,
            max_new_tokens=16,
            device=device,
        )
        omega_ext = proof2_mod._evaluate_omega_extensions(
            pruned_substrate=substrate,
            eval_splits=eval_splits,
            tokenizer=tokenizer,
            seed=eval_seed,
            per_track=per_track,
            device=device,
        )
        connectome_ext: Optional[Dict[str, Any]] = None
        if enable_connectome:
            connectome_ext = proof2_mod._evaluate_connectome_v070(
                pruned_substrate=substrate,
                laminar_mask=laminar_mask,
                eval_splits=eval_splits,
                tokenizer=tokenizer,
                seed=eval_seed,
                device=device,
            )
        delta_tool_vs_closed = round(
            float(neuro_arm["overall"]) - float(closed_book["overall"]), 6
        )
        full_report = {
            "evaluation_environment": "synthetic_cpu_trained_stage2",
            "timestamp_utc": utc_now_iso(),
            "seed": int(eval_seed),
            "threshold_calibration_seed": int(threshold_cal_seed),
            "per_track": per_track,
            "threshold_source": threshold_source,
            "overlap_audit": overlap_audit,
            "closed_book_pruned": closed_book,
            "neuromorphic_tool_pruned": neuro_arm,
            "proof2_deltas": {"delta_tool_vs_closed": delta_tool_vs_closed},
            "ghost_alarm_metrics": ghost_metrics,
            "performance": perf,
            "threshold_calibration_auroc": cal_auroc,
            "omega_verification": omega_ext,
        }
        if connectome_ext is not None:
            full_report["connectome_v070"] = connectome_ext
        atomic_write_json(stage3_report_path, full_report)

    omega = full_report.get("omega_verification") or {}
    rec_ok = bool(omega.get("recurrent_depth", {}).get("logits_finite", False)) and bool(
        omega.get("recurrent_depth", {}).get("cache_isolated", False)
    )
    eph_ok = bool(omega.get("ephemeral_task_lora", {}).get("zero_residue_ok", False))
    rex_ok = bool(omega.get("pooled_evolutionary_synthesizer", {}).get("rex_exact_solved", False))
    gauntlet = omega.get("agi_gauntlet_omega", {})
    gauntlet_ok = int(gauntlet.get("total_tasks", 0)) > 0 and float(gauntlet.get("composite_score", 0.0)) >= 0.0
    connectome_rep = full_report.get("connectome_v070")
    connectome_ok = True if not enable_connectome else bool(
        isinstance(connectome_rep, dict) and connectome_rep.get("passed", False)
    )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    stage3_out: Dict[str, Any] = {
        "passed": bool(rec_ok and eph_ok and rex_ok and gauntlet_ok and connectome_ok),
        "seed": int(eval_seed),
        "per_track": int(eval_per_track),
        "proof2_report_path": str(stage3_report_path),
        "closed_book_overall": float(full_report["closed_book_pruned"]["overall"]),
        "neuromorphic_tool_overall": float(full_report["neuromorphic_tool_pruned"]["overall"]),
        "delta_tool_vs_closed": float(full_report["proof2_deltas"]["delta_tool_vs_closed"]),
        "omega_checks": {
            "recurrent_depth_ok": rec_ok,
            "ephemeral_lora_zero_residue_ok": eph_ok,
            "rex_exact_solved": rex_ok,
            "agi_gauntlet_composite_score": float(gauntlet.get("composite_score", 0.0)),
            "agi_gauntlet_total_tasks": int(gauntlet.get("total_tasks", 0)),
        },
        "omega_verification": omega,
        "elapsed_sec": elapsed_sec,
    }
    if connectome_rep is not None:
        stage3_out["connectome_v070"] = connectome_rep
    if trained_ckpt_dir is not None:
        stage3_out["trained_checkpoint_dir"] = str(trained_ckpt_dir)
    return stage3_out


# =============================================================================
# 5. Stage 4 — Gen-2 (~11.8B) & Gen-3 (~9B) Iterative CHAP + SVD + Packing
# =============================================================================


def _remap_packed_mask_to_original_space(
    packed_mask: BrodmannLaminarMask,
    orig_gen1_mask: Optional[BrodmannLaminarMask],
) -> BrodmannLaminarMask:
    """
    Remaps a Gen-2/Gen-3 mask computed over Gen-1 packed expert indices `0..K1_l-1` back into
    the original full router coordinate space (`0..E_orig-1`, e.g. 256 experts on Qwen3.6) so
    the intact `ghost_receptors.safetensors` router bank and `AccGhostMonitor` stay exact.
    """
    if orig_gen1_mask is None:
        return packed_mask

    remapped = BrodmannLaminarMask(
        model_id=orig_gen1_mask.model_id,
        num_layers=orig_gen1_mask.num_layers,
        num_experts_per_layer=orig_gen1_mask.num_experts_per_layer,
        surgery_generation=int(packed_mask.surgery_generation),
        svd_compressed_experts=copy.deepcopy(packed_mask.svd_compressed_experts),
    )
    e_orig = orig_gen1_mask.num_experts_per_layer

    for l_idx, p_spec in sorted(packed_mask.layers.items()):
        g1_spec = orig_gen1_mask.layers.get(l_idx)
        if g1_spec is None:
            remapped.layers[l_idx] = copy.deepcopy(p_spec)
            continue

        g1_active = list(g1_spec.active_experts)

        def _to_orig(idx_list: Sequence[int]) -> List[int]:
            return sorted({g1_active[i] for i in idx_list if 0 <= i < len(g1_active)})

        active_orig = _to_orig(p_spec.active_experts)
        active_orig_set = set(active_orig)
        super_orig = sorted(set(_to_orig(p_spec.super_experts)) | (set(g1_spec.super_experts) & active_orig_set))
        outlier_orig = sorted(
            set(_to_orig(p_spec.outlier_experts)) | (set(g1_spec.outlier_experts) & active_orig_set)
        )

        # Preserve Gen-1 Ghost tags and classify newly excised Gen-2/Gen-3 experts
        new_fact = set(g1_spec.ghost_fact_experts) | set(_to_orig(p_spec.ghost_fact_experts))
        new_calc = set(g1_spec.ghost_calc_experts) | set(_to_orig(p_spec.ghost_calc_experts))
        new_idle = set(g1_spec.ghost_dormant_experts) | set(_to_orig(p_spec.ghost_dormant_experts))

        ghost_fact = sorted(e for e in new_fact if e not in active_orig_set)
        ghost_calc = sorted(e for e in new_calc if e not in active_orig_set and e not in new_fact)
        used = active_orig_set | set(ghost_fact) | set(ghost_calc)
        ghost_idle = sorted(e for e in range(e_orig) if e not in used)

        # Preserve full-length chap_scores aligned with 0..e_orig-1
        scores = list(g1_spec.chap_scores) if len(g1_spec.chap_scores) == e_orig else [0.0] * e_orig
        for packed_i, orig_e in enumerate(g1_active):
            if packed_i < len(p_spec.chap_scores) and 0 <= orig_e < e_orig:
                scores[orig_e] = float(p_spec.chap_scores[packed_i])

        remapped.layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=active_orig,
            super_experts=super_orig,
            ghost_fact_experts=ghost_fact,
            ghost_calc_experts=ghost_calc,
            ghost_dormant_experts=ghost_idle,
            chap_scores=scores,
            outlier_experts=outlier_orig,
        )

    return remapped


def run_stage4_gen2_gen3_cut(
    proof2_mod: Any,
    substrate: CorticalSubstrate,
    tokenizer: Any,
    *,
    output_dir: Path,
    source_ckpt_dir: Optional[Path],
    chap_splits: Optional[Dict[str, List[Dict[str, Any]]]],
    heal_steps_per_gen: int,
    lr: float,
    device: torch.device,
    enable_connectome: bool = False,
) -> Dict[str, Any]:
    """
    Stage 4: Executes Gen-2 (~11.8B equiv) and Gen-3 (~9B equiv) Iterative CHAP + Adaptive
    Intra-Expert SVD + `#47467`-safe Boundary Distillation surgery, packs `.safetensors` +
    intact `ghost_receptors.safetensors` + `model.safetensors.index.json` via
    `CheckpointSurgicalPacker.pack_directory`, and verifies exact reload via
    `CorticalSubstrate.from_pruned_checkpoint(...)`.
    """
    from safetensors.torch import save_file

    t0 = time.perf_counter()

    orig_gen1_mask = copy.deepcopy(substrate.laminar_mask)
    orig_ghost_routers = {
        int(k): v.detach().cpu().clone()
        for k, v in substrate.ghost_router_weights.items()
    }
    gen1_invariants = _inspect_structural_invariants(substrate)

    moe_blocks = substrate.discover_moe_blocks()
    num_layers = len(moe_blocks)
    per_layer_k1: Dict[int, int] = {}
    for l_idx, mlp, gate in moe_blocks:
        w = getattr(gate, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            per_layer_k1[l_idx] = int(w.shape[0])
        else:
            experts = getattr(mlp, "experts", None)
            per_layer_k1[l_idx] = len(experts) if isinstance(experts, nn.ModuleList) else substrate.cfg.num_experts

    max_k1 = max(per_layer_k1.values())
    e_orig = orig_gen1_mask.num_experts_per_layer if orig_gen1_mask is not None else max_k1
    top_k = max(1, min(int(substrate.cfg.num_experts_per_tok), min(per_layer_k1.values())))

    # Calibration batches strictly on seed=1969 (never eval seed 2027)
    splits = chap_splits or proof2_mod.build_disjoint_split_dataset(
        "chap_calibration", per_track=6, seed=CALIBRATION_SEED
    )
    split_batches: Dict[str, List[torch.Tensor]] = {}
    for split_name in ("reason", "trivia", "arith"):
        batches = proof2_mod._encode_split_rows_to_batches(
            splits[split_name], tokenizer=tokenizer, device=device, use_prompt_only=True
        )
        split_batches[split_name] = [b[:, :24] for b in batches[:4]]

    # Profile current Gen-1 packed model on seed=1969
    profiler_sub_cfg = copy.deepcopy(substrate.cfg)
    profiler_sub_cfg.num_hidden_layers = num_layers
    profiler_sub_cfg.num_experts = max_k1
    profiler_sub_cfg.num_experts_per_tok = top_k

    chap_cfg = ChapSurgeryConfig(
        lambda_trivia=1.15,
        lambda_arith=1.25,
        super_expert_top_quantile=0.05,
        outlier_expert_lock_ratio=0.05,
        min_active_experts_per_layer=top_k,
        sensory_retention=0.80,
        associative_retention=0.45,
        prefrontal_retention=0.70,
        activation_norm_mode="exact_swiglu",
    )
    profiler = ChapSaliencyProfiler(profiler_sub_cfg, chap_cfg)
    for split_name in ("reason", "trivia", "arith"):
        profiler.accumulate_split(substrate, split_batches[split_name], split_name)

    # Construct prev_mask in Gen-1 packed coordinate space `0..K1_l-1`
    prev_packed_mask = BrodmannLaminarMask(
        model_id=substrate.cfg.hf_repo_id,
        num_layers=num_layers,
        num_experts_per_layer=max_k1,
        surgery_generation=1,
    )
    for l_idx in range(num_layers):
        k1 = per_layer_k1[l_idx]
        prev_packed_mask.layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=list(range(k1)),
            super_experts=[],
            ghost_fact_experts=[],
            ghost_calc_experts=[],
            ghost_dormant_experts=[],
            chap_scores=[0.0] * max_k1,
            outlier_experts=[],
        )

    # Compute Gen-2 (~11.8B equiv) and Gen-3 (~9B equiv) target retentions cleanly
    total_k1 = sum(per_layer_k1.values())
    cur_ratio_orig = total_k1 / float(max(num_layers * e_orig, 1))
    min_possible_ratio_orig = (num_layers * top_k) / float(max(num_layers * e_orig, 1))

    if e_orig >= 64:
        target_orig_gen2 = max(min_possible_ratio_orig * 1.25, min(0.28, cur_ratio_orig * 0.62))
        target_orig_gen3 = max(min_possible_ratio_orig * 1.05, min(0.18, target_orig_gen2 * 0.65))
    else:
        target_orig_gen2 = max(min_possible_ratio_orig * 1.30, min(0.28, cur_ratio_orig * 0.62))
        target_orig_gen3 = max(min_possible_ratio_orig * 1.05, min(0.18, target_orig_gen2 * 0.68))

    # Convert target retention relative to original E_orig into profiler's max_k1 coordinate scale
    prof_target_gen2 = min(0.95, target_orig_gen2 * (float(e_orig) / float(max(max_k1, 1))))
    prof_target_gen3 = min(prof_target_gen2 * 0.85, target_orig_gen3 * (float(e_orig) / float(max(max_k1, 1))))

    surgeon = IterativeChapSvdSurgeon(
        generation_retentions=(prof_target_gen2, prof_target_gen3),
        svd_layer_frac_range=(0.25, 0.80),
        svd_energy_threshold=0.92,
        svd_max_rank_ratio=0.50,
        svd_min_rank=2,
        cold_expert_bottom_fraction=0.50,
        fold_svd_into_weights=True,
        base_total_params_b=35.0,
        base_non_routed_params_b=4.5,
    )
    trainer = BoundaryDistillationTrainer(
        temperature=1.0,
        beta_hidden=0.5,
        lr=float(lr),
        seed=CALIBRATION_SEED,
        enable_safe_checkpointing=True,
        use_reentrant=False,
    )

    # Create intact teacher reference snapshot for boundary distillation (fits CPU / H100; safe fallback on small VRAM)
    can_deepcopy_teacher = True
    if device.type == "cuda":
        try:
            total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
            model_mem_gb = sum(p.numel() * p.element_size() for p in substrate.model.parameters()) / (1024.0 ** 3)
            if total_vram_gb < (model_mem_gb * 2.4 + 6.0):
                can_deepcopy_teacher = False
        except Exception:
            can_deepcopy_teacher = False

    teacher_substrate = copy.deepcopy(substrate) if can_deepcopy_teacher else substrate
    if teacher_substrate is not substrate:
        teacher_substrate.model.eval()

    # Load clean base config for packing
    base_raw_cfg: Optional[Dict[str, Any]] = None
    if source_ckpt_dir is not None and (source_ckpt_dir / "config.json").exists():
        base_raw_cfg = json.loads((source_ckpt_dir / "config.json").read_text(encoding="utf-8"))
        base_raw_cfg.pop("armstrong_surgery", None)

    generations_report: Dict[str, Any] = {}
    cur_prev_mask = prev_packed_mask
    dtype_reload = torch.bfloat16 if device.type == "cuda" else torch.float32
    dev_map_reload = "auto" if device.type == "cuda" else "cpu"

    for gen_num, prof_target, orig_target in (
        (2, prof_target_gen2, target_orig_gen2),
        (3, prof_target_gen3, target_orig_gen3),
    ):
        gen_key = f"gen{gen_num}"
        gen_out_dir = output_dir / f"{gen_key}_packed_checkpoint"
        if gen_out_dir.exists():
            shutil.rmtree(gen_out_dir)

        packed_mask = surgeon.build_generation_mask(
            profiler,
            target_overall_retention=prof_target,
            generation=gen_num,
            prev_mask=cur_prev_mask,
        )
        # Ensure strict shrinkage relative to previous generation when possible
        prev_total_active = sum(len(s.active_experts) for s in cur_prev_mask.layers.values())
        cur_total_active = sum(len(s.active_experts) for s in packed_mask.layers.values())
        if cur_total_active >= prev_total_active:
            for l_idx in sorted(packed_mask.layers.keys()):
                spec_l = packed_mask.layers[l_idx]
                locked = set(spec_l.super_experts) | set(spec_l.outlier_experts)
                removable = [e for e in spec_l.active_experts if e not in locked]
                if len(spec_l.active_experts) > top_k and removable:
                    drop_e = min(removable, key=lambda e: (spec_l.chap_scores[e], e))
                    spec_l.active_experts.remove(drop_e)
                    spec_l.ghost_dormant_experts.append(drop_e)
                    break

        svd_specs = surgeon.apply_intra_expert_svd(substrate, packed_mask)

        # Optional v0.7.0 Closed-Form Ridge healing (strictly on CALIBRATION_SEED=1969)
        ridge_heal_summary: Optional[Dict[str, Any]] = None
        if enable_connectome:
            from armstrong.cortex.ridge_compensation import (
                ClosedFormRidgeCompensator,
                RidgeCompensationConfig,
            )

            ridge_comp = ClosedFormRidgeCompensator(
                RidgeCompensationConfig(
                    target_mode="shared_expert",
                    ridge_lambda=1e-2,
                    calibration_seed=CALIBRATION_SEED,
                )
            )
            ref_active_map = {l_idx: list(range(per_layer_k1[l_idx])) for l_idx in per_layer_k1}
            tgt_active_map = {l_idx: list(s.active_experts) for l_idx, s in packed_mask.layers.items()}
            ridge_rep = ridge_comp.heal_model(
                substrate,
                reference_mask_or_fn=ref_active_map,
                target_mask_or_fn=tgt_active_map,
                calibration_input_ids=split_batches["reason"],
            )
            ridge_heal_summary = {
                "target_mode": str(ridge_rep.target_mode),
                "calibration_seed": int(ridge_rep.calibration_seed),
                "chosen_step_size": float(ridge_rep.chosen_step_size),
                "mean_residual_mse_before": round(float(ridge_rep.mean_residual_mse_before), 8),
                "mean_residual_mse_after": round(float(ridge_rep.mean_residual_mse_after), 8),
                "residual_mse_reduction_pct": round(float(ridge_rep.residual_mse_reduction_pct), 4),
                "logit_kl_before": round(float(ridge_rep.logit_kl_before), 8),
                "logit_kl_after": round(float(ridge_rep.logit_kl_after), 8),
                "mtp_kl_preserved": bool(ridge_rep.mtp_kl_preserved),
            }

        # Attach per-layer Cale mask supporting heterogeneous Gen-1 layer expert counts (K1_l)
        per_layer_add_masks: Dict[int, torch.Tensor] = {}
        for l_idx, spec_l in packed_mask.layers.items():
            k1_l = int(per_layer_k1[l_idx])
            m = torch.full((k1_l,), float("-inf"), dtype=torch.float32)
            valid_active = [e for e in spec_l.active_experts if 0 <= e < k1_l]
            m[valid_active] = 0.0
            per_layer_add_masks[l_idx] = m

        def _hetero_cale_interceptor(layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
            mask_vec = per_layer_add_masks.get(layer_idx)
            if mask_vec is None or int(router_logits.shape[-1]) != int(mask_vec.shape[0]):
                return router_logits
            dev_mask = mask_vec.to(device=router_logits.device, dtype=torch.float32)
            full_lp = F.log_softmax(router_logits.float(), dim=-1)
            masked_lp = full_lp + dev_mask.unsqueeze(0)
            surviving_log_mass = torch.logsumexp(masked_lp, dim=-1, keepdim=True)
            return (masked_lp - surviving_log_mass).to(dtype=router_logits.dtype)

        substrate.attach_router_hooks(_hetero_cale_interceptor)
        try:
            bd_res = trainer.heal(
                teacher_substrate=teacher_substrate,
                student_substrate=substrate,
                reason_batches=split_batches["reason"],
                num_steps=max(1, int(heal_steps_per_gen)),
                laminar_mask=None,
            )
        finally:
            substrate.clear_hooks()
        bd_ckpt_audit = _audit_47467_checkpointing(substrate.model, bd_res.checkpointing_audit)

        # Restore intact original full router bank (e.g. [256, 2048]) & remapped laminar mask
        remapped_mask = _remap_packed_mask_to_original_space(packed_mask, orig_gen1_mask)
        connectome_obj: Optional[Any] = None
        matryoshka_obj: Optional[Any] = None
        if enable_connectome:
            from armstrong.experimental.connectome_3d import PLASTIC_LOBES, Connectome3DTopology
            from armstrong.experimental.matryoshka_slicing import MatryoshkaSliceRuntime

            connectome_obj = Connectome3DTopology.from_laminar_mask(
                remapped_mask,
                router_weights=orig_ghost_routers if orig_ghost_routers else None,
                seed=CALIBRATION_SEED,
            )
            lobe_map_pack = {
                int(l_idx): {
                    lb.value: connectome_obj.unlocked_experts_in_lobe(l_idx, lb)
                    for lb in PLASTIC_LOBES
                }
                for l_idx in sorted(connectome_obj.coords)
            }
            matryoshka_obj = MatryoshkaSliceRuntime(
                laminar_mask=remapped_mask,
                lobe_map=lobe_map_pack,
                top_k=top_k,
                min_experts_per_layer=top_k,
            )

        # Stage current student weights and physically pack via CheckpointSurgicalPacker.pack_directory
        with tempfile.TemporaryDirectory(prefix=f"armstrong_stage4_{gen_key}_src_") as tmp_stage:
            stage_src_dir = _stage_substrate_to_dir(
                substrate,
                Path(tmp_stage),
                source_ckpt_dir=source_ckpt_dir,
                raw_config_override=base_raw_cfg,
            )
            packer = CheckpointSurgicalPacker(
                packed_mask,
                surgery_generation=gen_num,
                connectome_3d=connectome_obj,
                matryoshka_runtime=matryoshka_obj,
            )
            pack_stats = packer.pack_directory(stage_src_dir, gen_out_dir, num_workers=1)

        remapped_mask.save_json(gen_out_dir / "armstrong_laminar_mask.json")
        if orig_ghost_routers:
            save_file(
                {
                    f"layer_{l_idx}.full_router_weight": t
                    for l_idx, t in sorted(orig_ghost_routers.items())
                },
                str(gen_out_dir / "ghost_receptors.safetensors"),
            )

        connectome_meta_packed = False
        matryoshka_meta_packed = False
        if enable_connectome:
            packed_cfg_json = json.loads((gen_out_dir / "config.json").read_text(encoding="utf-8"))
            surg_section = packed_cfg_json.get("armstrong_surgery", {})
            connectome_meta_packed = isinstance(surg_section.get("connectome_3d"), dict)
            matryoshka_meta_packed = isinstance(surg_section.get("matryoshka_order"), dict)
            if not (connectome_meta_packed and matryoshka_meta_packed):
                raise RuntimeError(
                    f"Stage 4 {gen_key} missing connectome_3d / matryoshka_order in config.json!"
                )

        # Verify required packed artifacts exist
        required_files = [
            gen_out_dir / "config.json",
            gen_out_dir / "ghost_receptors.safetensors",
            gen_out_dir / "model.safetensors.index.json",
            gen_out_dir / "armstrong_laminar_mask.json",
        ]
        missing_files = [str(p.name) for p in required_files if not p.exists()]
        if missing_files:
            raise RuntimeError(f"Stage 4 {gen_key} missing packed artifacts: {missing_files}")

        # Verify exact reload via CorticalSubstrate.from_pruned_checkpoint(...)
        reloaded = CorticalSubstrate.from_pruned_checkpoint(
            gen_out_dir,
            device_map=dev_map_reload,
            dtype=dtype_reload,
        )
        if reloaded.laminar_mask is None:
            raise RuntimeError(f"Stage 4 {gen_key} reloaded checkpoint missing laminar_mask.")
        if int(reloaded.laminar_mask.surgery_generation) != gen_num:
            raise RuntimeError(
                f"Stage 4 {gen_key} surgery_generation mismatch: "
                f"expected {gen_num}, got {reloaded.laminar_mask.surgery_generation}."
            )
        if len(reloaded.ghost_router_weights) != num_layers:
            raise RuntimeError(
                f"Stage 4 {gen_key} ghost_router_weights layer count mismatch: "
                f"{len(reloaded.ghost_router_weights)} != {num_layers}."
            )

        reload_invariants = _inspect_structural_invariants(reloaded)
        if reload_invariants["shared_experts_count"] != gen1_invariants["shared_experts_count"]:
            raise RuntimeError(f"Stage 4 {gen_key} shared expert count changed on reload!")
        if reload_invariants["mtp_tensor_count"] != gen1_invariants["mtp_tensor_count"]:
            raise RuntimeError(f"Stage 4 {gen_key} NEXTN MTP tensor count changed on reload!")
        if reload_invariants["vit_tensor_count"] != gen1_invariants["vit_tensor_count"]:
            raise RuntimeError(f"Stage 4 {gen_key} ViT tensor count changed on reload!")

        probe_dev = next(reloaded.model.parameters()).device
        probe_batch = split_batches["reason"][0].to(device=probe_dev)
        with torch.no_grad():
            reload_logits = _forward_model_logits(reloaded.model, probe_batch)
        logits_finite = bool(torch.isfinite(reload_logits).all().item())
        if not logits_finite:
            raise RuntimeError(f"Stage 4 {gen_key} reloaded forward pass produced non-finite logits!")

        equiv_params_b = surgeon._estimate_equiv_params_b(remapped_mask, svd_specs)
        generations_report[gen_key] = {
            "generation": gen_num,
            "packed_dir": str(gen_out_dir),
            "target_orig_retention": round(float(orig_target), 4),
            "achieved_orig_retention": round(float(remapped_mask.summary()["overall_expert_retention"]), 4),
            "estimated_equivalent_params_b": equiv_params_b,
            "svd_compressed_projections": len(svd_specs),
            "params_before": int(pack_stats["params_before"]),
            "params_after": int(pack_stats["params_after"]),
            "params_excised": int(pack_stats["params_excised"]),
            "reloaded_total_params": int(reload_invariants["total_params"]),
            "reloaded_logits_finite": logits_finite,
            "invariants": reload_invariants,
            "boundary_distillation": {
                "steps_run": int(bd_res.steps_run),
                "initial_loss": round(float(bd_res.initial_loss), 6),
                "final_loss": round(float(bd_res.final_loss), 6),
                "loss_delta": round(float(bd_res.final_loss - bd_res.initial_loss), 6),
                "checkpointing_47467_audit": bd_ckpt_audit,
            },
            "artifacts_verified": [p.name for p in required_files],
        }
        if enable_connectome:
            generations_report[gen_key]["ridge_compensation"] = ridge_heal_summary
            generations_report[gen_key]["connectome_metadata_packed"] = bool(connectome_meta_packed)
            generations_report[gen_key]["matryoshka_metadata_packed"] = bool(matryoshka_meta_packed)

        del reloaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cur_prev_mask = packed_mask

    if teacher_substrate is not substrate:
        del teacher_substrate
        gc.collect()

    gen1_params = int(gen1_invariants["total_params"])
    gen2_params = int(generations_report["gen2"]["reloaded_total_params"])
    gen3_params = int(generations_report["gen3"]["reloaded_total_params"])
    monotonic_shrink = (gen1_params > gen2_params) and (gen2_params > gen3_params)
    if not monotonic_shrink:
        raise RuntimeError(
            f"Stage 4 parameter reduction not strictly monotonic: "
            f"gen1={gen1_params}, gen2={gen2_params}, gen3={gen3_params}"
        )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    return {
        "passed": True,
        "gen1_total_params": gen1_params,
        "gen2_total_params": gen2_params,
        "gen3_total_params": gen3_params,
        "monotonic_param_reduction": monotonic_shrink,
        "generations": generations_report,
        "elapsed_sec": elapsed_sec,
    }


# =============================================================================
# 6. CLI & Main 4-Stage Orchestrator
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Project Armstrong — 4-Stage Cloud Omega Training, Verification & Gen-2/Gen-3 Cut Pipeline "
            "(brain_v1 SFT -> AZR/Tree-GRPO RLVR -> Proof-2 --enable-omega -> Iterative CHAP+SVD Packing)."
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints/armstrong-18b-a3b-brodmann",
        help=(
            "Path to physically packed Gen-1 checkpoint "
            "(default: checkpoints/armstrong-18b-a3b-brodmann; also supports checkpoints/armstrong-18b-a3b-uniform128)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/omega_cloud_run",
        help="Directory for pipeline outputs, JSONL trajectories, packed Gen-2/Gen-3 checkpoints, and reports.",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help=(
            "Builds a miniature packed SyntheticQwen36MoE checkpoint in a temp dir and executes "
            "all 4 stages end-to-end with real PyTorch tensors (~10-20s on CPU). "
            "Automatically enables --enable-gen2-gen3-cut."
        ),
    )
    parser.add_argument(
        "--enable-gen2-gen3-cut",
        action="store_true",
        help=(
            "Run Stage 4 Gen-2 (~11.8B equiv) & Gen-3 (~9B equiv) Iterative CHAP + SVD + "
            "Boundary Distillation surgery, safetensors packing, and reload verification."
        ),
    )
    parser.add_argument(
        "--enable-connectome",
        action="store_true",
        help=(
            "Enable v0.7.0 Brain Layout 2.0 verification in Stage 3 (--enable-connectome) "
            "and Closed-Form Ridge healing + 3D Connectome & Matryoshka metadata packing in Stage 4."
        ),
    )
    parser.add_argument(
        "--sentinel-thresholds",
        default=None,
        help="Optional pre-calibrated 40-layer sentinel_ghost_thresholds.json path forwarded to Stage 3.",
    )
    parser.add_argument(
        "--save-trained-checkpoint",
        default=None,
        help="Optional directory path to export the Stage-1/2 trained packed checkpoint for downstream Stage 3 Pure RSI.",
    )
    parser.add_argument(
        "--sft-steps",
        type=int,
        default=None,
        help="Number of Stage 1 brain_v1 SFT optimizer steps (default: 2 in --synthetic-smoke, 8 otherwise).",
    )
    parser.add_argument(
        "--rlvr-steps",
        type=int,
        default=None,
        help="Number of Stage 2 AZR + Tree-GRPO RLVR optimizer steps (default: 2 in --synthetic-smoke, 8 otherwise).",
    )
    parser.add_argument(
        "--eval-per-track",
        type=int,
        default=None,
        help="Number of evaluation items per track in Stage 3 (default: 2 in --synthetic-smoke, 8 otherwise).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=OPEN_DEV_SEED,
        help=f"Held-out evaluation seed (default: {OPEN_DEV_SEED}; strictly rejects CHAP calibration seed 1969).",
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help="Output path for atomic JSON report (default: <output-dir>/omega_train_and_cut_report.json).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="AdamW learning rate for Stage 1 SFT, Stage 2 RLVR, and Stage 4 Boundary Distillation.",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=128,
        help="Maximum token sequence length for Stage 1 SFT and Stage 2 RLVR rollouts.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help=f"Explicit CPU thread cap (enforces <= {TOTAL_CPU_THREADS_BUDGET} threads when running on CPU).",
    )
    return parser.parse_args(argv)


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    t_total = time.perf_counter()

    # 1. Benchmark hygiene gate (rejects seed=1969 immediately before touching models)
    eval_seed = validate_eval_seed_strict(args.seed)

    # 2. Enforce 32-thread CPU partitioning when running on CPU
    use_cuda = (not bool(args.synthetic_smoke)) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    cpu_threads = configure_cpu_threads(args.cpu_threads) if device.type == "cpu" else 0

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = (
        Path(args.report_path)
        if args.report_path
        else (output_dir / "omega_train_and_cut_report.json")
    )

    sft_steps = int(args.sft_steps) if args.sft_steps is not None else (2 if args.synthetic_smoke else 8)
    rlvr_steps = int(args.rlvr_steps) if args.rlvr_steps is not None else (2 if args.synthetic_smoke else 8)
    eval_per_track = (
        int(args.eval_per_track) if args.eval_per_track is not None else (2 if args.synthetic_smoke else 8)
    )
    run_gen2_gen3 = bool(args.enable_gen2_gen3_cut or args.synthetic_smoke)

    proof2_mod = _load_proof2_module()

    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    source_ckpt_dir: Optional[Path] = None
    chap_splits: Optional[Dict[str, List[Dict[str, Any]]]] = None
    gen1_pack_stats: Optional[Dict[str, Any]] = None

    try:
        if args.synthetic_smoke:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="armstrong_omega_smoke_")
            substrate, tokenizer, chap_splits, source_ckpt_dir, gen1_pack_stats = (
                _build_synthetic_gen1_checkpoint(proof2_mod, Path(tmp_ctx.name))
            )
            mode_label = "synthetic_smoke_cpu"
        else:
            import transformers

            source_ckpt_dir = Path(args.checkpoint_dir)
            if not source_ckpt_dir.exists():
                raise FileNotFoundError(f"Checkpoint directory not found: {source_ckpt_dir}")
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(source_ckpt_dir), trust_remote_code=True
            )
            if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
            substrate = CorticalSubstrate.from_pruned_checkpoint(
                source_ckpt_dir,
                device_map="auto" if device.type == "cuda" else "cpu",
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            )
            mode_label = f"real_checkpoint_{device.type}"

        initial_invariants = _inspect_structural_invariants(substrate)

        # Stage 1 — brain_v1 Cognitive-Grammar SFT Boundary Healing
        stage1_res = run_stage1_brain_v1_sft(
            substrate=substrate,
            tokenizer=tokenizer,
            output_dir=output_dir,
            sft_steps=sft_steps,
            lr=args.lr,
            max_seq_len=args.max_seq_len,
            device=device,
        )

        # Stage 2 — AZR + Tree-GRPO / GiGPO RLVR Self-Play Loop
        stage2_res = run_stage2_azr_tree_grpo(
            substrate=substrate,
            tokenizer=tokenizer,
            output_dir=output_dir,
            rlvr_steps=rlvr_steps,
            lr=args.lr,
            max_seq_len=args.max_seq_len,
            device=device,
        )

        enable_connectome = bool(getattr(args, "enable_connectome", False))

        # Stage 3 — Full Omega Verification (09_verify_real_checkpoint.py --enable-omega)
        stage3_res = run_stage3_omega_verification(
            proof2_mod=proof2_mod,
            substrate=substrate,
            tokenizer=tokenizer,
            synthetic_smoke=bool(args.synthetic_smoke),
            source_ckpt_dir=source_ckpt_dir,
            chap_splits=chap_splits,
            output_dir=output_dir,
            eval_seed=eval_seed,
            eval_per_track=eval_per_track,
            device=device,
            enable_connectome=enable_connectome,
            sentinel_thresholds=getattr(args, "sentinel_thresholds", None),
            save_trained_checkpoint=(
                Path(args.save_trained_checkpoint)
                if getattr(args, "save_trained_checkpoint", None)
                else None
            ),
            reload_substrate_after=run_gen2_gen3,
        )

        # Stage 4 — Optional Gen-2 (~11.8B) & Gen-3 (~9B) Iterative CHAP + SVD + Distillation + Packing
        if run_gen2_gen3:
            stage4_res = run_stage4_gen2_gen3_cut(
                proof2_mod=proof2_mod,
                substrate=substrate,
                tokenizer=tokenizer,
                output_dir=output_dir,
                source_ckpt_dir=source_ckpt_dir,
                chap_splits=chap_splits,
                heal_steps_per_gen=2 if args.synthetic_smoke else 4,
                lr=args.lr,
                device=device,
                enable_connectome=enable_connectome,
            )
        else:
            stage4_res = {
                "passed": True,
                "skipped": True,
                "reason": "--enable-gen2-gen3-cut not specified",
            }

        overall_passed = bool(
            stage1_res.get("passed", False)
            and stage2_res.get("passed", False)
            and stage3_res.get("passed", False)
            and stage4_res.get("passed", False)
        )

        report: Dict[str, Any] = {
            "pipeline": "armstrong_omega_train_and_cut",
            "timestamp_utc": utc_now_iso(),
            "mode": mode_label,
            "checkpoint_dir": str(source_ckpt_dir),
            "output_dir": str(output_dir),
            "device": str(device),
            "cpu_threads_enforced": int(cpu_threads),
            "eval_seed": int(eval_seed),
            "calibration_seed": int(CALIBRATION_SEED),
            "enable_connectome": enable_connectome,
            "overall_passed": overall_passed,
            "total_elapsed_sec": round(time.perf_counter() - t_total, 3),
            "initial_invariants": initial_invariants,
            "obs_max_abs_grad_summary": {
                "stage1_sft": float(stage1_res["obs_max_abs_grad"]),
                "stage2_rlvr": float(stage2_res["obs_max_abs_grad"]),
                "strict_zero_verified": (
                    float(stage1_res["obs_max_abs_grad"]) == 0.0
                    and float(stage2_res["obs_max_abs_grad"]) == 0.0
                ),
            },
            "checkpointing_47467_summary": {
                "stage1_safe": bool(stage1_res["checkpointing_47467_audit"]["safe"]),
                "stage2_safe": bool(stage2_res["checkpointing_47467_audit"]["safe"]),
                "stage4_safe": (
                    True
                    if stage4_res.get("skipped")
                    else all(
                        bool(g["boundary_distillation"]["checkpointing_47467_audit"]["safe"])
                        for g in stage4_res.get("generations", {}).values()
                    )
                ),
            },
            "stages": {
                "stage1_sft_brain_v1": stage1_res,
                "stage2_azr_tree_grpo": stage2_res,
                "stage3_omega_verification": stage3_res,
                "stage4_gen2_gen3_cut": stage4_res,
            },
        }
        if gen1_pack_stats is not None:
            report["synthetic_gen1_pack_stats"] = gen1_pack_stats

        written_path = atomic_write_json(report_path, report)
        print(f"[Armstrong Omega Pipeline] Atomic report saved -> {written_path}")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    report = run_pipeline(args)
    if not report.get("overall_passed", False):
        sys.exit(1)


if __name__ == "__main__":
    main()
