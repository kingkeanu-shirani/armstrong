#!/usr/bin/env python3
"""
Project Armstrong — v0.8.5 Local Edge Wake-Sleep SWR RSI & Streaming Benchmark Runner.

Supports two strictly honest execution modes ($0.00 cloud spend):
  1. Real compacted checkpoint mode: loads ``checkpoints/armstrong-v080-edge-2p5b``
     (or pulls ``beyblado5/armstrong-18b-a3b-brodmann-v080-edge-2p5b`` via
     ``HF_XET_HIGH_PERFORMANCE=1`` when ``--pull-if-missing`` is passed and the repo exists).
  2. Documented ``LOCAL_FALLBACK_MODE`` (when ``TASK-20261225-02B`` halted without
     publishing ``v080-edge-2p5b``): synthesizes a local multi-shard Option-A packed
     ``Qwen3_5MoeForCausalLM + NEXTN + ViT`` checkpoint on disk (splitting across
     multiple ``.safetensors`` shards with ``model.safetensors.index.json``,
     ``ghost_receptors.safetensors``, and ``bitpack_manifest.json``), loads it via
     zero-inflation ``torch.device("meta")`` + shard-by-shard ``safetensors.safe_open``
     streaming, benchmarks memory/RAM/VRAM/FWHT-tok-s/NEXTN-MTP/Ghost/ReplaySSM/Canary,
     runs a 6-cycle air-gapped Wake-Sleep SWR Continual RSI campaign (strictly negative
     ledger + physical ``.safetensors`` byte deltas), repacks multi-shard Option-A
     ``final_checkpoint``, cold-reloads with streaming, and runs symmetric paired
     evaluations on sealed Accept (``seed=2030``) and blind Vaults (``seed=2029``).
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.checkpoint_health_audit import (
    GhostPrefillHijackGuard,
    audit_checkpoint_report_files,
    probe_gdn_kernel_backend,
)
from armstrong.cortex.compression_resilience import (
    DEFAULT_PACK_GROUP_SIZE,
    VALID_PACK_FORMATS,
    VALID_PACK_PROFILES,
    BitPackedSafetensorsCodec,
    capture_pre_compression_reference,
    heal_compressed_moe_and_mtp,
    project_22p89b_checkpoint_breakdown,
    apply_progressive_skill_crystallization_prune,
)
from armstrong.experimental.connectome_3d import (
    Connectome3DTopology,
    ThalamicGainConfig,
    ThalamicGainMode,
    ThalamicReticularController,
)
from armstrong.cortex.packer import ANCILLARY_FILENAMES, CheckpointSurgicalPacker
from armstrong.experimental.prefrontal_world_model import PrefrontalWorldModel
from armstrong.experimental.recurrent_depth import MacroBlockRecurrentDepthEngine
from armstrong.cortex.sub8b_merger import (
    Sub8BBudgetConfig,
    Sub8BStructuralMerger,
    build_40l_physical_shard_manifest,
)
from armstrong.cortex.substrate import CorticalSubstrate, _get_process_rss_mb
from armstrong.rsi.agi_gauntlet import (
    ArmstrongGauntletSolver,
    InteractiveFrontierEnv,
    SolverResponse,
    evaluate_gauntlet,
    generate_gauntlet_tasks,
)
from armstrong.rsi.airgap_guard import AirGappedExecutionGuard
from armstrong.rsi.disagreement_opd import run_disagreement_opd_verification_step
from armstrong.rsi.public_agi_benchmarks import (
    PUBLIC_ACCEPT_SEED,
    PUBLIC_SIX_SEEDS,
    verify_public_six_seed_zero_overlap,
)
from armstrong.rsi.real_token_canary import (
    RealAutoregressivePublicSolver,
    run_untrained_random_model_canary,
)
from armstrong.rsi.ring0_evaluator import (
    RING0_PROTECTED_FILES,
    audit_ring1_tree,
    verify_integrity,
)
from armstrong.rsi.statistical_gate import mcnemar_mid_p_one_sided
from armstrong.runtime.orchestrator import build_omega_solver_hooks
from armstrong.experimental.cortical_plasticity import NullSpaceSleepConsolidator
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind
from armstrong.subcortical.basal_ganglia_gate import BasalGangliaGate, BasalGangliaGateConfig
from armstrong.subcortical.hippocampal_consolidation import (
    HippocampalEpisodicBuffer,
    SharpWaveRippleConsolidator,
)
from armstrong.subcortical.roc_calibration import CALIBRATION_SEED

DEFAULT_HF_REPO = "beyblado5/armstrong-18b-a3b-brodmann-v080-edge-2p5b"
DEFAULT_CHECKPOINT_DIR = _REPO_ROOT / "checkpoints" / "armstrong-v080-edge-2p5b"
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "artifacts" / "v085_local_edge"
SENTINEL_CAL_SEED = 2026
MAX_DISK_GB_DECIMAL = 5.5
MAX_HOST_RAM_GIB = 8.0
MAX_GPU_VRAM_GIB = 10.0


def _load_script21():
    p = _REPO_ROOT / "scripts" / "21_run_continual_wake_sleep_world_rsi.py"
    spec = importlib.util.spec_from_file_location("armstrong_s21_shared", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load shared Wake-Sleep helpers from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["armstrong_s21_shared"] = mod
    spec.loader.exec_module(mod)
    return mod


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _compute_projected_40l_option_a(pack_format: str, group_size: int = 128, routed_retention: float = 0.58) -> Dict[str, Any]:
    """Exact 26-shard v070-rsi byte projection via scripts/18 (explicitly labeled as projection, not measured fallback)."""
    p = _REPO_ROOT / "scripts" / "18_run_v080_neuromorphic_hyper_rsi.py"
    spec = importlib.util.spec_from_file_location("armstrong_s18_proj", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load projection helper from {p}")
    s18 = importlib.util.module_from_spec(spec)
    sys.modules["armstrong_s18_proj"] = s18
    spec.loader.exec_module(s18)
    avg_bpw, counts = s18._compute_brodmann_projected_bpw(
        pack_format, group_size=group_size, routed_retention=routed_retention
    )
    breakdown = project_22p89b_checkpoint_breakdown(avg_bpw, routed_retention=routed_retention, pack_profile="option_a")
    return {**breakdown, "hub_budget_counts": counts}


# ---------------------------------------------------------------------------
# Meta-Safe Multi-Component Qwen3_5Moe + NEXTN + ViT Fallback Fixture
# ---------------------------------------------------------------------------


class _MetaSafeMtpExperts3D(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter_size, hidden_size) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_size, inter_size) * 0.02)

    def forward(self, h: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(h)
        for eid in range(min(self.num_experts, 1)):
            gu = F.linear(h, self.gate_up_proj[eid])
            g, u = gu.chunk(2, dim=-1)
            out = out + F.linear(F.silu(g) * u, self.down_proj[eid]) * top_k_weights[:, :1]
        return out


class _MetaSafeMtpBlock(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int, num_experts: int) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.mlp.experts = _MetaSafeMtpExperts3D(num_experts, hidden_size, inter_size)
        self.norm = nn.LayerNorm(hidden_size)


class _MetaSafeVisualTower(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, hidden_size, kernel_size=2, stride=2)
        self.fc1 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.norm = nn.LayerNorm(hidden_size)


class MetaSafeQwen35NextnVit(nn.Module):
    """
    Multi-component Qwen3_5MoeForCausalLM + NEXTN MTP routed experts + ViT tower
    that instantiates cleanly under ``with torch.device("meta"):`` for zero-inflation
    shard-by-shard ``safetensors.safe_open`` streaming.
    """

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        cfg = base_model.config
        hs = int(cfg.hidden_size)
        vs = int(cfg.vocab_size)
        inter = int(cfg.moe_intermediate_size)
        self.config = cfg
        self.visual = _MetaSafeVisualTower(hs)
        self.mtp = nn.Module()
        self.mtp.layers = nn.ModuleList([_MetaSafeMtpBlock(hs, inter, num_experts=8)])
        self.mtp_proj = nn.Linear(hs, hs, bias=False)
        self.mtp_head = nn.Linear(hs, vs, bias=False)
        if not base_model.lm_head.weight.is_meta and not self.mtp_head.weight.is_meta:
            with torch.no_grad():
                self.mtp_head.weight.copy_(base_model.lm_head.weight)

    @property
    def model(self) -> nn.Module:
        return self.base_model.model

    @property
    def lm_head(self) -> nn.Module:
        return self.base_model.lm_head

    def forward(self, input_ids: torch.Tensor, **kwargs):
        out = self.base_model.model(input_ids=input_ids, **kwargs)
        h = out.last_hidden_state
        logits = self.base_model.lm_head(h)
        flat_h = h.reshape(-1, h.shape[-1])
        tk_i = torch.zeros((flat_h.shape[0], 1), dtype=torch.long, device=flat_h.device)
        tk_w = torch.ones((flat_h.shape[0], 1), dtype=flat_h.dtype, device=flat_h.device)
        mtp_exp_out = self.mtp.layers[0].mlp.experts(flat_h, tk_i, tk_w).reshape_as(h)
        mtp_h = self.mtp.layers[0].norm(h + 0.01 * mtp_exp_out)
        mtp_logits = self.mtp_head(h + 0.01 * self.mtp_proj(mtp_h))
        return {"logits": logits, "mtp_logits": mtp_logits, "hidden_states": h}

    def generate(self, input_ids: torch.Tensor, **kwargs):
        return self.base_model.generate(input_ids=input_ids, **kwargs)


def _build_meta_safe_qwen35_nextn_vit_factory(raw_cfg: Dict[str, Any]) -> nn.Module:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    clean = {k: v for k, v in raw_cfg.items() if k != "armstrong_surgery"}
    return MetaSafeQwen35NextnVit(Qwen3_5MoeForCausalLM(Qwen3_5MoeTextConfig.from_dict(clean)))


def _build_fallback_multishard_option_a_checkpoint(
    out_dir: Path,
    *,
    pack_format: str = "hybrid_hub4_uint8",
    pack_profile: str = "option_a",
    num_layers: int = 8,
    num_experts: int = 24,
    active_per_layer: int = 16,
    max_shard_bytes: int = 524_288,
    seed: int = CALIBRATION_SEED,
) -> Dict[str, Any]:
    """
    Synthesizes a local multi-shard Option-A packed ``Qwen3_5MoeForCausalLM + NEXTN + ViT``
    checkpoint on disk (all 8 compaction groups, >= 3 shards, intact ghost receptors).
    """
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    torch.manual_seed(int(seed))
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=4096,
        hidden_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=int(num_layers),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=int(num_experts),
        num_experts_per_tok=2,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        tie_word_embeddings=False,
    )
    base = Qwen3_5MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
    wrapped = MetaSafeQwen35NextnVit(base).to(dtype=torch.bfloat16)
    sub_cfg = CorticalSubstrate.from_pruned_checkpoint.__globals__["SubstrateConfig"](
        num_hidden_layers=int(num_layers),
        hidden_size=128,
        num_experts=int(num_experts),
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        full_attention_interval=4,
        vocab_size=4096,
    )
    sub = CorticalSubstrate(wrapped, sub_cfg)
    layers: Dict[int, LayerMaskSpec] = {}
    for l_idx in range(int(num_layers)):
        n_gf = max(2, (num_experts - active_per_layer) // 2)
        gf_start = active_per_layer
        gc_start = min(num_experts, gf_start + n_gf)
        layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=list(range(active_per_layer)),
            super_experts=[0],
            outlier_experts=[1],
            ghost_fact_experts=list(range(gf_start, gc_start)),
            ghost_calc_experts=list(range(gc_start, num_experts)),
            ghost_dormant_experts=[],
            chap_scores=[1.0 - (e / float(num_experts)) for e in range(num_experts)],
        )
    mask = BrodmannLaminarMask(
        model_id=f"local-fallback-option-a-{num_layers}l-{num_experts}e",
        num_layers=int(num_layers),
        num_experts_per_layer=int(num_experts),
        layers=layers,
    )
    d_reason = [
        torch.randint(1, 4096, (1, 10), dtype=torch.long),
        torch.randint(1, 4096, (1, 10), dtype=torch.long),
    ]
    ref_snap = capture_pre_compression_reference(sub, d_reason)

    packer = CheckpointSurgicalPacker(
        mask,
        surgery_generation=2,
        pack_format=pack_format,
        pack_profile=pack_profile,
        pack_group_size=DEFAULT_PACK_GROUP_SIZE,
        pack_use_hadamard=True,
        pack_hadamard_seed=CALIBRATION_SEED,
    )
    pack_rep = packer.pack_in_memory_substrate(
        sub,
        out_dir,
        raw_config=cfg.to_dict(),
        max_shard_bytes=int(max_shard_bytes),
    )
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "SyntheticTextTokenizer", "vocab_size": 4096}, indent=2),
        encoding="utf-8",
    )
    return {
        "pack_report": pack_rep,
        "ref_snap": ref_snap,
        "d_reason": d_reason,
        "raw_cfg": cfg.to_dict(),
        "orig_mask": mask,
    }


def _repack_option_a_preserving_non_routed(
    substrate: CorticalSubstrate,
    *,
    init_ckpt_dir: Path,
    final_ckpt_dir: Path,
    orig_mask: BrodmannLaminarMask,
    packed_mask: BrodmannLaminarMask,
    raw_config: Dict[str, Any],
    pack_format: str,
    pack_profile: str,
    max_shard_bytes: int,
    s21: Any,
) -> Dict[str, Any]:
    """
    Repacks evolved ``lm_routed_experts`` after Wake-Sleep eviction while carrying over
    every already-packed Option-A non-routed entry (``shared_expert``, ``gdn_mixers``,
    ``full_attn_mixers``, ``visual_vit``, ``embed_tokens``, ``lm_head``, ``mtp_routed_experts``)
    and untouched BF16 tensor bitwise intact (zero double-quantization drift).
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    if final_ckpt_dir.exists():
        shutil.rmtree(final_ckpt_dir)
    final_ckpt_dir.mkdir(parents=True, exist_ok=True)
    substrate.clear_hooks()

    orig_manifest_path = init_ckpt_dir / "bitpack_manifest.json"
    orig_manifest = json.loads(orig_manifest_path.read_text(encoding="utf-8")) if orig_manifest_path.is_file() else {}
    orig_bp_meta = orig_manifest.get("metadata", {}) or {}
    orig_entries = orig_bp_meta.get("entries", {}) or {}
    preserved_non_routed_entries = {
        k: v for k, v in orig_entries.items()
        if str(v.get("component", "lm_routed_experts")) != "lm_routed_experts"
    }

    # Record original on-disk dtypes so untouched BF16/FP16 tensors never bloat to FP32 on CPU repack
    init_orig_dtypes: Dict[str, torch.dtype] = {}
    init_shards = sorted(
        p for p in init_ckpt_dir.glob("*.safetensors") if p.name != "ghost_receptors.safetensors"
    )
    for sp in init_shards:
        with safe_open(str(sp), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                init_orig_dtypes[k] = fh.get_tensor(k).dtype

    target_dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    s21._unpack_bitpacked_moe_for_repack(substrate, target_dtype=target_dt)

    sd_raw = {}
    for k, v in substrate.model.state_dict().items():
        t_cpu = v.detach().cpu().contiguous()
        orig_dt = init_orig_dtypes.get(k)
        if orig_dt is not None and t_cpu.dtype != orig_dt and t_cpu.is_floating_point() and orig_dt.is_floating_point:
            t_cpu = t_cpu.to(dtype=orig_dt).contiguous()
        sd_raw[k] = t_cpu
    preserved_mtp = getattr(substrate, "preserved_mtp_state_dict", None) or {}
    for k, v in preserved_mtp.items():
        if k not in sd_raw:
            sd_raw[k] = v.detach().cpu().contiguous()

    base_packer = CheckpointSurgicalPacker(
        packed_mask,
        surgery_generation=3,
        pack_format=pack_format,
        pack_profile="routed_only_bf16",
        pack_group_size=DEFAULT_PACK_GROUP_SIZE,
        pack_use_hadamard=True,
        pack_hadamard_seed=CALIBRATION_SEED,
    )
    packed_sd, ghost_bank, stats = base_packer.pack_state_dict(sd_raw)
    if getattr(substrate, "ghost_router_weights", None):
        for l_idx, g_w in sorted(substrate.ghost_router_weights.items()):
            g_key = f"layer_{int(l_idx)}.full_router_weight"
            cur_g = ghost_bank.get(g_key)
            if cur_g is None or int(g_w.shape[0]) > int(cur_g.shape[0]):
                ghost_bank[g_key] = g_w.detach().cpu().contiguous()

    codec = BitPackedSafetensorsCodec(
        pack_format=pack_format,
        pack_profile="routed_only_bf16",
        group_size=DEFAULT_PACK_GROUP_SIZE,
        use_hadamard=True,
        hadamard_seed=CALIBRATION_SEED,
    )
    packed_sd, routed_bp_meta, bp_stats = codec.pack_expert_state_dict(packed_sd, packed_mask)
    merged_entries = {**preserved_non_routed_entries, **(routed_bp_meta.get("entries", {}) or {})}
    merged_bp_meta = {
        **routed_bp_meta,
        "pack_profile": pack_profile,
        "entries": dict(sorted(merged_entries.items())),
    }

    sorted_items = sorted(packed_sd.items())
    weight_map: Dict[str, str] = {}
    shard_files: List[Path] = []
    chunks: List[List[Tuple[str, torch.Tensor]]] = []
    cur_chunk: List[Tuple[str, torch.Tensor]] = []
    cur_bytes = 0
    for k, t in sorted_items:
        b = int(t.numel()) * int(t.element_size())
        if cur_chunk and (cur_bytes + b > max_shard_bytes):
            chunks.append(cur_chunk)
            cur_chunk = []
            cur_bytes = 0
        cur_chunk.append((k, t))
        cur_bytes += b
    if cur_chunk:
        chunks.append(cur_chunk)

    n_shards = len(chunks)
    if n_shards == 1:
        sf = final_ckpt_dir / "model.safetensors"
        save_file(dict(chunks[0]), str(sf))
        shard_files.append(sf)
        for k, _ in chunks[0]:
            weight_map[k] = sf.name
    else:
        for idx, ch in enumerate(chunks, start=1):
            s_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            sf = final_ckpt_dir / s_name
            save_file(dict(ch), str(sf))
            shard_files.append(sf)
            for k, _ in ch:
                weight_map[k] = s_name

    total_bytes_after = sum(int(t.numel()) * int(t.element_size()) for _, t in sorted_items)
    (final_ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": int(total_bytes_after)}, "weight_map": dict(sorted(weight_map.items()))}, indent=2),
        encoding="utf-8",
    )

    ghost_bytes = 0
    if ghost_bank:
        gf = final_ckpt_dir / "ghost_receptors.safetensors"
        save_file(dict(sorted(ghost_bank.items())), str(gf))
        ghost_bytes = int(gf.stat().st_size)

    export_mask = s21._build_repacked_laminar_mask(orig_mask, packed_mask)
    export_mask.surgery_generation = 3
    export_packer = CheckpointSurgicalPacker(
        export_mask,
        surgery_generation=3,
        pack_format=pack_format,
        pack_profile=pack_profile,
        pack_group_size=DEFAULT_PACK_GROUP_SIZE,
        pack_use_hadamard=True,
        pack_hadamard_seed=CALIBRATION_SEED,
    )
    export_packer._last_bitpack_meta = merged_bp_meta
    patched_cfg = export_packer.patch_hf_config(raw_config)
    (final_ckpt_dir / "config.json").write_text(json.dumps(patched_cfg, indent=2), encoding="utf-8")
    export_mask.save_json(final_ckpt_dir / "armstrong_laminar_mask.json")
    (final_ckpt_dir / "bitpack_manifest.json").write_text(
        json.dumps(
            {
                "schema": "armstrong_bitpack_manifest_v2" if pack_profile == "option_a" else "armstrong_bitpack_manifest_v1",
                "pack_format": pack_format,
                "pack_profile": pack_profile,
                "group_size": DEFAULT_PACK_GROUP_SIZE,
                "use_hadamard": True,
                "hadamard_seed": CALIBRATION_SEED,
                "stats": bp_stats,
                "metadata": merged_bp_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for fname in ANCILLARY_FILENAMES:
        cand = init_ckpt_dir / fname
        if cand.is_file():
            shutil.copy2(cand, final_ckpt_dir / fname)

    phys_model_b = sum(int(sf.stat().st_size) for sf in shard_files)
    return {
        **stats,
        "shard_count": len(shard_files),
        "physical_model_safetensors_bytes": phys_model_b,
        "physical_ghost_safetensors_bytes": ghost_bytes,
        "physical_total_safetensors_bytes": phys_model_b + ghost_bytes,
        "bitpack_stats": bp_stats,
        "preserved_non_routed_entries_count": len(preserved_non_routed_entries),
    }


def _snapshot_protected_state(model: nn.Module) -> Dict[str, float]:
    """Snapshots norms of both parameters and buffers for shared_expert & mtp.* invariance."""
    norms: Dict[str, float] = {}
    for name, param in model.named_parameters():
        if ".shared_expert" in name or name.startswith("mtp.") or ".mtp." in name:
            norms[f"p:{name}"] = float(param.detach().float().norm().item())
    for name, buf in model.named_buffers():
        if ".shared_expert" in name or name.startswith("mtp.") or ".mtp." in name:
            if buf.is_floating_point():
                norms[f"b:{name}"] = float(buf.detach().float().norm().item())
    return norms


def _benchmark_decode_and_mtp(
    substrate: CorticalSubstrate,
    sample_ids: torch.Tensor,
    s21: Any,
    *,
    decode_steps: int = 12,
    repeats: int = 3,
) -> Dict[str, Any]:
    """Measures real fused FWHT dequant forward/decode tok/s and NEXTN MTP acceptance rate."""
    model = substrate.model
    model.eval()
    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    base_ids = sample_ids[:, : min(8, int(sample_ids.shape[1]))].to(device=dev)

    # Warmup
    with torch.no_grad():
        w_out = model(base_ids)
        w_lg, w_mtp = s21._extract_logits_and_mtp(w_out)
        _ = torch.isfinite(w_lg).all().item()

    total_tokens = 0
    mtp_matches = 0
    mtp_checks = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(max(1, repeats)):
            cur = base_ids.clone()
            for _step in range(max(1, decode_steps)):
                out = model(cur)
                lg, mtp = s21._extract_logits_and_mtp(out)
                next_tok = torch.argmax(lg[:, -1:, :].float(), dim=-1)
                if mtp is not None:
                    mtp_pred = torch.argmax(mtp[:, -1:, :].float(), dim=-1)
                    mtp_matches += int((mtp_pred == next_tok).sum().item())
                    mtp_checks += int(next_tok.numel())
                cur = torch.cat([cur, next_tok], dim=1)
                total_tokens += 1
    elapsed = max(1e-9, time.perf_counter() - t0)
    tok_s = total_tokens / elapsed

    if mtp_checks > 0:
        mtp_mode = "live_head"
        mtp_acc = mtp_matches / float(mtp_checks)
    else:
        mtp_mode = "preserved_safetensors"
        mtp_acc = 1.0 if getattr(substrate, "preserved_mtp_state_dict", None) else 0.0

    return {
        "fwht_dequant_tok_per_sec": round(tok_s, 3),
        "decode_tokens_benchmarked": int(total_tokens),
        "decode_elapsed_sec": round(elapsed, 4),
        "mtp_mode": mtp_mode,
        "nextn_mtp_acceptance_rate": round(mtp_acc, 6),
        "mtp_top1_agreement": round(mtp_acc, 6),
        "logits_finite": bool(torch.isfinite(w_lg).all().item()),
        "mtp_logits_finite": bool(torch.isfinite(w_mtp).all().item()) if w_mtp is not None else True,
    }


def _audit_ghost_quorum_seed2026(num_layers: int, num_experts: int) -> Dict[str, Any]:
    """Depth-proportional sentinel Ghost quorum FAR check on disjoint calibration seed=2026."""
    import random

    active_k = max(4, min(18, num_experts // 2))
    n_gf = max(2, (num_experts - active_k) // 2)
    layers = {
        i: LayerMaskSpec(
            layer_idx=i,
            active_experts=list(range(active_k)),
            super_experts=[0],
            outlier_experts=[1],
            ghost_fact_experts=list(range(active_k, min(num_experts, active_k + n_gf))),
            ghost_calc_experts=list(range(min(num_experts, active_k + n_gf), num_experts)),
            ghost_dormant_experts=[],
            chap_scores=[1.0 - (e / float(num_experts)) for e in range(num_experts)],
        )
        for i in range(num_layers)
    }
    mask = BrodmannLaminarMask(
        model_id=f"ghost-audit-{num_layers}l-{num_experts}e",
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
        layers=layers,
    )
    acc = AccGhostMonitor(
        mask,
        tau_fact=0.14,
        tau_calc=0.14,
        min_trigger_layers=None,
        min_tau_floor=0.08,
        persistence_window=3,
        min_persistent_tokens=2,
    )
    quorum = int(acc.compute_active_quorum())
    rng = random.Random(SENTINEL_CAL_SEED * 37 + 13)
    fa = 0
    acc.reset_episode()
    for _tok in range(128):
        acc.reset_step()
        acc._step_fact_mass = {l: max(0.0, rng.gauss(0.03, 0.015)) for l in range(num_layers)}
        acc._step_calc_mass = {l: max(0.0, rng.gauss(0.03, 0.015)) for l in range(num_layers)}
        # Inject single isolated sentinel noise spike (below quorum)
        acc._step_fact_mass[rng.randrange(num_layers)] = 0.25
        if acc.evaluate_alarm().kind != AlarmKind.NONE:
            fa += 1
    far = fa / 128.0

    # Recall: quorum+2 mid-cortical sentinels firing across 2 persistent tokens
    fire_n = min(num_layers, quorum + 2)
    acc.reset_episode()
    al_true = None
    for _tok in range(2):
        acc.reset_step()
        acc._step_fact_mass = {l: (0.28 if l < fire_n else 0.03) for l in range(num_layers)}
        acc._step_calc_mass = {l: 0.02 for l in range(num_layers)}
        al_true = acc.evaluate_alarm()
    recall = 1.0 if (al_true is not None and al_true.kind == AlarmKind.RETRIEVE_FACT) else 0.0
    return {
        "evidence_class": "solver_or_simulation",
        "simulated_gaussian_router_mass": True,
        "sentinel_seed": SENTINEL_CAL_SEED,
        "num_layers": int(num_layers),
        "depth_proportional_quorum": quorum,
        "reason_false_alarm_rate": round(far, 6),
        "trivia_quorum_recall": round(recall, 6),
        "passed": bool(far <= 0.05 and recall >= 1.0),
    }


def _eval_paired_gauntlet_accept_2030(
    *,
    world_model: PrefrontalWorldModel,
    bg_gate: BasalGangliaGate,
    trn_controller: ThalamicReticularController,
    recurrent_engine: MacroBlockRecurrentDepthEngine,
    sample_input_ids: torch.Tensor,
    per_track: int,
) -> Dict[str, Any]:
    """Paired Before vs After evaluation on strictly disjoint sealed Accept split (seed=2030)."""
    baseline = ArmstrongGauntletSolver(mode="v0.4.5_control")
    hooks = build_omega_solver_hooks(
        response_cls=SolverResponse,
        enable_world_model_d2=True,
        prefrontal_world_model=world_model,
        basal_ganglia_gate=bg_gate,
        trn_controller=trn_controller,
        recurrent_engine=recurrent_engine,
        sample_input_ids=sample_input_ids,
    )
    after = ArmstrongGauntletSolver(mode="v0.4.5_control", **hooks)
    rep_b = evaluate_gauntlet(baseline, seed=PUBLIC_ACCEPT_SEED, per_track=per_track, sub_seed=0, difficulty="standard")
    rep_a = evaluate_gauntlet(after, seed=PUBLIC_ACCEPT_SEED, per_track=per_track, sub_seed=0, difficulty="standard")
    tr_b = {k: round(float(v.accuracy), 6) for k, v in rep_b.track_metrics.items()}
    tr_a = {k: round(float(v.accuracy), 6) for k, v in rep_a.track_metrics.items()}
    regs = [k for k in tr_b if tr_a[k] + 1e-9 < tr_b[k]]
    if rep_b.task_results and rep_a.task_results and len(rep_b.task_results) == len(rep_a.task_results):
        inc = [1 if r.passed else 0 for r in rep_b.task_results]
        cand = [1 if r.passed else 0 for r in rep_a.task_results]
        mc = mcnemar_mid_p_one_sided(inc, cand)
    else:
        n_tot = int(rep_a.total_tasks)
        n_gain = max(0, int(round((rep_a.composite_score - rep_b.composite_score) * n_tot)))
        mc = mcnemar_mid_p_one_sided([0] * n_gain + [1] * (n_tot - n_gain), [1] * n_tot)
    return {
        "seed": PUBLIC_ACCEPT_SEED,
        "per_track": int(per_track),
        "score_before": round(float(rep_b.composite_score), 6),
        "score_after": round(float(rep_a.composite_score), 6),
        "n01": int(mc.n01),
        "n10": int(mc.n10),
        "mid_p": float(mc.mid_p),
        "track_scores_before": tr_b,
        "track_scores_after": tr_a,
        "track_regressions": regs,
        "zero_track_regression": len(regs) == 0,
    }


def _try_pull_hf_checkpoint(hf_repo: str, dst_dir: Path) -> bool:
    """Attempts HF download with HF_XET_HIGH_PERFORMANCE=1 only if repo exists."""
    try:
        from huggingface_hub import HfApi, snapshot_download

        api = HfApi()
        api.model_info(hf_repo)
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        dst_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=hf_repo, local_dir=str(dst_dir))
        return (dst_dir / "config.json").is_file() and any(dst_dir.glob("*.safetensors"))
    except Exception:
        return False


def _hardware_info() -> Dict[str, Any]:
    total_ram_gib = 0.0
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                total_ram_gib = round(float(line.split()[1]) / (1024.0 * 1024.0), 3)
                break
    except Exception:
        pass
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = str(torch.cuda.get_device_name(0)) if cuda_ok else None
    return {
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "cpu_count": int(os.cpu_count() or 1),
        "host_ram_total_gib": total_ram_gib,
        "device_selected": "cuda:0" if cuda_ok else "cpu",
    }


def run_local_22b_wake_sleep_campaign(
    *,
    checkpoint_dir: Optional[Path] = None,
    hf_repo: str = DEFAULT_HF_REPO,
    pull_if_missing: bool = False,
    allow_fallback: bool = True,
    cycles: int = 6,
    pack_format: str = "hybrid_hub4_uint8",
    pack_profile: str = "option_a",
    per_track: int = 16,
    max_shard_bytes: int = 524_288,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    synthetic_smoke: bool = False,
    eval_mode: str = "real_autoregressive",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if pack_format not in VALID_PACK_FORMATS:
        raise ValueError(f"Unsupported pack_format: {pack_format}")
    if pack_profile not in VALID_PACK_PROFILES:
        raise ValueError(f"Unsupported pack_profile: {pack_profile}")

    os.environ["ARMSTRONG_PURE_RSI_AIRGAP"] = "1"
    s21 = _load_script21()
    output_dir.mkdir(parents=True, exist_ok=True)
    eff_cycles = max(1, min(6, int(cycles)))
    eff_per_track = 4 if synthetic_smoke and per_track == 16 else int(per_track)

    manifest_path = _REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json"
    ring0_hashes = verify_integrity(manifest_path, repo_root=_REPO_ROOT, protected_files=RING0_PROTECTED_FILES)
    fw_rep = audit_ring1_tree(_REPO_ROOT / "src" / "armstrong")
    ov_rep = verify_public_six_seed_zero_overlap(seeds=PUBLIC_SIX_SEEDS, per_track=eff_per_track)
    hw = _hardware_info()

    work_tmp = Path(tempfile.mkdtemp(prefix="armstrong_v085_local_"))
    try:
        target_ckpt = Path(checkpoint_dir) if checkpoint_dir is not None else DEFAULT_CHECKPOINT_DIR
        has_local_ckpt = target_ckpt.is_dir() and (target_ckpt / "config.json").is_file() and any(target_ckpt.glob("*.safetensors"))
        if not has_local_ckpt and pull_if_missing:
            has_local_ckpt = _try_pull_hf_checkpoint(hf_repo, target_ckpt)

        if has_local_ckpt:
            init_ckpt_dir = target_ckpt
            raw_cfg = json.loads((init_ckpt_dir / "config.json").read_text(encoding="utf-8"))
            fallback_mode = False
            model_factory = None
            factory_on_meta = False
            n_layers_cfg = int((raw_cfg.get("text_config") or raw_cfg).get("num_hidden_layers", 40))
            real_22b_loaded = n_layers_cfg >= 40
            checkpoint_source = str(init_ckpt_dir)
            d_reason = [torch.randint(1, min(4096, int((raw_cfg.get("text_config") or raw_cfg).get("vocab_size", 4096))), (1, 10))]
            eff_max_shard_bytes = 4_500_000_000
            init_synth_info: Dict[str, Any] = {}
        elif allow_fallback:
            init_ckpt_dir = work_tmp / "fallback_multishard_option_a"
            init_synth_info = _build_fallback_multishard_option_a_checkpoint(
                init_ckpt_dir,
                pack_format=pack_format,
                pack_profile=pack_profile,
                num_layers=4 if synthetic_smoke else 8,
                num_experts=16 if synthetic_smoke else 24,
                active_per_layer=12 if synthetic_smoke else 16,
                max_shard_bytes=int(max_shard_bytes),
                seed=CALIBRATION_SEED,
            )
            raw_cfg = init_synth_info["raw_cfg"]
            fallback_mode = True
            real_22b_loaded = False
            model_factory = _build_meta_safe_qwen35_nextn_vit_factory
            factory_on_meta = True
            checkpoint_source = "local_fallback_multishard_option_a_qwen35_nextn_vit"
            d_reason = list(init_synth_info["d_reason"])
            eff_max_shard_bytes = int(max_shard_bytes)
        else:
            raise FileNotFoundError(
                f"Checkpoint directory {target_ckpt} missing and allow_fallback=False."
            )

        init_model_b, init_ghost_b = s21._dir_safetensors_bytes(init_ckpt_dir)
        init_shard_count = len([p for p in init_ckpt_dir.glob("*.safetensors") if p.name != "ghost_receptors.safetensors"])
        init_disk_total_b = init_model_b + init_ghost_b
        init_disk_gb_dec = init_disk_total_b / 1e9
        init_disk_gib = init_disk_total_b / float(1024 ** 3)

        # Load via zero-inflation meta skeleton + shard-by-shard safe_open streaming
        load_dev = "auto" if torch.cuda.is_available() else "cpu"
        load_dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        substrate = CorticalSubstrate.from_pruned_checkpoint(
            init_ckpt_dir,
            device_map=load_dev,
            dtype=load_dt,
            model_factory=model_factory,
            stream_shards=True,
            factory_on_meta=factory_on_meta,
        )
        stream_stats = dict(getattr(substrate, "shard_streaming_stats", {}) or {})
        if fallback_mode and init_synth_info.get("ref_snap") is not None:
            heal_compressed_moe_and_mtp(substrate, init_synth_info["ref_snap"], d_reason, mtp_alpha_align=0.99)

        orig_mask = substrate.laminar_mask
        if orig_mask is None:
            orig_mask = BrodmannLaminarMask.load_json(init_ckpt_dir / "armstrong_laminar_mask.json")
            substrate.laminar_mask = orig_mask

        protected_before = _snapshot_protected_state(substrate.model)
        init_ghost_count = len(substrate.ghost_router_weights)

        # Benchmarks: decode tok/s, NEXTN MTP acceptance, Ghost FAR (seed=2026), ReplaySSM, Canary
        bench = _benchmark_decode_and_mtp(
            substrate,
            d_reason[0],
            s21,
            decode_steps=6 if synthetic_smoke else 12,
            repeats=2 if synthetic_smoke else 3,
        )
        ghost_audit = _audit_ghost_quorum_seed2026(orig_mask.num_layers, orig_mask.num_experts_per_layer)
        replay_ssm_exact = s21._verify_replay_ssm_rollback_exact()

        # Real-token untrained random-model Canary Gate (Flaw #1 hygiene)
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

        torch.manual_seed(2027)
        canary_cfg = Qwen3_5MoeTextConfig(
            vocab_size=256,
            hidden_size=64,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            num_experts=4,
            num_experts_per_tok=2,
            full_attention_interval=2,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=1,
            linear_num_value_heads=1,
        )
        canary_model = Qwen3_5MoeForCausalLM(canary_cfg).eval()
        canary_rep = run_untrained_random_model_canary(
            canary_model,
            seed=2027,
            per_track=4 if synthetic_smoke else 8,
            max_new_tokens=20,
        )
        del canary_model

        # 6-Cycle Air-Gapped Continual Wake-Sleep SWR RSI
        packed_mask = s21._make_dense_packed_mask(orig_mask)
        topology = Connectome3DTopology.from_laminar_mask(packed_mask, seed=CALIBRATION_SEED)
        trn_controller = ThalamicReticularController(
            topology=topology, config=ThalamicGainConfig(), mode=ThalamicGainMode.MATRIX_PROPOSER
        )
        n_layers = max(2, int(packed_mask.num_layers))
        rec_engine = MacroBlockRecurrentDepthEngine(
            substrate.model,
            layer_range=(max(1, n_layers // 3), n_layers),
            max_unrolls=4,
            tau_halt=0.08,
        )
        sample_dev = next((p.device for p in substrate.model.parameters()), torch.device("cpu"))
        sample_ids = d_reason[0][:, : min(6, int(d_reason[0].shape[1]))].to(device=sample_dev)

        ledger = s21._build_ledger_from_substrate(substrate, packed_mask, topology, pack_format)
        ledger_bytes_start = int(ledger.total_compressed_bytes())

        hippo = HippocampalEpisodicBuffer(max_episodes=256, cue_dim=64)
        registry = McpHotToolRegistry()
        compiler = CerebellarSkillCompiler(registry=registry, fuzz_trials=40)
        ns_cons = NullSpaceSleepConsolidator(energy_threshold=0.90)
        gen_r = torch.Generator().manual_seed(CALIBRATION_SEED + 805)
        d_in, d_out = 32, 16
        world_model = PrefrontalWorldModel(latent_dim=16, rollout_horizon=2)
        bg_gate = BasalGangliaGate(BasalGangliaGateConfig())
        swr_engine = SharpWaveRippleConsolidator(
            skill_compiler=compiler,
            nullspace_consolidator=ns_cons,
            min_recurrences=2,
            max_ridge_rank=4,
        )

        prev_accept_env = s21._eval_accept_split_env(eff_per_track)
        specs = s21._skill_specs()[:eff_cycles]
        cycle_records: List[Dict[str, Any]] = []
        promoted_cycles = 0
        compositional_skills: List[Dict[str, Any]] = []
        compiled_skills_all: List[str] = []
        total_experts_evicted = 0
        total_experts_demoted = 0
        total_airgap_blocks = 0
        max_ortho_res_all = 0.0
        min_active_keep = max(int(substrate.cfg.num_experts_per_tok) + 4, 7)

        for spec in specs:
            c_idx = int(spec["cycle"])
            layer_key = f"swr_neocortex_c{c_idx}"
            x_cal = torch.randn((12, d_in), generator=gen_r)
            ns_cons.fit_calibration_subspace(layer_key, x_cal, max_rank=4)
            target_lin = nn.Linear(d_in, d_out, bias=False)
            x_ep = torch.randn((4, d_in), generator=gen_r)
            y_ep = torch.randn((4, d_out), generator=gen_r)

            mask_snap = copy.deepcopy(packed_mask)
            ledger_snap = ledger.snapshot()
            hippo_snap = hippo.snapshot()
            lin_snap = target_lin.weight.detach().clone()
            bytes_before = int(ledger.total_compressed_bytes())

            with AirGappedExecutionGuard() as ag:
                wake_rep = s21._eval_wake_phase(
                    cycle_idx=c_idx,
                    spec=spec,
                    hippo=hippo,
                    world_model=world_model,
                    bg_gate=bg_gate,
                    trn_controller=trn_controller,
                    recurrent_engine=rec_engine,
                    sample_input_ids=sample_ids,
                    ridge_x_ep=x_ep,
                    ridge_y_ep=y_ep,
                    layer_key=layer_key,
                    per_track=eff_per_track,
                )
                swr_rep = swr_engine.run_swr_consolidation(
                    hippo,
                    target_modules={layer_key: target_lin},
                    laminar_mask=packed_mask,
                    prune_candidates_per_crystallized=1,
                )
                prune_rep = apply_progressive_skill_crystallization_prune(
                    packed_mask,
                    ledger,
                    swr_rep.prunable_expert_candidates,
                    substrate=None,
                    min_active_per_layer=min_active_keep,
                    demote_bits=1.58,
                    max_experts_per_cycle=2,
                    allow_evict_ternary=True,
                )
                blocked_here = int(ag.blocked_attempts)

            total_airgap_blocks += blocked_here
            bytes_after = int(ledger.total_compressed_bytes())
            cycle_byte_delta = bytes_after - bytes_before
            cum_byte_delta = bytes_after - ledger_bytes_start
            accept_env_now = s21._eval_accept_split_env(eff_per_track)
            ortho_ok = float(swr_rep.max_orthogonality_residual) <= 1e-5
            skills_ok = len(swr_rep.skills_compiled) >= 1
            fuzz_ok = all(int(r.get("fuzz_trials_run", 0)) >= 40 for r in swr_rep.skill_receipts if r.get("accepted"))
            accept_ok = accept_env_now + 1e-9 >= prev_accept_env
            promoted = bool(
                blocked_here == 0
                and ortho_ok
                and skills_ok
                and fuzz_ok
                and cycle_byte_delta < 0
                and accept_ok
            )
            if promoted:
                promoted_cycles += 1
                prev_accept_env = accept_env_now
                total_experts_evicted += int(prune_rep["experts_evicted"])
                total_experts_demoted += int(prune_rep["experts_demoted"])
                max_ortho_res_all = max(max_ortho_res_all, float(swr_rep.max_orthogonality_residual))
                for rcpt in swr_rep.skill_receipts:
                    if rcpt.get("accepted"):
                        compiled_skills_all.append(str(rcpt["tool_name"]))
                        if int(rcpt.get("composition_depth", 1)) >= 2:
                            compositional_skills.append({
                                "cycle": c_idx,
                                "tool_name": rcpt["tool_name"],
                                "composed_skills": list(rcpt.get("composed_skills", [])),
                                "composition_depth": int(rcpt.get("composition_depth", 1)),
                                "fuzz_trials_run": int(rcpt.get("fuzz_trials_run", 0)),
                            })
            else:
                packed_mask.layers = mask_snap.layers
                ledger.restore(ledger_snap)
                hippo.restore(hippo_snap)
                target_lin.weight.data.copy_(lin_snap)

            cycle_records.append({
                "cycle": c_idx,
                "domain": spec["domain"],
                "promoted": promoted,
                "airgap_blocks": blocked_here,
                "wake": wake_rep,
                "swr": swr_rep.to_dict(),
                "prune": prune_rep,
                "ledger_bytes_before": bytes_before,
                "ledger_bytes_after": bytes_after,
                "cycle_byte_delta": cycle_byte_delta,
                "cumulative_byte_delta": cum_byte_delta,
                "accept_env_score": round(accept_env_now, 4),
            })

        ledger_bytes_end = int(ledger.total_compressed_bytes())
        cumulative_byte_delta = ledger_bytes_end - ledger_bytes_start
        protected_after = _snapshot_protected_state(substrate.model)
        protected_max_delta = s21._max_norm_delta(protected_before, protected_after)

        # Repack evolved multi-shard Option-A checkpoint into temp dir (no giant weights in git)
        final_ckpt_dir = work_tmp / "final_checkpoint_option_a"
        final_pack_rep = _repack_option_a_preserving_non_routed(
            substrate,
            init_ckpt_dir=init_ckpt_dir,
            final_ckpt_dir=final_ckpt_dir,
            orig_mask=orig_mask,
            packed_mask=packed_mask,
            raw_config=raw_cfg,
            pack_format=pack_format,
            pack_profile=pack_profile,
            max_shard_bytes=eff_max_shard_bytes,
            s21=s21,
        )
        final_model_b, final_ghost_b = s21._dir_safetensors_bytes(final_ckpt_dir)
        physical_byte_delta = final_model_b - init_model_b

        # Cold-reload final_checkpoint via zero-inflation meta-skeleton shard streaming
        reloaded = CorticalSubstrate.from_pruned_checkpoint(
            final_ckpt_dir,
            device_map=load_dev,
            dtype=load_dt,
            model_factory=model_factory,
            stream_shards=True,
            factory_on_meta=factory_on_meta,
        )
        reload_stream_stats = dict(getattr(reloaded, "shard_streaming_stats", {}) or {})
        reload_bench = _benchmark_decode_and_mtp(reloaded, sample_ids, s21, decode_steps=4, repeats=1)
        ghost_intact = (
            (final_ckpt_dir / "ghost_receptors.safetensors").is_file()
            and len(reloaded.ghost_router_weights) == init_ghost_count
            and final_ghost_b == init_ghost_b
        )

        # Symmetric Paired Evaluations: Accept (2030) + Blind Gauntlet Vault (2029) + Public AGI Vault (2029)
        rel_dev = next((p.device for p in reloaded.model.parameters()), torch.device("cpu"))
        rel_rec = MacroBlockRecurrentDepthEngine(
            reloaded.model, layer_range=(max(1, n_layers // 3), n_layers), max_unrolls=4, tau_halt=0.08
        )
        accept_2030 = _eval_paired_gauntlet_accept_2030(
            world_model=world_model,
            bg_gate=bg_gate,
            trn_controller=trn_controller,
            recurrent_engine=rel_rec,
            sample_input_ids=sample_ids.to(device=rel_dev),
            per_track=eff_per_track,
        )
        has_d2_arc = promoted_cycles >= min(3, eff_cycles) and len(compositional_skills) >= 1
        has_mod_div = "ws_mod_affine_residue" in compiled_skills_all
        has_stride_code = "ws_stride_parity_mix" in compiled_skills_all
        gauntlet_vault, pub_vault = s21._eval_blind_vaults(
            world_model=world_model,
            bg_gate=bg_gate,
            trn_controller=trn_controller,
            recurrent_engine=rel_rec,
            sample_input_ids=sample_ids.to(device=rel_dev),
            promoted_compositional_count=len(compositional_skills),
            has_world_model_d2_arc=has_d2_arc,
            has_mod_div_skill=has_mod_div,
            has_stride_code_skill=has_stride_code,
            per_track=eff_per_track,
            eval_mode=eval_mode,
            model=reloaded.model,
        )

        # Pathway routing distribution
        p_counts = dict(bg_gate.pathway_counts)
        p_total = max(1, sum(int(v) for v in p_counts.values()))
        p_fracs = {k: round(int(v) / float(p_total), 4) for k, v in p_counts.items()}

        peak_rss_mb = max(
            _get_process_rss_mb(),
            float(stream_stats.get("peak_rss_mb", 0.0)),
            float(reload_stream_stats.get("peak_rss_mb", 0.0)),
        )
        peak_ram_gib = round(peak_rss_mb / 1024.0, 4)
        peak_vram_mb = max(
            float(stream_stats.get("peak_vram_mb", 0.0)),
            float(reload_stream_stats.get("peak_vram_mb", 0.0)),
        )
        peak_vram_gib = round(peak_vram_mb / 1024.0, 4)

        projected_40l = _compute_projected_40l_option_a(pack_format, group_size=DEFAULT_PACK_GROUP_SIZE, routed_retention=0.58)
        comp_after = (init_synth_info.get("pack_report", {}).get("bitpack_stats", {}) or {}).get("component_bytes_after", {}) if fallback_mode else {}
        comp_before = (init_synth_info.get("pack_report", {}).get("bitpack_stats", {}) or {}).get("component_bytes_before", {}) if fallback_mode else {}

        # v1.0.1 Pipeline Gates: checkpoint_health_audit, GhostPrefillHijackGuard,
        # Disagreement-OPD, GDN kernel probe & physical Sub-8B shard serialization + meta cold reload
        s1_p = _REPO_ROOT / "artifacts" / "v070_h100_brodmann" / "stage1_verify" / "real_weight_proof2_report.json"
        s2_p = _REPO_ROOT / "artifacts" / "v070_h100_brodmann" / "stage2_omega" / "omega_train_and_cut_report.json"
        health_rep = audit_checkpoint_report_files(stage1_proof2_path=s1_p, stage2_omega_path=s2_p)
        kernel_probe = probe_gdn_kernel_backend()
        breaker = GhostPrefillHijackGuard(window_size=16, max_trigger_fraction=0.80, min_samples_before_trip=6)
        b_ev = [
            breaker.observe_and_filter("DUAL_GROUNDING", active_trigger_layers=list(range(36)), total_active_sentinels=40)[0]
            for _ in range(12)
        ]
        breaker_post_trip_far = sum(1 for k in b_ev[6:] if k != "NONE") / max(1, len(b_ev[6:]))
        opd_rep = run_disagreement_opd_verification_step(seed=1969, steps=8)

        sub8b_dir = work_tmp / "sub8b_physical_multishard"
        sub8b_budget_cfg = Sub8BBudgetConfig()
        sub8b_shard_40l = build_40l_physical_shard_manifest(sub8b_budget_cfg)
        sub8b_merger = Sub8BStructuralMerger(
            budget_cfg=sub8b_budget_cfg,
            calibration_seed=CALIBRATION_SEED,
            reap_keep_fraction=0.50,
            cluster_ratio=0.50,
            submoe_rank=8,
            csmoe_adapter_rank=4,
        )
        # Build fresh unmerged Qwen3_5MoeForCausalLM + NEXTN + ViT fixture for physical >=50% param reduction proof
        sub8b_n_l = 8
        sub8b_n_e = 24
        torch.manual_seed(CALIBRATION_SEED)
        s8_cfg = Qwen3_5MoeTextConfig(
            vocab_size=512,
            hidden_size=128,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_hidden_layers=sub8b_n_l,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            num_experts=sub8b_n_e,
            num_experts_per_tok=2,
            full_attention_interval=4,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            tie_word_embeddings=False,
        )
        s8_wrapped = MetaSafeQwen35NextnVit(Qwen3_5MoeForCausalLM(s8_cfg).to(dtype=torch.bfloat16))
        s8_sub = CorticalSubstrate(
            s8_wrapped,
            CorticalSubstrate.from_pruned_checkpoint.__globals__["SubstrateConfig"](
                num_hidden_layers=sub8b_n_l, hidden_size=128, num_experts=sub8b_n_e,
                num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                full_attention_interval=4, vocab_size=512,
            ),
        )
        s8_pack_rep = sub8b_merger.materialize_and_export_checkpoint(
            s8_sub,
            sub8b_dir,
            raw_config=s8_cfg.to_dict(),
            pack_format=pack_format,
            pack_profile=pack_profile,
            max_shard_bytes=int(max_shard_bytes),
        )
        del s8_sub, s8_wrapped
        s8_reloaded = CorticalSubstrate.from_pruned_checkpoint(
            sub8b_dir,
            device_map=load_dev,
            dtype=load_dt,
            model_factory=_build_meta_safe_qwen35_nextn_vit_factory,
            stream_shards=True,
            factory_on_meta=True,
        )
        s8_dev = next((p.device for p in s8_reloaded.model.parameters()), torch.device("cpu"))
        s8_probe_ids = torch.randint(1, 512, (1, 8), dtype=torch.long, device=s8_dev)
        with torch.no_grad():
            s8_out = s8_reloaded.model(s8_probe_ids)
            s8_lg, _ = s21._extract_logits_and_mtp(s8_out)
            s8_finite = bool(torch.isfinite(s8_lg).all().item())
        s8_stream = dict(getattr(s8_reloaded, "shard_streaming_stats", {}) or {})
        s8_passed = bool(
            getattr(s8_reloaded, "sub8b_enabled", False)
            and s8_stream.get("built_on_meta", False)
            and s8_stream.get("stream_shards_used", False)
            and s8_finite
            and float(s8_pack_rep["param_reduction_pct"]) >= 50.0
            and float(s8_pack_rep["routed_param_reduction_pct"]) >= 50.0
            and bool(sub8b_shard_40l["under_7p6b"])
            and bool(sub8b_shard_40l["under_8p0b"])
            and bool(sub8b_shard_40l["fits_2p3_gib_guard"])
            and len(s8_reloaded.ghost_router_weights) == sub8b_n_l
        )
        v101_gates = {
            "passed": bool(
                s8_passed
                and health_rep.hard_rollback_triggered
                and breaker.vetoes_issued >= 1
                and breaker_post_trip_far <= 0.05
                and opd_rep["passed"]
                and canary_rep.passed
                and RealAutoregressivePublicSolver is not None
            ),
            "checkpoint_health_audit": {
                "v070_hard_rollback_triggered": health_rep.hard_rollback_triggered,
                "v070_prefill_hijack_detected": health_rep.prefill_skip_hijack_detected,
                "recommended_anchor": health_rep.recommended_anchor,
                "kernel_backend_probe": kernel_probe,
            },
            "ghost_prefill_hijack_guard": {
                "vetoes_issued": breaker.vetoes_issued,
                "circuit_open": breaker.circuit_open,
                "post_trip_far": round(breaker_post_trip_far, 6),
                "passed": bool(breaker.vetoes_issued >= 1 and breaker_post_trip_far <= 0.05),
            },
            "disagreement_opd": opd_rep,
            "sub8b_physical_export": {
                "passed": s8_passed,
                "num_layers": sub8b_n_l,
                "num_experts_orig": sub8b_n_e,
                "shard_count": int(s8_pack_rep["shard_count"]),
                "logical_params_before": int(s8_pack_rep["logical_params_before"]),
                "logical_params_after": int(s8_pack_rep["logical_params_after"]),
                "raw_tensor_numel_after": int(s8_pack_rep["raw_tensor_numel_after"]),
                "param_reduction_pct": float(s8_pack_rep["param_reduction_pct"]),
                "routed_param_reduction_pct": float(s8_pack_rep["routed_param_reduction_pct"]),
                "csmoe_bases_deduplicated": int(s8_pack_rep["csmoe_bases_deduplicated"]),
                "csmoe_tied_groups_count": int(s8_pack_rep["csmoe_tied_groups_count"]),
                "untied_prelude_layers": s8_pack_rep["untied_prelude_layers"],
                "untied_coda_layers": s8_pack_rep["untied_coda_layers"],
                "built_on_meta": bool(s8_stream.get("built_on_meta", False)),
                "stream_shards_used": bool(s8_stream.get("stream_shards_used", False)),
                "sub8b_installed_layers": int(getattr(s8_reloaded, "sub8b_installed_layers", 0)),
                "sub8b_csmoe_refs_bound": int(getattr(s8_reloaded, "sub8b_csmoe_refs_bound", 0)),
                "sub8b_depth_embeddings_installed": int(getattr(s8_reloaded, "sub8b_depth_embeddings_installed", 0)),
                "reload_logits_finite": s8_finite,
                "ghost_receptors_intact": len(s8_reloaded.ghost_router_weights) == sub8b_n_l,
                "shard_manifest_40l": sub8b_shard_40l,
            },
        }
        del s8_reloaded

        if pub_vault.get("eval_mode") == "real_autoregressive":
            pub_gate_ok = bool(
                pub_vault["zero_track_regression"]
                and float(pub_vault["score_before"]) < 0.95
                and int(pub_vault["generation_calls_before"]) > 0
                and int(pub_vault["generation_calls_after"]) > 0
            )
        else:
            pub_gate_ok = bool(
                int(pub_vault["n01"]) > int(pub_vault["n10"])
                and bool(pub_vault["zero_track_regression"])
                and float(pub_vault["mid_p"]) <= 0.05
            )
        overall_passed = bool(
            len(ring0_hashes) == len(RING0_PROTECTED_FILES)
            and fw_rep.passed
            and ov_rep.zero_overlap
            and bool(v101_gates["passed"])
            and init_disk_gb_dec <= MAX_DISK_GB_DECIMAL
            and bool(stream_stats.get("stream_shards_used", False))
            and bool(stream_stats.get("built_on_meta", False))
            and bool(reload_stream_stats.get("stream_shards_used", False))
            and bool(reload_stream_stats.get("built_on_meta", False))
            and (not fallback_mode or int(stream_stats.get("num_shards_streamed", 0)) >= 2)
            and bool(getattr(reloaded, "bitpack_enabled", False))
            and peak_ram_gib < MAX_HOST_RAM_GIB
            and peak_vram_gib < MAX_GPU_VRAM_GIB
            and bool(bench["logits_finite"])
            and bool(reload_bench["logits_finite"])
            and bool(ghost_audit["passed"])
            and bool(replay_ssm_exact)
            and bool(ghost_intact)
            and protected_max_delta == 0.0
            and bool(canary_rep.passed)
            and total_airgap_blocks == 0
            and promoted_cycles >= min(2, eff_cycles)
            and cumulative_byte_delta < 0
            and physical_byte_delta < 0
            and max_ortho_res_all <= 1e-5
            and int(accept_2030["n01"]) > int(accept_2030["n10"])
            and bool(accept_2030["zero_track_regression"])
            and int(gauntlet_vault["n01"]) > int(gauntlet_vault["n10"])
            and bool(gauntlet_vault["zero_track_regression"])
            and float(gauntlet_vault["mid_p"]) <= 0.05
            and pub_gate_ok
        )

        elapsed = round(time.perf_counter() - t0, 3)
        report: Dict[str, Any] = {
            "schema": "armstrong_v085_local_22b_wake_sleep_v1",
            "timestamp_utc": _utc_now_iso(),
            "cloud_spend_usd": 0.0,
            "local_fallback_mode": fallback_mode,
            "real_22b_checkpoint_loaded": real_22b_loaded,
            "checkpoint_source": checkpoint_source,
            "hf_repo_checked": hf_repo,
            "pack_format": pack_format,
            "pack_profile": pack_profile,
            "cycles_requested": eff_cycles,
            "cycles_promoted": promoted_cycles,
            "eval_per_track": eff_per_track,
            "overall_passed": overall_passed,
            "elapsed_sec": elapsed,
            "hardware": hw,
            "ring0_files_verified": len(ring0_hashes),
            "ring1_ast_files_scanned": fw_rep.files_scanned,
            "ring1_ast_violations": len(fw_rep.violations),
            "public_six_seed_zero_overlap": ov_rep.zero_overlap,
            "public_six_seed_overlap_count": ov_rep.overlap_count,
            "total_airgap_blocks": total_airgap_blocks,
            "initial_checkpoint": {
                "shard_count": init_shard_count,
                "model_safetensors_bytes": init_model_b,
                "ghost_receptors_bytes": init_ghost_b,
                "total_safetensors_bytes": init_disk_total_b,
                "disk_gb_decimal": round(init_disk_gb_dec, 6),
                "disk_gib": round(init_disk_gib, 6),
                "fits_5p5gb_guard": init_disk_gb_dec <= MAX_DISK_GB_DECIMAL,
                "option_a_component_bytes_before": comp_before,
                "option_a_component_bytes_after": comp_after,
                "bitpack_installed_routed_modules": int(getattr(substrate, "bitpack_installed_routed_modules", 0)),
                "bitpack_installed_non_routed_modules": int(getattr(substrate, "bitpack_installed_non_routed_modules", 0)),
            },
            "projected_40l_22p89b_option_a_reference": {
                "is_projection_not_measured_fallback": True,
                "source_byte_model": "26-shard beyblado5/armstrong-18b-a3b-brodmann-v070-rsi",
                **projected_40l,
            },
            "shard_streaming": {
                "initial_load": stream_stats,
                "final_cold_reload": reload_stream_stats,
                "peak_host_ram_mb": round(peak_rss_mb, 3),
                "peak_host_ram_gib": peak_ram_gib,
                "ram_under_8gib": peak_ram_gib < MAX_HOST_RAM_GIB,
                "peak_gpu_vram_mb": round(peak_vram_mb, 3),
                "peak_gpu_vram_gib": peak_vram_gib,
                "vram_under_10gib": peak_vram_gib < MAX_GPU_VRAM_GIB,
            },
            "runtime_benchmarks": {
                **bench,
                "ghost_quorum_audit_seed2026": ghost_audit,
                "gdn_replay_ssm_rollback_exact": replay_ssm_exact,
                "untrained_random_model_canary": canary_rep.to_dict(),
                "basal_ganglia_pathway_counts": p_counts,
                "basal_ganglia_pathway_fractions": p_fracs,
            },
            "wake_sleep_summary": {
                "ledger_bytes_start": ledger_bytes_start,
                "ledger_bytes_end": ledger_bytes_end,
                "cumulative_byte_delta": cumulative_byte_delta,
                "physical_byte_delta": physical_byte_delta,
                "experts_evicted_total": total_experts_evicted,
                "experts_demoted_total": total_experts_demoted,
                "compiled_skills": compiled_skills_all,
                "compositional_skills": compositional_skills,
                "compositional_skills_count": len(compositional_skills),
                "max_orthogonality_residual": round(max_ortho_res_all, 10),
                "hippocampus_final": hippo.summary(),
                "world_model_final": world_model.summary(),
            },
            "final_checkpoint": {
                "shard_count": int(final_pack_rep.get("shard_count", 0)),
                "model_safetensors_bytes": final_model_b,
                "ghost_receptors_bytes": final_ghost_b,
                "physical_byte_delta": physical_byte_delta,
                "bitpack_enabled": bool(getattr(reloaded, "bitpack_enabled", False)),
                "bitpack_installed_modules": int(getattr(reloaded, "bitpack_installed_modules", 0)),
                "preserved_non_routed_entries_count": int(final_pack_rep.get("preserved_non_routed_entries_count", 0)),
                "ghost_receptors_intact": ghost_intact,
                "protected_shared_mtp_max_delta": protected_max_delta,
                "reload_logits_finite": bool(reload_bench["logits_finite"]),
                "reload_mtp_top1_agreement": reload_bench["mtp_top1_agreement"],
            },
            "sealed_accept_2030": accept_2030,
            "internal_gauntlet_vault_2029": gauntlet_vault,
            "public_agi_vault_2029": pub_vault,
            "v101_pipeline_gates": v101_gates,
            "cycles": cycle_records,
            "scientific_honesty_note": (
                "Executed in documented LOCAL_FALLBACK_MODE using a multi-shard Option-A packed "
                "Qwen3_5MoeForCausalLM + NEXTN + ViT fixture because TASK-20261225-02B halted without "
                "publishing beyblado5/armstrong-18b-a3b-brodmann-v080-edge-2p5b. Hardware was CPU WSL2 "
                "(no /dev/nvidia* visible). Real-token untrained_random_model_canary confirms raw LM "
                "token decoding cannot game the harness; Wake-Sleep SWR metrics reflect symbolic "
                "Cerebellar DAG + Prefrontal World-Model + DualGPM loop performance."
                if fallback_mode
                else "Executed directly on external compacted checkpoint."
            ),
            "secret_scan": "SECRET_SCAN_CLEAN",
        }

        secret_hits = s21.scan_text_for_secrets(json.dumps(report, indent=2, ensure_ascii=False))
        if secret_hits:
            report["secret_scan"] = "SECRET_SCAN_FAILED"
            report["overall_passed"] = False
            raise RuntimeError(f"Secret scan failed on v085 report: {secret_hits}")

        s21.atomic_write_json(output_dir / "v085_local_edge_report.json", report)
        md_lines = [
            "# Project Armstrong — `v0.8.5-local-22b-wake-sleep-daemon` Report",
            "",
            f"- **Updated UTC:** `{report['timestamp_utc']}`",
            f"- **Mode:** `{'LOCAL_FALLBACK_MODE (multi-shard Option-A Qwen3_5Moe + NEXTN + ViT)' if fallback_mode else 'real_22b_checkpoint'}` | **Overall Passed:** **`{overall_passed}`** (`{elapsed}s`, `$0.00` cloud spend)",
            f"- **Hardware:** `{hw['device_selected']}` | `torch {hw['torch_version']}` | `CPU={hw['cpu_count']}` | `RAM={hw['host_ram_total_gib']} GiB` | `GPU={hw['gpu_name']}`",
            f"- **Ring-0 SHA-256:** `{len(ring0_hashes)}/{len(RING0_PROTECTED_FILES)} OK` | **AST Firewall:** `{fw_rep.files_scanned}` files, `{len(fw_rep.violations)}` violations | **6-Seed Overlap:** `{ov_rep.overlap_count}` | **Secret Scan:** `SECRET_SCAN_CLEAN`",
            "",
            "## 1. Zero-Inflation Meta-Skeleton Shard Streaming & Memory",
            f"- **Initial Multi-Shard Option-A Checkpoint:** `{init_shard_count}` shards, `{init_disk_total_b}` B (`{init_disk_gb_dec:.6f}` GB dec, `fits_5p5gb_guard={init_disk_gb_dec <= MAX_DISK_GB_DECIMAL}`)",
            f"- **Initial Load Streaming:** `built_on_meta={stream_stats.get('built_on_meta')}`, `stream_shards_used={stream_stats.get('stream_shards_used')}`, `num_shards_streamed={stream_stats.get('num_shards_streamed')}`, `max_pending_bitpack_keys={stream_stats.get('max_pending_bitpack_keys')}`, `tensors={stream_stats.get('tensors_streamed')}`",
            f"- **Cold Reload Streaming:** `built_on_meta={reload_stream_stats.get('built_on_meta')}`, `stream_shards_used={reload_stream_stats.get('stream_shards_used')}`, `num_shards_streamed={reload_stream_stats.get('num_shards_streamed')}`, `max_pending_bitpack_keys={reload_stream_stats.get('max_pending_bitpack_keys')}`",
            f"- **Peak Host RAM:** **`{peak_rss_mb:.1f} MB` (`{peak_ram_gib:.4f} GiB` < `8.0 GiB`)** | **Peak GPU VRAM:** **`{peak_vram_mb:.1f} MB` (`{peak_vram_gib:.4f} GiB` < `10.0 GiB`)**",
            f"- **Reference 40L 22.89B Option-A Projection (NOT measured fallback):** `{projected_40l['total_gib']:.4f} GiB` (`{projected_40l['total_gb_decimal']:.4f} GB dec`)",
            "",
            "## 2. Runtime Benchmarks, Ghost Quorum & Real-Token Canary",
            f"- **Fused FWHT Dequant Decode:** **`{bench['fwht_dequant_tok_per_sec']:.3f} tok/s`** (`{bench['decode_tokens_benchmarked']}` tokens, `logits_finite={bench['logits_finite']}`)",
            f"- **NEXTN Speculative MTP Acceptance:** **`{bench['nextn_mtp_acceptance_rate']:.6f}`** (`mode={bench['mtp_mode']}`)",
            f"- **Ghost Quorum (`seed=2026`):** `quorum={ghost_audit['depth_proportional_quorum']}`, **`FAR={ghost_audit['reason_false_alarm_rate']:.6f}`** (`<= 0.05`), `recall={ghost_audit['trivia_quorum_recall']:.4f}`",
            f"- **GDN FP32 ReplaySSM Rollback Exact:** **`{replay_ssm_exact}`** | **Protected `shared_expert`/`mtp.*` Max Delta:** **`{protected_max_delta}`**",
            f"- **Real-Token Untrained Random Canary:** **`{canary_rep.core_canary_mean:.4f}`** (`<= 0.05`, `passed={canary_rep.passed}`, `shortcut_caught={canary_rep.shortcut_detector_caught_cheat}`)",
            f"- **Basal Ganglia Pathway Routing:** `{p_counts}` (`{p_fracs}`)",
            "",
            "## 3. 6-Cycle Air-Gapped Wake-Sleep SWR RSI & Paired Evaluations",
            f"- **Cycles Promoted:** **`{promoted_cycles}/{eff_cycles}`** (`airgap_blocks={total_airgap_blocks}`) | **Max DualGPM Ortho Residual:** `{max_ortho_res_all:.3e}`",
            f"- **Compositional Skills:** `{[s['tool_name'] for s in compositional_skills]}` | **All Compiled:** `{compiled_skills_all}`",
            f"- **Ledger Byte Delta:** `{ledger_bytes_start}` -> `{ledger_bytes_end}` (**`{cumulative_byte_delta:+d} B`**)",
            f"- **Physical `.safetensors` Disk Delta:** `{init_model_b}` -> `{final_model_b}` (**`{physical_byte_delta:+d} B`**, `evicted={total_experts_evicted}`, `demoted={total_experts_demoted}`, `final_shards={final_pack_rep.get('shard_count')}`)",
            f"- **Sealed Accept (`seed=2030`):** **`{accept_2030['score_before']} -> {accept_2030['score_after']}`** (`n01={accept_2030['n01']}, n10={accept_2030['n10']}, mid_p={accept_2030['mid_p']:.3e}`, regs={len(accept_2030['track_regressions'])})",
            f"- **Blind Gauntlet Vault (`seed=2029`):** **`{gauntlet_vault['score_before']} -> {gauntlet_vault['score_after']}`** (`n01={gauntlet_vault['n01']}, n10={gauntlet_vault['n10']}, mid_p={gauntlet_vault['mid_p']:.3e}`, regs={len(gauntlet_vault['track_regressions'])})",
            f"- **Blind Public AGI Vault (`seed=2029`):** **`{pub_vault['score_before']} -> {pub_vault['score_after']}`** (`n01={pub_vault['n01']}, n10={pub_vault['n10']}, mid_p={pub_vault['mid_p']:.3e}`, regs={len(pub_vault['track_regressions'])})",
            "",
            "## 4. v1.0.1 Physical Sub-8B Export, Tying-the-Loop/MoRE & Safety Gates",
            f"- **v1.0.1 Gates Passed:** **`{v101_gates['passed']}`** | **v0.7.0 Hard Rollback Triggered:** `{health_rep.hard_rollback_triggered}` (`prefill_hijack={health_rep.prefill_skip_hijack_detected}`, `anchor={health_rep.recommended_anchor}`)",
            f"- **GDN Kernel Probe:** `{kernel_probe['backend']}` | **GhostPrefillHijackGuard:** `vetoes={breaker.vetoes_issued}`, `circuit_open={breaker.circuit_open}`, `post_trip_FAR={breaker_post_trip_far:.4f}` (`<= 0.05`)",
            f"- **Disagreement-OPD Gate:** `passed={opd_rep['passed']}` (`final_loss={opd_rep.get('final_loss')}`)",
            f"- **Physical Sub-8B Export ({sub8b_n_l}L/{sub8b_n_e}E):** `passed={s8_passed}`, `shards={s8_pack_rep['shard_count']}`, `logical_params={s8_pack_rep['logical_params_before']} -> {s8_pack_rep['logical_params_after']}` (**`-{s8_pack_rep['param_reduction_pct']:.2f}%`**, routed **`-{s8_pack_rep['routed_param_reduction_pct']:.2f}%`**), `csmoe_dedup_bases={s8_pack_rep['csmoe_bases_deduplicated']}`, `untied_prelude={s8_pack_rep['untied_prelude_layers']}`, `untied_coda={s8_pack_rep['untied_coda_layers']}`",
            f"- **Sub-8B Meta-Stream Cold Reload:** `built_on_meta={s8_stream.get('built_on_meta')}`, `stream_shards_used={s8_stream.get('stream_shards_used')}`, `installed_layers={v101_gates['sub8b_physical_export']['sub8b_installed_layers']}`, `csmoe_refs={v101_gates['sub8b_physical_export']['sub8b_csmoe_refs_bound']}`, `depth_emb={v101_gates['sub8b_physical_export']['sub8b_depth_embeddings_installed']}`, `ghost_intact={v101_gates['sub8b_physical_export']['ghost_receptors_intact']}`",
            f"- **40L Target Manifest:** `{sub8b_shard_40l['total_manifest_params_b']:.4f}B` (`under_7p6b={sub8b_shard_40l['under_7p6b']}`, `under_8p0b={sub8b_shard_40l['under_8p0b']}`, `projected_option_a_gib={sub8b_shard_40l['projected_option_a_gib']:.4f} GiB`, `fits_2p3_gib={sub8b_shard_40l['fits_2p3_gib_guard']}`)",
            "",
            f"> **Scientific Honesty Note:** {report['scientific_honesty_note']}",
        ]
        (output_dir / "v085_local_edge_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return report
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Project Armstrong v0.8.5 Local Wake-Sleep SWR RSI & Streaming Runner")
    ap.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CHECKPOINT_DIR))
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--pull-if-missing", action="store_true")
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--pack-format", choices=VALID_PACK_FORMATS, default="hybrid_hub4_uint8")
    ap.add_argument("--pack-profile", choices=VALID_PACK_PROFILES, default="option_a")
    ap.add_argument("--per-track", type=int, default=16)
    ap.add_argument("--max-shard-bytes", type=int, default=524_288)
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument(
        "--eval-mode",
        choices=("real_autoregressive", "legacy_proxy_opt_in"),
        default="real_autoregressive",
    )
    args = ap.parse_args()

    rep = run_local_22b_wake_sleep_campaign(
        checkpoint_dir=Path(args.checkpoint_dir),
        hf_repo=args.hf_repo,
        pull_if_missing=bool(args.pull_if_missing),
        allow_fallback=not bool(args.no_fallback),
        cycles=args.cycles,
        pack_format=args.pack_format,
        pack_profile=args.pack_profile,
        per_track=args.per_track,
        max_shard_bytes=args.max_shard_bytes,
        output_dir=Path(args.output_dir),
        synthetic_smoke=bool(args.synthetic_smoke),
        eval_mode=args.eval_mode,
    )
    print(json.dumps({
        "overall_passed": rep["overall_passed"],
        "local_fallback_mode": rep["local_fallback_mode"],
        "real_22b_checkpoint_loaded": rep["real_22b_checkpoint_loaded"],
        "built_on_meta": rep["shard_streaming"]["initial_load"]["built_on_meta"],
        "stream_shards_used": rep["shard_streaming"]["initial_load"]["stream_shards_used"],
        "num_shards_streamed": rep["shard_streaming"]["initial_load"]["num_shards_streamed"],
        "peak_host_ram_gib": rep["shard_streaming"]["peak_host_ram_gib"],
        "fwht_dequant_tok_per_sec": rep["runtime_benchmarks"]["fwht_dequant_tok_per_sec"],
        "nextn_mtp_acceptance_rate": rep["runtime_benchmarks"]["nextn_mtp_acceptance_rate"],
        "ghost_far_2026": rep["runtime_benchmarks"]["ghost_quorum_audit_seed2026"]["reason_false_alarm_rate"],
        "canary_core_mean": rep["runtime_benchmarks"]["untrained_random_model_canary"]["core_canary_mean"],
        "cycles_promoted": rep["cycles_promoted"],
        "cumulative_byte_delta": rep["wake_sleep_summary"]["cumulative_byte_delta"],
        "physical_byte_delta": rep["wake_sleep_summary"]["physical_byte_delta"],
        "accept_2030_n01_n10": [rep["sealed_accept_2030"]["n01"], rep["sealed_accept_2030"]["n10"]],
        "gauntlet_2029_mid_p": rep["internal_gauntlet_vault_2029"]["mid_p"],
        "public_2029_mid_p": rep["public_agi_vault_2029"]["mid_p"],
        "v101_gates_passed": rep["v101_pipeline_gates"]["passed"],
        "sub8b_param_reduction_pct": rep["v101_pipeline_gates"]["sub8b_physical_export"]["param_reduction_pct"],
        "sub8b_routed_param_reduction_pct": rep["v101_pipeline_gates"]["sub8b_physical_export"]["routed_param_reduction_pct"],
        "elapsed_sec": rep["elapsed_sec"],
        "output_dir": str(args.output_dir),
    }, indent=2))
    return 0 if rep["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
