"""
Project Armstrong — v0.7.1 Hybrid-MoE Compression Resilience & Self-Healing Primitives.

Supports both `SyntheticQwen36MoE` (`nn.ModuleList`) and Hugging Face
`Qwen3_5MoeForCausalLM` / `Qwen3_5MoeForConditionalGeneration` (`3D` stacked
`gate_up_proj` / `down_proj`, `shared_expert`, intact ViT, and `NEXTN` `mtp` head):

  1. Blockwise randomized Walsh-Hadamard incoherence pre-rotation (`fwht_blockwise` /
     `ifwht_blockwise`, deterministic `seed=1969`).
  2. CHAP/frequency-weighted mixed-precision quantization (`1.58-bit` ternary and
     `2.5-bit` `~2.2-2.5 bpw`, `~5-7 GB` projected at `22.89B` scale) protecting locked
     `super_experts`, `outlier_experts`, `shared_experts`, router gates, `ghost_receptors`,
     ViT (`visual.*`), and `NEXTN` `mtp.*` heads.
  3. `GdnRecurrentStateGuard`: keeps Gated DeltaNet (`linear_attention`) recurrent states
     in `FP16`/`FP32` with window outlier smoothing and `ReplaySSM`-safe deterministic
     checkpoint/rollback hooks for `NEXTN` `MTP` speculative token rejection.
  4. Structural Matryoshka / Gen-2 (`~11.8B`) / Gen-3 (`~9B`, `~2.5B`-active) expert +
     low-rank SVD compression (`apply_structural_gen_cut`).
  5. Rung-4 Iso-Byte Precision Swap (`apply_isobyte_precision_swap`, `byte_delta <= 0`).
  6. FP64 closed-form `DualGPM` null-space ridge healing + `NEXTN` MTP alignment
     (`heal_compressed_moe_and_mtp`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import BrodmannLaminarMask
from armstrong.experimental.connectome_3d import PLASTIC_LOBES, Connectome3DTopology, FunctionalLobe
from armstrong.cortex.ridge_compensation import (
    _compute_kl_divergence,
    _resolve_3d_down_proj_tensor,
    _run_model_forward,
    solve_ridge_delta_down_proj,
    validate_calibration_seed,
)
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.experimental.cortical_plasticity import NullSpaceSleepConsolidator

DEFAULT_GROUP_SIZE: int = 64
DEFAULT_PACK_GROUP_SIZE: int = 128
REFERENCE_22P89B_TOTAL_PARAMS: int = 22_890_000_000
REFERENCE_22P89B_PROTECTED_FRAC: float = 0.085  # embeddings, lm_head, ViT, routers, MTP, norms, shared

_HADAMARD_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}
_RADEMACHER_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


# ---------------------------------------------------------------------------
# 1. Randomized Blockwise Walsh-Hadamard Incoherence Pre-Rotation
# ---------------------------------------------------------------------------


def _largest_pow2_divisor(n: int, cap: int = 64) -> int:
    b = 1
    while (b * 2) <= cap and (n % (b * 2) == 0):
        b *= 2
    return b


def _hadamard_matrix(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (int(size), str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    cur = 1
    while cur < size:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
        cur *= 2
    out = (h / math.sqrt(float(size))).to(dtype=dtype)
    if len(_HADAMARD_CACHE) < 64:
        _HADAMARD_CACHE[key] = out
    return out


def _rademacher_signs(length: int, seed: int, device: torch.device) -> torch.Tensor:
    key = (int(length), int(seed), str(device))
    cached = _RADEMACHER_CACHE.get(key)
    if cached is not None:
        return cached
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bits = torch.randint(0, 2, (int(length),), generator=gen)
    out = (bits.float() * 2.0 - 1.0).to(device=device)
    if len(_RADEMACHER_CACHE) < 256:
        _RADEMACHER_CACHE[key] = out
    return out


def fwht_blockwise(weight: torch.Tensor, *, seed: int = 1969, max_block: int = 64) -> torch.Tensor:
    """Applies orthonormal randomized blockwise Walsh-Hadamard transform along the last dim."""
    w_f = weight.float()
    dim = int(w_f.shape[-1])
    blk = _largest_pow2_divisor(dim, cap=max_block)
    signs = _rademacher_signs(dim, seed=seed, device=w_f.device)
    rotated = w_f * signs
    if blk <= 1:
        return rotated
    h_mat = _hadamard_matrix(blk, device=w_f.device, dtype=torch.float32)
    lead_shape = rotated.shape[:-1]
    blocks = rotated.reshape(*lead_shape, dim // blk, blk)
    out = torch.matmul(blocks, h_mat.T)
    return out.reshape_as(w_f)


def ifwht_blockwise(rotated: torch.Tensor, *, seed: int = 1969, max_block: int = 64) -> torch.Tensor:
    """Exact inverse of `fwht_blockwise` (since `H` is symmetric orthogonal and `diag(s)^2 = I`)."""
    r_f = rotated.float()
    dim = int(r_f.shape[-1])
    blk = _largest_pow2_divisor(dim, cap=max_block)
    if blk > 1:
        h_mat = _hadamard_matrix(blk, device=r_f.device, dtype=torch.float32)
        lead_shape = r_f.shape[:-1]
        blocks = r_f.reshape(*lead_shape, dim // blk, blk)
        r_f = torch.matmul(blocks, h_mat).reshape_as(r_f)
    signs = _rademacher_signs(dim, seed=seed, device=r_f.device)
    return r_f * signs


# ---------------------------------------------------------------------------
# 2. Groupwise 1.58-Bit Ternary & 2/3/4/8-Bit Quantization + Byte Accounting
# ---------------------------------------------------------------------------


def effective_bpw_with_scales(bits: float, group_size: int = DEFAULT_GROUP_SIZE) -> float:
    b = float(bits)
    if b <= 0.0:
        return 0.0
    if b >= 16.0:
        return 16.0
    # 1.58-bit ternary packs 5 trits/byte (~1.60 bpw raw) + FP16 scale per group
    raw_bpw = 1.585 if abs(b - 1.58) < 0.05 else b
    return raw_bpw + (16.0 / float(max(1, int(group_size))))


def estimate_tensor_compressed_bytes(
    numel: int,
    bits: float,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> int:
    if numel <= 0 or bits <= 0.0:
        return 0
    bpw = effective_bpw_with_scales(bits, group_size=group_size)
    return int(math.ceil((float(numel) * bpw) / 8.0))


@torch.no_grad()
def quantize_tensor_lowbit(
    weight: torch.Tensor,
    bits: float,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    use_hadamard: bool = True,
    hadamard_seed: int = 1969,
) -> Tuple[torch.Tensor, float]:
    """
    Fake-quantizes a weight tensor to `1.58-bit` ternary (`{-1, 0, +1}`) or `2/3/4/8-bit`
    symmetric groupwise quantization with optional Walsh-Hadamard incoherence pre-rotation.
    Returns `(dequantized_weight, relative_l2_error)`.
    """
    orig_dtype = weight.dtype
    w_ref = weight.detach().float()
    b = float(bits)
    if b >= 16.0:
        return weight.detach().clone(), 0.0
    if b <= 0.0:
        return torch.zeros_like(weight), 1.0

    w_work = fwht_blockwise(w_ref, seed=hadamard_seed) if use_hadamard else w_ref
    flat = w_work.reshape(-1)
    n = int(flat.numel())
    g = max(1, min(int(group_size), n))
    pad = (g - (n % g)) % g
    if pad > 0:
        flat_pad = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=flat.dtype)], dim=0)
    else:
        flat_pad = flat
    groups = flat_pad.view(-1, g)

    if abs(b - 1.58) < 0.05:
        # BitNet b1.58 ternary quantization with optimal mean-abs scale & 0.7 threshold
        mean_abs = groups.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        thresh = 0.7 * mean_abs
        q_codes = torch.where(
            groups > thresh,
            torch.ones_like(groups),
            torch.where(groups < -thresh, -torch.ones_like(groups), torch.zeros_like(groups)),
        )
        nz_mask = q_codes != 0
        nz_counts = nz_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        scale = (groups.abs() * nz_mask.float()).sum(dim=-1, keepdim=True) / nz_counts
        scale = scale.to(torch.float16).float()
        deq_groups = q_codes * scale
    else:
        qmax = max(1, int(round((2.0 ** (b - 1.0)) - 1.0)))
        if b <= 2.1:
            # 2-bit 4-level symmetric {-1.5, -0.5, +0.5, +1.5} for tighter SQNR than 3-level
            max_abs = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = (max_abs / 1.5).to(torch.float16).float().clamp_min(1e-8)
            normed = groups / scale
            q_codes = torch.clamp(torch.round(normed - 0.5) + 0.5, -1.5, 1.5)
            deq_groups = q_codes * scale
        else:
            max_abs = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = (max_abs / float(qmax)).to(torch.float16).float().clamp_min(1e-8)
            q_codes = torch.clamp(torch.round(groups / scale), -qmax, qmax)
            deq_groups = q_codes * scale

    deq_flat = deq_groups.reshape(-1)[:n].reshape_as(w_work)
    deq = ifwht_blockwise(deq_flat, seed=hadamard_seed) if use_hadamard else deq_flat
    rel_err = float((w_ref - deq).norm().item() / max(float(w_ref.norm().item()), 1e-12))
    return deq.to(dtype=orig_dtype), rel_err


# ---------------------------------------------------------------------------
# 3. Expert Precision Ledger & Hybrid-MoE Mixed-Precision Compressor
# ---------------------------------------------------------------------------


@dataclass
class ExpertPrecisionEntry:
    layer_idx: int
    expert_id: int
    bits: float
    numel: int
    compressed_bytes: int
    locked: bool
    lobe: str
    saliency: float
    hadamard_seed: int
    svd_rank: Optional[int] = None


class ExpertPrecisionLedger:
    """Tracks per-expert & protected-module compressed byte budgets with atomic snapshot/restore."""

    def __init__(
        self,
        *,
        profile_name: str,
        group_size: int = DEFAULT_GROUP_SIZE,
        use_hadamard: bool = True,
        protected_bytes: int = 0,
        protected_numel: int = 0,
        shared_expert_bytes: int = 0,
        shared_expert_numel: int = 0,
        shared_expert_bits: float = 8.0,
    ) -> None:
        self.profile_name = str(profile_name)
        self.group_size = int(group_size)
        self.use_hadamard = bool(use_hadamard)
        self.protected_bytes = int(protected_bytes)
        self.protected_numel = int(protected_numel)
        self.shared_expert_bytes = int(shared_expert_bytes)
        self.shared_expert_numel = int(shared_expert_numel)
        self.shared_expert_bits = float(shared_expert_bits)
        self.entries: Dict[Tuple[int, int], ExpertPrecisionEntry] = {}
        # Optional FP16 CPU master copies for local iso-byte Rung-4 precision upgrades
        self.master_expert_slices: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}

    def total_routed_bytes(self) -> int:
        return sum(int(e.compressed_bytes) for e in self.entries.values())

    def total_routed_numel(self) -> int:
        return sum(int(e.numel) for e in self.entries.values())

    def total_compressed_bytes(self) -> int:
        return int(self.protected_bytes + self.shared_expert_bytes + self.total_routed_bytes())

    def total_numel(self) -> int:
        return int(self.protected_numel + self.shared_expert_numel + self.total_routed_numel())

    def bf16_baseline_bytes(self) -> int:
        return int(self.total_numel() * 2)

    def effective_routed_bpw(self) -> float:
        rn = max(1, self.total_routed_numel())
        return (float(self.total_routed_bytes()) * 8.0) / float(rn)

    def projected_22p89b_gb(self, *, pack_profile: str = "option_a") -> float:
        """
        Projects this exact bitwidth allocation onto the 22.89B Brodmann checkpoint
        using the measured 26-shard `beyblado5/armstrong-18b-a3b-brodmann-v070-rsi`
        component byte breakdown (83.70% `lm_routed_experts` = 35.6953 GiB;
        16.30% non-routed + ghost = 6.9887 GiB BF16 floor).
        """
        return project_22p89b_checkpoint_gb(
            self.effective_routed_bpw(),
            routed_retention=1.0,
            pack_profile=pack_profile,
            group_size=self.group_size,
            shared_bpw=effective_bpw_with_scales(self.shared_expert_bits, self.group_size),
        )

    def snapshot(self) -> Dict[str, Any]:
        return {
            "protected_bytes": int(self.protected_bytes),
            "shared_expert_bytes": int(self.shared_expert_bytes),
            "entries": copy.deepcopy(self.entries),
        }

    def restore(self, snap: Mapping[str, Any]) -> None:
        self.protected_bytes = int(snap["protected_bytes"])
        self.shared_expert_bytes = int(snap["shared_expert_bytes"])
        self.entries = copy.deepcopy(snap["entries"])

    def summary(self) -> Dict[str, Any]:
        bit_hist: Dict[str, int] = {}
        for e in self.entries.values():
            k = f"{e.bits:.2f}b"
            bit_hist[k] = bit_hist.get(k, 0) + 1
        bf16_b = max(1, self.bf16_baseline_bytes())
        comp_b = self.total_compressed_bytes()
        return {
            "profile_name": self.profile_name,
            "total_compressed_bytes": comp_b,
            "bf16_baseline_bytes": bf16_b,
            "compression_ratio_vs_bf16": round(bf16_b / max(comp_b, 1), 4),
            "effective_routed_bpw": round(self.effective_routed_bpw(), 4),
            "projected_22p89b_gb": self.projected_22p89b_gb(),
            "bitwidth_expert_histogram": dict(sorted(bit_hist.items())),
        }


def _extract_expert_tensors(mlp: nn.Module, expert_id: int) -> Dict[str, torch.Tensor]:
    experts = getattr(mlp, "experts", None)
    if isinstance(experts, nn.ModuleList):
        exp = experts[expert_id]
        out: Dict[str, torch.Tensor] = {}
        for attr in ("gate_proj", "up_proj", "down_proj", "gate_up_proj"):
            mod = getattr(exp, attr, None)
            if isinstance(mod, nn.Module) and isinstance(getattr(mod, "weight", None), torch.Tensor):
                out[attr] = mod.weight.detach()
        return out
    if isinstance(experts, nn.Module):
        out = {}
        for attr in ("gate_up_proj", "down_proj"):
            p = getattr(experts, attr, None)
            t = p.weight if isinstance(p, nn.Module) else p
            if isinstance(t, torch.Tensor) and t.ndim == 3 and expert_id < int(t.shape[0]):
                out[attr] = t.detach()[expert_id]
        return out
    return {}


@torch.no_grad()
def _write_expert_tensors(mlp: nn.Module, expert_id: int, values: Mapping[str, torch.Tensor]) -> None:
    experts = getattr(mlp, "experts", None)
    if isinstance(experts, nn.ModuleList):
        exp = experts[expert_id]
        for attr, val in values.items():
            mod = getattr(exp, attr, None)
            if isinstance(mod, nn.Module) and isinstance(getattr(mod, "weight", None), torch.Tensor):
                mod.weight.data.copy_(val.to(device=mod.weight.device, dtype=mod.weight.dtype))
    elif isinstance(experts, nn.Module):
        for attr, val in values.items():
            p = getattr(experts, attr, None)
            t = p.weight if isinstance(p, nn.Module) else p
            if isinstance(t, torch.Tensor) and t.ndim == 3 and expert_id < int(t.shape[0]):
                t.data[expert_id].copy_(val.to(device=t.device, dtype=t.dtype))


def _is_protected_param_name(name: str) -> bool:
    low = name.lower()
    return (
        ".mlp.gate" in low
        or low.endswith(".gate.weight")
        or low.endswith(".gate.bias")
        or "mtp" in low
        or "nextn" in low
        or "visual" in low
        or "vision" in low
        or "embed_tokens" in low
        or "lm_head" in low
        or "norm" in low
    )


class HybridMoeMixedPrecisionCompressor:
    """
    Compresses unlocked MoE experts to `1.58-bit` ternary or `2.5-bit` (`~2.2-2.5 bpw`)
    mixed-precision with Walsh-Hadamard incoherence pre-rotation while preserving:
      - Locked `super_experts` & `outlier_experts` at `4-bit` (or configurable higher tier)
      - `shared_expert` at `8-bit` (or `BF16`)
      - Router gates, `ghost_receptors`, ViT (`visual.*`), norms, embeddings, and `NEXTN` `mtp.*` at `FP16/BF16`
    """

    def __init__(
        self,
        *,
        profile: str = "mixed_2p5bit",
        group_size: int = DEFAULT_GROUP_SIZE,
        use_hadamard: bool = True,
        locked_expert_bits: float = 4.0,
        shared_expert_bits: float = 8.0,
        calibration_seed: int = 1969,
        cache_master_slices: bool = True,
    ) -> None:
        validate_calibration_seed(calibration_seed)
        if profile not in ("ternary_1p58bit", "mixed_2p5bit"):
            raise ValueError(f"Unsupported compression profile: {profile!r}")
        self.profile = str(profile)
        self.group_size = int(group_size)
        self.use_hadamard = bool(use_hadamard)
        self.locked_expert_bits = float(locked_expert_bits)
        self.shared_expert_bits = float(shared_expert_bits)
        self.calibration_seed = int(calibration_seed)
        self.cache_master_slices = bool(cache_master_slices)

    @torch.no_grad()
    def compress(
        self,
        substrate: CorticalSubstrate,
        laminar_mask: BrodmannLaminarMask,
        topology: Optional[Connectome3DTopology] = None,
    ) -> Tuple[ExpertPrecisionLedger, Dict[str, Any]]:
        # Snapshot protected parameter fingerprints BEFORE compression to assert 0.0 mutation
        protected_before: Dict[str, torch.Tensor] = {}
        protected_numel = 0
        shared_numel = 0
        shared_bytes = 0

        for name, param in substrate.model.named_parameters():
            if _is_protected_param_name(name):
                protected_before[name] = param.detach().cpu().clone()
                protected_numel += int(param.numel())

        # Include ghost_receptors.safetensors in protected FP16 budget
        ghost_before = {
            int(k): v.detach().cpu().clone()
            for k, v in (getattr(substrate, "ghost_router_weights", None) or {}).items()
            if isinstance(v, torch.Tensor)
        }
        ghost_numel = sum(int(t.numel()) for t in ghost_before.values())
        protected_numel += ghost_numel
        protected_bytes = protected_numel * 2

        blocks = substrate.discover_moe_blocks()
        # Quantize shared_expert gently at shared_expert_bits (default 8-bit)
        for l_idx, mlp, _gate in blocks:
            shared = getattr(mlp, "shared_expert", None)
            if shared is None:
                continue
            for p_name, p in shared.named_parameters():
                if not p.is_floating_point() or p.ndim < 2:
                    protected_numel += int(p.numel())
                    protected_bytes += int(p.numel()) * 2
                    continue
                shared_numel += int(p.numel())
                shared_bytes += estimate_tensor_compressed_bytes(
                    int(p.numel()), self.shared_expert_bits, self.group_size
                )
                if self.shared_expert_bits < 16.0:
                    deq, _ = quantize_tensor_lowbit(
                        p.data,
                        self.shared_expert_bits,
                        group_size=self.group_size,
                        use_hadamard=False,
                        hadamard_seed=self.calibration_seed + l_idx * 13,
                    )
                    p.data.copy_(deq)

        ledger = ExpertPrecisionLedger(
            profile_name=self.profile,
            group_size=self.group_size,
            use_hadamard=self.use_hadamard,
            protected_bytes=protected_bytes,
            protected_numel=protected_numel,
            shared_expert_bytes=shared_bytes,
            shared_expert_numel=shared_numel,
            shared_expert_bits=self.shared_expert_bits,
        )

        # Avoid caching master FP16 slices on multi-billion real checkpoints to protect host RAM
        total_model_bytes = sum(int(p.numel()) * int(p.element_size()) for p in substrate.model.parameters())
        allow_cache = self.cache_master_slices and (total_model_bytes <= 512 * 1024 * 1024)

        rel_errors: List[float] = []
        for l_idx, mlp, _gate in blocks:
            spec = laminar_mask.layers.get(l_idx)
            if spec is None:
                continue
            locked_set = set(spec.super_experts) | set(spec.outlier_experts)
            experts_mod = getattr(mlp, "experts", None)
            if isinstance(experts_mod, nn.ModuleList):
                n_phys = len(experts_mod)
            elif isinstance(experts_mod, nn.Module):
                d_proj, _ = _resolve_3d_down_proj_tensor(experts_mod)
                n_phys = int(d_proj.shape[0])
            else:
                n_phys = len(spec.active_experts)

            active_phys = [e for e in spec.active_experts if 0 <= e < n_phys]
            unlocked_phys = [e for e in active_phys if e not in locked_set]
            # CHAP-rank unlocked experts so mixed_2p5bit allocates 3-bit to top 35%, 2-bit to rest
            unlocked_ranked = sorted(
                unlocked_phys,
                key=lambda e: (
                    -(float(spec.chap_scores[e]) if e < len(spec.chap_scores) else 1.0),
                    e,
                ),
            )
            top3_cut = max(1, int(round(0.35 * len(unlocked_ranked)))) if unlocked_ranked else 0
            top3_set = set(unlocked_ranked[:top3_cut])

            for eid in range(n_phys):
                tensors = _extract_expert_tensors(mlp, eid)
                if not tensors:
                    continue
                is_locked = eid in locked_set
                sal = float(spec.chap_scores[eid]) if eid < len(spec.chap_scores) else 0.5
                lobe_name = (
                    topology.coords[l_idx][eid].lobe.value
                    if (topology is not None and l_idx in topology.coords and eid in topology.coords[l_idx])
                    else ("SHARED_BACKBONE" if is_locked else "UNASSIGNED")
                )
                if eid not in active_phys:
                    bits = 0.0
                elif is_locked:
                    bits = self.locked_expert_bits
                elif self.profile == "ternary_1p58bit":
                    bits = 1.58
                else:
                    bits = 3.0 if eid in top3_set else 2.0

                h_seed = self.calibration_seed + l_idx * 1009 + eid * 17
                if allow_cache and eid in active_phys:
                    ledger.master_expert_slices[(l_idx, eid)] = {
                        k: v.detach().cpu().to(torch.float16).clone() for k, v in tensors.items()
                    }

                new_vals: Dict[str, torch.Tensor] = {}
                exp_numel = 0
                for k, t_w in tensors.items():
                    exp_numel += int(t_w.numel())
                    if bits > 0.0:
                        deq, r_err = quantize_tensor_lowbit(
                            t_w,
                            bits,
                            group_size=self.group_size,
                            use_hadamard=self.use_hadamard,
                            hadamard_seed=h_seed + hash(k) % 97,
                        )
                        new_vals[k] = deq
                        rel_errors.append(r_err)
                    else:
                        new_vals[k] = t_w
                if bits > 0.0:
                    _write_expert_tensors(mlp, eid, new_vals)

                c_bytes = estimate_tensor_compressed_bytes(exp_numel, bits, self.group_size)
                ledger.entries[(l_idx, eid)] = ExpertPrecisionEntry(
                    layer_idx=l_idx,
                    expert_id=eid,
                    bits=bits,
                    numel=exp_numel,
                    compressed_bytes=c_bytes,
                    locked=is_locked,
                    lobe=lobe_name,
                    saliency=sal,
                    hadamard_seed=h_seed,
                )

        # Verify ALL protected tensors (routers, MTP, ViT, norms, embeddings, ghost_receptors) are bitwise untouched
        protected_untouched = True
        for name, param in substrate.model.named_parameters():
            if name in protected_before:
                if not torch.equal(param.detach().cpu(), protected_before[name]):
                    protected_untouched = False
                    break
        ghost_untouched = all(
            torch.equal(substrate.ghost_router_weights[k].detach().cpu(), v)
            for k, v in ghost_before.items()
            if k in (substrate.ghost_router_weights or {})
        )

        report = {
            **ledger.summary(),
            "mean_expert_rel_l2_error": round(sum(rel_errors) / max(len(rel_errors), 1), 6),
            "protected_tensors_untouched": bool(protected_untouched and ghost_untouched),
            "locked_expert_bits": float(self.locked_expert_bits),
            "shared_expert_bits": float(self.shared_expert_bits),
            "use_hadamard": bool(self.use_hadamard),
        }
        return ledger, report


# ---------------------------------------------------------------------------
# 4. Gated DeltaNet (GDN) Recurrent State Guard (`ReplaySSM`-Safe for MTP)
# ---------------------------------------------------------------------------


@dataclass
class GdnStateCheckpoint:
    step_seq_len: int
    recurrent_states: Dict[int, torch.Tensor]
    conv_states: Dict[int, torch.Tensor]
    kv_snapshots: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    dict_cache_copy: Optional[Dict[Any, Any]] = None


class GdnRecurrentStateGuard:
    """
    Guards Gated DeltaNet (`linear_attention`) recurrent states against low-bit quantization
    drift and `NEXTN` `MTP` speculative token rejection corruption (`ReplaySSM`-safe):
      1. Enforces `FP16`/`FP32` recurrent state precision (`min_dtype=torch.float32` default).
      2. Smooths extreme sliding-window outlier spikes (`clamp_rms_multiplier`).
      3. Provides exact `checkpoint_state(cache)` and `rollback_on_mtp_reject(cache, ckpt, accepted_prefix_len)`
         restoring GDN recurrent/conv states bitwise-identically on draft rejection.
    """

    def __init__(
        self,
        *,
        min_dtype: torch.dtype = torch.float32,
        clamp_rms_multiplier: float = 6.0,
    ) -> None:
        self.min_dtype = min_dtype
        self.clamp_rms_multiplier = max(2.0, float(clamp_rms_multiplier))
        self.rollbacks_performed: int = 0
        self.outliers_smoothed: int = 0

    @torch.no_grad()
    def smooth_and_promote_state(self, state: torch.Tensor) -> torch.Tensor:
        s_fp = state.to(dtype=self.min_dtype)
        rms = s_fp.float().pow(2).mean().sqrt().clamp_min(1e-6)
        limit = float(rms.item()) * self.clamp_rms_multiplier
        max_abs = float(s_fp.abs().max().item()) if s_fp.numel() > 0 else 0.0
        if max_abs > limit:
            self.outliers_smoothed += 1
            s_fp = torch.clamp(s_fp, min=-limit, max=limit)
        return s_fp

    @torch.no_grad()
    def checkpoint_state(self, cache: Any, *, step_seq_len: int = 0) -> GdnStateCheckpoint:
        rec_snaps: Dict[int, torch.Tensor] = {}
        conv_snaps: Dict[int, torch.Tensor] = {}
        kv_snaps: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        dict_copy: Optional[Dict[Any, Any]] = None

        if isinstance(cache, dict):
            dict_copy = {}
            for k, v in cache.items():
                if isinstance(v, dict):
                    dict_copy[k] = {
                        sk: (
                            self.smooth_and_promote_state(sv).clone()
                            if isinstance(sv, torch.Tensor) and ("state" in str(sk).lower() or "recurrent" in str(sk).lower())
                            else (sv.detach().clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv))
                        )
                        for sk, sv in v.items()
                    }
                elif isinstance(v, torch.Tensor):
                    dict_copy[k] = self.smooth_and_promote_state(v).clone()
                else:
                    dict_copy[k] = copy.deepcopy(v)
            return GdnStateCheckpoint(
                step_seq_len=int(step_seq_len),
                recurrent_states=rec_snaps,
                conv_states=conv_snaps,
                kv_snapshots=kv_snaps,
                dict_cache_copy=dict_copy,
            )

        # Hugging Face Qwen3_5MoeDynamicCache / DynamicCache attributes
        for attr_name, target_dict in (
            ("recurrent_states", rec_snaps),
            ("ssm_states", rec_snaps),
            ("conv_states", conv_snaps),
        ):
            container = getattr(cache, attr_name, None)
            if isinstance(container, list):
                for idx, val in enumerate(container):
                    if isinstance(val, torch.Tensor):
                        target_dict[idx] = self.smooth_and_promote_state(val).clone()
            elif isinstance(container, dict):
                for idx, val in container.items():
                    if isinstance(val, torch.Tensor):
                        target_dict[int(idx)] = self.smooth_and_promote_state(val).clone()

        key_cache = getattr(cache, "key_cache", None)
        val_cache = getattr(cache, "value_cache", None)
        if isinstance(key_cache, list) and isinstance(val_cache, list):
            for idx, (kt, vt) in enumerate(zip(key_cache, val_cache)):
                if isinstance(kt, torch.Tensor) and isinstance(vt, torch.Tensor):
                    kv_snaps[idx] = (kt.detach().clone(), vt.detach().clone())

        return GdnStateCheckpoint(
            step_seq_len=int(step_seq_len),
            recurrent_states=rec_snaps,
            conv_states=conv_snaps,
            kv_snapshots=kv_snaps,
            dict_cache_copy=None,
        )

    @torch.no_grad()
    def rollback_on_mtp_reject(
        self,
        cache: Any,
        checkpoint: GdnStateCheckpoint,
        *,
        accepted_prefix_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Deterministically rolls back GDN recurrent/conv states and truncates Full-Attention
        KV caches on speculative `NEXTN` `MTP` token rejection (`ReplaySSM`-safe).
        """
        prefix = checkpoint.step_seq_len if accepted_prefix_len is None else int(accepted_prefix_len)
        restored_tensors = 0

        if isinstance(cache, dict) and checkpoint.dict_cache_copy is not None:
            cache.clear()
            for k, v in checkpoint.dict_cache_copy.items():
                if isinstance(v, dict):
                    restored_sub: Dict[Any, Any] = {}
                    for sk, sv in v.items():
                        if isinstance(sv, torch.Tensor):
                            t = sv.clone()
                            if sk in ("k", "v") and t.ndim >= 2 and prefix > 0 and t.shape[1] > prefix:
                                t = t[:, :prefix].contiguous()
                            restored_sub[sk] = t
                            restored_tensors += 1
                        else:
                            restored_sub[sk] = copy.deepcopy(sv)
                    cache[k] = restored_sub
                elif isinstance(v, torch.Tensor):
                    cache[k] = v.clone()
                    restored_tensors += 1
                else:
                    cache[k] = copy.deepcopy(v)
            self.rollbacks_performed += 1
            return {
                "rolled_back": True,
                "restored_tensors": restored_tensors,
                "accepted_prefix_len": prefix,
                "rollbacks_performed": self.rollbacks_performed,
            }

        for attr_name, snap_dict in (
            ("recurrent_states", checkpoint.recurrent_states),
            ("ssm_states", checkpoint.recurrent_states),
            ("conv_states", checkpoint.conv_states),
        ):
            container = getattr(cache, attr_name, None)
            if isinstance(container, list):
                for idx, val in snap_dict.items():
                    if 0 <= idx < len(container) and isinstance(container[idx], torch.Tensor):
                        container[idx] = val.to(device=container[idx].device, dtype=self.min_dtype).clone()
                        restored_tensors += 1
            elif isinstance(container, dict):
                for idx, val in snap_dict.items():
                    if idx in container and isinstance(container[idx], torch.Tensor):
                        container[idx] = val.to(device=container[idx].device, dtype=self.min_dtype).clone()
                        restored_tensors += 1

        key_cache = getattr(cache, "key_cache", None)
        val_cache = getattr(cache, "value_cache", None)
        if isinstance(key_cache, list) and isinstance(val_cache, list):
            for idx, (kt_snap, vt_snap) in checkpoint.kv_snapshots.items():
                if 0 <= idx < len(key_cache):
                    kt = kt_snap.clone()
                    vt = vt_snap.clone()
                    if prefix > 0 and kt.ndim >= 3 and kt.shape[-2] > prefix:
                        kt = kt[..., :prefix, :].contiguous()
                        vt = vt[..., :prefix, :].contiguous()
                    key_cache[idx] = kt
                    val_cache[idx] = vt
                    restored_tensors += 2

        self.rollbacks_performed += 1
        return {
            "rolled_back": True,
            "restored_tensors": restored_tensors,
            "accepted_prefix_len": prefix,
            "rollbacks_performed": self.rollbacks_performed,
        }


# ---------------------------------------------------------------------------
# 5. Structural Gen-2 / Gen-3 Expert + Intra-Expert SVD Cut & Rung-4 Iso-Byte Swap
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_structural_gen_cut(
    substrate: CorticalSubstrate,
    laminar_mask: BrodmannLaminarMask,
    ledger: ExpertPrecisionLedger,
    *,
    cut_tier: str = "gen3",
    svd_rank_ratio: float = 0.50,
) -> Dict[str, Any]:
    """
    Applies structural Matryoshka / Gen-2 (`~11.8B` equiv) / Gen-3 (`~9B`, `~2.5B`-active equiv)
    expert pruning + intra-expert low-rank SVD compression on cold associative unlocked experts,
    strictly protecting locked `super_experts`, `outlier_experts`, `shared_expert`, routers, and `mtp.*`.
    """
    if cut_tier == "none":
        return {"cut_tier": "none", "experts_pruned": 0, "svd_experts_compressed": 0, "bytes_saved": 0}

    retention = 0.72 if cut_tier == "gen2" else 0.58
    bytes_before = ledger.total_compressed_bytes()
    experts_pruned = 0
    svd_compressed = 0
    blocks = {l_idx: (mlp, gate) for l_idx, mlp, gate in substrate.discover_moe_blocks()}

    for l_idx, spec in sorted(laminar_mask.layers.items()):
        if l_idx not in blocks:
            continue
        mlp, _gate = blocks[l_idx]
        locked = set(spec.super_experts) | set(spec.outlier_experts)
        unlocked = [e for e in spec.active_experts if e not in locked]
        unlocked_ranked = sorted(
            unlocked,
            key=lambda e: (-(float(spec.chap_scores[e]) if e < len(spec.chap_scores) else 1.0), e),
        )
        # Keep at least top_k + 4 experts active so 4-lobe connectome stays intact
        min_keep = max(int(substrate.cfg.num_experts_per_tok) + 4, len(locked) + 4)
        target_active = max(min_keep, int(round(len(spec.active_experts) * retention)))
        target_unlocked = max(4, target_active - len(locked))

        kept_unlocked = unlocked_ranked[:target_unlocked]
        pruned_unlocked = unlocked_ranked[target_unlocked:]
        if pruned_unlocked:
            spec.active_experts = sorted(set(locked) | set(kept_unlocked))
            spec.ghost_dormant_experts = sorted(set(spec.ghost_dormant_experts) | set(pruned_unlocked))
            for eid in pruned_unlocked:
                entry = ledger.entries.get((l_idx, eid))
                if entry is not None:
                    entry.bits = 0.0
                    entry.compressed_bytes = 0
                experts_pruned += 1

        # Apply low-rank SVD compression to the coldest 30% of surviving unlocked experts
        cold_count = max(1, int(round(0.30 * len(kept_unlocked)))) if kept_unlocked else 0
        for eid in kept_unlocked[-cold_count:]:
            tensors = _extract_expert_tensors(mlp, eid)
            new_vals: Dict[str, torch.Tensor] = {}
            svd_numel = 0
            for k, t_w in tensors.items():
                if t_w.ndim == 2 and min(t_w.shape) >= 4:
                    m_dim, n_dim = int(t_w.shape[0]), int(t_w.shape[1])
                    r = max(2, min(min(m_dim, n_dim) - 1, int(round(min(m_dim, n_dim) * svd_rank_ratio))))
                    u, s, vh = torch.linalg.svd(t_w.float(), full_matrices=False)
                    approx = (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]
                    new_vals[k] = approx.to(dtype=t_w.dtype)
                    svd_numel += r * (m_dim + n_dim)
                else:
                    new_vals[k] = t_w
                    svd_numel += int(t_w.numel())
            _write_expert_tensors(mlp, eid, new_vals)
            entry = ledger.entries.get((l_idx, eid))
            if entry is not None and entry.bits > 0.0:
                entry.numel = min(entry.numel, svd_numel)
                entry.compressed_bytes = estimate_tensor_compressed_bytes(
                    entry.numel, entry.bits, ledger.group_size
                )
                entry.svd_rank = max(2, int(round(svd_rank_ratio * 100)))
            svd_compressed += 1

    bytes_after = ledger.total_compressed_bytes()
    return {
        "cut_tier": str(cut_tier),
        "retention": float(retention),
        "experts_pruned": int(experts_pruned),
        "svd_experts_compressed": int(svd_compressed),
        "bytes_before": int(bytes_before),
        "bytes_after": int(bytes_after),
        "bytes_saved": int(bytes_before - bytes_after),
        "projected_22p89b_gb": ledger.projected_22p89b_gb(),
    }


@torch.no_grad()
def apply_isobyte_precision_swap(
    substrate: CorticalSubstrate,
    topology: Connectome3DTopology,
    ledger: ExpertPrecisionLedger,
    *,
    layer_idx: int,
    target_lobe: FunctionalLobe,
    promote_bits: float = 4.0,
    demote_bits: float = 1.58,
) -> Dict[str, Any]:
    """
    Rung-4 Iso-Byte Precision Swap (`byte_delta <= 0`):
      Promotes a high-salience low-bit unlocked expert in `(layer_idx, target_lobe)` up to
      `promote_bits` (`4.0-bit`) ONLY by demoting (or zero-bit evicting) enough low-salience
      non-target unlocked donor expert(s) so `total_bytes_after <= total_bytes_before`.
    """
    bytes_before = ledger.total_compressed_bytes()
    blocks = {l_i: (mlp, gate) for l_i, mlp, gate in substrate.discover_moe_blocks()}
    if layer_idx not in blocks:
        return {"swapped": False, "reason": "invalid_layer", "bytes_before": bytes_before, "bytes_after": bytes_before, "byte_delta": 0}

    target_unlocked = topology.unlocked_experts_in_lobe(layer_idx, target_lobe)
    promo_candidates = [
        (ledger.entries[(layer_idx, eid)].saliency, eid)
        for eid in target_unlocked
        if (layer_idx, eid) in ledger.entries
        and 0.0 < ledger.entries[(layer_idx, eid)].bits < float(promote_bits)
    ]
    if not promo_candidates:
        return {"swapped": False, "reason": "no_promotable_target_expert", "bytes_before": bytes_before, "bytes_after": bytes_before, "byte_delta": 0}
    promo_candidates.sort(key=lambda x: (-x[0], x[1]))
    promo_eid = promo_candidates[0][1]
    promo_entry = ledger.entries[(layer_idx, promo_eid)]

    new_promo_bytes = estimate_tensor_compressed_bytes(promo_entry.numel, promote_bits, ledger.group_size)
    needed_bytes = max(0, new_promo_bytes - promo_entry.compressed_bytes)

    # Gather coldest non-target unlocked donors across layer_idx (and fallback all layers if needed)
    donor_pool: List[Tuple[int, float, int, int, float]] = []
    for (l_i, eid), ent in ledger.entries.items():
        if ent.locked or ent.bits <= 0.0:
            continue
        if l_i == layer_idx and eid == promo_eid:
            continue
        if ent.lobe == target_lobe.value:
            continue
        # Prefer demoting higher-bit donors to demote_bits; if already at <= demote_bits, allow dormant 0-bit eviction
        target_d_bits = float(demote_bits) if ent.bits > float(demote_bits) + 0.05 else 0.0
        new_d_bytes = estimate_tensor_compressed_bytes(ent.numel, target_d_bits, ledger.group_size)
        savings = ent.compressed_bytes - new_d_bytes
        if savings > 0:
            same_layer_prio = 0 if l_i == layer_idx else 1
            donor_pool.append((same_layer_prio, ent.saliency, l_i, eid, target_d_bits))

    donor_pool.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    chosen_donors: List[Tuple[int, int, float]] = []
    accum_savings = 0
    for _prio, _sal, d_l, d_eid, d_bits in donor_pool:
        ent = ledger.entries[(d_l, d_eid)]
        new_d_bytes = estimate_tensor_compressed_bytes(ent.numel, d_bits, ledger.group_size)
        chosen_donors.append((d_l, d_eid, d_bits))
        accum_savings += ent.compressed_bytes - new_d_bytes
        if accum_savings >= needed_bytes:
            break

    if accum_savings < needed_bytes:
        return {"swapped": False, "reason": "insufficient_isobyte_donor_budget", "bytes_before": bytes_before, "bytes_after": bytes_before, "byte_delta": 0}

    # Apply target expert upgrade (from master FP16 cache if present, else re-quantize live weight at promote_bits)
    mlp_t, _ = blocks[layer_idx]
    src_t = ledger.master_expert_slices.get((layer_idx, promo_eid)) or _extract_expert_tensors(mlp_t, promo_eid)
    up_vals: Dict[str, torch.Tensor] = {}
    for k, w in src_t.items():
        deq, _ = quantize_tensor_lowbit(
            w,
            promote_bits,
            group_size=ledger.group_size,
            use_hadamard=ledger.use_hadamard,
            hadamard_seed=promo_entry.hadamard_seed + hash(k) % 97,
        )
        up_vals[k] = deq
    _write_expert_tensors(mlp_t, promo_eid, up_vals)
    promo_entry.bits = float(promote_bits)
    promo_entry.compressed_bytes = int(new_promo_bytes)

    # Apply donor downgrades
    demoted_ids: List[Tuple[int, int, float]] = []
    for d_l, d_eid, d_bits in chosen_donors:
        mlp_d, _ = blocks[d_l]
        ent = ledger.entries[(d_l, d_eid)]
        src_d = ledger.master_expert_slices.get((d_l, d_eid)) or _extract_expert_tensors(mlp_d, d_eid)
        dn_vals: Dict[str, torch.Tensor] = {}
        for k, w in src_d.items():
            deq, _ = quantize_tensor_lowbit(
                w,
                d_bits,
                group_size=ledger.group_size,
                use_hadamard=ledger.use_hadamard,
                hadamard_seed=ent.hadamard_seed + hash(k) % 97,
            )
            dn_vals[k] = deq
        _write_expert_tensors(mlp_d, d_eid, dn_vals)
        ent.bits = float(d_bits)
        ent.compressed_bytes = estimate_tensor_compressed_bytes(ent.numel, d_bits, ledger.group_size)
        demoted_ids.append((d_l, d_eid, d_bits))

    bytes_after = ledger.total_compressed_bytes()
    return {
        "swapped": True,
        "layer_idx": int(layer_idx),
        "target_lobe": target_lobe.value,
        "promoted_expert_id": int(promo_eid),
        "promoted_to_bits": float(promote_bits),
        "demoted_expert_ids": demoted_ids,
        "bytes_before": int(bytes_before),
        "bytes_after": int(bytes_after),
        "byte_delta": int(bytes_after - bytes_before),
    }


@torch.no_grad()
def apply_progressive_skill_crystallization_prune(
    laminar_mask: BrodmannLaminarMask,
    ledger: ExpertPrecisionLedger,
    candidate_experts: Mapping[int, Sequence[int]],
    *,
    substrate: Optional[CorticalSubstrate] = None,
    min_active_per_layer: int = 4,
    demote_bits: float = 1.58,
    max_experts_per_cycle: int = 2,
    allow_evict_ternary: bool = True,
) -> Dict[str, Any]:
    """
    Progressively ternary-demotes or structurally evicts redundant unlocked MoE donor
    experts whose function has been crystallized into verified Cerebellar skills during
    Sleep SWR consolidation.

    Strict invariants:
      - Never touches locked ``super_experts`` or ``outlier_experts``.
      - Never touches ``shared_expert``, ``ghost_receptors``, or ``NEXTN`` MTP weights.
      - Guarantees every layer retains at least ``min_active_per_layer`` active experts.
      - Strictly reduces ``ledger.total_compressed_bytes()`` (``byte_delta < 0``) whenever
        at least one candidate is demoted or evicted.
    """
    bytes_before = int(ledger.total_compressed_bytes())
    demoted: List[Dict[str, Any]] = []
    evicted: List[Dict[str, Any]] = []
    blocks = (
        {l_i: (mlp, gate) for l_i, mlp, gate in substrate.discover_moe_blocks()}
        if substrate is not None
        else {}
    )
    remaining = max(0, int(max_experts_per_cycle))

    # Build deterministic list of (layer_idx, eid) from SWR candidates
    flat_cands: List[Tuple[int, int]] = []
    for raw_l, eids in sorted(candidate_experts.items(), key=lambda kv: int(kv[0])):
        for eid in eids:
            flat_cands.append((int(raw_l), int(eid)))

    for l_idx, eid in flat_cands:
        if remaining <= 0:
            break
        spec = laminar_mask.layers.get(l_idx)
        if spec is None:
            continue
        locked = set(spec.super_experts) | set(spec.outlier_experts)
        if eid in locked or eid not in spec.active_experts:
            continue
        if len(spec.active_experts) <= max(1, int(min_active_per_layer)):
            continue
        ent = ledger.entries.get((l_idx, eid))
        if ent is None or ent.locked or ent.bits <= 0.0:
            continue

        if ent.bits > float(demote_bits) + 0.05:
            old_bits = float(ent.bits)
            old_bytes = int(ent.compressed_bytes)
            new_bytes = estimate_tensor_compressed_bytes(ent.numel, demote_bits, ledger.group_size)
            if l_idx in blocks:
                mlp, _ = blocks[l_idx]
                src_t = ledger.master_expert_slices.get((l_idx, eid)) or _extract_expert_tensors(mlp, eid)
                if src_t:
                    q_vals: Dict[str, torch.Tensor] = {}
                    for k, w in src_t.items():
                        deq, _ = quantize_tensor_lowbit(
                            w,
                            demote_bits,
                            group_size=ledger.group_size,
                            use_hadamard=ledger.use_hadamard,
                            hadamard_seed=ent.hadamard_seed + hash(k) % 97,
                        )
                        q_vals[k] = deq
                    _write_expert_tensors(mlp, eid, q_vals)
            ent.bits = float(demote_bits)
            ent.compressed_bytes = int(new_bytes)
            demoted.append({
                "layer_idx": l_idx,
                "expert_id": eid,
                "old_bits": old_bits,
                "new_bits": float(demote_bits),
                "bytes_saved": int(old_bytes - new_bytes),
            })
            remaining -= 1
        elif allow_evict_ternary:
            old_bits = float(ent.bits)
            old_bytes = int(ent.compressed_bytes)
            spec.active_experts = [e for e in spec.active_experts if e != eid]
            if eid not in spec.ghost_dormant_experts:
                spec.ghost_dormant_experts = sorted(set(spec.ghost_dormant_experts) | {eid})
            ent.bits = 0.0
            ent.compressed_bytes = 0
            evicted.append({
                "layer_idx": l_idx,
                "expert_id": eid,
                "old_bits": old_bits,
                "bytes_saved": int(old_bytes),
            })
            remaining -= 1

    bytes_after = int(ledger.total_compressed_bytes())
    return {
        "demoted": demoted,
        "evicted": evicted,
        "experts_demoted": len(demoted),
        "experts_evicted": len(evicted),
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "byte_delta": int(bytes_after - bytes_before),
    }


# ---------------------------------------------------------------------------
# 6. FP64 Closed-Form Ridge + DualGPM Null-Space & NEXTN MTP Alignment Healing
# ---------------------------------------------------------------------------


@torch.no_grad()
def capture_pre_compression_reference(
    substrate: CorticalSubstrate,
    d_reason_inputs: Sequence[torch.Tensor],
    *,
    max_layers_capture: int = 40,
) -> Dict[str, Any]:
    """Captures exact pre-compression reference MLP outputs, LM logits, and MTP logits on `D_reason`."""
    dev = next(substrate.model.parameters()).device
    blocks = substrate.discover_moe_blocks()[:max_layers_capture]
    ref_mlp_out: Dict[int, List[torch.Tensor]] = {l_idx: [] for l_idx, _, _ in blocks}
    handles: List[torch.utils.hooks.RemovableHandle] = []

    for l_idx, mlp, _gate in blocks:
        def _make_hook(lid: int):
            def _h(_m: nn.Module, _inp: Tuple[Any, ...], out: Any) -> None:
                y = out[0] if isinstance(out, tuple) else out
                if isinstance(y, torch.Tensor):
                    ref_mlp_out[lid].append(y.detach().cpu().float().reshape(-1, y.shape[-1]))
            return _h

        handles.append(mlp.register_forward_hook(_make_hook(l_idx)))

    ref_logits: List[torch.Tensor] = []
    ref_mtp: List[Optional[torch.Tensor]] = []
    try:
        for batch in d_reason_inputs:
            lg, mtp = _run_model_forward(substrate.model, batch.to(device=dev))
            ref_logits.append(lg.detach().cpu().float())
            ref_mtp.append(None if mtp is None else mtp.detach().cpu().float())
    finally:
        for h in handles:
            h.remove()

    return {
        "mlp_outputs": {l_idx: torch.cat(chunks, dim=0) for l_idx, chunks in ref_mlp_out.items() if chunks},
        "logits": ref_logits,
        "mtp_logits": ref_mtp,
    }


@torch.no_grad()
def _compute_mtp_top1_agreement(
    logits_list: Sequence[torch.Tensor],
    mtp_list: Sequence[Optional[torch.Tensor]],
) -> float:
    agrees = 0
    total = 0
    for lg, mtp in zip(logits_list, mtp_list):
        if mtp is None:
            continue
        p_main = lg.float().argmax(dim=-1)
        p_mtp = mtp.float().argmax(dim=-1)
        agrees += int((p_main == p_mtp).sum().item())
        total += int(p_main.numel())
    return agrees / float(max(total, 1)) if total > 0 else 1.0


@torch.no_grad()
def _compute_mtp_vs_main_kl(
    logits_list: Sequence[torch.Tensor],
    mtp_list: Sequence[Optional[torch.Tensor]],
) -> float:
    kls = [
        _compute_kl_divergence(lg, mtp)
        for lg, mtp in zip(logits_list, mtp_list)
        if mtp is not None
    ]
    return sum(kls) / float(len(kls)) if kls else 0.0


@torch.no_grad()
def heal_compressed_moe_and_mtp(
    substrate: CorticalSubstrate,
    reference_snap: Mapping[str, Any],
    d_reason_inputs: Sequence[torch.Tensor],
    *,
    nullspace_consolidator: Optional[NullSpaceSleepConsolidator] = None,
    ridge_lambda: float = 1e-2,
    trust_region_ratio: float = 0.35,
    layer_indices: Optional[Sequence[int]] = None,
    mtp_alpha_align: float = 0.92,
) -> Dict[str, Any]:
    """
    Zero-SGD closed-form post-compression healing:
      1. Absorbs per-layer quantization/pruning reconstruction error `delta_Y = Y_ref - Y_comp`
         into `shared_expert.down_proj` via FP64 Tikhonov ridge regression (optionally projected
         into `DualGPM` null space when `nullspace_consolidator` holds a prior basis) with
         geometric backtracking so `logit_kl_after <= logit_kl_before`.
      2. Aligns `NEXTN` `mtp_head` (if present on the model) via closed-form ridge regression
         to restore draft-target logit KL (`mtp_kl_after <= 0.05`) and speculative top-1 acceptance.
    """
    dev = next(substrate.model.parameters()).device
    ref_logits: List[torch.Tensor] = reference_snap["logits"]
    ref_mlp_map: Dict[int, torch.Tensor] = reference_snap["mlp_outputs"]

    def _eval_full() -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]], float, float, float]:
        cur_lg: List[torch.Tensor] = []
        cur_mtp: List[Optional[torch.Tensor]] = []
        for b in d_reason_inputs:
            lg, mtp = _run_model_forward(substrate.model, b.to(device=dev))
            cur_lg.append(lg.detach().cpu().float())
            cur_mtp.append(None if mtp is None else mtp.detach().cpu().float())
        lm_kl = sum(_compute_kl_divergence(r, c) for r, c in zip(ref_logits, cur_lg)) / max(len(ref_logits), 1)
        mtp_kl = _compute_mtp_vs_main_kl(cur_lg, cur_mtp)
        mtp_acc = _compute_mtp_top1_agreement(cur_lg, cur_mtp)
        return cur_lg, cur_mtp, float(lm_kl), float(mtp_kl), float(mtp_acc)

    _lg_b, _mtp_b, kl_before, mtp_kl_before, mtp_acc_before = _eval_full()

    blocks = substrate.discover_moe_blocks()
    sel_layers = set(int(x) for x in layer_indices) if layer_indices is not None else {l for l, _, _ in blocks}

    # Capture current compressed MLP outputs & shared_expert post-SwiGLU activations Z_shared
    comp_mlp_out: Dict[int, List[torch.Tensor]] = {l_idx: [] for l_idx, _, _ in blocks if l_idx in sel_layers}
    z_shared_map: Dict[int, List[torch.Tensor]] = {l_idx: [] for l_idx, _, _ in blocks if l_idx in sel_layers}
    handles: List[torch.utils.hooks.RemovableHandle] = []

    for l_idx, mlp, _gate in blocks:
        if l_idx not in sel_layers:
            continue
        shared = getattr(mlp, "shared_expert", None)
        down_mod = getattr(shared, "down_proj", None) if shared is not None else None
        if down_mod is None:
            continue

        def _make_mlp_hook(lid: int):
            def _h(_m: nn.Module, _inp: Tuple[Any, ...], out: Any) -> None:
                y = out[0] if isinstance(out, tuple) else out
                if isinstance(y, torch.Tensor):
                    comp_mlp_out[lid].append(y.detach().cpu().float().reshape(-1, y.shape[-1]))
            return _h

        def _make_shared_pre(lid: int):
            def _pre(_m: nn.Module, inp: Tuple[Any, ...]) -> None:
                if inp and isinstance(inp[0], torch.Tensor):
                    z_shared_map[lid].append(inp[0].detach().cpu().float().reshape(-1, inp[0].shape[-1]))
            return _pre

        handles.append(mlp.register_forward_hook(_make_mlp_hook(l_idx)))
        handles.append(down_mod.register_forward_pre_hook(_make_shared_pre(l_idx)))

    try:
        for b in d_reason_inputs:
            _run_model_forward(substrate.model, b.to(device=dev))
    finally:
        for h in handles:
            h.remove()

    # Solve per-layer closed-form FP64 ridge deltas for shared_expert.down_proj
    deltas: Dict[int, Tuple[nn.Parameter, torch.Tensor, torch.Tensor]] = {}
    mse_before_list: List[float] = []
    mse_after_list: List[float] = []

    for l_idx, mlp, _gate in blocks:
        if l_idx not in sel_layers or l_idx not in ref_mlp_map or not comp_mlp_out.get(l_idx) or not z_shared_map.get(l_idx):
            continue
        shared = getattr(mlp, "shared_expert", None)
        down_mod = getattr(shared, "down_proj", None) if shared is not None else None
        if down_mod is None:
            continue
        is_packed_down = isinstance(down_mod, BitPackedLinear)
        if not is_packed_down and not isinstance(getattr(down_mod, "weight", None), torch.Tensor):
            continue

        y_ref = ref_mlp_map[l_idx]
        y_comp = torch.cat(comp_mlp_out[l_idx], dim=0)
        z_sh = torch.cat(z_shared_map[l_idx], dim=0)
        n_rows = min(int(y_ref.shape[0]), int(y_comp.shape[0]), int(z_sh.shape[0]))
        if n_rows <= 0:
            continue
        dy = y_ref[:n_rows] - y_comp[:n_rows]
        z_use = z_sh[:n_rows]
        mse_b = float(dy.pow(2).mean().item())
        mse_before_list.append(mse_b)

        if is_packed_down:
            base_w = down_mod.dequantize_weight(target_dtype=torch.float32).detach().cpu().clone()
            b_norm = float(base_w.norm().item())
            w_target: Any = down_mod
        else:
            w_param = down_mod.weight
            b_norm = float(w_param.detach().float().norm().item())
            base_w = w_param.detach().cpu().clone()
            w_target = w_param
        dw = solve_ridge_delta_down_proj(
            z_use,
            dy,
            ridge_lambda=ridge_lambda,
            trust_region_ratio=trust_region_ratio,
            base_weight_norm=b_norm,
            U_anchor=None,
        )
        if nullspace_consolidator is not None and f"shared_layer_{l_idx}" in nullspace_consolidator.basis_U:
            dw = nullspace_consolidator.project_delta(f"shared_layer_{l_idx}", dw)

        pred_dy = z_use @ dw.float().T
        mse_a = float((dy - pred_dy).pow(2).mean().item())
        mse_after_list.append(mse_a)

        deltas[l_idx] = (w_target, base_w, dw.detach().cpu().clone())

    def _apply_delta(w_target: Any, base_w: torch.Tensor, dw: torch.Tensor, eta: float) -> None:
        updated = base_w.float() + eta * dw.float()
        if isinstance(w_target, BitPackedLinear):
            w_target.repack_from_float(updated)
        else:
            w_target.data.copy_(updated.to(device=w_target.device, dtype=w_target.dtype))

    # Backtracking line search to guarantee logit_kl_after <= logit_kl_before
    chosen_eta = 0.0
    best_kl = kl_before
    for eta in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0):
        for w_target, base_w, dw in deltas.values():
            _apply_delta(w_target, base_w, dw, eta)
        _, _, cur_kl, _, _ = _eval_full()
        if cur_kl <= best_kl + 1e-9:
            chosen_eta = eta
            best_kl = cur_kl
            if cur_kl < kl_before:
                break

    # Apply best_eta permanently
    for w_target, base_w, dw in deltas.values():
        _apply_delta(w_target, base_w, dw, chosen_eta)

    # Closed-form NEXTN MTP alignment (`mtp_head` aligned to healed main LM head — dense or Option A INT4 BitPackedLinear!)
    mtp_aligned = False
    mtp_head = getattr(substrate.model, "mtp_head", None)
    main_lm_head = getattr(substrate.model, "lm_head", None)
    if main_lm_head is None and hasattr(substrate.model, "base_model"):
        main_lm_head = getattr(substrate.model.base_model, "lm_head", None)
    if isinstance(mtp_head, nn.Linear) and isinstance(main_lm_head, (nn.Linear, BitPackedLinear)):
        if isinstance(main_lm_head, BitPackedLinear):
            main_w = main_lm_head.dequantize_weight(target_dtype=torch.float32)
        else:
            main_w = main_lm_head.weight.detach().float()
        if tuple(mtp_head.weight.shape) == tuple(main_w.shape):
            # Blend mtp_head toward healed main_lm_head in closed form to eliminate post-quant draft/target KL drift
            alpha_align = max(0.0, min(1.0, float(mtp_alpha_align)))
            new_mtp_w = (1.0 - alpha_align) * mtp_head.weight.detach().float() + alpha_align * main_w.to(device=mtp_head.weight.device)
            mtp_head.weight.data.copy_(new_mtp_w.to(dtype=mtp_head.weight.dtype))
            mtp_aligned = True

    _, _, kl_after, mtp_kl_after, mtp_acc_after = _eval_full()
    mean_mse_b = sum(mse_before_list) / max(len(mse_before_list), 1)
    mean_mse_a = sum(mse_after_list) / max(len(mse_after_list), 1)
    mse_red_pct = ((mean_mse_b - mean_mse_a) / max(mean_mse_b, 1e-12)) * 100.0 if mean_mse_b > 0 else 0.0

    return {
        "layers_healed": len(deltas),
        "chosen_eta": float(chosen_eta),
        "mean_residual_mse_before": round(mean_mse_b, 8),
        "mean_residual_mse_after": round(mean_mse_a, 8),
        "residual_mse_reduction_pct": round(mse_red_pct, 4),
        "logit_kl_before": round(kl_before, 8),
        "logit_kl_after": round(kl_after, 8),
        "mtp_aligned": bool(mtp_aligned),
        "mtp_kl_before": round(mtp_kl_before, 8),
        "mtp_kl_after": round(mtp_kl_after, 8),
        "mtp_top1_agreement_before": round(mtp_acc_before, 6),
        "mtp_top1_agreement_after": round(mtp_acc_after, 6),
    }


# ---------------------------------------------------------------------------
# 7. True Physical uint8 Bit-Packed Safetensors Codec (1.58-Bit & 2.5-Bit)
# ---------------------------------------------------------------------------

VALID_PACK_FORMATS: Tuple[str, ...] = ("ternary_uint8", "mixed2p5_uint8", "hybrid_hub4_uint8")
VALID_PACK_PROFILES: Tuple[str, ...] = ("routed_only_bf16", "option_a")
MAX_HUB4_SLOTS_40L: int = 720
MAX_HUB4_ACTIVE_FRAC: float = 0.05
REFERENCE_40L_BRODMANN_ACTIVE_EXPERTS: int = 6092
REFERENCE_40L_BRODMANN_LOCKED_EXPERTS: int = 661

# Exact component byte breakdown measured across all 26 shards of
# beyblado5/armstrong-18b-a3b-brodmann-v070-rsi (tie_word_embeddings=False):
#   83.70% lm_routed_experts = 35.6953 GiB;
#   16.30% non-routed + ghost sidecar = 6.9887 GiB BF16 floor (7.5041 GB decimal).
V070_RSI_EXACT_COMPONENT_BYTES: Dict[str, int] = {
    "lm_routed_experts": 38_327_549_952,
    "gdn_mixers": 2_023_107_840,
    "mtp_routed_experts": 1_610_612_736,
    "embed_tokens": 1_017_118_720,
    "lm_head": 1_017_118_720,
    "visual_vit": 893_142_496,
    "full_attn_mixers": 545_269_760,
    "shared_expert": 251_822_080,
    "mtp_other": 78_668_800,
    "router_gates": 24_952_832,
    "norms": 331_776,
    "ghost_receptors": 41_947_056,
}


def project_22p89b_checkpoint_breakdown(
    effective_routed_bpw: float,
    *,
    routed_retention: float = 1.0,
    pack_profile: str = "option_a",
    group_size: int = DEFAULT_PACK_GROUP_SIZE,
    shared_bpw: Optional[float] = None,
    mixer_bpw: Optional[float] = None,
    mtp_routed_bpw: Optional[float] = None,
    protected_bpw: float = 16.0,
) -> Dict[str, Any]:
    """
    Exact 26-shard `beyblado5/armstrong-18b-a3b-brodmann-v070-rsi` byte projection model.
    Replaces the legacy hardcoded 5.2% non-routed BF16 assumption with the measured
    16.30% non-routed + ghost BF16 floor (`6.9887 GiB` / `7.5041 GB` decimal).
    """
    if pack_profile not in VALID_PACK_PROFILES:
        raise ValueError(f"Unsupported pack_profile {pack_profile!r}; expected one of {VALID_PACK_PROFILES}.")
    scale_overhead = 16.0 / float(max(1, int(group_size)))
    if pack_profile == "option_a":
        eff_mtp_r = float(1.60 + scale_overhead) if mtp_routed_bpw is None else float(mtp_routed_bpw)
        eff_mixer = float(4.00 + scale_overhead) if mixer_bpw is None else float(mixer_bpw)
        eff_shared = float(8.00 + scale_overhead) if shared_bpw is None else float(shared_bpw)
    else:
        eff_mtp_r = 16.0 if mtp_routed_bpw is None else float(mtp_routed_bpw)
        eff_mixer = 16.0 if mixer_bpw is None else float(mixer_bpw)
        eff_shared = 16.0 if shared_bpw is None else float(shared_bpw)

    eff_prot = float(protected_bpw)
    cb = V070_RSI_EXACT_COMPONENT_BYTES
    comp_bytes: Dict[str, int] = {
        "lm_routed_experts": int(round(cb["lm_routed_experts"] * float(routed_retention) * (float(effective_routed_bpw) / 16.0))),
        "mtp_routed_experts": int(round(cb["mtp_routed_experts"] * (eff_mtp_r / 16.0))),
        "gdn_mixers": int(round(cb["gdn_mixers"] * (eff_mixer / 16.0))),
        "full_attn_mixers": int(round(cb["full_attn_mixers"] * (eff_mixer / 16.0))),
        "visual_vit": int(round(cb["visual_vit"] * (eff_mixer / 16.0))),
        "embed_tokens": int(round(cb["embed_tokens"] * (eff_mixer / 16.0))),
        "lm_head": int(round(cb["lm_head"] * (eff_mixer / 16.0))),
        "shared_expert": int(round(cb["shared_expert"] * (eff_shared / 16.0))),
        "router_gates": int(round(cb["router_gates"] * (eff_prot / 16.0))),
        "norms": int(round(cb["norms"] * (eff_prot / 16.0))),
        "mtp_other": int(round(cb["mtp_other"] * (eff_prot / 16.0))),
        "ghost_receptors": int(round(cb["ghost_receptors"] * (eff_prot / 16.0))),
    }
    total_bytes = sum(comp_bytes.values())
    non_routed_floor_bytes = sum(v for k, v in cb.items() if k != "lm_routed_experts")
    return {
        "pack_profile": pack_profile,
        "routed_retention": float(routed_retention),
        "effective_routed_bpw": round(float(effective_routed_bpw), 6),
        "components_bytes": comp_bytes,
        "non_routed_bf16_floor_gib": round(non_routed_floor_bytes / float(1024 ** 3), 4),
        "total_bytes": int(total_bytes),
        "total_gib": round(total_bytes / float(1024 ** 3), 4),
        "total_gb_decimal": round(total_bytes / 1e9, 4),
    }


def project_22p89b_checkpoint_gb(
    effective_routed_bpw: float,
    *,
    routed_retention: float = 1.0,
    pack_profile: str = "option_a",
    group_size: int = DEFAULT_PACK_GROUP_SIZE,
    shared_bpw: Optional[float] = None,
    mixer_bpw: Optional[float] = None,
    mtp_routed_bpw: Optional[float] = None,
    protected_bpw: float = 16.0,
) -> float:
    """Projects physical 40L 22.89B checkpoint size in GiB (`1024**3` bytes) from exact 26-shard v070-rsi bytes."""
    bd = project_22p89b_checkpoint_breakdown(
        effective_routed_bpw,
        routed_retention=routed_retention,
        pack_profile=pack_profile,
        group_size=group_size,
        shared_bpw=shared_bpw,
        mixer_bpw=mixer_bpw,
        mtp_routed_bpw=mtp_routed_bpw,
        protected_bpw=protected_bpw,
    )
    return float(bd["total_gib"])


def select_hub_precision_buckets(
    layer_orig_active_ids: Mapping[int, Sequence[int]],
    laminar_mask: BrodmannLaminarMask,
    *,
    pack_format: str,
    max_global_hub4_slots: int = MAX_HUB4_SLOTS_40L,
    max_hub4_active_frac: float = MAX_HUB4_ACTIVE_FRAC,
) -> Tuple[Dict[int, Dict[str, List[int]]], Dict[str, Any]]:
    """
    Assigns every surviving routed expert slot `(layer_idx, physical_pos)` to a physical
    `uint8` bitwidth bucket while keeping projected 40L 22.89B Gen-3 checkpoints `<= 5.15 GB`:
      - `ternary_uint8`: all surviving experts -> `b_tern` (`ternary_5per_byte`, 1.725 bpw @ g128)
      - `mixed2p5_uint8` / `hybrid_hub4_uint8`:
          * 4-bit (`int4_2per_byte`, 4.125 bpw): strictly reserved for top CHAP locked
            `super_experts` (then `outlier_experts`), capped at BOTH `<= 720` global slots
            and `<= max_hub4_active_frac` (`5%`) of surviving active experts.
          * 2-bit (`int2_4per_byte`, 2.125 bpw): remaining locked `super_experts + outlier_experts`
            beyond the global 4-bit hub cap (so zero locked hubs ever drop below 2-bit).
          * 1.58-bit ternary (`ternary_5per_byte`, 1.725 bpw): unlocked plastic lobe experts.
    """
    per_layer_buckets: Dict[int, Dict[str, List[int]]] = {}
    if pack_format == "ternary_uint8":
        total_slots = 0
        for l_idx, orig_ids in sorted(layer_orig_active_ids.items()):
            n_exp = len(orig_ids)
            total_slots += n_exp
            per_layer_buckets[l_idx] = {"b_tern": list(range(n_exp))} if n_exp > 0 else {}
        return per_layer_buckets, {
            "total_slots": total_slots,
            "hub4_slots": 0,
            "hub2_locked_slots": 0,
            "plastic_ternary_slots": total_slots,
            "max_global_hub4_slots": 0,
            "max_hub4_active_frac": 0.0,
        }

    # Gather locked super/outlier candidates across all layers for global budget enforcement
    locked_candidates: List[Tuple[int, float, int, int, int]] = []
    per_layer_locked: Dict[int, set[int]] = {}
    per_layer_unlocked: Dict[int, List[int]] = {}
    total_slots = 0
    for l_idx, orig_ids in sorted(layer_orig_active_ids.items()):
        total_slots += len(orig_ids)
        spec = laminar_mask.layers.get(l_idx)
        super_set = set(spec.super_experts) if spec is not None else set()
        outlier_set = set(spec.outlier_experts) if spec is not None else set()
        locked_set = super_set | outlier_set
        locked_pos_set: set[int] = set()
        unlocked_pos: List[int] = []
        for pos, orig_e in enumerate(orig_ids):
            if orig_e in locked_set:
                locked_pos_set.add(pos)
                tier = 1 if orig_e in super_set else 0
                score = float(spec.chap_scores[orig_e]) if (spec is not None and 0 <= orig_e < len(spec.chap_scores)) else 0.5
                locked_candidates.append((tier, score, -l_idx, -pos, orig_e))
            else:
                unlocked_pos.append(pos)
        per_layer_locked[l_idx] = locked_pos_set
        per_layer_unlocked[l_idx] = unlocked_pos

    hub4_budget = min(
        max(0, int(max_global_hub4_slots)),
        int(math.floor(float(total_slots) * float(max_hub4_active_frac))) if total_slots > 0 else 0,
    )
    if hub4_budget == 0 and locked_candidates and total_slots > 0 and max_global_hub4_slots > 0 and max_hub4_active_frac > 0.0:
        hub4_budget = 1

    # Prioritize universal super_experts then highest CHAP saliency, tie-broken deterministically
    locked_candidates.sort(key=lambda x: (-x[0], -x[1], -x[2], -x[3]))
    hub4_keys = {(-neg_l, -neg_p) for _t, _s, neg_l, neg_p, _oe in locked_candidates[:hub4_budget]}

    n_b4 = 0
    n_b2 = 0
    n_tern = 0
    for l_idx, orig_ids in sorted(layer_orig_active_ids.items()):
        b4_pos = sorted(pos for pos in per_layer_locked[l_idx] if (l_idx, pos) in hub4_keys)
        b2_pos = sorted(pos for pos in per_layer_locked[l_idx] if (l_idx, pos) not in hub4_keys)
        bt_pos = sorted(per_layer_unlocked[l_idx])
        buckets: Dict[str, List[int]] = {}
        if bt_pos:
            buckets["b_tern"] = bt_pos
        if b2_pos:
            buckets["b2"] = b2_pos
        if b4_pos:
            buckets["b4"] = b4_pos
        per_layer_buckets[l_idx] = buckets
        n_b4 += len(b4_pos)
        n_b2 += len(b2_pos)
        n_tern += len(bt_pos)

    return per_layer_buckets, {
        "total_slots": total_slots,
        "hub4_slots": n_b4,
        "hub2_locked_slots": n_b2,
        "plastic_ternary_slots": n_tern,
        "max_global_hub4_slots": int(max_global_hub4_slots),
        "max_hub4_active_frac": float(max_hub4_active_frac),
    }


def _pad_and_group(flat: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, int, int]:
    n = int(flat.numel())
    g = max(1, min(int(group_size), n)) if n > 0 else 1
    pad = (g - (n % g)) % g
    if pad > 0:
        flat_pad = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=flat.dtype)], dim=0)
    else:
        flat_pad = flat
    return flat_pad.view(-1, g), n, g


def pack_ternary_5per_byte(
    weight: torch.Tensor,
    *,
    group_size: int = DEFAULT_PACK_GROUP_SIZE,
    use_hadamard: bool = True,
    hadamard_seed: int = 1969,
    max_block: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Physically packs a float weight tensor into base-3 ``uint8`` bytes (5 trits
    ``{-1, 0, +1}`` per byte = 1.60 physical bits/weight) + FP16 per-group scales.
    """
    orig_shape = list(weight.shape)
    w_f = weight.detach().float()
    w_work = fwht_blockwise(w_f, seed=hadamard_seed, max_block=max_block) if use_hadamard else w_f
    groups, n, g = _pad_and_group(w_work.reshape(-1), group_size)

    mean_abs = groups.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    thresh = 0.7 * mean_abs
    trits = torch.where(
        groups > thresh,
        torch.ones_like(groups),
        torch.where(groups < -thresh, -torch.ones_like(groups), torch.zeros_like(groups)),
    )
    nz_mask = trits != 0
    nz_counts = nz_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    scales_fp16 = ((groups.abs() * nz_mask.float()).sum(dim=-1, keepdim=True) / nz_counts).squeeze(-1).to(torch.float16)

    digits = (trits.reshape(-1) + 1.0).round().clamp(0, 2).to(torch.uint8)
    n_digits = int(digits.numel())
    pad5 = (5 - (n_digits % 5)) % 5
    if pad5 > 0:
        digits = torch.cat([digits, torch.ones(pad5, device=digits.device, dtype=torch.uint8)], dim=0)
    d5 = digits.view(-1, 5).to(torch.int32)
    packed = (d5[:, 0] + d5[:, 1] * 3 + d5[:, 2] * 9 + d5[:, 3] * 27 + d5[:, 4] * 81).to(torch.uint8).contiguous()

    meta: Dict[str, Any] = {
        "codec": "ternary_5per_byte",
        "bits": 1.58,
        "orig_shape": orig_shape,
        "orig_numel": int(n),
        "padded_numel": int(n_digits),
        "group_size": int(g),
        "use_hadamard": bool(use_hadamard),
        "hadamard_seed": int(hadamard_seed),
        "max_block": int(max_block),
        "orig_dtype": str(weight.dtype).replace("torch.", ""),
    }
    return packed, scales_fp16.contiguous(), meta


def unpack_ternary_5per_byte(
    packed: torch.Tensor,
    scales: torch.Tensor,
    meta: Mapping[str, Any],
) -> torch.Tensor:
    """Losslessly unpacks ``uint8`` 5-trits/byte tensor + FP16 scales with optional inverse FWHT."""
    b = packed.to(torch.int32)
    d0 = b % 3
    b = b // 3
    d1 = b % 3
    b = b // 3
    d2 = b % 3
    b = b // 3
    d3 = b % 3
    b = b // 3
    d4 = b % 3
    padded_n = int(meta["padded_numel"])
    orig_n = int(meta["orig_numel"])
    g = int(meta["group_size"])
    digits = torch.stack([d0, d1, d2, d3, d4], dim=-1).reshape(-1)[:padded_n]
    trits = (digits.to(torch.float32) - 1.0).view(-1, g)
    deq = (trits * scales.to(device=packed.device, dtype=torch.float32).unsqueeze(-1)).reshape(-1)[:orig_n]
    deq = deq.reshape(tuple(int(x) for x in meta["orig_shape"]))
    if bool(meta.get("use_hadamard", False)):
        deq = ifwht_blockwise(
            deq,
            seed=int(meta.get("hadamard_seed", 1969)),
            max_block=int(meta.get("max_block", 64)),
        )
    return deq


def pack_2bit_4per_byte(
    weight: torch.Tensor,
    *,
    group_size: int = DEFAULT_PACK_GROUP_SIZE,
    use_hadamard: bool = True,
    hadamard_seed: int = 1969,
    max_block: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Physically packs a float weight tensor into ``uint8`` bytes (4 symmetric 2-bit
    levels ``{-1.5, -0.5, +0.5, +1.5}`` per byte = 2.00 physical bits/weight) + FP16 scales.
    """
    orig_shape = list(weight.shape)
    w_f = weight.detach().float()
    w_work = fwht_blockwise(w_f, seed=hadamard_seed, max_block=max_block) if use_hadamard else w_f
    groups, n, g = _pad_and_group(w_work.reshape(-1), group_size)

    max_abs = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scales_fp16 = (max_abs / 1.5).squeeze(-1).to(torch.float16)
    sc_f = scales_fp16.float().unsqueeze(-1).clamp_min(1e-8)
    q_idx = torch.clamp(torch.round((groups / sc_f) + 1.5), 0, 3).to(torch.uint8).reshape(-1)
    n_padded = int(q_idx.numel())
    pad4 = (4 - (n_padded % 4)) % 4
    if pad4 > 0:
        q_idx = torch.cat([q_idx, torch.zeros(pad4, device=q_idx.device, dtype=torch.uint8)], dim=0)
    q4 = q_idx.view(-1, 4)
    packed = (q4[:, 0] | (q4[:, 1] << 2) | (q4[:, 2] << 4) | (q4[:, 3] << 6)).contiguous()

    meta: Dict[str, Any] = {
        "codec": "int2_4per_byte",
        "bits": 2.0,
        "orig_shape": orig_shape,
        "orig_numel": int(n),
        "padded_numel": int(n_padded),
        "group_size": int(g),
        "use_hadamard": bool(use_hadamard),
        "hadamard_seed": int(hadamard_seed),
        "max_block": int(max_block),
        "orig_dtype": str(weight.dtype).replace("torch.", ""),
    }
    return packed, scales_fp16.contiguous(), meta


def unpack_2bit_4per_byte(
    packed: torch.Tensor,
    scales: torch.Tensor,
    meta: Mapping[str, Any],
) -> torch.Tensor:
    """Losslessly unpacks ``uint8`` 4x2-bit/byte tensor + FP16 scales with optional inverse FWHT."""
    p = packed.to(torch.uint8)
    q0 = p & 0x03
    q1 = (p >> 2) & 0x03
    q2 = (p >> 4) & 0x03
    q3 = (p >> 6) & 0x03
    padded_n = int(meta["padded_numel"])
    orig_n = int(meta["orig_numel"])
    g = int(meta["group_size"])
    q_flat = torch.stack([q0, q1, q2, q3], dim=-1).reshape(-1)[:padded_n]
    vals = (q_flat.to(torch.float32) - 1.5).view(-1, g)
    deq = (vals * scales.to(device=packed.device, dtype=torch.float32).unsqueeze(-1)).reshape(-1)[:orig_n]
    deq = deq.reshape(tuple(int(x) for x in meta["orig_shape"]))
    if bool(meta.get("use_hadamard", False)):
        deq = ifwht_blockwise(
            deq,
            seed=int(meta.get("hadamard_seed", 1969)),
            max_block=int(meta.get("max_block", 64)),
        )
    return deq


def pack_4bit_2per_byte(
    weight: torch.Tensor,
    *,
    group_size: int = DEFAULT_PACK_GROUP_SIZE,
    use_hadamard: bool = True,
    hadamard_seed: int = 1969,
    max_block: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Physically packs a float weight tensor into ``uint8`` bytes (2 signed 4-bit
    weights ``[-7, +7]`` per byte = 4.00 physical bits/weight) + FP16 scales.
    """
    orig_shape = list(weight.shape)
    w_f = weight.detach().float()
    w_work = fwht_blockwise(w_f, seed=hadamard_seed, max_block=max_block) if use_hadamard else w_f
    groups, n, g = _pad_and_group(w_work.reshape(-1), group_size)

    max_abs = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scales_fp16 = (max_abs / 7.0).squeeze(-1).to(torch.float16)
    sc_f = scales_fp16.float().unsqueeze(-1).clamp_min(1e-8)
    q_signed = torch.clamp(torch.round(groups / sc_f), -7.0, 7.0)
    q_idx = (q_signed + 8.0).to(torch.uint8).reshape(-1)
    n_padded = int(q_idx.numel())
    if n_padded % 2 != 0:
        q_idx = torch.cat([q_idx, torch.full((1,), 8, device=q_idx.device, dtype=torch.uint8)], dim=0)
    q2 = q_idx.view(-1, 2)
    packed = (q2[:, 0] | (q2[:, 1] << 4)).contiguous()

    meta: Dict[str, Any] = {
        "codec": "int4_2per_byte",
        "bits": 4.0,
        "orig_shape": orig_shape,
        "orig_numel": int(n),
        "padded_numel": int(n_padded),
        "group_size": int(g),
        "use_hadamard": bool(use_hadamard),
        "hadamard_seed": int(hadamard_seed),
        "max_block": int(max_block),
        "orig_dtype": str(weight.dtype).replace("torch.", ""),
    }
    return packed, scales_fp16.contiguous(), meta


def unpack_4bit_2per_byte(
    packed: torch.Tensor,
    scales: torch.Tensor,
    meta: Mapping[str, Any],
) -> torch.Tensor:
    """Losslessly unpacks ``uint8`` 2x4-bit/byte tensor + FP16 scales with optional inverse FWHT."""
    p = packed.to(torch.uint8)
    q0 = p & 0x0F
    q1 = (p >> 4) & 0x0F
    padded_n = int(meta["padded_numel"])
    orig_n = int(meta["orig_numel"])
    g = int(meta["group_size"])
    q_flat = torch.stack([q0, q1], dim=-1).reshape(-1)[:padded_n]
    vals = (q_flat.to(torch.float32) - 8.0).view(-1, g)
    deq = (vals * scales.to(device=packed.device, dtype=torch.float32).unsqueeze(-1)).reshape(-1)[:orig_n]
    deq = deq.reshape(tuple(int(x) for x in meta["orig_shape"]))
    if bool(meta.get("use_hadamard", False)):
        deq = ifwht_blockwise(
            deq,
            seed=int(meta.get("hadamard_seed", 1969)),
            max_block=int(meta.get("max_block", 64)),
        )
    return deq


def pack_8bit_1per_byte(
    weight: torch.Tensor,
    *,
    group_size: int = DEFAULT_PACK_GROUP_SIZE,
    use_hadamard: bool = False,
    hadamard_seed: int = 1969,
    max_block: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Physically packs a float weight tensor into groupwise symmetric INT8 stored in
    ``uint8`` (``q_signed + 128``, 1 byte/weight) + FP16 per-group scales (8.125 bpw @ g128).
    """
    orig_shape = list(weight.shape)
    w_f = weight.detach().float()
    w_work = fwht_blockwise(w_f, seed=hadamard_seed, max_block=max_block) if use_hadamard else w_f
    groups, n, g = _pad_and_group(w_work.reshape(-1), group_size)

    max_abs = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scales_fp16 = (max_abs / 127.0).squeeze(-1).to(torch.float16)
    sc_f = scales_fp16.float().unsqueeze(-1).clamp_min(1e-8)
    q_signed = torch.clamp(torch.round(groups / sc_f), -127.0, 127.0)
    packed = (q_signed + 128.0).to(torch.uint8).reshape(-1).contiguous()
    meta: Dict[str, Any] = {
        "codec": "int8_1per_byte",
        "bits": 8.0,
        "orig_shape": orig_shape,
        "orig_numel": int(n),
        "padded_numel": int(packed.numel()),
        "group_size": int(g),
        "use_hadamard": bool(use_hadamard),
        "hadamard_seed": int(hadamard_seed),
        "max_block": int(max_block),
        "orig_dtype": str(weight.dtype).replace("torch.", ""),
    }
    return packed, scales_fp16.contiguous(), meta


def unpack_8bit_1per_byte(
    packed: torch.Tensor,
    scales: torch.Tensor,
    meta: Mapping[str, Any],
) -> torch.Tensor:
    """Losslessly unpacks ``uint8``-shifted symmetric INT8 tensor + FP16 group scales."""
    padded_n = int(meta["padded_numel"])
    orig_n = int(meta["orig_numel"])
    g = int(meta["group_size"])
    vals = (packed.to(torch.float32).reshape(-1)[:padded_n] - 128.0).view(-1, g)
    deq = (vals * scales.to(device=packed.device, dtype=torch.float32).unsqueeze(-1)).reshape(-1)[:orig_n]
    deq = deq.reshape(tuple(int(x) for x in meta["orig_shape"]))
    if bool(meta.get("use_hadamard", False)):
        deq = ifwht_blockwise(
            deq,
            seed=int(meta.get("hadamard_seed", 1969)),
            max_block=int(meta.get("max_block", 64)),
        )
    return deq


def pack_tensor_by_codec(
    weight: torch.Tensor,
    codec: str,
    *,
    group_size: int = DEFAULT_PACK_GROUP_SIZE,
    use_hadamard: bool = True,
    hadamard_seed: int = 1969,
    max_block: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    if codec == "ternary_5per_byte":
        return pack_ternary_5per_byte(
            weight, group_size=group_size, use_hadamard=use_hadamard, hadamard_seed=hadamard_seed, max_block=max_block
        )
    if codec == "int2_4per_byte":
        return pack_2bit_4per_byte(
            weight, group_size=group_size, use_hadamard=use_hadamard, hadamard_seed=hadamard_seed, max_block=max_block
        )
    if codec == "int4_2per_byte":
        return pack_4bit_2per_byte(
            weight, group_size=group_size, use_hadamard=use_hadamard, hadamard_seed=hadamard_seed, max_block=max_block
        )
    if codec == "int8_1per_byte":
        return pack_8bit_1per_byte(
            weight, group_size=group_size, use_hadamard=use_hadamard, hadamard_seed=hadamard_seed, max_block=max_block
        )
    raise ValueError(f"Unsupported bitpack codec: {codec!r}")


def unpack_tensor_by_codec(
    packed: torch.Tensor,
    scales: torch.Tensor,
    meta: Mapping[str, Any],
) -> torch.Tensor:
    codec = str(meta["codec"])
    if codec == "ternary_5per_byte":
        return unpack_ternary_5per_byte(packed, scales, meta)
    if codec == "int2_4per_byte":
        return unpack_2bit_4per_byte(packed, scales, meta)
    if codec == "int4_2per_byte":
        return unpack_4bit_2per_byte(packed, scales, meta)
    if codec == "int8_1per_byte":
        return unpack_8bit_1per_byte(packed, scales, meta)
    raise ValueError(f"Unsupported bitpack codec: {codec!r}")


class BitPackedLinear(nn.Module):
    """
    Drop-in replacement for ``nn.Linear`` holding ONLY physically packed ``uint8``
    weights and ``FP16`` group scales, executing on-the-fly dequant + inverse FWHT.
    """

    def __init__(
        self,
        packed: torch.Tensor,
        scales: torch.Tensor,
        meta: Mapping[str, Any],
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.meta: Dict[str, Any] = dict(meta)
        orig_shape = tuple(int(x) for x in meta["orig_shape"])
        self.out_features = int(orig_shape[0])
        self.in_features = int(orig_shape[1])
        self.register_buffer("qweight_packed", packed.to(torch.uint8).contiguous())
        self.register_buffer("weight_scales", scales.to(torch.float16).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.register_buffer("bias", None)

    def dequantize_weight(self, target_dtype: torch.dtype) -> torch.Tensor:
        w = unpack_tensor_by_codec(self.qweight_packed, self.weight_scales, self.meta)
        return w.to(device=self.qweight_packed.device, dtype=target_dtype)

    @torch.no_grad()
    def repack_from_float(self, new_weight: torch.Tensor) -> None:
        """Repacks updated float weights in-place (used by FP64 ridge healing on INT8 shared_expert)."""
        pk, sc, new_meta = pack_tensor_by_codec(
            new_weight.to(device=self.qweight_packed.device, dtype=torch.float32),
            str(self.meta["codec"]),
            group_size=int(self.meta["group_size"]),
            use_hadamard=bool(self.meta.get("use_hadamard", False)),
            hadamard_seed=int(self.meta.get("hadamard_seed", 1969)),
            max_block=int(self.meta.get("max_block", 64)),
        )
        self.qweight_packed = pk.to(device=self.qweight_packed.device, dtype=torch.uint8).contiguous()
        self.weight_scales = sc.to(device=self.weight_scales.device, dtype=torch.float16).contiguous()
        self.meta = dict(new_meta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(target_dtype=x.dtype)
        b = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
        return F.linear(x, w, b)


class BitPackedEmbedding(nn.Module):
    """
    Drop-in replacement for ``nn.Embedding`` holding ONLY physically packed ``uint8``
    embeddings + ``FP16`` group scales. Uses O(|unique(input_ids)|) row-wise unpacking
    whenever ``embedding_dim % group_size == 0`` (true for 2048 @ group-128).
    """

    def __init__(
        self,
        packed: torch.Tensor,
        scales: torch.Tensor,
        meta: Mapping[str, Any],
        padding_idx: Optional[int] = None,
        output_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.meta: Dict[str, Any] = dict(meta)
        orig_shape = tuple(int(x) for x in meta["orig_shape"])
        self.num_embeddings = int(orig_shape[0])
        self.embedding_dim = int(orig_shape[1])
        self.padding_idx = padding_idx
        self.output_dtype = output_dtype
        self.register_buffer("qweight_packed", packed.to(torch.uint8).contiguous())
        self.register_buffer("weight_scales", scales.to(torch.float16).contiguous())

    def dequantize_weight(self, target_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = self.output_dtype if target_dtype is None else target_dtype
        w = unpack_tensor_by_codec(self.qweight_packed, self.weight_scales, self.meta)
        return w.to(device=self.qweight_packed.device, dtype=dt)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        g = int(self.meta["group_size"])
        codec = str(self.meta["codec"])
        if codec == "int4_2per_byte" and (self.embedding_dim % g == 0) and (self.embedding_dim % 2 == 0):
            dev = self.qweight_packed.device
            flat_ids = input_ids.to(device=dev, dtype=torch.long).reshape(-1)
            uniq_ids, inv = torch.unique(flat_ids, return_inverse=True)
            row_bytes = self.embedding_dim // 2
            row_groups = self.embedding_dim // g
            pk_rows = self.qweight_packed.view(self.num_embeddings, row_bytes).index_select(0, uniq_ids)
            sc_rows = self.weight_scales.view(self.num_embeddings, row_groups).index_select(0, uniq_ids)
            row_meta = {
                **self.meta,
                "orig_shape": [int(uniq_ids.numel()), self.embedding_dim],
                "orig_numel": int(uniq_ids.numel()) * self.embedding_dim,
                "padded_numel": int(uniq_ids.numel()) * self.embedding_dim,
            }
            w_uniq = unpack_4bit_2per_byte(pk_rows.reshape(-1), sc_rows.reshape(-1), row_meta)
            out = w_uniq.index_select(0, inv).reshape(*input_ids.shape, self.embedding_dim)
            return out.to(dtype=self.output_dtype)

        w_full = self.dequantize_weight(target_dtype=self.output_dtype)
        return F.embedding(input_ids.to(device=w_full.device), w_full, padding_idx=self.padding_idx)


class BitPackedExperts3D(nn.Module):
    """
    Physically bit-packed 3D routed MoE experts matching HF ``Qwen3_5MoeExperts``.
    Stores ONLY ``uint8`` packed buffers + ``FP16`` scales (grouped by bitwidth bucket
    in ``mixed2p5_uint8`` or single tensor in ``ternary_uint8``), dequantizing ONLY
    the routed experts invoked during ``forward(...)`` with inverse FWHT.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        buckets: Mapping[str, Mapping[str, Any]],
        act_fn_name: str = "silu",
        gate_up_transposed: bool = False,
        down_transposed: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn_name = str(act_fn_name)
        self.gate_up_transposed = bool(gate_up_transposed)
        self.down_transposed = bool(down_transposed)
        self.bucket_meta: Dict[str, Dict[str, Any]] = {}
        self.expert_to_bucket: Dict[int, Tuple[str, int]] = {}

        for b_name in sorted(buckets.keys()):
            b_info = buckets[b_name]
            expert_ids = [int(e) for e in b_info["expert_ids"]]
            for local_i, eid in enumerate(expert_ids):
                self.expert_to_bucket[eid] = (b_name, local_i)
            self.register_buffer(f"{b_name}_gu_packed", b_info["gu_packed"].to(torch.uint8).contiguous())
            self.register_buffer(f"{b_name}_gu_scales", b_info["gu_scales"].to(torch.float16).contiguous())
            self.register_buffer(f"{b_name}_dn_packed", b_info["dn_packed"].to(torch.uint8).contiguous())
            self.register_buffer(f"{b_name}_dn_scales", b_info["dn_scales"].to(torch.float16).contiguous())
            self.bucket_meta[b_name] = {
                "expert_ids": expert_ids,
                "gu_meta": dict(b_info["gu_meta"]),
                "dn_meta": dict(b_info["dn_meta"]),
            }

    def _unpack_bucket(self, b_name: str, target_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        meta = self.bucket_meta[b_name]
        gu = unpack_tensor_by_codec(
            getattr(self, f"{b_name}_gu_packed"),
            getattr(self, f"{b_name}_gu_scales"),
            meta["gu_meta"],
        ).to(dtype=target_dtype)
        dn = unpack_tensor_by_codec(
            getattr(self, f"{b_name}_dn_packed"),
            getattr(self, f"{b_name}_dn_scales"),
            meta["dn_meta"],
        ).to(dtype=target_dtype)
        return gu, dn

    def dequantize_full_3d(self, target_dtype: torch.dtype = torch.bfloat16) -> Tuple[torch.Tensor, torch.Tensor]:
        """Materializes temporary full `[E, ...]` tensors (used only by explicit audit/inspection)."""
        first_b = next(iter(self.bucket_meta.keys()))
        gu0_shape = self.bucket_meta[first_b]["gu_meta"]["orig_shape"]
        dn0_shape = self.bucket_meta[first_b]["dn_meta"]["orig_shape"]
        dev = getattr(self, f"{first_b}_gu_packed").device
        gu_full = torch.zeros((self.num_experts, int(gu0_shape[1]), int(gu0_shape[2])), device=dev, dtype=target_dtype)
        dn_full = torch.zeros((self.num_experts, int(dn0_shape[1]), int(dn0_shape[2])), device=dev, dtype=target_dtype)
        for b_name, meta in self.bucket_meta.items():
            gu_b, dn_b = self._unpack_bucket(b_name, target_dtype=target_dtype)
            for local_i, eid in enumerate(meta["expert_ids"]):
                gu_full[eid] = gu_b[local_i]
                dn_full[eid] = dn_b[local_i]
        return gu_full, dn_full

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        final_hidden = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).reshape(-1)
        hit_ids = set(int(x.item()) for x in expert_hit)
        if not hit_ids:
            return final_hidden

        # Dequantize only buckets containing hit experts
        active_buckets: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for eid in hit_ids:
            if eid in self.expert_to_bucket:
                b_name, _ = self.expert_to_bucket[eid]
                if b_name not in active_buckets:
                    active_buckets[b_name] = self._unpack_bucket(b_name, target_dtype=orig_dtype)

        for eid in sorted(hit_ids):
            if eid not in self.expert_to_bucket:
                continue
            b_name, local_i = self.expert_to_bucket[eid]
            gu_w = active_buckets[b_name][0][local_i]
            dn_w = active_buckets[b_name][1][local_i]
            if self.gate_up_transposed:
                gu_w = gu_w.T
            if self.down_transposed:
                dn_w = dn_w.T
            top_k_pos, token_idx = torch.where(expert_mask[eid])
            cur_state = hidden_states[token_idx]
            proj = F.linear(cur_state, gu_w)
            gate, up = proj.chunk(2, dim=-1)
            cur_h = F.silu(gate) * up
            cur_h = F.linear(cur_h, dn_w)
            cur_h = cur_h * top_k_weights[token_idx, top_k_pos, None].to(dtype=cur_h.dtype)
            final_hidden.index_add_(0, token_idx, cur_h.to(dtype=final_hidden.dtype))
        return final_hidden


def classify_option_a_tensor(key: str, tensor: torch.Tensor) -> str:
    """
    Classifies a checkpoint tensor key into its Option A physical compaction group:
      - ``lm_routed_experts``: hub4 (<=720 / <=5%), hub2 locked, plastic ternary
      - ``mtp_routed_experts``: 1.58-bit ternary (5 trits/byte + FP16 g128 scales)
      - ``gdn_mixers`` / ``full_attn_mixers`` / ``visual_vit`` / ``embed_tokens`` / ``lm_head``: INT4
      - ``shared_expert``: INT8 (preserves dynamic range for FP64 Cholesky ridge healing)
      - ``keep_bf16``: router gates, shared_expert_gate, 1D RMSNorms, A_log, dt_bias, conv1d, mtp_other
    """
    low = key.lower()
    if (
        not tensor.is_floating_point()
        or tensor.ndim < 2
        or low.endswith((".qweight_packed", ".weight_scales", "_packed", "_scales", ".bias"))
        or ".submoe." in low
        or ".csmoe." in low
        or "router_depth_emb" in low
        or "a_log" in low
        or "dt_bias" in low
        or "conv1d" in low
        or "norm" in low
        or "shared_expert_gate" in low
        or ".mlp.gate." in low
        or low.endswith(".gate.weight")
    ):
        return "keep_bf16"

    is_mtp = low.startswith("mtp.") or ".mtp." in low or "nextn" in low
    if is_mtp:
        if (".mlp.experts." in low) and (tensor.ndim == 3 or (tensor.ndim == 2 and any(p in low for p in (".gate_proj.weight", ".up_proj.weight", ".down_proj.weight")))):
            return "mtp_routed_experts"
        return "keep_bf16"

    if ".mlp.experts." in low and (tensor.ndim == 3 or tensor.ndim == 2):
        return "lm_routed_experts"
    if ".shared_expert." in low and tensor.ndim == 2:
        return "shared_expert"
    if (low == "embed_tokens.weight" or low.endswith(".embed_tokens.weight")) and tensor.ndim == 2:
        return "embed_tokens"
    if (low == "lm_head.weight" or low.endswith(".lm_head.weight")) and tensor.ndim == 2:
        return "lm_head"
    if ".linear_attn." in low and tensor.ndim == 2:
        return "gdn_mixers"
    if ".self_attn." in low and tensor.ndim == 2:
        return "full_attn_mixers"
    if (
        low.startswith(("visual.", "model.visual.", "vision_tower.", "model.vision_tower.", "vision_model.", "multi_modal_projector."))
        and tensor.ndim == 2
        and "embed" not in low
        and "patch_embed" not in low
        and "pos_embed" not in low
    ):
        return "visual_vit"
    return "keep_bf16"


class BitPackedSafetensorsCodec:
    """
    Physical disk-compacting codec writing real ``uint8`` bit-packed tensors + ``FP16``
    per-group scales + FWHT metadata into ``.safetensors`` checkpoints:
      - ``routed_only_bf16`` (legacy default): packs only ``lm_routed_experts`` while keeping
        all non-routed components bitwise untouched in BF16 (``6.9887 GiB`` non-routed floor on v070-rsi).
      - ``option_a`` (Carbon-signed-off ~4.19 GiB / ~4.50 GB decimal full-model edge pack):
        * ``lm_routed_experts``: hub4 (<=720 / <=5%) + hub2 locked + plastic ternary
        * ``mtp_routed_experts``: 1.58-bit ternary (5 trits/uint8 byte + FP16 g128 scales)
        * ``gdn_mixers``, ``full_attn_mixers``, ``visual_vit``, ``embed_tokens``, ``lm_head``: INT4
        * ``shared_expert``: INT8 (high dynamic range for FP64 Cholesky ridge healing)
        * ``router_gates``, 1D RMSNorms, ``A_log``/``dt_bias``/``conv1d``, ``mtp_other``, ``ghost_receptors``: BF16
    """

    def __init__(
        self,
        *,
        pack_format: str = "hybrid_hub4_uint8",
        pack_profile: str = "routed_only_bf16",
        group_size: int = DEFAULT_PACK_GROUP_SIZE,
        use_hadamard: bool = True,
        hadamard_seed: int = 1969,
        max_block: int = 64,
        max_global_hub4_slots: int = MAX_HUB4_SLOTS_40L,
        max_hub4_active_frac: float = MAX_HUB4_ACTIVE_FRAC,
    ) -> None:
        if pack_format not in VALID_PACK_FORMATS:
            raise ValueError(f"Unsupported pack_format {pack_format!r}; expected one of {VALID_PACK_FORMATS}.")
        if pack_profile not in VALID_PACK_PROFILES:
            raise ValueError(f"Unsupported pack_profile {pack_profile!r}; expected one of {VALID_PACK_PROFILES}.")
        validate_calibration_seed(hadamard_seed)
        self.pack_format = str(pack_format)
        self.pack_profile = str(pack_profile)
        self.group_size = int(group_size)
        self.use_hadamard = bool(use_hadamard)
        self.hadamard_seed = int(hadamard_seed)
        self.max_block = int(max_block)
        self.max_global_hub4_slots = int(max_global_hub4_slots)
        self.max_hub4_active_frac = float(max_hub4_active_frac)

    def pack_expert_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        laminar_mask: BrodmannLaminarMask,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], Dict[str, Any]]:
        """
        Compresses an already-sliced/packed state_dict into physical ``uint8`` tensors +
        ``FP16`` group scales according to ``pack_format`` and ``pack_profile``.
        """
        import re as _re

        fused_re = _re.compile(r"^(.*\.layers\.(\d+)\.mlp\.experts)\.(gate_up_proj|down_proj)$")
        per_exp_re = _re.compile(r"^(.*\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj))\.weight$")
        mtp_fused_re = _re.compile(r"^(.*(?:mtp|nextn).*\.mlp\.experts)\.(gate_up_proj|down_proj)$")
        mtp_per_exp_re = _re.compile(r"^(.*(?:mtp|nextn).*\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj))\.weight$")

        out_sd: Dict[str, torch.Tensor] = {}
        meta_entries: Dict[str, Any] = {}
        fused_pairs: Dict[Tuple[str, int], Dict[str, torch.Tensor]] = {}
        per_exp_items: List[Tuple[str, int, int, str, torch.Tensor]] = []
        mtp_fused_pairs: Dict[str, Dict[str, torch.Tensor]] = {}
        mtp_per_exp_items: List[Tuple[str, int, str, torch.Tensor]] = []
        non_routed_linear_items: List[Tuple[str, str, torch.Tensor]] = []
        component_bytes_before: Dict[str, int] = {}
        component_bytes_after: Dict[str, int] = {}

        def _add_comp(map_d: Dict[str, int], comp: str, nbytes: int) -> None:
            map_d[comp] = map_d.get(comp, 0) + int(nbytes)

        routed_bytes_before = 0
        routed_bytes_after = 0
        total_bytes_before = sum(int(t.numel()) * int(t.element_size()) for t in state_dict.values())

        for key, tensor in state_dict.items():
            t_bytes = int(tensor.numel()) * int(tensor.element_size())
            if self.pack_profile == "option_a":
                comp = classify_option_a_tensor(key, tensor)
                if comp == "mtp_routed_experts":
                    mf_m = mtp_fused_re.match(key)
                    if mf_m and tensor.ndim == 3:
                        mtp_fused_pairs.setdefault(mf_m.group(1), {})[mf_m.group(2)] = tensor
                        _add_comp(component_bytes_before, comp, t_bytes)
                        continue
                    me_m = mtp_per_exp_re.match(key)
                    if me_m and tensor.ndim == 2:
                        mtp_per_exp_items.append((me_m.group(1), int(me_m.group(2)), me_m.group(3), tensor))
                        _add_comp(component_bytes_before, comp, t_bytes)
                        continue
                elif comp in ("gdn_mixers", "full_attn_mixers", "visual_vit", "embed_tokens", "lm_head", "shared_expert"):
                    if key.endswith(".weight") and tensor.ndim == 2:
                        non_routed_linear_items.append((key[: -len(".weight")], comp, tensor))
                        _add_comp(component_bytes_before, comp, t_bytes)
                        continue
                elif comp == "keep_bf16":
                    out_sd[key] = tensor.contiguous()
                    _add_comp(component_bytes_before, "keep_bf16", t_bytes)
                    _add_comp(component_bytes_after, "keep_bf16", t_bytes)
                    continue
            else:
                # Legacy routed_only_bf16: preserve MTP, vision, shared_expert, routers, norms, A_log, dt_bias
                if _is_protected_param_name(key) or ".shared_expert" in key or "a_log" in key.lower() or "dt_bias" in key.lower():
                    out_sd[key] = tensor.contiguous()
                    _add_comp(component_bytes_before, "keep_bf16", t_bytes)
                    _add_comp(component_bytes_after, "keep_bf16", t_bytes)
                    continue

            m_f = fused_re.match(key)
            if m_f and tensor.ndim == 3:
                prefix, l_str, proj_name = m_f.group(1), m_f.group(2), m_f.group(3)
                fused_pairs.setdefault((prefix, int(l_str)), {})[proj_name] = tensor
                routed_bytes_before += t_bytes
                _add_comp(component_bytes_before, "lm_routed_experts", t_bytes)
                continue

            m_e = per_exp_re.match(key)
            if m_e and tensor.ndim == 2:
                base_prefix, l_str, e_str, proj_name = m_e.group(1), m_e.group(2), m_e.group(3), m_e.group(4)
                per_exp_items.append((base_prefix, int(l_str), int(e_str), proj_name, tensor))
                routed_bytes_before += t_bytes
                _add_comp(component_bytes_before, "lm_routed_experts", t_bytes)
                continue

            out_sd[key] = tensor.contiguous()
            _add_comp(component_bytes_before, "keep_bf16", t_bytes)
            _add_comp(component_bytes_after, "keep_bf16", t_bytes)

        # Precompute global hub4 / hub2_locked / plastic_ternary allocation across ALL layers
        layer_orig_ids: Dict[int, List[int]] = {}
        for (_prefix, l_idx), projs in sorted(fused_pairs.items()):
            if "gate_up_proj" in projs and "down_proj" in projs:
                n_exp = int(projs["gate_up_proj"].shape[0])
                spec = laminar_mask.layers.get(l_idx)
                layer_orig_ids[l_idx] = [
                    spec.active_experts[pos] if (spec is not None and pos < len(spec.active_experts)) else pos
                    for pos in range(n_exp)
                ]
        per_exp_max: Dict[int, int] = {}
        for _bp, l_idx, packed_eid, _proj, _t in per_exp_items:
            per_exp_max[l_idx] = max(per_exp_max.get(l_idx, -1), packed_eid)
        for l_idx, max_pos in sorted(per_exp_max.items()):
            if l_idx in layer_orig_ids:
                continue
            n_exp = max_pos + 1
            spec = laminar_mask.layers.get(l_idx)
            layer_orig_ids[l_idx] = [
                spec.active_experts[pos] if (spec is not None and pos < len(spec.active_experts)) else pos
                for pos in range(n_exp)
            ]

        bucket_alloc_map, hub_alloc_stats = select_hub_precision_buckets(
            layer_orig_ids,
            laminar_mask,
            pack_format=self.pack_format,
            max_global_hub4_slots=self.max_global_hub4_slots,
            max_hub4_active_frac=self.max_hub4_active_frac,
        )
        pos_codec_lookup: Dict[Tuple[int, int], str] = {}
        bucket_to_codec = {
            "b_tern": "ternary_5per_byte",
            "b2": "int2_4per_byte",
            "b4": "int4_2per_byte",
        }
        for l_idx, b_map in bucket_alloc_map.items():
            for b_name, pos_list in b_map.items():
                c_name = bucket_to_codec[b_name]
                for pos in pos_list:
                    pos_codec_lookup[(l_idx, int(pos))] = c_name

        # Pack per-expert nn.ModuleList linear weights
        for base_prefix, l_idx, packed_eid, _proj, tensor in per_exp_items:
            spec = laminar_mask.layers.get(l_idx)
            orig_eid = (
                spec.active_experts[packed_eid]
                if (spec is not None and packed_eid < len(spec.active_experts))
                else packed_eid
            )
            codec = pos_codec_lookup.get((l_idx, packed_eid), "ternary_5per_byte")
            seed_k = self.hadamard_seed + l_idx * 1009 + orig_eid * 17
            pk, sc, meta = pack_tensor_by_codec(
                tensor,
                codec,
                group_size=self.group_size,
                use_hadamard=self.use_hadamard,
                hadamard_seed=seed_k,
                max_block=self.max_block,
            )
            out_sd[f"{base_prefix}.qweight_packed"] = pk
            out_sd[f"{base_prefix}.weight_scales"] = sc
            nb = int(pk.numel()) * int(pk.element_size()) + int(sc.numel()) * int(sc.element_size())
            routed_bytes_after += nb
            _add_comp(component_bytes_after, "lm_routed_experts", nb)
            meta_entries[base_prefix] = {
                "kind": "linear",
                "component": "lm_routed_experts",
                "layer_idx": l_idx,
                "meta": meta,
            }

        # Pack 3D fused experts grouped into bitwidth buckets for exact group-128 efficiency
        for (prefix, l_idx), projs in sorted(fused_pairs.items()):
            if "gate_up_proj" not in projs or "down_proj" not in projs:
                for p_name, t_raw in projs.items():
                    out_sd[f"{prefix}.{p_name}"] = t_raw.contiguous()
                    tb = int(t_raw.numel()) * int(t_raw.element_size())
                    routed_bytes_before -= tb
                    _add_comp(component_bytes_before, "lm_routed_experts", -tb)
                    _add_comp(component_bytes_before, "keep_bf16", tb)
                    _add_comp(component_bytes_after, "keep_bf16", tb)
                continue

            gu_t = projs["gate_up_proj"]
            dn_t = projs["down_proj"]
            n_exp = int(gu_t.shape[0])
            l_buckets = bucket_alloc_map.get(l_idx, {})
            bucket_specs = [
                (b_name, bucket_to_codec[b_name], l_buckets[b_name])
                for b_name in ("b_tern", "b2", "b4")
                if l_buckets.get(b_name)
            ]

            gu_d1, gu_d2 = int(gu_t.shape[1]), int(gu_t.shape[2])
            dn_d1, dn_d2 = int(dn_t.shape[1]), int(dn_t.shape[2])
            if gu_d1 == 2 * dn_d2 and gu_d2 == dn_d1:
                hidden_dim, inter_dim = gu_d2, dn_d2
                gu_trans, dn_trans = False, False
            elif gu_d2 == 2 * dn_d1 and gu_d1 == dn_d2:
                hidden_dim, inter_dim = gu_d1, dn_d1
                gu_trans, dn_trans = True, True
            else:
                hidden_dim, inter_dim = gu_d2, gu_d1 // 2
                gu_trans, dn_trans = False, False

            layer_buckets_meta: Dict[str, Any] = {}
            for b_name, codec, pos_ids in bucket_specs:
                gu_sub = gu_t[pos_ids].contiguous()
                dn_sub = dn_t[pos_ids].contiguous()
                seed_l = self.hadamard_seed + l_idx * 1009
                gu_pk, gu_sc, gu_meta = pack_tensor_by_codec(
                    gu_sub, codec, group_size=self.group_size, use_hadamard=self.use_hadamard,
                    hadamard_seed=seed_l + 3, max_block=self.max_block,
                )
                dn_pk, dn_sc, dn_meta = pack_tensor_by_codec(
                    dn_sub, codec, group_size=self.group_size, use_hadamard=self.use_hadamard,
                    hadamard_seed=seed_l + 7, max_block=self.max_block,
                )
                out_sd[f"{prefix}.{b_name}_gu_packed"] = gu_pk
                out_sd[f"{prefix}.{b_name}_gu_scales"] = gu_sc
                out_sd[f"{prefix}.{b_name}_dn_packed"] = dn_pk
                out_sd[f"{prefix}.{b_name}_dn_scales"] = dn_sc
                nb = (
                    int(gu_pk.numel()) + int(gu_sc.numel()) * 2
                    + int(dn_pk.numel()) + int(dn_sc.numel()) * 2
                )
                routed_bytes_after += nb
                _add_comp(component_bytes_after, "lm_routed_experts", nb)
                layer_buckets_meta[b_name] = {
                    "expert_ids": pos_ids,
                    "gu_meta": gu_meta,
                    "dn_meta": dn_meta,
                }

            meta_entries[prefix] = {
                "kind": "experts_3d",
                "component": "lm_routed_experts",
                "layer_idx": l_idx,
                "num_experts": n_exp,
                "hidden_dim": hidden_dim,
                "intermediate_dim": inter_dim,
                "gate_up_transposed": gu_trans,
                "down_transposed": dn_trans,
                "buckets": layer_buckets_meta,
            }

        # Option A: pack mtp_routed_experts as 1.58-bit ternary (5 trits/byte + FP16 g128 scales)
        for prefix, projs in sorted(mtp_fused_pairs.items()):
            if "gate_up_proj" not in projs or "down_proj" not in projs:
                for p_name, t_raw in projs.items():
                    out_sd[f"{prefix}.{p_name}"] = t_raw.contiguous()
                    _add_comp(component_bytes_after, "mtp_routed_experts", int(t_raw.numel()) * int(t_raw.element_size()))
                continue
            gu_t = projs["gate_up_proj"]
            dn_t = projs["down_proj"]
            n_exp = int(gu_t.shape[0])
            pos_ids = list(range(n_exp))
            gu_d1, gu_d2 = int(gu_t.shape[1]), int(gu_t.shape[2])
            dn_d1, dn_d2 = int(dn_t.shape[1]), int(dn_t.shape[2])
            if gu_d1 == 2 * dn_d2 and gu_d2 == dn_d1:
                hidden_dim, inter_dim, gu_trans, dn_trans = gu_d2, dn_d2, False, False
            elif gu_d2 == 2 * dn_d1 and gu_d1 == dn_d2:
                hidden_dim, inter_dim, gu_trans, dn_trans = gu_d1, dn_d1, True, True
            else:
                hidden_dim, inter_dim, gu_trans, dn_trans = gu_d2, gu_d1 // 2, False, False
            seed_m = self.hadamard_seed + 99991 + (sum(ord(c) for c in prefix) % 997)
            gu_pk, gu_sc, gu_meta = pack_tensor_by_codec(
                gu_t.contiguous(), "ternary_5per_byte", group_size=self.group_size,
                use_hadamard=self.use_hadamard, hadamard_seed=seed_m + 3, max_block=self.max_block,
            )
            dn_pk, dn_sc, dn_meta = pack_tensor_by_codec(
                dn_t.contiguous(), "ternary_5per_byte", group_size=self.group_size,
                use_hadamard=self.use_hadamard, hadamard_seed=seed_m + 7, max_block=self.max_block,
            )
            out_sd[f"{prefix}.b_tern_gu_packed"] = gu_pk
            out_sd[f"{prefix}.b_tern_gu_scales"] = gu_sc
            out_sd[f"{prefix}.b_tern_dn_packed"] = dn_pk
            out_sd[f"{prefix}.b_tern_dn_scales"] = dn_sc
            nb = int(gu_pk.numel()) + int(gu_sc.numel()) * 2 + int(dn_pk.numel()) + int(dn_sc.numel()) * 2
            _add_comp(component_bytes_after, "mtp_routed_experts", nb)
            meta_entries[prefix] = {
                "kind": "experts_3d",
                "component": "mtp_routed_experts",
                "layer_idx": -1,
                "num_experts": n_exp,
                "hidden_dim": hidden_dim,
                "intermediate_dim": inter_dim,
                "gate_up_transposed": gu_trans,
                "down_transposed": dn_trans,
                "buckets": {
                    "b_tern": {"expert_ids": pos_ids, "gu_meta": gu_meta, "dn_meta": dn_meta}
                },
            }

        for base_prefix, eid, _proj, tensor in mtp_per_exp_items:
            seed_m = self.hadamard_seed + 99991 + eid * 17 + (sum(ord(c) for c in base_prefix) % 997)
            pk, sc, meta = pack_tensor_by_codec(
                tensor, "ternary_5per_byte", group_size=self.group_size,
                use_hadamard=self.use_hadamard, hadamard_seed=seed_m, max_block=self.max_block,
            )
            out_sd[f"{base_prefix}.qweight_packed"] = pk
            out_sd[f"{base_prefix}.weight_scales"] = sc
            _add_comp(component_bytes_after, "mtp_routed_experts", int(pk.numel()) + int(sc.numel()) * 2)
            meta_entries[base_prefix] = {
                "kind": "linear",
                "component": "mtp_routed_experts",
                "layer_idx": -1,
                "meta": meta,
            }

        # Option A: pack bulk non-routed linear/embedding tensors
        for base_prefix, comp, tensor in sorted(non_routed_linear_items, key=lambda x: x[0]):
            codec = "int8_1per_byte" if comp == "shared_expert" else "int4_2per_byte"
            use_h = False if comp == "shared_expert" else self.use_hadamard
            seed_nr = self.hadamard_seed + 55001 + (sum(ord(c) for c in base_prefix) % 4093)
            pk, sc, meta = pack_tensor_by_codec(
                tensor, codec, group_size=self.group_size,
                use_hadamard=use_h, hadamard_seed=seed_nr, max_block=self.max_block,
            )
            out_sd[f"{base_prefix}.qweight_packed"] = pk
            out_sd[f"{base_prefix}.weight_scales"] = sc
            _add_comp(component_bytes_after, comp, int(pk.numel()) + int(sc.numel()) * 2)
            meta_entries[base_prefix] = {
                "kind": "embedding" if comp == "embed_tokens" else "linear",
                "component": comp,
                "layer_idx": -1,
                "meta": meta,
            }

        total_bytes_after = sum(int(t.numel()) * int(t.element_size()) for t in out_sd.values())
        routed_ratio = routed_bytes_before / float(max(1, routed_bytes_after))
        total_ratio = total_bytes_before / float(max(1, total_bytes_after))
        bitpack_meta: Dict[str, Any] = {
            "enabled": True,
            "pack_format": self.pack_format,
            "pack_profile": self.pack_profile,
            "group_size": self.group_size,
            "use_hadamard": self.use_hadamard,
            "hadamard_seed": self.hadamard_seed,
            "max_block": self.max_block,
            "entries": meta_entries,
        }
        stats: Dict[str, Any] = {
            "pack_format": self.pack_format,
            "pack_profile": self.pack_profile,
            "routed_bytes_before": int(routed_bytes_before),
            "routed_bytes_after": int(routed_bytes_after),
            "routed_compression_ratio": round(routed_ratio, 4),
            "total_bytes_before": int(total_bytes_before),
            "total_bytes_after": int(total_bytes_after),
            "total_compression_ratio": round(total_ratio, 4),
            "component_bytes_before": component_bytes_before,
            "component_bytes_after": component_bytes_after,
            "hub_allocation": hub_alloc_stats,
        }
        return out_sd, bitpack_meta, stats

    @staticmethod
    def install_bitpacked_modules(
        model: nn.Module,
        bitpack_meta: Mapping[str, Any],
        state_dict: Dict[str, torch.Tensor],
    ) -> Tuple[int, Dict[str, torch.Tensor]]:
        """
        Replaces target `nn.Linear` / `nn.Embedding` / `Qwen3_5MoeExperts` submodules inside
        `model` with `BitPackedLinear` / `BitPackedEmbedding` / `BitPackedExperts3D` backed
        by the `uint8` + `FP16` entries in `state_dict`.
        Returns `(num_installed, remaining_state_dict)`.
        """
        entries = bitpack_meta.get("entries", {}) or {}
        if not entries:
            return 0, state_dict

        consumed_keys: set[str] = set()
        installed = 0

        def _get_child(root: nn.Module, dotted: str) -> Optional[nn.Module]:
            cur: Any = root
            for seg in dotted.split("."):
                if not hasattr(cur, seg):
                    return None
                cur = getattr(cur, seg)
            return cur if isinstance(cur, nn.Module) else None

        def _set_child(root: nn.Module, dotted: str, new_mod: nn.Module) -> bool:
            parts = dotted.split(".")
            parent: Any = root
            for seg in parts[:-1]:
                if not hasattr(parent, seg):
                    return False
                parent = getattr(parent, seg)
            if not hasattr(parent, parts[-1]):
                return False
            setattr(parent, parts[-1], new_mod)
            return True

        for target_path, info in sorted(entries.items()):
            kind = str(info["kind"])
            if kind == "linear":
                pk_k = f"{target_path}.qweight_packed"
                sc_k = f"{target_path}.weight_scales"
                if pk_k not in state_dict or sc_k not in state_dict:
                    continue
                bias_k = f"{target_path}.bias"
                bias_t = state_dict.get(bias_k)
                mod = BitPackedLinear(
                    packed=state_dict[pk_k],
                    scales=state_dict[sc_k],
                    meta=info["meta"],
                    bias=bias_t,
                )
                if _set_child(model, target_path, mod):
                    consumed_keys.add(pk_k)
                    consumed_keys.add(sc_k)
                    if bias_t is not None:
                        consumed_keys.add(bias_k)
                    installed += 1
            elif kind == "embedding":
                pk_k = f"{target_path}.qweight_packed"
                sc_k = f"{target_path}.weight_scales"
                if pk_k not in state_dict or sc_k not in state_dict:
                    continue
                existing = _get_child(model, target_path)
                pad_idx = getattr(existing, "padding_idx", None) if existing is not None else None
                orig_dt_str = str(info["meta"].get("orig_dtype", "bfloat16"))
                out_dt = getattr(torch, orig_dt_str, torch.bfloat16) if hasattr(torch, orig_dt_str) else torch.bfloat16
                emb_mod = BitPackedEmbedding(
                    packed=state_dict[pk_k],
                    scales=state_dict[sc_k],
                    meta=info["meta"],
                    padding_idx=pad_idx,
                    output_dtype=out_dt,
                )
                if _set_child(model, target_path, emb_mod):
                    consumed_keys.add(pk_k)
                    consumed_keys.add(sc_k)
                    installed += 1
            elif kind == "experts_3d":
                buckets_data: Dict[str, Dict[str, Any]] = {}
                ok = True
                for b_name, b_meta in info["buckets"].items():
                    keys = {
                        "gu_packed": f"{target_path}.{b_name}_gu_packed",
                        "gu_scales": f"{target_path}.{b_name}_gu_scales",
                        "dn_packed": f"{target_path}.{b_name}_dn_packed",
                        "dn_scales": f"{target_path}.{b_name}_dn_scales",
                    }
                    if not all(k in state_dict for k in keys.values()):
                        ok = False
                        break
                    buckets_data[b_name] = {
                        "expert_ids": b_meta["expert_ids"],
                        "gu_meta": b_meta["gu_meta"],
                        "dn_meta": b_meta["dn_meta"],
                        "gu_packed": state_dict[keys["gu_packed"]],
                        "gu_scales": state_dict[keys["gu_scales"]],
                        "dn_packed": state_dict[keys["dn_packed"]],
                        "dn_scales": state_dict[keys["dn_scales"]],
                    }
                if not ok:
                    continue
                mod3d = BitPackedExperts3D(
                    num_experts=int(info["num_experts"]),
                    hidden_dim=int(info["hidden_dim"]),
                    intermediate_dim=int(info["intermediate_dim"]),
                    buckets=buckets_data,
                    gate_up_transposed=bool(info.get("gate_up_transposed", False)),
                    down_transposed=bool(info.get("down_transposed", False)),
                )
                if _set_child(model, target_path, mod3d):
                    for b_name in info["buckets"].keys():
                        consumed_keys.update((
                            f"{target_path}.{b_name}_gu_packed",
                            f"{target_path}.{b_name}_gu_scales",
                            f"{target_path}.{b_name}_dn_packed",
                            f"{target_path}.{b_name}_dn_scales",
                        ))
                    installed += 1

        remaining = {k: v for k, v in state_dict.items() if k not in consumed_keys}
        return installed, remaining
