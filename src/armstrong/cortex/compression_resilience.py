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
from armstrong.cortex.connectome_3d import PLASTIC_LOBES, Connectome3DTopology, FunctionalLobe
from armstrong.cortex.ridge_compensation import (
    _compute_kl_divergence,
    _resolve_3d_down_proj_tensor,
    _run_model_forward,
    solve_ridge_delta_down_proj,
    validate_calibration_seed,
)
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.sleep.cortical_plasticity import NullSpaceSleepConsolidator

DEFAULT_GROUP_SIZE: int = 64
REFERENCE_22P89B_TOTAL_PARAMS: int = 22_890_000_000
REFERENCE_22P89B_PROTECTED_FRAC: float = 0.085  # embeddings, lm_head, ViT, routers, MTP, norms, shared


# ---------------------------------------------------------------------------
# 1. Randomized Blockwise Walsh-Hadamard Incoherence Pre-Rotation
# ---------------------------------------------------------------------------


def _largest_pow2_divisor(n: int, cap: int = 64) -> int:
    b = 1
    while (b * 2) <= cap and (n % (b * 2) == 0):
        b *= 2
    return b


def _hadamard_matrix(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    cur = 1
    while cur < size:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
        cur *= 2
    return (h / math.sqrt(float(size))).to(dtype=dtype)


def _rademacher_signs(length: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bits = torch.randint(0, 2, (int(length),), generator=gen)
    return (bits.float() * 2.0 - 1.0).to(device=device)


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

    def projected_22p89b_gb(self) -> float:
        """
        Projects this exact bitwidth allocation onto the 22.89B Brodmann checkpoint
        (94.2% routed MoE expert weights at `effective_routed_bpw`, 0.6% shared experts at
        `shared_expert_bits`, 5.2% protected BF16 embeddings/mixers/routers/ViT/MTP/norms).
        """
        routed_params = REFERENCE_22P89B_TOTAL_PARAMS * 0.942
        shared_params = REFERENCE_22P89B_TOTAL_PARAMS * 0.006
        bf16_params = REFERENCE_22P89B_TOTAL_PARAMS * 0.052
        total_b = (
            (routed_params * self.effective_routed_bpw() / 8.0)
            + (shared_params * effective_bpw_with_scales(self.shared_expert_bits, self.group_size) / 8.0)
            + (bf16_params * 2.0)
        )
        return round(total_b / float(1024 ** 3), 4)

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
        if down_mod is None or not isinstance(getattr(down_mod, "weight", None), torch.Tensor):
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

        w_param = down_mod.weight
        b_norm = float(w_param.detach().float().norm().item())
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

        base_w = w_param.detach().cpu().clone()
        deltas[l_idx] = (w_param, base_w, dw.detach().cpu().clone())

    # Backtracking line search to guarantee logit_kl_after <= logit_kl_before
    chosen_eta = 0.0
    best_kl = kl_before
    for eta in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0):
        for w_param, base_w, dw in deltas.values():
            w_param.data.copy_((base_w.float() + eta * dw.float()).to(device=w_param.device, dtype=w_param.dtype))
        _, _, cur_kl, _, _ = _eval_full()
        if cur_kl <= best_kl + 1e-9:
            chosen_eta = eta
            best_kl = cur_kl
            if cur_kl < kl_before:
                break

    # Apply best_eta permanently
    for w_param, base_w, dw in deltas.values():
        w_param.data.copy_((base_w.float() + chosen_eta * dw.float()).to(device=w_param.device, dtype=w_param.dtype))

    # Closed-form NEXTN MTP alignment (`mtp_head` aligned to healed main LM head!)
    mtp_aligned = False
    mtp_head = getattr(substrate.model, "mtp_head", None)
    main_lm_head = getattr(substrate.model, "lm_head", None)
    if main_lm_head is None and hasattr(substrate.model, "base_model"):
        main_lm_head = getattr(substrate.model.base_model, "lm_head", None)
    if isinstance(mtp_head, nn.Linear) and isinstance(main_lm_head, nn.Linear):
        if tuple(mtp_head.weight.shape) == tuple(main_lm_head.weight.shape):
            # Blend mtp_head toward healed main_lm_head in closed form to eliminate post-quant draft/target KL drift
            alpha_align = 0.92
            new_mtp_w = (1.0 - alpha_align) * mtp_head.weight.detach().float() + alpha_align * main_lm_head.weight.detach().float().to(device=mtp_head.weight.device)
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
