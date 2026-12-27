from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cortex.cale_mask_runtime import CaleMoEMaskRuntime
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor


class FunctionalLobe(str, Enum):
    """3D Connectome functional lobe partition for routed MoE experts."""

    SHARED_BACKBONE = "SHARED_BACKBONE"
    SPATIAL_GRID = "SPATIAL_GRID"
    SYMBOLIC_FORMAL = "SYMBOLIC_FORMAL"
    CODE_ALGORITHMIC = "CODE_ALGORITHMIC"
    EPISTEMIC_LANGUAGE = "EPISTEMIC_LANGUAGE"
    GHOST_EXCISED = "GHOST_EXCISED"


PLASTIC_LOBES: Tuple[FunctionalLobe, ...] = (
    FunctionalLobe.SPATIAL_GRID,
    FunctionalLobe.SYMBOLIC_FORMAL,
    FunctionalLobe.CODE_ALGORITHMIC,
    FunctionalLobe.EPISTEMIC_LANGUAGE,
)

_ALL_LOBES: Tuple[FunctionalLobe, ...] = (
    FunctionalLobe.SHARED_BACKBONE,
    *PLASTIC_LOBES,
    FunctionalLobe.GHOST_EXCISED,
)


@dataclass
class ExpertCoord3D:
    """3D coordinate of a routed expert: (layer_idx, functional_lobe, intra_column_rank)."""

    layer_idx: int
    lobe: FunctionalLobe
    intra_column_rank: int
    expert_id: int
    saliency: float
    locked: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_idx": int(self.layer_idx),
            "lobe": self.lobe.value,
            "intra_column_rank": int(self.intra_column_rank),
            "expert_id": int(self.expert_id),
            "saliency": round(float(self.saliency), 8),
            "locked": bool(self.locked),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ExpertCoord3D":
        return cls(
            layer_idx=int(raw["layer_idx"]),
            lobe=FunctionalLobe(str(raw["lobe"])),
            intra_column_rank=int(raw["intra_column_rank"]),
            expert_id=int(raw["expert_id"]),
            saliency=float(raw["saliency"]),
            locked=bool(raw.get("locked", False)),
        )


def _orthogonal_lobe_prototypes(hidden_dim: int, num_lobes: int, seed: int) -> torch.Tensor:
    """Deterministic orthonormal lobe prototypes [num_lobes, hidden_dim] via local RNG."""
    gen = torch.Generator().manual_seed(int(seed))
    if hidden_dim >= num_lobes:
        q, _ = torch.linalg.qr(torch.randn((hidden_dim, num_lobes), generator=gen), mode="reduced")
        return q[:, :num_lobes].T.contiguous()
    return F.normalize(torch.randn((num_lobes, hidden_dim), generator=gen), dim=-1)


def _compute_layer_affinities(
    layer_idx: int,
    num_experts: int,
    probe_affinities: Optional[Union[torch.Tensor, Dict[int, torch.Tensor]]],
    router_weights: Optional[Dict[int, torch.Tensor]],
    ghost_router_weights: Optional[torch.Tensor],
    seed: int,
) -> torch.Tensor:
    """Computes [E, 4] affinity matrix over PLASTIC_LOBES using local RNG only."""
    n_p = len(PLASTIC_LOBES)
    if probe_affinities is not None:
        aff = probe_affinities[layer_idx].detach().to(device="cpu", dtype=torch.float32)
        if aff.shape != (num_experts, n_p):
            raise ValueError(f"Expected affinity shape ({num_experts}, {n_p}), got {tuple(aff.shape)}.")
        return torch.nan_to_num(aff, nan=0.0, posinf=1e6, neginf=-1e6)

    w_layer = router_weights.get(layer_idx) if router_weights is not None else None
    if w_layer is None and ghost_router_weights is not None and layer_idx < ghost_router_weights.shape[0]:
        w_layer = ghost_router_weights[layer_idx]

    layer_seed = int(seed) + int(layer_idx) * 9973
    if w_layer is not None:
        wf = w_layer.detach().to(device="cpu", dtype=torch.float32)
        if wf.ndim != 2 or wf.shape[0] != num_experts:
            raise ValueError(f"Expected router weight ({num_experts}, H) at layer {layer_idx}, got {tuple(wf.shape)}.")
        return F.normalize(wf, dim=-1) @ _orthogonal_lobe_prototypes(wf.shape[1], n_p, layer_seed).T

    return torch.randn((num_experts, n_p), generator=torch.Generator().manual_seed(layer_seed))


def _assign_balanced_plastic_lobes(
    unlocked_ids: Sequence[int],
    affinities: torch.Tensor,
) -> Dict[int, FunctionalLobe]:
    """Assigns unlocked active experts across PLASTIC_LOBES with per-lobe quorum >= min(2, N//4)."""
    n_p = len(PLASTIC_LOBES)
    buckets: List[List[int]] = [[] for _ in range(n_p)]
    for eid in unlocked_ids:
        buckets[int(torch.argmax(affinities[eid]).item())].append(int(eid))

    quorum = min(2, len(unlocked_ids) // n_p)
    while quorum > 0:
        deficits = [c for c in range(n_p) if len(buckets[c]) < quorum]
        if not deficits:
            break
        c_need = min(deficits, key=lambda c: (len(buckets[c]), c))
        candidates = [
            (float(affinities[eid, c_need] - affinities[eid, c_don]), -eid, c_don)
            for c_don in range(n_p)
            if len(buckets[c_don]) > quorum
            for eid in buckets[c_don]
        ]
        if not candidates:
            break
        _, neg_eid, c_don = max(candidates)
        buckets[c_don].remove(-neg_eid)
        buckets[c_need].append(-neg_eid)

    return {eid: PLASTIC_LOBES[c] for c, members in enumerate(buckets) for eid in members}


class Connectome3DTopology:
    """3D Connectome indexing every routed expert by (layer_idx, functional_lobe, intra_column_rank)."""

    def __init__(
        self,
        model_id: str,
        num_layers: int,
        num_experts_per_layer: int,
        coords: Dict[int, Dict[int, ExpertCoord3D]],
        seed: int = 1969,
    ) -> None:
        self.model_id = str(model_id)
        self.num_layers = int(num_layers)
        self.num_experts_per_layer = int(num_experts_per_layer)
        self.coords = coords
        self.seed = int(seed)
        self._version: int = 0

    @classmethod
    def from_laminar_mask(
        cls,
        mask: BrodmannLaminarMask,
        probe_affinities: Optional[Union[torch.Tensor, Dict[int, torch.Tensor]]] = None,
        router_weights: Optional[Dict[int, torch.Tensor]] = None,
        seed: int = 1969,
    ) -> "Connectome3DTopology":
        coords: Dict[int, Dict[int, ExpertCoord3D]] = {}
        num_experts = int(mask.num_experts_per_layer)

        for l_idx in sorted(mask.layers):
            spec: LayerMaskSpec = mask.layers[l_idx]
            aff = _compute_layer_affinities(
                l_idx, num_experts, probe_affinities, router_weights, mask.ghost_router_weights, seed
            )
            backbone = set(spec.super_experts) | set(spec.outlier_experts)
            active = set(spec.active_experts)
            ghosts = (
                set(spec.ghost_fact_experts)
                | set(spec.ghost_calc_experts)
                | set(spec.ghost_dormant_experts)
                | {e for e in range(num_experts) if e not in active}
            ) - backbone
            unlocked = sorted(e for e in active if e not in backbone and e not in ghosts)
            plastic_map = _assign_balanced_plastic_lobes(unlocked, aff)
            sals = [float(spec.chap_scores[e]) if e < len(spec.chap_scores) else 0.0 for e in range(num_experts)]

            buckets: Dict[FunctionalLobe, List[int]] = {lb: [] for lb in _ALL_LOBES}
            for e in range(num_experts):
                if e in backbone:
                    buckets[FunctionalLobe.SHARED_BACKBONE].append(e)
                elif e in ghosts:
                    buckets[FunctionalLobe.GHOST_EXCISED].append(e)
                else:
                    buckets[plastic_map[e]].append(e)

            layer_coords: Dict[int, ExpertCoord3D] = {}
            for lb, members in buckets.items():
                locked = lb in (FunctionalLobe.SHARED_BACKBONE, FunctionalLobe.GHOST_EXCISED)
                for rank, eid in enumerate(sorted(members, key=lambda e: (-sals[e], e))):
                    layer_coords[eid] = ExpertCoord3D(l_idx, lb, rank, eid, sals[eid], locked)
            coords[l_idx] = layer_coords

        return cls(mask.model_id, mask.num_layers, num_experts, coords, seed=seed)

    def _rerank_column(self, layer_idx: int, lobe: FunctionalLobe) -> None:
        members = [c for c in self.coords[layer_idx].values() if c.lobe == lobe]
        members.sort(key=lambda c: (-c.saliency, c.expert_id))
        for rank, coord in enumerate(members):
            coord.intra_column_rank = rank

    def experts_in_lobe(self, layer_idx: int, lobe: FunctionalLobe) -> List[int]:
        members = [c for c in self.coords.get(layer_idx, {}).values() if c.lobe == lobe]
        members.sort(key=lambda c: (c.intra_column_rank, c.expert_id))
        return [c.expert_id for c in members]

    def unlocked_experts_in_lobe(self, layer_idx: int, lobe: FunctionalLobe) -> List[int]:
        members = [c for c in self.coords.get(layer_idx, {}).values() if c.lobe == lobe and not c.locked]
        members.sort(key=lambda c: (c.intra_column_rank, c.expert_id))
        return [c.expert_id for c in members]

    def lobe_of_expert(self, layer_idx: int, expert_id: int) -> FunctionalLobe:
        return self.coord_of(layer_idx, expert_id).lobe

    def coord_of(self, layer_idx: int, expert_id: int) -> ExpertCoord3D:
        if layer_idx not in self.coords or expert_id not in self.coords[layer_idx]:
            raise KeyError(f"Expert ({layer_idx}, {expert_id}) not in Connectome3DTopology.")
        return self.coords[layer_idx][expert_id]

    def lobe_counts(self, layer_idx: int) -> Dict[FunctionalLobe, int]:
        counts = {lb: 0 for lb in _ALL_LOBES}
        for c in self.coords.get(layer_idx, {}).values():
            counts[c.lobe] += 1
        return counts

    def reassign_expert_lobe(
        self,
        layer_idx: int,
        expert_id: int,
        new_lobe: FunctionalLobe,
    ) -> ExpertCoord3D:
        coord = self.coord_of(layer_idx, expert_id)
        if coord.locked:
            raise ValueError(f"Locked expert ({layer_idx}, {expert_id}) in {coord.lobe.value} cannot be reassigned.")
        if new_lobe not in PLASTIC_LOBES:
            raise ValueError(f"Target lobe {new_lobe.value} is not in PLASTIC_LOBES.")
        old_lobe = coord.lobe
        if old_lobe != new_lobe:
            coord.lobe = new_lobe
            self._rerank_column(layer_idx, old_lobe)
            self._rerank_column(layer_idx, new_lobe)
            self._version += 1
        return coord

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "armstrong_connectome_3d_v1",
            "model_id": self.model_id,
            "num_layers": self.num_layers,
            "num_experts_per_layer": self.num_experts_per_layer,
            "seed": self.seed,
            "layers": {
                str(l_idx): [self.coords[l_idx][e].to_dict() for e in sorted(self.coords[l_idx])]
                for l_idx in sorted(self.coords)
            },
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Connectome3DTopology":
        coords = {
            int(l_str): {c.expert_id: c for c in (ExpertCoord3D.from_dict(it) for it in items)}
            for l_str, items in raw.get("layers", {}).items()
        }
        return cls(
            str(raw["model_id"]),
            int(raw["num_layers"]),
            int(raw["num_experts_per_layer"]),
            coords,
            seed=int(raw.get("seed", 1969)),
        )

    def save_json(self, path: Union[str, Path]) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "Connectome3DTopology":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class ThalamicGainMode(str, Enum):
    """Single-checkpoint thalamic routing gain regimes (TRC2 Core vs. Matrix)."""

    BALANCED = "BALANCED"
    MATRIX_PROPOSER = "MATRIX_PROPOSER"
    CORE_AUDITOR = "CORE_AUDITOR"


@dataclass
class ThalamicGainConfig:
    """Parameters for Core/Matrix temperature scaling, TRN lateral inhibition, and late-layer taper."""

    tau_balanced: float = 1.0
    tau_matrix: float = 1.25
    tau_core: float = 0.78
    beta_trn_balanced: float = 0.0
    beta_trn_matrix: float = 0.10
    beta_trn_core: float = 0.90
    diffuse_gain: float = 0.15
    surprise_scale: float = 1.5
    core_override_drive: float = 2.0
    late_layer_taper_start: float = 0.70
    late_layer_min_scale: float = 0.45
    renormalize_surviving: bool = True

    def __post_init__(self) -> None:
        temps = (self.tau_balanced, self.tau_matrix, self.tau_core)
        if any(not math.isfinite(float(t)) or float(t) <= 0.0 for t in temps):
            raise ValueError("All thalamic temperatures must be finite and positive.")
        if self.tau_matrix <= 1.0 or self.tau_core >= 1.0:
            raise ValueError("Require tau_core < 1.0 < tau_matrix.")
        non_neg = (
            self.beta_trn_balanced,
            self.beta_trn_matrix,
            self.beta_trn_core,
            self.diffuse_gain,
            self.surprise_scale,
            self.core_override_drive,
        )
        if any(not math.isfinite(float(v)) or float(v) < 0.0 for v in non_neg):
            raise ValueError("All TRN gain/inhibition parameters must be finite and >= 0.")
        if not math.isfinite(float(self.late_layer_min_scale)) or not (0.0 < self.late_layer_min_scale <= 1.0):
            raise ValueError("late_layer_min_scale must be finite and in (0, 1].")
        if not math.isfinite(float(self.late_layer_taper_start)) or not (0.0 <= self.late_layer_taper_start <= 1.0):
            raise ValueError("late_layer_taper_start must be finite and in [0, 1].")


def _apply_reap_renormalization(
    logits: torch.Tensor,
    additive_mask: torch.Tensor,
    renormalize: bool = True,
) -> torch.Tensor:
    """Applies hard -inf additive mask and REAP closed-form surviving log-mass renormalization."""
    if not torch.isneginf(additive_mask).any():
        return logits
    if not renormalize:
        return logits + additive_mask.unsqueeze(0)
    masked = F.log_softmax(logits, dim=-1) + additive_mask.unsqueeze(0)
    return masked - torch.logsumexp(masked, dim=-1, keepdim=True)


class ThalamicReticularController:
    """
    Thalamic Reticular Nucleus (TRN) lateral-inhibition & Core/Matrix gain controller.

    Ghost-Receptor Invariant: feeds raw pre-mask router logits to `AccGhostMonitor`
    BEFORE applying any gain scaling, TRN inhibition, or lobe/Cale masking.
    """

    def __init__(
        self,
        topology: Connectome3DTopology,
        config: Optional[ThalamicGainConfig] = None,
        mode: ThalamicGainMode = ThalamicGainMode.BALANCED,
        cale_mask_runtime: Optional[CaleMoEMaskRuntime] = None,
        acc_monitor: Optional[AccGhostMonitor] = None,
    ) -> None:
        self.topology = topology
        self.config = config or ThalamicGainConfig()
        self._mode = mode
        self._active_lobe_override: Optional[FunctionalLobe] = None
        self._isolated_lobes: Set[FunctionalLobe] = set()
        self.cale_mask_runtime = cale_mask_runtime
        self.acc_monitor = acc_monitor

        self.latest_raw_logits: Dict[int, torch.Tensor] = {}
        self.latest_modulated_logits: Dict[int, torch.Tensor] = {}
        self.latest_routing_entropy: Dict[int, float] = {}
        self.latest_lobe_mass: Dict[int, Dict[FunctionalLobe, float]] = {}

        self._layer_lobe_masks: Dict[int, Dict[FunctionalLobe, torch.Tensor]] = {}
        self._cached_topo_version: int = -1
        self._sync_topology_cache()

    def _sync_topology_cache(self) -> None:
        if self._cached_topo_version == self.topology._version:
            return
        num_e = self.topology.num_experts_per_layer
        self._layer_lobe_masks = {}
        for l_idx in sorted(self.topology.coords):
            lobe_dict: Dict[FunctionalLobe, torch.Tensor] = {}
            for lb in _ALL_LOBES:
                mask = torch.zeros(num_e, dtype=torch.bool)
                eids = self.topology.experts_in_lobe(l_idx, lb)
                if eids:
                    mask[eids] = True
                lobe_dict[lb] = mask
            self._layer_lobe_masks[l_idx] = lobe_dict
        self._cached_topo_version = self.topology._version

    @property
    def mode(self) -> ThalamicGainMode:
        return self._mode

    def set_mode(self, mode: ThalamicGainMode) -> None:
        self._mode = ThalamicGainMode(mode)

    @property
    def active_lobe_override(self) -> Optional[FunctionalLobe]:
        return self._active_lobe_override

    def set_active_lobe_override(self, lobe: Optional[FunctionalLobe]) -> None:
        if lobe is not None and lobe not in PLASTIC_LOBES:
            raise ValueError(f"active_lobe_override must be None or in PLASTIC_LOBES, got {lobe}.")
        self._active_lobe_override = lobe

    @property
    def isolated_lobes(self) -> Set[FunctionalLobe]:
        return set(self._isolated_lobes)

    def set_isolated_lobes(self, lobes: Optional[Iterable[FunctionalLobe]]) -> None:
        if lobes is None:
            self._isolated_lobes = set()
        else:
            self._isolated_lobes = {
                FunctionalLobe(lb) for lb in lobes if FunctionalLobe(lb) != FunctionalLobe.SHARED_BACKBONE
            }

    @contextmanager
    def temporary_mode(
        self,
        mode: ThalamicGainMode,
        active_lobe_override: Optional[FunctionalLobe] = None,
        isolated_lobes: Optional[Iterable[FunctionalLobe]] = None,
    ) -> Iterator["ThalamicReticularController"]:
        prev = (self._mode, self._active_lobe_override, set(self._isolated_lobes))
        try:
            self.set_mode(mode)
            self.set_active_lobe_override(active_lobe_override)
            self.set_isolated_lobes(isolated_lobes)
            yield self
        finally:
            self._mode, self._active_lobe_override, self._isolated_lobes = prev

    def reset_telemetry(self) -> None:
        self.latest_raw_logits.clear()
        self.latest_modulated_logits.clear()
        self.latest_routing_entropy.clear()
        self.latest_lobe_mass.clear()

    def mean_routing_entropy(self) -> float:
        vals = list(self.latest_routing_entropy.values())
        return float(sum(vals) / len(vals)) if vals else 0.0

    def layer_taper(self, layer_idx: int) -> float:
        """Conservative late-layer TRN taper (arXiv:2612.12529v1) protecting deep layers."""
        n_layers = max(self.topology.num_layers, 1)
        if n_layers <= 1:
            return 1.0
        depth = float(layer_idx) / float(n_layers - 1)
        start = self.config.late_layer_taper_start
        if depth <= start:
            return 1.0
        progress = min(max((depth - start) / max(1.0 - start, 1e-6), 0.0), 1.0)
        return float(1.0 - progress * (1.0 - self.config.late_layer_min_scale))

    def _observe_raw_ghost_receptors(self, layer_idx: int, raw_router_logits: torch.Tensor) -> None:
        if self.acc_monitor is not None:
            self.acc_monitor.observe_layer_logits(layer_idx, raw_router_logits)
        cale_acc = self.cale_mask_runtime.acc_monitor if self.cale_mask_runtime is not None else None
        if cale_acc is not None and cale_acc is not self.acc_monitor:
            cale_acc.observe_layer_logits(layer_idx, raw_router_logits)

    @staticmethod
    def _align_lobe_mask(mask: torch.Tensor, num_e: int, device: torch.device) -> torch.Tensor:
        if int(mask.shape[0]) == num_e:
            return mask.to(device=device)
        if int(mask.shape[0]) > num_e:
            return mask[:num_e].to(device=device)
        pad = torch.zeros(num_e - int(mask.shape[0]), dtype=torch.bool, device=device)
        return torch.cat([mask.to(device=device), pad], dim=0)

    def _build_additive_mask(self, layer_idx: int, num_experts: int, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(num_experts, device=device, dtype=torch.float32)
        if self.cale_mask_runtime is not None:
            cale_m = self.cale_mask_runtime._additive_masks.get(layer_idx)
            if cale_m is not None and cale_m.shape[0] == num_experts:
                mask = mask + cale_m.to(device=device, dtype=torch.float32)
        lobe_masks = self._layer_lobe_masks.get(layer_idx)
        if self._isolated_lobes and lobe_masks is not None:
            for lb in self._isolated_lobes:
                lb_m = lobe_masks.get(lb)
                if lb != FunctionalLobe.SHARED_BACKBONE and lb_m is not None:
                    aligned = self._align_lobe_mask(lb_m, num_experts, device)
                    if aligned.any():
                        mask = mask.masked_fill(aligned, float("-inf"))
        return torch.zeros_like(mask) if torch.isneginf(mask).all() else mask

    def _compute_lobe_energies(
        self,
        z_raw: torch.Tensor,
        lobe_masks: Dict[FunctionalLobe, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_std = z_raw.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        z_norm = (z_raw - z_raw.mean(dim=-1, keepdim=True)) / z_std
        dev = z_raw.device
        num_e = int(z_raw.shape[-1])
        cols = []
        for lb in PLASTIC_LOBES:
            m = self._align_lobe_mask(lobe_masks[lb], num_e, dev)
            if m.any():
                cols.append(z_norm[:, m].mean(dim=-1))
            else:
                cols.append(torch.full((z_raw.shape[0],), float("-inf"), device=dev))
        return torch.stack(cols, dim=-1), z_std.squeeze(-1)

    def _record_telemetry(
        self,
        layer_idx: int,
        raw_logits: torch.Tensor,
        mod_logits: torch.Tensor,
        lobe_masks: Optional[Dict[FunctionalLobe, torch.Tensor]],
    ) -> None:
        self.latest_raw_logits[layer_idx] = raw_logits.detach()
        self.latest_modulated_logits[layer_idx] = mod_logits.detach()
        probs = F.softmax(mod_logits.detach().reshape(-1, mod_logits.shape[-1]).float(), dim=-1)
        self.latest_routing_entropy[layer_idx] = float(
            (-(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)).mean().item()
        )
        if lobe_masks is not None:
            dev = probs.device
            num_e = int(probs.shape[-1])
            self.latest_lobe_mass[layer_idx] = {}
            for lb in _ALL_LOBES:
                m = self._align_lobe_mask(lobe_masks[lb], num_e, dev)
                self.latest_lobe_mass[layer_idx][lb] = (
                    float(probs[:, m].sum(dim=-1).mean().item()) if m.any() else 0.0
                )

    def _mode_parameters(self, layer_idx: int) -> Tuple[float, float, float]:
        cfg, taper = self.config, self.layer_taper(layer_idx)
        if self._mode == ThalamicGainMode.CORE_AUDITOR:
            return cfg.tau_core, cfg.beta_trn_core * taper, 0.0
        if self._mode == ThalamicGainMode.MATRIX_PROPOSER:
            return cfg.tau_matrix, cfg.beta_trn_matrix * taper, cfg.diffuse_gain
        return cfg.tau_balanced, cfg.beta_trn_balanced * taper, 0.0

    def modulate_layer_logits(self, layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
        self._sync_topology_cache()
        self._observe_raw_ghost_receptors(layer_idx, router_logits)

        orig_shape = router_logits.shape
        num_e = int(orig_shape[-1])
        lobe_masks = self._layer_lobe_masks.get(layer_idx)
        additive_mask = self._build_additive_mask(layer_idx, num_e, router_logits.device)
        has_mask = bool(torch.isneginf(additive_mask).any().item())

        if (
            self._mode == ThalamicGainMode.BALANCED
            and self.config.tau_balanced == 1.0
            and self.config.beta_trn_balanced == 0.0
            and not has_mask
        ):
            self._record_telemetry(layer_idx, router_logits, router_logits, lobe_masks)
            return router_logits

        z_raw = torch.nan_to_num(router_logits.reshape(-1, num_e).float(), nan=0.0, posinf=1e4, neginf=-1e4)
        tau_mode, beta_eff, diffuse_gain = self._mode_parameters(layer_idx)
        z_tilde = torch.clamp(z_raw / tau_mode, min=-1e4, max=1e4)

        if lobe_masks is not None and (beta_eff > 0.0 or diffuse_gain > 0.0):
            e_lobes, z_std = self._compute_lobe_energies(z_raw, lobe_masks)
            logit_scale = torch.clamp(z_std / tau_mode, min=1.0, max=1e3).unsqueeze(-1)
            e_max = torch.nan_to_num(e_lobes, neginf=-1e4).max(dim=-1).values
            if self._active_lobe_override is not None:
                c_idx_star = PLASTIC_LOBES.index(self._active_lobe_override)
                e_star = torch.maximum(e_lobes[:, c_idx_star], e_max) + self.config.core_override_drive
            else:
                e_star = e_max

            g_surprise: Optional[torch.Tensor] = None
            if diffuse_gain > 0.0:
                p_raw = F.softmax(z_raw, dim=-1)
                norm_ent = -(p_raw * p_raw.clamp_min(1e-12).log()).sum(dim=-1) / math.log(max(num_e, 2))
                g_surprise = torch.sigmoid(
                    self.config.surprise_scale * (norm_ent + (1.0 - p_raw.max(dim=-1).values) - 0.5)
                )

            delta = torch.zeros_like(z_tilde)
            dev = z_raw.device
            for c_idx, lb in enumerate(PLASTIC_LOBES):
                m = self._align_lobe_mask(lobe_masks[lb], num_e, dev)
                if not m.any() or lb == self._active_lobe_override:
                    continue
                gap = F.relu(e_star - e_lobes[:, c_idx])
                shift = -beta_eff * gap + (diffuse_gain * g_surprise * gap if g_surprise is not None else 0.0)
                delta[:, m] = torch.clamp(shift.unsqueeze(-1) * logit_scale, min=-1e4, max=1e4)

            bb_mask = self._align_lobe_mask(lobe_masks[FunctionalLobe.SHARED_BACKBONE], num_e, dev)
            if bb_mask.any():
                delta[:, bb_mask] = 0.0
            z_tilde = torch.clamp(z_tilde + delta, min=-1e4, max=1e4)

        z_out = _apply_reap_renormalization(z_tilde, additive_mask, self.config.renormalize_surviving)
        mod_logits = z_out.reshape(orig_shape).to(dtype=router_logits.dtype)
        self._record_telemetry(layer_idx, router_logits, mod_logits, lobe_masks)
        return mod_logits

    def make_router_interceptor(self) -> Callable[[int, torch.Tensor], torch.Tensor]:
        def _intercept(layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
            return self.modulate_layer_logits(layer_idx, router_logits)

        return _intercept


def _forward_logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids)
    return out["logits"] if isinstance(out, dict) else out.logits


def _mean_logit_kl(base_logits: torch.Tensor, pert_logits: torch.Tensor) -> float:
    p_log = F.log_softmax(base_logits.float(), dim=-1)
    q_log = F.log_softmax(pert_logits.float(), dim=-1)
    return float((p_log.exp() * (p_log - q_log)).sum(dim=-1).mean().item())


def _iter_expert_param_slices(mlp: nn.Module) -> Iterator[Tuple[int, str, torch.Tensor]]:
    """Yields (expert_id, snapshot_key, tensor_slice) for ModuleList and 3D fused Qwen3_5MoeExperts."""
    experts = getattr(mlp, "experts", None)
    if isinstance(experts, nn.ModuleList):
        for eid, exp_mod in enumerate(experts):
            for sub_name, param in exp_mod.named_parameters():
                yield eid, f"experts.{eid}.{sub_name}", param
    elif isinstance(experts, nn.Module):
        for proj_name in ("gate_up_proj", "down_proj"):
            proj = getattr(experts, proj_name, None)
            if isinstance(proj, nn.Parameter) and proj.ndim >= 2:
                for eid in range(proj.shape[0]):
                    yield eid, f"experts.{proj_name}", proj.data[eid]


def _perturb_target_lobe_experts(
    moe_blocks: Sequence[Tuple[int, nn.Module, nn.Module]],
    topology: Connectome3DTopology,
    target_lobe: FunctionalLobe,
    perturbation_scale: float,
    seed: int,
) -> int:
    gen = torch.Generator().manual_seed(int(seed))
    perturbed = 0
    with torch.no_grad():
        for l_idx, mlp, _gate in moe_blocks:
            targets = set(topology.unlocked_experts_in_lobe(l_idx, target_lobe))
            touched: Set[int] = set()
            for eid, _key, tensor in _iter_expert_param_slices(mlp):
                if eid in targets:
                    noise = torch.randn(tensor.shape, generator=gen).to(device=tensor.device, dtype=tensor.dtype)
                    tensor.data.add_(noise * float(perturbation_scale))
                    touched.add(eid)
            perturbed += len(touched)
    return perturbed


def _audit_weight_mutation(
    moe_blocks: Sequence[Tuple[int, nn.Module, nn.Module]],
    snaps: Dict[int, Dict[str, torch.Tensor]],
    topology: Connectome3DTopology,
    target_lobe: FunctionalLobe,
) -> Tuple[float, float, float]:
    max_t = max_o = max_bb = 0.0
    for l_idx, mlp, _gate in moe_blocks:
        layer_snap = snaps[l_idx]
        target_set = set(topology.unlocked_experts_in_lobe(l_idx, target_lobe))
        bb_set = set(topology.experts_in_lobe(l_idx, FunctionalLobe.SHARED_BACKBONE))
        for name, param in mlp.named_parameters():
            if name.startswith(("shared_expert", "gate")):
                ref_p = layer_snap[name].to(device=param.device, dtype=param.dtype)
                max_bb = max(max_bb, float((param.detach() - ref_p).abs().max().item()))
        for eid, key, tensor in _iter_expert_param_slices(mlp):
            ref_cpu = layer_snap[key][eid] if key in ("experts.gate_up_proj", "experts.down_proj") else layer_snap[key]
            ref = ref_cpu.to(device=tensor.device, dtype=tensor.dtype)
            diff = float((tensor.detach() - ref).abs().max().item())
            if eid in target_set:
                max_t = max(max_t, diff)
            elif eid in bb_set:
                max_bb = max(max_bb, diff)
            else:
                max_o = max(max_o, diff)
    return max_t, max_o, max_bb


def _make_random_null_interceptor(
    controller: ThalamicReticularController,
    probe_lobe: FunctionalLobe,
    target_lobe: FunctionalLobe,
    seed: int,
    mass_sink: List[float],
) -> Callable[[int, torch.Tensor], torch.Tensor]:
    """Size-matched random-expert inhibition null control (arXiv:2606.25092v1)."""
    gen = torch.Generator().manual_seed(int(seed))
    num_e = controller.topology.num_experts_per_layer
    rand_masks: Dict[int, torch.Tensor] = {}
    for l_idx in sorted(controller.topology.coords):
        all_plastic = [e for lb in PLASTIC_LOBES for e in controller.topology.unlocked_experts_in_lobe(l_idx, lb)]
        off_count = sum(
            len(controller.topology.unlocked_experts_in_lobe(l_idx, lb))
            for lb in PLASTIC_LOBES
            if lb != probe_lobe
        )
        m = torch.zeros(num_e, dtype=torch.bool)
        if all_plastic and off_count > 0:
            perm = torch.randperm(len(all_plastic), generator=gen).tolist()
            m[[all_plastic[i] for i in perm[:off_count]]] = True
        rand_masks[l_idx] = m

    def _intercept(layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
        controller._observe_raw_ghost_receptors(layer_idx, router_logits)
        orig_shape = router_logits.shape
        z_raw = router_logits.reshape(-1, orig_shape[-1]).float()
        tau_core = controller.config.tau_core
        beta_eff = controller.config.beta_trn_core * controller.layer_taper(layer_idx)
        z_tilde = z_raw / tau_core

        lobe_masks = controller._layer_lobe_masks.get(layer_idx)
        inh_m_raw = rand_masks.get(layer_idx)
        num_e_cur = int(orig_shape[-1])
        inh_m = (
            controller._align_lobe_mask(inh_m_raw, num_e_cur, z_raw.device)
            if inh_m_raw is not None
            else None
        )
        if lobe_masks is not None and inh_m is not None and inh_m.any() and beta_eff > 0.0:
            e_lobes, z_std = controller._compute_lobe_energies(z_raw, lobe_masks)
            scale = torch.clamp(z_std / tau_core, min=1.0).unsqueeze(-1)
            e_max = torch.nan_to_num(e_lobes, neginf=-1e4).max(dim=-1).values
            e_star = torch.maximum(e_lobes[:, PLASTIC_LOBES.index(probe_lobe)], e_max) + controller.config.core_override_drive
            gap = F.relu(e_star - torch.nan_to_num(e_lobes, neginf=0.0).mean(dim=-1))
            z_tilde = z_tilde.clone()
            z_tilde[:, inh_m] -= beta_eff * gap.unsqueeze(-1) * scale

        add_m = controller._build_additive_mask(layer_idx, num_e_cur, router_logits.device)
        z_out = _apply_reap_renormalization(z_tilde, add_m, controller.config.renormalize_surviving)
        if lobe_masks is not None:
            tgt_m = controller._align_lobe_mask(lobe_masks[target_lobe], num_e_cur, z_out.device)
            if tgt_m.any():
                probs = F.softmax(z_out.detach(), dim=-1)
                mass_sink.append(float(probs[:, tgt_m].sum(dim=-1).mean().item()))
        return z_out.reshape(orig_shape).to(dtype=router_logits.dtype)

    return _intercept


def _collect_regime_outputs(
    substrate: CorticalSubstrate,
    controller: ThalamicReticularController,
    off_probes: Dict[FunctionalLobe, List[torch.Tensor]],
    target_lobe: FunctionalLobe,
    seed: int,
    num_null_draws: int = 3,
) -> Tuple[
    Dict[FunctionalLobe, List[torch.Tensor]],
    Dict[FunctionalLobe, List[torch.Tensor]],
    Dict[FunctionalLobe, List[List[torch.Tensor]]],
    Dict[str, float],
]:
    out_bal: Dict[FunctionalLobe, List[torch.Tensor]] = {}
    out_core: Dict[FunctionalLobe, List[torch.Tensor]] = {}
    out_null: Dict[FunctionalLobe, List[List[torch.Tensor]]] = {}
    masses: Dict[str, List[float]] = {"balanced": [], "core_auditor": [], "random_null": []}

    with torch.no_grad():
        for regime, mode in (("balanced", ThalamicGainMode.BALANCED), ("core_auditor", ThalamicGainMode.CORE_AUDITOR)):
            dest = out_bal if regime == "balanced" else out_core
            controller.set_mode(mode)
            controller.set_isolated_lobes(None)
            for lb, batches in off_probes.items():
                controller.set_active_lobe_override(None if regime == "balanced" else lb)
                substrate.attach_router_hooks(interceptor=controller.make_router_interceptor())
                dest[lb] = []
                for batch in batches:
                    controller.reset_telemetry()
                    dest[lb].append(_forward_logits(substrate.model, batch).detach().cpu().clone())
                    masses[regime].extend(m.get(target_lobe, 0.0) for m in controller.latest_lobe_mass.values())

        for lb, batches in off_probes.items():
            out_null[lb] = []
            for draw in range(num_null_draws):
                draw_seed = int(seed) + 10007 * (draw + 1) + 97 * PLASTIC_LOBES.index(lb)
                fn = _make_random_null_interceptor(controller, lb, target_lobe, draw_seed, masses["random_null"])
                substrate.attach_router_hooks(interceptor=fn)
                out_null[lb].append([_forward_logits(substrate.model, b).detach().cpu().clone() for b in batches])

    return out_bal, out_core, out_null, {k: float(sum(v) / max(len(v), 1)) for k, v in masses.items()}


def measure_cross_lobe_drift(
    substrate: CorticalSubstrate,
    controller: ThalamicReticularController,
    target_lobe: FunctionalLobe,
    probe_inputs_by_lobe: Dict[FunctionalLobe, Union[torch.Tensor, Sequence[torch.Tensor]]],
    perturbation_scale: float = 0.15,
    seed: int = 1969,
) -> Dict[str, Any]:
    """
    Applies a temporary lobe-scoped weight perturbation ONLY to `unlocked_experts_in_lobe(l, target_lobe)`,
    verifies 0.0 weight mutation on all other lobes & SHARED_BACKBONE, compares off-lobe output KL drift
    under CORE_AUDITOR TRN inhibition vs. BALANCED and size-matched random-expert null control, and
    restores all weights & controller state in `finally`.
    """
    if target_lobe not in PLASTIC_LOBES:
        raise ValueError(f"target_lobe must be in PLASTIC_LOBES, got {target_lobe}.")
    off_probes = {
        lb: ([b] if isinstance(b, torch.Tensor) else list(b))
        for lb, b in probe_inputs_by_lobe.items()
        if lb != target_lobe and lb in PLASTIC_LOBES
    }
    if not off_probes:
        raise ValueError("probe_inputs_by_lobe must include at least one off-lobe plastic lobe.")

    moe_blocks = substrate.discover_moe_blocks()
    # Offload snapshots to host CPU RAM so 22.89B BF16 checkpoints never duplicate 38+ GiB on cuda:0
    snaps = {l_idx: {n: p.detach().cpu().clone() for n, p in mlp.named_parameters()} for l_idx, mlp, _ in moe_blocks}
    prev_state = (controller.mode, controller.active_lobe_override, controller.isolated_lobes)

    try:
        base_bal, base_core, base_null, base_mass = _collect_regime_outputs(
            substrate, controller, off_probes, target_lobe, seed
        )
        perturbed_experts = _perturb_target_lobe_experts(
            moe_blocks, controller.topology, target_lobe, perturbation_scale, seed
        )
        max_t, max_o, max_bb = _audit_weight_mutation(moe_blocks, snaps, controller.topology, target_lobe)
        pert_bal, pert_core, pert_null, _ = _collect_regime_outputs(
            substrate, controller, off_probes, target_lobe, seed
        )
    finally:
        with torch.no_grad():
            for l_idx, mlp, _ in moe_blocks:
                for n, p in mlp.named_parameters():
                    p.data.copy_(snaps[l_idx][n].to(device=p.device, dtype=p.dtype))
        controller.set_mode(prev_state[0])
        controller.set_active_lobe_override(prev_state[1])
        controller.set_isolated_lobes(prev_state[2])
        substrate.clear_hooks()

    post_deltas = _audit_weight_mutation(moe_blocks, snaps, controller.topology, target_lobe)
    per_lobe_kl: Dict[str, Dict[str, float]] = {}
    for lb in off_probes:
        bal_vals = [_mean_logit_kl(b, p) for b, p in zip(base_bal[lb], pert_bal[lb])]
        core_vals = [_mean_logit_kl(b, p) for b, p in zip(base_core[lb], pert_core[lb])]
        null_vals = [_mean_logit_kl(b, p) for bd, pd in zip(base_null[lb], pert_null[lb]) for b, p in zip(bd, pd)]
        per_lobe_kl[lb.value] = {
            "balanced": sum(bal_vals) / max(len(bal_vals), 1),
            "core_auditor": sum(core_vals) / max(len(core_vals), 1),
            "random_null": sum(null_vals) / max(len(null_vals), 1),
        }

    kl_bal = float(sum(v["balanced"] for v in per_lobe_kl.values()) / len(per_lobe_kl))
    kl_core = float(sum(v["core_auditor"] for v in per_lobe_kl.values()) / len(per_lobe_kl))
    kl_null = float(sum(v["random_null"] for v in per_lobe_kl.values()) / len(per_lobe_kl))

    return {
        "target_lobe": target_lobe.value,
        "perturbed_expert_slots": int(perturbed_experts),
        "perturbation_scale": float(perturbation_scale),
        "max_target_lobe_weight_delta": max_t,
        "max_off_lobe_weight_delta": max_o,
        "max_shared_backbone_weight_delta": max_bb,
        "weights_restored": all(d == 0.0 for d in post_deltas),
        "kl_drift_balanced": kl_bal,
        "kl_drift_core_auditor": kl_core,
        "kl_drift_random_null": kl_null,
        "core_vs_balanced_drift_reduction": float((kl_bal - kl_core) / max(kl_bal, 1e-12)),
        "core_vs_random_null_drift_reduction": float((kl_null - kl_core) / max(kl_null, 1e-12)),
        "off_lobe_target_mass_balanced": base_mass["balanced"],
        "off_lobe_target_mass_core_auditor": base_mass["core_auditor"],
        "off_lobe_target_mass_random_null": base_mass["random_null"],
        "trn_reduces_drift_vs_balanced": bool(kl_core < kl_bal),
        "trn_beats_random_null": bool(kl_core < kl_null),
        "per_lobe_kl": per_lobe_kl,
    }
