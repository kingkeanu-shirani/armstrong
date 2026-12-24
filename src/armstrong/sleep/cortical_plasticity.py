from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler, CompilationReceipt, VerifiedToolStep
from armstrong.cortex.chap_surgery import BrodmannLaminarMask
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind, NociceptiveAlarm

__all__ = [
    "MemoryTimescale",
    "HebbianRouterEligibility",
    "StemCellSlotState",
    "StemCellWakeResult",
    "NascentStemCellLoRAPool",
    "MemoryRoutingDecision",
    "MemoryRoutingController",
    "SleepReplayTrace",
    "NullSpaceLtpReport",
    "NullSpaceSleepConsolidator",
    "MitosisReport",
    "HomeostaticSvdMitosis",
]

_ACC_SUPPRESSING_ALARMS = frozenset({
    AlarmKind.RETRIEVE_FACT,
    AlarmKind.EXECUTE_CALC,
    AlarmKind.DUAL_GROUNDING,
})
_VERIFY_PASS_RE = re.compile(r"<verify\s+status\s*=\s*['\"]PASS['\"]\s*>", re.IGNORECASE)
_VERIFY_FAIL_RE = re.compile(r"<verify\s+status\s*=\s*['\"]FAIL['\"]\s*>", re.IGNORECASE)


class MemoryTimescale(str, Enum):
    HIPPORAG_DECLARATIVE = "hipporag_declarative"
    HEBBIAN_ELIGIBILITY = "hebbian_eligibility"
    STEM_CELL_LORA = "stem_cell_lora"
    CEREBELLAR_SKILL = "cerebellar_skill"
    NOOP_SUPPRESSED = "noop_suppressed"


class HebbianRouterEligibility:
    """
    Fast Within-Session Router Eligibility Trace:
        e_{l,j}(t) = gamma * e_{l,j}(t-1) + p_{l,j}(x_t) * I[verified]

    Gently biases MoE router logits strictly within `[-delta_max, +delta_max]`
    with homeostatic decay so temporary task shifts adapt without permanent drift.
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        *,
        gamma: float = 0.90,
        bias_scale: float = 0.20,
        delta_max: float = 0.25,
    ) -> None:
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}.")
        if delta_max <= 0.0:
            raise ValueError(f"delta_max must be positive, got {delta_max}.")
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.gamma = float(gamma)
        self.bias_scale = float(bias_scale)
        self.delta_max = float(delta_max)
        self.traces: Dict[int, torch.Tensor] = {
            l: torch.zeros(self.num_experts, dtype=torch.float32)
            for l in range(self.num_layers)
        }
        self.update_count: int = 0

    def _ensure_layer(self, layer_idx: int) -> torch.Tensor:
        if layer_idx not in self.traces:
            self.traces[layer_idx] = torch.zeros(self.num_experts, dtype=torch.float32)
        return self.traces[layer_idx]

    @torch.no_grad()
    def update(
        self,
        layer_idx: int,
        router_probs: torch.Tensor,
        *,
        verified: bool = True,
    ) -> torch.Tensor:
        """Updates `e_{l,j}(t) = gamma * e_{l,j}(t-1) + p_{l,j}(x_t) * I[verified]`."""
        trace = self._ensure_layer(layer_idx)
        probs_flat = router_probs.detach().float().reshape(-1, router_probs.shape[-1])
        if probs_flat.shape[-1] != self.num_experts:
            raise ValueError(
                f"Expected router_probs last dim {self.num_experts}, got {probs_flat.shape[-1]}."
            )
        mean_p = probs_flat.mean(dim=0).to(device=trace.device)
        new_trace = self.gamma * trace
        if verified:
            new_trace = new_trace + mean_p
        # Keep trace bounded so long sessions remain homeostatic
        max_trace = max(1.0, self.delta_max / max(self.bias_scale, 1e-6) * 2.0)
        new_trace = new_trace.clamp(-max_trace, max_trace)
        self.traces[layer_idx] = new_trace
        self.update_count += 1
        return self.get_logit_bias(layer_idx)

    @torch.no_grad()
    def get_logit_bias(self, layer_idx: int) -> torch.Tensor:
        trace = self._ensure_layer(layer_idx)
        return (self.bias_scale * trace).clamp(-self.delta_max, self.delta_max)

    def apply_to_router_logits(self, layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
        bias = self.get_logit_bias(layer_idx).to(device=router_logits.device, dtype=router_logits.dtype)
        return router_logits + bias

    @torch.no_grad()
    def decay_all(self, factor: Optional[float] = None) -> None:
        decay = self.gamma if factor is None else float(factor)
        for l_idx in list(self.traces.keys()):
            self.traces[l_idx].mul_(decay)

    @torch.no_grad()
    def reset(self) -> None:
        for l_idx in list(self.traces.keys()):
            self.traces[l_idx].zero_()


@dataclass
class StemCellSlotState:
    slot_id: int
    target_layer: int = 0
    active: bool = False
    usage_count: int = 0
    cumulative_surprise: float = 0.0
    domain_tag: str = ""
    promoted_count: int = 0


@dataclass
class StemCellWakeResult:
    woke: bool
    slot_id: Optional[int]
    reason: str
    delta_norm: float = 0.0
    suppressed_by_acc: bool = False


class NascentStemCellLoRAPool(nn.Module):
    """
    Rank-8 Transient Stem-Cell LoRA Pool for High-Surprise Novel Reasoning.

    Invariants:
      1. Wakes ONLY on high-surprise novel reasoning episodes (`surprise >= surprise_threshold`).
      2. STRICTLY SUPPRESSED whenever `AccGhostMonitor` raises `RETRIEVE_FACT`,
         `EXECUTE_CALC`, or `DUAL_GROUNDING` alarms (missing facts/arithmetic must NEVER
         be absorbed into cortical FFN stem cells).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        pool_size: int = 4,
        rank: int = 8,
        alpha: float = 8.0,
        surprise_threshold: float = 0.75,
        saturation_norm_threshold: float = 0.25,
        min_usage_for_promotion: int = 3,
        seed: int = 1969,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.pool_size = int(pool_size)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(max(self.rank, 1))
        self.surprise_threshold = float(surprise_threshold)
        self.saturation_norm_threshold = float(saturation_norm_threshold)
        self.min_usage_for_promotion = int(min_usage_for_promotion)
        self._seed = int(seed)

        gen = torch.Generator().manual_seed(self._seed)
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        for _ in range(self.pool_size):
            a = torch.randn((self.rank, self.in_features), generator=gen) * (1.0 / (self.in_features ** 0.5))
            b = torch.zeros((self.out_features, self.rank))
            self.lora_A.append(nn.Parameter(a))
            self.lora_B.append(nn.Parameter(b))

        self.register_buffer("centroids", torch.zeros((self.pool_size, self.in_features), dtype=torch.float32))
        self.slots: List[StemCellSlotState] = [StemCellSlotState(slot_id=i) for i in range(self.pool_size)]
        self.suppressed_by_acc_count: int = 0
        self.wake_events: int = 0

    def can_wake(
        self,
        surprise: float,
        acc_alarm: Optional[NociceptiveAlarm] = None,
    ) -> Tuple[bool, str, bool]:
        """Returns `(allowed, reason, suppressed_by_acc)`."""
        if acc_alarm is not None and acc_alarm.kind in _ACC_SUPPRESSING_ALARMS:
            return False, f"SUPPRESSED_BY_ACC:{acc_alarm.kind.value}", True
        if float(surprise) < self.surprise_threshold:
            return False, "BELOW_SURPRISE_THRESHOLD", False
        return True, "WAKE_NOVEL_REASONING", False

    def _select_slot(self, target_layer: int, domain_tag: str) -> int:
        for slot in self.slots:
            if slot.active and slot.target_layer == target_layer and slot.domain_tag == domain_tag:
                return slot.slot_id
        for slot in self.slots:
            if not slot.active:
                return slot.slot_id
        # Reuse least-used slot if pool is full
        return min(self.slots, key=lambda s: (s.usage_count, s.cumulative_surprise)).slot_id

    def forward(self, x: torch.Tensor, slot_idx: int) -> torch.Tensor:
        a = self.lora_A[slot_idx].to(device=x.device, dtype=x.dtype)
        b = self.lora_B[slot_idx].to(device=x.device, dtype=x.dtype)
        return self.scaling * F.linear(F.linear(x, a), b)

    @torch.no_grad()
    def effective_delta_weight(self, slot_idx: int) -> torch.Tensor:
        """Returns the effective rank-`r` weight matrix `scaling * (B @ A)` of shape `[out_features, in_features]`."""
        return (self.scaling * (self.lora_B[slot_idx].float() @ self.lora_A[slot_idx].float())).detach()

    def wake_and_adapt(
        self,
        x: torch.Tensor,
        target_delta: torch.Tensor,
        *,
        surprise: float,
        acc_alarm: Optional[NociceptiveAlarm] = None,
        target_layer: int = 0,
        domain_tag: str = "novel_reasoning",
        lr: float = 0.05,
        steps: int = 4,
    ) -> StemCellWakeResult:
        """
        Wakes a rank-8 stem-cell LoRA slot ONLY on high-surprise novel reasoning when
        no ACC Ghost-Receptor alarm (`RETRIEVE_FACT`/`EXECUTE_CALC`/`DUAL_GROUNDING`) is active.
        """
        allowed, reason, suppressed = self.can_wake(surprise=surprise, acc_alarm=acc_alarm)
        if not allowed:
            if suppressed:
                self.suppressed_by_acc_count += 1
            return StemCellWakeResult(
                woke=False,
                slot_id=None,
                reason=reason,
                delta_norm=0.0,
                suppressed_by_acc=suppressed,
            )

        slot_idx = self._select_slot(target_layer=target_layer, domain_tag=domain_tag)
        slot = self.slots[slot_idx]
        slot.active = True
        slot.target_layer = int(target_layer)
        slot.domain_tag = str(domain_tag)

        x_flat = x.detach().float().reshape(-1, self.in_features)
        y_flat = target_delta.detach().float().reshape(-1, self.out_features)
        param_dev = self.lora_A[slot_idx].device
        x_flat = x_flat.to(device=param_dev)
        y_flat = y_flat.to(device=param_dev)

        opt = torch.optim.SGD([self.lora_A[slot_idx], self.lora_B[slot_idx]], lr=float(lr))
        for _ in range(max(1, int(steps))):
            opt.zero_grad(set_to_none=True)
            pred = self.forward(x_flat, slot_idx)
            loss = F.mse_loss(pred, y_flat)
            loss.backward()
            opt.step()

        with torch.no_grad():
            batch_centroid = x_flat.mean(dim=0).to(device=self.centroids.device)
            if slot.usage_count == 0:
                self.centroids[slot_idx].copy_(batch_centroid)
            else:
                self.centroids[slot_idx].mul_(0.8).add_(batch_centroid, alpha=0.2)

        slot.usage_count += 1
        slot.cumulative_surprise += float(surprise)
        self.wake_events += 1
        d_norm = float(self.effective_delta_weight(slot_idx).norm().item())
        return StemCellWakeResult(
            woke=True,
            slot_id=slot_idx,
            reason=reason,
            delta_norm=d_norm,
            suppressed_by_acc=False,
        )

    def is_saturated(self, slot_idx: int) -> bool:
        slot = self.slots[slot_idx]
        if not slot.active or slot.usage_count < self.min_usage_for_promotion:
            return False
        d_norm = float(self.effective_delta_weight(slot_idx).norm().item())
        return d_norm >= self.saturation_norm_threshold

    def get_saturated_slots(self) -> List[int]:
        return [s.slot_id for s in self.slots if self.is_saturated(s.slot_id)]

    @torch.no_grad()
    def reset_slot(self, slot_idx: int) -> None:
        gen = torch.Generator().manual_seed(self._seed + slot_idx + 101 * (self.slots[slot_idx].promoted_count + 1))
        self.lora_A[slot_idx].copy_(
            torch.randn((self.rank, self.in_features), generator=gen).to(
                device=self.lora_A[slot_idx].device, dtype=self.lora_A[slot_idx].dtype
            )
            * (1.0 / (self.in_features ** 0.5))
        )
        self.lora_B[slot_idx].zero_()
        self.centroids[slot_idx].zero_()
        slot = self.slots[slot_idx]
        slot.active = False
        slot.usage_count = 0
        slot.cumulative_surprise = 0.0
        slot.domain_tag = ""
        slot.promoted_count += 1


@dataclass
class MemoryRoutingDecision:
    primary_timescale: MemoryTimescale
    activated_timescales: List[MemoryTimescale]
    triples_ingested: int = 0
    hebbian_updated: bool = False
    stem_cell_result: Optional[StemCellWakeResult] = None
    skill_receipt: Optional[CompilationReceipt] = None
    cortical_ffn_updated: bool = False
    reason: str = ""


class MemoryRoutingController:
    """
    4-Timescale Unified Memory Routing Contract:
      1. Declarative Facts (`GHOST_FACT` / `RETRIEVE_FACT`) -> strictly routed to `HippoRagMemory`
         with ZERO cortical FFN / stem-cell updates.
      2. Within-Session Shifts -> bounded `HebbianRouterEligibility` fast trace.
      3. High-Surprise Novel Reasoning -> `NascentStemCellLoRAPool` (strictly suppressed whenever
         `AccGhostMonitor` raises `RETRIEVE_FACT`, `EXECUTE_CALC`, or `DUAL_GROUNDING`).
      4. Verified 4+ Step Workflows -> `CerebellarSkillCompiler`.
    """

    def __init__(
        self,
        hipporag: HippoRagMemory,
        hebbian: HebbianRouterEligibility,
        stem_cell_pool: NascentStemCellLoRAPool,
        skill_compiler: Optional[CerebellarSkillCompiler] = None,
        acc_monitor: Optional[AccGhostMonitor] = None,
        *,
        min_workflow_steps: int = 4,
    ) -> None:
        self.hipporag = hipporag
        self.hebbian = hebbian
        self.stem_cell_pool = stem_cell_pool
        self.skill_compiler = skill_compiler
        self.acc_monitor = acc_monitor
        self.min_workflow_steps = int(min_workflow_steps)

    def route_episode(
        self,
        *,
        surprise: float = 0.0,
        acc_alarm: Optional[NociceptiveAlarm] = None,
        is_declarative_fact: bool = False,
        verified_triples: Optional[Sequence[KnowledgeTriple]] = None,
        router_layer_idx: int = 0,
        router_probs: Optional[torch.Tensor] = None,
        verified: bool = True,
        novel_x: Optional[torch.Tensor] = None,
        novel_target_delta: Optional[torch.Tensor] = None,
        domain_tag: str = "novel_reasoning",
        verified_workflow_steps: Optional[Sequence[VerifiedToolStep]] = None,
        workflow_skill_name: Optional[str] = None,
        workflow_python_source: Optional[str] = None,
        workflow_golden_io: Optional[List[Tuple[Dict[str, Any], Any]]] = None,
    ) -> MemoryRoutingDecision:
        effective_alarm = acc_alarm
        if effective_alarm is None and self.acc_monitor is not None:
            effective_alarm = self.acc_monitor.evaluate_alarm()

        activated: List[MemoryTimescale] = []
        triples_ingested = 0
        hebbian_updated = False
        stem_res: Optional[StemCellWakeResult] = None
        skill_receipt: Optional[CompilationReceipt] = None
        cortical_ffn_updated = False
        reasons: List[str] = []

        # Timescale 1: Declarative Facts (GHOST_FACT) -> strictly HippoRAG, zero cortical FFN updates
        is_fact_route = (
            is_declarative_fact
            or (effective_alarm is not None and effective_alarm.kind == AlarmKind.RETRIEVE_FACT)
            or bool(verified_triples)
        )
        if is_fact_route and verified_triples:
            for triple in verified_triples:
                if self.hipporag.ingest_triple(triple):
                    triples_ingested += 1
            activated.append(MemoryTimescale.HIPPORAG_DECLARATIVE)
            reasons.append(f"hipporag_ingested={triples_ingested}")

        # Timescale 4: Verified 4+ Step Workflows -> CerebellarSkillCompiler
        if (
            verified
            and verified_workflow_steps is not None
            and len(verified_workflow_steps) >= self.min_workflow_steps
            and self.skill_compiler is not None
        ):
            skill_receipt = self.skill_compiler.compile_from_verified_trace(
                verified_workflow_steps,
                min_steps=self.min_workflow_steps,
                tool_name=workflow_skill_name,
                python_fn_source=workflow_python_source,
                golden_io_cases=workflow_golden_io,
            )
            activated.append(MemoryTimescale.CEREBELLAR_SKILL)
            reasons.append(f"cerebellar_compiled={skill_receipt.accepted}")

        # Timescale 2: Within-Session Shifts -> HebbianRouterEligibility
        if router_probs is not None:
            self.hebbian.update(router_layer_idx, router_probs, verified=verified)
            hebbian_updated = True
            activated.append(MemoryTimescale.HEBBIAN_ELIGIBILITY)
            reasons.append(f"hebbian_layer={router_layer_idx}")

        # Timescale 3: High-Surprise Novel Reasoning -> NascentStemCellLoRAPool
        # Strictly suppressed for declarative facts OR any ACC Ghost alarm!
        if novel_x is not None and novel_target_delta is not None:
            if is_declarative_fact:
                self.stem_cell_pool.suppressed_by_acc_count += 1
                stem_res = StemCellWakeResult(
                    woke=False,
                    slot_id=None,
                    reason="SUPPRESSED_DECLARATIVE_FACT_TO_HIPPORAG",
                    delta_norm=0.0,
                    suppressed_by_acc=True,
                )
                reasons.append(stem_res.reason)
            else:
                stem_res = self.stem_cell_pool.wake_and_adapt(
                    novel_x,
                    novel_target_delta,
                    surprise=surprise,
                    acc_alarm=effective_alarm,
                    target_layer=router_layer_idx,
                    domain_tag=domain_tag,
                )
                if stem_res.woke:
                    cortical_ffn_updated = True
                    activated.append(MemoryTimescale.STEM_CELL_LORA)
                reasons.append(stem_res.reason)

        # Resolve primary timescale priority
        if is_declarative_fact:
            primary = MemoryTimescale.HIPPORAG_DECLARATIVE
        elif MemoryTimescale.CEREBELLAR_SKILL in activated:
            primary = MemoryTimescale.CEREBELLAR_SKILL
        elif MemoryTimescale.STEM_CELL_LORA in activated:
            primary = MemoryTimescale.STEM_CELL_LORA
        elif MemoryTimescale.HIPPORAG_DECLARATIVE in activated:
            primary = MemoryTimescale.HIPPORAG_DECLARATIVE
        elif MemoryTimescale.HEBBIAN_ELIGIBILITY in activated:
            primary = MemoryTimescale.HEBBIAN_ELIGIBILITY
        else:
            primary = MemoryTimescale.NOOP_SUPPRESSED

        return MemoryRoutingDecision(
            primary_timescale=primary,
            activated_timescales=activated,
            triples_ingested=triples_ingested,
            hebbian_updated=hebbian_updated,
            stem_cell_result=stem_res,
            skill_receipt=skill_receipt,
            cortical_ffn_updated=cortical_ffn_updated,
            reason="; ".join(reasons) if reasons else "no_route_triggered",
        )


@dataclass
class SleepReplayTrace:
    layer_key: str
    inputs: torch.Tensor               # [N, d_in]
    targets: torch.Tensor              # [N, d_out]
    verify_status: str = "PASS"        # Must be strictly "PASS" to replay!
    brain_v1_text: Optional[str] = None
    prompt: str = ""


@dataclass
class NullSpaceLtpReport:
    traces_replayed: int
    traces_rejected_unverified: int
    updated_layers: List[str]
    max_orthogonality_residual: float
    delta_norms: Dict[str, float]


class NullSpaceSleepConsolidator:
    """
    DualGPM Null-Space Sleep LTP Consolidator (per `liangyanshuo/InfLoRA`).

    1. Caches principal input directions `U_l` (top-k SVD basis) of `D_reason` calibration activations.
    2. Replays ONLY `verify status="PASS"` traces during Sleep.
    3. Projects every cortical weight delta strictly orthogonal to `U_l`:
           Delta_W_safe = Delta_W @ (I - U_l @ U_l.T)
       guaranteeing near-zero forgetting KL on `D_reason` vs. naive continual SGD.
    """

    def __init__(self, *, energy_threshold: float = 0.95) -> None:
        if not (0.0 < energy_threshold <= 1.0):
            raise ValueError(f"energy_threshold must be in (0, 1], got {energy_threshold}.")
        self.energy_threshold = float(energy_threshold)
        self.basis_U: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def fit_calibration_subspace(
        self,
        layer_key: str,
        activations: torch.Tensor,
        *,
        energy_threshold: Optional[float] = None,
        max_rank: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Extracts orthonormal principal input directions `U_l` of shape `[d_in, k]`
        from `D_reason` calibration activations `X_l` (`[..., d_in]`).
        """
        x = activations.detach().float().reshape(-1, activations.shape[-1])
        if x.shape[0] == 0:
            raise ValueError("Calibration activations must have at least 1 sample.")
        _u_left, s_vals, vh = torch.linalg.svd(x, full_matrices=False)
        energies = s_vals.pow(2)
        total_energy = float(energies.sum().item())
        thresh = self.energy_threshold if energy_threshold is None else float(energy_threshold)

        if total_energy <= 1e-12:
            k = 1
        else:
            cum = torch.cumsum(energies, dim=0) / total_energy
            above = torch.nonzero(cum >= thresh, as_tuple=False)
            k = int(above[0].item()) + 1 if above.numel() > 0 else len(s_vals)

        d_in = x.shape[-1]
        if max_rank is not None:
            k = min(k, int(max_rank))
        k = max(1, min(k, len(s_vals), d_in))

        u_basis = vh[:k, :].T.contiguous()  # [d_in, k]
        self.basis_U[layer_key] = u_basis
        return u_basis

    @torch.no_grad()
    def project_delta(self, layer_key: str, delta_w: torch.Tensor) -> torch.Tensor:
        """
        Projects `Delta_W` (`[d_out, d_in]`) into the exact null space of `U_l`:
            Delta_W_safe = Delta_W @ (I - U_l @ U_l.T)
        """
        if layer_key not in self.basis_U:
            return delta_w.clone()
        u_l = self.basis_U[layer_key].to(device=delta_w.device, dtype=torch.float32)
        dw_f = delta_w.float()
        proj_component = (dw_f @ u_l) @ u_l.T
        dw_safe = dw_f - proj_component
        return dw_safe.to(dtype=delta_w.dtype)

    @staticmethod
    def is_verified_pass_trace(trace: SleepReplayTrace) -> bool:
        if str(trace.verify_status).strip().upper() != "PASS":
            return False
        if trace.brain_v1_text is not None:
            if _VERIFY_FAIL_RE.search(trace.brain_v1_text):
                return False
            if not _VERIFY_PASS_RE.search(trace.brain_v1_text):
                return False
        return True

    def consolidate_sleep_traces(
        self,
        target_modules: Dict[str, nn.Linear],
        traces: Sequence[SleepReplayTrace],
        *,
        lr: float = 0.05,
        steps_per_trace: int = 1,
        use_null_space_projection: bool = True,
    ) -> NullSpaceLtpReport:
        """
        Replays ONLY `verify status="PASS"` traces onto `target_modules`, projecting
        each weight update orthogonal to `D_reason` basis `U_l`.
        """
        replayed = 0
        rejected = 0
        updated_layers: set[str] = set()
        max_ortho_res = 0.0
        delta_norms: Dict[str, float] = {}

        for trace in traces:
            if not self.is_verified_pass_trace(trace):
                rejected += 1
                continue
            mod = target_modules.get(trace.layer_key)
            if mod is None:
                rejected += 1
                continue

            replayed += 1
            updated_layers.add(trace.layer_key)
            w_dev = mod.weight.device
            w_dtype = mod.weight.dtype
            x = trace.inputs.detach().to(device=w_dev, dtype=torch.float32)
            y = trace.targets.detach().to(device=w_dev, dtype=torch.float32)

            accum_delta = torch.zeros_like(mod.weight, dtype=torch.float32)
            for _ in range(max(1, int(steps_per_trace))):
                w_cur = mod.weight.detach().float()
                pred = F.linear(x, w_cur)
                err = pred - y  # [N, d_out]
                # Gradient of 0.5/N * ||W x - y||^2 wrt W is (err.T @ x) / N
                grad_w = (err.T @ x) / float(max(x.shape[0], 1))
                raw_delta = -float(lr) * grad_w
                if use_null_space_projection and trace.layer_key in self.basis_U:
                    safe_delta = self.project_delta(trace.layer_key, raw_delta)
                    u_l = self.basis_U[trace.layer_key].to(device=w_dev, dtype=torch.float32)
                    res_num = float((safe_delta @ u_l).norm().item())
                    res_den = float(raw_delta.norm().item()) + 1e-12
                    max_ortho_res = max(max_ortho_res, res_num / res_den)
                else:
                    safe_delta = raw_delta
                with torch.no_grad():
                    mod.weight.add_(safe_delta.to(dtype=w_dtype))
                accum_delta.add_(safe_delta)

            delta_norms[trace.layer_key] = delta_norms.get(trace.layer_key, 0.0) + float(accum_delta.norm().item())

        return NullSpaceLtpReport(
            traces_replayed=replayed,
            traces_rejected_unverified=rejected,
            updated_layers=sorted(updated_layers),
            max_orthogonality_residual=max_ortho_res,
            delta_norms=delta_norms,
        )

    @staticmethod
    @torch.no_grad()
    def compute_forgetting_kl(
        logits_before: torch.Tensor,
        logits_after: torch.Tensor,
    ) -> float:
        """Computes mean forward KL(p_before || p_after) across `D_reason` calibration outputs."""
        log_p = F.log_softmax(logits_before.detach().float(), dim=-1)
        log_q = F.log_softmax(logits_after.detach().float(), dim=-1)
        kl = F.kl_div(log_q, log_p, reduction="batchmean", log_target=True)
        return float(max(0.0, kl.item()))


@dataclass
class MitosisReport:
    promoted: bool
    layer_idx: int
    stem_slot_id: int
    born_expert_id: Optional[int]
    evicted_expert_id: Optional[int]
    active_count_before: int
    active_count_after: int
    svd_rank_used: int
    reason: str


class HomeostaticSvdMitosis:
    """
    Homeostatic SVD Neurogenesis:
      Promotes a saturated rank-8 stem-cell LoRA into a vacant `GHOST_IDLE` slot via SVD mitosis,
      paired with homeostatic CHAP eviction of the lowest-saliency non-`SUPER`/non-`outlier`
      active expert so total active routed expert count remains strictly constant within VRAM budget.
    """

    @torch.no_grad()
    def promote_stem_cell(
        self,
        laminar_mask: BrodmannLaminarMask,
        layer_idx: int,
        stem_pool: NascentStemCellLoRAPool,
        slot_idx: int,
        *,
        moe_block: Optional[nn.Module] = None,
        require_saturated: bool = True,
    ) -> MitosisReport:
        spec = laminar_mask.layers.get(layer_idx)
        if spec is None:
            return MitosisReport(
                promoted=False,
                layer_idx=layer_idx,
                stem_slot_id=slot_idx,
                born_expert_id=None,
                evicted_expert_id=None,
                active_count_before=0,
                active_count_after=0,
                svd_rank_used=0,
                reason=f"layer {layer_idx} not found in laminar_mask",
            )

        active_before = len(spec.active_experts)
        if require_saturated and not stem_pool.is_saturated(slot_idx):
            return MitosisReport(
                promoted=False,
                layer_idx=layer_idx,
                stem_slot_id=slot_idx,
                born_expert_id=None,
                evicted_expert_id=None,
                active_count_before=active_before,
                active_count_after=active_before,
                svd_rank_used=0,
                reason="stem cell slot is not yet saturated",
            )

        if not spec.ghost_dormant_experts:
            return MitosisReport(
                promoted=False,
                layer_idx=layer_idx,
                stem_slot_id=slot_idx,
                born_expert_id=None,
                evicted_expert_id=None,
                active_count_before=active_before,
                active_count_after=active_before,
                svd_rank_used=0,
                reason="no vacant GHOST_IDLE slot available",
            )

        protected = set(spec.super_experts) | set(spec.outlier_experts)
        evictable = [eid for eid in spec.active_experts if eid not in protected]
        if not evictable:
            return MitosisReport(
                promoted=False,
                layer_idx=layer_idx,
                stem_slot_id=slot_idx,
                born_expert_id=None,
                evicted_expert_id=None,
                active_count_before=active_before,
                active_count_after=active_before,
                svd_rank_used=0,
                reason="no evictable non-SUPER/non-outlier expert available",
            )

        # Select lowest CHAP saliency evictable expert and first vacant GHOST_IDLE slot
        def _chap_score(eid: int) -> float:
            if 0 <= eid < len(spec.chap_scores):
                return float(spec.chap_scores[eid])
            return 0.0

        evict_id = min(evictable, key=lambda eid: (_chap_score(eid), eid))
        born_id = spec.ghost_dormant_experts[0]

        delta_w = stem_pool.effective_delta_weight(slot_idx).float()  # [H_out, H_in]
        u_svd, s_vals, vh_svd = torch.linalg.svd(delta_w, full_matrices=False)
        nonzero_mask = s_vals > 1e-8
        eff_rank = int(nonzero_mask.sum().item())
        eff_rank = max(1, min(eff_rank, stem_pool.rank, len(s_vals)))

        # Synthesize SVD-born SwiGLU expert weights if an MoE block is attached
        if moe_block is not None and hasattr(moe_block, "experts") and hasattr(moe_block, "gate"):
            experts = getattr(moe_block, "experts")
            gate = getattr(moe_block, "gate")
            if isinstance(experts, nn.ModuleList) and 0 <= born_id < len(experts):
                born_exp = experts[born_id]
                if (
                    hasattr(born_exp, "up_proj")
                    and hasattr(born_exp, "gate_proj")
                    and hasattr(born_exp, "down_proj")
                ):
                    moe_inter, hidden_in = born_exp.up_proj.weight.shape
                    hidden_out = born_exp.down_proj.weight.shape[0]
                    if hidden_in == delta_w.shape[1] and hidden_out == delta_w.shape[0]:
                        r_use = min(eff_rank, moe_inter)
                        sqrt_s = torch.sqrt(s_vals[:r_use].clamp_min(1e-8))
                        up_mat = torch.zeros_like(born_exp.up_proj.weight, dtype=torch.float32)
                        gate_mat = torch.zeros_like(born_exp.gate_proj.weight, dtype=torch.float32)
                        down_mat = torch.zeros_like(born_exp.down_proj.weight, dtype=torch.float32)

                        up_mat[:r_use, :] = sqrt_s.unsqueeze(-1) * vh_svd[:r_use, :]
                        # Align gate_proj so SiLU(gate(x)) stays strongly active along principal directions
                        gate_mat[:r_use, :] = vh_svd[:r_use, :]
                        down_mat[:, :r_use] = u_svd[:, :r_use] * sqrt_s.unsqueeze(0)

                        born_exp.up_proj.weight.copy_(
                            up_mat.to(device=born_exp.up_proj.weight.device, dtype=born_exp.up_proj.weight.dtype)
                        )
                        born_exp.gate_proj.weight.copy_(
                            gate_mat.to(device=born_exp.gate_proj.weight.device, dtype=born_exp.gate_proj.weight.dtype)
                        )
                        born_exp.down_proj.weight.copy_(
                            down_mat.to(device=born_exp.down_proj.weight.device, dtype=born_exp.down_proj.weight.dtype)
                        )
                        eff_rank = r_use

                # Update born slot router vector toward stem cell centroid at active scale
                centroid = stem_pool.centroids[slot_idx].float()
                if centroid.norm().item() > 1e-8 and gate.weight.shape[1] == centroid.shape[0]:
                    active_norms = gate.weight[spec.active_experts].float().norm(dim=-1)
                    target_norm = float(active_norms.median().item()) if active_norms.numel() > 0 else 1.0
                    new_router_vec = F.normalize(centroid, dim=0) * target_norm
                    gate.weight[born_id].copy_(
                        new_router_vec.to(device=gate.weight.device, dtype=gate.weight.dtype)
                    )

        # Atomic homeostatic 1-for-1 swap preserving strict constant active expert count
        spec.ghost_dormant_experts.remove(born_id)
        spec.active_experts.remove(evict_id)
        spec.active_experts.append(born_id)
        spec.active_experts.sort()
        spec.ghost_dormant_experts.append(evict_id)
        spec.ghost_dormant_experts.sort()

        if 0 <= born_id < len(spec.chap_scores) and 0 <= evict_id < len(spec.chap_scores):
            spec.chap_scores[born_id] = max(float(spec.chap_scores[evict_id]) + 0.1, float(delta_w.norm().item()))

        stem_pool.reset_slot(slot_idx)
        active_after = len(spec.active_experts)

        return MitosisReport(
            promoted=True,
            layer_idx=layer_idx,
            stem_slot_id=slot_idx,
            born_expert_id=born_id,
            evicted_expert_id=evict_id,
            active_count_before=active_before,
            active_count_after=active_after,
            svd_rank_used=eff_rank,
            reason="PROMOTED_WITH_HOMEOSTATIC_EVICTION",
        )
