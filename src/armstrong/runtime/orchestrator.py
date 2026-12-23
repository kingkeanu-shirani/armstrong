from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import torch

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cerebellum.skill_compiler import (
    CerebellarSkillCompiler,
    CompilationReceipt,
    VerifiedToolStep,
)
from armstrong.config import ArmstrongConfig
from armstrong.cortex.cale_mask_runtime import CaleMoEMaskRuntime
from armstrong.cortex.chap_surgery import BrodmannLaminarMask
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.memory.hipporag_graph import HippoRagMemory
from armstrong.memory.titans_adapter import TitansSurpriseMemory
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind, NociceptiveAlarm
from armstrong.subcortical.basal_router import ActionMode, BasalGangliaRouter, RoutingAction
from armstrong.subcortical.mtp_free_energy import FreeEnergyReading, MtpFreeEnergyMonitor
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate


@dataclass
class CognitiveTurnTrace:
    alarm: NociceptiveAlarm
    free_energy: FreeEnergyReading
    routing_action: RoutingAction
    tool_observations: List[str]
    titans_updated: bool


class ArmstrongBrainOrchestrator:
    """
    Full Neuromorphic Cognitive Loop tying together:
      Cortex (Pruned Qwen3.6 MoE) <-> ACC Ghost Monitor <-> NEXTN Free Energy
      <-> Basal Ganglia Router <-> Thalamus Gate <-> Hippocampus (Titans + HippoRAG) <-> Cerebellum MCP.
    """

    def __init__(
        self,
        cfg: ArmstrongConfig,
        substrate: CorticalSubstrate,
        laminar_mask: BrodmannLaminarMask,
        auto_compile_skills: bool = False,
    ) -> None:
        self.cfg = cfg
        self.substrate = substrate
        self.laminar_mask = laminar_mask
        self.auto_compile_skills = bool(auto_compile_skills)

        self.acc = AccGhostMonitor(
            laminar_mask=laminar_mask,
            tau_fact=cfg.subcortical.tau_fact_default,
            tau_calc=cfg.subcortical.tau_calc_default,
        )
        self.mask_runtime = CaleMoEMaskRuntime(laminar_mask=laminar_mask, acc_monitor=self.acc)
        self.mtp_monitor = MtpFreeEnergyMonitor(
            kl_threshold=cfg.subcortical.kl_ignition_threshold,
            entropy_threshold=cfg.subcortical.entropy_spike_threshold,
        )
        self.thalamus = ThalamusSensoryGate(
            max_chars=cfg.subcortical.max_observation_tokens * 4,
            enable_prefill_skip=cfg.subcortical.enable_late_layer_prefill_skip,
            skip_layer_range=cfg.subcortical.prefill_skip_layer_range,
        )
        self.basal = BasalGangliaRouter()
        self.hipporag = HippoRagMemory(
            damping=cfg.memory.ppr_damping,
            top_k=cfg.memory.top_k_nodes,
        )
        self.titans = TitansSurpriseMemory(
            hidden_size=cfg.substrate.hidden_size,
            rank=cfg.memory.adapter_rank,
            surprise_threshold=cfg.memory.surprise_write_threshold,
            base_decay=cfg.memory.base_forgetting_decay,
            fast_lr=cfg.memory.fast_lr,
        )
        self.registry = McpHotToolRegistry(hipporag=self.hipporag)
        self.compiler = CerebellarSkillCompiler(
            registry=self.registry,
            fuzz_trials=cfg.cerebellum.fuzz_examples,
        )
        self.verified_trace: List[VerifiedToolStep] = []
        self.compiled_skills: List[str] = []
        self._last_compiled_trace_len: int = 0
        self._prev_mtp_logits: Optional[torch.Tensor] = None

        # Wire non-destructive Cale mask + ACC Ghost Receptor hooks onto the substrate
        self.substrate.attach_router_hooks(interceptor=self.mask_runtime.make_router_interceptor())

    def compile_trace_skill(
        self,
        verified_steps: Optional[Sequence[Union[VerifiedToolStep, Dict[str, Any]]]] = None,
        *,
        min_steps: Optional[int] = None,
        tool_name: Optional[str] = None,
        description: Optional[str] = None,
        python_fn_source: Optional[str] = None,
        golden_io_cases: Optional[List[Tuple[Dict[str, Any], Any]]] = None,
        numeric_fuzz_arg_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
        invariant_checker: Optional[Callable[[Dict[str, Any], Any], bool]] = None,
    ) -> CompilationReceipt:
        steps = self.verified_trace if verified_steps is None else verified_steps
        resolved_min_steps = (
            self.cfg.cerebellum.min_verified_steps_to_compile if min_steps is None else min_steps
        )
        receipt = self.compiler.compile_from_verified_trace(
            steps,
            min_steps=resolved_min_steps,
            tool_name=tool_name,
            description=description,
            python_fn_source=python_fn_source,
            golden_io_cases=golden_io_cases,
            numeric_fuzz_arg_ranges=numeric_fuzz_arg_ranges,
            invariant_checker=invariant_checker,
        )
        if verified_steps is None:
            self._last_compiled_trace_len = len(self.verified_trace)
        if receipt.accepted and receipt.tool_name not in self.compiled_skills:
            self.compiled_skills.append(receipt.tool_name)
        return receipt

    @torch.no_grad()
    def step(
        self,
        input_ids: torch.Tensor,
        query_text: str = "",
        calc_expression: Optional[str] = None,
    ) -> CognitiveTurnTrace:
        self.acc.reset_step()
        outputs = self.substrate.model(input_ids)
        if isinstance(outputs, dict):
            logits = outputs["logits"]
            mtp_logits = outputs.get("mtp_logits")
            hidden = outputs.get("hidden_states")
        else:
            logits = outputs.logits
            mtp_logits = getattr(outputs, "mtp_logits", None)
            hidden = getattr(outputs, "hidden_states", None)

        alarm = self.acc.evaluate_alarm()
        fe = self.mtp_monitor.measure(logits, self._prev_mtp_logits)
        self._prev_mtp_logits = mtp_logits

        compiled_tools = [
            name for name, spec in self.registry.get_specs().items() if spec.origin == "cerebellum_compiled"
        ]
        action = self.basal.decide(alarm=alarm, fe=fe, available_cerebellar_tools=compiled_tools)

        observations: List[str] = []
        if action.mode in (ActionMode.CALL_MEMORY_MCP, ActionMode.DUAL_TOOL_CHAIN) and query_text:
            raw_mem = str(self.registry.call("hipporag_query", query=query_text))
            observations.append(self.thalamus.filter_tool_observation("hipporag_query", raw_mem))
            if not CerebellarSkillCompiler._is_error_output(raw_mem):
                self.verified_trace.append(
                    VerifiedToolStep(
                        tool_name="hipporag_query",
                        kwargs={"query": query_text},
                        output=raw_mem,
                    )
                )

        if action.mode in (ActionMode.CALL_CALC_MCP, ActionMode.DUAL_TOOL_CHAIN) and calc_expression:
            raw_calc = str(self.registry.call("sympy_calc", expression=calc_expression))
            observations.append(self.thalamus.filter_tool_observation("sympy_calc", raw_calc))
            if not CerebellarSkillCompiler._is_error_output(raw_calc):
                self.verified_trace.append(
                    VerifiedToolStep(
                        tool_name="sympy_calc",
                        kwargs={"expression": calc_expression},
                        output=raw_calc,
                        python_expr=calc_expression,
                    )
                )

        if (
            self.auto_compile_skills
            and len(self.verified_trace) >= self.cfg.cerebellum.min_verified_steps_to_compile
            and len(self.verified_trace) > self._last_compiled_trace_len
        ):
            receipt = self.compiler.compile_from_verified_trace(
                self.verified_trace,
                min_steps=self.cfg.cerebellum.min_verified_steps_to_compile,
            )
            self._last_compiled_trace_len = len(self.verified_trace)
            if receipt.accepted and receipt.tool_name not in self.compiled_skills:
                self.compiled_skills.append(receipt.tool_name)

        titans_wrote = False
        if isinstance(hidden, torch.Tensor):
            # Bind high-surprise cortical state transitions into Titans fast weights
            titans_wrote = self.titans.surprise_gated_write(
                query_state=hidden[:, 0:1, :],
                verified_target_state=hidden[:, -1:, :],
                surprise_score=max(fe.variational_surprise, alarm.epistemic_hunger * 3.0),
            )

        return CognitiveTurnTrace(
            alarm=alarm,
            free_energy=fe,
            routing_action=action,
            tool_observations=observations,
            titans_updated=titans_wrote,
        )
