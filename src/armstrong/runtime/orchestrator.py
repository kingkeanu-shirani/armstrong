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
from armstrong.subcortical.acc_ghost_monitor import (
    AccGhostMonitor,
    AlarmKind,
    NociceptiveAlarm,
    compute_router_weights_sha256,
)
from armstrong.subcortical.basal_router import ActionMode, BasalGangliaRouter, RoutingAction
from armstrong.subcortical.mtp_free_energy import FreeEnergyReading, MtpFreeEnergyMonitor
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate


@dataclass
class CognitiveTurnTrace:
    alarm: NociceptiveAlarm
    free_energy: FreeEnergyReading
    routing_action: RoutingAction
    tool_observations: List[str]
    amygdala_salience: float = 0.0
    astrocyte_break_loop: bool = False


class ArmstrongBrainOrchestrator:
    """
    Core runtime orchestrator tying together:
      Cortex (Pruned Qwen3.6 MoE) <-> Optional ACC Ghost Monitor (off by default)
      <-> NEXTN Free Energy <-> Basal Ganglia Router <-> Thalamus Gate
      <-> Hippocampus (HippoRAG) <-> Cerebellum MCP.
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

        # Issue 1.1 / 1.3 / 1.4: ACC Ghost monitor is OFF by default.
        # When enabled, require a validated calibrated threshold file matching loaded router weights.
        self.acc: Optional[AccGhostMonitor] = None
        if bool(getattr(cfg.subcortical, "acc_ghost_enabled", False)):
            thresh_path = getattr(cfg.subcortical, "acc_ghost_thresholds_path", None)
            if not thresh_path:
                raise ValueError(
                    "acc_ghost_enabled=True requires cfg.subcortical.acc_ghost_thresholds_path "
                    "pointing to a calibrated threshold JSON file."
                )
            router_sha = compute_router_weights_sha256(substrate)
            self.acc = AccGhostMonitor.from_threshold_file(
                laminar_mask=laminar_mask,
                thresholds_path=thresh_path,
                expected_router_weights_sha256=router_sha,
                block_post_obs_refire=True,
            )

        self.mask_runtime = CaleMoEMaskRuntime(laminar_mask=laminar_mask, acc_monitor=self.acc)
        self.mtp_monitor = MtpFreeEnergyMonitor(
            kl_threshold=cfg.subcortical.kl_ignition_threshold,
            entropy_threshold=cfg.subcortical.entropy_spike_threshold,
        )
        self.thalamus = ThalamusSensoryGate(
            max_chars=cfg.subcortical.max_observation_tokens * 4,
            enable_prefill_skip=bool(cfg.subcortical.enable_late_layer_prefill_skip),
            skip_layer_range=cfg.subcortical.prefill_skip_layer_range,
        )
        self.basal = BasalGangliaRouter()
        self.hipporag = HippoRagMemory(
            damping=cfg.memory.ppr_damping,
            top_k=cfg.memory.top_k_nodes,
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

        # Opt-in Brain Layout 4.0 subcortical modules (disabled by default)
        self.dentate_gyrus: Optional[Any] = None
        self.episodic_buffer: Optional[Any] = None
        self.amygdala: Optional[Any] = None
        self.astrocyte: Optional[Any] = None
        self.basal_ganglia_gate: Optional[Any] = None

        b4_cfg = getattr(cfg, "brain4", None)
        if b4_cfg is not None and bool(getattr(b4_cfg, "enable_brain_layout_4", False)):
            from armstrong.subcortical.amygdala_salience import (
                AmygdalaSalienceConfig,
                AmygdalaSalienceMonitor,
            )
            from armstrong.subcortical.astrocyte_switchboard import (
                AstrocyteConfig,
                AstrocyteContextualSwitchboard,
            )
            from armstrong.subcortical.basal_ganglia_gate import BasalGangliaGate
            from armstrong.subcortical.dentate_gyrus import (
                DentateGyrusConfig,
                DentateGyrusSeparator,
            )
            from armstrong.subcortical.hippocampal_consolidation import (
                HippocampalEpisodicBuffer,
            )

            self.dentate_gyrus = DentateGyrusSeparator(
                DentateGyrusConfig(
                    expansion_factor=int(b4_cfg.dg_expansion_factor),
                    sparsity_k=int(b4_cfg.dg_sparsity_k),
                    seed=int(cfg.seed),
                )
            )
            self.episodic_buffer = HippocampalEpisodicBuffer(dentate_gyrus=self.dentate_gyrus)
            self.amygdala = AmygdalaSalienceMonitor(
                AmygdalaSalienceConfig(
                    escalation_threshold=float(b4_cfg.amygdala_escalation_threshold),
                )
            )
            self.astrocyte = AstrocyteContextualSwitchboard(
                AstrocyteConfig(
                    futility_break_threshold=float(b4_cfg.astrocyte_futility_threshold),
                    min_persist_steps=int(b4_cfg.astrocyte_min_persist_steps),
                )
            )
            self.basal_ganglia_gate = BasalGangliaGate(router=self.basal)

        self.substrate.attach_router_hooks(
            interceptor=self.mask_runtime.make_router_interceptor()
        )

    def reset_episode(self) -> None:
        if self.acc is not None:
            self.acc.reset_episode()
        self._prev_mtp_logits = None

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
        if self.acc is not None:
            self.acc.reset_step()
        outputs = self.substrate.model(input_ids)
        if isinstance(outputs, dict):
            logits = outputs["logits"]
            mtp_logits = outputs.get("mtp_logits")
        else:
            logits = outputs.logits
            mtp_logits = getattr(outputs, "mtp_logits", None)

        if self.acc is not None:
            alarm = self.acc.evaluate_alarm()
        else:
            alarm = NociceptiveAlarm(
                kind=AlarmKind.NONE,
                peak_fact_mass=0.0,
                peak_calc_mass=0.0,
                trigger_layers=[],
                epistemic_hunger=0.0,
            )

        fe = self.mtp_monitor.measure(logits, self._prev_mtp_logits)
        self._prev_mtp_logits = mtp_logits

        compiled_tools = [
            name for name, spec in self.registry.get_specs().items() if spec.origin == "cerebellum_compiled"
        ]
        action = self.basal.decide(alarm=alarm, fe=fe, available_cerebellar_tools=compiled_tools)

        observations: List[str] = []
        if action.mode in (ActionMode.CALL_MEMORY_MCP, ActionMode.DUAL_TOOL_CHAIN) and query_text:
            raw_mem = str(self.registry.call("hipporag_query", query=query_text))
            if raw_mem:
                observations.append(self.thalamus.filter_tool_observation("hipporag_query", raw_mem))
            if raw_mem and not CerebellarSkillCompiler._is_error_output(raw_mem):
                self.verified_trace.append(
                    VerifiedToolStep(
                        tool_name="hipporag_query",
                        kwargs={"query": query_text},
                        output=raw_mem,
                    )
                )

        if action.mode in (ActionMode.CALL_CALC_MCP, ActionMode.DUAL_TOOL_CHAIN) and calc_expression:
            raw_calc = str(self.registry.call("sympy_calc", expression=calc_expression))
            if raw_calc:
                observations.append(self.thalamus.filter_tool_observation("sympy_calc", raw_calc))
            if raw_calc and not CerebellarSkillCompiler._is_error_output(raw_calc):
                self.verified_trace.append(
                    VerifiedToolStep(
                        tool_name="sympy_calc",
                        kwargs={"expression": calc_expression},
                        output=raw_calc,
                        python_expr=calc_expression,
                    )
                )

        # Issue 1.6: Block repeat firing on orchestrator.step unconditionally,
        # even when tool execution returned empty output or no tool args were provided.
        if self.acc is not None and alarm.kind != AlarmKind.NONE:
            self.acc.notify_obs_injected(alarm.kind)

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

        amy_salience = 0.0
        if self.amygdala is not None:
            amy_res = self.amygdala.assess(
                action_text=f"{query_text} {calc_expression or ''}".strip(),
                epistemic_hunger=alarm.epistemic_hunger,
                mtp_surprise=fe.variational_surprise,
                token_entropy=float(getattr(fe, "cortical_entropy", 0.0)),
            )
            amy_salience = float(amy_res.salience_score)
            if self.basal_ganglia_gate is not None and amy_res.force_d2_escalation:
                bg_dec = self.basal_ganglia_gate.arbitrate(
                    alarm, fe, available_cerebellar_tools=compiled_tools
                )
                _ = self.amygdala.escalate_basal_decision(bg_dec, amy_res)

        astro_broke = False
        if self.astrocyte is not None:
            step_key = f"{query_text[:32]}::{action.mode.value}::{len(self.verified_trace)}"
            astro_out = self.astrocyte.step(
                state_key=step_key,
                prediction_error=min(2.0, fe.variational_surprise),
                basal_signal=0.6 if len(observations) > 0 else 0.4,
                apical_signal=min(1.0, fe.kl_divergence),
                progressed=bool(observations),
                epistemic_hunger=alarm.epistemic_hunger,
            )
            astro_broke = bool(astro_out.break_loop)

        return CognitiveTurnTrace(
            alarm=alarm,
            free_energy=fe,
            routing_action=action,
            tool_observations=observations,
            amygdala_salience=amy_salience,
            astrocyte_break_loop=astro_broke,
        )
