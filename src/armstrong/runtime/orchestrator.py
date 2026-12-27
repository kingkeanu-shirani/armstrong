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


def build_omega_solver_hooks(
    response_cls: Optional[Callable[..., Any]] = None,
    *,
    alpha: float = 0.10,
    z3_timeout_ms: int = 800,
    enable_venn_abers_calibration: bool = True,
    trajectory_calibrator: Optional[Any] = None,
    promoted_capabilities: Optional[Dict[str, Any]] = None,
    enable_world_model_d2: bool = False,
    prefrontal_world_model: Optional[Any] = None,
    basal_ganglia_gate: Optional[Any] = None,
    trn_controller: Optional[Any] = None,
    recurrent_engine: Optional[Any] = None,
    sample_input_ids: Optional[Any] = None,
) -> Dict[str, Callable[..., Any]]:
    """
    Returns the surviving Phase-2/Gen-3 Omega solver hook dict for ``ArmstrongGauntletSolver``:
      - ``arc_solver``: D8 + Color-Bijection Symmetry Perspective Consensus (Track B)
      - ``env_solver``: Moore-machine FrontierGraph interactive explorer (Track B)
      - ``abductive_solver``: Symbolic CRT + Z3 abductive inverter (Track D W2)
      - ``repair_solver``: AST mutation + REX/symbolic multi-func repairer (Track D W2)
      - ``formal_solver``: Z3 Houdini + WONDA 3-obligation formal proof/invariant solver (RSI Gen-3)
      - ``epistemic_solver``: Split-conformal + HippoRAG falsifiability calibrator (Track D W1)

    When ``enable_venn_abers_calibration=True`` (default), wraps all 6 hooks with a strictly
    post-hoc ``HolisticTrajectoryCalibrator`` backed by ``InductiveVennAbersCalibrator``
    (never altering ``.answer``, ``.abstained``, or ``.action_history``).

    Explicitly omits the killed ``W3b_agg_skip`` verification-skipping heuristic.
    Pass ``response_cls=SolverResponse`` when invoking the AGI gauntlet.
    """
    from armstrong.experimental.ephemeral_ttt import GridRuleSymmetrySolver
    from armstrong.experimental.frontier_graph import FrontierGraph
    from armstrong.experimental.wildcard_mechanisms import build_wildcard_solver_bundle

    arc_hook = GridRuleSymmetrySolver(use_perspective_consensus=True).as_arc_solver(
        response_cls=response_cls
    )
    env_hook = FrontierGraph.as_env_solver(
        response_cls=response_cls,
        enable_world_model_d2=enable_world_model_d2,
        prefrontal_world_model=prefrontal_world_model,
        basal_ganglia_gate=basal_ganglia_gate,
        trn_controller=trn_controller,
        recurrent_engine=recurrent_engine,
        sample_input_ids=sample_input_ids,
    )
    bundle = build_wildcard_solver_bundle(
        response_factory=response_cls,
        alpha=alpha,
        z3_timeout_ms=z3_timeout_ms,
    )
    w1 = bundle["w1_conformal_epistemic"]
    w2 = bundle["w2_symbolic_abductive_repair"]
    formal = bundle["formal_houdini_z3"]
    hooks: Dict[str, Callable[..., Any]] = {
        "arc_solver": arc_hook,
        "env_solver": env_hook,
        "abductive_solver": w2.solve_abductive_task,
        "repair_solver": w2.solve_repair_task,
        "formal_solver": formal.solve_formal_task,
        "epistemic_solver": w1.solve_epistemic_task,
    }
    if promoted_capabilities:
        from armstrong.experimental.frontier_rsi_hooks import wrap_omega_hooks_with_promoted_capabilities

        hooks = wrap_omega_hooks_with_promoted_capabilities(
            hooks,
            promoted_capabilities=promoted_capabilities,
            response_cls=response_cls,
        )
    if enable_venn_abers_calibration:
        from armstrong.experimental.venn_abers_calibration import HolisticTrajectoryCalibrator

        cal = (
            trajectory_calibrator
            if trajectory_calibrator is not None
            else HolisticTrajectoryCalibrator()
        )
        track_map = {
            "arc_solver": "arc_fluid_grid",
            "env_solver": "interactive_frontier_env",
            "abductive_solver": "abductive_program_inversion",
            "repair_solver": "multi_func_code_repair",
            "formal_solver": "formal_proof_unsat",
            "epistemic_solver": "epistemic_nociception_traps",
        }
        hooks = {
            k: cal.wrap_solver_hook(fn, track_name=track_map[k])
            for k, fn in hooks.items()
        }
    return hooks


@dataclass
class CognitiveTurnTrace:
    alarm: NociceptiveAlarm
    free_energy: FreeEnergyReading
    routing_action: RoutingAction
    tool_observations: List[str]
    titans_updated: bool
    amygdala_salience: float = 0.0
    astrocyte_break_loop: bool = False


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

        # Optional Phase-2 Omega subsystems (strictly opt-in via cfg.omega)
        self.case_router: Optional[Any] = None
        self.recurrent_engine: Optional[Any] = None
        self.inplace_ttt: Optional[Any] = None
        self.fast_weight_coord: Optional[Any] = None
        self.memory_router: Optional[Any] = None
        self.conformal_calibrator: Optional[Any] = None
        self.varentropy_gate: Optional[Any] = None

        omega = getattr(cfg, "omega", None)
        if omega is not None:
            enable_all = bool(getattr(omega, "enable_omega", False))
            if enable_all or bool(getattr(omega, "enable_case_dynamic_k", False)):
                from armstrong.experimental.case_dynamic_k import CaseDynamicKConfig, CaseDynamicKRouter

                self.case_router = CaseDynamicKRouter(
                    CaseDynamicKConfig(
                        k_min=int(omega.case_k_min),
                        k_max=int(omega.case_k_max),
                        eta_case=float(omega.case_eta),
                        seed=int(cfg.seed),
                    )
                )
            if enable_all or bool(getattr(omega, "enable_recurrent_depth", False)):
                from armstrong.experimental.recurrent_depth import MacroBlockRecurrentDepthEngine

                self.recurrent_engine = MacroBlockRecurrentDepthEngine(
                    model=self.substrate.model,
                    layer_range=tuple(omega.recurrent_layer_range),
                    max_unrolls=int(omega.recurrent_max_steps),
                    tau_halt=float(omega.recurrent_halt_kl),
                )
            if enable_all or bool(getattr(omega, "enable_ephemeral_ttt", False)):
                from armstrong.experimental.ephemeral_ttt import (
                    InPlaceTTTAdapter,
                    UnifiedFastWeightCoordinator,
                )

                self.inplace_ttt = InPlaceTTTAdapter(
                    hidden_size=int(cfg.substrate.hidden_size),
                    rank=int(cfg.memory.adapter_rank),
                )
                self.fast_weight_coord = UnifiedFastWeightCoordinator(
                    titans=self.titans,
                    ttt=self.inplace_ttt,
                )
            if enable_all or bool(getattr(omega, "enable_null_space_plasticity", False)):
                from armstrong.experimental.cortical_plasticity import (
                    HebbianRouterEligibility,
                    MemoryRoutingController,
                    NascentStemCellLoRAPool,
                )

                hebbian = HebbianRouterEligibility(
                    num_layers=int(laminar_mask.num_layers),
                    num_experts=int(laminar_mask.num_experts_per_layer),
                )
                stem_pool = NascentStemCellLoRAPool(
                    in_features=int(cfg.substrate.hidden_size),
                    out_features=int(cfg.substrate.hidden_size),
                    seed=int(cfg.seed),
                )
                self.memory_router = MemoryRoutingController(
                    hipporag=self.hipporag,
                    hebbian=hebbian,
                    stem_cell_pool=stem_pool,
                    skill_compiler=self.compiler,
                    acc_monitor=self.acc,
                    min_workflow_steps=int(cfg.cerebellum.min_verified_steps_to_compile),
                )
            if enable_all or bool(getattr(omega, "enable_conformal_epistemic", False)):
                from armstrong.experimental.wildcard_mechanisms import ConformalEpistemicCalibrator

                self.conformal_calibrator = ConformalEpistemicCalibrator()
            if enable_all or bool(getattr(omega, "enable_varentropy_deepconf", False)):
                from armstrong.experimental.wildcard_mechanisms import VarentropyDeepConfGate

                self.varentropy_gate = VarentropyDeepConfGate()

        # Optional v0.7.0 Brain Layout 2.0 subsystems (strictly opt-in via cfg.connectome)
        self.connectome: Optional[Any] = None
        self.trn_controller: Optional[Any] = None
        self.matryoshka_runtime: Optional[Any] = None
        self.ridge_compensator: Optional[Any] = None

        conn_cfg = getattr(cfg, "connectome", None)
        enable_c3d = bool(conn_cfg is not None and getattr(conn_cfg, "enable_connectome_3d", False))
        enable_mat = bool(conn_cfg is not None and getattr(conn_cfg, "enable_matryoshka_slicing", False))
        enable_ridge = bool(conn_cfg is not None and getattr(conn_cfg, "enable_ridge_compensation", False))

        if enable_c3d:
            from armstrong.experimental.connectome_3d import (
                Connectome3DTopology,
                ThalamicGainConfig,
                ThalamicGainMode,
                ThalamicReticularController,
            )

            num_e = int(laminar_mask.num_experts_per_layer)
            router_weights: Dict[int, torch.Tensor] = {}
            ghost_rw = getattr(self.substrate, "ghost_router_weights", None)
            if isinstance(ghost_rw, dict):
                for l_idx, w in ghost_rw.items():
                    if isinstance(w, torch.Tensor) and w.ndim == 2 and int(w.shape[0]) == num_e:
                        router_weights[int(l_idx)] = w.detach().clone()
            for l_idx, _mlp, gate in self.substrate.discover_moe_blocks():
                if l_idx in router_weights:
                    continue
                w = getattr(gate, "weight", None)
                if isinstance(w, torch.Tensor) and w.ndim == 2 and int(w.shape[0]) == num_e:
                    router_weights[int(l_idx)] = w.detach().clone()

            self.connectome = Connectome3DTopology.from_laminar_mask(
                laminar_mask,
                router_weights=router_weights if router_weights else None,
                seed=int(cfg.seed),
            )
            gain_cfg = ThalamicGainConfig(
                tau_core=float(conn_cfg.tau_core),
                tau_matrix=float(conn_cfg.tau_matrix),
                beta_trn_core=float(conn_cfg.trn_beta_core),
                beta_trn_matrix=float(conn_cfg.trn_beta_matrix),
            )
            self.trn_controller = ThalamicReticularController(
                topology=self.connectome,
                config=gain_cfg,
                mode=ThalamicGainMode(str(conn_cfg.default_thalamic_mode)),
                cale_mask_runtime=self.mask_runtime,
                acc_monitor=self.acc,
            )

        if enable_mat:
            from armstrong.experimental.matryoshka_slicing import (
                MatryoshkaSliceRuntime,
                MatryoshkaSliceTier,
            )

            lobe_map: Optional[Dict[int, Dict[str, List[int]]]] = None
            if self.connectome is not None:
                from armstrong.experimental.connectome_3d import PLASTIC_LOBES

                lobe_map = {
                    int(l_idx): {
                        lb.value: self.connectome.unlocked_experts_in_lobe(l_idx, lb)
                        for lb in PLASTIC_LOBES
                    }
                    for l_idx in sorted(self.connectome.coords)
                }
            tier_str = str(getattr(conn_cfg, "default_slice_tier", "SLICE_FULL_22P9B"))
            valid_tiers = {t.value for t in MatryoshkaSliceTier}
            initial_tier = (
                MatryoshkaSliceTier(tier_str)
                if tier_str in valid_tiers
                else MatryoshkaSliceTier.SLICE_FULL_22P9B
            )
            self.matryoshka_runtime = MatryoshkaSliceRuntime(
                laminar_mask=laminar_mask,
                lobe_map=lobe_map,
                top_k=int(cfg.substrate.num_experts_per_tok),
                min_experts_per_layer=int(cfg.chap.min_active_experts_per_layer),
                initial_tier=initial_tier,
            )

        if enable_ridge:
            from armstrong.cortex.ridge_compensation import (
                ClosedFormRidgeCompensator,
                RidgeCompensationConfig,
            )

            cal_seed = int(cfg.seed) if 0 <= int(cfg.seed) < 2027 else 1969
            self.ridge_compensator = ClosedFormRidgeCompensator(
                RidgeCompensationConfig(
                    ridge_lambda=float(conn_cfg.ridge_lambda),
                    calibration_seed=cal_seed,
                )
            )

        # Optional v1.0.2 Brain Layout 4.0 subsystems (strictly opt-in via cfg.brain4)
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
            self.episodic_buffer = HippocampalEpisodicBuffer(
                dentate_gyrus=self.dentate_gyrus,
            )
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

        # Wire non-destructive Cale mask + ACC Ghost Receptor (and optional TRN/Matryoshka) hooks
        if self.trn_controller is not None and self.matryoshka_runtime is not None:
            trn_fn = self.trn_controller.make_router_interceptor()
            mat_fn = self.matryoshka_runtime.make_router_interceptor(acc_monitor=None)

            def _composed_connectome_interceptor(
                layer_idx: int, router_logits: torch.Tensor
            ) -> torch.Tensor:
                mod_logits = trn_fn(layer_idx, router_logits)
                return mat_fn(layer_idx, mod_logits)

            self.substrate.attach_router_hooks(interceptor=_composed_connectome_interceptor)
        elif self.trn_controller is not None:
            self.substrate.attach_router_hooks(
                interceptor=self.trn_controller.make_router_interceptor()
            )
        elif self.matryoshka_runtime is not None:
            self.matryoshka_runtime.attach(self.substrate, acc_monitor=self.acc)
        else:
            self.substrate.attach_router_hooks(
                interceptor=self.mask_runtime.make_router_interceptor()
            )

    def set_thalamic_mode(self, mode: Union[str, Any]) -> Any:
        """Switches the active TRN Core/Matrix gain mode when Connectome 3D is enabled."""
        if self.trn_controller is None:
            raise RuntimeError(
                "ThalamicReticularController is not enabled. "
                "Set cfg.connectome.enable_connectome_3d = True."
            )
        from armstrong.experimental.connectome_3d import ThalamicGainMode

        resolved = mode if isinstance(mode, ThalamicGainMode) else ThalamicGainMode(str(mode))
        self.trn_controller.set_mode(resolved)
        return self.trn_controller.mode

    def set_matryoshka_slice(self, tier: Union[str, float, Any]) -> Any:
        """Switches the active Matryoshka capacity slice tier (<1ms) when slicing is enabled."""
        if self.matryoshka_runtime is None:
            raise RuntimeError(
                "MatryoshkaSliceRuntime is not enabled. "
                "Set cfg.connectome.enable_matryoshka_slicing = True."
            )
        return self.matryoshka_runtime.set_slice(tier)

    def build_omega_solver_hooks(
        self,
        response_cls: Optional[Callable[..., Any]] = None,
        *,
        alpha: float = 0.10,
        z3_timeout_ms: int = 800,
        enable_venn_abers_calibration: bool = True,
        trajectory_calibrator: Optional[Any] = None,
        promoted_capabilities: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Callable[..., Any]]:
        """Builds the surviving Phase-2 Omega solver hooks bound for gauntlet evaluation."""
        return build_omega_solver_hooks(
            response_cls=response_cls,
            alpha=alpha,
            z3_timeout_ms=z3_timeout_ms,
            enable_venn_abers_calibration=enable_venn_abers_calibration,
            trajectory_calibrator=trajectory_calibrator,
            promoted_capabilities=promoted_capabilities,
        )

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
        if self.case_router is not None and hasattr(self.case_router, "set_cognitive_state"):
            self.case_router.set_cognitive_state(
                free_energy_regime=fe.regime,
                ghost_alarm_active=(alarm.kind != AlarmKind.NONE),
                epistemic_hunger=alarm.epistemic_hunger,
            )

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
            surprise = max(fe.variational_surprise, alarm.epistemic_hunger * 3.0)
            if self.fast_weight_coord is not None:
                coord_res = self.fast_weight_coord.adapt(
                    hidden[:, 0:1, :],
                    hidden[:, -1:, :],
                    surprise_score=surprise,
                )
                titans_wrote = bool(coord_res.get("titans_written", False))
            else:
                # Bind high-surprise cortical state transitions into Titans fast weights
                titans_wrote = self.titans.surprise_gated_write(
                    query_state=hidden[:, 0:1, :],
                    verified_target_state=hidden[:, -1:, :],
                    surprise_score=surprise,
                )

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
                    alarm, fe, available_cerebellar_tools=compiled_tools, trn_controller=self.trn_controller
                )
                bg_dec = self.amygdala.escalate_basal_decision(
                    bg_dec, amy_res, trn_controller=self.trn_controller
                )
                if self.recurrent_engine is not None:
                    self.amygdala.dispatch_isolated_d2_unroll(
                        amy_res,
                        self.recurrent_engine,
                        input_ids,
                        past_key_values=None,
                        use_cache=False,
                        max_unrolls_override=bg_dec.recurrent_max_unrolls,
                    )

        astro_broke = False
        if self.astrocyte is not None:
            step_key = f"{query_text[:32]}::{action.mode.value}::{len(self.verified_trace)}"
            astro_out = self.astrocyte.step(
                state_key=step_key,
                prediction_error=min(2.0, fe.variational_surprise),
                basal_signal=0.6 if len(observations) > 0 else 0.4,
                apical_signal=min(1.0, fe.kl_divergence),
                progressed=bool(observations) and titans_wrote,
                epistemic_hunger=alarm.epistemic_hunger,
            )
            astro_broke = bool(astro_out.break_loop)

        return CognitiveTurnTrace(
            alarm=alarm,
            free_energy=fe,
            routing_action=action,
            tool_observations=observations,
            titans_updated=titans_wrote,
            amygdala_salience=amy_salience,
            astrocyte_break_loop=astro_broke,
        )
