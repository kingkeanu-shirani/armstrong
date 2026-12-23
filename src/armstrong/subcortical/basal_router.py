from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List

from armstrong.subcortical.acc_ghost_monitor import AlarmKind, NociceptiveAlarm
from armstrong.subcortical.mtp_free_energy import ComputeRegime, FreeEnergyReading


class ActionMode(str, Enum):
    FAST_EMIT = "FAST_EMIT"                 # System 1 direct token streaming
    CALL_CALC_MCP = "CALL_CALC_MCP"         # Compulsory handoff to SymPy / Python calculator MCP
    CALL_MEMORY_MCP = "CALL_MEMORY_MCP"     # Compulsory handoff to HippoRAG / Web Retriever MCP
    DUAL_TOOL_CHAIN = "DUAL_TOOL_CHAIN"     # Retrieve factual constants first, then run SymPy/Python
    TREE_SEARCH_VERIFY = "TREE_SEARCH_VERIFY" # System 2 counterfactual rollout + sandbox check


@dataclass
class RoutingAction:
    mode: ActionMode
    recommended_tools: List[str]
    tree_branch_budget: int
    preserve_thinking_trace: bool
    rationale: str


class BasalGangliaRouter:
    """
    Dopaminergic Go / No-Go Action & Compute Gating.
    Combines ACC Ghost-Receptor Nociception with `NEXTN` Free-Energy surprise
    to select tool execution and test-time compute budgets.
    """

    def decide(
        self,
        alarm: NociceptiveAlarm,
        fe: FreeEnergyReading,
        available_cerebellar_tools: List[str] | None = None,
    ) -> RoutingAction:
        c_tools = available_cerebellar_tools or []

        if alarm.kind == AlarmKind.DUAL_GROUNDING:
            return RoutingAction(
                mode=ActionMode.DUAL_TOOL_CHAIN,
                recommended_tools=["hipporag_query", "sympy_calc"] + c_tools[:2],
                tree_branch_budget=3,
                preserve_thinking_trace=True,
                rationale=(
                    f"ACC detected simultaneous GHOST_FACT ({alarm.peak_fact_mass:.2f}) and "
                    f"GHOST_CALC ({alarm.peak_calc_mass:.2f}) activation on layers {alarm.trigger_layers}."
                ),
            )

        if alarm.kind == AlarmKind.EXECUTE_CALC:
            return RoutingAction(
                mode=ActionMode.CALL_CALC_MCP,
                recommended_tools=["sympy_calc", "python_sandbox"] + c_tools[:2],
                tree_branch_budget=2 if fe.regime == ComputeRegime.SYSTEM2_DELIBERATE else 1,
                preserve_thinking_trace=True,
                rationale=(
                    f"ACC GHOST_CALC nociceptor fired ({alarm.peak_calc_mass:.2f}) on layers {alarm.trigger_layers}; "
                    "offloading arithmetic/algebraic evaluation to deterministic SymPy/Python."
                ),
            )

        if alarm.kind == AlarmKind.RETRIEVE_FACT:
            return RoutingAction(
                mode=ActionMode.CALL_MEMORY_MCP,
                recommended_tools=["hipporag_query", "web_search"],
                tree_branch_budget=2 if fe.regime == ComputeRegime.SYSTEM2_DELIBERATE else 1,
                preserve_thinking_trace=True,
                rationale=(
                    f"ACC GHOST_FACT nociceptor fired ({alarm.peak_fact_mass:.2f}) on layers {alarm.trigger_layers}; "
                    "offloading factual lookup to HippoRAG / search."
                ),
            )

        if fe.regime == ComputeRegime.SYSTEM2_DELIBERATE:
            return RoutingAction(
                mode=ActionMode.TREE_SEARCH_VERIFY,
                recommended_tools=["python_sandbox"] + c_tools[:2],
                tree_branch_budget=4,
                preserve_thinking_trace=True,
                rationale=(
                    f"High NEXTN variational surprise ({fe.variational_surprise:.2f}, KL={fe.kl_divergence:.2f}); "
                    "igniting System 2 counterfactual tree verification."
                ),
            )

        return RoutingAction(
            mode=ActionMode.FAST_EMIT,
            recommended_tools=[],
            tree_branch_budget=1,
            preserve_thinking_trace=False,
            rationale="Low free energy and quiet Ghost Receptors; streaming System 1 reflex decoding.",
        )
