from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor


@dataclass
class EpisodeRecord:
    prompt: str
    surprise: float
    ghost_alarm_fired: bool
    triggered_layers: List[int]
    ungrounded_error_detected: bool
    false_alarm_tool_call: bool
    verified_triples: List[KnowledgeTriple]


@dataclass
class SleepCycleReport:
    episodes_replayed: int
    triples_consolidated: int
    thresholds_tightened: int
    thresholds_relaxed: int
    flaky_tools_pruned: List[str]
    grpo_preference_prompts_queued: int


class SleepConsolidationDaemon:
    """
    Slow-Wave & REM Offline Sleep Consolidation Daemon:
      1. Replays high-surprise awake episodes into `HippoRAG` long-term graph storage,
      2. Homeostatically recalibrates per-layer ACC Ghost-Receptor thresholds (`tau_fact`, `tau_calc`)
         whenever an ungrounded hallucination slipped past (`tighten`) or a false alarm wasted a call (`relax`),
      3. Prunes flaky Cerebellar skills whose runtime failure rate exceeds 15%, and
      4. Exports priority prompts for overnight QLoRA / Tree-GRPO policy updates.
    """

    def __init__(
        self,
        acc_monitor: AccGhostMonitor,
        hipporag: HippoRagMemory,
        registry: McpHotToolRegistry,
    ) -> None:
        self.acc = acc_monitor
        self.hipporag = hipporag
        self.registry = registry
        self.grpo_replay_queue: List[str] = []

    def run_sleep_cycle(self, episodes: List[EpisodeRecord]) -> SleepCycleReport:
        consolidated = 0
        tightened = 0
        relaxed = 0

        # Replay highest-surprise episodes first (hippocampal sharp-wave ripple priority)
        ordered = sorted(episodes, key=lambda e: e.surprise, reverse=True)
        for ep in ordered:
            for triple in ep.verified_triples:
                self.hipporag.ingest_triple(triple)
                consolidated += 1

            if ep.ungrounded_error_detected and not ep.ghost_alarm_fired:
                # Nociception was too numb -> lower threshold so missing-expert alarm fires earlier
                for l_idx in self.acc.mask.layers:
                    self.acc.calibrate_layer_threshold(l_idx, fact_delta=-0.015, calc_delta=-0.015)
                tightened += 1
                self.grpo_replay_queue.append(ep.prompt)

            elif ep.false_alarm_tool_call and ep.triggered_layers:
                # Nociception was hypersensitive on these layers -> raise threshold slightly
                for l_idx in ep.triggered_layers:
                    self.acc.calibrate_layer_threshold(l_idx, fact_delta=0.01, calc_delta=0.01)
                relaxed += 1

        # Prune unreliable compiled Cerebellar tools
        pruned: List[str] = []
        for name, spec in list(self.registry.get_specs().items()):
            if spec.origin == "cerebellum_compiled" and spec.invocations >= 3:
                if (spec.failures / spec.invocations) > 0.15:
                    self.registry.unregister(name)
                    pruned.append(name)

        return SleepCycleReport(
            episodes_replayed=len(ordered),
            triples_consolidated=consolidated,
            thresholds_tightened=tightened,
            thresholds_relaxed=relaxed,
            flaky_tools_pruned=pruned,
            grpo_preference_prompts_queued=len(self.grpo_replay_queue),
        )
