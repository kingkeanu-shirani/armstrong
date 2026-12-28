from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence
import torch.nn as nn

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.memory.hipporag_graph import HippoConsolidationReport, HippoRagMemory, KnowledgeTriple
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
    contradictions_pruned: int = 0
    shortcuts_added: int = 0
    ltp_traces_replayed: int = 0
    ltp_traces_rejected: int = 0
    mitosis_promotions: int = 0
    hebbian_decayed: bool = False


@dataclass
class PlasticitySleepReport:
    base_report: SleepCycleReport
    hipporag_consolidation: Optional[HippoConsolidationReport] = None
    null_space_ltp: Optional[Any] = None
    mitosis_reports: List[Any] = field(default_factory=list)
    hebbian_decayed: bool = False


class SleepConsolidationDaemon:
    """
    Slow-Wave & REM Offline Sleep Consolidation Daemon:
      1. Replays high-surprise awake episodes into `HippoRAG` long-term graph storage,
      2. Homeostatically recalibrates per-layer ACC Ghost-Receptor thresholds (`tau_fact`, `tau_calc`)
         whenever an ungrounded hallucination slipped past (`tighten`) or a false alarm wasted a call (`relax`),
      3. Prunes flaky Cerebellar skills whose runtime failure rate exceeds 15%,
      4. Exports priority prompts for overnight QLoRA / Tree-GRPO policy updates.
    """

    def __init__(
        self,
        acc_monitor: Optional[AccGhostMonitor],
        hipporag: HippoRagMemory,
        registry: McpHotToolRegistry,
        *,
        memory_router: Optional[Any] = None,
        null_space_consolidator: Optional[Any] = None,
        svd_mitosis: Optional[Any] = None,
    ) -> None:
        self.acc = acc_monitor
        self.hipporag = hipporag
        self.registry = registry
        self.memory_router = memory_router
        self.null_space_consolidator = null_space_consolidator
        self.svd_mitosis = svd_mitosis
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
                if self.acc is not None:
                    for l_idx in self.acc.mask.layers:
                        self.acc.calibrate_layer_threshold(l_idx, fact_delta=-0.015, calc_delta=-0.015)
                tightened += 1
                self.grpo_replay_queue.append(ep.prompt)

            elif ep.false_alarm_tool_call and ep.triggered_layers:
                if self.acc is not None:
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

    def run_plasticity_sleep_cycle(
        self,
        episodes: List[EpisodeRecord],
        *,
        consolidate_hipporag: bool = True,
        functional_relations: Optional[Iterable[str]] = None,
        verified_queries: Optional[Sequence[str]] = None,
        replay_traces: Optional[Sequence[Any]] = None,
        target_modules: Optional[Dict[str, nn.Linear]] = None,
        ltp_lr: float = 0.05,
        run_mitosis: bool = False,
        moe_blocks_by_layer: Optional[Dict[int, nn.Module]] = None,
        hebbian_decay_factor: float = 0.5,
    ) -> PlasticitySleepReport:
        """
        Extended Sleep Consolidation cycle wiring:
          1. Standard sharp-wave ripple replay + ACC threshold calibration + flaky skill pruning,
          2. HippoRAG graph contradiction pruning & high-PPR 2-hop shortcut merging.
        """
        base = self.run_sleep_cycle(episodes)

        hippo_rep: Optional[HippoConsolidationReport] = None
        if consolidate_hipporag:
            hippo_rep = self.hipporag.consolidate_and_prune_contradictions(
                functional_relations=functional_relations,
                verified_queries=verified_queries,
            )
            base.contradictions_pruned = hippo_rep.contradictions_pruned
            base.shortcuts_added = hippo_rep.shortcuts_added

        return PlasticitySleepReport(
            base_report=base,
            hipporag_consolidation=hippo_rep,
            null_space_ltp=None,
            mitosis_reports=[],
            hebbian_decayed=False,
        )
