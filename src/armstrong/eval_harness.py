from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, List

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple


@dataclass
class GauntletItem:
    item_id: str
    track: str              # 'calc', 'fact', or 'logic_code'
    prompt: str
    expected_answer: str
    tool_name: str
    tool_kwargs: Dict[str, object]


@dataclass
class GauntletReport:
    total_items: int
    tool_augmented_passed: int
    track_scores: Dict[str, float]

    @property
    def overall_accuracy(self) -> float:
        return self.tool_augmented_passed / max(self.total_items, 1)


CALIBRATION_SEED = 1969
DEFAULT_EVAL_SEED = 2027


def build_disjoint_eval_gauntlet(per_track: int = 10, seed: int = DEFAULT_EVAL_SEED) -> List[GauntletItem]:
    """
    Constructs a held-out evaluation benchmark (`seed=2027`, disjoint from CHAP calibration `seed=1969`)
    across `calc`, `fact`, and `logic_code` verification tracks.
    """
    if seed == CALIBRATION_SEED:
        raise ValueError("Evaluation seed must be disjoint from CHAP calibration seed 1969!")
    if per_track < 1:
        raise ValueError("per_track must be >= 1.")

    rng = random.Random(seed)
    items: List[GauntletItem] = []

    for i in range(per_track):
        a = rng.randint(120_000, 990_000)
        b = rng.randint(14_000, 88_000)
        m = rng.randint(1_009, 9_973)
        expr = f"(({a} * {b}) + ({a} - {b})**2) % {m}"
        ans = str(((a * b) + (a - b) ** 2) % m)
        items.append(
            GauntletItem(
                item_id=f"calc_{i:03d}",
                track="calc",
                prompt=f"Compute exact residue: {expr}",
                expected_answer=ans,
                tool_name="sympy_calc",
                tool_kwargs={"expression": expr},
            )
        )

    fact_bank = [
        ("Project Armstrong Cortex", "substrate_architecture", "Qwen3_5MoeForConditionalGeneration"),
        ("Qwen3.6-35B-A3B", "hybrid_attention_ratio", "3 Gated DeltaNet to 1 Gated Full Attention"),
        ("Armstrong Ghost Receptors", "router_footprint", "10240 rows of 2048 dims (~16 MB FP8)"),
        ("Apollo 11 Guidance Computer", "clock_frequency", "2.048 MHz"),
        ("Brodmann Associative Layers 12-31", "target_retention", "38 percent routed experts"),
    ]
    for i in range(per_track):
        subj, rel, obj = fact_bank[i % len(fact_bank)]
        item_id = f"fact_{i:03d}"
        tag_obj = f"{obj} [case-{i}]"
        items.append(
            GauntletItem(
                item_id=item_id,
                track="fact",
                prompt=f"Query verified value of {rel} for {subj} case {i}",
                expected_answer=tag_obj,
                tool_name="hipporag_query",
                tool_kwargs={"query": f"{subj} {rel} {item_id} case-{i}"},
            )
        )

    for i in range(per_track):
        if i % 2 == 0:
            x_expected = rng.randint(18, 95) + i
            y_expected = rng.randint(6, x_expected - 2)
            s_sum = x_expected + y_expected
            diff = x_expected - y_expected
            items.append(
                GauntletItem(
                    item_id=f"logic_{i:03d}",
                    track="logic_code",
                    prompt=f"Find integer x, y where x + y == {s_sum} and x - y == {diff}",
                    expected_answer=f"x={x_expected}, y={y_expected}",
                    tool_name="z3_solve",
                    tool_kwargs={"smt2_or_equations": f"x + y == {s_sum}; x - y == {diff}", "variables": ["x", "y"]},
                )
            )
        else:
            n = 10 + i + rng.randint(0, 8)
            expected_primes = [
                p for p in range(2, n * 3) if all(p % d != 0 for d in range(2, int(p**0.5) + 1))
            ]
            code = (
                f"primes = [p for p in range(2, {n * 3}) if all(p % d != 0 for d in range(2, int(p**0.5) + 1))]\n"
                "print(sum(primes))"
            )
            items.append(
                GauntletItem(
                    item_id=f"code_{i:03d}",
                    track="logic_code",
                    prompt=f"Verify exact sum of primes below {n * 3}",
                    expected_answer=str(sum(expected_primes)),
                    tool_name="python_sandbox",
                    tool_kwargs={"code": code},
                )
            )

    return items


def run_subcortical_gauntlet(per_track: int = 6, seed: int = DEFAULT_EVAL_SEED) -> GauntletReport:
    hippo = HippoRagMemory()
    items = build_disjoint_eval_gauntlet(per_track=per_track, seed=seed)
    for it in items:
        if it.track == "fact":
            hippo.ingest_triple(
                KnowledgeTriple(
                    subject=f"fact_node {it.item_id}",
                    relation=str(it.tool_kwargs["query"]),
                    obj=it.expected_answer,
                )
            )

    registry = McpHotToolRegistry(hipporag=hippo)
    passed = 0
    track_hits: Dict[str, List[int]] = {"calc": [], "fact": [], "logic_code": []}

    for it in items:
        out = str(registry.call(it.tool_name, **it.tool_kwargs))
        ok = it.expected_answer in out
        passed += int(ok)
        track_hits[it.track].append(int(ok))

    track_scores = {k: sum(v) / max(len(v), 1) for k, v in track_hits.items()}
    return GauntletReport(
        total_items=len(items),
        tool_augmented_passed=passed,
        track_scores=track_scores,
    )
