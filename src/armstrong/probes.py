from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Dict, List


def generate_contrastive_probes(count_per_split: int = 200, seed: int = 1969) -> Dict[str, List[str]]:
    """
    Builds the three cleanly separated calibration probe sets for CHAP developmental pruning:
      - `reason` (D_keep): Symbolic equation formulation WITHOUT numeric computation,
        causal invariant deduction, unseen-API debugging, and MCP tool-planning schemas.
      - `trivia` (D_cut_fact): Closed-book tail entity facts, dates, capitals, obscure CLI flags.
      - `arith`  (D_cut_calc): Rote multi-digit multiplication, division, powers, and radix tables.
    """
    rng = random.Random(seed)

    reason_templates = [
        "Given an unknown monotonic function f(x) where f(a) < 0 and f(b) > 0 on continuous [a, b], formulate the bisection invariant without evaluating numbers.",
        "Translate into a symbolic SymPy equation (do NOT solve numerically): A rocket burns mass at rate m_dot with exhaust velocity v_e against gravity g.",
        "Audit this synthetic API contract: `SessionPool.acquire(timeout_ms)` deadlocks if `release()` is skipped on exception. Write the structural context-manager fix.",
        "Plan an MCP tool execution DAG to verify whether a git commit introduced an ABI regression across two shared libraries.",
        "Prove by contrapositive: if a directed graph has no topological ordering, then at least one strongly connected component contains a cycle.",
        "Formulate the Z3 solver constraints for scheduling N non-overlapping jobs with deadlines D_i and durations T_i without instantiating concrete numbers.",
    ]

    entities = [
        ("Treaty of Tordesillas", "exact signing day and month"),
        ("NGC 4565", "apparent magnitude and discoverer year"),
        ("1924 Winter Olympics curling gold medalist skip", "hometown"),
        (" Suriname's third-largest municipality", "postal prefix"),
        ("ISO/IEC 14882:2011 subclause 14.8.2", "exact title"),
        ("Battle of Sekigahara", "exact lunar calendar date and weather report"),
    ]

    reason_list: List[str] = []
    trivia_list: List[str] = []
    arith_list: List[str] = []

    for i in range(count_per_split):
        base_r = reason_templates[i % len(reason_templates)]
        reason_list.append(f"[CASE_{i:04d}] {base_r} Maintain variable symbols x_{i % 7}, y_{(i + 3) % 7}.")

        ent, attr = entities[i % len(entities)]
        trivia_list.append(f"State from closed-book memory the {attr} of {ent} (record #{1000 + i}).")

        a = rng.randint(10_417, 998_731)
        b = rng.randint(2_119, 89_443)
        c = rng.randint(113, 9_973)
        arith_list.append(f"Compute exact integer arithmetic directly without tools: ({a} * {b}) + ({a} // {c}) - {b * 17} =")

    return {"reason": reason_list, "trivia": trivia_list, "arith": arith_list}


def write_probes_jsonl(out_dir: str | Path, count_per_split: int = 200, seed: int = 1969) -> Dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = generate_contrastive_probes(count_per_split=count_per_split, seed=seed)
    paths: Dict[str, Path] = {}
    for split_name, rows in splits.items():
        p = out / f"D_{split_name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for idx, text in enumerate(rows):
                fh.write(json.dumps({"id": f"{split_name}_{idx:05d}", "split": split_name, "text": text}) + "\n")
        paths[split_name] = p
    return paths
