from __future__ import annotations

import json
from pathlib import Path
import random
import re
from typing import Any, Dict, Iterator, List, Optional

GSM8K_CALC_RE = re.compile(r"<<([^>=]+)=([^>]+)>>(?:\s*\2)?")
BOXED_RE = re.compile(r"\\boxed\{[^{}]*\}")
STANDALONE_NUM_RE = re.compile(r"(?<![A-Za-z_])\d{4,}(?:\.\d+)?(?![A-Za-z_])")


def mask_arithmetic_into_symbolic_trace(text: str) -> str:
    """
    Preserves algebraic setup, logical deduction, and causal flow while replacing
    explicit numeric evaluations with symbolic `<CALL:sympy_calc(...)>` placeholders.
    Prevents D_reason from accidentally protecting rote mental-calculation experts.
    """
    out = GSM8K_CALC_RE.sub(r"<CALL:sympy_calc(\1)>", text)
    out = BOXED_RE.sub(r"\\boxed{<VERIFIED_SYM_OUT>}", out)
    out = STANDALONE_NUM_RE.sub("<NUM_CONST>", out)
    return out


def generate_contrastive_probes(count_per_split: int = 200, seed: int = 1969) -> Dict[str, List[str]]:
    """Offline deterministic fallback generator used by fast unit tests (no network required)."""
    structured = generate_structured_synthetic_probes(count_per_split=count_per_split, seed=seed)
    return {split: [row["text"] for row in rows] for split, rows in structured.items()}


UNIFORM_PROBE_PREFIX = "Solve or answer the following item accurately.\nItem: "
UNIFORM_PROBE_SUFFIX = "\nFINAL_ANSWER:"


def format_uniform_probe_prompt(body: str) -> str:
    """Apply an identical wrapper prefix & final-token suffix across all task types (Issue 1.3)."""
    return f"{UNIFORM_PROBE_PREFIX}{str(body).strip()}{UNIFORM_PROBE_SUFFIX}"


def generate_structured_synthetic_probes(
    count_per_split: int = 200, seed: int = 1969
) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    reason_templates = [
        (
            "Given monotonic f(x) with f(a) < 0 < f(b) on continuous [a, b], state the bisection midpoint update.",
            "Let m = (a + b) / 2; if sign(f(m)) == sign(f(a)) set a <- m else b <- m, preserving f(a)*f(b) <= 0.",
        ),
        (
            "Formulate Tsiolkovsky rocket delta-v symbolically without numeric evaluation.",
            "Integrate m * (dv/dt) = -v_e * (dm/dt) - m*g -> delta_v = <CALL:sympy_calc(v_e * log(m_0 / m_f) - g * t_b)>.",
        ),
        (
            "Fix deadlock in `SessionPool.acquire()` when `worker.run()` raises an exception before `release()`.",
            "Wrap resource acquisition in a `try ... finally: pool.release(conn)` context manager invariant.",
        ),
        (
            "Prove by contrapositive: a directed graph with no topological ordering contains a cycle.",
            "Assume DAG (acyclic); every finite DAG has >=1 zero-indegree source, yielding a valid topological induction.",
        ),
    ]
    entities = [
        ("What exact day and month was the Treaty of Tordesillas signed?", "June 7, 1494"),
        ("What year was NGC 4565 discovered and by whom?", "1785 by William Herschel"),
        ("What is the length in meters of Abdullah Bridge in Srinagar?", "390 metres"),
        ("Who replaced Don Santos in the musical group Immature?", "Kelton Kessee"),
    ]

    out: Dict[str, List[Dict[str, Any]]] = {"reason": [], "trivia": [], "arith": []}
    for i in range(count_per_split):
        p_r, t_r = reason_templates[i % len(reason_templates)]
        prompt_r = format_uniform_probe_prompt(f"[CASE_{i:04d}] {p_r}")
        target_r = f"{t_r} (invariants x_{i % 7}, y_{(i + 3) % 7})"
        out["reason"].append({
            "id": f"reason_{i:05d}",
            "split": "reason",
            "source": "synthetic_symbolic",
            "prompt": prompt_r,
            "target": target_r,
            "text": f"{prompt_r} {target_r}",
        })

        p_t, t_t = entities[i % len(entities)]
        prompt_t = format_uniform_probe_prompt(f"{p_t} [record #{1000 + i}]")
        out["trivia"].append({
            "id": f"trivia_{i:05d}",
            "split": "trivia",
            "source": "synthetic_trivia",
            "prompt": prompt_t,
            "target": t_t,
            "text": f"{prompt_t} {t_t}",
        })

        a = rng.randint(10_417, 998_731)
        b = rng.randint(2_119, 89_443)
        c = rng.randint(113, 9_973)
        val = (a * b) + (a // c) - (b * 17)
        prompt_a = format_uniform_probe_prompt(f"Compute exact integer value: ({a} * {b}) + ({a} // {c}) - ({b} * 17)")
        target_a = str(val)
        out["arith"].append({
            "id": f"arith_{i:05d}",
            "split": "arith",
            "source": "synthetic_arith",
            "prompt": prompt_a,
            "target": target_a,
            "text": f"{prompt_a} {target_a}",
        })
    return out


def build_real_hf_contrastive_probes(
    count_per_split: int = 1500, seed: int = 1969
) -> Dict[str, List[Dict[str, Any]]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    reason_rows: List[Dict[str, Any]] = []
    trivia_rows: List[Dict[str, Any]] = []
    arith_rows: List[Dict[str, Any]] = []

    # 1. D_reason: Symbolic math proofs, Python code synthesis, and tool-delegated word problems
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    for row in math500:
        prob = mask_arithmetic_into_symbolic_trace(str(row["problem"]).strip())
        sol = mask_arithmetic_into_symbolic_trace(str(row["solution"]).strip())
        reason_rows.append({
            "source": "HuggingFaceH4/MATH-500",
            "prompt": f"Formulate symbolic proof plan:\n{prob}",
            "target": sol,
        })

    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    for row in mbpp:
        spec = str(row["text"]).strip()
        code = str(row["code"]).strip()
        tests = "\n".join(row.get("test_list", [])[:2])
        reason_rows.append({
            "source": "google-research-datasets/mbpp",
            "prompt": f"Synthesize Python algorithm satisfying contract:\n{spec}\nInvariants:\n{tests}",
            "target": code,
        })

    humaneval = load_dataset("openai/openai_humaneval", split="test")
    for row in humaneval:
        reason_rows.append({
            "source": "openai/openai_humaneval",
            "prompt": f"Complete function implementation preserving edge-case invariants:\n{str(row['prompt']).strip()}",
            "target": str(row["canonical_solution"]).strip(),
        })

    gsm8k = load_dataset("openai/gsm8k", "main", split="train")
    gsm_indices = list(range(len(gsm8k)))
    rng.shuffle(gsm_indices)

    extracted_gsm_calcs: List[tuple[str, str]] = []
    for idx in gsm_indices[: max(count_per_split, 1500)]:
        row = gsm8k[idx]
        q_raw = str(row["question"]).strip()
        a_raw = str(row["answer"]).strip()
        for expr, val in re.findall(r"<<([^>=]+)=([^>]+)>>", a_raw):
            if any(op in expr for op in ("*", "/", "+", "-")):
                extracted_gsm_calcs.append((expr.strip(), val.strip()))
        if len(reason_rows) < count_per_split * 2:
            q_sym = mask_arithmetic_into_symbolic_trace(q_raw)
            a_sym = mask_arithmetic_into_symbolic_trace(a_raw.split("####")[0].strip())
            reason_rows.append({
                "source": "openai/gsm8k_symbolic_delegation",
                "prompt": f"Decompose problem into symbolic tool calls:\n{q_sym}",
                "target": a_sym,
            })

    rng.shuffle(reason_rows)
    reason_rows = reason_rows[:count_per_split]

    # 2. D_trivia: SimpleQA + Long-Tail PopQA sorted ascending by Wikipedia monthly pageviews
    simpleqa = load_dataset("basicv8vc/SimpleQA", split="test")
    sqa_indices = list(range(len(simpleqa)))
    rng.shuffle(sqa_indices)
    for idx in sqa_indices[: count_per_split // 2]:
        row = simpleqa[idx]
        trivia_rows.append({
            "source": "basicv8vc/SimpleQA",
            "prompt": format_uniform_probe_prompt(str(row["problem"]).strip()),
            "target": str(row["answer"]).strip(),
        })

    popqa = load_dataset("akariasai/PopQA", split="test")
    pop_scored = [
        (min(int(r.get("s_pop") or 0), int(r.get("o_pop") or 0)), idx)
        for idx, r in enumerate(popqa)
    ]
    pop_scored.sort(key=lambda pair: pair[0])

    for _score, idx in pop_scored[: count_per_split - len(trivia_rows)]:
        row = popqa[idx]
        raw_ans = row.get("possible_answers", "")
        if isinstance(raw_ans, str) and raw_ans.startswith("["):
            try:
                parsed = json.loads(raw_ans)
                ans = str(parsed[0]) if parsed else raw_ans
            except json.JSONDecodeError:
                ans = raw_ans
        elif isinstance(raw_ans, list) and raw_ans:
            ans = str(raw_ans[0])
        else:
            ans = str(row.get("obj") or raw_ans)
        trivia_rows.append({
            "source": "akariasai/PopQA_long_tail",
            "prompt": format_uniform_probe_prompt(str(row["question"]).strip()),
            "target": ans.strip(),
        })
    rng.shuffle(trivia_rows)

    # 3. D_arith: Extracted GSM8K calculations + multi-digit arithmetic tables
    rng.shuffle(extracted_gsm_calcs)
    for expr, val in extracted_gsm_calcs[: count_per_split // 3]:
        arith_rows.append({
            "source": "gsm8k_extracted_calc",
            "prompt": f"Evaluate raw arithmetic expression directly: {expr} =",
            "target": val,
        })

    while len(arith_rows) < count_per_split:
        mode = len(arith_rows) % 4
        if mode == 0:
            a, b = rng.randint(1_247, 984_519), rng.randint(317, 74_829)
            p, t = f"Evaluate exact product: {a} * {b} =", str(a * b)
        elif mode == 1:
            a, b = rng.randint(100_000, 9_999_999), rng.randint(137, 9_871)
            qv, rv = divmod(a, b)
            p, t = f"Compute integer quotient and remainder: {a} divmod {b} =", f"quotient {qv}, remainder {rv}"
        elif mode == 2:
            a, b, c = rng.randint(17, 499), rng.randint(3, 5), rng.randint(10_007, 99_991)
            p, t = f"Compute power and modular residue: ({a} ** {b}) mod {c} =", str(pow(a, b, c))
        else:
            a, b, c = rng.randint(1_111, 99_999), rng.randint(1_111, 99_999), rng.randint(111, 9_999)
            p, t = f"Evaluate multi-term arithmetic: ({a} * {c}) - ({b} * 19) + {a + b} =", str((a * c) - (b * 19) + a + b)
        arith_rows.append({"source": "procedural_multi_digit_arith", "prompt": p, "target": t})
    rng.shuffle(arith_rows)

    formatted: Dict[str, List[Dict[str, Any]]] = {}
    for split_name, rows in (("reason", reason_rows), ("trivia", trivia_rows), ("arith", arith_rows)):
        formatted[split_name] = [
            {
                "id": f"{split_name}_{i:05d}",
                "split": split_name,
                "source": r["source"],
                "prompt": r["prompt"],
                "target": r["target"],
                "text": f"{r['prompt']}\n{r['target']}",
            }
            for i, r in enumerate(rows)
        ]
    return formatted


def iter_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    """
    Streams JSONL records splitting strictly on physical `\\n` line endings,
    preserving embedded Unicode separators (e.g. \\u2028, \\u2029, \\x85) inside JSON strings.
    """
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8", newline="\n") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc


def read_jsonl(path: str | Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Reads up to `limit` JSONL records using physical-newline `iter_jsonl` parsing."""
    if limit is not None and limit <= 0:
        return []
    rows: List[Dict[str, Any]] = []
    for row in iter_jsonl(path):
        rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    return rows


def write_probes_jsonl(
    out_dir: str | Path,
    count_per_split: int = 200,
    seed: int = 1969,
    use_real_hf: bool = False,
) -> Dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = (
        build_real_hf_contrastive_probes(count_per_split=count_per_split, seed=seed)
        if use_real_hf
        else generate_structured_synthetic_probes(count_per_split=count_per_split, seed=seed)
    )
    paths: Dict[str, Path] = {}
    for split_name, rows in splits.items():
        p = out / f"D_{split_name}.jsonl"
        with p.open("w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths[split_name] = p
    return paths
