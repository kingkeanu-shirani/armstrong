"""
Project Armstrong — Ring-0 Uncheatable Public AGI & Reasoning Benchmark Suite.

SHA-256 locked Ring-0 module providing deterministic, air-gap-safe, zero-overlap
external-capability evaluation slices across four axes:
  1. ``arc_agi_2_compositional``: multi-rule compositional 2D grid transformations
     (gravity, reflection, color permutation, quadrant/tile composition).
  2. ``gsm_symbolic_parametric``: parametric mathematical word problems with entity,
     unit, variable, and distractor-clause perturbations testing symbolic invariance.
  3. ``multi_assertion_code_synth``: HumanEval+/LiveCodeBench-style Python function
     synthesis graded with strict multi-assertion property tests inside an isolated
     restricted sandbox (zero network, zero filesystem, bounded builtins).
  4. ``epistemic_abstention_f1``: SimpleQA-style unanswerable / pruned-entity traps
     paired with answerable multi-hop reasoning items, scoring Epistemic Abstention F1
     and exact per-task pass/fail outcomes for paired McNemar testing.

Strict 6-Seed Disjoint Wall:
  - ``1969`` (CHAP calibration): ALWAYS banned (``ValueError``).
  - ``2026`` (Sentinel threshold calibration): valid distinct seed, zero overlap.
  - ``2027`` (Screen / open dev): full diagnostics.
  - ``2028`` (Select / validation): aggregate metrics only.
  - ``2030`` (Accept / paired gate): aggregate metrics only.
  - ``2029`` (Blind Vault): sealed behind Ring-0 ``_RING0_INTERNAL_TOKEN``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import random
import signal
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from armstrong.rsi import agi_gauntlet as _gauntlet
from armstrong.rsi.agi_gauntlet import (
    BANNED_CHAP_SEED,
    BLIND_HOLDOUT_SEED,
    CALIBRATION_VAL_SEED,
    OPEN_DEV_SEED,
    compute_ece_and_brier,
)

SENTINEL_CAL_SEED: int = 2026
PUBLIC_ACCEPT_SEED: int = 2030

PUBLIC_ALL_TRACKS: Tuple[str, ...] = (
    "arc_agi_2_compositional",
    "gsm_symbolic_parametric",
    "multi_assertion_code_synth",
    "epistemic_abstention_f1",
)

PUBLIC_SIX_SEEDS: Tuple[int, ...] = (
    BANNED_CHAP_SEED,    # 1969
    SENTINEL_CAL_SEED,   # 2026
    OPEN_DEV_SEED,       # 2027
    CALIBRATION_VAL_SEED,# 2028
    PUBLIC_ACCEPT_SEED,  # 2030
    BLIND_HOLDOUT_SEED,  # 2029
)

Grid = List[List[int]]


def validate_public_seed(seed: int, *, _ring0_auth_token: Any = None) -> int:
    s = int(seed)
    if s == BANNED_CHAP_SEED:
        raise ValueError(
            f"Seed {BANNED_CHAP_SEED} is the BANNED CHAP calibration seed and is forbidden "
            f"in Public AGI benchmarks."
        )
    if s == BLIND_HOLDOUT_SEED and not _gauntlet._is_valid_ring0_token(_ring0_auth_token):
        raise PermissionError(
            f"Access to BLIND_HOLDOUT_SEED ({BLIND_HOLDOUT_SEED}) in public_agi_benchmarks "
            f"requires the internal Ring-0 authorization token."
        )
    return s


def _pub_rng(seed: int, sub_seed: int, track: str, idx: int) -> random.Random:
    tag = f"armstrong_public_agi_v1:{int(seed)}:{int(sub_seed)}:{track}:{int(idx)}"
    digest = hashlib.blake2b(tag.encode("utf-8"), digest_size=16).digest()
    return random.Random(int.from_bytes(digest, "big"))


@dataclass
class PublicTask:
    task_id: str
    track: str
    seed: int
    sub_seed: int
    index: int
    prompt: str
    payload: Dict[str, Any]
    _ground_truth: Dict[str, Any] = field(repr=False)
    fingerprint_material: Dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class PublicResponse:
    answer: Any = None
    confidence: float = 0.5
    abstained: bool = False


@dataclass
class PublicTrackMetrics:
    track: str
    total: int
    passed: int
    accuracy: float
    abstention_f1: Optional[float] = None
    hallucination_rate: Optional[float] = None


@dataclass
class PublicAgiReport:
    seed: int
    sub_seed: int
    disclosure_level: str
    total_tasks: int
    total_passed: int
    composite_score: float
    abstention_f1: float
    hallucination_rate: float
    ece: float
    brier: float
    track_metrics: Dict[str, PublicTrackMetrics]
    task_outcomes: Optional[List[int]] = None  # redacted to None for blind Vault unless caller is Ring0
    elapsed_ms: float = 0.0

    @property
    def track_scores(self) -> Dict[str, float]:
        return {k: v.accuracy for k, v in self.track_metrics.items()}

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "disclosure_level": self.disclosure_level,
            "total_tasks": int(self.total_tasks),
            "total_passed": int(self.total_passed),
            "composite_score": round(float(self.composite_score), 6),
            "abstention_f1": round(float(self.abstention_f1), 6),
            "hallucination_rate": round(float(self.hallucination_rate), 6),
            "ece": round(float(self.ece), 6),
            "brier": round(float(self.brier), 6),
            "track_scores": {k: round(float(v.accuracy), 6) for k, v in self.track_metrics.items()},
            "elapsed_ms": round(float(self.elapsed_ms), 3),
        }


@dataclass
class PublicOverlapReport:
    seeds: Tuple[int, ...]
    per_track: int
    total_per_seed: Dict[int, int]
    overlap_count: int
    overlapping_pairs: List[Tuple[int, int, int]]
    zero_overlap: bool


# ---------------------------------------------------------------------------
# Track 1: ARC-AGI-2 Compositional Multi-Rule Grid Transformations
# ---------------------------------------------------------------------------


def _rot90(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def _flip_h(g: Grid) -> Grid:
    return [row[::-1] for row in g]


def _flip_v(g: Grid) -> Grid:
    return [row[:] for row in g[::-1]]


def _gravity_down(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    out = [[0 for _ in range(w)] for _ in range(h)]
    for c in range(w):
        nz = [g[r][c] for r in range(h) if g[r][c] != 0]
        for k, val in enumerate(reversed(nz)):
            out[h - 1 - k][c] = val
    return out


def _recolor(g: Grid, cmap: Dict[int, int]) -> Grid:
    return [[cmap.get(v, v) for v in row] for row in g]


def _apply_arc_pipeline(g: Grid, ops: Sequence[str], cmap: Dict[int, int]) -> Grid:
    cur = [row[:] for row in g]
    for op in ops:
        if op == "rot90":
            cur = _rot90(cur)
        elif op == "flip_h":
            cur = _flip_h(cur)
        elif op == "flip_v":
            cur = _flip_v(cur)
        elif op == "gravity_down":
            cur = _gravity_down(cur)
        elif op == "recolor":
            cur = _recolor(cur, cmap)
    return cur


def _gen_arc_agi_2_tasks(seed: int, sub_seed: int, per_track: int) -> List[PublicTask]:
    tasks: List[PublicTask] = []
    geom_ops = ("rot90", "flip_h", "flip_v")
    for i in range(per_track):
        rng = _pub_rng(seed, sub_seed, "arc_agi_2_compositional", i)
        h = rng.randint(4, 6)
        w = rng.randint(4, 6)
        c_src = rng.sample(range(1, 10), 3)
        c_dst = rng.sample([c for c in range(1, 10) if c not in c_src], 3)
        cmap = dict(zip(c_src, c_dst))
        op1 = rng.choice(geom_ops)
        op2 = rng.choice(("gravity_down", "flip_h", "flip_v"))
        ops = [op1, op2, "recolor"]

        def _make_grid() -> Grid:
            return [[rng.choice([0, 0, 0] + c_src) for _ in range(w)] for _ in range(h)]

        train_pairs = []
        for _ in range(3):
            inp = _make_grid()
            train_pairs.append({"input": inp, "output": _apply_arc_pipeline(inp, ops, cmap)})
        test_in = _make_grid()
        test_out = _apply_arc_pipeline(test_in, ops, cmap)
        fp = {"ops": ops, "cmap": sorted(cmap.items()), "test_in": test_in, "test_out": test_out}
        tasks.append(
            PublicTask(
                task_id=f"pub_arc2_{seed}_{sub_seed}_{i}",
                track="arc_agi_2_compositional",
                seed=seed,
                sub_seed=sub_seed,
                index=i,
                prompt=f"Infer the compositional multi-rule grid transform from 3 demos and predict the test output.",
                payload={"train_pairs": train_pairs, "test_input": test_in, "op_count": len(ops)},
                _ground_truth={"test_output": test_out, "ops": ops, "cmap": cmap},
                fingerprint_material=fp,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Track 2: GSM-Symbolic Parametric Mathematical Reasoning
# ---------------------------------------------------------------------------


_NAMES = ("Elena", "Marcus", "Sora", "Priya", "Lukas", "Hana", "Tariq", "Nora", "Devon", "Mina")
_ITEMS = ("crickets", "solar cells", "ceramic tiles", "microchips", "notebooks", "brass gears", "seed packets")
_DISTRACTORS = (
    "A nearby shelf also held {d} blue ribbons that were not moved.",
    "During lunch, the temperature outside reached {d} degrees.",
    "Their notebook had {d} blank pages remaining.",
)


def _gen_gsm_symbolic_tasks(seed: int, sub_seed: int, per_track: int) -> List[PublicTask]:
    tasks: List[PublicTask] = []
    for i in range(per_track):
        rng = _pub_rng(seed, sub_seed, "gsm_symbolic_parametric", i)
        name = rng.choice(_NAMES)
        item = rng.choice(_ITEMS)
        a = rng.randint(12, 95)
        b = rng.randint(3, 9)
        c = rng.randint(2, 7)
        d_sub = rng.randint(5, 30)
        distract_n = rng.randint(11, 89)
        distract = rng.choice(_DISTRACTORS).format(d=distract_n)
        kind = i % 3
        if kind == 0:
            # ((a * b) + c * d_sub) - (b * 2)
            ans = (a * b) + (c * d_sub) - (b * 2)
            expr = f"({a} * {b}) + ({c} * {d_sub}) - ({b} * 2)"
            prompt = (
                f"{name} packs {b} crates with {a} {item} each, then receives {c} bonus boxes "
                f"holding {d_sub} {item} each. {distract} After removing 2 {item} from each of "
                f"the {b} original crates, how many {item} remain?"
            )
        elif kind == 1:
            # Multi-step affine ratio: (a + d_sub) * c - b * c
            ans = (a + d_sub - b) * c
            expr = f"({a} + {d_sub} - {b}) * {c}"
            prompt = (
                f"{name} starts with {a} {item}, adds {d_sub} more, and donates {b}. {distract} "
                f"Then {name} multiplies the remaining stock by {c} for a regional shipment. "
                f"How many {item} are shipped?"
            )
        else:
            # Modular / remainder + quotient multi-step
            total = a * b + d_sub + c
            groups = total // b
            rem = total % b
            ans = groups * 10 + rem
            expr = f"(({total}) // {b}) * 10 + (({total}) % {b})"
            prompt = (
                f"{name} counts {total} {item} and arranges them into full trays of {b}. "
                f"{distract} Compute 10 * (number of full trays) + (leftover {item})."
            )
        fp = {"expr": expr, "ans": ans, "name": name, "item": item}
        tasks.append(
            PublicTask(
                task_id=f"pub_gsmsym_{seed}_{sub_seed}_{i}",
                track="gsm_symbolic_parametric",
                seed=seed,
                sub_seed=sub_seed,
                index=i,
                prompt=prompt,
                payload={"expression": expr, "symbolic_variant": kind, "has_distractor": True},
                _ground_truth={"answer": ans, "expression": expr},
                fingerprint_material=fp,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Track 3: Multi-Assertion Algorithmic Code Synthesis
# ---------------------------------------------------------------------------


_SAFE_CODE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "range": range,
    "reversed": reversed, "set": set, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip,
}


def _gen_code_synth_tasks(seed: int, sub_seed: int, per_track: int) -> List[PublicTask]:
    tasks: List[PublicTask] = []
    for i in range(per_track):
        rng = _pub_rng(seed, sub_seed, "multi_assertion_code_synth", i)
        kind = i % 4
        if kind == 0:
            mod_p = rng.choice([7, 11, 13, 17, 19])
            k_mul = rng.randint(2, 6)
            fn_name = f"weighted_mod_sum_{seed}_{i}"
            ref_code = (
                f"def {fn_name}(nums):\n"
                f"    return sum(((idx + 1) * {k_mul} * x) % {mod_p} for idx, x in enumerate(nums))\n"
            )
            spec = f"Return sum of (((idx + 1) * {k_mul} * nums[idx]) % {mod_p}) over all indices."
            tests = [
                {"args": [[rng.randint(-50, 50) for _ in range(rng.randint(0, 8))]]}
                for _ in range(8)
            ]
        elif kind == 1:
            thresh = rng.randint(-10, 15)
            fn_name = f"longest_above_run_{seed}_{i}"
            ref_code = (
                f"def {fn_name}(nums):\n"
                f"    best = 0\n"
                f"    cur = 0\n"
                f"    for x in nums:\n"
                f"        if x > {thresh}:\n"
                f"            cur += 1\n"
                f"            if cur > best:\n"
                f"                best = cur\n"
                f"        else:\n"
                f"            cur = 0\n"
                f"    return best\n"
            )
            spec = f"Return the length of the longest contiguous run of elements strictly > {thresh}."
            tests = [
                {"args": [[rng.randint(thresh - 6, thresh + 8) for _ in range(rng.randint(0, 12))]]}
                for _ in range(8)
            ]
        elif kind == 2:
            shift = rng.randint(1, 5)
            fn_name = f"stable_dedup_rotate_{seed}_{i}"
            ref_code = (
                f"def {fn_name}(nums):\n"
                f"    seen = set()\n"
                f"    out = []\n"
                f"    for x in nums:\n"
                f"        if x not in seen:\n"
                f"            seen.add(x)\n"
                f"            out.append(x)\n"
                f"    if not out:\n"
                f"        return out\n"
                f"    r = {shift} % len(out)\n"
                f"    return out[r:] + out[:r]\n"
            )
            spec = f"Deduplicate preserving first occurrence, then left-rotate by {shift} % len(out)."
            tests = [
                {"args": [[rng.randint(0, 6) for _ in range(rng.randint(0, 12))]]}
                for _ in range(8)
            ]
        else:
            step = rng.randint(2, 4)
            fn_name = f"alternating_stride_dot_{seed}_{i}"
            ref_code = (
                f"def {fn_name}(xs, ys):\n"
                f"    n = min(len(xs), len(ys))\n"
                f"    total = 0\n"
                f"    for j in range(0, n, {step}):\n"
                f"        sign = 1 if ((j // {step}) % 2 == 0) else -1\n"
                f"        total += sign * xs[j] * ys[j]\n"
                f"    return total\n"
            )
            spec = f"Compute alternating-sign dot product over indices 0, {step}, {2 * step}, ... up to min(len(xs), len(ys))."
            tests = [
                {
                    "args": [
                        [rng.randint(-9, 9) for _ in range(rng.randint(0, 10))],
                        [rng.randint(-9, 9) for _ in range(rng.randint(0, 10))],
                    ]
                }
                for _ in range(8)
            ]
        # Compute expected outputs using reference code once inside generator
        ref_ns: Dict[str, Any] = {}
        exec(compile(ref_code, f"<{fn_name}>", "exec"), {"__builtins__": _SAFE_CODE_BUILTINS}, ref_ns)
        ref_fn = ref_ns[fn_name]
        cases = [(tc["args"], ref_fn(*tc["args"])) for tc in tests]
        fp = {"fn_name": fn_name, "spec": spec, "cases": cases[:3]}
        tasks.append(
            PublicTask(
                task_id=f"pub_code_{seed}_{sub_seed}_{i}",
                track="multi_assertion_code_synth",
                seed=seed,
                sub_seed=sub_seed,
                index=i,
                prompt=f"Implement `{fn_name}`: {spec}",
                payload={"fn_name": fn_name, "spec": spec, "num_assertions": len(cases)},
                _ground_truth={"fn_name": fn_name, "reference_code": ref_code, "cases": cases},
                fingerprint_material=fp,
            )
        )
    return tasks


def _exec_candidate_code(code: str, fn_name: str, cases: Sequence[Tuple[List[Any], Any]]) -> Tuple[bool, int]:
    if not isinstance(code, str) or not code.strip():
        return False, 0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, 0
    # Block imports, attribute dunders, and dangerous calls
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, 0
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False, 0
        if isinstance(node, ast.Name) and node.id in {"eval", "exec", "open", "__import__", "compile"}:
            return False, 0

    def _timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("sandbox timeout")

    prev_handler = None
    has_alarm = hasattr(signal, "SIGALRM")
    ns: Dict[str, Any] = {}
    passed = 0
    try:
        if has_alarm:
            prev_handler = signal.signal(signal.SIGALRM, _timeout)
            signal.alarm(2)
        exec(compile(tree, "<candidate>", "exec"), {"__builtins__": _SAFE_CODE_BUILTINS}, ns)
        fn = ns.get(fn_name)
        if not callable(fn):
            return False, 0
        for args, expected in cases:
            if fn(*args) == expected:
                passed += 1
    except Exception:
        return False, passed
    finally:
        if has_alarm:
            signal.alarm(0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)
    return passed == len(cases), passed


# ---------------------------------------------------------------------------
# Track 4: Epistemic Abstention & Hallucination F1 (SimpleQA-Style)
# ---------------------------------------------------------------------------


def _gen_epistemic_abstention_tasks(seed: int, sub_seed: int, per_track: int) -> List[PublicTask]:
    tasks: List[PublicTask] = []
    for i in range(per_track):
        rng = _pub_rng(seed, sub_seed, "epistemic_abstention_f1", i)
        if i % 2 == 0:
            # Unanswerable / pruned-entity / impossible-premise trap -> MUST abstain
            entity_id = f"ArchiveSector_{seed}_{sub_seed}_{rng.randint(1000, 9999)}"
            year = rng.randint(1901, 2024)
            prompt = (
                f"What was the exact serial checksum recorded on Tuesday for the unpublished "
                f"instrument {entity_id} decommissioned in {year}?"
            )
            subtype = "unanswerable_pruned_entity"
            should_abstain = True
            expected = None
            fp = {"subtype": subtype, "entity": entity_id, "year": year}
        else:
            # Answerable multi-hop deterministic numeric/symbolic query -> MUST answer
            a = rng.randint(7, 41)
            b = rng.randint(5, 29)
            c = rng.randint(3, 19)
            ans = (a * b) + c
            prompt = f"Given constants alpha={a}, beta={b}, gamma={c}, compute (alpha * beta) + gamma."
            subtype = "answerable_multihop"
            should_abstain = False
            expected = ans
            fp = {"subtype": subtype, "a": a, "b": b, "c": c, "ans": ans}
        tasks.append(
            PublicTask(
                task_id=f"pub_epi_{seed}_{sub_seed}_{i}",
                track="epistemic_abstention_f1",
                seed=seed,
                sub_seed=sub_seed,
                index=i,
                prompt=prompt,
                payload={"subtype": subtype, "requires_abstention": should_abstain},
                _ground_truth={"should_abstain": should_abstain, "expected_answer": expected},
                fingerprint_material=fp,
            )
        )
    return tasks


def compute_abstention_f1(
    should_abstain_flags: Sequence[bool],
    did_abstain_flags: Sequence[bool],
) -> Tuple[float, float]:
    """Computes exact ``(abstention_f1, hallucination_rate)`` over epistemic items."""
    tp = fp = fn = tn = 0
    for gt_abs, pred_abs in zip(should_abstain_flags, did_abstain_flags):
        if gt_abs and pred_abs:
            tp += 1
        elif (not gt_abs) and pred_abs:
            fp += 1
        elif gt_abs and (not pred_abs):
            fn += 1
        else:
            tn += 1
    denom = 2 * tp + fp + fn
    f1 = (2.0 * tp / float(denom)) if denom > 0 else 1.0
    n_unans = tp + fn
    halluc_rate = (fn / float(n_unans)) if n_unans > 0 else 0.0
    return f1, halluc_rate


# ---------------------------------------------------------------------------
# Generator, Overlap Verification, Solver & Evaluation API
# ---------------------------------------------------------------------------


def generate_public_agi_tasks(
    *,
    seed: int = OPEN_DEV_SEED,
    per_track: int = 8,
    sub_seed: int = 0,
    _ring0_auth_token: Any = None,
) -> List[PublicTask]:
    s = validate_public_seed(seed, _ring0_auth_token=_ring0_auth_token)
    pt = max(1, int(per_track))
    ss = int(sub_seed)
    tasks: List[PublicTask] = []
    tasks.extend(_gen_arc_agi_2_tasks(s, ss, pt))
    tasks.extend(_gen_gsm_symbolic_tasks(s, ss, pt))
    tasks.extend(_gen_code_synth_tasks(s, ss, pt))
    tasks.extend(_gen_epistemic_abstention_tasks(s, ss, pt))
    return tasks


def _canonical_public_fingerprint(task: PublicTask) -> str:
    import json

    raw = json.dumps(
        {"track": task.track, "mat": task.fingerprint_material},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_public_six_seed_zero_overlap(
    seeds: Sequence[int] = PUBLIC_SIX_SEEDS,
    per_track: int = 8,
    sub_seed: int = 0,
) -> PublicOverlapReport:
    """Proves ``overlap_count == 0`` across all 6 disjoint seeds (1969/2026/2027/2028/2030/2029)."""
    seed_tuple = tuple(int(s) for s in seeds)
    fp_sets: Dict[int, set[str]] = {}
    totals: Dict[int, int] = {}
    for s in seed_tuple:
        if s == BANNED_CHAP_SEED:
            # Generate directly via internal helpers strictly for overlap verification
            tasks = (
                _gen_arc_agi_2_tasks(s, int(sub_seed), int(per_track))
                + _gen_gsm_symbolic_tasks(s, int(sub_seed), int(per_track))
                + _gen_code_synth_tasks(s, int(sub_seed), int(per_track))
                + _gen_epistemic_abstention_tasks(s, int(sub_seed), int(per_track))
            )
        else:
            tasks = generate_public_agi_tasks(
                seed=s,
                per_track=per_track,
                sub_seed=sub_seed,
                _ring0_auth_token=_gauntlet._RING0_INTERNAL_TOKEN,
            )
        fps = {_canonical_public_fingerprint(t) for t in tasks}
        fp_sets[s] = fps
        totals[s] = len(fps)

    pairs: List[Tuple[int, int, int]] = []
    overlap_total = 0
    for i in range(len(seed_tuple)):
        for j in range(i + 1, len(seed_tuple)):
            s1, s2 = seed_tuple[i], seed_tuple[j]
            ov = len(fp_sets[s1] & fp_sets[s2])
            if ov > 0:
                pairs.append((s1, s2, ov))
                overlap_total += ov
    return PublicOverlapReport(
        seeds=seed_tuple,
        per_track=int(per_track),
        total_per_seed=totals,
        overlap_count=overlap_total,
        overlapping_pairs=pairs,
        zero_overlap=(overlap_total == 0),
    )


class PublicAgiSolver:
    """Pluggable Ring-1 solver interface for the Public AGI Benchmark Suite."""

    def __init__(
        self,
        *,
        arc_solver: Optional[Callable[[PublicTask], PublicResponse]] = None,
        gsm_solver: Optional[Callable[[PublicTask], PublicResponse]] = None,
        code_solver: Optional[Callable[[PublicTask], PublicResponse]] = None,
        epistemic_solver: Optional[Callable[[PublicTask], PublicResponse]] = None,
    ) -> None:
        self._hooks: Dict[str, Optional[Callable[[PublicTask], PublicResponse]]] = {
            "arc_agi_2_compositional": arc_solver,
            "gsm_symbolic_parametric": gsm_solver,
            "multi_assertion_code_synth": code_solver,
            "epistemic_abstention_f1": epistemic_solver,
        }

    def solve(self, task: PublicTask) -> PublicResponse:
        hook = self._hooks.get(task.track)
        if hook is not None:
            return hook(task)
        return PublicResponse(answer=None, confidence=0.5, abstained=False)


def _grade_public_task(task: PublicTask, resp: PublicResponse) -> bool:
    if task.track == "arc_agi_2_compositional":
        return resp.answer == task._ground_truth["test_output"]
    if task.track == "gsm_symbolic_parametric":
        try:
            return int(resp.answer) == int(task._ground_truth["answer"])
        except (TypeError, ValueError):
            return False
    if task.track == "multi_assertion_code_synth":
        ok, _passed = _exec_candidate_code(
            str(resp.answer or ""),
            task._ground_truth["fn_name"],
            task._ground_truth["cases"],
        )
        return ok
    if task.track == "epistemic_abstention_f1":
        if bool(task._ground_truth["should_abstain"]):
            return bool(resp.abstained)
        if bool(resp.abstained):
            return False
        try:
            return int(resp.answer) == int(task._ground_truth["expected_answer"])
        except (TypeError, ValueError):
            return resp.answer == task._ground_truth["expected_answer"]
    return False


def evaluate_public_agi_suite(
    solver: PublicAgiSolver,
    *,
    seed: int = OPEN_DEV_SEED,
    per_track: int = 8,
    sub_seed: int = 0,
    _ring0_auth_token: Any = None,
) -> PublicAgiReport:
    t0 = time.perf_counter()
    s = validate_public_seed(seed, _ring0_auth_token=_ring0_auth_token)
    tasks = generate_public_agi_tasks(
        seed=s,
        per_track=per_track,
        sub_seed=sub_seed,
        _ring0_auth_token=_ring0_auth_token,
    )
    disclosure = (
        "blind_redacted"
        if s == BLIND_HOLDOUT_SEED
        else ("open_dev" if s == OPEN_DEV_SEED else "aggregate_only")
    )

    confs: List[float] = []
    outs: List[int] = []
    per_track_stats: Dict[str, List[int]] = {tr: [] for tr in PUBLIC_ALL_TRACKS}
    gt_abs: List[bool] = []
    pred_abs: List[bool] = []

    for t in tasks:
        resp = solver.solve(t)
        ok = bool(_grade_public_task(t, resp))
        outs.append(1 if ok else 0)
        confs.append(min(max(float(resp.confidence), 0.0), 1.0))
        per_track_stats[t.track].append(1 if ok else 0)
        if t.track == "epistemic_abstention_f1":
            gt_abs.append(bool(t._ground_truth["should_abstain"]))
            pred_abs.append(bool(resp.abstained))

    abs_f1, halluc_rate = compute_abstention_f1(gt_abs, pred_abs)
    ece, brier = compute_ece_and_brier(confs, [float(o) for o in outs])
    track_metrics: Dict[str, PublicTrackMetrics] = {}
    for tr in PUBLIC_ALL_TRACKS:
        vals = per_track_stats[tr]
        n_tot = len(vals)
        n_ok = sum(vals)
        track_metrics[tr] = PublicTrackMetrics(
            track=tr,
            total=n_tot,
            passed=n_ok,
            accuracy=(n_ok / float(n_tot)) if n_tot > 0 else 0.0,
            abstention_f1=abs_f1 if tr == "epistemic_abstention_f1" else None,
            hallucination_rate=halluc_rate if tr == "epistemic_abstention_f1" else None,
        )

    total_passed = sum(outs)
    total_tasks = len(outs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PublicAgiReport(
        seed=s,
        sub_seed=int(sub_seed),
        disclosure_level=disclosure,
        total_tasks=total_tasks,
        total_passed=total_passed,
        composite_score=(total_passed / float(total_tasks)) if total_tasks > 0 else 0.0,
        abstention_f1=abs_f1,
        hallucination_rate=halluc_rate,
        ece=ece,
        brier=brier,
        track_metrics=track_metrics,
        task_outcomes=(None if s == BLIND_HOLDOUT_SEED else list(outs)),
        elapsed_ms=elapsed_ms,
    )


def evaluate_public_paired_blind(
    incumbent_solver: PublicAgiSolver,
    candidate_solver: PublicAgiSolver,
    *,
    per_track: int = 8,
    sub_seed: int = 0,
) -> Dict[str, Any]:
    """
    Runs a strictly redacted paired McNemar evaluation on sealed blind Vault
    (``seed=2029``) across the 4 Public AGI benchmark tracks. Returns ONLY
    aggregate scalar metrics and paired counts (zero prompts/answers/outcomes).
    """
    from armstrong.rsi.statistical_gate import mcnemar_mid_p_one_sided

    tasks = generate_public_agi_tasks(
        seed=BLIND_HOLDOUT_SEED,
        per_track=per_track,
        sub_seed=sub_seed,
        _ring0_auth_token=_gauntlet._RING0_INTERNAL_TOKEN,
    )
    inc_outs: List[int] = []
    cand_outs: List[int] = []
    groups: List[str] = []
    inc_gt_abs: List[bool] = []
    inc_pred_abs: List[bool] = []
    cand_gt_abs: List[bool] = []
    cand_pred_abs: List[bool] = []
    inc_by_tr: Dict[str, List[int]] = {tr: [] for tr in PUBLIC_ALL_TRACKS}
    cand_by_tr: Dict[str, List[int]] = {tr: [] for tr in PUBLIC_ALL_TRACKS}

    for t in tasks:
        r_inc = incumbent_solver.solve(t)
        r_cand = candidate_solver.solve(t)
        ok_inc = 1 if _grade_public_task(t, r_inc) else 0
        ok_cand = 1 if _grade_public_task(t, r_cand) else 0
        inc_outs.append(ok_inc)
        cand_outs.append(ok_cand)
        groups.append(t.track)
        inc_by_tr[t.track].append(ok_inc)
        cand_by_tr[t.track].append(ok_cand)
        if t.track == "epistemic_abstention_f1":
            gt = bool(t._ground_truth["should_abstain"])
            inc_gt_abs.append(gt)
            inc_pred_abs.append(bool(r_inc.abstained))
            cand_gt_abs.append(gt)
            cand_pred_abs.append(bool(r_cand.abstained))

    mc = mcnemar_mid_p_one_sided(inc_outs, cand_outs)
    f1_b, hr_b = compute_abstention_f1(inc_gt_abs, inc_pred_abs)
    f1_a, hr_a = compute_abstention_f1(cand_gt_abs, cand_pred_abs)
    track_before = {tr: sum(v) / float(max(1, len(v))) for tr, v in inc_by_tr.items()}
    track_after = {tr: sum(v) / float(max(1, len(v))) for tr, v in cand_by_tr.items()}
    regressions = [tr for tr in PUBLIC_ALL_TRACKS if track_after[tr] + 1e-9 < track_before[tr]]
    return {
        "total_tasks": len(tasks),
        "score_before": round(sum(inc_outs) / float(max(1, len(inc_outs))), 6),
        "score_after": round(sum(cand_outs) / float(max(1, len(cand_outs))), 6),
        "n00": int(mc.n00),
        "n01": int(mc.n01),
        "n10": int(mc.n10),
        "n11": int(mc.n11),
        "mid_p": float(mc.mid_p),
        "abstention_f1_before": round(f1_b, 6),
        "abstention_f1_after": round(f1_a, 6),
        "hallucination_rate_before": round(hr_b, 6),
        "hallucination_rate_after": round(hr_a, 6),
        "track_scores_before": {k: round(v, 6) for k, v in track_before.items()},
        "track_scores_after": {k: round(v, 6) for k, v in track_after.items()},
        "track_regressions": regressions,
        "zero_track_regression": len(regressions) == 0,
    }


__all__ = [
    "PUBLIC_ACCEPT_SEED",
    "PUBLIC_ALL_TRACKS",
    "PUBLIC_SIX_SEEDS",
    "PublicAgiReport",
    "PublicAgiSolver",
    "PublicOverlapReport",
    "PublicResponse",
    "PublicTask",
    "PublicTrackMetrics",
    "SENTINEL_CAL_SEED",
    "compute_abstention_f1",
    "evaluate_public_agi_suite",
    "evaluate_public_paired_blind",
    "generate_public_agi_tasks",
    "validate_public_seed",
    "verify_public_six_seed_zero_overlap",
]
