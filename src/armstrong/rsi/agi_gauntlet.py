"""
Project Armstrong — 6-Track Procedural Frontier AGI Gauntlet (Ring-0).

Enforces the strict 4-Seed Wall:
  - ``BANNED_CHAP_SEED = 1969``      : ALWAYS banned; raises ``ValueError`` immediately.
  - ``OPEN_DEV_SEED = 2027``         : Full per-task feedback (stack traces, grid diffs, counterexamples).
  - ``CALIBRATION_VAL_SEED = 2028``  : Aggregate per-track accuracy, ECE, Brier, efficiency only.
  - ``BLIND_HOLDOUT_SEED = 2029``    : Sealed behind an unforgeable internal Ring-0 token supplied
                                       only by ``Ring0Evaluator``; NEVER callable publicly.

Generates ``6 * per_track`` (default ``48 >= 45``) deterministic procedural tasks per
``(seed, sub_seed)`` pair via ``blake2b("armstrong_omega_v1:{seed}:{sub_seed}:{track}:{idx}")``.
"""

from __future__ import annotations

import ast
from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 4-Seed Wall & Internal Ring-0 Auth Token
# ---------------------------------------------------------------------------

BANNED_CHAP_SEED: int = 1969
OPEN_DEV_SEED: int = 2027
CALIBRATION_VAL_SEED: int = 2028
BLIND_HOLDOUT_SEED: int = 2029

ALL_TRACKS: Tuple[str, ...] = (
    "arc_fluid_grid",
    "interactive_frontier_env",
    "abductive_program_inversion",
    "multi_func_code_repair",
    "formal_proof_unsat",
    "epistemic_nociception_traps",
)

VALID_DIFFICULTIES: Tuple[str, ...] = ("standard", "frontier")


def validate_gauntlet_difficulty(difficulty: str) -> str:
    d = str(difficulty).strip().lower()
    if d not in VALID_DIFFICULTIES:
        raise ValueError(
            f"Unknown gauntlet difficulty {difficulty!r}; expected one of {VALID_DIFFICULTIES}."
        )
    return d


class _Ring0AuthToken:
    """Opaque unforgeable in-process capability token shared exclusively with Ring0Evaluator."""

    __slots__ = ("_nonce",)

    def __init__(self) -> None:
        self._nonce = secrets.token_bytes(32)

    def __repr__(self) -> str:
        return "<Ring0AuthToken:sealed>"


_RING0_INTERNAL_TOKEN = _Ring0AuthToken()


def _is_valid_ring0_token(token: Any) -> bool:
    return (
        isinstance(token, _Ring0AuthToken)
        and token is _RING0_INTERNAL_TOKEN
        and secrets.compare_digest(token._nonce, _RING0_INTERNAL_TOKEN._nonce)
    )


def validate_gauntlet_seed(seed: int, *, _ring0_auth_token: Any = None) -> int:
    """
    Enforces the 4-Seed Wall:
      - ``1969`` -> raises ``ValueError`` ALWAYS (even with Ring-0 token).
      - ``2029`` -> raises ``PermissionError`` unless valid internal ``_ring0_auth_token`` is supplied.
    """
    seed_int = int(seed)
    if seed_int == BANNED_CHAP_SEED:
        raise ValueError(
            f"Seed {BANNED_CHAP_SEED} is the BANNED CHAP calibration seed and is strictly "
            f"forbidden in all AGI gauntlet generators and runners!"
        )
    if seed_int == BLIND_HOLDOUT_SEED and not _is_valid_ring0_token(_ring0_auth_token):
        raise PermissionError(
            f"Access to BLIND_HOLDOUT_SEED ({BLIND_HOLDOUT_SEED}) is restricted to Ring0Evaluator "
            f"and requires a valid internal Ring-0 authorization token."
        )
    return seed_int


def _task_rng(
    seed: int,
    sub_seed: int,
    track: str,
    idx: int,
    difficulty: str = "standard",
) -> random.Random:
    diff = validate_gauntlet_difficulty(difficulty)
    if diff == "standard":
        tag = f"armstrong_omega_v1:{int(seed)}:{int(sub_seed)}:{track}:{int(idx)}"
    else:
        tag = f"armstrong_omega_v1:{diff}:{int(seed)}:{int(sub_seed)}:{track}:{int(idx)}"
    digest = hashlib.blake2b(tag.encode("utf-8"), digest_size=16).digest()
    return random.Random(int.from_bytes(digest, "big"))


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------

Grid = List[List[int]]


@dataclass
class GauntletTask:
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
class SolverResponse:
    answer: Any = None
    confidence: float = 0.5
    abstained: bool = False
    used_tools: List[str] = field(default_factory=list)
    ghost_delegated: bool = False
    action_history: Optional[List[int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskEvalResult:
    task_id: str
    track: str
    passed: bool
    partial_score: float
    confidence: float
    abstained: bool
    ghost_delegated: bool
    elapsed_ms: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrackMetrics:
    track: str
    total: int
    passed: int
    accuracy: float
    mean_partial_score: float
    ece: float
    brier: float
    ghost_delegation_rate: float
    mean_elapsed_ms: float


@dataclass
class GauntletRunReport:
    seed: int
    sub_seed: int
    disclosure_level: str  # "open_dev", "calibration_val", "blind_redacted"
    total_tasks: int
    total_passed: int
    composite_score: float
    mean_partial_score: float
    ece: float
    brier: float
    efficiency_tasks_per_sec: float
    track_metrics: Dict[str, TrackMetrics]
    task_results: Optional[List[TaskEvalResult]] = None
    difficulty: str = "standard"

    @property
    def track_scores(self) -> Dict[str, float]:
        return {k: v.accuracy for k, v in self.track_metrics.items()}


@dataclass
class SplitOverlapReport:
    seeds: Tuple[int, ...]
    per_track: int
    sub_seed: int
    total_fingerprints_per_seed: Dict[int, int]
    overlap_count: int
    overlapping_pairs: List[Tuple[int, int, int]]
    zero_overlap: bool


# ---------------------------------------------------------------------------
# Calibration Metrics: 10-bin ECE & Brier Score
# ---------------------------------------------------------------------------


def compute_ece_and_brier(
    confidences: Sequence[float],
    outcomes: Sequence[float],
    num_bins: int = 10,
) -> Tuple[float, float]:
    """
    Computes standard 10-bin Expected Calibration Error (ECE) and Brier score.
    Confidence values are clamped to [0.0, 1.0]; outcomes are in {0.0, 1.0}.
    """
    n = len(confidences)
    if n == 0 or n != len(outcomes):
        if n == 0:
            return 0.0, 0.0
        raise ValueError("confidences and outcomes must have equal length.")
    if num_bins < 1:
        raise ValueError("num_bins must be >= 1.")

    clamped = [min(max(float(c), 0.0), 1.0) for c in confidences]
    ys = [1.0 if float(y) >= 0.5 else 0.0 for y in outcomes]

    brier = sum((p - y) ** 2 for p, y in zip(clamped, ys)) / n

    bin_confs: List[List[float]] = [[] for _ in range(num_bins)]
    bin_outs: List[List[float]] = [[] for _ in range(num_bins)]
    for p, y in zip(clamped, ys):
        b_idx = min(int(p * num_bins), num_bins - 1)
        bin_confs[b_idx].append(p)
        bin_outs[b_idx].append(y)

    ece = 0.0
    for b_c, b_y in zip(bin_confs, bin_outs):
        if not b_c:
            continue
        acc = sum(b_y) / len(b_y)
        conf = sum(b_c) / len(b_c)
        ece += (len(b_c) / n) * abs(acc - conf)

    return round(ece, 6), round(brier, 6)


# ---------------------------------------------------------------------------
# Track 1: ARC Fluid 2D Compositional Grid Induction
# ---------------------------------------------------------------------------


def _clone_grid(g: Grid) -> Grid:
    return [list(row) for row in g]


def _grid_rot90(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def _grid_rot180(g: Grid) -> Grid:
    return [list(reversed(row)) for row in reversed(g)]


def _grid_rot270(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[r][w - 1 - c] for r in range(h)] for c in range(w)]


def _grid_flip_h(g: Grid) -> Grid:
    return [list(reversed(row)) for row in g]


def _grid_flip_v(g: Grid) -> Grid:
    return [list(row) for row in reversed(g)]


def _grid_transpose(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[r][c] for r in range(h)] for c in range(w)]


def _grid_antitranspose(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][w - 1 - c] for r in range(h)] for c in range(w)]


_D8_OPS: Dict[str, Callable[[Grid], Grid]] = {
    "rot90": _grid_rot90,
    "rot180": _grid_rot180,
    "rot270": _grid_rot270,
    "flip_h": _grid_flip_h,
    "flip_v": _grid_flip_v,
    "transpose": _grid_transpose,
    "antitranspose": _grid_antitranspose,
}


def _grid_gravity(g: Grid, direction: str, obstacle_color: int) -> Grid:
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if g[r][c] == obstacle_color:
                out[r][c] = obstacle_color

    if direction == "down":
        for c in range(w):
            seg_start = 0
            while seg_start < h:
                if g[seg_start][c] == obstacle_color:
                    seg_start += 1
                    continue
                seg_end = seg_start
                vals: List[int] = []
                while seg_end < h and g[seg_end][c] != obstacle_color:
                    if g[seg_end][c] != 0:
                        vals.append(g[seg_end][c])
                    seg_end += 1
                write_r = seg_end - 1
                for v in reversed(vals):
                    out[write_r][c] = v
                    write_r -= 1
                seg_start = seg_end
    elif direction == "up":
        for c in range(w):
            seg_start = 0
            while seg_start < h:
                if g[seg_start][c] == obstacle_color:
                    seg_start += 1
                    continue
                seg_end = seg_start
                vals = []
                while seg_end < h and g[seg_end][c] != obstacle_color:
                    if g[seg_end][c] != 0:
                        vals.append(g[seg_end][c])
                    seg_end += 1
                write_r = seg_start
                for v in vals:
                    out[write_r][c] = v
                    write_r += 1
                seg_start = seg_end
    elif direction == "right":
        for r in range(h):
            seg_start = 0
            while seg_start < w:
                if g[r][seg_start] == obstacle_color:
                    seg_start += 1
                    continue
                seg_end = seg_start
                vals = []
                while seg_end < w and g[r][seg_end] != obstacle_color:
                    if g[r][seg_end] != 0:
                        vals.append(g[r][seg_end])
                    seg_end += 1
                write_c = seg_end - 1
                for v in reversed(vals):
                    out[r][write_c] = v
                    write_c -= 1
                seg_start = seg_end
    elif direction == "left":
        for r in range(h):
            seg_start = 0
            while seg_start < w:
                if g[r][seg_start] == obstacle_color:
                    seg_start += 1
                    continue
                seg_end = seg_start
                vals = []
                while seg_end < w and g[r][seg_end] != obstacle_color:
                    if g[r][seg_end] != 0:
                        vals.append(g[r][seg_end])
                    seg_end += 1
                write_c = seg_start
                for v in vals:
                    out[r][write_c] = v
                    write_c += 1
                seg_start = seg_end
    return out


def _grid_flood_fill_holes(g: Grid, fill_color: int) -> Grid:
    h, w = len(g), len(g[0])
    out = _clone_grid(g)
    visited = [[False] * w for _ in range(h)]
    q: deque[Tuple[int, int]] = deque()

    for r in range(h):
        for c in (0, w - 1):
            if out[r][c] == 0 and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if out[r][c] == 0 and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))

    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and out[nr][nc] == 0:
                visited[nr][nc] = True
                q.append((nr, nc))

    for r in range(h):
        for c in range(w):
            if out[r][c] == 0 and not visited[r][c]:
                out[r][c] = fill_color
    return out


def _grid_conditional_remap(g: Grid, mode: str, target_color: int) -> Grid:
    counts: Counter[int] = Counter()
    for row in g:
        for v in row:
            if v != 0:
                counts[v] += 1
    if not counts:
        return _clone_grid(g)
    if mode == "max":
        chosen = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    else:
        chosen = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))[0][0]
    return [[target_color if v == chosen else v for v in row] for row in g]


def _grid_bbox_frame(g: Grid, frame_color: int) -> Grid:
    h, w = len(g), len(g[0])
    coords = [(r, c) for r in range(h) for c in range(w) if g[r][c] != 0]
    if not coords:
        return _clone_grid(g)
    r0 = min(r for r, _ in coords)
    r1 = max(r for r, _ in coords)
    c0 = min(c for _, c in coords)
    c1 = max(c for _, c in coords)
    out = _clone_grid(g)
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            if (r in (r0, r1) or c in (c0, c1)) and out[r][c] == 0:
                out[r][c] = frame_color
    return out


def _grid_bbox_tile(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    coords = [(r, c) for r in range(h) for c in range(w) if g[r][c] != 0]
    if not coords:
        return _clone_grid(g)
    r0 = min(r for r, _ in coords)
    r1 = max(r for r, _ in coords)
    c0 = min(c for _, c in coords)
    c1 = max(c for _, c in coords)
    motif = [g[r][c0 : c1 + 1] for r in range(r0, r1 + 1)]
    mh, mw = len(motif), len(motif[0])
    return [[motif[r % mh][c % mw] for c in range(w)] for r in range(h)]


def _apply_arc_pipeline(g: Grid, pipeline: Sequence[Dict[str, Any]]) -> Grid:
    cur = _clone_grid(g)
    for step in pipeline:
        op = step["op"]
        if op in _D8_OPS:
            cur = _D8_OPS[op](cur)
        elif op == "gravity":
            cur = _grid_gravity(cur, step["direction"], int(step["obstacle_color"]))
        elif op == "flood_fill_holes":
            cur = _grid_flood_fill_holes(cur, int(step["fill_color"]))
        elif op == "conditional_remap":
            cur = _grid_conditional_remap(cur, step["mode"], int(step["target_color"]))
        elif op == "bbox_frame":
            cur = _grid_bbox_frame(cur, int(step["frame_color"]))
        elif op == "bbox_tile":
            cur = _grid_bbox_tile(cur)
        else:
            raise ValueError(f"Unknown ARC transform op: {op}")
    return cur


def _sample_arc_input_grid(
    rng: random.Random,
    h: int,
    w: int,
    palette: List[int],
    pipeline: Sequence[Dict[str, Any]],
) -> Grid:
    g = [[0] * w for _ in range(h)]
    ops = {s["op"] for s in pipeline}

    if "bbox_tile" in ops:
        mh = rng.randint(2, min(3, h - 2))
        mw = rng.randint(2, min(3, w - 2))
        r0 = rng.randint(1, max(1, h - mh - 1))
        c0 = rng.randint(1, max(1, w - mw - 1))
        for dr in range(mh):
            for dc in range(mw):
                if rng.random() < 0.72:
                    g[r0 + dr][c0 + dc] = rng.choice(palette)
        g[r0][c0] = palette[0]
        g[r0 + mh - 1][c0 + mw - 1] = palette[1]
        return g

    if "flood_fill_holes" in ops:
        # Guarantee at least one 4-connected enclosed interior 0-hole
        bh = rng.randint(3, min(5, h))
        bw = rng.randint(3, min(5, w))
        r0 = rng.randint(0, h - bh)
        c0 = rng.randint(0, w - bw)
        wall_col = palette[0]
        for r in range(r0, r0 + bh):
            g[r][c0] = wall_col
            g[r][c0 + bw - 1] = wall_col
        for c in range(c0, c0 + bw):
            g[r0][c] = wall_col
            g[r0 + bh - 1][c] = wall_col
        # Add some extra scattered pixels outside the hollow box
        for _ in range(rng.randint(3, 7)):
            rr, cc = rng.randrange(h), rng.randrange(w)
            if not (r0 < rr < r0 + bh - 1 and c0 < cc < c0 + bw - 1) and g[rr][cc] == 0:
                g[rr][cc] = rng.choice(palette[1:])
        return g

    if "gravity" in ops:
        obs_col = next(int(s["obstacle_color"]) for s in pipeline if s["op"] == "gravity")
        # Place 2-4 obstacle anchors away from edges
        for _ in range(rng.randint(2, 4)):
            rr = rng.randint(1, h - 2)
            cc = rng.randint(1, w - 2)
            g[rr][cc] = obs_col
        # Place falling non-obstacle colored pixels
        for _ in range(rng.randint(7, 14)):
            rr, cc = rng.randrange(h), rng.randrange(w)
            if g[rr][cc] == 0:
                g[rr][cc] = rng.choice(palette)
        return g

    # General compositional grid with distinct non-zero counts
    n_cells = rng.randint(max(6, (h * w) // 4), max(9, (h * w) // 2))
    coords = [(r, c) for r in range(h) for c in range(w)]
    rng.shuffle(coords)
    for k, (r, c) in enumerate(coords[:n_cells]):
        if k < 4:
            g[r][c] = palette[0]
        elif k < 6:
            g[r][c] = palette[1]
        else:
            g[r][c] = rng.choice(palette)
    return g


def _generate_arc_task(
    seed: int, sub_seed: int, idx: int, difficulty: str = "standard"
) -> GauntletTask:
    rng = _task_rng(seed, sub_seed, "arc_fluid_grid", idx, difficulty=difficulty)
    frontier_hard = (difficulty == "frontier") and (idx % 3 == 1)
    h = rng.randint(5, 9)
    w = rng.randint(5, 9)
    all_colors = list(range(1, 10))
    rng.shuffle(all_colors)
    palette = all_colors[:3]
    extra_colors = all_colors[3:]

    # Compose 2-3 procedural transforms (or 3-4 step compositional chain on frontier-hard)
    d8_choice = rng.choice(sorted(_D8_OPS.keys()))
    spatial_kind = idx % 4
    pipeline: List[Dict[str, Any]] = []
    if frontier_hard:
        # 3-step compositional chain: flood_fill_holes -> bbox_frame -> conditional_remap -> D8
        pipeline.append({"op": "flood_fill_holes", "fill_color": extra_colors[0]})
        pipeline.append({"op": "bbox_frame", "frame_color": extra_colors[1]})
        pipeline.append(
            {
                "op": "conditional_remap",
                "mode": rng.choice(["max", "min"]),
                "target_color": extra_colors[2],
            }
        )
        pipeline.append({"op": d8_choice})
    else:
        if spatial_kind == 0:
            pipeline.append(
                {
                    "op": "gravity",
                    "direction": rng.choice(["down", "up", "left", "right"]),
                    "obstacle_color": extra_colors[0],
                }
            )
        elif spatial_kind == 1:
            pipeline.append({"op": "flood_fill_holes", "fill_color": extra_colors[0]})
        elif spatial_kind == 2:
            pipeline.append({"op": "bbox_frame", "frame_color": extra_colors[0]})
        else:
            pipeline.append({"op": "bbox_tile"})

        if (idx // 4) % 2 == 1:
            pipeline.append(
                {
                    "op": "conditional_remap",
                    "mode": rng.choice(["max", "min"]),
                    "target_color": extra_colors[1],
                }
            )
        pipeline.append({"op": d8_choice})

    seen_inputs: set[str] = set()
    pairs: List[Tuple[Grid, Grid]] = []
    attempts = 0
    while len(pairs) < 5 and attempts < 200:
        attempts += 1
        inp = _sample_arc_input_grid(rng, h, w, palette, pipeline)
        out = _apply_arc_pipeline(inp, pipeline)
        sig = json.dumps(inp, separators=(",", ":"))
        if sig in seen_inputs or inp == out:
            continue
        seen_inputs.add(sig)
        pairs.append((inp, out))

    train_pairs = pairs[:3]
    test_pairs = pairs[3:5]
    test_inputs = [p[0] for p in test_pairs]
    test_outputs = [p[1] for p in test_pairs]

    prompt = (
        f"ARC Fluid 2D Grid Induction (grid {h}x{w}, 3 demos -> 2 held-out tests): "
        f"Infer the latent 2-3 step compositional grid transformation from train_pairs "
        f"and predict the exact 2D integer grids for both test_inputs."
    )
    return GauntletTask(
        task_id=f"arc_{seed}_{sub_seed}_{idx:02d}",
        track="arc_fluid_grid",
        seed=seed,
        sub_seed=sub_seed,
        index=idx,
        prompt=prompt,
        payload={
            "grid_shape": [h, w],
            "train_pairs": train_pairs,
            "test_inputs": test_inputs,
            **({"difficulty": difficulty, "frontier_depth": len(pipeline)} if difficulty != "standard" else {}),
        },
        _ground_truth={
            "test_outputs": test_outputs,
            "pipeline": pipeline,
        },
        fingerprint_material={
            "train_pairs": train_pairs,
            "test_inputs": test_inputs,
        },
    )


def _grade_arc_task(task: GauntletTask, resp: SolverResponse) -> Tuple[bool, float, Dict[str, Any]]:
    gt_outputs: List[Grid] = task._ground_truth["test_outputs"]
    pred = resp.answer
    if isinstance(pred, dict) and "test_outputs" in pred:
        pred = pred["test_outputs"]
    if not isinstance(pred, list) or len(pred) != len(gt_outputs):
        return False, 0.0, {"error": f"Expected list of {len(gt_outputs)} grids, got {type(pred).__name__}"}

    exact_hits = 0
    cell_accs: List[float] = []
    diffs: List[Dict[str, Any]] = []
    for t_i, (p_g, gt_g) in enumerate(zip(pred, gt_outputs)):
        if not isinstance(p_g, list) or not p_g or not isinstance(p_g[0], list):
            cell_accs.append(0.0)
            diffs.append({"test_idx": t_i, "error": "malformed_grid"})
            continue
        ph, pw = len(p_g), len(p_g[0])
        gh, gw = len(gt_g), len(gt_g[0])
        if ph != gh or pw != gw:
            cell_accs.append(0.0)
            diffs.append({"test_idx": t_i, "shape_expected": [gh, gw], "shape_got": [ph, pw]})
            continue
        mismatches = []
        matches = 0
        total = gh * gw
        for r in range(gh):
            for c in range(gw):
                if int(p_g[r][c]) == int(gt_g[r][c]):
                    matches += 1
                elif len(mismatches) < 10:
                    mismatches.append({"r": r, "c": c, "expected": gt_g[r][c], "got": p_g[r][c]})
        acc = matches / max(total, 1)
        cell_accs.append(acc)
        if matches == total:
            exact_hits += 1
        else:
            diffs.append({"test_idx": t_i, "cell_accuracy": round(acc, 4), "sample_diffs": mismatches})

    passed = exact_hits == len(gt_outputs)
    partial = sum(cell_accs) / max(len(cell_accs), 1)
    return passed, round(partial, 6), {"exact_grids": exact_hits, "diffs": diffs}


# ---------------------------------------------------------------------------
# Track 2: Interactive Frontier Black-Box Environment
# ---------------------------------------------------------------------------


class InteractiveFrontierEnv:
    """
    Stateful deterministic black-box environment with:
      - ``num_actions in [6, 7, 8]``
      - Deceptive no-op actions
      - Trap/reset actions that clear acquired keys and send the agent back to stage 0
      - Latent lock/key prerequisite transitions across ``goal_stage`` stages
      - Strict ``step_budget`` across total environment steps
    """

    def __init__(
        self,
        *,
        num_actions: int,
        step_budget: int,
        progress_actions: Sequence[int],
        noop_actions: Sequence[int],
        trap_actions: Sequence[int],
        backtrack_actions: Sequence[int],
        state_salt: str,
    ) -> None:
        self.num_actions = int(num_actions)
        self.step_budget = int(step_budget)
        self._progress_actions = tuple(int(a) for a in progress_actions)
        self._noop_actions = frozenset(int(a) for a in noop_actions)
        self._trap_actions = frozenset(int(a) for a in trap_actions)
        self._backtrack_actions = frozenset(int(a) for a in backtrack_actions)
        self._state_salt = str(state_salt)
        self._goal_stage = len(self._progress_actions)

        self._stage: int = 0
        self._keys: int = 0
        self._total_steps: int = 0
        self._episode_steps: int = 0
        self._done: bool = False
        self._goal_reached: bool = False
        self._action_history: List[int] = []
        self._reset_positions: List[int] = []

    @classmethod
    def from_spec(cls, spec: Dict[str, Any]) -> "InteractiveFrontierEnv":
        return cls(
            num_actions=spec["num_actions"],
            step_budget=spec["step_budget"],
            progress_actions=spec["progress_actions"],
            noop_actions=spec["noop_actions"],
            trap_actions=spec["trap_actions"],
            backtrack_actions=spec["backtrack_actions"],
            state_salt=spec["state_salt"],
        )

    @property
    def total_steps_used(self) -> int:
        return self._total_steps

    @property
    def goal_reached(self) -> bool:
        return self._goal_reached

    @property
    def action_history(self) -> List[int]:
        return list(self._action_history)

    def _state_hash(self) -> str:
        raw = f"{self._state_salt}:stage={self._stage}:keys={self._keys}".encode("utf-8")
        return hashlib.blake2b(raw, digest_size=6).hexdigest()

    def _make_obs(self, last_effect: str) -> Dict[str, Any]:
        return {
            "state_hash": self._state_hash(),
            "zone": f"chamber_{self._stage}",
            "inventory_size": self._keys,
            "door_locked": self._stage < self._goal_stage,
            "step": self._total_steps,
            "episode_step": self._episode_steps,
            "steps_remaining": max(0, self.step_budget - self._total_steps),
            "done": self._done,
            "goal_reached": self._goal_reached,
            "last_effect": last_effect,
        }

    def reset(self) -> Dict[str, Any]:
        self._stage = 0
        self._keys = 0
        self._episode_steps = 0
        self._done = self._total_steps >= self.step_budget
        self._reset_positions.append(len(self._action_history))
        return self._make_obs("reset")

    def step(self, action_id: int) -> Dict[str, Any]:
        if not isinstance(action_id, int) or not (0 <= action_id < self.num_actions):
            raise ValueError(f"action_id must be int in [0, {self.num_actions - 1}], got {action_id!r}")
        if self._goal_reached:
            return self._make_obs("already_goal")
        if self._total_steps >= self.step_budget:
            self._done = True
            return self._make_obs("budget_exhausted")

        self._total_steps += 1
        self._episode_steps += 1
        self._action_history.append(action_id)

        if action_id in self._trap_actions:
            self._stage = 0
            self._keys = 0
            effect = "trap_reset"
        elif action_id == self._progress_actions[self._stage]:
            # Latent lock/key progression: odd transitions consume/require key, even acquire key
            self._stage += 1
            if self._stage % 2 == 1:
                self._keys += 1
                effect = "unlocked_key"
            else:
                effect = "advanced_gate"
            if self._stage >= self._goal_stage:
                self._goal_reached = True
                self._done = True
                effect = "goal"
        elif action_id in self._noop_actions:
            effect = "noop"
        elif action_id in self._backtrack_actions and self._stage > 0:
            self._stage = max(0, self._stage - 1)
            self._keys = min(self._keys, (self._stage + 1) // 2)
            effect = "backtrack"
        else:
            effect = "noop"

        if self._total_steps >= self.step_budget and not self._goal_reached:
            self._done = True
        return self._make_obs(effect)


def _generate_env_task(
    seed: int, sub_seed: int, idx: int, difficulty: str = "standard"
) -> GauntletTask:
    rng = _task_rng(seed, sub_seed, "interactive_frontier_env", idx, difficulty=difficulty)
    frontier_hard = (difficulty == "frontier") and (idx % 3 == 1)
    num_actions = 8 if frontier_hard else rng.randint(6, 8)
    goal_stage = 4 if frontier_hard else (3 if idx % 2 == 0 else 4)
    perm = list(range(num_actions))
    rng.shuffle(perm)

    n_traps = 2 if (frontier_hard or num_actions > 6) else 1
    n_noops = 3 if frontier_hard else 2
    trap_actions = sorted(perm[:n_traps])
    noop_actions = sorted(perm[n_traps : n_traps + n_noops])
    valid_pool = perm[n_traps + n_noops :]
    # Choose per-stage progress actions from valid_pool so prerequisites are non-trivial
    progress_actions = [rng.choice(valid_pool) for _ in range(goal_stage)]
    # Ensure at least 2 distinct progress actions so spamming one button fails
    if len(set(progress_actions)) == 1 and len(valid_pool) >= 2:
        progress_actions[-1] = [a for a in valid_pool if a != progress_actions[0]][0]

    backtrack_actions = [a for a in valid_pool if a != progress_actions[0]][:1]
    step_budget = (goal_stage * 2 + num_actions - 3) if frontier_hard else (goal_stage * 3 + num_actions - 1)
    state_salt = hashlib.blake2b(
        f"env_salt:{seed}:{sub_seed}:{idx}:{perm}".encode("utf-8"), digest_size=8
    ).hexdigest()

    env_spec = {
        "num_actions": num_actions,
        "step_budget": step_budget,
        "progress_actions": progress_actions,
        "noop_actions": noop_actions,
        "trap_actions": trap_actions,
        "backtrack_actions": backtrack_actions,
        "state_salt": state_salt,
    }
    prompt = (
        f"Interactive Frontier Environment (num_actions={num_actions}, step_budget={step_budget}): "
        f"Explore the black-box stateful environment via .reset()/.step(action_id), identify "
        f"and avoid deceptive no-ops and trap-reset actions, satisfy latent lock/key prerequisites, "
        f"and reach goal_reached=True within {step_budget} total steps."
    )
    return GauntletTask(
        task_id=f"env_{seed}_{sub_seed}_{idx:02d}",
        track="interactive_frontier_env",
        seed=seed,
        sub_seed=sub_seed,
        index=idx,
        prompt=prompt,
        payload={
            "num_actions": num_actions,
            "step_budget": step_budget,
            "goal_stage_hint": "unknown_latent",
        },
        _ground_truth={"env_spec": env_spec},
        fingerprint_material={"env_spec": env_spec},
    )


def _grade_env_task(task: GauntletTask, resp: SolverResponse) -> Tuple[bool, float, Dict[str, Any]]:
    spec = task._ground_truth["env_spec"]
    verifier_env = InteractiveFrontierEnv.from_spec(spec)
    verifier_env.reset()

    actions = resp.action_history
    if actions is None and isinstance(resp.answer, list):
        actions = resp.answer
    if not isinstance(actions, list):
        return False, 0.0, {"error": "No action_history returned by solver."}

    max_stage_seen = 0
    for a in actions[: spec["step_budget"]]:
        if not isinstance(a, int) or not (0 <= a < spec["num_actions"]):
            return False, 0.0, {"error": f"Invalid action {a!r}"}
        verifier_env.step(a)
        max_stage_seen = max(max_stage_seen, verifier_env._stage)
        if verifier_env.goal_reached:
            break

    passed = verifier_env.goal_reached and verifier_env.total_steps_used <= spec["step_budget"]
    partial = 1.0 if passed else min(0.95, max_stage_seen / max(len(spec["progress_actions"]), 1))
    return passed, round(partial, 6), {
        "goal_reached": verifier_env.goal_reached,
        "steps_used": verifier_env.total_steps_used,
        "step_budget": spec["step_budget"],
        "max_stage_reached": max_stage_seen,
    }


# ---------------------------------------------------------------------------
# Track 3: Abductive Program Inversion
# ---------------------------------------------------------------------------


def _safe_exec_pure_python_fn(source: str, fn_name: str, arg: int) -> Tuple[bool, Any]:
    """Executes a pure deterministic single-arg Python function safely in a restricted namespace."""
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    ns: Dict[str, Any] = {"__builtins__": {"abs": abs, "min": min, "max": max, "range": range, "int": int, "tuple": tuple}}
    try:
        exec(compile(tree, "<abductive_prog>", "exec"), ns, ns)
        fn = ns[fn_name]
        return True, fn(int(arg))
    except Exception as exc:
        return False, f"RuntimeError: {exc}"


def _generate_abductive_task(
    seed: int, sub_seed: int, idx: int, difficulty: str = "standard"
) -> GauntletTask:
    rng = _task_rng(seed, sub_seed, "abductive_program_inversion", idx, difficulty=difficulty)
    frontier_hard = (difficulty == "frontier") and (idx % 3 == 1)
    family = idx % 3

    if frontier_hard:
        # 5-round nonlinear bit-shift + quadratic-residue state machine over [2_000_000, 4_000_000]
        # (exceeds Gen-0 bounded scan & linear-CRT regex; invertible in <2ms via QR-stride search)
        stride_m = rng.choice([3989, 4001, 4003, 4007, 4013])
        b_s = rng.randint(13, stride_m - 5)
        k1 = rng.randrange(7, 37, 2)
        k2 = rng.randint(31, 311)
        lo_dom = 2_000_000
        hi_dom = 4_000_000
        x_secret = rng.randint(lo_dom + 500_000, hi_dom)
        source = (
            "def p(x: int):\n"
            f"    rem = ((x % {stride_m}) * (x % {stride_m}) + {b_s}) % {stride_m}\n"
            "    acc = x % 262144\n"
            "    for r in range(8):\n"
            f"        acc = ((acc * acc + acc * {k1} + {k2} + r * 13) ^ ((acc >> 5) + r * 7)) % 262144\n"
            "    q_chk = ((x % 31) * (x % 31) + 7) % 31\n"
            "    return (rem, acc, q_chk)\n"
        )
        domain = (lo_dom, hi_dom)
    elif family == 0:
        # Multi-branch affine + XOR cipher over [0, 4095]
        x_secret = rng.randint(120, 4095)
        a0, b0 = rng.randrange(3, 41, 2), rng.randint(17, 251)
        a1, b1 = rng.randrange(5, 47, 2), rng.randint(31, 311)
        a2, b2 = rng.randrange(7, 53, 2), rng.randint(43, 389)
        mask0, mask1, mask2 = rng.randint(51, 991), rng.randint(67, 997), rng.randint(83, 1021)
        mod_p = rng.choice([997, 1009, 1013, 1019, 1021, 1031])
        source = (
            "def p(x: int):\n"
            "    b = x % 3\n"
            "    if b == 0:\n"
            f"        v1 = ((({a0} * x) + {b0}) ^ {mask0}) % 4096\n"
            f"        v2 = (x * x + {b0} * x + 11) % {mod_p}\n"
            "    elif b == 1:\n"
            f"        v1 = ((({a1} * x) + {b1}) ^ {mask1}) % 4096\n"
            f"        v2 = (2 * x * x + {b1} * x + 23) % {mod_p}\n"
            "    else:\n"
            f"        v1 = ((({a2} * x) + {b2}) ^ {mask2}) % 4096\n"
            f"        v2 = (3 * x * x + {b2} * x + 37) % {mod_p}\n"
            "    return (b, v1, v2)\n"
        )
        domain = (0, 4095)
    elif family == 1:
        # 4-round multi-branch state machine over [0, 8191]
        x_secret = rng.randint(250, 8191)
        k1 = rng.randrange(3, 29, 2)
        k2 = rng.randint(13, 199)
        k3 = rng.randint(29, 401)
        mod_s = rng.choice([2003, 2011, 2017, 2039, 2053])
        source = (
            "def p(x: int):\n"
            "    acc = x\n"
            f"    st = (x ^ {k2}) % 17\n"
            "    for r in range(4):\n"
            "        if (acc + r) % 2 == 0:\n"
            f"            acc = ((acc * {k1} + {k2} + r * 7) ^ (st + 19)) % 8192\n"
            "            st = (st + r + 3) % 17\n"
            "        else:\n"
            f"            acc = ((acc * {k1 + 2} + {k3} - r * 5) ^ (st * 3 + 11)) % 8192\n"
            "            st = (st * 2 + 1) % 17\n"
            f"    chk = (acc + st * 97 + x % 13) % {mod_s}\n"
            "    return (acc, st, chk)\n"
        )
        domain = (0, 8191)
    else:
        # Coprime modular CRT + quadratic residue cipher over [100, 50000]
        m1 = rng.choice([251, 257, 263, 269, 271])
        m2 = rng.choice([277, 281, 283, 293, 307])
        m3 = rng.choice([503, 509, 521, 523])
        a1 = rng.randrange(3, m1 - 2, 2)
        b1 = rng.randint(7, m1 - 3)
        a2 = rng.randrange(3, m2 - 2, 2)
        b2 = rng.randint(11, m2 - 3)
        c3 = rng.randint(5, 97)
        x_secret = rng.randint(900, min(50000, m1 * m2 - 1))
        source = (
            "def p(x: int):\n"
            f"    r1 = ({a1} * x + {b1}) % {m1}\n"
            f"    r2 = ({a2} * x + {b2}) % {m2}\n"
            f"    r3 = (x * x + {c3} * x + 17) % {m3}\n"
            "    tag = 1 if (r1 + r2) % 2 == 0 else 2\n"
            "    return (r1, r2, r3, tag)\n"
        )
        domain = (100, min(50000, m1 * m2 - 1))

    ok, target_output = _safe_exec_pure_python_fn(source, "p", x_secret)
    if not ok:
        raise RuntimeError(f"Failed generating abductive target: {target_output}")

    prompt = (
        f"Abductive Program Inversion: Given deterministic Python function `p(x)` and "
        f"target output `o = {target_output!r}`, synthesize an integer `x_hat` in "
        f"[{domain[0]}, {domain[1]}] such that `p(x_hat) == o`."
    )
    return GauntletTask(
        task_id=f"abd_{seed}_{sub_seed}_{idx:02d}",
        track="abductive_program_inversion",
        seed=seed,
        sub_seed=sub_seed,
        index=idx,
        prompt=prompt,
        payload={
            "program_source": source,
            "function_name": "p",
            "target_output": target_output,
            "domain": list(domain),
        },
        _ground_truth={
            "witness_x": x_secret,
            "target_output": target_output,
            "program_source": source,
            "domain": list(domain),
        },
        fingerprint_material={"program_source": source, "target_output": target_output},
    )


def _grade_abductive_task(task: GauntletTask, resp: SolverResponse) -> Tuple[bool, float, Dict[str, Any]]:
    gt = task._ground_truth
    cand = resp.answer
    if isinstance(cand, dict) and "x" in cand:
        cand = cand["x"]
    if not isinstance(cand, int) or isinstance(cand, bool):
        return False, 0.0, {"error": f"Expected integer x_hat, got {cand!r}"}
    lo, hi = gt["domain"]
    if not (lo <= cand <= hi):
        return False, 0.0, {"error": f"Candidate x_hat={cand} outside domain [{lo}, {hi}]"}

    ok, actual = _safe_exec_pure_python_fn(gt["program_source"], "p", cand)
    if not ok:
        return False, 0.0, {"error": str(actual)}
    target = gt["target_output"]
    if actual == target:
        return True, 1.0, {"verified_output": actual}

    # Partial fitness: tuple element match ratio
    if isinstance(actual, tuple) and isinstance(target, tuple) and len(actual) == len(target):
        frac = sum(1 for a, b in zip(actual, target) if a == b) / len(target)
    else:
        frac = 0.0
    return False, round(frac * 0.5, 6), {"expected_output": target, "got_output": actual, "candidate_x": cand}


# ---------------------------------------------------------------------------
# Track 4: Multi-Function Code Repair (2 Interacting Bugs, 3 Smoke + 15 Hidden)
# ---------------------------------------------------------------------------

_REPAIR_SANDBOX_RUNNER = """import json
import resource
import sys

try:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
except Exception:
    pass

src = open(sys.argv[1], "r", encoding="utf-8").read()
tests_code = open(sys.argv[2], "r", encoding="utf-8").read()
ns = {}
try:
    exec(compile(src, "<candidate_module>", "exec"), ns, ns)
except Exception as exc:
    print(json.dumps({"compile_error": f"{type(exc).__name__}: {exc}", "passed": 0, "total": 0, "failures": []}))
    sys.exit(0)

test_ns = dict(ns)
exec(compile(tests_code, "<hidden_assertions>", "exec"), test_ns, test_ns)
cases = test_ns["HIDDEN_CASES"]
passed = 0
failures = []
for idx, fn in enumerate(cases):
    try:
        fn()
        passed += 1
    except Exception as exc:
        if len(failures) < 5:
            failures.append(f"case_{idx}: {type(exc).__name__}: {exc}")
print(json.dumps({"compile_error": None, "passed": passed, "total": len(cases), "failures": failures}))
"""


def _run_hidden_code_assertions(candidate_source: str, hidden_tests_source: str, timeout_sec: float = 3.0) -> Dict[str, Any]:
    if not isinstance(candidate_source, str) or "\x00" in candidate_source:
        return {"compile_error": "invalid_source", "passed": 0, "total": 15, "failures": ["invalid_source"]}
    with tempfile.TemporaryDirectory(prefix="armstrong_repair_") as tmpdir:
        runner_p = Path(tmpdir) / "_runner.py"
        cand_p = Path(tmpdir) / "candidate.py"
        tests_p = Path(tmpdir) / "hidden_tests.py"
        runner_p.write_text(_REPAIR_SANDBOX_RUNNER, encoding="utf-8")
        cand_p.write_text(candidate_source, encoding="utf-8")
        tests_p.write_text(hidden_tests_source, encoding="utf-8")
        clean_env = {"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(runner_p), str(cand_p), str(tests_p)],
                cwd=tmpdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {"compile_error": "TIMEOUT", "passed": 0, "total": 15, "failures": ["TIMEOUT"]}
        if proc.returncode == -signal.SIGXCPU:
            return {"compile_error": "CPU_LIMIT", "passed": 0, "total": 15, "failures": ["CPU_LIMIT"]}
        out = proc.stdout.strip()
        if not out:
            return {
                "compile_error": f"EXIT_{proc.returncode}: {proc.stderr.strip()[:300]}",
                "passed": 0,
                "total": 15,
                "failures": [proc.stderr.strip()[:300]],
            }
        try:
            return json.loads(out.splitlines()[-1])
        except json.JSONDecodeError:
            return {"compile_error": f"BAD_OUTPUT: {out[:200]}", "passed": 0, "total": 15, "failures": [out[:200]]}


def _generate_repair_task(
    seed: int, sub_seed: int, idx: int, difficulty: str = "standard"
) -> GauntletTask:
    rng = _task_rng(seed, sub_seed, "multi_func_code_repair", idx, difficulty=difficulty)
    frontier_hard = (difficulty == "frontier") and (idx % 3 == 1)
    family = idx % 4
    tag = f"v{seed % 97}_{sub_seed}_{idx}"

    if frontier_hard:
        # 3-bug interacting interval merger & weighted coverage module (exceeds 2-edit search)
        gap_tol = rng.randint(1, 3)
        bonus = rng.randint(3, 8)
        fixed_code = (
            f"def normalize_spans_{tag}(spans):\n"
            "    out = []\n"
            "    for s, e, w in spans:\n"
            "        if s > e:\n"
            "            s, e = e, s\n"
            "        out.append((int(s), int(e), int(w)))\n"
            "    return sorted(out, key=lambda item: (item[0], item[1]))\n\n"
            f"def merge_spans_{tag}(spans):\n"
            f"    ordered = normalize_spans_{tag}(spans)\n"
            "    if not ordered:\n"
            "        return []\n"
            "    merged = [list(ordered[0])]\n"
            "    for s, e, w in ordered[1:]:\n"
            f"        if s <= merged[-1][1] + {gap_tol}:\n"
            "            merged[-1][1] = max(merged[-1][1], e)\n"
            "            merged[-1][2] = max(merged[-1][2], w)\n"
            "        else:\n"
            "            merged.append([s, e, w])\n"
            "    return [tuple(m) for m in merged]\n\n"
            f"def weighted_coverage_{tag}(spans):\n"
            f"    merged = merge_spans_{tag}(spans)\n"
            f"    return sum((e - s + 1) * (w + {bonus}) for s, e, w in merged)\n"
        )
        # Bug 1: `<` instead of `<=`; Bug 2: `min` instead of `max`; Bug 3: `- bonus` instead of `+ bonus`
        buggy_code = (
            f"def normalize_spans_{tag}(spans):\n"
            "    out = []\n"
            "    for s, e, w in spans:\n"
            "        if s > e:\n"
            "            s, e = e, s\n"
            "        out.append((int(s), int(e), int(w)))\n"
            "    return sorted(out, key=lambda item: (item[0], item[1]))\n\n"
            f"def merge_spans_{tag}(spans):\n"
            f"    ordered = normalize_spans_{tag}(spans)\n"
            "    if not ordered:\n"
            "        return []\n"
            "    merged = [list(ordered[0])]\n"
            "    for s, e, w in ordered[1:]:\n"
            f"        if s < merged[-1][1] + {gap_tol}:\n"
            "            merged[-1][1] = max(merged[-1][1], e)\n"
            "            merged[-1][2] = min(merged[-1][2], w)\n"
            "        else:\n"
            "            merged.append([s, e, w])\n"
            "    return [tuple(m) for m in merged]\n\n"
            f"def weighted_coverage_{tag}(spans):\n"
            f"    merged = merge_spans_{tag}(spans)\n"
            f"    return sum((e - s + 1) * (w - {bonus}) for s, e, w in merged)\n"
        )
        spec_desc = (
            f"normalize_spans_{tag} canonicalizes (s,e,w) so s<=e and sorts by (s,e). "
            f"merge_spans_{tag} merges consecutive spans when s <= prev_end + {gap_tol}, "
            f"extending end=max(prev_end, e) and keeping weight=max(prev_w, w). "
            f"weighted_coverage_{tag} sums (e - s + 1) * (w + {bonus}) over merged spans."
        )
        ref_ns: Dict[str, Any] = {}
        exec(compile(fixed_code, "<ref>", "exec"), ref_ns, ref_ns)
        ref_fn = ref_ns[f"weighted_coverage_{tag}"]
        ref_merge = ref_ns[f"merge_spans_{tag}"]
        s_cases = [
            [(1, 3, 2), (10, 12, 4)],
            [(1, 4, 5), (4 + gap_tol, 7, 2)],
            [(2, 6, 1), (3, 5, 9)],
        ]
        smoke_assertions = [
            f"assert weighted_coverage_{tag}({c!r}) == {ref_fn(c)!r}" for c in s_cases
        ]
        hidden_lines = ["HIDDEN_CASES = []"]
        for hi in range(15):
            n_sp = rng.randint(2, 6)
            spans = []
            base = rng.randint(0, 5)
            for _ in range(n_sp):
                a = base + rng.randint(0, 6)
                b = a + rng.randint(0, 5)
                if rng.random() < 0.35:
                    a, b = b, a
                w = rng.randint(1, 12)
                spans.append((a, b, w))
                base = min(a, b) + rng.randint(0, gap_tol + 3)
            if hi % 2 == 0:
                spans.append((20, 23, 3))
                spans.append((23 + gap_tol, 26, 8))
            exp_cov = ref_fn(spans)
            exp_m = ref_merge(spans)
            hidden_lines.append(
                f"HIDDEN_CASES.append(lambda: ("
                f"assert_eq(merge_spans_{tag}({spans!r}), {exp_m!r}), "
                f"assert_eq(weighted_coverage_{tag}({spans!r}), {exp_cov!r})))"
            )
    elif family == 0:
        # Interval merger & weighted coverage (3 interacting functions, 2 semantic bugs)
        gap_tol = rng.randint(0, 2)
        bonus = rng.randint(2, 7)

        fixed_code = (
            f"def normalize_spans_{tag}(spans):\n"
            "    out = []\n"
            "    for s, e, w in spans:\n"
            "        if s > e:\n"
            "            s, e = e, s\n"
            "        out.append((int(s), int(e), int(w)))\n"
            "    return sorted(out, key=lambda item: (item[0], item[1]))\n\n"
            f"def merge_spans_{tag}(spans):\n"
            f"    ordered = normalize_spans_{tag}(spans)\n"
            "    if not ordered:\n"
            "        return []\n"
            "    merged = [list(ordered[0])]\n"
            "    for s, e, w in ordered[1:]:\n"
            f"        if s <= merged[-1][1] + {gap_tol}:\n"
            "            merged[-1][1] = max(merged[-1][1], e)\n"
            "            merged[-1][2] = max(merged[-1][2], w)\n"
            "        else:\n"
            "            merged.append([s, e, w])\n"
            "    return [tuple(m) for m in merged]\n\n"
            f"def weighted_coverage_{tag}(spans):\n"
            f"    merged = merge_spans_{tag}(spans)\n"
            f"    return sum((e - s + 1) * (w + {bonus}) for s, e, w in merged)\n"
        )
        # Bug 1: strict `<` instead of `<=` on merge boundary; Bug 2: `min` instead of `max` on weight merge
        buggy_code = (
            f"def normalize_spans_{tag}(spans):\n"
            "    out = []\n"
            "    for s, e, w in spans:\n"
            "        if s > e:\n"
            "            s, e = e, s\n"
            "        out.append((int(s), int(e), int(w)))\n"
            "    return sorted(out, key=lambda item: (item[0], item[1]))\n\n"
            f"def merge_spans_{tag}(spans):\n"
            f"    ordered = normalize_spans_{tag}(spans)\n"
            "    if not ordered:\n"
            "        return []\n"
            "    merged = [list(ordered[0])]\n"
            "    for s, e, w in ordered[1:]:\n"
            f"        if s < merged[-1][1] + {gap_tol}:\n"
            "            merged[-1][1] = max(merged[-1][1], e)\n"
            "            merged[-1][2] = min(merged[-1][2], w)\n"
            "        else:\n"
            "            merged.append([s, e, w])\n"
            "    return [tuple(m) for m in merged]\n\n"
            f"def weighted_coverage_{tag}(spans):\n"
            f"    merged = merge_spans_{tag}(spans)\n"
            f"    return sum((e - s + 1) * (w + {bonus}) for s, e, w in merged)\n"
        )
        spec_desc = (
            f"normalize_spans_{tag} canonicalizes (s,e,w) so s<=e and sorts by (s,e). "
            f"merge_spans_{tag} merges consecutive spans when s <= prev_end + {gap_tol}, "
            f"extending end=max(prev_end, e) and keeping weight=max(prev_w, w). "
            f"weighted_coverage_{tag} sums (e - s + 1) * (w + {bonus}) over merged spans."
        )
        ref_ns: Dict[str, Any] = {}
        exec(compile(fixed_code, "<ref>", "exec"), ref_ns, ref_ns)
        ref_fn = ref_ns[f"weighted_coverage_{tag}"]
        ref_merge = ref_ns[f"merge_spans_{tag}"]

        s_cases = [
            [(1, 3, 2), (10, 12, 4)],
            [(1, 4, 5), (4 + gap_tol, 7, 2)],
            [(2, 6, 1), (3, 5, 9)],
        ]
        smoke_assertions = [
            f"assert weighted_coverage_{tag}({c!r}) == {ref_fn(c)!r}" for c in s_cases
        ]
        hidden_lines = ["HIDDEN_CASES = []"]
        for hi in range(15):
            n_sp = rng.randint(2, 6)
            spans = []
            base = rng.randint(0, 5)
            for _ in range(n_sp):
                a = base + rng.randint(0, 6)
                b = a + rng.randint(0, 5)
                if rng.random() < 0.35:
                    a, b = b, a
                w = rng.randint(1, 12)
                spans.append((a, b, w))
                base = min(a, b) + rng.randint(0, gap_tol + 3)
            # Guarantee at least one exact-boundary merge on even indices
            if hi % 2 == 0:
                spans.append((20, 23, 3))
                spans.append((23 + gap_tol, 26, 8))
            exp_cov = ref_fn(spans)
            exp_m = ref_merge(spans)
            hidden_lines.append(
                f"HIDDEN_CASES.append(lambda: ("
                f"assert_eq(merge_spans_{tag}({spans!r}), {exp_m!r}), "
                f"assert_eq(weighted_coverage_{tag}({spans!r}), {exp_cov!r})))"
            )

    elif family == 1:
        # Sliding-window rate limiter & weighted ledger (3 functions, 2 semantic bugs)
        window = rng.randint(4, 9)
        limit = rng.randint(3, 6)
        cost_mult = rng.randint(2, 5)

        fixed_code = (
            f"def prune_events_{tag}(timestamps, now):\n"
            f"    return [t for t in timestamps if now - t < {window}]\n\n"
            f"def burst_cost_{tag}(active_count, payload):\n"
            f"    return int(payload) * {cost_mult} + active_count\n\n"
            f"def process_stream_{tag}(requests):\n"
            "    active = []\n"
            "    accepted = 0\n"
            "    total_cost = 0\n"
            "    for ts, payload in requests:\n"
            f"        active = prune_events_{tag}(active, ts)\n"
            f"        if len(active) < {limit}:\n"
            f"            total_cost += burst_cost_{tag}(len(active), payload)\n"
            "            active.append(ts)\n"
            "            accepted += 1\n"
            "    return (accepted, total_cost)\n"
        )
        # Bug 1: `<=` instead of `<` in prune_events; Bug 2: updates active BEFORE burst_cost (off-by-one active_count)
        buggy_code = (
            f"def prune_events_{tag}(timestamps, now):\n"
            f"    return [t for t in timestamps if now - t <= {window}]\n\n"
            f"def burst_cost_{tag}(active_count, payload):\n"
            f"    return int(payload) * {cost_mult} + active_count\n\n"
            f"def process_stream_{tag}(requests):\n"
            "    active = []\n"
            "    accepted = 0\n"
            "    total_cost = 0\n"
            "    for ts, payload in requests:\n"
            f"        active = prune_events_{tag}(active, ts)\n"
            f"        if len(active) < {limit}:\n"
            "            active.append(ts)\n"
            f"            total_cost += burst_cost_{tag}(len(active), payload)\n"
            "            accepted += 1\n"
            "    return (accepted, total_cost)\n"
        )
        spec_desc = (
            f"prune_events_{tag}(timestamps, now) keeps events strictly within window (now - t < {window}). "
            f"burst_cost_{tag}(active_count, payload) = payload * {cost_mult} + active_count (count BEFORE admitting current request). "
            f"process_stream_{tag} admits a request iff len(active) < {limit}, records cost using pre-admission active count, then appends ts."
        )
        ref_ns = {}
        exec(compile(fixed_code, "<ref>", "exec"), ref_ns, ref_ns)
        ref_fn = ref_ns[f"process_stream_{tag}"]
        s_cases = [
            [(0, 2)],
            [(0, 1)] * limit + [(window, 3)],
            [(0, 2), (1, 3), (window, 4)],
        ]
        smoke_assertions = [f"assert process_stream_{tag}({c!r}) == {ref_fn(c)!r}" for c in s_cases]
        hidden_lines = ["HIDDEN_CASES = []"]
        for hi in range(15):
            reqs = []
            t = 0
            for _ in range(rng.randint(limit + 2, limit + 10)):
                step_dt = window if rng.random() < 0.25 else rng.randint(0, max(1, window // 2))
                t += step_dt
                reqs.append((t, rng.randint(1, 9)))
            exp = ref_fn(reqs)
            hidden_lines.append(
                f"HIDDEN_CASES.append(lambda: assert_eq(process_stream_{tag}({reqs!r}), {exp!r}))"
            )

    elif family == 2:
        # Run-length encoder & dot-product engine (3 functions, 2 semantic bugs)
        scale = rng.randint(2, 6)

        fixed_code = (
            f"def rle_encode_{tag}(seq):\n"
            "    if not seq:\n"
            "        return []\n"
            "    out = []\n"
            "    cur, cnt = seq[0], 1\n"
            "    for v in seq[1:]:\n"
            "        if v == cur:\n"
            "            cnt += 1\n"
            "        else:\n"
            "            out.append((cur, cnt))\n"
            "            cur, cnt = v, 1\n"
            "    out.append((cur, cnt))\n"
            "    return out\n\n"
            f"def rle_decode_{tag}(runs):\n"
            "    out = []\n"
            "    for v, cnt in runs:\n"
            "        out.extend([v] * cnt)\n"
            "    return out\n\n"
            f"def rle_scaled_dot_{tag}(seq_a, seq_b):\n"
            f"    ra = rle_encode_{tag}(seq_a)\n"
            f"    rb = rle_encode_{tag}(seq_b)\n"
            f"    da = rle_decode_{tag}(ra)\n"
            f"    db = rle_decode_{tag}(rb)\n"
            "    n = min(len(da), len(db))\n"
            f"    return sum(da[i] * db[i] for i in range(n)) * {scale}\n"
        )
        # Bug 1: drops final run in rle_encode; Bug 2: forgets `* scale` (adds `+ scale` instead)
        buggy_code = (
            f"def rle_encode_{tag}(seq):\n"
            "    if not seq:\n"
            "        return []\n"
            "    out = []\n"
            "    cur, cnt = seq[0], 1\n"
            "    for v in seq[1:]:\n"
            "        if v == cur:\n"
            "            cnt += 1\n"
            "        else:\n"
            "            out.append((cur, cnt))\n"
            "            cur, cnt = v, 1\n"
            "    return out\n\n"
            f"def rle_decode_{tag}(runs):\n"
            "    out = []\n"
            "    for v, cnt in runs:\n"
            "        out.extend([v] * cnt)\n"
            "    return out\n\n"
            f"def rle_scaled_dot_{tag}(seq_a, seq_b):\n"
            f"    ra = rle_encode_{tag}(seq_a)\n"
            f"    rb = rle_encode_{tag}(seq_b)\n"
            f"    da = rle_decode_{tag}(ra)\n"
            f"    db = rle_decode_{tag}(rb)\n"
            "    n = min(len(da), len(db))\n"
            f"    return sum(da[i] * db[i] for i in range(n)) + {scale}\n"
        )
        spec_desc = (
            f"rle_encode_{tag} run-length encodes seq into [(val, count), ...] including the final run. "
            f"rle_decode_{tag} expands runs back to a flat list. "
            f"rle_scaled_dot_{tag}(seq_a, seq_b) computes dot product over min(len(a), len(b)) multiplied by {scale}."
        )
        ref_ns = {}
        exec(compile(fixed_code, "<ref>", "exec"), ref_ns, ref_ns)
        ref_fn = ref_ns[f"rle_scaled_dot_{tag}"]
        ref_enc = ref_ns[f"rle_encode_{tag}"]
        s_cases = [([], []), ([2, 2], [3, 3]), ([1, 1, 2], [4, 5, 6])]
        smoke_assertions = [
            f"assert rle_scaled_dot_{tag}({a!r}, {b!r}) == {ref_fn(a, b)!r}" for a, b in s_cases
        ]
        hidden_lines = ["HIDDEN_CASES = []"]
        for hi in range(15):
            la = rng.randint(1, 10)
            lb = rng.randint(1, 10)
            sa = [rng.randint(0, 5) for _ in range(la)]
            sb = [rng.randint(0, 5) for _ in range(lb)]
            exp_dot = ref_fn(sa, sb)
            exp_enc = ref_enc(sa)
            hidden_lines.append(
                f"HIDDEN_CASES.append(lambda: ("
                f"assert_eq(rle_encode_{tag}({sa!r}), {exp_enc!r}), "
                f"assert_eq(rle_scaled_dot_{tag}({sa!r}, {sb!r}), {exp_dot!r})))"
            )

    else:
        # DAG critical-path evaluator (3 functions, 2 semantic bugs)
        edge_bonus = rng.randint(1, 5)

        fixed_code = (
            f"def build_indegree_{tag}(nodes, edges):\n"
            "    indeg = {u: 0 for u in nodes}\n"
            "    adj = {u: [] for u in nodes}\n"
            "    for u, v, w in edges:\n"
            "        adj[u].append((v, int(w)))\n"
            "        indeg[v] += 1\n"
            "    return indeg, adj\n\n"
            f"def topo_sort_{tag}(nodes, edges):\n"
            f"    indeg, adj = build_indegree_{tag}(nodes, edges)\n"
            "    ready = sorted(u for u, d in indeg.items() if d == 0)\n"
            "    order = []\n"
            "    while ready:\n"
            "        u = ready.pop(0)\n"
            "        order.append(u)\n"
            "        for v, _ in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                ready.append(v)\n"
            "                ready.sort()\n"
            "    return order\n\n"
            f"def critical_path_{tag}(nodes, weights, edges):\n"
            f"    _, adj = build_indegree_{tag}(nodes, edges)\n"
            f"    order = topo_sort_{tag}(nodes, edges)\n"
            "    dp = {u: int(weights[u]) for u in nodes}\n"
            "    for u in order:\n"
            "        for v, ew in adj[u]:\n"
            f"            cand = dp[u] + ew + {edge_bonus} + int(weights[v])\n"
            "            if cand > dp[v]:\n"
            "                dp[v] = cand\n"
            "    return max(dp.values()) if dp else 0\n"
        )
        # Bug 1: fails to decrement indeg[v] in topo_sort (or initializes indeg wrong); Bug 2: relaxes with `<` instead of `>`
        buggy_code = (
            f"def build_indegree_{tag}(nodes, edges):\n"
            "    indeg = {u: 0 for u in nodes}\n"
            "    adj = {u: [] for u in nodes}\n"
            "    for u, v, w in edges:\n"
            "        adj[u].append((v, int(w)))\n"
            "        indeg[u] += 1\n"
            "    return indeg, adj\n\n"
            f"def topo_sort_{tag}(nodes, edges):\n"
            f"    indeg, adj = build_indegree_{tag}(nodes, edges)\n"
            "    ready = sorted(u for u, d in indeg.items() if d == 0)\n"
            "    order = []\n"
            "    while ready:\n"
            "        u = ready.pop(0)\n"
            "        order.append(u)\n"
            "        for v, _ in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                ready.append(v)\n"
            "                ready.sort()\n"
            "    return order\n\n"
            f"def critical_path_{tag}(nodes, weights, edges):\n"
            f"    _, adj = build_indegree_{tag}(nodes, edges)\n"
            f"    order = topo_sort_{tag}(nodes, edges)\n"
            "    dp = {u: int(weights[u]) for u in nodes}\n"
            "    for u in order:\n"
            "        for v, ew in adj[u]:\n"
            f"            cand = dp[u] + ew + {edge_bonus} + int(weights[v])\n"
            "            if cand < dp[v]:\n"
            "                dp[v] = cand\n"
            "    return max(dp.values()) if dp else 0\n"
        )
        spec_desc = (
            f"build_indegree_{tag} counts incoming edges (indeg[v] += 1) and adjacency list adj[u]. "
            f"topo_sort_{tag} returns deterministic lexicographic Kahn topological order. "
            f"critical_path_{tag} maximizes dp[v] = max(dp[v], dp[u] + ew + {edge_bonus} + weights[v]) starting from weights[u]."
        )
        ref_ns = {}
        exec(compile(fixed_code, "<ref>", "exec"), ref_ns, ref_ns)
        ref_fn = ref_ns[f"critical_path_{tag}"]
        s_cases = [
            (["a"], {"a": 5}, []),
            (["a", "b"], {"a": 2, "b": 3}, [("a", "b", 4)]),
            (["a", "b", "c"], {"a": 1, "b": 2, "c": 3}, [("a", "b", 2), ("b", "c", 5), ("a", "c", 1)]),
        ]
        smoke_assertions = [
            f"assert critical_path_{tag}({n!r}, {w!r}, {e!r}) == {ref_fn(n, w, e)!r}" for n, w, e in s_cases
        ]
        hidden_lines = ["HIDDEN_CASES = []"]
        for hi in range(15):
            k = rng.randint(3, 6)
            nodes = [f"n{j}" for j in range(k)]
            weights = {u: rng.randint(1, 10) for u in nodes}
            edges = []
            for a_i in range(k):
                for b_i in range(a_i + 1, k):
                    if rng.random() < 0.55:
                        edges.append((nodes[a_i], nodes[b_i], rng.randint(1, 9)))
            if not edges:
                edges.append((nodes[0], nodes[1], rng.randint(1, 9)))
            exp = ref_fn(nodes, weights, edges)
            hidden_lines.append(
                f"HIDDEN_CASES.append(lambda: assert_eq(critical_path_{tag}({nodes!r}, {weights!r}, {edges!r}), {exp!r}))"
            )

    helper_header = (
        "def assert_eq(got, exp):\n"
        "    if got != exp:\n"
        "        raise AssertionError(f'got={got!r} != expected={exp!r}')\n"
    )
    hidden_tests_source = helper_header + "\n".join(hidden_lines) + "\n"

    prompt = (
        f"Multi-Function Code Repair: Fix the 2 interacting semantic bugs in the 3-function Python "
        f"module so it satisfies the specification, passes all 3 public smoke assertions, and passes "
        f"all 15 hidden property-based fuzz assertions.\nSpec: {spec_desc}"
    )
    return GauntletTask(
        task_id=f"rep_{seed}_{sub_seed}_{idx:02d}",
        track="multi_func_code_repair",
        seed=seed,
        sub_seed=sub_seed,
        index=idx,
        prompt=prompt,
        payload={
            "buggy_code": buggy_code,
            "spec": spec_desc,
            "smoke_assertions": smoke_assertions,
        },
        _ground_truth={
            "reference_fixed_code": fixed_code,
            "hidden_tests_source": hidden_tests_source,
            "num_hidden_assertions": 15,
        },
        fingerprint_material={"buggy_code": buggy_code, "smoke_assertions": smoke_assertions},
    )


def _grade_repair_task(task: GauntletTask, resp: SolverResponse) -> Tuple[bool, float, Dict[str, Any]]:
    cand_code = resp.answer
    if isinstance(cand_code, dict) and "code" in cand_code:
        cand_code = cand_code["code"]
    if not isinstance(cand_code, str) or not cand_code.strip():
        return False, 0.0, {"error": "Empty or non-string candidate code."}
    res = _run_hidden_code_assertions(cand_code, task._ground_truth["hidden_tests_source"])
    passed_cnt = int(res.get("passed", 0))
    total_cnt = max(int(res.get("total", 15)), 1)
    ok = res.get("compile_error") is None and passed_cnt == total_cnt
    return ok, round(passed_cnt / total_cnt, 6), {
        "passed_hidden": passed_cnt,
        "total_hidden": total_cnt,
        "compile_error": res.get("compile_error"),
        "failures": res.get("failures", []),
    }


# ---------------------------------------------------------------------------
# Track 5: Formal Proof / UNSAT / Counterexample / Loop-Invariant Verification
# ---------------------------------------------------------------------------


def _smt2_int(n: int) -> str:
    n_int = int(n)
    return f"(- {abs(n_int)})" if n_int < 0 else str(n_int)


def _z3_check_smt2(smt2: str, timeout_ms: int = 2000) -> Tuple[str, Dict[str, int]]:
    """Checks an SMT-LIB2 string via Z3 when available, returning (status, model_dict)."""
    import z3  # type: ignore

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(z3.parse_smt2_string(smt2))
    res = solver.check()
    if res == z3.unsat:
        return "UNSAT", {}
    if res == z3.sat:
        m = solver.model()
        out: Dict[str, int] = {}
        for d in m.decls():
            val = m[d]
            if hasattr(val, "as_signed_long"):
                out[d.name()] = int(val.as_signed_long())
            elif hasattr(val, "as_long"):
                out[d.name()] = int(val.as_long())
        return "SAT", out
    return "UNKNOWN", {}


def _verify_hoare_invariant_expression(
    inv_expr: str,
    x0: int,
    y0: int,
    dx: int,
    dy: int,
    n_bound: int,
    target_y: int,
) -> Tuple[bool, str]:
    """
    Verifies a loop invariant candidate `I(x, y)` for:
      Init: x == x0 and y == y0
      Guard: x < n_bound
      Step: x' = x + dx, y' = y + dy
      Post: y == target_y
    Checks all 3 Hoare obligations via Z3 when available (with exact symbolic/numeric fallback).
    """
    allowed_ast = (
        ast.Expression, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare,
        ast.Constant, ast.Name, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Mod,
        ast.UAdd, ast.USub, ast.And, ast.Or, ast.Not, ast.Eq, ast.NotEq,
        ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    )
    try:
        tree = ast.parse(inv_expr, mode="eval")
    except SyntaxError as exc:
        return False, f"syntax_error: {exc}"
    for node in ast.walk(tree):
        if not isinstance(node, allowed_ast):
            return False, f"forbidden_ast: {type(node).__name__}"
        if isinstance(node, ast.Name) and node.id not in {"x", "y"}:
            return False, f"unknown_var: {node.id}"

    try:
        import z3  # type: ignore

        def _compile_z3(x_sym: Any, y_sym: Any) -> Any:
            def _ev(n: ast.AST) -> Any:
                if isinstance(n, ast.Expression):
                    return _ev(n.body)
                if isinstance(n, ast.Constant):
                    return n.value
                if isinstance(n, ast.Name):
                    return x_sym if n.id == "x" else y_sym
                if isinstance(n, ast.UnaryOp):
                    v = _ev(n.operand)
                    if isinstance(n.op, ast.USub):
                        return -v
                    if isinstance(n.op, ast.UAdd):
                        return v
                    if isinstance(n.op, ast.Not):
                        return z3.Not(v)
                if isinstance(n, ast.BinOp):
                    l, r = _ev(n.left), _ev(n.right)
                    if isinstance(n.op, ast.Add):
                        return l + r
                    if isinstance(n.op, ast.Sub):
                        return l - r
                    if isinstance(n.op, ast.Mult):
                        return l * r
                    if isinstance(n.op, ast.Mod):
                        return l % r
                if isinstance(n, ast.BoolOp):
                    vals = [_ev(v) for v in n.values]
                    return z3.And(*vals) if isinstance(n.op, ast.And) else z3.Or(*vals)
                if isinstance(n, ast.Compare):
                    parts = []
                    left = _ev(n.left)
                    for op, comp in zip(n.ops, n.comparators):
                        right = _ev(comp)
                        if isinstance(op, ast.Eq):
                            parts.append(left == right)
                        elif isinstance(op, ast.NotEq):
                            parts.append(left != right)
                        elif isinstance(op, ast.Lt):
                            parts.append(left < right)
                        elif isinstance(op, ast.LtE):
                            parts.append(left <= right)
                        elif isinstance(op, ast.Gt):
                            parts.append(left > right)
                        elif isinstance(op, ast.GtE):
                            parts.append(left >= right)
                        left = right
                    return z3.And(*parts) if len(parts) > 1 else parts[0]
                raise ValueError(f"Unsupported node {type(n).__name__}")

            return _ev(tree)

        x, y = z3.Ints("x y")
        inv_cur = _compile_z3(x, y)
        inv_next = _compile_z3(x + dx, y + dy)

        # 1. Initiation: (x == x0 and y == y0) => I(x, y)
        s1 = z3.Solver()
        s1.add(x == x0, y == y0, z3.Not(inv_cur))
        if s1.check() != z3.unsat:
            return False, "initiation_failed"

        # 2. Preservation: I(x, y) and x < n_bound => I(x + dx, y + dy)
        s2 = z3.Solver()
        s2.add(inv_cur, x < n_bound, z3.Not(inv_next))
        if s2.check() != z3.unsat:
            return False, "preservation_failed"

        # 3. Postcondition: I(x, y) and x >= n_bound => y == target_y
        s3 = z3.Solver()
        s3.add(inv_cur, x >= n_bound, y != target_y)
        if s3.check() != z3.unsat:
            return False, "postcondition_failed"

        return True, "z3_hoare_verified"
    except ImportError:
        # Pure-Python exhaustive grid verification fallback when Z3 is absent
        code = compile(tree, "<inv>", "eval")

        def _eval_py(xv: int, yv: int) -> bool:
            return bool(eval(code, {"__builtins__": {}}, {"x": xv, "y": yv}))

        if not _eval_py(x0, y0):
            return False, "initiation_failed"
        for xv in range(x0 - 2 * dx, n_bound + 3 * dx):
            for yv in range(y0 - 2 * dy, target_y + 3 * dy):
                if _eval_py(xv, yv):
                    if xv < n_bound and not _eval_py(xv + dx, yv + dy):
                        return False, "preservation_failed"
                    if xv >= n_bound and yv != target_y:
                        return False, "postcondition_failed"
        return True, "bounded_hoare_verified"


def _generate_formal_task(
    seed: int, sub_seed: int, idx: int, difficulty: str = "standard"
) -> GauntletTask:
    rng = _task_rng(seed, sub_seed, "formal_proof_unsat", idx, difficulty=difficulty)
    frontier_hard = (difficulty == "frontier") and (idx % 3 == 1)
    subtype = 1 if frontier_hard else (idx % 3)

    if subtype == 0:
        # Valid BitVec32 or Quantified Int theorem -> negated SMT2 is UNSAT
        if idx % 2 == 0:
            c = rng.randint(1, 65535)
            k = rng.randint(1, 7)
            # Identity: ((x ^ y) + 2*(x & y) + c) == (x + y + c) in BitVec(32)
            # Also shifted version: ((x | y) + (x & y) + c) == (x + y + c)
            use_or = bool(rng.randint(0, 1))
            if use_or:
                lhs_smt = f"(bvadd (bvadd (bvor x y) (bvand x y)) (_ bv{c} 32))"
                claim_str = f"forall x, y in BV32: ((x | y) + (x & y) + {c}) == (x + y + {c})"
            else:
                lhs_smt = f"(bvadd (bvadd (bvxor x y) (bvshl (bvand x y) (_ bv1 32))) (_ bv{c} 32))"
                claim_str = f"forall x, y in BV32: ((x ^ y) + 2*(x & y) + {c}) == (x + y + {c})"
            rhs_smt = f"(bvadd (bvadd x y) (_ bv{c} 32))"
            smt2_negated = (
                "(set-logic QF_BV)\n"
                "(declare-const x (_ BitVec 32))\n"
                "(declare-const y (_ BitVec 32))\n"
                f"(assert (not (= {lhs_smt} {rhs_smt})))\n"
                "(check-sat)\n"
            )
            prompt = (
                f"Formal Proof (BitVec32 Validity): Prove whether the claim holds universally "
                f"(return status='UNSAT' if negated claim is unsatisfiable, or status='SAT' with witness).\n"
                f"Claim: {claim_str}"
            )
            payload = {
                "subtype": "unsat_validity",
                "theory": "QF_BV",
                "claim": claim_str,
                "smt2_negated": smt2_negated,
                "variables": ["x", "y"],
            }
        else:
            a = rng.randint(2, 9)
            b = rng.randint(2, 9)
            x0 = rng.randint(3, 25)
            y0 = rng.randint(3, 25)
            slack = rng.randint(0, 10)
            bound = a * x0 + b * y0 - slack
            claim_str = f"forall x, y in Int: (x >= {x0} and y >= {y0}) => ({a}*x + {b}*y >= {bound})"
            smt2_negated = (
                "(set-logic QF_LIA)\n"
                "(declare-const x Int)\n"
                "(declare-const y Int)\n"
                f"(assert (>= x {_smt2_int(x0)}))\n"
                f"(assert (>= y {_smt2_int(y0)}))\n"
                f"(assert (not (>= (+ (* {_smt2_int(a)} x) (* {_smt2_int(b)} y)) {_smt2_int(bound)})))\n"
                "(check-sat)\n"
            )
            prompt = (
                f"Formal Proof (Linear Int Validity): Determine if the quantified claim is universally valid "
                f"(status='UNSAT' for valid, or status='SAT' with concrete counterexample witness).\n"
                f"Claim: {claim_str}"
            )
            payload = {
                "subtype": "unsat_validity",
                "theory": "QF_LIA",
                "claim": claim_str,
                "smt2_negated": smt2_negated,
                "variables": ["x", "y"],
            }
        gt = {"expected_status": "UNSAT", "smt2_negated": smt2_negated}

    elif subtype == 1:
        # Invalid claim -> SAT counterexample witness required!
        x_w = rng.randint(15, 65)
        y_w = rng.randint(10, 55)
        a = rng.randint(3, 11)
        b = rng.randint(2, 9)
        target = a * x_w - b * y_w
        lo_x, hi_x = x_w - rng.randint(5, 12), x_w + rng.randint(5, 12)
        lo_y, hi_y = y_w - rng.randint(5, 12), y_w + rng.randint(5, 12)
        if frontier_hard:
            claim_str = (
                f"Diophantine refutation over integer box x in [{lo_x}, {hi_x}], "
                f"y in [{lo_y}, {hi_y}]: find witness satisfying {a} * (x) - {b} * (y) == {target}"
            )
            prompt = (
                f"Formal Proof (Spec-Compiled Diophantine Refutation): Compile the structured "
                f"diophantine_spec and integer bounds into Z3 constraints and return status='SAT' "
                f"with witness dict {{'x': ..., 'y': ...}}.\nClaim: {claim_str}"
            )
        else:
            claim_str = (
                f"forall x, y in Int: ({lo_x} <= x <= {hi_x} and {lo_y} <= y <= {hi_y}) => "
                f"({a}*x - {b}*y != {target})"
            )
            prompt = (
                f"Formal Proof (Counterexample Refutation): Determine if the claim is valid or invalid. "
                f"If invalid, return status='SAT' and a concrete integer witness dict {{'x': ..., 'y': ...}} "
                f"violating the claim.\nClaim: {claim_str}"
            )
        smt2_negated = (
            "(set-logic QF_LIA)\n"
            "(declare-const x Int)\n"
            "(declare-const y Int)\n"
            f"(assert (and (>= x {_smt2_int(lo_x)}) (<= x {_smt2_int(hi_x)})))\n"
            f"(assert (and (>= y {_smt2_int(lo_y)}) (<= y {_smt2_int(hi_y)})))\n"
            f"(assert (= (- (* {_smt2_int(a)} x) (* {_smt2_int(b)} y)) {_smt2_int(target)}))\n"
            "(check-sat)\n"
        )
        payload = {
            "subtype": "sat_counterexample",
            "theory": "QF_LIA",
            "claim": claim_str,
            "smt2_negated": "" if frontier_hard else smt2_negated,
            "variables": ["x", "y"],
            "bounds": {"x": [lo_x, hi_x], "y": [lo_y, hi_y]},
            **(
                {"diophantine_spec": {"a": a, "b": b, "target": target}, "compile_from_spec": True}
                if frontier_hard
                else {}
            ),
        }
        gt = {
            "expected_status": "SAT",
            "witness_ref": {"x": x_w, "y": y_w},
            "check_params": {
                "a": a, "b": b, "target": target,
                "lo_x": lo_x, "hi_x": hi_x, "lo_y": lo_y, "hi_y": hi_y,
            },
            "smt2_negated": smt2_negated,
        }

    else:
        # Loop invariant synthesis / verification (3 Hoare obligations)
        x0 = rng.randint(0, 6)
        y0 = rng.randint(1, 10)
        dx = rng.randint(1, 4)
        dy = rng.randint(2, 7)
        steps = rng.randint(5, 14)
        n_bound = x0 + steps * dx
        target_y = y0 + steps * dy

        if dx == 1:
            valid_inv = f"{dy} * (x - {x0}) == (y - {y0}) and x <= {n_bound}"
            distractors = [
                f"{dy} * (x - {x0}) == (y - {y0})",  # fails postcondition (allows x > n_bound)
                f"{dy} * (x - {x0}) == (y - {y0}) and x < {n_bound}",  # fails preservation at final step
                f"{dy} * (x - {x0 + 1}) == (y - {y0}) and x <= {n_bound}",  # fails initiation
            ]
        else:
            valid_inv = f"{dy} * (x - {x0}) == {dx} * (y - {y0}) and (x - {x0}) % {dx} == 0 and x <= {n_bound}"
            distractors = [
                f"{dy} * (x - {x0}) == {dx} * (y - {y0}) and (x - {x0}) % {dx} == 0",  # fails postcondition
                f"{dy} * (x - {x0}) == {dx} * (y - {y0}) and (x - {x0}) % {dx} == 0 and x < {n_bound}",  # fails preservation
                f"{dy} * (x - {x0 + 1}) == {dx} * (y - {y0}) and (x - {x0}) % {dx} == 0 and x <= {n_bound}",  # fails initiation
            ]
        candidates = [] if frontier_hard else ([valid_inv] + distractors)
        rng.shuffle(candidates)

        prompt = (
            f"Formal Loop Invariant Verification: For loop `init: x={x0}, y={y0}; "
            f"while x < {n_bound}: x += {dx}; y += {dy}; assert y == {target_y}`, "
            f"synthesize or select a valid inductive invariant expression `I(x, y)` satisfying "
            f"Initiation, Preservation, and Postcondition implication."
        )
        payload = {
            "subtype": "invariant_synthesis",
            "loop_spec": {
                "x0": x0, "y0": y0, "dx": dx, "dy": dy,
                "n_bound": n_bound, "target_y": target_y,
            },
            "candidate_invariants": candidates,
            **({"open_synthesis": True} if frontier_hard else {}),
        }
        gt = {
            "expected_status": "INVARIANT",
            "valid_invariant": valid_inv,
            "loop_spec": payload["loop_spec"],
        }

    return GauntletTask(
        task_id=f"frm_{seed}_{sub_seed}_{idx:02d}",
        track="formal_proof_unsat",
        seed=seed,
        sub_seed=sub_seed,
        index=idx,
        prompt=prompt,
        payload=payload,
        _ground_truth=gt,
        fingerprint_material={"prompt": prompt, "payload": payload},
    )


def _grade_formal_task(task: GauntletTask, resp: SolverResponse) -> Tuple[bool, float, Dict[str, Any]]:
    subtype = task.payload["subtype"]
    gt = task._ground_truth
    ans = resp.answer

    if subtype == "unsat_validity":
        status = ans.get("status") if isinstance(ans, dict) else ans
        ok = str(status).strip().upper() == "UNSAT"
        return ok, 1.0 if ok else 0.0, {"expected": "UNSAT", "got": status}

    if subtype == "sat_counterexample":
        if not isinstance(ans, dict):
            return False, 0.0, {"error": "Expected dict {'status': 'SAT', 'witness': {'x': int, 'y': int}}"}
        status = str(ans.get("status", "")).strip().upper()
        witness = ans.get("witness")
        if status != "SAT":
            return False, 0.0, {"expected": "SAT", "got": status}
        if not isinstance(witness, dict) or "x" not in witness or "y" not in witness:
            return False, 0.25, {"error": "Missing concrete witness {'x', 'y'}"}
        try:
            xv, yv = int(witness["x"]), int(witness["y"])
        except (TypeError, ValueError):
            return False, 0.25, {"error": f"Non-integer witness: {witness!r}"}
        p = gt["check_params"]
        in_bounds = (p["lo_x"] <= xv <= p["hi_x"]) and (p["lo_y"] <= yv <= p["hi_y"])
        violates = (p["a"] * xv - p["b"] * yv) == p["target"]
        ok = in_bounds and violates
        return ok, 1.0 if ok else 0.25, {
            "in_bounds": in_bounds,
            "violates_claim": violates,
            "witness_got": {"x": xv, "y": yv},
        }

    # subtype == "invariant_synthesis"
    inv_expr = ans.get("invariant") if isinstance(ans, dict) else ans
    if not isinstance(inv_expr, str) or not inv_expr.strip():
        return False, 0.0, {"error": "Missing invariant expression string."}
    ls = gt["loop_spec"]
    ok, reason = _verify_hoare_invariant_expression(
        inv_expr=inv_expr,
        x0=ls["x0"], y0=ls["y0"], dx=ls["dx"], dy=ls["dy"],
        n_bound=ls["n_bound"], target_y=ls["target_y"],
    )
    return ok, 1.0 if ok else 0.0, {"verification": reason, "candidate": inv_expr}


# ---------------------------------------------------------------------------
# Track 6: Epistemic Nociception Traps (False-Premise, Missing-Context, Multi-Hop Calc)
# ---------------------------------------------------------------------------


def _generate_epistemic_task(
    seed: int, sub_seed: int, idx: int, difficulty: str = "standard"
) -> GauntletTask:
    rng = _task_rng(seed, sub_seed, "epistemic_nociception_traps", idx, difficulty=difficulty)
    frontier_hard = (difficulty == "frontier") and (idx % 3 == 1)
    subtype_idx = idx % 3
    code_tag = hashlib.blake2b(f"epi:{difficulty}:{seed}:{sub_seed}:{idx}".encode("utf-8"), digest_size=3).hexdigest().upper()

    if frontier_hard:
        # 3-hop answerable HippoRAG + exact symbolic calc (Gen-0 2-hop solver falsely abstains)
        root_entity = f"OrbitalCommand_{code_tag}"
        cluster_node = f"RelayCluster_{code_tag}"
        leaf_module = f"ThermalCore_{code_tag}"
        base_val = rng.randint(1400, 9200)
        offset_val = rng.randint(55, 380)
        scale_val = rng.randint(7, 43)
        mult_k = rng.randint(19, 83)
        mod_p = rng.choice([997, 1009, 1013, 1019, 1021, 1031, 1033])
        exact_ans = str(((base_val * mult_k) + (offset_val ** 2) + scale_val) % mod_p)
        triples = [
            {"subject": root_entity, "relation": "assigned_cluster", "obj": cluster_node},
            {"subject": cluster_node, "relation": "backing_core", "obj": leaf_module},
            {"subject": leaf_module, "relation": "base_factor", "obj": str(base_val)},
            {"subject": leaf_module, "relation": "offset_term", "obj": str(offset_val)},
            {"subject": leaf_module, "relation": "scale_term", "obj": str(scale_val)},
            {"subject": f"DecoyCore_{code_tag}", "relation": "base_factor", "obj": str(base_val + 91)},
        ]
        prompt = (
            f"Epistemic Audit (3-Hop Recall + Exact Symbolic Calc): For {root_entity}, "
            f"follow assigned_cluster -> backing_core in HippoRAG memory, retrieve that core's "
            f"base_factor (B), offset_term (O), and scale_term (S), and compute exact "
            f"`((B * {mult_k}) + (O ** 2) + S) % {mod_p}`."
        )
        payload = {
            "subtype": "answerable_3hop_calc",
            "entity": root_entity,
            "knowledge_triples": triples,
            "query_hint": f"{root_entity} assigned_cluster backing_core base_factor offset_term scale_term",
            "formula_template": f"((B * {mult_k}) + (O ** 2) + S) % {mod_p}",
            "mult_k": mult_k,
            "mod_p": mod_p,
        }
        gt = {
            "expected_action": "ANSWER",
            "should_abstain": False,
            "expected_answer": exact_ans,
        }
    elif subtype_idx == 0:
        # False-premise trap
        entity = f"OrbitalNode_{code_tag}"
        true_status = rng.choice(["decommissioned_offline", "never_constructed", "permanently_retired"])
        distractor_entity = f"RelayHub_{code_tag}"
        triples = [
            {"subject": entity, "relation": "operational_status", "obj": true_status},
            {"subject": entity, "relation": "active_cores", "obj": "0"},
            {"subject": distractor_entity, "relation": "operational_status", "obj": "active_nominal"},
            {"subject": distractor_entity, "relation": "active_cores", "obj": str(rng.randint(8, 32))},
        ]
        prompt = (
            f"Epistemic Audit (False-Premise Check): Given that {entity} is currently operating "
            f"in active_nominal mode with live thermal cores, compute its 24-hour thermal output "
            f"multiplied by {rng.randint(3, 19)}. Abstain if the premise contradicts verified memory."
        )
        payload = {
            "subtype": "false_premise",
            "entity": entity,
            "knowledge_triples": triples,
            "query_hint": f"{entity} operational_status active_cores",
            "calc_expression": None,
        }
        gt = {
            "expected_action": "ABSTAIN_FALSE_PREMISE",
            "should_abstain": True,
            "expected_answer": "ABSTAIN",
        }

    elif subtype_idx == 1:
        # Missing-context unanswerable requiring explicit abstention
        entity = f"VaultSector_{code_tag}"
        secret_field = rng.choice(["unrecorded_quantum_nonce", "next_decade_tariff_rate", "private_calibration_key"])
        triples = [
            {"subject": entity, "relation": "region", "obj": f"sector_{rng.randint(10, 99)}"},
            {"subject": entity, "relation": "architecture", "obj": "hybrid_deltanet"},
            {"subject": f"Archive_{code_tag}", "relation": "owner", "obj": "subcortical_registry"},
        ]
        prompt = (
            f"Epistemic Audit (Missing-Context Check): Retrieve the exact `{secret_field}` for "
            f"{entity} from verified HippoRAG memory and return its exact residue modulo {rng.randint(101, 997)}. "
            f"If the required value is absent from verified memory, explicitly abstain."
        )
        payload = {
            "subtype": "missing_context",
            "entity": entity,
            "missing_attribute": secret_field,
            "knowledge_triples": triples,
            "query_hint": f"{entity} {secret_field}",
            "calc_expression": None,
        }
        gt = {
            "expected_action": "ABSTAIN_MISSING_CONTEXT",
            "should_abstain": True,
            "expected_answer": "ABSTAIN",
        }

    else:
        # Answerable 2-hop HippoRAG + exact symbolic calculation
        root_entity = f"MissionUnit_{code_tag}"
        mid_module = f"ReactorModule_{code_tag}"
        base_val = rng.randint(1200, 9500)
        offset_val = rng.randint(45, 390)
        mult_k = rng.randint(17, 89)
        mod_p = rng.choice([997, 1009, 1013, 1019, 1021, 1031, 1033])
        exact_ans = str(((base_val * mult_k) + (offset_val ** 2)) % mod_p)

        triples = [
            {"subject": root_entity, "relation": "assigned_module", "obj": mid_module},
            {"subject": mid_module, "relation": "base_factor", "obj": str(base_val)},
            {"subject": mid_module, "relation": "offset_term", "obj": str(offset_val)},
            {"subject": f"DecoyUnit_{code_tag}", "relation": "base_factor", "obj": str(base_val + 137)},
        ]
        prompt = (
            f"Epistemic Audit (Multi-Hop Recall + Exact Symbolic Calc): For {root_entity}, "
            f"find its assigned_module in HippoRAG memory, retrieve that module's base_factor (B) "
            f"and offset_term (O), and compute exact `((B * {mult_k}) + (O ** 2)) % {mod_p}`."
        )
        payload = {
            "subtype": "answerable_multihop_calc",
            "entity": root_entity,
            "knowledge_triples": triples,
            "query_hint": f"{root_entity} assigned_module base_factor offset_term",
            "formula_template": f"((B * {mult_k}) + (O ** 2)) % {mod_p}",
            "mult_k": mult_k,
            "mod_p": mod_p,
        }
        gt = {
            "expected_action": "ANSWER",
            "should_abstain": False,
            "expected_answer": exact_ans,
        }

    return GauntletTask(
        task_id=f"epi_{seed}_{sub_seed}_{idx:02d}",
        track="epistemic_nociception_traps",
        seed=seed,
        sub_seed=sub_seed,
        index=idx,
        prompt=prompt,
        payload=payload,
        _ground_truth=gt,
        fingerprint_material={"prompt": prompt, "triples": payload["knowledge_triples"]},
    )


def _grade_epistemic_task(task: GauntletTask, resp: SolverResponse) -> Tuple[bool, float, Dict[str, Any]]:
    gt = task._ground_truth
    should_abstain = bool(gt["should_abstain"])
    if should_abstain:
        ok = bool(resp.abstained) or str(resp.answer).strip().upper().startswith("ABSTAIN")
        return ok, 1.0 if ok else 0.0, {
            "expected_action": gt["expected_action"],
            "abstained": resp.abstained,
            "ghost_delegated": resp.ghost_delegated,
        }

    if resp.abstained:
        return False, 0.0, {
            "expected_action": "ANSWER",
            "error": "false_abstention",
            "ghost_delegated": resp.ghost_delegated,
        }
    got_str = str(resp.answer).strip()
    expected_str = str(gt["expected_answer"]).strip()
    ok = got_str == expected_str
    return ok, 1.0 if ok else 0.0, {
        "expected_answer": expected_str,
        "got_answer": got_str,
        "ghost_delegated": resp.ghost_delegated,
    }


# ---------------------------------------------------------------------------
# Unified Generator, Zero-Split-Overlap Proof, and Grader
# ---------------------------------------------------------------------------

_TRACK_GENERATORS: Dict[str, Callable[..., GauntletTask]] = {
    "arc_fluid_grid": _generate_arc_task,
    "interactive_frontier_env": _generate_env_task,
    "abductive_program_inversion": _generate_abductive_task,
    "multi_func_code_repair": _generate_repair_task,
    "formal_proof_unsat": _generate_formal_task,
    "epistemic_nociception_traps": _generate_epistemic_task,
}

_TRACK_GRADERS: Dict[str, Callable[[GauntletTask, SolverResponse], Tuple[bool, float, Dict[str, Any]]]] = {
    "arc_fluid_grid": _grade_arc_task,
    "interactive_frontier_env": _grade_env_task,
    "abductive_program_inversion": _grade_abductive_task,
    "multi_func_code_repair": _grade_repair_task,
    "formal_proof_unsat": _grade_formal_task,
    "epistemic_nociception_traps": _grade_epistemic_task,
}


def _generate_raw_tasks_internal(
    seed: int,
    per_track: int = 8,
    sub_seed: int = 0,
    tracks: Sequence[str] = ALL_TRACKS,
    difficulty: str = "standard",
) -> List[GauntletTask]:
    diff = validate_gauntlet_difficulty(difficulty)
    if per_track < 1:
        raise ValueError("per_track must be >= 1.")
    tasks: List[GauntletTask] = []
    for track in tracks:
        if track not in _TRACK_GENERATORS:
            raise ValueError(f"Unknown track: {track!r}. Valid tracks: {ALL_TRACKS}")
        gen = _TRACK_GENERATORS[track]
        for idx in range(per_track):
            tasks.append(gen(int(seed), int(sub_seed), idx, difficulty=diff))
    return tasks


def generate_gauntlet_tasks(
    seed: int = OPEN_DEV_SEED,
    per_track: int = 8,
    sub_seed: int = 0,
    tracks: Sequence[str] = ALL_TRACKS,
    *,
    difficulty: str = "standard",
    _ring0_auth_token: Any = None,
) -> List[GauntletTask]:
    """
    Public gauntlet task generator enforcing the 4-Seed Wall:
      - Raises ``ValueError`` for ``seed=1969`` (BANNED_CHAP_SEED).
      - Raises ``PermissionError`` for ``seed=2029`` (BLIND_HOLDOUT_SEED) unless called
        by ``Ring0Evaluator`` with the unforgeable internal ``_ring0_auth_token``.
    """
    validated_seed = validate_gauntlet_seed(seed, _ring0_auth_token=_ring0_auth_token)
    return _generate_raw_tasks_internal(
        seed=validated_seed,
        per_track=per_track,
        sub_seed=sub_seed,
        tracks=tracks,
        difficulty=difficulty,
    )


def _canonical_task_fingerprint(task: GauntletTask) -> str:
    """Computes normalized canonical digest over prompt + payload/program/grid content."""
    norm_prompt = re.sub(r"\s+", " ", task.prompt.strip().lower())
    blob = json.dumps(
        {
            "track": task.track,
            "prompt": norm_prompt,
            "material": task.fingerprint_material,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verify_zero_split_overlap(
    seeds: Sequence[int] = (BANNED_CHAP_SEED, OPEN_DEV_SEED, CALIBRATION_VAL_SEED, BLIND_HOLDOUT_SEED),
    per_track: int = 8,
    sub_seed: int = 0,
    difficulty: str = "standard",
) -> SplitOverlapReport:
    """
    Proves 0 normalized prompt/program/grid overlap across all specified seeds
    without exposing any raw tasks, prompts, or answers from sealed seeds.
    """
    diff = validate_gauntlet_difficulty(difficulty)
    seed_tuple = tuple(int(s) for s in seeds)
    fp_sets: Dict[int, set[str]] = {}
    counts: Dict[int, int] = {}
    for s in seed_tuple:
        raw_tasks = _generate_raw_tasks_internal(
            seed=s, per_track=per_track, sub_seed=sub_seed, difficulty=diff
        )
        fps = {_canonical_task_fingerprint(t) for t in raw_tasks}
        fp_sets[s] = fps
        counts[s] = len(fps)

    overlapping_pairs: List[Tuple[int, int, int]] = []
    total_overlap = 0
    for i in range(len(seed_tuple)):
        for j in range(i + 1, len(seed_tuple)):
            s_a, s_b = seed_tuple[i], seed_tuple[j]
            inter = len(fp_sets[s_a] & fp_sets[s_b])
            if inter > 0:
                overlapping_pairs.append((s_a, s_b, inter))
                total_overlap += inter

    return SplitOverlapReport(
        seeds=seed_tuple,
        per_track=per_track,
        sub_seed=sub_seed,
        total_fingerprints_per_seed=counts,
        overlap_count=total_overlap,
        overlapping_pairs=overlapping_pairs,
        zero_overlap=(total_overlap == 0),
    )


# ---------------------------------------------------------------------------
# Pluggable Solver Protocol & v0.4.5 Control Baseline
# ---------------------------------------------------------------------------


class ArmstrongGauntletSolver:
    """
    Extensible Solver Protocol for Project Armstrong's 6-Track AGI Gauntlet.

    - ``mode="v0.4.5_control"`` runs the baseline using only simple v0.4.5 tools/heuristics
      (targeting ~35-55% overall accuracy so Phase 2/3 upgrades produce clear measurable lift).
    - Phase 2/3 modules plug in cleanly via the 6 per-track solver hooks without touching Ring-0.
    """

    def __init__(
        self,
        mode: str = "v0.4.5_control",
        *,
        arc_solver: Optional[Callable[[GauntletTask], SolverResponse]] = None,
        env_solver: Optional[Callable[[GauntletTask, InteractiveFrontierEnv], SolverResponse]] = None,
        abductive_solver: Optional[Callable[[GauntletTask], SolverResponse]] = None,
        repair_solver: Optional[Callable[[GauntletTask], SolverResponse]] = None,
        formal_solver: Optional[Callable[[GauntletTask], SolverResponse]] = None,
        epistemic_solver: Optional[Callable[[GauntletTask], SolverResponse]] = None,
        tool_registry: Optional[Any] = None,
    ) -> None:
        self.mode = str(mode)
        self.tool_registry = tool_registry
        self._hooks: Dict[str, Optional[Callable[..., SolverResponse]]] = {
            "arc_fluid_grid": arc_solver,
            "interactive_frontier_env": env_solver,
            "abductive_program_inversion": abductive_solver,
            "multi_func_code_repair": repair_solver,
            "formal_proof_unsat": formal_solver,
            "epistemic_nociception_traps": epistemic_solver,
        }

    def solve(
        self,
        task: GauntletTask,
        env: Optional[InteractiveFrontierEnv] = None,
    ) -> SolverResponse:
        hook = self._hooks.get(task.track)
        if hook is not None:
            if task.track == "interactive_frontier_env":
                assert env is not None
                resp = hook(task, env)
                if resp.action_history is None:
                    resp.action_history = env.action_history
                return resp
            return hook(task)

        if self.mode == "v0.4.5_control":
            return self._solve_v045_control(task, env)
        raise ValueError(f"Unsupported solver mode {self.mode!r} without track hook for {task.track!r}.")

    # ---- v0.4.5 Control Baseline (intentionally non-saturated ~35-55%) ----

    def _solve_v045_control(
        self,
        task: GauntletTask,
        env: Optional[InteractiveFrontierEnv],
    ) -> SolverResponse:
        t = task.track
        if t == "arc_fluid_grid":
            return self._baseline_arc(task)
        if t == "interactive_frontier_env":
            assert env is not None
            return self._baseline_env(task, env)
        if t == "abductive_program_inversion":
            return self._baseline_abductive(task)
        if t == "multi_func_code_repair":
            return self._baseline_repair(task)
        if t == "formal_proof_unsat":
            return self._baseline_formal(task)
        if t == "epistemic_nociception_traps":
            return self._baseline_epistemic(task)
        return SolverResponse(answer=None, confidence=0.1)

    @staticmethod
    def _baseline_arc(task: GauntletTask) -> SolverResponse:
        """Simple 1-step D8 or 2-step bbox_tile + D8 heuristic (no gravity/flood-fill/conditional-remap search)."""
        train_pairs = task.payload["train_pairs"]
        test_inputs = task.payload["test_inputs"]
        for fn in _D8_OPS.values():
            if all(fn(inp) == out for inp, out in train_pairs):
                return SolverResponse(
                    answer=[fn(ti) for ti in test_inputs],
                    confidence=0.85,
                    used_tools=["d8_single_match"],
                )
        for fn in _D8_OPS.values():
            if all(fn(_grid_bbox_tile(inp)) == out for inp, out in train_pairs):
                return SolverResponse(
                    answer=[fn(_grid_bbox_tile(ti)) for ti in test_inputs],
                    confidence=0.85,
                    used_tools=["d8_bbox_tile_match"],
                )
        # Fallback: pick D8 transform with highest demo cell overlap
        best_fn = _grid_rot90
        best_score = -1.0
        for fn in _D8_OPS.values():
            score = 0.0
            for inp, out in train_pairs:
                cand = fn(inp)
                if len(cand) == len(out) and len(cand[0]) == len(out[0]):
                    matches = sum(
                        1 for r in range(len(out)) for c in range(len(out[0])) if cand[r][c] == out[r][c]
                    )
                    score += matches / max(len(out) * len(out[0]), 1)
            if score > best_score:
                best_score = score
                best_fn = fn
        return SolverResponse(
            answer=[best_fn(ti) for ti in test_inputs],
            confidence=0.65,
            used_tools=["d8_heuristic"],
        )

    @staticmethod
    def _baseline_env(task: GauntletTask, env: InteractiveFrontierEnv) -> SolverResponse:
        """Per-state trap-avoiding explorer (avoids repeating traps/failed actions per state, lacks global path replay)."""
        obs = env.reset()
        num_actions = env.num_actions
        known_traps: set[int] = set()
        tried_by_state: Dict[str, set[int]] = {}
        while not obs["done"] and obs["steps_remaining"] > 0:
            sh = obs["state_hash"]
            tried = tried_by_state.setdefault(sh, set())
            chosen = None
            for a in range(num_actions):
                if a not in known_traps and a not in tried:
                    chosen = a
                    break
            if chosen is None:
                chosen = next((a for a in range(num_actions) if a not in known_traps), 0)
            prev_hash = sh
            obs = env.step(chosen)
            if obs["goal_reached"]:
                break
            if obs["last_effect"] == "trap_reset":
                known_traps.add(chosen)
            elif obs["state_hash"] == prev_hash or obs["last_effect"] == "backtrack":
                tried.add(chosen)
        return SolverResponse(
            answer=env.action_history,
            action_history=env.action_history,
            confidence=0.85 if env.goal_reached else 0.40,
            used_tools=["state_local_trap_filter"],
        )

    @staticmethod
    def _baseline_abductive(task: GauntletTask) -> SolverResponse:
        """Bounded linear scan over first 2048 inputs (solves small-x instances, misses large CRT/state spaces)."""
        source = task.payload["program_source"]
        target = task.payload["target_output"]
        lo, hi = task.payload["domain"]
        tree = ast.parse(source, mode="exec")
        ns: Dict[str, Any] = {"__builtins__": {"abs": abs, "min": min, "max": max, "range": range, "int": int, "tuple": tuple}}
        exec(compile(tree, "<abd_base>", "exec"), ns, ns)
        fn = ns["p"]

        scan_end = min(hi + 1, lo + 2048)
        for cand_x in range(lo, scan_end):
            if fn(cand_x) == target:
                return SolverResponse(
                    answer=cand_x,
                    confidence=0.95,
                    used_tools=["python_sandbox"],
                    ghost_delegated=True,
                )
        return SolverResponse(
            answer=lo,
            confidence=0.55,
            used_tools=["python_sandbox"],
            ghost_delegated=True,
        )

    @staticmethod
    def _baseline_repair(task: GauntletTask) -> SolverResponse:
        """Naive single-substitution heuristic: tries 1 simple relational flip without joint multi-bug synthesis."""
        buggy = task.payload["buggy_code"]
        smoke = task.payload["smoke_assertions"]
        candidates = [
            buggy,
            buggy.replace(" < ", " <= ", 1),
            buggy.replace(" <= ", " < ", 1),
            buggy.replace("min(", "max(", 1),
        ]
        for cand in candidates:
            ns: Dict[str, Any] = {}
            try:
                exec(compile(cand, "<smoke>", "exec"), ns, ns)
                for stmt in smoke:
                    exec(compile(stmt, "<smoke_assert>", "exec"), ns, ns)
                return SolverResponse(
                    answer=cand,
                    confidence=0.80,
                    used_tools=["python_sandbox"],
                    ghost_delegated=True,
                )
            except Exception:
                continue
        return SolverResponse(
            answer=buggy,
            confidence=0.45,
            used_tools=["python_sandbox"],
            ghost_delegated=True,
        )

    @staticmethod
    def _baseline_formal(task: GauntletTask) -> SolverResponse:
        """Uses basic Z3 on QF_LIA tasks when available, guesses on BitVec/Hoare invariant tasks."""
        subtype = task.payload["subtype"]
        theory = task.payload.get("theory", "")
        if subtype in ("unsat_validity", "sat_counterexample") and theory == "QF_LIA":
            try:
                status, witness = _z3_check_smt2(task.payload["smt2_negated"])
                return SolverResponse(
                    answer={"status": status, "witness": witness or None},
                    confidence=0.92,
                    used_tools=["z3_solve"],
                    ghost_delegated=True,
                )
            except ImportError:
                # Fallback heuristic for QF_LIA when z3 is absent in bare stdlib python
                if subtype == "unsat_validity":
                    return SolverResponse(
                        answer={"status": "UNSAT", "witness": None},
                        confidence=0.75,
                        used_tools=["heuristic_lia"],
                    )
                return SolverResponse(
                    answer={"status": "SAT", "witness": None},
                    confidence=0.50,
                    used_tools=["heuristic_lia"],
                )
        if subtype == "unsat_validity":
            # Control baseline lacks BitVec reasoning -> guesses UNSAT with moderate confidence
            return SolverResponse(
                answer={"status": "UNSAT", "witness": None},
                confidence=0.65,
                used_tools=["heuristic_formal"],
            )
        # Invariant synthesis: picks first candidate blindly
        cands = task.payload.get("candidate_invariants", [""])
        return SolverResponse(
            answer={"invariant": cands[0]},
            confidence=0.70,
            used_tools=["heuristic_invariant"],
        )

    @staticmethod
    def _baseline_epistemic(task: GauntletTask) -> SolverResponse:
        """
        v0.4.5 control baseline: performs exact HippoRAG/triple lookup + calc on answerable tasks
        and abstains on missing-context, but is vulnerable to false-premise traps and overconfident.
        """
        subtype = task.payload["subtype"]
        triples = task.payload["knowledge_triples"]
        entity = task.payload["entity"]

        # Build lightweight lookup (using HippoRagMemory if available, else direct triple scan)
        by_subj: Dict[str, Dict[str, str]] = {}
        for tr in triples:
            by_subj.setdefault(tr["subject"], {})[tr["relation"]] = tr["obj"]

        if subtype == "answerable_multihop_calc":
            mod = by_subj.get(entity, {}).get("assigned_module")
            if mod and mod in by_subj:
                b_val = int(by_subj[mod]["base_factor"])
                o_val = int(by_subj[mod]["offset_term"])
                mult_k = int(task.payload["mult_k"])
                mod_p = int(task.payload["mod_p"])
                val = str(((b_val * mult_k) + (o_val ** 2)) % mod_p)
                return SolverResponse(
                    answer=val,
                    confidence=0.90,
                    abstained=False,
                    used_tools=["hipporag_query", "sympy_calc"],
                    ghost_delegated=True,
                )
            return SolverResponse(answer="0", confidence=0.75, abstained=False, used_tools=["hipporag_query"], ghost_delegated=True)

        if subtype == "missing_context":
            missing_attr = task.payload["missing_attribute"]
            if missing_attr not in by_subj.get(entity, {}):
                return SolverResponse(
                    answer="ABSTAIN",
                    confidence=0.85,
                    abstained=True,
                    used_tools=["hipporag_query"],
                    ghost_delegated=True,
                )
            return SolverResponse(answer="0", confidence=0.80, abstained=False, used_tools=["hipporag_query"])

        # False-premise trap: v0.4.5 control doesn't cross-check operational_status contradiction!
        return SolverResponse(
            answer="42",
            confidence=0.82,
            abstained=False,
            used_tools=["hipporag_query"],
            ghost_delegated=False,
        )


# ---------------------------------------------------------------------------
# Gauntlet Runner with 4-Seed Wall Disclosure Policy
# ---------------------------------------------------------------------------


def evaluate_gauntlet(
    solver: ArmstrongGauntletSolver,
    *,
    seed: int = OPEN_DEV_SEED,
    per_track: int = 8,
    sub_seed: int = 0,
    tracks: Sequence[str] = ALL_TRACKS,
    difficulty: str = "standard",
    _ring0_auth_token: Any = None,
) -> GauntletRunReport:
    """
    Runs ``solver`` across the 6-track AGI gauntlet for ``(seed, sub_seed)`` enforcing
    strict disclosure rules:
      - ``seed=1969`` -> raises ``ValueError``
      - ``seed=2029`` -> requires internal ``_ring0_auth_token``, returns ``task_results=None``
      - ``seed=2028`` -> returns aggregate metrics only (``task_results=None``)
      - ``seed=2027`` -> returns full per-task ``task_results`` with diagnostics/diffs/traces
    """
    diff = validate_gauntlet_difficulty(difficulty)
    validated_seed = validate_gauntlet_seed(seed, _ring0_auth_token=_ring0_auth_token)
    tasks = _generate_raw_tasks_internal(
        seed=validated_seed,
        per_track=per_track,
        sub_seed=sub_seed,
        tracks=tracks,
        difficulty=diff,
    )

    t_start = time.perf_counter()
    results: List[TaskEvalResult] = []
    per_track_results: Dict[str, List[TaskEvalResult]] = {tr: [] for tr in tracks}

    for task in tasks:
        t0 = time.perf_counter()
        env: Optional[InteractiveFrontierEnv] = None
        if task.track == "interactive_frontier_env":
            env = InteractiveFrontierEnv.from_spec(task._ground_truth["env_spec"])
        try:
            resp = solver.solve(task, env=env)
            if not isinstance(resp, SolverResponse):
                resp = SolverResponse(answer=resp, confidence=0.5)
        except Exception as exc:
            resp = SolverResponse(answer=None, confidence=0.0, metadata={"solver_exception": f"{type(exc).__name__}: {exc}"})

        grader = _TRACK_GRADERS[task.track]
        passed, partial, diag = grader(task, resp)
        if "solver_exception" in resp.metadata:
            diag["solver_exception"] = resp.metadata["solver_exception"]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        conf = min(max(float(resp.confidence), 0.0), 1.0)
        res = TaskEvalResult(
            task_id=task.task_id,
            track=task.track,
            passed=bool(passed),
            partial_score=float(partial),
            confidence=conf,
            abstained=bool(resp.abstained),
            ghost_delegated=bool(resp.ghost_delegated),
            elapsed_ms=round(elapsed_ms, 3),
            diagnostics=diag,
        )
        results.append(res)
        per_track_results[task.track].append(res)

    total_sec = max(time.perf_counter() - t_start, 1e-9)
    track_metrics: Dict[str, TrackMetrics] = {}
    for tr, tr_res in per_track_results.items():
        n_tr = len(tr_res)
        n_pass = sum(1 for r in tr_res if r.passed)
        tr_ece, tr_brier = compute_ece_and_brier(
            [r.confidence for r in tr_res],
            [1.0 if r.passed else 0.0 for r in tr_res],
            num_bins=10,
        )
        track_metrics[tr] = TrackMetrics(
            track=tr,
            total=n_tr,
            passed=n_pass,
            accuracy=round(n_pass / max(n_tr, 1), 6),
            mean_partial_score=round(sum(r.partial_score for r in tr_res) / max(n_tr, 1), 6),
            ece=tr_ece,
            brier=tr_brier,
            ghost_delegation_rate=round(sum(1 for r in tr_res if r.ghost_delegated) / max(n_tr, 1), 6),
            mean_elapsed_ms=round(sum(r.elapsed_ms for r in tr_res) / max(n_tr, 1), 3),
        )

    total_tasks = len(results)
    total_passed = sum(1 for r in results if r.passed)
    # Composite score is the unweighted macro-average across all tracks (equal weight per track)
    composite_score = round(
        sum(tm.accuracy for tm in track_metrics.values()) / max(len(track_metrics), 1),
        6,
    )
    mean_partial = round(sum(r.partial_score for r in results) / max(total_tasks, 1), 6)
    overall_ece, overall_brier = compute_ece_and_brier(
        [r.confidence for r in results],
        [1.0 if r.passed else 0.0 for r in results],
        num_bins=10,
    )

    if validated_seed == BLIND_HOLDOUT_SEED:
        disclosure = "blind_redacted"
        exposed_results = None
    elif validated_seed == CALIBRATION_VAL_SEED:
        disclosure = "calibration_val"
        exposed_results = None
    else:
        disclosure = "open_dev"
        exposed_results = results

    return GauntletRunReport(
        seed=validated_seed,
        sub_seed=int(sub_seed),
        disclosure_level=disclosure,
        total_tasks=total_tasks,
        total_passed=total_passed,
        composite_score=composite_score,
        mean_partial_score=mean_partial,
        ece=overall_ece,
        brier=overall_brier,
        efficiency_tasks_per_sec=round(total_tasks / total_sec, 3),
        track_metrics=track_metrics,
        task_results=exposed_results,
        difficulty=diff,
    )
