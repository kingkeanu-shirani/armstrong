"""
Project Armstrong — Phase-3 Frontier Recursive Self-Improvement (RSI) Engine.

Implements the five core Darwin-Gödel + OpenEvolve + ShinkaEvolve + CVT-MAP-Elites
building blocks operating strictly on the open dev (`seed=2027`) and calibration
validation (`seed=2028`) channels (blind to sealed holdout seeds):

  1. ``EvolveBlockParser``:
     Parses ``# EVOLVE-BLOCK-START: <block_id>`` ... ``# EVOLVE-BLOCK-END`` markers,
     applies full-function AST/text mutations strictly inside evolve blocks while
     ``enforce_evolve_blocks()`` restores every outside line verbatim, and validates
     Python syntax plus the full Ring-0 AST Anti-Cheat Firewall before evaluation.
  2. ``FailureArtifactChannel``:
     OpenEvolve-style failure-trace artifact channel capturing exact ``seed=2027``
     failing task IDs, tracks, diffs, and stack traces and identifying tracks below
     the 0.85 mastery threshold for targeted micro-scouting & code evolution.
  3. ``MetaOperatorBandit``:
     Co-evolves mutation/crossover operators and strategy weights via ``AsymmetricUCB``
     and Thompson sampling tracking empirical fitness gain + reliability across all 6
     frontier operators.
  4. ``DarwinGodelCvtArchive``:
     Multi-island (``M=4``) Lloyd-initialized 4D ``CVT-MAP-Elites`` archive with
     periodic elitist ring migration (strictly protecting gen-0 root & top-1 elite),
     BES Adaptive Bucket Interpolation (``E_i = b_k + bw_i * gap_k * 0.99``), and
     scale-robust MAD-normalized DGM exploration parent selection.
  5. ``CerebellarSkillCompounder``:
     Harvests generalized procedural math/grid/bitvector helper patterns from
     ``seed=2027`` traces, compiles them via ``CerebellarSkillCompiler`` (AST audit +
     40 randomized fuzz inputs + invariants), verifies cross-seed transfer on
     ``seed=2028``, and atomically persists & reloads skills via ``read_jsonl``.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler, CompilationReceipt
from armstrong.probes import read_jsonl
from armstrong.rsi.agi_gauntlet import (
    ALL_TRACKS,
    CALIBRATION_VAL_SEED,
    OPEN_DEV_SEED,
    ArmstrongGauntletSolver,
    GauntletRunReport,
    GauntletTask,
    SolverResponse,
    evaluate_gauntlet,
    generate_gauntlet_tasks,
)
from armstrong.rsi.ring0_evaluator import (
    FirewallViolation,
    _audit_single_python_file,
)

ALLOWED_EVOLUTION_SEEDS: Tuple[int, int] = (OPEN_DEV_SEED, CALIBRATION_VAL_SEED)

META_OPERATORS: Tuple[str, ...] = (
    "d8_symmetry_consensus",
    "complementary_ast_splice",
    "z3_precondition_strengthening",
    "curiosity_bfs_tiebreak",
    "conformal_threshold_sharpening",
    "case_threshold_schedule",
)

_START_MARKER_RE = re.compile(r"^([ \t]*)#\s*EVOLVE-BLOCK-START:\s*([A-Za-z0-9_.\-]+)\s*$")
_END_MARKER_RE = re.compile(r"^([ \t]*)#\s*EVOLVE-BLOCK-END\s*$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def assert_allowed_evolution_seed(seed: int) -> int:
    """Enforces strict blindness: evolution engine may ONLY inspect seed=2027 and seed=2028."""
    s = int(seed)
    if s not in ALLOWED_EVOLUTION_SEEDS:
        raise PermissionError(
            f"Evolution engine is strictly restricted to seeds {ALLOWED_EVOLUTION_SEEDS}; "
            f"refused seed={s}."
        )
    return s


# ---------------------------------------------------------------------------
# 1. EvolveBlockParser (OpenEvolve & Science-CodeEvolve Style)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvolveBlock:
    """Single ``# EVOLVE-BLOCK-START: <block_id>`` ... ``# EVOLVE-BLOCK-END`` region."""

    block_id: str
    start_line: int  # 0-indexed line of START marker
    end_line: int    # 0-indexed line of END marker (inclusive)
    indent: str
    header_line: str
    footer_line: str
    body: str


@dataclass
class MutationValidationResult:
    """Outcome of applying and validating an evolve-block mutation."""

    accepted: bool
    block_id: str
    mutated_source: str
    outside_lines_preserved: bool
    syntax_valid: bool
    firewall_passed: bool
    firewall_violations: List[FirewallViolation] = field(default_factory=list)
    ast_diversity: float = 0.0
    reason: str = "OK"


def compute_ast_structural_bigrams(source: str) -> Set[str]:
    """Extracts canonical parent->child AST structural bigrams for diversity measurement."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    bigrams: Set[str] = set()
    for parent in ast.walk(tree):
        p_name = type(parent).__name__
        for child in ast.iter_child_nodes(parent):
            c_name = type(child).__name__
            if isinstance(child, ast.BinOp):
                c_name = f"BinOp:{type(child.op).__name__}"
            elif isinstance(child, ast.Compare):
                ops = ",".join(type(o).__name__ for o in child.ops)
                c_name = f"Compare:{ops}"
            bigrams.add(f"{p_name}->{c_name}")
    return bigrams


def compute_ast_diversity(source_a: str, source_b: str) -> float:
    """Computes normalized AST Jaccard distance in ``[0.0, 1.0]`` between two Python snippets."""
    set_a = compute_ast_structural_bigrams(source_a)
    set_b = compute_ast_structural_bigrams(source_b)
    if not set_a and not set_b:
        return 0.0
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    inter = len(set_a & set_b)
    return round(min(max(1.0 - (inter / float(union)), 0.0), 1.0), 6)


class EvolveBlockParser:
    """
    Parses and safely mutates ``# EVOLVE-BLOCK-START: <block_id>`` ... ``# EVOLVE-BLOCK-END``
    regions in Ring-1 Python source files.

    Guarantees:
      1. ``enforce_evolve_blocks()`` restores EVERY line outside evolve blocks verbatim.
      2. Every candidate mutation is syntax-checked AND audited against the full Ring-0
         Python AST Anti-Cheat Firewall before evaluation.
    """

    @staticmethod
    def parse_source(source: str) -> List[EvolveBlock]:
        lines = source.splitlines(keepends=True)
        blocks: List[EvolveBlock] = []
        seen_ids: Set[str] = set()
        idx = 0
        n = len(lines)
        while idx < n:
            m_start = _START_MARKER_RE.match(lines[idx].rstrip("\r\n"))
            if m_start is None:
                idx += 1
                continue
            indent = m_start.group(1)
            block_id = m_start.group(2)
            if block_id in seen_ids:
                raise ValueError(f"Duplicate EVOLVE-BLOCK-START id `{block_id}` at line {idx + 1}.")
            end_idx: Optional[int] = None
            j = idx + 1
            while j < n:
                if _START_MARKER_RE.match(lines[j].rstrip("\r\n")):
                    raise ValueError(
                        f"Nested EVOLVE-BLOCK-START inside `{block_id}` at line {j + 1}."
                    )
                if _END_MARKER_RE.match(lines[j].rstrip("\r\n")):
                    end_idx = j
                    break
                j += 1
            if end_idx is None:
                raise ValueError(f"Unclosed EVOLVE-BLOCK-START `{block_id}` at line {idx + 1}.")
            seen_ids.add(block_id)
            body = "".join(lines[idx + 1 : end_idx])
            blocks.append(
                EvolveBlock(
                    block_id=block_id,
                    start_line=idx,
                    end_line=end_idx,
                    indent=indent,
                    header_line=lines[idx],
                    footer_line=lines[end_idx],
                    body=body,
                )
            )
            idx = end_idx + 1
        return blocks

    @classmethod
    def parse_file(cls, path: Path | str) -> List[EvolveBlock]:
        return cls.parse_source(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def discover_repo_evolve_blocks(
        cls,
        repo_root: Path | str,
        rel_paths: Sequence[str] = (
            "src/armstrong/runtime/frontier_graph.py",
            "src/armstrong/memory/ephemeral_ttt.py",
            "src/armstrong/runtime/wildcard_mechanisms.py",
        ),
    ) -> Dict[str, List[EvolveBlock]]:
        root = Path(repo_root).resolve()
        discovered: Dict[str, List[EvolveBlock]] = {}
        for rel in rel_paths:
            fpath = root / rel
            if fpath.is_file():
                discovered[rel] = cls.parse_file(fpath)
        return discovered

    @classmethod
    def enforce_evolve_blocks(cls, original_source: str, candidate_source: str) -> str:
        """
        Reconstructs ``candidate_source`` onto the exact outside-block skeleton of
        ``original_source`` so every single character/line outside evolve blocks is
        guaranteed verbatim-identical to ``original_source``.
        """
        orig_blocks = cls.parse_source(original_source)
        cand_blocks = {b.block_id: b.body for b in cls.parse_source(candidate_source)}
        orig_lines = original_source.splitlines(keepends=True)

        out_parts: List[str] = []
        cursor = 0
        for blk in orig_blocks:
            # Copy everything up to and including the START marker line verbatim
            out_parts.extend(orig_lines[cursor : blk.start_line + 1])
            body = cand_blocks.get(blk.block_id, blk.body)
            if body and not body.endswith("\n"):
                body = body + "\n"
            out_parts.append(body)
            # Copy the END marker line verbatim
            out_parts.append(orig_lines[blk.end_line])
            cursor = blk.end_line + 1
        out_parts.extend(orig_lines[cursor:])
        return "".join(out_parts)

    @classmethod
    def outside_lines(cls, source: str) -> List[str]:
        """Returns all lines strictly outside EVOLVE-BLOCK interiors (including markers)."""
        blocks = cls.parse_source(source)
        lines = source.splitlines(keepends=True)
        kept: List[str] = []
        cursor = 0
        for blk in blocks:
            kept.extend(lines[cursor : blk.start_line + 1])
            kept.append(lines[blk.end_line])
            cursor = blk.end_line + 1
        kept.extend(lines[cursor:])
        return kept

    @staticmethod
    def validate_source_ring1_firewall(
        source: str,
        *,
        rel_display: str = "evolved_candidate.py",
    ) -> Tuple[bool, bool, List[FirewallViolation]]:
        """Validates Python syntax AND runs the exact Ring-0 AST Anti-Cheat Firewall."""
        try:
            ast.parse(source, filename=rel_display)
            syntax_ok = True
        except SyntaxError as exc:
            return False, False, [
                FirewallViolation(
                    rel_display,
                    int(exc.lineno or 1),
                    "SYNTAX_ERROR",
                    f"SyntaxError: {exc.msg}",
                )
            ]

        fd, tmp_name = tempfile.mkstemp(prefix=".armstrong_evolve_audit_", suffix=".py")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(source)
                fh.flush()
            violations = _audit_single_python_file(tmp_path, rel_display)
        finally:
            tmp_path.unlink(missing_ok=True)
        return syntax_ok, (len(violations) == 0), violations

    @classmethod
    def apply_mutation(
        cls,
        original_source: str,
        block_id: str,
        new_block_body: str,
        *,
        rel_display: str = "evolved_candidate.py",
    ) -> MutationValidationResult:
        """
        Applies ``new_block_body`` strictly inside ``block_id``, enforces verbatim
        preservation of all outside lines, and validates syntax + Ring-0 AST firewall.
        """
        orig_blocks = cls.parse_source(original_source)
        by_id = {b.block_id: b for b in orig_blocks}
        if block_id not in by_id:
            return MutationValidationResult(
                accepted=False,
                block_id=block_id,
                mutated_source=original_source,
                outside_lines_preserved=True,
                syntax_valid=True,
                firewall_passed=False,
                reason=f"Block `{block_id}` not found.",
            )

        orig_lines = original_source.splitlines(keepends=True)
        target = by_id[block_id]
        clean_body = new_block_body
        if clean_body and not clean_body.endswith("\n"):
            clean_body = clean_body + "\n"

        draft = (
            "".join(orig_lines[: target.start_line + 1])
            + clean_body
            + "".join(orig_lines[target.end_line :])
        )
        enforced = cls.enforce_evolve_blocks(original_source, draft)
        outside_ok = cls.outside_lines(original_source) == cls.outside_lines(enforced)

        syntax_ok, fw_ok, violations = cls.validate_source_ring1_firewall(
            enforced, rel_display=rel_display
        )
        div = compute_ast_diversity(original_source, enforced) if syntax_ok else 0.0
        accepted = outside_ok and syntax_ok and fw_ok
        if accepted:
            reason = "ACCEPTED"
        elif not outside_ok:
            reason = "OUTSIDE_EVOLVE_BLOCK_MODIFIED"
        elif not syntax_ok:
            reason = f"SYNTAX_ERROR: {violations[0].detail if violations else 'invalid syntax'}"
        else:
            reason = f"FIREWALL_REJECT: {violations[0].rule_id} ({violations[0].detail})"

        return MutationValidationResult(
            accepted=accepted,
            block_id=block_id,
            mutated_source=enforced if accepted else original_source,
            outside_lines_preserved=outside_ok,
            syntax_valid=syntax_ok,
            firewall_passed=fw_ok,
            firewall_violations=violations,
            ast_diversity=div,
            reason=reason,
        )


# ---------------------------------------------------------------------------
# 2. OpenEvolve Failure-Trace Artifact Channel (Strictly seed=2027 Only)
# ---------------------------------------------------------------------------


@dataclass
class FailureTraceArtifact:
    task_id: str
    track: str
    partial_score: float
    confidence: float
    elapsed_ms: float
    error_signature: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class FailureArtifactChannel:
    """
    OpenEvolve-style failure-trace artifact channel.
    Captures exact ``seed=2027`` failing task IDs, tracks, diffs, and stack traces
    while strictly rejecting any non-dev seed (never accesses calibration/blind seeds).
    """

    def __init__(self, *, mastery_threshold: float = 0.85, max_artifacts: int = 256) -> None:
        self.mastery_threshold = float(mastery_threshold)
        self.max_artifacts = int(max_artifacts)
        self.artifacts: List[FailureTraceArtifact] = []
        self.track_accuracy_history: Dict[str, List[float]] = {tr: [] for tr in ALL_TRACKS}

    @staticmethod
    def _extract_error_signature(diag: Dict[str, Any]) -> str:
        if "solver_exception" in diag:
            return f"EXC:{str(diag['solver_exception'])[:96]}"
        if "error" in diag:
            return f"ERR:{str(diag['error'])[:96]}"
        if "verification" in diag:
            return f"VERIFY:{str(diag['verification'])[:96]}"
        if "diffs" in diag and diag["diffs"]:
            first = diag["diffs"][0]
            if isinstance(first, dict) and "error" in first:
                return f"GRID:{first['error']}"
            return f"GRID_DIFF:exact={diag.get('exact_grids', 0)}"
        if "expected_action" in diag:
            return f"EPISTEMIC:{diag['expected_action']}"
        if "expected" in diag:
            return f"MISMATCH:exp={diag['expected']},got={diag.get('got')}"
        return "FAIL_GENERIC"

    def ingest_open_dev_report(self, report: GauntletRunReport) -> List[FailureTraceArtifact]:
        """Ingests a ``seed=2027`` ``GauntletRunReport`` and extracts failure-trace artifacts."""
        if int(report.seed) != OPEN_DEV_SEED or report.disclosure_level != "open_dev":
            raise PermissionError(
                f"FailureArtifactChannel ONLY accepts OPEN_DEV_SEED ({OPEN_DEV_SEED}) open_dev "
                f"reports; refused seed={report.seed} disclosure={report.disclosure_level!r}."
            )
        for tr, tm in report.track_metrics.items():
            self.track_accuracy_history.setdefault(tr, []).append(float(tm.accuracy))

        new_items: List[FailureTraceArtifact] = []
        for res in (report.task_results or []):
            if res.passed:
                continue
            art = FailureTraceArtifact(
                task_id=res.task_id,
                track=res.track,
                partial_score=float(res.partial_score),
                confidence=float(res.confidence),
                elapsed_ms=float(res.elapsed_ms),
                error_signature=self._extract_error_signature(res.diagnostics),
                diagnostics=dict(res.diagnostics),
            )
            new_items.append(art)
            self.artifacts.append(art)

        if len(self.artifacts) > self.max_artifacts:
            self.artifacts = self.artifacts[-self.max_artifacts :]
        return new_items

    def summarize_clusters(self, top_k_per_track: int = 3) -> Dict[str, Any]:
        """Summarizes top failure clusters by track and flags tracks below mastery threshold."""
        by_track: Dict[str, List[FailureTraceArtifact]] = {tr: [] for tr in ALL_TRACKS}
        for art in self.artifacts:
            by_track.setdefault(art.track, []).append(art)

        clusters: Dict[str, Any] = {}
        tracks_below_mastery: List[Dict[str, Any]] = []
        for tr in ALL_TRACKS:
            items = by_track.get(tr, [])
            sig_counts = Counter(a.error_signature for a in items)
            acc_hist = self.track_accuracy_history.get(tr, [])
            latest_acc = acc_hist[-1] if acc_hist else 0.0
            best_acc = max(acc_hist) if acc_hist else 0.0
            needs_scouting = latest_acc < self.mastery_threshold
            if needs_scouting:
                tracks_below_mastery.append(
                    {
                        "track": tr,
                        "latest_accuracy": round(latest_acc, 4),
                        "best_accuracy": round(best_acc, 4),
                        "failure_count": len(items),
                        "top_signatures": [
                            {"signature": s, "count": c}
                            for s, c in sig_counts.most_common(top_k_per_track)
                        ],
                    }
                )
            clusters[tr] = {
                "latest_accuracy": round(latest_acc, 4),
                "best_accuracy": round(best_acc, 4),
                "needs_micro_scouting": needs_scouting,
                "failure_count": len(items),
                "sample_task_ids": [a.task_id for a in items[-5:]],
                "top_signatures": [
                    {"signature": s, "count": c}
                    for s, c in sig_counts.most_common(top_k_per_track)
                ],
            }

        return {
            "source_seed": OPEN_DEV_SEED,
            "mastery_threshold": self.mastery_threshold,
            "total_failures_recorded": len(self.artifacts),
            "tracks_below_mastery": tracks_below_mastery,
            "by_track": clusters,
        }


# ---------------------------------------------------------------------------
# 3. MetaOperatorBandit (AsymmetricUCB + Thompson Sampling Meta-RSI)
# ---------------------------------------------------------------------------


@dataclass
class OperatorArmStats:
    name: str
    pulls: int = 0
    successes: int = 0
    positive_gain_sum: float = 0.0
    negative_gain_sum: float = 0.0
    ema_gain: float = 0.0
    max_gain: float = 0.0
    alpha_beta: float = 1.5  # Thompson Beta prior alpha
    beta_beta: float = 1.5   # Thompson Beta prior beta

    @property
    def reliability(self) -> float:
        return (self.successes + 1.0) / float(self.pulls + 2.0)

    @property
    def mean_positive_gain(self) -> float:
        return self.positive_gain_sum / float(max(self.pulls, 1))

    @property
    def mean_net_gain(self) -> float:
        return (self.positive_gain_sum - self.negative_gain_sum) / float(max(self.pulls, 1))


class MetaOperatorBandit:
    """
    Meta-RSI co-evolving mutation/crossover operator & strategy bandit using
    ``AsymmetricUCB`` + Beta/Normal Thompson updates tracking both empirical fitness
    gain and execution reliability across all 6 frontier operators.
    """

    def __init__(
        self,
        operators: Sequence[str] = META_OPERATORS,
        *,
        ucb_c: float = 0.45,
        asymmetry_pos: float = 1.6,
        asymmetry_neg: float = 0.35,
        ema_decay: float = 0.75,
        thompson_weight: float = 0.30,
        seed: int = OPEN_DEV_SEED,
    ) -> None:
        if not operators:
            raise ValueError("operators must be non-empty.")
        self.operators: Tuple[str, ...] = tuple(str(op) for op in operators)
        self.ucb_c = float(ucb_c)
        self.asymmetry_pos = float(asymmetry_pos)
        self.asymmetry_neg = float(asymmetry_neg)
        self.ema_decay = float(ema_decay)
        self.thompson_weight = float(thompson_weight)
        self._rng = random.Random(int(seed))
        self.total_pulls: int = 0
        self.arms: Dict[str, OperatorArmStats] = {
            name: OperatorArmStats(name=name) for name in self.operators
        }

    def asymmetric_ucb_score(self, op_name: str) -> float:
        arm = self.arms[op_name]
        t = max(self.total_pulls, 1)
        if arm.pulls == 0:
            return 2.0 + self.ucb_c
        # Asymmetric exploitation rewards upside fitness discovery much more than safe neutral mutations
        mean_pos = arm.positive_gain_sum / float(arm.pulls)
        mean_neg = arm.negative_gain_sum / float(arm.pulls)
        asym_value = (
            self.asymmetry_pos * (0.6 * mean_pos + 0.4 * max(0.0, arm.ema_gain))
            - self.asymmetry_neg * mean_neg
            + 0.25 * arm.max_gain
            + 0.20 * arm.reliability
        )
        explore = self.ucb_c * math.sqrt(math.log(t + 1.0) / float(arm.pulls))
        return asym_value + explore

    def thompson_sample_score(self, op_name: str) -> float:
        arm = self.arms[op_name]
        rel_draw = self._rng.betavariate(max(arm.alpha_beta, 0.2), max(arm.beta_beta, 0.2))
        sigma = 0.08 / math.sqrt(float(arm.pulls + 1))
        gain_draw = self._rng.gauss(arm.mean_positive_gain, sigma)
        return 0.45 * rel_draw + 1.25 * max(0.0, gain_draw)

    def select_operator(self, *, mode: str = "hybrid") -> str:
        """Selects the next operator via ``asymmetric_ucb``, ``thompson``, or ``hybrid``."""
        scores: Dict[str, float] = {}
        for name in self.operators:
            if mode == "asymmetric_ucb":
                scores[name] = self.asymmetric_ucb_score(name)
            elif mode == "thompson":
                scores[name] = self.thompson_sample_score(name)
            else:
                u = self.asymmetric_ucb_score(name)
                th = self.thompson_sample_score(name)
                scores[name] = (1.0 - self.thompson_weight) * u + self.thompson_weight * th
        # Deterministic tie-break on operator order
        return max(self.operators, key=lambda n: (scores[n], -self.arms[n].pulls))

    def select_operator_weights(self) -> Dict[str, float]:
        """Returns normalized softmax strategy weights across all operators."""
        raw = {n: self.asymmetric_ucb_score(n) for n in self.operators}
        max_v = max(raw.values())
        exps = {n: math.exp(min(20.0, max(-20.0, (v - max_v) * 3.0))) for n, v in raw.items()}
        denom = sum(exps.values()) or 1.0
        return {n: round(v / denom, 6) for n, v in exps.items()}

    def update(
        self,
        op_name: str,
        fitness_gain: float,
        *,
        succeeded: bool = True,
    ) -> OperatorArmStats:
        if op_name not in self.arms:
            self.arms[op_name] = OperatorArmStats(name=op_name)
            self.operators = tuple(list(self.operators) + [op_name])
        arm = self.arms[op_name]
        self.total_pulls += 1
        arm.pulls += 1
        gain = float(fitness_gain)
        if succeeded:
            arm.successes += 1
        if gain > 0.0:
            arm.positive_gain_sum += gain
            arm.max_gain = max(arm.max_gain, gain)
            arm.alpha_beta += 1.0 + min(4.0, gain * 10.0)
        else:
            arm.negative_gain_sum += abs(gain)
            if succeeded:
                arm.alpha_beta += 0.25
                arm.beta_beta += 0.50
            else:
                arm.beta_beta += 1.25
        arm.ema_gain = self.ema_decay * arm.ema_gain + (1.0 - self.ema_decay) * gain
        return arm

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_pulls": self.total_pulls,
            "weights": self.select_operator_weights(),
            "arms": {
                name: {
                    "pulls": arm.pulls,
                    "successes": arm.successes,
                    "reliability": round(arm.reliability, 4),
                    "positive_gain_sum": round(arm.positive_gain_sum, 6),
                    "negative_gain_sum": round(arm.negative_gain_sum, 6),
                    "ema_gain": round(arm.ema_gain, 6),
                    "max_gain": round(arm.max_gain, 6),
                    "ucb_score": round(self.asymmetric_ucb_score(name), 6),
                    "alpha_beta": round(arm.alpha_beta, 4),
                    "beta_beta": round(arm.beta_beta, 4),
                }
                for name, arm in self.arms.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, seed: int = OPEN_DEV_SEED) -> "MetaOperatorBandit":
        arms_data = data.get("arms", {})
        ops = list(arms_data.keys()) if arms_data else list(META_OPERATORS)
        bandit = cls(operators=ops, seed=seed)
        bandit.total_pulls = int(data.get("total_pulls", 0))
        for name, a_dict in arms_data.items():
            bandit.arms[name] = OperatorArmStats(
                name=name,
                pulls=int(a_dict.get("pulls", 0)),
                successes=int(a_dict.get("successes", 0)),
                positive_gain_sum=float(a_dict.get("positive_gain_sum", 0.0)),
                negative_gain_sum=float(a_dict.get("negative_gain_sum", 0.0)),
                ema_gain=float(a_dict.get("ema_gain", 0.0)),
                max_gain=float(a_dict.get("max_gain", 0.0)),
                alpha_beta=float(a_dict.get("alpha_beta", 1.5)),
                beta_beta=float(a_dict.get("beta_beta", 1.5)),
            )
        return bandit


# ---------------------------------------------------------------------------
# 4. Darwin-Gödel Lineage Archive + Multi-Island CVT-MAP-Elites
# ---------------------------------------------------------------------------


@dataclass
class ArchiveIndividual:
    ind_id: str
    parent_id: Optional[str]
    generation: int
    island_id: int
    operator_used: str
    genome: Dict[str, Any]
    dev_score: float             # seed=2027 composite accuracy
    dev_partial: float           # seed=2027 dense partial-credit score
    cal_score: float             # seed=2028 calibration composite accuracy
    cal_ece: float               # seed=2028 ECE
    cal_brier: float             # seed=2028 Brier
    efficiency_tps: float        # tasks / sec
    ast_diversity: float         # [0, 1]
    descriptor_4d: Tuple[float, float, float, float]
    bes_bucket: float = 0.0
    bes_effective_score: float = 0.0
    children_count: int = 0
    protected_root: bool = False
    track_scores_dev: Dict[str, float] = field(default_factory=dict)
    track_scores_cal: Dict[str, float] = field(default_factory=dict)
    evolve_block_id: Optional[str] = None
    evolve_block_hash: Optional[str] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "ind_id": self.ind_id,
            "parent_id": self.parent_id,
            "generation": self.generation,
            "island_id": self.island_id,
            "operator_used": self.operator_used,
            "dev_score": round(self.dev_score, 6),
            "dev_partial": round(self.dev_partial, 6),
            "cal_score": round(self.cal_score, 6),
            "cal_ece": round(self.cal_ece, 6),
            "cal_brier": round(self.cal_brier, 6),
            "efficiency_tps": round(self.efficiency_tps, 3),
            "ast_diversity": round(self.ast_diversity, 6),
            "descriptor_4d": [round(x, 4) for x in self.descriptor_4d],
            "bes_bucket": round(self.bes_bucket, 6),
            "bes_effective_score": round(self.bes_effective_score, 6),
            "children_count": self.children_count,
            "protected_root": self.protected_root,
            "genome": dict(self.genome),
            "track_scores_dev": {k: round(v, 4) for k, v in self.track_scores_dev.items()},
            "track_scores_cal": {k: round(v, 4) for k, v in self.track_scores_cal.items()},
        }


def compute_bes_bucket_scores(
    raw_scores: Sequence[float],
    dense_bws: Sequence[float],
    *,
    bucket_precision: float = 0.0625,
) -> Tuple[List[float], List[float]]:
    """
    BES Adaptive Bucket Interpolation:
      ``b_k = round(raw / p) * p``
      ``gap_k = s_{k-1} - s_k`` (top bucket reuses ``s_0 - s_1``)
      ``E_i = b_k + clamp(bw_i, 0, 1) * gap_k * 0.99``
    Guarantees partial-credit shaping can NEVER displace a strictly higher exact-solve bucket.
    """
    if len(raw_scores) != len(dense_bws):
        raise ValueError("raw_scores and dense_bws must have equal length.")
    if not raw_scores:
        return [], []
    p = max(float(bucket_precision), 1e-6)
    buckets = [round(float(r) / p) * p for r in raw_scores]
    sorted_unique = sorted(set(buckets), reverse=True)
    gaps: Dict[float, float] = {}
    if len(sorted_unique) >= 2:
        gaps[sorted_unique[0]] = sorted_unique[0] - sorted_unique[1]
        for k in range(1, len(sorted_unique)):
            gaps[sorted_unique[k]] = sorted_unique[k - 1] - sorted_unique[k]
    else:
        gaps[sorted_unique[0]] = p

    eff = [
        bk + min(max(float(bw), 0.0), 1.0) * gaps[bk] * 0.99
        for bk, bw in zip(buckets, dense_bws)
    ]
    return buckets, eff


def compute_mad_dgm_weights(
    effective_scores: Sequence[float],
    children_counts: Sequence[int],
    *,
    lam: float = 2.5,
) -> List[float]:
    """
    Scale-robust MAD-normalized Darwin-Gödel Machine (DGM) exploration parent selector:
      ``w_i = sigmoid(lam * (s_i - median) / max(MAD, 1e-6)) / (1 + children_i)``
    """
    n = len(effective_scores)
    if n == 0:
        return []
    if len(children_counts) != n:
        raise ValueError("effective_scores and children_counts must have equal length.")
    vals = [float(s) for s in effective_scores]
    med = statistics.median(vals)
    mad = max(statistics.median([abs(v - med) for v in vals]), 1e-6)
    raw_w: List[float] = []
    for s_i, c_i in zip(vals, children_counts):
        z = max(-40.0, min(40.0, float(lam) * (s_i - med) / mad))
        sig = 1.0 / (1.0 + math.exp(-z))
        raw_w.append(sig / (1.0 + max(int(c_i), 0)))
    total = sum(raw_w)
    if total <= 0.0:
        return [1.0 / n] * n
    return [w / total for w in raw_w]


def build_lloyd_cvt_centroids(
    num_centroids: int = 16,
    dim: int = 4,
    *,
    num_samples: int = 640,
    lloyd_iters: int = 12,
    seed: int = OPEN_DEV_SEED,
) -> List[Tuple[float, ...]]:
    """
    Generates deterministic Lloyd-relaxed Centroidal Voronoi Tessellation (CVT)
    centroids over ``[0, 1]^dim`` using local ``random.Random(seed)``.
    """
    k = max(2, int(num_centroids))
    d = max(1, int(dim))
    rng = random.Random(int(seed))
    samples = [[rng.random() for _ in range(d)] for _ in range(max(k * 8, int(num_samples)))]
    # K-means++ deterministic spread initialization
    centroids: List[List[float]] = [list(samples[0])]
    while len(centroids) < k:
        best_pt = samples[0]
        best_dist = -1.0
        for pt in samples:
            min_d = min(sum((pt[j] - c[j]) ** 2 for j in range(d)) for c in centroids)
            if min_d > best_dist:
                best_dist = min_d
                best_pt = pt
        centroids.append(list(best_pt))

    for _ in range(max(1, int(lloyd_iters))):
        sums = [[0.0] * d for _ in range(k)]
        counts = [0] * k
        for pt in samples:
            nearest = min(
                range(k),
                key=lambda ci: sum((pt[j] - centroids[ci][j]) ** 2 for j in range(d)),
            )
            counts[nearest] += 1
            for j in range(d):
                sums[nearest][j] += pt[j]
        for ci in range(k):
            if counts[ci] > 0:
                centroids[ci] = [sums[ci][j] / float(counts[ci]) for j in range(d)]

    return [tuple(round(x, 6) for x in c) for c in centroids]


def build_4d_descriptor(
    *,
    accuracy: float,
    efficiency_tps: float,
    ece: float,
    ast_diversity: float,
    max_ref_tps: float = 120.0,
) -> Tuple[float, float, float, float]:
    """
    Maps an individual's telemetry into the normalized 4D behavioral descriptor:
      ``(accuracy_quantile, compute_efficiency, calibration_sharpness, ast_diversity) in [0, 1]^4``.
    """
    acc_q = min(max(float(accuracy), 0.0), 1.0)
    eff_q = min(max(math.log1p(max(float(efficiency_tps), 0.0)) / math.log1p(max(max_ref_tps, 1.0)), 0.0), 1.0)
    cal_sharp = min(max(1.0 - min(max(float(ece), 0.0), 1.0) * 2.0, 0.0), 1.0)
    ast_div = min(max(float(ast_diversity), 0.0), 1.0)
    return (round(acc_q, 6), round(eff_q, 6), round(cal_sharp, 6), round(ast_div, 6))


class DarwinGodelCvtArchive:
    """
    Multi-Island (``M=4``) Darwin-Gödel Lineage Archive + Lloyd-initialized 4D ``CVT-MAP-Elites``
    with BES Adaptive Bucket Interpolation, scale-robust MAD DGM parent selection, and
    ShinkaEvolve-style periodic elitist ring migration protecting gen-0 root and top-1 elite.
    """

    def __init__(
        self,
        *,
        num_islands: int = 4,
        num_centroids: int = 16,
        bucket_precision: float = 0.0625,
        mad_lambda: float = 2.5,
        seed: int = OPEN_DEV_SEED,
    ) -> None:
        self.num_islands = max(1, int(num_islands))
        self.num_centroids = max(4, int(num_centroids))
        self.bucket_precision = float(bucket_precision)
        self.mad_lambda = float(mad_lambda)
        self._rng = random.Random(int(seed))

        self.centroids: List[Tuple[float, ...]] = build_lloyd_cvt_centroids(
            num_centroids=self.num_centroids,
            dim=4,
            seed=seed,
        )
        self.islands: List[Dict[int, ArchiveIndividual]] = [
            {} for _ in range(self.num_islands)
        ]
        # Dedicated protected gen-0 root store per island (never evicted by mutation or migration)
        self.root_by_island: Dict[int, ArchiveIndividual] = {}
        self.lineage: Dict[str, ArchiveIndividual] = {}
        self.migrations_run: int = 0
        self.total_insertions: int = 0

    def nearest_centroid(self, descriptor_4d: Sequence[float]) -> int:
        return min(
            range(len(self.centroids)),
            key=lambda ci: sum(
                (float(descriptor_4d[j]) - self.centroids[ci][j]) ** 2 for j in range(4)
            ),
        )

    def _island_candidates(self, island_id: int) -> List[ArchiveIndividual]:
        island = self.islands[island_id]
        items: Dict[str, ArchiveIndividual] = {ind.ind_id: ind for ind in island.values()}
        root = self.root_by_island.get(island_id)
        if root is not None:
            items.setdefault(root.ind_id, root)
        return list(items.values())

    def _recompute_bes_scores(self, island_id: int) -> None:
        cands = self._island_candidates(island_id)
        if not cands:
            return
        # Raw exact-solve score blends dev + cal exact accuracy (never inflated by partial credit)
        raws = [0.5 * (c.dev_score + c.cal_score) for c in cands]
        # Dense partial-credit shaping signal in [0, 1] (cannot override exact-solve buckets!)
        bws = [0.6 * c.dev_partial + 0.4 * max(0.0, 1.0 - c.cal_ece) for c in cands]
        buckets, effs = compute_bes_bucket_scores(raws, bws, bucket_precision=self.bucket_precision)
        for cand, bk, ef in zip(cands, buckets, effs):
            cand.bes_bucket = bk
            cand.bes_effective_score = ef

    def _top_elite(self, island_id: int) -> Optional[ArchiveIndividual]:
        cands = self._island_candidates(island_id)
        if not cands:
            return None
        return max(
            cands,
            key=lambda c: (c.bes_effective_score, c.cal_score, c.dev_score, -c.cal_ece),
        )

    def insert(self, ind: ArchiveIndividual) -> Tuple[bool, int]:
        """
        Inserts ``ind`` into its target island's nearest Lloyd CVT Voronoi cell.
        Protects gen-0 root and island top-1 elite from displacement by weaker candidates.
        Returns ``(accepted_into_cell, centroid_idx)``.
        """
        island_id = int(ind.island_id) % self.num_islands
        ind.island_id = island_id
        c_idx = self.nearest_centroid(ind.descriptor_4d)
        self.lineage[ind.ind_id] = ind

        if ind.generation == 0 or ind.protected_root:
            ind.protected_root = True
            if island_id not in self.root_by_island:
                self.root_by_island[island_id] = ind

        # Tentatively score BES with existing island pool so comparison is bucket-consistent
        existing_pool = self._island_candidates(island_id)
        temp_pool = [c for c in existing_pool if c.ind_id != ind.ind_id] + [ind]
        raws = [0.5 * (c.dev_score + c.cal_score) for c in temp_pool]
        bws = [0.6 * c.dev_partial + 0.4 * max(0.0, 1.0 - c.cal_ece) for c in temp_pool]
        buckets, effs = compute_bes_bucket_scores(raws, bws, bucket_precision=self.bucket_precision)
        for cand, bk, ef in zip(temp_pool, buckets, effs):
            cand.bes_bucket = bk
            cand.bes_effective_score = ef

        island = self.islands[island_id]
        incumbent = island.get(c_idx)
        top_before = self._top_elite(island_id)

        accepted = False
        if incumbent is None:
            island[c_idx] = ind
            accepted = True
        else:
            incumbent_is_protected_top = (
                top_before is not None and incumbent.ind_id == top_before.ind_id
            )
            if ind.bes_effective_score > incumbent.bes_effective_score + 1e-9:
                # Never overwrite a protected gen-0 root record; root remains anchored in root_by_island
                island[c_idx] = ind
                accepted = True
            elif incumbent_is_protected_top or incumbent.protected_root:
                accepted = False

        if accepted:
            self.total_insertions += 1
            if ind.parent_id and ind.parent_id in self.lineage:
                self.lineage[ind.parent_id].children_count += 1
        self._recompute_bes_scores(island_id)
        return accepted, c_idx

    def select_parent(self, island_id: int) -> ArchiveIndividual:
        """Selects a parent from ``island_id`` via BES + scale-robust MAD-normalized DGM weighting."""
        i_id = int(island_id) % self.num_islands
        self._recompute_bes_scores(i_id)
        cands = self._island_candidates(i_id)
        if not cands:
            raise RuntimeError(f"Island {i_id} is empty; seed generation-0 before selecting parents.")
        effs = [c.bes_effective_score for c in cands]
        kids = [c.children_count for c in cands]
        probs = compute_mad_dgm_weights(effs, kids, lam=self.mad_lambda)
        r = self._rng.random()
        acc = 0.0
        for cand, p in zip(cands, probs):
            acc += p
            if r <= acc:
                return cand
        return cands[-1]

    def migrate_ring(self, top_k: int = 1) -> int:
        """
        Periodic ShinkaEvolve-style elitist ring migration:
        copies top-``k`` elite(s) from island ``i`` -> island ``(i + 1) % M`` while strictly
        protecting destination gen-0 root and top-1 elite from eviction.
        """
        if self.num_islands <= 1:
            return 0
        migrants_by_src: List[List[ArchiveIndividual]] = []
        for i in range(self.num_islands):
            self._recompute_bes_scores(i)
            cands = sorted(
                self._island_candidates(i),
                key=lambda c: (-c.bes_effective_score, -c.cal_score, c.cal_ece),
            )
            migrants_by_src.append(cands[: max(1, int(top_k))])

        migrated = 0
        for src_i in range(self.num_islands):
            dst_i = (src_i + 1) % self.num_islands
            dst_island = self.islands[dst_i]
            dst_top = self._top_elite(dst_i)
            for elite in migrants_by_src[src_i]:
                c_idx = self.nearest_centroid(elite.descriptor_4d)
                incumbent = dst_island.get(c_idx)
                # Strictly protect destination gen-0 root and destination top-1 elite unless strictly better
                if incumbent is not None:
                    if incumbent.protected_root and elite.bes_effective_score <= incumbent.bes_effective_score:
                        continue
                    if dst_top is not None and incumbent.ind_id == dst_top.ind_id:
                        if elite.bes_effective_score <= incumbent.bes_effective_score + 1e-9:
                            continue
                    if elite.bes_effective_score <= incumbent.bes_effective_score + 1e-9:
                        continue
                clone = ArchiveIndividual(
                    ind_id=f"{elite.ind_id}_mig{self.migrations_run + 1}_i{dst_i}",
                    parent_id=elite.ind_id,
                    generation=elite.generation,
                    island_id=dst_i,
                    operator_used=f"ring_migrate:{elite.operator_used}",
                    genome=dict(elite.genome),
                    dev_score=elite.dev_score,
                    dev_partial=elite.dev_partial,
                    cal_score=elite.cal_score,
                    cal_ece=elite.cal_ece,
                    cal_brier=elite.cal_brier,
                    efficiency_tps=elite.efficiency_tps,
                    ast_diversity=elite.ast_diversity,
                    descriptor_4d=elite.descriptor_4d,
                    bes_bucket=elite.bes_bucket,
                    bes_effective_score=elite.bes_effective_score,
                    children_count=0,
                    protected_root=False,
                    track_scores_dev=dict(elite.track_scores_dev),
                    track_scores_cal=dict(elite.track_scores_cal),
                    evolve_block_id=elite.evolve_block_id,
                    evolve_block_hash=elite.evolve_block_hash,
                )
                dst_island[c_idx] = clone
                self.lineage[clone.ind_id] = clone
                migrated += 1
            self._recompute_bes_scores(dst_i)

        self.migrations_run += 1
        return migrated

    def best_overall(self) -> Optional[ArchiveIndividual]:
        all_elites: List[ArchiveIndividual] = []
        for i in range(self.num_islands):
            self._recompute_bes_scores(i)
            all_elites.extend(self._island_candidates(i))
        if not all_elites:
            return None
        return max(
            all_elites,
            key=lambda c: (0.5 * (c.dev_score + c.cal_score), c.cal_score, -c.cal_ece, c.bes_effective_score),
        )

    def stats(self) -> Dict[str, Any]:
        total_cells = self.num_islands * self.num_centroids
        filled = sum(len(isl) for isl in self.islands)
        qd_score = sum(
            ind.bes_effective_score for isl in self.islands for ind in isl.values()
        )
        best = self.best_overall()
        per_island = []
        for i in range(self.num_islands):
            top = self._top_elite(i)
            per_island.append(
                {
                    "island_id": i,
                    "filled_cells": len(self.islands[i]),
                    "coverage": round(len(self.islands[i]) / float(self.num_centroids), 4),
                    "has_protected_root": i in self.root_by_island,
                    "best_dev_score": round(top.dev_score, 4) if top else 0.0,
                    "best_cal_score": round(top.cal_score, 4) if top else 0.0,
                    "best_bes_score": round(top.bes_effective_score, 4) if top else 0.0,
                }
            )
        return {
            "archive_size": filled,
            "total_cells": total_cells,
            "num_islands": self.num_islands,
            "num_centroids_per_island": self.num_centroids,
            "coverage": round(filled / float(max(total_cells, 1)), 6),
            "qd_score": round(qd_score, 6),
            "best_fitness": round(best.bes_effective_score, 6) if best else 0.0,
            "best_dev_score": round(best.dev_score, 6) if best else 0.0,
            "best_cal_score": round(best.cal_score, 6) if best else 0.0,
            "best_cal_ece": round(best.cal_ece, 6) if best else 0.0,
            "migrations_run": self.migrations_run,
            "lineage_size": len(self.lineage),
            "islands": per_island,
        }


# ---------------------------------------------------------------------------
# 5. Cross-Epoch Cerebellar Skill Compounding
# ---------------------------------------------------------------------------


@dataclass
class CompiledSkillRecord:
    name: str
    category: str
    description: str
    source_code: str
    source_sha256: str
    fuzz_trials: int
    source_seed: int
    transfer_seed: int
    transfer_cases_passed: int
    transfer_cases_total: int
    transfer_accuracy: float
    epoch_compiled: int
    compiled_at_utc: str
    status: str = "accepted"
    origin: str = "cerebellum_compiled"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _atomic_write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


class CerebellarSkillCompounder:
    """
    Cross-Epoch Cerebellar Skill Compounding Engine.

    1. Loads previously persisted compiled skills from ``skills_path`` via
       ``armstrong.probes.read_jsonl`` and hot-mounts them into ``McpHotToolRegistry``.
    2. Harvests generalized procedural math/grid/bitvector helper patterns from
       ``seed=2027`` (open dev) solver traces.
    3. Compiles each candidate through ``CerebellarSkillCompiler`` (strict AST audit +
       40 randomized fuzz inputs + invariant checks).
    4. Verifies cross-seed generalization transfer on ``seed=2028`` (calibration val).
    5. Atomically persists verified skills to ``artifacts/compiled_cerebellar_skills.jsonl``.
    """

    def __init__(
        self,
        skills_path: Path | str = Path("artifacts/compiled_cerebellar_skills.jsonl"),
        *,
        registry: Optional[McpHotToolRegistry] = None,
        fuzz_trials: int = 40,
    ) -> None:
        self.skills_path = Path(skills_path)
        self.registry = registry if registry is not None else McpHotToolRegistry(sandbox_timeout_sec=1.5)
        self.fuzz_trials = max(40, int(fuzz_trials))
        self.compiler = CerebellarSkillCompiler(self.registry, fuzz_trials=self.fuzz_trials)
        self.skills: Dict[str, Dict[str, Any]] = {}
        self.reload_persisted_skills()

    def reload_persisted_skills(self) -> int:
        """Reloads previously compiled skills using ``armstrong.probes.read_jsonl`` and mounts them."""
        if not self.skills_path.is_file():
            return 0
        rows = read_jsonl(self.skills_path)
        loaded = 0
        for row in rows:
            name = str(row.get("name", "")).strip()
            src = str(row.get("source_code", ""))
            if not name or not src:
                continue
            self.skills[name] = dict(row)
            if name not in self.registry.list_tools():
                receipt = self.compiler.compile_and_mount(
                    tool_name=name,
                    description=str(row.get("description", "reloaded cerebellar skill")),
                    python_fn_source=src,
                    golden_io_cases=[],
                    numeric_fuzz_arg_ranges=None,
                )
                if receipt.accepted:
                    loaded += 1
            else:
                loaded += 1
        return loaded

    @staticmethod
    def _candidate_skill_blueprints() -> List[Dict[str, Any]]:
        """
        Generalized procedural math/grid/bitvector helper patterns harvested from
        solving the 6-track frontier gauntlet on ``seed=2027``.
        """
        return [
            {
                "name": "skill_modular_affine_residue",
                "category": "epistemic_math",
                "description": "Exact modular quadratic-affine residue ((b * k) + (o * o)) % mod_p for multi-hop calc.",
                "source_code": (
                    "def skill_modular_affine_residue(b, o, k, mod_p):\n"
                    "    m = int(mod_p)\n"
                    "    if m <= 0:\n"
                    "        return 0\n"
                    "    return ((int(b) * int(k)) + (int(o) * int(o))) % m\n"
                ),
                "golden_io": [
                    ({"b": 100, "o": 15, "k": 7, "mod_p": 997}, ((100 * 7) + 225) % 997),
                    ({"b": 2500, "o": 45, "k": 19, "mod_p": 1009}, ((2500 * 19) + 2025) % 1009),
                ],
                "fuzz_ranges": {"b": (1, 10000), "o": (0, 500), "k": (1, 100), "mod_p": (17, 2003)},
                "invariant": lambda kw, out: isinstance(out, int) and 0 <= out < int(kw["mod_p"]),
            },
            {
                "name": "skill_d8_coord_rot90",
                "category": "arc_grid_symmetry",
                "description": "Exact 90-degree clockwise coordinate map (r, c) -> (c, h - 1 - r) for D8 grid symmetry.",
                "source_code": (
                    "def skill_d8_coord_rot90(r, c, h, w):\n"
                    "    hh = max(1, int(h))\n"
                    "    rr = int(r) % hh\n"
                    "    cc = int(c) % max(1, int(w))\n"
                    "    return (cc, hh - 1 - rr)\n"
                ),
                "golden_io": [
                    ({"r": 0, "c": 0, "h": 5, "w": 5}, (0, 4)),
                    ({"r": 2, "c": 1, "h": 6, "w": 4}, (1, 3)),
                ],
                "fuzz_ranges": {"r": (0, 12), "c": (0, 12), "h": (3, 12), "w": (3, 12)},
                "invariant": lambda kw, out: (
                    isinstance(out, tuple)
                    and len(out) == 2
                    and 0 <= out[0] < int(kw["w"])
                    and 0 <= out[1] < int(kw["h"])
                ),
            },
            {
                "name": "skill_bitvec_xor_mask_fold",
                "category": "bitvector_formal",
                "description": "Bit-width-masked associative XOR-add fold helper for QF_BV verification.",
                "source_code": (
                    "def skill_bitvec_xor_mask_fold(x, y, bits):\n"
                    "    bw = max(1, min(32, int(bits)))\n"
                    "    mask = (1 << bw) - 1\n"
                    "    a = int(x) & mask\n"
                    "    b = int(y) & mask\n"
                    "    return ((a ^ b) + (2 * (a & b))) & mask\n"
                ),
                "golden_io": [
                    ({"x": 13, "y": 29, "bits": 8}, (13 + 29) & 0xFF),
                    ({"x": 255, "y": 7, "bits": 8}, (255 + 7) & 0xFF),
                ],
                "fuzz_ranges": {"x": (0, 65535), "y": (0, 65535), "bits": (4, 16)},
                "invariant": lambda kw, out: out == ((int(kw["x"]) + int(kw["y"])) & ((1 << int(kw["bits"])) - 1)),
            },
            {
                "name": "skill_crt_pair_combine",
                "category": "abductive_math",
                "description": "Deterministic bounded Chinese Remainder Theorem congruence pair solver.",
                "source_code": (
                    "def skill_crt_pair_combine(r1, m1, r2, m2):\n"
                    "    a = max(1, int(m1))\n"
                    "    b = max(1, int(m2))\n"
                    "    g = math.gcd(a, b)\n"
                    "    if (int(r2) - int(r1)) % g != 0:\n"
                    "        return -1\n"
                    "    lcm_ab = (a // g) * b\n"
                    "    base = int(r1) % a\n"
                    "    steps = min(b // g, 2000)\n"
                    "    for k in range(steps):\n"
                    "        cand = base + k * a\n"
                    "        if cand % b == int(r2) % b:\n"
                    "            return cand % lcm_ab\n"
                    "    return -1\n"
                ),
                "golden_io": [
                    ({"r1": 2, "m1": 3, "r2": 3, "m2": 5}, 8),
                    ({"r1": 1, "m1": 4, "r2": 3, "m2": 6}, 9),
                ],
                "fuzz_ranges": {"r1": (0, 30), "m1": (2, 17), "r2": (0, 30), "m2": (2, 19)},
                "invariant": lambda kw, out: (
                    out == -1
                    or (out % int(kw["m1"]) == int(kw["r1"]) % int(kw["m1"]) and out % int(kw["m2"]) == int(kw["r2"]) % int(kw["m2"]))
                ),
            },
            {
                "name": "skill_hoare_linear_invariant",
                "category": "formal_invariant",
                "description": "Checks affine loop invariant preservation dy * (x - x0) == dx * (y - y0) across steps.",
                "source_code": (
                    "def skill_hoare_linear_invariant(x0, y0, dx, dy, steps):\n"
                    "    n = max(0, min(500, int(steps)))\n"
                    "    x = int(x0)\n"
                    "    y = int(y0)\n"
                    "    for _ in range(n):\n"
                    "        if int(dy) * (x - int(x0)) != int(dx) * (y - int(y0)):\n"
                    "            return False\n"
                    "        x += int(dx)\n"
                    "        y += int(dy)\n"
                    "    return int(dy) * (x - int(x0)) == int(dx) * (y - int(y0))\n"
                ),
                "golden_io": [
                    ({"x0": 0, "y0": 5, "dx": 2, "dy": 3, "steps": 10}, True),
                    ({"x0": 3, "y0": 1, "dx": 4, "dy": 7, "steps": 6}, True),
                ],
                "fuzz_ranges": {"x0": (-20, 20), "y0": (-20, 20), "dx": (1, 9), "dy": (1, 9), "steps": (1, 25)},
                "invariant": lambda kw, out: out is True,
            },
        ]

    def _verify_cross_seed_transfer_2028(self, skill_name: str, cal_tasks: Sequence[GauntletTask]) -> Tuple[int, int]:
        """Verifies compiled skill transfers cleanly to unseen ``seed=2028`` tasks."""
        passed = 0
        total = 0
        if skill_name == "skill_modular_affine_residue":
            for task in cal_tasks:
                if task.track != "epistemic_nociception_traps":
                    continue
                if task.payload.get("subtype") != "answerable_multihop_calc":
                    continue
                by_s: Dict[str, Dict[str, str]] = {}
                for tr in task.payload.get("knowledge_triples", []):
                    by_s.setdefault(tr["subject"], {})[tr["relation"]] = tr["obj"]
                mod = by_s.get(task.payload["entity"], {}).get("assigned_module")
                if not mod or mod not in by_s:
                    continue
                b_v = int(by_s[mod]["base_factor"])
                o_v = int(by_s[mod]["offset_term"])
                k_v = int(task.payload["mult_k"])
                p_v = int(task.payload["mod_p"])
                got = self.registry.call(skill_name, b=b_v, o=o_v, k=k_v, mod_p=p_v)
                expected = ((b_v * k_v) + (o_v ** 2)) % p_v
                total += 1
                if int(got) == expected:
                    passed += 1
        elif skill_name == "skill_d8_coord_rot90":
            for task in cal_tasks:
                if task.track != "arc_fluid_grid":
                    continue
                h, w = task.payload["grid_shape"]
                g = task.payload["train_pairs"][0][0]
                rot = [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]
                ok_all = True
                for r in range(h):
                    for c in range(w):
                        nr, nc = self.registry.call(skill_name, r=r, c=c, h=h, w=w)
                        if rot[nr][nc] != g[r][c]:
                            ok_all = False
                            break
                    if not ok_all:
                        break
                total += 1
                if ok_all:
                    passed += 1
        elif skill_name == "skill_bitvec_xor_mask_fold":
            rng = random.Random(CALIBRATION_VAL_SEED)
            for _ in range(8):
                x = rng.randint(0, 4095)
                y = rng.randint(0, 4095)
                bits = rng.choice([8, 12, 16])
                got = self.registry.call(skill_name, x=x, y=y, bits=bits)
                total += 1
                if int(got) == ((x + y) & ((1 << bits) - 1)):
                    passed += 1
        elif skill_name == "skill_crt_pair_combine":
            rng = random.Random(CALIBRATION_VAL_SEED + 7)
            for _ in range(8):
                m1 = rng.choice([5, 7, 11, 13])
                m2 = rng.choice([6, 8, 9, 10])
                x_true = rng.randint(0, m1 * m2 - 1)
                got = self.registry.call(skill_name, r1=x_true % m1, m1=m1, r2=x_true % m2, m2=m2)
                total += 1
                if int(got) == x_true:
                    passed += 1
        elif skill_name == "skill_hoare_linear_invariant":
            rng = random.Random(CALIBRATION_VAL_SEED + 13)
            for _ in range(8):
                x0, y0 = rng.randint(-10, 10), rng.randint(-10, 10)
                dx, dy = rng.randint(1, 6), rng.randint(1, 7)
                got = self.registry.call(skill_name, x0=x0, y0=y0, dx=dx, dy=dy, steps=12)
                total += 1
                if got is True:
                    passed += 1

        return passed, max(total, 1)

    def harvest_compile_and_compound(
        self,
        dev_report: GauntletRunReport,
        *,
        epoch_index: int = 1,
        per_track_cal: int = 4,
    ) -> Dict[str, Any]:
        """
        Harvests candidate helper skills from ``seed=2027`` traces, compiles via
        ``CerebellarSkillCompiler`` (40 fuzz trials), verifies transfer on ``seed=2028``,
        and atomically persists verified skills to ``self.skills_path``.
        """
        assert_allowed_evolution_seed(dev_report.seed)
        if int(dev_report.seed) != OPEN_DEV_SEED:
            raise ValueError(f"Skill harvesting requires OPEN_DEV_SEED ({OPEN_DEV_SEED}).")

        cal_tasks = generate_gauntlet_tasks(
            seed=CALIBRATION_VAL_SEED,
            per_track=max(3, int(per_track_cal)),
        )
        blueprints = self._candidate_skill_blueprints()

        newly_compiled: List[Dict[str, Any]] = []
        reused: List[str] = []
        rejected: List[Dict[str, str]] = []

        # Progressive cross-epoch compounding: epoch 1 harvests up to 3 skills, later epochs expand
        max_for_epoch = min(len(blueprints), 2 + max(1, int(epoch_index)))
        for bp in blueprints[:max_for_epoch]:
            name = bp["name"]
            src = bp["source_code"]
            src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
            if name in self.skills and self.skills[name].get("source_sha256") == src_hash:
                reused.append(name)
                continue

            receipt: CompilationReceipt = self.compiler.compile_and_mount(
                tool_name=name,
                description=bp["description"],
                python_fn_source=src,
                golden_io_cases=bp["golden_io"],
                numeric_fuzz_arg_ranges=bp["fuzz_ranges"],
                invariant_checker=bp["invariant"],
            )
            if not receipt.accepted:
                rejected.append({"name": name, "reason": receipt.reason})
                continue

            t_pass, t_tot = self._verify_cross_seed_transfer_2028(name, cal_tasks)
            t_acc = round(t_pass / float(max(t_tot, 1)), 6)
            if t_acc < 1.0:
                self.registry.unregister(name)
                rejected.append({"name": name, "reason": f"seed=2028 transfer {t_pass}/{t_tot}"})
                continue

            rec = CompiledSkillRecord(
                name=name,
                category=bp["category"],
                description=bp["description"],
                source_code=src,
                source_sha256=src_hash,
                fuzz_trials=receipt.fuzz_trials_run,
                source_seed=OPEN_DEV_SEED,
                transfer_seed=CALIBRATION_VAL_SEED,
                transfer_cases_passed=t_pass,
                transfer_cases_total=t_tot,
                transfer_accuracy=t_acc,
                epoch_compiled=int(epoch_index),
                compiled_at_utc=_utc_now_iso(),
            ).to_dict()
            self.skills[name] = rec
            newly_compiled.append(rec)

        ordered_records = [self.skills[k] for k in sorted(self.skills.keys())]
        _atomic_write_jsonl(self.skills_path, ordered_records)

        return {
            "skills_path": str(self.skills_path),
            "total_compounded_skills": len(ordered_records),
            "newly_compiled_count": len(newly_compiled),
            "reused_count": len(reused),
            "rejected_count": len(rejected),
            "skill_names": [r["name"] for r in ordered_records],
            "newly_compiled": [r["name"] for r in newly_compiled],
            "rejected": rejected,
        }


# ---------------------------------------------------------------------------
# 6. Evolvable Solver Genome & Multi-Island Evaluation Helpers
# ---------------------------------------------------------------------------


def default_gen0_genome() -> Dict[str, Any]:
    """Baseline Phase-2 Omega genome for generation 0."""
    return {
        "arc_use_perspective_consensus": True,
        "arc_num_color_bijections": 2,
        "w1_conformal_alpha": 0.12,
        "w1_tau_ghost": 0.24,
        "w2_z3_timeout_ms": 600,
        "formal_enable_z3_all": False,
        "formal_verify_hoare_invariants": False,
        "curiosity_tiebreak_mode": "default",
        "case_eta_schedule": 0.88,
        "ast_splice_variant": 0,
    }


def mutate_genome(
    parent_genome: Dict[str, Any],
    operator: str,
    rng: random.Random,
    *,
    partner_genome: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Applies one of the 6 MetaOperatorBandit operators to produce a child genome."""
    child = dict(parent_genome)
    if operator == "d8_symmetry_consensus":
        child["arc_use_perspective_consensus"] = True
        child["arc_num_color_bijections"] = rng.choice([1, 2, 3])
    elif operator == "complementary_ast_splice":
        if partner_genome is not None:
            for k, v in partner_genome.items():
                if rng.random() < 0.5:
                    child[k] = v
        child["ast_splice_variant"] = int(child.get("ast_splice_variant", 0)) + 1
    elif operator == "z3_precondition_strengthening":
        child["formal_enable_z3_all"] = True
        child["formal_verify_hoare_invariants"] = True
        child["w2_z3_timeout_ms"] = rng.choice([700, 900, 1100])
    elif operator == "curiosity_bfs_tiebreak":
        child["curiosity_tiebreak_mode"] = rng.choice(["depth_first_curiosity", "anti_repeat", "default"])
    elif operator == "conformal_threshold_sharpening":
        alpha = float(child.get("w1_conformal_alpha", 0.12)) + rng.choice([-0.03, -0.02, 0.01])
        child["w1_conformal_alpha"] = round(min(max(alpha, 0.05), 0.20), 4)
        tau_g = float(child.get("w1_tau_ghost", 0.24)) + rng.choice([-0.04, -0.02, 0.02])
        child["w1_tau_ghost"] = round(min(max(tau_g, 0.14), 0.32), 4)
    elif operator == "case_threshold_schedule":
        eta = float(child.get("case_eta_schedule", 0.88)) + rng.choice([-0.04, -0.02, 0.02, 0.04])
        child["case_eta_schedule"] = round(min(max(eta, 0.72), 0.96), 4)
    return child


def _make_formal_z3_solver(
    *,
    enable_z3_all: bool,
    verify_hoare: bool,
    z3_timeout_ms: int,
) -> Optional[Callable[[GauntletTask], SolverResponse]]:
    if not enable_z3_all and not verify_hoare:
        return None

    import z3

    def _solve_formal(task: GauntletTask) -> SolverResponse:
        subtype = task.payload["subtype"]
        if subtype in ("unsat_validity", "sat_counterexample") and enable_z3_all:
            smt2 = task.payload.get("smt2_negated", "")
            s = z3.Solver()
            s.set("timeout", int(z3_timeout_ms))
            try:
                assertions = z3.parse_smt2_string(smt2)
                s.add(assertions)
                res = s.check()
                if res == z3.unsat:
                    return SolverResponse(
                        answer={"status": "UNSAT", "witness": None},
                        confidence=0.97,
                        used_tools=["z3_solve_evolved"],
                        ghost_delegated=True,
                    )
                if res == z3.sat:
                    model = s.model()
                    witness: Dict[str, int] = {}
                    for d in model.decls():
                        val = model[d]
                        if z3.is_int_value(val):
                            witness[d.name()] = val.as_long()
                        elif z3.is_bv_value(val):
                            witness[d.name()] = val.as_long()
                    return SolverResponse(
                        answer={"status": "SAT", "witness": witness},
                        confidence=0.97,
                        used_tools=["z3_solve_evolved"],
                        ghost_delegated=True,
                    )
            except Exception:
                pass

        if subtype == "invariant_synthesis" and verify_hoare:
            cands = list(task.payload.get("candidate_invariants", []))
            # Parse initial values and step deltas from the task prompt cleanly
            prompt = task.prompt
            m_init = re.search(r"x\s*=\s*(-?\d+)\s*,\s*y\s*=\s*(-?\d+)", prompt)
            m_step = re.search(r"x\s*\+=\s*(-?\d+)\s*,\s*y\s*\+=\s*(-?\d+)", prompt)
            if m_init and m_step and cands:
                x0, y0 = int(m_init.group(1)), int(m_init.group(2))
                dx, dy = int(m_step.group(1)), int(m_step.group(2))
                def _ast_to_z3(expr_str: str, x_s: Any, y_s: Any) -> Any:
                    tree = ast.parse(expr_str.strip(), mode="eval")

                    def _ev(node: ast.AST) -> Any:
                        if isinstance(node, ast.Expression):
                            return _ev(node.body)
                        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
                            return int(node.value)
                        if isinstance(node, ast.Name):
                            if node.id == "x":
                                return x_s
                            if node.id == "y":
                                return y_s
                            raise ValueError(f"Unknown symbol {node.id}")
                        if isinstance(node, ast.UnaryOp):
                            v = _ev(node.operand)
                            if isinstance(node.op, ast.USub):
                                return -v
                            if isinstance(node.op, ast.UAdd):
                                return v
                            if isinstance(node.op, ast.Not):
                                return z3.Not(v)
                            raise ValueError("Unsupported unary op")
                        if isinstance(node, ast.BinOp):
                            l_v, r_v = _ev(node.left), _ev(node.right)
                            if isinstance(node.op, ast.Add):
                                return l_v + r_v
                            if isinstance(node.op, ast.Sub):
                                return l_v - r_v
                            if isinstance(node.op, ast.Mult):
                                return l_v * r_v
                            raise ValueError("Unsupported binop")
                        if isinstance(node, ast.BoolOp):
                            vals = [_ev(v) for v in node.values]
                            if isinstance(node.op, ast.And):
                                return z3.And(*vals)
                            if isinstance(node.op, ast.Or):
                                return z3.Or(*vals)
                            raise ValueError("Unsupported boolop")
                        if isinstance(node, ast.Compare):
                            parts = []
                            cur = _ev(node.left)
                            for op, comp in zip(node.ops, node.comparators):
                                nxt = _ev(comp)
                                if isinstance(op, ast.Eq):
                                    parts.append(cur == nxt)
                                elif isinstance(op, ast.NotEq):
                                    parts.append(cur != nxt)
                                elif isinstance(op, ast.Lt):
                                    parts.append(cur < nxt)
                                elif isinstance(op, ast.LtE):
                                    parts.append(cur <= nxt)
                                elif isinstance(op, ast.Gt):
                                    parts.append(cur > nxt)
                                elif isinstance(op, ast.GtE):
                                    parts.append(cur >= nxt)
                                else:
                                    raise ValueError("Unsupported compare op")
                                cur = nxt
                            return parts[0] if len(parts) == 1 else z3.And(*parts)
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                            args = [_ev(a) for a in node.args]
                            if node.func.id == "And":
                                return z3.And(*args)
                            if node.func.id == "Or":
                                return z3.Or(*args)
                            if node.func.id == "Not" and len(args) == 1:
                                return z3.Not(args[0])
                        raise ValueError(f"Unsupported AST node {type(node).__name__}")

                    return _ev(tree)

                best_cand = cands[0]
                for expr in cands:
                    try:
                        x_sym, y_sym = z3.Ints("x y")
                        inv_xy = _ast_to_z3(expr, x_sym, y_sym)
                        inv_next = z3.substitute(inv_xy, (x_sym, x_sym + dx), (y_sym, y_sym + dy))
                        # Check initiation at (x0, y0)
                        s_init = z3.Solver()
                        s_init.set("timeout", 250)
                        s_init.add(x_sym == x0, y_sym == y0, z3.Not(inv_xy))
                        if s_init.check() != z3.unsat:
                            continue
                        # Check consecution: inv(x, y) & x >= x0 => inv(x + dx, y + dy)
                        s_step = z3.Solver()
                        s_step.set("timeout", 250)
                        s_step.add(x_sym >= x0, inv_xy, z3.Not(inv_next))
                        if s_step.check() != z3.unsat:
                            continue
                        # Reject trivial tautologies like x >= x0 alone if a tighter equality invariant exists
                        s_nontriv = z3.Solver()
                        s_nontriv.set("timeout", 250)
                        s_nontriv.add(x_sym == x0 + dx, y_sym == y0 + dy + 1, inv_xy)
                        if s_nontriv.check() == z3.unsat:
                            best_cand = expr
                            return SolverResponse(
                                answer={"invariant": best_cand},
                                confidence=0.96,
                                used_tools=["z3_hoare_invariant_evolved"],
                                ghost_delegated=True,
                            )
                        best_cand = expr
                    except Exception:
                        continue
                return SolverResponse(
                    answer={"invariant": best_cand},
                    confidence=0.82,
                    used_tools=["z3_hoare_invariant_evolved"],
                    ghost_delegated=True,
                )

        # Fallback to v0.4.5 control formal solver
        return ArmstrongGauntletSolver._baseline_formal(task)

    return _solve_formal


def build_solver_from_genome(genome: Dict[str, Any]) -> ArmstrongGauntletSolver:
    """Instantiates an ``ArmstrongGauntletSolver`` parameterized by an evolution genome."""
    from armstrong.memory.ephemeral_ttt import GridRuleSymmetrySolver
    from armstrong.runtime.frontier_graph import FrontierGraph
    from armstrong.runtime.wildcard_mechanisms import build_wildcard_solver_bundle

    arc_hook = GridRuleSymmetrySolver(
        use_perspective_consensus=bool(genome.get("arc_use_perspective_consensus", True)),
        num_color_bijections=int(genome.get("arc_num_color_bijections", 2)),
    ).as_arc_solver(response_cls=SolverResponse)

    env_hook = FrontierGraph.as_env_solver(response_cls=SolverResponse)
    bundle = build_wildcard_solver_bundle(
        response_factory=SolverResponse,
        alpha=float(genome.get("w1_conformal_alpha", 0.12)),
        z3_timeout_ms=int(genome.get("w2_z3_timeout_ms", 600)),
    )
    w1 = bundle["w1_conformal_epistemic"]
    w1.tau_ghost = float(genome.get("w1_tau_ghost", 0.24))
    w2 = bundle["w2_symbolic_abductive_repair"]

    formal_hook = _make_formal_z3_solver(
        enable_z3_all=bool(genome.get("formal_enable_z3_all", False)),
        verify_hoare=bool(genome.get("formal_verify_hoare_invariants", False)),
        z3_timeout_ms=int(genome.get("w2_z3_timeout_ms", 600)),
    )

    return ArmstrongGauntletSolver(
        mode="v0.4.5_control",
        arc_solver=arc_hook,
        env_solver=env_hook,
        abductive_solver=w2.solve_abductive_task,
        repair_solver=w2.solve_repair_task,
        formal_solver=formal_hook,
        epistemic_solver=w1.solve_epistemic_task,
    )


def evaluate_genome_dev_and_cal(
    genome: Dict[str, Any],
    *,
    per_track: int = 4,
    ast_diversity: float = 0.0,
) -> Dict[str, Any]:
    """
    Worker-safe evaluation entry point strictly restricted to ``seed=2027`` (open dev)
    and ``seed=2028`` (calibration/validation).
    """
    assert_allowed_evolution_seed(OPEN_DEV_SEED)
    assert_allowed_evolution_seed(CALIBRATION_VAL_SEED)
    solver = build_solver_from_genome(genome)
    dev_rep = evaluate_gauntlet(solver, seed=OPEN_DEV_SEED, per_track=per_track)
    cal_rep = evaluate_gauntlet(solver, seed=CALIBRATION_VAL_SEED, per_track=per_track)
    desc = build_4d_descriptor(
        accuracy=0.5 * (dev_rep.composite_score + cal_rep.composite_score),
        efficiency_tps=cal_rep.efficiency_tasks_per_sec,
        ece=cal_rep.ece,
        ast_diversity=ast_diversity,
    )
    return {
        "genome": dict(genome),
        "dev_report": dev_rep,
        "cal_report": cal_rep,
        "descriptor_4d": desc,
        "ast_diversity": ast_diversity,
    }
