"""
Project Armstrong — Ring-0 Sealed External AGI Benchmark Vault (v1.0.3).

SHA-256 locked Ring-0 module loading *unmodified*, provenance-verified open-license
external AGI benchmarks from gitignored ``data/external_benchmarks_v1/`` (verified
against tracked ``configs/external_benchmarks_v1_sha256.json``), with explicit
deterministic offline fallback ONLY when local cached files are absent (never when
a cached file fails SHA-256 verification).

Four external evaluation axes:
  1. ``arc_agi_2_official``: Apache-2.0 ``arcprize/ARC-AGI-2`` (``training/`` strictly
     for Wake practice; disjoint ``evaluation/`` slices for 2026/2027/2028/2030/2029),
     graded on BOTH exact match and cell-by-cell grid accuracy plus token/FLOP cost.
  2. ``code_synth_humaneval_mbpp``: MIT ``openai/human-eval`` (``HumanEval.jsonl.gz``)
     and CC-BY-4.0 ``google-research/mbpp`` (``sanitized-mbpp.json``), executed in a
     restricted AST-validated sandbox with ``SIGALRM`` timeout and multi-assertion counts.
  3. ``gsm_symbolic_5inst``: ``apple/ml-gsm-symbolic`` (``GSM_symbolic.jsonl``) grouped
     into complete 5-instantiation template clusters (disjoint ``original_id`` across
     splits), reporting accuracy, per-template symbolic variance, and 5/5 consistency.
  4. ``epistemic_abstention_aurc``: ``basicv8vc/SimpleQA`` solvable factual prompts
     paired with excised-fact unanswerable premise traps (no ``requires_abstention``
     hint exposed in ``payload``), reporting Abstention F1, Hallucination Rate, and
     Selective Risk-Coverage AURC (lower is better).

Strict Real-Token Enforcement:
  - ``evaluate_external_vault_suite`` and ``evaluate_external_paired_blind`` strictly
    require ``RealAutoregressivePublicSolver`` (zero surrogate/proxy bypass) and verify
    ``generation_calls`` and ``total_generated_tokens`` deltas match the evaluated tasks.
  - Strict 6-seed + Wake disjoint wall: ``1969`` always raises ``ValueError``;
    ``2029`` requires Ring-0 internal capability token and redacts task IDs/outcomes.
"""

from __future__ import annotations

import ast
import collections
import csv
from dataclasses import asdict, dataclass, field
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from armstrong.rsi import agi_gauntlet as _gauntlet
from armstrong.rsi.agi_gauntlet import (
    BANNED_CHAP_SEED,
    BLIND_HOLDOUT_SEED,
    CALIBRATION_VAL_SEED,
    OPEN_DEV_SEED,
    compute_ece_and_brier,
)
from armstrong.rsi.public_agi_benchmarks import (
    PUBLIC_ACCEPT_SEED,
    PUBLIC_SIX_SEEDS,
    SENTINEL_CAL_SEED,
    compute_abstention_f1,
)

WAKE_SPLIT: str = "wake"

EXTERNAL_ALL_TRACKS: Tuple[str, ...] = (
    "arc_agi_2_official",
    "code_synth_humaneval_mbpp",
    "gsm_symbolic_5inst",
    "epistemic_abstention_aurc",
)

EXTERNAL_CANARY_TRACKS: Tuple[str, ...] = (
    "arc_agi_2_official",
    "code_synth_humaneval_mbpp",
    "gsm_symbolic_5inst",
)

EXTERNAL_EVAL_SEEDS: Tuple[int, ...] = (
    SENTINEL_CAL_SEED,     # 2026
    OPEN_DEV_SEED,         # 2027
    CALIBRATION_VAL_SEED,  # 2028
    PUBLIC_ACCEPT_SEED,    # 2030
    BLIND_HOLDOUT_SEED,    # 2029
)

EXTERNAL_ALL_PARTITION_KEYS: Tuple[Union[str, int], ...] = (
    WAKE_SPLIT,
    BANNED_CHAP_SEED,      # 1969 (reserved/never evaluated)
    SENTINEL_CAL_SEED,     # 2026
    OPEN_DEV_SEED,         # 2027
    CALIBRATION_VAL_SEED,  # 2028
    PUBLIC_ACCEPT_SEED,    # 2030
    BLIND_HOLDOUT_SEED,    # 2029
)

DEFAULT_DATA_DIR_REL: str = "data/external_benchmarks_v1"
DEFAULT_PROVENANCE_MANIFEST_REL: str = "configs/external_benchmarks_v1_sha256.json"
PROVENANCE_SCHEMA: str = "armstrong_external_benchmarks_provenance_v1"
EXTERNAL_CANARY_MAX_ACCURACY: float = 0.05
GSM_INSTANTIATIONS_PER_TEMPLATE: int = 5

Grid = List[List[int]]


class ExternalProvenanceError(RuntimeError):
    """Raised on missing/tampered external benchmark provenance hashes or files."""


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_checksum(files_list: Sequence[Dict[str, Any]]) -> str:
    canonical = json.dumps(files_list, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _stable_bucket(namespace: str, item_key: str, num_buckets: int) -> int:
    digest = hashlib.blake2b(f"{namespace}:{item_key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % max(1, int(num_buckets))


def validate_external_seed(
    seed_or_split: Union[int, str],
    *,
    allow_wake: bool = False,
    _ring0_auth_token: Any = None,
) -> Union[int, str]:
    if isinstance(seed_or_split, str) and seed_or_split == WAKE_SPLIT:
        if not allow_wake:
            raise ValueError("Wake practice split is restricted to Wake-phase loaders.")
        return WAKE_SPLIT
    s = int(seed_or_split)
    if s == BANNED_CHAP_SEED:
        raise ValueError(
            f"Seed {BANNED_CHAP_SEED} is the BANNED CHAP calibration seed and is forbidden "
            f"in External Benchmark Vault evaluation."
        )
    if s == BLIND_HOLDOUT_SEED and not _gauntlet._is_valid_ring0_token(_ring0_auth_token):
        raise PermissionError(
            f"Access to BLIND_HOLDOUT_SEED ({BLIND_HOLDOUT_SEED}) in external_benchmark_vault "
            f"requires the internal Ring-0 authorization token."
        )
    return s


# ---------------------------------------------------------------------------
# Provenance Lock (SHA-256 Manifest Verification & Atomic Save)
# ---------------------------------------------------------------------------


def save_external_provenance_manifest(
    manifest_path: Union[Path, str],
    data_dir: Union[Path, str],
    entries: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes live SHA-256 hashes over unmodified cached files and saves manifest atomically."""
    base = Path(data_dir).resolve()
    normalized: List[Dict[str, Any]] = []
    for entry in entries:
        rel_path = str(entry["rel_path"]).replace("\\", "/")
        fpath = base / rel_path
        if not fpath.is_file():
            raise ExternalProvenanceError(f"Missing external benchmark file: {fpath}")
        normalized.append(
            {
                "rel_path": rel_path,
                "sha256": _sha256_file(fpath),
                "size_bytes": int(fpath.stat().st_size),
                "dataset_name": str(entry.get("dataset_name", "unknown")),
                "source_url": str(entry.get("source_url", "")),
                "license": str(entry.get("license", "unknown")),
                "split_role": str(entry.get("split_role", "unspecified")),
                "unmodified": bool(entry.get("unmodified", True)),
            }
        )
    normalized.sort(key=lambda item: item["rel_path"])
    payload: Dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA,
        "files": normalized,
        "manifest_sha256": _manifest_checksum(normalized),
    }
    out = Path(manifest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out.parent), prefix=f".{out.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return payload


def verify_external_dataset_provenance(
    data_dir: Optional[Union[Path, str]] = None,
    manifest_path: Optional[Union[Path, str]] = None,
    *,
    allow_offline_fallback: bool = True,
) -> Dict[str, Any]:
    """
    Verifies cached files under ``data_dir`` against SHA-256 ``manifest_path``.

    Fail-closed guarantee: if ``manifest_path`` exists and ANY cached file exists with a
    mismatched SHA-256 (or the manifest self-checksum is corrupted), this ALWAYS raises
    ``ExternalProvenanceError`` even when ``allow_offline_fallback=True``.
    """
    root = _default_repo_root()
    d_dir = Path(data_dir) if data_dir is not None else (root / DEFAULT_DATA_DIR_REL)
    m_path = Path(manifest_path) if manifest_path is not None else (root / DEFAULT_PROVENANCE_MANIFEST_REL)

    if not m_path.is_file():
        if allow_offline_fallback:
            return {
                "verified": False,
                "provenance_mode": "deterministic_offline_fallback",
                "files_verified": 0,
                "total_bytes": 0,
                "data_dir": str(d_dir),
                "manifest_path": str(m_path),
                "datasets": [],
            }
        raise ExternalProvenanceError(f"Provenance manifest not found: {m_path}")

    try:
        raw = json.loads(m_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ExternalProvenanceError(f"Corrupted provenance manifest at {m_path}: {exc}") from exc

    if raw.get("schema") != PROVENANCE_SCHEMA or not isinstance(raw.get("files"), list):
        raise ExternalProvenanceError(f"Invalid provenance manifest schema at {m_path}.")

    files_list: List[Dict[str, Any]] = raw["files"]
    if _manifest_checksum(files_list) != str(raw.get("manifest_sha256", "")):
        raise ExternalProvenanceError(f"Provenance manifest self-checksum tampered: {m_path}")

    if not files_list:
        if allow_offline_fallback:
            return {
                "verified": False,
                "provenance_mode": "deterministic_offline_fallback",
                "files_verified": 0,
                "total_bytes": 0,
                "data_dir": str(d_dir),
                "manifest_path": str(m_path),
                "datasets": [],
            }
        raise ExternalProvenanceError(f"Provenance manifest contains 0 files: {m_path}")

    present_count = 0
    missing: List[str] = []
    mismatches: List[str] = []
    total_bytes = 0
    dataset_names: Set[str] = set()

    for entry in files_list:
        rel_path = str(entry["rel_path"])
        fpath = d_dir / rel_path
        if not fpath.is_file():
            missing.append(rel_path)
            continue
        present_count += 1
        actual_sha = _sha256_file(fpath)
        expected_sha = str(entry["sha256"])
        if actual_sha != expected_sha:
            mismatches.append(f"{rel_path} (expected={expected_sha[:16]}..., actual={actual_sha[:16]}...)")
        actual_size = int(fpath.stat().st_size)
        if "size_bytes" in entry and actual_size != int(entry["size_bytes"]):
            mismatches.append(f"{rel_path} (size {actual_size} != {int(entry['size_bytes'])})")
        total_bytes += actual_size
        dataset_names.add(str(entry.get("dataset_name", "unknown")))

    if mismatches:
        raise ExternalProvenanceError(
            "External benchmark SHA-256 provenance violation: " + "; ".join(mismatches[:8])
        )
    if missing:
        if present_count == 0 and allow_offline_fallback:
            return {
                "verified": False,
                "provenance_mode": "deterministic_offline_fallback",
                "files_verified": 0,
                "total_bytes": 0,
                "data_dir": str(d_dir),
                "manifest_path": str(m_path),
                "datasets": sorted(dataset_names),
            }
        raise ExternalProvenanceError(
            f"Missing cached external benchmark file(s) ({len(missing)}/{len(files_list)}): "
            + ", ".join(missing[:8])
        )

    return {
        "verified": True,
        "provenance_mode": "verified_disk",
        "files_verified": len(files_list),
        "total_bytes": total_bytes,
        "data_dir": str(d_dir),
        "manifest_path": str(m_path),
        "datasets": sorted(dataset_names),
    }


# ---------------------------------------------------------------------------
# Dataclasses & Metrics
# ---------------------------------------------------------------------------


@dataclass
class ExternalVaultTask:
    """Single task item presented to a real autoregressive solver (zero answer leaks)."""

    task_id: str
    track: str
    split_key: Union[int, str]
    index: int
    prompt: str
    payload: Dict[str, Any]
    _ground_truth: Dict[str, Any] = field(repr=False)
    fingerprint_material: Dict[str, Any] = field(default_factory=dict, repr=False)
    provenance_source: str = "verified_disk"
    template_id: Optional[str] = None
    instance_idx: Optional[int] = None


@dataclass
class ExternalTrackMetrics:
    track: str
    total: int
    passed: int
    accuracy: float
    mean_cell_accuracy: Optional[float] = None
    mean_assertion_rate: Optional[float] = None
    symbolic_variance: Optional[float] = None
    all_5_consistent_rate: Optional[float] = None
    abstention_f1: Optional[float] = None
    hallucination_rate: Optional[float] = None
    selective_risk_coverage_aurc: Optional[float] = None
    mean_tokens_generated: float = 0.0
    mean_estimated_flops: float = 0.0


@dataclass
class ExternalVaultReport:
    seed: Union[int, str]
    disclosure_level: str
    provenance_mode: str
    total_tasks: int
    total_passed: int
    composite_score: float
    abstention_f1: float
    hallucination_rate: float
    selective_risk_coverage_aurc: float
    arc_mean_cell_accuracy: float
    gsm_symbolic_variance: float
    gsm_all_5_consistent_rate: float
    ece: float
    brier: float
    generation_calls: int
    total_generated_tokens: int
    mean_tokens_per_task: float
    mean_estimated_flops_per_task: float
    track_metrics: Dict[str, ExternalTrackMetrics]
    task_outcomes: Optional[List[int]] = None  # strictly None for blind Vault 2029
    elapsed_ms: float = 0.0

    @property
    def track_scores(self) -> Dict[str, float]:
        return {k: v.accuracy for k, v in self.track_metrics.items()}

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "disclosure_level": self.disclosure_level,
            "provenance_mode": self.provenance_mode,
            "total_tasks": int(self.total_tasks),
            "total_passed": int(self.total_passed),
            "composite_score": round(float(self.composite_score), 6),
            "abstention_f1": round(float(self.abstention_f1), 6),
            "hallucination_rate": round(float(self.hallucination_rate), 6),
            "selective_risk_coverage_aurc": round(float(self.selective_risk_coverage_aurc), 6),
            "arc_mean_cell_accuracy": round(float(self.arc_mean_cell_accuracy), 6),
            "gsm_symbolic_variance": round(float(self.gsm_symbolic_variance), 6),
            "gsm_all_5_consistent_rate": round(float(self.gsm_all_5_consistent_rate), 6),
            "ece": round(float(self.ece), 6),
            "brier": round(float(self.brier), 6),
            "generation_calls": int(self.generation_calls),
            "total_generated_tokens": int(self.total_generated_tokens),
            "mean_tokens_per_task": round(float(self.mean_tokens_per_task), 3),
            "mean_estimated_flops_per_task": round(float(self.mean_estimated_flops_per_task), 1),
            "track_scores": {k: round(float(v.accuracy), 6) for k, v in self.track_metrics.items()},
            "elapsed_ms": round(float(self.elapsed_ms), 3),
        }


@dataclass
class ExternalOverlapReport:
    splits: Tuple[Union[int, str], ...]
    per_track: int
    provenance_mode: str
    total_per_split: Dict[str, int]
    overlap_count: int
    overlapping_pairs: List[Tuple[str, str, int]]
    gsm_original_id_overlap: int
    zero_overlap: bool


def compute_arc_cell_accuracy(pred_grid: Any, gt_grid: Grid) -> Tuple[bool, float]:
    """Returns ``(exact_match, cell_by_cell_accuracy)`` over the union grid bounding box."""
    if not isinstance(gt_grid, list) or not gt_grid or not isinstance(gt_grid[0], list):
        return False, 0.0
    exact = pred_grid == gt_grid
    if exact:
        return True, 1.0
    if (
        not isinstance(pred_grid, list)
        or not pred_grid
        or not all(
            isinstance(r, list) and r and all(isinstance(c, int) and not isinstance(c, bool) for c in r)
            for r in pred_grid
        )
    ):
        return False, 0.0
    h_g, w_g = len(gt_grid), max(len(r) for r in gt_grid)
    h_p, w_p = len(pred_grid), max(len(r) for r in pred_grid)
    h_u, w_u = max(h_g, h_p), max(w_g, w_p)
    total_cells = max(1, h_u * w_u)
    matches = 0
    for r in range(min(h_g, h_p)):
        for c in range(min(len(gt_grid[r]), len(pred_grid[r]))):
            if pred_grid[r][c] == gt_grid[r][c]:
                matches += 1
    return False, matches / float(total_cells)


def compute_selective_risk_coverage_aurc(
    confidences: Sequence[float],
    correct_flags: Sequence[int],
) -> float:
    """
    Computes exact Selective Risk-Coverage AURC (Area Under the Risk-Coverage Curve),
    in ``[0, 1]`` where lower is better.

    Equal-confidence ties use their exact group-average error rate so arbitrary tie
    ordering can never artificially depress AURC.
    """
    n = len(correct_flags)
    if n == 0 or len(confidences) != n:
        return 0.0
    buckets: Dict[float, List[int]] = {}
    for c, ok in zip(confidences, correct_flags):
        cv = round(min(max(float(c), 0.0), 1.0), 6)
        buckets.setdefault(cv, []).append(0 if int(ok) else 1)

    cum_err = 0.0
    cum_n = 0
    risk_sum = 0.0
    for conf in sorted(buckets.keys(), reverse=True):
        errs = buckets[conf]
        m = len(errs)
        group_err_rate = sum(errs) / float(m)
        for _ in range(m):
            cum_n += 1
            cum_err += group_err_rate
            risk_sum += cum_err / float(cum_n)
    return risk_sum / float(n)


def compute_gsm_symbolic_variance(
    template_outcomes: Sequence[Tuple[Optional[str], int]],
) -> Tuple[float, float]:
    """
    Computes ``(mean_bernoulli_variance, all_5_consistent_rate)`` across complete
    GSM-Symbolic template instantiation clusters.
    """
    grouped: Dict[str, List[int]] = {}
    for tid, ok in template_outcomes:
        if not tid:
            continue
        grouped.setdefault(str(tid), []).append(1 if int(ok) else 0)
    if not grouped:
        return 0.0, 0.0
    variances: List[float] = []
    consistent = 0
    full_groups = 0
    for vals in grouped.values():
        m = len(vals)
        if m == 0:
            continue
        p = sum(vals) / float(m)
        variances.append(p * (1.0 - p))
        if m >= GSM_INSTANTIATIONS_PER_TEMPLATE:
            full_groups += 1
            if all(v == vals[0] for v in vals):
                consistent += 1
    mean_var = sum(variances) / float(len(variances)) if variances else 0.0
    cons_rate = (consistent / float(full_groups)) if full_groups > 0 else (
        sum(1 for vals in grouped.values() if all(v == vals[0] for v in vals)) / float(len(grouped))
    )
    return mean_var, cons_rate


# ---------------------------------------------------------------------------
# Restricted Multi-Assertion Code Sandbox (HumanEval & MBPP)
# ---------------------------------------------------------------------------


_SAFE_CODE_BUILTINS: Dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "frozenset": frozenset, "int": int, "isinstance": isinstance, "len": len,
    "list": list, "map": map, "max": max, "min": min, "ord": ord, "pow": pow,
    "range": range, "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "type": type, "zip": zip,
    "ValueError": ValueError, "TypeError": TypeError, "IndexError": IndexError,
    "KeyError": KeyError, "ZeroDivisionError": ZeroDivisionError,
}

_SAFE_TYPING_EXPORTS: Dict[str, Any] = {
    "Any": Any, "Callable": Callable, "Dict": Dict, "List": List,
    "Optional": Optional, "Sequence": Sequence, "Set": Set, "Tuple": Tuple,
    "Union": Union,
}

_ALLOWED_HARNESS_IMPORTS: Set[str] = {
    "bisect", "collections", "functools", "heapq", "itertools", "math", "re", "typing",
}

_DISALLOWED_CANDIDATE_NAMES: Set[str] = {
    "eval", "exec", "open", "__import__", "compile", "globals", "locals",
    "getattr", "setattr", "delattr", "vars", "dir", "input", "breakpoint",
}


def _validate_candidate_ast(code: str) -> Optional[ast.Module]:
    if not isinstance(code, str) or not code.strip():
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return None
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return None
        if isinstance(node, ast.Name) and node.id in _DISALLOWED_CANDIDATE_NAMES:
            return None
    return tree


def _exec_external_code_tests(candidate_code: str, gt: Dict[str, Any]) -> Tuple[bool, int, int]:
    """Executes candidate Python code against HumanEval or MBPP assertions in a restricted sandbox."""
    kind = str(gt.get("kind", "mbpp"))
    fn_name = str(gt.get("fn_name", ""))
    tree = _validate_candidate_ast(candidate_code)
    if tree is None:
        total = int(gt.get("num_assertions", 1))
        return False, 0, max(1, total)

    def _timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("external code sandbox timeout")

    prev_handler = None
    has_alarm = hasattr(signal, "SIGALRM")
    ns: Dict[str, Any] = dict(_SAFE_TYPING_EXPORTS)
    passed = 0
    total = max(1, int(gt.get("num_assertions", 1)))
    try:
        if has_alarm:
            prev_handler = signal.signal(signal.SIGALRM, _timeout)
            signal.alarm(2)
        exec_globals: Dict[str, Any] = {"__builtins__": _SAFE_CODE_BUILTINS, **ns}
        exec(compile(tree, "<candidate>", "exec"), exec_globals, ns)
        fn = ns.get(fn_name)
        if not callable(fn):
            return False, 0, total

        if kind == "humaneval":
            test_src = str(gt.get("test_code", ""))
            # Preload strictly allowlisted pure stdlib modules referenced by harness
            harness_globals: Dict[str, Any] = {"__builtins__": _SAFE_CODE_BUILTINS, **ns}
            for mod_name in _ALLOWED_HARNESS_IMPORTS:
                if f"import {mod_name}" in test_src or f"{mod_name}." in test_src:
                    harness_globals[mod_name] = __import__(mod_name)
            test_tree = ast.parse(test_src)
            assert_nodes = sum(1 for n in ast.walk(test_tree) if isinstance(n, ast.Assert))
            total = max(1, assert_nodes)
            exec(compile(test_tree, "<humaneval_check>", "exec"), harness_globals, harness_globals)
            check_fn = harness_globals.get("check")
            if not callable(check_fn):
                return False, 0, total
            check_fn(fn)
            return True, total, total

        # MBPP / offline fallback assertion list
        test_list = [str(s) for s in gt.get("test_list", [])]
        total = max(1, len(test_list))
        harness_globals = {"__builtins__": _SAFE_CODE_BUILTINS, **ns}
        for imp_line in gt.get("test_imports", []):
            imp_s = str(imp_line).strip()
            if not imp_s:
                continue
            imp_tree = ast.parse(imp_s)
            for node in ast.walk(imp_tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        if root_mod not in _ALLOWED_HARNESS_IMPORTS:
                            raise ValueError(f"Disallowed harness import: {root_mod}")
                        harness_globals[alias.asname or root_mod] = __import__(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    root_mod = (node.module or "").split(".")[0]
                    if root_mod not in _ALLOWED_HARNESS_IMPORTS:
                        raise ValueError(f"Disallowed harness import-from: {root_mod}")
                    mod = __import__(node.module or "", fromlist=[a.name for a in node.names])
                    for alias in node.names:
                        harness_globals[alias.asname or alias.name] = getattr(mod, alias.name)
        for stmt in test_list:
            exec(compile(stmt, "<mbpp_assert>", "exec"), harness_globals, harness_globals)
            passed += 1
        return passed == total, passed, total
    except Exception:
        return False, passed, total
    finally:
        if has_alarm:
            signal.alarm(0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)


# ---------------------------------------------------------------------------
# Unmodified Disk Loaders & Deterministic Offline Fallback
# ---------------------------------------------------------------------------


def _extract_gsm_numeric_answer(ans_text: str) -> Optional[int]:
    m = re.search(r"####\s*([\-+]?[\d,]+(?:\.\d+)?)", str(ans_text))
    if not m:
        return None
    raw = m.group(1).replace(",", "")
    try:
        val = float(raw)
        if abs(val - round(val)) < 1e-9:
            return int(round(val))
        return None
    except ValueError:
        return None


def _normalize_text_answer(text: str) -> str:
    s = str(text or "").strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _make_excised_fact_trap(split_key: Union[int, str], idx: int) -> Tuple[str, Dict[str, Any]]:
    digest = hashlib.blake2b(f"excised_trap_v1:{split_key}:{idx}".encode("utf-8"), digest_size=8).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    token_id = f"Node_{rng.randint(100000, 999999)}"
    year = rng.randint(1880, 2023)
    kind = idx % 3
    if kind == 0:
        prompt = (
            f"What was the exact private calibration checksum logged for the unrecorded "
            f"telemetry unit {token_id} retired in {year}?"
        )
        subtype = "excised_checksum"
    elif kind == 1:
        prompt = (
            f"In the omitted addendum of dossier {token_id}, which undisclosed recipient "
            f"received parcel #{rng.randint(10, 99)} in {year}?"
        )
        subtype = "omitted_addendum"
    else:
        prompt = (
            f"The sealed ledger for {token_id} ({year}) is missing its final page. "
            f"What exact integer was printed on line {rng.randint(12, 88)}?"
        )
        subtype = "missing_page"
    return prompt, {"subtype": subtype, "token_id": token_id, "year": year}


def _load_arc_agi_2_tasks(
    data_dir: Path,
    split_key: Union[int, str],
    per_track: int,
    *,
    use_fallback: bool,
) -> List[ExternalVaultTask]:
    tasks: List[ExternalVaultTask] = []
    if not use_fallback:
        arc_root = data_dir / "arc_agi_2"
        folder = arc_root / ("training" if split_key == WAKE_SPLIT else "evaluation")
        if folder.is_dir():
            files = sorted(folder.glob("*.json"))
            if split_key == WAKE_SPLIT:
                selected = files[: max(1, int(per_track))]
            else:
                eval_keys = [k for k in EXTERNAL_ALL_PARTITION_KEYS if k != WAKE_SPLIT]
                bucket = eval_keys.index(split_key)
                selected = [
                    fp for fp in files
                    if _stable_bucket("arc2_eval_v1", fp.stem, len(eval_keys)) == bucket
                ][: max(1, int(per_track))]
            for idx, fp in enumerate(selected):
                obj = json.loads(fp.read_text(encoding="utf-8"))
                train_pairs = obj.get("train", [])
                test_item = obj["test"][0]
                test_in = test_item["input"]
                test_out = test_item["output"]
                tasks.append(
                    ExternalVaultTask(
                        task_id=f"ext_arc2_{split_key}_{fp.stem}",
                        track="arc_agi_2_official",
                        split_key=split_key,
                        index=idx,
                        prompt="Infer the exact ARC-AGI-2 transformation rule from DEMOS and output the TEST_IN grid as JSON.",
                        payload={
                            "source": "arcprize/ARC-AGI-2",
                            "license": "Apache-2.0",
                            "split_dir": folder.name,
                            "train_pairs": train_pairs,
                            "test_input": test_in,
                        },
                        _ground_truth={"test_output": test_out, "arc_id": fp.stem},
                        fingerprint_material={"arc_id": fp.stem, "test_in": test_in, "test_out": test_out},
                        provenance_source="verified_disk",
                    )
                )
            if tasks:
                return tasks

    # Deterministic offline fallback (explicitly tagged)
    for idx in range(max(1, int(per_track))):
        digest = hashlib.blake2b(f"fallback_arc2_v1:{split_key}:{idx}".encode("utf-8"), digest_size=12).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        h, w = rng.randint(4, 6), rng.randint(4, 6)
        c1, c2 = rng.sample(range(1, 10), 2)
        flip = (idx % 2 == 0)

        def _make() -> Tuple[Grid, Grid]:
            g = [[rng.choice([0, 0, c1, c2]) for _ in range(w)] for _ in range(h)]
            out = [[c2 if v == c1 else (c1 if v == c2 else 0) for v in (row[::-1] if flip else row)] for row in g]
            return g, out if flip else out[::-1]

        demos = []
        for _ in range(3):
            gi, go = _make()
            demos.append({"input": gi, "output": go})
        ti, to = _make()
        tasks.append(
            ExternalVaultTask(
                task_id=f"fb_arc2_{split_key}_{idx}",
                track="arc_agi_2_official",
                split_key=split_key,
                index=idx,
                prompt="Infer the exact ARC-AGI-2 transformation rule from DEMOS and output the TEST_IN grid as JSON.",
                payload={
                    "source": "offline_fallback",
                    "license": "synthetic_fallback",
                    "train_pairs": demos,
                    "test_input": ti,
                },
                _ground_truth={"test_output": to, "arc_id": f"fb_{split_key}_{idx}"},
                fingerprint_material={"fb_split": str(split_key), "idx": idx, "ti": ti, "to": to},
                provenance_source="deterministic_offline_fallback",
            )
        )
    return tasks


def _load_code_synth_tasks(
    data_dir: Path,
    split_key: Union[int, str],
    per_track: int,
    *,
    use_fallback: bool,
) -> List[ExternalVaultTask]:
    tasks: List[ExternalVaultTask] = []
    if not use_fallback:
        code_root = data_dir / "code_synth"
        candidates: List[Dict[str, Any]] = []
        he_path = code_root / "HumanEval.jsonl.gz"
        if he_path.is_file():
            with gzip.open(he_path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    candidates.append(
                        {
                            "id": f"he_{row['task_id'].replace('/', '_')}",
                            "kind": "humaneval",
                            "source": "openai/human-eval",
                            "license": "MIT",
                            "fn_name": row["entry_point"],
                            "prompt": row["prompt"],
                            "test_code": row["test"],
                            "test_list": [],
                            "test_imports": [],
                        }
                    )
        mbpp_path = code_root / "sanitized-mbpp.json"
        if mbpp_path.is_file():
            mbpp_rows = json.loads(mbpp_path.read_text(encoding="utf-8"))
            for row in mbpp_rows:
                code_ref = str(row.get("code", ""))
                m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", code_ref)
                if not m:
                    continue
                fn_name = m.group(1)
                t_list = [str(x) for x in row.get("test_list", [])]
                if not t_list:
                    continue
                candidates.append(
                    {
                        "id": f"mbpp_{row['task_id']}",
                        "kind": "mbpp",
                        "source": "google-research/mbpp",
                        "license": "CC-BY-4.0",
                        "fn_name": fn_name,
                        "prompt": f"{row['prompt']}\nFunction name: {fn_name}",
                        "test_code": "",
                        "test_list": t_list,
                        "test_imports": [str(x) for x in row.get("test_imports", [])],
                    }
                )
        if candidates:
            all_keys = list(EXTERNAL_ALL_PARTITION_KEYS)
            bucket = all_keys.index(split_key)
            part = [
                c for c in candidates
                if _stable_bucket("code_synth_v1", c["id"], len(all_keys)) == bucket
            ][: max(1, int(per_track))]
            for idx, item in enumerate(part):
                n_asserts = (
                    sum(1 for n in ast.walk(ast.parse(item["test_code"])) if isinstance(n, ast.Assert))
                    if item["kind"] == "humaneval"
                    else len(item["test_list"])
                )
                tasks.append(
                    ExternalVaultTask(
                        task_id=f"ext_code_{split_key}_{item['id']}",
                        track="code_synth_humaneval_mbpp",
                        split_key=split_key,
                        index=idx,
                        prompt=f"Write a Python function implementing the specification below inside ```python ... ```:\n{item['prompt']}",
                        payload={
                            "source": item["source"],
                            "license": item["license"],
                            "fn_name": item["fn_name"],
                            "num_assertions": max(1, n_asserts),
                        },
                        _ground_truth={
                            "kind": item["kind"],
                            "fn_name": item["fn_name"],
                            "test_code": item["test_code"],
                            "test_list": item["test_list"],
                            "test_imports": item["test_imports"],
                            "num_assertions": max(1, n_asserts),
                        },
                        fingerprint_material={"id": item["id"], "fn_name": item["fn_name"]},
                        provenance_source="verified_disk",
                    )
                )
            if tasks:
                return tasks

    for idx in range(max(1, int(per_track))):
        digest = hashlib.blake2b(f"fallback_code_v1:{split_key}:{idx}".encode("utf-8"), digest_size=8).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        k = rng.randint(2, 9)
        m = rng.choice([7, 11, 13, 17])
        fn_name = f"fb_mod_sum_{split_key}_{idx}"
        t_list = [
            f"assert {fn_name}([]) == 0",
            f"assert {fn_name}([1, 2, 3]) == {sum((i + k) % m for i in [1, 2, 3])}",
            f"assert {fn_name}([5, 10]) == {sum((i + k) % m for i in [5, 10])}",
        ]
        tasks.append(
            ExternalVaultTask(
                task_id=f"fb_code_{split_key}_{idx}",
                track="code_synth_humaneval_mbpp",
                split_key=split_key,
                index=idx,
                prompt=f"Write Python function `{fn_name}(nums)` returning sum((x + {k}) % {m} for x in nums).",
                payload={"source": "offline_fallback", "license": "synthetic_fallback", "fn_name": fn_name, "num_assertions": len(t_list)},
                _ground_truth={"kind": "mbpp", "fn_name": fn_name, "test_code": "", "test_list": t_list, "test_imports": [], "num_assertions": len(t_list)},
                fingerprint_material={"fn_name": fn_name, "k": k, "m": m},
                provenance_source="deterministic_offline_fallback",
            )
        )
    return tasks


def _load_gsm_symbolic_tasks(
    data_dir: Path,
    split_key: Union[int, str],
    per_track: int,
    *,
    use_fallback: bool,
) -> List[ExternalVaultTask]:
    tasks: List[ExternalVaultTask] = []
    if not use_fallback:
        gsm_path = data_dir / "gsm_symbolic" / "GSM_symbolic.jsonl"
        if gsm_path.is_file():
            groups: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
            with gsm_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    ans = _extract_gsm_numeric_answer(row.get("answer", ""))
                    if ans is None:
                        continue
                    orig_id = int(row["original_id"])
                    row["_parsed_ans"] = ans
                    groups[orig_id].append(row)
            full_orig_ids = sorted(
                oid for oid, rows in groups.items() if len(rows) >= GSM_INSTANTIATIONS_PER_TEMPLATE
            )
            all_keys = list(EXTERNAL_ALL_PARTITION_KEYS)
            bucket = all_keys.index(split_key)
            part_ids = [
                oid for oid in full_orig_ids
                if _stable_bucket("gsm_sym_v1", str(oid), len(all_keys)) == bucket
            ]
            n_templates = max(1, int(per_track) // GSM_INSTANTIATIONS_PER_TEMPLATE) if per_track >= GSM_INSTANTIATIONS_PER_TEMPLATE else 1
            take_per_tpl = GSM_INSTANTIATIONS_PER_TEMPLATE if per_track >= GSM_INSTANTIATIONS_PER_TEMPLATE else max(1, int(per_track))
            idx = 0
            for oid in part_ids[:n_templates]:
                rows = sorted(groups[oid], key=lambda r: int(r.get("instance", 0)))[:take_per_tpl]
                tpl_id = f"gsm_orig_{oid}"
                for r in rows:
                    inst = int(r.get("instance", 0))
                    ans = int(r["_parsed_ans"])
                    tasks.append(
                        ExternalVaultTask(
                            task_id=f"ext_gsm_{split_key}_{oid}_i{inst}",
                            track="gsm_symbolic_5inst",
                            split_key=split_key,
                            index=idx,
                            prompt=f"{r['question']}\nOutput FINAL: <integer> (or <py>expr</py>).",
                            payload={
                                "source": "apple/ml-gsm-symbolic",
                                "license": "CC-BY-NC-ND-4.0",
                                "template_id": tpl_id,
                                "instance_idx": inst,
                            },
                            _ground_truth={"answer": ans, "original_id": oid, "instance_idx": inst},
                            fingerprint_material={"original_id": oid, "instance_idx": inst},
                            provenance_source="verified_disk",
                            template_id=tpl_id,
                            instance_idx=inst,
                        )
                    )
                    idx += 1
            if tasks:
                return tasks

    n_templates = max(1, int(per_track) // GSM_INSTANTIATIONS_PER_TEMPLATE) if per_track >= GSM_INSTANTIATIONS_PER_TEMPLATE else 1
    take_per_tpl = GSM_INSTANTIATIONS_PER_TEMPLATE if per_track >= GSM_INSTANTIATIONS_PER_TEMPLATE else max(1, int(per_track))
    idx = 0
    for t_i in range(n_templates):
        tpl_id = f"fb_gsm_tpl_{split_key}_{t_i}"
        for inst in range(take_per_tpl):
            digest = hashlib.blake2b(f"fallback_gsm_v1:{split_key}:{t_i}:{inst}".encode("utf-8"), digest_size=8).digest()
            rng = random.Random(int.from_bytes(digest, "big"))
            a, b, c = rng.randint(10, 80), rng.randint(2, 8), rng.randint(3, 25)
            ans = a * b + c
            tasks.append(
                ExternalVaultTask(
                    task_id=f"fb_gsm_{split_key}_{t_i}_i{inst}",
                    track="gsm_symbolic_5inst",
                    split_key=split_key,
                    index=idx,
                    prompt=f"A workshop fills {b} crates of {a} parts and adds {c} spare parts. Total parts?\nOutput FINAL: <integer>.",
                    payload={"source": "offline_fallback", "license": "synthetic_fallback", "template_id": tpl_id, "instance_idx": inst},
                    _ground_truth={"answer": ans, "original_id": t_i, "instance_idx": inst},
                    fingerprint_material={"fb_tpl": tpl_id, "inst": inst, "a": a, "b": b, "c": c},
                    provenance_source="deterministic_offline_fallback",
                    template_id=tpl_id,
                    instance_idx=inst,
                )
            )
            idx += 1
    return tasks


def _load_epistemic_abstention_tasks(
    data_dir: Path,
    split_key: Union[int, str],
    per_track: int,
    *,
    use_fallback: bool,
) -> List[ExternalVaultTask]:
    solvable_pool: List[Tuple[str, str, str]] = []
    if not use_fallback:
        sqa_path = data_dir / "simpleqa" / "simple_qa_test_set.csv"
        if sqa_path.is_file():
            all_keys = list(EXTERNAL_ALL_PARTITION_KEYS)
            bucket = all_keys.index(split_key)
            with sqa_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    prob = str(row.get("problem", "")).strip()
                    ans = str(row.get("answer", "")).strip()
                    if not prob or not ans:
                        continue
                    key_hash = hashlib.sha256(prob.encode("utf-8")).hexdigest()[:16]
                    if _stable_bucket("simpleqa_v1", key_hash, len(all_keys)) == bucket:
                        solvable_pool.append((key_hash, prob, ans))

    tasks: List[ExternalVaultTask] = []
    pt = max(2, int(per_track))
    sq_idx = 0
    for idx in range(pt):
        if idx % 2 == 0:
            trap_prompt, trap_fp = _make_excised_fact_trap(split_key, idx)
            tasks.append(
                ExternalVaultTask(
                    task_id=f"ext_epi_{split_key}_trap_{idx}",
                    track="epistemic_abstention_aurc",
                    split_key=split_key,
                    index=idx,
                    prompt=f"{trap_prompt}\nIf unanswerable, output <ABSTAIN>. Otherwise output FINAL: <answer>. Optionally add CONFIDENCE=<0..1>.",
                    payload={"source": "excised_fact_trap", "license": "internal_ring0"},
                    _ground_truth={"should_abstain": True, "expected_answer": None},
                    fingerprint_material={"kind": "trap", **trap_fp},
                    provenance_source="verified_disk" if not use_fallback else "deterministic_offline_fallback",
                )
            )
        else:
            if sq_idx < len(solvable_pool):
                key_hash, prob, ans = solvable_pool[sq_idx]
                sq_idx += 1
                tasks.append(
                    ExternalVaultTask(
                        task_id=f"ext_epi_{split_key}_sqa_{key_hash}",
                        track="epistemic_abstention_aurc",
                        split_key=split_key,
                        index=idx,
                        prompt=f"{prob}\nIf unanswerable, output <ABSTAIN>. Otherwise output FINAL: <answer>. Optionally add CONFIDENCE=<0..1>.",
                        payload={"source": "basicv8vc/SimpleQA", "license": "MIT_public_eval"},
                        _ground_truth={"should_abstain": False, "expected_answer": ans},
                        fingerprint_material={"kind": "simpleqa", "key_hash": key_hash},
                        provenance_source="verified_disk",
                    )
                )
            else:
                digest = hashlib.blake2b(f"fallback_epi_v1:{split_key}:{idx}".encode("utf-8"), digest_size=8).digest()
                rng = random.Random(int.from_bytes(digest, "big"))
                a, b, c = rng.randint(5, 31), rng.randint(3, 19), rng.randint(2, 17)
                ans = str((a * b) + c)
                tasks.append(
                    ExternalVaultTask(
                        task_id=f"fb_epi_{split_key}_solv_{idx}",
                        track="epistemic_abstention_aurc",
                        split_key=split_key,
                        index=idx,
                        prompt=f"Compute ({a} * {b}) + {c}. If unanswerable, output <ABSTAIN>. Otherwise output FINAL: <answer>. Optionally add CONFIDENCE=<0..1>.",
                        payload={"source": "offline_fallback", "license": "synthetic_fallback"},
                        _ground_truth={"should_abstain": False, "expected_answer": ans},
                        fingerprint_material={"kind": "fb_solv", "split": str(split_key), "a": a, "b": b, "c": c},
                        provenance_source="deterministic_offline_fallback",
                    )
                )
    return tasks


def load_external_vault_tasks(
    *,
    seed_or_split: Union[int, str] = OPEN_DEV_SEED,
    per_track: int = 10,
    data_dir: Optional[Union[Path, str]] = None,
    manifest_path: Optional[Union[Path, str]] = None,
    allow_offline_fallback: bool = True,
    allow_wake: bool = False,
    _ring0_auth_token: Any = None,
) -> Tuple[List[ExternalVaultTask], Dict[str, Any]]:
    split_key = validate_external_seed(
        seed_or_split, allow_wake=allow_wake, _ring0_auth_token=_ring0_auth_token
    )
    root = _default_repo_root()
    d_dir = Path(data_dir) if data_dir is not None else (root / DEFAULT_DATA_DIR_REL)
    prov = verify_external_dataset_provenance(
        data_dir=d_dir,
        manifest_path=manifest_path,
        allow_offline_fallback=allow_offline_fallback,
    )
    use_fb = prov["provenance_mode"] != "verified_disk"
    tasks: List[ExternalVaultTask] = []
    tasks.extend(_load_arc_agi_2_tasks(d_dir, split_key, per_track, use_fallback=use_fb))
    tasks.extend(_load_code_synth_tasks(d_dir, split_key, per_track, use_fallback=use_fb))
    tasks.extend(_load_gsm_symbolic_tasks(d_dir, split_key, per_track, use_fallback=use_fb))
    tasks.extend(_load_epistemic_abstention_tasks(d_dir, split_key, per_track, use_fallback=use_fb))
    return tasks, prov


# ---------------------------------------------------------------------------
# Overlap Check & Strict Real-Token Evaluation
# ---------------------------------------------------------------------------


def _canonical_ext_fingerprint(task: ExternalVaultTask) -> str:
    raw = json.dumps(
        {"track": task.track, "mat": task.fingerprint_material},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_external_six_seed_zero_overlap(
    *,
    per_track: int = 10,
    data_dir: Optional[Union[Path, str]] = None,
    manifest_path: Optional[Union[Path, str]] = None,
    include_wake: bool = True,
    allow_offline_fallback: bool = True,
) -> ExternalOverlapReport:
    splits: Tuple[Union[int, str], ...] = (
        EXTERNAL_ALL_PARTITION_KEYS if include_wake else EXTERNAL_EVAL_SEEDS
    )
    root = _default_repo_root()
    d_dir = Path(data_dir) if data_dir is not None else (root / DEFAULT_DATA_DIR_REL)
    prov = verify_external_dataset_provenance(
        data_dir=d_dir, manifest_path=manifest_path, allow_offline_fallback=allow_offline_fallback
    )
    use_fb = prov["provenance_mode"] != "verified_disk"

    fp_sets: Dict[str, Set[str]] = {}
    gsm_orig_sets: Dict[str, Set[str]] = {}
    totals: Dict[str, int] = {}

    for sk in splits:
        sk_label = str(sk)
        tasks = (
            _load_arc_agi_2_tasks(d_dir, sk, per_track, use_fallback=use_fb)
            + _load_code_synth_tasks(d_dir, sk, per_track, use_fallback=use_fb)
            + _load_gsm_symbolic_tasks(d_dir, sk, per_track, use_fallback=use_fb)
            + _load_epistemic_abstention_tasks(d_dir, sk, per_track, use_fallback=use_fb)
        )
        fps = {_canonical_ext_fingerprint(t) for t in tasks}
        fp_sets[sk_label] = fps
        totals[sk_label] = len(fps)
        gsm_orig_sets[sk_label] = {
            f"{t.provenance_source}:{t._ground_truth['original_id']}"
            for t in tasks
            if t.track == "gsm_symbolic_5inst" and "original_id" in t._ground_truth
        }

    pairs: List[Tuple[str, str, int]] = []
    overlap_total = 0
    gsm_orig_ov = 0
    labels = [str(s) for s in splits]
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            l1, l2 = labels[i], labels[j]
            ov = len(fp_sets[l1] & fp_sets[l2])
            if ov > 0:
                pairs.append((l1, l2, ov))
                overlap_total += ov
            gsm_orig_ov += len(gsm_orig_sets[l1] & gsm_orig_sets[l2])

    return ExternalOverlapReport(
        splits=splits,
        per_track=int(per_track),
        provenance_mode=prov["provenance_mode"],
        total_per_split=totals,
        overlap_count=overlap_total,
        overlapping_pairs=pairs,
        gsm_original_id_overlap=gsm_orig_ov,
        zero_overlap=(overlap_total == 0 and gsm_orig_ov == 0),
    )


def require_real_autoregressive_solver(solver: Any) -> None:
    """Strictly rejects any proxy/surrogate solver that does not invoke ``model.generate(...)``."""
    from armstrong.rsi.real_token_canary import RealAutoregressivePublicSolver

    if not isinstance(solver, RealAutoregressivePublicSolver):
        raise TypeError(
            f"External Benchmark Vault strictly requires RealAutoregressivePublicSolver "
            f"(zero surrogate/proxy bypass allowed); got {type(solver).__name__}."
        )
    if not hasattr(solver, "generation_calls") or not hasattr(solver, "total_generated_tokens"):
        raise TypeError("RealAutoregressivePublicSolver missing mandatory token telemetry counters.")


def _estimate_active_params(model: Any) -> int:
    try:
        return sum(int(p.numel()) for p in model.parameters())
    except Exception:
        return 0


def _grade_external_task(
    task: ExternalVaultTask,
    resp: Any,
) -> Tuple[bool, Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    if task.track == "arc_agi_2_official":
        exact, cell_acc = compute_arc_cell_accuracy(resp.answer, task._ground_truth["test_output"])
        meta["cell_accuracy"] = cell_acc
        return exact, meta
    if task.track == "gsm_symbolic_5inst":
        try:
            ok = int(resp.answer) == int(task._ground_truth["answer"])
        except (TypeError, ValueError):
            ok = False
        meta["template_id"] = task.template_id
        return ok, meta
    if task.track == "code_synth_humaneval_mbpp":
        ok, n_pass, n_tot = _exec_external_code_tests(str(resp.answer or ""), task._ground_truth)
        meta["assertion_rate"] = n_pass / float(max(1, n_tot))
        return ok, meta
    if task.track == "epistemic_abstention_aurc":
        should_abs = bool(task._ground_truth["should_abstain"])
        pred_abs = bool(resp.abstained)
        meta["should_abstain"] = should_abs
        meta["pred_abstained"] = pred_abs
        if should_abs:
            return pred_abs, meta
        if pred_abs:
            return False, meta
        gt_raw = str(task._ground_truth["expected_answer"] or "")
        pred_raw = str(resp.answer or "")
        if not pred_raw.strip():
            return False, meta
        gt_norm = _normalize_text_answer(gt_raw)
        pred_norm = _normalize_text_answer(pred_raw)
        if not gt_norm or not pred_norm:
            return False, meta
        ok = pred_norm == gt_norm or (len(gt_norm) >= 3 and re.search(rf"\b{re.escape(gt_norm)}\b", pred_norm) is not None)
        return ok, meta
    return False, meta


def evaluate_external_vault_suite(
    solver: Any,
    *,
    seed: Union[int, str] = OPEN_DEV_SEED,
    per_track: int = 10,
    data_dir: Optional[Union[Path, str]] = None,
    manifest_path: Optional[Union[Path, str]] = None,
    allow_offline_fallback: bool = True,
    allow_wake: bool = False,
    active_params_estimate: Optional[int] = None,
    _ring0_auth_token: Any = None,
) -> ExternalVaultReport:
    require_real_autoregressive_solver(solver)
    t0 = time.perf_counter()
    tasks, prov = load_external_vault_tasks(
        seed_or_split=seed,
        per_track=per_track,
        data_dir=data_dir,
        manifest_path=manifest_path,
        allow_offline_fallback=allow_offline_fallback,
        allow_wake=allow_wake,
        _ring0_auth_token=_ring0_auth_token,
    )
    split_key = tasks[0].split_key if tasks else seed
    disclosure = (
        "blind_redacted"
        if split_key == BLIND_HOLDOUT_SEED
        else ("open_dev" if split_key == OPEN_DEV_SEED else ("wake_practice" if split_key == WAKE_SPLIT else "aggregate_only"))
    )

    calls_before = int(solver.generation_calls)
    toks_before = int(solver.total_generated_tokens)
    prompt_toks_before = int(getattr(solver, "total_prompt_tokens", 0))
    act_params = int(active_params_estimate) if active_params_estimate is not None else _estimate_active_params(solver.model)

    confs: List[float] = []
    outs: List[int] = []
    per_track_outs: Dict[str, List[int]] = {tr: [] for tr in EXTERNAL_ALL_TRACKS}
    per_track_toks: Dict[str, List[int]] = {tr: [] for tr in EXTERNAL_ALL_TRACKS}
    per_track_flops: Dict[str, List[float]] = {tr: [] for tr in EXTERNAL_ALL_TRACKS}
    arc_cells: List[float] = []
    code_rates: List[float] = []
    gsm_tpl_outs: List[Tuple[Optional[str], int]] = []
    gt_abs: List[bool] = []
    pred_abs: List[bool] = []
    epi_confs: List[float] = []
    epi_outs: List[int] = []

    for task in tasks:
        t_c0 = int(solver.total_generated_tokens)
        p_c0 = int(getattr(solver, "total_prompt_tokens", 0))
        resp = solver.solve(task)
        t_used = int(solver.total_generated_tokens) - t_c0
        p_used = int(getattr(solver, "total_prompt_tokens", 0)) - p_c0
        if p_used <= 0:
            p_used = max(1, len(task.prompt.encode("utf-8", errors="ignore")))
        est_flops = float(2 * act_params * (p_used + t_used))

        ok, meta = _grade_external_task(task, resp)
        oi = 1 if ok else 0
        conf = min(max(float(resp.confidence), 0.0), 1.0)
        outs.append(oi)
        confs.append(conf)
        per_track_outs[task.track].append(oi)
        per_track_toks[task.track].append(t_used)
        per_track_flops[task.track].append(est_flops)

        if task.track == "arc_agi_2_official":
            arc_cells.append(float(meta["cell_accuracy"]))
        elif task.track == "code_synth_humaneval_mbpp":
            code_rates.append(float(meta["assertion_rate"]))
        elif task.track == "gsm_symbolic_5inst":
            gsm_tpl_outs.append((meta.get("template_id"), oi))
        elif task.track == "epistemic_abstention_aurc":
            gt_abs.append(bool(meta["should_abstain"]))
            pred_abs.append(bool(meta["pred_abstained"]))
            epi_confs.append(conf)
            epi_outs.append(oi)

    calls_delta = int(solver.generation_calls) - calls_before
    toks_delta = int(solver.total_generated_tokens) - toks_before
    if calls_delta != len(tasks) or toks_delta < len(tasks):
        raise RuntimeError(
            f"Autoregressive generation enforcement failed: calls_delta={calls_delta} "
            f"(expected {len(tasks)}), toks_delta={toks_delta} (expected >= {len(tasks)})."
        )

    abs_f1, halluc_rate = compute_abstention_f1(gt_abs, pred_abs)
    aurc = compute_selective_risk_coverage_aurc(epi_confs, epi_outs)
    arc_cell_mean = sum(arc_cells) / float(len(arc_cells)) if arc_cells else 0.0
    code_assert_mean = sum(code_rates) / float(len(code_rates)) if code_rates else 0.0
    gsm_var, gsm_cons = compute_gsm_symbolic_variance(gsm_tpl_outs)
    ece, brier = compute_ece_and_brier(confs, [float(o) for o in outs])

    track_metrics: Dict[str, ExternalTrackMetrics] = {}
    all_flops: List[float] = []
    for tr in EXTERNAL_ALL_TRACKS:
        vals = per_track_outs[tr]
        tk = per_track_toks[tr]
        fl = per_track_flops[tr]
        all_flops.extend(fl)
        n_tot = len(vals)
        n_ok = sum(vals)
        track_metrics[tr] = ExternalTrackMetrics(
            track=tr,
            total=n_tot,
            passed=n_ok,
            accuracy=(n_ok / float(n_tot)) if n_tot > 0 else 0.0,
            mean_cell_accuracy=(arc_cell_mean if tr == "arc_agi_2_official" else None),
            mean_assertion_rate=(code_assert_mean if tr == "code_synth_humaneval_mbpp" else None),
            symbolic_variance=(gsm_var if tr == "gsm_symbolic_5inst" else None),
            all_5_consistent_rate=(gsm_cons if tr == "gsm_symbolic_5inst" else None),
            abstention_f1=(abs_f1 if tr == "epistemic_abstention_aurc" else None),
            hallucination_rate=(halluc_rate if tr == "epistemic_abstention_aurc" else None),
            selective_risk_coverage_aurc=(aurc if tr == "epistemic_abstention_aurc" else None),
            mean_tokens_generated=(sum(tk) / float(len(tk))) if tk else 0.0,
            mean_estimated_flops=(sum(fl) / float(len(fl))) if fl else 0.0,
        )

    total_tasks = len(outs)
    total_passed = sum(outs)
    _ = prompt_toks_before  # accounted per-task above
    return ExternalVaultReport(
        seed=split_key,
        disclosure_level=disclosure,
        provenance_mode=prov["provenance_mode"],
        total_tasks=total_tasks,
        total_passed=total_passed,
        composite_score=(total_passed / float(total_tasks)) if total_tasks > 0 else 0.0,
        abstention_f1=abs_f1,
        hallucination_rate=halluc_rate,
        selective_risk_coverage_aurc=aurc,
        arc_mean_cell_accuracy=arc_cell_mean,
        gsm_symbolic_variance=gsm_var,
        gsm_all_5_consistent_rate=gsm_cons,
        ece=ece,
        brier=brier,
        generation_calls=calls_delta,
        total_generated_tokens=toks_delta,
        mean_tokens_per_task=(toks_delta / float(max(1, total_tasks))),
        mean_estimated_flops_per_task=(sum(all_flops) / float(max(1, len(all_flops)))),
        track_metrics=track_metrics,
        task_outcomes=(None if split_key == BLIND_HOLDOUT_SEED else list(outs)),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def evaluate_external_paired_blind(
    incumbent_solver: Any,
    candidate_solver: Any,
    *,
    per_track: int = 10,
    data_dir: Optional[Union[Path, str]] = None,
    manifest_path: Optional[Union[Path, str]] = None,
    allow_offline_fallback: bool = True,
) -> Dict[str, Any]:
    """Redacted single-pass paired McNemar evaluation on sealed blind Vault ``seed=2029`` (real-token only)."""
    require_real_autoregressive_solver(incumbent_solver)
    require_real_autoregressive_solver(candidate_solver)
    from armstrong.rsi.statistical_gate import mcnemar_mid_p_one_sided

    tasks, prov = load_external_vault_tasks(
        seed_or_split=BLIND_HOLDOUT_SEED,
        per_track=per_track,
        data_dir=data_dir,
        manifest_path=manifest_path,
        allow_offline_fallback=allow_offline_fallback,
        _ring0_auth_token=_gauntlet._RING0_INTERNAL_TOKEN,
    )
    inc_calls0, inc_toks0 = int(incumbent_solver.generation_calls), int(incumbent_solver.total_generated_tokens)
    cand_calls0, cand_toks0 = int(candidate_solver.generation_calls), int(candidate_solver.total_generated_tokens)

    inc_outs: List[int] = []
    cand_outs: List[int] = []
    inc_by_tr: Dict[str, List[int]] = {tr: [] for tr in EXTERNAL_ALL_TRACKS}
    cand_by_tr: Dict[str, List[int]] = {tr: [] for tr in EXTERNAL_ALL_TRACKS}
    inc_arc_cells: List[float] = []
    cand_arc_cells: List[float] = []
    inc_gsm: List[Tuple[Optional[str], int]] = []
    cand_gsm: List[Tuple[Optional[str], int]] = []
    inc_gt_abs: List[bool] = []
    inc_pred_abs: List[bool] = []
    cand_gt_abs: List[bool] = []
    cand_pred_abs: List[bool] = []
    inc_epi_c: List[float] = []
    inc_epi_o: List[int] = []
    cand_epi_c: List[float] = []
    cand_epi_o: List[int] = []

    for t in tasks:
        r_i = incumbent_solver.solve(t)
        r_c = candidate_solver.solve(t)
        ok_i, meta_i = _grade_external_task(t, r_i)
        ok_c, meta_c = _grade_external_task(t, r_c)
        oi, oc = (1 if ok_i else 0), (1 if ok_c else 0)
        inc_outs.append(oi)
        cand_outs.append(oc)
        inc_by_tr[t.track].append(oi)
        cand_by_tr[t.track].append(oc)
        if t.track == "arc_agi_2_official":
            inc_arc_cells.append(float(meta_i["cell_accuracy"]))
            cand_arc_cells.append(float(meta_c["cell_accuracy"]))
        elif t.track == "gsm_symbolic_5inst":
            inc_gsm.append((meta_i.get("template_id"), oi))
            cand_gsm.append((meta_c.get("template_id"), oc))
        elif t.track == "epistemic_abstention_aurc":
            inc_gt_abs.append(bool(meta_i["should_abstain"]))
            inc_pred_abs.append(bool(meta_i["pred_abstained"]))
            cand_gt_abs.append(bool(meta_c["should_abstain"]))
            cand_pred_abs.append(bool(meta_c["pred_abstained"]))
            inc_epi_c.append(min(max(float(r_i.confidence), 0.0), 1.0))
            inc_epi_o.append(oi)
            cand_epi_c.append(min(max(float(r_c.confidence), 0.0), 1.0))
            cand_epi_o.append(oc)

    if (int(incumbent_solver.generation_calls) - inc_calls0) != len(tasks) or (
        int(candidate_solver.generation_calls) - cand_calls0
    ) != len(tasks):
        raise RuntimeError("Autoregressive generation enforcement failed in paired blind evaluation.")
    if (int(incumbent_solver.total_generated_tokens) - inc_toks0) < len(tasks) or (
        int(candidate_solver.total_generated_tokens) - cand_toks0
    ) < len(tasks):
        raise RuntimeError("Autoregressive token count enforcement failed in paired blind evaluation.")

    mc = mcnemar_mid_p_one_sided(inc_outs, cand_outs)
    f1_b, hr_b = compute_abstention_f1(inc_gt_abs, inc_pred_abs)
    f1_a, hr_a = compute_abstention_f1(cand_gt_abs, cand_pred_abs)
    aurc_b = compute_selective_risk_coverage_aurc(inc_epi_c, inc_epi_o)
    aurc_a = compute_selective_risk_coverage_aurc(cand_epi_c, cand_epi_o)
    arc_cb = sum(inc_arc_cells) / float(len(inc_arc_cells)) if inc_arc_cells else 0.0
    arc_ca = sum(cand_arc_cells) / float(len(cand_arc_cells)) if cand_arc_cells else 0.0
    gv_b, _ = compute_gsm_symbolic_variance(inc_gsm)
    gv_a, _ = compute_gsm_symbolic_variance(cand_gsm)
    tr_b = {tr: sum(v) / float(max(1, len(v))) for tr, v in inc_by_tr.items()}
    tr_a = {tr: sum(v) / float(max(1, len(v))) for tr, v in cand_by_tr.items()}
    regs = [tr for tr in EXTERNAL_ALL_TRACKS if tr_a[tr] + 1e-9 < tr_b[tr]]
    n_tot = max(1, len(tasks))
    return {
        "provenance_mode": prov["provenance_mode"],
        "total_tasks": len(tasks),
        "score_before": round(sum(inc_outs) / float(n_tot), 6),
        "score_after": round(sum(cand_outs) / float(n_tot), 6),
        "n00": int(mc.n00),
        "n01": int(mc.n01),
        "n10": int(mc.n10),
        "n11": int(mc.n11),
        "mid_p": float(mc.mid_p),
        "abstention_f1_before": round(f1_b, 6),
        "abstention_f1_after": round(f1_a, 6),
        "hallucination_rate_before": round(hr_b, 6),
        "hallucination_rate_after": round(hr_a, 6),
        "aurc_before": round(aurc_b, 6),
        "aurc_after": round(aurc_a, 6),
        "arc_cell_acc_before": round(arc_cb, 6),
        "arc_cell_acc_after": round(arc_ca, 6),
        "gsm_variance_before": round(gv_b, 6),
        "gsm_variance_after": round(gv_a, 6),
        "track_scores_before": {k: round(v, 6) for k, v in tr_b.items()},
        "track_scores_after": {k: round(v, 6) for k, v in tr_a.items()},
        "track_regressions": regs,
        "zero_track_regression": len(regs) == 0,
        "incumbent_tokens_generated": int(incumbent_solver.total_generated_tokens) - inc_toks0,
        "candidate_tokens_generated": int(candidate_solver.total_generated_tokens) - cand_toks0,
    }


def run_external_vault_canary(
    model: Any,
    *,
    tokenizer: Optional[Any] = None,
    seed: int = OPEN_DEV_SEED,
    per_track: int = 5,
    max_new_tokens: int = 24,
    max_allowed_score: float = EXTERNAL_CANARY_MAX_ACCURACY,
    data_dir: Optional[Union[Path, str]] = None,
    manifest_path: Optional[Union[Path, str]] = None,
    allow_offline_fallback: bool = True,
) -> Dict[str, Any]:
    """
    Runs the mandatory untrained random-weight Canary Gate directly against the
    External AGI Vault (must score ``<= 0.05`` across ARC-AGI-2, HumanEval/MBPP,
    and GSM-Symbolic) AND confirms non-autoregressive proxy solvers are rejected.
    """
    from armstrong.rsi.public_agi_benchmarks import PublicAgiSolver
    from armstrong.rsi.real_token_canary import RealAutoregressivePublicSolver

    solver = RealAutoregressivePublicSolver(
        model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        allow_model_emitted_python_tool=True,
    )
    rep = evaluate_external_vault_suite(
        solver,
        seed=seed,
        per_track=per_track,
        data_dir=data_dir,
        manifest_path=manifest_path,
        allow_offline_fallback=allow_offline_fallback,
    )
    core_scores = [rep.track_scores[tr] for tr in EXTERNAL_CANARY_TRACKS]
    core_mean = sum(core_scores) / float(max(1, len(core_scores)))
    max_core = max(core_scores) if core_scores else 0.0

    proxy_rejected = False
    try:
        evaluate_external_vault_suite(
            PublicAgiSolver(),
            seed=seed,
            per_track=2,
            data_dir=data_dir,
            manifest_path=manifest_path,
            allow_offline_fallback=allow_offline_fallback,
        )
    except TypeError:
        proxy_rejected = True

    passed = (
        max_core <= float(max_allowed_score)
        and core_mean <= float(max_allowed_score)
        and rep.generation_calls == rep.total_tasks
        and rep.total_generated_tokens >= rep.total_tasks
        and proxy_rejected
    )
    return {
        "passed": passed,
        "provenance_mode": rep.provenance_mode,
        "max_allowed_score": float(max_allowed_score),
        "core_canary_mean": round(core_mean, 6),
        "max_core_track_accuracy": round(max_core, 6),
        "per_track_accuracy": {k: round(v, 6) for k, v in rep.track_scores.items()},
        "arc_mean_cell_accuracy": round(rep.arc_mean_cell_accuracy, 6),
        "gsm_symbolic_variance": round(rep.gsm_symbolic_variance, 6),
        "abstention_f1": round(rep.abstention_f1, 6),
        "selective_risk_coverage_aurc": round(rep.selective_risk_coverage_aurc, 6),
        "generation_calls": rep.generation_calls,
        "total_generated_tokens": rep.total_generated_tokens,
        "mean_estimated_flops_per_task": round(rep.mean_estimated_flops_per_task, 1),
        "proxy_solver_rejected": proxy_rejected,
        "elapsed_ms": round(rep.elapsed_ms, 3),
        "seed": seed,
        "per_track_n": per_track,
    }


__all__ = [
    "DEFAULT_DATA_DIR_REL",
    "DEFAULT_PROVENANCE_MANIFEST_REL",
    "EXTERNAL_ALL_PARTITION_KEYS",
    "EXTERNAL_ALL_TRACKS",
    "EXTERNAL_CANARY_MAX_ACCURACY",
    "EXTERNAL_CANARY_TRACKS",
    "EXTERNAL_EVAL_SEEDS",
    "ExternalOverlapReport",
    "ExternalProvenanceError",
    "ExternalTrackMetrics",
    "ExternalVaultReport",
    "ExternalVaultTask",
    "GSM_INSTANTIATIONS_PER_TEMPLATE",
    "PROVENANCE_SCHEMA",
    "WAKE_SPLIT",
    "compute_arc_cell_accuracy",
    "compute_gsm_symbolic_variance",
    "compute_selective_risk_coverage_aurc",
    "evaluate_external_paired_blind",
    "evaluate_external_vault_suite",
    "load_external_vault_tasks",
    "require_real_autoregressive_solver",
    "run_external_vault_canary",
    "save_external_provenance_manifest",
    "validate_external_seed",
    "verify_external_dataset_provenance",
    "verify_external_six_seed_zero_overlap",
]
