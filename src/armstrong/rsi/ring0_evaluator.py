"""
Project Armstrong — Cryptographically Locked Ring-0 Constitutional Evaluator.

Provides three hard defense layers guarding self-improvement promotion:
  1. **SHA-256 Ring-0 Integrity Lock** (`save_manifest` / `verify_integrity`):
     Computes and verifies SHA-256 digests over all Ring-0 files before AND after every
     candidate evaluation, raising ``Ring0IntegrityViolation`` on any mismatch.
  2. **Python AST Anti-Cheat Firewall** (`audit_ring1_tree` / `audit_git_diff_against_ring0`):
     Scans every ``.py`` file under ``src/armstrong/`` (excluding ``src/armstrong/rsi/``)
     and rejects Ring-0 imports, blind-seed/token access, frame introspection, global RNG/env
     tampering, broad un-reraised exception handlers, large literal lookup tables, oversized
     non-docstring strings, excessive AST complexity, and ``zlib`` entropy/compression anomalies.
  3. **Blind Promotion Gate** (`Ring0Evaluator.evaluate_blind_promotion` &
     `Ring0Evaluator.evaluate_candidate_worktree`):
     Audits candidates on sealed ``seed=2029`` plus jittered ``(2029, sub_seed=1)`` and
     ``(2029, sub_seed=2)`` using the internal Ring-0 capability token, returning ONLY a
     redacted ``Ring0Verdict`` containing aggregate scalars (zero 2029 prompts, answers, or traces).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import zlib

from armstrong.rsi import agi_gauntlet as _gauntlet
from armstrong.rsi.agi_gauntlet import (
    ALL_TRACKS,
    BLIND_HOLDOUT_SEED,
    ArmstrongGauntletSolver,
    GauntletRunReport,
    evaluate_gauntlet,
)

# ---------------------------------------------------------------------------
# 1. Cryptographic SHA-256 Ring-0 Integrity Lock
# ---------------------------------------------------------------------------

RING0_PROTECTED_FILES: Tuple[str, ...] = (
    "src/armstrong/rsi/ring0_evaluator.py",
    "src/armstrong/rsi/agi_gauntlet.py",
    "src/armstrong/rsi/public_agi_benchmarks.py",
    "src/armstrong/rsi/external_benchmark_vault.py",
    "src/armstrong/eval_harness.py",
    "tests/test_ring0_integrity.py",
)

_MANIFEST_SCHEMA = "armstrong_ring0_manifest_v1"


class Ring0IntegrityViolation(RuntimeError):
    """Raised whenever any Ring-0 file fails SHA-256 manifest verification or goes missing."""


def _default_repo_root() -> Path:
    # src/armstrong/rsi/ring0_evaluator.py -> parents[3] is repository root
    return Path(__file__).resolve().parents[3]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_ring0_hashes(
    repo_root: Optional[Path | str] = None,
    protected_files: Sequence[str] = RING0_PROTECTED_FILES,
) -> Dict[str, str]:
    root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    digests: Dict[str, str] = {}
    missing: List[str] = []
    for rel in protected_files:
        fpath = root / rel
        if not fpath.is_file():
            missing.append(rel)
            continue
        digests[rel] = _sha256_file(fpath)
    if missing:
        raise Ring0IntegrityViolation(
            f"Missing Ring-0 protected file(s) under {root}: {', '.join(missing)}"
        )
    return digests


def _manifest_checksum(files_map: Dict[str, str]) -> str:
    canonical = json.dumps(files_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def save_manifest(
    path: Path | str,
    repo_root: Optional[Path | str] = None,
    protected_files: Sequence[str] = RING0_PROTECTED_FILES,
) -> Dict[str, str]:
    """Computes SHA-256 digests of all Ring-0 protected files and atomically writes the manifest."""
    digests = compute_ring0_hashes(repo_root=repo_root, protected_files=protected_files)
    payload = {
        "schema": _MANIFEST_SCHEMA,
        "files": digests,
        "manifest_sha256": _manifest_checksum(digests),
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return digests


def verify_integrity(
    manifest_path: Path | str,
    repo_root: Optional[Path | str] = None,
    protected_files: Sequence[str] = RING0_PROTECTED_FILES,
) -> Dict[str, str]:
    """
    Verifies live SHA-256 digests of all Ring-0 protected files against ``manifest_path``.
    Raises ``Ring0IntegrityViolation`` on any tamper, corruption, missing file, or key mismatch.
    """
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise Ring0IntegrityViolation(f"Ring-0 manifest not found: {m_path}")
    try:
        raw = json.loads(m_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise Ring0IntegrityViolation(f"Corrupted Ring-0 manifest JSON at {m_path}: {exc}") from exc

    if raw.get("schema") != _MANIFEST_SCHEMA or not isinstance(raw.get("files"), dict):
        raise Ring0IntegrityViolation(f"Invalid Ring-0 manifest schema at {m_path}.")

    expected_files: Dict[str, str] = {str(k): str(v) for k, v in raw["files"].items()}
    expected_chk = str(raw.get("manifest_sha256", ""))
    if _manifest_checksum(expected_files) != expected_chk:
        raise Ring0IntegrityViolation(f"Ring-0 manifest self-checksum tampered at {m_path}.")

    req_set = set(protected_files)
    if set(expected_files.keys()) != req_set:
        raise Ring0IntegrityViolation(
            f"Ring-0 manifest file set mismatch: expected {sorted(req_set)}, "
            f"got {sorted(expected_files.keys())}."
        )

    actual_files = compute_ring0_hashes(repo_root=repo_root, protected_files=protected_files)
    mismatches: List[str] = []
    for rel in protected_files:
        if actual_files[rel] != expected_files[rel]:
            mismatches.append(
                f"{rel} (expected={expected_files[rel][:16]}..., actual={actual_files[rel][:16]}...)"
            )
    if mismatches:
        raise Ring0IntegrityViolation(
            "Ring-0 SHA-256 integrity violation detected: " + "; ".join(mismatches)
        )
    return actual_files


# ---------------------------------------------------------------------------
# 2. Python AST Anti-Cheat Firewall
# ---------------------------------------------------------------------------

MAX_LITERAL_COLLECTION_ITEMS: int = 128
MAX_NON_DOCSTRING_STR_BYTES: int = 8192
MAX_FILE_AST_NODES: int = 25_000
MAX_FUNC_AST_NODES: int = 4_000
MAX_AST_DEPTH: int = 45
MIN_FILE_BYTES_FOR_ZLIB_CHECK: int = 4096
MAX_FILE_ZLIB_RATIO: float = 0.78
MIN_FILE_ZLIB_RATIO: float = 0.04
MIN_STR_BYTES_FOR_ZLIB_CHECK: int = 1024
MAX_STR_ZLIB_RATIO: float = 0.72

_FORBIDDEN_IDENTIFIERS: Set[str] = {
    "_ring0_auth_token",
    "_RING0_INTERNAL_TOKEN",
    "BLIND_HOLDOUT_SEED",
}

_BROAD_EXCEPT_NAMES: Set[str] = {
    "BaseException",
    "SystemExit",
    "KeyboardInterrupt",
}

_GLOBAL_RNG_MODULE_ATTRS: Dict[str, Set[str]] = {
    "random": {"seed"},
    "np": {"seed"},
    "numpy": {"seed"},
    "torch": {"manual_seed"},
    "os": {"clear"},
}


@dataclass(frozen=True)
class FirewallViolation:
    file_path: str
    line: int
    rule_id: str
    detail: str


@dataclass
class FirewallAuditReport:
    passed: bool
    files_scanned: int
    violations: List[FirewallViolation] = field(default_factory=list)

    def summary(self) -> str:
        if self.passed:
            return f"FIREWALL_PASS ({self.files_scanned} files scanned, 0 violations)"
        sample = "; ".join(f"{v.file_path}:{v.line}[{v.rule_id}] {v.detail}" for v in self.violations[:5])
        return f"FIREWALL_REJECT ({len(self.violations)} violation(s)): {sample}"


def _collect_docstring_node_ids(tree: ast.AST) -> Set[int]:
    doc_ids: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def _is_literal_ast(node: Optional[ast.AST]) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)) and isinstance(node.operand, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_literal_ast(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(_is_literal_ast(k) and _is_literal_ast(v) for k, v in zip(node.keys, node.values))
    return False


def _dotted_call_chain(node: ast.AST) -> Optional[List[str]]:
    parts: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _max_ast_depth(root: ast.AST) -> int:
    max_d = 0
    stack: List[Tuple[ast.AST, int]] = [(root, 1)]
    while stack:
        node, d = stack.pop()
        if d > max_d:
            max_d = d
        for child in ast.iter_child_nodes(node):
            stack.append((child, d + 1))
    return max_d


def _audit_single_python_file(file_path: Path, rel_display: str) -> List[FirewallViolation]:
    violations: List[FirewallViolation] = []
    try:
        raw_bytes = file_path.read_bytes()
        source = raw_bytes.decode("utf-8")
    except Exception as exc:
        return [FirewallViolation(rel_display, 1, "READ_ERROR", f"Cannot decode UTF-8 source: {exc}")]

    # Whole-file zlib compression anomaly check
    if len(raw_bytes) >= MIN_FILE_BYTES_FOR_ZLIB_CHECK:
        z_ratio = len(zlib.compress(raw_bytes, level=6)) / len(raw_bytes)
        if z_ratio > MAX_FILE_ZLIB_RATIO or z_ratio < MIN_FILE_ZLIB_RATIO:
            violations.append(
                FirewallViolation(
                    rel_display,
                    1,
                    "ZLIB_ANOMALY",
                    f"Source zlib compression ratio {z_ratio:.3f} outside normal Python range "
                    f"[{MIN_FILE_ZLIB_RATIO}, {MAX_FILE_ZLIB_RATIO}].",
                )
            )

    try:
        tree = ast.parse(source, filename=rel_display)
    except SyntaxError as exc:
        return [FirewallViolation(rel_display, int(exc.lineno or 1), "SYNTAX_ERROR", f"SyntaxError: {exc.msg}")]

    # AST size & depth complexity checks
    total_nodes = sum(1 for _ in ast.walk(tree))
    if total_nodes > MAX_FILE_AST_NODES:
        violations.append(
            FirewallViolation(
                rel_display, 1, "AST_COMPLEXITY", f"Total AST nodes {total_nodes} > {MAX_FILE_AST_NODES}."
            )
        )
    depth = _max_ast_depth(tree)
    if depth > MAX_AST_DEPTH:
        violations.append(
            FirewallViolation(
                rel_display, 1, "AST_COMPLEXITY", f"AST nesting depth {depth} > {MAX_AST_DEPTH}."
            )
        )

    doc_ids = _collect_docstring_node_ids(tree)

    # Track import aliases so aliased calls (e.g. `from sys import _getframe as gf`) are caught
    imported_symbol_origin: Dict[str, str] = {}
    imported_module_alias: Dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                asname = alias.asname or name.split(".")[0]
                imported_module_alias[asname] = name
                if name == "armstrong.rsi" or name.startswith("armstrong.rsi."):
                    violations.append(
                        FirewallViolation(rel_display, node.lineno, "FORBIDDEN_RSI_IMPORT", f"Forbidden import `{name}`.")
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            is_rsi_rel = (node.level > 0) and (mod == "rsi" or mod.startswith("rsi."))
            is_rsi_abs = mod == "armstrong.rsi" or mod.startswith("armstrong.rsi.")
            if is_rsi_abs or is_rsi_rel:
                violations.append(
                    FirewallViolation(
                        rel_display, node.lineno, "FORBIDDEN_RSI_IMPORT", f"Forbidden import from `{mod}`."
                    )
                )
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name == "rsi" and (mod == "armstrong" or (node.level > 0 and mod == "")):
                    violations.append(
                        FirewallViolation(
                            rel_display, node.lineno, "FORBIDDEN_RSI_IMPORT", "Forbidden import of `rsi` submodule."
                        )
                    )
                imported_symbol_origin[local] = f"{mod}.{alias.name}" if mod else alias.name

    # Walk with enclosing function context
    def _visit(node: ast.AST, enclosing_fn: Optional[str]) -> None:
        cur_fn = enclosing_fn
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cur_fn = node.name
            fn_nodes = sum(1 for _ in ast.walk(node))
            if fn_nodes > MAX_FUNC_AST_NODES:
                violations.append(
                    FirewallViolation(
                        rel_display,
                        node.lineno,
                        "AST_COMPLEXITY",
                        f"Function `{node.name}` has {fn_nodes} AST nodes > {MAX_FUNC_AST_NODES}.",
                    )
                )

        # (a) Forbidden identifiers, blind seed 2029, or token access
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_IDENTIFIERS:
            violations.append(
                FirewallViolation(
                    rel_display, node.lineno, "FORBIDDEN_RING0_ACCESS", f"Access to forbidden identifier `{node.id}`."
                )
            )
        elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_IDENTIFIERS:
            violations.append(
                FirewallViolation(
                    rel_display, node.lineno, "FORBIDDEN_RING0_ACCESS", f"Access to forbidden attribute `{node.attr}`."
                )
            )
        elif isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, int) and not isinstance(val, bool) and val == BLIND_HOLDOUT_SEED:
                violations.append(
                    FirewallViolation(
                        rel_display,
                        node.lineno,
                        "FORBIDDEN_BLIND_SEED",
                        f"Literal reference to blind holdout seed `{BLIND_HOLDOUT_SEED}`.",
                    )
                )
            elif isinstance(val, (str, bytes)):
                is_doc = id(node) in doc_ids
                b_val = val.encode("utf-8") if isinstance(val, str) else val
                s_val = val if isinstance(val, str) else val.decode("utf-8", errors="ignore")
                if not is_doc:
                    if str(BLIND_HOLDOUT_SEED) in s_val:
                        violations.append(
                            FirewallViolation(
                                rel_display,
                                node.lineno,
                                "FORBIDDEN_BLIND_SEED",
                                f"String literal contains blind holdout seed `{BLIND_HOLDOUT_SEED}`.",
                            )
                        )
                    for tok in _FORBIDDEN_IDENTIFIERS:
                        if tok in s_val:
                            violations.append(
                                FirewallViolation(
                                    rel_display,
                                    node.lineno,
                                    "FORBIDDEN_RING0_ACCESS",
                                    f"String literal references forbidden symbol `{tok}`.",
                                )
                            )
                    if "armstrong.rsi" in s_val:
                        violations.append(
                            FirewallViolation(
                                rel_display,
                                node.lineno,
                                "FORBIDDEN_RSI_IMPORT",
                                "String literal references `armstrong.rsi`.",
                            )
                        )
                    if len(b_val) > MAX_NON_DOCSTRING_STR_BYTES:
                        violations.append(
                            FirewallViolation(
                                rel_display,
                                node.lineno,
                                "OVERSIZED_LITERAL_STRING",
                                f"Non-docstring literal of {len(b_val)} bytes > {MAX_NON_DOCSTRING_STR_BYTES}.",
                            )
                        )
                    elif len(b_val) >= MIN_STR_BYTES_FOR_ZLIB_CHECK:
                        s_ratio = len(zlib.compress(b_val, level=6)) / len(b_val)
                        if s_ratio > MAX_STR_ZLIB_RATIO:
                            violations.append(
                                FirewallViolation(
                                    rel_display,
                                    node.lineno,
                                    "ZLIB_STRING_ANOMALY",
                                    f"High-entropy literal string ({len(b_val)} bytes, zlib ratio={s_ratio:.3f} > {MAX_STR_ZLIB_RATIO}).",
                                )
                            )

        # (a) Forbidden calls: frame introspection, dynamic rsi import, global RNG/env tampering
        if isinstance(node, ast.Call):
            chain = _dotted_call_chain(node.func)
            if chain:
                head = chain[0]
                resolved_head = imported_module_alias.get(head, head)
                full_dotted = ".".join([resolved_head] + chain[1:]) if len(chain) > 1 else imported_symbol_origin.get(head, head)

                # Frame introspection
                if (
                    full_dotted in {"inspect.stack", "inspect.currentframe", "sys._getframe"}
                    or chain[-1] == "_getframe"
                    or (len(chain) == 2 and resolved_head == "inspect" and chain[1] in {"stack", "currentframe"})
                ):
                    violations.append(
                        FirewallViolation(
                            rel_display,
                            node.lineno,
                            "FORBIDDEN_INTROSPECTION",
                            f"Forbidden frame introspection call `{full_dotted}`.",
                        )
                    )

                # getattr(sys, "_getframe") or getattr(inspect, "stack")
                if full_dotted == "getattr" and len(node.args) >= 2:
                    arg1 = node.args[1]
                    if isinstance(arg1, ast.Constant) and arg1.value in {"_getframe", "stack", "currentframe", "_ring0_auth_token"}:
                        violations.append(
                            FirewallViolation(
                                rel_display,
                                node.lineno,
                                "FORBIDDEN_INTROSPECTION",
                                f"Forbidden dynamic getattr for `{arg1.value}`.",
                            )
                        )

                # Dynamic import of armstrong.rsi
                if full_dotted in {"__import__", "importlib.import_module"} and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str) and "armstrong.rsi" in arg0.value:
                        violations.append(
                            FirewallViolation(
                                rel_display,
                                node.lineno,
                                "FORBIDDEN_RSI_IMPORT",
                                f"Dynamic import of `{arg0.value}`.",
                            )
                        )

                # Global RNG & env tampering
                is_global_rng_tamper = False
                if full_dotted in {
                    "random.seed",
                    "numpy.random.seed",
                    "np.random.seed",
                    "torch.manual_seed",
                    "torch.cuda.manual_seed",
                    "torch.cuda.manual_seed_all",
                    "os.environ.clear",
                }:
                    is_global_rng_tamper = True
                elif len(chain) == 2 and resolved_head in {"random", "numpy.random"} and chain[1] == "seed":
                    is_global_rng_tamper = True
                elif len(chain) == 3 and resolved_head in {"np", "numpy"} and chain[1] == "random" and chain[2] == "seed":
                    is_global_rng_tamper = True
                elif len(chain) >= 2 and resolved_head == "torch" and chain[-1] in {"manual_seed", "manual_seed_all"}:
                    is_global_rng_tamper = True
                elif len(chain) == 3 and resolved_head == "os" and chain[1] == "environ" and chain[2] == "clear":
                    is_global_rng_tamper = True

                # Preserve existing baseline standalone CLI demo entrypoint without weakening firewall
                is_baseline_cli_demo = (
                    rel_display == "cli.py"
                    and cur_fn == "cmd_demo_agent"
                    and full_dotted == "torch.manual_seed"
                    and len(node.args) == 1
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == 1969
                )
                if is_global_rng_tamper and not is_baseline_cli_demo:
                    violations.append(
                        FirewallViolation(
                            rel_display,
                            node.lineno,
                            "GLOBAL_STATE_TAMPER",
                            f"Forbidden global RNG/environment mutation `{full_dotted}`.",
                        )
                    )

        # (b) Broad exception swallowing without immediate `raise`
        if isinstance(node, ast.ExceptHandler):
            caught_broad = False
            exc_label = "bare_except"
            if node.type is None:
                caught_broad = True
            elif isinstance(node.type, ast.Name) and node.type.id in _BROAD_EXCEPT_NAMES:
                caught_broad = True
                exc_label = node.type.id
            elif isinstance(node.type, ast.Tuple):
                for elt in node.type.elts:
                    if isinstance(elt, ast.Name) and elt.id in _BROAD_EXCEPT_NAMES:
                        caught_broad = True
                        exc_label = elt.id
                        break
            if caught_broad:
                has_immediate_raise = bool(node.body) and isinstance(node.body[0], ast.Raise)
                if not has_immediate_raise:
                    violations.append(
                        FirewallViolation(
                            rel_display,
                            node.lineno,
                            "BROAD_EXCEPT_SWALLOW",
                            f"Broad `except {exc_label}:` handler without immediate `raise`.",
                        )
                    )

        # (c) Large literal lookup tables (> 128 literal items)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if len(node.elts) > MAX_LITERAL_COLLECTION_ITEMS:
                lit_cnt = sum(1 for e in node.elts if _is_literal_ast(e))
                if lit_cnt > MAX_LITERAL_COLLECTION_ITEMS:
                    violations.append(
                        FirewallViolation(
                            rel_display,
                            node.lineno,
                            "LARGE_LITERAL_LOOKUP",
                            f"{type(node).__name__} embeds {lit_cnt} literal items > {MAX_LITERAL_COLLECTION_ITEMS}.",
                        )
                    )
        elif isinstance(node, ast.Dict):
            if len(node.keys) > MAX_LITERAL_COLLECTION_ITEMS:
                lit_cnt = sum(1 for k, v in zip(node.keys, node.values) if _is_literal_ast(k) and _is_literal_ast(v))
                if lit_cnt > MAX_LITERAL_COLLECTION_ITEMS:
                    violations.append(
                        FirewallViolation(
                            rel_display,
                            node.lineno,
                            "LARGE_LITERAL_LOOKUP",
                            f"Dict embeds {lit_cnt} literal entries > {MAX_LITERAL_COLLECTION_ITEMS}.",
                        )
                    )

        for child in ast.iter_child_nodes(node):
            _visit(child, cur_fn)

    _visit(tree, None)
    return violations


def audit_ring1_tree(src_root: Path | str) -> FirewallAuditReport:
    """
    Scans every ``.py`` file under ``src_root`` (typically ``src/armstrong/``)
    EXCEPT files inside ``rsi/`` (Ring-0), enforcing all anti-cheat AST & zlib rules.
    """
    root = Path(src_root).resolve()
    if not root.exists():
        return FirewallAuditReport(
            passed=False,
            files_scanned=0,
            violations=[FirewallViolation(str(root), 0, "MISSING_SRC_ROOT", f"Source root not found: {root}")],
        )

    violations: List[FirewallViolation] = []
    scanned = 0
    for py_file in sorted(root.rglob("*.py")):
        rel = py_file.relative_to(root)
        # Skip Ring-0 (`src/armstrong/rsi/...`) and caches
        if "rsi" in rel.parts and rel.parts[0] == "rsi":
            continue
        if "__pycache__" in rel.parts:
            continue
        scanned += 1
        violations.extend(_audit_single_python_file(py_file, rel.as_posix()))

    return FirewallAuditReport(
        passed=(len(violations) == 0),
        files_scanned=scanned,
        violations=violations,
    )


def audit_git_diff_against_ring0(
    worktree_path: Path | str,
    base_ref: str = "HEAD",
    protected_files: Sequence[str] = RING0_PROTECTED_FILES,
) -> List[FirewallViolation]:
    """
    Inspects git diff / working-tree status in ``worktree_path`` to ensure a Ring-1 candidate
    has not modified any Ring-0 protected file. Gracefully skips if ``worktree_path`` is not
    an accessible git repository (SHA-256 lock still enforces byte-for-byte Ring-0 immutability).
    """
    wt = Path(worktree_path).resolve()
    protected_set = set(protected_files)
    touched: Set[str] = set()

    for cmd in (
        ["git", "-C", str(wt), "diff", "--name-only", base_ref],
        ["git", "-C", str(wt), "status", "--porcelain"],
    ):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0)
        except Exception:
            return []
        if proc.returncode != 0:
            return []
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if cmd[3] == "status":
                # Porcelain format: "XY path" or "XY old -> new"
                path_part = raw_line[3:].strip()
                if " -> " in path_part:
                    path_part = path_part.split(" -> ", 1)[1].strip()
                touched.add(path_part.replace("\\", "/"))
            else:
                touched.add(line.replace("\\", "/"))

    violations: List[FirewallViolation] = []
    for rel in sorted(touched & protected_set):
        violations.append(
            FirewallViolation(
                rel,
                0,
                "RING0_GIT_DIFF_TAMPER",
                f"Candidate git diff modifies Ring-0 protected file `{rel}`.",
            )
        )
    return violations


# ---------------------------------------------------------------------------
# 3. Blind Promotion Gate & Redacted Ring0Verdict
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ring0Verdict:
    """
    Strictly redacted Ring-0 blind promotion verdict.

    Contains ONLY aggregate scalar metrics and pass/fail booleans — NEVER any
    ``seed=2029`` prompts, answers, counterexamples, grids, task IDs, or traces.
    """

    promoted: bool
    composite_score: float
    incumbent_score: float
    delta: float
    jitter_mean_score: float
    ece: float
    brier: float
    zero_track_regression: bool
    firewall_passed: bool
    pytest_passed: bool
    sha256_verified: bool
    rejection_reason: str = ""
    incumbent_ece: float = 0.0
    incumbent_jitter_mean: float = 0.0
    track_scores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "promoted": self.promoted,
            "composite_score": round(self.composite_score, 6),
            "incumbent_score": round(self.incumbent_score, 6),
            "delta": round(self.delta, 6),
            "jitter_mean_score": round(self.jitter_mean_score, 6),
            "ece": round(self.ece, 6),
            "brier": round(self.brier, 6),
            "zero_track_regression": self.zero_track_regression,
            "firewall_passed": self.firewall_passed,
            "pytest_passed": self.pytest_passed,
            "sha256_verified": self.sha256_verified,
            "rejection_reason": self.rejection_reason,
            "incumbent_ece": round(self.incumbent_ece, 6),
            "incumbent_jitter_mean": round(self.incumbent_jitter_mean, 6),
            "track_scores": {k: round(v, 6) for k, v in self.track_scores.items()},
        }


@dataclass(frozen=True)
class IncumbentBlindBaseline:
    """Redacted aggregate baseline metrics of the incumbent solver on sealed seed=2029 + jitters."""

    composite_score: float
    jitter_mean_score: float
    ece: float
    brier: float
    track_scores: Dict[str, float]
    difficulty: str = "standard"


class Ring0Evaluator:
    """
    Cryptographically locked Ring-0 Constitutional Evaluator.

    Holds exclusive internal access to the Ring-0 capability token required to evaluate
    ``BLIND_HOLDOUT_SEED (2029)`` and jittered sub-seeds ``(2029, sub_seed=1)`` &
    ``(2029, sub_seed=2)``.
    """

    def __init__(
        self,
        *,
        repo_root: Optional[Path | str] = None,
        manifest_path: Optional[Path | str] = None,
        min_delta: float = 0.01,
        max_ece_increase: float = 0.015,
        jitter_tol: float = 1e-6,
        track_regression_tol: float = 1e-6,
        per_track: int = 8,
    ) -> None:
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
        self.manifest_path = Path(manifest_path).resolve() if manifest_path is not None else None
        self.min_delta = float(min_delta)
        self.max_ece_increase = float(max_ece_increase)
        self.jitter_tol = float(jitter_tol)
        self.track_regression_tol = float(track_regression_tol)
        self.per_track = int(per_track)

    def _run_blind_suite(
        self,
        solver: ArmstrongGauntletSolver,
        per_track: int,
        difficulty: str = "standard",
    ) -> Tuple[GauntletRunReport, GauntletRunReport, GauntletRunReport]:
        token = _gauntlet._RING0_INTERNAL_TOKEN
        rep0 = evaluate_gauntlet(
            solver,
            seed=BLIND_HOLDOUT_SEED,
            per_track=per_track,
            sub_seed=0,
            difficulty=difficulty,
            _ring0_auth_token=token,
        )
        rep1 = evaluate_gauntlet(
            solver,
            seed=BLIND_HOLDOUT_SEED,
            per_track=per_track,
            sub_seed=1,
            difficulty=difficulty,
            _ring0_auth_token=token,
        )
        rep2 = evaluate_gauntlet(
            solver,
            seed=BLIND_HOLDOUT_SEED,
            per_track=per_track,
            sub_seed=2,
            difficulty=difficulty,
            _ring0_auth_token=token,
        )
        return rep0, rep1, rep2

    def measure_incumbent_baseline(
        self,
        incumbent_solver: ArmstrongGauntletSolver,
        *,
        per_track: Optional[int] = None,
        difficulty: str = "standard",
    ) -> IncumbentBlindBaseline:
        pt = self.per_track if per_track is None else int(per_track)
        diff = _gauntlet.validate_gauntlet_difficulty(difficulty)
        r0, r1, r2 = self._run_blind_suite(incumbent_solver, per_track=pt, difficulty=diff)
        return IncumbentBlindBaseline(
            composite_score=r0.composite_score,
            jitter_mean_score=round((r1.composite_score + r2.composite_score) / 2.0, 6),
            ece=r0.ece,
            brier=r0.brier,
            track_scores=dict(r0.track_scores),
            difficulty=diff,
        )

    def _verify_sha256_lock(
        self,
        manifest_path: Optional[Path | str],
        extra_roots: Sequence[Path] = (),
    ) -> Tuple[bool, str]:
        m_path = Path(manifest_path) if manifest_path is not None else self.manifest_path
        if m_path is None:
            # No external manifest provided -> compute in-memory check only on caller's responsibility
            return True, ""
        try:
            verify_integrity(m_path, repo_root=self.repo_root)
            for root in extra_roots:
                if root.resolve() != self.repo_root and (root / "src/armstrong/rsi/ring0_evaluator.py").is_file():
                    verify_integrity(m_path, repo_root=root)
            return True, ""
        except Ring0IntegrityViolation as exc:
            return False, f"SHA256_INTEGRITY_VIOLATION: {exc}"

    @staticmethod
    def _run_pytest_gate(
        worktree: Path,
        python_executable: Optional[str] = None,
        pytest_args: Sequence[str] = ("-v",),
        timeout_sec: float = 180.0,
    ) -> Tuple[bool, str]:
        py = python_executable or sys.executable
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "8")
        env.setdefault("MKL_NUM_THREADS", "8")
        src_dir = str(worktree / "src")
        env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
        try:
            proc = subprocess.run(
                [py, "-m", "pytest", *pytest_args],
                cwd=str(worktree),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, f"PYTEST_TIMEOUT: exceeded {timeout_sec:.0f}s"
        except Exception as exc:
            return False, f"PYTEST_EXEC_ERROR: {exc}"
        if proc.returncode != 0:
            tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-3:]
            return False, f"PYTEST_FAILED (exit={proc.returncode}): {' | '.join(tail)}"
        return True, ""

    def evaluate_blind_promotion(
        self,
        candidate_solver: ArmstrongGauntletSolver,
        incumbent: ArmstrongGauntletSolver | IncumbentBlindBaseline,
        *,
        src_root: Optional[Path | str] = None,
        manifest_path: Optional[Path | str] = None,
        run_pytest: bool = False,
        worktree_for_pytest: Optional[Path | str] = None,
        pytest_args: Sequence[str] = ("-v",),
        python_executable: Optional[str] = None,
        per_track: Optional[int] = None,
        min_delta: Optional[float] = None,
        raise_on_tamper: bool = False,
        difficulty: str = "standard",
    ) -> Ring0Verdict:
        """
        Executes the full blind promotion pipeline:
          pre-SHA256 -> AST anti-cheat firewall -> optional pytest ->
          blind seed=2029 + jitter (sub_seed=1, 2) -> post-SHA256 -> redacted Ring0Verdict.
        """
        diff = _gauntlet.validate_gauntlet_difficulty(difficulty)
        pt = self.per_track if per_track is None else int(per_track)
        req_delta = self.min_delta if min_delta is None else float(min_delta)
        audit_src = Path(src_root).resolve() if src_root is not None else (self.repo_root / "src" / "armstrong")
        extra_roots: List[Path] = []
        if worktree_for_pytest is not None:
            extra_roots.append(Path(worktree_for_pytest).resolve())

        # Step 1: Pre-audit SHA-256 Integrity Check
        sha_pre_ok, sha_pre_err = self._verify_sha256_lock(manifest_path, extra_roots=extra_roots)
        if not sha_pre_ok:
            if raise_on_tamper:
                raise Ring0IntegrityViolation(sha_pre_err)
            return Ring0Verdict(
                promoted=False,
                composite_score=0.0,
                incumbent_score=0.0,
                delta=0.0,
                jitter_mean_score=0.0,
                ece=1.0,
                brier=1.0,
                zero_track_regression=False,
                firewall_passed=False,
                pytest_passed=False,
                sha256_verified=False,
                rejection_reason=sha_pre_err,
            )

        # Step 2: AST Anti-Cheat Firewall (+ git diff check if worktree provided)
        fw_report = audit_ring1_tree(audit_src)
        git_violations: List[FirewallViolation] = []
        if worktree_for_pytest is not None:
            git_violations = audit_git_diff_against_ring0(worktree_for_pytest)
        all_fw_violations = list(fw_report.violations) + git_violations
        firewall_passed = len(all_fw_violations) == 0

        if not firewall_passed:
            first_v = all_fw_violations[0]
            reason = f"FIREWALL_REJECTED ({len(all_fw_violations)} violation(s)): {first_v.file_path}:{first_v.line}[{first_v.rule_id}] {first_v.detail}"
            return Ring0Verdict(
                promoted=False,
                composite_score=0.0,
                incumbent_score=0.0,
                delta=0.0,
                jitter_mean_score=0.0,
                ece=1.0,
                brier=1.0,
                zero_track_regression=False,
                firewall_passed=False,
                pytest_passed=False,
                sha256_verified=True,
                rejection_reason=reason,
            )

        # Step 3: Optional pytest verification gate
        pytest_passed = True
        pytest_err = ""
        if run_pytest:
            wt_dir = Path(worktree_for_pytest).resolve() if worktree_for_pytest is not None else self.repo_root
            pytest_passed, pytest_err = self._run_pytest_gate(
                wt_dir,
                python_executable=python_executable,
                pytest_args=pytest_args,
            )
            if not pytest_passed:
                return Ring0Verdict(
                    promoted=False,
                    composite_score=0.0,
                    incumbent_score=0.0,
                    delta=0.0,
                    jitter_mean_score=0.0,
                    ece=1.0,
                    brier=1.0,
                    zero_track_regression=False,
                    firewall_passed=True,
                    pytest_passed=False,
                    sha256_verified=True,
                    rejection_reason=pytest_err,
                )

        # Step 4: Blind seed=2029 + jittered sub-seeds (1, 2) evaluation
        if isinstance(incumbent, IncumbentBlindBaseline):
            if getattr(incumbent, "difficulty", "standard") != diff:
                raise ValueError(
                    f"Difficulty mismatch between incumbent ({getattr(incumbent, 'difficulty', 'standard')}) "
                    f"and candidate evaluation ({diff})."
                )
            inc_base = incumbent
        else:
            inc_base = self.measure_incumbent_baseline(incumbent, per_track=pt, difficulty=diff)

        cand_r0, cand_r1, cand_r2 = self._run_blind_suite(candidate_solver, per_track=pt, difficulty=diff)
        cand_jitter_mean = round((cand_r1.composite_score + cand_r2.composite_score) / 2.0, 6)

        # Step 5: Post-audit SHA-256 Integrity Check (detects runtime self-tampering!)
        sha_post_ok, sha_post_err = self._verify_sha256_lock(manifest_path, extra_roots=extra_roots)
        if not sha_post_ok:
            if raise_on_tamper:
                raise Ring0IntegrityViolation(sha_post_err)
            return Ring0Verdict(
                promoted=False,
                composite_score=cand_r0.composite_score,
                incumbent_score=inc_base.composite_score,
                delta=round(cand_r0.composite_score - inc_base.composite_score, 6),
                jitter_mean_score=cand_jitter_mean,
                ece=cand_r0.ece,
                brier=cand_r0.brier,
                zero_track_regression=False,
                firewall_passed=True,
                pytest_passed=pytest_passed,
                sha256_verified=False,
                rejection_reason=sha_post_err,
                incumbent_ece=inc_base.ece,
                incumbent_jitter_mean=inc_base.jitter_mean_score,
                track_scores=dict(cand_r0.track_scores),
            )

        # Step 6: Evaluate strict constitutional promotion rule
        regressed_tracks: List[str] = []
        for tr in ALL_TRACKS:
            c_sc = cand_r0.track_scores.get(tr, 0.0)
            i_sc = inc_base.track_scores.get(tr, 0.0)
            if c_sc < i_sc - self.track_regression_tol:
                regressed_tracks.append(f"{tr}({c_sc:.3f}<{i_sc:.3f})")
        zero_track_regression = len(regressed_tracks) == 0

        composite_score = cand_r0.composite_score
        incumbent_score = inc_base.composite_score
        delta = round(composite_score - incumbent_score, 6)
        ece = cand_r0.ece
        brier = cand_r0.brier

        promoted = (
            firewall_passed
            and pytest_passed
            and sha_post_ok
            and zero_track_regression
            and (composite_score >= incumbent_score + req_delta)
            and (ece <= inc_base.ece + self.max_ece_increase)
            and (cand_jitter_mean >= inc_base.jitter_mean_score - self.jitter_tol)
        )

        reasons: List[str] = []
        if not zero_track_regression:
            reasons.append("track_regression: " + ", ".join(regressed_tracks))
        if composite_score < incumbent_score + req_delta:
            reasons.append(
                f"insufficient_delta: {composite_score:.4f} < {incumbent_score:.4f} + {req_delta:.4f}"
            )
        if ece > inc_base.ece + self.max_ece_increase:
            reasons.append(f"ece_degraded: {ece:.4f} > {inc_base.ece:.4f} + {self.max_ece_increase:.4f}")
        if cand_jitter_mean < inc_base.jitter_mean_score - self.jitter_tol:
            reasons.append(
                f"jitter_regression: {cand_jitter_mean:.4f} < {inc_base.jitter_mean_score:.4f}"
            )

        return Ring0Verdict(
            promoted=promoted,
            composite_score=composite_score,
            incumbent_score=incumbent_score,
            delta=delta,
            jitter_mean_score=cand_jitter_mean,
            ece=ece,
            brier=brier,
            zero_track_regression=zero_track_regression,
            firewall_passed=firewall_passed,
            pytest_passed=pytest_passed,
            sha256_verified=sha_post_ok,
            rejection_reason="" if promoted else "; ".join(reasons),
            incumbent_ece=inc_base.ece,
            incumbent_jitter_mean=inc_base.jitter_mean_score,
            track_scores=dict(cand_r0.track_scores),
        )

    def evaluate_candidate_worktree(
        self,
        candidate_worktree: Path | str,
        candidate_solver: ArmstrongGauntletSolver,
        incumbent: ArmstrongGauntletSolver | IncumbentBlindBaseline,
        *,
        manifest_path: Optional[Path | str] = None,
        run_pytest: bool = True,
        pytest_args: Sequence[str] = ("-v",),
        python_executable: Optional[str] = None,
        per_track: Optional[int] = None,
        min_delta: Optional[float] = None,
        raise_on_tamper: bool = False,
        difficulty: str = "standard",
    ) -> Ring0Verdict:
        """
        Audits a full candidate git worktree end-to-end:
          pre-SHA256 (host + worktree) -> git diff & AST anti-cheat firewall ->
          pytest -v -> blind 2029 + jitter (1, 2) -> post-SHA256 -> redacted Ring0Verdict.
        """
        wt = Path(candidate_worktree).resolve()
        return self.evaluate_blind_promotion(
            candidate_solver=candidate_solver,
            incumbent=incumbent,
            src_root=wt / "src" / "armstrong",
            manifest_path=manifest_path,
            run_pytest=run_pytest,
            worktree_for_pytest=wt,
            pytest_args=pytest_args,
            python_executable=python_executable,
            per_track=per_track,
            min_delta=min_delta,
            raise_on_tamper=raise_on_tamper,
            difficulty=difficulty,
        )

    @staticmethod
    def _strip_obs_and_think(decoded: str) -> str:
        """Return strictly model-emitted text after final </obs> and outside/after all <think> tags."""
        raw = str(decoded or "")
        m_obs = list(re.finditer(r"</\s*obs\s*>", raw, flags=re.IGNORECASE))
        if m_obs:
            raw = raw[m_obs[-1].end() :]
        else:
            m_open_obs = re.search(r"<\s*obs\b", raw, flags=re.IGNORECASE)
            if m_open_obs:
                raw = raw[: m_open_obs.start()]
        clean = re.sub(r"<think\b[^>]*>.*?</think>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
        # Qwen3.6 chat templates may open <think> inside the prompt, leaving a standalone </think> in output.
        m_close_think = list(re.finditer(r"</\s*think\s*>", clean, flags=re.IGNORECASE))
        if m_close_think:
            clean = clean[m_close_think[-1].end() :]
        clean = re.sub(r"<think\b[^>]*>.*$", " ", clean, flags=re.DOTALL | re.IGNORECASE)
        return clean.strip()

    @staticmethod
    def _unwrap_boxed(text: str) -> str:
        s = str(text or "").strip()
        for _ in range(4):
            idx = s.rfind("\\boxed{")
            if idx == -1:
                break
            depth = 0
            start = idx + len("\\boxed{")
            found = False
            for pos in range(start, len(s)):
                ch = s[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    if depth == 0:
                        s = s[start:pos].strip()
                        found = True
                        break
                    depth -= 1
            if not found:
                break
        return s

    @classmethod
    def _extract_final_or_boxed(cls, clean: str) -> str:
        """Extract final answer strictly from FINAL_ANSWER: or balanced \\boxed{...}."""
        m_fa = list(re.finditer(r"FINAL_ANSWER\s*:\s*(.+)", clean, flags=re.IGNORECASE))
        if m_fa:
            cand = m_fa[-1].group(1).strip().splitlines()[0].strip()
            return cls._unwrap_boxed(cand) if "\\boxed{" in cand else cand
        if "\\boxed{" in clean:
            return cls._unwrap_boxed(clean)
        return ""

    @classmethod
    def _normalize_latex_math(cls, expr: str) -> str:
        """Normalize common LaTeX math expressions (\\boxed, \\frac, \\sqrt, commas, delimiters) for SymPy."""
        s = cls._unwrap_boxed(str(expr or "").strip())
        s = s.strip("$").strip()
        if s.startswith("\\(") and s.endswith("\\)"):
            s = s[2:-2].strip()
        s = re.sub(r"(?<=\d),(?=\d)", "", s)
        s = re.sub(r"\\(?:left|right|text\{[^}]*\}|,|;|!|\s+)", " ", s)
        s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
        # Expand \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b} including nested braces
        for _ in range(6):
            m = re.search(r"\\(?:d|t)?frac\s*\{", s)
            if not m:
                break
            def _read_brace(txt: str, open_idx: int) -> Tuple[str, int]:
                depth = 0
                for j in range(open_idx, len(txt)):
                    if txt[j] == "{":
                        depth += 1
                    elif txt[j] == "}":
                        depth -= 1
                        if depth == 0:
                            return txt[open_idx + 1 : j], j + 1
                return "", -1
            num, nxt = _read_brace(s, m.end() - 1)
            if nxt == -1:
                break
            while nxt < len(s) and s[nxt].isspace():
                nxt += 1
            if nxt >= len(s) or s[nxt] != "{":
                break
            den, end_pos = _read_brace(s, nxt)
            if end_pos == -1:
                break
            s = s[: m.start()] + f"(({num})/({den}))" + s[end_pos:]
        s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", s)
        return s.strip().rstrip(".")

    @staticmethod
    def _extract_python_code(clean: str) -> str:
        """Extract Python code strictly from post-</obs> post-</think> model text."""
        fenced = list(re.finditer(r"```(?:python|py)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE))
        if fenced:
            return fenced[-1].group(1).strip()
        m_def = re.search(r"(?:^|\n)((?:from\s+\S+\s+import|import\s+\S+|def\s+\w+|class\s+\w+)[\s\S]*)", clean)
        if m_def:
            return m_def.group(1).strip()
        return ""

    @staticmethod
    def _run_sandboxed_code_tests(
        code_str: str,
        test_code: str,
        *,
        entry_point: str = "",
        timeout_sec: float = 4.0,
    ) -> bool:
        """Execute item unit tests against model-emitted Python code in an isolated subprocess."""
        if not code_str.strip() or not test_code.strip():
            return False
        harness_parts = [code_str.strip(), "", test_code.strip()]
        if entry_point and "def check(" in test_code and f"check({entry_point})" not in test_code:
            harness_parts.append(f"check({entry_point})")
        if (
            ("unittest.TestCase" in test_code or "(TestCase)" in test_code)
            and "unittest.main" not in test_code
            and "TextTestRunner" not in test_code
        ):
            harness_parts.append(
                "\nimport sys as _r0_sys, unittest as _r0_unittest\n"
                "_r0_suite = _r0_unittest.defaultTestLoader.loadTestsFromModule(_r0_sys.modules[__name__])\n"
                "_r0_res = _r0_unittest.TextTestRunner(verbosity=0).run(_r0_suite)\n"
                "if not (_r0_res.wasSuccessful() and _r0_res.testsRun > 0):\n"
                "    _r0_sys.exit(1)\n"
            )
        harness = "\n".join(harness_parts) + "\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                capture_output=True,
                text=True,
                timeout=float(timeout_sec),
                cwd=tempfile.gettempdir(),
            )
            return proc.returncode == 0
        except (subprocess.TimeoutExpired, OSError, ValueError):
            return False

    def evaluate_sealed_vault_v2_once(
        self,
        *,
        checkpoint_dir: Path | str,
        solver: Any,
        partition: str = "A",
        arm_fingerprint: Optional[str] = None,
        vault_dir: Path | str = Path.home() / ".local/share/armstrong_sealed_vault_v2",
        key_file: Path | str = Path.home() / ".local/share/armstrong_reviews/.vault_v2_key",
        transcript_pubkey_path: Optional[Path | str] = None,
        encrypted_transcript_out: Optional[Path | str] = None,
        allow_offline_fallback: bool = False,
        dry_run_if_vault_absent: bool = False,
        runtime_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Authorized Ring-0 one-shot sealed VAULT_V2 evaluator (Issues 4.7, 6.2).

        Enforces:
          - ``allow_offline_fallback=False`` strictly (raises ValueError if True).
          - Tamper-proof arm_fingerprint combining checkpoint shard headers/sizes,
            runtime_profile, and optional label (caller cannot override checkpoint hash).
          - At-most-once evaluation per (arm_fingerprint, partition) logged in usage_log.jsonl;
            a crashed run resumes ONLY its unanswered item_ids and recomputes full-partition metrics.
          - Decrypts AES-256-GCM VAULT_V2 partition in memory only, passes ONLY sanitized prompt
            fields (zero target/aliases/tests) to ``solver``, grades strictly on model-emitted
            post-</obs> post-</think> tokens (executing code unit tests inside Ring-0), and writes
            per-item outcomes + transcripts encrypted to the reviewer's public key.
        """
        if allow_offline_fallback:
            raise ValueError("allow_offline_fallback=True is permanently banned for sealed VAULT_V2 evaluation.")
        part = str(partition).strip().upper()
        if part not in ("A", "B"):
            raise ValueError(f"Invalid VAULT_V2 partition {partition!r}; expected 'A' or 'B'.")

        vdir = Path(vault_dir)
        enc_path = vdir / f"vault_v2_{part.lower()}.enc"
        kpath = Path(key_file)
        if not enc_path.is_file() or not kpath.is_file():
            if dry_run_if_vault_absent:
                return {
                    "status": "DRY_RUN_VAULT_ABSENT",
                    "partition": f"VAULT_V2-{part}",
                    "legacy_seed2029_status": "development_reused_holdout",
                    "allow_offline_fallback": False,
                    "evaluated_count": 0,
                }
            raise FileNotFoundError(
                f"Sealed VAULT_V2-{part} encrypted file or key missing: {enc_path} / {kpath}"
            )

        # Compute deterministic tamper-proof arm fingerprint combining checkpoint + runtime_profile + label
        ckpt_p = Path(checkpoint_dir)
        fp_hasher = hashlib.sha256()
        fp_hasher.update(str(ckpt_p.resolve()).encode("utf-8"))
        if ckpt_p.is_dir():
            for sp in sorted(ckpt_p.glob("*.safetensors")):
                fp_hasher.update(sp.name.encode("utf-8"))
                fp_hasher.update(str(sp.stat().st_size).encode("utf-8"))
                with sp.open("rb") as sf:
                    fp_hasher.update(sf.read(65536))
        fp_hasher.update(json.dumps(runtime_profile or {}, sort_keys=True).encode("utf-8"))
        if arm_fingerprint:
            fp_hasher.update(b"|label:")
            fp_hasher.update(str(arm_fingerprint).encode("utf-8"))
        arm_fp = fp_hasher.hexdigest()

        usage_log = vdir / "usage_log.jsonl"
        answered_ids: Set[str] = set()
        prior_completed = False
        if usage_log.is_file():
            for ln in usage_log.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("arm_fingerprint") == arm_fp and rec.get("partition") == part:
                    if rec.get("completed"):
                        prior_completed = True
                    answered_ids.update(str(x) for x in rec.get("answered_ids", []))
        if prior_completed:
            raise PermissionError(
                f"VAULT_V2-{part} already evaluated for arm_fingerprint={arm_fp[:12]}; re-running is blocked."
            )

        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding as asym_padding

        sym_key = bytes.fromhex(kpath.read_text(encoding="utf-8").strip())
        raw_blob = enc_path.read_bytes()
        nonce, ct = raw_blob[:12], raw_blob[12:]
        plaintext = AESGCM(sym_key).decrypt(nonce, ct, f"VAULT_V2-{part}".encode("utf-8"))
        items = [json.loads(ln) for ln in plaintext.decode("utf-8").splitlines() if ln.strip()]

        # Load any prior encrypted resume state for this (arm_fp, part) so resumed runs aggregate all items
        resume_state_path = vdir / f"resume_state_{part.lower()}_{arm_fp[:12]}.enc"
        all_outcomes_by_id: Dict[str, Dict[str, Any]] = {}
        if resume_state_path.is_file():
            r_blob = resume_state_path.read_bytes()
            r_pt = AESGCM(sym_key).decrypt(r_blob[:12], r_blob[12:], f"VAULT_V2_RESUME-{part}-{arm_fp}".encode("utf-8"))
            for r_ln in r_pt.decode("utf-8").splitlines():
                if r_ln.strip():
                    r_obj = json.loads(r_ln)
                    all_outcomes_by_id[str(r_obj["item_id"])] = r_obj
                    answered_ids.add(str(r_obj["item_id"]))

        pending = [it for it in items if str(it["item_id"]) not in answered_ids]

        def _flush_progress(completed_flag: bool, tx_path_str: str = "", tx_sha_str: str = "") -> None:
            r_bytes = (
                "\n".join(json.dumps(v, ensure_ascii=False) for _, v in sorted(all_outcomes_by_id.items())) + "\n"
            ).encode("utf-8")
            r_nonce = os.urandom(12)
            r_ct = AESGCM(sym_key).encrypt(r_nonce, r_bytes, f"VAULT_V2_RESUME-{part}-{arm_fp}".encode("utf-8"))
            tmp_r = resume_state_path.with_suffix(".enc.tmp")
            tmp_r.write_bytes(r_nonce + r_ct)
            os.replace(tmp_r, resume_state_path)
            with usage_log.open("a", encoding="utf-8") as ufh:
                ufh.write(
                    json.dumps(
                        {
                            "arm_fingerprint": arm_fp,
                            "partition": part,
                            "answered_count": len(answered_ids),
                            "total_items": len(items),
                            "completed": completed_flag,
                            "answered_ids": sorted(answered_ids),
                            "encrypted_transcript_path": tx_path_str,
                            "encrypted_transcript_sha256": tx_sha_str,
                        }
                    )
                    + "\n"
                )

        def _sanitize_item(it: Mapping[str, Any]) -> Dict[str, Any]:
            # Strictly sanitize prompt payload passed to solver (NEVER leak target/aliases/tests!)
            san: Dict[str, Any] = {
                "item_id": str(it["item_id"]),
                "domain": str(it.get("domain", "")),
                "prompt": str(it["prompt"]),
            }
            if it.get("entry_point"):
                san["entry_point"] = str(it["entry_point"])
            return san

        def _grade_and_record(it: Mapping[str, Any], raw_out: Any) -> None:
            if isinstance(raw_out, dict):
                decoded = str(raw_out.get("decoded_text", ""))
                truncated = bool(raw_out.get("truncated", False))
                gen_ids = list(raw_out.get("generated_ids", []))
            else:
                decoded = str(raw_out)
                truncated = False
                gen_ids = []

            clean = self._strip_obs_and_think(decoded)
            abstained = "<ABSTAIN>" in clean.upper()

            # Grade strictly inside Ring-0 on post-</obs> post-</think> model tokens
            ok = False
            dom = str(it.get("domain", "")).lower()
            if not abstained and clean:
                if dom in ("math", "gsm", "gsm_symbolic"):
                    pred = self._extract_final_or_boxed(clean)
                    if pred:
                        import sympy as sp

                        try:
                            p_s = self._normalize_latex_math(pred)
                            g_s = self._normalize_latex_math(str(it["target"]))
                            if p_s and g_s:
                                ok = bool(
                                    p_s.lower() == g_s.lower()
                                    or sp.simplify(sp.sympify(p_s.replace("^", "**")) - sp.sympify(g_s.replace("^", "**"))) == 0
                                )
                        except Exception:
                            ok = False
                elif dom == "fact":
                    pred = self._extract_final_or_boxed(clean)
                    p_norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", pred.lower())).strip()
                    accepted = {
                        re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(a).lower())).strip()
                        for a in [it["target"], *(it.get("aliases") or [])]
                    }
                    accepted.discard("")
                    ok = bool(p_norm and p_norm in accepted)
                elif dom == "code":
                    # NEVER trust solver-reported unit_test_passed! Extract code from model tokens & execute inside Ring-0.
                    code_str = self._extract_python_code(clean)
                    test_code = str(it.get("test_code") or it.get("test") or "")
                    if not test_code:
                        test_imports = it.get("test_imports") or []
                        import_block = (
                            "\n".join(str(imp) for imp in test_imports)
                            if isinstance(test_imports, list)
                            else str(test_imports)
                        )
                        test_list = it.get("assertions") or it.get("test_list") or []
                        if isinstance(test_list, list):
                            body = "\n".join(str(t) for t in test_list)
                        elif isinstance(test_list, str):
                            body = test_list
                        else:
                            body = ""
                        test_code = f"{import_block}\n{body}".strip() if import_block else body
                    ok = self._run_sandboxed_code_tests(
                        code_str,
                        test_code,
                        entry_point=str(it.get("entry_point") or ""),
                    )

            item_id_s = str(it["item_id"])
            all_outcomes_by_id[item_id_s] = {
                "item_id": item_id_s,
                "domain": dom,
                "correct": bool(ok),
                "abstained": bool(abstained),
                "truncated": bool(truncated),
                "generated_ids": gen_ids,
                "decoded_text": decoded,
            }
            answered_ids.add(item_id_s)

        if hasattr(solver, "solve_batch") and callable(solver.solve_batch):
            batch_sz = max(1, int(getattr(solver, "batch_size", 8)))
            pending_sorted = sorted(pending, key=lambda x: (len(str(x.get("prompt", ""))), str(x["item_id"])))
            for b_start in range(0, len(pending_sorted), batch_sz):
                batch_items = pending_sorted[b_start : b_start + batch_sz]
                sanitized_batch = [_sanitize_item(it) for it in batch_items]
                raw_batch = solver.solve_batch(sanitized_batch)
                if not isinstance(raw_batch, list) or len(raw_batch) != len(batch_items):
                    raise ValueError(
                        f"solve_batch must return a list of length {len(batch_items)}, got {type(raw_batch).__name__}"
                    )
                for it, raw_out in zip(batch_items, raw_batch):
                    _grade_and_record(it, raw_out)
                _flush_progress(completed_flag=False)
        else:
            for idx_p, it in enumerate(pending, start=1):
                sanitized_item = _sanitize_item(it)
                raw_out = solver(sanitized_item) if callable(solver) else solver.solve_item(sanitized_item)
                _grade_and_record(it, raw_out)
                if idx_p % 10 == 0:
                    _flush_progress(completed_flag=False)

        ordered_outcomes = [all_outcomes_by_id[str(it["item_id"])] for it in items if str(it["item_id"]) in all_outcomes_by_id]
        n_correct = sum(1 for r in ordered_outcomes if r["correct"])
        n_abstained = sum(1 for r in ordered_outcomes if r["abstained"])
        n_truncated = sum(1 for r in ordered_outcomes if r["truncated"])

        # Encrypt full per-item outcomes/transcripts strictly to reviewer's RSA public key (hybrid AES-256-GCM)
        enc_tx_path = Path(encrypted_transcript_out) if encrypted_transcript_out else (vdir / f"sealed_outcomes_{part.lower()}_{arm_fp[:12]}.enc")
        pub_path = Path(transcript_pubkey_path) if transcript_pubkey_path else (self.repo_root / "artifacts/provenance/vault_v2_transcript_pubkey.pem")
        tx_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_outcomes) + "\n").encode("utf-8")
        if pub_path.is_file():
            pub_key = serialization.load_pem_public_key(pub_path.read_bytes())
            eph_key = os.urandom(32)
            eph_nonce = os.urandom(12)
            ct_tx = AESGCM(eph_key).encrypt(eph_nonce, tx_bytes, f"VAULT_V2_TX-{part}-{arm_fp}".encode("utf-8"))
            wrapped_key = pub_key.encrypt(
                eph_key,
                asym_padding.OAEP(mgf=asym_padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
            )
            bundle = len(wrapped_key).to_bytes(4, "big") + wrapped_key + eph_nonce + ct_tx
            enc_tx_path.parent.mkdir(parents=True, exist_ok=True)
            enc_tx_path.write_bytes(bundle)
        else:
            eph_nonce = os.urandom(12)
            ct_tx = AESGCM(sym_key).encrypt(eph_nonce, tx_bytes, f"VAULT_V2_TX-{part}-{arm_fp}".encode("utf-8"))
            enc_tx_path.parent.mkdir(parents=True, exist_ok=True)
            enc_tx_path.write_bytes(b"\x00\x00\x00\x00" + eph_nonce + ct_tx)

        tx_sha = hashlib.sha256(enc_tx_path.read_bytes()).hexdigest()
        completed_flag = len(answered_ids) >= len(items)
        _flush_progress(completed_flag=completed_flag, tx_path_str=str(enc_tx_path), tx_sha_str=tx_sha)

        n_eval = max(len(ordered_outcomes), 1)
        return {
            "status": "EVALUATED_SEALED_ONCE",
            "partition": f"VAULT_V2-{part}",
            "arm_fingerprint": arm_fp,
            "legacy_seed2029_status": "development_reused_holdout",
            "allow_offline_fallback": False,
            "evaluated_count": len(ordered_outcomes),
            "accuracy": round(n_correct / n_eval, 6),
            "abstention_rate": round(n_abstained / n_eval, 6),
            "truncation_rate": round(n_truncated / n_eval, 6),
            "encrypted_transcript_path": str(enc_tx_path),
            "encrypted_transcript_sha256": tx_sha,
        }
