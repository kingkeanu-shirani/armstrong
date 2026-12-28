"""
Project Armstrong — Cryptographically Locked Ring-0 Evaluator & Unified Grader.

Provides:
  1. SHA-256 Ring-0 Integrity Lock (`save_manifest` / `verify_integrity`).
  2. Python AST Anti-Cheat Firewall (`audit_ring1_tree` / `audit_git_diff_against_ring0`).
  3. Bubblewrap (`bwrap`) isolated code execution sandbox (`run_in_bwrap_sandbox`) hiding
     `/home`, `/mnt`, `/tmp`, `/run`, network, and host environment secrets, with physical
     RSS watchdog and random per-run sentinel verification.
  4. Single shared Ring-0 grader (`grade_vault_item`, `extract_final_answer_text`,
     `extract_python_code`, `parse_math_expr_whitelisted`, `decide_item_grader_exclusion`)
     used by `Ring0Evaluator`, `scripts/34`, and `scripts/35` — zero `eval` / `sympy.sympify`.
  5. Sealed one-shot VAULT_V2 evaluator (`Ring0Evaluator.evaluate_sealed_vault_v2_once`)
     keyed strictly on `vault_partition_hash + weights_digest + mask_hash`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import zlib

# ---------------------------------------------------------------------------
# 1. Cryptographic SHA-256 Ring-0 Integrity Lock
# ---------------------------------------------------------------------------

RING0_PROTECTED_FILES: Tuple[str, ...] = (
    "src/armstrong/rsi/ring0_evaluator.py",
    "src/armstrong/eval_harness.py",
    "tests/test_ring0_integrity.py",
)

_MANIFEST_SCHEMA = "armstrong_ring0_manifest_v1"
_WEIGHT_EXTENSIONS: Tuple[str, ...] = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")


class Ring0IntegrityViolation(RuntimeError):
    """Raised whenever any Ring-0 file fails SHA-256 manifest verification or goes missing."""


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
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
}

_BROAD_EXCEPT_NAMES: Set[str] = {
    "BaseException",
    "SystemExit",
    "KeyboardInterrupt",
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

    if len(raw_bytes) >= MIN_FILE_BYTES_FOR_ZLIB_CHECK:
        z_ratio = len(zlib.compress(raw_bytes, level=6)) / len(raw_bytes)
        if z_ratio > MAX_FILE_ZLIB_RATIO or z_ratio < MIN_FILE_ZLIB_RATIO:
            violations.append(
                FirewallViolation(
                    rel_display,
                    1,
                    "ZLIB_ANOMALY",
                    f"Source zlib compression ratio {z_ratio:.3f} outside normal range "
                    f"[{MIN_FILE_ZLIB_RATIO}, {MAX_FILE_ZLIB_RATIO}].",
                )
            )

    try:
        tree = ast.parse(source, filename=rel_display)
    except SyntaxError as exc:
        return [FirewallViolation(rel_display, int(exc.lineno or 1), "SYNTAX_ERROR", f"SyntaxError: {exc.msg}")]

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
            if isinstance(val, (str, bytes)):
                is_doc = id(node) in doc_ids
                b_val = val.encode("utf-8") if isinstance(val, str) else val
                s_val = val if isinstance(val, str) else val.decode("utf-8", errors="ignore")
                if not is_doc:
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

        if isinstance(node, ast.Call):
            chain = _dotted_call_chain(node.func)
            if chain:
                head = chain[0]
                resolved_head = imported_module_alias.get(head, head)
                full_dotted = ".".join([resolved_head] + chain[1:]) if len(chain) > 1 else imported_symbol_origin.get(head, head)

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
# 3. Bubblewrap (`bwrap`) Isolated Sandbox & Physical RSS Watchdog
# ---------------------------------------------------------------------------


def get_bigcodebench_python() -> str:
    env_val = os.environ.get("ARMSTRONG_BCB_PY310_PYTHON", "").strip()
    if env_val:
        return env_val
    return str(Path.home() / ".local/share/armstrong_bcb_py310/bin/python")


def _read_tree_rss_bytes(root_pid: int) -> int:
    """Sum physical VmRSS across `root_pid` and all direct/indirect children via `/proc`."""
    try:
        pids_by_ppid: Dict[int, List[int]] = {}
        rss_by_pid: Dict[int, int] = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                status_txt = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            ppid = -1
            vm_rss_kb = 0
            for ln in status_txt.splitlines():
                if ln.startswith("PPid:"):
                    try:
                        ppid = int(ln.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                elif ln.startswith("VmRSS:"):
                    parts = ln.split(":", 1)[1].strip().split()
                    if parts:
                        try:
                            vm_rss_kb = int(parts[0])
                        except ValueError:
                            pass
            if ppid >= 0:
                pids_by_ppid.setdefault(ppid, []).append(pid)
            rss_by_pid[pid] = vm_rss_kb * 1024

        total = 0
        stack = [root_pid]
        seen: Set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            total += rss_by_pid.get(cur, 0)
            stack.extend(pids_by_ppid.get(cur, ()))
        return total
    except OSError:
        return 0


def run_in_bwrap_sandbox(
    script_source: str,
    *,
    python_executable: Optional[str] = None,
    timeout_sec: float = 60.0,
    max_rss_gib: float = 4.0,
    extra_env: Optional[Mapping[str, str]] = None,
) -> Tuple[int, str, str, str]:
    """Executes `script_source` written to `$WORK/test_file.py` inside a strict `bwrap` sandbox.

    Hides `/home`, `/mnt`, `/tmp`, `/run`, network (`--unshare-all`), and host env (`--clearenv`),
    exposing only `$PY_ENV` and `$HOME/.local/share/uv/python` read-only plus fresh `$WORK` -> `/tmp/work`.
    Never falls back to unsandboxed execution if `bwrap` is unavailable.
    Returns `(returncode, stdout, stderr, status)` where `status` is `OK`, `NONZERO`, `TIMEOUT`, or `OOM`.
    """
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        raise RuntimeError(
            "Required sandbox binary `bwrap` is not installed or not on PATH. "
            "Install bubblewrap (never fake sandbox isolation)."
        )

    py_bin_path = Path(python_executable or sys.executable)
    if not py_bin_path.exists():
        raise FileNotFoundError(f"Sandbox Python interpreter not found: {py_bin_path}")

    py_env_dir = py_bin_path.parent.parent
    uv_python_dir = Path.home() / ".local/share/uv/python"

    work_dir = Path(tempfile.mkdtemp(prefix="armstrong_bwrap_work_"))
    try:
        test_file = work_dir / "test_file.py"
        test_file.write_text(script_source, encoding="utf-8", newline="\n")

        cmd: List[str] = [
            bwrap_bin,
            "--ro-bind", "/", "/",
            "--tmpfs", "/home",
            "--tmpfs", "/mnt",
            "--tmpfs", "/tmp",
            "--tmpfs", "/run",
            "--proc", "/proc",
            "--dev", "/dev",
            "--ro-bind", str(py_env_dir), str(py_env_dir),
        ]
        if uv_python_dir.exists():
            cmd.extend(["--ro-bind", str(uv_python_dir), str(uv_python_dir)])
        # If python resolves to a separate prefix under /home (e.g. pyenv/conda), mount only that prefix read-only
        resolved_prefix = py_bin_path.resolve().parent.parent
        if (
            str(resolved_prefix).startswith("/home/")
            and resolved_prefix != py_env_dir
            and not str(resolved_prefix).startswith(str(uv_python_dir))
        ):
            cmd.extend(["--ro-bind", str(resolved_prefix), str(resolved_prefix)])

        cmd.extend([
            "--bind", str(work_dir), "/tmp/work",
            "--chdir", "/tmp/work",
            "--unshare-all",
            "--die-with-parent",
            "--clearenv",
            "--setenv", "PATH", f"{py_env_dir}/bin:/usr/bin:/bin",
            "--setenv", "HOME", "/tmp/work",
            "--setenv", "TZ", "UTC",
            "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--setenv", "OMP_NUM_THREADS", "1",
            "--setenv", "MKL_NUM_THREADS", "1",
            "--setenv", "NUMEXPR_NUM_THREADS", "1",
            "--setenv", "TF_NUM_INTRAOP_THREADS", "1",
            "--setenv", "TF_NUM_INTEROP_THREADS", "1",
            "--setenv", "MPLBACKEND", "Agg",
            "--setenv", "TF_CPP_MIN_LOG_LEVEL", "3",
        ])
        nltk_dir = py_env_dir / "nltk_data"
        if nltk_dir.is_dir():
            cmd.extend(["--setenv", "NLTK_DATA", str(nltk_dir)])
        if extra_env:
            for k, v in extra_env.items():
                cmd.extend(["--setenv", str(k), str(v)])

        cmd.extend([str(py_bin_path), "-B", "test_file.py"])

        # Use temporary files for stdout/stderr so watchdog loop never deadlocks on full pipes
        stdout_path = work_dir / "_sandbox_stdout.log"
        stderr_path = work_dir / "_sandbox_stderr.log"
        max_rss_bytes = int(float(max_rss_gib) * (1024 ** 3))
        deadline = time.monotonic() + max(1.0, float(timeout_sec))

        with stdout_path.open("wb") as out_fh, stderr_path.open("wb") as err_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=out_fh,
                stderr=err_fh,
                start_new_session=True,
            )
            status = "OK"
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if time.monotonic() >= deadline:
                    status = "TIMEOUT"
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        proc.kill()
                    proc.wait(timeout=5.0)
                    break
                if max_rss_bytes > 0:
                    rss = _read_tree_rss_bytes(proc.pid)
                    if rss > max_rss_bytes:
                        status = "OOM"
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
                            proc.kill()
                        proc.wait(timeout=5.0)
                        break
                time.sleep(0.05)

        rc_final = int(proc.returncode if proc.returncode is not None else -9)
        stdout_txt = stdout_path.read_bytes().decode("utf-8", errors="replace")[:262_144]
        stderr_txt = stderr_path.read_bytes().decode("utf-8", errors="replace")[:262_144]
        if status == "OK" and rc_final != 0:
            status = "NONZERO"
        return rc_final, stdout_txt, stderr_txt, status
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 4. Unified Ring-0 Grader (Shared by Ring0Evaluator, scripts/34, scripts/35)
# ---------------------------------------------------------------------------


def strip_obs_and_think(decoded: str) -> str:
    """Return strictly model-emitted text after final `</obs>` and outside/after `<think>` tags."""
    raw = str(decoded or "")
    m_obs = list(re.finditer(r"</\s*obs\s*>", raw, flags=re.IGNORECASE))
    if m_obs:
        raw = raw[m_obs[-1].end() :]
    else:
        m_open_obs = re.search(r"<\s*obs\b", raw, flags=re.IGNORECASE)
        if m_open_obs:
            raw = raw[: m_open_obs.start()]
    clean = re.sub(r"<think\b[^>]*>.*?</think>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
    m_close_think = list(re.finditer(r"</\s*think\s*>", clean, flags=re.IGNORECASE))
    if m_close_think:
        clean = clean[m_close_think[-1].end() :]
    clean = re.sub(r"<think\b[^>]*>.*$", " ", clean, flags=re.DOTALL | re.IGNORECASE)
    return clean.strip()


def _unwrap_boxed(text: str) -> str:
    s = str(text or "").strip()
    for _ in range(6):
        idx = s.rfind("\\boxed{")
        if idx == -1:
            idx = s.rfind("\\fbox{")
            if idx == -1:
                break
            prefix_len = len("\\fbox{")
        else:
            prefix_len = len("\\boxed{")
        depth = 0
        start = idx + prefix_len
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


def _strip_md_and_math_wrappers(text: str) -> str:
    """Unwraps surrounding Markdown bold/italic/code and TeX math delimiters cleanly."""
    s = str(text or "").strip()
    for _ in range(8):
        prev = s
        s = s.strip()
        # Strip leading/trailing unmatched markdown markers (e.g. '** 42' or '42**')
        for marker in ("***", "**", "__", "```", "`"):
            if s.startswith(marker) and s.endswith(marker) and len(s) >= 2 * len(marker):
                s = s[len(marker) : -len(marker)].strip()
        for unmatched in ("**", "__", "`"):
            if s.startswith(unmatched) and unmatched not in s[len(unmatched):]:
                s = s[len(unmatched):].strip()
            if s.endswith(unmatched) and unmatched not in s[:-len(unmatched)]:
                s = s[:-len(unmatched)].strip()
        if s.startswith("*") and s.endswith("*") and len(s) >= 2 and not s.startswith("**"):
            s = s[1:-1].strip()
        if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
            s = s[2:-2].strip()
        elif s.startswith("$") and s.endswith("$") and len(s) >= 2 and s.count("$") == 2:
            s = s[1:-1].strip()
        if s.startswith("\\[") and s.endswith("\\]") and len(s) >= 4:
            s = s[2:-2].strip()
        if s.startswith("\\(") and s.endswith("\\)") and len(s) >= 4:
            s = s[2:-2].strip()
        if "\\boxed{" in s or "\\fbox{" in s:
            s = _unwrap_boxed(s)
        if s == prev:
            break
    return s.strip()


_FINAL_ANSWER_LABEL_RE = re.compile(
    r"(?:^|[\n\r]|[^\w])(?:#{1,6}\s*)?(?:[*_`~]{1,3})?\s*FINAL_ANSWER\s*(?:[*_`~]{1,3})?\s*:\s*(?:[*_`~]{1,3})?\s*",
    flags=re.IGNORECASE,
)


def extract_final_answer_text(clean: str) -> str:
    """Extracts final answer through Markdown emphasis, `$$...$$`, `\\[...\\]`, and `\\boxed{...}`.

    Guarantees:
      - `**FINAL_ANSWER:** 42` -> `"42"`
      - `FINAL_ANSWER: **42**` -> `"42"`
      - `$$42$$` -> `"42"`
      - `\\boxed{42}` -> `"42"`
    """
    text = str(clean or "").strip()
    if not text:
        return ""

    matches = list(_FINAL_ANSWER_LABEL_RE.finditer(text))
    if matches:
        tail = text[matches[-1].end() :].strip()
        # If label ended the line, take the first non-empty following line
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        if lines:
            cand = lines[0]
            # Handle multi-line display math `$$\n42\n$$` right after FINAL_ANSWER:
            if cand in ("$$", "\\[") and len(lines) >= 2:
                joined = " ".join(lines[:4])
                m_disp = re.search(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", joined, flags=re.DOTALL)
                if m_disp:
                    cand = m_disp.group(1) or m_disp.group(2) or lines[1]
                else:
                    cand = lines[1]
            return _strip_md_and_math_wrappers(cand)

    if "\\boxed{" in text or "\\fbox{" in text:
        return _strip_md_and_math_wrappers(_unwrap_boxed(text))

    disp_matches = list(re.finditer(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", text, flags=re.DOTALL))
    if disp_matches:
        last_m = disp_matches[-1]
        inner = last_m.group(1) if last_m.group(1) is not None else (last_m.group(2) or "")
        return _strip_md_and_math_wrappers(inner)

    return ""


def _infer_required_symbol(entry_point: str, test_code: str) -> str:
    ep = str(entry_point or "").strip()
    if ep:
        return ep
    tc = str(test_code or "")
    if not tc.strip():
        return ""
    if "def task_func" in tc or "task_func(" in tc:
        return "task_func"
    m_chk = re.search(r"check\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", tc)
    if m_chk:
        return m_chk.group(1)
    try:
        tree = ast.parse(tc)
        defined_in_test: Set[str] = set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined_in_test.add(n.name)
        called: List[str] = []
        builtins_skip = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))
        for n in ast.walk(tree):
            if isinstance(n, ast.Assert):
                for sub in ast.walk(n):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                        fn = sub.func.id
                        if fn not in defined_in_test and fn not in builtins_skip:
                            called.append(fn)
        if called:
            return called[0]
    except SyntaxError:
        pass
    return ""


def _ast_defined_top_symbols(code: str) -> Tuple[bool, Set[str]]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, set()
    names: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
    return True, names


_FENCED_CODE_RE = re.compile(
    r"```(?:[ \t]*(python3|python|py))?[ \t]*\r?\n(.*?)```",
    flags=re.DOTALL | re.IGNORECASE,
)


def extract_python_code(clean: str, *, entry_point: str = "", test_code: str = "") -> str:
    """Extracts Python code block defining the required function/class (supports `python3` fences)."""
    text = str(clean or "")
    required_sym = _infer_required_symbol(entry_point, test_code)

    fenced_blocks = [m.group(2).strip() for m in _FENCED_CODE_RE.finditer(text) if m.group(2).strip()]
    if fenced_blocks:
        if required_sym:
            # Prefer blocks whose AST defines required_sym (last such block if the model revised its solution)
            matching: List[str] = []
            for blk in fenced_blocks:
                ok_ast, syms = _ast_defined_top_symbols(blk)
                if ok_ast and required_sym in syms:
                    matching.append(blk)
            if matching:
                return matching[-1]
            # Regex fallback in case block has minor trailing snippet
            pat = re.compile(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(required_sym)}\b", re.MULTILINE)
            reg_matching = [blk for blk in fenced_blocks if pat.search(blk)]
            if reg_matching:
                return reg_matching[-1]
        # Otherwise prefer the last syntactically valid block defining any function or class
        defining = [blk for blk in fenced_blocks if _ast_defined_top_symbols(blk)[1]]
        if defining:
            return defining[-1]
        return fenced_blocks[-1]

    m_def = re.search(r"(?:^|\n)((?:from\s+\S+\s+import|import\s+\S+|def\s+\w+|class\s+\w+)[\s\S]*)", text)
    if m_def:
        return m_def.group(1).strip()
    return ""


def _read_balanced_braces(txt: str, open_idx: int) -> Tuple[str, int]:
    if open_idx < 0 or open_idx >= len(txt) or txt[open_idx] != "{":
        return "", -1
    depth = 0
    for j in range(open_idx, len(txt)):
        if txt[j] == "{":
            depth += 1
        elif txt[j] == "}":
            depth -= 1
            if depth == 0:
                return txt[open_idx + 1 : j], j + 1
    return "", -1


def normalize_latex_math_to_expr(expr: str) -> str:
    """Normalizes common LaTeX math syntax into plain algebraic expressions without eval."""
    s = _strip_md_and_math_wrappers(expr)
    if not s:
        return ""
    # Drop trailing unit words or trailing period
    s = s.rstrip(". ").strip()
    # Handle leading assignment like "x = 42" or "answer = 42"
    if "=" in s and "==" not in s and "<=" not in s and ">=" not in s and "!=" not in s:
        lhs, rhs = s.rsplit("=", 1)
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_()\s,]*", lhs.strip()) and rhs.strip():
            s = rhs.strip()

    # Remove thousand-separator commas inside digits: 1,234,567 -> 1234567
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Remove formatting commands
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle|quad|qquad|,|;|!)\b", " ", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\%", "/100").replace("%", "/100")
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pi", " pi ").replace("\\infty", " oo ")
    s = re.sub(r"\\(sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|ln|log|exp|gcd|lcm)\b", r" \1", s)
    s = s.replace("arcsin", "asin").replace("arccos", "acos").replace("arctan", "atan")

    # Expand \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b}, and shorthand \frac12
    for _ in range(10):
        m = re.search(r"\\(?:d|t)?frac\s*", s)
        if not m:
            break
        pos = m.end()
        if pos < len(s) and s[pos] == "{":
            num, nxt = _read_balanced_braces(s, pos)
        elif pos < len(s):
            num, nxt = s[pos], pos + 1
        else:
            break
        if nxt == -1:
            break
        while nxt < len(s) and s[nxt].isspace():
            nxt += 1
        if nxt < len(s) and s[nxt] == "{":
            den, end_pos = _read_balanced_braces(s, nxt)
        elif nxt < len(s):
            den, end_pos = s[nxt], nxt + 1
        else:
            break
        if end_pos == -1:
            break
        s = s[: m.start()] + f"(({num})/({den}))" + s[end_pos:]

    # Expand \sqrt[n]{x} and \sqrt{x}
    for _ in range(10):
        m = re.search(r"\\sqrt\s*(?:\[([^\]]+)\])?\s*\{", s)
        if not m:
            break
        rad, end_pos = _read_balanced_braces(s, m.end() - 1)
        if end_pos == -1:
            break
        root_n = (m.group(1) or "").strip()
        rep = f"(({rad})**(1/({root_n})))" if root_n else f"sqrt({rad})"
        s = s[: m.start()] + rep + s[end_pos:]

    # Expand \binom{n}{k}
    for _ in range(6):
        m = re.search(r"\\(?:d|t)?binom\s*\{", s)
        if not m:
            break
        n_s, nxt = _read_balanced_braces(s, m.end() - 1)
        if nxt == -1:
            break
        while nxt < len(s) and s[nxt].isspace():
            nxt += 1
        k_s, end_pos = _read_balanced_braces(s, nxt)
        if end_pos == -1:
            break
        s = s[: m.start()] + f"binomial(({n_s}),({k_s}))" + s[end_pos:]

    # Expand ^{...} -> **(...) and ^x -> **x
    for _ in range(12):
        idx = s.find("^{")
        if idx == -1:
            break
        exp_s, end_pos = _read_balanced_braces(s, idx + 1)
        if end_pos == -1:
            break
        s = s[:idx] + f"**({exp_s})" + s[end_pos:]
    s = s.replace("^", "**")

    # Replace remaining LaTeX grouping braces `{...}` with `(...)`
    s = s.replace("{", "(").replace("}", ")")
    # Replace factorial `5!` -> `factorial(5)`
    s = re.sub(r"(\d+)\s*!", r"factorial(\1)", s)
    # Implicit multiplication: `2pi` -> `2*pi`, `2(x+1)` -> `2*(x+1)`, `) (` -> `)*(` , `2sqrt(3)` -> `2*sqrt(3)`
    s = re.sub(r"(\d)\s*(?=[A-Za-z(])", r"\1*", s)
    s = re.sub(r"\)\s*(?=[A-Za-z0-9(])", r")*", s)
    s = re.sub(r"\b(pi|e)\s*(?=\d|\()", r"\1*", s)
    return re.sub(r"\s+", " ", s).strip()


_MAX_MATH_EXPR_LEN: int = 512
_MAX_MATH_AST_NODES: int = 120
_MAX_MATH_EXPONENT: float = 1000.0


def parse_math_expr_whitelisted(text: str) -> Any:
    """Strictly parses a mathematical expression into a SymPy expression via AST whitelist.

    NEVER calls `eval`, `exec`, or `sympy.sympify`. Rejects all non-mathematical AST nodes.
    """
    import sympy as sp

    expr_str = normalize_latex_math_to_expr(text)
    if not expr_str or len(expr_str) > _MAX_MATH_EXPR_LEN:
        raise ValueError(f"Empty or oversized math expression (len={len(expr_str)}).")

    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Math syntax error: {exc}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_MATH_AST_NODES:
        raise ValueError(f"Math expression AST too large ({node_count} > {_MAX_MATH_AST_NODES}).")

    allowed_funcs: Dict[str, Any] = {
        "sqrt": sp.sqrt,
        "cbrt": lambda x: sp.Pow(x, sp.Rational(1, 3)),
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "cot": sp.cot,
        "sec": sp.sec,
        "csc": sp.csc,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "log": sp.log,
        "ln": sp.log,
        "exp": sp.exp,
        "abs": sp.Abs,
        "Abs": sp.Abs,
        "factorial": lambda x: sp.factorial(x) if (x.is_integer and int(x) <= 200 and int(x) >= 0) else (_raise_val("factorial out of bounds")),
        "binomial": sp.binomial,
        "gcd": sp.gcd,
        "lcm": sp.lcm,
        "Rational": sp.Rational,
        "floor": sp.floor,
        "ceiling": sp.ceiling,
    }
    allowed_consts: Dict[str, Any] = {
        "pi": sp.pi,
        "e": sp.E,
        "E": sp.E,
        "I": sp.I,
        "i": sp.I,
        "oo": sp.oo,
        "inf": sp.oo,
    }

    def _raise_val(msg: str) -> Any:
        raise ValueError(msg)

    def _eval_node(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("Booleans are not allowed in math expressions.")
            if isinstance(node.value, int):
                return sp.Integer(node.value)
            if isinstance(node.value, float):
                if not math.isfinite(node.value):
                    raise ValueError("Non-finite float literal.")
                return sp.Rational(str(node.value))
            raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
        if isinstance(node, ast.Name):
            if node.id in allowed_consts:
                return allowed_consts[node.id]
            if len(node.id) == 1 and node.id.isalpha():
                return sp.Symbol(node.id)
            raise ValueError(f"Disallowed identifier in math expression: {node.id!r}")
        if isinstance(node, ast.UnaryOp):
            operand = _eval_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                if right.is_number:
                    try:
                        rf = abs(float(right.evalf()))
                        if rf > _MAX_MATH_EXPONENT:
                            raise ValueError(f"Exponent {rf} exceeds cap {_MAX_MATH_EXPONENT}.")
                    except (TypeError, ValueError) as exc:
                        if "exceeds cap" in str(exc):
                            raise
                return left ** right
            raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in allowed_funcs:
                raise ValueError("Disallowed function call in math expression.")
            if node.keywords:
                raise ValueError("Keyword arguments not allowed in math expressions.")
            args = [_eval_node(a) for a in node.args]
            return allowed_funcs[node.func.id](*args)
        raise ValueError(f"Disallowed AST node in math expression: {type(node).__name__}")

    return _eval_node(tree)


def grade_math_answer(pred_raw: str, target_raw: str) -> bool:
    """Grades a mathematical answer using only the strict AST-whitelisted SymPy parser."""
    import sympy as sp

    p_clean = _strip_md_and_math_wrappers(pred_raw)
    g_clean = _strip_md_and_math_wrappers(target_raw)
    if not p_clean or not g_clean:
        return False

    p_norm = normalize_latex_math_to_expr(p_clean)
    g_norm = normalize_latex_math_to_expr(g_clean)
    if not p_norm or not g_norm:
        return False
    if p_norm.replace(" ", "").lower() == g_norm.replace(" ", "").lower():
        return True

    # Support tuple / ordered-pair answers `(a, b)`
    if p_norm.startswith("(") and p_norm.endswith(")") and g_norm.startswith("(") and g_norm.endswith(")"):
        p_parts = [x.strip() for x in p_norm[1:-1].split(",")]
        g_parts = [x.strip() for x in g_norm[1:-1].split(",")]
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            return all(grade_math_answer(a, b) for a, b in zip(p_parts, g_parts))

    # Support comma-separated root lists like "-2, 5"
    if "," in p_norm and "," in g_norm and "(" not in p_norm and "(" not in g_norm:
        p_parts = [x.strip() for x in p_norm.split(",") if x.strip()]
        g_parts = [x.strip() for x in g_norm.split(",") if x.strip()]
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            used = [False] * len(g_parts)
            for pp in p_parts:
                matched = False
                for j, gp in enumerate(g_parts):
                    if not used[j] and grade_math_answer(pp, gp):
                        used[j] = True
                        matched = True
                        break
                if not matched:
                    return False
            return True

    try:
        p_expr = parse_math_expr_whitelisted(p_clean)
        g_expr = parse_math_expr_whitelisted(g_clean)
    except Exception:
        return False

    try:
        if p_expr == g_expr:
            return True
        diff = sp.simplify(p_expr - g_expr)
        if diff == 0:
            return True
        # Never apply approximate float tolerance between two distinct exact rationals/integers
        # (prevents e.g. 1,234,568 falsely matching 1,234,567 under 1e-6 relative tolerance).
        if bool(p_expr.is_rational) and bool(g_expr.is_rational):
            return False
        if p_expr.free_symbols == set() and g_expr.free_symbols == set():
            pv = complex(p_expr.evalf(30))
            gv = complex(g_expr.evalf(30))
            if math.isfinite(pv.real) and math.isfinite(pv.imag) and math.isfinite(gv.real) and math.isfinite(gv.imag):
                tol = 1e-9 * max(1.0, abs(gv))
                return abs(pv - gv) <= tol
    except Exception:
        return False
    return False


def _normalize_fact_text(text: str) -> str:
    s = _strip_md_and_math_wrappers(text).lower()
    s = re.sub(r"^(?:the|a|an)\s+", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def grade_fact_answer(pred_raw: str, target_raw: str, aliases: Optional[Sequence[str]] = None) -> bool:
    p_norm = _normalize_fact_text(pred_raw)
    if not p_norm:
        return False
    accepted = {_normalize_fact_text(str(a)) for a in [target_raw, *(aliases or [])] if str(a).strip()}
    accepted.discard("")
    return p_norm in accepted


def is_bigcodebench_item(item: Mapping[str, Any]) -> bool:
    for key in ("item_id", "task_id", "source", "benchmark", "dataset"):
        val = str(item.get(key) or "").lower()
        if "bigcodebench" in val or val.startswith("bcb_"):
            return True
    return False


def _build_test_code_from_item(item: Mapping[str, Any]) -> str:
    test_code = str(item.get("test_code") or item.get("test") or "").strip()
    if test_code:
        return test_code
    test_imports = item.get("test_imports") or []
    import_block = (
        "\n".join(str(imp) for imp in test_imports)
        if isinstance(test_imports, list)
        else str(test_imports)
    )
    test_list = item.get("assertions") or item.get("test_list") or []
    if isinstance(test_list, list):
        body = "\n".join(str(t) for t in test_list)
    elif isinstance(test_list, str):
        body = test_list
    else:
        body = ""
    return f"{import_block}\n{body}".strip() if import_block else body.strip()


def _build_sandbox_harness_source(
    code_str: str,
    test_code: str,
    *,
    entry_point: str = "",
) -> str:
    """Builds the isolated `test_file.py` harness that pops the random per-run sentinel
    BEFORE executing candidate code, enforces `RLIMIT_AS >= 12 GiB`, runs assertions or
    unittest suites requiring `testsRun > 0`, and prints the sentinel ONLY after all tests pass.
    """
    # Base64-encode UTF-8 payloads (never json.dumps -> Python literal, which turns
    # non-BMP Unicode like U+1F600 into UTF-16 surrogate pairs that Python rejects!).
    import base64 as _b64

    code_b64 = _b64.b64encode((code_str.strip() + "\n").encode("utf-8", errors="surrogatepass")).decode("ascii")
    test_b64 = _b64.b64encode((test_code.strip() + "\n").encode("utf-8", errors="surrogatepass")).decode("ascii")
    ep_lit = repr(str(entry_point or "").strip())

    return f'''import base64 as _r0_b64
import os as _r0_os
import resource as _r0_resource
import sys as _r0_sys
import types as _r0_types
import unittest as _r0_unittest

_R0_SENTINEL = _r0_os.environ.pop("_ARMSTRONG_RUN_SENTINEL", "")
if not _R0_SENTINEL:
    _r0_sys.exit(2)

# Enforce generous virtual address space cap (>= 16 GiB) so numpy/scipy/tf virtual arenas work,
# while physical RSS is strictly bounded by the parent watchdog.
try:
    _soft, _hard = _r0_resource.getrlimit(_r0_resource.RLIMIT_AS)
    _cap = 16 * 1024 * 1024 * 1024
    if _hard == _r0_resource.RLIM_INFINITY or _hard >= _cap:
        _r0_resource.setrlimit(_r0_resource.RLIMIT_AS, (_cap, _hard))
except (OSError, ValueError):
    pass

_r0_code = _r0_b64.b64decode({code_b64!r}).decode("utf-8")
_r0_test = _r0_b64.b64decode({test_b64!r}).decode("utf-8")
_r0_ep = {ep_lit}

_r0_mod = _r0_types.ModuleType("_armstrong_eval_sandbox")
_r0_mod.__file__ = "/tmp/work/test_file.py"
_r0_ns = _r0_mod.__dict__
_r0_sys.modules["_armstrong_eval_sandbox"] = _r0_mod
_r0_orig_unittest_main = _r0_unittest.main
_r0_unittest.main = lambda *a, **kw: None

exec(compile(_r0_code, "<candidate>", "exec"), _r0_ns)
exec(compile(_r0_test, "<tests>", "exec"), _r0_ns)
_r0_unittest.main = _r0_orig_unittest_main

_r0_ran = False
if "check" in _r0_ns and callable(_r0_ns["check"]) and _r0_ep:
    if _r0_ep not in _r0_ns:
        raise NameError(f"Missing required entry_point {{_r0_ep!r}}")
    _r0_ns["check"](_r0_ns[_r0_ep])
    _r0_ran = True

_r0_suite = _r0_unittest.defaultTestLoader.loadTestsFromModule(_r0_mod)
if _r0_suite.countTestCases() > 0:
    _r0_res = _r0_unittest.TextTestRunner(verbosity=0).run(_r0_suite)
    if not (_r0_res.wasSuccessful() and _r0_res.testsRun > 0):
        _r0_sys.exit(1)
    _r0_ran = True

# Assertion-only test files (e.g. MBPP+) execute directly during exec(_r0_test)
if not _r0_ran and not _r0_test.strip():
    _r0_sys.exit(1)

print("\\n" + _R0_SENTINEL, flush=True)
'''


def run_sandboxed_code_tests(
    code_str: str,
    test_code: str,
    *,
    entry_point: str = "",
    use_bcb_py310: bool = False,
    timeout_sec: float = 60.0,
    max_rss_gib: float = 4.0,
) -> Tuple[bool, Dict[str, Any]]:
    """Executes item unit tests inside the Step 0.3 `bwrap` sandbox and verifies random sentinel token."""
    if not code_str.strip() or not test_code.strip():
        return False, {"status": "EMPTY_CODE_OR_TESTS", "returncode": -1}

    py_bin = get_bigcodebench_python() if use_bcb_py310 else sys.executable
    sentinel = f"__ARMSTRONG_PASS_{secrets.token_hex(16)}__"
    harness = _build_sandbox_harness_source(code_str, test_code, entry_point=entry_point)

    rc, out, err, status = run_in_bwrap_sandbox(
        harness,
        python_executable=py_bin,
        timeout_sec=float(timeout_sec),
        max_rss_gib=float(max_rss_gib),
        extra_env={"_ARMSTRONG_RUN_SENTINEL": sentinel},
    )
    passed = (status == "OK") and (rc == 0) and (sentinel in out.splitlines())
    return passed, {
        "status": status,
        "returncode": rc,
        "sentinel_verified": bool(sentinel in out.splitlines()),
        "python_env": "bcb_py310" if use_bcb_py310 else "default",
        "stderr_tail": err.strip()[-400:] if not passed else "",
    }


_OFFLINE_INFRA_ERR_MARKERS: Tuple[str, ...] = (
    "Temporary failure in name resolution",
    "NameResolutionError",
    "Failed to resolve",
    "Network is unreachable",
    "Max retries exceeded with url",
    "URLError",
    "socket.gaierror",
    "ConnectionRefusedError",
    "NewConnectionError",
    "tesseract is not installed",
    "TesseractNotFoundError",
    "chromedriver",
    "geckodriver",
    "WebDriverException",
    "No such file or directory: 'chromedriver'",
    "No such file or directory: 'google-chrome'",
    "Could not reach host",
    "LookupError: \n***",
    "Resource punkt not found",
    "Resource stopwords not found",
    "Resource wordnet not found",
    "Resource averaged_perceptron_tagger not found",
    "nltk_data",
)


def decide_item_grader_exclusion(
    item: Mapping[str, Any],
    *,
    timeout_sec: float = 60.0,
) -> Tuple[bool, str]:
    """Pre-decides whether a benchmark item must be excluded as `GRADER_ERROR` strictly from
    its own metadata and reference solution (NEVER from model output!).
    """
    dom = str(item.get("domain", "")).lower()
    if dom != "code":
        return False, ""
    test_code = _build_test_code_from_item(item)
    if not test_code:
        return True, "MISSING_TEST_CODE"

    ref_code = str(
        item.get("canonical_solution")
        or item.get("reference_solution")
        or item.get("solution")
        or ""
    ).strip()
    code_prompt = str(item.get("code_prompt") or "").strip()
    if not ref_code:
        return False, ""

    # Combine code_prompt + canonical_solution if canonical_solution is only a function body
    full_ref = ref_code
    if code_prompt and not re.search(r"^\s*(?:async\s+)?def\s+", ref_code, re.MULTILINE):
        full_ref = f"{code_prompt}\n{ref_code}"

    use_bcb = is_bigcodebench_item(item)
    ep = str(item.get("entry_point") or "")
    ok, diag = run_sandboxed_code_tests(
        full_ref,
        test_code,
        entry_point=ep,
        use_bcb_py310=use_bcb,
        timeout_sec=timeout_sec,
    )
    if ok:
        return False, ""

    err_blob = str(diag.get("stderr_tail", ""))
    for marker in _OFFLINE_INFRA_ERR_MARKERS:
        if marker.lower() in err_blob.lower():
            return True, f"OFFLINE_SANDBOX_DEPENDENCY:{marker}"
    return True, f"REFERENCE_SOLUTION_FAILED:{diag.get('status')}:{err_blob[-120:]}"


def grade_vault_item(
    item: Mapping[str, Any],
    decoded_text: str,
    *,
    timeout_sec: float = 60.0,
    max_rss_gib: float = 4.0,
) -> Dict[str, Any]:
    """Single canonical Ring-0 grader shared across `Ring0Evaluator`, `scripts/34`, and `scripts/35`."""
    clean = strip_obs_and_think(decoded_text)
    abstained = "<ABSTAIN>" in clean.upper()
    dom = str(item.get("domain", "")).lower()

    ok = False
    detail: Dict[str, Any] = {}
    if not abstained and clean:
        if dom in ("math", "gsm", "gsm_symbolic"):
            pred = extract_final_answer_text(clean)
            ok = grade_math_answer(pred, str(item.get("target", "")))
            detail = {"extracted": pred[:120]}
        elif dom == "fact":
            pred = extract_final_answer_text(clean)
            ok = grade_fact_answer(pred, str(item.get("target", "")), aliases=item.get("aliases"))
            detail = {"extracted": pred[:120]}
        elif dom == "arc":
            pred = extract_final_answer_text(clean) or clean
            target_raw = item.get("target", "")
            try:
                p_obj = json.loads(pred)
                t_obj = json.loads(target_raw) if isinstance(target_raw, str) else target_raw
                ok = (p_obj == t_obj)
            except Exception:
                ok = re.sub(r"\s+", "", str(pred)) == re.sub(r"\s+", "", str(target_raw)) and bool(str(target_raw).strip())
            detail = {"extracted": pred[:120]}
        elif dom == "code":
            test_code = _build_test_code_from_item(item)
            ep = str(item.get("entry_point") or "")
            code_str = extract_python_code(clean, entry_point=ep, test_code=test_code)
            ok, detail = run_sandboxed_code_tests(
                code_str,
                test_code,
                entry_point=ep,
                use_bcb_py310=is_bigcodebench_item(item),
                timeout_sec=timeout_sec,
                max_rss_gib=max_rss_gib,
            )

    return {
        "correct": bool(ok),
        "abstained": bool(abstained),
        "domain": dom,
        "detail": detail,
    }


# ---------------------------------------------------------------------------
# 5. Content-Addressed Vault Usage Keying & One-Shot VAULT_V2 Evaluator
# ---------------------------------------------------------------------------


def compute_checkpoint_weights_digest(checkpoint_dir: Path | str) -> str:
    """Computes a content-addressed SHA-256 over all weight files in `checkpoint_dir`
    (independent of folder path, folder name, arm label, or runtime_profile).
    """
    root = Path(checkpoint_dir)
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {root}")
    if root.is_file():
        return _sha256_file(root)

    weight_files = sorted(
        (
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in _WEIGHT_EXTENSIONS and p.name != "ghost_receptors.safetensors"
        ),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    if not weight_files:
        raise ValueError(f"No weight files ({_WEIGHT_EXTENSIONS}) found under {root}")

    h = hashlib.sha256()
    for wf in weight_files:
        rel = wf.relative_to(root).as_posix()
        sz = wf.stat().st_size
        if sz <= 0:
            raise ValueError(f"Empty/truncated 0-byte weight file detected: {wf}")
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(sz).encode("utf-8"))
        h.update(b"\x00")
        h.update(_sha256_file(wf).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def compute_canonical_mask_sha256(laminar_mask: Optional[Any] = None) -> str:
    """Computes canonical SHA-256 of kept experts per layer (`UNPRUNED_ALL` when `None`)."""
    if laminar_mask is None:
        return hashlib.sha256(b"UNPRUNED_ALL").hexdigest()
    if isinstance(laminar_mask, (str, Path)):
        raw = json.loads(Path(laminar_mask).read_text(encoding="utf-8"))
        layers_raw = raw.get("layers", raw)
        canonical_map = {
            str(int(k)): sorted(int(e) for e in (v.get("active_experts", v) if isinstance(v, dict) else v))
            for k, v in layers_raw.items()
            if str(k).isdigit()
        }
    elif hasattr(laminar_mask, "layers"):
        canonical_map = {
            str(int(k)): sorted(int(e) for e in spec.active_experts)
            for k, spec in laminar_mask.layers.items()
        }
    elif isinstance(laminar_mask, Mapping):
        canonical_map = {
            str(int(k)): sorted(int(e) for e in v)
            for k, v in laminar_mask.items()
        }
    else:
        raise TypeError(f"Unsupported mask type for canonical hash: {type(laminar_mask).__name__}")
    blob = json.dumps(canonical_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def compute_vault_usage_key(
    *,
    vault_partition_sha256: str,
    weights_digest: str,
    mask_hash: str,
) -> str:
    """Content-addressed one-shot vault key (Issue 4.7): `vault_partition_hash + weights_digest + mask_hash`."""
    payload = f"{vault_partition_sha256.strip().lower()}:{weights_digest.strip().lower()}:{mask_hash.strip().lower()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_comparable_arm_eval_protocol(arm_configs: Sequence[Mapping[str, Any]]) -> None:
    """Enforces equal `max_new_tokens` and chat-template usage across compared arms (Issue 2.6)."""
    if not arm_configs:
        raise ValueError("arm_configs must be non-empty.")
    token_limits: Set[int] = set()
    for idx, cfg in enumerate(arm_configs):
        if not bool(cfg.get("use_chat_template", False)):
            raise ValueError(f"Arm {idx} must enable chat-template formatting (`use_chat_template=True`).")
        mnt = cfg.get("max_new_tokens")
        if isinstance(mnt, bool) or not isinstance(mnt, int) or mnt <= 0:
            raise ValueError(f"Arm {idx} must specify positive integer `max_new_tokens`; got {mnt!r}.")
        token_limits.add(mnt)
    if len(token_limits) != 1:
        raise ValueError(
            f"All compared arms must share identical max_new_tokens; got {sorted(token_limits)}."
        )


@dataclass(frozen=True)
class Ring0Verdict:
    """Aggregate-only redacted Ring-0 verification summary (zero vault items)."""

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
            "track_scores": {k: round(v, 6) for k, v in self.track_scores.items()},
        }


class Ring0Evaluator:
    """Cryptographically locked Ring-0 evaluator for sealed VAULT_V2 partitions."""

    def __init__(
        self,
        *,
        repo_root: Optional[Path | str] = None,
        manifest_path: Optional[Path | str] = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
        self.manifest_path = Path(manifest_path).resolve() if manifest_path is not None else None

    # Keep backwards-compatible method aliases delegating to the single shared Ring-0 grader
    _strip_obs_and_think = staticmethod(strip_obs_and_think)
    _unwrap_boxed = staticmethod(_unwrap_boxed)
    _extract_final_or_boxed = staticmethod(extract_final_answer_text)
    _normalize_latex_math = staticmethod(normalize_latex_math_to_expr)
    _extract_python_code = staticmethod(extract_python_code)

    @staticmethod
    def _run_sandboxed_code_tests(
        code_str: str,
        test_code: str,
        *,
        entry_point: str = "",
        use_bcb_py310: bool = False,
        timeout_sec: float = 60.0,
    ) -> bool:
        ok, _ = run_sandboxed_code_tests(
            code_str,
            test_code,
            entry_point=entry_point,
            use_bcb_py310=use_bcb_py310,
            timeout_sec=timeout_sec,
        )
        return ok

    def evaluate_sealed_vault_v2_once(
        self,
        *,
        checkpoint_dir: Path | str,
        solver: Any,
        partition: str = "A",
        laminar_mask: Optional[Any] = None,
        mask_path: Optional[Path | str] = None,
        vault_dir: Path | str = Path.home() / ".local/share/armstrong_sealed_vault_v2",
        key_file: Path | str = Path.home() / ".local/share/armstrong_reviews/.vault_v2_key",
        transcript_pubkey_path: Optional[Path | str] = None,
        encrypted_transcript_out: Optional[Path | str] = None,
        allow_offline_fallback: bool = False,
        dry_run_if_vault_absent: bool = False,
        excluded_item_ids: Optional[Set[str]] = None,
        code_timeout_sec: float = 60.0,
    ) -> Dict[str, Any]:
        """Authorized Ring-0 one-shot sealed VAULT_V2 evaluator (Issues 2.3, 4.7, 6.2).

        Keyed strictly on `vault_partition_hash + weights_digest + mask_hash` (never folder name,
        caller label, or runtime_profile).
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
                    "allow_offline_fallback": False,
                    "evaluated_count": 0,
                }
            raise FileNotFoundError(
                f"Sealed VAULT_V2-{part} encrypted file or key missing: {enc_path} / {kpath}"
            )

        vault_partition_hash = _sha256_file(enc_path)
        weights_digest = compute_checkpoint_weights_digest(checkpoint_dir)
        mask_hash = compute_canonical_mask_sha256(mask_path if mask_path is not None else laminar_mask)
        usage_key = compute_vault_usage_key(
            vault_partition_sha256=vault_partition_hash,
            weights_digest=weights_digest,
            mask_hash=mask_hash,
        )

        usage_log = vdir / "usage_log.jsonl"
        answered_ids: Set[str] = set()
        prior_completed = False
        if usage_log.is_file():
            for ln in usage_log.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                rec_key = rec.get("usage_key") or rec.get("arm_fingerprint")
                if rec_key == usage_key and rec.get("partition") == part:
                    if rec.get("completed"):
                        prior_completed = True
                    answered_ids.update(str(x) for x in rec.get("answered_ids", []))
        if prior_completed:
            raise PermissionError(
                f"VAULT_V2-{part} already evaluated for usage_key={usage_key[:12]}; re-running is blocked."
            )

        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding as asym_padding

        sym_key = bytes.fromhex(kpath.read_text(encoding="utf-8").strip())
        raw_blob = enc_path.read_bytes()
        nonce, ct = raw_blob[:12], raw_blob[12:]
        plaintext = AESGCM(sym_key).decrypt(nonce, ct, f"VAULT_V2-{part}".encode("utf-8"))
        items = [json.loads(ln) for ln in plaintext.decode("utf-8").splitlines() if ln.strip()]

        excl_set = set(str(x) for x in (excluded_item_ids or ()))
        active_items = [it for it in items if str(it["item_id"]) not in excl_set]

        resume_state_path = vdir / f"resume_state_{part.lower()}_{usage_key[:12]}.enc"
        all_outcomes_by_id: Dict[str, Dict[str, Any]] = {}
        if resume_state_path.is_file():
            r_blob = resume_state_path.read_bytes()
            r_pt = AESGCM(sym_key).decrypt(r_blob[:12], r_blob[12:], f"VAULT_V2_RESUME-{part}-{usage_key}".encode("utf-8"))
            for r_ln in r_pt.decode("utf-8").splitlines():
                if r_ln.strip():
                    r_obj = json.loads(r_ln)
                    all_outcomes_by_id[str(r_obj["item_id"])] = r_obj
                    answered_ids.add(str(r_obj["item_id"]))

        pending = [it for it in active_items if str(it["item_id"]) not in answered_ids]

        def _flush_progress(completed_flag: bool, tx_path_str: str = "", tx_sha_str: str = "") -> None:
            r_bytes = (
                "\n".join(json.dumps(v, ensure_ascii=False) for _, v in sorted(all_outcomes_by_id.items())) + "\n"
            ).encode("utf-8")
            r_nonce = os.urandom(12)
            r_ct = AESGCM(sym_key).encrypt(r_nonce, r_bytes, f"VAULT_V2_RESUME-{part}-{usage_key}".encode("utf-8"))
            tmp_r = resume_state_path.with_suffix(".enc.tmp")
            tmp_r.write_bytes(r_nonce + r_ct)
            os.replace(tmp_r, resume_state_path)
            with usage_log.open("a", encoding="utf-8") as ufh:
                ufh.write(
                    json.dumps(
                        {
                            "usage_key": usage_key,
                            "vault_partition_sha256": vault_partition_hash,
                            "weights_digest": weights_digest,
                            "mask_hash": mask_hash,
                            "partition": part,
                            "answered_count": len(answered_ids),
                            "total_items": len(active_items),
                            "completed": completed_flag,
                            "answered_ids": sorted(answered_ids),
                            "encrypted_transcript_path": tx_path_str,
                            "encrypted_transcript_sha256": tx_sha_str,
                        }
                    )
                    + "\n"
                )

        def _sanitize_item(it: Mapping[str, Any]) -> Dict[str, Any]:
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

            graded = grade_vault_item(it, decoded, timeout_sec=code_timeout_sec)
            item_id_s = str(it["item_id"])
            all_outcomes_by_id[item_id_s] = {
                "item_id": item_id_s,
                "domain": graded["domain"],
                "correct": bool(graded["correct"]),
                "abstained": bool(graded["abstained"]),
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
                raw_batch = solver.solve_batch([_sanitize_item(it) for it in batch_items])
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

        ordered_outcomes = [
            all_outcomes_by_id[str(it["item_id"])]
            for it in active_items
            if str(it["item_id"]) in all_outcomes_by_id
        ]
        n_correct = sum(1 for r in ordered_outcomes if r["correct"])
        n_abstained = sum(1 for r in ordered_outcomes if r["abstained"])
        n_truncated = sum(1 for r in ordered_outcomes if r["truncated"])

        by_domain: Dict[str, Dict[str, Any]] = {}
        for dom_k in sorted({r["domain"] for r in ordered_outcomes}):
            sub = [r for r in ordered_outcomes if r["domain"] == dom_k]
            c_d = sum(1 for r in sub if r["correct"])
            t_d = sum(1 for r in sub if r["truncated"])
            by_domain[dom_k] = {
                "n": len(sub),
                "correct": c_d,
                "accuracy": round(c_d / max(len(sub), 1), 6),
                "truncated": t_d,
            }

        enc_tx_path = Path(encrypted_transcript_out) if encrypted_transcript_out else (vdir / f"sealed_outcomes_{part.lower()}_{usage_key[:12]}.enc")
        pub_path = Path(transcript_pubkey_path) if transcript_pubkey_path else (self.repo_root / "artifacts/provenance/vault_v2_transcript_pubkey.pem")
        tx_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_outcomes) + "\n").encode("utf-8")
        if pub_path.is_file():
            pub_key = serialization.load_pem_public_key(pub_path.read_bytes())
            eph_key = os.urandom(32)
            eph_nonce = os.urandom(12)
            ct_tx = AESGCM(eph_key).encrypt(eph_nonce, tx_bytes, f"VAULT_V2_TX-{part}-{usage_key}".encode("utf-8"))
            wrapped_key = pub_key.encrypt(
                eph_key,
                asym_padding.OAEP(mgf=asym_padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
            )
            bundle = len(wrapped_key).to_bytes(4, "big") + wrapped_key + eph_nonce + ct_tx
            enc_tx_path.parent.mkdir(parents=True, exist_ok=True)
            enc_tx_path.write_bytes(bundle)
        else:
            eph_nonce = os.urandom(12)
            ct_tx = AESGCM(sym_key).encrypt(eph_nonce, tx_bytes, f"VAULT_V2_TX-{part}-{usage_key}".encode("utf-8"))
            enc_tx_path.parent.mkdir(parents=True, exist_ok=True)
            enc_tx_path.write_bytes(b"\x00\x00\x00\x00" + eph_nonce + ct_tx)

        tx_sha = hashlib.sha256(enc_tx_path.read_bytes()).hexdigest()
        completed_flag = len(answered_ids) >= len(active_items)
        _flush_progress(completed_flag=completed_flag, tx_path_str=str(enc_tx_path), tx_sha_str=tx_sha)

        n_eval = max(len(ordered_outcomes), 1)
        return {
            "status": "EVALUATED_SEALED_ONCE",
            "partition": f"VAULT_V2-{part}",
            "usage_key": usage_key,
            "vault_partition_sha256": vault_partition_hash,
            "weights_digest": weights_digest,
            "mask_hash": mask_hash,
            "allow_offline_fallback": False,
            "evaluated_count": len(ordered_outcomes),
            "excluded_grader_error_count": len(excl_set),
            "accuracy": round(n_correct / n_eval, 6),
            "abstention_rate": round(n_abstained / n_eval, 6),
            "truncation_rate": round(n_truncated / n_eval, 6),
            "by_domain": by_domain,
            "encrypted_transcript_path": str(enc_tx_path),
            "encrypted_transcript_sha256": tx_sha,
        }
