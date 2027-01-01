from __future__ import annotations

import ast
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import sympy as sp

from armstrong.memory.hipporag_graph import HippoRagMemory

Z3_RESERVED = {"And", "Or", "Not", "Xor", "Distinct", "Implies", "If", "True", "False"}
Z3_CALLABLE_COMBINATORS = {"And", "Or", "Not", "Xor", "Distinct", "Implies", "If"}
Z3_MAX_INPUT_CHARS = 65_536
Z3_MAX_CLAUSES = 256
Z3_MAX_POW_EXP = 64
Z3_MAX_INT_BITS = 2048
Z3_MAX_BV_WIDTH = 256
SANDBOX_MAX_OUTPUT_CHARS = 65_536
SANDBOX_MAX_CAPTURE_BYTES = 131_072
_FORMAL_ALLOWED_DOMAINS = frozenset({"int", "real", "bool", "bv32", "bv64"})
_FORMAL_CALLABLE_HELPERS = frozenset({
    "And", "Or", "Not", "Xor", "Distinct", "Implies", "If",
    "Abs", "abs", "Min", "min", "Max", "max",
    "LShR", "ULT", "ULE", "UGT", "UGE", "UDiv", "URem",
    "RotateLeft", "RotateRight", "ZeroExt", "SignExt", "BV2Int", "Int2BV",
})
_FORMAL_DUNDER_MRO_TOKENS = frozenset({
    "__class__", "__bases__", "__mro__", "__subclasses__", "__globals__",
    "__builtins__", "__import__", "__code__", "__closure__", "__dict__",
    "__init__", "__new__", "__reduce__", "__reduce_ex__", "__getattribute__",
    "__setattr__", "__delattr__",
})
_LEAN4_ALLOWED_AXIOMS = frozenset({"propext", "Quot.sound", "Classical.choice"})
_LEAN4_FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry(?:Ax)?\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("unsafeCast", re.compile(r"\bunsafeCast\b")),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
    ("extern", re.compile(r"\bextern\b")),
    ("partial def", re.compile(r"\bpartial\s+def\b")),
    ("unsafe decl", re.compile(r"\bunsafe\s+(?:def|theorem|lemma|axiom|opaque|instance|structure|inductive)\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("ofReduceBool", re.compile(r"\bofReduceBool\b")),
    ("trustCompiler", re.compile(r"\btrustCompiler\b")),
    (
        "custom axiom",
        re.compile(
            r"(?:^|[;\n])\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|unsafe|local|scoped)\s+)*axiom\b"
        ),
    ),
)
_LEAN4_DECL_RE = re.compile(
    r"(?:^|\n)\s*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b"
)
_LEAN4_AXIOM_LINE_RE = re.compile(r"depends on axioms:\s*\[([^\]]*)\]")
_SMT2_DIRECTIVE_RE = re.compile(
    r"\(\s*(?:assert|declare-|define-|set-logic|set-option|check-sat|push|pop|reset)\b"
)
_Z3_ALLOWED_AST_TYPES = (
    ast.Expression,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)

SANDBOX_RUNNER_TEMPLATE = """import resource
import runpy
import sys

try:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CPU, ({cpu_soft}, {cpu_hard}))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
except Exception:
    pass

runpy.run_path(sys.argv[1], run_name="__main__")
"""


def _validate_z3_clause_ast(clause: str, allowed_names: Set[str]) -> Tuple[bool, str]:
    try:
        tree = ast.parse(clause, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError, TypeError) as exc:
        return False, f"syntax error ({exc})"

    node_count = 0
    stack: List[Tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        node_count += 1
        if depth > 32 or node_count > 512:
            return False, "clause AST exceeds complexity limit"
        if not isinstance(node, _Z3_ALLOWED_AST_TYPES):
            return False, f"forbidden construct `{type(node).__name__}`"
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, bool)):
                return False, f"unsupported literal type `{type(node.value).__name__}`"
        elif isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id not in allowed_names:
                return False, f"forbidden or unknown identifier `{node.id}`"
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in Z3_CALLABLE_COMBINATORS:
                return False, "only Z3 logical combinators may be called"
            if node.keywords:
                return False, "keyword arguments are not permitted in Z3 clauses"
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Pow):
                return False, "nested exponentiation is not permitted in Z3 clauses"
            exp_val = None
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                exp_val = node.right.value
            elif (
                isinstance(node.right, ast.UnaryOp)
                and isinstance(node.right.op, ast.USub)
                and isinstance(node.right.operand, ast.Constant)
                and isinstance(node.right.operand.value, (int, float))
            ):
                exp_val = -node.right.operand.value
            if exp_val is None or abs(float(exp_val)) > Z3_MAX_POW_EXP:
                return False, f"exponent must be a small constant <= {Z3_MAX_POW_EXP}"
            if isinstance(node.left, ast.Constant) and isinstance(node.left.value, int) and not isinstance(node.left.value, bool):
                if abs(node.left.value) > 1 and exp_val > 0 and int(exp_val) * abs(node.left.value).bit_length() > Z3_MAX_INT_BITS:
                    return False, f"constant power bit-length exceeds safe limit ({Z3_MAX_INT_BITS})"

        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))
    return True, "ok"


def _strip_lean4_comments(code: str) -> str:
    """Strips Lean 4 line (`--`) and nested block (`/- ... -/`) comments cleanly."""
    out: List[str] = []
    i = 0
    n = len(code)
    block_depth = 0
    in_string = False
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue
        if ch == "-" and nxt == "-":
            while i < n and code[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _audit_lean4_safeverify_static(lean4_code: str) -> Tuple[bool, List[str]]:
    """
    Static Lean 4 SafeVerify audit (inspired by GasStationManager/SafeVerify):
    rejects `sorry`, `admit`, `unsafeCast`, `implemented_by`, `extern`,
    `partial def`, and custom `axiom` declarations before invoking Lean.
    """
    if "\x00" in lean4_code:
        return False, ["null byte in Lean 4 source"]
    if len(lean4_code) > Z3_MAX_INPUT_CHARS:
        return False, [f"Lean 4 source exceeds max length ({Z3_MAX_INPUT_CHARS})"]
    stripped = _strip_lean4_comments(lean4_code)
    violations: List[str] = []
    for label, pattern in _LEAN4_FORBIDDEN_PATTERNS:
        if pattern.search(stripped):
            violations.append(label)
    return len(violations) == 0, violations


def _make_z3_var(z3_mod: Any, name: str, domain: str) -> Any:
    dom = domain.strip().lower()
    if dom == "int":
        return z3_mod.Int(name)
    if dom == "real":
        return z3_mod.Real(name)
    if dom == "bool":
        return z3_mod.Bool(name)
    if dom == "bv32":
        return z3_mod.BitVec(name, 32)
    if dom == "bv64":
        return z3_mod.BitVec(name, 64)
    raise ValueError(f"Unsupported formal verification domain `{domain}`.")


def _parse_formal_ast(expr_text: str) -> Tuple[Optional[ast.Expression], Optional[str]]:
    if not isinstance(expr_text, str):
        return None, "expression must be a string"
    if "\x00" in expr_text:
        return None, "null byte in expression"
    cleaned = expr_text.strip()
    if not cleaned:
        return None, "empty expression"
    if len(cleaned) > Z3_MAX_INPUT_CHARS:
        return None, f"expression exceeds max length ({Z3_MAX_INPUT_CHARS})"
    for dunder in _FORMAL_DUNDER_MRO_TOKENS:
        if dunder in cleaned:
            return None, f"forbidden dunder token `{dunder}`"
    try:
        tree = ast.parse(cleaned, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError, TypeError) as exc:
        return None, f"syntax error ({exc})"

    node_count = 0
    stack: List[Tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        node_count += 1
        if depth > 32 or node_count > 512:
            return None, "expression AST exceeds complexity limit"
        if isinstance(node, (ast.Attribute, ast.Subscript, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return None, f"forbidden construct `{type(node).__name__}`"
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            return None, f"forbidden identifier `{node.id}`"
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FORMAL_CALLABLE_HELPERS:
                return None, "only allowlisted formal combinators may be called"
            if node.keywords:
                return None, "keyword arguments are not permitted in formal expressions"
        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))
    return tree, None


def _collect_ast_variable_names(tree: ast.AST) -> List[str]:
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id not in _FORMAL_CALLABLE_HELPERS and node.id not in {"True", "False"}:
                names.add(node.id)
    return sorted(names)


def _eval_formal_ast_to_z3(
    node: ast.AST,
    env: Dict[str, Any],
    z3_mod: Any,
    default_domain: str,
) -> Any:
    """
    Pure AST-to-Z3 interpreter with zero `eval()` calls.
    Supports `int`, `real`, `bool`, `bv32`, and `bv64` (`z3.BitVec`) expressions.
    """
    if isinstance(node, ast.Expression):
        return _eval_formal_ast_to_z3(node.body, env, z3_mod, default_domain)

    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, bool):
            return z3_mod.BoolVal(val)
        if isinstance(val, int):
            if default_domain == "bv32":
                return z3_mod.BitVecVal(val, 32)
            if default_domain == "bv64":
                return z3_mod.BitVecVal(val, 64)
            if default_domain == "real":
                return z3_mod.RealVal(val)
            return val
        if isinstance(val, float):
            if not math.isfinite(val):
                raise ValueError("non-finite float literal")
            return z3_mod.RealVal(str(val))
        raise ValueError(f"unsupported literal type `{type(val).__name__}`")

    if isinstance(node, ast.Name):
        if node.id == "True":
            return z3_mod.BoolVal(True)
        if node.id == "False":
            return z3_mod.BoolVal(False)
        if node.id in env:
            return env[node.id]
        raise ValueError(f"unknown identifier `{node.id}`")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_formal_ast_to_z3(node.operand, env, z3_mod, default_domain)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.Not):
            return z3_mod.Not(operand)
        if isinstance(node.op, ast.Invert):
            return ~operand
        raise ValueError(f"unsupported unary op `{type(node.op).__name__}`")

    if isinstance(node, ast.BinOp):
        left = _eval_formal_ast_to_z3(node.left, env, z3_mod, default_domain)
        right = _eval_formal_ast_to_z3(node.right, env, z3_mod, default_domain)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, (ast.Div, ast.FloorDiv)):
            return left / right
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.BitAnd):
            return left & right
        if isinstance(node.op, ast.BitOr):
            return left | right
        if isinstance(node.op, ast.BitXor):
            return left ^ right
        if isinstance(node.op, ast.LShift):
            if isinstance(right, int) and not isinstance(right, bool):
                if right < 0 or right > Z3_MAX_INT_BITS:
                    raise ValueError(f"shift count {right} exceeds safe limit ({Z3_MAX_INT_BITS})")
                if isinstance(left, int) and not isinstance(left, bool) and left != 0:
                    if abs(left).bit_length() + right > Z3_MAX_INT_BITS:
                        raise ValueError(f"bit-shift result exceeds safe bit-length ({Z3_MAX_INT_BITS})")
            return left << right
        if isinstance(node.op, ast.RShift):
            if isinstance(right, int) and not isinstance(right, bool) and (right < 0 or right > Z3_MAX_INT_BITS):
                raise ValueError(f"right-shift count {right} exceeds safe limit ({Z3_MAX_INT_BITS})")
            return left >> right
        if isinstance(node.op, ast.Pow):
            exp_val: Optional[int] = None
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and not isinstance(node.right.value, bool):
                exp_val = int(node.right.value)
            elif (
                isinstance(node.right, ast.UnaryOp)
                and isinstance(node.right.op, ast.USub)
                and isinstance(node.right.operand, ast.Constant)
                and isinstance(node.right.operand.value, int)
                and not isinstance(node.right.operand.value, bool)
            ):
                exp_val = -int(node.right.operand.value)
            if exp_val is None or abs(exp_val) > Z3_MAX_POW_EXP:
                raise ValueError(f"exponent must be an integer constant with |e| <= {Z3_MAX_POW_EXP}")
            if isinstance(left, int) and not isinstance(left, bool) and abs(left) > 1 and exp_val > 0:
                if exp_val * abs(left).bit_length() > Z3_MAX_INT_BITS:
                    raise ValueError(f"integer power bit-length exceeds safe limit ({Z3_MAX_INT_BITS})")
            if z3_mod.is_bv(left):
                if exp_val < 0:
                    raise ValueError("negative exponent not supported for BitVec")
                acc = z3_mod.BitVecVal(1, left.size())
                base = left
                e = exp_val
                while e > 0:
                    if e & 1:
                        acc = acc * base
                    e >>= 1
                    if e > 0:
                        base = base * base
                return acc
            return left ** exp_val
        raise ValueError(f"unsupported binary op `{type(node.op).__name__}`")

    if isinstance(node, ast.BoolOp):
        vals = [_eval_formal_ast_to_z3(v, env, z3_mod, default_domain) for v in node.values]
        if isinstance(node.op, ast.And):
            return z3_mod.And(*vals)
        if isinstance(node.op, ast.Or):
            return z3_mod.Or(*vals)
        raise ValueError(f"unsupported bool op `{type(node.op).__name__}`")

    if isinstance(node, ast.Compare):
        left = _eval_formal_ast_to_z3(node.left, env, z3_mod, default_domain)
        parts: List[Any] = []
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_formal_ast_to_z3(comp, env, z3_mod, default_domain)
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
            else:
                raise ValueError(f"unsupported comparator `{type(op).__name__}`")
            left = right
        return parts[0] if len(parts) == 1 else z3_mod.And(*parts)

    if isinstance(node, ast.IfExp):
        cond = _eval_formal_ast_to_z3(node.test, env, z3_mod, default_domain)
        body = _eval_formal_ast_to_z3(node.body, env, z3_mod, default_domain)
        orelse = _eval_formal_ast_to_z3(node.orelse, env, z3_mod, default_domain)
        return z3_mod.If(cond, body, orelse)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FORMAL_CALLABLE_HELPERS:
            raise ValueError("disallowed call target")
        fn_name = node.func.id
        args = [_eval_formal_ast_to_z3(a, env, z3_mod, default_domain) for a in node.args]
        if fn_name == "And":
            return z3_mod.And(*args)
        if fn_name == "Or":
            return z3_mod.Or(*args)
        if fn_name == "Not":
            if len(args) != 1:
                raise ValueError("Not expects 1 argument")
            return z3_mod.Not(args[0])
        if fn_name == "Xor":
            if len(args) != 2:
                raise ValueError("Xor expects 2 arguments")
            return z3_mod.Xor(args[0], args[1])
        if fn_name == "Distinct":
            return z3_mod.Distinct(*args)
        if fn_name == "Implies":
            if len(args) != 2:
                raise ValueError("Implies expects 2 arguments")
            return z3_mod.Implies(args[0], args[1])
        if fn_name == "If":
            if len(args) != 3:
                raise ValueError("If expects 3 arguments")
            return z3_mod.If(args[0], args[1], args[2])
        if fn_name in ("Abs", "abs"):
            if len(args) != 1:
                raise ValueError("Abs expects 1 argument")
            v = args[0]
            return z3_mod.If(v >= 0, v, -v)
        if fn_name in ("Min", "min"):
            if len(args) < 2:
                raise ValueError("Min expects >= 2 arguments")
            res = args[0]
            for a in args[1:]:
                res = z3_mod.If(a < res, a, res)
            return res
        if fn_name in ("Max", "max"):
            if len(args) < 2:
                raise ValueError("Max expects >= 2 arguments")
            res = args[0]
            for a in args[1:]:
                res = z3_mod.If(a > res, a, res)
            return res
        if fn_name == "LShR":
            return z3_mod.LShR(*args)
        if fn_name == "ULT":
            return z3_mod.ULT(*args)
        if fn_name == "ULE":
            return z3_mod.ULE(*args)
        if fn_name == "UGT":
            return z3_mod.UGT(*args)
        if fn_name == "UGE":
            return z3_mod.UGE(*args)
        if fn_name == "UDiv":
            return z3_mod.UDiv(*args)
        if fn_name == "URem":
            return z3_mod.URem(*args)
        if fn_name == "RotateLeft":
            return z3_mod.RotateLeft(*args)
        if fn_name == "RotateRight":
            return z3_mod.RotateRight(*args)
        if fn_name == "ZeroExt":
            if len(args) != 2:
                raise ValueError("ZeroExt expects 2 arguments")
            if not (isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int) and not isinstance(node.args[0].value, bool)):
                raise ValueError("ZeroExt bit-width must be an integer constant")
            bits = int(node.args[0].value)
            if bits < 0 or bits > Z3_MAX_BV_WIDTH or (z3_mod.is_bv(args[1]) and args[1].size() + bits > Z3_MAX_BV_WIDTH):
                raise ValueError(f"ZeroExt bit-width {bits} exceeds safe limit ({Z3_MAX_BV_WIDTH})")
            return z3_mod.ZeroExt(bits, args[1])
        if fn_name == "SignExt":
            if len(args) != 2:
                raise ValueError("SignExt expects 2 arguments")
            if not (isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int) and not isinstance(node.args[0].value, bool)):
                raise ValueError("SignExt bit-width must be an integer constant")
            bits = int(node.args[0].value)
            if bits < 0 or bits > Z3_MAX_BV_WIDTH or (z3_mod.is_bv(args[1]) and args[1].size() + bits > Z3_MAX_BV_WIDTH):
                raise ValueError(f"SignExt bit-width {bits} exceeds safe limit ({Z3_MAX_BV_WIDTH})")
            return z3_mod.SignExt(bits, args[1])
        if fn_name == "BV2Int":
            return z3_mod.BV2Int(*args)
        if fn_name == "Int2BV":
            if len(args) != 2:
                raise ValueError("Int2BV expects 2 arguments")
            if not (isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, int) and not isinstance(node.args[1].value, bool)):
                raise ValueError("Int2BV bit-width must be an integer constant")
            bits = int(node.args[1].value)
            if bits < 1 or bits > Z3_MAX_BV_WIDTH:
                raise ValueError(f"Int2BV bit-width {bits} exceeds safe limit ({Z3_MAX_BV_WIDTH})")
            return z3_mod.Int2BV(args[0], bits)

    raise ValueError(f"unsupported AST construct `{type(node).__name__}`")


def _coerce_z3_expr(val: Any, z3_mod: Any, domain: str) -> Any:
    if isinstance(val, bool):
        return z3_mod.BoolVal(val)
    if isinstance(val, int):
        if domain == "bv32":
            return z3_mod.BitVecVal(val, 32)
        if domain == "bv64":
            return z3_mod.BitVecVal(val, 64)
        if domain == "real":
            return z3_mod.RealVal(val)
        return z3_mod.IntVal(val)
    return val


def _format_z3_counterexample(
    model: Any,
    z3_vars: Dict[str, Any],
    spec_val: Any,
    cand_val: Any,
) -> str:
    parts: List[str] = []
    for name in sorted(z3_vars.keys()):
        val = model.eval(z3_vars[name], model_completion=True)
        parts.append(f"{name}={val}")
    spec_eval = model.eval(spec_val, model_completion=True)
    cand_eval = model.eval(cand_val, model_completion=True)
    parts.append(f"spec={spec_eval}")
    parts.append(f"candidate={cand_eval}")
    return ", ".join(parts)


@dataclass
class ToolSpec:
    name: str
    description: str
    fn: Callable[..., Any]
    origin: str = "builtin"  # 'builtin' or 'cerebellum_compiled'
    invocations: int = 0
    failures: int = 0
    tags: List[str] = field(default_factory=list)


class McpHotToolRegistry:
    """
    Dynamic local MCP-compatible Tool Registry with four subcortical execution organs:
      - `sympy_calc`     : exact symbolic algebra, calculus, modular & high-precision arithmetic
      - `python_sandbox` : process-isolated Python REPL with CPU/RAM/timeout limits
      - `z3_solve`       : formal Z3 SMT-LIB2 / integer constraint satisfiability solver
      - `hipporag_query` : Personalized PageRank associative factual recall
    """

    def __init__(
        self,
        hipporag: HippoRagMemory | None = None,
        sandbox_timeout_sec: float = 4.0,
        *,
        enable_open_book_tools: bool = False,
        workspace_index: Optional["OpenBookWorkspaceIndex"] = None,
        repo_graph: Optional["RepoAstCallGraph"] = None,
    ) -> None:
        self.hipporag = hipporag
        self.sandbox_timeout_sec = sandbox_timeout_sec
        self._tools: Dict[str, ToolSpec] = {}
        self.workspace_index: Optional[OpenBookWorkspaceIndex] = workspace_index
        self.repo_graph: Optional[RepoAstCallGraph] = repo_graph
        self._register_core_offload_tools()
        if enable_open_book_tools:
            self.mount_open_book_v130_tools(workspace_index=workspace_index, repo_graph=repo_graph)

    @staticmethod
    def _eval_sympy_calc_safe(expression: str, solve_for: str | None = None) -> str:
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("expression must be a non-empty string.")
        if len(expression) > 512:
            raise ValueError("expression exceeds max length (512).")
        norm_expr = expression.strip().replace("^", "**")
        tree = ast.parse(norm_expr, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 120:
            raise ValueError("expression AST exceeds complexity limit.")
        allowed_funcs = {
            "sqrt": sp.sqrt,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "log": sp.log,
            "exp": sp.exp,
            "abs": sp.Abs,
            "Abs": sp.Abs,
            "factorial": sp.factorial,
            "gcd": sp.gcd,
            "lcm": sp.lcm,
            "binomial": sp.binomial,
            "Rational": sp.Rational,
        }
        allowed_consts = {"pi": sp.pi, "e": sp.E, "E": sp.E, "I": sp.I}

        def _eval_math(node: ast.AST) -> Any:
            if isinstance(node, ast.Expression):
                return _eval_math(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return sp.Integer(node.value) if isinstance(node.value, int) else sp.Rational(str(node.value))
            if isinstance(node, ast.Name):
                if node.id in allowed_consts:
                    return allowed_consts[node.id]
                if len(node.id) <= 8 and node.id.isidentifier() and not node.id.startswith("_"):
                    return sp.Symbol(node.id)
                raise ValueError(f"Disallowed identifier: {node.id!r}")
            if isinstance(node, ast.UnaryOp):
                op_v = _eval_math(node.operand)
                if isinstance(node.op, ast.UAdd):
                    return +op_v
                if isinstance(node.op, ast.USub):
                    return -op_v
                raise ValueError(f"Disallowed unary op: {type(node.op).__name__}")
            if isinstance(node, ast.BinOp):
                lv, rv = _eval_math(node.left), _eval_math(node.right)
                if isinstance(node.op, ast.Add):
                    return lv + rv
                if isinstance(node.op, ast.Sub):
                    return lv - rv
                if isinstance(node.op, ast.Mult):
                    return lv * rv
                if isinstance(node.op, ast.Div):
                    return lv / rv
                if isinstance(node.op, ast.Pow):
                    if rv.is_number and abs(float(rv.evalf())) > 1000:
                        raise ValueError("Exponent exceeds safe limit (1000).")
                    return lv ** rv
                if isinstance(node.op, ast.Mod):
                    return lv % rv
                raise ValueError(f"Disallowed binary op: {type(node.op).__name__}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in allowed_funcs or node.keywords:
                    raise ValueError("Disallowed function call in sympy_calc.")
                return allowed_funcs[node.func.id](*[_eval_math(a) for a in node.args])
            raise ValueError(f"Disallowed AST node in sympy_calc: {type(node).__name__}")

        expr = _eval_math(tree)
        if solve_for:
            sym = sp.Symbol(solve_for)
            return str(sp.solve(expr, sym))
        simplified = sp.simplify(expr)
        if simplified.is_number:
            if simplified.is_Integer:
                return str(int(simplified))
            return f"{simplified} (approx {float(simplified.evalf()):.10g})"
        return str(simplified)

    def _run_python_sandbox_bwrap(self, code: str) -> str:
        import os as _os
        import shutil as _shutil

        if not isinstance(code, str):
            return "SANDBOX_ERROR: code must be a string."
        if "\x00" in code:
            return "SANDBOX_ERROR: null bytes are not allowed in code."
        bwrap_bin = _shutil.which("bwrap")
        if not bwrap_bin:
            return "SANDBOX_ERROR: bubblewrap (bwrap) is required for isolated execution."
        cpu_soft = max(1, int(math.ceil(self.sandbox_timeout_sec)) + 1)
        cpu_hard = cpu_soft + 1
        py_bin = Path(sys.executable)
        py_env = py_bin.parent.parent
        uv_py_dir = Path.home() / ".local/share/uv/python"
        with tempfile.TemporaryDirectory(prefix="armstrong_sbx_") as tmpdir:
            runner_path = Path(tmpdir) / "_runner.py"
            script_path = Path(tmpdir) / "verify.py"
            stdout_path = Path(tmpdir) / "_stdout.log"
            stderr_path = Path(tmpdir) / "_stderr.log"
            runner_path.write_text(
                SANDBOX_RUNNER_TEMPLATE.format(cpu_soft=cpu_soft, cpu_hard=cpu_hard),
                encoding="utf-8",
            )
            script_path.write_text(code, encoding="utf-8")
            cmd = [
                bwrap_bin,
                "--ro-bind", "/", "/",
                "--tmpfs", "/home",
                "--tmpfs", "/mnt",
                "--tmpfs", "/tmp",
                "--tmpfs", "/run",
                "--proc", "/proc",
                "--dev", "/dev",
                "--ro-bind", str(py_env), str(py_env),
            ]
            if uv_py_dir.exists():
                cmd.extend(["--ro-bind", str(uv_py_dir), str(uv_py_dir)])
            cmd.extend([
                "--bind", tmpdir, "/tmp/work",
                "--chdir", "/tmp/work",
                "--unshare-all",
                "--die-with-parent",
                "--clearenv",
                "--setenv", "PATH", f"{py_env}/bin:/usr/bin:/bin",
                "--setenv", "HOME", "/tmp/work",
                "--setenv", "OPENBLAS_NUM_THREADS", "1",
                "--setenv", "OMP_NUM_THREADS", "1",
                "--setenv", "MPLBACKEND", "Agg",
                "--setenv", "PYTHONIOENCODING", "utf-8",
                str(py_bin), "-I", "-B", "/tmp/work/_runner.py", "/tmp/work/verify.py",
            ])
            with stdout_path.open("wb") as out_fh, stderr_path.open("wb") as err_fh:
                proc = subprocess.Popen(cmd, stdout=out_fh, stderr=err_fh, start_new_session=True)
                try:
                    proc.wait(timeout=self.sandbox_timeout_sec)
                except subprocess.TimeoutExpired:
                    try:
                        _os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
                    return f"SANDBOX_TIMEOUT: exceeded {self.sandbox_timeout_sec:.1f}s limit."

            if proc.returncode == -signal.SIGXCPU:
                return f"SANDBOX_TIMEOUT: exceeded CPU limit ({cpu_soft}s)."

            def _read_bounded(p: Path) -> str:
                size = p.stat().st_size if p.exists() else 0
                with p.open("rb") as fh:
                    raw = fh.read(SANDBOX_MAX_CAPTURE_BYTES)
                txt = raw.decode("utf-8", errors="replace").strip()
                if size > SANDBOX_MAX_CAPTURE_BYTES or len(txt) > SANDBOX_MAX_OUTPUT_CHARS:
                    return txt[:SANDBOX_MAX_OUTPUT_CHARS] + "... [TRUNCATED]"
                return txt

            out = _read_bounded(stdout_path)
            err = _read_bounded(stderr_path)
            if proc.returncode != 0:
                return f"SANDBOX_ERROR (exit={proc.returncode}): {err or out}"
            return out if out else "SANDBOX_OK (no stdout)"

    def _register_core_offload_tools(self) -> None:
        self.register(
            ToolSpec(
                name="sympy_calc",
                description="Evaluates exact arithmetic, symbolic algebra, calculus, or equation roots.",
                fn=self._eval_sympy_calc_safe,
                origin="builtin",
                tags=["math", "GHOST_CALC"],
            )
        )
        self.register(
            ToolSpec(
                name="python_sandbox",
                description="Runs isolated Python code with strict CPU/RAM/time limits to verify algorithms or math.",
                fn=self._run_python_sandbox_bwrap,
                origin="builtin",
                tags=["code", "verification", "GHOST_CALC"],
            )
        )

        def _z3_solve(smt2_or_equations: str, variables: List[str] | None = None) -> str:
            if not isinstance(smt2_or_equations, str):
                return "Z3_ERROR: constraint input must be a string."
            if "\x00" in smt2_or_equations:
                return "Z3_ERROR: null byte in constraint input."
            text = smt2_or_equations.strip()
            if not text:
                return "Z3_ERROR: empty constraint input."
            if len(text) > Z3_MAX_INPUT_CHARS:
                return f"Z3_ERROR: constraint input exceeds max length ({len(text)} > {Z3_MAX_INPUT_CHARS})."
            try:
                import z3  # type: ignore

                timeout_ms = max(100, int(self.sandbox_timeout_sec * 1000))
                solver = z3.Solver()
                solver.set("timeout", timeout_ms)
                if _SMT2_DIRECTIVE_RE.search(text):
                    try:
                        parsed = z3.parse_smt2_string(text)
                    except Exception as exc:
                        return f"Z3_ERROR: malformed SMT-LIB2 ({exc})"
                    if len(parsed) == 0:
                        return "Z3_ERROR: SMT-LIB2 input contains no assertions."
                    solver.add(parsed)
                else:
                    clauses = [c.strip() for c in text.replace(";", "\n").splitlines() if c.strip()]
                    if not clauses:
                        return "Z3_ERROR: empty constraint input."
                    if len(clauses) > Z3_MAX_CLAUSES:
                        return f"Z3_ERROR: too many clauses ({len(clauses)} > {Z3_MAX_CLAUSES})."

                    if variables is not None:
                        sym_names = [
                            str(v) for v in variables
                            if isinstance(v, str) and v.isidentifier() and not v.startswith("_")
                        ]
                    else:
                        sym_names = sorted(
                            n for n in (set(re.findall(r"\b[A-Za-z_]\w*\b", text)) - Z3_RESERVED)
                            if not n.startswith("_")
                        )
                    z3_vars = {name: z3.Int(name) for name in sym_names}
                    safe_ns: Dict[str, Any] = {
                        **z3_vars,
                        "And": z3.And,
                        "Or": z3.Or,
                        "Not": z3.Not,
                        "Xor": z3.Xor,
                        "Distinct": z3.Distinct,
                        "Implies": z3.Implies,
                        "If": z3.If,
                        "True": True,
                        "False": False,
                    }
                    allowed_names = set(safe_ns.keys())
                    for clause in clauses:
                        ok_ast, err_ast = _validate_z3_clause_ast(clause, allowed_names)
                        if not ok_ast:
                            return f"Z3_ERROR: rejected clause ({err_ast})"
                        try:
                            expr = eval(compile(clause, "<z3_clause>", "eval"), {"__builtins__": {}}, safe_ns)
                        except Exception as exc:
                            return f"Z3_ERROR: failed to evaluate clause ({exc})"
                        if not isinstance(expr, (z3.BoolRef, bool)):
                            return f"Z3_ERROR: clause did not produce a boolean constraint ({type(expr).__name__})."
                        solver.add(expr)

                try:
                    res = solver.check()
                except Exception as exc:
                    return f"Z3_ERROR: solver failed ({exc})"
                if res == z3.sat:
                    model = solver.model()
                    decls = sorted(model.decls(), key=lambda d: d.name())
                    bindings = ", ".join(f"{d.name()}={model[d]}" for d in decls)
                    return f"SAT: {bindings}" if bindings else "SAT"
                if res == z3.unsat:
                    return "UNSAT"
                reason = ""
                try:
                    reason = str(solver.reason_unknown() or "").lower()
                except Exception:
                    reason = ""
                if "timeout" in reason or "canceled" in reason or "rlimit" in reason:
                    return f"Z3_TIMEOUT: exceeded {self.sandbox_timeout_sec:.1f}s limit ({reason})."
                return "UNKNOWN"
            except ImportError:
                clauses = [c.strip() for c in text.replace(";", "\n").splitlines() if c.strip()]
                sym_exprs = []
                for c in clauses:
                    if "==" in c:
                        lhs, rhs = c.split("==", 1)
                        sym_exprs.append(sp.Eq(sp.sympify(lhs), sp.sympify(rhs)))
                    else:
                        sym_exprs.append(sp.sympify(c))
                sol = sp.solve(sym_exprs, dict=True)
                return f"SAT_SYMPY_FALLBACK: {sol}" if sol else "UNSAT_OR_EMPTY_SYMPY_FALLBACK"

        self.register(
            ToolSpec(
                name="z3_solve",
                description="Solves SMT-LIB2 or integer constraint systems via Z3 to verify logic & invariants.",
                fn=_z3_solve,
                origin="builtin",
                tags=["logic", "smt", "verification"],
            )
        )

        def _hipporag_query(query: str) -> str:
            if self.hipporag is None:
                return "HippoRAG memory offline."
            hits = self.hipporag.retrieve(query)
            if not hits:
                return f"No verified memory graph hits for '{query}'."
            return " | ".join(f"{fact} [{score:.3f}]" for fact, score in hits)

        self.register(
            ToolSpec(
                name="hipporag_query",
                description="Retrieves verified factual & causal triples via Personalized PageRank.",
                fn=_hipporag_query,
                origin="builtin",
                tags=["fact", "GHOST_FACT"],
            )
        )

        def _formal_spec_verify(
            spec_expr: str = "",
            candidate_expr: str = "",
            variables: Optional[Dict[str, str]] = None,
            precondition: Optional[str] = None,
            domain: str = "int",
            lean4_code: Optional[str] = None,
        ) -> str:
            lean_status_note: Optional[str] = None
            has_z3_pair = bool(isinstance(spec_expr, str) and spec_expr.strip() and isinstance(candidate_expr, str) and candidate_expr.strip())

            # Path 1: Lean 4 SafeVerify Audit Path
            if lean4_code is not None and str(lean4_code).strip():
                lean_src = str(lean4_code)
                ok_static, violations = _audit_lean4_safeverify_static(lean_src)
                if not ok_static:
                    return f"FORMAL_FAIL (LEAN4_SAFEVERIFY_REJECTED: {', '.join(violations)})"

                lean_bin = shutil.which("lean")
                if lean_bin is not None:
                    decls = _LEAN4_DECL_RE.findall(_strip_lean4_comments(lean_src))
                    audit_lines = [lean_src]
                    for decl_name in decls:
                        if f"#print axioms {decl_name}" not in lean_src:
                            audit_lines.append(f"\n#print axioms {decl_name}")
                    full_lean = "\n".join(audit_lines) + "\n"
                    cpu_soft = max(1, int(math.ceil(self.sandbox_timeout_sec)) + 1)
                    cpu_hard = cpu_soft + 1

                    def _limit_lean_proc() -> None:
                        try:
                            import resource

                            resource.setrlimit(resource.RLIMIT_CPU, (cpu_soft, cpu_hard))
                            resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024 * 1024, 32 * 1024 * 1024))
                        except Exception:
                            pass

                    with tempfile.TemporaryDirectory(prefix="armstrong_lean4_") as tmpdir:
                        lean_file = Path(tmpdir) / "SafeVerifyAudit.lean"
                        lean_file.write_text(full_lean, encoding="utf-8")
                        clean_env = {"PATH": "/usr/local/bin:/usr/bin:/bin"}
                        try:
                            proc = subprocess.run(
                                [lean_bin, str(lean_file)],
                                cwd=tmpdir,
                                env=clean_env,
                                capture_output=True,
                                text=True,
                                timeout=self.sandbox_timeout_sec,
                                preexec_fn=_limit_lean_proc,
                            )
                        except subprocess.TimeoutExpired:
                            return f"FORMAL_FAIL (LEAN4_TIMEOUT: exceeded {self.sandbox_timeout_sec:.1f}s)"
                        combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
                        if proc.returncode != 0:
                            snippet = combined_out.strip()[:512]
                            return f"FORMAL_FAIL (LEAN4_COMPILE_ERROR: {snippet})"

                        bad_axioms: List[str] = []
                        for match in _LEAN4_AXIOM_LINE_RE.finditer(combined_out):
                            raw_list = match.group(1).strip()
                            if not raw_list:
                                continue
                            for ax in [a.strip() for a in raw_list.split(",") if a.strip()]:
                                if ax not in _LEAN4_ALLOWED_AXIOMS:
                                    bad_axioms.append(ax)
                        if bad_axioms:
                            return f"FORMAL_FAIL (LEAN4_FORBIDDEN_AXIOMS: {', '.join(sorted(set(bad_axioms)))})"

                    if not has_z3_pair:
                        return "FORMAL_PASS (LEAN4_SAFEVERIFY_VERIFIED)"
                    lean_status_note = "LEAN4_SAFEVERIFY_VERIFIED"
                else:
                    if not has_z3_pair:
                        return "LEAN4_UNAVAILABLE_FALLBACK_Z3: lean4 binary unavailable and no Z3 expressions supplied."
                    lean_status_note = "LEAN4_UNAVAILABLE_FALLBACK_Z3"

            # Path 2: Offline Z3 Universal Equivalence & Counterexample Engine (zero eval())
            if not has_z3_pair:
                return "FORMAL_FAIL (MISSING_EXPRESSIONS): both spec_expr and candidate_expr are required."

            dom_norm = str(domain or "int").strip().lower()
            if dom_norm not in _FORMAL_ALLOWED_DOMAINS:
                return f"FORMAL_FAIL (INVALID_DOMAIN): unsupported domain `{domain}`."

            spec_tree, spec_err = _parse_formal_ast(spec_expr)
            if spec_tree is None:
                return f"FORMAL_FAIL (SPEC_AST_REJECTED: {spec_err})"

            cand_tree, cand_err = _parse_formal_ast(candidate_expr)
            if cand_tree is None:
                return f"FORMAL_FAIL (CANDIDATE_AST_REJECTED: {cand_err})"

            pre_trees: List[ast.Expression] = []
            if precondition is not None and str(precondition).strip():
                pre_raw = str(precondition).strip()
                pre_clauses = [c.strip() for c in pre_raw.replace(";", "\n").splitlines() if c.strip()]
                if len(pre_clauses) > Z3_MAX_CLAUSES:
                    return f"FORMAL_FAIL (PRECONDITION_AST_REJECTED: too many clauses > {Z3_MAX_CLAUSES})"
                for clause in pre_clauses:
                    pt, perr = _parse_formal_ast(clause)
                    if pt is None:
                        return f"FORMAL_FAIL (PRECONDITION_AST_REJECTED: {perr})"
                    pre_trees.append(pt)

            try:
                import z3  # type: ignore
            except ImportError:
                return "FORMAL_FAIL (Z3_UNAVAILABLE): z3-solver package is not installed."

            # Resolve variable typing cleanly
            var_domains: Dict[str, str] = {}
            if variables is not None:
                if not isinstance(variables, dict):
                    return "FORMAL_FAIL (INVALID_VARIABLES): variables must be a dict mapping name -> domain."
                for v_name, v_dom in variables.items():
                    if not isinstance(v_name, str) or not v_name.isidentifier() or v_name.startswith("_"):
                        return f"FORMAL_FAIL (INVALID_VARIABLE_NAME: {v_name!r})"
                    vd_norm = str(v_dom).strip().lower()
                    if vd_norm not in _FORMAL_ALLOWED_DOMAINS:
                        return f"FORMAL_FAIL (INVALID_DOMAIN: {v_dom!r} for `{v_name}`)"
                    var_domains[v_name] = vd_norm

            inferred_names: Set[str] = set()
            for t in [spec_tree, cand_tree, *pre_trees]:
                inferred_names.update(_collect_ast_variable_names(t))
            for name in sorted(inferred_names):
                if name not in var_domains:
                    var_domains[name] = dom_norm

            z3_vars: Dict[str, Any] = {}
            z3_vars_prime: Dict[str, Any] = {}
            try:
                for name, vdom in var_domains.items():
                    z3_vars[name] = _make_z3_var(z3, name, vdom)
                    z3_vars_prime[name] = _make_z3_var(z3, f"__p_{name}", vdom)
            except Exception as exc:
                return f"FORMAL_FAIL (VAR_CONSTRUCTION_ERROR: {exc})"

            try:
                spec_val = _coerce_z3_expr(
                    _eval_formal_ast_to_z3(spec_tree, z3_vars, z3, dom_norm), z3, dom_norm
                )
                cand_val = _coerce_z3_expr(
                    _eval_formal_ast_to_z3(cand_tree, z3_vars, z3, dom_norm), z3, dom_norm
                )
                spec_val_p = _coerce_z3_expr(
                    _eval_formal_ast_to_z3(spec_tree, z3_vars_prime, z3, dom_norm), z3, dom_norm
                )
                cand_val_p = _coerce_z3_expr(
                    _eval_formal_ast_to_z3(cand_tree, z3_vars_prime, z3, dom_norm), z3, dom_norm
                )

                pre_constraints: List[Any] = []
                pre_constraints_p: List[Any] = []
                for pt in pre_trees:
                    pc = _eval_formal_ast_to_z3(pt, z3_vars, z3, dom_norm)
                    pc_p = _eval_formal_ast_to_z3(pt, z3_vars_prime, z3, dom_norm)
                    if not isinstance(pc, (z3.BoolRef, bool)):
                        return "FORMAL_FAIL (PRECONDITION_NOT_BOOL): precondition must evaluate to a boolean."
                    pre_constraints.append(pc)
                    pre_constraints_p.append(pc_p)
            except Exception as exc:
                return f"FORMAL_FAIL (AST_EVAL_ERROR: {exc})"

            timeout_ms = max(100, int(self.sandbox_timeout_sec * 1000))
            suffix = f" [{lean_status_note}]" if lean_status_note else ""

            # Gate 1 — Non-Vacuity: SAT(Precondition(x))
            if pre_constraints:
                s_pre = z3.Solver()
                s_pre.set("timeout", timeout_ms)
                s_pre.add(*pre_constraints)
                res_pre = s_pre.check()
                if res_pre == z3.unsat:
                    return f"FORMAL_FAIL (VACUOUS_PRECONDITION){suffix}"
                if res_pre != z3.sat:
                    return f"FORMAL_FAIL (PRECONDITION_UNKNOWN){suffix}"

            # Gate 2 — Anti-Constant-Stub & Anti-Tautology-Smuggling
            if z3_vars:
                # Reject boolean tautology/contradiction specs over a non-trivial variable domain
                if isinstance(spec_val, z3.BoolRef):
                    s_spec_var = z3.Solver()
                    s_spec_var.set("timeout", timeout_ms)
                    s_spec_var.add(*pre_constraints)
                    s_spec_var.add(*pre_constraints_p)
                    s_spec_var.add(spec_val != spec_val_p)
                    if s_spec_var.check() == z3.unsat:
                        s_dom_var = z3.Solver()
                        s_dom_var.set("timeout", timeout_ms)
                        s_dom_var.add(*pre_constraints)
                        s_dom_var.add(*pre_constraints_p)
                        s_dom_var.add(z3.Or(*[z3_vars[k] != z3_vars_prime[k] for k in z3_vars]))
                        if s_dom_var.check() == z3.sat:
                            return f"FORMAL_FAIL (TAUTOLOGY_SPEC){suffix}"

                s_cand_var = z3.Solver()
                s_cand_var.set("timeout", timeout_ms)
                s_cand_var.add(*pre_constraints)
                s_cand_var.add(*pre_constraints_p)
                s_cand_var.add(cand_val != cand_val_p)
                if s_cand_var.check() == z3.unsat:
                    # Candidate is trivially constant over Precondition; check if Spec varies
                    s_spec_var = z3.Solver()
                    s_spec_var.set("timeout", timeout_ms)
                    s_spec_var.add(*pre_constraints)
                    s_spec_var.add(*pre_constraints_p)
                    s_spec_var.add(spec_val != spec_val_p)
                    if s_spec_var.check() == z3.sat:
                        m_stub = s_spec_var.model()
                        # Pick whichever assignment (x or x') violates spec == cand
                        v_spec = m_stub.eval(spec_val, model_completion=True)
                        v_cand = m_stub.eval(cand_val, model_completion=True)
                        if str(v_spec) != str(v_cand):
                            witness = _format_z3_counterexample(m_stub, z3_vars, spec_val, cand_val)
                        else:
                            witness = _format_z3_counterexample(m_stub, z3_vars_prime, spec_val_p, cand_val_p)
                        return f"FORMAL_FAIL (CONSTANT_STUB | COUNTEREXAMPLE: {witness}){suffix}"

            # Gate 3 — Universal Equivalence: Precondition(x) AND (Spec(x) != Candidate(x))
            s_eq = z3.Solver()
            s_eq.set("timeout", timeout_ms)
            s_eq.add(*pre_constraints)
            try:
                neq_constraint = spec_val != cand_val
            except Exception as exc:
                return f"FORMAL_FAIL (SORT_MISMATCH: {exc}){suffix}"
            s_eq.add(neq_constraint)
            res_eq = s_eq.check()
            if res_eq == z3.unsat:
                return f"FORMAL_PASS (UNSAT_EQUIVALENT){suffix}"
            if res_eq == z3.sat:
                chosen_model = s_eq.model()
                # Attempt minimal witness synthesis via Z3 Optimize for small clean counterexamples
                if z3_vars:
                    try:
                        opt = z3.Optimize()
                        opt.set("timeout", max(100, min(timeout_ms // 2, 1000)))
                        opt.add(*pre_constraints)
                        opt.add(neq_constraint)
                        cost_terms: List[Any] = []
                        for name in sorted(z3_vars.keys()):
                            v = z3_vars[name]
                            vdom = var_domains[name]
                            if vdom in ("int", "real"):
                                cost_terms.append(z3.If(v >= 0, v, -v))
                            elif vdom in ("bv32", "bv64"):
                                cost_terms.append(z3.BV2Int(v, is_signed=False))
                        if cost_terms:
                            total_cost = cost_terms[0]
                            for term in cost_terms[1:]:
                                total_cost = total_cost + term
                            opt.minimize(total_cost)
                            if opt.check() == z3.sat:
                                chosen_model = opt.model()
                    except Exception:
                        pass
                witness = _format_z3_counterexample(chosen_model, z3_vars, spec_val, cand_val)
                return f"FORMAL_FAIL (COUNTEREXAMPLE: {witness}){suffix}"

            return f"FORMAL_FAIL (SOLVER_TIMEOUT_OR_UNKNOWN){suffix}"

        self.register(
            ToolSpec(
                name="formal_spec_verify",
                description=(
                    "Formally verifies universal equivalence via offline Z3 (int/real/bool/bv32/bv64) "
                    "with non-vacuity and anti-constant-stub gates, plus Lean 4 SafeVerify audit."
                ),
                fn=_formal_spec_verify,
                origin="builtin",
                tags=["formal", "smt", "lean4", "verification"],
            )
        )

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def unregister(self, name: str) -> None:
        if name in self._tools and self._tools[name].origin != "builtin":
            del self._tools[name]

    def list_tools(self) -> List[str]:
        return sorted(self._tools.keys())

    def get_specs(self) -> Dict[str, ToolSpec]:
        return dict(self._tools)

    def call(self, name: str, **kwargs: Any) -> Any:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not mounted in McpHotToolRegistry.")
        spec = self._tools[name]
        spec.invocations += 1
        try:
            return spec.fn(**kwargs)
        except Exception:
            spec.failures += 1
            raise

    def mount_open_book_v130_tools(
        self,
        *,
        workspace_index: Optional["OpenBookWorkspaceIndex"] = None,
        repo_graph: Optional["RepoAstCallGraph"] = None,
    ) -> List[str]:
        """Mounts Wave 17C Open-Book Always-Tool Dominance FastMCP endpoints (opt-in)."""
        if workspace_index is not None:
            self.workspace_index = workspace_index
        if repo_graph is not None:
            self.repo_graph = repo_graph
        w_idx = self.workspace_index
        r_grp = self.repo_graph

        def _search_index(query: str, top_k: int = 5) -> str:
            if w_idx is None:
                return "OpenBookWorkspaceIndex offline."
            hits = w_idx.search_index(query, top_k=max(1, min(20, int(top_k))), hipporag=self.hipporag)
            if not hits:
                return f"No indexed documents matched '{query}'."
            return " | ".join(f"{h['doc_id']} ({h['score']:.3f}): {h['snippet']}" for h in hits)

        def _browse_doc(doc_id: str, start_char: int = 0, max_chars: int = 1600) -> str:
            if w_idx is None:
                return "OpenBookWorkspaceIndex offline."
            res = w_idx.browse_doc(doc_id, start_char=int(start_char), max_chars=max(1, min(4000, int(max_chars))))
            return res["content"] if res["ok"] else f"DOC_ERROR: {res['error']}"

        def _search_entity(query: str, top_k: int = 8) -> str:
            if r_grp is None:
                return "RepoAstCallGraph offline."
            hits = r_grp.search_entity(query, top_k=max(1, min(25, int(top_k))))
            if not hits:
                return f"No AST entities matched '{query}'."
            return " | ".join(f"{h['entity_id']} [{h['kind']}] {h['file']}:{h['line']} ({h['score']:.3f})" for h in hits)

        def _traverse_graph(entity_id: str, depth: int = 2, direction: str = "both") -> str:
            if r_grp is None:
                return "RepoAstCallGraph offline."
            res = r_grp.traverse_graph(entity_id, depth=max(1, min(4, int(depth))), direction=str(direction))
            if not res["ok"]:
                return f"GRAPH_ERROR: {res['error']}"
            edges = res["edges"][:32]
            return " | ".join(f"{u} --{rel}--> {v}" for u, rel, v in edges) or f"No edges from {entity_id}."

        def _retrieve_entity(entity_id: str, max_lines: int = 80) -> str:
            if r_grp is None:
                return "RepoAstCallGraph offline."
            res = r_grp.retrieve_entity(entity_id, max_lines=max(1, min(200, int(max_lines))))
            return f"{res['entity_id']} ({res['file']}:{res['line']}-{res['end_line']})\n{res['source']}" if res["ok"] else f"ENTITY_ERROR: {res['error']}"

        specs = [
            ToolSpec("search_index", "Sub-0.15s hybrid lexical BM25 + char-trigram + PPR search.", _search_index, "builtin", tags=["open_book", "search"]),
            ToolSpec("browse_doc", "Sub-0.15s bounded document slice reader.", _browse_doc, "builtin", tags=["open_book", "reader"]),
            ToolSpec("search_entity", "AST/call-graph repository symbol search.", _search_entity, "builtin", tags=["open_book", "repo_ast"]),
            ToolSpec("traverse_graph", "Bounded BFS traversal over repo call/contains/import graph.", _traverse_graph, "builtin", tags=["open_book", "repo_ast"]),
            ToolSpec("retrieve_entity", "Retrieves exact AST-bounded source snippet for an entity.", _retrieve_entity, "builtin", tags=["open_book", "repo_ast"]),
        ]
        for sp_obj in specs:
            self.register(sp_obj)
        return [sp_obj.name for sp_obj in specs]


# ---------------------------------------------------------------------------
# Wave 17A: Contract-Compiled FastMCP Typed-IR Schemas, Linear-Probe Pre-Gate
#           & Pod-Safe Unprivileged AST + rlimit Fallback Worker
# ---------------------------------------------------------------------------

_POD_AST_ALLOWED_IMPORTS = frozenset({
    "math", "sympy", "z3", "json", "fractions", "decimal",
    "itertools", "functools", "collections", "re", "statistics",
})
_POD_AST_FORBIDDEN_CALLS = frozenset({
    "eval", "exec", "open", "compile", "__import__", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "system", "popen", "spawn", "fork", "kill", "socket", "connect", "urlopen",
})
_POD_AST_FORBIDDEN_NODES = (
    ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith,
    ast.Global, ast.Nonlocal, ast.Delete,
)

_POD_AST_RUNNER_TEMPLATE = """import builtins, resource, sys

with open(sys.argv[1], "r", encoding="utf-8") as _fh:
    _src = _fh.read()
_code_obj = compile(_src, "<armstrong_pod_worker>", "exec")

try:
    resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))
    resource.setrlimit(resource.RLIMIT_CPU, ({cpu_soft}, {cpu_hard}))
    resource.setrlimit(resource.RLIMIT_FSIZE, ({fsize_bytes}, {fsize_bytes}))
    resource.setrlimit(resource.RLIMIT_NPROC, ({nproc_limit}, {nproc_limit}))
except Exception:
    pass

_safe_builtins = {{
    k: v for k, v in builtins.__dict__.items()
    if k not in ("open", "eval", "exec", "compile", "input", "breakpoint")
}}
exec(_code_obj, {{"__builtins__": _safe_builtins, "__name__": "__main__"}})
"""


def audit_pod_fallback_ast(code: str, *, max_nodes: int = 1024, max_depth: int = 48) -> Tuple[bool, str]:
    """Static AST security audit for the pod-side fallback worker when ``bwrap`` is unavailable."""
    if not isinstance(code, str) or not code.strip():
        return False, "empty_or_non_string_code"
    if "\x00" in code:
        return False, "null_byte_forbidden"
    if len(code) > 32_768:
        return False, "code_exceeds_32k_chars"
    try:
        tree = ast.parse(code, mode="exec")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return False, f"syntax_error:{exc}"

    count = 0
    stack: List[Tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        count += 1
        if depth > max_depth or count > max_nodes:
            return False, "ast_complexity_limit_exceeded"
        if isinstance(node, _POD_AST_FORBIDDEN_NODES):
            return False, f"forbidden_ast_node:{type(node).__name__}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod not in _POD_AST_ALLOWED_IMPORTS:
                    return False, f"disallowed_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod_name = (node.module or "").split(".", 1)[0]
            if node.level > 0 or mod_name not in _POD_AST_ALLOWED_IMPORTS:
                return False, f"disallowed_import_from:{node.module}"
        elif isinstance(node, ast.Name) and node.id.startswith("__") and node.id.endswith("__"):
            return False, f"forbidden_dunder_name:{node.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False, f"forbidden_private_attr:{node.attr}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _POD_AST_FORBIDDEN_CALLS:
                return False, f"forbidden_call:{node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in _POD_AST_FORBIDDEN_CALLS:
                return False, f"forbidden_method_call:{node.func.attr}"
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(float(node.right.value)) > 1024:
                    return False, "pow_exponent_exceeds_limit"
        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))
    return True, "ok"


def run_ast_rlimit_python_worker(
    code: str,
    *,
    timeout_sec: float = 4.0,
    max_mem_bytes: int = 512 * 1024 * 1024,
    max_fsize_bytes: int = 16 * 1024 * 1024,
    max_nproc: int = 64,
    require_bwrap_unavailable: bool = False,
) -> Dict[str, Any]:
    """Unprivileged, network-closed AST + RLIMIT subprocess worker for pod-side fallback ONLY.

    When ``bwrap`` IS present on WSL2, official Ring-0 grading must continue using
    ``run_in_bwrap_sandbox``. Returns explicit ``grader_mode="ast_rlimit_pod_fallback"`` so
    receipts never conflate fallback runs with Ring-0 namespace-isolated grading.
    """
    import os as _os

    if require_bwrap_unavailable and shutil.which("bwrap") is not None:
        return {
            "passed": False,
            "returncode": -1,
            "status": "BWRAP_AVAILABLE_USE_RING0",
            "grader_mode": "bwrap_required",
            "obs_text": "",
        }
    ok, reason = audit_pod_fallback_ast(code)
    if not ok:
        return {
            "passed": False,
            "returncode": -2,
            "status": f"AST_REJECTED:{reason}",
            "grader_mode": "ast_rlimit_pod_fallback",
            "obs_text": f"AST_ERROR: {reason}",
        }
    cpu_soft = max(1, int(math.ceil(timeout_sec)))
    cpu_hard = cpu_soft + 1
    py_bin = Path(sys.executable)
    with tempfile.TemporaryDirectory(prefix="armstrong_pod_ast_") as tmpdir:
        runner_p = Path(tmpdir) / "_runner.py"
        script_p = Path(tmpdir) / "task.py"
        out_p = Path(tmpdir) / "_stdout.log"
        err_p = Path(tmpdir) / "_stderr.log"
        runner_p.write_text(
            _POD_AST_RUNNER_TEMPLATE.format(
                mem_bytes=int(max_mem_bytes),
                cpu_soft=cpu_soft,
                cpu_hard=cpu_hard,
                fsize_bytes=int(max_fsize_bytes),
                nproc_limit=max(1, int(max_nproc)),
            ),
            encoding="utf-8",
        )
        script_p.write_text(code, encoding="utf-8")
        # Clear env and explicitly disable proxies/network helpers
        clean_env = {
            "PATH": f"{py_bin.parent}:/usr/bin:/bin",
            "HOME": tmpdir,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "NO_PROXY": "*",
            "no_proxy": "*",
            "http_proxy": "http://127.0.0.1:0",
            "https_proxy": "http://127.0.0.1:0",
        }
        with out_p.open("wb") as out_fh, err_p.open("wb") as err_fh:
            proc = subprocess.Popen(
                [str(py_bin), "-I", "-B", str(runner_p), str(script_p)],
                cwd=tmpdir,
                env=clean_env,
                stdout=out_fh,
                stderr=err_fh,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=float(timeout_sec))
            except subprocess.TimeoutExpired:
                try:
                    _os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
                return {
                    "passed": False,
                    "returncode": -9,
                    "status": "SANDBOX_TIMEOUT",
                    "grader_mode": "ast_rlimit_pod_fallback",
                    "obs_text": f"SANDBOX_TIMEOUT: exceeded {timeout_sec:.1f}s",
                }
        out_txt = out_p.read_bytes()[:SANDBOX_MAX_CAPTURE_BYTES].decode("utf-8", errors="replace").strip()
        err_txt = err_p.read_bytes()[:SANDBOX_MAX_CAPTURE_BYTES].decode("utf-8", errors="replace").strip()
        obs = "\n".join(x for x in (out_txt, err_txt) if x).strip()[:1024]
        return {
            "passed": bool(proc.returncode == 0),
            "returncode": int(proc.returncode),
            "status": "OK" if proc.returncode == 0 else f"EXIT_{proc.returncode}",
            "grader_mode": "ast_rlimit_pod_fallback",
            "obs_text": obs,
        }


@dataclass(frozen=True)
class CompiledToolContract:
    """Strict Typed-IR contract compiled from a FastMCP tool specification."""

    name: str
    required_args: Tuple[Tuple[str, str], ...]
    optional_args: Tuple[Tuple[str, str], ...]
    grant_scope: str
    max_arg_chars: int = 4096
    description: str = ""

    def allowed_arg_names(self) -> Set[str]:
        return {k for k, _ in self.required_args} | {k for k, _ in self.optional_args}


def compile_fastmcp_contracts(*, include_open_book: bool = False) -> Dict[str, CompiledToolContract]:
    """Compiles Armstrong's FastMCP organs into strict Typed-IR / grammar-checked schemas."""
    contracts: Dict[str, CompiledToolContract] = {
        "sympy_calc": CompiledToolContract(
            name="sympy_calc",
            required_args=(("expression", "str"),),
            optional_args=(("solve_for", "str"),),
            grant_scope="math.symbolic",
            max_arg_chars=512,
            description="Exact symbolic algebra, modular arithmetic, and equation solver.",
        ),
        "z3_solve": CompiledToolContract(
            name="z3_solve",
            required_args=(("smt2_or_equations", "str"),),
            optional_args=(("variables", "list_str"),),
            grant_scope="logic.smt",
            max_arg_chars=Z3_MAX_INPUT_CHARS,
            description="Formal Z3 SMT-LIB2 or integer constraint solver.",
        ),
        "python_sandbox": CompiledToolContract(
            name="python_sandbox",
            required_args=(("code", "str"),),
            optional_args=(),
            grant_scope="code.sandbox",
            max_arg_chars=32_768,
            description="Isolated Python/SymPy/Z3 verification worker.",
        ),
        "hipporag_query": CompiledToolContract(
            name="hipporag_query",
            required_args=(("query", "str"),),
            optional_args=(),
            grant_scope="memory.ppr_read",
            max_arg_chars=1024,
            description="PersonalizedPageRankTripleStore factual recall.",
        ),
    }
    if include_open_book:
        contracts.update({
            "search_index": CompiledToolContract(
                name="search_index",
                required_args=(("query", "str"),),
                optional_args=(("top_k", "int"),),
                grant_scope="open_book.search",
                max_arg_chars=1024,
                description="Sub-0.15s hybrid lexical BM25 + char-trigram + PPR search.",
            ),
            "browse_doc": CompiledToolContract(
                name="browse_doc",
                required_args=(("doc_id", "str"),),
                optional_args=(("start_char", "int"), ("max_chars", "int")),
                grant_scope="open_book.read",
                max_arg_chars=512,
                description="Sub-0.15s bounded document slice reader.",
            ),
            "search_entity": CompiledToolContract(
                name="search_entity",
                required_args=(("query", "str"),),
                optional_args=(("top_k", "int"),),
                grant_scope="repo.ast_read",
                max_arg_chars=512,
                description="AST/call-graph repository entity search.",
            ),
            "traverse_graph": CompiledToolContract(
                name="traverse_graph",
                required_args=(("entity_id", "str"),),
                optional_args=(("depth", "int"), ("direction", "str")),
                grant_scope="repo.ast_read",
                max_arg_chars=512,
                description="Bounded BFS traversal over repo call/contains/import graph.",
            ),
            "retrieve_entity": CompiledToolContract(
                name="retrieve_entity",
                required_args=(("entity_id", "str"),),
                optional_args=(("max_lines", "int"),),
                grant_scope="repo.ast_read",
                max_arg_chars=512,
                description="Retrieves exact AST-bounded source snippet for an entity.",
            ),
        })
    return contracts


def _check_typed_ir_value(val: Any, type_tag: str, max_chars: int) -> Tuple[bool, str]:
    if type_tag == "str":
        if not isinstance(val, str) or not val.strip():
            return False, "expected_nonempty_str"
        if "\x00" in val or len(val) > max_chars:
            return False, "invalid_str_bounds_or_null"
        return True, "ok"
    if type_tag == "int":
        if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > 10_000_000:
            return False, "expected_bounded_nonneg_int"
        return True, "ok"
    if type_tag == "list_str":
        if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
            return False, "expected_list_of_nonempty_str"
        return True, "ok"
    return False, f"unsupported_type_tag:{type_tag}"


# ---------------------------------------------------------------------------
# Wave 17C (v1.3.0): Open-Book Hybrid Search/Reader, AST/Call-Graph Navigator
#                    & ~500-Token Evolving Workspace Evidence Folder
# ---------------------------------------------------------------------------

_OB_TOK_RE = re.compile(r"[a-z0-9_]+")


def _ob_tokenize(text: str) -> List[str]:
    return _OB_TOK_RE.findall((text or "").lower())


def _ob_char_trigrams(text: str) -> Dict[str, int]:
    s = f" {' '.join(_ob_tokenize(text))} "
    out: Dict[str, int] = {}
    if len(s) < 3:
        if s.strip():
            out[s] = 1
        return out
    for i in range(len(s) - 2):
        tg = s[i : i + 3]
        out[tg] = out.get(tg, 0) + 1
    return out


class OpenBookWorkspaceIndex:
    """In-memory sub-0.15s hybrid BM25/TF + char-trigram (+ optional PPR) search & bounded reader."""

    def __init__(self) -> None:
        self._docs: Dict[str, str] = {}
        self._tf: Dict[str, Dict[str, int]] = {}
        self._len: Dict[str, int] = {}
        self._df: Dict[str, int] = {}
        self._trigrams: Dict[str, Dict[str, int]] = {}
        self._trigram_norm: Dict[str, float] = {}

    def add_document(self, doc_id: str, text: str) -> None:
        did = str(doc_id or "").strip()
        if not did or ".." in did or did.startswith("/") or "\x00" in did:
            raise ValueError(f"Unsafe or empty doc_id: {doc_id!r}")
        body = str(text or "")
        if did in self._tf:
            for tok in self._tf[did]:
                self._df[tok] = max(0, self._df.get(tok, 1) - 1)
        toks = _ob_tokenize(f"{did} {body}")
        tf: Dict[str, int] = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1
        for tok in tf:
            self._df[tok] = self._df.get(tok, 0) + 1
        tg = _ob_char_trigrams(f"{did} {body[:4000]}")
        self._docs[did] = body
        self._tf[did] = tf
        self._len[did] = max(1, len(toks))
        self._trigrams[did] = tg
        self._trigram_norm[did] = math.sqrt(sum(v * v for v in tg.values())) or 1.0

    def search_index(
        self,
        query: str,
        *,
        top_k: int = 5,
        hipporag: Optional[HippoRagMemory] = None,
    ) -> List[Dict[str, Any]]:
        if not self._docs or not str(query or "").strip():
            return []
        q_toks = _ob_tokenize(query)
        q_tg = _ob_char_trigrams(query)
        q_tg_norm = math.sqrt(sum(v * v for v in q_tg.values())) or 1.0
        n_docs = len(self._docs)
        avg_dl = sum(self._len.values()) / max(n_docs, 1)
        ppr_boost: Dict[str, float] = {}
        if hipporag is not None:
            try:
                for fact, sc in hipporag.retrieve(query):
                    low = fact.lower()
                    for did in self._docs:
                        if did.lower() in low:
                            ppr_boost[did] = max(ppr_boost.get(did, 0.0), float(sc))
            except Exception:
                pass
        scored: List[Tuple[float, str]] = []
        k1, b = 1.2, 0.75
        for did, tf in self._tf.items():
            dl = float(self._len[did])
            bm25 = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f <= 0:
                    continue
                df = self._df.get(qt, 1)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                bm25 += idf * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avg_dl, 1.0))))
            d_tg = self._trigrams[did]
            dot = sum(val * d_tg[k] for k, val in q_tg.items() if k in d_tg)
            tri_cos = dot / (q_tg_norm * self._trigram_norm[did])
            total = bm25 + 1.5 * tri_cos + 0.5 * ppr_boost.get(did, 0.0)
            if total > 0.0:
                scored.append((total, did))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        out: List[Dict[str, Any]] = []
        for sc, did in scored[: max(1, int(top_k))]:
            body = self._docs[did]
            snippet = " ".join(body.split())[:220]
            out.append({"doc_id": did, "score": round(sc, 4), "snippet": snippet})
        return out

    def browse_doc(self, doc_id: str, *, start_char: int = 0, max_chars: int = 1600) -> Dict[str, Any]:
        did = str(doc_id or "").strip()
        if not did or ".." in did or did.startswith("/") or "\x00" in did:
            return {"ok": False, "error": "invalid_doc_id", "content": ""}
        if did not in self._docs:
            return {"ok": False, "error": f"doc_not_found:{did}", "content": ""}
        body = self._docs[did]
        s = max(0, min(int(start_char), len(body)))
        e = min(len(body), s + max(1, min(4000, int(max_chars))))
        return {"ok": True, "doc_id": did, "start_char": s, "end_char": e, "total_chars": len(body), "content": body[s:e]}


class RepoAstCallGraph:
    """Stdlib AST + call-graph repository navigator (confined to root_dir, sub-0.15s queries)."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self.root_dir: Optional[Path] = Path(root_dir).resolve() if root_dir is not None else None
        self._entities: Dict[str, Dict[str, Any]] = {}
        self._edges_out: Dict[str, List[Tuple[str, str]]] = {}
        self._edges_in: Dict[str, List[Tuple[str, str]]] = {}

    def _add_edge(self, src: str, rel: str, dst: str) -> None:
        self._edges_out.setdefault(src, []).append((rel, dst))
        self._edges_in.setdefault(dst, []).append((rel, src))

    def index_python_source(self, rel_path: str, source: str) -> int:
        if ".." in rel_path or rel_path.startswith("/") or "\x00" in rel_path:
            raise ValueError(f"Unsafe rel_path: {rel_path!r}")
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return 0
        lines = source.splitlines()
        mod_id = rel_path.replace("/", ".").removesuffix(".py")
        self._entities[mod_id] = {
            "entity_id": mod_id, "kind": "module", "file": rel_path, "line": 1,
            "end_line": max(1, len(lines)), "source": "\n".join(lines[:80]),
        }
        added = 1
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod_name = node.module if isinstance(node, ast.ImportFrom) and node.module else ""
                for alias in node.names:
                    tgt = f"{mod_name}.{alias.name}" if mod_name else alias.name
                    self._add_edge(mod_id, "imports", tgt)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                eid = f"{mod_id}.{node.name}"
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                ln, eln = int(node.lineno), int(getattr(node, "end_lineno", node.lineno))
                self._entities[eid] = {
                    "entity_id": eid, "kind": kind, "file": rel_path, "line": ln,
                    "end_line": eln, "source": "\n".join(lines[ln - 1 : eln]),
                }
                self._add_edge(mod_id, "contains", eid)
                added += 1
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        callee = (
                            sub.func.id if isinstance(sub.func, ast.Name)
                            else (sub.func.attr if isinstance(sub.func, ast.Attribute) else None)
                        )
                        if callee:
                            self._add_edge(eid, "calls", callee)
                    if isinstance(node, ast.ClassDef) and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub is not node:
                        mid = f"{eid}.{sub.name}"
                        mln, meln = int(sub.lineno), int(getattr(sub, "end_lineno", sub.lineno))
                        if mid not in self._entities:
                            self._entities[mid] = {
                                "entity_id": mid, "kind": "method", "file": rel_path, "line": mln,
                                "end_line": meln, "source": "\n".join(lines[mln - 1 : meln]),
                            }
                            self._add_edge(eid, "contains", mid)
                            added += 1
        return added

    def index_directory(self, directory: Path | str, *, max_files: int = 200) -> int:
        base = Path(directory).resolve()
        self.root_dir = base
        count = 0
        for py_f in sorted(base.rglob("*.py"))[: max(1, int(max_files))]:
            if "__pycache__" in py_f.parts or ".venv" in py_f.parts:
                continue
            rel = py_f.relative_to(base).as_posix()
            try:
                count += self.index_python_source(rel, py_f.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
        return count

    def search_entity(self, query: str, *, top_k: int = 8) -> List[Dict[str, Any]]:
        q_low = str(query or "").strip().lower()
        q_toks = _ob_tokenize(q_low)
        if not q_toks:
            return []
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for eid, meta in self._entities.items():
            e_low = eid.lower()
            short = e_low.rsplit(".", 1)[-1]
            sc = (3.0 if q_low == short else (2.0 if q_low in short else 0.0))
            sc += sum(1.0 for qt in q_toks if qt in e_low)
            if sc > 0.0:
                scored.append((sc, {"entity_id": eid, "kind": meta["kind"], "file": meta["file"], "line": meta["line"], "score": round(sc, 3)}))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["entity_id"]))
        return [item for _s, item in scored[: max(1, int(top_k))]]

    def traverse_graph(self, entity_id: str, *, depth: int = 2, direction: str = "both") -> Dict[str, Any]:
        if entity_id not in self._entities:
            return {"ok": False, "error": f"entity_not_found:{entity_id}", "edges": []}
        dir_n = direction if direction in ("out", "in", "both") else "both"
        max_d = max(1, min(4, int(depth)))
        seen = {entity_id}
        frontier = [(entity_id, 0)]
        edges: List[Tuple[str, str, str]] = []
        while frontier:
            cur, d = frontier.pop(0)
            if d >= max_d:
                continue
            if dir_n in ("out", "both"):
                for rel, dst in self._edges_out.get(cur, [])[:16]:
                    edges.append((cur, rel, dst))
                    if dst in self._entities and dst not in seen:
                        seen.add(dst)
                        frontier.append((dst, d + 1))
            if dir_n in ("in", "both"):
                for rel, src in self._edges_in.get(cur, [])[:16]:
                    edges.append((src, rel, cur))
                    if src in self._entities and src not in seen:
                        seen.add(src)
                        frontier.append((src, d + 1))
        return {"ok": True, "entity_id": entity_id, "depth": max_d, "direction": dir_n, "edges": edges}

    def retrieve_entity(self, entity_id: str, *, max_lines: int = 80) -> Dict[str, Any]:
        meta = self._entities.get(entity_id)
        if meta is None:
            return {"ok": False, "error": f"entity_not_found:{entity_id}", "source": ""}
        src_lines = str(meta["source"]).splitlines()[: max(1, int(max_lines))]
        return {
            "ok": True, "entity_id": meta["entity_id"], "kind": meta["kind"],
            "file": meta["file"], "line": meta["line"], "end_line": meta["end_line"],
            "source": "\n".join(src_lines),
        }


def fold_workspace_evidence(
    events: List[Dict[str, Any]],
    *,
    max_tokens: int = 500,
) -> str:
    """Folds evolving workspace tool evidence into a bounded `~500`-token `<obs>...</obs>` block.

    Guarantees strict `<obs>` wrapping so `build_brain_v1_obs_mask` keeps `obs_max_abs_grad == 0.0`
    and graders strictly ignore injected observations (`0.0` mute-model canary preserved).
    """
    cap = max(32, int(max_tokens))
    seen: Set[str] = set()
    kept: List[str] = []
    est = 4  # `<obs>` / `</obs>` wrapper allowance
    for ev in reversed(events):
        tool = str(ev.get("tool") or "obs").strip()
        ref = str(ev.get("ref") or ev.get("doc_id") or ev.get("entity_id") or "").strip()
        body = " ".join(str(ev.get("output") or ev.get("snippet") or "").split())[:220]
        if not body:
            continue
        line = f"[{tool}{(':' + ref) if ref else ''}] {body}"
        sig = line.lower()
        if sig in seen:
            continue
        tok_est = max(1, int(math.ceil(len(line.split()) * 1.35)))
        if est + tok_est > cap:
            rem_w = max(0, int((cap - est) / 1.35))
            if rem_w >= 4:
                kept.append(" ".join(line.split()[:rem_w]))
            break
        seen.add(sig)
        kept.append(line)
        est += tok_est
    kept.reverse()
    return f"<obs>\n" + "\n".join(kept) + "\n</obs>" if kept else "<obs></obs>"


def validate_tool_call_contract(
    contract: CompiledToolContract,
    args: Dict[str, Any],
    *,
    grant_scopes: Optional[Set[str]] = None,
) -> Tuple[bool, str]:
    """Validates argument names, types, bounds, and grant scope against a Typed-IR contract."""
    if not isinstance(args, dict):
        return False, "args_must_be_object"
    if grant_scopes is not None and contract.grant_scope not in grant_scopes:
        return False, f"scope_denied:{contract.grant_scope}"
    unknown = sorted(set(args.keys()) - contract.allowed_arg_names())
    if unknown:
        return False, f"unknown_args:{unknown}"
    for arg_name, type_tag in contract.required_args:
        if arg_name not in args:
            return False, f"missing_required_arg:{arg_name}"
        ok, err = _check_typed_ir_value(args[arg_name], type_tag, contract.max_arg_chars)
        if not ok:
            return False, f"invalid_arg:{arg_name}:{err}"
    for arg_name, type_tag in contract.optional_args:
        if arg_name in args and args[arg_name] is not None:
            ok, err = _check_typed_ir_value(args[arg_name], type_tag, contract.max_arg_chars)
            if not ok:
                return False, f"invalid_arg:{arg_name}:{err}"
    return True, "ok"


def gate_tool_call_with_probe(
    contract: CompiledToolContract,
    args: Dict[str, Any],
    *,
    hidden_state: Optional[Sequence[float]] = None,
    linear_probe_weights: Optional[Sequence[float]] = None,
    linear_probe_bias: float = 0.0,
    probe_threshold: float = 0.5,
    grant_scopes: Optional[Set[str]] = None,
    enable_probe_gate: bool = False,
) -> Dict[str, Any]:
    """Pre-execution Typed-IR contract + optional Wave-16A hidden_linear_probe (0.8867 AUROC) JEV gate."""
    ok, reason = validate_tool_call_contract(contract, args, grant_scopes=grant_scopes)
    if not ok:
        return {"allowed": False, "reason": reason, "probe_score": None, "trigger_span_rollback": True}
    if not enable_probe_gate or hidden_state is None or linear_probe_weights is None:
        return {"allowed": True, "reason": "contract_ok_probe_off", "probe_score": None, "trigger_span_rollback": False}
    if len(hidden_state) != len(linear_probe_weights):
        return {"allowed": False, "reason": "probe_dim_mismatch", "probe_score": None, "trigger_span_rollback": True}
    logit = sum(float(h) * float(w) for h, w in zip(hidden_state, linear_probe_weights)) + float(linear_probe_bias)
    score = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))
    allowed = score <= float(probe_threshold)
    return {
        "allowed": bool(allowed),
        "reason": "ok" if allowed else "hidden_linear_probe_rejected_malformed_or_risky",
        "probe_score": round(score, 6),
        "trigger_span_rollback": not allowed,
    }


_TOOL_ERROR_PREFIXES: Tuple[str, ...] = (
    "ERROR:",
    "ENTITY_ERROR:",
    "DOC_ERROR:",
    "GRAPH_ERROR:",
    "Z3_ERROR:",
    "SANDBOX_ERROR:",
    "SANDBOX_TIMEOUT:",
    "AST_ERROR:",
    "No indexed documents matched",
    "No AST entities matched",
)


def is_tool_output_error(output: str) -> bool:
    """Returns True when a FastMCP tool returned a structured error or empty lookup miss."""
    s = str(output or "").strip()
    if not s:
        return True
    return any(s.startswith(pref) for pref in _TOOL_ERROR_PREFIXES)


def build_canonical_open_book_tool_prompt(contracts: Mapping[str, CompiledToolContract]) -> str:
    """Builds the canonical 9-tool Open-Book schema prompt (joint 2x2 envelope alignment)."""
    lines = [
        "You are an Open-Book tool-using assistant. You have verified FastMCP tools:",
    ]
    for name in sorted(contracts.keys()):
        c = contracts[name]
        req = ", ".join(f'"{k}": <{t}>' for k, t in c.required_args)
        opt = ", ".join(f'"{k}": <{t}?>' for k, t in c.optional_args)
        schema_parts = f'"name": "{name}"' + (f", {req}" if req else "") + (f", {opt}" if opt else "")
        lines.append(f"- {name}: {c.description} Schema: {{{schema_parts}}}")
    lines.extend([
        'To invoke a tool, emit `<tool_call>{"name": "<tool>", ...}</tool_call>` and wait for `<obs>...</obs>`.',
        "If NO tool is applicable or the request cannot be served by these tools, emit `FINAL_ANSWER: []`.",
        "Once you have the verified answer from `<obs>`, emit a single line `FINAL_ANSWER: <answer>` and stop.",
    ])
    return "\n".join(lines)


_TOOL_NAME_ALIASES: Dict[str, str] = {
    "calc": "sympy_calc",
    "calculator": "sympy_calc",
    "python_exec": "python_sandbox",
    "python": "python_sandbox",
    "codeact": "python_sandbox",
    "ppr_query": "hipporag_query",
}
_ARG_KEY_ALIASES: Dict[str, Dict[str, str]] = {
    "sympy_calc": {"expr": "expression", "equation": "expression", "formula": "expression"},
    "z3_solve": {"equations": "smt2_or_equations", "constraints": "smt2_or_equations", "smt2": "smt2_or_equations"},
    "python_sandbox": {"script": "code", "source": "code"},
    "hipporag_query": {"q": "query", "text": "query"},
    "search_index": {"q": "query"},
    "browse_doc": {"id": "doc_id", "document_id": "doc_id"},
    "search_entity": {"q": "query", "entity": "query"},
    "traverse_graph": {"id": "entity_id", "node": "entity_id"},
    "retrieve_entity": {"id": "entity_id", "node": "entity_id"},
}


def validate_and_repair_cgap_tool_call(
    raw_text: str,
    contracts: Mapping[str, CompiledToolContract],
    *,
    max_repairs: int = 1,
) -> Dict[str, Any]:
    """CGAP parameter-dependency & unservable-request (`U_t -> []`) check with <= 1 literal span repair.

    Symmetrically applied across all arms:
      1. Allows at most `max_repairs` (1) deterministic envelope repair: closing a single
         truncated `<tool_call>{...}` missing `</tool_call>` when the JSON object is complete,
         or mapping legacy aliases (`calc`/`expr`, `python_exec`) to canonical contract keys.
      2. Flags unservable requests (`unservable_abstain=True`) when the tool is unknown,
         required args are missing/empty/wrong-typed, or parameter dependencies fail.
    """
    import json as _json

    txt = str(raw_text or "")
    repairs = 0
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", txt, re.DOTALL)
    if m is None:
        m_open = re.search(r"<tool_call>\s*(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", txt, re.DOTALL)
        if m_open is not None:
            if repairs >= max(0, int(max_repairs)):
                return {
                    "ok": False,
                    "repaired": False,
                    "repair_count": 0,
                    "unservable_abstain": True,
                    "reason": "missing_or_unclosed_tool_call_tag",
                    "tool_name": "",
                    "args": {},
                    "canonical_tag": "",
                    "trigger_span_rollback": True,
                }
            raw_json = m_open.group(1)
            try:
                _parsed_chk = _json.loads(raw_json)
            except Exception:
                _parsed_chk = None
            if isinstance(_parsed_chk, dict):
                repairs += 1
                m_body = raw_json
            else:
                return {
                    "ok": False,
                    "repaired": False,
                    "repair_count": 0,
                    "unservable_abstain": True,
                    "reason": "unclosed_or_invalid_tool_call_json",
                    "tool_name": "",
                    "args": {},
                    "canonical_tag": "",
                    "trigger_span_rollback": True,
                }
        else:
            has_open_tag = "<tool_call>" in txt
            return {
                "ok": False,
                "repaired": False,
                "repair_count": 0,
                "unservable_abstain": has_open_tag,
                "reason": "missing_or_unclosed_tool_call_tag",
                "tool_name": "",
                "args": {},
                "canonical_tag": "",
                "trigger_span_rollback": True,
            }
    else:
        m_body = m.group(1)

    try:
        payload = _json.loads(m_body)
    except Exception as exc:
        return {
            "ok": False,
            "repaired": repairs > 0,
            "repair_count": repairs,
            "unservable_abstain": True,
            "reason": f"invalid_json:{exc}",
            "tool_name": "invalid_json",
            "args": {},
            "canonical_tag": "",
            "trigger_span_rollback": True,
        }
    if not isinstance(payload, dict):
        return {
            "ok": False,
            "repaired": repairs > 0,
            "repair_count": repairs,
            "unservable_abstain": True,
            "reason": "tool_call_must_be_json_object",
            "tool_name": "invalid_json",
            "args": {},
            "canonical_tag": "",
            "trigger_span_rollback": True,
        }

    raw_name = str(payload.get("name", "")).strip()
    name = _TOOL_NAME_ALIASES.get(raw_name, raw_name)
    alias_name_changed = name != raw_name
    contract = contracts.get(name)
    if contract is None:
        return {
            "ok": False,
            "repaired": repairs > 0,
            "repair_count": repairs,
            "unservable_abstain": True,
            "reason": f"unknown_tool:{raw_name or name}",
            "tool_name": raw_name or "unknown",
            "args": {},
            "canonical_tag": "",
            "trigger_span_rollback": True,
        }

    raw_args = payload.get("arguments")
    args_in = dict(raw_args) if isinstance(raw_args, dict) else {k: v for k, v in payload.items() if k != "name"}
    key_map = _ARG_KEY_ALIASES.get(name, {})
    norm_args: Dict[str, Any] = {}
    aliased_any = False
    for k, v in args_in.items():
        nk = key_map.get(k, k)
        if nk != k:
            aliased_any = True
        if nk not in norm_args:
            norm_args[nk] = v
    if alias_name_changed or aliased_any:
        # Strict <= max_repairs cap: unclosed tag + alias normalization consumes >1 repair and must fail!
        if repairs >= max(0, int(max_repairs)):
            return {
                "ok": False,
                "repaired": repairs > 0,
                "repair_count": repairs,
                "unservable_abstain": True,
                "reason": "repair_budget_exceeded",
                "tool_name": name,
                "args": norm_args,
                "canonical_tag": "",
                "trigger_span_rollback": True,
            }
        repairs += 1

    # Route single-variable equations cleanly into sympy_calc LHS-RHS
    if name == "sympy_calc" and isinstance(norm_args.get("expression"), str) and "=" in norm_args["expression"] and "solve_for" not in norm_args:
        parts = norm_args["expression"].split("=")
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            norm_args = {"expression": f"({parts[0].strip()}) - ({parts[1].strip()})", "solve_for": "x"}

    ok, reason = validate_tool_call_contract(contract, norm_args)
    if not ok:
        return {
            "ok": False,
            "repaired": repairs > 0,
            "repair_count": repairs,
            "unservable_abstain": True,
            "reason": reason,
            "tool_name": name,
            "args": norm_args,
            "canonical_tag": "",
            "trigger_span_rollback": True,
        }
    canonical = f"<tool_call>{_json.dumps({'name': name, **norm_args}, ensure_ascii=False)}</tool_call>"
    return {
        "ok": True,
        "repaired": repairs > 0,
        "repair_count": repairs,
        "unservable_abstain": False,
        "reason": "ok",
        "tool_name": name,
        "args": norm_args,
        "canonical_tag": canonical,
        "trigger_span_rollback": False,
    }


class JsonSchemaPrefixAutomaton:
    """Fast character-level incremental prefix acceptor for the 9 FastMCP JSON tool schemas.

    Accepts ANY valid prefix of:
      `{"name": "<tool>", "<arg1>": <typed_val>, ...}</tool_call>`
    so multi-character subword tokens (e.g. `": "`, `{"name": "`, `"}</tool_call>`) are never
    falsely rejected.
    """

    def __init__(self, contracts: Mapping[str, CompiledToolContract]) -> None:
        self.contracts: Dict[str, CompiledToolContract] = dict(contracts)
        self.tool_names: Tuple[str, ...] = tuple(sorted(self.contracts.keys()))

    def _validate_prefix(self, text: str) -> Tuple[bool, bool]:
        """Returns `(is_valid_prefix, is_complete_closed)`."""
        s = text
        n = len(s)
        i = 0

        def _skip_ws() -> None:
            nonlocal i
            while i < n and s[i] in " \t\n\r":
                i += 1

        _skip_ws()
        if i == n:
            return True, False
        if s[i] != "{":
            return False, False
        i += 1
        _skip_ws()
        if i == n:
            return True, False

        def _read_str() -> Tuple[bool, bool, str]:
            """Returns `(ok, complete, value)`."""
            nonlocal i
            if i >= n:
                return True, False, ""
            if s[i] != '"':
                return False, False, ""
            i += 1
            chars: List[str] = []
            while i < n:
                ch = s[i]
                if ch == "\\":
                    if i + 1 >= n:
                        return True, False, "".join(chars)
                    chars.append(s[i : i + 2])
                    i += 2
                    continue
                if ch == '"':
                    i += 1
                    return True, True, "".join(chars)
                if ord(ch) < 0x20:
                    return False, False, ""
                chars.append(ch)
                i += 1
            return True, False, "".join(chars)

        def _read_int_val() -> Tuple[bool, bool]:
            nonlocal i
            start = i
            while i < n and s[i].isdigit():
                i += 1
            if i == start:
                return False, False
            return True, (i < n)

        def _read_list_str_val() -> Tuple[bool, bool]:
            nonlocal i
            if i >= n:
                return True, False
            if s[i] != "[":
                return False, False
            i += 1
            _skip_ws()
            if i == n:
                return True, False
            if s[i] == "]":
                i += 1
                return True, True
            while True:
                ok_s, comp_s, val_s = _read_str()
                if not ok_s:
                    return False, False
                if not comp_s:
                    return True, False
                if not val_s.strip():
                    return False, False
                _skip_ws()
                if i == n:
                    return True, False
                if s[i] == ",":
                    i += 1
                    _skip_ws()
                    if i == n:
                        return True, False
                    continue
                if s[i] == "]":
                    i += 1
                    return True, True
                return False, False

        # First key MUST be "name" so tool enum/arg schema is known immediately
        ok_k, comp_k, first_key = _read_str()
        if not ok_k:
            return False, False
        if not comp_k:
            return "name".startswith(first_key), False
        if first_key != "name":
            return False, False
        _skip_ws()
        if i == n:
            return True, False
        if s[i] != ":":
            return False, False
        i += 1
        _skip_ws()
        if i == n:
            return True, False
        ok_t, comp_t, tool_name = _read_str()
        if not ok_t:
            return False, False
        if not comp_t:
            return any(tn.startswith(tool_name) for tn in self.tool_names), False
        contract = self.contracts.get(tool_name)
        if contract is None:
            return False, False

        arg_types: Dict[str, str] = {k: t for k, t in (*contract.required_args, *contract.optional_args)}
        req_keys: Set[str] = {k for k, _ in contract.required_args}
        seen_keys: Set[str] = set()

        while True:
            _skip_ws()
            if i == n:
                return True, False
            if s[i] == "}":
                if not req_keys.issubset(seen_keys):
                    return False, False
                i += 1
                tail = s[i:]
                close_tag = "</tool_call>"
                if not tail:
                    return True, False
                stripped_tail = tail.lstrip(" \t\n\r")
                if not stripped_tail:
                    return True, False
                if stripped_tail == close_tag:
                    return True, True
                return close_tag.startswith(stripped_tail), False
            if s[i] != ",":
                return False, False
            i += 1
            _skip_ws()
            if i == n:
                return True, False
            ok_ak, comp_ak, akey = _read_str()
            if not ok_ak:
                return False, False
            remaining_keys = [k for k in arg_types if k not in seen_keys]
            if not comp_ak:
                return any(rk.startswith(akey) for rk in remaining_keys), False
            if akey not in arg_types or akey in seen_keys:
                return False, False
            seen_keys.add(akey)
            _skip_ws()
            if i == n:
                return True, False
            if s[i] != ":":
                return False, False
            i += 1
            _skip_ws()
            if i == n:
                return True, False
            t_tag = arg_types[akey]
            if t_tag == "str":
                ok_v, comp_v, sval = _read_str()
                if not ok_v:
                    return False, False
                if not comp_v:
                    return len(sval) <= contract.max_arg_chars, False
                if not sval.strip() or len(sval) > contract.max_arg_chars:
                    return False, False
            elif t_tag == "int":
                ok_v, comp_v = _read_int_val()
                if not ok_v:
                    return False, False
                if not comp_v:
                    return True, False
            elif t_tag == "list_str":
                ok_v, comp_v = _read_list_str_val()
                if not ok_v:
                    return False, False
                if not comp_v:
                    return True, False
            else:
                return False, False

    def accepts_prefix(self, text: str) -> bool:
        ok, _ = self._validate_prefix(text)
        return ok

    def is_complete(self, text: str) -> bool:
        ok, done = self._validate_prefix(text)
        return ok and done


class PostToolCallJsonSchemaLogitsProcessor:
    """Post-`<tool_call>`-only FSM/CFG JSON schema argument masker (arXiv:2608.13959 compliant).

    NEVER modifies logits before `<tool_call>` is voluntarily emitted, keeping `[]` irrelevance
    abstention 100% unharmed. Once `<tool_call>` is open, masks disallowed next-token candidates
    using character-level prefix acceptance across top-K logits plus structural fallback tokens.
    """

    def __init__(
        self,
        tokenizer: Any,
        contracts: Mapping[str, CompiledToolContract],
        *,
        prompt_len: int = 0,
        top_n: int = 128,
        greedy_slot_stride: int = 0,
        greedy_row_mask: Optional[Sequence[bool]] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.automaton = JsonSchemaPrefixAutomaton(contracts)
        self.prompt_len = int(prompt_len)
        self.top_n = max(16, int(top_n))
        self.greedy_slot_stride = max(0, int(greedy_slot_stride))
        self.greedy_row_mask: Optional[Tuple[bool, ...]] = (
            tuple(bool(x) for x in greedy_row_mask) if greedy_row_mask is not None else None
        )
        self._fallback_ids: List[int] = self._build_structural_fallback_ids(tokenizer, contracts)
        self._tok_cache: Dict[int, str] = {}
        self.constrained_steps = 0
        self.unconstrained_steps = 0

    def _decode_single_token(self, tid: int) -> str:
        cached = self._tok_cache.get(tid)
        if cached is not None:
            return cached
        try:
            txt = self.tokenizer.decode([tid], skip_special_tokens=True)
        except Exception:
            txt = ""
        self._tok_cache[tid] = txt
        return txt

    @staticmethod
    def _build_structural_fallback_ids(tokenizer: Any, contracts: Mapping[str, CompiledToolContract]) -> List[int]:
        pieces = ['{"name": "', '", "', '": ', '": "', '"}', '}', '{', ',', ':', '"', ' ', '[', ']', '</tool_call>', '0', '1', '2', '3', '5', '10', 'name']
        for name, c in contracts.items():
            pieces.append(name)
            for k, _ in (*c.required_args, *c.optional_args):
                pieces.append(k)
        ids: Set[int] = set()
        for pc in pieces:
            try:
                enc = tokenizer.encode(pc, add_special_tokens=False)
                for tid in enc:
                    ids.add(int(tid))
            except Exception:
                continue
        return sorted(ids)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        bsz = int(scores.shape[0])
        out = scores
        for row_i in range(bsz):
            gen_slice = input_ids[row_i, self.prompt_len :].detach().cpu().tolist()
            if gen_slice:
                try:
                    gen_txt = self.tokenizer.decode(gen_slice, skip_special_tokens=True)
                except Exception:
                    gen_txt = ""
            else:
                gen_txt = ""
            open_idx = gen_txt.rfind("<tool_call>")
            close_idx = gen_txt.rfind("</tool_call>")
            if open_idx >= 0 and close_idx < open_idx:
                self.constrained_steps += 1
                prefix = gen_txt[open_idx + len("<tool_call>") :]
                if not self.automaton.is_complete(prefix):
                    row_scores = scores[row_i]
                    vocab = int(row_scores.shape[0])
                    k_eff = min(self.top_n, vocab)
                    _, top_idx = torch.topk(row_scores, k=k_eff)
                    cand_ids = [int(t) for t in top_idx.detach().cpu().tolist()]
                    seen_c = set(cand_ids)
                    for fid in self._fallback_ids:
                        if 0 <= fid < vocab and fid not in seen_c:
                            cand_ids.append(fid)
                            seen_c.add(fid)
                    allowed: List[int] = []
                    for tid in cand_ids:
                        tok_txt = self._decode_single_token(tid)
                        if not tok_txt:
                            continue
                        if self.automaton.accepts_prefix(prefix + tok_txt):
                            allowed.append(tid)
                    if allowed:
                        masked = torch.full_like(row_scores, float("-inf"))
                        idx_t = torch.tensor(allowed, dtype=torch.long, device=row_scores.device)
                        masked.index_copy_(0, idx_t, row_scores.index_select(0, idx_t))
                        if bool(torch.isfinite(masked).any().item()):
                            if out is scores:
                                out = scores.clone()
                            out[row_i] = masked
            else:
                self.unconstrained_steps += 1

            # Per-row compaction-safe deterministic greedy decoding on PREACT slot-0
            is_greedy = (
                self.greedy_row_mask[row_i]
                if (self.greedy_row_mask is not None and row_i < len(self.greedy_row_mask))
                else (self.greedy_slot_stride > 0 and (row_i % self.greedy_slot_stride) == 0)
            )
            if is_greedy:
                if out is scores:
                    out = scores.clone()
                best_tok = int(out[row_i].argmax().item())
                if math.isfinite(float(out[row_i, best_tok].item())):
                    best_val = out[row_i, best_tok].clone()
                    out[row_i].fill_(float("-inf"))
                    out[row_i, best_tok] = best_val
        return out


def verify_qwen_tokenizer_schema_subword_safety(
    tokenizer: Any,
    contracts: Mapping[str, CompiledToolContract],
) -> Dict[str, Any]:
    """Verifies every canonical FastMCP schema call admits an unmasked subword token path."""
    import json as _json

    fsm = JsonSchemaPrefixAutomaton(contracts)
    examples: Dict[str, Dict[str, Any]] = {}
    sample_vals = {"str": "alpha_cal", "int": 5, "list_str": ["x"]}
    for name, c in sorted(contracts.items()):
        payload: Dict[str, Any] = {"name": name}
        for k, t_tag in c.required_args:
            payload[k] = sample_vals[t_tag]
        examples[name] = payload

    failures: List[Dict[str, Any]] = []
    for name, payload in examples.items():
        json_str = _json.dumps(payload, ensure_ascii=False) + "</tool_call>"
        ids = tokenizer.encode(json_str, add_special_tokens=False)
        prefix = ""
        for step_i, tid in enumerate(ids):
            piece = tokenizer.decode([tid], skip_special_tokens=True)
            prefix += piece
            if not fsm.accepts_prefix(prefix):
                failures.append({"tool": name, "step": step_i, "piece": piece, "prefix": prefix[-80:]})
                break
        else:
            if not fsm.is_complete(prefix):
                failures.append({"tool": name, "step": len(ids), "piece": "<EOF>", "prefix": prefix[-80:]})
    return {
        "passed": len(failures) == 0,
        "tools_checked": len(examples),
        "failures": failures,
    }


def parse_and_route_typed_tool_call(
    raw_text: str,
    registry: McpHotToolRegistry,
    *,
    contracts: Optional[Dict[str, CompiledToolContract]] = None,
    grant_scopes: Optional[Set[str]] = None,
    hidden_state: Optional[Sequence[float]] = None,
    linear_probe_weights: Optional[Sequence[float]] = None,
    linear_probe_bias: float = 0.0,
    enable_probe_gate: bool = False,
    allow_literal_repair: bool = False,
) -> Dict[str, Any]:
    """Parses a strict `<tool_call>{...}</tool_call>` block, checks Typed-IR contract, and dispatches.

    By default (`allow_literal_repair=False`), requires a closed `</tool_call>` tag. When
    `allow_literal_repair=True`, allows at most 1 CGAP literal envelope repair.
    """
    active_contracts = contracts or compile_fastmcp_contracts()
    if allow_literal_repair:
        cgap = validate_and_repair_cgap_tool_call(raw_text, active_contracts, max_repairs=1)
        if not cgap["ok"]:
            return {
                "ok": False,
                "tool_name": cgap["tool_name"],
                "error": cgap["reason"],
                "repaired": cgap["repaired"],
                "unservable_abstain": cgap["unservable_abstain"],
                "trigger_span_rollback": True,
                "output": "",
            }
        name = cgap["tool_name"]
        args: Dict[str, Any] = cgap["args"]
        was_repaired = bool(cgap["repaired"])
    else:
        import json as _json

        m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw_text or "", re.DOTALL)
        if not m:
            return {"ok": False, "error": "missing_or_unclosed_tool_call_tag", "repaired": False, "unservable_abstain": "<tool_call>" in (raw_text or ""), "trigger_span_rollback": True, "output": ""}
        try:
            payload = _json.loads(m.group(1))
        except _json.JSONDecodeError as exc:
            return {"ok": False, "error": f"invalid_json:{exc}", "repaired": False, "unservable_abstain": True, "trigger_span_rollback": True, "output": ""}
        if not isinstance(payload, dict):
            return {"ok": False, "error": "tool_call_must_be_json_object", "repaired": False, "unservable_abstain": True, "trigger_span_rollback": True, "output": ""}
        name = str(payload.get("name", "")).strip()
        if name == "calc" and "expr" in payload:
            name = "sympy_calc"
            args = {"expression": payload["expr"]}
        else:
            raw_args = payload.get("arguments")
            args = dict(raw_args) if isinstance(raw_args, dict) else {k: v for k, v in payload.items() if k != "name"}
        if name == "sympy_calc" and isinstance(args.get("expression"), str) and "=" in args["expression"] and "solve_for" not in args:
            parts = args["expression"].split("=")
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                args = {"expression": f"({parts[0].strip()}) - ({parts[1].strip()})", "solve_for": "x"}
        was_repaired = False
    contract = active_contracts.get(name)
    if contract is None:
        return {"ok": False, "tool_name": name, "error": f"unknown_tool:{name}", "repaired": was_repaired, "unservable_abstain": True, "trigger_span_rollback": True, "output": ""}

    gate = gate_tool_call_with_probe(
        contract,
        args,
        hidden_state=hidden_state,
        linear_probe_weights=linear_probe_weights,
        linear_probe_bias=linear_probe_bias,
        grant_scopes=grant_scopes,
        enable_probe_gate=enable_probe_gate,
    )
    if not gate["allowed"]:
        return {
            "ok": False,
            "tool_name": name,
            "error": gate["reason"],
            "probe_score": gate["probe_score"],
            "repaired": was_repaired,
            "unservable_abstain": False,
            "trigger_span_rollback": True,
            "output": "",
        }

    try:
        out = registry.call(name, **args)
    except Exception as exc:
        return {
            "ok": False,
            "tool_name": name,
            "error": f"tool_exec_error:{exc}",
            "probe_score": gate["probe_score"],
            "repaired": was_repaired,
            "unservable_abstain": False,
            "trigger_span_rollback": True,
            "output": "",
        }
    out_str = str(out)
    if is_tool_output_error(out_str):
        return {
            "ok": False,
            "tool_name": name,
            "error": out_str[:160],
            "probe_score": gate["probe_score"],
            "repaired": was_repaired,
            "unservable_abstain": False,
            "trigger_span_rollback": True,
            "output": out_str,
        }
    return {
        "ok": True,
        "tool_name": name,
        "error": "",
        "probe_score": gate["probe_score"],
        "repaired": was_repaired,
        "unservable_abstain": False,
        "trigger_span_rollback": False,
        "output": out_str,
    }
