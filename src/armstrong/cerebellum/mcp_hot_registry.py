from __future__ import annotations

import ast
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Set, Tuple
import sympy as sp

from armstrong.memory.hipporag_graph import HippoRagMemory

Z3_RESERVED = {"And", "Or", "Not", "Xor", "Distinct", "Implies", "If", "True", "False"}
Z3_CALLABLE_COMBINATORS = {"And", "Or", "Not", "Xor", "Distinct", "Implies", "If"}
Z3_MAX_INPUT_CHARS = 65_536
Z3_MAX_CLAUSES = 256
Z3_MAX_POW_EXP = 64
SANDBOX_MAX_OUTPUT_CHARS = 65_536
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

        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))
    return True, "ok"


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

    def __init__(self, hipporag: HippoRagMemory | None = None, sandbox_timeout_sec: float = 4.0) -> None:
        self.hipporag = hipporag
        self.sandbox_timeout_sec = sandbox_timeout_sec
        self._tools: Dict[str, ToolSpec] = {}
        self._register_core_offload_tools()

    def _register_core_offload_tools(self) -> None:
        def _sympy_calc(expression: str, solve_for: str | None = None) -> str:
            local_ns = {
                "pi": sp.pi, "e": sp.E, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos,
                "tan": sp.tan, "log": sp.log, "factorial": sp.factorial, "gcd": sp.gcd,
                "binomial": sp.binomial,
            }
            expr = sp.sympify(expression, locals=local_ns)
            if solve_for:
                sym = sp.Symbol(solve_for)
                sol = sp.solve(expr, sym)
                return str(sol)
            simplified = sp.simplify(expr)
            if simplified.is_number:
                if simplified.is_Integer:
                    return str(int(simplified))
                return f"{simplified} (approx {float(simplified.evalf()):.10g})"
            return str(simplified)

        self.register(
            ToolSpec(
                name="sympy_calc",
                description="Evaluates exact arithmetic, symbolic algebra, calculus, or equation roots.",
                fn=_sympy_calc,
                origin="builtin",
                tags=["math", "GHOST_CALC"],
            )
        )

        def _python_sandbox(code: str) -> str:
            if not isinstance(code, str):
                return "SANDBOX_ERROR: code must be a string."
            if "\x00" in code:
                return "SANDBOX_ERROR: null bytes are not allowed in code."
            cpu_soft = max(1, int(math.ceil(self.sandbox_timeout_sec)) + 1)
            cpu_hard = cpu_soft + 1
            with tempfile.TemporaryDirectory(prefix="armstrong_sbx_") as tmpdir:
                runner_path = Path(tmpdir) / "_runner.py"
                script_path = Path(tmpdir) / "verify.py"
                runner_path.write_text(
                    SANDBOX_RUNNER_TEMPLATE.format(cpu_soft=cpu_soft, cpu_hard=cpu_hard),
                    encoding="utf-8",
                )
                script_path.write_text(code, encoding="utf-8")
                clean_env = {"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
                try:
                    proc = subprocess.run(
                        [sys.executable, "-I", "-B", str(runner_path), str(script_path)],
                        cwd=tmpdir,
                        env=clean_env,
                        capture_output=True,
                        text=True,
                        timeout=self.sandbox_timeout_sec,
                    )
                except subprocess.TimeoutExpired:
                    return f"SANDBOX_TIMEOUT: exceeded {self.sandbox_timeout_sec:.1f}s limit."
                if proc.returncode == -signal.SIGXCPU:
                    return f"SANDBOX_TIMEOUT: exceeded CPU limit ({cpu_soft}s)."
                out = proc.stdout.strip()
                err = proc.stderr.strip()
                if len(out) > SANDBOX_MAX_OUTPUT_CHARS:
                    out = out[:SANDBOX_MAX_OUTPUT_CHARS] + "... [TRUNCATED]"
                if len(err) > SANDBOX_MAX_OUTPUT_CHARS:
                    err = err[:SANDBOX_MAX_OUTPUT_CHARS] + "... [TRUNCATED]"
                if proc.returncode != 0:
                    return f"SANDBOX_ERROR (exit={proc.returncode}): {err or out}"
                return out if out else "SANDBOX_OK (no stdout)"

        self.register(
            ToolSpec(
                name="python_sandbox",
                description="Runs isolated Python code with strict CPU/RAM/time limits to verify algorithms or math.",
                fn=_python_sandbox,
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
