from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List
import sympy as sp

from armstrong.memory.hipporag_graph import HippoRagMemory

Z3_RESERVED = {"And", "Or", "Not", "Xor", "Distinct", "Implies", "If", "True", "False"}

SANDBOX_RUNNER_TEMPLATE = """import resource
import runpy
import sys

try:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CPU, ({cpu_soft}, {cpu_hard}))
except Exception:
    pass

runpy.run_path(sys.argv[1], run_name="__main__")
"""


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
            text = smt2_or_equations.strip()
            try:
                import z3  # type: ignore

                solver = z3.Solver()
                solver.set("timeout", int(self.sandbox_timeout_sec * 1000))
                if "(assert" in text or "(declare-" in text:
                    solver.add(z3.parse_smt2_string(text))
                else:
                    sym_names = list(variables) if variables else sorted(
                        set(re.findall(r"\b[A-Za-z_]\w*\b", text)) - Z3_RESERVED
                    )
                    z3_vars = {name: z3.Int(name) for name in sym_names}
                    safe_ns = {
                        **z3_vars,
                        "And": z3.And,
                        "Or": z3.Or,
                        "Not": z3.Not,
                        "Xor": z3.Xor,
                        "Distinct": z3.Distinct,
                        "Implies": z3.Implies,
                        "If": z3.If,
                    }
                    for clause in [c.strip() for c in text.replace(";", "\n").splitlines() if c.strip()]:
                        solver.add(eval(clause, {"__builtins__": {}}, safe_ns))

                res = solver.check()
                if res == z3.sat:
                    model = solver.model()
                    decls = sorted(model.decls(), key=lambda d: d.name())
                    bindings = ", ".join(f"{d.name()}={model[d]}" for d in decls)
                    return f"SAT: {bindings}" if bindings else "SAT"
                if res == z3.unsat:
                    return "UNSAT"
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
