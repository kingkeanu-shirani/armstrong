from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List
import sympy as sp

from armstrong.memory.hipporag_graph import HippoRagMemory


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
    Dynamic local MCP-compatible Tool Registry.
    Ships with deterministic calculators (`sympy_calc`) and `hipporag_query` to replace
    excised cortical arithmetic & trivia weights, and accepts newly compiled Cerebellar skills live.
    """

    def __init__(self, hipporag: HippoRagMemory | None = None) -> None:
        self.hipporag = hipporag
        self._tools: Dict[str, ToolSpec] = {}
        self._register_core_offload_tools()

    def _register_core_offload_tools(self) -> None:
        def _sympy_calc(expression: str, solve_for: str | None = None) -> str:
            """Deterministic exact algebraic & high-precision arithmetic evaluator."""
            local_ns = {"pi": sp.pi, "e": sp.E, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "log": sp.log}
            expr = sp.sympify(expression, locals=local_ns)
            if solve_for:
                sym = sp.Symbol(solve_for)
                sol = sp.solve(expr, sym)
                return str(sol)
            simplified = sp.simplify(expr)
            if simplified.is_number:
                # Provide both exact symbolic form and numeric evaluation if non-integer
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
