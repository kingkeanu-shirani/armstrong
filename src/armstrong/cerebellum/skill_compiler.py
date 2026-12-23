from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import random
from typing import Any, Callable, Dict, List, Tuple
import sympy as sp

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry, ToolSpec

FORBIDDEN_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
)
FORBIDDEN_CALL_NAMES = {"eval", "exec", "open", "compile", "__import__", "getattr", "setattr", "globals", "locals"}


@dataclass
class CompilationReceipt:
    accepted: bool
    tool_name: str
    fuzz_trials_run: int
    reason: str


class CerebellarSkillCompiler:
    """
    Cerebellar Motor Compilation Foundry.

    When the cortical core solves a novel multi-step problem slowly via System 2 deliberation,
    it proposes a self-contained deterministic Python function. This compiler:
      1. Performs static AST security & purity verification (no I/O, imports, or dynamic exec),
      2. Runs automated property-based fuzz tests + user-supplied invariant assertions, and
      3. Hot-mounts the verified function into `McpHotToolRegistry` as permanent muscle memory.
    """

    def __init__(self, registry: McpHotToolRegistry, fuzz_trials: int = 40) -> None:
        self.registry = registry
        self.fuzz_trials = fuzz_trials

    @staticmethod
    def _audit_ast(source_code: str, expected_fn_name: str) -> Tuple[bool, str]:
        try:
            tree = ast.parse(source_code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

        fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if len(fn_defs) != 1 or fn_defs[0].name != expected_fn_name:
            return False, f"Expected a single top-level `def {expected_fn_name}(...)`."

        for node in ast.walk(tree):
            if isinstance(node, FORBIDDEN_AST_NODES):
                return False, f"Forbidden AST construct `{type(node).__name__}` in Cerebellar skill."
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_CALL_NAMES:
                    return False, f"Forbidden builtin call `{node.func.id}`."
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return False, f"Forbidden dunder attribute access `{node.attr}`."

        return True, "AST clean"

    def compile_and_mount(
        self,
        tool_name: str,
        description: str,
        python_fn_source: str,
        golden_io_cases: List[Tuple[Dict[str, Any], Any]],
        numeric_fuzz_arg_ranges: Dict[str, Tuple[float, float]] | None = None,
        invariant_checker: Callable[[Dict[str, Any], Any], bool] | None = None,
    ) -> CompilationReceipt:
        ok, msg = self._audit_ast(python_fn_source, tool_name)
        if not ok:
            return CompilationReceipt(False, tool_name, 0, msg)

        safe_builtins = {
            "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "round": round,
            "range": range, "enumerate": enumerate, "zip": zip, "int": int, "float": float,
            "str": str, "bool": bool, "list": list, "dict": dict, "tuple": tuple, "set": set,
            "sorted": sorted, "ValueError": ValueError,
        }
        sandbox_globals: Dict[str, Any] = {"__builtins__": safe_builtins, "math": math, "sp": sp}
        sandbox_locals: Dict[str, Any] = {}
        exec(compile(python_fn_source, f"<cerebellum:{tool_name}>", "exec"), sandbox_globals, sandbox_locals)
        fn = sandbox_locals[tool_name]

        # 1. Verify exact golden cases from the deliberate System 2 trace
        for kwargs, expected in golden_io_cases:
            try:
                actual = fn(**kwargs)
            except Exception as exc:
                return CompilationReceipt(False, tool_name, 0, f"Golden test crashed on {kwargs}: {exc}")
            if isinstance(expected, float):
                if not math.isclose(float(actual), expected, rel_tol=1e-6, abs_tol=1e-6):
                    return CompilationReceipt(False, tool_name, 0, f"Golden mismatch: got {actual} != {expected}")
            elif actual != expected:
                return CompilationReceipt(False, tool_name, 0, f"Golden mismatch: got {actual} != {expected}")

        # 2. Property-based randomized fuzzing
        trials = 0
        if numeric_fuzz_arg_ranges:
            rng = random.Random(1969)
            for _ in range(self.fuzz_trials):
                sample_kwargs: Dict[str, Any] = {}
                for arg, (lo, hi) in numeric_fuzz_arg_ranges.items():
                    if isinstance(lo, int) and isinstance(hi, int):
                        sample_kwargs[arg] = rng.randint(lo, hi)
                    else:
                        sample_kwargs[arg] = rng.uniform(float(lo), float(hi))
                try:
                    out = fn(**sample_kwargs)
                except Exception as exc:
                    return CompilationReceipt(False, tool_name, trials, f"Fuzz crash on {sample_kwargs}: {exc}")
                trials += 1
                if invariant_checker is not None and not invariant_checker(sample_kwargs, out):
                    return CompilationReceipt(False, tool_name, trials, f"Invariant violated on {sample_kwargs} -> {out}")

        self.registry.register(
            ToolSpec(
                name=tool_name,
                description=description,
                fn=fn,
                origin="cerebellum_compiled",
                tags=["compiled_muscle_memory"],
            )
        )
        return CompilationReceipt(True, tool_name, trials, "Verified and hot-mounted into Cerebellum.")
