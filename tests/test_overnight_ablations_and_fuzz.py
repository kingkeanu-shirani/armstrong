from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def _extract_obs_inner(obs: str, tool: str) -> str:
    prefix = f"<obs tool='{tool}'>"
    suffix = "</obs>"
    assert obs.startswith(prefix) and obs.endswith(suffix), f"Malformed obs envelope: {obs!r}"
    return obs[len(prefix) : -len(suffix)]


class TestCerebellarSkillCompilerHardening(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = McpHotToolRegistry(sandbox_timeout_sec=1.0)
        self.compiler = CerebellarSkillCompiler(self.reg, fuzz_trials=12)

    def test_rejects_escapes_control_flow_generators_async_class_lambda(self) -> None:
        adversarial_sources = {
            "import_os": "def {n}(x):\n    import os\n    return x\n",
            "from_import": "def {n}(x):\n    from math import sqrt\n    return sqrt(x)\n",
            "eval_call": "def {n}(x):\n    return eval('x + 1')\n",
            "exec_call": "def {n}(x):\n    exec('y = 1')\n    return x\n",
            "open_call": "def {n}(x):\n    return open('/etc/passwd').read()\n",
            "getattr_call": "def {n}(x):\n    return getattr(sp, 'sympify')('1+1')\n",
            "sp_sympify": "def {n}(x):\n    return sp.sympify('__import__(\"os\").system(\"echo pwn\")')\n",
            "sp_utilities": "def {n}(x):\n    return sp.utilities.lambdify('t', 't+1')(x)\n",
            "sp_parsing": "def {n}(x):\n    return sp.parsing.sympy_parser.parse_expr('1+1')\n",
            "sp_external": "def {n}(x):\n    return sp.external.importtools.import_module('os')\n",
            "sp_alias": "def {n}(x):\n    s = sp\n    return s.Integer(x)\n",
            "math_dunder": "def {n}(x):\n    return math.sin.__globals__\n",
            "dunder_chain": "def {n}(x):\n    return (1).__class__.__base__.__subclasses__()\n",
            "while_loop": "def {n}(x):\n    while True:\n        x += 1\n    return x\n",
            "yield_gen": "def {n}(x):\n    yield x\n",
            "yield_from": "def {n}(x):\n    yield from [x]\n",
            "async_def": "async def {n}(x):\n    return x\n",
            "await_node": "def {n}(x):\n    return await x\n",
            "async_for": "def {n}(x):\n    async for i in x:\n        pass\n    return 1\n",
            "async_with": "def {n}(x):\n    async with x:\n        pass\n    return 1\n",
            "nested_class": "def {n}(x):\n    class A:\n        pass\n    return x\n",
            "lambda_node": "def {n}(x):\n    f = lambda a: a + 1\n    return f(x)\n",
            "nested_def": "def {n}(x):\n    def g(a):\n        return a\n    return g(x)\n",
            "decorator": "@sp.simplify\ndef {n}(x):\n    return x\n",
            "extra_top_stmt": "z = 10 ** 10000000\ndef {n}(x):\n    return x\n",
            "malformed_syntax": "def {n}(x:\n    return x +\n",
            "null_byte": "def {n}(x):\n    return x\x00\n",
            "empty": "   \n",
        }
        baseline = set(self.reg.list_tools())
        for tag, tmpl in adversarial_sources.items():
            name = f"bad_{tag}"
            rec = self.compiler.compile_and_mount(
                tool_name=name,
                description="adversarial test",
                python_fn_source=tmpl.format(n=name),
                golden_io_cases=[({"x": 2}, 2)],
                numeric_fuzz_arg_ranges={"x": (1, 5)},
            )
            self.assertFalse(rec.accepted, msg=f"Attack `{tag}` was unexpectedly accepted!")
            self.assertNotIn(name, self.reg.list_tools())
        self.assertEqual(set(self.reg.list_tools()), baseline)

    def test_rejects_exponent_range_loop_memory_and_nesting_bombs(self) -> None:
        bombs = {
            "const_pow": "def {n}(x):\n    return 10 ** 10_000_000\n",
            "dyn_pow": "def {n}(x):\n    e = 50000\n    return 10 ** e\n",
            "lshift": "def {n}(x):\n    return 1 << 10_000_000\n",
            "const_range": "def {n}(x):\n    return sum(range(1000000000))\n",
            "dyn_range": "def {n}(x):\n    k = 100000\n    return sum(range(k))\n",
            "nested_for_budget": (
                "def {n}(x):\n    s = 0\n    for i in range(500):\n"
                "        for j in range(500):\n            s += 1\n    return s\n"
            ),
            "seq_mult": "def {n}(x):\n    return len('a' * 10_000_000)\n",
            "factorial_bomb": "def {n}(x):\n    return math.factorial(100000)\n",
            "deep_parens": "def {n}(x):\n    return " + "(" * 140 + "x" + ")" * 140 + "\n",
            "deep_ast": "def {n}(x):\n    return " + "(1 + " * 80 + "x" + ")" * 80 + "\n",
        }
        for tag, tmpl in bombs.items():
            name = f"bomb_{tag}"
            t0 = time.perf_counter()
            rec = self.compiler.compile_and_mount(
                tool_name=name,
                description="resource bomb",
                python_fn_source=tmpl.format(n=name),
                golden_io_cases=[({"x": 1}, 1)],
                numeric_fuzz_arg_ranges={"x": (1, 5)},
            )
            elapsed = time.perf_counter() - t0
            self.assertFalse(rec.accepted, msg=f"Bomb `{tag}` was unexpectedly accepted!")
            self.assertLess(elapsed, 2.0, msg=f"Bomb `{tag}` took too long ({elapsed:.2f}s)")

    def test_valid_math_and_sympy_skill_still_compiles(self) -> None:
        src = (
            "def safe_hypotenuse(a, b):\n"
            "    total = 0.0\n"
            "    for k in range(3):\n"
            "        total += 0.0\n"
            "    return math.sqrt(float(a) ** 2 + float(b) ** 2) + total\n"
        )
        rec = self.compiler.compile_and_mount(
            tool_name="safe_hypotenuse",
            description="Computes Euclidean hypotenuse",
            python_fn_source=src,
            golden_io_cases=[({"a": 3.0, "b": 4.0}, 5.0)],
            numeric_fuzz_arg_ranges={"a": (0.1, 100.0), "b": (0.1, 100.0)},
            invariant_checker=lambda kw, out: out >= max(abs(kw["a"]), abs(kw["b"])),
        )
        self.assertTrue(rec.accepted, msg=rec.reason)
        self.assertAlmostEqual(self.reg.call("safe_hypotenuse", a=5.0, b=12.0), 13.0, places=6)


class TestThalamusSensoryGateHardening(unittest.TestCase):
    def test_small_max_chars_zero_through_eighty_strictly_bounded(self) -> None:
        raw = "HEADER_" + ("A" * 300) + "_FOOTER"
        for mc in (-10, 0, 1, 2, 3, 5, 10, 20, 32, 48, 63, 64, 65, 79, 80, 120):
            gate = ThalamusSensoryGate(max_chars=mc)
            obs = gate.filter_tool_observation("web", raw)
            inner = _extract_obs_inner(obs, "web")
            self.assertLessEqual(
                len(inner),
                max(0, mc),
                msg=f"max_chars={mc} violated: len(inner)={len(inner)} ({inner!r})",
            )

    def test_unclosed_script_style_nested_html_and_linear_time(self) -> None:
        gate = ThalamusSensoryGate(max_chars=256)

        obs_script = gate.filter_tool_observation(
            "web", "<html><body>KeepMe<script>alert('pwned'); var secret = 42"
        )
        self.assertIn("KeepMe", obs_script)
        self.assertNotIn("pwned", obs_script)
        self.assertNotIn("<script", obs_script.lower())

        obs_style = gate.filter_tool_observation(
            "web", "<div>Visible</div><style>body{background:url(leak)"
        )
        self.assertIn("Visible", obs_style)
        self.assertNotIn("leak", obs_style)
        self.assertNotIn("<style", obs_style.lower())

        obs_nested = gate.filter_tool_observation(
            "web", "<scr<script>ipt>alert(1)</script>CleanText"
        )
        self.assertIn("CleanText", obs_nested)
        self.assertNotIn("alert(1)", obs_nested)

        # Backtracking stress: 100KB of '<' + unclosed script must complete in linear time
        t0 = time.perf_counter()
        obs_bt = gate.filter_tool_observation("web", "<html>" + ("<" * 100_000) + "<script>evil()")
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5)
        self.assertNotIn("evil()", obs_bt)

    def test_100kb_tracebacks_invalid_json_and_broken_python_ast(self) -> None:
        gate = ThalamusSensoryGate(max_chars=300)

        # 100KB multi-line traceback
        tb_many = "Traceback (most recent call last):\n" + "".join(
            f'  File "/tmp/f_{i}.py", line {i}, in fn\n    x = {i}\n' for i in range(1800)
        ) + "ValueError: boom"
        obs_many = gate.filter_tool_observation("python_sandbox", tb_many)
        inner_many = _extract_obs_inner(obs_many, "python_sandbox")
        self.assertLessEqual(len(inner_many), 300)
        self.assertNotIn("compressed -", inner_many)

        # 100KB few-line traceback (previously produced negative line counts!)
        tb_few = "Traceback (most recent call last):\n  " + ("X" * 60_000) + "\nError: " + ("Y" * 60_000)
        obs_few = gate.filter_tool_observation("python_sandbox", tb_few)
        inner_few = _extract_obs_inner(obs_few, "python_sandbox")
        self.assertLessEqual(len(inner_few), 300)
        self.assertNotIn("compressed -", inner_few)

        # Invalid & deeply nested JSON starting with '{' or '['
        for raw_json in ('{"broken": [1, 2,', "[" * 3000 + "1" + "]" * 3000):
            obs_j = gate.filter_tool_observation("api", raw_json)
            inner_j = _extract_obs_inner(obs_j, "api")
            self.assertLessEqual(len(inner_j), 300)

        # Broken / null-byte / deeply nested Python ASTs
        self.assertIsInstance(ThalamusSensoryGate.summarize_python_ast("def bad(:\n pass"), str)
        null_summary = ThalamusSensoryGate.summarize_python_ast("def f(x):\n return x\x00")
        self.assertNotIn("\x00", null_summary)
        self.assertIsInstance(
            ThalamusSensoryGate.summarize_python_ast("(" * 3000 + "1" + ")" * 3000), str
        )


class TestMcpHotRegistryZ3AndSandboxHardening(unittest.TestCase):
    def test_z3_timeout_malformed_empty_and_escape_protection(self) -> None:
        reg = McpHotToolRegistry(sandbox_timeout_sec=0.15)

        # Empty, whitespace, null-byte, huge input, malformed SMT-LIB2
        self.assertTrue(reg.call("z3_solve", smt2_or_equations="").startswith("Z3_ERROR"))
        self.assertTrue(reg.call("z3_solve", smt2_or_equations="   \n\t ").startswith("Z3_ERROR"))
        self.assertTrue(reg.call("z3_solve", smt2_or_equations="x == 1\x00").startswith("Z3_ERROR"))
        self.assertTrue(reg.call("z3_solve", smt2_or_equations="x == 1; " * 10000).startswith("Z3_ERROR"))
        self.assertTrue(reg.call("z3_solve", smt2_or_equations="(assert (unclosed").startswith("Z3_ERROR"))

        # Equation eval escape attempts MUST be rejected
        for attack in (
            "().__class__.__base__.__subclasses__()",
            "__import__('os').system('id')",
            "x == 10 ** 10_000_000",
            "x.__class__ == 1",
            "[i for i in range(5)]",
        ):
            out = reg.call("z3_solve", smt2_or_equations=attack)
            self.assertTrue(out.startswith("Z3_ERROR"), msg=f"Attack {attack!r} returned {out!r}")

        # Nonlinear timeout protection: must return Z3_TIMEOUT or UNKNOWN cleanly without hanging
        t0 = time.perf_counter()
        hard_smt = (
            "(declare-const x Int)(declare-const y Int)(declare-const z Int)"
            "(assert (= (+ (* x x x) (* y y y) (* z z z)) 114))"
        )
        out_to = reg.call("z3_solve", smt2_or_equations=hard_smt)
        elapsed = time.perf_counter() - t0
        self.assertTrue(
            out_to.startswith("Z3_TIMEOUT") or out_to == "UNKNOWN",
            msg=f"Unexpected nonlinear Z3 output: {out_to!r}",
        )
        self.assertLess(elapsed, 2.0)

        # Valid SAT & UNSAT regression checks
        self.assertEqual(reg.call("z3_solve", smt2_or_equations="x + y == 42; x - y == 10"), "SAT: x=26, y=16")
        self.assertEqual(reg.call("z3_solve", smt2_or_equations="x > 5; x < 2"), "UNSAT")

    def test_python_sandbox_isolation_timeout_and_edge_cases(self) -> None:
        reg = McpHotToolRegistry(sandbox_timeout_sec=0.35)
        os.environ["ARMSTRONG_UNIT_SECRET"] = "DO_NOT_LEAK"
        try:
            iso = reg.call(
                "python_sandbox",
                code="import os, sys\nprint(sys.flags.isolated, 'ARMSTRONG_UNIT_SECRET' in os.environ)",
            )
            self.assertEqual(iso, "1 False")
        finally:
            os.environ.pop("ARMSTRONG_UNIT_SECRET", None)

        self.assertIn("SANDBOX_TIMEOUT", reg.call("python_sandbox", code="while True:\n    pass"))
        self.assertIn("SANDBOX_ERROR", reg.call("python_sandbox", code="def broken(:"))
        self.assertIn("SANDBOX_ERROR", reg.call("python_sandbox", code="print(1)\x00"))
        self.assertIn("SANDBOX_OK", reg.call("python_sandbox", code="   \n  "))


class TestSubcorticalColdImportHygiene(unittest.TestCase):
    def _run_cold(self, snippet: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        return subprocess.run(
            [sys.executable, "-c", snippet],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_cold_imports_have_no_circular_dependency(self) -> None:
        proc1 = self._run_cold(
            "import sys, armstrong.subcortical; "
            "assert 'armstrong.cortex' not in sys.modules; "
            "from armstrong.subcortical import ThalamusSensoryGate, compute_roc_metrics; "
            "assert 'armstrong.cortex' not in sys.modules; "
            "print('OK1')"
        )
        self.assertEqual(proc1.returncode, 0, msg=proc1.stderr)
        self.assertIn("OK1", proc1.stdout)

        proc2 = self._run_cold(
            "import sys, armstrong.subcortical.roc_calibration; "
            "assert 'armstrong.cortex' not in sys.modules; "
            "print('OK2')"
        )
        self.assertEqual(proc2.returncode, 0, msg=proc2.stderr)
        self.assertIn("OK2", proc2.stdout)

        proc3 = self._run_cold(
            "from armstrong.subcortical import AccGhostMonitor, BasalGangliaRouter; "
            "print('OK3')"
        )
        self.assertEqual(proc3.returncode, 0, msg=proc3.stderr)
        self.assertIn("OK3", proc3.stdout)



if __name__ == "__main__":
    unittest.main()
