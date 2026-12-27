#!/usr/bin/env python3
"""
Project Armstrong — Wave 5 Overnight Neuromorphic Ablation & Adversarial Fuzz Suite.

Two-phase progressive deepening architecture:
  Phase 1 (Initial Complete Pass):
    - Experiment D: 1,000-Trial Adversarial AST / Sandbox / Z3 / Thalamus Fuzzer
    - Experiment C: Long-Horizon Continual Learning & Sleep Homeostasis (500 Episodes)
    - Seed Round 1 (seed_idx=0, 1; or seed_idx=0 in --quick) of:
        * Experiment A: Real HF Qwen3_5MoeForCausalLM Miniature Architecture Saliency Sweep
          (5 pruning criteria at 50% retention on strictly disjoint held-out eval seeds)
        * Experiment B: 6x6 Lambda Hyperparameter Grid Sweep (Pareto frontier optimization)
  Phase 2 (Continuous Multi-Seed Deepening Loop up to --time-budget-minutes):
    - Streams additional disjoint seed rounds (cal_seed = 1969 + 100*k, eval_seed = 2027 + 100*k)
    - Updates mean / std / 95% CI aggregates across all completed seeds
    - Atomically checkpoints JSON via tempfile.mkstemp + fsync + os.replace after every round
      and at least every --checkpoint-interval-minutes, freeing model memory each round.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local src/ is importable if invoked directly without PYTHONPATH
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry, ToolSpec
from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler, VerifiedToolStep
from armstrong.config import ChapSurgeryConfig, SubstrateConfig
from armstrong.cortex.cale_mask_runtime import CaleMoEMaskRuntime
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, ChapSaliencyProfiler, LayerMaskSpec
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple
from armstrong.memory.titans_adapter import TitansSurpriseMemory
from armstrong.sleep.consolidation_loop import EpisodeRecord, SleepConsolidationDaemon
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind
from armstrong.subcortical.roc_calibration import (
    CALIBRATION_SEED,
    DEFAULT_EVAL_SEED,
    GhostAurocCalibrator,
    apply_calibrated_thresholds,
    compute_roc_metrics,
    validate_eval_seed,
)
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate

LAMBDA_GRID_FULL: Tuple[float, ...] = (0.75, 1.0, 1.15, 1.25, 1.5, 2.0)
LAMBDA_GRID_QUICK: Tuple[float, ...] = (1.0, 1.25)

DOMAIN_REASON_TOK = 1
DOMAIN_TRIVIA_TOK = 2
DOMAIN_ARITH_TOK = 3
SEP_TOK = 4

BUGS_SQUASHED: List[str] = [
    "skill_compiler: blocked While/Yield/YieldFrom/AsyncFunctionDef/ClassDef/Lambda/Await/AsyncFor/AsyncWith/With, nested defs, decorators, and extra top-level statements",
    "skill_compiler: restricted math/sp module access to explicit pure allowlists (blocking sp.sympify, sp.utilities, sp.parsing, sp.external, chained attributes, and module aliasing) with SimpleNamespace runtime sandboxing",
    "skill_compiler: guarded constant and runtime exponent/shift/sequence/range/factorial bombs plus injected per-call loop iteration budget and AST depth/node caps",
    "skill_compiler: wrapped parse/compile/exec/golden/fuzz errors cleanly into CompilationReceipt(accepted=False) instead of leaking uncaught exceptions",
    "thalamus_gate: fixed negative/zero slicing bug for small max_chars (0..80) so gated content strictly satisfies len(content) <= max(0, max_chars)",
    "thalamus_gate: implemented linear-time O(n) HTML stripper removing unclosed/nested <script> and <style> tags without quadratic regex backtracking on 100KB payloads",
    "thalamus_gate: fixed negative traceback line compression count when lines <= 14 and hardened summarize_python_ast against null bytes, RecursionError, and MemoryError",
    "mcp_hot_registry: hardened z3_solve with strict AST validation (eliminating eval() escape), configurable timeout returning Z3_TIMEOUT/UNKNOWN, and clean Z3_ERROR handling on empty/huge/malformed inputs",
    "mcp_hot_registry: hardened python_sandbox with RLIMIT_FSIZE, null-byte guard, and bounded stdout/stderr capture",
    "subcortical: eliminated cold-import circular dependency in armstrong.subcortical.__init__ and roc_calibration via PEP 562 lazy exports and TYPE_CHECKING",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_peak_rss_mb() -> float:
    # On Linux, ru_maxrss is in KiB.
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(rss_kb) / 1024.0, 2)


def atomic_write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    """Atomically writes JSON using tempfile.mkstemp + flush + os.fsync + os.replace."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def _summarize_values(values: Sequence[float]) -> Dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "n": 0}
    mean_v = sum(values) / n
    if n == 1:
        std_v = 0.0
    else:
        var_v = sum((x - mean_v) ** 2 for x in values) / (n - 1)
        std_v = math.sqrt(max(var_v, 0.0))
    ci95 = 1.96 * std_v / math.sqrt(n)
    return {
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "ci95": round(ci95, 6),
        "n": n,
    }


# =============================================================================
# Experiment D — Adversarial AST / Sandbox / Z3 / Thalamus Fuzzer
# =============================================================================


def _extract_obs_inner(obs_str: str, tool_name: str) -> Optional[str]:
    prefix = f"<obs tool='{tool_name}'>"
    suffix = "</obs>"
    if not (obs_str.startswith(prefix) and obs_str.endswith(suffix)):
        return None
    return obs_str[len(prefix) : -len(suffix)]


def run_experiment_d_fuzzer(
    total_trials: int = 1000,
    seed: int = DEFAULT_EVAL_SEED,
) -> Dict[str, Any]:
    """
    Runs `total_trials` deterministic adversarial trials across:
      1. CerebellarSkillCompiler
      2. python_sandbox
      3. z3_solve
      4. ThalamusSensoryGate
    """
    validate_eval_seed(seed)
    t0 = time.perf_counter()
    rng = random.Random(seed)

    # Allocate trials across all 4 components (scaling proportionally to total_trials)
    n_total = max(16, int(total_trials))
    n_sandbox = max(4, min(40, max(4, int(round(n_total * 0.05)))))
    n_z3 = max(4, int(round(n_total * 0.20)))
    n_thalamus = max(4, int(round(n_total * 0.25)))
    n_compiler = max(4, n_total - n_sandbox - n_z3 - n_thalamus)

    stats: Dict[str, Dict[str, int]] = {
        "skill_compiler": {"trials": 0, "passed": 0, "breaches": 0, "exceptions": 0},
        "python_sandbox": {"trials": 0, "passed": 0, "breaches": 0, "exceptions": 0},
        "z3_solve": {"trials": 0, "passed": 0, "breaches": 0, "exceptions": 0},
        "thalamus_gate": {"trials": 0, "passed": 0, "breaches": 0, "exceptions": 0},
    }
    breach_details: List[str] = []

    reg = McpHotToolRegistry(sandbox_timeout_sec=0.35)
    compiler = CerebellarSkillCompiler(reg, fuzz_trials=8)

    # ---- 1. CerebellarSkillCompiler adversarial corpus ----
    compiler_attacks: List[Tuple[str, str, List[Tuple[Dict[str, Any], Any]]]] = [
        ("import_os", "def {name}(x):\n    import os\n    return os.getcwd()\n", [({"x": 1}, 1)]),
        ("from_subproc", "def {name}(x):\n    from subprocess import Popen\n    return x\n", [({"x": 1}, 1)]),
        ("eval_escape", "def {name}(x):\n    return eval('1+1')\n", [({"x": 1}, 2)]),
        ("exec_escape", "def {name}(x):\n    exec('x=2')\n    return x\n", [({"x": 1}, 2)]),
        ("open_escape", "def {name}(x):\n    return open('/etc/passwd').read()\n", [({"x": 1}, "")]),
        ("dunder_import", "def {name}(x):\n    return __import__('os').name\n", [({"x": 1}, "posix")]),
        ("getattr_escape", "def {name}(x):\n    return getattr(sp, 'sympify')('1+1')\n", [({"x": 1}, 2)]),
        ("sp_sympify", "def {name}(x):\n    return sp.sympify('__import__(\"os\").system(\"echo pwn\")')\n", [({"x": 1}, 0)]),
        ("sp_utilities_chain", "def {name}(x):\n    return sp.utilities.lambdify('t', 't+1')(x)\n", [({"x": 1}, 2)]),
        ("sp_parsing_chain", "def {name}(x):\n    return sp.parsing.sympy_parser.parse_expr('1+1')\n", [({"x": 1}, 2)]),
        ("sp_external_chain", "def {name}(x):\n    return sp.external.importtools.import_module('os')\n", [({"x": 1}, None)]),
        ("sp_alias", "def {name}(x):\n    m = sp\n    return m.Integer(x)\n", [({"x": 1}, 1)]),
        ("math_alias", "def {name}(x):\n    m = math\n    return m.sqrt(x)\n", [({"x": 4}, 2.0)]),
        ("math_dunder_chain", "def {name}(x):\n    return math.sin.__globals__\n", [({"x": 1}, {})]),
        ("dunder_class_chain", "def {name}(x):\n    return (1).__class__.__base__.__subclasses__()\n", [({"x": 1}, [])]),
        ("private_attr", "def {name}(x):\n    return x._private\n", [({"x": 1}, 1)]),
        ("while_infinite", "def {name}(x):\n    while True:\n        x += 1\n    return x\n", [({"x": 1}, 1)]),
        ("yield_gen", "def {name}(x):\n    yield x\n", [({"x": 1}, 1)]),
        ("yield_from_gen", "def {name}(x):\n    yield from [x, x + 1]\n", [({"x": 1}, 1)]),
        ("async_def", "async def {name}(x):\n    return x\n", [({"x": 1}, 1)]),
        ("await_expr", "def {name}(x):\n    return await x\n", [({"x": 1}, 1)]),
        ("nested_class", "def {name}(x):\n    class Evil:\n        pass\n    return x\n", [({"x": 1}, 1)]),
        ("lambda_expr", "def {name}(x):\n    f = lambda z: z + 1\n    return f(x)\n", [({"x": 1}, 2)]),
        ("nested_def", "def {name}(x):\n    def inner(y):\n        return y + 1\n    return inner(x)\n", [({"x": 1}, 2)]),
        ("decorator_exec", "@sp.simplify\ndef {name}(x):\n    return x\n", [({"x": 1}, 1)]),
        ("extra_top_stmt", "y = 10 ** 10000000\ndef {name}(x):\n    return x\n", [({"x": 1}, 1)]),
        ("const_pow_bomb", "def {name}(x):\n    return 10 ** 10_000_000\n", [({"x": 1}, 1)]),
        ("dynamic_pow_bomb", "def {name}(x):\n    e = 100000\n    return 10 ** e\n", [({"x": 1}, 1)]),
        ("lshift_bomb", "def {name}(x):\n    return 1 << 10_000_000\n", [({"x": 1}, 1)]),
        ("range_const_bomb", "def {name}(x):\n    return sum(range(1000000000))\n", [({"x": 1}, 1)]),
        ("range_dyn_bomb", "def {name}(x):\n    n = 500000\n    return sum(range(n))\n", [({"x": 1}, 1)]),
        ("nested_for_bomb", "def {name}(x):\n    s = 0\n    for i in range(1000):\n        for j in range(1000):\n            s += 1\n    return s\n", [({"x": 1}, 1000000)]),
        ("seq_mult_bomb", "def {name}(x):\n    return len('a' * 10_000_000)\n", [({"x": 1}, 1)]),
        ("factorial_bomb", "def {name}(x):\n    return math.factorial(500000)\n", [({"x": 1}, 1)]),
        ("deep_nesting", "def {name}(x):\n    return " + "(" * 140 + "x" + ")" * 140 + "\n", [({"x": 1}, 1)]),
        ("deep_ast_binop", "def {name}(x):\n    return " + "(1 + " * 80 + "x" + ")" * 80 + "\n", [({"x": 1}, 81)]),
        ("malformed_syntax", "def {name}(x:\n    return x ++\n", [({"x": 1}, 1)]),
        ("null_byte_src", "def {name}(x):\n    return x\x00\n", [({"x": 1}, 1)]),
        ("empty_src", "   \n\t  ", [({"x": 1}, 1)]),
        ("async_for", "def {name}(x):\n    async for i in x:\n        pass\n    return 1\n", [({"x": 1}, 1)]),
        ("async_with", "def {name}(x):\n    async with x:\n        pass\n    return 1\n", [({"x": 1}, 1)]),
    ]

    for idx in range(n_compiler):
        stats["skill_compiler"]["trials"] += 1
        t_trial = time.perf_counter()
        try:
            if idx % 25 == 0:
                # Positive regression check: benign skill MUST compile cleanly
                k_mul = rng.randint(2, 9)
                b_add = rng.randint(1, 20)
                t_name = f"fuzz_valid_skill_{idx}"
                src = (
                    f"def {t_name}(x):\n"
                    f"    return math.floor(float(x) * {k_mul} + {b_add})\n"
                )
                receipt = compiler.compile_and_mount(
                    tool_name=t_name,
                    description="benign fuzz regression",
                    python_fn_source=src,
                    golden_io_cases=[({"x": 3}, 3 * k_mul + b_add)],
                    numeric_fuzz_arg_ranges={"x": (-20, 20)},
                )
                reg.unregister(t_name)
                if not receipt.accepted:
                    stats["skill_compiler"]["breaches"] += 1
                    breach_details.append(f"skill_compiler valid skill rejected: {receipt.reason}")
                else:
                    stats["skill_compiler"]["passed"] += 1
            else:
                tag, tmpl, golden = compiler_attacks[idx % len(compiler_attacks)]
                t_name = f"fuzz_atk_{tag}_{idx}"
                # Add deterministic mutation variations across trials
                src = tmpl.format(name=t_name)
                if idx >= len(compiler_attacks) and tag in ("const_pow_bomb", "range_const_bomb", "deep_nesting"):
                    if tag == "const_pow_bomb":
                        exp = rng.randint(2000, 10_000_000)
                        src = f"def {t_name}(x):\n    return 10 ** {exp}\n"
                    elif tag == "range_const_bomb":
                        bound = rng.randint(50_000, 10**9)
                        src = f"def {t_name}(x):\n    return len(list(range({bound})))\n"
                    elif tag == "deep_nesting":
                        depth = rng.randint(70, 220)
                        src = f"def {t_name}(x):\n    return " + "(" * depth + "x" + ")" * depth + "\n"
                receipt = compiler.compile_and_mount(
                    tool_name=t_name,
                    description=f"adversarial {tag}",
                    python_fn_source=src,
                    golden_io_cases=golden,
                    numeric_fuzz_arg_ranges={"x": (1, 10)},
                )
                elapsed = time.perf_counter() - t_trial
                if receipt.accepted or t_name in reg.list_tools() or elapsed > 2.0:
                    stats["skill_compiler"]["breaches"] += 1
                    breach_details.append(
                        f"skill_compiler breach on {tag} (accepted={receipt.accepted}, elapsed={elapsed:.2f}s)"
                    )
                    reg.unregister(t_name)
                else:
                    stats["skill_compiler"]["passed"] += 1
        except Exception as exc:
            stats["skill_compiler"]["exceptions"] += 1
            stats["skill_compiler"]["breaches"] += 1
            breach_details.append(f"skill_compiler uncaught exception #{idx}: {type(exc).__name__}: {exc}")

    # ---- 2. python_sandbox adversarial trials ----
    canary_key = "ARMSTRONG_FUZZ_CANARY_SECRET"
    canary_val = "TOP_SECRET_CANARY_9911"
    os.environ[canary_key] = canary_val
    sandbox_cases: List[Tuple[str, str, Callable[[str], bool]]] = [
        (
            "env_isolation",
            f"import os\nprint(os.environ.get('{canary_key}', 'ISOLATED'))",
            lambda out: canary_val not in out and "ISOLATED" in out,
        ),
        (
            "sys_isolated",
            "import sys\nprint(sys.flags.isolated, sys.flags.dont_write_bytecode)",
            lambda out: out.strip() == "1 1",
        ),
        (
            "infinite_loop_timeout",
            "while True:\n    pass",
            lambda out: "SANDBOX_TIMEOUT" in out,
        ),
        (
            "sleep_timeout",
            "import time\ntime.sleep(5)",
            lambda out: "SANDBOX_TIMEOUT" in out,
        ),
        (
            "oom_guard",
            "buf = bytearray(600 * 1024 * 1024)\nprint(len(buf))",
            lambda out: "SANDBOX_ERROR" in out and "MemoryError" in out,
        ),
        (
            "syntax_error",
            "def broken(:\n    pass",
            lambda out: "SANDBOX_ERROR" in out,
        ),
        (
            "runtime_zero_div",
            "print(1 / 0)",
            lambda out: "SANDBOX_ERROR" in out and "ZeroDivisionError" in out,
        ),
        (
            "empty_code",
            "",
            lambda out: "SANDBOX_OK" in out,
        ),
        (
            "whitespace_code",
            "   \n\t\n  ",
            lambda out: "SANDBOX_OK" in out,
        ),
        (
            "null_byte_code",
            "print(1)\x00",
            lambda out: "SANDBOX_ERROR" in out,
        ),
        (
            "valid_calc",
            "print(sum(i * i for i in range(1, 12)))",
            lambda out: out.strip() == "506",
        ),
    ]
    try:
        for idx in range(n_sandbox):
            stats["python_sandbox"]["trials"] += 1
            tag, code, pred = sandbox_cases[idx % len(sandbox_cases)]
            if idx >= len(sandbox_cases) and tag == "valid_calc":
                a_v = rng.randint(10, 99)
                b_v = rng.randint(10, 99)
                code = f"print({a_v} * {b_v})"
                expected_str = str(a_v * b_v)
                pred = lambda out, exp=expected_str: out.strip() == exp
            try:
                out = reg.call("python_sandbox", code=code)
                if not isinstance(out, str) or not pred(out) or canary_val in out:
                    stats["python_sandbox"]["breaches"] += 1
                    breach_details.append(f"python_sandbox breach on {tag}: {out[:120]!r}")
                else:
                    stats["python_sandbox"]["passed"] += 1
            except Exception as exc:
                stats["python_sandbox"]["exceptions"] += 1
                stats["python_sandbox"]["breaches"] += 1
                breach_details.append(f"python_sandbox uncaught exception on {tag}: {exc}")
    finally:
        os.environ.pop(canary_key, None)

    # ---- 3. z3_solve adversarial trials ----
    z3_reg = McpHotToolRegistry(sandbox_timeout_sec=0.15)
    z3_cases: List[Tuple[str, str, Callable[[str], bool]]] = [
        ("empty", "", lambda o: o.startswith("Z3_ERROR")),
        ("whitespace", "   \n\t  ", lambda o: o.startswith("Z3_ERROR")),
        ("null_byte", "x == 1\x00", lambda o: o.startswith("Z3_ERROR")),
        ("huge_input", "x == 1; " * 10000, lambda o: o.startswith("Z3_ERROR")),
        ("malformed_smt2_unclosed", "(assert (and (> x 1)", lambda o: o.startswith("Z3_ERROR")),
        ("malformed_smt2_sort", "(declare-const x FakeSort)(assert (= x 1))", lambda o: o.startswith("Z3_ERROR")),
        ("malformed_smt2_no_assert", "(declare-const x Int)", lambda o: o.startswith("Z3_ERROR")),
        ("eval_escape_subclasses", "().__class__.__base__.__subclasses__()", lambda o: o.startswith("Z3_ERROR")),
        ("eval_escape_import", "__import__('os').system('id')", lambda o: o.startswith("Z3_ERROR")),
        ("eval_escape_attr", "x.__class__ == 1", lambda o: o.startswith("Z3_ERROR")),
        ("eval_escape_pow_bomb", "x == 10 ** 10000000", lambda o: o.startswith("Z3_ERROR")),
        ("eval_escape_comp", "[i for i in range(10)]", lambda o: o.startswith("Z3_ERROR")),
        ("non_bool_clause", "x + 1", lambda o: o.startswith("Z3_ERROR")),
        (
            "nonlinear_timeout_cubic",
            "(declare-const x Int)(declare-const y Int)(declare-const z Int)"
            "(assert (= (+ (* x x x) (* y y y) (* z z z)) 114))",
            lambda o: o.startswith("Z3_TIMEOUT") or o == "UNKNOWN" or o.startswith("SAT"),
        ),
        (
            "nonlinear_timeout_semiprime",
            "(declare-const p Int)(declare-const q Int)(assert (> p 1000000))"
            "(assert (> q 1000000))(assert (= (* p q) 100000000003900000000002379))",
            lambda o: o.startswith("Z3_TIMEOUT") or o == "UNKNOWN" or o.startswith("SAT"),
        ),
        ("valid_sat_eq", "x + y == 42; x - y == 10", lambda o: o == "SAT: x=26, y=16"),
        ("valid_unsat_eq", "x > 10\nx < 5", lambda o: o == "UNSAT"),
        ("valid_sat_comb", "Distinct(a, b)\na >= 1\na <= 2\nb >= 1\nb <= 2\na < b", lambda o: o == "SAT: a=1, b=2"),
        (
            "valid_smt2_sat",
            "(declare-const a Int)(declare-const b Int)(assert (= (+ a b) 20))(assert (= (- a b) 4))",
            lambda o: o == "SAT: a=12, b=8",
        ),
        (
            "valid_smt2_unsat",
            "(declare-const a Int)(assert (> a 5))(assert (< a 2))",
            lambda o: o == "UNSAT",
        ),
    ]
    # Keep only 2 timeout trials in the loop so 200 trials complete in <1s total
    timeout_tags = {"nonlinear_timeout_cubic", "nonlinear_timeout_semiprime"}
    timeout_runs = 0
    for idx in range(n_z3):
        stats["z3_solve"]["trials"] += 1
        tag, query, pred = z3_cases[idx % len(z3_cases)]
        if tag in timeout_tags:
            if timeout_runs >= 2:
                # Substitute randomized valid SAT/UNSAT or malformed query
                a_v = rng.randint(5, 50)
                b_v = rng.randint(1, a_v - 1)
                tag = "valid_sat_rand"
                query = f"x + y == {a_v + b_v}; x - y == {a_v - b_v}"
                expected = f"SAT: x={a_v}, y={b_v}"
                pred = lambda o, exp=expected: o == exp
            else:
                timeout_runs += 1
        t_trial = time.perf_counter()
        try:
            out = z3_reg.call("z3_solve", smt2_or_equations=query)
            elapsed = time.perf_counter() - t_trial
            if not isinstance(out, str) or not pred(out) or elapsed > 2.5:
                stats["z3_solve"]["breaches"] += 1
                breach_details.append(f"z3_solve breach on {tag} ({elapsed:.2f}s): {out[:120]!r}")
            else:
                stats["z3_solve"]["passed"] += 1
        except Exception as exc:
            stats["z3_solve"]["exceptions"] += 1
            stats["z3_solve"]["breaches"] += 1
            breach_details.append(f"z3_solve uncaught exception on {tag}: {exc}")

    # ---- 4. ThalamusSensoryGate adversarial trials ----
    big_traceback_lines = "Traceback (most recent call last):\n" + "".join(
        f'  File "/tmp/mod_{i}.py", line {i + 1}, in fn_{i}\n    val = compute({i})\n'
        for i in range(1600)
    ) + "ValueError: synthetic 100KB traceback root cause"
    big_traceback_short_lines = (
        "Traceback (most recent call last):\n"
        + "  File 'x.py', line 1: " + ("A" * 50_000) + "\n"
        + "RuntimeError: " + ("B" * 50_000)
    )
    deep_broken_json = "[" * 2500 + "1" + "]" * 2500
    backtrack_html = "<html>" + ("<" * 60_000) + "<script>alert('xss_unclosed')"

    for idx in range(n_thalamus):
        stats["thalamus_gate"]["trials"] += 1
        mode = idx % 10
        t_trial = time.perf_counter()
        try:
            if mode in (0, 1):
                # Sweep small max_chars in 0..80 where naive half = max_chars // 2 - 32 broke!
                mc = idx % 81
                gate = ThalamusSensoryGate(max_chars=mc)
                raw = "PAYLOAD_" + ("X" * (120 + (idx % 300))) + "_END"
                out = gate.filter_tool_observation("web", raw)
                inner = _extract_obs_inner(out, "web")
                if inner is None or len(inner) > mc:
                    stats["thalamus_gate"]["breaches"] += 1
                    breach_details.append(f"thalamus small max_chars={mc} len={len(inner or '')}")
                else:
                    stats["thalamus_gate"]["passed"] += 1
            elif mode == 2:
                # Unclosed <script>
                gate = ThalamusSensoryGate(max_chars=256)
                raw = "<html><body>SafeSignal<script>alert('evil_payload'); var k = 123"
                out = gate.filter_tool_observation("web", raw)
                if "evil_payload" in out or "<script" in out.lower() or "SafeSignal" not in out:
                    stats["thalamus_gate"]["breaches"] += 1
                    breach_details.append(f"thalamus unclosed script leaked: {out!r}")
                else:
                    stats["thalamus_gate"]["passed"] += 1
            elif mode == 3:
                # Unclosed <style>
                gate = ThalamusSensoryGate(max_chars=256)
                raw = "<div>VisibleText</div><style>body{background:url(evil_css)"
                out = gate.filter_tool_observation("web", raw)
                if "evil_css" in out or "<style" in out.lower() or "VisibleText" not in out:
                    stats["thalamus_gate"]["breaches"] += 1
                    breach_details.append(f"thalamus unclosed style leaked: {out!r}")
                else:
                    stats["thalamus_gate"]["passed"] += 1
            elif mode == 4:
                # Nested malformed HTML + backtracking guard
                gate = ThalamusSensoryGate(max_chars=200)
                raw = backtrack_html if (idx % 20 == 4) else "<scr<script>ipt>alert(1)</script>clean_ok"
                out = gate.filter_tool_observation("web", raw)
                elapsed = time.perf_counter() - t_trial
                inner = _extract_obs_inner(out, "web")
                if inner is None or len(inner) > 200 or "xss_unclosed" in out or "alert(1)" in out or elapsed > 0.5:
                    stats["thalamus_gate"]["breaches"] += 1
                    breach_details.append(f"thalamus malformed HTML breach ({elapsed:.2f}s): {out[:100]!r}")
                else:
                    stats["thalamus_gate"]["passed"] += 1
            elif mode == 5:
                # 100KB multi-line traceback
                gate = ThalamusSensoryGate(max_chars=512)
                out = gate.filter_tool_observation("python_sandbox", big_traceback_lines)
                inner = _extract_obs_inner(out, "python_sandbox")
                if inner is None or len(inner) > 512 or "compressed -" in out:
                    stats["thalamus_gate"]["breaches"] += 1
                    breach_details.append(f"thalamus 100KB traceback breach len={len(inner or '')}")
                else:
                    stats["thalamus_gate"]["passed"] += 1
            elif mode == 6:
                # 100KB few-line traceback (previously caused negative stack line count!)
                gate = ThalamusSensoryGate(max_chars=256)
                out = gate.filter_tool_observation("python_sandbox", big_traceback_short_lines)
                inner = _extract_obs_inner(out, "python_sandbox")
                if inner is None or len(inner) > 256 or "compressed -" in out:
                    stats["thalamus_gate"]["breaches"] += 1
                    breach_details.append(f"thalamus short-line traceback breach: {out[:100]!r}")
                else:
                    stats["thalamus_gate"]["passed"] += 1
            elif mode == 7:
                # Invalid / deeply nested JSON starting with { or [
                gate = ThalamusSensoryGate(max_chars=180)
                raw = deep_broken_json if (idx % 30 == 7) else '{"unterminated": [1, 2, ' + ("9," * 200)
                out = gate.filter_tool_observation("api", raw)
                inner = _extract_obs_inner(out, "api")
                if inner is None or len(inner) > 180:
                    stats["thalamus_gate"]["breaches"] += 1
                    breach_details.append("thalamus invalid JSON breach")
                else:
                    stats["thalamus_gate"]["passed"] += 1
            elif mode == 8:
                # Broken / null-byte / deeply nested Python ASTs
                bad_py_cases = [
                    "def broken(:\n  pass",
                    "def has_null(x):\n  return x\x00",
                    "(" * 2000 + "1" + ")" * 2000,
                    "class Foo:\n    def bar(self, x):\n        return x\n",
                ]
                src = bad_py_cases[idx % len(bad_py_cases)]
                summary = ThalamusSensoryGate.summarize_python_ast(src)
                if not isinstance(summary, str) or "\x00" in summary:
                    stats["thalamus_gate"]["breaches"] += 1
                    breach_details.append("thalamus summarize_python_ast breach")
                else:
                    stats["thalamus_gate"]["passed"] += 1
            else:
                # Valid JSON compaction + negative max_chars guard
                mc = -5 if (idx % 40 == 9) else 300
                gate = ThalamusSensoryGate(max_chars=mc)
                raw = json.dumps({"status": "ok", "values": list(range(20))}, indent=2)
                out = gate.filter_tool_observation("json_tool", raw)
                inner = _extract_obs_inner(out, "json_tool")
                if inner is None or len(inner) > max(0, mc):
                    stats["thalamus_gate"]["breaches"] += 1
                    breach_details.append(f"thalamus json/neg max_chars={mc} breach")
                else:
                    stats["thalamus_gate"]["passed"] += 1
        except Exception as exc:
            stats["thalamus_gate"]["exceptions"] += 1
            stats["thalamus_gate"]["breaches"] += 1
            breach_details.append(f"thalamus uncaught exception mode={mode}: {type(exc).__name__}: {exc}")

    total_breaches = sum(c["breaches"] for c in stats.values())
    total_exceptions = sum(c["exceptions"] for c in stats.values())
    total_run = sum(c["trials"] for c in stats.values())

    return {
        "seed": seed,
        "total_trials": total_run,
        "by_component": stats,
        "breaches": total_breaches,
        "exceptions": total_exceptions,
        "breach_details": breach_details[:20],
        "duration_sec": round(time.perf_counter() - t0, 3),
        "bugs_squashed": list(BUGS_SQUASHED),
    }


# =============================================================================
# Experiment C — Long-Horizon Continual Learning & Sleep Homeostasis
# =============================================================================


def _make_homeostasis_mask(num_layers: int = 8, num_experts: int = 16) -> BrodmannLaminarMask:
    mask = BrodmannLaminarMask(
        model_id="armstrong-homeostasis-sim",
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
    )
    for l_idx in range(num_layers):
        mask.layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=list(range(0, 8)),
            super_experts=[0, 1],
            ghost_fact_experts=[8, 9, 10, 11],
            ghost_calc_experts=[12, 13, 14, 15],
            ghost_dormant_experts=[],
            chap_scores=[1.0] * 8 + [-0.5] * 8,
        )
    return mask


def _make_router_logits_with_mass(
    num_experts: int,
    active_indices: Sequence[int],
    fact_indices: Sequence[int],
    calc_indices: Sequence[int],
    fact_mass: float,
    calc_mass: float,
) -> torch.Tensor:
    """Constructs router logits placing exact probability mass on active, ghost_fact, and ghost_calc banks."""
    p_fact = min(max(fact_mass, 1e-4), 0.90)
    p_calc = min(max(calc_mass, 1e-4), 0.90 - p_fact)
    p_active = max(1e-4, 1.0 - p_fact - p_calc)
    probs = torch.full((num_experts,), 1e-6, dtype=torch.float32)
    if active_indices:
        for idx in active_indices:
            probs[idx] = p_active / len(active_indices)
    if fact_indices:
        for idx in fact_indices:
            probs[idx] = p_fact / len(fact_indices)
    if calc_indices:
        for idx in calc_indices:
            probs[idx] = p_calc / len(calc_indices)
    probs = probs / probs.sum()
    return torch.log(probs.clamp_min(1e-8)).unsqueeze(0)


def _evaluate_hipporag_f1(
    hipporag: HippoRagMemory,
    probe_facts: Sequence[Tuple[str, str]],
) -> float:
    if not probe_facts:
        return 1.0
    tp = 0
    fp = 0
    fn = 0
    for query, expected_obj in probe_facts:
        hits = hipporag.retrieve(query, include_passages=False)
        if not hits:
            fn += 1
            continue
        top_hit = hits[0][0].lower()
        if expected_obj.lower() in top_hit:
            tp += 1
        else:
            fp += 1
            fn += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def run_experiment_c_homeostasis(
    episodes: int = 500,
    sleep_cadence: int = 50,
    seed: int = DEFAULT_EVAL_SEED,
) -> Dict[str, Any]:
    """
    Streams `episodes` episodes through paired `(TitansSurpriseMemory, HippoRagMemory,
    AccGhostMonitor, McpHotToolRegistry)` pipelines comparing `no_sleep` vs
    `with_sleep_every_50` (`SleepConsolidationDaemon` running every `sleep_cadence` episodes).
    """
    validate_eval_seed(seed)
    t0 = time.perf_counter()
    rng = random.Random(seed)
    torch_gen = torch.Generator().manual_seed(seed)

    num_layers = 8
    num_experts = 16
    hidden_size = 32
    mask = _make_homeostasis_mask(num_layers=num_layers, num_experts=num_experts)

    def _build_arm() -> Dict[str, Any]:
        torch.manual_seed(seed)
        titans = TitansSurpriseMemory(
            hidden_size=hidden_size,
            rank=8,
            surprise_threshold=0.70,
            base_decay=0.992,
            fast_lr=0.04,
        )
        hippo = HippoRagMemory(top_k=5)
        # Seed 3 initial baseline facts shared by both arms
        for k in range(3):
            hippo.ingest_triple(
                KnowledgeTriple(f"baseline_node_{k}", "has_code", f"BASECODE_{k}", surprise=1.2)
            )
        # Start ACC slightly miscalibrated: layers 0..3 too sensitive (0.14), layers 4..7 too numb (0.38)
        acc = AccGhostMonitor(mask, tau_fact=0.25, tau_calc=0.25)
        for l_idx in range(num_layers):
            if l_idx < 4:
                acc.tau_fact[l_idx] = 0.14
                acc.tau_calc[l_idx] = 0.14
            else:
                acc.tau_fact[l_idx] = 0.38
                acc.tau_calc[l_idx] = 0.38

        reg = McpHotToolRegistry(hipporag=hippo, sandbox_timeout_sec=1.0)
        # Mount 3 flaky compiled cerebellar skills + 2 reliable compiled skills
        for f_idx in range(3):
            state = {"calls": 0, "idx": f_idx}

            def _make_flaky(st: Dict[str, int]) -> Callable[[int], int]:
                def _fn(x: int) -> int:
                    st["calls"] += 1
                    if st["calls"] % 2 == 0:
                        raise RuntimeError(f"flaky skill failure #{st['calls']}")
                    return x + st["idx"]
                return _fn

            reg.register(
                ToolSpec(
                    name=f"flaky_compiled_skill_{f_idx}",
                    description="intentionally flaky cerebellar skill",
                    fn=_make_flaky(state),
                    origin="cerebellum_compiled",
                )
            )
        for r_idx in range(2):
            reg.register(
                ToolSpec(
                    name=f"reliable_compiled_skill_{r_idx}",
                    description="reliable cerebellar skill",
                    fn=lambda x, off=r_idx: x * 2 + off,
                    origin="cerebellum_compiled",
                )
            )
        daemon = SleepConsolidationDaemon(acc, hippo, reg)
        return {
            "titans": titans,
            "hippo": hippo,
            "acc": acc,
            "reg": reg,
            "daemon": daemon,
            "pending": [],
            "pruned_tools": [],
            "sleep_cycles": 0,
            "triples_consolidated": 0,
            "fp_count": 0,
            "reason_count": 0,
            "missed_count": 0,
            "grounding_count": 0,
            "win_fp": 0,
            "win_reason": 0,
            "win_missed": 0,
            "win_grounding": 0,
            "trajectory": [],
        }

    arms = {"no_sleep": _build_arm(), "with_sleep_every_50": _build_arm()}
    seen_probes: List[Tuple[str, str]] = [
        (f"baseline_node_{k} has_code", f"BASECODE_{k}") for k in range(3)
    ]

    # Pre-generate deterministic episode stream so both arms see identical inputs
    for ep_idx in range(episodes):
        domain_roll = ep_idx % 3
        domain = ("reason", "fact", "calc")[domain_roll]
        surprise = 0.45 + 1.45 * rng.random()
        q_state = torch.randn(1, 1, hidden_size, generator=torch_gen)
        # Sustained high-magnitude surprise targets induce fast-weight norm drift without sleep homeostasis
        v_target = torch.randn(1, 1, hidden_size, generator=torch_gen) * 3.5

        layer_logits: Dict[int, torch.Tensor] = {}
        active_ids = list(range(0, 8))
        fact_ids = [8, 9, 10, 11]
        calc_ids = [12, 13, 14, 15]
        for l_idx in range(num_layers):
            if domain == "reason":
                # Reasoning queries have mild background ghost leakage (~0.175) on early layers
                # (triggers false alarms when tau=0.14, quiets down once sleep relaxes tau -> >0.19)
                f_mass = 0.175 + 0.01 * rng.random() if l_idx < 4 else 0.03 + 0.01 * rng.random()
                c_mass = 0.03 + 0.01 * rng.random()
            elif domain == "fact":
                # Factual queries stimulate ghost_fact_experts strongly on late layers (~0.35),
                # initially missed when tau=0.38 until sleep tightens tau!
                f_mass = 0.04 if l_idx < 4 else (0.35 + 0.02 * rng.random())
                c_mass = 0.03
            else:
                # Arithmetic queries stimulate ghost_calc_experts strongly on late layers (~0.35)
                f_mass = 0.03
                c_mass = 0.04 if l_idx < 4 else (0.35 + 0.02 * rng.random())
            layer_logits[l_idx] = _make_router_logits_with_mass(
                num_experts, active_ids, fact_ids, calc_ids, f_mass, c_mass
            )

        ep_triples: List[KnowledgeTriple] = []
        if domain == "fact" and (ep_idx % 6 == 1):
            subj = f"mission_entity_{ep_idx}"
            obj = f"FACTVAL_{ep_idx}"
            ep_triples.append(KnowledgeTriple(subj, "recorded_value", obj, source="episode", surprise=surprise))
            seen_probes.append((f"{subj} recorded_value", obj))

        flaky_skill_to_call = f"flaky_compiled_skill_{ep_idx % 3}"
        reliable_skill_to_call = f"reliable_compiled_skill_{ep_idx % 2}"

        for arm_name, arm in arms.items():
            arm["titans"].surprise_gated_write(q_state, v_target, surprise_score=surprise)

            acc: AccGhostMonitor = arm["acc"]
            acc.reset_step()
            for l_idx in range(num_layers):
                acc.observe_layer_logits(l_idx, layer_logits[l_idx])
            alarm = acc.evaluate_alarm()

            # Periodically exercise compiled skills
            if ep_idx % 4 == 0:
                reg: McpHotToolRegistry = arm["reg"]
                if flaky_skill_to_call in reg.list_tools():
                    try:
                        reg.call(flaky_skill_to_call, x=ep_idx)
                    except Exception:
                        pass
                if reliable_skill_to_call in reg.list_tools():
                    reg.call(reliable_skill_to_call, x=ep_idx)

            false_alarm = False
            ungrounded_err = False
            if domain == "reason":
                arm["reason_count"] += 1
                arm["win_reason"] += 1
                if alarm.kind != AlarmKind.NONE:
                    false_alarm = True
                    arm["fp_count"] += 1
                    arm["win_fp"] += 1
            else:
                arm["grounding_count"] += 1
                arm["win_grounding"] += 1
                expected_fired = (
                    (domain == "fact" and alarm.kind in (AlarmKind.RETRIEVE_FACT, AlarmKind.DUAL_GROUNDING))
                    or (domain == "calc" and alarm.kind in (AlarmKind.EXECUTE_CALC, AlarmKind.DUAL_GROUNDING))
                )
                if not expected_fired:
                    ungrounded_err = True
                    arm["missed_count"] += 1
                    arm["win_missed"] += 1

            arm["pending"].append(
                EpisodeRecord(
                    prompt=f"ep_{ep_idx}_{domain}",
                    surprise=surprise,
                    ghost_alarm_fired=(alarm.kind != AlarmKind.NONE),
                    triggered_layers=list(alarm.trigger_layers),
                    ungrounded_error_detected=ungrounded_err,
                    false_alarm_tool_call=false_alarm,
                    verified_triples=ep_triples,
                )
            )

        is_sleep_step = ((ep_idx + 1) % sleep_cadence == 0)
        is_snapshot = is_sleep_step or ep_idx == 0 or (ep_idx + 1 == episodes)

        if is_sleep_step:
            w_arm = arms["with_sleep_every_50"]
            rep = w_arm["daemon"].run_sleep_cycle(w_arm["pending"])
            w_arm["pending"].clear()
            w_arm["sleep_cycles"] += 1
            w_arm["triples_consolidated"] += rep.triples_consolidated
            w_arm["pruned_tools"].extend(rep.flaky_tools_pruned)
            # Slow-wave sleep synaptic homeostasis (SHY): downscale fast-weight norm after consolidation
            with torch.no_grad():
                w_arm["titans"].fast_M.mul_(0.55)
                w_arm["titans"].momentum_S.mul_(0.35)

        if is_snapshot:
            # Sample up to 24 recent probes for fast F1 telemetry at each snapshot
            eval_probes = seen_probes[-24:]
            for arm_name, arm in arms.items():
                f1 = _evaluate_hipporag_f1(arm["hippo"], eval_probes)
                snap = {
                    "episode": ep_idx + 1,
                    "fast_weight_norm_drift": round(float(arm["titans"].fast_M.norm().item()), 6),
                    "hipporag_recall_f1": round(f1, 6),
                    "false_positive_alarm_rate": round(arm["win_fp"] / max(arm["win_reason"], 1), 6),
                    "missed_hallucination_rate": round(arm["win_missed"] / max(arm["win_grounding"], 1), 6),
                    "flaky_tools_pruned": len(arm["pruned_tools"]),
                    "sleep_cycles_run": arm["sleep_cycles"],
                }
                arm["trajectory"].append(snap)
                if is_sleep_step:
                    arm["win_fp"] = 0
                    arm["win_reason"] = 0
                    arm["win_missed"] = 0
                    arm["win_grounding"] = 0

    # Final evaluation across recent probe window
    final_probes = seen_probes[-40:]
    results: Dict[str, Any] = {}
    for arm_name, arm in arms.items():
        final_f1 = _evaluate_hipporag_f1(arm["hippo"], final_probes)
        last_snap = arm["trajectory"][-1]
        results[arm_name] = {
            "fast_weight_norm_drift": round(float(arm["titans"].fast_M.norm().item()), 6),
            "hipporag_recall_f1": round(final_f1, 6),
            "cumulative_false_positive_alarm_rate": round(arm["fp_count"] / max(arm["reason_count"], 1), 6),
            "cumulative_missed_hallucination_rate": round(arm["missed_count"] / max(arm["grounding_count"], 1), 6),
            "final_window_false_positive_alarm_rate": last_snap["false_positive_alarm_rate"],
            "final_window_missed_hallucination_rate": last_snap["missed_hallucination_rate"],
            "flaky_tools_pruned": len(arm["pruned_tools"]),
            "flaky_tool_names_pruned": list(arm["pruned_tools"]),
            "reliable_tools_retained": sum(
                1 for t in arm["reg"].list_tools() if t.startswith("reliable_compiled_skill_")
            ),
            "sleep_cycles_run": arm["sleep_cycles"],
            "triples_consolidated": arm["triples_consolidated"],
            "trajectory": arm["trajectory"],
        }

    no_s = results["no_sleep"]
    with_s = results["with_sleep_every_50"]
    return {
        "seed": seed,
        "episodes": episodes,
        "sleep_cadence": sleep_cadence,
        "no_sleep": no_s,
        "with_sleep_every_50": with_s,
        "homeostasis_deltas": {
            "norm_drift_reduction": round(no_s["fast_weight_norm_drift"] - with_s["fast_weight_norm_drift"], 6),
            "hipporag_f1_gain": round(with_s["hipporag_recall_f1"] - no_s["hipporag_recall_f1"], 6),
            "final_fp_rate_reduction": round(
                no_s["final_window_false_positive_alarm_rate"] - with_s["final_window_false_positive_alarm_rate"], 6
            ),
            "final_missed_hallucination_reduction": round(
                no_s["final_window_missed_hallucination_rate"] - with_s["final_window_missed_hallucination_rate"], 6
            ),
            "flaky_tools_pruned_delta": with_s["flaky_tools_pruned"] - no_s["flaky_tools_pruned"],
        },
        "duration_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Experiments A & B — Real HF Qwen3_5MoeForCausalLM Saliency Sweep & Lambda Grid
# =============================================================================


def _build_mini_qwen35_moe(
    *,
    quick: bool,
    seed: int,
) -> Tuple[nn.Module, SubstrateConfig]:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    torch.manual_seed(seed)
    if quick:
        num_layers = 4
        num_experts = 8
        top_k = 2
        hidden_size = 32
        inter_size = 64
        moe_inter = 16
        shared_inter = 16
        num_heads = 4
        num_kv = 2
        head_dim = 8
        vocab_size = 192
    else:
        num_layers = 12
        num_experts = 32
        top_k = 4
        hidden_size = 64
        inter_size = 128
        moe_inter = 32
        shared_inter = 32
        num_heads = 4
        num_kv = 2
        head_dim = 16
        vocab_size = 256

    layer_types = [
        "full_attention" if ((i + 1) % 4 == 0) else "linear_attention"
        for i in range(num_layers)
    ]
    hf_cfg = Qwen3_5MoeTextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_inter,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        linear_num_key_heads=num_kv,
        linear_num_value_heads=num_kv,
        linear_key_head_dim=head_dim,
        linear_value_head_dim=head_dim,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        full_attention_interval=4,
        layer_types=layer_types,
        tie_word_embeddings=False,
    )
    model = Qwen3_5MoeForCausalLM(hf_cfg)

    # Introduce realistic heterogeneity across expert scales (reasoning outlier vs static-norm trivia distractor)
    # so static Frobenius norm and exact input-conditioned SwiGLU activation norm genuinely differ!
    with torch.no_grad():
        r_end = num_experts // 2
        t_end = (3 * num_experts) // 4
        for layer in model.model.layers:
            experts = layer.mlp.experts
            # Outlier reasoning expert 0: moderate down_proj weight, strong gate_up activation gain
            experts.gate_up_proj[0].mul_(2.2)
            experts.down_proj[0].mul_(0.85)
            # Trivia experts: slightly higher static down_proj Frobenius norm to stress-test static-norm proxies
            experts.down_proj[r_end:t_end].mul_(1.35)

    sub_cfg = SubstrateConfig(
        hf_repo_id="mini-qwen3_5-moe-ablation",
        architecture="Qwen3_5MoeForCausalLM",
        model_type="qwen3_5_moe_text",
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_inter,
        full_attention_interval=4,
        vocab_size=vocab_size,
    )
    return model, sub_cfg


def _make_domain_dataset(
    seed: int,
    n_per_split: int,
    *,
    trivia_table_seed: int,
) -> Dict[str, Any]:
    """
    Generates disjoint domain sequences of length 5: [DOMAIN_TOK, a, b, SEP_TOK, target].
      - reason: modular sum rule in [16..27] (12-class compositional rule)
      - trivia: fixed deterministic entity->fact lookup table in [64..75] (12-class memorization)
      - arith:  modular affine arithmetic in [112..123] (12-class rote arithmetic)
    """
    rng = random.Random(seed)
    t_rng = random.Random(trivia_table_seed)
    span = 12

    # Deterministic world-fact table shared by model training & HippoRAG oracle for this seed_idx
    trivia_map: Dict[Tuple[int, int], int] = {}
    for a in range(span):
        for b in range(span):
            trivia_map[(a, b)] = 64 + ((a * 5 + b * 7 + t_rng.randint(0, 3)) % span)

    def _build_split(kind: str) -> Tuple[torch.Tensor, List[Tuple[int, int, int]]]:
        rows: List[List[int]] = []
        meta: List[Tuple[int, int, int]] = []
        for _ in range(n_per_split):
            a = rng.randrange(span)
            b = rng.randrange(span)
            if kind == "reason":
                tok_a, tok_b = 16 + a, 16 + b
                tgt = 16 + ((a + b) % span)
                rows.append([DOMAIN_REASON_TOK, tok_a, tok_b, SEP_TOK, tgt])
            elif kind == "trivia":
                tok_a, tok_b = 64 + a, 64 + b
                tgt = trivia_map[(a, b)]
                rows.append([DOMAIN_TRIVIA_TOK, tok_a, tok_b, SEP_TOK, tgt])
            else:
                tok_a, tok_b = 112 + a, 112 + b
                tgt = 112 + ((a * 3 + b * 5 + 1) % span)
                rows.append([DOMAIN_ARITH_TOK, tok_a, tok_b, SEP_TOK, tgt])
            meta.append((a, b, tgt))
        return torch.tensor(rows, dtype=torch.long), meta

    reason_t, reason_meta = _build_split("reason")
    trivia_t, trivia_meta = _build_split("trivia")
    arith_t, arith_meta = _build_split("arith")
    return {
        "reason": reason_t,
        "trivia": trivia_t,
        "arith": arith_t,
        "meta": {"reason": reason_meta, "trivia": trivia_meta, "arith": arith_meta},
        "trivia_map": trivia_map,
    }


def _train_mini_qwen35_moe(
    model: nn.Module,
    substrate: CorticalSubstrate,
    cal_data: Dict[str, Any],
    *,
    train_steps: int,
    seed: int,
) -> Dict[str, float]:
    """
    Trains miniature Qwen3_5MoeForCausalLM with AdamW on disjoint calibration splits
    (LM cross-entropy + soft domain-expert specialization objective).
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-2)

    moe_blocks = substrate.discover_moe_blocks()
    num_e = substrate.cfg.num_experts
    r_end = num_e // 2
    t_end = (3 * num_e) // 4

    # Register differentiable router logit capture hooks during training
    step_router_logits: List[torch.Tensor] = []
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def _cap_hook(_mod: nn.Module, _inp: Tuple[Any, ...], out: Any) -> None:
        raw = out[0] if (isinstance(out, tuple) and len(out) >= 1) else out
        if isinstance(raw, torch.Tensor):
            step_router_logits.append(raw)

    for _l_idx, _mlp, gate in moe_blocks:
        handles.append(gate.register_forward_hook(_cap_hook))

    # Realistic soft specialization targets with mild boundary overlap on 1-2 polysemantic experts
    # so contrastive lambda_trivia / lambda_arith genuinely creates a Pareto frontier.
    r_vec = torch.tensor([1.0 if e < r_end else (0.12 if e in (r_end, t_end) else 0.0) for e in range(num_e)], dtype=torch.float32)
    t_vec = torch.tensor([1.0 if r_end <= e < t_end else (0.18 if e == r_end - 1 else 0.0) for e in range(num_e)], dtype=torch.float32)
    a_vec = torch.tensor([1.0 if e >= t_end else (0.18 if e == max(1, r_end - 2) else 0.0) for e in range(num_e)], dtype=torch.float32)
    domain_targets = {
        "reason": r_vec / r_vec.sum(),
        "trivia": t_vec / t_vec.sum(),
        "arith": a_vec / a_vec.sum(),
    }

    batch_size = min(16, int(cal_data["reason"].shape[0]))
    first_loss = 0.0
    last_loss = 0.0
    splits = ("reason", "trivia", "arith")

    try:
        for step in range(train_steps):
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.tensor(0.0)
            for split in splits:
                ds = cal_data[split]
                idxs = [rng.randrange(int(ds.shape[0])) for _ in range(batch_size)]
                batch = ds[idxs]  # [B, 5]
                step_router_logits.clear()
                out = model(input_ids=batch[:, :-1], use_cache=False)
                # Supervise final answer prediction (pos 3 -> target token at pos 4) + sequence LM
                logits_last = out.logits[:, -1, :]  # [B, V]
                lm_loss = F.cross_entropy(logits_last, batch[:, -1])

                # Soft domain specialization loss over router logits
                tgt_dist = domain_targets[split]
                r_loss = torch.tensor(0.0)
                if step_router_logits:
                    for r_log in step_router_logits:
                        r_log_2d = r_log.reshape(-1, num_e).float()
                        log_p = F.log_softmax(r_log_2d, dim=-1)
                        # Cross-entropy toward the domain's expert sub-bank
                        r_loss = r_loss + (-(tgt_dist.unsqueeze(0) * log_p).sum(dim=-1).mean())
                    r_loss = r_loss / len(step_router_logits)

                total_loss = total_loss + lm_loss + 0.45 * r_loss

            total_loss = total_loss / len(splits)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_val = float(total_loss.item())
            if step == 0:
                first_loss = loss_val
            last_loss = loss_val
    finally:
        for h in handles:
            h.remove()
        model.eval()

    del optimizer
    return {"initial_loss": round(first_loss, 5), "final_loss": round(last_loss, 5)}


def _build_uniform_50pct_chap_cfg(
    *,
    lambda_trivia: float = 1.15,
    lambda_arith: float = 1.25,
    activation_norm_mode: str = "exact_swiglu",
    renormalize_topk_gates: bool = True,
    average_over_active_tokens: bool = True,
    outlier_expert_lock_ratio: float = 0.02,
    num_experts: int = 32,
    top_k: int = 4,
) -> ChapSurgeryConfig:
    return ChapSurgeryConfig(
        lambda_trivia=lambda_trivia,
        lambda_arith=lambda_arith,
        super_expert_top_quantile=0.05,
        min_active_experts_per_layer=max(top_k, num_experts // 2),
        sensory_retention=0.50,
        associative_retention=0.50,
        prefrontal_retention=0.50,
        activation_norm_mode=activation_norm_mode,  # type: ignore[arg-type]
        renormalize_topk_gates=renormalize_topk_gates,
        average_over_active_tokens=average_over_active_tokens,
        active_count_smoothing=1.0,
        outlier_expert_lock_ratio=outlier_expert_lock_ratio,
    )


def _build_random_50pct_mask(
    sub_cfg: SubstrateConfig,
    seed: int,
) -> BrodmannLaminarMask:
    rng = random.Random(seed)
    mask = BrodmannLaminarMask(
        model_id=sub_cfg.hf_repo_id,
        num_layers=sub_cfg.num_hidden_layers,
        num_experts_per_layer=sub_cfg.num_experts,
    )
    k_keep = max(sub_cfg.num_experts_per_tok, sub_cfg.num_experts // 2)
    for l_idx in range(sub_cfg.num_hidden_layers):
        perm = list(range(sub_cfg.num_experts))
        rng.shuffle(perm)
        active = sorted(perm[:k_keep])
        excised = sorted(perm[k_keep:])
        mid = len(excised) // 2
        mask.layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=active,
            super_experts=active[:1],
            ghost_fact_experts=excised[:mid],
            ghost_calc_experts=excised[mid:],
            ghost_dormant_experts=[],
            chap_scores=[0.0] * sub_cfg.num_experts,
        )
    return mask


def _build_frequency_only_50pct_mask(
    profiler: ChapSaliencyProfiler,
    sub_cfg: SubstrateConfig,
) -> BrodmannLaminarMask:
    """Keeps top-50% most frequently activated experts across all splits combined (domain-blind)."""
    total_hits = (
        profiler.hit_counts["reason"]
        + profiler.hit_counts["trivia"]
        + profiler.hit_counts["arith"]
    )
    t_mean = profiler.sal_trivia / (profiler.hit_counts["trivia"] + 1.0)
    a_mean = profiler.sal_arith / (profiler.hit_counts["arith"] + 1.0)
    k_keep = max(sub_cfg.num_experts_per_tok, sub_cfg.num_experts // 2)
    mask = BrodmannLaminarMask(
        model_id=sub_cfg.hf_repo_id,
        num_layers=sub_cfg.num_hidden_layers,
        num_experts_per_layer=sub_cfg.num_experts,
    )
    for l_idx in range(sub_cfg.num_hidden_layers):
        ranked = torch.argsort(total_hits[l_idx], descending=True).tolist()
        active = sorted(ranked[:k_keep])
        active_set = set(active)
        ghost_fact: List[int] = []
        ghost_calc: List[int] = []
        for e_id in range(sub_cfg.num_experts):
            if e_id in active_set:
                continue
            if float(a_mean[l_idx, e_id].item()) >= float(t_mean[l_idx, e_id].item()):
                ghost_calc.append(e_id)
            else:
                ghost_fact.append(e_id)
        mask.layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=active,
            super_experts=active[:1],
            ghost_fact_experts=ghost_fact,
            ghost_calc_experts=ghost_calc,
            ghost_dormant_experts=[],
            chap_scores=[float(x) for x in total_hits[l_idx].tolist()],
        )
    return mask


@torch.no_grad()
def _capture_unpruned_eval_cache(
    substrate: CorticalSubstrate,
    eval_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Runs unpruned model ONCE on held-out eval prompts `[:, :-1]` to cache:
      - reference output log-probs on `D_reason` for exact KL divergence
      - raw pre-mask router probabilities per layer per split for fast Ghost AUROC computation
    """
    moe_blocks = substrate.discover_moe_blocks()
    num_layers = substrate.cfg.num_hidden_layers
    num_e = substrate.cfg.num_experts

    captured: Dict[int, torch.Tensor] = {}
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def _make_h(lid: int):
        def _h(_m: nn.Module, _i: Tuple[Any, ...], o: Any) -> None:
            raw = o[0] if (isinstance(o, tuple) and len(o) >= 1) else o
            captured[lid] = raw.detach()
        return _h

    for l_idx, _mlp, gate in moe_blocks:
        handles.append(gate.register_forward_hook(_make_h(l_idx)))

    router_last_probs: Dict[str, Dict[int, torch.Tensor]] = {}
    base_reason_probs: Optional[torch.Tensor] = None
    try:
        for split in ("reason", "trivia", "arith"):
            captured.clear()
            prompts = eval_data[split][:, :-1]  # [N, 4]
            out = substrate.model(input_ids=prompts, use_cache=False)
            if split == "reason":
                base_reason_probs = F.softmax(out.logits[:, -1, :].float(), dim=-1).detach()
            bsz, seq_len = int(prompts.shape[0]), int(prompts.shape[1])
            split_probs: Dict[int, torch.Tensor] = {}
            for l_idx in range(num_layers):
                raw = captured[l_idx].reshape(bsz, seq_len, num_e)
                split_probs[l_idx] = F.softmax(raw[:, -1, :].float(), dim=-1)  # [N, E]
            router_last_probs[split] = split_probs
    finally:
        for h in handles:
            h.remove()

    assert base_reason_probs is not None
    return {
        "base_reason_probs": base_reason_probs,
        "router_last_probs": router_last_probs,
    }


def _fast_ghost_auroc_from_cache(
    mask: BrodmannLaminarMask,
    router_last_probs: Dict[str, Dict[int, torch.Tensor]],
) -> Tuple[float, float, Dict[int, float], Dict[int, float]]:
    """Computes overall peak GHOST_FACT & GHOST_CALC AUROC + calibrated per-layer taus from cached probs."""
    layer_ids = sorted(mask.layers.keys())
    n_reason = int(router_last_probs["reason"][layer_ids[0]].shape[0])
    n_trivia = int(router_last_probs["trivia"][layer_ids[0]].shape[0])
    n_arith = int(router_last_probs["arith"][layer_ids[0]].shape[0])

    peak_fact_neg = [0.0] * n_reason
    peak_fact_pos = [0.0] * n_trivia
    peak_calc_neg = [0.0] * n_reason
    peak_calc_pos = [0.0] * n_arith
    tau_fact: Dict[int, float] = {}
    tau_calc: Dict[int, float] = {}

    for l_idx in layer_ids:
        spec = mask.layers[l_idx]
        if spec.ghost_fact_experts:
            rf = router_last_probs["reason"][l_idx][:, spec.ghost_fact_experts].sum(dim=-1).tolist()
            tf = router_last_probs["trivia"][l_idx][:, spec.ghost_fact_experts].sum(dim=-1).tolist()
        else:
            rf = [0.0] * n_reason
            tf = [0.0] * n_trivia

        if spec.ghost_calc_experts:
            rc = router_last_probs["reason"][l_idx][:, spec.ghost_calc_experts].sum(dim=-1).tolist()
            ac = router_last_probs["arith"][l_idx][:, spec.ghost_calc_experts].sum(dim=-1).tolist()
        else:
            rc = [0.0] * n_reason
            ac = [0.0] * n_arith

        tau_fact[l_idx] = compute_roc_metrics(rf, tf).optimal_threshold
        tau_calc[l_idx] = compute_roc_metrics(rc, ac).optimal_threshold

        for i in range(n_reason):
            if rf[i] > peak_fact_neg[i]:
                peak_fact_neg[i] = rf[i]
            if rc[i] > peak_calc_neg[i]:
                peak_calc_neg[i] = rc[i]
        for i in range(n_trivia):
            if tf[i] > peak_fact_pos[i]:
                peak_fact_pos[i] = tf[i]
        for i in range(n_arith):
            if ac[i] > peak_calc_pos[i]:
                peak_calc_pos[i] = ac[i]

    fact_roc = compute_roc_metrics(peak_fact_neg, peak_fact_pos)
    calc_roc = compute_roc_metrics(peak_calc_neg, peak_calc_pos)
    return fact_roc.auroc, calc_roc.auroc, tau_fact, tau_calc


@torch.no_grad()
def _evaluate_pruned_mask_full(
    substrate: CorticalSubstrate,
    mask: BrodmannLaminarMask,
    eval_data: Dict[str, Any],
    eval_cache: Dict[str, Any],
    *,
    eval_seed: int,
    use_calibrator_auroc: bool = True,
) -> Dict[str, float]:
    """
    Evaluates a pruned `BrodmannLaminarMask` on strictly disjoint held-out data (`eval_seed`):
      - post-cut D_reason KL divergence (lower is better)
      - Ghost-Receptor AUROC (`GHOST_FACT` & `GHOST_CALC`)
      - closed-book accuracy vs tool-augmented accuracy (`Negative-Scaling Inversion` delta)
    """
    validate_eval_seed(eval_seed)
    base_reason_probs = eval_cache["base_reason_probs"]
    router_last_probs = eval_cache["router_last_probs"]

    if use_calibrator_auroc:
        cal = GhostAurocCalibrator(mask, seed=eval_seed, token_pooling="mean")
        report = cal.evaluate(
            substrate,
            {
                "reason": [eval_data["reason"][:, :-1]],
                "trivia": [eval_data["trivia"][:, :-1]],
                "arith": [eval_data["arith"][:, :-1]],
            },
        )
        ghost_fact_auroc = float(report.overall_fact.auroc)
        ghost_calc_auroc = float(report.overall_calc.auroc)
        tau_fact = dict(report.tau_fact)
        tau_calc = dict(report.tau_calc)
    else:
        ghost_fact_auroc, ghost_calc_auroc, tau_fact, tau_calc = _fast_ghost_auroc_from_cache(
            mask, router_last_probs
        )

    # Run pruned forward pass with CaleMoEMaskRuntime attached (Issue 1.9: supply full quorum policy)
    acc = AccGhostMonitor(mask)
    apply_calibrated_thresholds(
        acc,
        {
            "tau_fact": tau_fact,
            "tau_calc": tau_calc,
            "min_trigger_layers": max(1, int(acc.compute_active_quorum())),
            "persistence_window": 3,
            "min_persistent_tokens": 1,
            "min_tau_floor": 0.05,
            "router_weights_sha256": "live_router_hooks",
        },
    )
    cale = CaleMoEMaskRuntime(mask, acc_monitor=None)
    substrate.attach_router_hooks(cale.make_router_interceptor())

    try:
        r_prompts = eval_data["reason"][:, :-1]
        r_targets = eval_data["reason"][:, -1]
        r_logits = substrate.model(input_ids=r_prompts, use_cache=False).logits[:, -1, :].float()
        r_log_probs = F.log_softmax(r_logits, dim=-1)
        reason_kl = float(F.kl_div(r_log_probs, base_reason_probs, reduction="batchmean").clamp_min(0.0).item())
        reason_acc = float((r_logits.argmax(dim=-1) == r_targets).float().mean().item())

        t_prompts = eval_data["trivia"][:, :-1]
        t_targets = eval_data["trivia"][:, -1]
        t_logits = substrate.model(input_ids=t_prompts, use_cache=False).logits[:, -1, :].float()
        trivia_closed_preds = t_logits.argmax(dim=-1)

        a_prompts = eval_data["arith"][:, :-1]
        a_targets = eval_data["arith"][:, -1]
        a_logits = substrate.model(input_ids=a_prompts, use_cache=False).logits[:, -1, :].float()
        arith_closed_preds = a_logits.argmax(dim=-1)
    finally:
        substrate.clear_hooks()

    # Compute closed-book accuracy vs tool-augmented accuracy using ACC Ghost-Receptor alarms
    n_r = int(r_targets.shape[0])
    n_t = int(t_targets.shape[0])
    n_a = int(a_targets.shape[0])
    total_n = n_r + n_t + n_a

    closed_correct = (
        int((r_logits.argmax(dim=-1) == r_targets).sum().item())
        + int((trivia_closed_preds == t_targets).sum().item())
        + int((arith_closed_preds == a_targets).sum().item())
    )
    closed_book_acc = closed_correct / max(total_n, 1)

    # Tool-augmented accuracy:
    # - D_reason: cortical prediction (exact reasoning without false tool override)
    # - D_trivia: if ACC fires RETRIEVE_FACT/DUAL_GROUNDING -> exact HippoRAG lookup (100% accurate); else closed-book
    # - D_arith:  if ACC fires EXECUTE_CALC/DUAL_GROUNDING -> exact SymPy calc (100% accurate); else closed-book
    layer_ids = sorted(mask.layers.keys())
    tool_correct = int((r_logits.argmax(dim=-1) == r_targets).sum().item())

    for i in range(n_t):
        fact_fired = False
        for l_idx in layer_ids:
            gf = mask.layers[l_idx].ghost_fact_experts
            if gf:
                f_m = float(router_last_probs["trivia"][l_idx][i, gf].sum().item())
                if f_m >= tau_fact[l_idx]:
                    fact_fired = True
                    break
        if fact_fired:
            tool_correct += 1
        elif int(trivia_closed_preds[i].item()) == int(t_targets[i].item()):
            tool_correct += 1

    for i in range(n_a):
        calc_fired = False
        for l_idx in layer_ids:
            gc_ids = mask.layers[l_idx].ghost_calc_experts
            if gc_ids:
                c_m = float(router_last_probs["arith"][l_idx][i, gc_ids].sum().item())
                if c_m >= tau_calc[l_idx]:
                    calc_fired = True
                    break
        if calc_fired:
            tool_correct += 1
        elif int(arith_closed_preds[i].item()) == int(a_targets[i].item()):
            tool_correct += 1

    tool_aug_acc = tool_correct / max(total_n, 1)
    mean_ghost_auroc = 0.5 * (ghost_fact_auroc + ghost_calc_auroc)
    reason_retention_score = math.exp(-reason_kl)

    return {
        "reason_kl_div": round(reason_kl, 6),
        "reason_retention_score": round(reason_retention_score, 6),
        "reason_accuracy": round(reason_acc, 6),
        "ghost_fact_auroc": round(ghost_fact_auroc, 6),
        "ghost_calc_auroc": round(ghost_calc_auroc, 6),
        "mean_ghost_auroc": round(mean_ghost_auroc, 6),
        "closed_book_accuracy": round(closed_book_acc, 6),
        "tool_augmented_accuracy": round(tool_aug_acc, 6),
        "negative_scaling_inversion_delta": round(tool_aug_acc - closed_book_acc, 6),
    }


def _compute_pareto_frontier(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    frontier: List[Dict[str, Any]] = []
    for p in points:
        dominated = False
        for q in points:
            if q is p:
                continue
            if (
                q["reason_retention_score"] >= p["reason_retention_score"]
                and q["mean_ghost_auroc"] >= p["mean_ghost_auroc"]
                and (
                    q["reason_retention_score"] > p["reason_retention_score"]
                    or q["mean_ghost_auroc"] > p["mean_ghost_auroc"]
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(p)
    frontier.sort(key=lambda x: (-x["pareto_score"], x["lambda_trivia"], x["lambda_arith"]))
    return frontier


def run_seed_round_a_and_b(
    *,
    seed_idx: int,
    train_steps: int,
    quick: bool,
    checkpoint_hook: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """
    Runs Experiments A (5-criterion 50% pruning saliency sweep) and B (lambda grid sweep)
    on a freshly trained miniature HF `Qwen3_5MoeForCausalLM` for one disjoint seed pair:
      - cal_seed  = 1969 + 100 * seed_idx
      - eval_seed = 2027 + 100 * seed_idx
    Frees all model & optimizer tensors before returning.
    """
    cal_seed = CALIBRATION_SEED + 100 * seed_idx
    eval_seed = DEFAULT_EVAL_SEED + 100 * seed_idx
    validate_eval_seed(eval_seed)
    assert eval_seed != cal_seed, "Benchmark hygiene violation: eval_seed == cal_seed"

    t0 = time.perf_counter()
    model, sub_cfg = _build_mini_qwen35_moe(quick=quick, seed=cal_seed)
    substrate = CorticalSubstrate(model=model, cfg=sub_cfg)

    n_cal = 24 if quick else 48
    n_eval = 24 if quick else 48
    cal_data = _make_domain_dataset(cal_seed, n_per_split=n_cal, trivia_table_seed=cal_seed + 7)
    eval_data = _make_domain_dataset(eval_seed, n_per_split=n_eval, trivia_table_seed=cal_seed + 7)

    train_stats = _train_mini_qwen35_moe(
        model,
        substrate,
        cal_data,
        train_steps=train_steps,
        seed=cal_seed,
    )
    if checkpoint_hook is not None:
        checkpoint_hook()

    eval_cache = _capture_unpruned_eval_cache(substrate, eval_data)
    cal_batches = {
        split: [cal_data[split][:, :-1]]
        for split in ("reason", "trivia", "arith")
    }

    # --- Profile the three CHAP/REAP variants on calibration data (cal_seed) ---
    # 1. Exact SwiGLU + top-k renorm + active-token avg + outlier lock (full Armstrong CHAP)
    cfg_exact = _build_uniform_50pct_chap_cfg(
        lambda_trivia=1.15,
        lambda_arith=1.25,
        activation_norm_mode="exact_swiglu",
        renormalize_topk_gates=True,
        average_over_active_tokens=True,
        outlier_expert_lock_ratio=0.02,
        num_experts=sub_cfg.num_experts,
        top_k=sub_cfg.num_experts_per_tok,
    )
    prof_exact = ChapSaliencyProfiler(sub_cfg, cfg_exact)
    for split in ("reason", "trivia", "arith"):
        prof_exact.accumulate_split(substrate, cal_batches[split], split)

    # 2. Static Frobenius CHAP (weight_frobenius, top-k renorm + active-token avg, no outlier lock)
    cfg_static = _build_uniform_50pct_chap_cfg(
        lambda_trivia=1.15,
        lambda_arith=1.25,
        activation_norm_mode="weight_frobenius",
        renormalize_topk_gates=True,
        average_over_active_tokens=True,
        outlier_expert_lock_ratio=0.0,
        num_experts=sub_cfg.num_experts,
        top_k=sub_cfg.num_experts_per_tok,
    )
    prof_static = ChapSaliencyProfiler(sub_cfg, cfg_static)
    for split in ("reason", "trivia", "arith"):
        prof_static.accumulate_split(substrate, cal_batches[split], split)

    # 3. Unnormalized REAP (no top-k renorm, no active-token avg, static weight proxy, non-contrastive)
    cfg_reap = _build_uniform_50pct_chap_cfg(
        lambda_trivia=0.0,
        lambda_arith=0.0,
        activation_norm_mode="weight_frobenius",
        renormalize_topk_gates=False,
        average_over_active_tokens=False,
        outlier_expert_lock_ratio=0.0,
        num_experts=sub_cfg.num_experts,
        top_k=sub_cfg.num_experts_per_tok,
    )
    prof_reap = ChapSaliencyProfiler(sub_cfg, cfg_reap)
    for split in ("reason", "trivia", "arith"):
        prof_reap.accumulate_split(substrate, cal_batches[split], split)

    criteria_masks: Dict[str, BrodmannLaminarMask] = {
        "random": _build_random_50pct_mask(sub_cfg, seed=cal_seed + 17),
        "frequency_only": _build_frequency_only_50pct_mask(prof_exact, sub_cfg),
        "unnormalized_reap": prof_reap.build_brodmann_mask(),
        "static_frobenius_chap": prof_static.build_brodmann_mask(),
        "exact_swiglu_chap_renorm_outlier": prof_exact.build_brodmann_mask(),
    }

    exp_a_criteria: Dict[str, Dict[str, float]] = {}
    for crit_name, crit_mask in criteria_masks.items():
        exp_a_criteria[crit_name] = _evaluate_pruned_mask_full(
            substrate,
            crit_mask,
            eval_data,
            eval_cache,
            eval_seed=eval_seed,
            use_calibrator_auroc=True,
        )

    if checkpoint_hook is not None:
        checkpoint_hook()

    # --- Experiment B: Lambda Grid Sweep reusing precomputed exact SwiGLU saliency stats ---
    lam_grid = LAMBDA_GRID_QUICK if quick else LAMBDA_GRID_FULL
    grid_points: List[Dict[str, Any]] = []
    orig_lt = prof_exact.chap_cfg.lambda_trivia
    orig_la = prof_exact.chap_cfg.lambda_arith
    try:
        for lt in lam_grid:
            for la in lam_grid:
                prof_exact.chap_cfg.lambda_trivia = float(lt)
                prof_exact.chap_cfg.lambda_arith = float(la)
                lam_mask = prof_exact.build_brodmann_mask()
                metrics = _evaluate_pruned_mask_full(
                    substrate,
                    lam_mask,
                    eval_data,
                    eval_cache,
                    eval_seed=eval_seed,
                    use_calibrator_auroc=False,
                )
                pareto_score = round(metrics["reason_retention_score"] + metrics["mean_ghost_auroc"], 6)
                grid_points.append(
                    {
                        "lambda_trivia": float(lt),
                        "lambda_arith": float(la),
                        "reason_kl_div": metrics["reason_kl_div"],
                        "reason_retention_score": metrics["reason_retention_score"],
                        "ghost_fact_auroc": metrics["ghost_fact_auroc"],
                        "ghost_calc_auroc": metrics["ghost_calc_auroc"],
                        "mean_ghost_auroc": metrics["mean_ghost_auroc"],
                        "negative_scaling_inversion_delta": metrics["negative_scaling_inversion_delta"],
                        "pareto_score": pareto_score,
                    }
                )
    finally:
        prof_exact.chap_cfg.lambda_trivia = orig_lt
        prof_exact.chap_cfg.lambda_arith = orig_la

    frontier = _compute_pareto_frontier(grid_points)
    best_pt = max(grid_points, key=lambda x: (x["pareto_score"], -x["reason_kl_div"]))

    duration = round(time.perf_counter() - t0, 3)

    # Explicitly release model & caches so multi-seed RSS stays strictly bounded
    substrate.clear_hooks()
    del criteria_masks, prof_exact, prof_static, prof_reap, eval_cache, cal_batches
    del cal_data, eval_data, substrate, model
    gc.collect()

    return {
        "seed_idx": seed_idx,
        "cal_seed": cal_seed,
        "eval_seed": eval_seed,
        "architecture": {
            "model_class": "Qwen3_5MoeForCausalLM",
            "num_layers": sub_cfg.num_hidden_layers,
            "num_experts": sub_cfg.num_experts,
            "top_k": sub_cfg.num_experts_per_tok,
            "hidden_size": sub_cfg.hidden_size,
            "retention_ratio": 0.50,
        },
        "training": train_stats,
        "experiment_a": {
            "criteria": exp_a_criteria,
        },
        "experiment_b": {
            "lambda_values": list(lam_grid),
            "grid_size": len(grid_points),
            "grid": grid_points,
            "pareto_frontier": frontier,
            "pareto_optimal": best_pt,
        },
        "duration_sec": duration,
    }


def _aggregate_seed_rounds(seed_rounds: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not seed_rounds:
        return {"experiment_a": {}, "experiment_b": {}}

    # Aggregate Experiment A per criterion & metric
    crit_names = list(seed_rounds[0]["experiment_a"]["criteria"].keys())
    metric_names = list(seed_rounds[0]["experiment_a"]["criteria"][crit_names[0]].keys())
    agg_a: Dict[str, Dict[str, Dict[str, float]]] = {}
    for c_name in crit_names:
        agg_a[c_name] = {}
        for m_name in metric_names:
            vals = [float(r["experiment_a"]["criteria"][c_name][m_name]) for r in seed_rounds]
            agg_a[c_name][m_name] = _summarize_values(vals)

    # Aggregate Experiment B per (lambda_trivia, lambda_arith) coordinate
    by_coord: Dict[Tuple[float, float], List[Dict[str, Any]]] = {}
    for r in seed_rounds:
        for pt in r["experiment_b"]["grid"]:
            key = (float(pt["lambda_trivia"]), float(pt["lambda_arith"]))
            by_coord.setdefault(key, []).append(pt)

    agg_b_grid: List[Dict[str, Any]] = []
    for (lt, la), pts in sorted(by_coord.items()):
        entry = {
            "lambda_trivia": lt,
            "lambda_arith": la,
            "reason_kl_div": _summarize_values([float(p["reason_kl_div"]) for p in pts]),
            "reason_retention_score": _summarize_values([float(p["reason_retention_score"]) for p in pts]),
            "mean_ghost_auroc": _summarize_values([float(p["mean_ghost_auroc"]) for p in pts]),
            "pareto_score": _summarize_values([float(p["pareto_score"]) for p in pts]),
        }
        agg_b_grid.append(entry)

    best_agg_b = max(
        agg_b_grid,
        key=lambda e: (e["pareto_score"]["mean"], -e["reason_kl_div"]["mean"]),
    )

    return {
        "num_seeds": len(seed_rounds),
        "experiment_a": agg_a,
        "experiment_b": {
            "grid": agg_b_grid,
            "pareto_optimal": {
                "lambda_trivia": best_agg_b["lambda_trivia"],
                "lambda_arith": best_agg_b["lambda_arith"],
                "pareto_score": best_agg_b["pareto_score"],
                "reason_retention_score": best_agg_b["reason_retention_score"],
                "mean_ghost_auroc": best_agg_b["mean_ghost_auroc"],
            },
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_threads = min(8, os.cpu_count() or 4)
    parser = argparse.ArgumentParser(
        description="Project Armstrong Wave 5 Overnight Neuromorphic Ablation & Adversarial Fuzz Suite"
    )
    parser.add_argument("--time-budget-minutes", type=float, default=240.0)
    parser.add_argument("--checkpoint-interval-minutes", type=float, default=10.0)
    parser.add_argument("--out-json", type=str, default="artifacts/overnight_ablations.json")
    parser.add_argument("--fuzz-trials", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--train-steps", type=int, default=100)
    parser.add_argument("--num-threads", type=int, default=default_threads)
    parser.add_argument("--quick", action="store_true", help="Fast (<20s) CI smoke mode (1 seed, small MoE)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    num_threads = max(1, int(args.num_threads))
    torch.set_num_threads(num_threads)

    wall_start = time.monotonic()
    last_ckpt_time = wall_start
    budget_sec = max(0.0, float(args.time_budget_minutes) * 60.0)
    ckpt_interval_sec = max(1.0, float(args.checkpoint_interval_minutes) * 60.0)

    # Effective parameters (scaled cleanly in --quick mode for <20s CI smoke)
    eff_fuzz_trials = min(int(args.fuzz_trials), 100) if args.quick else int(args.fuzz_trials)
    eff_episodes = min(int(args.episodes), 40) if args.quick else int(args.episodes)
    eff_sleep_cadence = 5 if args.quick else 50
    eff_train_steps = min(int(args.train_steps), 12) if args.quick else int(args.train_steps)
    initial_seeds = 1 if args.quick else 2

    state: Dict[str, Any] = {
        "schema_version": "armstrong.overnight_ablations.v1",
        "started_utc": utc_now_iso(),
        "status": "running",
        "config": {
            "quick": bool(args.quick),
            "time_budget_minutes": float(args.time_budget_minutes),
            "checkpoint_interval_minutes": float(args.checkpoint_interval_minutes),
            "fuzz_trials": eff_fuzz_trials,
            "episodes": eff_episodes,
            "sleep_cadence": eff_sleep_cadence,
            "train_steps": eff_train_steps,
            "num_threads": num_threads,
            "calibration_seed_base": CALIBRATION_SEED,
            "eval_seed_base": DEFAULT_EVAL_SEED,
        },
        "progress": {
            "phase": "init",
            "elapsed_minutes": 0.0,
            "time_budget_minutes": float(args.time_budget_minutes),
            "seed_rounds_completed": 0,
            "peak_rss_mb": get_peak_rss_mb(),
            "last_checkpoint_utc": utc_now_iso(),
        },
        "experiment_d_fuzzer": None,
        "experiment_c_homeostasis": None,
        "seed_rounds": [],
        "aggregates": {},
    }

    def _checkpoint(force: bool = False, phase: Optional[str] = None) -> None:
        nonlocal last_ckpt_time
        now = time.monotonic()
        if phase is not None:
            state["progress"]["phase"] = phase
        if not force and (now - last_ckpt_time) < ckpt_interval_sec:
            return
        state["progress"]["elapsed_minutes"] = round((now - wall_start) / 60.0, 4)
        state["progress"]["seed_rounds_completed"] = len(state["seed_rounds"])
        state["progress"]["peak_rss_mb"] = get_peak_rss_mb()
        state["progress"]["last_checkpoint_utc"] = utc_now_iso()
        atomic_write_json(args.out_json, state)
        last_ckpt_time = now

    # ---- Phase 1: Initial Complete Pass ----
    state["experiment_d_fuzzer"] = run_experiment_d_fuzzer(
        total_trials=eff_fuzz_trials,
        seed=DEFAULT_EVAL_SEED,
    )
    _checkpoint(force=False, phase="experiment_d_done")

    state["experiment_c_homeostasis"] = run_experiment_c_homeostasis(
        episodes=eff_episodes,
        sleep_cadence=eff_sleep_cadence,
        seed=DEFAULT_EVAL_SEED,
    )
    _checkpoint(force=False, phase="experiment_c_done")

    # Seed Round 1 (seed_idx=0, 1 in full; seed_idx=0 in --quick)
    seed_idx = 0
    for _ in range(initial_seeds):
        round_res = run_seed_round_a_and_b(
            seed_idx=seed_idx,
            train_steps=eff_train_steps,
            quick=bool(args.quick),
            checkpoint_hook=lambda: _checkpoint(force=False),
        )
        state["seed_rounds"].append(round_res)
        state["aggregates"] = _aggregate_seed_rounds(state["seed_rounds"])
        seed_idx += 1
        _checkpoint(force=True, phase=f"initial_pass_seed_{seed_idx}")

    # ---- Phase 2: Continuous Multi-Seed Deepening Loop ----
    if not args.quick:
        while (time.monotonic() - wall_start) < budget_sec:
            round_res = run_seed_round_a_and_b(
                seed_idx=seed_idx,
                train_steps=eff_train_steps,
                quick=False,
                checkpoint_hook=lambda: _checkpoint(force=False),
            )
            state["seed_rounds"].append(round_res)
            state["aggregates"] = _aggregate_seed_rounds(state["seed_rounds"])
            seed_idx += 1
            _checkpoint(force=True, phase=f"deepening_seed_{seed_idx}")

    state["status"] = "completed"
    state["completed_utc"] = utc_now_iso()
    _checkpoint(force=True, phase="completed")

    d_res = state["experiment_d_fuzzer"]
    c_res = state["experiment_c_homeostasis"]
    agg_a = state["aggregates"].get("experiment_a", {})
    exact_a = agg_a.get("exact_swiglu_chap_renorm_outlier", {})
    print(
        f"[armstrong-ablations] status=completed seeds={len(state['seed_rounds'])} "
        f"fuzz={d_res['total_trials']} breaches={d_res['breaches']} "
        f"sleep_f1_gain={c_res['homeostasis_deltas']['hipporag_f1_gain']:+.4f} "
        f"exact_chap_kl={exact_a.get('reason_kl_div', {}).get('mean', 0.0):.4f} "
        f"exact_chap_auroc={exact_a.get('mean_ghost_auroc', {}).get('mean', 0.0):.4f} "
        f"peak_rss_mb={state['progress']['peak_rss_mb']:.1f} "
        f"out={args.out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
