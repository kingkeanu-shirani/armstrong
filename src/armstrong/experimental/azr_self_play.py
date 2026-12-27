from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.training.tree_grpo_loss import (
    TreeBranchSample,
    TreeGrpoLoss,
    build_token_advantage_tensor,
    compute_gigpo_advantages,
    configure_qwen35_moe_checkpointing,
)

__all__ = [
    "AzrTaskType",
    "AzrRole",
    "AzrTask",
    "AzrRollout",
    "TrrPlusResult",
    "AzrStepReport",
    "audit_azr_program_ast",
    "format_brain_v1_episode",
    "encode_brain_v1_with_obs_mask",
    "AbsoluteZeroSelfPlayEngine",
]

_AZR_MAX_SOURCE_CHARS = 8_192
_AZR_MAX_AST_DEPTH = 32
_AZR_MAX_AST_NODES = 512
_AZR_MAX_POW_EXP = 32
_AZR_RESULT_SENTINEL = "__ARMSTRONG_AZR_JSON__:"

_AZR_ALLOWED_AST_TYPES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.If,
    ast.For,
    ast.IfExp,
    ast.Expr,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.Subscript,
    ast.Slice,
    ast.Load,
    ast.Store,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Div,
    ast.Mod,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.LShift,
    ast.RShift,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)

_AZR_ALLOWED_BUILTINS = frozenset({
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "divmod",
    "enumerate",
    "int",
    "len",
    "list",
    "max",
    "min",
    "range",
    "reversed",
    "round",
    "set",
    "sorted",
    "sum",
    "tuple",
    "zip",
})

_AZR_FORBIDDEN_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "type",
    "object",
    "super",
    "input",
    "breakpoint",
    "memoryview",
    "classmethod",
    "staticmethod",
    "property",
})

_OBS_BLOCK_RE = re.compile(
    r"<obs(?:\s+tool=(?:'[^']*'|\"[^\"]*\")|\s+[^>]*)?>.*?</obs>",
    re.DOTALL,
)


class AzrTaskType(str, Enum):
    DEDUCTION = "deduction"
    ABDUCTION = "abduction"
    INDUCTION = "induction"


class AzrRole(str, Enum):
    PROPOSER = "proposer"
    SOLVER = "solver"


@dataclass
class AzrTask:
    task_id: str
    task_type: AzrTaskType
    program_source: str
    fn_name: str
    inputs: Tuple[Any, ...] = ()
    expected_output: Any = None
    examples: List[Tuple[Tuple[Any, ...], Any]] = field(default_factory=list)
    heldout_cases: List[Tuple[Tuple[Any, ...], Any]] = field(default_factory=list)
    ast_signature: Tuple[str, ...] = ()
    solve_rate: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AzrRollout:
    rollout_id: str
    task_id: str
    task_type: AzrTaskType
    role: AzrRole
    reward: float
    brain_v1_text: str
    verified: bool
    step_nodes: List[str] = field(default_factory=lambda: ["thought", "act", "verify", "answer"])
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrrPlusResult:
    advantages: List[float]
    group_stats: Dict[Tuple[AzrTaskType, AzrRole], Dict[str, float]]


@dataclass
class AzrStepReport:
    loss: float
    metrics: Dict[str, float]
    proposer_rewards: Dict[str, float]
    trr_stats: Dict[str, Dict[str, float]]
    buffer_sizes: Dict[str, int]
    checkpoint_audit: Dict[str, Any]
    obs_tokens_masked: int
    grad_norm: float
    params_updated: bool


def audit_azr_program_ast(source_code: str) -> Tuple[bool, str, Optional[str]]:
    """
    Strict AST allowlist firewall for Absolute-Zero-Reasoner programs.
    Closes all 3 AZR sandbox gaps (no raw `exec()`, no host `eval()`, no import-only blocklist).
    Returns `(is_valid, reason, entry_fn_name)`.
    """
    if not isinstance(source_code, str) or not source_code.strip():
        return False, "empty or non-string program source", None
    if "\x00" in source_code:
        return False, "null byte forbidden in program source", None
    if len(source_code) > _AZR_MAX_SOURCE_CHARS:
        return False, f"program source exceeds max chars ({_AZR_MAX_SOURCE_CHARS})", None

    try:
        tree = ast.parse(source_code)
    except (SyntaxError, ValueError, RecursionError, MemoryError, TypeError) as exc:
        return False, f"syntax error ({exc})", None

    if not tree.body or not all(isinstance(stmt, ast.FunctionDef) for stmt in tree.body):
        return False, "program must contain only top-level function definitions", None

    defined_fns: Set[str] = set()
    for stmt in tree.body:
        assert isinstance(stmt, ast.FunctionDef)
        if stmt.name.startswith("_") or stmt.name in _AZR_FORBIDDEN_NAMES:
            return False, f"forbidden function name `{stmt.name}`", None
        if stmt.decorator_list:
            return False, "decorators are forbidden", None
        if stmt.args.vararg is not None or stmt.args.kwarg is not None:
            return False, "varargs/kwargs are forbidden", None
        for a in list(stmt.args.posonlyargs) + list(stmt.args.args) + list(stmt.args.kwonlyargs):
            if a.arg.startswith("_") or a.arg in _AZR_FORBIDDEN_NAMES:
                return False, f"forbidden parameter name `{a.arg}`", None
        defined_fns.add(stmt.name)

    allowed_calls = _AZR_ALLOWED_BUILTINS | defined_fns
    node_count = 0
    stack: List[Tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        node_count += 1
        if depth > _AZR_MAX_AST_DEPTH or node_count > _AZR_MAX_AST_NODES:
            return False, "program AST exceeds depth or node count limit", None
        if not isinstance(node, _AZR_ALLOWED_AST_TYPES):
            return False, f"forbidden AST construct `{type(node).__name__}`", None
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id in _AZR_FORBIDDEN_NAMES:
                return False, f"forbidden identifier `{node.id}`", None
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, bool, str, type(None))):
                return False, f"forbidden literal type `{type(node.value).__name__}`", None
            if isinstance(node.value, int) and abs(node.value) > 10**12:
                return False, "integer literal exceeds safe magnitude", None
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in allowed_calls:
                return False, "only allowlisted pure builtins or local functions may be called", None
            if node.keywords:
                return False, "keyword arguments are not permitted in AZR calls", None
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exp_val: Optional[int] = None
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                exp_val = int(node.right.value)
            if exp_val is None or exp_val < 0 or exp_val > _AZR_MAX_POW_EXP:
                return False, f"exponent must be a non-negative int constant <= {_AZR_MAX_POW_EXP}", None

        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))

    entry_fn = tree.body[-1].name
    return True, "ok", entry_fn


def _extract_ast_signature(source_code: str) -> Tuple[str, ...]:
    """Canonical structural AST bigram signature for `d_AST(p, buffer)` novelty."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return ()
    tokens: List[str] = []
    for node in ast.walk(tree):
        n_name = type(node).__name__
        if isinstance(node, ast.BinOp):
            tokens.append(f"BinOp:{type(node.op).__name__}")
        elif isinstance(node, ast.UnaryOp):
            tokens.append(f"UnaryOp:{type(node.op).__name__}")
        elif isinstance(node, ast.Compare):
            ops = ",".join(type(o).__name__ for o in node.ops)
            tokens.append(f"Compare:{ops}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            tokens.append(f"Call:{node.func.id}")
        else:
            tokens.append(n_name)
    return tuple(sorted(set(tokens)))


def format_brain_v1_episode(
    *,
    thought: str,
    tool_name: str,
    action_payload: str,
    observation: str,
    verified: bool,
    verify_detail: str,
    answer: str,
) -> str:
    """Formats an AZR trajectory in `brain_v1` cognitive grammar."""
    status = "PASS" if verified else "FAIL"
    return (
        f"<thought>{thought}</thought>"
        f"<act tool=\"{tool_name}\">{action_payload}</act>"
        f"<obs tool=\"{tool_name}\">{observation}</obs>"
        f"<verify status=\"{status}\">{verify_detail}</verify>"
        f"<answer>{answer}</answer>"
    )


def encode_brain_v1_with_obs_mask(
    text: str,
    vocab_size: int,
    *,
    max_len: Optional[int] = None,
) -> Tuple[List[int], List[int], List[Tuple[int, int]]]:
    """
    Deterministically encodes a `brain_v1` trajectory into token IDs in `[1, vocab_size - 1]`
    and an aligned `obs_token_mask` where every token inside `<obs ...>...</obs>` is strictly `0`
    (guaranteeing exact `0.0` policy & KL loss gradients on environment observations).
    """
    if vocab_size < 16:
        raise ValueError(f"vocab_size must be >= 16, got {vocab_size}.")
    obs_spans = [(m.start(), m.end()) for m in _OBS_BLOCK_RE.finditer(text)]
    obs_char_flags = [False] * len(text)
    for start, end in obs_spans:
        for idx in range(start, min(end, len(text))):
            obs_char_flags[idx] = True

    token_ids: List[int] = []
    obs_mask: List[int] = []
    usable_vocab = vocab_size - 1
    for idx, ch in enumerate(text):
        tok_id = (ord(ch) % usable_vocab) + 1
        token_ids.append(tok_id)
        obs_mask.append(0 if obs_char_flags[idx] else 1)
        if max_len is not None and len(token_ids) >= max_len:
            break

    return token_ids, obs_mask, obs_spans


class AbsoluteZeroSelfPlayEngine:
    """
    Zero-Data Proposer-Solver Self-Play Co-Evolution Engine (Absolute-Zero-Reasoner)
    over Deduction (`B_ded`), Abduction (`B_abd`), and Induction (`B_ind`) task buffers.

    Hardened against all 3 AZR sandbox vulnerabilities:
      1. Strict AST allowlist before execution,
      2. Process-isolated `python_sandbox` via `McpHotToolRegistry` (zero `exec()`),
      3. Structured JSON deserialization of sandbox outputs (zero host `eval()`).
    """

    def __init__(
        self,
        registry: Optional[McpHotToolRegistry] = None,
        *,
        seed: int = 1969,
        beta_inv: float = 1.0,
        beta_nov: float = 0.25,
        clip_eps: float = 0.2,
        kl_beta: float = 0.04,
        max_buffer_per_type: int = 128,
    ) -> None:
        self.registry = registry if registry is not None else McpHotToolRegistry(sandbox_timeout_sec=2.0)
        self._rng = random.Random(int(seed))
        self.beta_inv = float(beta_inv)
        self.beta_nov = float(beta_nov)
        self.max_buffer_per_type = int(max_buffer_per_type)
        self.loss_fn = TreeGrpoLoss(clip_eps=clip_eps, kl_beta=kl_beta)

        # Three separate zero-data co-evolution task buffers
        self.B_ded: List[AzrTask] = []
        self.B_abd: List[AzrTask] = []
        self.B_ind: List[AzrTask] = []
        self._seed_zero_data_buffers()

    @property
    def buffers(self) -> Dict[AzrTaskType, List[AzrTask]]:
        return {
            AzrTaskType.DEDUCTION: self.B_ded,
            AzrTaskType.ABDUCTION: self.B_abd,
            AzrTaskType.INDUCTION: self.B_ind,
        }

    def _seed_zero_data_buffers(self) -> None:
        """Initializes all three buffers from zero external data using pure identity bootstrap."""
        identity_src = "def f(x):\n    return x\n"
        sig = _extract_ast_signature(identity_src)
        self.B_ded.append(
            AzrTask(
                task_id="seed_ded_0",
                task_type=AzrTaskType.DEDUCTION,
                program_source=identity_src,
                fn_name="f",
                inputs=(3,),
                expected_output=3,
                ast_signature=sig,
            )
        )
        self.B_abd.append(
            AzrTask(
                task_id="seed_abd_0",
                task_type=AzrTaskType.ABDUCTION,
                program_source=identity_src,
                fn_name="f",
                inputs=(5,),
                expected_output=5,
                ast_signature=sig,
            )
        )
        self.B_ind.append(
            AzrTask(
                task_id="seed_ind_0",
                task_type=AzrTaskType.INDUCTION,
                program_source=identity_src,
                fn_name="f",
                examples=[((1,), 1), ((4,), 4), ((-2,), -2)],
                heldout_cases=[((7,), 7), ((0,), 0)],
                ast_signature=sig,
            )
        )

    def execute_in_hardened_sandbox(
        self,
        program_source: str,
        call_inputs: Sequence[Tuple[Any, ...]],
    ) -> Tuple[bool, List[Any], str]:
        """
        Audits `program_source` via strict AST allowlist, executes it inside
        `McpHotToolRegistry`'s process-isolated `python_sandbox`, and parses JSON output
        without ever invoking `exec()` or host `eval()`.
        """
        ok_ast, reason, fn_name = audit_azr_program_ast(program_source)
        if not ok_ast or fn_name is None:
            return False, [], f"AST_REJECTED: {reason}"

        try:
            serialized_cases = json.dumps([list(args) for args in call_inputs])
        except (TypeError, ValueError) as exc:
            return False, [], f"INVALID_INPUTS: {exc}"

        harness = (
            "import json\n"
            f"{program_source}\n\n"
            f"_cases = json.loads({serialized_cases!r})\n"
            "_results = []\n"
            "for _args in _cases:\n"
            f"    _results.append({fn_name}(*_args))\n"
            f"print({_AZR_RESULT_SENTINEL!r} + json.dumps(_results))\n"
        )
        raw_out = str(self.registry.call("python_sandbox", code=harness))
        if raw_out.startswith("SANDBOX_ERROR") or raw_out.startswith("SANDBOX_TIMEOUT"):
            return False, [], raw_out

        payload_line: Optional[str] = None
        for line in reversed(raw_out.splitlines()):
            if line.startswith(_AZR_RESULT_SENTINEL):
                payload_line = line[len(_AZR_RESULT_SENTINEL) :]
                break
        if payload_line is None:
            return False, [], f"SANDBOX_NO_STRUCTURED_OUTPUT: {raw_out[:200]}"
        try:
            outputs = json.loads(payload_line)
        except json.JSONDecodeError as exc:
            return False, [], f"SANDBOX_JSON_PARSE_ERROR: {exc}"
        if not isinstance(outputs, list) or len(outputs) != len(call_inputs):
            return False, [], "SANDBOX_OUTPUT_COUNT_MISMATCH"
        return True, outputs, raw_out

    @staticmethod
    def compute_ast_novelty(program_source: str, buffer: Sequence[AzrTask]) -> float:
        """
        Computes normalized AST novelty distance `d_AST(p, buffer) in [0, 1]`.
        Returns 1.0 when `buffer` is empty; 0.0 when an identical AST signature exists.
        """
        sig = set(_extract_ast_signature(program_source))
        if not sig:
            return 0.0
        if not buffer:
            return 1.0
        max_sim = 0.0
        for task in buffer:
            other = set(task.ast_signature) if task.ast_signature else set(_extract_ast_signature(task.program_source))
            if not other:
                continue
            inter = len(sig & other)
            union = len(sig | other)
            sim = inter / float(union) if union > 0 else 0.0
            if sim > max_sim:
                max_sim = sim
        return max(0.0, min(1.0, 1.0 - max_sim))

    def compute_proposer_reward(
        self,
        r_bar: float,
        *,
        invalid: bool = False,
        ast_novelty: float = 0.0,
        beta_inv: Optional[float] = None,
        beta_nov: Optional[float] = None,
    ) -> float:
        """
        Frontier Learnability Proposer Reward:
            R_prop = 4 * r_bar * (1 - r_bar) - beta_inv * I[invalid] + beta_nov * d_AST(p, buffer)
        Peaks strictly at `r_bar = 0.5` (maximum epistemic frontier learnability).
        """
        b_inv = self.beta_inv if beta_inv is None else float(beta_inv)
        b_nov = self.beta_nov if beta_nov is None else float(beta_nov)
        if invalid:
            return -b_inv
        r_clamped = max(0.0, min(1.0, float(r_bar)))
        nov_clamped = max(0.0, min(1.0, float(ast_novelty)))
        learnability = 4.0 * r_clamped * (1.0 - r_clamped)
        return learnability + b_nov * nov_clamped

    @staticmethod
    def compute_trr_plus_advantages(
        rollouts: Sequence[AzrRollout],
        *,
        eps: float = 1e-6,
    ) -> TrrPlusResult:
        """
        Task-Relative REINFORCE++ (`TRR++`) advantage whitening:
            A_norm = (A - mu_{task,role}) / (std_{task,role} + eps)
        Normalized strictly per `(task_type, role)` sub-batch BEFORE concatenation.
        """
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        n = len(rollouts)
        if n == 0:
            return TrrPlusResult(advantages=[], group_stats={})

        groups: Dict[Tuple[AzrTaskType, AzrRole], List[int]] = defaultdict(list)
        for idx, r in enumerate(rollouts):
            groups[(r.task_type, r.role)].append(idx)

        advantages: List[float] = [0.0] * n
        group_stats: Dict[Tuple[AzrTaskType, AzrRole], Dict[str, float]] = {}

        for key, indices in groups.items():
            vals = [float(rollouts[i].reward) for i in indices]
            cnt = len(vals)
            mean = sum(vals) / float(cnt)
            var = sum((v - mean) ** 2 for v in vals) / float(cnt)
            std = math.sqrt(max(var, 0.0))
            group_stats[key] = {"mean": mean, "std": std, "count": float(cnt)}
            if cnt <= 1 or std <= 1e-12:
                for i in indices:
                    advantages[i] = 0.0
            else:
                denom = std + eps
                for i, v in zip(indices, vals):
                    advantages[i] = (v - mean) / denom

        return TrrPlusResult(advantages=advantages, group_stats=group_stats)

    def propose_and_validate_task(
        self,
        task_type: AzrTaskType,
        program_source: str,
        *,
        inputs: Optional[Tuple[Any, ...]] = None,
        example_inputs: Optional[Sequence[Tuple[Any, ...]]] = None,
        heldout_inputs: Optional[Sequence[Tuple[Any, ...]]] = None,
        add_to_buffer: bool = True,
    ) -> Tuple[Optional[AzrTask], str]:
        """
        Validates a proposer-generated program via AST allowlist + deterministic double-execution
        inside `python_sandbox`, and optionally registers it in `B_ded`, `B_abd`, or `B_ind`.
        """
        ok_ast, reason, fn_name = audit_azr_program_ast(program_source)
        if not ok_ast or fn_name is None:
            return None, f"INVALID_AST: {reason}"

        if task_type == AzrTaskType.INDUCTION:
            ex_in = list(example_inputs) if example_inputs is not None else [(1,), (2,), (3,), (-1,)]
            ho_in = list(heldout_inputs) if heldout_inputs is not None else [(4,), (0,), (-3,)]
            all_in = ex_in + ho_in
            ok1, out1, msg1 = self.execute_in_hardened_sandbox(program_source, all_in)
            if not ok1:
                return None, f"SANDBOX_EXEC_FAILED: {msg1}"
            ok2, out2, _ = self.execute_in_hardened_sandbox(program_source, all_in)
            if not ok2 or out1 != out2:
                return None, "NON_DETERMINISTIC_PROGRAM"
            examples = [(tuple(inp), out) for inp, out in zip(ex_in, out1[: len(ex_in)])]
            heldout = [(tuple(inp), out) for inp, out in zip(ho_in, out1[len(ex_in) :])]
            digest = hashlib.sha256(f"ind:{program_source}:{ex_in}".encode("utf-8")).hexdigest()[:10]
            task = AzrTask(
                task_id=f"ind_{digest}",
                task_type=task_type,
                program_source=program_source,
                fn_name=fn_name,
                examples=examples,
                heldout_cases=heldout,
                ast_signature=_extract_ast_signature(program_source),
            )
        else:
            call_args = inputs if inputs is not None else (self._rng.randint(-8, 12),)
            ok1, out1, msg1 = self.execute_in_hardened_sandbox(program_source, [call_args])
            if not ok1:
                return None, f"SANDBOX_EXEC_FAILED: {msg1}"
            ok2, out2, _ = self.execute_in_hardened_sandbox(program_source, [call_args])
            if not ok2 or out1 != out2:
                return None, "NON_DETERMINISTIC_PROGRAM"
            digest = hashlib.sha256(
                f"{task_type.value}:{program_source}:{call_args}".encode("utf-8")
            ).hexdigest()[:10]
            task = AzrTask(
                task_id=f"{task_type.value[:3]}_{digest}",
                task_type=task_type,
                program_source=program_source,
                fn_name=fn_name,
                inputs=tuple(call_args),
                expected_output=out1[0],
                ast_signature=_extract_ast_signature(program_source),
            )

        if add_to_buffer:
            buf = self.buffers[task_type]
            if all(existing.task_id != task.task_id for existing in buf):
                buf.append(task)
                if len(buf) > self.max_buffer_per_type:
                    del buf[0]

        return task, "VALID"

    def verify_solver_attempt(
        self,
        task: AzrTask,
        candidate: Any,
    ) -> Tuple[bool, str]:
        """
        Verifies a solver attempt for Deduction, Abduction, or Induction strictly through
        the hardened sandbox without `eval()` or `exec()`.
        """
        if task.task_type == AzrTaskType.DEDUCTION:
            passed = candidate == task.expected_output
            detail = f"deduction predicted={candidate!r} expected={task.expected_output!r}"
            return passed, detail

        if task.task_type == AzrTaskType.ABDUCTION:
            cand_args: Tuple[Any, ...]
            if isinstance(candidate, tuple):
                cand_args = candidate
            elif isinstance(candidate, list) and len(candidate) == len(task.inputs):
                cand_args = tuple(candidate)
            else:
                cand_args = (candidate,)
            ok, outs, msg = self.execute_in_hardened_sandbox(task.program_source, [cand_args])
            if not ok:
                return False, f"abduction sandbox rejected: {msg}"
            passed = outs[0] == task.expected_output
            return passed, f"abduction f{cand_args!r}={outs[0]!r} target={task.expected_output!r}"

        if task.task_type == AzrTaskType.INDUCTION:
            if not isinstance(candidate, str):
                return False, "induction candidate must be Python source string"
            all_cases = list(task.examples) + list(task.heldout_cases)
            if not all_cases:
                return False, "induction task has no test cases"
            case_inputs = [inp for inp, _ in all_cases]
            expected_outs = [out for _, out in all_cases]
            ok, outs, msg = self.execute_in_hardened_sandbox(candidate, case_inputs)
            if not ok:
                return False, f"induction candidate rejected: {msg}"
            passed = outs == expected_outs
            return passed, f"induction matched={sum(a == b for a, b in zip(outs, expected_outs))}/{len(expected_outs)}"

        return False, f"unknown task type {task.task_type}"

    def build_self_play_rollouts(
        self,
        proposals: Sequence[Tuple[AzrTaskType, str, Optional[Tuple[Any, ...]]]],
        solver_fn: Callable[[AzrTask, int], Any],
        *,
        solves_per_task: int = 4,
    ) -> Tuple[List[AzrRollout], Dict[str, float]]:
        """
        Runs a full Proposer -> Hardened Sandbox Verification -> Solver co-evolution round,
        producing `brain_v1` formatted rollouts for both Proposer and Solver roles.
        """
        rollouts: List[AzrRollout] = []
        proposer_rewards: Dict[str, float] = {}

        for p_idx, (task_type, source_code, inputs) in enumerate(proposals):
            buf = self.buffers[task_type]
            novelty = self.compute_ast_novelty(source_code, buf)
            task, status_msg = self.propose_and_validate_task(
                task_type,
                source_code,
                inputs=inputs,
                add_to_buffer=False,
            )

            if task is None:
                r_prop = self.compute_proposer_reward(0.0, invalid=True, ast_novelty=0.0)
                prop_id = f"prop_{task_type.value}_{p_idx}_invalid"
                proposer_rewards[prop_id] = r_prop
                text = format_brain_v1_episode(
                    thought=f"Propose {task_type.value} program",
                    tool_name="python_sandbox",
                    action_payload=source_code[:120],
                    observation=status_msg,
                    verified=False,
                    verify_detail=status_msg,
                    answer="INVALID_PROPOSAL",
                )
                rollouts.append(
                    AzrRollout(
                        rollout_id=prop_id,
                        task_id=prop_id,
                        task_type=task_type,
                        role=AzrRole.PROPOSER,
                        reward=r_prop,
                        brain_v1_text=text,
                        verified=False,
                    )
                )
                continue

            # Run K solver attempts on this newly proposed task
            solve_hits = 0
            for k in range(max(1, int(solves_per_task))):
                cand = solver_fn(task, k)
                passed, detail = self.verify_solver_attempt(task, cand)
                if passed:
                    solve_hits += 1
                s_text = format_brain_v1_episode(
                    thought=f"Solve {task_type.value} task {task.task_id} attempt {k}",
                    tool_name="python_sandbox",
                    action_payload=f"verify({task.fn_name})",
                    observation=detail,
                    verified=passed,
                    verify_detail=detail,
                    answer=str(cand)[:120],
                )
                rollouts.append(
                    AzrRollout(
                        rollout_id=f"solve_{task.task_id}_{k}",
                        task_id=task.task_id,
                        task_type=task_type,
                        role=AzrRole.SOLVER,
                        reward=1.0 if passed else 0.0,
                        brain_v1_text=s_text,
                        verified=passed,
                    )
                )

            r_bar = solve_hits / float(max(1, int(solves_per_task)))
            task.solve_rate = r_bar
            r_prop = self.compute_proposer_reward(r_bar, invalid=False, ast_novelty=novelty)
            proposer_rewards[task.task_id] = r_prop

            # Commit valid task to its dedicated buffer
            if all(existing.task_id != task.task_id for existing in buf):
                buf.append(task)
                if len(buf) > self.max_buffer_per_type:
                    del buf[0]

            p_text = format_brain_v1_episode(
                thought=f"Propose frontier {task_type.value} task {task.task_id}",
                tool_name="python_sandbox",
                action_payload=source_code[:120],
                observation=f"VALID r_bar={r_bar:.3f} d_ast={novelty:.3f}",
                verified=True,
                verify_detail=f"r_prop={r_prop:.4f}",
                answer=task.task_id,
            )
            rollouts.append(
                AzrRollout(
                    rollout_id=f"prop_{task.task_id}",
                    task_id=task.task_id,
                    task_type=task_type,
                    role=AzrRole.PROPOSER,
                    reward=r_prop,
                    brain_v1_text=p_text,
                    verified=True,
                )
            )

        return rollouts, proposer_rewards

    @staticmethod
    def _extract_logits(model_out: Any) -> torch.Tensor:
        if isinstance(model_out, dict):
            return model_out["logits"]
        if hasattr(model_out, "logits"):
            return model_out.logits
        if isinstance(model_out, tuple) and len(model_out) > 0 and isinstance(model_out[0], torch.Tensor):
            return model_out[0]
        raise TypeError(f"Unsupported model output type for logits extraction: {type(model_out).__name__}")

    @staticmethod
    def _infer_vocab_size(model: nn.Module) -> int:
        cfg = getattr(model, "cfg", None) or getattr(model, "config", None)
        if cfg is not None and hasattr(cfg, "vocab_size"):
            return int(cfg.vocab_size)
        if hasattr(model, "lm_head") and hasattr(model.lm_head, "out_features"):
            return int(model.lm_head.out_features)
        if hasattr(model, "embed_tokens") and hasattr(model.embed_tokens, "num_embeddings"):
            return int(model.embed_tokens.num_embeddings)
        return 256

    def train_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        rollouts: Sequence[AzrRollout],
        *,
        ref_model: Optional[nn.Module] = None,
        max_seq_len: int = 384,
        proposer_rewards: Optional[Dict[str, float]] = None,
        max_grad_norm: float = 1.0,
        enforce_47467_checkpointing: bool = True,
    ) -> AzrStepReport:
        """
        Executes one real `#47467`-safe PyTorch `TRR++` + `GiGPO` + `TreeGrpoLoss` gradient step
        over `brain_v1` self-play trajectories with exact `0.0` loss masking on `<obs>...</obs>` spans.
        """
        if not rollouts:
            raise ValueError("rollouts must be non-empty.")

        # Enforce transformers#47467 invariant: NEVER checkpoint Qwen3_5MoeExperts
        checkpoint_audit: Dict[str, Any] = {}
        if enforce_47467_checkpointing:
            checkpoint_audit = configure_qwen35_moe_checkpointing(model, use_reentrant=False)

        device = next(model.parameters()).device
        vocab_size = self._infer_vocab_size(model)

        # 1. Task-Relative TRR++ normalization per (task_type, role) BEFORE concatenation
        trr = self.compute_trr_plus_advantages(rollouts)

        # 2. Combine with GiGPO tree advantages grouped by (task_type, role)
        branch_samples: List[TreeBranchSample] = []
        for idx, r in enumerate(rollouts):
            prompt_group = f"{r.task_type.value}:{r.role.value}"
            branch_samples.append(
                TreeBranchSample(
                    prompt_id=prompt_group,
                    branch_id=r.rollout_id,
                    outcome_reward=float(trr.advantages[idx]),
                    step_nodes=list(r.step_nodes),
                )
            )
        gigpo_res = compute_gigpo_advantages(branch_samples, outcome_weight=0.7, step_weight=0.3)

        # 3. Encode brain_v1 trajectories with exact <obs>...</obs> masks
        encoded_ids: List[List[int]] = []
        encoded_obs_masks: List[List[int]] = []
        for r in rollouts:
            ids, omask, _ = encode_brain_v1_with_obs_mask(
                r.brain_v1_text, vocab_size=vocab_size, max_len=max_seq_len
            )
            if len(ids) < 2:
                ids = ids + [1] * (2 - len(ids))
                omask = omask + [1] * (2 - len(omask))
            encoded_ids.append(ids)
            encoded_obs_masks.append(omask)

        seq_len = max(len(x) for x in encoded_ids)
        bsz = len(rollouts)
        input_ids = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)
        obs_mask_full = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)
        response_mask_full = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)

        for i, (ids, omask) in enumerate(zip(encoded_ids, encoded_obs_masks)):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            obs_mask_full[i, :L] = torch.tensor(omask, dtype=torch.long, device=device)
            response_mask_full[i, :L] = 1

        # Next-token shift: predict token t+1 from position t
        shift_targets = input_ids[:, 1:].contiguous()
        shift_obs_mask = obs_mask_full[:, 1:].contiguous()
        shift_resp_mask = response_mask_full[:, 1:].contiguous()
        t_len = shift_targets.shape[1]

        # Build [B, T] token advantages combining TRR++ and GiGPO
        token_adv = build_token_advantage_tensor(
            branch_samples,
            gigpo_res,
            seq_len=t_len,
            obs_token_mask=shift_obs_mask,
            device=device,
        )
        # Blend direct TRR++ scalar advantage so singleton/uniform-step cases retain clean signal
        trr_vec = torch.tensor(trr.advantages, dtype=token_adv.dtype, device=device).unsqueeze(-1).expand_as(token_adv)
        combined_adv = torch.where(shift_obs_mask > 0, 0.5 * token_adv + 0.5 * trr_vec, torch.zeros_like(token_adv))

        # Reference & old rollout log-probs
        with torch.no_grad():
            ref_module = ref_model if ref_model is not None else model
            was_training = ref_module.training
            ref_module.eval()
            ref_logits_full = self._extract_logits(ref_module(input_ids))
            ref_logits = ref_logits_full[:, :-1, :].float()
            ref_log_probs_vocab = F.log_softmax(ref_logits, dim=-1)
            ref_log_probs = ref_log_probs_vocab.gather(
                dim=-1, index=shift_targets.unsqueeze(-1)
            ).squeeze(-1)
            old_log_probs = ref_log_probs.detach().clone()
            if was_training:
                ref_module.train()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        cur_logits_full = self._extract_logits(model(input_ids))
        cur_logits = cur_logits_full[:, :-1, :]

        loss, metrics_t = self.loss_fn.compute_from_logits(
            logits=cur_logits,
            target_ids=shift_targets,
            old_log_probs=old_log_probs,
            ref_log_probs=ref_log_probs,
            advantages=combined_adv,
            obs_token_mask=shift_obs_mask,
            response_mask=shift_resp_mask,
        )

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
        optimizer.step()

        metrics_f = {k: float(v.item()) for k, v in metrics_t.items()}
        trr_stats_str = {
            f"{tt.value}:{role.value}": stats for (tt, role), stats in trr.group_stats.items()
        }
        return AzrStepReport(
            loss=float(loss.item()),
            metrics=metrics_f,
            proposer_rewards=dict(proposer_rewards or {}),
            trr_stats=trr_stats_str,
            buffer_sizes={
                "B_ded": len(self.B_ded),
                "B_abd": len(self.B_abd),
                "B_ind": len(self.B_ind),
            },
            checkpoint_audit=checkpoint_audit,
            obs_tokens_masked=int((shift_obs_mask == 0).sum().item()),
            grad_norm=grad_norm,
            params_updated=math.isfinite(grad_norm),
        )
