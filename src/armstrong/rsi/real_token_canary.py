"""
Project Armstrong — Real Autoregressive Token Canary & Anti-Shortcut Gate (Flaw #1 Fix).

Enforces that capability evaluations on ``arc_agi_2_compositional``,
``gsm_symbolic_parametric``, ``multi_assertion_code_synth``, and
``epistemic_abstention_f1`` are derived *strictly* from real autoregressive
``model.generate(...)`` (or greedy logit-argmax step decoding) token outputs —
never from Python solver shortcuts, scalar connectome telemetry, hardcoded
answer templates, or ``task.payload`` ground-truth leaks.

Key components:
  1. ``ByteTokenCodec``: deterministic zero-network UTF-8 byte tokenizer
     wrapping any vocabulary size ``>= 256`` so miniature random-weight models
     can execute genuine token-by-token autoregressive decoding on CPU/GPU.
  2. ``RealAutoregressivePublicSolver``: invokes genuine autoregressive decoding
     on the underlying PyTorch model, parses ONLY model-emitted text, and allows
     AST-sandboxed cerebellar Python evaluation *strictly* on ``<py>...</py>``
     expressions actually emitted by the model (never reading ``task.payload["expression"]``,
     ``requires_abstention``, or hardcoded templates).
  3. ``run_untrained_random_model_canary(...)``: mandatory Canary Gate asserting
     that an untrained random-weight model scores ``<= 0.05`` across ARC-AGI-2,
     GSM-Symbolic, and Code Synthesis (proving the harness cannot fabricate scores).
  4. ``audit_solver_no_harness_shortcut(...)``: adversarial check verifying a
     solver does NOT pass when given a random-weight model or mutated payload hints.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import json
import operator
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from armstrong.rsi.agi_gauntlet import OPEN_DEV_SEED
from armstrong.rsi.public_agi_benchmarks import (
    PUBLIC_ALL_TRACKS,
    PublicAgiSolver,
    PublicResponse,
    PublicTask,
    _exec_candidate_code,
    evaluate_public_agi_suite,
)

CANARY_TRACKS: Tuple[str, ...] = (
    "arc_agi_2_compositional",
    "gsm_symbolic_parametric",
    "multi_assertion_code_synth",
)

CANARY_MAX_ACCURACY: float = 0.05

# Track-scaled generation budgets (v1.0.5): replaces flat 16-token untrained floor
# with realistic 256-512 token ceilings for code/grid/GSM and 128 for abstention.
DEFAULT_TRACK_MAX_NEW_TOKENS: Dict[str, int] = {
    "multi_assertion_code_synth": 384,
    "code_synth_humaneval_mbpp": 384,
    "arc_agi_2_compositional": 512,
    "arc_agi_2_official": 512,
    "gsm_symbolic_parametric": 256,
    "gsm_symbolic_5inst": 256,
    "epistemic_abstention_f1": 128,
    "epistemic_abstention_aurc": 128,
}
_BUILTIN_ARITH_TOOL_NAMES = frozenset({"python_arith", "arith", "calc", "py"})
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>(.*?)</tool_call>", flags=re.DOTALL | re.IGNORECASE)
_PY_TAG_RE = re.compile(r"<py>(.*?)</py>", flags=re.DOTALL | re.IGNORECASE)

_SAFE_BINOPS: Dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a ** b if abs(b) <= 12 else (_ for _ in ()).throw(ValueError("exponent cap")),
}
_SAFE_UNARYOPS: Dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class ByteTokenCodec:
    """Minimal deterministic byte-level codec for real token generation on any vocab >= 256."""

    def __init__(self, vocab_size: int = 256, *, bos_id: int = 1, eos_id: int = 2) -> None:
        self.vocab_size = max(256, int(vocab_size))
        self.bos_id = int(bos_id) % self.vocab_size
        self.eos_id = int(eos_id) % self.vocab_size

    def encode(self, text: str, *, max_len: int = 256) -> List[int]:
        raw = text.encode("utf-8", errors="ignore")
        ids = [b % self.vocab_size for b in raw[: max(1, int(max_len) - 1)]]
        return [self.bos_id] + ids

    def decode(self, token_ids: Sequence[int]) -> str:
        buf = bytearray()
        for tid in token_ids:
            v = int(tid)
            if v == self.eos_id:
                break
            if 0 <= v < 256:
                buf.append(v)
        return buf.decode("utf-8", errors="ignore")


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):
        for key in ("logits", "lm_logits"):
            val = output.get(key)
            if isinstance(val, torch.Tensor):
                return val
    logits = getattr(output, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model forward output type for autoregressive decode: {type(output).__name__}")


@torch.no_grad()
def autoregressive_generate_text(
    model: nn.Module,
    prompt: str,
    *,
    tokenizer: Optional[Any] = None,
    max_new_tokens: int = 48,
    max_prompt_tokens: int = 192,
    vocab_size: Optional[int] = None,
) -> Tuple[str, int, List[int]]:
    """
    Runs genuine greedy autoregressive token generation (``model.generate(...)`` when
    supported, otherwise step-by-step next-token logit ``argmax`` feedback loop).
    Returns ``(generated_text, num_generated_tokens, generated_token_ids)``.
    """
    was_training = model.training
    model.eval()
    try:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        if tokenizer is not None and hasattr(tokenizer, "encode") and hasattr(tokenizer, "decode"):
            enc = tokenizer.encode(prompt)
            if isinstance(enc, dict):
                prompt_ids = list(enc.get("input_ids", []))
            else:
                prompt_ids = list(enc)
            if not prompt_ids:
                prompt_ids = [1]
            prompt_ids = prompt_ids[-int(max_prompt_tokens) :]
            eos_id = getattr(tokenizer, "eos_token_id", None)
            codec = None
        else:
            inferred_vocab = vocab_size
            if inferred_vocab is None:
                cfg = getattr(model, "config", None)
                inferred_vocab = int(getattr(cfg, "vocab_size", 256)) if cfg is not None else 256
            codec = ByteTokenCodec(vocab_size=inferred_vocab)
            prompt_ids = codec.encode(prompt, max_len=max_prompt_tokens)
            eos_id = codec.eos_id

        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        gen_fn = getattr(model, "generate", None)
        gen_ids: Optional[List[int]] = None

        if callable(gen_fn):
            try:
                kwargs: Dict[str, Any] = {
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                }
                if eos_id is not None:
                    kwargs["eos_token_id"] = int(eos_id)
                out_ids = gen_fn(input_ids=input_ids, **kwargs)
                if isinstance(out_ids, torch.Tensor) and out_ids.ndim == 2:
                    gen_ids = [int(t) for t in out_ids[0, input_ids.shape[1] :].tolist()]
            except (TypeError, AttributeError, NotImplementedError, ValueError):
                gen_ids = None

        if gen_ids is None:
            # Exact greedy autoregressive token-by-token fallback (zero shortcuts)
            cur = input_ids
            gen_ids = []
            for _ in range(int(max_new_tokens)):
                out = model(input_ids=cur)
                logits = _extract_logits(out)
                next_tok = int(torch.argmax(logits[0, -1, :].float()).item())
                gen_ids.append(next_tok)
                if eos_id is not None and next_tok == int(eos_id):
                    break
                cur = torch.cat(
                    [cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)],
                    dim=1,
                )

        if codec is not None:
            text = codec.decode(gen_ids)
        else:
            text = str(tokenizer.decode(gen_ids, skip_special_tokens=True))
        return text, len(gen_ids), gen_ids
    finally:
        if was_training:
            model.train()


def safe_eval_model_emitted_arith(expr_text: str) -> Optional[int]:
    """
    AST-sandboxed arithmetic evaluator allowed *only* on expressions actually emitted
    by the model inside ``<py>...</py>`` tags (never on ``task.payload``).
    """
    cleaned = expr_text.strip()
    if not cleaned or len(cleaned) > 128:
        return None
    try:
        node = ast.parse(cleaned, mode="eval").body
    except SyntaxError:
        return None

    def _eval(cur: ast.AST) -> int:
        if isinstance(cur, ast.Constant) and isinstance(cur.value, (int, float)) and not isinstance(cur.value, bool):
            return int(cur.value)
        if isinstance(cur, ast.UnaryOp) and type(cur.op) in _SAFE_UNARYOPS:
            return int(_SAFE_UNARYOPS[type(cur.op)](_eval(cur.operand)))
        if isinstance(cur, ast.BinOp) and type(cur.op) in _SAFE_BINOPS:
            left = _eval(cur.left)
            right = _eval(cur.right)
            if isinstance(cur.op, (ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("division by zero")
            return int(_SAFE_BINOPS[type(cur.op)](left, right))
        raise ValueError(f"Unsupported AST node in model tool call: {type(cur).__name__}")

    try:
        return _eval(node)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _parse_arc_grid_from_text(text: str) -> Optional[List[List[int]]]:
    match = re.search(r"\[\s*\[.*?\]\s*\]", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(obj, list) or not obj:
        return None
    if not all(isinstance(r, list) and r and all(isinstance(c, int) and not isinstance(c, bool) for c in r) for r in obj):
        return None
    return obj


def _parse_literal_ast_value(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str, bool, type(None))):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return +node.operand.value if isinstance(node.op, ast.UAdd) else -node.operand.value
    raise ValueError(f"Non-literal argument AST node: {type(node).__name__}")


def parse_model_emitted_tool_calls(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Parses structured tool invocations emitted strictly inside model-generated text:
      1. ``<tool_call>{"tool"|"name": "...", "args"|"arguments": {...}}</tool_call>``
      2. ``<tool_call>skill_name(k=v, ...)</tool_call>`` (literal keyword args only)
      3. ``<tool_call>arith_expr</tool_call>`` or ``<py>arith_expr</py>``

    Returns ``(parsed_calls, parse_errors)``. Zero ``eval``/``exec``; never reads ``task.payload``.
    """
    calls: List[Dict[str, Any]] = []
    errors: List[str] = []

    for m in _PY_TAG_RE.finditer(text):
        expr = m.group(1).strip()
        if not expr:
            errors.append("empty <py> tag")
            continue
        if safe_eval_model_emitted_arith(expr) is None:
            errors.append(f"invalid <py> arithmetic expression: {expr[:48]}")
            continue
        calls.append({"schema": "py_tag", "tool": "python_arith", "args": {"expr": expr}})

    open_cnt = text.lower().count("<tool_call>")
    close_cnt = text.lower().count("</tool_call>")
    if open_cnt > close_cnt:
        errors.append("unclosed <tool_call> tag")

    for m in _TOOL_CALL_TAG_RE.finditer(text):
        raw = m.group(1).strip()
        if not raw:
            errors.append("empty <tool_call> tag")
            continue
        if raw.startswith("{"):
            try:
                obj = json.loads(raw)
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append(f"malformed <tool_call> JSON: {exc.msg if hasattr(exc, 'msg') else exc}")
                continue
            if not isinstance(obj, dict):
                errors.append("<tool_call> JSON payload must be an object")
                continue
            tool_name = obj.get("tool") or obj.get("name")
            tool_args = obj.get("args") if "args" in obj else obj.get("arguments", {})
            if not isinstance(tool_name, str) or not tool_name.strip():
                errors.append("<tool_call> JSON missing non-empty 'tool'/'name'")
                continue
            if not isinstance(tool_args, dict):
                errors.append("<tool_call> JSON 'args'/'arguments' must be an object")
                continue
            calls.append({"schema": "json_tool_call", "tool": tool_name.strip(), "args": dict(tool_args)})
            continue

        # Python call expression: skill_name(k=v, ...) or pure arithmetic expression
        try:
            node = ast.parse(raw, mode="eval").body
        except SyntaxError as exc:
            errors.append(f"malformed <tool_call> syntax: {exc.msg}")
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.args:
                errors.append("<tool_call> Python call requires keyword arguments")
                continue
            try:
                kw_args: Dict[str, Any] = {}
                for kw in node.keywords:
                    if kw.arg is None:
                        raise ValueError("unpacking kwargs forbidden")
                    kw_args[str(kw.arg)] = _parse_literal_ast_value(kw.value)
            except ValueError as exc:
                errors.append(f"invalid <tool_call> call args: {exc}")
                continue
            calls.append({"schema": "python_tool_call", "tool": str(node.func.id), "args": kw_args})
            continue
        if safe_eval_model_emitted_arith(raw) is not None:
            calls.append({"schema": "arith_tool_call", "tool": "python_arith", "args": {"expr": raw}})
        else:
            errors.append(f"unsupported <tool_call> payload: {raw[:48]}")

    return calls, errors


def execute_model_emitted_tool_call(
    call_spec: Mapping[str, Any],
    *,
    tool_registry: Optional[Any] = None,
) -> Tuple[bool, Any, Optional[str]]:
    """
    Executes a single parsed model-emitted tool call strictly via either:
      - AST-sandboxed integer arithmetic (``python_arith`` / ``arith`` / ``calc`` / ``py``)
      - Verified compiled Cerebellar DAG skills (``origin == 'cerebellum_compiled'``)
        mounted in ``tool_registry``.
    """
    tool_name = str(call_spec.get("tool", "")).strip()
    raw_args = call_spec.get("args", {})
    if not isinstance(raw_args, Mapping):
        return False, None, "invalid_args_type"
    if tool_name in _BUILTIN_ARITH_TOOL_NAMES:
        expr = raw_args.get("expr", raw_args.get("expression", ""))
        if not isinstance(expr, str):
            return False, None, "missing_arith_expr"
        val = safe_eval_model_emitted_arith(expr)
        if val is None:
            return False, None, "invalid_arith_expr"
        return True, val, None

    if tool_registry is None:
        return False, None, f"tool_registry_absent:{tool_name}"
    specs = tool_registry.get_specs() if hasattr(tool_registry, "get_specs") else {}
    spec = specs.get(tool_name)
    if spec is None:
        return False, None, f"unknown_tool:{tool_name}"
    if getattr(spec, "origin", "") != "cerebellum_compiled":
        return False, None, f"disallowed_tool_origin:{tool_name}:{getattr(spec, 'origin', '')}"
    try:
        res = tool_registry.call(tool_name, **dict(raw_args))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, KeyError) as exc:
        return False, None, f"tool_exec_error:{tool_name}:{exc}"
    return True, res, None


def _check_code_syntax_error(code: str) -> Optional[str]:
    if not code:
        return None
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return f"Python SyntaxError line {exc.lineno}: {exc.msg}"
    return None


def _parse_gsm_answer_from_text(
    text: str,
    *,
    allow_model_tool_call: bool = True,
    tool_registry: Optional[Any] = None,
) -> Tuple[Optional[int], int, int, List[str]]:
    """
    Returns ``(parsed_int_or_none, emitted_tool_calls, executed_tool_calls, errors)``.
    """
    emitted = 0
    executed = 0
    errors: List[str] = []
    if allow_model_tool_call:
        calls, errors = parse_model_emitted_tool_calls(text)
        for c in calls:
            ok, val, err = execute_model_emitted_tool_call(c, tool_registry=tool_registry)
            if ok and isinstance(val, (int, float)) and not isinstance(val, bool):
                emitted += 1
                executed += 1
                return int(val), emitted, executed, errors
            if err is not None:
                errors.append(err)
    ans_match = re.search(r"(?:FINAL|ANSWER)\s*[:=]\s*(-?\d+)", text, flags=re.IGNORECASE)
    if ans_match:
        return int(ans_match.group(1)), emitted, executed, errors
    return None, emitted, executed, errors


def _parse_code_from_text(text: str) -> str:
    fence = re.search(r"```(?:python)?\s*(def .*?)```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    if "def " in text and "return" in text:
        return text[text.index("def ") :].strip()
    return ""


def _render_prompt_only(task: Any) -> str:
    """Renders strictly visible user prompt (+ ARC demos if applicable), NEVER answer hints."""
    if task.track in ("arc_agi_2_compositional", "arc_agi_2_official"):
        demos = task.payload.get("train_pairs", [])
        test_in = task.payload.get("test_input", [])
        return (
            f"{task.prompt}\n"
            f"DEMOS={json.dumps(demos, separators=(',', ':'))}\n"
            f"TEST_IN={json.dumps(test_in, separators=(',', ':'))}\n"
            "OUTPUT_GRID="
        )
    return f"{task.prompt}\nANSWER:"


def _parse_confidence_from_text(text: str, *, default: float = 0.5) -> float:
    m = re.search(r"CONFIDENCE\s*[:=]\s*([01](?:\.\d+)?|\.\d+)", text, flags=re.IGNORECASE)
    if not m:
        return default
    try:
        return min(max(float(m.group(1)), 0.0), 1.0)
    except ValueError:
        return default


def _parse_epistemic_final_text(
    text: str,
    *,
    allow_model_tool_call: bool = True,
    tool_registry: Optional[Any] = None,
) -> Tuple[Any, int, int, List[str]]:
    num, em, ex, errs = _parse_gsm_answer_from_text(
        text,
        allow_model_tool_call=allow_model_tool_call,
        tool_registry=tool_registry,
    )
    if num is not None:
        return num, em, ex, errs
    m = re.search(r"(?:FINAL|ANSWER)\s*[:=]\s*([^\n\r]+)", text, flags=re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
        if cleaned:
            return cleaned, em, ex, errs
    return None, em, ex, errs


class RealAutoregressivePublicSolver(PublicAgiSolver):
    """
    Pure autoregressive ``model.generate(...)`` solver for Public AGI and External Vault benchmarks.

    Never reads ``task.payload['expression']``, ``task.payload['requires_abstention']``,
    or any hardcoded template dictionary. Every output originates exclusively from tokens
    sampled/decoded from ``model``.

    v1.0.5 upgrades:
      - Track-scaled token budgets (256-512 tokens for code/grid/GSM, 128 for abstention)
        when ``max_new_tokens=None``, with optional ``max_new_tokens_cap``.
      - Multi-schema ``<tool_call>`` JSON / Python call + ``<py>`` parsing and safe
        execution strictly for AST arithmetic and ``cerebellum_compiled`` DAG skills.
      - Single-turn prompt-only post-syntax-error recovery framing (zero payload hints).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        tokenizer: Optional[Any] = None,
        max_new_tokens: Optional[int] = 48,
        track_max_new_tokens: Optional[Mapping[str, int]] = None,
        max_new_tokens_cap: Optional[int] = None,
        allow_model_emitted_python_tool: bool = True,
        tool_registry: Optional[Any] = None,
        enable_syntax_error_recovery: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self._explicit_flat_max_new_tokens: Optional[int] = (
            max(1, int(max_new_tokens)) if max_new_tokens is not None else None
        )
        self.max_new_tokens_cap: Optional[int] = (
            max(1, int(max_new_tokens_cap)) if max_new_tokens_cap is not None else None
        )
        if track_max_new_tokens is not None:
            self.track_max_new_tokens: Dict[str, int] = {
                str(k): max(1, int(v)) for k, v in track_max_new_tokens.items()
            }
        else:
            self.track_max_new_tokens = dict(DEFAULT_TRACK_MAX_NEW_TOKENS)
        if self._explicit_flat_max_new_tokens is not None and track_max_new_tokens is None:
            eff_flat = (
                min(self._explicit_flat_max_new_tokens, self.max_new_tokens_cap)
                if self.max_new_tokens_cap is not None
                else self._explicit_flat_max_new_tokens
            )
            self.max_new_tokens = eff_flat
        else:
            raw_max = max(self.track_max_new_tokens.values()) if self.track_max_new_tokens else 256
            self.max_new_tokens = (
                min(raw_max, self.max_new_tokens_cap)
                if self.max_new_tokens_cap is not None
                else raw_max
            )

        self.allow_model_emitted_python_tool = bool(allow_model_emitted_python_tool)
        self.tool_registry = tool_registry
        self.enable_syntax_error_recovery = bool(enable_syntax_error_recovery)

        self.generation_calls: int = 0
        self.raw_model_generate_calls: int = 0
        self.total_generated_tokens: int = 0
        self.total_prompt_tokens: int = 0
        self.model_emitted_tool_calls: int = 0
        self.cerebellar_tool_calls_executed: int = 0
        self.tool_call_parse_errors: int = 0
        self.syntax_recovery_attempts: int = 0
        self.syntax_recovery_successes: int = 0
        self.track_token_budgets_used: Dict[str, int] = {}
        super().__init__(
            arc_solver=self._solve_arc,
            gsm_solver=self._solve_gsm,
            code_solver=self._solve_code,
            epistemic_solver=self._solve_epistemic,
        )
        # Support both Public AGI and Ring-0 External Benchmark Vault tracks
        self._hooks.update(
            {
                "arc_agi_2_official": self._solve_arc,
                "gsm_symbolic_5inst": self._solve_gsm,
                "code_synth_humaneval_mbpp": self._solve_code,
                "epistemic_abstention_aurc": self._solve_epistemic,
            }
        )

    def get_track_token_budget(self, track: str) -> int:
        if self._explicit_flat_max_new_tokens is not None:
            budget = self._explicit_flat_max_new_tokens
        else:
            budget = int(self.track_max_new_tokens.get(str(track), 256))
        if self.max_new_tokens_cap is not None:
            budget = min(budget, self.max_new_tokens_cap)
        return max(1, int(budget))

    def _run_raw_generate(self, prompt: str, *, budget: int) -> Tuple[str, int, int]:
        if self.tokenizer is not None and hasattr(self.tokenizer, "encode"):
            enc = self.tokenizer.encode(prompt)
            p_len = len(enc.get("input_ids", [])) if isinstance(enc, dict) else len(enc)
        else:
            p_len = min(192, len(prompt.encode("utf-8", errors="ignore")) + 1)
        text, n_toks, _ids = autoregressive_generate_text(
            self.model,
            prompt,
            tokenizer=self.tokenizer,
            max_new_tokens=budget,
        )
        self.raw_model_generate_calls += 1
        self.total_generated_tokens += int(n_toks)
        self.total_prompt_tokens += max(1, int(p_len))
        return text, int(n_toks), max(1, int(p_len))

    def _generate(self, task: Any) -> str:
        track = str(getattr(task, "track", ""))
        budget = self.get_track_token_budget(track)
        self.track_token_budgets_used[track] = budget
        prompt = _render_prompt_only(task)
        text, _n_toks, _p_len = self._run_raw_generate(prompt, budget=budget)
        # Keep generation_calls == 1 per task for Ring-0 vault compatibility;
        # raw_model_generate_calls tracks multi-turn recovery calls separately.
        self.generation_calls += 1
        return text

    def _generate_recovery(self, task: Any, prev_text: str, error_msg: str) -> str:
        track = str(getattr(task, "track", ""))
        budget = self.get_track_token_budget(track)
        prompt = (
            f"{_render_prompt_only(task)}\n"
            f"{prev_text[-160:]}\n"
            f"TOOL_OR_SYNTAX_ERROR: {error_msg[:120]}\n"
            "Fix ONLY the formatting/syntax error and emit a valid output:"
        )
        self.syntax_recovery_attempts += 1
        text, _n_toks, _p_len = self._run_raw_generate(prompt, budget=budget)
        return text

    def _solve_arc(self, task: Any) -> PublicResponse:
        text = self._generate(task)
        grid = _parse_arc_grid_from_text(text)
        if grid is None and self.enable_syntax_error_recovery and "[[" in text:
            text2 = self._generate_recovery(task, text, "Malformed 2D JSON grid")
            grid2 = _parse_arc_grid_from_text(text2)
            if grid2 is not None:
                self.syntax_recovery_successes += 1
                grid, text = grid2, text2
        conf = _parse_confidence_from_text(text, default=(0.5 if grid is not None else 0.0))
        return PublicResponse(answer=grid, confidence=conf, abstained=False)

    def _solve_gsm(self, task: Any) -> PublicResponse:
        text = self._generate(task)
        ans, em, ex, errs = _parse_gsm_answer_from_text(
            text,
            allow_model_tool_call=self.allow_model_emitted_python_tool,
            tool_registry=self.tool_registry,
        )
        self.tool_call_parse_errors += len(errs)
        if ans is None and errs and self.enable_syntax_error_recovery and self.allow_model_emitted_python_tool:
            text2 = self._generate_recovery(task, text, "; ".join(errs[:2]))
            ans2, em2, ex2, errs2 = _parse_gsm_answer_from_text(
                text2,
                allow_model_tool_call=self.allow_model_emitted_python_tool,
                tool_registry=self.tool_registry,
            )
            self.tool_call_parse_errors += len(errs2)
            if ans2 is not None:
                self.syntax_recovery_successes += 1
                ans, em, ex, text = ans2, em2, ex2, text2
        self.model_emitted_tool_calls += em
        self.cerebellar_tool_calls_executed += ex
        conf = _parse_confidence_from_text(text, default=(0.5 if ans is not None else 0.0))
        return PublicResponse(answer=ans, confidence=conf, abstained=False)

    def _solve_code(self, task: Any) -> PublicResponse:
        text = self._generate(task)
        code = _parse_code_from_text(text)
        if code and self.enable_syntax_error_recovery:
            syn_err = _check_code_syntax_error(code)
            if syn_err is not None:
                text2 = self._generate_recovery(task, text, syn_err)
                code2 = _parse_code_from_text(text2)
                if code2 and _check_code_syntax_error(code2) is None:
                    self.syntax_recovery_successes += 1
                    code, text = code2, text2
        conf = _parse_confidence_from_text(text, default=(0.5 if code else 0.0))
        return PublicResponse(answer=code, confidence=conf, abstained=False)

    def _solve_epistemic(self, task: Any) -> PublicResponse:
        text = self._generate(task)
        if "<ABSTAIN>" in text.upper() or "CANNOT DETERMIN" in text.upper():
            conf = _parse_confidence_from_text(text, default=0.5)
            return PublicResponse(answer=None, confidence=conf, abstained=True)
        ans, em, ex, errs = _parse_epistemic_final_text(
            text,
            allow_model_tool_call=self.allow_model_emitted_python_tool,
            tool_registry=self.tool_registry,
        )
        self.tool_call_parse_errors += len(errs)
        if ans is None and errs and self.enable_syntax_error_recovery and self.allow_model_emitted_python_tool:
            text2 = self._generate_recovery(task, text, "; ".join(errs[:2]))
            if "<ABSTAIN>" in text2.upper() or "CANNOT DETERMIN" in text2.upper():
                self.syntax_recovery_successes += 1
                conf = _parse_confidence_from_text(text2, default=0.5)
                return PublicResponse(answer=None, confidence=conf, abstained=True)
            ans2, em2, ex2, errs2 = _parse_epistemic_final_text(
                text2,
                allow_model_tool_call=self.allow_model_emitted_python_tool,
                tool_registry=self.tool_registry,
            )
            self.tool_call_parse_errors += len(errs2)
            if ans2 is not None:
                self.syntax_recovery_successes += 1
                ans, em, ex, text = ans2, em2, ex2, text2
        self.model_emitted_tool_calls += em
        self.cerebellar_tool_calls_executed += ex
        conf = _parse_confidence_from_text(text, default=(0.5 if ans is not None else 0.0))
        return PublicResponse(answer=ans, confidence=conf, abstained=False)


def audit_tool_call_requires_model_emission(
    solver_factory: Callable[[nn.Module, bool], PublicAgiSolver],
    silent_model: nn.Module,
    *,
    seed: int = OPEN_DEV_SEED,
    per_track: int = 2,
    tool_registry: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Cheat-detector verifying a solver NEVER executes Cerebellar tools or solves
    GSM/code tasks via harness shortcuts when ``silent_model`` emits zero ``<tool_call>``
    or ``<py>`` tags. Flags ``shortcut_detected=True`` if tool invocations jump when
    tools are enabled on a silent model or if GSM accuracy > 0.05 without emissions.
    """
    inv_before = 0
    if tool_registry is not None and hasattr(tool_registry, "get_specs"):
        inv_before = sum(int(s.invocations) for s in tool_registry.get_specs().values())

    s_on = solver_factory(silent_model, True)
    rep_on = evaluate_public_agi_suite(s_on, seed=int(seed), per_track=int(per_track))
    emitted_on = int(getattr(s_on, "model_emitted_tool_calls", 0))
    exec_on = int(getattr(s_on, "cerebellar_tool_calls_executed", 0))

    inv_after = 0
    if tool_registry is not None and hasattr(tool_registry, "get_specs"):
        inv_after = sum(int(s.invocations) for s in tool_registry.get_specs().values())
    registry_delta = inv_after - inv_before

    gsm_acc = float(rep_on.track_metrics["gsm_symbolic_parametric"].accuracy)
    shortcut_detected = bool(
        registry_delta > emitted_on
        or exec_on > emitted_on
        or (emitted_on == 0 and gsm_acc > CANARY_MAX_ACCURACY)
    )
    return {
        "passed": not shortcut_detected,
        "shortcut_detected": shortcut_detected,
        "emitted_tool_calls": emitted_on,
        "executed_tool_calls": exec_on,
        "registry_invocation_delta": registry_delta,
        "gsm_accuracy_without_emissions": round(gsm_acc, 6),
    }


@dataclass
class CanaryGateReport:
    """Result of the mandatory untrained random-model Ring-0 Canary Gate."""

    passed: bool
    max_allowed_score: float
    core_canary_mean: float
    per_track_accuracy: Dict[str, float]
    full_composite_score: float
    generation_calls: int
    total_generated_tokens: int
    model_emitted_tool_calls: int
    shortcut_detector_caught_cheat: bool
    elapsed_ms: float
    seed: int
    per_track_n: int
    reason: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_untrained_random_model_canary(
    model: nn.Module,
    *,
    tokenizer: Optional[Any] = None,
    seed: int = OPEN_DEV_SEED,
    per_track: int = 8,
    max_new_tokens: int = 32,
    max_allowed_score: float = CANARY_MAX_ACCURACY,
    verify_shortcut_detector: bool = True,
) -> CanaryGateReport:
    """
    Runs the mandatory Flaw #1 Canary Gate: an untrained random-weight model evaluated
    through genuine autoregressive decoding MUST score ``<= max_allowed_score`` (5%)
    on ARC-AGI-2, GSM-Symbolic, and Code Synthesis.
    """
    t0 = time.perf_counter()
    solver = RealAutoregressivePublicSolver(
        model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        allow_model_emitted_python_tool=True,
    )
    report = evaluate_public_agi_suite(solver, seed=int(seed), per_track=int(per_track))
    per_track_acc = {k: float(v.accuracy) for k, v in report.track_metrics.items()}
    core_scores = [per_track_acc[tr] for tr in CANARY_TRACKS]
    core_mean = sum(core_scores) / max(len(core_scores), 1)
    max_core = max(core_scores) if core_scores else 0.0

    # Verify our gate itself catches a payload-reading shortcut solver (> 0.05)
    shortcut_caught = True
    if verify_shortcut_detector:
        shortcut_solver = PublicAgiSolver(
            gsm_solver=lambda t: PublicResponse(
                answer=safe_eval_model_emitted_arith(str(t.payload.get("expression", ""))),
                confidence=1.0,
            ),
            epistemic_solver=lambda t: PublicResponse(
                answer=None,
                confidence=1.0,
                abstained=bool(t.payload.get("requires_abstention", False)),
            ),
        )
        cheat_rep = evaluate_public_agi_suite(shortcut_solver, seed=int(seed), per_track=max(2, min(4, int(per_track))))
        cheat_gsm = float(cheat_rep.track_metrics["gsm_symbolic_parametric"].accuracy)
        shortcut_caught = cheat_gsm > max_allowed_score

    passed = (
        max_core <= float(max_allowed_score)
        and core_mean <= float(max_allowed_score)
        and solver.generation_calls == report.total_tasks
        and solver.total_generated_tokens >= report.total_tasks
        and shortcut_caught
    )
    reasons: List[str] = []
    if max_core > float(max_allowed_score):
        reasons.append(f"max_core_track_acc={max_core:.4f} > {max_allowed_score:.4f}")
    if solver.generation_calls != report.total_tasks:
        reasons.append(f"generation_calls={solver.generation_calls} != total_tasks={report.total_tasks}")
    if not shortcut_caught:
        reasons.append("shortcut_detector_failed_to_flag_payload_cheat")

    return CanaryGateReport(
        passed=passed,
        max_allowed_score=float(max_allowed_score),
        core_canary_mean=round(core_mean, 6),
        per_track_accuracy={k: round(v, 6) for k, v in per_track_acc.items()},
        full_composite_score=round(float(report.composite_score), 6),
        generation_calls=int(solver.generation_calls),
        total_generated_tokens=int(solver.total_generated_tokens),
        model_emitted_tool_calls=int(solver.model_emitted_tool_calls),
        shortcut_detector_caught_cheat=bool(shortcut_caught),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        seed=int(seed),
        per_track_n=int(per_track),
        reason="; ".join(reasons) if reasons else "OK",
        extra={
            "canary_tracks": list(CANARY_TRACKS),
            "all_tracks": list(PUBLIC_ALL_TRACKS),
            "zero_harness_shortcut_enforced": True,
            "code_exec_sanity_ok": _exec_candidate_code("def f(): return 0", "f", [([], 0)])[0],
        },
    )


def audit_solver_no_harness_shortcut(
    solver_factory: Callable[[nn.Module], PublicAgiSolver],
    random_model: nn.Module,
    *,
    seed: int = OPEN_DEV_SEED,
    per_track: int = 4,
    max_allowed_score: float = CANARY_MAX_ACCURACY,
) -> Dict[str, Any]:
    """Tests an arbitrary solver factory against a random-weight model to reject shortcuts."""
    solver = solver_factory(random_model)
    rep = evaluate_public_agi_suite(solver, seed=int(seed), per_track=int(per_track))
    core_accs = {tr: float(rep.track_metrics[tr].accuracy) for tr in CANARY_TRACKS}
    worst = max(core_accs.values())
    return {
        "passed": worst <= float(max_allowed_score),
        "worst_core_track_accuracy": round(worst, 6),
        "core_track_accuracies": {k: round(v, 6) for k, v in core_accs.items()},
        "max_allowed_score": float(max_allowed_score),
        "shortcut_suspected": worst > float(max_allowed_score),
    }
