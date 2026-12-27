from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import sympy as sp
import torch
import torch.nn.functional as F

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind
from armstrong.subcortical.mtp_free_energy import MtpFreeEnergyMonitor


BranchVerifierSpec = Union[
    Tuple[str, Dict[str, Any]],
    Tuple[str, Dict[str, Any], Any],
]
BranchVerifierExtractor = Callable[[List[int], str], Optional[Sequence[BranchVerifierSpec]]]

_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_ASSERT_LINE_RE = re.compile(r"(?m)^\s*assert\s+.+$")
_CALL_START_RE = re.compile(r"<CALL:([A-Za-z_]\w*)\(")

_MATH_FUNC_NAMES = r"sqrt|sin|cos|tan|log|factorial|gcd|binomial|pi"
_MATH_TOKEN = rf"(?:(?:{_MATH_FUNC_NAMES})\b|\d+(?:\.\d+)?|(?<![A-Za-z_])[A-Za-z](?![A-Za-z_]))"
_MATH_EXPR = (
    rf"(?:[\-+(]\s*)*{_MATH_TOKEN}"
    rf"(?:\s*(?:\*\*|[+\-*/^])\s*(?:[\-+(]\s*)*{_MATH_TOKEN}|\s*\))*"
)
_EQUATION_RE = re.compile(
    rf"(?<![!<>=A-Za-z0-9_])({_MATH_EXPR})\s*(==|=)\s*({_MATH_EXPR})(?![=A-Za-z0-9_])"
)
_MATH_OPERATORS = ("+", "-", "*", "/", "^", "sqrt", "sin", "cos", "tan", "log", "factorial", "gcd", "binomial")

_PRIMARY_TOOL_ARG: Dict[str, str] = {
    "sympy_calc": "expression",
    "z3_solve": "smt2_or_equations",
    "python_sandbox": "code",
    "hipporag_query": "query",
}
_SECONDARY_TOOL_ARG: Dict[str, str] = {
    "sympy_calc": "solve_for",
    "z3_solve": "variables",
}

_ERROR_PREFIXES = (
    "SANDBOX_ERROR",
    "SANDBOX_TIMEOUT",
    "TOOL_ERROR",
    "ERROR:",
    "UNSAT",
    "UNKNOWN",
)


@torch.no_grad()
def clone_past_key_values(cache: Any) -> Any:
    """
    Deeply clones KV / hybrid Gated DeltaNet + Full Attention caches so sibling
    counterfactual tree rollouts never mutate each other's cache or the root cache.

    Supports:
      - `None`
      - `torch.Tensor` (`.detach().clone()`)
      - Nested `tuple` / `NamedTuple` / `list` / `dict` of tensors
      - Hugging Face `DynamicCache` and hybrid `Qwen3_5MoeDynamicCache` objects
        (`copy.deepcopy(cache)` under `torch.no_grad()`).
    """
    if cache is None:
        return None
    if isinstance(cache, torch.Tensor):
        return cache.detach().clone()
    if isinstance(cache, tuple):
        cloned = tuple(clone_past_key_values(item) for item in cache)
        if hasattr(cache, "_fields"):
            return type(cache)(*cloned)
        return cloned
    if isinstance(cache, list):
        return [clone_past_key_values(item) for item in cache]
    if isinstance(cache, dict):
        return {k: clone_past_key_values(v) for k, v in cache.items()}
    return copy.deepcopy(cache)


@dataclass
class TreeBranchCandidate:
    """Single counterfactual lookahead trajectory scored by InformationGainTreeVerifier."""

    token_ids: List[int]
    initial_free_energy: float
    terminal_free_energy: float
    info_gain: float
    ghost_unhandled_penalty: float
    verifier_bonus: float
    score: float
    verified_tool_calls: List[Dict[str, Any]]
    verification_status: str
    terminal_past_key_values: Any = None
    terminal_mtp_logits: Optional[torch.Tensor] = None
    terminal_hidden_state: Optional[torch.Tensor] = None
    first_token_logprob: float = 0.0
    terminal_logits: Optional[torch.Tensor] = None


@dataclass
class TreeSearchResult:
    """Result returned by `InformationGainTreeVerifier.search(...)`."""

    winning_branch: TreeBranchCandidate
    branches: List[TreeBranchCandidate]
    initial_free_energy: float
    branch_budget: int
    lookahead_tokens: int


def _default_byte_decode(token_ids: Sequence[int]) -> str:
    printable = bytes(int(t) for t in token_ids if 9 <= int(t) <= 126)
    return printable.decode("ascii", errors="ignore")


def _mask_span(text: str, start: int, end: int) -> str:
    return text[:start] + (" " * (end - start)) + text[end:]


def _balance_outer_parens(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and s.count("(") > s.count(")"):
        s = s[1:].strip()
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1].strip()
    return s


def _extract_call_tags(text: str) -> List[Tuple[str, str, int, int]]:
    """
    Scans for `<CALL:tool_name(...)>` tags while respecting quotes and nested parentheses.
    Returns list of `(tool_name, raw_arg_str, start_idx, end_idx)`.
    """
    found: List[Tuple[str, str, int, int]] = []
    pos = 0
    n = len(text)
    while pos < n:
        match = _CALL_START_RE.search(text, pos)
        if match is None:
            break
        tool_name = match.group(1)
        arg_start = match.end()
        depth = 1
        in_quote: Optional[str] = None
        escaped = False
        idx = arg_start
        closed_at: Optional[int] = None

        while idx < n:
            ch = text[idx]
            if escaped:
                escaped = False
                idx += 1
                continue
            if in_quote is not None:
                if ch == "\\":
                    escaped = True
                elif ch == in_quote:
                    in_quote = None
                idx += 1
                continue

            if ch in ("'", '"'):
                in_quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    if idx + 1 < n and text[idx + 1] == ">":
                        closed_at = idx
                        break
                    # Unmatched `)` not followed by `>` — abort this candidate tag
                    break
            idx += 1

        if closed_at is not None:
            raw_args = text[arg_start:closed_at].strip()
            end_idx = closed_at + 2
            found.append((tool_name, raw_args, match.start(), end_idx))
            pos = end_idx
        else:
            pos = match.end()
    return found


def _parse_call_tag_kwargs(tool_name: str, raw_args: str) -> Dict[str, Any]:
    primary = _PRIMARY_TOOL_ARG.get(tool_name, "expression")
    secondary = _SECONDARY_TOOL_ARG.get(tool_name)
    if not raw_args:
        return {}

    try:
        parsed = ast.parse(f"_call({raw_args})", mode="eval")
        call_node = parsed.body
        if isinstance(call_node, ast.Call):
            kwargs: Dict[str, Any] = {}
            all_literal = True
            for i, arg_node in enumerate(call_node.args):
                try:
                    val = ast.literal_eval(arg_node)
                except Exception:
                    all_literal = False
                    break
                if i == 0:
                    kwargs[primary] = val
                elif i == 1 and secondary is not None:
                    kwargs[secondary] = val
            if all_literal:
                for kw in call_node.keywords:
                    if kw.arg is None:
                        all_literal = False
                        break
                    try:
                        kwargs[kw.arg] = ast.literal_eval(kw.value)
                    except Exception:
                        all_literal = False
                        break
            if all_literal and kwargs:
                return kwargs
    except SyntaxError:
        pass

    # Fallback: treat raw text inside parens as the tool's primary string argument
    stripped = raw_args.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ("'", '"'):
        stripped = stripped[1:-1]
    return {primary: stripped}


def _output_is_zero(raw_output: str) -> bool:
    cleaned = raw_output.strip()
    if cleaned == "0":
        return True
    try:
        # Handle formats like "0.0 (approx 0)"
        head = cleaned.split("(", 1)[0].strip()
        val = float(head)
        if math.isfinite(val) and abs(val) <= 1e-9:
            return True
    except ValueError:
        pass
    try:
        expr = sp.sympify(cleaned.split("(", 1)[0].strip())
        simplified = sp.simplify(expr)
        if simplified == 0:
            return True
        if simplified.is_number and abs(float(simplified.evalf())) <= 1e-9:
            return True
    except Exception:
        pass
    return False


def _output_matches_expected(raw_output: Any, expected: Any) -> bool:
    if raw_output == expected:
        return True
    raw_str = str(raw_output).strip()
    exp_str = str(expected).strip()
    if raw_str == exp_str:
        return True
    try:
        raw_head = raw_str.split("(", 1)[0].strip()
        exp_head = exp_str.split("(", 1)[0].strip()
        if math.isclose(float(raw_head), float(exp_head), rel_tol=1e-6, abs_tol=1e-9):
            return True
    except ValueError:
        pass
    try:
        diff = sp.simplify(
            sp.sympify(raw_str.split("(", 1)[0].strip()) - sp.sympify(exp_str.split("(", 1)[0].strip())
        )
        if diff == 0:
            return True
    except Exception:
        pass
    return False


def _evaluate_tool_pass(tool_name: str, raw_output: Any, expected: Any = None, has_expected: bool = False) -> bool:
    out_str = str(raw_output).strip()
    upper = out_str.upper()
    if any(upper.startswith(prefix) for prefix in _ERROR_PREFIXES):
        return False
    if "TOOL_ERROR" in upper or "SANDBOX_ERROR" in upper or "SANDBOX_TIMEOUT" in upper:
        return False

    if has_expected:
        return _output_matches_expected(raw_output, expected)

    if tool_name == "z3_solve":
        return upper.startswith("SAT")
    if tool_name == "sympy_calc":
        return out_str != "False"
    return True


def _infer_python_expr(tool_name: str, kwargs: Dict[str, Any]) -> Optional[str]:
    if tool_name == "sympy_calc" and "expression" in kwargs:
        return str(kwargs["expression"])
    return None


def _unpack_step_output(
    step_out: Any,
) -> Tuple[torch.Tensor, Optional[Any], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Normalizes outputs returned by `model_step_fn(step_input_ids, branch_pkv)` across:
      - 4-tuple `(logits, past_key_values, mtp_logits, hidden_state)`
      - 3-tuple `(logits, past_key_values, mtp_logits)`
      - 2-tuple `(logits, past_key_values)`
      - `dict` (`{"logits": ..., "past_key_values"/"cache": ..., "mtp_logits": ..., "hidden_states": ...}`)
      - Hugging Face `CausalLMOutputWithPast` / model output objects
      - bare `torch.Tensor` (`logits`)
    """
    if isinstance(step_out, torch.Tensor):
        return step_out, None, None, None

    if isinstance(step_out, tuple):
        n = len(step_out)
        if n == 0:
            raise ValueError("model_step_fn returned an empty tuple.")
        logits = step_out[0]
        pkv = step_out[1] if n >= 2 else None
        mtp_logits = step_out[2] if n >= 3 else None
        hidden = step_out[3] if n >= 4 else None
        if isinstance(hidden, (tuple, list)) and hidden:
            hidden = hidden[-1]
        if not isinstance(hidden, torch.Tensor):
            hidden = None
        return logits, pkv, mtp_logits, hidden

    if isinstance(step_out, dict):
        logits = step_out["logits"]
        pkv = step_out.get("cache")
        if pkv is None:
            pkv = step_out.get("past_key_values")
        mtp_logits = step_out.get("mtp_logits")
        hidden = step_out.get("hidden_states")
        if isinstance(hidden, (tuple, list)) and hidden:
            hidden = hidden[-1]
        if not isinstance(hidden, torch.Tensor):
            hidden = None
        return logits, pkv, mtp_logits, hidden

    logits = step_out.logits
    pkv = getattr(step_out, "cache", None)
    if pkv is None:
        pkv = getattr(step_out, "past_key_values", None)
    mtp_logits = getattr(step_out, "mtp_logits", None)
    hidden = getattr(step_out, "hidden_states", None)
    if isinstance(hidden, (tuple, list)) and hidden:
        hidden = hidden[-1]
    if not isinstance(hidden, torch.Tensor):
        hidden = None
    return logits, pkv, mtp_logits, hidden


class InformationGainTreeVerifier:
    """
    System 2 Counterfactual Information-Gain Tree Search & Deterministic Verifier.

    Branches over the top-`B` next tokens using isolated clones of KV / Gated DeltaNet
    caches (`clone_past_key_values`), rolls out greedy lookahead trajectories while
    tracking ACC Ghost-Receptor penalties and `NEXTN` variational free-energy reduction,
    and scores every branch with deterministic `McpHotToolRegistry` verification:

        score = (F_initial - F_terminal) - ghost_unhandled_penalty + verifier_bonus_signed
    """

    def __init__(
        self,
        registry: McpHotToolRegistry,
        acc: AccGhostMonitor,
        mtp: MtpFreeEnergyMonitor,
        *,
        branch_budget: int = 4,
        lookahead_tokens: int = 6,
        ghost_penalty_weight: float = 1.0,
        verifier_bonus: float = 5.0,
        branch_text_decoder: Optional[Callable[[List[int]], str]] = None,
        branch_verifier_extractor: Optional[BranchVerifierExtractor] = None,
    ) -> None:
        if branch_budget < 1:
            raise ValueError("branch_budget must be >= 1.")
        if lookahead_tokens < 1:
            raise ValueError("lookahead_tokens must be >= 1.")
        if ghost_penalty_weight < 0.0:
            raise ValueError("ghost_penalty_weight must be >= 0.")
        if verifier_bonus < 0.0:
            raise ValueError("verifier_bonus must be >= 0.")

        self.registry = registry
        self.acc = acc
        self.mtp = mtp
        self.branch_budget = int(branch_budget)
        self.lookahead_tokens = int(lookahead_tokens)
        self.ghost_penalty_weight = float(ghost_penalty_weight)
        self.verifier_bonus = float(verifier_bonus)
        self.branch_text_decoder = branch_text_decoder
        self.branch_verifier_extractor = branch_verifier_extractor

    def _decode_tokens(self, token_ids: List[int]) -> str:
        if self.branch_text_decoder is not None:
            return str(self.branch_text_decoder(token_ids))
        return _default_byte_decode(token_ids)

    def _extract_equations(self, text: str, min_end_offset: int = 0) -> List[Tuple[str, str]]:
        equations: List[Tuple[str, str]] = []
        for match in _EQUATION_RE.finditer(text):
            if match.end() <= min_end_offset:
                continue
            lhs = _balance_outer_parens(match.group(1)).replace("^", "**")
            rhs = _balance_outer_parens(match.group(3)).replace("^", "**")
            if not lhs or not rhs:
                continue
            # Require an arithmetic operator/function on at least one side so plain
            # assignments like `x = 5` aren't misclassified as falsified assertions.
            if not any(op in lhs or op in rhs for op in _MATH_OPERATORS):
                continue
            equations.append((lhs, rhs))
        return equations

    def _run_custom_verifier_specs(
        self,
        specs: Sequence[BranchVerifierSpec],
    ) -> Tuple[float, str, List[Dict[str, Any]]]:
        if not specs:
            return 0.0, "unverified", []

        verified_calls: List[Dict[str, Any]] = []
        all_passed = True
        for spec in specs:
            if len(spec) == 3:
                tool_name, raw_kwargs, expected = spec
                has_expected = True
            elif len(spec) == 2:
                tool_name, raw_kwargs = spec
                expected = None
                has_expected = False
            else:
                raise TypeError(
                    "branch_verifier_extractor items must be (tool_name, kwargs) or (tool_name, kwargs, expected)."
                )
            tool_kwargs = dict(raw_kwargs)
            try:
                raw_output = self.registry.call(tool_name, **tool_kwargs)
            except Exception:
                all_passed = False
                continue

            if _evaluate_tool_pass(tool_name, raw_output, expected=expected, has_expected=has_expected):
                verified_calls.append(
                    {
                        "tool_name": tool_name,
                        "kwargs": tool_kwargs,
                        "output": str(raw_output),
                        "python_expr": _infer_python_expr(tool_name, tool_kwargs),
                    }
                )
            else:
                all_passed = False

        if all_passed:
            return +self.verifier_bonus, "verified", verified_calls
        return -self.verifier_bonus, "falsified", verified_calls

    def _verify_branch(
        self,
        branch_token_ids: List[int],
        root_context_list: List[int],
    ) -> Tuple[float, str, List[Dict[str, Any]]]:
        branch_text = self._decode_tokens(branch_token_ids)

        if self.branch_verifier_extractor is not None:
            extracted = self.branch_verifier_extractor(list(branch_token_ids), branch_text)
            if extracted is not None:
                return self._run_custom_verifier_specs(extracted)

        verified_calls: List[Dict[str, Any]] = []
        checks_run = 0
        all_passed = True

        masked_text = branch_text

        # (b) Explicit `<CALL:sympy_calc(...)>`, `<CALL:z3_solve(...)>`, `<CALL:python_sandbox(...)>` tags
        call_tags = _extract_call_tags(masked_text)
        for tool_name, raw_args, start, end in call_tags:
            masked_text = _mask_span(masked_text, start, end)
            tool_kwargs = _parse_call_tag_kwargs(tool_name, raw_args)
            checks_run += 1
            try:
                raw_output = self.registry.call(tool_name, **tool_kwargs)
            except Exception:
                all_passed = False
                continue
            if _evaluate_tool_pass(tool_name, raw_output):
                verified_calls.append(
                    {
                        "tool_name": tool_name,
                        "kwargs": tool_kwargs,
                        "output": str(raw_output),
                        "python_expr": _infer_python_expr(tool_name, tool_kwargs),
                    }
                )
            else:
                all_passed = False

        # (c1) Python fenced snippets -> execute via `python_sandbox`
        for match in list(_PYTHON_FENCE_RE.finditer(masked_text)):
            snippet = match.group(1).strip()
            masked_text = _mask_span(masked_text, match.start(), match.end())
            if not snippet:
                continue
            checks_run += 1
            tool_kwargs = {"code": snippet}
            try:
                raw_output = self.registry.call("python_sandbox", **tool_kwargs)
            except Exception:
                all_passed = False
                continue
            if _evaluate_tool_pass("python_sandbox", raw_output):
                verified_calls.append(
                    {
                        "tool_name": "python_sandbox",
                        "kwargs": tool_kwargs,
                        "output": str(raw_output),
                        "python_expr": snippet,
                    }
                )
            else:
                all_passed = False

        # (c2) Standalone `assert ...` statements -> execute via `python_sandbox`
        assert_matches = list(_ASSERT_LINE_RE.finditer(masked_text))
        if assert_matches:
            assert_lines: List[str] = []
            for match in assert_matches:
                assert_lines.append(match.group(0).strip())
                masked_text = _mask_span(masked_text, match.start(), match.end())
            code = "\n".join(assert_lines)
            checks_run += 1
            tool_kwargs = {"code": code}
            try:
                raw_output = self.registry.call("python_sandbox", **tool_kwargs)
            except Exception:
                all_passed = False
            else:
                if _evaluate_tool_pass("python_sandbox", raw_output):
                    verified_calls.append(
                        {
                            "tool_name": "python_sandbox",
                            "kwargs": tool_kwargs,
                            "output": str(raw_output),
                            "python_expr": code,
                        }
                    )
                else:
                    all_passed = False

        # (a) Arithmetic/algebraic equality assertions like `17 * 19 = 323` or `17 * 19 == 399`
        equations = self._extract_equations(masked_text)
        if not equations and checks_run == 0 and root_context_list:
            # Handle equations split across the prompt/branch boundary (e.g. prompt="17 * 19 = ", branch="323")
            root_tail_ids = root_context_list[-64:]
            root_tail_text = self._decode_tokens(root_tail_ids)
            if root_tail_text:
                combined_text = root_tail_text + branch_text
                equations = self._extract_equations(combined_text, min_end_offset=len(root_tail_text))

        for lhs, rhs in equations:
            diff_expr = f"({lhs}) - ({rhs})"
            tool_kwargs = {"expression": diff_expr}
            checks_run += 1
            try:
                raw_output = str(self.registry.call("sympy_calc", **tool_kwargs))
            except Exception:
                all_passed = False
                continue

            if _output_is_zero(raw_output):
                verified_calls.append(
                    {
                        "tool_name": "sympy_calc",
                        "kwargs": tool_kwargs,
                        "output": raw_output,
                        "python_expr": diff_expr,
                    }
                )
            else:
                all_passed = False

        if checks_run == 0:
            return 0.0, "unverified", verified_calls
        if all_passed:
            return +self.verifier_bonus, "verified", verified_calls
        return -self.verifier_bonus, "falsified", verified_calls

    @torch.no_grad()
    def search(
        self,
        model_step_fn: Callable[[torch.Tensor, Any], Any],
        root_context_ids: Union[torch.Tensor, Sequence[int]],
        initial_logits: torch.Tensor,
        initial_past_key_values: Any = None,
        initial_mtp_logits: Optional[torch.Tensor] = None,
        initial_hidden_state: Optional[torch.Tensor] = None,
        initial_free_energy: Optional[float] = None,
        branch_budget: Optional[int] = None,
        lookahead_tokens: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        use_cache: bool = True,
    ) -> TreeSearchResult:
        """
        Executes counterfactual tree search over the top-`B` first-token candidates
        and returns a `TreeSearchResult` containing the highest-scoring branch and all
        scored sibling candidates.
        """
        eff_budget = self.branch_budget if branch_budget is None else int(branch_budget)
        eff_lookahead = self.lookahead_tokens if lookahead_tokens is None else int(lookahead_tokens)
        if eff_budget < 1:
            raise ValueError("branch_budget must be >= 1.")
        if eff_lookahead < 1:
            raise ValueError("lookahead_tokens must be >= 1.")

        device = initial_logits.device
        if isinstance(root_context_ids, torch.Tensor):
            root_tensor = root_context_ids.to(device=device, dtype=torch.long)
            if root_tensor.ndim == 1:
                root_tensor = root_tensor.unsqueeze(0)
            elif root_tensor.ndim != 2 or root_tensor.shape[0] != 1:
                raise ValueError("root_context_ids must have shape [seq_len] or [1, seq_len].")
        else:
            root_tensor = torch.tensor([list(root_context_ids)], dtype=torch.long, device=device)

        root_context_list = root_tensor[0].tolist()

        if initial_free_energy is None:
            init_fe = float(self.mtp.measure(initial_logits, initial_mtp_logits).variational_surprise)
        else:
            init_fe = float(initial_free_energy)

        last_logits = initial_logits.reshape(-1, initial_logits.shape[-1])[-1].float()
        vocab_size = int(last_logits.shape[-1])
        actual_budget = min(eff_budget, vocab_size)

        log_probs = F.log_softmax(last_logits, dim=-1)
        top_logprobs, top_token_ids = torch.topk(log_probs, k=actual_budget, dim=-1)

        branches: List[TreeBranchCandidate] = []
        try:
            for b_idx in range(actual_budget):
                first_tok = int(top_token_ids[b_idx].item())
                first_lp = float(top_logprobs[b_idx].item())

                branch_tokens: List[int] = [first_tok]
                branch_pkv = (
                    clone_past_key_values(initial_past_key_values)
                    if use_cache and initial_past_key_values is not None
                    else None
                )
                branch_prev_mtp = initial_mtp_logits
                branch_terminal_logits = initial_logits
                branch_terminal_mtp = initial_mtp_logits
                branch_terminal_hidden = initial_hidden_state
                ghost_unhandled_penalty = 0.0
                terminal_fe = init_fe

                current_tok = first_tok
                for step_idx in range(eff_lookahead):
                    self.acc.reset_step()

                    if use_cache and branch_pkv is not None:
                        step_input_ids = torch.tensor([[current_tok]], dtype=torch.long, device=device)
                    else:
                        branch_tensor = torch.tensor([branch_tokens], dtype=torch.long, device=device)
                        step_input_ids = torch.cat([root_tensor, branch_tensor], dim=1)

                    step_out = model_step_fn(step_input_ids, branch_pkv if use_cache else None)
                    step_logits, new_pkv, step_mtp, step_hidden = _unpack_step_output(step_out)

                    if use_cache:
                        branch_pkv = new_pkv
                    else:
                        branch_pkv = None

                    alarm = self.acc.evaluate_alarm()
                    if alarm.kind != AlarmKind.NONE:
                        ghost_unhandled_penalty += self.ghost_penalty_weight * max(
                            float(alarm.epistemic_hunger),
                            0.25,
                        )

                    step_fe = self.mtp.measure(step_logits, branch_prev_mtp)
                    terminal_fe = float(step_fe.variational_surprise)
                    branch_terminal_logits = step_logits
                    branch_terminal_mtp = step_mtp
                    if step_hidden is not None:
                        branch_terminal_hidden = step_hidden
                    branch_prev_mtp = step_mtp

                    if eos_token_id is not None and current_tok == eos_token_id:
                        break
                    if step_idx + 1 >= eff_lookahead:
                        break

                    next_tok = int(torch.argmax(step_logits[:, -1, :], dim=-1).item())
                    branch_tokens.append(next_tok)
                    current_tok = next_tok

                info_gain = init_fe - terminal_fe
                verifier_bonus_signed, verification_status, verified_tool_calls = self._verify_branch(
                    branch_tokens,
                    root_context_list,
                )
                score = info_gain - ghost_unhandled_penalty + verifier_bonus_signed

                branches.append(
                    TreeBranchCandidate(
                        token_ids=branch_tokens,
                        initial_free_energy=init_fe,
                        terminal_free_energy=terminal_fe,
                        info_gain=info_gain,
                        ghost_unhandled_penalty=ghost_unhandled_penalty,
                        verifier_bonus=verifier_bonus_signed,
                        score=score,
                        verified_tool_calls=verified_tool_calls,
                        verification_status=verification_status,
                        terminal_past_key_values=branch_pkv,
                        terminal_mtp_logits=branch_terminal_mtp,
                        terminal_hidden_state=branch_terminal_hidden,
                        first_token_logprob=first_lp,
                        terminal_logits=branch_terminal_logits,
                    )
                )
        finally:
            self.acc.reset_step()

        winning_branch = max(branches, key=lambda cand: (cand.score, cand.first_token_logprob))
        return TreeSearchResult(
            winning_branch=winning_branch,
            branches=branches,
            initial_free_energy=init_fe,
            branch_budget=actual_budget,
            lookahead_tokens=eff_lookahead,
        )


# ---------------------------------------------------------------------------
# Phase-2 Track B: PooledEvolutionarySynthesizer (Two-Tier Lexicographic + REX AST Recombination)
# ---------------------------------------------------------------------------


def compute_ast_complexity(source: str) -> int:
    """Counts total AST nodes of a Python source string (returns 10**6 on syntax error)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 1_000_000
    return sum(1 for _ in ast.walk(tree))


@dataclass
class EvolutionaryCandidate:
    """Single synthesized program candidate in ``PooledEvolutionarySynthesizer``."""

    candidate_id: str
    source: str
    exact_cases_passed: int
    total_cases: int
    fine_grained_score: float
    ast_complexity: int
    case_passes: Tuple[bool, ...]
    parent_ids: Tuple[str, ...] = ()
    origin: str = "seed"

    @property
    def fitness(self) -> Tuple[int, float, int]:
        """Two-tier lexicographic fitness: ``(exact_cases_passed, fine_grained_score, -ast_complexity)``."""
        return (int(self.exact_cases_passed), round(float(self.fine_grained_score), 6), -int(self.ast_complexity))


@dataclass
class EvolutionarySynthesisResult:
    best: EvolutionaryCandidate
    pool: List[EvolutionaryCandidate]
    generations_run: int
    recombinations_attempted: int
    recombinations_accepted: int


def rex_union_coverage(passes_a: Sequence[bool], passes_b: Sequence[bool]) -> float:
    """
    SOAR/REX complementary test-unit union coverage:
    ``cov(P_A, P_B) = (1/m) * sum_j I[pass_j(P_A) or pass_j(P_B)]``.
    """
    m = min(len(passes_a), len(passes_b))
    if m == 0:
        return 0.0
    return sum(1 for a, b in zip(passes_a[:m], passes_b[:m]) if (a or b)) / float(m)


def select_complementary_parent_pairs(
    pool: Sequence[EvolutionaryCandidate],
    *,
    top_k: int = 4,
) -> List[Tuple[EvolutionaryCandidate, EvolutionaryCandidate, float]]:
    """
    Identifies complementary parent pairs ``(P_A, P_B)`` maximizing union test-case
    coverage ``pass(P_A) | pass(P_B)`` and complementary gain over either parent alone.
    """
    scored_pairs: List[Tuple[float, float, int, int, EvolutionaryCandidate, EvolutionaryCandidate]] = []
    n = len(pool)
    for i in range(n):
        pa = pool[i]
        cov_a = sum(1 for ok in pa.case_passes if ok) / max(len(pa.case_passes), 1)
        for j in range(i + 1, n):
            pb = pool[j]
            if pa.source == pb.source:
                continue
            cov_b = sum(1 for ok in pb.case_passes if ok) / max(len(pb.case_passes), 1)
            union_cov = rex_union_coverage(pa.case_passes, pb.case_passes)
            gain = union_cov - max(cov_a, cov_b)
            scored_pairs.append(
                (
                    round(union_cov, 6),
                    round(gain, 6),
                    -(pa.ast_complexity + pb.ast_complexity),
                    -i,
                    pa,
                    pb,
                )
            )
    scored_pairs.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    return [(pa, pb, union_cov) for union_cov, _gain, _c, _i, pa, pb in scored_pairs[: max(1, int(top_k))]]


def _namespace_module_functions(
    source: str,
    prefix: str,
    preferred_name: Optional[str] = None,
) -> Optional[Tuple[List[ast.FunctionDef], str]]:
    """
    Parses ``source``, namespaces every top-level ``FunctionDef`` (and internal calls
    between them) with ``prefix`` to prevent name collisions or accidental recursion
    across multi-generation AST recombinations, and returns ``(funcs, entry_fn_name)``.
    """
    try:
        mod = ast.parse(source)
    except SyntaxError:
        return None
    funcs = [copy.deepcopy(n) for n in mod.body if isinstance(n, ast.FunctionDef)]
    if not funcs:
        return None

    local_names = {fn.name for fn in funcs}
    rename_map = {name: f"{prefix}{name}" for name in local_names}

    entry_orig = funcs[-1].name
    if preferred_name is not None and preferred_name in local_names:
        entry_orig = preferred_name

    for fn in funcs:
        fn.name = rename_map[fn.name]
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and node.id in rename_map:
                node.id = rename_map[node.id]
    return funcs, rename_map[entry_orig]


def recombine_ast_guard_branch(
    source_a: str,
    source_b: str,
    predicate_expr: str,
    *,
    entry_name: str = "solve",
    arg_name: str = "x",
) -> Optional[str]:
    """
    Synthesizes an AST-recombined guard-branched child:
    ``if <predicate_expr>: return _a_entry(x) else: return _b_entry(x)``,
    safely namespacing all helper definitions from both parents.
    """
    ns_a = _namespace_module_functions(source_a, "_ga_", preferred_name=entry_name)
    ns_b = _namespace_module_functions(source_b, "_gb_", preferred_name=entry_name)
    if ns_a is None or ns_b is None:
        return None
    funcs_a, entry_a = ns_a
    funcs_b, entry_b = ns_b
    try:
        pred_ast = ast.parse(predicate_expr, mode="eval").body
    except SyntaxError:
        return None

    dispatch_fn = ast.FunctionDef(
        name=entry_name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=arg_name)],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        ),
        body=[
            ast.If(
                test=pred_ast,
                body=[
                    ast.Return(
                        value=ast.Call(
                            func=ast.Name(id=entry_a, ctx=ast.Load()),
                            args=[ast.Name(id=arg_name, ctx=ast.Load())],
                            keywords=[],
                        )
                    )
                ],
                orelse=[
                    ast.Return(
                        value=ast.Call(
                            func=ast.Name(id=entry_b, ctx=ast.Load()),
                            args=[ast.Name(id=arg_name, ctx=ast.Load())],
                            keywords=[],
                        )
                    )
                ],
            )
        ],
        decorator_list=[],
        returns=None,
    )
    mod = ast.Module(body=funcs_a + funcs_b + [dispatch_fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    return ast.unparse(mod)


def recombine_ast_pipeline(
    source_a: str,
    source_b: str,
    *,
    entry_name: str = "solve",
    arg_name: str = "x",
) -> Optional[str]:
    """
    Synthesizes an AST-recombined pipeline composition child ``P_B(P_A(x))``,
    safely namespacing all helper definitions from both parents.
    """
    ns_a = _namespace_module_functions(source_a, "_pa_", preferred_name=entry_name)
    ns_b = _namespace_module_functions(source_b, "_pb_", preferred_name=entry_name)
    if ns_a is None or ns_b is None:
        return None
    funcs_a, entry_a = ns_a
    funcs_b, entry_b = ns_b

    dispatch_fn = ast.FunctionDef(
        name=entry_name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=arg_name)],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        ),
        body=[
            ast.Return(
                value=ast.Call(
                    func=ast.Name(id=entry_b, ctx=ast.Load()),
                    args=[
                        ast.Call(
                            func=ast.Name(id=entry_a, ctx=ast.Load()),
                            args=[ast.Name(id=arg_name, ctx=ast.Load())],
                            keywords=[],
                        )
                    ],
                    keywords=[],
                )
            )
        ],
        decorator_list=[],
        returns=None,
    )
    mod = ast.Module(body=funcs_a + funcs_b + [dispatch_fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    return ast.unparse(mod)


def recombine_multi_func_modules(
    base_source: str,
    source_a: str,
    source_b: str,
) -> List[str]:
    """
    Recombines two mutated multi-function Python modules ``source_a`` and ``source_b``
    relative to ``base_source`` at the function-AST and statement-AST level so independent
    bug fixes in different functions (or different statements of the same function) merge cleanly!
    """
    try:
        base_mod = ast.parse(base_source)
        mod_a = ast.parse(source_a)
        mod_b = ast.parse(source_b)
    except SyntaxError:
        return []

    base_funcs = {n.name: n for n in base_mod.body if isinstance(n, ast.FunctionDef)}
    funcs_a = {n.name: n for n in mod_a.body if isinstance(n, ast.FunctionDef)}
    funcs_b = {n.name: n for n in mod_b.body if isinstance(n, ast.FunctionDef)}
    if set(base_funcs.keys()) != set(funcs_a.keys()) or set(base_funcs.keys()) != set(funcs_b.keys()):
        return []

    merged_body: List[ast.stmt] = []
    any_merged = False
    for node in base_mod.body:
        if not isinstance(node, ast.FunctionDef):
            merged_body.append(copy.deepcopy(node))
            continue
        name = node.name
        s_base = ast.unparse(base_funcs[name])
        s_a = ast.unparse(funcs_a[name])
        s_b = ast.unparse(funcs_b[name])
        if s_a != s_base and s_b == s_base:
            merged_body.append(copy.deepcopy(funcs_a[name]))
            any_merged = True
        elif s_b != s_base and s_a == s_base:
            merged_body.append(copy.deepcopy(funcs_b[name]))
            any_merged = True
        elif s_a != s_base and s_b != s_base and s_a != s_b:
            # Statement-level merge within the same function when two parents edited different statements
            fa_copy = copy.deepcopy(funcs_a[name])
            fb_copy = copy.deepcopy(funcs_b[name])
            fbase = base_funcs[name]
            if len(fbase.body) == len(fa_copy.body) == len(fb_copy.body):
                new_stmts: List[ast.stmt] = []
                for sb, sa, sc in zip(fbase.body, fa_copy.body, fb_copy.body):
                    ub, ua, uc = ast.unparse(sb), ast.unparse(sa), ast.unparse(sc)
                    if ua != ub and uc == ub:
                        new_stmts.append(sa)
                    elif uc != ub and ua == ub:
                        new_stmts.append(sc)
                    elif ua != ub and uc != ub and isinstance(sa, ast.For) and isinstance(sc, ast.For) and isinstance(sb, ast.For):
                        # Merge independent edits inside loop body (e.g. if-test vs if-body)
                        if len(sb.body) == len(sa.body) == len(sc.body):
                            loop_body: List[ast.stmt] = []
                            for lb, la, lc in zip(sb.body, sa.body, sc.body):
                                if ast.unparse(la) != ast.unparse(lb) and ast.unparse(lc) == ast.unparse(lb):
                                    loop_body.append(la)
                                elif ast.unparse(lc) != ast.unparse(lb) and ast.unparse(la) == ast.unparse(lb):
                                    loop_body.append(lc)
                                elif isinstance(lb, ast.If) and isinstance(la, ast.If) and isinstance(lc, ast.If):
                                    merged_if = copy.deepcopy(la)
                                    if ast.unparse(la.test) == ast.unparse(lb.test) and ast.unparse(lc.test) != ast.unparse(lb.test):
                                        merged_if.test = copy.deepcopy(lc.test)
                                    if ast.unparse(la.body) == ast.unparse(lb.body) and ast.unparse(lc.body) != ast.unparse(lb.body):
                                        merged_if.body = copy.deepcopy(lc.body)
                                    loop_body.append(merged_if)
                                else:
                                    loop_body.append(la)
                            sa.body = loop_body
                        new_stmts.append(sa)
                    else:
                        new_stmts.append(sa)
                fa_copy.body = new_stmts
                merged_body.append(fa_copy)
                any_merged = True
            else:
                merged_body.append(fa_copy)
        else:
            merged_body.append(copy.deepcopy(node))

    if not any_merged:
        return []
    merged_mod = ast.Module(body=merged_body, type_ignores=[])
    ast.fix_missing_locations(merged_mod)
    out = ast.unparse(merged_mod)
    if out in {base_source, source_a, source_b}:
        return []
    return [out]


def _safe_exec_repair_smoke(source: str, smoke_assertions: Sequence[str]) -> Tuple[int, Tuple[bool, ...], float]:
    """Executes candidate Python module against public smoke assertions in a restricted namespace."""
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return 0, tuple(False for _ in smoke_assertions), 0.0

    safe_builtins = {
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
        "enumerate": enumerate, "float": float, "int": int, "len": len,
        "list": list, "max": max, "min": min, "range": range, "reversed": reversed,
        "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
        "zip": zip, "AssertionError": AssertionError,
    }
    ns: Dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        exec(compile(tree, "<repair_cand>", "exec"), ns, ns)
    except Exception:
        return 0, tuple(False for _ in smoke_assertions), 0.0

    passes: List[bool] = []
    for stmt in smoke_assertions:
        try:
            exec(compile(stmt, "<smoke_assert>", "exec"), ns, ns)
            passes.append(True)
        except Exception:
            passes.append(False)
    n_pass = sum(1 for ok in passes if ok)
    fine = n_pass / max(len(smoke_assertions), 1)
    return n_pass, tuple(passes), fine


def _generate_general_ast_mutations(buggy_source: str) -> List[str]:
    """
    Generates single-edit principled Python AST repair mutations:
      - Comparison operator flips (``<`` <-> ``<=``, ``>`` <-> ``>=``, ``<`` <-> ``>``)
      - Builtin aggregation swaps (``min`` <-> ``max``)
      - Arithmetic operator swaps (``+`` <-> ``*``)
      - Adjacent statement order swaps inside ``if``/``for`` blocks
      - Loop variable subscript swaps (e.g. ``indeg[u]`` -> ``indeg[v]`` for bound loop targets)
      - Missing loop-tail flush (inserting final append matching the branch append inside a loop)
    """
    try:
        base_tree = ast.parse(buggy_source)
    except SyntaxError:
        return []

    mutated_sources: List[str] = []
    seen: set[str] = {buggy_source}

    def _record(tree: ast.Module) -> None:
        ast.fix_missing_locations(tree)
        src = ast.unparse(tree)
        if src not in seen:
            seen.add(src)
            mutated_sources.append(src)

    # 1. Comparison operator mutations
    cmp_nodes = [
        idx
        for idx, n in enumerate(ast.walk(base_tree))
        if isinstance(n, ast.Compare) and len(n.ops) == 1
    ]
    cmp_replacements: Dict[type, Tuple[type, ...]] = {
        ast.Lt: (ast.LtE, ast.Gt),
        ast.LtE: (ast.Lt, ast.GtE),
        ast.Gt: (ast.GtE, ast.Lt),
        ast.GtE: (ast.Gt, ast.LtE),
    }
    for target_idx in cmp_nodes:
        orig_node = list(ast.walk(base_tree))[target_idx]
        assert isinstance(orig_node, ast.Compare)
        for repl_cls in cmp_replacements.get(type(orig_node.ops[0]), ()):
            cloned = copy.deepcopy(base_tree)
            c_node = list(ast.walk(cloned))[target_idx]
            assert isinstance(c_node, ast.Compare)
            c_node.ops[0] = repl_cls()
            _record(cloned)

    # 2. min <-> max call swaps
    call_indices = [
        idx
        for idx, n in enumerate(ast.walk(base_tree))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"min", "max"}
    ]
    for target_idx in call_indices:
        cloned = copy.deepcopy(base_tree)
        c_node = list(ast.walk(cloned))[target_idx]
        assert isinstance(c_node, ast.Call) and isinstance(c_node.func, ast.Name)
        c_node.func.id = "max" if c_node.func.id == "min" else "min"
        _record(cloned)

    # 3. Binary + <-> * mutations on Return / Assign expressions
    binop_indices = [
        idx
        for idx, n in enumerate(ast.walk(base_tree))
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Mult))
    ]
    for target_idx in binop_indices:
        cloned = copy.deepcopy(base_tree)
        c_node = list(ast.walk(cloned))[target_idx]
        assert isinstance(c_node, ast.BinOp)
        c_node.op = ast.Mult() if isinstance(c_node.op, ast.Add) else ast.Add()
        _record(cloned)

    # 4. Statement order swaps inside If bodies (e.g. append before vs after cost computation)
    if_indices = [
        idx for idx, n in enumerate(ast.walk(base_tree)) if isinstance(n, ast.If) and len(n.body) >= 2
    ]
    for target_idx in if_indices:
        orig_if = list(ast.walk(base_tree))[target_idx]
        assert isinstance(orig_if, ast.If)
        for pos in range(len(orig_if.body) - 1):
            cloned = copy.deepcopy(base_tree)
            c_if = list(ast.walk(cloned))[target_idx]
            assert isinstance(c_if, ast.If)
            c_if.body[pos], c_if.body[pos + 1] = c_if.body[pos + 1], c_if.body[pos]
            _record(cloned)

    # 5. Loop-bound tuple target subscript swaps (e.g. `for u, v, w in edges: indeg[u] += 1` -> `indeg[v] += 1`)
    for_indices = [
        idx for idx, n in enumerate(ast.walk(base_tree)) if isinstance(n, ast.For)
    ]
    for target_idx in for_indices:
        orig_for = list(ast.walk(base_tree))[target_idx]
        assert isinstance(orig_for, ast.For)
        if isinstance(orig_for.target, ast.Tuple):
            loop_names = [e.id for e in orig_for.target.elts if isinstance(e, ast.Name)]
            if len(loop_names) >= 2:
                for stmt_pos, stmt in enumerate(orig_for.body):
                    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Subscript):
                        if isinstance(stmt.target.slice, ast.Name) and stmt.target.slice.id in loop_names:
                            cur_var = stmt.target.slice.id
                            for alt_var in loop_names:
                                if alt_var != cur_var:
                                    cloned = copy.deepcopy(base_tree)
                                    c_for = list(ast.walk(cloned))[target_idx]
                                    assert isinstance(c_for, ast.For)
                                    c_stmt = c_for.body[stmt_pos]
                                    assert isinstance(c_stmt, ast.AugAssign) and isinstance(c_stmt.target, ast.Subscript)
                                    c_stmt.target.slice = ast.Name(id=alt_var, ctx=ast.Load())
                                    _record(cloned)

    # 6. Missing loop-tail flush: if a function loops and appends inside an else-branch before returning `out`,
    #    try inserting that same append right before `return`!
    fn_indices = [idx for idx, n in enumerate(ast.walk(base_tree)) if isinstance(n, ast.FunctionDef)]
    for fn_idx in fn_indices:
        orig_fn = list(ast.walk(base_tree))[fn_idx]
        assert isinstance(orig_fn, ast.FunctionDef)
        if len(orig_fn.body) < 2 or not isinstance(orig_fn.body[-1], ast.Return):
            continue
        loop_appends: List[ast.Expr] = []
        for stmt in orig_fn.body[:-1]:
            if isinstance(stmt, ast.For):
                for sub in ast.walk(stmt):
                    if (
                        isinstance(sub, ast.Expr)
                        and isinstance(sub.value, ast.Call)
                        and isinstance(sub.value.func, ast.Attribute)
                        and sub.value.func.attr == "append"
                    ):
                        loop_appends.append(sub)
        for app_stmt in loop_appends:
            if ast.unparse(orig_fn.body[-2]) == ast.unparse(app_stmt):
                continue
            cloned = copy.deepcopy(base_tree)
            c_fn = list(ast.walk(cloned))[fn_idx]
            assert isinstance(c_fn, ast.FunctionDef)
            c_fn.body.insert(len(c_fn.body) - 1, copy.deepcopy(app_stmt))
            _record(cloned)

    return mutated_sources


def _extract_abductive_congruences(source: str, target_output: Any) -> Tuple[Optional[Tuple[int, int]], List[Tuple[int, int, int, int]]]:
    """
    Parses a pure single-arg Python function ``p(x)`` AST to extract exact modular
    branch constraints (``b = x % m`` returned at index ``i``) and linear congruences
    (``r = (a * x + b) % m`` returned at index ``i``) for fast algebraic inversion.
    """
    if not isinstance(target_output, tuple):
        return None, []
    try:
        mod = ast.parse(source)
    except SyntaxError:
        return None, []
    fn = next((n for n in mod.body if isinstance(n, ast.FunctionDef)), None)
    if fn is None or not fn.args.args:
        return None, []
    x_name = fn.args.args[0].arg

    ret_node = next((n for n in reversed(fn.body) if isinstance(n, ast.Return)), None)
    if ret_node is None or not isinstance(ret_node.value, ast.Tuple):
        return None, []
    ret_var_to_idx: Dict[str, int] = {}
    for idx, elt in enumerate(ret_node.value.elts):
        if isinstance(elt, ast.Name):
            ret_var_to_idx[elt.id] = idx

    branch_mod: Optional[Tuple[int, int]] = None
    congruences: List[Tuple[int, int, int, int]] = []  # (a, b, m, target_r)

    for stmt in fn.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            continue
        var = stmt.targets[0].id
        if var not in ret_var_to_idx:
            continue
        t_val = target_output[ret_var_to_idx[var]]
        if not isinstance(t_val, int):
            continue
        val = stmt.value
        if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Mod) and isinstance(val.right, ast.Constant) and isinstance(val.right.value, int):
            m_val = int(val.right.value)
            left = val.left
            # Pattern 1: `b = x % m`
            if isinstance(left, ast.Name) and left.id == x_name:
                branch_mod = (m_val, int(t_val))
            # Pattern 2: `r = (a * x + b) % m`
            elif isinstance(left, ast.BinOp) and isinstance(left.op, ast.Add):
                a_coeff, b_const = None, None
                for side_mul, side_c in ((left.left, left.right), (left.right, left.left)):
                    if isinstance(side_c, ast.Constant) and isinstance(side_c.value, int):
                        if isinstance(side_mul, ast.BinOp) and isinstance(side_mul.op, ast.Mult):
                            if isinstance(side_mul.left, ast.Constant) and isinstance(side_mul.right, ast.Name) and side_mul.right.id == x_name:
                                a_coeff, b_const = int(side_mul.left.value), int(side_c.value)
                            elif isinstance(side_mul.right, ast.Constant) and isinstance(side_mul.left, ast.Name) and side_mul.left.id == x_name:
                                a_coeff, b_const = int(side_mul.right.value), int(side_c.value)
                if a_coeff is not None and b_const is not None and m_val > 1:
                    congruences.append((a_coeff, b_const, m_val, int(t_val)))
    return branch_mod, congruences


def _crt_combine(r1: int, m1: int, r2: int, m2: int) -> Optional[Tuple[int, int]]:
    g = math.gcd(m1, m2)
    if (r2 - r1) % g != 0:
        return None
    lcm = (m1 // g) * m2
    inv = pow(m1 // g, -1, m2 // g)
    k = (((r2 - r1) // g) * inv) % (m2 // g)
    return (r1 + m1 * k) % lcm, lcm


class PooledEvolutionarySynthesizer:
    """
    Pooled Evolutionary Program Synthesizer with:
      1. Two-tier lexicographic fitness ``(exact_cases_passed, fine_grained_score, -ast_complexity)``
         preventing dense partial-credit gaming from displacing strictly higher exact-pass tiers.
      2. **REX Complementary Parent AST Recombination** (``flowersteam/SOAR``):
         selects parent pairs ``(P_A, P_B)`` maximizing union test-case coverage
         ``pass(P_A) | pass(P_B)`` and synthesizes AST-recombined children (guard-branched
         ``if pred(x): ... else: ...``, pipeline composition ``P_B(P_A(x))``, and multi-function
         AST crossover) subject to ``max_ast_complexity``.
      3. Clean solver hooks for ``arc_fluid_grid``, ``multi_func_code_repair``, and
         ``abductive_program_inversion``.
    """

    def __init__(
        self,
        *,
        max_pool_size: int = 48,
        max_generations: int = 4,
        max_ast_complexity: int = 450,
        complementary_pairs_per_gen: int = 6,
    ) -> None:
        self.max_pool_size = int(max_pool_size)
        self.max_generations = int(max_generations)
        self.max_ast_complexity = int(max_ast_complexity)
        self.complementary_pairs_per_gen = int(complementary_pairs_per_gen)

    def _eval_and_wrap(
        self,
        cand_id: str,
        source: str,
        evaluator: Callable[[str], Tuple[int, Tuple[bool, ...], float]],
        *,
        parent_ids: Tuple[str, ...] = (),
        origin: str = "seed",
    ) -> Optional[EvolutionaryCandidate]:
        complexity = compute_ast_complexity(source)
        if complexity > self.max_ast_complexity:
            return None
        exact, passes, fine = evaluator(source)
        return EvolutionaryCandidate(
            candidate_id=cand_id,
            source=source,
            exact_cases_passed=int(exact),
            total_cases=len(passes),
            fine_grained_score=float(fine),
            ast_complexity=complexity,
            case_passes=tuple(bool(p) for p in passes),
            parent_ids=parent_ids,
            origin=origin,
        )

    def evolve(
        self,
        seed_sources: Sequence[str],
        evaluator: Callable[[str], Tuple[int, Tuple[bool, ...], float]],
        *,
        predicates: Sequence[str] = (),
        entry_name: str = "solve",
        arg_name: str = "x",
        base_module_source: Optional[str] = None,
        allow_pipeline: bool = True,
        allow_guard_branch: bool = True,
        allow_multi_func_merge: bool = False,
    ) -> EvolutionarySynthesisResult:
        """
        Evolves a pooled archive of Python program candidates via REX complementary
        parent AST recombination and two-tier lexicographic selection.
        """
        pool: List[EvolutionaryCandidate] = []
        seen_sources: set[str] = set()
        next_id = 0

        for src in seed_sources:
            if src in seen_sources:
                continue
            seen_sources.add(src)
            cand = self._eval_and_wrap(f"c{next_id}", src, evaluator, origin="seed")
            next_id += 1
            if cand is not None:
                pool.append(cand)

        if not pool:
            raise ValueError("No valid seed candidates within max_ast_complexity.")

        pool.sort(key=lambda c: c.fitness, reverse=True)
        recomb_attempted = 0
        recomb_accepted = 0
        gens_run = 0

        for gen in range(1, self.max_generations + 1):
            gens_run = gen
            best_now = pool[0]
            if best_now.total_cases > 0 and best_now.exact_cases_passed == best_now.total_cases:
                break

            pairs = select_complementary_parent_pairs(pool, top_k=self.complementary_pairs_per_gen)
            new_children: List[EvolutionaryCandidate] = []

            for pa, pb, _union_cov in pairs:
                child_specs: List[Tuple[str, str]] = []

                if allow_guard_branch and predicates:
                    for pred_expr in predicates:
                        for first, second in ((pa.source, pb.source), (pb.source, pa.source)):
                            recomb_attempted += 1
                            src_g = recombine_ast_guard_branch(
                                first, second, pred_expr, entry_name=entry_name, arg_name=arg_name
                            )
                            if src_g is not None:
                                child_specs.append(("rex_guard_branch", src_g))

                if allow_pipeline:
                    for first, second in ((pa.source, pb.source), (pb.source, pa.source)):
                        recomb_attempted += 1
                        src_p = recombine_ast_pipeline(
                            first, second, entry_name=entry_name, arg_name=arg_name
                        )
                        if src_p is not None:
                            child_specs.append(("rex_pipeline", src_p))

                if allow_multi_func_merge and base_module_source is not None:
                    recomb_attempted += 1
                    for merged_src in recombine_multi_func_modules(base_module_source, pa.source, pb.source):
                        child_specs.append(("rex_multi_func_merge", merged_src))

                for origin, child_src in child_specs:
                    if child_src in seen_sources:
                        continue
                    seen_sources.add(child_src)
                    child = self._eval_and_wrap(
                        f"c{next_id}",
                        child_src,
                        evaluator,
                        parent_ids=(pa.candidate_id, pb.candidate_id),
                        origin=origin,
                    )
                    next_id += 1
                    if child is not None:
                        recomb_accepted += 1
                        new_children.append(child)

            if not new_children:
                break
            pool.extend(new_children)
            pool.sort(key=lambda c: c.fitness, reverse=True)
            if len(pool) > self.max_pool_size:
                pool = pool[: self.max_pool_size]

        pool.sort(key=lambda c: c.fitness, reverse=True)
        return EvolutionarySynthesisResult(
            best=pool[0],
            pool=pool,
            generations_run=gens_run,
            recombinations_attempted=recomb_attempted,
            recombinations_accepted=recomb_accepted,
        )

    # ---- Track Hook 1: Multi-Function Code Repair ----

    def solve_repair_task(self, task: Any) -> Tuple[str, float, Dict[str, Any]]:
        """
        Solves a multi-function code repair task by pooling single-edit AST mutations
        and recombining complementary partial fixes via REX multi-function AST crossover.
        """
        payload = task.payload if hasattr(task, "payload") else task
        buggy_code: str = payload["buggy_code"]
        smoke_assertions: List[str] = list(payload.get("smoke_assertions", []))

        def _eval_repair(src: str) -> Tuple[int, Tuple[bool, ...], float]:
            return _safe_exec_repair_smoke(src, smoke_assertions)

        single_muts = _generate_general_ast_mutations(buggy_code)
        seeds = [buggy_code] + single_muts

        # Use generous complexity cap relative to the module itself
        orig_cap = self.max_ast_complexity
        self.max_ast_complexity = max(orig_cap, compute_ast_complexity(buggy_code) + 120)
        try:
            # First evaluate single mutations; also seed pairwise merges of all single mutations
            # that preserve syntax and edit distinct functions/statements so 2-bug fixes with
            # zero single-bug smoke passes still enter the REX evolutionary pool!
            res = self.evolve(
                seeds,
                _eval_repair,
                base_module_source=buggy_code,
                allow_pipeline=False,
                allow_guard_branch=False,
                allow_multi_func_merge=True,
            )
            best = res.best
            if best.total_cases > 0 and best.exact_cases_passed < best.total_cases:
                # Expand pairwise REX multi-function crossover across top distinct single-edit parents
                valid_muts = [c for c in res.pool if c.source != buggy_code][:24]
                pair_children: List[str] = []
                for i in range(len(valid_muts)):
                    for j in range(i + 1, len(valid_muts)):
                        pair_children.extend(
                            recombine_multi_func_modules(buggy_code, valid_muts[i].source, valid_muts[j].source)
                        )
                if pair_children:
                    res2 = self.evolve(
                        [best.source] + pair_children,
                        _eval_repair,
                        base_module_source=buggy_code,
                        allow_pipeline=False,
                        allow_guard_branch=False,
                        allow_multi_func_merge=False,
                    )
                    if res2.best.fitness > best.fitness:
                        best = res2.best
        finally:
            self.max_ast_complexity = orig_cap

        passed_all = best.total_cases > 0 and best.exact_cases_passed == best.total_cases
        conf = 0.94 if passed_all else round(0.15 + 0.55 * best.fine_grained_score, 4)
        return best.source, conf, {
            "exact_smoke_passed": best.exact_cases_passed,
            "total_smoke": best.total_cases,
            "ast_complexity": best.ast_complexity,
            "origin": best.origin,
        }

    def make_repair_solver(
        self,
        response_cls: Optional[Callable[..., Any]] = None,
    ) -> Callable[[Any], Any]:
        """Returns a hook compatible with ``ArmstrongGauntletSolver(repair_solver=...)``."""

        def _hook(task: Any) -> Any:
            code, conf, meta = self.solve_repair_task(task)
            if response_cls is not None:
                return response_cls(
                    answer=code,
                    confidence=conf,
                    used_tools=["pooled_evolutionary_synthesizer", "rex_ast_recombination"],
                    ghost_delegated=True,
                    metadata=meta,
                )
            return code

        return _hook

    # ---- Track Hook 2: Abductive Program Inversion ----

    def solve_abductive_task(self, task: Any) -> Tuple[int, float, Dict[str, Any]]:
        """
        Solves abductive program inversion ``p(x_hat) == target_output`` over ``[lo, hi]``
        by extracting exact AST modular/CRT constraints and running guided pooled search.
        """
        payload = task.payload if hasattr(task, "payload") else task
        source: str = payload["program_source"]
        fn_name: str = payload.get("function_name", "p")
        target = payload["target_output"]
        lo, hi = int(payload["domain"][0]), int(payload["domain"][1])

        tree = ast.parse(source, mode="exec")
        ns: Dict[str, Any] = {
            "__builtins__": {"abs": abs, "min": min, "max": max, "range": range, "int": int, "tuple": tuple}
        }
        exec(compile(tree, "<abd_synth>", "exec"), ns, ns)
        fn = ns[fn_name]

        branch_mod, congruences = _extract_abductive_congruences(source, target)

        # 1. Exact algebraic CRT reduction when linear modular congruences are extracted from AST
        stride = 1
        offset = 0
        if congruences:
            cur_r, cur_m = 0, 1
            for a_c, b_c, m_c, t_r in congruences:
                if math.gcd(a_c, m_c) == 1:
                    r_i = ((t_r - b_c) * pow(a_c, -1, m_c)) % m_c
                    comb = _crt_combine(cur_r, cur_m, r_i, m_c)
                    if comb is not None:
                        cur_r, cur_m = comb
            if cur_m > 1:
                offset, stride = cur_r, cur_m

        if branch_mod is not None:
            m_b, r_b = branch_mod
            comb = _crt_combine(offset, stride, r_b, m_b)
            if comb is not None:
                offset, stride = comb

        # Align first candidate >= lo satisfying x % stride == offset
        rem = (offset - lo) % stride
        start_x = lo + rem

        best_x = start_x if start_x <= hi else lo
        best_score = -1.0
        evals = 0

        for cand_x in range(start_x, hi + 1, stride):
            evals += 1
            out = fn(cand_x)
            if out == target:
                return cand_x, 0.99, {
                    "verified_exact": True,
                    "evals": evals,
                    "stride": stride,
                }
            if isinstance(out, tuple) and isinstance(target, tuple) and len(out) == len(target):
                score = sum(1 for a, b in zip(out, target) if a == b) / float(len(target))
                if score > best_score:
                    best_score = score
                    best_x = cand_x

        return best_x, round(max(0.1, best_score * 0.4), 4), {
            "verified_exact": False,
            "evals": evals,
            "stride": stride,
        }

    def make_abductive_solver(
        self,
        response_cls: Optional[Callable[..., Any]] = None,
    ) -> Callable[[Any], Any]:
        """Returns a hook compatible with ``ArmstrongGauntletSolver(abductive_solver=...)``."""

        def _hook(task: Any) -> Any:
            x_hat, conf, meta = self.solve_abductive_task(task)
            if response_cls is not None:
                return response_cls(
                    answer=x_hat,
                    confidence=conf,
                    used_tools=["pooled_evolutionary_synthesizer", "ast_algebraic_inversion"],
                    ghost_delegated=True,
                    metadata=meta,
                )
            return x_hat

        return _hook

    # ---- Track Hook 3: ARC Fluid Grid Synthesis ----

    def make_arc_solver(
        self,
        response_cls: Optional[Callable[..., Any]] = None,
    ) -> Callable[[Any], Any]:
        """
        Returns a hook compatible with ``ArmstrongGauntletSolver(arc_solver=...)``
        combining ``GridRuleSymmetrySolver`` with pooled evolutionary scoring.
        """
        from armstrong.experimental.ephemeral_ttt import GridRuleSymmetrySolver

        sym_solver = GridRuleSymmetrySolver(use_perspective_consensus=True)
        return sym_solver.as_arc_solver(response_cls=response_cls)

