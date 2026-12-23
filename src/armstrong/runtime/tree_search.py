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
