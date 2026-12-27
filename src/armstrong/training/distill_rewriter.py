from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import re
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple
import sympy as sp

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry

if TYPE_CHECKING:
    from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate

_OBS_SPAN_RE = re.compile(
    r"<obs(?:\s+tool=(?:'[^']*'|\"[^\"]*\")|\s+[^>]*)?>.*?</obs>",
    re.DOTALL,
)
_OBS_SINGLE_QUOTE_OPEN_RE = re.compile(r"^<obs\s+tool='([^']*)'>")
_GSM8K_SPAN_RE = re.compile(r"<<([^<>=\n]+)=([^<>=\n]+)>>")
_Z3_TAG_RE = re.compile(
    r"<Z3>(.*?)</Z3>(?:[ \t]*=>[ \t]*([^\r\n]+))?",
    re.DOTALL | re.IGNORECASE,
)
_PYTHON_FENCE_RE = re.compile(
    r"```(?:python|py)(?:[ \t]*\r?\n|[ \t]+)(.*?)```(?:[ \t]*(?:\r?\n[ \t]*)?=>[ \t]*([^\r\n]+))?",
    re.DOTALL | re.IGNORECASE,
)
_BRACKET_PREFIX_RE = re.compile(r"\[(Z3|PYTHON|FACT):\s*", re.IGNORECASE)
_APPROX_SUFFIX_RE = re.compile(r"\s*\(approx\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\)\s*$")
_ASSIGNMENT_RE = re.compile(r"\b([A-Za-z_]\w*)\s*=\s*([^\s,;]+)")
_SYMPY_DICT_PAIR_RE = re.compile(r"([A-Za-z_]\w*)\s*:\s*([^,}\]]+)")
_SRC_META_RE = re.compile(r"\(src=[^)|]+(?:\s*\|\s*passage=([^)]*))?\)")
_PPR_SCORE_RE = re.compile(r"\s*\[\d+(?:\.\d+)?\]")
_FACT_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?")
_NUMERIC_TOKEN_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_THOUSANDS_NUM_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")

_FACT_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
    "were", "with",
})

_SYMPY_LOCALS: Dict[str, Any] = {
    "pi": sp.pi,
    "e": sp.E,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "log": sp.log,
    "factorial": sp.factorial,
    "gcd": sp.gcd,
    "binomial": sp.binomial,
}

_NON_FINITE_SYMPY_TOKENS = frozenset({"zoo", "nan", "oo", "-oo", "complexinfinity"})


@dataclass
class RewrittenToolCall:
    tool_name: str
    kwargs: Dict[str, Any]
    teacher_claim: Optional[str]
    verified_output: str
    verified: bool
    mismatch_reason: Optional[str] = None


@dataclass
class RewrittenTrajectory:
    original_text: str
    rewritten_text: str
    tool_calls: List[RewrittenToolCall]
    all_verified: bool
    obs_char_spans: List[Tuple[int, int]]
    rejection_reasons: List[str] = field(default_factory=list)

    def to_sft_record(self, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "text": self.rewritten_text,
            "original_text": self.original_text,
            "accepted": bool(self.all_verified),
            "all_verified": bool(self.all_verified),
            "obs_char_spans": list(self.obs_char_spans),
            "tool_calls": [asdict(tc) for tc in self.tool_calls],
            "rejection_reasons": list(self.rejection_reasons),
            "metadata": dict(metadata) if metadata is not None else {},
        }


def extract_obs_char_spans(text: str) -> List[Tuple[int, int]]:
    """
    Returns `(start, end)` character spans (inclusive start, exclusive end) for every
    `<obs ...>...</obs>` block in `text`, supporting both single-quoted and double-quoted
    `tool` attributes as well as bare `<obs>...</obs>` tags.
    """
    if not text:
        return []
    return [(m.start(), m.end()) for m in _OBS_SPAN_RE.finditer(text)]


@dataclass(frozen=True)
class _SpanMatch:
    start: int
    end: int
    kind: str  # "gsm8k", "z3", "python", "fact"
    payload: str
    claim: Optional[str]


def _scan_balanced_brackets(text: str) -> List[_SpanMatch]:
    """
    Scans `[Z3: ...]`, `[PYTHON: ...]`, and `[FACT: ...]` spans while respecting
    nested square brackets and quoted strings so Python lists like `[1, 2, 3]`
    never prematurely terminate a span.
    """
    matches: List[_SpanMatch] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _BRACKET_PREFIX_RE.search(text, pos)
        if m is None:
            break
        tag_kind = m.group(1).lower()
        body_start = m.end()
        depth = 1
        in_quote: Optional[str] = None
        escaped = False
        idx = body_start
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
                # Avoid treating an apostrophe inside prose like "Newton's" as a quote
                # when scanning FACT spans unless preceded by whitespace/delimiter.
                if tag_kind == "fact" and ch == "'" and idx > body_start and text[idx - 1].isalnum():
                    idx += 1
                    continue
                in_quote = ch
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    closed_at = idx
                    break
            idx += 1

        if closed_at is not None:
            raw_body = text[body_start:closed_at].strip()
            payload, claim = _split_claim_arrow(raw_body)
            if payload:
                matches.append(
                    _SpanMatch(
                        start=m.start(),
                        end=closed_at + 1,
                        kind=tag_kind,
                        payload=payload,
                        claim=claim,
                    )
                )
            pos = closed_at + 1
        else:
            pos = m.end()
    return matches


def _split_claim_arrow(body: str) -> Tuple[str, Optional[str]]:
    """
    Splits `body` on the last top-level `=>` delimiter outside quotes, parentheses,
    brackets, and braces (preserving SMT-LIB2 `(=> p q)` implications).
    """
    paren = 0
    bracket = 0
    brace = 0
    in_quote: Optional[str] = None
    escaped = False
    split_idx: Optional[int] = None
    n = len(body)
    i = 0

    while i < n:
        ch = body[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            if ch == "'" and i > 0 and body[i - 1].isalnum():
                i += 1
                continue
            in_quote = ch
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif (
            ch == "="
            and i + 1 < n
            and body[i + 1] == ">"
            and paren == 0
            and bracket == 0
            and brace == 0
            and (i == 0 or body[i - 1] != "(")
        ):
            split_idx = i
            i += 2
            continue
        i += 1

    if split_idx is None:
        return body.strip(), None
    left = body[:split_idx].strip()
    right = body[split_idx + 2 :].strip()
    return left, (right if right else None)


def _format_call_tag(tool_name: str, kwargs: Dict[str, Any]) -> str:
    parts: List[str] = []
    for k, v in kwargs.items():
        if isinstance(v, str):
            parts.append(f"{k}={json.dumps(v, ensure_ascii=False)}")
        else:
            parts.append(f"{k}={v!r}")
    return f"<CALL:{tool_name}({', '.join(parts)})>"


def _clean_numeric_string(text: str) -> str:
    s = text.strip()
    if _THOUSANDS_NUM_RE.match(s):
        return s.replace(",", "")
    return s


def _try_parse_sympy(expr_str: str) -> Optional[sp.Expr]:
    cleaned = _clean_numeric_string(expr_str)
    if not cleaned:
        return None
    try:
        parsed = sp.sympify(cleaned, locals=_SYMPY_LOCALS)
        if isinstance(parsed, sp.Basic):
            return parsed
        return None
    except Exception:
        return None


def _try_real_float(expr: sp.Basic) -> Optional[float]:
    try:
        if expr in (sp.zoo, sp.nan, sp.oo, -sp.oo):
            return None
        val = complex(expr.evalf())
        if abs(val.imag) > 1e-12:
            return None
        real_val = float(val.real)
        if not math.isfinite(real_val):
            return None
        return real_val
    except Exception:
        return None


def _spans_overlap(a_start: int, a_end: int, spans: Sequence[Tuple[int, int]]) -> bool:
    if a_end <= a_start:
        return False
    for obs_start, obs_end in spans:
        if a_start < obs_end and obs_start < a_end:
            return True
    return False


def _normalize_offset_mapping(
    offset_mapping: Sequence[Any],
) -> List[Tuple[int, int]]:
    if hasattr(offset_mapping, "tolist"):
        offset_mapping = offset_mapping.tolist()
    if len(offset_mapping) == 0:
        return []
    first = offset_mapping[0]
    if hasattr(first, "tolist"):
        first = first.tolist()
    # Unwrap single-element batch wrapper e.g. [[(0, 3), (3, 7)]]
    if (
        len(offset_mapping) == 1
        and isinstance(first, (list, tuple))
        and (len(first) == 0 or isinstance(first[0], (list, tuple)) or hasattr(first[0], "__len__"))
        and not (len(first) == 2 and isinstance(first[0], int) and isinstance(first[1], int))
    ):
        offset_mapping = first
    pairs: List[Tuple[int, int]] = []
    for item in offset_mapping:
        if hasattr(item, "tolist"):
            item = item.tolist()
        pairs.append((int(item[0]), int(item[1])))
    return pairs


def _normalize_input_ids(input_ids: Any) -> List[int]:
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if (
        isinstance(input_ids, (list, tuple))
        and len(input_ids) == 1
        and isinstance(input_ids[0], (list, tuple))
    ):
        input_ids = input_ids[0]
    return [int(tid) for tid in input_ids]


def _decode_token_ids(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if not hasattr(tokenizer, "decode"):
        return ""
    try:
        return str(tokenizer.decode(list(token_ids), skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(list(token_ids)))


def _align_tokens_by_decoding(
    text: str,
    token_ids: Sequence[int],
    tokenizer: Any,
) -> List[Tuple[int, int]]:
    """
    Deterministic token-by-token character span alignment fallback for slow or custom
    tokenizers that do not support `return_offsets_mapping=True`.
    Groups consecutive partial-UTF8 (`\\ufffd`) BPE tokens so multi-byte characters align cleanly.
    """
    n_toks = len(token_ids)
    spans: List[Tuple[int, int]] = [(0, 0)] * n_toks
    cursor = 0
    text_len = len(text)
    i = 0

    while i < n_toks:
        piece = _decode_token_ids(tokenizer, [token_ids[i]])
        group_end = i + 1

        # Group incomplete multi-byte UTF-8 pieces until valid characters form
        if "\ufffd" in piece:
            best_piece = piece
            max_look = min(n_toks, i + 6)
            for j in range(i + 2, max_look + 1):
                candidate = _decode_token_ids(tokenizer, token_ids[i:j])
                if "\ufffd" not in candidate:
                    best_piece = candidate
                    group_end = j
                    break
            piece = best_piece

        if not piece:
            for k in range(i, group_end):
                spans[k] = (cursor, cursor)
            i = group_end
            continue

        start_pos: Optional[int] = None
        matched_len = len(piece)

        if text.startswith(piece, cursor):
            start_pos = cursor
        else:
            window_end = min(text_len, cursor + max(32, len(piece) * 4))
            found = text.find(piece, cursor, window_end)
            if found != -1:
                start_pos = found
            else:
                stripped = piece.lstrip()
                if stripped and text.startswith(stripped, cursor):
                    start_pos = cursor
                    matched_len = len(stripped)
                elif stripped:
                    found_s = text.find(stripped, cursor, window_end)
                    if found_s != -1:
                        start_pos = found_s
                        matched_len = len(stripped)

        if start_pos is not None:
            end_pos = min(text_len, start_pos + matched_len)
            cursor = end_pos
        else:
            # Fallback monotonic cursor advance
            start_pos = cursor
            end_pos = min(text_len, cursor + matched_len)
            cursor = end_pos

        for k in range(i, group_end):
            spans[k] = (start_pos, end_pos)
        i = group_end

    return spans


class DistillationTrajectoryRewriter:
    """
    Teacher-to-Tool-Use Distillation Rewriter (Wave 4 / Search-R1 alignment).

    Detects verifiable reasoning spans in teacher chain-of-thought traces:
      1. GSM8K / inline arithmetic (`<<expr=val>>`) -> `sympy_calc`
      2. Explicit constraint spans (`[Z3: ...]` / `<Z3>...</Z3>`) -> `z3_solve`
      3. Python verification blocks (```` ```python ... ``` ```` / `[PYTHON: ...]`) -> `python_sandbox`
      4. Factual recall spans (`[FACT: query => claim]` / `[FACT: query]`) -> `hipporag_query`

    Executes every detected span live through `McpHotToolRegistry`, optionally compresses
    the output via `ThalamusSensoryGate`, rejects unverified/hallucinated claims, and
    builds exact Search-R1 `<obs ...>...</obs>` binary token loss masks.
    """

    def __init__(
        self,
        registry: McpHotToolRegistry,
        thalamus: Optional[ThalamusSensoryGate] = None,
        *,
        numeric_rel_tol: float = 1e-6,
        numeric_abs_tol: float = 1e-6,
        strict_reject_unverified: bool = True,
        format_style: Literal["legacy", "brain_v1"] = "legacy",
    ) -> None:
        if format_style not in ("legacy", "brain_v1"):
            raise ValueError(f"Unsupported format_style '{format_style}'. Expected 'legacy' or 'brain_v1'.")
        self.registry = registry
        self.thalamus = thalamus
        self.numeric_rel_tol = float(numeric_rel_tol)
        self.numeric_abs_tol = float(numeric_abs_tol)
        self.strict_reject_unverified = bool(strict_reject_unverified)
        self.format_style: Literal["legacy", "brain_v1"] = format_style

    def _detect_spans(self, text: str) -> List[_SpanMatch]:
        candidates: List[_SpanMatch] = []

        # 1. GSM8K arithmetic spans: <<expr=val>>
        for m in _GSM8K_SPAN_RE.finditer(text):
            expr = m.group(1).strip()
            val = m.group(2).strip()
            if expr and val:
                candidates.append(
                    _SpanMatch(start=m.start(), end=m.end(), kind="gsm8k", payload=expr, claim=val)
                )

        # 2. <Z3>...</Z3> XML-style constraint spans
        for m in _Z3_TAG_RE.finditer(text):
            inner = m.group(1).strip()
            outer_claim = m.group(2).strip() if m.group(2) else None
            payload, inner_claim = _split_claim_arrow(inner)
            claim = outer_claim if outer_claim is not None else inner_claim
            if payload:
                candidates.append(
                    _SpanMatch(start=m.start(), end=m.end(), kind="z3", payload=payload, claim=claim)
                )

        # 3. Fenced Python blocks: ```python ... ``` [=> expected]
        for m in _PYTHON_FENCE_RE.finditer(text):
            code = m.group(1).strip("\r\n")
            claim = m.group(2).strip() if m.group(2) else None
            if code.strip():
                candidates.append(
                    _SpanMatch(start=m.start(), end=m.end(), kind="python", payload=code, claim=claim)
                )

        # 4. Bracketed spans: [Z3: ...], [PYTHON: ...], [FACT: ...]
        candidates.extend(_scan_balanced_brackets(text))

        # Sort left-to-right, longest span first on start ties, and drop overlaps
        candidates.sort(key=lambda c: (c.start, -(c.end - c.start)))
        non_overlapping: List[_SpanMatch] = []
        last_end = 0
        for cand in candidates:
            if cand.start >= last_end:
                non_overlapping.append(cand)
                last_end = cand.end
        return non_overlapping

    def _format_obs_tag(self, tool_name: str, raw_output: str) -> str:
        safe_raw = raw_output.replace("</obs>", "<\\/obs>")
        if self.thalamus is not None:
            filtered = str(self.thalamus.filter_tool_observation(tool_name, safe_raw))
            # Normalize single-quoted Thalamus outer tag `<obs tool='...'>` to double-quoted `<obs tool="...">`
            if filtered.startswith("<obs ") and filtered.endswith("</obs>"):
                m = _OBS_SINGLE_QUOTE_OPEN_RE.match(filtered)
                if m is not None:
                    inner_and_close = filtered[m.end() :]
                    return f'<obs tool="{m.group(1)}">{inner_and_close}'
                return filtered
            cleaned = filtered.replace("</obs>", "<\\/obs>").strip()
            return f'<obs tool="{tool_name}">{cleaned}</obs>'
        return f'<obs tool="{tool_name}">{safe_raw.strip()}</obs>'

    def _values_equal(self, a_str: str, b_str: str) -> bool:
        a_clean = _clean_numeric_string(a_str)
        b_clean = _clean_numeric_string(b_str)
        if a_clean == b_clean:
            return True

        a_expr = _try_parse_sympy(a_clean)
        b_expr = _try_parse_sympy(b_clean)
        if a_expr is not None and b_expr is not None:
            try:
                if sp.simplify(a_expr - b_expr) == 0:
                    return True
            except Exception:
                pass
            a_f = _try_real_float(a_expr)
            b_f = _try_real_float(b_expr)
            if a_f is not None and b_f is not None:
                return math.isclose(
                    a_f, b_f, rel_tol=self.numeric_rel_tol, abs_tol=self.numeric_abs_tol
                )

        try:
            a_f = float(a_clean)
            b_f = float(b_clean)
            if math.isfinite(a_f) and math.isfinite(b_f):
                return math.isclose(
                    a_f, b_f, rel_tol=self.numeric_rel_tol, abs_tol=self.numeric_abs_tol
                )
        except ValueError:
            pass
        return False

    def _execute_and_verify_sympy(self, expr: str, claim: Optional[str]) -> RewrittenToolCall:
        kwargs: Dict[str, Any] = {"expression": expr}
        try:
            raw_out = str(self.registry.call("sympy_calc", **kwargs)).strip()
        except Exception as exc:
            err_msg = f"ERROR: {exc}"
            return RewrittenToolCall(
                tool_name="sympy_calc",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=err_msg,
                verified=False,
                mismatch_reason=f"sympy_calc execution failed for '{expr}': {exc}",
            )

        if not raw_out or raw_out.upper().startswith("ERROR"):
            return RewrittenToolCall(
                tool_name="sympy_calc",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=False,
                mismatch_reason=f"sympy_calc returned error output: '{raw_out}'",
            )

        approx_match = _APPROX_SUFFIX_RE.search(raw_out)
        sym_part = raw_out[: approx_match.start()].strip() if approx_match else raw_out
        approx_str = approx_match.group(1) if approx_match else None

        if sym_part.lower() in _NON_FINITE_SYMPY_TOKENS:
            return RewrittenToolCall(
                tool_name="sympy_calc",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=False,
                mismatch_reason=f"sympy_calc produced non-finite value '{raw_out}' for '{expr}'",
            )

        if claim is None:
            return RewrittenToolCall(
                tool_name="sympy_calc",
                kwargs=kwargs,
                teacher_claim=None,
                verified_output=raw_out,
                verified=True,
                mismatch_reason=None,
            )

        matched = self._values_equal(sym_part, claim)
        if not matched and approx_str is not None:
            matched = self._values_equal(approx_str, claim)

        if matched:
            return RewrittenToolCall(
                tool_name="sympy_calc",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=True,
                mismatch_reason=None,
            )

        reason = f"sympy_calc mismatch for '{expr}': teacher claimed '{claim}', verified output is '{raw_out}'"
        return RewrittenToolCall(
            tool_name="sympy_calc",
            kwargs=kwargs,
            teacher_claim=claim,
            verified_output=raw_out,
            verified=not self.strict_reject_unverified,
            mismatch_reason=reason,
        )

    @staticmethod
    def _parse_z3_model_bindings(output: str) -> Dict[str, str]:
        bindings: Dict[str, str] = {}
        stripped = output.strip()
        if stripped.startswith("SAT_SYMPY_FALLBACK:"):
            payload = stripped[len("SAT_SYMPY_FALLBACK:") :].strip()
            for var, val in _SYMPY_DICT_PAIR_RE.findall(payload):
                bindings[var.strip()] = val.strip()
            return bindings
        if stripped.upper().startswith("SAT:"):
            stripped = stripped[4:].strip()
        for var, val in _ASSIGNMENT_RE.findall(stripped):
            bindings[var.strip()] = val.strip()
        return bindings

    def _execute_and_verify_z3(self, constraints: str, claim: Optional[str]) -> RewrittenToolCall:
        kwargs: Dict[str, Any] = {"smt2_or_equations": constraints}
        try:
            raw_out = str(self.registry.call("z3_solve", **kwargs)).strip()
        except Exception as exc:
            err_msg = f"ERROR: {exc}"
            return RewrittenToolCall(
                tool_name="z3_solve",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=err_msg,
                verified=False,
                mismatch_reason=f"z3_solve execution failed: {exc}",
            )

        upper_out = raw_out.upper()
        if not raw_out or upper_out.startswith("ERROR") or upper_out == "UNKNOWN":
            return RewrittenToolCall(
                tool_name="z3_solve",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=False,
                mismatch_reason=f"z3_solve returned non-verifiable status: '{raw_out}'",
            )

        is_sat = upper_out.startswith("SAT")
        is_unsat = upper_out.startswith("UNSAT")

        if claim is None:
            if is_sat:
                return RewrittenToolCall(
                    tool_name="z3_solve",
                    kwargs=kwargs,
                    teacher_claim=None,
                    verified_output=raw_out,
                    verified=True,
                    mismatch_reason=None,
                )
            reason = f"z3_solve returned '{raw_out}' without matching UNSAT claim"
            return RewrittenToolCall(
                tool_name="z3_solve",
                kwargs=kwargs,
                teacher_claim=None,
                verified_output=raw_out,
                verified=not self.strict_reject_unverified,
                mismatch_reason=reason,
            )

        claim_clean = claim.strip()
        claim_upper = claim_clean.upper()

        if claim_upper in ("UNSAT", "UNSATISFIABLE"):
            if is_unsat:
                return RewrittenToolCall(
                    tool_name="z3_solve",
                    kwargs=kwargs,
                    teacher_claim=claim,
                    verified_output=raw_out,
                    verified=True,
                    mismatch_reason=None,
                )
            reason = f"z3_solve mismatch: teacher claimed UNSAT, solver returned '{raw_out}'"
            return RewrittenToolCall(
                tool_name="z3_solve",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=not self.strict_reject_unverified,
                mismatch_reason=reason,
            )

        if claim_upper in ("SAT", "SATISFIABLE"):
            if is_sat:
                return RewrittenToolCall(
                    tool_name="z3_solve",
                    kwargs=kwargs,
                    teacher_claim=claim,
                    verified_output=raw_out,
                    verified=True,
                    mismatch_reason=None,
                )
            reason = f"z3_solve mismatch: teacher claimed SAT, solver returned '{raw_out}'"
            return RewrittenToolCall(
                tool_name="z3_solve",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=not self.strict_reject_unverified,
                mismatch_reason=reason,
            )

        # Teacher claimed a specific model assignment
        if not is_sat:
            reason = f"z3_solve mismatch: solver returned '{raw_out}', rejecting claimed model '{claim_clean}'"
            return RewrittenToolCall(
                tool_name="z3_solve",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=not self.strict_reject_unverified,
                mismatch_reason=reason,
            )

        model_bindings = self._parse_z3_model_bindings(raw_out)
        claim_body = claim_clean[4:].strip() if claim_upper.startswith("SAT:") else claim_clean
        claimed_pairs = _ASSIGNMENT_RE.findall(claim_body)

        if claimed_pairs:
            mismatches: List[str] = []
            for var, expected_val in claimed_pairs:
                if var not in model_bindings:
                    mismatches.append(f"{var} missing from model")
                elif not self._values_equal(model_bindings[var], expected_val):
                    mismatches.append(f"{var}={model_bindings[var]} != {expected_val}")
            if not mismatches:
                return RewrittenToolCall(
                    tool_name="z3_solve",
                    kwargs=kwargs,
                    teacher_claim=claim,
                    verified_output=raw_out,
                    verified=True,
                    mismatch_reason=None,
                )
            reason = f"z3_solve model mismatch ({'; '.join(mismatches)}): solver returned '{raw_out}'"
            return RewrittenToolCall(
                tool_name="z3_solve",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=not self.strict_reject_unverified,
                mismatch_reason=reason,
            )

        # Fallback: non-assignment claim text
        if claim_clean.lower() in raw_out.lower():
            return RewrittenToolCall(
                tool_name="z3_solve",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=True,
                mismatch_reason=None,
            )
        reason = f"z3_solve mismatch: teacher claimed '{claim_clean}', solver returned '{raw_out}'"
        return RewrittenToolCall(
            tool_name="z3_solve",
            kwargs=kwargs,
            teacher_claim=claim,
            verified_output=raw_out,
            verified=not self.strict_reject_unverified,
            mismatch_reason=reason,
        )

    def _execute_and_verify_python(self, code: str, claim: Optional[str]) -> RewrittenToolCall:
        kwargs: Dict[str, Any] = {"code": code}
        try:
            raw_out = str(self.registry.call("python_sandbox", **kwargs)).strip()
        except Exception as exc:
            err_msg = f"SANDBOX_ERROR: {exc}"
            return RewrittenToolCall(
                tool_name="python_sandbox",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=err_msg,
                verified=False,
                mismatch_reason=f"python_sandbox execution failed: {exc}",
            )

        upper_out = raw_out.upper()
        if (
            upper_out.startswith("SANDBOX_TIMEOUT")
            or upper_out.startswith("SANDBOX_ERROR")
            or upper_out.startswith("ERROR")
            or "Traceback (most recent call last):" in raw_out
        ):
            return RewrittenToolCall(
                tool_name="python_sandbox",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=False,
                mismatch_reason=f"python_sandbox execution failed: {raw_out}",
            )

        if claim is None:
            return RewrittenToolCall(
                tool_name="python_sandbox",
                kwargs=kwargs,
                teacher_claim=None,
                verified_output=raw_out,
                verified=True,
                mismatch_reason=None,
            )

        claim_clean = claim.strip().replace("\r\n", "\n")
        out_clean = raw_out.strip().replace("\r\n", "\n")

        if out_clean == "SANDBOX_OK (no stdout)":
            if claim_clean.upper() in ("", "NONE", "OK", "SANDBOX_OK", "SANDBOX_OK (NO STDOUT)"):
                return RewrittenToolCall(
                    tool_name="python_sandbox",
                    kwargs=kwargs,
                    teacher_claim=claim,
                    verified_output=raw_out,
                    verified=True,
                    mismatch_reason=None,
                )
            reason = f"python_sandbox produced no stdout, rejecting claimed output '{claim_clean}'"
            return RewrittenToolCall(
                tool_name="python_sandbox",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=not self.strict_reject_unverified,
                mismatch_reason=reason,
            )

        lines = [ln.strip() for ln in out_clean.splitlines() if ln.strip()]
        last_line = lines[-1] if lines else out_clean

        matched = (
            out_clean == claim_clean
            or last_line == claim_clean
            or self._values_equal(out_clean, claim_clean)
            or self._values_equal(last_line, claim_clean)
        )
        if matched:
            return RewrittenToolCall(
                tool_name="python_sandbox",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=True,
                mismatch_reason=None,
            )

        reason = f"python_sandbox output mismatch: teacher claimed '{claim_clean}', got '{out_clean}'"
        return RewrittenToolCall(
            tool_name="python_sandbox",
            kwargs=kwargs,
            teacher_claim=claim,
            verified_output=raw_out,
            verified=not self.strict_reject_unverified,
            mismatch_reason=reason,
        )

    @staticmethod
    def _strip_hipporag_metadata(raw_out: str) -> str:
        # Remove `(src=...)` metadata while retaining optional `passage=...` text and strip `[0.123]` scores
        def _keep_passage(match: re.Match[str]) -> str:
            passage = match.group(1)
            return f" {passage}" if passage else ""

        cleaned = _SRC_META_RE.sub(_keep_passage, raw_out)
        cleaned = _PPR_SCORE_RE.sub("", cleaned)
        return cleaned

    def _fact_claim_matches(self, claim: str, raw_out: str) -> bool:
        cleaned_facts = self._strip_hipporag_metadata(raw_out)
        norm_claim = re.sub(r"\s+", " ", claim.strip().lower())
        norm_facts = re.sub(r"\s+", " ", cleaned_facts.strip().lower())
        if not norm_claim or not norm_facts:
            return False

        # 1. Exact alphanumeric-bounded normalized substring match
        if re.search(rf"(?<![a-z0-9]){re.escape(norm_claim)}(?![a-z0-9])", norm_facts):
            return True

        # 2. Token-level match enforcing strict numeric consistency
        claim_tokens = _FACT_TOKEN_RE.findall(norm_claim)
        fact_tokens = _FACT_TOKEN_RE.findall(norm_facts)
        if not claim_tokens or not fact_tokens:
            return False
        fact_token_set = set(fact_tokens)

        claim_nums = [tok for tok in claim_tokens if _NUMERIC_TOKEN_RE.match(tok)]
        fact_nums = [tok for tok in fact_tokens if _NUMERIC_TOKEN_RE.match(tok)]
        for cnum in claim_nums:
            if cnum in fact_token_set:
                continue
            if not any(self._values_equal(cnum, fnum) for fnum in fact_nums):
                return False

        sig_claim_tokens = [tok for tok in claim_tokens if tok not in _FACT_STOPWORDS]
        if not sig_claim_tokens:
            return False

        matched_count = sum(
            1
            for tok in sig_claim_tokens
            if tok in fact_token_set
            or (_NUMERIC_TOKEN_RE.match(tok) and any(self._values_equal(tok, fn) for fn in fact_nums))
        )
        if len(sig_claim_tokens) <= 4:
            return matched_count == len(sig_claim_tokens)
        return (matched_count / len(sig_claim_tokens)) >= 0.8

    def _execute_and_verify_fact(self, query: str, claim: Optional[str]) -> RewrittenToolCall:
        kwargs: Dict[str, Any] = {"query": query}
        try:
            raw_out = str(self.registry.call("hipporag_query", **kwargs)).strip()
        except Exception as exc:
            err_msg = f"ERROR: {exc}"
            return RewrittenToolCall(
                tool_name="hipporag_query",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=err_msg,
                verified=False,
                mismatch_reason=f"hipporag_query execution failed for '{query}': {exc}",
            )

        lower_out = raw_out.lower()
        if (
            not raw_out
            or "hipporag memory offline" in lower_out
            or "no verified memory graph hits" in lower_out
            or lower_out.startswith("error")
        ):
            return RewrittenToolCall(
                tool_name="hipporag_query",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=False,
                mismatch_reason=f"hipporag_query returned no verified hit for '{query}': '{raw_out}'",
            )

        if claim is None:
            return RewrittenToolCall(
                tool_name="hipporag_query",
                kwargs=kwargs,
                teacher_claim=None,
                verified_output=raw_out,
                verified=True,
                mismatch_reason=None,
            )

        if self._fact_claim_matches(claim, raw_out):
            return RewrittenToolCall(
                tool_name="hipporag_query",
                kwargs=kwargs,
                teacher_claim=claim,
                verified_output=raw_out,
                verified=True,
                mismatch_reason=None,
            )

        reason = f"hipporag_query factual mismatch for '{query}': teacher claimed '{claim}', graph returned '{raw_out}'"
        return RewrittenToolCall(
            tool_name="hipporag_query",
            kwargs=kwargs,
            teacher_claim=claim,
            verified_output=raw_out,
            verified=not self.strict_reject_unverified,
            mismatch_reason=reason,
        )

    @staticmethod
    def _nocicept_organ_for_tool(tool_name: str) -> Literal["FACT", "CALC", "FORMAL"]:
        if tool_name == "z3_solve":
            return "FORMAL"
        if tool_name == "hipporag_query":
            return "FACT"
        return "CALC"

    def rewrite(
        self,
        text: str,
        *,
        format_style: Optional[Literal["legacy", "brain_v1"]] = None,
    ) -> RewrittenTrajectory:
        style = self.format_style if format_style is None else format_style
        if style not in ("legacy", "brain_v1"):
            raise ValueError(f"Unsupported format_style '{style}'. Expected 'legacy' or 'brain_v1'.")

        if style == "brain_v1":
            from armstrong.experimental.cognitive_grammar import (
                format_call as _format_brain_v1_call,
                format_cortex_block as _format_brain_v1_cortex_block,
                format_nocicept as _format_brain_v1_nocicept,
                format_verify as _format_brain_v1_verify,
            )

        spans = self._detect_spans(text)
        if not spans:
            final_text = _format_brain_v1_cortex_block(text, mode="S1") if style == "brain_v1" else text
            return RewrittenTrajectory(
                original_text=text,
                rewritten_text=final_text,
                tool_calls=[],
                all_verified=True,
                obs_char_spans=extract_obs_char_spans(final_text),
                rejection_reasons=[],
            )

        parts: List[str] = []
        tool_calls: List[RewrittenToolCall] = []
        rejection_reasons: List[str] = []
        cursor = 0

        for span in spans:
            parts.append(text[cursor : span.start])

            if span.kind == "gsm8k":
                tc = self._execute_and_verify_sympy(span.payload, span.claim)
            elif span.kind == "z3":
                tc = self._execute_and_verify_z3(span.payload, span.claim)
            elif span.kind == "python":
                tc = self._execute_and_verify_python(span.payload, span.claim)
            elif span.kind == "fact":
                tc = self._execute_and_verify_fact(span.payload, span.claim)
            else:
                parts.append(text[span.start : span.end])
                cursor = span.end
                continue

            tool_calls.append(tc)
            if not tc.verified and tc.mismatch_reason:
                rejection_reasons.append(tc.mismatch_reason)
            elif not tc.verified:
                rejection_reasons.append(f"{tc.tool_name} verification failed")

            obs_tag = self._format_obs_tag(tc.tool_name, tc.verified_output)
            if style == "brain_v1":
                organ = self._nocicept_organ_for_tool(tc.tool_name)
                conf = 0.92 if tc.verified else 0.85
                nocicept_tag = _format_brain_v1_nocicept(organ, conf)
                call_tag = _format_brain_v1_call(tc.tool_name, tc.kwargs)
                verify_status: Literal["PASS", "FAIL"] = "PASS" if tc.verified else "FAIL"
                verify_tag = _format_brain_v1_verify(verify_status, tc.tool_name)
                parts.append(nocicept_tag)
                parts.append(call_tag)
                parts.append(obs_tag)
                parts.append(verify_tag)
            else:
                call_tag = _format_call_tag(tc.tool_name, tc.kwargs)
                parts.append(call_tag)
                parts.append(obs_tag)
            cursor = span.end

        parts.append(text[cursor:])
        body_text = "".join(parts)
        rewritten_text = (
            _format_brain_v1_cortex_block(body_text, mode="S2")
            if style == "brain_v1"
            else body_text
        )
        obs_char_spans = extract_obs_char_spans(rewritten_text)
        all_verified = all(tc.verified for tc in tool_calls)

        return RewrittenTrajectory(
            original_text=text,
            rewritten_text=rewritten_text,
            tool_calls=tool_calls,
            all_verified=all_verified,
            obs_char_spans=obs_char_spans,
            rejection_reasons=rejection_reasons,
        )

    def rewrite_batch(
        self,
        texts: Sequence[str],
        *,
        drop_rejected: bool = True,
        format_style: Optional[Literal["legacy", "brain_v1"]] = None,
    ) -> List[RewrittenTrajectory]:
        results: List[RewrittenTrajectory] = []
        for text in texts:
            traj = self.rewrite(text, format_style=format_style)
            if drop_rejected and not traj.all_verified:
                continue
            results.append(traj)
        return results

    def build_obs_token_mask(
        self,
        rewritten_text: str,
        *,
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
        tokenizer: Optional[Any] = None,
        input_ids: Optional[Sequence[int]] = None,
        obs_char_spans: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> List[int]:
        """
        Computes binary Search-R1 loss mask where:
          - `0` marks every token overlapping any `<obs ...>...</obs>` span,
          - `1` marks model-generated reasoning and `<CALL:...>` tokens.

        Alignment priority:
          (a) Explicit `offset_mapping` from a Hugging Face fast tokenizer.
          (b) `tokenizer` (attempts `return_offsets_mapping=True`, falling back to
              deterministic token-by-token decoding span alignment).
          (c) Deterministic UTF-8 byte-level alignment when both `offset_mapping` and
              `tokenizer` are `None` (matching `ArmstrongLiveDecoder`'s byte fallback).
        """
        spans: List[Tuple[int, int]] = (
            extract_obs_char_spans(rewritten_text)
            if obs_char_spans is None
            else [(int(s), int(e)) for s, e in obs_char_spans if int(e) > int(s)]
        )

        # (a) Explicit offset_mapping
        if offset_mapping is not None:
            pairs = _normalize_offset_mapping(offset_mapping)
            return [0 if _spans_overlap(s, e, spans) else 1 for s, e in pairs]

        # (b) Tokenizer-backed alignment (fast offset_mapping -> slow decode alignment)
        if tokenizer is not None:
            target_ids = _normalize_input_ids(input_ids) if input_ids is not None else None

            if callable(tokenizer):
                for add_special in ((False, True) if target_ids is not None else (False,)):
                    try:
                        enc = tokenizer(
                            rewritten_text,
                            return_offsets_mapping=True,
                            add_special_tokens=add_special,
                        )
                    except (NotImplementedError, ValueError, TypeError, KeyError, AttributeError):
                        break
                    if isinstance(enc, dict) or hasattr(enc, "get"):
                        raw_offsets = enc.get("offset_mapping")
                        if raw_offsets is not None:
                            pairs = _normalize_offset_mapping(raw_offsets)
                            if target_ids is None:
                                return [0 if _spans_overlap(s, e, spans) else 1 for s, e in pairs]
                            raw_ids = enc.get("input_ids")
                            if raw_ids is not None:
                                norm_ids = _normalize_input_ids(raw_ids)
                                if norm_ids == target_ids and len(pairs) == len(target_ids):
                                    return [0 if _spans_overlap(s, e, spans) else 1 for s, e in pairs]

            if target_ids is None:
                if hasattr(tokenizer, "encode"):
                    try:
                        raw_ids = tokenizer.encode(rewritten_text, add_special_tokens=False)
                    except TypeError:
                        raw_ids = tokenizer.encode(rewritten_text)
                elif callable(tokenizer):
                    enc = tokenizer(rewritten_text)
                    raw_ids = enc["input_ids"] if isinstance(enc, dict) else enc
                else:
                    raise TypeError("tokenizer must provide `.encode(text)` or be callable.")
                target_ids = _normalize_input_ids(raw_ids)

            aligned_spans = _align_tokens_by_decoding(rewritten_text, target_ids, tokenizer)
            return [0 if _spans_overlap(s, e, spans) else 1 for s, e in aligned_spans]

        # (c) Deterministic UTF-8 byte-level fallback (matching ArmstrongLiveDecoder)
        if not rewritten_text:
            return []

        char_in_obs = [False] * len(rewritten_text)
        for obs_start, obs_end in spans:
            lo = max(0, obs_start)
            hi = min(len(rewritten_text), obs_end)
            for idx in range(lo, hi):
                char_in_obs[idx] = True

        byte_mask: List[int] = []
        for ch_idx, ch in enumerate(rewritten_text):
            val = 0 if char_in_obs[ch_idx] else 1
            byte_mask.extend([val] * len(ch.encode("utf-8")))

        if input_ids is not None:
            norm_ids = _normalize_input_ids(input_ids)
            if len(norm_ids) == len(rewritten_text) and len(byte_mask) != len(norm_ids):
                return [0 if in_obs else 1 for in_obs in char_in_obs]
        return byte_mask
