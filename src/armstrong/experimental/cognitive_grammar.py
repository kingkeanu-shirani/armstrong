from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import Enum
import json
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union


class GrammarEventKind(str, Enum):
    CORTEX_OPEN = "cortex_open"
    CORTEX_CLOSE = "cortex_close"
    NOCICEPT = "nocicept"
    CALL = "call"
    OBS = "obs"
    BRANCH_OPEN = "branch_open"
    BRANCH_CLOSE = "branch_close"
    VERIFY = "verify"


_ATTR_RE = re.compile(r"""([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
_OBS_CLOSE_RE = re.compile(r"</\s*obs\s*>", re.IGNORECASE)
_CALL_CLOSE_RE = re.compile(r"</\s*call\s*>", re.IGNORECASE)
_LEGACY_CALL_HEAD_RE = re.compile(r"<CALL:([A-Za-z_][A-Za-z0-9_]*)\(")

_TOOL_DEFAULT_ARG_KEY: Dict[str, str] = {
    "sympy_calc": "expression",
    "z3_solve": "smt2_or_equations",
    "python_sandbox": "code",
    "hipporag_query": "query",
    "web_search": "query",
    "formal_spec_verify": "spec",
}

_KNOWN_TAG_STARTS: Tuple[str, ...] = (
    "<cortex",
    "</cortex>",
    "<nocicept",
    "<call",
    "<CALL:",
    "<obs",
    "<branch",
    "</branch>",
    "<verify",
)


@dataclass
class GrammarEvent:
    kind: GrammarEventKind
    start: int
    end: int
    raw: str
    attributes: Dict[str, str] = field(default_factory=dict)
    body: str = ""
    kwargs: Dict[str, Any] = field(default_factory=dict)
    is_legacy: bool = False

    @property
    def tool_name(self) -> Optional[str]:
        return self.attributes.get("tool")

    @property
    def organ(self) -> Optional[str]:
        val = self.attributes.get("organ")
        return val.upper() if val is not None else None

    @property
    def confidence(self) -> Optional[float]:
        raw = self.attributes.get("conf")
        if raw is None:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    @property
    def mode(self) -> Optional[str]:
        val = self.attributes.get("mode")
        return val.upper() if val is not None else None

    @property
    def status(self) -> Optional[str]:
        val = self.attributes.get("status")
        return val.upper() if val is not None else None

    @property
    def source(self) -> Optional[str]:
        return self.attributes.get("source")

    @property
    def branch_id(self) -> Optional[str]:
        return self.attributes.get("id")

    @property
    def branch_score(self) -> Optional[float]:
        raw = self.attributes.get("score")
        if raw is None:
            return None
        try:
            return float(raw)
        except ValueError:
            return None


def _escape_attr(value: str) -> str:
    return str(value).replace("&", "&amp;").replace('"', "&quot;")


def _parse_attrs(attr_str: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for m in _ATTR_RE.finditer(attr_str):
        key = m.group(1)
        val = m.group(2) if m.group(2) is not None else (m.group(3) or "")
        val = val.replace("&quot;", '"').replace("&amp;", "&")
        attrs[key] = val
    return attrs


def format_cortex_open(mode: Literal["S1", "S2"] = "S2") -> str:
    norm = str(mode).upper()
    if norm not in ("S1", "S2"):
        raise ValueError(f"Unsupported cortex mode '{mode}'. Expected 'S1' or 'S2'.")
    return f'<cortex mode="{norm}">'


def format_cortex_close() -> str:
    return "</cortex>"


def format_cortex_block(inner: str, mode: Literal["S1", "S2"] = "S2") -> str:
    return f"{format_cortex_open(mode)}{inner}{format_cortex_close()}"


def format_nocicept(organ: Literal["FACT", "CALC", "FORMAL"], conf: float) -> str:
    norm = str(organ).upper()
    if norm not in ("FACT", "CALC", "FORMAL"):
        raise ValueError(f"Unsupported nocicept organ '{organ}'. Expected FACT, CALC, or FORMAL.")
    clamped = max(0.0, min(1.0, float(conf)))
    return f'<nocicept organ="{norm}" conf="{clamped:.2f}"/>'


def format_call(tool: str, payload: Union[str, Dict[str, Any]]) -> str:
    safe_tool = _escape_attr(tool)
    if isinstance(payload, dict):
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    else:
        body = str(payload)
    body = _CALL_CLOSE_RE.sub(r"<\/call>", body)
    return f'<call tool="{safe_tool}">{body}</call>'


def format_legacy_call(tool: str, kwargs: Dict[str, Any]) -> str:
    parts: List[str] = []
    for k, v in kwargs.items():
        if isinstance(v, str):
            parts.append(f"{k}={json.dumps(v, ensure_ascii=False)}")
        else:
            parts.append(f"{k}={v!r}")
    return f"<CALL:{tool}({', '.join(parts)})>"


def format_obs(tool: str, content: str) -> str:
    safe_tool = _escape_attr(tool)
    safe_body = _OBS_CLOSE_RE.sub(r"<\/obs>", str(content)).strip()
    return f'<obs tool="{safe_tool}">{safe_body}</obs>'


def format_branch_open(branch_id: str, score: float) -> str:
    safe_id = _escape_attr(branch_id)
    return f'<branch id="{safe_id}" score="{float(score):.4f}">'


def format_branch_close() -> str:
    return "</branch>"


def format_verify(status: Literal["PASS", "FAIL"], source: str) -> str:
    norm = str(status).upper()
    if norm not in ("PASS", "FAIL"):
        raise ValueError(f"Unsupported verify status '{status}'. Expected 'PASS' or 'FAIL'.")
    safe_source = _escape_attr(source)
    return f'<verify status="{norm}" source="{safe_source}"/>'


def parse_tool_call_kwargs(tool_name: str, raw_body: str) -> Dict[str, Any]:
    """
    Parses tool call arguments from either:
      1. JSON object body (`{"expression": "17*19"}`),
      2. Python keyword-argument list (`expression="17*19"`), or
      3. Plain payload string mapped to the tool's canonical primary parameter.
    """
    body = raw_body.strip()
    if not body:
        return {}

    if body.startswith("{") and body.endswith("}"):
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                return {str(k): v for k, v in parsed.items()}
        except (json.JSONDecodeError, ValueError, RecursionError, MemoryError):
            pass

    if "\x00" not in body and len(body) <= 65_536:
        try:
            tree = ast.parse(f"_fn({body})", mode="eval")
            if isinstance(tree.body, ast.Call) and (tree.body.keywords or tree.body.args):
                kwargs: Dict[str, Any] = {}
                all_literal = True
                for kw in tree.body.keywords:
                    if kw.arg is None:
                        all_literal = False
                        break
                    kwargs[kw.arg] = ast.literal_eval(kw.value)
                if all_literal and kwargs and not tree.body.args:
                    return kwargs
                if all_literal and len(tree.body.args) == 1 and not kwargs:
                    default_key = _TOOL_DEFAULT_ARG_KEY.get(tool_name, "input")
                    return {default_key: ast.literal_eval(tree.body.args[0])}
        except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
            pass

    default_key = _TOOL_DEFAULT_ARG_KEY.get(tool_name, "input")
    return {default_key: body}


def _find_tag_close_gt(text: str, start: int) -> int:
    """Finds the closing `>` of an XML-style opening or self-closing tag, respecting quotes."""
    n = len(text)
    in_quote: Optional[str] = None
    i = start
    while i < n:
        ch = text[i]
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
        else:
            if ch in ('"', "'"):
                in_quote = ch
            elif ch == ">":
                return i
        i += 1
    return -1


def _match_legacy_call(text: str, pos: int) -> Tuple[str, Optional[GrammarEvent]]:
    """
    Attempts to parse `<CALL:tool_name(...)>` starting at `pos`.
    Returns:
      - `("complete", event)` when a full legacy call tag is matched,
      - `("incomplete", None)` when `text[pos:]` is a valid unfinished prefix,
      - `("nomatch", None)` when `text[pos:]` cannot be a legacy call tag.
    """
    rem = text[pos:]
    if len(rem) < len("<CALL:"):
        if "<CALL:".startswith(rem):
            return ("incomplete", None)
        return ("nomatch", None)

    m = _LEGACY_CALL_HEAD_RE.match(text, pos)
    if m is None:
        # Check if still building `<CALL:tool_name` before `(`
        if rem.startswith("<CALL:"):
            tail = rem[len("<CALL:") :]
            if tail == "" or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tail):
                return ("incomplete", None)
        return ("nomatch", None)

    tool_name = m.group(1)
    idx = m.end()
    n = len(text)
    depth = 1
    in_quote: Optional[str] = None
    escaped = False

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
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                if idx + 1 >= n:
                    return ("incomplete", None)
                if text[idx + 1] == ">":
                    raw_args = text[m.end() : idx]
                    end = idx + 2
                    kwargs = parse_tool_call_kwargs(tool_name, raw_args)
                    ev = GrammarEvent(
                        kind=GrammarEventKind.CALL,
                        start=pos,
                        end=end,
                        raw=text[pos:end],
                        attributes={"tool": tool_name},
                        body=raw_args,
                        kwargs=kwargs,
                        is_legacy=True,
                    )
                    return ("complete", ev)
                return ("nomatch", None)
        idx += 1

    return ("incomplete", None)


class StreamingCognitiveParser:
    """
    Incremental O(n) streaming parser for Project Armstrong's `brain_v1` cognitive grammar
    (plus backward-compatible legacy `<CALL:tool(...)>` tags).

    Emits structured `GrammarEvent` instances immediately on the chunk that closes a
    `<nocicept .../>`, `<call ...>...</call>`, `<CALL:...(...)>`, `<obs ...>...</obs>`,
    `<verify .../>`, `<cortex ...>`, `</cortex>`, `<branch ...>`, or `</branch>` tag.
    """

    def __init__(self) -> None:
        self._text: str = ""
        self._scan_pos: int = 0
        self._events: List[GrammarEvent] = []

    @property
    def full_text(self) -> str:
        return self._text

    @property
    def events(self) -> List[GrammarEvent]:
        return list(self._events)

    def reset(self) -> None:
        self._text = ""
        self._scan_pos = 0
        self._events.clear()

    @staticmethod
    def _could_be_known_prefix(fragment: str) -> bool:
        for prefix in _KNOWN_TAG_STARTS:
            if prefix.startswith(fragment):
                return True
        return False

    def _try_parse_at(self, pos: int) -> Tuple[str, Optional[GrammarEvent]]:
        text = self._text
        n = len(text)
        rem = text[pos:]

        # Fast check for exact closing tags
        if rem.startswith("</cortex>"):
            end = pos + len("</cortex>")
            return (
                "complete",
                GrammarEvent(
                    kind=GrammarEventKind.CORTEX_CLOSE,
                    start=pos,
                    end=end,
                    raw="</cortex>",
                ),
            )
        if rem.startswith("</branch>"):
            end = pos + len("</branch>")
            return (
                "complete",
                GrammarEvent(
                    kind=GrammarEventKind.BRANCH_CLOSE,
                    start=pos,
                    end=end,
                    raw="</branch>",
                ),
            )

        # Legacy `<CALL:tool(...)>`
        if rem.startswith("<CALL:") or (len(rem) < len("<CALL:") and "<CALL:".startswith(rem)):
            return _match_legacy_call(text, pos)

        # Check known opening/self-closing tags
        tag_spec: Optional[Tuple[str, str]] = None
        for tag_name, tag_kind in (
            ("cortex", "open"),
            ("nocicept", "self"),
            ("call", "block"),
            ("obs", "block"),
            ("branch", "open"),
            ("verify", "self"),
        ):
            head = f"<{tag_name}"
            if rem.startswith(head):
                if len(rem) == len(head):
                    return ("incomplete", None)
                next_ch = rem[len(head)]
                if next_ch in (" ", "\t", "\n", "\r", ">", "/"):
                    tag_spec = (tag_name, tag_kind)
                    break

        if tag_spec is None:
            if self._could_be_known_prefix(rem):
                return ("incomplete", None)
            return ("nomatch", None)

        tag_name, tag_kind = tag_spec
        gt_idx = _find_tag_close_gt(text, pos + 1 + len(tag_name))
        if gt_idx == -1:
            return ("incomplete", None)

        open_tag_raw = text[pos : gt_idx + 1]
        is_self_closing = open_tag_raw.endswith("/>")
        attr_slice = text[pos + 1 + len(tag_name) : (gt_idx - 1 if is_self_closing else gt_idx)]
        attrs = _parse_attrs(attr_slice)

        if tag_kind == "open":
            kind = (
                GrammarEventKind.CORTEX_OPEN
                if tag_name == "cortex"
                else GrammarEventKind.BRANCH_OPEN
            )
            return (
                "complete",
                GrammarEvent(
                    kind=kind,
                    start=pos,
                    end=gt_idx + 1,
                    raw=open_tag_raw,
                    attributes=attrs,
                ),
            )

        if tag_kind == "self":
            if not is_self_closing:
                return ("nomatch", None)
            kind = (
                GrammarEventKind.NOCICEPT
                if tag_name == "nocicept"
                else GrammarEventKind.VERIFY
            )
            return (
                "complete",
                GrammarEvent(
                    kind=kind,
                    start=pos,
                    end=gt_idx + 1,
                    raw=open_tag_raw,
                    attributes=attrs,
                ),
            )

        # Block tags: `<call ...>...</call>` and `<obs ...>...</obs>`
        close_token = f"</{tag_name}>"
        close_pos = text.find(close_token, gt_idx + 1)
        if close_pos == -1:
            return ("incomplete", None)

        body = text[gt_idx + 1 : close_pos]
        end = close_pos + len(close_token)
        raw_full = text[pos:end]
        if tag_name == "call":
            tool = attrs.get("tool", "")
            kwargs = parse_tool_call_kwargs(tool, body)
            return (
                "complete",
                GrammarEvent(
                    kind=GrammarEventKind.CALL,
                    start=pos,
                    end=end,
                    raw=raw_full,
                    attributes=attrs,
                    body=body,
                    kwargs=kwargs,
                    is_legacy=False,
                ),
            )
        return (
            "complete",
            GrammarEvent(
                kind=GrammarEventKind.OBS,
                start=pos,
                end=end,
                raw=raw_full,
                attributes=attrs,
                body=body,
            ),
        )

    def feed(self, chunk: str) -> List[GrammarEvent]:
        if not chunk:
            return []
        self._text += chunk
        emitted: List[GrammarEvent] = []
        n = len(self._text)

        while self._scan_pos < n:
            lt_pos = self._text.find("<", self._scan_pos)
            if lt_pos == -1:
                self._scan_pos = n
                break
            status, event = self._try_parse_at(lt_pos)
            if status == "complete" and event is not None:
                self._events.append(event)
                emitted.append(event)
                self._scan_pos = event.end
            elif status == "incomplete":
                self._scan_pos = lt_pos
                break
            else:
                self._scan_pos = lt_pos + 1

        return emitted

    def flush(self) -> List[GrammarEvent]:
        """Finalizes scanning at end-of-stream (no partial tags are emitted as complete)."""
        return []


def parse_cognitive_grammar(text: str) -> List[GrammarEvent]:
    """Deterministically parses all `brain_v1` and legacy `<CALL:...>` events in `text`."""
    if not text:
        return []
    parser = StreamingCognitiveParser()
    events = parser.feed(text)
    events.extend(parser.flush())
    return events


def extract_obs_char_spans(text: str) -> List[Tuple[int, int]]:
    """
    Returns `(start, end)` character spans (inclusive start, exclusive end) for every
    `<obs ...>...</obs>` block in `text` using a linear-time quote-aware O(n) scanner
    (immune to ReDoS on repeated unclosed `<obs` tags and handles `>` inside quoted attrs).
    """
    if not text:
        return []
    spans: List[Tuple[int, int]] = []
    n = len(text)
    pos = 0
    close_tok = "</obs>"
    close_len = len(close_tok)

    while pos < n:
        start = text.find("<obs", pos)
        if start == -1:
            break
        after_head = start + 4
        if after_head >= n:
            break
        nxt = text[after_head]
        if nxt not in (" ", "\t", "\n", "\r", ">"):
            pos = after_head
            continue
        gt_idx = _find_tag_close_gt(text, after_head)
        if gt_idx == -1:
            break
        close_pos = text.find(close_tok, gt_idx + 1)
        if close_pos == -1:
            break
        end = close_pos + close_len
        spans.append((start, end))
        pos = end
    return spans


def _spans_overlap(a_start: int, a_end: int, spans: Sequence[Tuple[int, int]]) -> bool:
    if a_end <= a_start:
        return False
    for obs_start, obs_end in spans:
        if a_start < obs_end and obs_start < a_end:
            return True
    return False


def _normalize_offset_mapping(offset_mapping: Sequence[Any]) -> List[Tuple[int, int]]:
    if hasattr(offset_mapping, "tolist"):
        offset_mapping = offset_mapping.tolist()
    if len(offset_mapping) == 0:
        return []
    first = offset_mapping[0]
    if hasattr(first, "tolist"):
        first = first.tolist()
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


def _normalize_token_ids(token_ids: Any) -> List[int]:
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if (
        isinstance(token_ids, (list, tuple))
        and len(token_ids) == 1
        and isinstance(token_ids[0], (list, tuple))
    ):
        token_ids = token_ids[0]
    return [int(tid) for tid in token_ids]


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
    tokenizers without `return_offsets_mapping=True`. Groups incomplete UTF-8 sequences.
    """
    n_toks = len(token_ids)
    spans: List[Tuple[int, int]] = [(0, 0)] * n_toks
    cursor = 0
    text_len = len(text)
    i = 0

    while i < n_toks:
        piece = _decode_token_ids(tokenizer, [token_ids[i]])
        group_end = i + 1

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
            start_pos = cursor
            end_pos = min(text_len, cursor + matched_len)
            cursor = end_pos

        for k in range(i, group_end):
            spans[k] = (start_pos, end_pos)
        i = group_end

    return spans


def build_obs_token_mask(
    text: str,
    token_ids: Optional[Sequence[int]] = None,
    tokenizer: Optional[Any] = None,
    *,
    offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
    obs_char_spans: Optional[Sequence[Tuple[int, int]]] = None,
) -> List[int]:
    """
    Returns an exact binary mask over tokens with `0` on every token overlapping an
    `<obs ...>...</obs>` span and `1` elsewhere.

    Handles:
      1. Explicit `offset_mapping`,
      2. Fast tokenizers supporting `return_offsets_mapping=True`,
      3. Slow/custom tokenizers via deterministic decode-alignment, and
      4. UTF-8 byte-level (or char-level) fallback when `tokenizer` is `None`.
    """
    if not text and token_ids is None and offset_mapping is None:
        return []

    spans: List[Tuple[int, int]] = (
        extract_obs_char_spans(text)
        if obs_char_spans is None
        else [(int(s), int(e)) for s, e in obs_char_spans if int(e) > int(s)]
    )

    if offset_mapping is not None:
        pairs = _normalize_offset_mapping(offset_mapping)
        return [0 if _spans_overlap(s, e, spans) else 1 for s, e in pairs]

    if tokenizer is not None:
        target_ids = _normalize_token_ids(token_ids) if token_ids is not None else None

        if callable(tokenizer):
            for add_special in ((False, True) if target_ids is not None else (False,)):
                try:
                    enc = tokenizer(
                        text,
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
                            norm_ids = _normalize_token_ids(raw_ids)
                            if norm_ids == target_ids and len(pairs) == len(target_ids):
                                return [0 if _spans_overlap(s, e, spans) else 1 for s, e in pairs]

        if target_ids is None:
            if hasattr(tokenizer, "encode"):
                try:
                    raw_ids = tokenizer.encode(text, add_special_tokens=False)
                except TypeError:
                    raw_ids = tokenizer.encode(text)
            elif callable(tokenizer):
                enc = tokenizer(text)
                raw_ids = enc["input_ids"] if isinstance(enc, dict) else enc
            else:
                raise TypeError("tokenizer must provide `.encode(text)` or be callable.")
            target_ids = _normalize_token_ids(raw_ids)

        aligned_spans = _align_tokens_by_decoding(text, target_ids, tokenizer)
        return [0 if _spans_overlap(s, e, spans) else 1 for s, e in aligned_spans]

    if not text:
        return [1] * len(_normalize_token_ids(token_ids)) if token_ids is not None else []

    char_in_obs = [False] * len(text)
    for obs_start, obs_end in spans:
        lo = max(0, obs_start)
        hi = min(len(text), obs_end)
        for idx in range(lo, hi):
            char_in_obs[idx] = True

    byte_mask: List[int] = []
    for ch_idx, ch in enumerate(text):
        val = 0 if char_in_obs[ch_idx] else 1
        byte_mask.extend([val] * len(ch.encode("utf-8")))

    if token_ids is not None:
        norm_ids = _normalize_token_ids(token_ids)
        if len(norm_ids) == len(text) and len(byte_mask) != len(norm_ids):
            return [0 if in_obs else 1 for in_obs in char_in_obs]
    return byte_mask


def extract_verified_skill_traces(
    text: str,
    min_steps: int = 4,
) -> List[List[Dict[str, Any]]]:
    """
    Harvests contiguous `>= min_steps` chains of `<call> -> <obs> -> <verify status="PASS"/>`
    into `VerifiedToolStep`-compatible dicts for `CerebellarSkillCompiler`.

    A `<verify status="FAIL"/>`, `<cortex>` boundary, or `<branch>` boundary cleanly closes
    the current verified chain so failed or cross-branch steps never contaminate a skill trace.
    """
    events = parse_cognitive_grammar(text)
    threshold = max(1, int(min_steps))
    traces: List[List[Dict[str, Any]]] = []
    current_chain: List[Dict[str, Any]] = []

    pending_call: Optional[GrammarEvent] = None
    pending_obs: Optional[GrammarEvent] = None

    def _flush_chain() -> None:
        nonlocal current_chain
        if len(current_chain) >= threshold:
            traces.append(current_chain)
        current_chain = []

    for ev in events:
        if ev.kind in (
            GrammarEventKind.CORTEX_OPEN,
            GrammarEventKind.CORTEX_CLOSE,
            GrammarEventKind.BRANCH_OPEN,
            GrammarEventKind.BRANCH_CLOSE,
        ):
            _flush_chain()
            pending_call = None
            pending_obs = None
            continue

        if ev.kind == GrammarEventKind.CALL:
            pending_call = ev
            pending_obs = None
            continue

        if ev.kind == GrammarEventKind.OBS:
            if pending_call is not None:
                call_tool = pending_call.tool_name or ""
                obs_tool = ev.tool_name or call_tool
                if not call_tool or not obs_tool or call_tool == obs_tool:
                    pending_obs = ev
                else:
                    pending_call = None
                    pending_obs = None
            continue

        if ev.kind == GrammarEventKind.VERIFY:
            if ev.status == "PASS" and pending_call is not None and pending_obs is not None:
                tool_name = pending_call.tool_name or pending_obs.tool_name or "unknown"
                kwargs = dict(pending_call.kwargs)
                python_expr: Optional[str] = None
                if tool_name == "sympy_calc" and isinstance(kwargs.get("expression"), str):
                    python_expr = kwargs["expression"]
                current_chain.append(
                    {
                        "tool_name": tool_name,
                        "kwargs": kwargs,
                        "output": pending_obs.body.strip(),
                        "python_expr": python_expr,
                        "verify_source": ev.source or tool_name,
                    }
                )
            else:
                _flush_chain()
            pending_call = None
            pending_obs = None

    _flush_chain()
    return traces


__all__ = [
    "GrammarEventKind",
    "GrammarEvent",
    "StreamingCognitiveParser",
    "format_cortex_open",
    "format_cortex_close",
    "format_cortex_block",
    "format_nocicept",
    "format_call",
    "format_legacy_call",
    "format_obs",
    "format_branch_open",
    "format_branch_close",
    "format_verify",
    "parse_tool_call_kwargs",
    "parse_cognitive_grammar",
    "extract_obs_char_spans",
    "build_obs_token_mask",
    "extract_verified_skill_traces",
]
