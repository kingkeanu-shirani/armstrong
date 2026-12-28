from __future__ import annotations

import ast
import json
import re
from typing import Any, List, Optional, Sequence, Set, Tuple, Union


_OPEN_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b", re.IGNORECASE)
_SAFE_TAG_RE = re.compile(r"<[^<>]+>")
_OBS_CLOSE_INJECT_RE = re.compile(r"</\s*obs\s*>", re.IGNORECASE)
_HTML_TRIGGERS = ("<html", "<script", "<style", "<!doctype")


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


def extract_obs_char_spans(text: str) -> List[Tuple[int, int]]:
    """Returns `(start, end)` character spans for every `<obs ...>...</obs>` block in linear time."""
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
    """Returns a binary mask with `0` on tokens overlapping `<obs ...>...</obs>` and `1` elsewhere."""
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
                    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=add_special)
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
        for idx in range(max(0, obs_start), min(len(text), obs_end)):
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


def _strip_script_and_style_blocks(text: str) -> str:
    """Linear-time O(n) stripper for closed AND unclosed <script>/<style> blocks."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        match = _OPEN_SCRIPT_STYLE_RE.search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        out.append(text[pos : match.start()])
        out.append(" ")
        tag = match.group(1).lower()
        close_re = re.compile(rf"</{tag}\s*>", re.IGNORECASE)
        close_match = close_re.search(text, match.end())
        if close_match is None:
            # Unclosed <script> or <style>: drop remainder safely
            break
        pos = close_match.end()
    return "".join(out)


def _strip_html_noise(text: str) -> str:
    """Strips HTML tags and script/style blocks (including unclosed/nested tags) in linear time."""
    cleaned = text
    for _ in range(3):
        cleaned = _strip_script_and_style_blocks(cleaned)
        cleaned = _SAFE_TAG_RE.sub(" ", cleaned)
        low = cleaned.lower()
        if "<script" not in low and "<style" not in low:
            break
    # Drop any residual unclosed <script or <style fragment
    cleaned = _strip_script_and_style_blocks(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class ThalamusSensoryGate:
    """
    Thalamic Relay & Context Filter:
      1. Compresses verbose tool payloads (HTML dumps, stack traces, JSON blobs) into high-signal
         Observation Deltas before they enter the cortical 262K DeltaNet/Attention KV cache.
      2. Provides the passive late-layer MoE prefill-skip set (`Cale` nest-inspired optimization)
         so reading big tool outputs runs shared experts without burning top-8 routed expert FLOPs.
    """

    def __init__(
        self,
        max_chars: int = 2048,
        enable_prefill_skip: bool = False,
        skip_layer_range: Tuple[int, int] = (24, 36),
    ) -> None:
        self.max_chars = max_chars
        self.enable_prefill_skip = enable_prefill_skip
        self.skip_layer_range = skip_layer_range

    def prefill_skip_layers(self) -> Set[int]:
        if not self.enable_prefill_skip:
            return set()
        lo, hi = self.skip_layer_range
        return set(range(lo, hi))

    def compute_obs_prefill_skip_mask(
        self,
        text: str,
        token_ids: Optional[Sequence[int]] = None,
        tokenizer: Optional[Any] = None,
        *,
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
        as_int: bool = False,
    ) -> Union[List[bool], List[int]]:
        """
        Returns an exact per-token mask over `<obs ...>...</obs>` spans where `True` (or `1`
        when `as_int=True`) marks tokens inside an observation payload eligible for late-layer
        routed-MoE prefill skipping, and `False` (or `0`) marks cortical reasoning tokens.
        """
        safe_text = "" if text is None else str(text)
        loss_mask = build_obs_token_mask(
            safe_text,
            token_ids=token_ids,
            tokenizer=tokenizer,
            offset_mapping=offset_mapping,
        )
        # build_obs_token_mask marks 0 inside <obs>...</obs> and 1 elsewhere; invert for obs skip mask.
        if as_int:
            return [1 if m == 0 else 0 for m in loss_mask]
        return [m == 0 for m in loss_mask]

    def should_skip_routed_moe_for_span(
        self,
        is_obs_token: Union[bool, int],
        layer_idx: int,
    ) -> bool:
        """
        Returns True iff late-layer prefill skip is enabled, `is_obs_token` is truthy
        (token belongs to an `<obs ...>...</obs>` span), and `layer_idx` falls within
        `self.skip_layer_range` (default layers 24..36).
        """
        if not self.enable_prefill_skip or not bool(is_obs_token):
            return False
        lo, hi = self.skip_layer_range
        return int(lo) <= int(layer_idx) < int(hi)

    def filter_tool_observation(self, tool_name: str, raw_output: str) -> str:
        safe_tool = (
            str(tool_name)
            .replace("\x00", "")
            .replace("'", "")
            .replace('"', "")
            .replace("<", "")
            .replace(">", "")
        )
        cleaned = "" if raw_output is None else str(raw_output).replace("\x00", "").strip()
        limit = max(0, int(self.max_chars))

        # Strip HTML script/style noise (including unclosed/nested tags) in linear time
        low = cleaned.lower()
        if any(tok in low for tok in _HTML_TRIGGERS):
            cleaned = _strip_html_noise(cleaned)

        # Compact large JSON payloads cleanly
        if cleaned.startswith("{") or cleaned.startswith("["):
            try:
                parsed = json.loads(cleaned)
                cleaned = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
            except (json.JSONDecodeError, ValueError, RecursionError):
                pass

        # Extract Python traceback root cause if sandbox failed and stack has >14 lines
        if "Traceback (most recent call last):" in cleaned and len(cleaned) > limit:
            lines = cleaned.splitlines()
            if len(lines) > 14:
                head = "\n".join(lines[:4])
                tail = "\n".join(lines[-10:])
                cleaned = f"{head}\n  ... [Thalamus compressed {len(lines) - 14} stack lines] ...\n{tail}"

        # Neutralize any embedded </obs> breakout injection before and after length gating
        cleaned = _OBS_CLOSE_INJECT_RE.sub(r"<\/obs>", cleaned)

        if limit == 0:
            cleaned = ""
        elif len(cleaned) > limit:
            probe_marker = f" ... [Thalamus gated {len(cleaned)} chars from {safe_tool}] ... "
            if limit >= len(probe_marker) + 8:
                available = limit - len(probe_marker)
                head_len = available // 2
                tail_len = available - head_len
                omitted = max(0, len(cleaned) - head_len - tail_len)
                marker = f" ... [Thalamus gated {omitted} chars from {safe_tool}] ... "
                rem = max(0, limit - len(marker))
                head_len = rem // 2
                tail_len = rem - head_len
                tail_slice = cleaned[-tail_len:] if tail_len > 0 else ""
                cleaned = cleaned[:head_len] + marker + tail_slice
            elif limit <= 3:
                cleaned = cleaned[:limit]
            else:
                cleaned = cleaned[: limit - 3] + "..."

        # Final post-slice safety guard against accidental </obs> reassembly
        if _OBS_CLOSE_INJECT_RE.search(cleaned):
            cleaned = _OBS_CLOSE_INJECT_RE.sub(r"<\/obs>", cleaned)[:limit]

        return f"<obs tool='{safe_tool}'>{cleaned}</obs>"

    @staticmethod
    def summarize_python_ast(source_code: str) -> str:
        """Compresses a large Python file into an structural AST skeleton for repository navigation."""
        if not isinstance(source_code, str):
            source_code = "" if source_code is None else str(source_code)
        sanitized = source_code.replace("\x00", "")
        try:
            tree = ast.parse(sanitized)
        except (SyntaxError, ValueError, RecursionError, MemoryError, TypeError):
            return sanitized[:1024]
        items = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                items.append(f"class {node.name}: methods={methods}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                items.append(f"def {node.name}({', '.join(args)})")
        return "\n".join(items)
