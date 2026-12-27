from __future__ import annotations

import ast
import json
import re
from typing import Any, List, Optional, Sequence, Set, Tuple, Union


_OPEN_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b", re.IGNORECASE)
_SAFE_TAG_RE = re.compile(r"<[^<>]+>")
_OBS_CLOSE_INJECT_RE = re.compile(r"</\s*obs\s*>", re.IGNORECASE)
_HTML_TRIGGERS = ("<html", "<script", "<style", "<!doctype")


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
        enable_prefill_skip: bool = True,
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
        from armstrong.experimental.cognitive_grammar import build_obs_token_mask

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
