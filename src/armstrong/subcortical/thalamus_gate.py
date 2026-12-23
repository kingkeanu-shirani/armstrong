from __future__ import annotations

import ast
import json
import re
from typing import Set, Tuple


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

    def filter_tool_observation(self, tool_name: str, raw_output: str) -> str:
        cleaned = raw_output.strip()
        # Strip HTML script/style noise if web retrieval returned raw markup
        if "<html" in cleaned.lower() or "<script" in cleaned.lower():
            cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", cleaned, flags=re.DOTALL | re.IGNORECASE)
            cleaned = re.sub(r"<[^>]+>", " ", cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()

        # Compact large JSON payloads cleanly
        if cleaned.startswith("{") or cleaned.startswith("["):
            try:
                parsed = json.loads(cleaned)
                cleaned = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
            except json.JSONDecodeError:
                pass

        # Extract Python traceback root cause if sandbox failed
        if "Traceback (most recent call last):" in cleaned and len(cleaned) > self.max_chars:
            lines = cleaned.splitlines()
            head = "\n".join(lines[:4])
            tail = "\n".join(lines[-10:])
            cleaned = f"{head}\n  ... [Thalamus compressed {len(lines) - 14} stack lines] ...\n{tail}"

        if len(cleaned) > self.max_chars:
            half = self.max_chars // 2 - 32
            cleaned = (
                cleaned[:half]
                + f" ... [Thalamus gated {len(cleaned) - 2 * half} chars from {tool_name}] ... "
                + cleaned[-half:]
            )
        return f"<obs tool='{tool_name}'>{cleaned}</obs>"

    @staticmethod
    def summarize_python_ast(source_code: str) -> str:
        """Compresses a large Python file into an structural AST skeleton for repository navigation."""
        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            return source_code[:1024]
        items = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                items.append(f"class {node.name}: methods={methods}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                items.append(f"def {node.name}({', '.join(args)})")
        return "\n".join(items)
