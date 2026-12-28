from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


def iter_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    """
    Streams JSONL records splitting strictly on physical `\\n` line endings,
    preserving embedded Unicode separators (e.g. \\u2028, \\u2029, \\x85) inside JSON strings.
    """
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8", newline="\n") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc


def read_jsonl(path: str | Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Reads up to `limit` JSONL records using physical-newline `iter_jsonl` parsing."""
    if limit is not None and limit <= 0:
        return []
    rows: List[Dict[str, Any]] = []
    for row in iter_jsonl(path):
        rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    return rows


__all__ = ["iter_jsonl", "read_jsonl"]
