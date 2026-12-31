#!/usr/bin/env python3
"""Fast, deterministic parser for Armstrong_Task_Queue (Markdown or docs/read_doc JSON).

Eliminates multi-turn paging over 1+ MB Google Docs JSON in the 15-minute
`armstrong-task-queue` automation by extracting only tasks under
`ACTIVE TASK QUEUE` and printing a compact verdict:
  - `BUSY: ...`    when `--check-lock` sees an active lock or pipeline process
  - `IDLE: ...`    when 0 `Status: PENDING` tasks exist under `ACTIVE TASK QUEUE`
  - `PENDING: ...` when a `Status: PENDING` task is ready, followed by its spec block
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_LOCK_FILE = Path(os.environ.get("ARMSTRONG_QUEUE_LOCK", "/tmp/armstrong_task_queue.lock"))
DEFAULT_PROC_PATTERN = os.environ.get(
    "ARMSTRONG_QUEUE_PROC_PATTERN",
    r"25_run_scientific|20_runpod_|18_run_v080|17_run_compression|16_launch_cloud|15_run_real|12_run_omega|run_wave.*cloud|pytest|runpodctl",
)

_TASK_ID_RE = re.compile(r"^Task ID:\s*(TASK-[0-9A-Za-z._-]+)\s*$")
_STATUS_RE = re.compile(r"^Status:\s*(.+?)\s*$")
_ACTIVE_HEADER_RE = re.compile(r"^(?:#+\s*)?ACTIVE TASK QUEUE\s*$")


def _unescape_gdocs_md(text: str) -> str:
    """Undo gdocs CLI Markdown backslash escapes (e.g. `IN\\_PROGRESS`, `\\[`)."""
    return re.sub(r"\\([_\[\]*`~<>\\])", r"\1", text)


def extract_text_from_doc_json(raw_json: str) -> tuple[str, str | None]:
    """Extract plain text and revisionId from a docs/read_doc JSON payload."""
    data = json.loads(raw_json)
    content = data.get("content", data)
    revision_id = content.get("revisionId")

    chunks: list[str] = []
    tabs = content.get("tabs")
    if isinstance(tabs, list) and tabs:
        body_items = []
        for tab in tabs:
            body_items.extend(tab.get("documentTab", {}).get("body", {}).get("content", []))
    else:
        body_items = content.get("body", {}).get("content", [])

    for el in body_items:
        para = el.get("paragraph")
        if not para:
            continue
        for pe in para.get("elements", []):
            tr = pe.get("textRun")
            if tr and "content" in tr:
                chunks.append(tr["content"])
    return "".join(chunks), revision_id


def _classify_status(status_line: str) -> str:
    token = status_line.strip().split()[0].rstrip(".,:;(") if status_line.strip() else ""
    upper = token.upper()
    if upper == "PENDING":
        return "PENDING"
    if upper.startswith("IN_PROGRESS"):
        return "IN_PROGRESS"
    if upper.startswith("QUEUED_AFTER"):
        return "QUEUED"
    if upper.startswith("COMPLETED"):
        return "COMPLETED"
    if upper.startswith("FAILED") or upper.startswith("BLOCKED") or upper.startswith("STOPPED"):
        return "FAILED_OR_BLOCKED"
    if upper.startswith("SUPERSEDED") or upper.startswith("NOT_ACCEPTED") or upper.startswith("HOLD"):
        return "INACTIVE"
    return upper or "UNKNOWN"


def parse_queue_text(text: str, *, unescape_markdown: bool = True) -> dict[str, Any]:
    lines = text.splitlines()
    active_start = 0
    found_header = False
    for idx, raw_line in enumerate(lines):
        cleaned = _unescape_gdocs_md(raw_line).strip() if unescape_markdown else raw_line.strip()
        if _ACTIVE_HEADER_RE.match(cleaned):
            active_start = idx + 1
            found_header = True
            break

    tasks: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    body_lines: list[str] = []

    def _flush() -> None:
        nonlocal current, body_lines
        if current is not None:
            current["body"] = "\n".join(body_lines).strip()
            tasks.append(current)
            current = None
            body_lines = []

    for rel_idx, raw_line in enumerate(lines[active_start:], start=active_start + 1):
        cleaned = _unescape_gdocs_md(raw_line) if unescape_markdown else raw_line
        stripped = cleaned.strip()
        m_id = _TASK_ID_RE.match(stripped)
        if m_id:
            _flush()
            current = {
                "task_id": m_id.group(1),
                "line": rel_idx,
                "status_raw": "",
                "status_kind": "UNKNOWN",
                "body": "",
            }
            body_lines = [cleaned]
            continue

        if current is not None:
            if not current["status_raw"]:
                m_st = _STATUS_RE.match(stripped)
                if m_st:
                    current["status_raw"] = m_st.group(1)
                    current["status_kind"] = _classify_status(m_st.group(1))
            body_lines.append(cleaned)

    _flush()

    pending = [t for t in tasks if t["status_kind"] == "PENDING"]
    in_progress = [t for t in tasks if t["status_kind"] == "IN_PROGRESS"]
    queued = [t for t in tasks if t["status_kind"] == "QUEUED"]

    return {
        "found_active_header": found_header,
        "total_tasks": len(tasks),
        "pending_tasks": pending,
        "in_progress_tasks": in_progress,
        "queued_tasks": queued,
    }


def check_local_busy(lock_file: Path = DEFAULT_LOCK_FILE, proc_pattern: str = DEFAULT_PROC_PATTERN) -> list[str]:
    reasons: list[str] = []
    if lock_file.is_file():
        meta = lock_file.read_text(encoding="utf-8", errors="ignore").strip().replace("\n", ", ")
        m_pid = re.search(r"\bpid=(\d+)", meta)
        if m_pid:
            pid = int(m_pid.group(1))
            try:
                os.kill(pid, 0)
                reasons.append(f"lock_alive({lock_file}: {meta})")
            except OSError:
                pass
        elif meta:
            reasons.append(f"lock_present({lock_file}: {meta})")

    try:
        ps_out = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        ps_out = ""

    pat = re.compile(proc_pattern)
    my_pid = os.getpid()
    parent_pid = os.getppid()
    for line in ps_out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_str, cmd = parts
        if not pid_str.isdigit():
            continue
        pid = int(pid_str)
        if pid in (my_pid, parent_pid):
            continue
        if "parse_task_queue.py" in cmd or "run_queue_tick_lock.sh" in cmd:
            continue
        if pat.search(cmd):
            reasons.append(f"active_proc(pid={pid}: {cmd[:120]})")
    return reasons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse Armstrong_Task_Queue cleanly in one pass.")
    parser.add_argument("--doc-json", type=Path, help="Path to saved docs/read_doc JSON output.")
    parser.add_argument("--markdown-file", type=Path, help="Path to Markdown file (otherwise reads stdin).")
    parser.add_argument("--check-lock", action="store_true", help="Also check local lockfile and active pipeline processes.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output.")
    parser.add_argument("--max-body-chars", type=int, default=8000, help="Max chars of PENDING task body to print.")
    args = parser.parse_args(argv)

    revision_id: str | None = None
    if args.doc_json:
        raw = args.doc_json.read_text(encoding="utf-8")
        text, revision_id = extract_text_from_doc_json(raw)
        parsed = parse_queue_text(text, unescape_markdown=False)
    elif args.markdown_file:
        text = args.markdown_file.read_text(encoding="utf-8")
        parsed = parse_queue_text(text, unescape_markdown=True)
    else:
        text = sys.stdin.read()
        if text.lstrip().startswith("{"):
            text, revision_id = extract_text_from_doc_json(text)
            parsed = parse_queue_text(text, unescape_markdown=False)
        else:
            parsed = parse_queue_text(text, unescape_markdown=True)

    if not text.strip():
        print("ERROR: empty input from Google Doc reader; fall back to docs/read_doc.", file=sys.stderr)
        return 2
    if not parsed["found_active_header"]:
        print(
            "ERROR: 'ACTIVE TASK QUEUE' header not found (truncated or failed read); fall back to docs/read_doc.",
            file=sys.stderr,
        )
        return 2

    busy_reasons = check_local_busy() if args.check_lock else []

    if busy_reasons:
        verdict = "BUSY"
    elif parsed["pending_tasks"]:
        verdict = "PENDING"
    else:
        verdict = "IDLE"

    result = {
        "verdict": verdict,
        "revision_id": revision_id,
        "busy_reasons": busy_reasons,
        **parsed,
    }

    if args.as_json:
        print(json.dumps(result, indent=2))
        return 0

    in_prog_ids = [t["task_id"] for t in parsed["in_progress_tasks"]]
    if verdict == "BUSY":
        print(
            f"BUSY: active worker/process detected ({'; '.join(busy_reasons[:3])}); "
            f"PENDING={len(parsed['pending_tasks'])}, IN_PROGRESS={in_prog_ids}"
        )
        return 0

    if verdict == "IDLE":
        suffix = f" (IN_PROGRESS: {', '.join(in_prog_ids)})" if in_prog_ids else ""
        print(f"IDLE: Checked Armstrong_Task_Queue: 0 PENDING tasks{suffix}.")
        return 0

    top = parsed["pending_tasks"][0]
    rev_note = f", revisionId={revision_id}" if revision_id else ""
    print(
        f"PENDING: {top['task_id']} (line={top['line']}{rev_note}, "
        f"total_pending={len(parsed['pending_tasks'])}, IN_PROGRESS={in_prog_ids})"
    )
    print("---")
    body = top["body"]
    if len(body) > args.max_body_chars:
        body = body[: args.max_body_chars] + "\n... [truncated]"
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
