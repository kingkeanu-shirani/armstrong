from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "parse_task_queue.py"

SAMPLE_MARKDOWN = """Armstrong_Task_Queue — Gemini Web <-> Antigravity Two-Way MCP Bus

Template:
Task ID: TASK-YYYYMMDD-01
Status: PENDING
Priority: P1

ACTIVE TASK QUEUE

Task ID: TASK-20261230-19A
Status: COMPLETED (abc1234, 2026-12-30T09:00:04Z)
Goal / Spec:
Done task.

Task ID: TASK-20261229-17D
Status: IN\\_PROGRESS (claimed 2026-12-31T07:18:00Z, commit=2026b62063db)
Goal / Spec:
Running wave 17D.

Task ID: TASK-20261229-17E
Status: QUEUED\\_AFTER\\_TASK\\_20261229\\_17D
Goal / Spec:
Waiting on 17D.
"""

SAMPLE_MARKDOWN_WITH_PENDING = """Header
Task ID: TASK-YYYYMMDD-01
Status: PENDING

ACTIVE TASK QUEUE

Task ID: TASK-20261231-20A
Status: PENDING
Priority: P0
Goal / Spec:
Run the next frontier wave.

Task ID: TASK-20261230-19B
Status: COMPLETED (deadbeef, 2026-12-30T15:56:00Z)
"""


def _make_doc_json(text: str, revision_id: str = "REV-TEST-123") -> dict:
    elements = []
    idx = 1
    for line in text.splitlines(keepends=True):
        end = idx + len(line)
        elements.append(
            {
                "startIndex": idx,
                "endIndex": end,
                "paragraph": {
                    "elements": [
                        {
                            "startIndex": idx,
                            "endIndex": end,
                            "textRun": {"content": line},
                        }
                    ]
                },
            }
        )
        idx = end
    return {
        "content": {
            "title": "Armstrong_Task_Queue",
            "revisionId": revision_id,
            "tabs": [{"documentTab": {"body": {"content": elements}}}],
        }
    }


def _run_parser(args: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        check=False,
    )


def test_ignores_template_pending_before_active_queue() -> None:
    proc = _run_parser(["--json"], stdin_text=SAMPLE_MARKDOWN)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["verdict"] == "IDLE"
    assert data["pending_tasks"] == []
    assert [t["task_id"] for t in data["in_progress_tasks"]] == ["TASK-20261229-17D"]
    assert data["in_progress_tasks"][0]["status_kind"] == "IN_PROGRESS"


def test_detects_real_pending_task_in_markdown() -> None:
    proc = _run_parser(["--json"], stdin_text=SAMPLE_MARKDOWN_WITH_PENDING)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["verdict"] == "PENDING"
    assert len(data["pending_tasks"]) == 1
    task = data["pending_tasks"][0]
    assert task["task_id"] == "TASK-20261231-20A"
    assert "Run the next frontier wave." in task["body"]


def test_parses_docs_mcp_json_and_extracts_revision_id(tmp_path: Path) -> None:
    doc_path = tmp_path / "read_doc_output.txt"
    doc_path.write_text(json.dumps(_make_doc_json(SAMPLE_MARKDOWN_WITH_PENDING, "REV-XYZ")), encoding="utf-8")
    proc = _run_parser(["--doc-json", str(doc_path), "--json"])
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["revision_id"] == "REV-XYZ"
    assert data["verdict"] == "PENDING"
    assert data["pending_tasks"][0]["task_id"] == "TASK-20261231-20A"


def test_human_readable_idle_line() -> None:
    proc = _run_parser([], stdin_text=SAMPLE_MARKDOWN)
    assert proc.returncode == 0, proc.stderr
    first_line = proc.stdout.splitlines()[0]
    assert first_line.startswith("IDLE:")
    assert "0 PENDING" in first_line
    assert "TASK-20261229-17D" in first_line


def test_fails_loudly_on_empty_or_malformed_input() -> None:
    empty_proc = _run_parser([], stdin_text="")
    assert empty_proc.returncode == 2
    assert "empty input" in empty_proc.stderr

    no_hdr_proc = _run_parser([], stdin_text="403 Forbidden\n")
    assert no_hdr_proc.returncode == 2
    assert "ACTIVE TASK QUEUE" in no_hdr_proc.stderr

