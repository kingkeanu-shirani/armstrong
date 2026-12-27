#!/usr/bin/env python3
"""Deterministically sync reviewer-owned closing statuses from ~/.local/share/armstrong_reviews/verdicts.jsonl.

The implementer NEVER edits verdicts.jsonl and NEVER writes CLOSED_VERIFIED / CLOSED_NEGATIVE_RESULT /
CLAIM_WITHDRAWN / REOPENED directly; this script mirrors only the independent reviewer's verdicts
for a specified commit_sha into docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md and
artifacts/audit_overhaul_v110/TECHNICAL_ISSUES_CLOSURE_LEDGER.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

REVIEWER_ALLOWED_STATUSES = frozenset(
    {"CLOSED_VERIFIED", "CLOSED_NEGATIVE_RESULT", "CLAIM_WITHDRAWN", "REOPENED", "OPEN", "PENDING_GPU"}
)
DEFAULT_VERDICTS_PATH = Path.home() / ".local/share/armstrong_reviews/verdicts.jsonl"
REPO_ROOT = Path(__file__).resolve().parents[1]


def sync_ledgers(verdicts_path: Path, commit_sha: str | None = None) -> Dict[str, str]:
    if not verdicts_path.is_file():
        raise FileNotFoundError(f"Reviewer verdicts file not found: {verdicts_path}")
    latest_by_issue: Dict[str, dict] = {}
    for lineno, line in enumerate(verdicts_path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        rec = json.loads(s)
        if commit_sha and str(rec.get("commit_sha", "")).strip() != commit_sha:
            continue
        st = str(rec.get("status", "")).strip()
        if st not in REVIEWER_ALLOWED_STATUSES:
            raise ValueError(f"Invalid reviewer status {st!r} at {verdicts_path}:{lineno}")
        iid = str(rec["issue_id"]).strip()
        latest_by_issue[iid] = rec

    applied: Dict[str, str] = {}
    for ledger_path in (
        REPO_ROOT / "docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md",
        REPO_ROOT / "artifacts/audit_overhaul_v110/TECHNICAL_ISSUES_CLOSURE_LEDGER.md",
    ):
        if not ledger_path.is_file():
            continue
        lines = ledger_path.read_text(encoding="utf-8").splitlines()
        out = []
        open_rows = []
        closed_rows = []
        in_table = False
        for ln in lines:
            replaced = False
            for iid, rec in latest_by_issue.items():
                if ln.startswith(f"| `{iid}` |"):
                    in_table = True
                    cols = [c.strip() for c in ln.split("|")[1:-1]]
                    cols[3] = f"`{rec['status']}`"
                    verdict_note = str(
                        rec.get("evidence_summary") or rec.get("summary") or rec.get("adversarial_probe") or "Reviewer verified"
                    ).replace("|", "\\|")
                    sha_short = str(rec.get("commit_sha", ""))[:7]
                    cols[10] = f"{verdict_note} (`@{sha_short}`)"
                    row_line = "| " + " | ".join(cols) + " |"
                    if rec["status"] == "OPEN":
                        open_rows.append(row_line)
                    else:
                        closed_rows.append(row_line)
                    applied[iid] = str(rec["status"])
                    replaced = True
                    break
            if not replaced:
                if in_table and not ln.startswith("|"):
                    out.extend(open_rows)
                    out.extend(closed_rows)
                    open_rows.clear()
                    closed_rows.clear()
                    in_table = False
                out.append(ln)
        if open_rows or closed_rows:
            out.extend(open_rows)
            out.extend(closed_rows)
        ledger_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return applied


def main() -> int:
    ap = argparse.ArgumentParser(description="Mirror independent reviewer verdicts into closure ledgers.")
    ap.add_argument("--verdicts", type=Path, default=DEFAULT_VERDICTS_PATH)
    ap.add_argument("--commit-sha", default=None)
    args = ap.parse_args()
    applied = sync_ledgers(args.verdicts, commit_sha=args.commit_sha)
    print(json.dumps({"synced_issues": len(applied), "statuses": applied}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
