#!/usr/bin/env python3
"""Deterministically sync reviewer-owned closing statuses into both closure ledgers.

Governance (Step 7.4):
  - Requires `--commit-sha` (never restores old closings from `verdicts.jsonl`).
  - Copies `files_changed`, `regression_test`, `evidence_class`, `sample_size`
    (positive int or `"code check"`), `evidence_path`, and `verdict_note (@sha7)`.
  - Refuses ANY closing status (`CLOSED_VERIFIED`, `CLOSED_NEGATIVE_RESULT`,
    `CLAIM_WITHDRAWN`) unless `evidence_class`, `sample_size`, and an existing
    on-disk `evidence_path` are all present and valid.
  - Enforces `real_weights_*` evidence classes only when real weights were measured
    (numeric `sample_size > 0`, never `"code check"`).
  - Orders rows: `OPEN` first, then `PENDING_GPU`, then closed statuses, sorted
    numerically by `(major, minor)` issue ID within each group.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REVIEWER_ALLOWED_STATUSES = frozenset(
    {"CLOSED_VERIFIED", "CLOSED_NEGATIVE_RESULT", "CLAIM_WITHDRAWN", "REOPENED", "OPEN", "PENDING_GPU"}
)
CLOSING_STATUSES = frozenset({"CLOSED_VERIFIED", "CLOSED_NEGATIVE_RESULT", "CLAIM_WITHDRAWN"})
ALLOWED_EVIDENCE_CLASSES = frozenset(
    {"real_weights_gpu", "real_weights_cpu", "random_mini", "projection", "solver_or_simulation", "code_check"}
)
REAL_WEIGHTS_CLASSES = frozenset({"real_weights_gpu", "real_weights_cpu"})

DEFAULT_VERDICTS_PATH = Path.home() / ".local/share/armstrong_reviews/verdicts.jsonl"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _issue_sort_key(row_line: str) -> Tuple[int, int]:
    cols = [c.strip() for c in row_line.split("|")[1:-1]]
    iid = cols[0].strip("` ")
    parts = iid.split(".")
    try:
        return (int(parts[0]), int(parts[1]))
    except Exception:
        return (999, 999)


def _status_bucket(status: str) -> int:
    st = status.strip("` ")
    if st in ("OPEN", "REOPENED"):
        return 0
    if st == "PENDING_GPU":
        return 1
    return 2


def _resolve_evidence_path(raw_path: str, repo_root: Path) -> Optional[Path]:
    s = str(raw_path or "").strip()
    if not s or s in ("—", "-", "None", "null"):
        return None
    p = Path(s).expanduser()
    if p.exists():
        return p
    rel = repo_root / s
    if rel.exists():
        return rel
    return None


def _validate_sample_size(raw_n: object, evidence_class: str, *, is_closing: bool) -> str:
    if isinstance(raw_n, bool):
        raise ValueError(f"Invalid boolean sample_size: {raw_n!r}")
    if isinstance(raw_n, int):
        if is_closing and raw_n <= 0:
            raise ValueError(f"Closed issue requires sample_size > 0 or 'code check'; got {raw_n!r}")
        if evidence_class in REAL_WEIGHTS_CLASSES and raw_n <= 0:
            raise ValueError(f"real_weights_* evidence requires numeric sample_size > 0; got {raw_n!r}")
        return str(raw_n)
    s = str(raw_n if raw_n is not None else "").strip()
    if s.lower() == "code check":
        if evidence_class in REAL_WEIGHTS_CLASSES:
            raise ValueError(
                f"evidence_class={evidence_class!r} is only for real-weight results, not 'code check'."
            )
        return "code check"
    if s.isdigit():
        val = int(s)
        if is_closing and val <= 0:
            raise ValueError(f"Closed issue requires sample_size > 0 or 'code check'; got {raw_n!r}")
        return str(val)
    if is_closing:
        raise ValueError(f"Closed issue requires sample_size (positive int or 'code check'); got {raw_n!r}")
    return s if s else "0"


def _validate_record(rec: dict, lineno: int, verdicts_path: Path, repo_root: Path) -> Tuple[str, str, str, str]:
    st = str(rec.get("status", "")).strip()
    if st not in REVIEWER_ALLOWED_STATUSES:
        raise ValueError(f"Invalid reviewer status {st!r} at {verdicts_path}:{lineno}")

    iid = str(rec.get("issue_id", "")).strip()
    if not iid:
        raise ValueError(f"Missing issue_id at {verdicts_path}:{lineno}")

    is_closing = st in CLOSING_STATUSES
    ev_class = str(rec.get("evidence_class", "") or "").strip()
    raw_n = rec.get("sample_size")
    raw_path = str(rec.get("evidence_path", "") or "").strip()

    if is_closing:
        if ev_class not in ALLOWED_EVIDENCE_CLASSES:
            raise ValueError(
                f"Refusing to close issue {iid} without valid evidence_class "
                f"(allowed={sorted(ALLOWED_EVIDENCE_CLASSES)}, got {ev_class!r}) at {verdicts_path}:{lineno}"
            )
        n_str = _validate_sample_size(raw_n, ev_class, is_closing=True)
        resolved = _resolve_evidence_path(raw_path, repo_root)
        if resolved is None:
            raise ValueError(
                f"Refusing to close issue {iid}: evidence_path does not exist on disk ({raw_path!r}) at {verdicts_path}:{lineno}"
            )
        if resolved.is_file() and resolved.stat().st_size == 0:
            raise ValueError(
                f"Refusing to close issue {iid}: evidence_path is empty ({resolved}) at {verdicts_path}:{lineno}"
            )
        if resolved.is_dir() and not any(resolved.iterdir()):
            raise ValueError(
                f"Refusing to close issue {iid}: evidence directory is empty ({resolved}) at {verdicts_path}:{lineno}"
            )
        return st, ev_class, n_str, raw_path

    # Non-closing statuses (OPEN, PENDING_GPU, REOPENED)
    if ev_class and ev_class not in ALLOWED_EVIDENCE_CLASSES:
        raise ValueError(f"Invalid evidence_class {ev_class!r} for issue {iid} at {verdicts_path}:{lineno}")
    n_str = _validate_sample_size(raw_n, ev_class, is_closing=False) if raw_n is not None else "0"
    return st, ev_class, n_str, raw_path


def sync_ledgers(
    verdicts_path: Path,
    *,
    commit_sha: str,
    ledger_paths: Optional[Sequence[Path]] = None,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, str]:
    sha_req = str(commit_sha or "").strip()
    if not sha_req or len(sha_req) < 7:
        raise ValueError("--commit-sha is required (at least 7 hex chars) to prevent restoring stale verdicts.")
    if not verdicts_path.is_file():
        raise FileNotFoundError(f"Reviewer verdicts file not found: {verdicts_path}")

    latest_by_issue: Dict[str, Tuple[dict, str, str, str, str]] = {}
    for lineno, line in enumerate(verdicts_path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        rec = json.loads(s)
        rec_sha = str(rec.get("commit_sha", "")).strip()
        if not (rec_sha == sha_req or rec_sha.startswith(sha_req) or sha_req.startswith(rec_sha)):
            continue
        st, ev_class, n_str, ev_path = _validate_record(rec, lineno, verdicts_path, repo_root)
        iid = str(rec["issue_id"]).strip()
        latest_by_issue[iid] = (rec, st, ev_class, n_str, ev_path)

    if not latest_by_issue:
        raise ValueError(f"No reviewer verdict records matched commit_sha={sha_req!r} in {verdicts_path}")

    targets = list(ledger_paths) if ledger_paths is not None else [
        repo_root / "docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md",
        repo_root / "artifacts/audit_overhaul_v110/TECHNICAL_ISSUES_CLOSURE_LEDGER.md",
    ]
    applied: Dict[str, str] = {}

    for ledger_path in targets:
        if not ledger_path.is_file():
            continue
        lines = ledger_path.read_text(encoding="utf-8").splitlines()
        out: List[str] = []
        table_rows: List[Tuple[int, Tuple[int, int], str]] = []
        in_table_body = False
        header_seen = False

        for ln in lines:
            if ln.startswith("| ID |"):
                header_seen = True
                out.append(ln)
                continue
            if header_seen and ln.startswith("|---"):
                in_table_body = True
                out.append(ln)
                continue
            if in_table_body and ln.startswith("| `"):
                cols = [c.strip() for c in ln.split("|")[1:-1]]
                iid = cols[0].strip("` ")
                if iid in latest_by_issue:
                    rec, st, ev_class, n_str, ev_path = latest_by_issue[iid]
                    cols[3] = f"`{st}`"
                    if rec.get("files_changed"):
                        cols[5] = str(rec["files_changed"]).replace("|", "\\|")
                    if rec.get("regression_test"):
                        cols[6] = str(rec["regression_test"]).replace("|", "\\|")
                    cols[7] = f"`{ev_class}`" if ev_class else "—"
                    cols[8] = n_str if (st in CLOSING_STATUSES or (n_str and n_str != "0")) else "—"
                    cols[9] = f"`{ev_path}`" if ev_path else "—"
                    verdict_note = str(
                        rec.get("evidence_summary")
                        or rec.get("summary")
                        or rec.get("adversarial_probe")
                        or "Reviewer verified"
                    ).replace("|", "\\|")
                    sha_short = str(rec.get("commit_sha", sha_req))[:7]
                    cols[10] = f"{verdict_note} (`@{sha_short}`)"
                    applied[iid] = st
                row_line = "| " + " | ".join(cols) + " |"
                table_rows.append((_status_bucket(cols[3]), _issue_sort_key(row_line), row_line))
                continue

            if in_table_body and not ln.startswith("|"):
                table_rows.sort(key=lambda item: (item[0], item[1]))
                out.extend(r[2] for r in table_rows)
                table_rows.clear()
                in_table_body = False
            out.append(ln)

        if table_rows:
            table_rows.sort(key=lambda item: (item[0], item[1]))
            out.extend(r[2] for r in table_rows)

        ledger_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return applied


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Mirror independent reviewer verdicts into closure ledgers.")
    ap.add_argument("--verdicts", type=Path, default=DEFAULT_VERDICTS_PATH)
    ap.add_argument("--commit-sha", required=True, help="Required commit SHA to match in verdicts JSONL.")
    args = ap.parse_args(argv)
    applied = sync_ledgers(args.verdicts, commit_sha=args.commit_sha)
    print(json.dumps({"synced_issues": len(applied), "commit_sha": args.commit_sha, "statuses": applied}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
