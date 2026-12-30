#!/usr/bin/env python3
"""Project Armstrong — Plane 2 Concurrent Deep Research & Mergeability Scout.

Runs continuously at low CPU priority (``nice -n 15``) inside its OWN advisory lock
(``/tmp/armstrong_research_scout.lock``) so it never blocks Plane 1.
Sweeps local exact ``< 8.0B`` & ``<= 1.0B`` parameter budgets, backlog deduplication,
and optional arXiv queries (disabled via ``--offline``). Zero cloud pod creations and
zero references to retired/banned default anchors.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cortex.shlora_recovery import compute_q35_sub8b_exact_budget, compute_sub6p4b_pareto_budget

DEFAULT_SCOUT_LOCK = Path("/tmp/armstrong_research_scout.lock")
DEFAULT_BACKLOG_PATH = _REPO_ROOT / "artifacts/research_backlog.jsonl"
DEFAULT_REPORT_PATH = _REPO_ROOT / "artifacts/research_scout/latest_scout_report.json"
SCOUT_VERSION = "v1.2.0d"
_STOP_REQUESTED = False


def _handle_stop(_signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def fetch_arxiv_titles(query: str = "MoE+pruning+OR+on-policy+distillation", max_results: int = 5) -> List[Dict[str, str]]:
    url = (
        "https://export.arxiv.org/api/query?"
        + urllib.parse.urlencode({"search_query": f"all:{query}", "sortBy": "submittedDate", "sortOrder": "descending", "max_results": int(max_results)})
    )
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        out: List[Dict[str, str]] = []
        for ent in root.findall("a:entry", ns):
            title = " ".join((ent.findtext("a:title", default="", namespaces=ns) or "").split())
            aid = (ent.findtext("a:id", default="", namespaces=ns) or "").strip()
            if title:
                out.append({"title": title, "id": aid})
        return out
    except (urllib.error.URLError, ET.ParseError, OSError, TimeoutError):
        return []


def build_candidate_tasks() -> List[Dict[str, Any]]:
    sub8b = compute_q35_sub8b_exact_budget(total_bases=1240, bf16_delta_params=276_990_000, mtp_retained_experts=64, visual_bits=4)
    sub64b = compute_sub6p4b_pareto_budget(exec_singletons=440, light_subnet_experts=640, light_width_ratio=0.5, more_r2_saved_experts=60, exec_bits=3, lm_head_bits=4)
    ts = utc_now_iso()
    return [
        {
            "task_id": "SCOUT-V120D-STEP0-JOINT-SUB8B-R128",
            "created_utc": ts,
            "status": "CANDIDATE",
            "cloud_cost_usd": 0.0,
            "roi_score": 9.8,
            "param_delta": -28_626_069_704,
            "baseline_accuracy": 0.0,
            "expected_accuracy_gain": 0.25,
            "real_autoregressive": True,
            "is_proxy_saturated": False,
            "projected_params_b": sub8b["total_logical_params_b"],
            "projected_dir_gb": sub8b["total_dir_est_gb_decimal"],
            "notes": "Step-0 joint ridge router + RMSNorm + mixer/shared_expert + r=128 ShLoRA + rank-4 tilted-novice recovery with decision-entry top-K Teacher-KL.",
        },
        {
            "task_id": "SCOUT-V150-PATHWAYB-715M-ALLDEPTH-LOOP",
            "created_utc": ts,
            "status": "CANDIDATE",
            "cloud_cost_usd": 0.0,
            "roi_score": 9.6,
            "param_delta": -35_236_096_496,
            "baseline_accuracy": 0.1328,
            "expected_accuracy_gain": 0.20,
            "real_autoregressive": True,
            "is_proxy_saturated": False,
            "projected_params_b": 0.715726,
            "notes": "Armstrong-1B (715.73M) all-depth LoopRes/CLR stochastic-depth supervision fixing Wave 18A R=8 OOD NLL drift.",
        },
        {
            "task_id": "SCOUT-V120D-SUB6P4B-W3-LIGHTSUBNET",
            "created_utc": ts,
            "status": "CANDIDATE",
            "cloud_cost_usd": 0.0,
            "roi_score": 9.1,
            "param_delta": -29_551_822_704,
            "baseline_accuracy": 0.0,
            "expected_accuracy_gain": 0.10,
            "real_autoregressive": True,
            "is_proxy_saturated": False,
            "projected_params_b": sub64b["total_logical_params_b"],
            "projected_dir_gb": sub64b["total_dir_est_gb_decimal"],
            "notes": "Pareto frontier W3 executive singletons + 2-bit Light Subnets + MoRE(R=2) staying strictly <= 6.4B and <= 4.50 GB.",
        },
    ]


def append_new_candidates(backlog_path: Path, candidates: Sequence[Dict[str, Any]]) -> int:
    backlog_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if backlog_path.is_file():
        for ln in backlog_path.read_text(encoding="utf-8").splitlines():
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict) and obj.get("task_id"):
                    seen.add(str(obj["task_id"]))
            except ValueError:
                continue
    added = 0
    with backlog_path.open("a", encoding="utf-8") as fh:
        for cand in candidates:
            tid = str(cand.get("task_id", ""))
            if not tid or tid in seen:
                continue
            fh.write(json.dumps(cand, ensure_ascii=False) + "\n")
            seen.add(tid)
            added += 1
    return added


def run_scout_pass(*, offline: bool, backlog_path: Path, report_path: Path) -> Dict[str, Any]:
    candidates = build_candidate_tasks()
    added = append_new_candidates(backlog_path, candidates)
    arxiv_hits = [] if offline else fetch_arxiv_titles()
    report = {
        "schema": "armstrong_research_scout_report_v1",
        "scout_version": SCOUT_VERSION,
        "timestamp_utc": utc_now_iso(),
        "pid": os.getpid(),
        "offline": bool(offline),
        "cloud_api_called": False,
        "pods_created": 0,
        "candidates_generated": len(candidates),
        "candidates_appended": int(added),
        "arxiv_hits": arxiv_hits,
        "top_candidate_id": candidates[0]["task_id"] if candidates else None,
    }
    atomic_write_json(report_path, report)
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Project Armstrong Plane-2 Parallel Research Scout")
    ap.add_argument("--once", action="store_true", default=False)
    ap.add_argument("--offline", action="store_true", default=False)
    ap.add_argument("--interval-sec", type=int, default=1800)
    ap.add_argument("--backlog-path", default=str(DEFAULT_BACKLOG_PATH))
    ap.add_argument("--report-path", default=str(DEFAULT_REPORT_PATH))
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    lock_fh = DEFAULT_SCOUT_LOCK.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"status": "NOOP", "reason": "research_scout_already_running"}))
        return 0
    lock_fh.seek(0)
    lock_fh.truncate()
    lock_fh.write(f"pid={os.getpid()}\nstarted_utc={utc_now_iso()}\n")
    lock_fh.flush()
    try:
        while not _STOP_REQUESTED:
            run_scout_pass(offline=bool(args.offline), backlog_path=Path(args.backlog_path), report_path=Path(args.report_path))
            if args.once:
                break
            for _ in range(max(5, int(args.interval_sec))):
                if _STOP_REQUESTED:
                    break
                time.sleep(1.0)
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
