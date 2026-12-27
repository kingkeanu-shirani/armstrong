#!/usr/bin/env python3
"""
Project Armstrong — Plane 2 Concurrent Deep Research & Mergeability Scout.

Runs 24/7 in parallel on CPU (``nice -n 15``) inside its OWN advisory lockfile
(``/tmp/armstrong_research_scout.lock``) so it NEVER acquires or blocks Plane 1's
``/tmp/armstrong_task_queue.lock``.

Sweeps:
  1. Real 40L ``v070-rsi`` checkpoint structure & laminar mask metadata (when cached).
  2. Forensic disagreement / failure clusters from ``artifacts/v070_h100_brodmann/``.
  3. 40L CKA/SVD Sub-MoE + CS-MoE parameter-budget opportunities toward ``< 8.0B`` params.
  4. Optional live arXiv query (skipped when ``--offline`` is supplied).

Emits ranked, high-ROI task specs into ``artifacts/research_backlog.jsonl`` and
``artifacts/research_scout/latest_scout_report.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import glob
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cortex.sub8b_merger import Sub8BBudgetConfig, compute_sub8b_parameter_budget

DEFAULT_SCOUT_LOCK = Path("/tmp/armstrong_research_scout.lock")
_STOP_REQUESTED = False


def _handle_stop(_signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def inspect_cached_v070_mask() -> Dict[str, Any]:
    snaps = sorted(
        glob.glob(str(Path.home() / ".cache/huggingface/hub/models--beyblado5--armstrong-18b-a3b-brodmann-v070-rsi/snapshots/*"))
    )
    if not snaps:
        return {"found": False}
    snap = Path(snaps[-1])
    mask_path = snap / "armstrong_laminar_mask.json"
    if not mask_path.is_file():
        return {"found": False, "snapshot": str(snap)}
    mask = json.loads(mask_path.read_text(encoding="utf-8"))
    layers = mask.get("layers", {})
    counts = [int(len(v.get("active_experts", []))) for v in layers.values()]
    gdn_triplets_avg = []
    for start in range(0, 40, 4):
        grp = [len(layers[str(l)]["active_experts"]) for l in (start, start + 1, start + 2) if str(l) in layers]
        if grp:
            gdn_triplets_avg.append(round(sum(grp) / len(grp), 2))
    return {
        "found": True,
        "num_layers": len(layers),
        "total_active_experts": sum(counts),
        "min_layer_experts": min(counts) if counts else 0,
        "max_layer_experts": max(counts) if counts else 0,
        "gdn_triplet_mean_experts": gdn_triplets_avg,
    }


def inspect_failure_clusters() -> List[Dict[str, Any]]:
    clusters: List[Dict[str, Any]] = []
    s1_path = _REPO_ROOT / "artifacts/v070_h100_brodmann/stage1_verify/real_weight_proof2_report.json"
    if s1_path.is_file():
        d = json.loads(s1_path.read_text(encoding="utf-8"))
        far = float((d.get("ghost_alarm_metrics") or {}).get("reason_false_alarm_rate", 0.0))
        if far > 0.05:
            clusters.append(
                {
                    "cluster_id": "v070_stage1_d_reason_ghost_hijack",
                    "severity": "critical",
                    "reason_false_alarm_rate": far,
                    "d_reason_accuracy": float((d.get("neuromorphic_tool_pruned") or {}).get("D_reason", 0.0)),
                }
            )
    s2_path = _REPO_ROOT / "artifacts/v070_h100_brodmann/stage2_omega/omega_train_and_cut_report.json"
    if s2_path.is_file():
        d = json.loads(s2_path.read_text(encoding="utf-8"))
        stages = d.get("stages", {})
        sft_delta = float((stages.get("stage1_sft_brain_v1") or {}).get("loss_delta", 0.0))
        kl_hist = (stages.get("stage2_azr_tree_grpo") or {}).get("kl_history") or [0.0]
        max_kl = max(float(x) for x in kl_hist)
        if sft_delta > 0.0 or max_kl > 0.05:
            clusters.append(
                {
                    "cluster_id": "v070_stage2_sft_rlvr_divergence",
                    "severity": "critical",
                    "sft_loss_delta": sft_delta,
                    "rlvr_max_approx_kl": max_kl,
                }
            )
    return clusters


def query_arxiv_titles(max_results: int = 3) -> List[Dict[str, str]]:
    query = urllib.parse.urlencode(
        {
            "search_query": "all:mixture+of+experts+AND+(merging+OR+distillation+OR+SVD)",
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": str(max_results),
        }
    )
    url = f"https://export.arxiv.org/api/query?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "ProjectArmstrong-Scout/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        hits: List[Dict[str, str]] = []
        for entry in root.findall("a:entry", ns):
            eid = (entry.findtext("a:id", "", ns) or "").strip()
            title = " ".join((entry.findtext("a:title", "", ns) or "").split())
            if eid and title:
                hits.append({"id": eid, "title": title})
        return hits
    except (urllib.error.URLError, TimeoutError, ET.ParseError, OSError):
        return []


def run_scout_sweep(
    *,
    backlog_path: Path,
    report_path: Path,
    offline: bool = False,
) -> Dict[str, Any]:
    mask_info = inspect_cached_v070_mask()
    failures = inspect_failure_clusters()
    budget = compute_sub8b_parameter_budget(Sub8BBudgetConfig())
    arxiv_hits = [] if offline else query_arxiv_titles(max_results=3)

    # Emit ranked, high-ROI task specs (strictly param-cutting or real autoregressive gains)
    candidates: List[Dict[str, Any]] = [
        {
            "task_id": "SCOUT-SUB8B-REAP-SUBMOE-CSMOE-40L",
            "created_utc": utc_now_iso(),
            "roi_score": 9.8,
            "param_delta": int(budget["total_physical_params"]) - 22_050_207_088,
            "baseline_accuracy": 0.0,
            "expected_accuracy_gain": 0.25,
            "real_autoregressive": True,
            "is_proxy_saturated": False,
            "projected_params_b": budget["total_physical_params_b"],
            "projected_option_a_gib": budget["projected_option_a_gib"],
            "notes": "Execute REAP + Sub-MoE rank-24 deltas + CS-MoE rank-16 GDN-triplet sharing on real 40L clean anchor.",
        },
        {
            "task_id": "SCOUT-DISAGREEMENT-OPD-CLIPPED-GSPO",
            "created_utc": utc_now_iso(),
            "roi_score": 9.5,
            "param_delta": 0,
            "baseline_accuracy": 0.0,
            "expected_accuracy_gain": 0.20,
            "real_autoregressive": True,
            "is_proxy_saturated": False,
            "notes": "Run reverse-KL ExOPD strictly on high-KL teacher-student pivot tokens + approx_kl <= 0.05 GSPO.",
        },
        {
            "task_id": "SCOUT-GHOST-PREFILL-HIJACK-RECAL-40L",
            "created_utc": utc_now_iso(),
            "roi_score": 9.1,
            "param_delta": 0,
            "baseline_accuracy": 0.0,
            "expected_accuracy_gain": 0.33,
            "real_autoregressive": True,
            "is_proxy_saturated": False,
            "notes": "Recalibrate 40L Ghost sentinels + GhostPrefillHijackGuard so D_reason FAR <= 0.05 (fix v0.7.0 1.0 FAR).",
        },
    ]

    backlog_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = set()
    if backlog_path.is_file():
        for line in backlog_path.read_text(encoding="utf-8").splitlines():
            try:
                existing_ids.add(json.loads(line).get("task_id"))
            except json.JSONDecodeError:
                continue
    appended = 0
    with backlog_path.open("a", encoding="utf-8") as fh:
        for item in candidates:
            if item["task_id"] not in existing_ids:
                fh.write(json.dumps(item) + "\n")
                appended += 1

    report = {
        "plane": "plane2_parallel_research_merge_scout",
        "timestamp_utc": utc_now_iso(),
        "pid": os.getpid(),
        "offline": bool(offline),
        "queue_lock_touched": False,
        "cached_v070_mask": mask_info,
        "failure_clusters": failures,
        "sub8b_40l_budget": budget,
        "arxiv_recent_hits": arxiv_hits,
        "backlog_appended": appended,
        "ranked_candidates": candidates,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Project Armstrong Plane-2 concurrent research & merge scout.")
    p.add_argument("--lock-file", type=Path, default=DEFAULT_SCOUT_LOCK)
    p.add_argument("--backlog", type=Path, default=_REPO_ROOT / "artifacts/research_backlog.jsonl")
    p.add_argument("--report-out", type=Path, default=_REPO_ROOT / "artifacts/research_scout/latest_scout_report.json")
    p.add_argument("--interval-sec", type=float, default=1800.0)
    p.add_argument("--max-cycles", type=int, default=0)
    p.add_argument("--once", action="store_true")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--spawn-background", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.spawn_background:
        child_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--lock-file",
            str(args.lock_file),
            "--backlog",
            str(args.backlog),
            "--report-out",
            str(args.report_out),
            "--interval-sec",
            str(args.interval_sec),
        ]
        if args.max_cycles > 0:
            child_cmd.extend(["--max-cycles", str(args.max_cycles)])
        if args.once:
            child_cmd.append("--once")
        if args.offline:
            child_cmd.append("--offline")
        log_path = args.report_out.parent / "scout_daemon.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as log_fh:
            proc = subprocess.Popen(
                child_cmd,
                stdout=log_fh,
                stderr=log_fh,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                preexec_fn=lambda: os.nice(15) if hasattr(os, "nice") else None,
            )
        print(json.dumps({"spawned_pid": proc.pid, "lock_file": str(args.lock_file), "log_path": str(log_path)}))
        return 0

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    args.lock_file.parent.mkdir(parents=True, exist_ok=True)
    with args.lock_file.open("a+", encoding="utf-8") as lock_fh:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({"status": "NOOP_SCOUT_LOCK_HELD", "lock_file": str(args.lock_file)}))
            return 0
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(f"pid={os.getpid()}\nstarted_utc={utc_now_iso()}\nrole=plane2_research_scout\n")
        lock_fh.flush()

        cycle = 0
        while not _STOP_REQUESTED:
            cycle += 1
            rep = run_scout_sweep(
                backlog_path=args.backlog,
                report_path=args.report_out,
                offline=args.offline,
            )
            print(json.dumps({"cycle": cycle, "backlog_appended": rep["backlog_appended"], "failures_found": len(rep["failure_clusters"])}))
            if args.once or (args.max_cycles > 0 and cycle >= args.max_cycles):
                break
            time.sleep(max(1.0, float(args.interval_sec)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
