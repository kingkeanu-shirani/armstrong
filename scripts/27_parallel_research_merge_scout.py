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

from armstrong.cortex.checkpoint_health_audit import probe_gdn_kernel_backend
from armstrong.cortex.sub8b_merger import Sub8BBudgetConfig, compute_sub8b_parameter_budget

DEFAULT_SCOUT_LOCK = Path("/tmp/armstrong_research_scout.lock")
SCOUT_VERSION = "v1.0.8"
SCOUT_MILESTONE_FLOOR = "v1.0.8-ream-centroid-mr75-loop2-merger-and-scout-autoqueue"
RETIRED_PRE_V104_TASK_IDS: Dict[str, str] = {
    "SCOUT-SUB8B-REAP-SUBMOE-CSMOE-40L": "completed_in_v1.0.1_c4e1263_and_upgraded_in_v1.0.8",
    "SCOUT-DISAGREEMENT-OPD-CLIPPED-GSPO": "completed_in_v1.0.4_ab7611b_and_v1.0.6_16e332f",
    "SCOUT-GHOST-PREFILL-HIJACK-RECAL-40L": "completed_in_v1.0.6_16e332f_far_0.0",
}
_STOP_REQUESTED = False


def probe_wsl2_blackwell_sm120_readiness() -> Dict[str, Any]:
    """Local-only probe of /dev/nvidia*, CUDA 12.8 (sm_120), fla & causal_conv1d (zero cloud API calls)."""
    import shutil
    import torch

    dev_nodes = sorted(glob.glob("/dev/nvidia*"))
    gdn_probe = probe_gdn_kernel_backend()
    torch_cuda = getattr(torch.version, "cuda", None)
    cuda_12_8_plus = False
    if isinstance(torch_cuda, str) and "." in torch_cuda:
        parts = torch_cuda.split(".")
        try:
            cuda_12_8_plus = (int(parts[0]), int(parts[1])) >= (12, 8)
        except ValueError:
            cuda_12_8_plus = False
    sm120_ready = bool(
        gdn_probe.get("sm120_blackwell_profile", False)
        and cuda_12_8_plus
        and gdn_probe.get("has_flash_linear_attention", False)
        and gdn_probe.get("has_causal_conv1d", False)
    )
    return {
        "dev_nvidia_nodes": dev_nodes,
        "dev_nvidia_present": len(dev_nodes) > 0,
        "nvidia_smi_path": shutil.which("nvidia-smi"),
        "cuda_available": bool(gdn_probe.get("cuda_available", False)),
        "torch_cuda_version": torch_cuda,
        "cuda_12_8_or_newer": cuda_12_8_plus,
        "gpu_name": gdn_probe.get("gpu_name"),
        "compute_capability": gdn_probe.get("compute_capability"),
        "sm120_blackwell_ready": sm120_ready,
        "has_flash_linear_attention": bool(gdn_probe.get("has_flash_linear_attention", False)),
        "has_causal_conv1d": bool(gdn_probe.get("has_causal_conv1d", False)),
        "has_triton": bool(gdn_probe.get("has_triton", False)),
        "fused_gdn_ready": bool(gdn_probe.get("fused_gdn_ready", False)),
        "backend": str(gdn_probe.get("backend", "reference_pytorch_fallback")),
        "setup_script": str(gdn_probe.get("setup_script", "scripts/setup_flashqla_kernels.sh")),
        "cloud_api_called": False,
    }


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
    gpu_readiness = probe_wsl2_blackwell_sm120_readiness()
    arxiv_hits = [] if offline else query_arxiv_titles(max_results=3)

    # Retire completed pre-v1.0.4 items cleanly out of active backlog into sibling archive
    retired_items: List[Dict[str, Any]] = []
    active_existing: List[Dict[str, Any]] = []
    if backlog_path.is_file():
        for line in backlog_path.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            tid = str(obj.get("task_id", ""))
            if tid in RETIRED_PRE_V104_TASK_IDS or str(obj.get("status", "")).upper() == "RETIRED":
                obj = dict(obj)
                obj["status"] = "RETIRED"
                obj["retired_reason"] = RETIRED_PRE_V104_TASK_IDS.get(tid, obj.get("retired_reason", "retired_by_scout_refresh"))
                obj["retired_utc"] = obj.get("retired_utc", utc_now_iso())
                retired_items.append(obj)
            else:
                active_existing.append(obj)

    retired_archive_path = report_path.parent / "retired_backlog_archive.jsonl"
    if retired_items:
        retired_archive_path.parent.mkdir(parents=True, exist_ok=True)
        prev_retired_ids = set()
        if retired_archive_path.is_file():
            for line in retired_archive_path.read_text(encoding="utf-8").splitlines():
                try:
                    prev_retired_ids.add(str(json.loads(line).get("task_id", "")))
                except json.JSONDecodeError:
                    continue
        with retired_archive_path.open("a", encoding="utf-8") as rfh:
            for item in retired_items:
                if str(item.get("task_id", "")) not in prev_retired_ids:
                    rfh.write(json.dumps(item) + "\n")

    # Emit ranked, fresh post-v1.0.8 $0.00 local ROI task specs
    now_iso = utc_now_iso()
    candidates: List[Dict[str, Any]] = [
        {
            "task_id": "SCOUT-V109-POST-PACK-TOOL-CALL-SFT-RECOVERY",
            "created_utc": now_iso,
            "status": "CANDIDATE",
            "milestone_floor": SCOUT_MILESTONE_FLOOR,
            "cloud_cost_usd": 0.0,
            "roi_score": 9.7,
            "param_delta": 0,
            "baseline_accuracy": 0.25,
            "expected_accuracy_gain": 0.50,
            "real_autoregressive": True,
            "is_proxy_saturated": False,
            "notes": "Post-pack QAT/ROSD recovery SFT on BF16 low-rank Sub-MoE/CS-MoE deltas to restore <tool_call> emission after Option-A uint8 packing (fixes v1.0.6 4/4->0/4 drop).",
        },
        {
            "task_id": "SCOUT-V109-MR75-LOOP2-40L-STREAMING-BENCH",
            "created_utc": now_iso,
            "status": "CANDIDATE",
            "milestone_floor": SCOUT_MILESTONE_FLOOR,
            "cloud_cost_usd": 0.0,
            "roi_score": 9.4,
            "param_delta": int(budget["total_physical_params"]) - 22_050_207_088,
            "baseline_accuracy": 0.0,
            "expected_accuracy_gain": 0.15,
            "real_autoregressive": True,
            "is_proxy_saturated": False,
            "projected_params_b": budget["total_physical_params_b"],
            "projected_option_a_gib": budget["projected_option_a_gib"],
            "notes": "Validate combined REAM + MR75+Loop2+F2L2 + LeapQuant + DeltaS streaming stack toward sm_120 40L cutover once /dev/nvidia* attaches.",
        },
        {
            "task_id": "SCOUT-V109-REAM-SWIGLU-ACT-CORRELATION-DISTILL",
            "created_utc": now_iso,
            "status": "CANDIDATE",
            "milestone_floor": SCOUT_MILESTONE_FLOOR,
            "cloud_cost_usd": 0.0,
            "roi_score": 9.2,
            "param_delta": -64_000_000,
            "baseline_accuracy": 0.125,
            "expected_accuracy_gain": 0.125,
            "real_autoregressive": True,
            "is_proxy_saturated": False,
            "notes": "Extend REAM neuron alignment with real activation-correlation matching + CATS+MaskedFold bias folding on post-merge shared experts.",
        },
        {
            "task_id": "SCOUT-V109-REAL-TOKEN-ARC-CODE-GSM-SELF-PLAY",
            "created_utc": now_iso,
            "status": "CANDIDATE",
            "milestone_floor": SCOUT_MILESTONE_FLOOR,
            "cloud_cost_usd": 0.0,
            "roi_score": 8.9,
            "param_delta": 0,
            "baseline_accuracy": 0.0,
            "expected_accuracy_gain": 0.18,
            "real_autoregressive": True,
            "is_proxy_saturated": False,
            "notes": "Zero-teacher-VRAM Wake-Sleep DemoPSD/u-OPSD on non-saturated External AGI Vault (256-512 tok budgets, blind seed=2029 held out).",
        },
    ]

    backlog_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = {str(item.get("task_id", "")) for item in active_existing}
    appended = 0
    for item in candidates:
        if item["task_id"] not in existing_ids:
            active_existing.append(item)
            existing_ids.add(item["task_id"])
            appended += 1
    active_existing.sort(key=lambda d: float(d.get("roi_score", 0.0)), reverse=True)
    # Atomic rewrite when retiring stale pre-v1.0.4 items or appending new candidates
    if retired_items or appended > 0 or not backlog_path.is_file():
        tmp_path = backlog_path.with_suffix(".jsonl.tmp")
        tmp_path.write_text(
            "".join(json.dumps(item) + "\n" for item in active_existing),
            encoding="utf-8",
        )
        tmp_path.replace(backlog_path)

    report = {
        "plane": "plane2_parallel_research_merge_scout",
        "scout_version": SCOUT_VERSION,
        "milestone_floor": SCOUT_MILESTONE_FLOOR,
        "timestamp_utc": now_iso,
        "pid": os.getpid(),
        "offline": bool(offline),
        "cloud_api_called": False,
        "queue_lock_touched": False,
        "gpu_readiness": gpu_readiness,
        "retired_count": len(retired_items),
        "retired_task_ids": sorted({str(x.get("task_id", "")) for x in retired_items}),
        "cached_v070_mask": mask_info,
        "failure_clusters": failures,
        "sub8b_40l_budget": budget,
        "arxiv_recent_hits": arxiv_hits,
        "backlog_appended": appended,
        "active_backlog_count": len(active_existing),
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
