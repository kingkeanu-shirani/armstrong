#!/usr/bin/env python3
"""
Project Armstrong — Plane 1 Continuous Execution Supervisor (24/7/365, Zero-Idle Loop).

Instead of sleeping 15 minutes between tasks, Plane 1 loops continuously (leaving the
15-minute scheduler strictly as a dead-man's watchdog), enforces an Anti-Busywork ROI Gate
on every candidate cycle, and self-replenishes from ``artifacts/research_backlog.jsonl``
produced concurrently by Plane 2 (``scripts/27_parallel_research_merge_scout.py``).

Usage:
  scripts/26_armstrong_24x7_daemon.py [--once] [--dry-run] [--max-cycles N]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import glob
import signal
import sys
import time
from typing import Any, Dict, List, Mapping, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
_STOP_REQUESTED = False

RETIRED_PRE_V104_TASK_IDS = {
    "SCOUT-SUB8B-REAP-SUBMOE-CSMOE-40L",
    "SCOUT-DISAGREEMENT-OPD-CLIPPED-GSPO",
    "SCOUT-GHOST-PREFILL-HIJACK-RECAL-40L",
}


def probe_wsl2_gpu_readiness() -> Dict[str, Any]:
    """Local-only probe of /dev/nvidia*, CUDA 12.8 (sm_120), fla & causal_conv1d (zero cloud calls)."""
    dev_nodes = sorted(glob.glob("/dev/nvidia*"))
    try:
        from armstrong.cortex.checkpoint_health_audit import probe_gdn_kernel_backend
        import torch

        gdn_probe = probe_gdn_kernel_backend()
        torch_cuda = getattr(torch.version, "cuda", None)
    except Exception as exc:
        gdn_probe = {
            "backend": "reference_pytorch_fallback",
            "fused_gdn_ready": False,
            "cuda_available": False,
            "gpu_name": None,
            "compute_capability": None,
            "has_flash_linear_attention": False,
            "has_causal_conv1d": False,
            "has_triton": False,
            "sm120_blackwell_profile": False,
            "setup_script": "scripts/setup_flashqla_kernels.sh",
            "probe_error": f"{type(exc).__name__}: {exc}",
        }
        torch_cuda = None

    cuda_12_8_plus = False
    if isinstance(torch_cuda, str) and "." in torch_cuda:
        parts = torch_cuda.split(".")
        try:
            major, minor = int(parts[0]), int(parts[1])
            cuda_12_8_plus = (major, minor) >= (12, 8)
        except ValueError:
            cuda_12_8_plus = False

    return {
        "dev_nvidia_nodes": dev_nodes,
        "dev_nvidia_present": len(dev_nodes) > 0,
        "cuda_available": bool(gdn_probe.get("cuda_available", False)),
        "torch_cuda_version": torch_cuda,
        "cuda_12_8_or_newer": cuda_12_8_plus,
        "gpu_name": gdn_probe.get("gpu_name"),
        "compute_capability": gdn_probe.get("compute_capability"),
        "sm120_blackwell_ready": bool(
            gdn_probe.get("sm120_blackwell_profile", False)
            and cuda_12_8_plus
            and gdn_probe.get("has_flash_linear_attention", False)
            and gdn_probe.get("has_causal_conv1d", False)
        ),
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


def evaluate_roi_gate(task_spec: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Anti-Busywork ROI Gate: accepts a cycle ONLY if it either:
      (a) reduces physical parameter count toward < 8.0B (``param_delta < 0``), OR
      (b) lifts real autoregressive ``model.generate(...)`` accuracy on a non-saturated
          external benchmark (``real_autoregressive=True``, ``baseline_accuracy < 0.99``,
          ``expected_accuracy_gain > 0``).

    Explicitly rejects pre-saturated ``1.000`` proxy runs and non-autoregressive shortcuts.
    """
    title = str(task_spec.get("task_id") or task_spec.get("id") or "unnamed")
    status_str = str(task_spec.get("status", "")).upper()
    if status_str == "RETIRED" or title in RETIRED_PRE_V104_TASK_IDS:
        return {
            "task_id": title,
            "accepted": False,
            "reason": "rejected_retired_task",
            "cuts_params": False,
            "lifts_real_autoregressive": False,
        }
    param_delta = float(task_spec.get("param_delta", 0.0))
    baseline_acc = float(task_spec.get("baseline_accuracy", 1.0))
    expected_gain = float(task_spec.get("expected_accuracy_gain", 0.0))
    real_ar = bool(task_spec.get("real_autoregressive", False))
    is_proxy = bool(task_spec.get("is_proxy_saturated", False))

    cuts_params = param_delta < 0.0
    lifts_real_ar = real_ar and (baseline_acc < 0.99) and (expected_gain > 0.0) and (not is_proxy)

    if is_proxy or (not cuts_params and baseline_acc >= 0.99):
        return {
            "task_id": title,
            "accepted": False,
            "reason": "rejected_saturated_proxy_busywork",
            "cuts_params": cuts_params,
            "lifts_real_autoregressive": False,
        }
    if not (cuts_params or lifts_real_ar):
        reason = "rejected_non_autoregressive_shortcut" if (not real_ar and not cuts_params) else "rejected_zero_roi"
        return {
            "task_id": title,
            "accepted": False,
            "reason": reason,
            "cuts_params": cuts_params,
            "lifts_real_autoregressive": lifts_real_ar,
        }
    return {
        "task_id": title,
        "accepted": True,
        "reason": "accepted_sub8b_param_cut" if cuts_params else "accepted_real_ar_gain",
        "cuts_params": cuts_params,
        "lifts_real_autoregressive": lifts_real_ar,
    }


def load_ranked_backlog(backlog_path: Path) -> List[Dict[str, Any]]:
    if not backlog_path.is_file():
        return []
    items: List[Dict[str, Any]] = []
    for line in backlog_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            items.append(obj)
    items.sort(key=lambda d: float(d.get("roi_score", 0.0)), reverse=True)
    return items


def run_plane1_cycle(
    *,
    backlog_path: Path,
    status_path: Path,
    dry_run: bool = True,
) -> Dict[str, Any]:
    backlog = load_ranked_backlog(backlog_path)
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for spec in backlog:
        verdict = evaluate_roi_gate(spec)
        if verdict["accepted"]:
            accepted.append({**verdict, "roi_score": float(spec.get("roi_score", 0.0))})
        else:
            rejected.append(verdict)

    selected = accepted[0] if accepted else None
    gpu_readiness = probe_wsl2_gpu_readiness()
    snapshot = {
        "plane": "plane1_continuous_executor",
        "supervisor_version": "v1.0.8",
        "timestamp_utc": utc_now_iso(),
        "pid": os.getpid(),
        "dry_run": bool(dry_run),
        "cloud_api_called": False,
        "gpu_readiness": gpu_readiness,
        "backlog_total": len(backlog),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "selected_next_task": selected,
        "rejected_sample": rejected[:5],
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    return snapshot


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Project Armstrong Plane-1 24/7 continuous supervisor.")
    p.add_argument("--lock-file", type=Path, default=Path("/tmp/armstrong_task_queue.lock"))
    p.add_argument("--backlog", type=Path, default=_REPO_ROOT / "artifacts/research_backlog.jsonl")
    p.add_argument("--status-out", type=Path, default=_REPO_ROOT / "artifacts/plane1_daemon_status.json")
    p.add_argument("--poll-interval-sec", type=float, default=5.0)
    p.add_argument("--max-cycles", type=int, default=0, help="0 = run indefinitely until SIGTERM/SIGINT")
    p.add_argument("--once", action="store_true")
    p.add_argument("--dry-run", action="store_true", default=True)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    args.lock_file.parent.mkdir(parents=True, exist_ok=True)
    with args.lock_file.open("a+", encoding="utf-8") as lock_fh:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({"status": "NOOP_LOCK_HELD", "lock_file": str(args.lock_file)}))
            return 0
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(f"pid={os.getpid()}\nstarted_utc={utc_now_iso()}\nrole=plane1_daemon\n")
        lock_fh.flush()

        cycle = 0
        while not _STOP_REQUESTED:
            cycle += 1
            snap = run_plane1_cycle(
                backlog_path=args.backlog,
                status_path=args.status_out,
                dry_run=args.dry_run,
            )
            print(json.dumps(snap))
            if args.once or (args.max_cycles > 0 and cycle >= args.max_cycles):
                break
            time.sleep(max(0.1, float(args.poll_interval_sec)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
