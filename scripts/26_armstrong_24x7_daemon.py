#!/usr/bin/env python3
"""Project Armstrong — Plane 1 Continuous Execution Supervisor (24/7, Zero-Idle Loop).

Features:
  - Runs perpetually in ``--continuous-24x7`` mode (no stop exit on explicit queue drain).
  - Writes atomic 60-second heartbeat to ``~/.local/state/armstrong/worker_heartbeat.json``.
  - 20-minute stale-lock auto-heal: clears ``/tmp/armstrong_task_queue.lock`` ONLY when recorded
    PID is dead, active RunPod pods == 0, and heartbeat/claim age > 1200 seconds.
  - Zero-Empty-Queue auto-replenisher: promotes sequential ``QUEUED_AFTER_*`` waves or pops the
    top ROI candidate from ``artifacts/research_backlog.jsonl`` (choosing ``$0.00`` local CPU
    waves when credit < $6.00 or 80 GB stock is unavailable).
  - Cloud-Halt -> ``$0.00`` Local-Fallback promoter: NEVER resets a failed paid task ID to
    ``PENDING``; emits a fresh ``$0.00`` local continuation task instead.
  - Strictly read-only RunPod stock probes every 30 min (NEVER creates paid pods directly).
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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

DEFAULT_LOCK_PATH = Path("/tmp/armstrong_task_queue.lock")
DEFAULT_DAEMON_LOCK = Path("/tmp/armstrong_plane1_daemon.lock")
DEFAULT_HEARTBEAT_PATH = Path.home() / ".local/state/armstrong/worker_heartbeat.json"
DEFAULT_STATUS_PATH = _REPO_ROOT / "artifacts/plane1_daemon_status.json"
DEFAULT_BACKLOG_PATH = _REPO_ROOT / "artifacts/research_backlog.jsonl"
DEFAULT_STALE_LOCK_SEC = 1200
DEFAULT_HEARTBEAT_INTERVAL_SEC = 60
DEFAULT_STOCK_PROBE_INTERVAL_SEC = 1800
SUPERVISOR_VERSION = "v1.2.0d"

RETIRED_TASK_IDS = frozenset({
    "SCOUT-SUB8B-REAP-SUBMOE-CSMOE-40L",
    "SCOUT-DISAGREEMENT-OPD-CLIPPED-GSPO",
    "SCOUT-GHOST-PREFILL-HIJACK-RECAL-40L",
})
_STOP_REQUESTED = False


def _handle_stop(_signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_iso_epoch(ts: str) -> Optional[float]:
    raw = str(ts or "").strip()
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_lock_meta(lock_path: Path) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    if not lock_path.is_file():
        return meta
    for line in lock_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k.strip().lower()] = v.strip()
    return meta


def probe_runpod_pods_zero() -> bool:
    try:
        proc = subprocess.run(["runpodctl", "pod", "list", "--all", "-o", "json"], capture_output=True, text=True, check=False, timeout=15)
        if proc.returncode != 0:
            return False
        return "".join((proc.stdout or "").split()) == "[]"
    except (OSError, subprocess.SubprocessError):
        return False


def probe_runpod_stock_readonly() -> Dict[str, Any]:
    """Non-destructive read-only probe of RunPod 80 GB+ US/CA/EU Secure Cloud stock (0 pods created)."""
    try:
        proc = subprocess.run(["runpodctl", "gpu", "list", "-o", "json"], capture_output=True, text=True, check=False, timeout=20)
        if proc.returncode != 0:
            return {"ok": False, "has_high_medium_80gb": False, "available_skus": [], "error": (proc.stderr or "")[:160]}
        raw = json.loads(proc.stdout or "[]")
        hits: List[Dict[str, Any]] = []
        if isinstance(raw, list):
            for row in raw:
                if not isinstance(row, dict):
                    continue
                gid = str(row.get("gpuId") or row.get("id") or "")
                low = gid.lower()
                if not any(tok in low for tok in ("80gb", "a100", "h100", "h200")):
                    continue
                if not bool(row.get("secureCloud", False)):
                    continue
                dcs = [
                    {"dc": str(d.get("dataCenterId", "")), "stock": str(d.get("stockStatus", ""))}
                    for d in (row.get("dataCenterAvailability") or [])
                    if isinstance(d, dict)
                    and str(d.get("dataCenterId", "")).upper().startswith(("US-", "CA-", "EU-"))
                    and str(d.get("stockStatus", "")).lower() in ("high", "medium")
                ]
                if dcs:
                    hits.append({"gpu_id": gid, "price_hr": row.get("securePricePerHr"), "dcs": dcs[:4]})
        return {"ok": True, "has_high_medium_80gb": bool(hits), "available_skus": hits, "probed_utc": utc_now_iso()}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"ok": False, "has_high_medium_80gb": False, "available_skus": [], "error": f"{type(exc).__name__}: {exc}"}


def write_worker_heartbeat(
    heartbeat_path: Path = DEFAULT_HEARTBEAT_PATH,
    *,
    task_id: str = "idle-supervisor",
    state: str = "RUNNING_CONTINUOUS_24X7",
    cycle: int = 0,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "schema": "armstrong_worker_heartbeat_v1",
        "plane": "plane1_continuous_executor",
        "supervisor_version": SUPERVISOR_VERSION,
        "pid": os.getpid(),
        "timestamp_utc": utc_now_iso(),
        "timestamp_unix": round(time.time(), 3),
        "task_id": str(task_id),
        "state": str(state),
        "cycle": int(cycle),
        "continuous_24x7": True,
    }
    if extra:
        payload.update(dict(extra))
    atomic_write_json(heartbeat_path, payload)
    return payload


def check_and_heal_stale_lock(
    lock_path: Path = DEFAULT_LOCK_PATH,
    heartbeat_path: Path = DEFAULT_HEARTBEAT_PATH,
    *,
    max_age_sec: int = DEFAULT_STALE_LOCK_SEC,
    now_unix: Optional[float] = None,
    pid_alive_fn: Callable[[int], bool] = _pid_alive,
    pods_zero_fn: Callable[[], bool] = probe_runpod_pods_zero,
) -> Dict[str, Any]:
    """Clears a stale local task lock ONLY when PID is dead, pods == 0, and age > max_age_sec (20 min)."""
    if not lock_path.is_file():
        return {"healed": False, "reason": "no_lock_present"}
    meta = _read_lock_meta(lock_path)
    rec_pid = int(meta["pid"]) if meta.get("pid", "").isdigit() else -1
    if rec_pid > 0 and pid_alive_fn(rec_pid):
        return {"healed": False, "reason": "recorded_pid_alive", "pid": rec_pid}
    now_ts = time.time() if now_unix is None else float(now_unix)
    ref_ts = _parse_iso_epoch(meta.get("started_utc", ""))
    if heartbeat_path.is_file():
        try:
            hb = json.loads(heartbeat_path.read_text(encoding="utf-8"))
            hb_ts = _parse_iso_epoch(str(hb.get("timestamp_utc", "")))
            if hb_ts is not None and (ref_ts is None or hb_ts > ref_ts):
                ref_ts = hb_ts
        except (OSError, ValueError):
            pass
    if ref_ts is None:
        ref_ts = lock_path.stat().st_mtime
    age_sec = max(0.0, now_ts - ref_ts)
    if age_sec <= float(max_age_sec):
        return {"healed": False, "reason": "lock_not_stale_yet", "age_sec": round(age_sec, 1), "max_age_sec": int(max_age_sec)}
    if not pods_zero_fn():
        return {"healed": False, "reason": "runpod_pods_nonzero_or_unverified", "age_sec": round(age_sec, 1)}
    lock_path.unlink(missing_ok=True)
    return {"healed": True, "reason": "STALE_LOCK_AUTO_HEALED", "dead_pid": rec_pid, "age_sec": round(age_sec, 1), "task_id": meta.get("task_id", "")}


def evaluate_roi_gate(task_spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Anti-Busywork ROI Gate: accepts param cuts toward <8.0B or non-saturated real-AR gains."""
    tid = str(task_spec.get("task_id") or task_spec.get("id") or "unnamed")
    status = str(task_spec.get("status", "")).upper()
    if status == "RETIRED" or tid in RETIRED_TASK_IDS:
        return {"task_id": tid, "accepted": False, "reason": "rejected_retired_task"}
    if bool(task_spec.get("is_proxy_saturated", False)) or float(task_spec.get("baseline_accuracy", 0.0)) >= 0.99:
        return {"task_id": tid, "accepted": False, "reason": "rejected_saturated_proxy"}
    cuts_params = int(task_spec.get("param_delta", 0) or 0) < 0
    lifts_ar = bool(task_spec.get("real_autoregressive", False)) and float(task_spec.get("expected_accuracy_gain", 0.0) or 0.0) > 0.0
    if not (cuts_params or lifts_ar):
        return {"task_id": tid, "accepted": False, "reason": "rejected_no_param_cut_or_real_ar_lift"}
    return {
        "task_id": tid,
        "accepted": True,
        "reason": "accepted_param_cut" if cuts_params else "accepted_real_ar_gain",
        "cuts_params": cuts_params,
        "lifts_real_autoregressive": lifts_ar,
        "roi_score": float(task_spec.get("roi_score", 0.0) or 0.0),
    }


def load_backlog_candidates(backlog_path: Path = DEFAULT_BACKLOG_PATH) -> List[Dict[str, Any]]:
    if not backlog_path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in backlog_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                rows.append(obj)
        except ValueError:
            continue
    return rows


def replenish_queue_if_empty(
    queue_entries: Sequence[Mapping[str, Any]],
    *,
    backlog_path: Path = DEFAULT_BACKLOG_PATH,
    runpod_balance_usd: float = 0.0,
    has_80gb_stock: bool = False,
) -> Dict[str, Any]:
    """Zero-Empty-Queue Invariant: NEVER leaves 0 active tasks (PENDING + IN_PROGRESS)."""
    active = [e for e in queue_entries if str(e.get("status", "")).upper().startswith(("PENDING", "IN_PROGRESS"))]
    if active:
        return {"action": "none", "active_count": len(active), "promoted_task_id": None}

    done_ids = {
        str(e.get("task_id", "")).replace("-", "_")
        for e in queue_entries
        if str(e.get("status", "")).upper().startswith(("COMPLETED", "FAILED_CLOUD_HALT"))
    }
    for e in queue_entries:
        st = str(e.get("status", "")).upper()
        if st.startswith("QUEUED_AFTER_"):
            prereq = st[len("QUEUED_AFTER_") :].split()[0].strip()
            if prereq in done_ids:
                return {"action": "promote_sequential", "active_count": 0, "promoted_task_id": str(e["task_id"]), "new_status": "PENDING"}

    allow_cloud = float(runpod_balance_usd) >= 10.0 and bool(has_80gb_stock)
    ranked = sorted(load_backlog_candidates(backlog_path), key=lambda r: -float(r.get("roi_score", 0.0) or 0.0))
    for cand in ranked:
        cost = float(cand.get("cloud_cost_usd", 0.0) or 0.0)
        if cost > 0.0 and not allow_cloud:
            continue
        verdict = evaluate_roi_gate(cand)
        if verdict["accepted"]:
            return {
                "action": "pop_backlog_roi",
                "active_count": 0,
                "promoted_task_id": str(cand.get("task_id")),
                "cloud_cost_usd": cost,
                "new_status": "PENDING",
                "roi_verdict": verdict,
            }
    fallback = build_cloud_halt_local_fallback_task("QUEUE_DRAIN", "backlog_empty_auto_replenish")
    return {"action": "emit_local_rd_fallback", "active_count": 0, "promoted_task_id": fallback["task_id"], "task_spec": fallback, "new_status": "PENDING"}


def build_cloud_halt_local_fallback_task(
    failed_task_id: str,
    reason: str,
    *,
    timestamp_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Converts a halted paid cloud task into a fresh $0.00 local CPU continuation task (never resets failed ID)."""
    ts = timestamp_utc or utc_now_iso()
    date_tag = ts[:10].replace("-", "")
    suffix = str(failed_task_id).replace("-", "_").replace("TASK_", "")[-6:]
    return {
        "task_id": f"TASK-{date_tag}-FB-{suffix}",
        "replaces_halted_task": str(failed_task_id),
        "failed_task_status": f"FAILED_CLOUD_HALT ({reason[:120]}, pod_deleted=true, {ts})",
        "status": "PENDING",
        "cloud_cost_usd": 0.0,
        "param_delta": -100_000_000,
        "real_autoregressive": True,
        "expected_accuracy_gain": 0.05,
        "is_proxy_saturated": False,
        "focus": "Local $0.00 CPU Armstrong-1B (715.73M) distillation, Pathway-C RHAE crystallization & 40L meta-stream sweep while polling 80 GB stock.",
        "created_utc": ts,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Project Armstrong Plane-1 Continuous 24/7 Supervisor")
    ap.add_argument("--continuous-24x7", action="store_true", default=True)
    ap.add_argument("--once", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--max-cycles", type=int, default=0)
    ap.add_argument("--heartbeat-interval-sec", type=int, default=DEFAULT_HEARTBEAT_INTERVAL_SEC)
    ap.add_argument("--stock-probe-interval-sec", type=int, default=DEFAULT_STOCK_PROBE_INTERVAL_SEC)
    ap.add_argument("--heartbeat-path", default=str(DEFAULT_HEARTBEAT_PATH))
    ap.add_argument("--status-path", default=str(DEFAULT_STATUS_PATH))
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    lock_fh = DEFAULT_DAEMON_LOCK.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"status": "NOOP", "reason": "plane1_daemon_already_running"}))
        return 0
    lock_fh.seek(0)
    lock_fh.truncate()
    lock_fh.write(f"pid={os.getpid()}\nstarted_utc={utc_now_iso()}\n")
    lock_fh.flush()

    hb_path, st_path = Path(args.heartbeat_path), Path(args.status_path)
    last_stock_ts = 0.0
    last_stock: Dict[str, Any] = {"ok": False, "has_high_medium_80gb": False, "available_skus": []}
    cycle = 0
    try:
        while not _STOP_REQUESTED:
            cycle += 1
            heal_res = check_and_heal_stale_lock(DEFAULT_LOCK_PATH, hb_path)
            now = time.time()
            if (now - last_stock_ts) >= float(args.stock_probe_interval_sec) or cycle == 1:
                if not args.dry_run:
                    last_stock = probe_runpod_stock_readonly()
                last_stock_ts = now
            cands = load_backlog_candidates(DEFAULT_BACKLOG_PATH)
            verdicts = [evaluate_roi_gate(c) for c in cands]
            accepted = [v for v in verdicts if v["accepted"]]
            selected = max(accepted, key=lambda v: v["roi_score"]) if accepted else None
            hb = write_worker_heartbeat(
                hb_path,
                task_id=(selected["task_id"] if selected else "idle-supervisor"),
                state="RUNNING_CONTINUOUS_24X7",
                cycle=cycle,
                extra={"stale_lock_check": heal_res, "has_high_medium_80gb": bool(last_stock.get("has_high_medium_80gb", False))},
            )
            status_payload = {
                "plane": "plane1_continuous_executor",
                "supervisor_version": SUPERVISOR_VERSION,
                "timestamp_utc": hb["timestamp_utc"],
                "pid": os.getpid(),
                "continuous_24x7": True,
                "dry_run": bool(args.dry_run),
                "cloud_api_called": bool(not args.dry_run),
                "pods_created": 0,
                "stale_lock_check": heal_res,
                "runpod_stock_readonly": last_stock,
                "dev_nvidia_nodes": sorted(glob.glob("/dev/nvidia*")),
                "backlog_total": len(cands),
                "accepted_count": len(accepted),
                "rejected_count": len(verdicts) - len(accepted),
                "selected_next_task": selected,
            }
            atomic_write_json(st_path, status_payload)
            if args.once or (int(args.max_cycles) > 0 and cycle >= int(args.max_cycles)):
                break
            for _ in range(max(1, int(args.heartbeat_interval_sec))):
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
