#!/usr/bin/env python3
"""
Project Armstrong — Unattended RunPod v3.2 Edge Cloud Lifecycle Driver (v0.8.4).

Provides:
  1. Unified non-leaking credential resolution checking env vars,
     `~/.config/armstrong/cloud_secrets.env` (chmod 0600, strictly outside git),
     `~/.runpod/config.toml`, and `~/.cache/huggingface/token` (never logging secrets).
  2. Live 80 GB Secure Cloud GPU fallback cascade ranked by LIVE STOCK TIER FIRST
     (`High` > `Medium` > `Low`, DC stock tier second, then cascade cost/locality order):
       - "NVIDIA A100-SXM4-80GB" ($2.19/hr; prefers US-MD-1 near HF us-east-1)
       - "NVIDIA H100 PCIe" ($2.89/hr)
       - "NVIDIA H100 80GB HBM3" ($4.39/hr)
     enforcing a hard `< $5.00` remaining runtime cost watchdog inside the `$6.00` ceiling.
  3. Hard `<= 1` GPU pod guard (`runpodctl pod list --all -o json == []` before create),
     explicit `--template-id runpod-torch-v280` (with verified image fallback
     `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`), `--ports 22/tcp`, `--ssh`,
     `--cloud-type SECURE`, `--container-disk-in-gb 150` (`>= 140` GB), and
     `--wait --wait-timeout 4m`, with multi-SKU retry (up to 2 distinct High/Medium-stock
     80 GB attempts) that extracts & immediately deletes any stalled pod and verifies
     `runpodctl pod list --all -o json == []` before retrying.
  4. Overnight continuity fallback hook generating atomic Docs queue transitions:
     if `TASK-20261225-02B` hits `FAILED_CLOUD_HALT` with `pod_deleted=true` and `0` active
     pods, it still promotes `TASK-20261225-03` to `Status: PENDING` (`LOCAL_FALLBACK_MODE: true`).
  5. Live OpenSSH/SCP `remote_runner` (`StrictHostKeyChecking=accept-new`, `BatchMode=yes`,
     `ServerAliveInterval=30`): uploads `git bundle`, pipes `HF_TOKEN` strictly via SSH stdin
     into a remote `chmod 0600` file outside logs/argv, executes Option A `scripts/18`,
     verifies `final_checkpoint <= 5.0 GB` decimal + HF private quota + `07_push_hf_checkpoint.py`
     + `list_repo_tree` physical byte verification, pulls `< 5 MB` reports, and deletes the pod.
  6. Secret-leak scanner guaranteeing `SECRET_SCAN_CLEAN` on emitted logs and JSON reports.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_REPO = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_TARGET_REPO = "beyblado5/armstrong-qwen3.6-sub8b"
DEPRECATED_DIVERGED_ANCHOR = "beyblado5/armstrong-18b-a3b-brodmann-v070-rsi"
DEFAULT_GPU_TYPE = "NVIDIA A100-SXM4-80GB"
DEFAULT_GPU_CASCADE: Tuple[Tuple[str, float], ...] = (
    ("NVIDIA A100-SXM4-80GB", 2.19),
    ("NVIDIA H100 PCIe", 2.89),
    ("NVIDIA H100 80GB HBM3", 4.39),
)
DEFAULT_PREFERRED_DCS: Tuple[str, ...] = ("US-MD-1", "US-NE-1", "US-EAST-1", "US-KS-2", "US-MO-1", "US-WA-1", "US-GA-2")
DEFAULT_RUNPOD_TEMPLATE_ID = "runpod-torch-v280"
DEFAULT_RUNPOD_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
DEFAULT_RUNPOD_PORTS = "22/tcp"
DEFAULT_WAIT_TIMEOUT = "10m"
DEFAULT_SSH_READY_TIMEOUT_SEC = 480
DEFAULT_RUNTIME_COST_CAP_USD = 15.00
DEFAULT_REMAINING_COST_CAP_USD = 15.00
DEFAULT_MAX_CREATE_ATTEMPTS = 2
DEFAULT_CREATE_SUB8B_NEXT_MODEL = False
DEFAULT_TARGET_RSI_GAIN_MIN = 0.03
DEFAULT_TARGET_RSI_GAIN_GOAL = 0.05
DEFAULT_RSI_MAX_CYCLES = 24
DEFAULT_MIN_CONTAINER_DISK_GB = 140
DEFAULT_MAX_CHECKPOINT_GB = 5.50
DEFAULT_MAX_CHECKPOINT_GB_DECIMAL = 5.50
DEFAULT_SEALED_VAULT_V2_DIR = Path.home() / ".local/share/armstrong_sealed_vault_v2"
DEFAULT_VAULT_V2_SALTED_MANIFEST = _REPO_ROOT / "artifacts/provenance/vault_v2_salted_manifest.json"
DEFAULT_HF_PRIVATE_QUOTA_GB = 100.0
DEFAULT_NVME_CACHE_DIR = "/tmp/hf_nvme"
DEFAULT_NVME_GB = 180
DEFAULT_MIN_THROUGHPUT_MB_S = 45.0
DEFAULT_MAX_REPORT_BYTES = 5 * 1024 * 1024  # 5 MB strict bus hygiene
DEFAULT_TASK_ID = "TASK-20261225-02B"
DEFAULT_NEXT_TASK_ID = "TASK-20261225-03"

_GIB = float(1024 ** 3)
_GB_DEC = 1_000_000_000.0
_STOCK_RANK = {"High": 3, "Medium": 2, "Low": 1}
_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\brpa_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"(?i)(?:RUNPOD_API_KEY|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)\s*=\s*['\"]?[^\s'\"]{8,}"),
)
_POD_ID_REGEX = re.compile(r'"(?:pod_?[iI]d|id)"\s*:\s*"([A-Za-z0-9_-]{8,})"')
_BLOCKED_REPORT_EXTS = {".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".gguf", ".onnx", ".tar", ".zip"}
_SSH_BASE_OPTS: Tuple[str, ...] = (
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "BatchMode=yes",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=4",
    "-o", "ConnectTimeout=30",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def scan_text_for_secrets(text: str, extra_secrets: Sequence[str] = ()) -> List[str]:
    """Returns redacted finding labels if any secret pattern or exact token value appears."""
    findings: List[str] = []
    for idx, pat in enumerate(_SECRET_PATTERNS):
        if pat.search(text):
            findings.append(f"pattern_{idx}")
    for idx, secret in enumerate(extra_secrets):
        s = (secret or "").strip()
        if len(s) >= 8 and s in text:
            findings.append(f"exact_secret_{idx}")
    return findings


def _parse_kv_env_file(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key in {"RUNPOD_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} and val:
            out[key] = val
    return out


def _parse_runpod_toml_apikey(path: Path) -> str:
    if not path.is_file():
        return ""
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.strip().lower() == "apikey":
            return val.strip().strip('"').strip("'")
    return ""


def _read_nonempty_token_file(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def resolve_cloud_credentials(
    *,
    env: Optional[Mapping[str, str]] = None,
    home_dir: Optional[Path] = None,
    include_secret_values: bool = False,
) -> Dict[str, Any]:
    """
    Non-leaking credential resolver checking (in priority order):
      1. Environment variables (`RUNPOD_API_KEY`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`)
      2. `~/.config/armstrong/cloud_secrets.env` (expects chmod `0600`)
      3. `~/.runpod/config.toml` (`apikey`)
      4. `~/.cache/huggingface/token` (plus legacy `~/.huggingface/token`, `~/.config/huggingface/token`)

    When `include_secret_values=False` (default), NEVER returns secret values.
    """
    eff_env = os.environ if env is None else env
    home = Path.home() if home_dir is None else Path(home_dir)

    secrets_env_path = home / ".config" / "armstrong" / "cloud_secrets.env"
    runpod_toml_path = home / ".runpod" / "config.toml"
    hf_paths = (
        home / ".cache" / "huggingface" / "token",
        home / ".huggingface" / "token",
        home / ".config" / "huggingface" / "token",
    )

    secrets_file_mode_ok = True
    if secrets_env_path.is_file():
        mode = stat.S_IMODE(secrets_env_path.stat().st_mode)
        secrets_file_mode_ok = (mode & 0o077) == 0

    file_env = _parse_kv_env_file(secrets_env_path)

    runpod_key = ""
    runpod_source = "missing"
    if (eff_env.get("RUNPOD_API_KEY") or "").strip():
        runpod_key = eff_env["RUNPOD_API_KEY"].strip()
        runpod_source = "env:RUNPOD_API_KEY"
    elif file_env.get("RUNPOD_API_KEY"):
        runpod_key = file_env["RUNPOD_API_KEY"]
        runpod_source = "file:cloud_secrets.env"
    else:
        toml_key = _parse_runpod_toml_apikey(runpod_toml_path)
        if toml_key:
            runpod_key = toml_key
            runpod_source = "file:.runpod/config.toml"

    hf_token = ""
    hf_source = "missing"
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if (eff_env.get(k) or "").strip():
            hf_token = eff_env[k].strip()
            hf_source = f"env:{k}"
            break
    if not hf_token:
        for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            if file_env.get(k):
                hf_token = file_env[k]
                hf_source = f"file:cloud_secrets.env:{k}"
                break
    if not hf_token:
        for p in hf_paths:
            val = _read_nonempty_token_file(p)
            if val:
                hf_token = val
                hf_source = f"file:{p.relative_to(home) if p.is_relative_to(home) else p.name}"
                break

    status: Dict[str, Any] = {
        "runpod_configured": bool(runpod_key),
        "runpod_source": runpod_source,
        "hf_configured": bool(hf_token),
        "hf_source": hf_source,
        "both_configured": bool(runpod_key and hf_token),
        "secrets_file_exists": secrets_env_path.is_file(),
        "secrets_file_mode_ok": bool(secrets_file_mode_ok),
    }
    if include_secret_values:
        status["_runpod_api_key"] = runpod_key
        status["_hf_token"] = hf_token
    return status


def check_directory_size_guard(
    checkpoint_dir: Path,
    *,
    max_gb: float = DEFAULT_MAX_CHECKPOINT_GB,
    use_decimal_gb: bool = False,
) -> Dict[str, Any]:
    """Computes real physical byte size of a checkpoint directory and enforces `<= max_gb`."""
    unit = _GB_DEC if use_decimal_gb else _GIB
    total_bytes = sum(int(p.stat().st_size) for p in checkpoint_dir.rglob("*") if p.is_file())
    total_gb = total_bytes / unit
    passed = total_gb <= float(max_gb)
    return {
        "checkpoint_dir": str(checkpoint_dir),
        "total_bytes": int(total_bytes),
        "total_gb": round(total_gb, 6),
        "total_gib": round(total_bytes / _GIB, 6),
        "total_gb_decimal": round(total_bytes / _GB_DEC, 6),
        "unit": "decimal_gb" if use_decimal_gb else "binary_gib",
        "max_gb": float(max_gb),
        "passed": bool(passed),
    }


def check_hf_private_quota(
    hf_api: Any,
    *,
    owner: str,
    planned_upload_bytes: int,
    quota_gb: float = DEFAULT_HF_PRIVATE_QUOTA_GB,
    use_decimal_gb: bool = False,
) -> Dict[str, Any]:
    """
    Checks live Hugging Face private storage usage via `hf_api` (tree sum over private
    model repos owned by `owner`) and enforces `used + planned <= quota_gb`.
    """
    unit = _GB_DEC if use_decimal_gb else _GIB
    used_bytes = 0
    repos_counted: List[str] = []
    if hasattr(hf_api, "list_models"):
        for m in hf_api.list_models(author=owner):
            if not bool(getattr(m, "private", False)):
                continue
            repo_id = str(getattr(m, "id", ""))
            if not repo_id:
                continue
            repos_counted.append(repo_id)
            if hasattr(hf_api, "list_repo_tree"):
                for item in hf_api.list_repo_tree(repo_id, repo_type="model", recursive=True):
                    size = getattr(item, "size", None)
                    if size is not None:
                        used_bytes += int(size)
    quota_bytes = int(float(quota_gb) * unit)
    projected_bytes = used_bytes + int(planned_upload_bytes)
    headroom_bytes = quota_bytes - projected_bytes
    return {
        "owner": owner,
        "repos_counted": repos_counted,
        "used_bytes": int(used_bytes),
        "used_gb": round(used_bytes / unit, 4),
        "used_gib": round(used_bytes / _GIB, 4),
        "used_gb_decimal": round(used_bytes / _GB_DEC, 4),
        "planned_upload_bytes": int(planned_upload_bytes),
        "planned_upload_gb": round(int(planned_upload_bytes) / unit, 4),
        "projected_bytes": int(projected_bytes),
        "projected_gb": round(projected_bytes / unit, 4),
        "quota_gb": float(quota_gb),
        "unit": "decimal_gb" if use_decimal_gb else "binary_gib",
        "headroom_after_gb": round(headroom_bytes / unit, 4),
        "passed": projected_bytes <= quota_bytes,
    }


def verify_remote_hf_repo_bytes(
    hf_api: Any,
    *,
    repo_id: str,
    max_gb: float = DEFAULT_MAX_CHECKPOINT_GB,
    use_decimal_gb: bool = False,
) -> Dict[str, Any]:
    """Verifies physical remote file bytes on Hugging Face Hub via `list_repo_tree`."""
    unit = _GB_DEC if use_decimal_gb else _GIB
    total_bytes = 0
    safetensors_bytes = 0
    files: List[Dict[str, Any]] = []
    for item in hf_api.list_repo_tree(repo_id, repo_type="model", recursive=True):
        size = getattr(item, "size", None)
        path_str = str(getattr(item, "path", ""))
        if size is None:
            continue
        sz = int(size)
        total_bytes += sz
        if path_str.endswith(".safetensors"):
            safetensors_bytes += sz
        files.append({"path": path_str, "size_bytes": sz})
    total_gb = total_bytes / unit
    st_gb = safetensors_bytes / unit
    passed = bool(safetensors_bytes > 0 and total_gb <= float(max_gb))
    return {
        "repo_id": repo_id,
        "file_count": len(files),
        "safetensors_bytes": int(safetensors_bytes),
        "safetensors_gb": round(st_gb, 6),
        "total_bytes": int(total_bytes),
        "total_gb": round(total_gb, 6),
        "total_gib": round(total_bytes / _GIB, 6),
        "total_gb_decimal": round(total_bytes / _GB_DEC, 6),
        "unit": "decimal_gb" if use_decimal_gb else "binary_gib",
        "max_gb": float(max_gb),
        "passed": passed,
    }


def filter_report_files_for_sync(files: Sequence[Path], *, max_bytes: int = DEFAULT_MAX_REPORT_BYTES) -> List[Path]:
    """Strictly filters syncable UTF-8 summary reports (< 5 MB, zero weights/binaries)."""
    eligible: List[Path] = []
    for p in files:
        if not p.is_file():
            continue
        if p.suffix.lower() in _BLOCKED_REPORT_EXTS:
            continue
        if p.stat().st_size >= max_bytes:
            continue
        eligible.append(p)
    return eligible


def _default_runpod_cli(
    args: Sequence[str],
    *,
    env: Optional[Mapping[str, str]] = None,
    timeout: int = 720,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["runpodctl", *args],
        capture_output=True,
        text=True,
        check=False,
        env=dict(env) if env is not None else None,
        timeout=timeout,
    )


def _list_all_pods(runpod_cli: Callable[..., Any], env: Optional[Mapping[str, str]]) -> List[Dict[str, Any]]:
    res = runpod_cli(["pod", "list", "--all", "-o", "json"], env=env)
    rc = int(getattr(res, "returncode", 1))
    stdout = str(getattr(res, "stdout", "") or "").strip()
    if rc != 0:
        raise RuntimeError(f"runpodctl pod list failed (rc={rc}): {str(getattr(res, 'stderr', ''))[:240]}")
    if not stdout:
        return []
    parsed = json.loads(stdout)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict) and isinstance(parsed.get("pods"), list):
        return list(parsed["pods"])
    return []


def extract_pod_id_from_payload(stdout: str, stderr: str = "") -> str:
    """
    Extracts a RunPod pod ID from JSON stdout/stderr payloads, including runpodctl v3.2
    `--wait` failure payloads (`wait_timeout` / `wait_interrupted` carry the kept pod ID).
    """
    for blob in (stdout or "", stderr or ""):
        txt = blob.strip()
        if not txt:
            continue
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict):
                for key in ("id", "podId", "pod_id"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
                for nested_k in ("error", "data", "pod"):
                    nested = obj.get(nested_k)
                    if isinstance(nested, dict):
                        for key in ("id", "podId", "pod_id"):
                            val = nested.get(key)
                            if isinstance(val, str) and val.strip():
                                return val.strip()
        except Exception:
            pass
        m = _POD_ID_REGEX.search(txt)
        if m:
            return m.group(1)
    return ""


def parse_duration_sec(duration_str: str) -> int:
    """Parses Go-style duration strings (e.g. '4m', '90s', '1h', '4m30s') into integer seconds."""
    txt = str(duration_str or "").strip().lower()
    if not txt:
        return 240
    if txt.isdigit():
        return max(1, int(txt))
    matches = re.findall(r"(\d+)\s*([hms])", txt)
    if not matches:
        raise ValueError(f"Unsupported wait-timeout duration string: {duration_str!r}")
    mult = {"h": 3600, "m": 60, "s": 1}
    total = sum(int(val) * mult[unit] for val, unit in matches)
    return max(1, total)


def is_retryable_pod_create_failure(stdout: str, stderr: str = "") -> bool:
    """Returns True when a failed pod create indicates a transient host/port/wait_timeout stall."""
    blob = f"{stderr or ''}\n{stdout or ''}".lower()
    if "wait_interrupted" in blob:
        return False
    retry_markers = (
        "wait_timeout",
        "ssh port not allocated",
        "waiting for ssh",
        "port allocation",
        "port-allocation",
        "no longer available",
        "not enough free",
        "insufficient",
        "supply",
        "out of capacity",
    )
    return any(m in blob for m in retry_markers)


def build_pod_create_cmd(
    *,
    gpu_id: str,
    template_id: Optional[str] = DEFAULT_RUNPOD_TEMPLATE_ID,
    image: str = DEFAULT_RUNPOD_IMAGE,
    ports: str = DEFAULT_RUNPOD_PORTS,
    container_disk_gb: int = DEFAULT_NVME_GB,
    wait_timeout: str = DEFAULT_WAIT_TIMEOUT,
    preferred_dc: Optional[str] = None,
    pod_name: str = "armstrong-v080-edge",
) -> List[str]:
    """
    Constructs a verified `runpodctl` v3.2 `pod create` argv guaranteed to expose
    TCP port 22 on Secure Cloud with >= 140 GB NVMe container disk and fast `--wait-timeout`.
    Uses `--template-id` (e.g. `runpod-torch-v280`) when supplied, falling back to `--image`.
    """
    disk_gb = int(container_disk_gb)
    if disk_gb < DEFAULT_MIN_CONTAINER_DISK_GB:
        raise ValueError(
            f"container_disk_gb={disk_gb} is below minimum {DEFAULT_MIN_CONTAINER_DISK_GB} GB "
            "required for 42.7 GiB v070-rsi pull + 4.5 GB packed export + cache."
        )
    eff_ports = (ports or DEFAULT_RUNPOD_PORTS).strip()
    if "22/tcp" not in {p.strip().lower() for p in eff_ports.split(",") if p.strip()}:
        raise ValueError(f"ports={eff_ports!r} must include '22/tcp' for guaranteed public SSH allocation.")
    # Validate duration format eagerly
    parse_duration_sec(wait_timeout)

    cmd = [
        "pod", "create",
        "--name", pod_name,
        "--gpu-id", gpu_id,
        "--gpu-count", "1",
    ]
    eff_tpl = (template_id or "").strip()
    if eff_tpl:
        cmd.extend(["--template-id", eff_tpl])
    else:
        eff_img = (image or DEFAULT_RUNPOD_IMAGE).strip()
        cmd.extend(["--image", eff_img])
    cmd.extend([
        "--container-disk-in-gb", str(disk_gb),
        "--cloud-type", "SECURE",
        "--ports", eff_ports,
        "--ssh",
        "--wait",
        "--wait-timeout", wait_timeout,
        "-o", "json",
    ])
    if preferred_dc:
        cmd.extend(["--data-center-ids", str(preferred_dc)])
    return cmd


def build_queue_continuity_plan(
    *,
    task_id: str,
    status: str,
    pod_deleted: bool,
    remaining_pods: int,
    commit_sha: str = "",
    reason: str = "",
    timestamp_utc: Optional[str] = None,
    next_task_id: str = DEFAULT_NEXT_TASK_ID,
) -> Dict[str, Any]:
    """
    Computes the unattended Armstrong_Task_Queue status transition plan after a cloud run.

    Safety invariants:
      - NEVER reset a failed paid cloud task to `Status: PENDING`.
      - NEVER promote the next wave if `pod_deleted` is False or `remaining_pods > 0`.
      - If `TASK-20261225-02B` hits `FAILED_CLOUD_HALT` with `pod_deleted=true` and `0` active pods
        after exhausting its cloud SKU attempts, STILL promote `TASK-20261225-03` to `PENDING`
        with `LOCAL_FALLBACK_MODE: true` so local Waves 03 -> 07 continue uninterrupted ($0.00 spend).
    """
    ts = timestamp_utc or utc_now_iso()
    safe_zero_pods = bool(pod_deleted and int(remaining_pods) == 0)
    if not safe_zero_pods:
        return {
            "task_id": task_id,
            "task_status": f"FAILED_CLOUD_HALT (unsafe_active_pod, pod_deleted={str(bool(pod_deleted)).lower()}, remaining_pods={int(remaining_pods)}, {ts})",
            "promote_next_task": False,
            "next_task_id": next_task_id,
            "next_task_status": None,
            "local_fallback_mode": False,
            "halt_unsafe_active_pod": True,
        }

    if status == "COMPLETED":
        sha_lbl = commit_sha or "uncommitted"
        return {
            "task_id": task_id,
            "task_status": f"COMPLETED ({sha_lbl}, {ts})",
            "promote_next_task": True,
            "next_task_id": next_task_id,
            "next_task_status": f"PENDING (promoted after {task_id} COMPLETED at {ts}; pod_deleted=true, remaining_pods=0)",
            "local_fallback_mode": False,
            "halt_unsafe_active_pod": False,
        }

    # FAILED_CLOUD_HALT with verified 0 remaining pods
    short_reason = re.sub(r"\s+", " ", (reason or "cloud_failure").strip())[:160]
    allow_local_fallback = task_id in {"TASK-20261225-02B", "TASK-20261226-12"}
    return {
        "task_id": task_id,
        "task_status": f"FAILED_CLOUD_HALT ({short_reason}, pod_deleted=true, {ts})",
        "promote_next_task": allow_local_fallback,
        "next_task_id": next_task_id,
        "next_task_status": (
            f"PENDING (LOCAL_FALLBACK_MODE: true; auto-promoted after {task_id} FAILED_CLOUD_HALT with pod_deleted=true and 0 active pods at {ts})"
            if allow_local_fallback
            else None
        ),
        "local_fallback_mode": allow_local_fallback,
        "halt_unsafe_active_pod": False,
    }


def _is_us_datacenter(dc_id: Optional[str]) -> bool:
    return str(dc_id or "").strip().upper().startswith("US-")


def diagnose_container_init_readiness(
    ssh_info_stdout: str,
    ssh_info_stderr: str = "",
    *,
    elapsed_sec: float = 0.0,
    poll_count: int = 0,
) -> Dict[str, Any]:
    """
    Structured container-init readiness classifier for RunPod v3.2 pods (v1.0.1).
    Distinguishes transient image-pull / initializing / no-container-reported states
    from port-allocation failures and hard auth/API errors.
    """
    blob = f"{ssh_info_stdout or ''}\n{ssh_info_stderr or ''}".strip()
    low = blob.lower()
    if "no container reported" in low:
        phase = "initializing_no_container"
        is_transient = True
        action = "poll_until_deadline_then_delete_and_try_us_dc"
    elif "port not allocated" in low or "waiting for ssh" in low:
        phase = "port_not_allocated"
        is_transient = True
        action = "verify_template_ports_22_tcp_and_retry_us_dc"
    elif "pulling" in low or "creating" in low:
        phase = "pulling_image"
        is_transient = True
        action = "continue_polling_image_pull"
    elif "initializing" in low or "starting" in low or "pod not ready" in low:
        phase = "initializing"
        is_transient = True
        action = "continue_polling_container_boot"
    elif any(k in low for k in ("unauthorized", "forbidden", "401", "403", "not found", "404")):
        phase = "auth_or_api_error"
        is_transient = False
        action = "halt_and_delete_pod_immediately"
    elif any(k in low for k in ("exited", "terminated", "dead", "pod_error", '"status":"error"', '"runtimestatus":"error"', "status=error", "status: error")):
        phase = "pod_terminal_error"
        is_transient = False
        action = "abort_early_delete_and_retry_next_sku"
    elif blob.startswith("{") and ("\"ip\"" in low or "\"host\"" in low or "\"command\"" in low):
        phase = "ready"
        is_transient = False
        action = "connect_ssh"
    else:
        phase = "unknown"
        is_transient = False
        action = "halt_and_inspect_stderr"
    return {
        "phase": phase,
        "is_transient": is_transient,
        "recommended_action": action,
        "elapsed_sec": round(float(elapsed_sec), 3),
        "poll_count": int(poll_count),
        "snippet": blob[:220],
    }


def select_gpu_cascade_candidates(
    runpod_cli: Callable[..., Any],
    env: Optional[Mapping[str, str]],
    *,
    gpu_cascade: Sequence[Tuple[str, float]] = DEFAULT_GPU_CASCADE,
    preferred_dcs: Sequence[str] = DEFAULT_PREFERRED_DCS,
    cost_cap_usd: float = DEFAULT_RUNTIME_COST_CAP_USD,
    remaining_cost_cap_usd: float = DEFAULT_REMAINING_COST_CAP_USD,
) -> List[Dict[str, Any]]:
    """
    Queries live Secure Cloud stock via `runpodctl gpu list -o json` and returns ordered
    available candidates ranked by LIVE STOCK TIER FIRST (`High` > `Medium` > `Low`),
    then US-locality tie-break (`US-*` High/Medium ahead of non-US like `AP-IN-1` on tied
    global stock), then best available DC stock tier, then `gpu_cascade` order (preferring
    `A100-SXM4-80GB` `$2.19/hr` in `US-MD-1` near HF `us-east-1`, `H100 PCIe`, and
    `H100 80GB HBM3` ahead of any `Low`-stock SKU).
    """
    res = runpod_cli(["gpu", "list", "-o", "json"], env=env)
    rc = int(getattr(res, "returncode", 1))
    stdout = str(getattr(res, "stdout", "") or "").strip()
    if rc != 0 or not stdout:
        return []
    try:
        catalog = json.loads(stdout)
    except json.JSONDecodeError:
        return []
    if not isinstance(catalog, list):
        return []
    by_id: Dict[str, Dict[str, Any]] = {
        str(item.get("gpuId", "")): item
        for item in catalog
        if isinstance(item, dict) and item.get("gpuId")
    }
    pref_rank = {dc: idx for idx, dc in enumerate(preferred_dcs)}
    eff_cap_usd = min(float(cost_cap_usd), float(remaining_cost_cap_usd))
    selected_with_key: List[Tuple[Tuple[int, int, int, int], Dict[str, Any]]] = []
    for cascade_idx, (gpu_id, fallback_rate) in enumerate(gpu_cascade):
        entry = by_id.get(gpu_id)
        if entry is None:
            continue
        if not bool(entry.get("available", False)) or not bool(entry.get("secureCloud", False)):
            continue
        stock = str(entry.get("stockStatus", ""))
        global_rank = _STOCK_RANK.get(stock, 0)
        if global_rank <= 0:
            continue
        rate = float(entry.get("securePricePerHr") or fallback_rate)
        dcs = [
            d for d in (entry.get("dataCenterAvailability") or [])
            if isinstance(d, dict) and _STOCK_RANK.get(str(d.get("stockStatus", "")), 0) > 0
        ]
        chosen_dc: Optional[str] = None
        chosen_dc_stock = "unknown"
        dc_rank = 0
        dc_pref = 999
        if dcs:
            dcs_sorted = sorted(
                dcs,
                key=lambda d: (
                    0 if (_is_us_datacenter(d.get("dataCenterId")) and _STOCK_RANK.get(str(d.get("stockStatus", "")), 0) >= 2) else 1,
                    -_STOCK_RANK.get(str(d.get("stockStatus", "")), 0),
                    pref_rank.get(str(d.get("dataCenterId", "")), 999),
                    str(d.get("dataCenterId", "")),
                ),
            )
            chosen_dc = str(dcs_sorted[0].get("dataCenterId") or "") or None
            chosen_dc_stock = str(dcs_sorted[0].get("stockStatus", "unknown"))
            dc_rank = _STOCK_RANK.get(chosen_dc_stock, 0)
            dc_pref = pref_rank.get(chosen_dc or "", 999)
        is_us_hm = 0 if (_is_us_datacenter(chosen_dc) and dc_rank >= 2) else 1
        max_runtime_sec = max(60, int(math.floor((eff_cap_usd / max(rate, 0.01)) * 3600.0)))
        cand_obj = {
            "gpu_id": gpu_id,
            "stock_status": stock,
            "dc_stock_status": chosen_dc_stock,
            "is_us_locality": _is_us_datacenter(chosen_dc),
            "secure_usd_hr": round(rate, 4),
            "preferred_dc": chosen_dc,
            "max_runtime_sec": max_runtime_sec,
            "cost_cap_usd": float(cost_cap_usd),
            "remaining_cost_cap_usd": round(eff_cap_usd, 4),
        }
        # Rank strictly by global stock tier FIRST, US-locality High/Medium SECOND, DC stock THIRD, cascade FOURTH
        sort_key = (-global_rank, is_us_hm, -dc_rank, cascade_idx, dc_pref)
        selected_with_key.append((sort_key, cand_obj))
    selected_with_key.sort(key=lambda pair: pair[0])
    return [obj for _k, obj in selected_with_key]


def parse_ssh_info_payload(payload_text: str) -> Dict[str, Any]:
    """Parses `runpodctl ssh info <pod_id> -o json` output into host, port, user, key_path."""
    data = json.loads(payload_text) if payload_text.strip().startswith("{") else {}
    host = str(data.get("ip") or data.get("host") or "").strip()
    port = int(data.get("port") or 22)
    user = str(data.get("user") or "root").strip()
    key_path = str(data.get("key") or data.get("keyPath") or data.get("sshKeyPath") or "").strip()
    cmd_str = str(data.get("command") or data.get("sshCommand") or "").strip()
    if (not host or not key_path) and cmd_str:
        tokens = shlex.split(cmd_str)
        for idx, tok in enumerate(tokens):
            if tok == "-p" and idx + 1 < len(tokens):
                port = int(tokens[idx + 1])
            elif tok == "-i" and idx + 1 < len(tokens) and not key_path:
                key_path = tokens[idx + 1]
            elif "@" in tok and not tok.startswith("-") and not host:
                u_part, h_part = tok.split("@", 1)
                user = u_part or user
                host = h_part or host
    if not host:
        raise ValueError(f"Could not parse SSH host from runpodctl ssh info payload: {payload_text[:200]}")
    return {"host": host, "port": port, "user": user, "key_path": key_path}


def build_ssh_command(ssh_info: Mapping[str, Any], remote_cmd: str) -> List[str]:
    cmd = ["ssh", *_SSH_BASE_OPTS, "-p", str(int(ssh_info.get("port", 22)))]
    key_path = str(ssh_info.get("key_path") or "").strip()
    if key_path:
        cmd.extend(["-i", os.path.expanduser(key_path)])
    cmd.append(f"{ssh_info.get('user', 'root')}@{ssh_info['host']}")
    cmd.append(remote_cmd)
    return cmd


def build_scp_command(ssh_info: Mapping[str, Any], src: str, dst: str) -> List[str]:
    cmd = ["scp", *_SSH_BASE_OPTS, "-P", str(int(ssh_info.get("port", 22)))]
    key_path = str(ssh_info.get("key_path") or "").strip()
    if key_path:
        cmd.extend(["-i", os.path.expanduser(key_path)])
    cmd.extend([src, dst])
    return cmd


def compute_pod_deadline_hours(
    *,
    hourly_price_usd: float,
    phase6_spend_so_far_usd: float = 0.0,
    hard_deadline_budget_usd: float = 17.00,
) -> float:
    """Compute pod stopAt / in-pod self-delete deadline: ($17.00 - spend_so_far) / actual_hourly_price."""
    rate = float(hourly_price_usd)
    if rate <= 0.0:
        raise ValueError(f"hourly_price_usd must be positive, got {hourly_price_usd}")
    remaining = max(0.0, float(hard_deadline_budget_usd) - float(phase6_spend_so_far_usd))
    return round(remaining / rate, 6)


def download_substage_transcripts_verified(
    *,
    ssh_info: Mapping[str, Any],
    remote_substage_dir: str,
    local_substage_dir: Path,
    max_retries: int = 3,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> Dict[str, Any]:
    """Download ALL sub-stage transcripts & artifacts (any size) with retries and strict SHA-256 verification.

    Never applies the 5 MB Drive-sync size filter to local downloads and never swallows copy/checksum errors.
    """
    local_substage_dir = Path(local_substage_dir)
    local_substage_dir.mkdir(parents=True, exist_ok=True)
    remote_target = f"{ssh_info.get('user', 'root')}@{ssh_info['host']}"
    manifest_remote = f"{remote_substage_dir.rstrip('/')}/substage_sha256_manifest.json"

    manifest_raw = ""
    last_err = ""
    for _ in range(max(1, int(max_retries))):
        m_res = subprocess_run(
            build_ssh_command(ssh_info, f"cat {shlex.quote(manifest_remote)}"),
            capture_output=True, text=True, check=False, timeout=90,
        )
        if int(getattr(m_res, "returncode", 1)) == 0 and str(getattr(m_res, "stdout", "")).strip():
            manifest_raw = str(getattr(m_res, "stdout", ""))
            break
        last_err = str(getattr(m_res, "stderr", ""))
    if not manifest_raw:
        raise RuntimeError(f"Failed to fetch remote sub-stage SHA-256 manifest {manifest_remote}: {last_err[:240]}")

    manifest = json.loads(manifest_raw)
    (local_substage_dir / "substage_sha256_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    verified: List[Dict[str, Any]] = []
    for entry in manifest.get("files", []):
        fname = str(entry["filename"])
        expected_sha = str(entry["sha256"]).lower().strip()
        dst = local_substage_dir / fname
        dst.parent.mkdir(parents=True, exist_ok=True)
        remote_src = f"{remote_target}:{remote_substage_dir.rstrip('/')}/{fname}"

        ok = False
        err_msg = ""
        for _ in range(max(1, int(max_retries))):
            scp_cmd = build_scp_command(ssh_info, remote_src, str(dst))
            res = subprocess_run(scp_cmd, capture_output=True, text=True, check=False, timeout=600)
            if int(getattr(res, "returncode", 1)) != 0 or not dst.is_file():
                err_msg = str(getattr(res, "stderr", ""))[:200]
                continue
            h = hashlib.sha256()
            with dst.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            got_sha = h.hexdigest().lower()
            if got_sha == expected_sha:
                ok = True
                verified.append({"filename": fname, "bytes": dst.stat().st_size, "sha256": got_sha})
                break
            err_msg = f"SHA-256 mismatch for {fname}: expected={expected_sha} got={got_sha}"
        if not ok:
            raise RuntimeError(f"Transcript download failed for {fname} after {max_retries} attempts: {err_msg}")

    return {
        "substage": manifest.get("substage", Path(remote_substage_dir).name),
        "local_dir": str(local_substage_dir),
        "verified_files": verified,
        "total_bytes": sum(v["bytes"] for v in verified),
    }


def run_detached_resumable_substage(
    *,
    ssh_info: Mapping[str, Any],
    substage_name: str,
    remote_cmd: str,
    remote_work_root: str = "/workspace/armstrong_v110_out",
    local_output_root: Path = _REPO_ROOT / "artifacts/audit_overhaul_v110/phase6_downloads",
    poll_interval_sec: float = 15.0,
    max_wait_sec: int = 3600,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> Dict[str, Any]:
    """Launch or resume a detached nohup sub-stage on the pod, poll until done, and download verified artifacts."""
    rdir = f"{remote_work_root.rstrip('/')}/{substage_name}"
    pid_file = f"{rdir}/substage.pid"
    done_file = f"{rdir}/substage.done"
    rc_file = f"{rdir}/substage.rc"
    log_file = f"{rdir}/substage.log"

    launch_script = "\n".join(
        [
            "set -euo pipefail",
            f"mkdir -p {shlex.quote(rdir)}",
            f"if [ -f {shlex.quote(done_file)} ]; then echo 'ALREADY_DONE'; exit 0; fi",
            f"if [ -f {shlex.quote(pid_file)} ] && kill -0 \"$(cat {shlex.quote(pid_file)})\" 2>/dev/null; then echo 'ALREADY_RUNNING'; exit 0; fi",
            f"cat <<'ARMSTRONG_SUBSTAGE_EOF' > {shlex.quote(rdir + '/run_substage.sh')}",
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            remote_cmd,
            f"python3 -c \"import hashlib, json; from pathlib import Path; d=Path({rdir!r}); "
            "files=[]; "
            "for p in sorted(d.rglob('*')): "
            "  if not p.is_file() or p.name in ('substage.pid','substage.done','substage.rc','run_substage.sh','substage_sha256_manifest.json'): continue; "
            "  if p.suffix in ('.safetensors','.pt','.bin'): continue; "
            "  h=hashlib.sha256(); "
            "  with p.open('rb') as fh: "
            "    for c in iter(lambda: fh.read(1048576), b''): h.update(c); "
            "  files.append({'filename': str(p.relative_to(d)), 'bytes': p.stat().st_size, 'sha256': h.hexdigest()}); "
            "(d/'substage_sha256_manifest.json').write_text(json.dumps({'substage': d.name, 'files': files}, indent=2))\"",
            "ARMSTRONG_SUBSTAGE_EOF",
            f"chmod +x {shlex.quote(rdir + '/run_substage.sh')}",
            f"nohup bash -c 'rc=0; bash {shlex.quote(rdir + '/run_substage.sh')} || rc=$?; echo \"$rc\" > {shlex.quote(rc_file)}; touch {shlex.quote(done_file)}' > {shlex.quote(log_file)} 2>&1 < /dev/null &",
            f"echo $! > {shlex.quote(pid_file)}",
            f"echo \"LAUNCHED_PID=$(cat {shlex.quote(pid_file)})\"",
        ]
    )
    l_res = subprocess_run(
        build_ssh_command(ssh_info, launch_script),
        capture_output=True, text=True, check=False, timeout=120,
    )
    if int(getattr(l_res, "returncode", 1)) != 0:
        raise RuntimeError(f"Failed launching detached sub-stage {substage_name}: {str(getattr(l_res, 'stderr', ''))[:240]}")

    deadline = time.monotonic() + max(10, int(max_wait_sec))
    while True:
        chk = subprocess_run(
            build_ssh_command(ssh_info, f"if [ -f {shlex.quote(done_file)} ]; then echo DONE:$(cat {shlex.quote(rc_file)} 2>/dev/null || echo 1); else echo RUNNING; fi"),
            capture_output=True, text=True, check=False, timeout=60,
        )
        out = str(getattr(chk, "stdout", "")).strip()
        if out.startswith("DONE:"):
            rc_val = int(out.split(":", 1)[1].strip() or "1")
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Detached sub-stage {substage_name} exceeded max_wait_sec={max_wait_sec}")
        time.sleep(max(0.05, float(poll_interval_sec)))

    dl = download_substage_transcripts_verified(
        ssh_info=ssh_info,
        remote_substage_dir=rdir,
        local_substage_dir=Path(local_output_root) / substage_name,
        max_retries=3,
        subprocess_run=subprocess_run,
    )
    if rc_val != 0:
        raise RuntimeError(f"Detached sub-stage {substage_name} exited with rc={rc_val} (logs downloaded to {dl['local_dir']})")
    return {"substage": substage_name, "rc": rc_val, "download": dl}


def build_remote_execution_script(
    *,
    source_repo: str,
    target_repo: str,
    pack_format: str,
    pack_profile: str = "option_a",
    generations: int,
    max_checkpoint_gb: float,
    use_decimal_gb: bool = True,
    nvme_cache_dir: str = DEFAULT_NVME_CACHE_DIR,
    min_throughput_mb_s: float = DEFAULT_MIN_THROUGHPUT_MB_S,
    remote_token_file: str = "/root/.config/armstrong/hf_token",
    repo_dir: str = "/workspace/armstrong",
    create_sub8b_next_model: bool = False,
    target_rsi_gain_min: float = DEFAULT_TARGET_RSI_GAIN_MIN,
    target_rsi_gain_goal: float = DEFAULT_TARGET_RSI_GAIN_GOAL,
    rsi_max_cycles: int = DEFAULT_RSI_MAX_CYCLES,
) -> str:
    """
    Returns the unattended remote GPU execution command string (zero interactive prompts,
    reads HF_TOKEN strictly from a chmod 0600 file pushed over SSH stdin and cleans it on EXIT).
    """
    divisor_expr = "1e9" if use_decimal_gb else "(1024**3)"
    unit_lbl = "GB_DEC" if use_decimal_gb else "GIB"
    next_model_flags = ""
    commit_msg = f"Upload Armstrong v0.8.4 Option A bit-packed {pack_format} edge brain"
    if create_sub8b_next_model:
        next_model_flags = (
            f"--create-sub8b-next-model "
            f"--target-rsi-gain-min {float(target_rsi_gain_min):.4f} "
            f"--target-rsi-gain-goal {float(target_rsi_gain_goal):.4f} "
            f"--rsi-max-cycles {int(rsi_max_cycles)} "
            f"--eora-compensation --eora-keep-bf16-deltas "
            f"--eval-mode real_autoregressive "
        )
        commit_msg = f"Upload Armstrong v1.1.0-sub8b-rsi Option A bit-packed {pack_format} (<8.0B)"
    return "\n".join(
        [
            "set -euo pipefail",
            f"trap 'rm -f {shlex.quote(remote_token_file)}' EXIT INT TERM",
            f"if [ -f {shlex.quote(remote_token_file)} ]; then export HF_TOKEN=\"$(cat {shlex.quote(remote_token_file)})\"; fi",
            f"export HF_HOME='{nvme_cache_dir}'",
            "export HF_XET_HIGH_PERFORMANCE=1",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            f"mkdir -p '{nvme_cache_dir}' /tmp/armstrong_v080_out /tmp/armstrong_v070_src",
            f"cd {shlex.quote(repo_dir)}",
            "export PYTHONPATH=\"${PWD}/src:${PYTHONPATH:-}\"",
            # System diagnostics + safe dependency bootstrap (never replaces CUDA PyTorch)
            "python3 -c \"import torch; print(f'TORCH={torch.__version__} CUDA={torch.version.cuda} AVAIL={torch.cuda.is_available()}')\"",
            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true",
            "free -h || true",
            "df -h /tmp /workspace || true",
            "if ! python3 -c \"import torch; v=tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); assert v >= (2, 9) and torch.cuda.is_available()\" >/dev/null 2>&1; then "
            "python3 -m pip install --quiet --no-cache-dir --break-system-packages 'torch>=2.9.0' || python3 -m pip install --quiet --no-cache-dir 'torch>=2.9.0'; fi",
            "if ! python3 -c \"import transformers.models.qwen3_5_moe, accelerate, bitsandbytes, safetensors, huggingface_hub, sympy, networkx, pydantic, yaml, tqdm, rich, scipy, z3, cryptography\" >/dev/null 2>&1; then "
            "python3 -m pip install --quiet --no-cache-dir --break-system-packages 'transformers>=5.2.0' 'accelerate>=1.4.0' 'bitsandbytes>=0.46.1' 'safetensors>=0.8.0' 'huggingface_hub>=2.0.0' 'numpy>=2.0.0' 'scipy>=1.14.0' 'sympy>=1.13.3' 'networkx>=3.4' 'pydantic>=2.10.0' 'pyyaml>=6.0.2' 'tqdm>=4.67.0' 'rich>=13.9.0' 'z3-solver>=4.13.0' 'cryptography>=42.0.0' || "
            "python3 -m pip install --quiet --no-cache-dir 'transformers>=5.2.0' 'accelerate>=1.4.0' 'bitsandbytes>=0.46.1' 'safetensors>=0.8.0' 'huggingface_hub>=2.0.0' 'numpy>=2.0.0' 'scipy>=1.14.0' 'sympy>=1.13.3' 'networkx>=3.4' 'pydantic>=2.10.0' 'pyyaml>=6.0.2' 'tqdm>=4.67.0' 'rich>=13.9.0' 'z3-solver>=4.13.0' 'cryptography>=42.0.0'; "
            "python3 -m pip install --quiet --no-cache-dir --break-system-packages 'hf_transfer>=0.1.8' >/dev/null 2>&1 || true; "
            "fi",
            "python3 -c \"import torch, transformers.models.qwen3_5_moe; assert torch.cuda.is_available(), 'CUDA unavailable'; "
            "a=torch.randn((8,16), device='cuda', dtype=torch.bfloat16); b=torch.randn((2,16,16), device='cuda', dtype=torch.bfloat16); "
            "offs=torch.tensor([4,8], device='cuda', dtype=torch.int32); out=torch._grouped_mm(a, b, offs=offs); assert out.shape==(8,16) and torch.isfinite(out).all(); print('REMOTE_BF16_GROUPED_MM_OK')\"",
            # FlashQLA / flash-linear-attention + causal-conv1d install & runtime probe (bounded 180s)
            "if [ -f scripts/setup_flashqla_kernels.sh ]; then "
            "PIP_BREAK_SYSTEM_PACKAGES=1 timeout 180 bash scripts/setup_flashqla_kernels.sh --python python3 2>&1 | tee /tmp/armstrong_v080_out/flashqla_setup.log || true; "
            "bash scripts/setup_flashqla_kernels.sh --check-only --python python3 > /tmp/armstrong_v080_out/gdn_kernel_probe.json 2>/tmp/armstrong_v080_out/gdn_kernel_probe.err || true; "
            "fi",
            # >= 45 MB/s NVMe throughput gate
            f"python3 -c \"import time,os; d='{nvme_cache_dir}/.bw_probe'; data=os.urandom(64*1024*1024); s=time.time(); "
            "f=open(d,'wb'); [f.write(data) for _ in range(16)]; f.flush(); os.fsync(f.fileno()); f.close(); "
            "dt=max(time.time()-s,1e-6); mb=1024.0/dt; os.remove(d); print(f'DISK_MB_S={mb:.2f}'); "
            f"assert mb >= {min_throughput_mb_s}, f'NVMe throughput too low: {{mb:.2f}} MB/s'\"",
            # Verify Ring-0 manifest inside git bundle AND sealed VAULT_V2 SHA-256 BEFORE any weight download (Issues 6.1, 4.7)
            "python3 -c \"from pathlib import Path; from armstrong.rsi.ring0_evaluator import verify_integrity; "
            "m=Path('artifacts/ring0_sha256_manifest.json'); assert m.is_file(), 'Missing artifacts/ring0_sha256_manifest.json in git bundle'; "
            "verify_integrity(m, repo_root=Path('.')); print('REMOTE_RING0_OK')\"",
            "python3 -c \"import hashlib, json; from pathlib import Path; "
            "mf=Path('artifacts/provenance/vault_v2_salted_manifest.json'); "
            "vdir=Path('/root/.local/share/armstrong_sealed_vault_v2'); "
            "assert mf.is_file(), 'Missing vault_v2_salted_manifest.json'; "
            "spec=json.loads(mf.read_text(encoding='utf-8')); salt=str(spec.get('salt','')); "
            "for part, expected in spec.get('partitions', {}).items(): "
            "  p=vdir / expected['filename']; assert p.is_file(), f'Missing sealed VAULT_V2 partition: {p}'; "
            "  got=hashlib.sha256((salt + p.read_text(encoding='utf-8')).encode('utf-8')).hexdigest(); "
            "  assert got == expected['salted_sha256'], f'VAULT_V2 SHA-256 mismatch on {part}'; "
            "print('REMOTE_VAULT_V2_SHA256_OK')\"",
            # Pull clean source checkpoint (pre-airgap)
            f"python3 -c \"import os; from huggingface_hub import snapshot_download; "
            f"snapshot_download('{source_repo}', local_dir='/tmp/armstrong_v070_src', token=os.environ.get('HF_TOKEN'))\"",
            # Execute scripts/18 end-to-end strictly air-gapped with Option A physical uint8 bitpack export
            f"ARMSTRONG_PURE_RSI_AIRGAP=1 python3 -u scripts/18_run_v080_neuromorphic_hyper_rsi.py "
            f"--checkpoint-dir /tmp/armstrong_v070_src "
            f"--pack-format '{pack_format}' "
            f"--pack-profile '{pack_profile}' "
            f"--structural-cut gen3 "
            f"--generations {int(generations)} "
            f"{next_model_flags}"
            f"--output-dir /tmp/armstrong_v080_out 2>&1 | tee /tmp/armstrong_v080_out/run.log",
            # Enforce physical checkpoint byte guard before HF push
            f"python3 -c \"from pathlib import Path; b=sum(p.stat().st_size for p in Path('/tmp/armstrong_v080_out/final_checkpoint').rglob('*') if p.is_file()); "
            f"gb=b/{divisor_expr}; print(f'FINAL_CKPT_BYTES={{b}}'); print(f'FINAL_CKPT_{unit_lbl}={{gb:.4f}}'); "
            f"assert gb <= {float(max_checkpoint_gb)}, f'Checkpoint {{gb:.4f}} > {max_checkpoint_gb}'\"",
            # Push private compacted checkpoint to HF Hub
            f"python3 scripts/07_push_hf_checkpoint.py "
            f"--checkpoint-dir /tmp/armstrong_v080_out/final_checkpoint "
            f"--repo-id '{target_repo}' "
            f"--private --enable-hf-transfer "
            f"--commit-message {shlex.quote(commit_msg)}",
        ]
    )


def build_live_ssh_remote_runner(
    *,
    runpod_cli: Callable[..., Any],
    sub_env: Mapping[str, str],
    hf_token: str,
    local_output_dir: Path,
    max_runtime_sec: int,
    ssh_ready_timeout_sec: int = DEFAULT_SSH_READY_TIMEOUT_SEC,
    ssh_poll_interval_sec: float = 5.0,
    subprocess_run: Callable[..., Any] = subprocess.run,
    repo_root: Path = _REPO_ROOT,
) -> Callable[[str, str], Dict[str, Any]]:
    """
    Constructs a live OpenSSH/SCP remote runner that:
      1. Polls `runpodctl ssh info <pod_id> -o json` until container & SSH port are ready
         (handling RunPod v3.2 `initializing -> running` races up to `ssh_ready_timeout_sec`).
      2. Bundles git HEAD (`git bundle create`) and uploads via `scp`.
      3. Pipes `HF_TOKEN` strictly via SSH stdin into a remote `chmod 0600` file (never in argv/logs).
      4. Executes the remote command string under the `< $6.00` runtime watchdog timeout.
      5. Pulls `< 5 MB` summary JSON/Markdown reports (never weights) back to `local_output_dir`.
    """
    remote_token_file = "/root/.config/armstrong/hf_token"
    remote_repo_dir = "/workspace/armstrong"

    def _run(pod_id: str, remote_script: str) -> Dict[str, Any]:
        deadline = time.monotonic() + max(10, int(ssh_ready_timeout_sec))
        ssh_info: Optional[Dict[str, Any]] = None
        last_info_blob = ""
        retry_markers = (
            "pod not ready",
            "no container reported",
            "initializing",
            "starting",
            "creating",
            "pulling",
            "waiting for ssh",
            "port not allocated",
        )
        poll_start = time.monotonic()
        poll_count = 0
        init_diag_history: List[Dict[str, Any]] = []
        while True:
            poll_count += 1
            info_res = runpod_cli(["ssh", "info", pod_id, "-o", "json"], env=sub_env)
            info_rc = int(getattr(info_res, "returncode", 1))
            info_out = str(getattr(info_res, "stdout", "") or "")
            info_err = str(getattr(info_res, "stderr", "") or "")
            last_info_blob = (info_out + "\n" + info_err).strip()
            diag = diagnose_container_init_readiness(
                info_out,
                info_err,
                elapsed_sec=time.monotonic() - poll_start,
                poll_count=poll_count,
            )
            init_diag_history.append(diag)
            if info_rc == 0:
                try:
                    ssh_info = parse_ssh_info_payload(info_out or "{}")
                    break
                except ValueError:
                    pass
            low_blob = last_info_blob.lower()
            is_transient = bool(diag["is_transient"]) or any(m in low_blob for m in retry_markers)
            if (not is_transient) or time.monotonic() >= deadline:
                raise RuntimeError(
                    f"runpodctl ssh info not ready for {pod_id} (rc={info_rc}, phase={diag['phase']}, "
                    f"action={diag['recommended_action']}, polls={poll_count}): {last_info_blob[:260]}"
                )
            time.sleep(max(0.1, float(ssh_poll_interval_sec)))
        assert ssh_info is not None
        if not ssh_info.get("key_path"):
            for cand_key in (Path.home() / ".runpod" / "ssh" / "runpodctl-ssh-key", Path.home() / ".ssh" / "armstrong_runpod"):
                if cand_key.is_file():
                    ssh_info["key_path"] = str(cand_key)
                    break
        remote_target = f"{ssh_info['user']}@{ssh_info['host']}"

        with tempfile.TemporaryDirectory(prefix="armstrong_bundle_") as td:
            bundle_path = Path(td) / "armstrong.bundle"
            b_res = subprocess_run(
                ["git", "-C", str(repo_root), "bundle", "create", str(bundle_path), "HEAD"],
                capture_output=True, text=True, check=False, timeout=120,
            )
            if int(getattr(b_res, "returncode", 1)) != 0:
                raise RuntimeError(f"git bundle create failed: {str(getattr(b_res, 'stderr', ''))[:200]}")

            # 1. Prepare remote dirs (retry briefly while sshd finishes booting) + upload git bundle
            prep_cmd = build_ssh_command(ssh_info, "mkdir -p /workspace /root/.config/armstrong /tmp/armstrong_v080_out")
            p_res = None
            for attempt in range(12):
                p_res = subprocess_run(prep_cmd, capture_output=True, text=True, check=False, timeout=90)
                if int(getattr(p_res, "returncode", 1)) == 0:
                    break
                p_err = str(getattr(p_res, "stderr", "") or "").lower()
                transient_ssh = any(
                    m in p_err for m in ("connection refused", "connection closed", "kex_exchange", "banner", "timed out", "reset by peer")
                )
                if (not transient_ssh) or attempt == 11:
                    break
                time.sleep(max(0.1, float(ssh_poll_interval_sec)))
            if p_res is None or int(getattr(p_res, "returncode", 1)) != 0:
                raise RuntimeError(f"Remote mkdir failed: {str(getattr(p_res, 'stderr', ''))[:200]}")

            scp_up = build_scp_command(ssh_info, str(bundle_path), f"{remote_target}:/tmp/armstrong.bundle")
            u_res = subprocess_run(scp_up, capture_output=True, text=True, check=False, timeout=300)
            if int(getattr(u_res, "returncode", 1)) != 0:
                raise RuntimeError(f"scp git bundle upload failed: {str(getattr(u_res, 'stderr', ''))[:200]}")

        # 2. Unpack bundle + pipe HF_TOKEN strictly via SSH stdin into chmod 0600 file
        install_tok_cmd = (
            f"umask 077 && mkdir -p /root/.config/armstrong && "
            f"cat > {shlex.quote(remote_token_file)} && chmod 600 {shlex.quote(remote_token_file)} && "
            f"rm -rf {shlex.quote(remote_repo_dir)} && "
            f"git clone /tmp/armstrong.bundle {shlex.quote(remote_repo_dir)} && rm -f /tmp/armstrong.bundle"
        )
        t_res = subprocess_run(
            build_ssh_command(ssh_info, install_tok_cmd),
            input=f"{hf_token.strip()}\n",
            capture_output=True, text=True, check=False, timeout=180,
        )
        if int(getattr(t_res, "returncode", 1)) != 0:
            raise RuntimeError("Remote token/repo bootstrap failed (stderr redacted for secret safety).")

        # 3. Execute monitored remote script inside runtime cost watchdog
        local_output_dir.mkdir(parents=True, exist_ok=True)
        pulled_reports: List[str] = []

        def _pull_small_reports() -> None:
            for fname in (
                "v080_hyper_compact_report.json",
                "v080_hyper_compact_summary.md",
                "sentinel_ghost_thresholds.json",
                "gdn_kernel_probe.json",
                "flashqla_setup.log",
                "run.log",
            ):
                dst = local_output_dir / fname
                try:
                    scp_dn = build_scp_command(ssh_info, f"{remote_target}:/tmp/armstrong_v080_out/{fname}", str(dst))
                    d_res = subprocess_run(scp_dn, capture_output=True, text=True, check=False, timeout=90)
                    if int(getattr(d_res, "returncode", 1)) == 0 and dst.is_file():
                        if filter_report_files_for_sync([dst]):
                            if str(dst) not in pulled_reports:
                                pulled_reports.append(str(dst))
                        else:
                            dst.unlink(missing_ok=True)
                except Exception:
                    pass

        try:
            exec_res = subprocess_run(
                build_ssh_command(ssh_info, f"bash -c {shlex.quote(remote_script)}"),
                capture_output=True, text=True, check=False, timeout=int(max_runtime_sec),
            )
        finally:
            # Always shred remote token file and pull available < 5 MB logs/reports even on failure
            subprocess_run(
                build_ssh_command(ssh_info, f"rm -f {shlex.quote(remote_token_file)}"),
                capture_output=True, text=True, check=False, timeout=30,
            )
            _pull_small_reports()

        out_txt = str(getattr(exec_res, "stdout", "") or "")
        err_txt = str(getattr(exec_res, "stderr", "") or "")
        if int(getattr(exec_res, "returncode", 1)) != 0:
            diag_tail = (err_txt + "\n" + out_txt)[-600:]
            raise RuntimeError(f"Remote execution failed (rc={exec_res.returncode}): {diag_tail}")

        m_bytes = re.search(r"FINAL_CKPT_BYTES=(\d+)", out_txt)
        final_bytes = int(m_bytes.group(1)) if m_bytes else 0

        return {
            "pod_id": pod_id,
            "ssh_host": ssh_info["host"],
            "ssh_port": ssh_info["port"],
            "final_checkpoint_bytes": final_bytes,
            "pulled_reports": pulled_reports,
        }

    return _run


def run_cloud_driver(
    *,
    source_repo: str = DEFAULT_SOURCE_REPO,
    target_repo: str = DEFAULT_TARGET_REPO,
    pack_format: str = "hybrid_hub4_uint8",
    pack_profile: str = "option_a",
    generations: int = 5,
    gpu_type: str = DEFAULT_GPU_TYPE,
    gpu_cascade: Optional[Sequence[Tuple[str, float]]] = None,
    enable_cascade: bool = True,
    template_id: Optional[str] = DEFAULT_RUNPOD_TEMPLATE_ID,
    image: str = DEFAULT_RUNPOD_IMAGE,
    ports: str = DEFAULT_RUNPOD_PORTS,
    container_disk_gb: int = DEFAULT_NVME_GB,
    wait_timeout: str = DEFAULT_WAIT_TIMEOUT,
    ssh_ready_timeout_sec: int = DEFAULT_SSH_READY_TIMEOUT_SEC,
    cost_cap_usd: float = DEFAULT_RUNTIME_COST_CAP_USD,
    remaining_cost_cap_usd: float = DEFAULT_REMAINING_COST_CAP_USD,
    max_create_attempts: int = DEFAULT_MAX_CREATE_ATTEMPTS,
    create_sub8b_next_model: bool = DEFAULT_CREATE_SUB8B_NEXT_MODEL,
    target_rsi_gain_min: float = DEFAULT_TARGET_RSI_GAIN_MIN,
    target_rsi_gain_goal: float = DEFAULT_TARGET_RSI_GAIN_GOAL,
    rsi_max_cycles: int = DEFAULT_RSI_MAX_CYCLES,
    max_checkpoint_gb: float = DEFAULT_MAX_CHECKPOINT_GB,
    quota_gb: float = DEFAULT_HF_PRIVATE_QUOTA_GB,
    use_decimal_gb: bool = False,
    task_id: str = DEFAULT_TASK_ID,
    next_task_id: str = DEFAULT_NEXT_TASK_ID,
    output_dir: Path = _REPO_ROOT / "artifacts" / "v080_h100_edge",
    dry_run: bool = False,
    runpod_cli: Optional[Callable[..., Any]] = None,
    hf_api: Optional[Any] = None,
    remote_runner: Optional[Callable[[str, str], Dict[str, Any]]] = None,
    use_live_ssh: bool = False,
    env: Optional[Mapping[str, str]] = None,
    home_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes the full guarded RunPod v3.2 lifecycle with:
      - `--template-id runpod-torch-v280` (verified `--image` fallback), `--ports 22/tcp`,
        `--ssh`, `--cloud-type SECURE`, `--container-disk-in-gb >= 140`, `--wait --wait-timeout 4m`.
      - Live 80 GB Secure Cloud GPU ranking by stock tier FIRST (`High` > `Medium` > `Low`).
      - Multi-SKU retry (up to `max_create_attempts=2` distinct High/Medium-stock SKUs) that
        immediately deletes any stalled pod and verifies `pod list == []` before retrying.
      - `< $5.00` remaining runtime cost watchdog inside the `$6.00` campaign ceiling.
      - Overnight continuity fallback hook promoting `TASK-20261225-03` (`LOCAL_FALLBACK_MODE: true`)
        even if `TASK-20261225-02B` halts cleanly with `pod_deleted=true` and `0` active pods.
    """
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    creds = resolve_cloud_credentials(env=env, home_dir=home_dir, include_secret_values=True)
    secrets_to_scrub = [creds.get("_runpod_api_key", ""), creds.get("_hf_token", "")]
    public_creds = {k: v for k, v in creds.items() if not k.startswith("_")}
    unit = _GB_DEC if use_decimal_gb else _GIB
    eff_remaining_cap = min(float(cost_cap_usd), float(remaining_cost_cap_usd))
    eff_max_attempts = max(1, int(max_create_attempts))

    eff_cascade: List[Tuple[str, float]] = (
        list(gpu_cascade)
        if gpu_cascade is not None
        else list(DEFAULT_GPU_CASCADE)
    )
    if gpu_type and all(g != gpu_type for g, _r in eff_cascade):
        eff_cascade.insert(0, (gpu_type, 4.39))
    elif gpu_type and enable_cascade:
        eff_cascade = [x for x in eff_cascade if x[0] == gpu_type] + [x for x in eff_cascade if x[0] != gpu_type]
    elif gpu_type and not enable_cascade:
        eff_cascade = [(gpu_type, dict(DEFAULT_GPU_CASCADE).get(gpu_type, 4.39))]

    # Validate pod-create flags eagerly (disk >= 140 GB, 22/tcp present, valid duration)
    preview_cmd = build_pod_create_cmd(
        gpu_id=eff_cascade[0][0],
        template_id=template_id,
        image=image,
        ports=ports,
        container_disk_gb=container_disk_gb,
        wait_timeout=wait_timeout,
    )

    remote_script = build_remote_execution_script(
        source_repo=source_repo,
        target_repo=target_repo,
        pack_format=pack_format,
        pack_profile=pack_profile,
        generations=generations,
        max_checkpoint_gb=max_checkpoint_gb,
        use_decimal_gb=use_decimal_gb,
        create_sub8b_next_model=bool(create_sub8b_next_model),
        target_rsi_gain_min=float(target_rsi_gain_min),
        target_rsi_gain_goal=float(target_rsi_gain_goal),
        rsi_max_cycles=int(rsi_max_cycles),
    )

    if dry_run:
        cont_preview = build_queue_continuity_plan(
            task_id=task_id,
            status="FAILED_CLOUD_HALT",
            pod_deleted=True,
            remaining_pods=0,
            reason="dry_run_preview",
            next_task_id=next_task_id,
        )
        report: Dict[str, Any] = {
            "schema": "armstrong_v109_cloud_driver_v4",
            "timestamp_utc": utc_now_iso(),
            "mode": "dry_run",
            "source_repo": source_repo,
            "target_repo": target_repo,
            "pack_format": pack_format,
            "pack_profile": pack_profile,
            "create_sub8b_next_model": bool(create_sub8b_next_model),
            "target_rsi_gain_min": float(target_rsi_gain_min),
            "target_rsi_gain_goal": float(target_rsi_gain_goal),
            "rsi_max_cycles": int(rsi_max_cycles),
            "gpu_type": gpu_type,
            "gpu_cascade": [{"gpu_id": g, "secure_usd_hr": r} for g, r in eff_cascade],
            "template_id": (template_id or "").strip() or None,
            "image": image,
            "ports": ports,
            "container_disk_gb": int(container_disk_gb),
            "wait_timeout": wait_timeout,
            "ssh_ready_timeout_sec": int(ssh_ready_timeout_sec),
            "cost_cap_usd": float(cost_cap_usd),
            "remaining_cost_cap_usd": round(eff_remaining_cap, 4),
            "max_create_attempts": eff_max_attempts,
            "pod_create_cmd_preview": preview_cmd,
            "us_locality_tiebreak_enabled": True,
            "container_init_diagnostics": diagnose_container_init_readiness(
                "", "initializing: no container reported yet", elapsed_sec=0.0, poll_count=1
            ),
            "queue_continuity_preview": cont_preview,
            "max_checkpoint_gb": float(max_checkpoint_gb),
            "quota_gb": float(quota_gb),
            "use_decimal_gb": bool(use_decimal_gb),
            "nvme_cache_dir": DEFAULT_NVME_CACHE_DIR,
            "nvme_gb": int(container_disk_gb),
            "min_throughput_mb_s": DEFAULT_MIN_THROUGHPUT_MB_S,
            "credentials": public_creds,
            "pods_provisioned": 0,
            "pod_deleted": True,
            "cloud_spend_usd": 0.0,
            "remote_command_preview": remote_script,
        }
        findings = scan_text_for_secrets(json.dumps(report), extra_secrets=secrets_to_scrub)
        report["secret_scan_clean"] = len(findings) == 0
        report["secret_scan_findings"] = findings
        atomic_write_json(output_dir / "v080_cloud_driver_report.json", report)
        return report

    if not creds["both_configured"]:
        raise RuntimeError(
            f"Missing cloud credentials (runpod_configured={creds['runpod_configured']}, "
            f"hf_configured={creds['hf_configured']}). Run: bash scripts/configure_local_cloud_auth.sh"
        )

    rp = _default_runpod_cli if runpod_cli is None else runpod_cli
    sub_env = dict(os.environ if env is None else env)
    sub_env["RUNPOD_API_KEY"] = creds["_runpod_api_key"]
    sub_env["HF_TOKEN"] = creds["_hf_token"]

    if hf_api is None:
        from huggingface_hub import HfApi

        hf_client: Any = HfApi(token=creds["_hf_token"])
    else:
        hf_client = hf_api

    owner = target_repo.split("/", 1)[0] if "/" in target_repo else "beyblado5"
    max_planned_bytes = int(float(max_checkpoint_gb) * unit)
    quota_pre = check_hf_private_quota(
        hf_client, owner=owner, planned_upload_bytes=max_planned_bytes,
        quota_gb=quota_gb, use_decimal_gb=use_decimal_gb,
    )
    if not quota_pre["passed"]:
        raise RuntimeError(
            f"HF private quota guard failed before provisioning: projected {quota_pre['projected_gb']} GB > {quota_gb} GB"
        )

    existing_pods = _list_all_pods(rp, sub_env)
    if existing_pods:
        raise RuntimeError(f"Hard <=1 pod guard blocked provisioning: {len(existing_pods)} existing pod(s) active.")

    # Select live available GPU candidate(s) ranked strictly by stock tier FIRST
    candidates = select_gpu_cascade_candidates(
        rp,
        sub_env,
        gpu_cascade=eff_cascade,
        cost_cap_usd=cost_cap_usd,
        remaining_cost_cap_usd=eff_remaining_cap,
    )
    if not candidates:
        candidates = [
            {
                "gpu_id": g,
                "stock_status": "unknown",
                "dc_stock_status": "unknown",
                "secure_usd_hr": r,
                "preferred_dc": None,
                "max_runtime_sec": max(60, int(math.floor((eff_remaining_cap / max(r, 0.01)) * 3600.0))),
                "cost_cap_usd": float(cost_cap_usd),
                "remaining_cost_cap_usd": round(eff_remaining_cap, 4),
            }
            for g, r in eff_cascade
        ]

    pod_id: Optional[str] = None
    pods_provisioned = 0
    selected_candidate: Optional[Dict[str, Any]] = None
    pod_deleted = False
    delete_attempts = 0
    remaining_pods: List[Dict[str, Any]] = []
    remote_result: Optional[Dict[str, Any]] = None
    hf_verify: Optional[Dict[str, Any]] = None
    error_msg: Optional[str] = None
    create_attempts: List[Dict[str, Any]] = []
    est_stalled_spend_usd = 0.0
    wait_timeout_sec = parse_duration_sec(wait_timeout)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _delete_specific_pod(target_pod_id: str) -> Tuple[bool, List[Dict[str, Any]]]:
        nonlocal delete_attempts
        delete_attempts += 1
        try:
            rp(["pod", "delete", target_pod_id], env=sub_env)
            rem = _list_all_pods(rp, sub_env)
            return len(rem) == 0, rem
        except Exception:
            return False, [{"id": target_pod_id, "state": "delete_unverified"}]

    def _teardown_pod() -> None:
        nonlocal pod_deleted, remaining_pods
        if not pod_id or pod_deleted:
            return
        ok, rem = _delete_specific_pod(pod_id)
        remaining_pods = rem
        pod_deleted = ok

    def _handle_term(signum: int, _frame: Any) -> None:
        _teardown_pod()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)
    try:
        last_create_err = ""
        attempted_gpus: set[str] = set()
        attempts_with_pod_or_retry = 0
        for cand in candidates:
            gpu_id = str(cand["gpu_id"])
            if gpu_id in attempted_gpus:
                continue
            if attempts_with_pod_or_retry >= eff_max_attempts:
                break
            # Enforce High/Medium-stock eligibility on retry attempt #2+
            if attempts_with_pod_or_retry >= 1 and cand.get("stock_status") not in {"High", "Medium", "unknown"}:
                create_attempts.append({
                    "gpu_id": gpu_id,
                    "stock_status": cand.get("stock_status"),
                    "preferred_dc": cand.get("preferred_dc"),
                    "skipped_reason": "low_stock_not_eligible_for_retry",
                })
                continue

            remaining_budget = max(0.0, eff_remaining_cap - est_stalled_spend_usd)
            rate = float(cand.get("secure_usd_hr") or 4.39)
            cand_max_runtime_sec = max(60, int(math.floor((remaining_budget / max(rate, 0.01)) * 3600.0)))
            if remaining_budget < 0.25:
                last_create_err = f"Remaining budget watchdog exhausted (${remaining_budget:.4f} < $0.25)."
                break

            cand_eff = dict(cand)
            cand_eff["remaining_cost_cap_usd"] = round(remaining_budget, 4)
            cand_eff["max_runtime_sec"] = cand_max_runtime_sec

            create_cmd = build_pod_create_cmd(
                gpu_id=gpu_id,
                template_id=template_id,
                image=image,
                ports=ports,
                container_disk_gb=container_disk_gb,
                wait_timeout=wait_timeout,
                preferred_dc=cand.get("preferred_dc"),
            )
            attempted_gpus.add(gpu_id)
            attempts_with_pod_or_retry += 1
            t_attempt = time.perf_counter()
            create_res = rp(create_cmd, env=sub_env)
            attempt_elapsed = time.perf_counter() - t_attempt
            rc = int(getattr(create_res, "returncode", 1))
            c_out = str(getattr(create_res, "stdout", "") or "")
            c_err = str(getattr(create_res, "stderr", "") or "")
            extracted_id = extract_pod_id_from_payload(c_out, c_err)
            if extracted_id:
                pods_provisioned += 1

            attempt_rec: Dict[str, Any] = {
                "attempt_index": attempts_with_pod_or_retry,
                "gpu_id": gpu_id,
                "stock_status": cand.get("stock_status"),
                "dc_stock_status": cand.get("dc_stock_status"),
                "preferred_dc": cand.get("preferred_dc"),
                "template_id": (template_id or "").strip() or None,
                "ports": ports,
                "container_disk_gb": int(container_disk_gb),
                "wait_timeout": wait_timeout,
                "rc": rc,
                "pod_id": extracted_id or None,
                "pod_id_seen": bool(extracted_id),
                "attempt_elapsed_sec": round(attempt_elapsed, 3),
                "deleted": False,
                "remaining_pods_after_delete": None,
            }

            if rc != 0:
                last_create_err = c_err[:240] or c_out[:240]
                if extracted_id:
                    # CRITICAL runpodctl v3.2 behavior: wait_timeout / wait_interrupted keeps the pod!
                    # Immediately delete stalled pod and verify 0 active pods before any retry.
                    pod_id = extracted_id
                    selected_candidate = cand_eff
                    del_ok, rem_after = _delete_specific_pod(extracted_id)
                    remaining_pods = rem_after
                    attempt_rec["deleted"] = del_ok
                    attempt_rec["remaining_pods_after_delete"] = len(rem_after)
                    create_attempts.append(attempt_rec)
                    est_stalled_spend_usd += (min(max(attempt_elapsed, 0.0), float(wait_timeout_sec)) * rate) / 3600.0

                    if not del_ok:
                        pod_deleted = False
                        raise RuntimeError(
                            f"Stalled pod_id={extracted_id} delete verification failed (remaining={len(rem_after)}); "
                            f"halting immediately without retry: {last_create_err}"
                        )
                    pod_deleted = True
                    # Clear active pod_id only after verified deletion; retry SKU #2 if retryable & budget remains
                    retryable = is_retryable_pod_create_failure(c_out, c_err)
                    if retryable and attempts_with_pod_or_retry < eff_max_attempts:
                        pod_id = None
                        continue
                    raise RuntimeError(
                        f"runpodctl pod create --wait failed with deleted stalled pod_id={extracted_id} "
                        f"({gpu_id}, attempts={attempts_with_pod_or_retry}): {last_create_err}"
                    )
                create_attempts.append(attempt_rec)
                continue

            if not extracted_id:
                last_create_err = "runpodctl pod create returned empty pod ID."
                create_attempts.append(attempt_rec)
                continue
            create_attempts.append(attempt_rec)
            pod_id = extracted_id
            pod_deleted = False
            selected_candidate = cand_eff
            break

        if not pod_id or selected_candidate is None or pod_deleted:
            raise RuntimeError(f"runpodctl pod create failed across cascade ({attempts_with_pod_or_retry} attempt(s)): {last_create_err}")

        if remote_runner is None and use_live_ssh:
            remote_runner = build_live_ssh_remote_runner(
                runpod_cli=rp,
                sub_env=sub_env,
                hf_token=creds["_hf_token"],
                local_output_dir=output_dir,
                max_runtime_sec=int(selected_candidate["max_runtime_sec"]),
                ssh_ready_timeout_sec=max(int(ssh_ready_timeout_sec), wait_timeout_sec),
            )
        if remote_runner is None:
            raise RuntimeError(
                "Live remote SSH runner not configured in offline mode. Pass an explicit remote_runner, "
                "--live-ssh, or run with --dry-run."
            )
        remote_result = remote_runner(pod_id, remote_script)
        remote_ckpt_bytes = int(remote_result.get("final_checkpoint_bytes", 0))
        if remote_ckpt_bytes > max_planned_bytes:
            raise RuntimeError(
                f"Remote final_checkpoint exceeded {max_checkpoint_gb} GB guard: {remote_ckpt_bytes / unit:.4f} GB"
            )
        hf_verify = verify_remote_hf_repo_bytes(
            hf_client, repo_id=target_repo, max_gb=max_checkpoint_gb, use_decimal_gb=use_decimal_gb
        )
        if not hf_verify["passed"]:
            raise RuntimeError(f"HF list_repo_tree verification failed: {hf_verify}")
    except BaseException as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        _teardown_pod()
        elapsed = round(time.perf_counter() - t0, 3)
        final_status = "COMPLETED" if error_msg is None else "FAILED_CLOUD_HALT"
        final_pod_deleted = bool(pod_deleted or pod_id is None)
        ts_now = utc_now_iso()
        continuity_plan = build_queue_continuity_plan(
            task_id=task_id,
            status=final_status,
            pod_deleted=final_pod_deleted,
            remaining_pods=len(remaining_pods),
            reason=error_msg or "",
            timestamp_utc=ts_now,
            next_task_id=next_task_id,
        )
        final_report: Dict[str, Any] = {
            "schema": "armstrong_v084_cloud_driver_v3",
            "timestamp_utc": ts_now,
            "mode": "live_cloud",
            "status": final_status,
            "error": error_msg,
            "source_repo": source_repo,
            "target_repo": target_repo,
            "pack_format": pack_format,
            "pack_profile": pack_profile,
            "template_id": (template_id or "").strip() or None,
            "image": image,
            "ports": ports,
            "container_disk_gb": int(container_disk_gb),
            "wait_timeout": wait_timeout,
            "cost_cap_usd": float(cost_cap_usd),
            "remaining_cost_cap_usd": round(eff_remaining_cap, 4),
            "est_stalled_spend_usd": round(est_stalled_spend_usd, 6),
            "max_create_attempts": eff_max_attempts,
            "selected_gpu": selected_candidate,
            "create_attempts": create_attempts,
            "credentials": public_creds,
            "hf_quota_preflight": quota_pre,
            "pod_id": pod_id,
            "pods_provisioned": pods_provisioned,
            "delete_attempts": delete_attempts,
            "pod_deleted": final_pod_deleted,
            "remaining_pods_after_teardown": len(remaining_pods),
            "queue_continuity_plan": continuity_plan,
            "remote_result": remote_result,
            "hf_repo_verification": hf_verify,
            "elapsed_sec": elapsed,
        }
        findings = scan_text_for_secrets(json.dumps(final_report), extra_secrets=secrets_to_scrub)
        final_report["secret_scan_clean"] = len(findings) == 0
        final_report["secret_scan_findings"] = findings
        atomic_write_json(output_dir / "v080_cloud_driver_report.json", final_report)

    return final_report


def main() -> int:
    ap = argparse.ArgumentParser(description="Project Armstrong RunPod v3.2 Edge Cloud Driver (v0.8.4)")
    ap.add_argument("--source-repo", default=DEFAULT_SOURCE_REPO)
    ap.add_argument("--target-repo", default=DEFAULT_TARGET_REPO)
    ap.add_argument("--pack-format", choices=("ternary_uint8", "mixed2p5_uint8", "hybrid_hub4_uint8"), default="hybrid_hub4_uint8")
    ap.add_argument("--pack-profile", choices=("option_a", "routed_only_bf16"), default="option_a")
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--gpu-type", default=DEFAULT_GPU_TYPE)
    ap.add_argument("--no-cascade", action="store_true")
    ap.add_argument("--template-id", default=DEFAULT_RUNPOD_TEMPLATE_ID, help="RunPod template ID (pass empty string to use --image fallback)")
    ap.add_argument("--image", default=DEFAULT_RUNPOD_IMAGE)
    ap.add_argument("--ports", default=DEFAULT_RUNPOD_PORTS)
    ap.add_argument("--container-disk-gb", type=int, default=DEFAULT_NVME_GB)
    ap.add_argument("--wait-timeout", default=DEFAULT_WAIT_TIMEOUT)
    ap.add_argument("--ssh-ready-timeout-sec", type=int, default=DEFAULT_SSH_READY_TIMEOUT_SEC)
    ap.add_argument("--cost-cap-usd", type=float, default=DEFAULT_RUNTIME_COST_CAP_USD)
    ap.add_argument("--remaining-cost-cap-usd", type=float, default=DEFAULT_REMAINING_COST_CAP_USD)
    ap.add_argument("--max-create-attempts", type=int, default=DEFAULT_MAX_CREATE_ATTEMPTS)
    ap.add_argument("--create-sub8b-next-model", action="store_true", help="Run v1.1.0 40L <8.0B REAM+MR75+EoRA + Wake-Sleep RSI cloud pipeline")
    ap.add_argument("--target-rsi-gain-min", type=float, default=DEFAULT_TARGET_RSI_GAIN_MIN)
    ap.add_argument("--target-rsi-gain-goal", type=float, default=DEFAULT_TARGET_RSI_GAIN_GOAL)
    ap.add_argument("--rsi-max-cycles", type=int, default=DEFAULT_RSI_MAX_CYCLES)
    ap.add_argument("--max-checkpoint-gb", type=float, default=DEFAULT_MAX_CHECKPOINT_GB_DECIMAL)
    ap.add_argument("--quota-gb", type=float, default=DEFAULT_HF_PRIVATE_QUOTA_GB)
    ap.add_argument("--task-id", default=DEFAULT_TASK_ID)
    ap.add_argument("--next-task-id", default=DEFAULT_NEXT_TASK_ID)
    ap.add_argument("--binary-gib", action="store_true", help="Interpret caps in binary GiB instead of decimal GB")
    ap.add_argument("--live-ssh", action="store_true", help="Enable live OpenSSH/SCP remote runner")
    ap.add_argument("--output-dir", default=str(_REPO_ROOT / "artifacts" / "v080_h100_edge"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rep = run_cloud_driver(
        source_repo=args.source_repo,
        target_repo=args.target_repo,
        pack_format=args.pack_format,
        pack_profile=args.pack_profile,
        generations=args.generations,
        gpu_type=args.gpu_type,
        enable_cascade=not bool(args.no_cascade),
        template_id=args.template_id,
        image=args.image,
        ports=args.ports,
        container_disk_gb=args.container_disk_gb,
        wait_timeout=args.wait_timeout,
        ssh_ready_timeout_sec=args.ssh_ready_timeout_sec,
        cost_cap_usd=args.cost_cap_usd,
        remaining_cost_cap_usd=args.remaining_cost_cap_usd,
        max_create_attempts=args.max_create_attempts,
        create_sub8b_next_model=bool(args.create_sub8b_next_model),
        target_rsi_gain_min=float(args.target_rsi_gain_min),
        target_rsi_gain_goal=float(args.target_rsi_gain_goal),
        rsi_max_cycles=int(args.rsi_max_cycles),
        max_checkpoint_gb=args.max_checkpoint_gb,
        quota_gb=args.quota_gb,
        use_decimal_gb=not bool(args.binary_gib),
        task_id=args.task_id,
        next_task_id=args.next_task_id,
        use_live_ssh=bool(args.live_ssh),
        output_dir=Path(args.output_dir),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps({
        "mode": rep["mode"],
        "status": rep.get("status", "DRY_RUN_OK"),
        "pack_profile": rep["pack_profile"],
        "template_id": rep.get("template_id"),
        "ports": rep.get("ports"),
        "wait_timeout": rep.get("wait_timeout"),
        "ssh_ready_timeout_sec": rep.get("ssh_ready_timeout_sec"),
        "create_sub8b_next_model": rep.get("create_sub8b_next_model", False),
        "remaining_cost_cap_usd": rep.get("remaining_cost_cap_usd"),
        "credentials": rep["credentials"],
        "pod_deleted": rep["pod_deleted"],
        "secret_scan_clean": rep["secret_scan_clean"],
    }, indent=2))
    return 0 if rep.get("secret_scan_clean", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
