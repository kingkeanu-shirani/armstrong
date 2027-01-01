#!/usr/bin/env python3
"""
Project Armstrong — Guarded RunPod v3.2 Cloud Lifecycle Driver for `scripts/34` & `scripts/35`.

Single responsibility:
  - Provision at most one Secure Cloud 80 GB GPU pod (live stock-tier cascade, hard `<= 1`
    pod guard, `SIGTERM`/`SIGINT`/`finally` teardown verifying `pod list == []`).
  - Upload git bundle, `data/clean_v110` (untracked), and ONLY the single encrypted vault
    partition (`VAULT_V2-A` or `VAULT_V2-B`, NEVER `VAULT_V2-B` for Phase 6A, NEVER both
    partitions unless explicitly needed; missing files stop the run immediately).
  - Never overwrite the pod's CUDA PyTorch build with `+cpu` packages.
  - Execute ALL remote Python via committed `.py` files (`scripts/20 --remote-helper ...`,
    `scripts/34_run_phase6_audit_pod.py`, `scripts/35_phase6b_sub8b_gen0.py`) — zero `python3 -c`.
  - Download all sub-stage transcripts/reports with SHA-256 checksum verification.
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
import tarfile
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

DEFAULT_SOURCE_REPO = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_TARGET_REPO = "beyblado5/armstrong-qwen3.6-sub8b"
DEFAULT_GPU_TYPE = "NVIDIA A100 80GB PCIe"
DEFAULT_GPU_CASCADE: Tuple[Tuple[str, float], ...] = (
    ("NVIDIA A100 80GB PCIe", 2.09),
    ("NVIDIA A100-SXM4-80GB", 2.19),
    ("NVIDIA H100 PCIe", 2.89),
    ("NVIDIA H100 80GB HBM3", 4.39),
)
DEFAULT_WAVE17DR_GPU_CASCADE: Tuple[Tuple[str, float], ...] = (
    ("NVIDIA A100 80GB PCIe", 2.09),
    ("NVIDIA A100-SXM4-80GB", 2.19),
    ("NVIDIA H100 PCIe", 2.89),
)
DEFAULT_WAVE17DR_PREMIUM_FALLBACK_CASCADE: Tuple[Tuple[str, float], ...] = (
    ("NVIDIA H100 80GB HBM3", 4.39),
    ("NVIDIA H200", 5.29),
)
DEFAULT_WAVE17DR_MAX_USD_HR = 2.95
DEFAULT_WAVE17DR_PINNED_FLA_VERSION = "0.6.2"
DEFAULT_WAVE17DR_COST_CAP_USD = 12.00
DEFAULT_WAVE17DR_WATCHDOG_CAP_USD = 11.00
DEFAULT_WAVE17DR_ALLOWED_DC_PREFIXES: Tuple[str, ...] = ("US-", "CA-")
DEFAULT_WAVE17DR_STAGE02_SUBSTAGES: Tuple[Tuple[str, str, int], ...] = (
    ("02a_armstrong_v120b", "armstrong_v120b_k1", 8),
    ("02b_armstrong_v130_k1", "armstrong_v130_k1", 8),
    ("02c_armstrong_v130_k4", "armstrong_v130_preact_k4", 8),
    ("02d_qwen_baselines_4b_9b_35b", "qwen35_4b_nf4,qwen35_9b_nf4,qwen36_35b_a3b", 8),
)
DEFAULT_PREFERRED_DCS: Tuple[str, ...] = ("US-MD-1", "US-NE-1", "US-EAST-1", "US-KS-2", "US-MO-1", "US-WA-1", "US-GA-2", "CA-MTL-1", "CA-MTL-2", "CA-MTL-3")
DEFAULT_RUNPOD_TEMPLATE_ID = ""
DEFAULT_RUNPOD_IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
DEFAULT_RUNPOD_API_BASE = "https://api.runpod.io"
DEFAULT_RUNPOD_PORTS = "22/tcp"
DEFAULT_WAIT_TIMEOUT = "10m"
DEFAULT_SSH_READY_TIMEOUT_SEC = 480
DEFAULT_RUNTIME_COST_CAP_USD = 15.00
DEFAULT_REMAINING_COST_CAP_USD = 15.00
DEFAULT_MAX_CREATE_ATTEMPTS = 2
DEFAULT_MAX_LOW_STOCK_ATTEMPTS = 1
DEFAULT_MIN_CONTAINER_DISK_GB = 140
DEFAULT_MAX_CHECKPOINT_GB = 5.50
DEFAULT_MAX_CHECKPOINT_GB_DECIMAL = 5.50
DEFAULT_SEALED_VAULT_V2_DIR = Path.home() / ".local/share/armstrong_sealed_vault_v2"
DEFAULT_VAULT_V2_KEY_FILE = Path.home() / ".local/share/armstrong_reviews/.vault_v2_key"
DEFAULT_VAULT_V2_SALTED_MANIFEST = _REPO_ROOT / "artifacts/provenance/vault_v2_salted_manifest.json"
DEFAULT_CLEAN_DATA_DIR = _REPO_ROOT / "data/clean_v110"
DEFAULT_HF_PRIVATE_QUOTA_GB = 100.0
DEFAULT_NVME_CACHE_DIR = "/tmp/hf_nvme"
DEFAULT_NVME_GB = 150
DEFAULT_MIN_THROUGHPUT_MB_S = 45.0
DEFAULT_MAX_REPORT_BYTES = 5 * 1024 * 1024
DEFAULT_TASK_ID = "TASK-20261227-PHASE6"
DEFAULT_NEXT_TASK_ID = "TASK-20261227-NEXT"

VALID_RUNNER_SCRIPTS: Tuple[str, ...] = (
    "scripts/34_run_phase6_audit_pod.py",
    "scripts/35_phase6b_sub8b_gen0.py",
    "scripts/37_run_wave17d_v130_cloud.py",
)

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
    use_decimal_gb: bool = True,
) -> Dict[str, Any]:
    unit = _GB_DEC if use_decimal_gb else _GIB
    total_bytes = sum(int(p.stat().st_size) for p in checkpoint_dir.rglob("*") if p.is_file())
    total_gb = total_bytes / unit
    return {
        "checkpoint_dir": str(checkpoint_dir),
        "total_bytes": int(total_bytes),
        "total_gb": round(total_gb, 6),
        "total_gib": round(total_bytes / _GIB, 6),
        "total_gb_decimal": round(total_bytes / _GB_DEC, 6),
        "unit": "decimal_gb" if use_decimal_gb else "binary_gib",
        "max_gb": float(max_gb),
        "passed": bool(total_gb <= float(max_gb)),
    }


def check_hf_private_quota(
    hf_api: Any,
    *,
    owner: str,
    planned_upload_bytes: int,
    quota_gb: float = DEFAULT_HF_PRIVATE_QUOTA_GB,
    use_decimal_gb: bool = True,
) -> Dict[str, Any]:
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
    use_decimal_gb: bool = True,
) -> Dict[str, Any]:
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
    return {
        "repo_id": repo_id,
        "file_count": len(files),
        "safetensors_bytes": int(safetensors_bytes),
        "safetensors_gb": round(safetensors_bytes / unit, 6),
        "total_bytes": int(total_bytes),
        "total_gb": round(total_gb, 6),
        "total_gib": round(total_bytes / _GIB, 6),
        "total_gb_decimal": round(total_bytes / _GB_DEC, 6),
        "unit": "decimal_gb" if use_decimal_gb else "binary_gib",
        "max_gb": float(max_gb),
        "passed": bool(safetensors_bytes > 0 and total_gb <= float(max_gb)),
    }


def filter_report_files_for_sync(files: Sequence[Path], *, max_bytes: int = DEFAULT_MAX_REPORT_BYTES) -> List[Path]:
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
    txt = str(duration_str or "").strip().lower()
    if not txt:
        return 240
    if txt.isdigit():
        return max(1, int(txt))
    matches = re.findall(r"(\d+)\s*([hms])", txt)
    if not matches:
        raise ValueError(f"Unsupported wait-timeout duration string: {duration_str!r}")
    mult = {"h": 3600, "m": 60, "s": 1}
    return max(1, sum(int(val) * mult[unit] for val, unit in matches))


def is_retryable_pod_create_failure(stdout: str, stderr: str = "") -> bool:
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
    pod_name: str = "armstrong-phase6-audit",
) -> List[str]:
    disk_gb = int(container_disk_gb)
    if disk_gb < DEFAULT_MIN_CONTAINER_DISK_GB:
        raise ValueError(f"container_disk_gb={disk_gb} < minimum {DEFAULT_MIN_CONTAINER_DISK_GB} GB.")
    eff_ports = (ports or DEFAULT_RUNPOD_PORTS).strip()
    if "22/tcp" not in {p.strip().lower() for p in eff_ports.split(",") if p.strip()}:
        raise ValueError(f"ports={eff_ports!r} must include '22/tcp'.")
    parse_duration_sec(wait_timeout)

    cmd = ["pod", "create", "--name", pod_name, "--gpu-id", gpu_id, "--gpu-count", "1"]
    eff_tpl = (template_id or "").strip()
    if eff_tpl:
        cmd.extend(["--template-id", eff_tpl])
    else:
        cmd.extend(["--image", (image or DEFAULT_RUNPOD_IMAGE).strip()])
    cmd.extend([
        "--container-disk-in-gb", str(disk_gb),
        "--volume-in-gb", "0",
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


def build_graphql_pod_terminate_payload(
    pod_id: str,
    *,
    api_base: str = DEFAULT_RUNPOD_API_BASE,
) -> Dict[str, Any]:
    """Builds RunPod GraphQL `podTerminate` watchdog payload using resolvable `api.runpod.io` (never `rest.runpod.io`)."""
    pid = str(pod_id or "").strip()
    if not pid:
        raise ValueError("pod_id must be non-empty.")
    base = str(api_base or DEFAULT_RUNPOD_API_BASE).strip().rstrip("/")
    if "rest.runpod.io" in base.lower():
        raise ValueError("rest.runpod.io fails DNS resolution in WSL2; use https://api.runpod.io.")
    endpoint = base if base.endswith("/graphql") else f"{base}/graphql"
    return {
        "endpoint": endpoint,
        "query": 'mutation Terminate($podId: String!) { podTerminate(input: { podId: $podId }) }',
        "variables": {"podId": pid},
    }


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
    short_reason = re.sub(r"\s+", " ", (reason or "cloud_failure").strip())[:160]
    return {
        "task_id": task_id,
        "task_status": f"FAILED_CLOUD_HALT ({short_reason}, pod_deleted=true, {ts})",
        "promote_next_task": False,
        "next_task_id": next_task_id,
        "next_task_status": None,
        "local_fallback_mode": False,
        "halt_unsafe_active_pod": False,
    }


def build_explicit_queue_drain_plan(
    *,
    waves: Sequence[Tuple[str, float, str]] = (
        ("TASK-20261229-17A", 0.00, "local_cpu"),
        ("TASK-20261229-17B", 18.00, "cloud_80gb"),
        ("TASK-20261229-17C", 0.00, "local_cpu"),
        ("TASK-20261229-17D", 16.00, "cloud_80gb"),
    ),
    cumulative_cap_usd: float = 34.00,
    pause_after_final: bool = True,
) -> Dict[str, Any]:
    """Builds zero-idle sequential handoff plan (`17A->17B->17C->17D`, auto-pause after final wave)."""
    total_cap = round(sum(float(cap) for _, cap, _ in waves), 4)
    if total_cap > float(cumulative_cap_usd) + 1e-9:
        raise ValueError(f"Cumulative wave caps ${total_cap:.2f} exceed budget ${cumulative_cap_usd:.2f}")
    transitions = [
        {"from_task": waves[i][0], "to_task": waves[i + 1][0], "idle_gap_sec": 0, "requires_reviewer_signoff": True}
        for i in range(len(waves) - 1)
    ]
    return {
        "schema": "armstrong_explicit_queue_drain_v1",
        "drain_explicit_queue": True,
        "waves": [
            {"task_id": tid, "hard_cap_usd": float(cap), "mode": mode, "container_disk_gb": DEFAULT_NVME_GB, "volume_gb": 0}
            for tid, cap, mode in waves
        ],
        "transitions": transitions,
        "cumulative_cap_usd": float(cumulative_cap_usd),
        "total_allocated_cap_usd": total_cap,
        "auto_pause_after_task": waves[-1][0] if (pause_after_final and waves) else None,
        "note": "Reuses scripts/20 queue continuity planner; Plane-1/Plane-2 daemons run continuously via scripts/26 and scripts/27.",
    }


def build_open_book_persistence_policy(
    *,
    s4_fired: bool,
    hf_repo_id: str = "beyblado5/armstrong-qwen3.6-sub8b",
    max_private_hf_bytes_decimal: int = 100_000_000_000,
    min_local_free_bytes_decimal: int = 15_000_000_000,
    local_backup_dir: str = "~/armstrong_recovery/checkpoints/armstrong-qwen3.6-sub8b",
) -> Dict[str, Any]:
    """Policy guaranteeing Open-Book continuity without breaking sealed VAULT_V2-B pre-registration."""
    s4_tag = "S4_FIRED_CLOSED_BOOK_TRIVIA_EXCISED" if s4_fired else "S4_PASSED"
    return {
        "schema": "armstrong_open_book_persistence_policy_v1",
        "s4_fired": bool(s4_fired),
        "s4_tag": s4_tag,
        "vault_v2b_open_allowed": not bool(s4_fired),
        "push_hf_private_allowed": True,
        "hf_repo_id": str(hf_repo_id),
        "hf_overwrite_superseded_files": True,
        "max_private_hf_bytes_decimal": int(max_private_hf_bytes_decimal),
        "local_backup_dir": str(local_backup_dir),
        "min_local_free_bytes_decimal": int(min_local_free_bytes_decimal),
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
    blob = f"{ssh_info_stdout or ''}\n{ssh_info_stderr or ''}".strip()
    low = blob.lower()
    if "no container reported" in low:
        phase, is_transient, action = "initializing_no_container", True, "poll_until_deadline_then_delete_and_try_us_dc"
    elif "port not allocated" in low or "waiting for ssh" in low:
        phase, is_transient, action = "port_not_allocated", True, "verify_template_ports_22_tcp_and_retry_us_dc"
    elif "pulling" in low or "creating" in low:
        phase, is_transient, action = "pulling_image", True, "continue_polling_image_pull"
    elif "initializing" in low or "starting" in low or "pod not ready" in low:
        phase, is_transient, action = "initializing", True, "continue_polling_container_boot"
    elif any(k in low for k in ("unauthorized", "forbidden", "401", "403", "not found", "404")):
        phase, is_transient, action = "auth_or_api_error", False, "halt_and_delete_pod_immediately"
    elif any(k in low for k in ("exited", "terminated", "dead", "pod_error", '"status":"error"', '"runtimestatus":"error"')):
        phase, is_transient, action = "pod_terminal_error", False, "abort_early_delete_and_retry_next_sku"
    elif blob.startswith("{") and ('"ip"' in low or '"host"' in low or '"command"' in low):
        phase, is_transient, action = "ready", False, "connect_ssh"
    else:
        phase, is_transient, action = "unknown", False, "halt_and_inspect_stderr"
    return {
        "phase": phase,
        "is_transient": is_transient,
        "recommended_action": action,
        "elapsed_sec": round(float(elapsed_sec), 3),
        "poll_count": int(poll_count),
        "snippet": blob[:220],
    }


def _dc_matches_prefixes(dc_id: Optional[str], prefixes: Sequence[str]) -> bool:
    dc_up = str(dc_id or "").strip().upper()
    return any(dc_up.startswith(str(p).strip().upper()) for p in prefixes)


def select_gpu_cascade_candidates(
    runpod_cli: Callable[..., Any],
    env: Optional[Mapping[str, str]],
    *,
    gpu_cascade: Sequence[Tuple[str, float]] = DEFAULT_GPU_CASCADE,
    preferred_dcs: Sequence[str] = DEFAULT_PREFERRED_DCS,
    cost_cap_usd: float = DEFAULT_RUNTIME_COST_CAP_USD,
    remaining_cost_cap_usd: float = DEFAULT_REMAINING_COST_CAP_USD,
    max_secure_usd_hr: Optional[float] = None,
    allowed_dc_prefixes: Optional[Sequence[str]] = None,
    min_stock_rank: int = 1,
    sort_by_lowest_price: bool = False,
) -> List[Dict[str, Any]]:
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
    by_id = {str(item.get("gpuId", "")): item for item in catalog if isinstance(item, dict) and item.get("gpuId")}
    pref_rank = {dc: idx for idx, dc in enumerate(preferred_dcs)}
    eff_cap_usd = min(float(cost_cap_usd), float(remaining_cost_cap_usd))
    min_rank = max(1, int(min_stock_rank))
    selected_with_key: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
    for cascade_idx, (gpu_id, fallback_rate) in enumerate(gpu_cascade):
        entry = by_id.get(gpu_id)
        if entry is None or not bool(entry.get("available", False)) or not bool(entry.get("secureCloud", False)):
            continue
        stock = str(entry.get("stockStatus", ""))
        global_rank = _STOCK_RANK.get(stock, 0)
        if global_rank < min_rank:
            continue
        rate = float(entry.get("securePricePerHr") or fallback_rate)
        if max_secure_usd_hr is not None and rate > float(max_secure_usd_hr) + 1e-9:
            continue
        dcs = [
            d for d in (entry.get("dataCenterAvailability") or [])
            if isinstance(d, dict) and _STOCK_RANK.get(str(d.get("stockStatus", "")), 0) >= min_rank
        ]
        if allowed_dc_prefixes is not None:
            dcs = [d for d in dcs if _dc_matches_prefixes(d.get("dataCenterId"), allowed_dc_prefixes)]
            if not dcs:
                continue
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
        if sort_by_lowest_price:
            sort_key: Tuple[Any, ...] = (round(rate, 4), -global_rank, -dc_rank, cascade_idx, dc_pref)
        else:
            sort_key = (-global_rank, is_us_hm, -dc_rank, cascade_idx, dc_pref)
        selected_with_key.append((sort_key, cand_obj))
    selected_with_key.sort(key=lambda pair: pair[0])
    return [obj for _k, obj in selected_with_key]


def parse_ssh_info_payload(payload_text: str) -> Dict[str, Any]:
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


def parse_graphql_pod_ssh_ports(
    payload: Mapping[str, Any],
    *,
    key_path: str = "",
) -> Optional[Dict[str, Any]]:
    """Extracts public SSH host/port from RunPod GraphQL `pod.runtime.ports`."""
    pod = payload.get("data", {}).get("pod") if isinstance(payload.get("data"), Mapping) else payload.get("pod", payload)
    if not isinstance(pod, Mapping):
        return None
    runtime = pod.get("runtime")
    if not isinstance(runtime, Mapping):
        return None
    ports = runtime.get("ports")
    if not isinstance(ports, list):
        return None
    for entry in ports:
        if not isinstance(entry, Mapping):
            continue
        try:
            private_port = int(entry.get("privatePort") or 0)
            public_port = int(entry.get("publicPort") or 0)
        except (TypeError, ValueError):
            continue
        ip = str(entry.get("ip") or "").strip()
        is_public = entry.get("isIpPublic") is True
        port_type = str(entry.get("type") or "tcp").strip().lower()
        if private_port == 22 and is_public and ip and public_port > 0 and port_type in ("", "tcp"):
            try:
                uptime_sec = int(runtime.get("uptimeInSeconds") or 0)
            except (TypeError, ValueError):
                uptime_sec = 0
            return {
                "host": ip,
                "port": public_port,
                "user": "root",
                "key_path": str(key_path or "").strip(),
                "source": "graphql_runtime_ports",
                "uptime_sec": uptime_sec,
            }
    return None


def query_graphql_pod_ssh_info(
    pod_id: str,
    *,
    api_key: str,
    api_base: str = DEFAULT_RUNPOD_API_BASE,
    timeout_sec: float = 15.0,
    key_path: str = "",
    urlopen: Callable[..., Any] = urllib.request.urlopen,
) -> Optional[Dict[str, Any]]:
    """Primary SSH discovery via RunPod GraphQL `pod.runtime.ports` (bypasses `runpodctl ssh info` false negatives)."""
    pid = str(pod_id or "").strip()
    key = str(api_key or "").strip()
    if not pid or not key:
        return None
    base = str(api_base or DEFAULT_RUNPOD_API_BASE).strip().rstrip("/")
    if "rest.runpod.io" in base.lower():
        raise ValueError("rest.runpod.io fails DNS resolution in WSL2; use https://api.runpod.io.")
    endpoint = base if base.endswith("/graphql") else f"{base}/graphql"
    body = json.dumps(
        {
            "query": (
                "query PodRuntime($podId: String!) { "
                "pod(input: { podId: $podId }) { "
                "id desiredStatus runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } } "
                "} }"
            ),
            "variables": {"podId": pid},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "armstrong-cloud-driver/1.2",
        },
        method="POST",
    )
    try:
        with urlopen(req, timeout=float(timeout_sec)) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            return None
        return parse_graphql_pod_ssh_ports(parsed, key_path=key_path)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return None


def resolve_pod_ssh_info(
    pod_id: str,
    *,
    runpod_cli: Callable[..., Any],
    sub_env: Mapping[str, str],
    api_base: str = DEFAULT_RUNPOD_API_BASE,
    ssh_ready_timeout_sec: int = DEFAULT_SSH_READY_TIMEOUT_SEC,
    ssh_poll_interval_sec: float = 5.0,
    graphql_ssh_fetcher: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Resolves live pod SSH endpoint using GraphQL `pod.runtime.ports` first, falling back to `runpodctl ssh info`."""
    eff_fetcher = graphql_ssh_fetcher
    if eff_fetcher is None and runpod_cli is _default_runpod_cli:
        api_key = str(sub_env.get("RUNPOD_API_KEY") or "").strip()
        if api_key:
            eff_fetcher = lambda pid: query_graphql_pod_ssh_info(pid, api_key=api_key, api_base=api_base)

    deadline = time.monotonic() + max(10, int(ssh_ready_timeout_sec))
    last_info_blob = ""
    poll_start = time.monotonic()
    poll_count = 0
    while True:
        poll_count += 1
        if eff_fetcher is not None:
            gql_info = eff_fetcher(pod_id)
            if isinstance(gql_info, Mapping) and str(gql_info.get("host") or "").strip():
                return dict(gql_info)

        info_res = runpod_cli(["ssh", "info", pod_id, "-o", "json"], env=sub_env)
        info_rc = int(getattr(info_res, "returncode", 1))
        info_out = str(getattr(info_res, "stdout", "") or "")
        info_err = str(getattr(info_res, "stderr", "") or "")
        last_info_blob = (info_out + "\n" + info_err).strip()
        diag = diagnose_container_init_readiness(
            info_out, info_err, elapsed_sec=time.monotonic() - poll_start, poll_count=poll_count
        )
        if info_rc == 0:
            try:
                return parse_ssh_info_payload(info_out or "{}")
            except ValueError:
                pass
        should_abort = (
            diag["phase"] in ("auth_or_api_error", "pod_terminal_error")
            or (eff_fetcher is None and not diag["is_transient"])
        )
        if should_abort or time.monotonic() >= deadline:
            raise RuntimeError(
                f"Pod SSH endpoint not ready for {pod_id} (rc={info_rc}, phase={diag['phase']}): {last_info_blob[:240]}"
            )
        time.sleep(max(0.05, float(ssh_poll_interval_sec)))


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
    rate = float(hourly_price_usd)
    if rate <= 0.0:
        raise ValueError(f"hourly_price_usd must be positive, got {hourly_price_usd}")
    remaining = max(0.0, float(hard_deadline_budget_usd) - float(phase6_spend_so_far_usd))
    return round(remaining / rate, 6)


# ---------------------------------------------------------------------------
# Remote Python Helpers (executed as .py file commands, NEVER `python3 -c`!)
# ---------------------------------------------------------------------------


def remote_helper_verify_fla_kernels(*, require_cuda: bool = True) -> Dict[str, Any]:
    """Hard-fails Stage 00 in <60s if `fla` `chunk_gated_delta_rule` or `causal_conv1d` falls back to reference PyTorch."""
    import importlib
    import torch

    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable for FLA kernel verification (torch={torch.__version__})")

    try:
        fla_mod = importlib.import_module("fla")
        gdr_mod = importlib.import_module("fla.ops.gated_delta_rule")
        fla_chunk_gdr = getattr(gdr_mod, "chunk_gated_delta_rule", None)
    except Exception as exc:
        raise RuntimeError(f"flash-linear-attention (`fla`) chunk_gated_delta_rule import failed: {exc}") from exc
    if fla_chunk_gdr is None:
        raise RuntimeError("fla.ops.gated_delta_rule.chunk_gated_delta_rule is None")

    try:
        cc1d_mod = importlib.import_module("causal_conv1d")
        cc1d_fn = getattr(cc1d_mod, "causal_conv1d_fn", None)
    except Exception as exc:
        raise RuntimeError(f"causal-conv1d (`causal_conv1d_fn`) import failed: {exc}") from exc
    if cc1d_fn is None:
        raise RuntimeError("causal_conv1d.causal_conv1d_fn is None")

    # Verify transformers Qwen3.5/3.6 MoE & dense modules bind to fast FLA/causal_conv1d kernels (never PyTorch fallback)
    def _unwrap_is_new_impl(fn: Any) -> Optional[bool]:
        stack: List[Any] = [fn]
        visited: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur is None or id(cur) in visited:
                continue
            visited.add(id(cur))
            code = getattr(cur, "__code__", None)
            closure = getattr(cur, "__closure__", None)
            if code is not None and closure is not None:
                for free_name, cell in zip(code.co_freevars, closure):
                    try:
                        val = cell.cell_contents
                    except ValueError:
                        continue
                    if free_name == "is_new_implementation":
                        return bool(val)
                    if callable(val):
                        stack.append(val)
            for attr in ("__wrapped__", "__func__", "forward"):
                nxt = getattr(cur, attr, None)
                if nxt is not None and nxt is not cur:
                    stack.append(nxt)
        return None

    tf_binding_ok = True
    tf_checked_mods: List[str] = []
    for mod_name in (
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
        "transformers.models.qwen3_5.modeling_qwen3_5",
    ):
        try:
            m = importlib.import_module(mod_name)
        except Exception:
            continue
        bound_gdr = getattr(m, "chunk_gated_delta_rule", None)
        wrapped_gdr = getattr(m, "torch_chunk_gated_delta_rule", None)
        if bound_gdr is not None:
            if "torch_chunk_gated_delta_rule" in getattr(bound_gdr, "__name__", ""):
                raise RuntimeError(
                    f"{mod_name}.chunk_gated_delta_rule bound to reference PyTorch fallback ({bound_gdr.__name__})!"
                )
        elif wrapped_gdr is not None:
            # transformers 5.x wraps FLA via @use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")
            is_new = _unwrap_is_new_impl(wrapped_gdr)
            if is_new is False:
                raise RuntimeError(
                    f"{mod_name}.torch_chunk_gated_delta_rule did NOT resolve FLA backend (is_new_implementation=False)!"
                )
        else:
            raise RuntimeError(
                f"{mod_name} exposes neither chunk_gated_delta_rule nor torch_chunk_gated_delta_rule!"
            )

        bound_cc1d = getattr(m, "causal_conv1d_fn", None)
        if bound_cc1d is None:
            raise RuntimeError(
                f"{mod_name}.causal_conv1d_fn is None — transformers fell back to reference PyTorch!"
            )
        is_new_cc = _unwrap_is_new_impl(bound_cc1d)
        if is_new_cc is False:
            raise RuntimeError(
                f"{mod_name}.causal_conv1d_fn did NOT resolve causal_conv1d backend (is_new_implementation=False)!"
            )
        tf_checked_mods.append(mod_name)

    tf_bound_mod = ",".join(tf_checked_mods) if tf_checked_mods else None
    if not tf_checked_mods:
        tf_binding_ok = False

    cuda_smoke_ok = False
    if require_cuda:
        dev = torch.device("cuda:0")
        q = torch.randn((1, 16, 2, 32), device=dev, dtype=torch.bfloat16)
        k = torch.randn((1, 16, 2, 32), device=dev, dtype=torch.bfloat16)
        v = torch.randn((1, 16, 2, 32), device=dev, dtype=torch.bfloat16)
        g = -torch.rand((1, 16, 2), device=dev, dtype=torch.float32)
        beta = torch.sigmoid(torch.randn((1, 16, 2), device=dev, dtype=torch.float32))
        out, _ = fla_chunk_gdr(q, k, v, g=g, beta=beta)
        if not torch.isfinite(out).all():
            raise RuntimeError("fla chunk_gated_delta_rule CUDA smoke test returned non-finite values")
        x = torch.randn((1, 16, 32), device=dev, dtype=torch.bfloat16)
        w = torch.randn((16, 4), device=dev, dtype=torch.bfloat16)
        b = torch.zeros((16,), device=dev, dtype=torch.bfloat16)
        y = cc1d_fn(x, w, b, activation="silu")
        if not torch.isfinite(y).all():
            raise RuntimeError("causal_conv1d_fn CUDA smoke test returned non-finite values")
        cuda_smoke_ok = True

    fla_ver = str(getattr(fla_mod, "__version__", "unknown"))
    if require_cuda and fla_ver != DEFAULT_WAVE17DR_PINNED_FLA_VERSION:
        raise RuntimeError(
            f"flash-linear-attention version mismatch: expected pinned {DEFAULT_WAVE17DR_PINNED_FLA_VERSION}, got {fla_ver}"
        )
    return {
        "fla_version": fla_ver,
        "causal_conv1d_version": getattr(cc1d_mod, "__version__", "unknown"),
        "transformers_checked_module": tf_bound_mod,
        "transformers_binding_ok": tf_binding_ok,
        "cuda_smoke_ok": cuda_smoke_ok,
        "pytorch_fallback_blocked": True,
    }


def remote_helper_verify_env(*, require_cuda: bool = True, min_throughput_mb_s: float = 0.0, probe_dir: str = "/tmp") -> Dict[str, Any]:
    import torch

    cuda_avail = bool(torch.cuda.is_available())
    torch_ver = str(torch.__version__)
    if "+cpu" in torch_ver and require_cuda:
        raise RuntimeError(f"Pod PyTorch was overwritten with CPU build: {torch_ver}")
    if require_cuda and not cuda_avail:
        raise RuntimeError(f"CUDA unavailable on pod (torch={torch_ver})")
    mb_s = 0.0
    if float(min_throughput_mb_s) > 0.0:
        probe_path = Path(probe_dir) / ".armstrong_bw_probe"
        chunk = os.urandom(8 * 1024 * 1024)
        t0 = time.perf_counter()
        with probe_path.open("wb") as fh:
            for _ in range(8):
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        dt = max(time.perf_counter() - t0, 1e-6)
        probe_path.unlink(missing_ok=True)
        mb_s = 64.0 / dt
        if mb_s < float(min_throughput_mb_s):
            raise RuntimeError(f"NVMe throughput too low: {mb_s:.2f} MB/s < {min_throughput_mb_s} MB/s")
    return {"torch_version": torch_ver, "cuda_available": cuda_avail, "disk_mb_s": round(mb_s, 2)}


def remote_helper_verify_vault_partition(
    *,
    vault_dir: Path,
    manifest_path: Path,
    partition: str,
) -> Dict[str, Any]:
    """Verifies ONLY the single required encrypted vault partition against the salted manifest."""
    part = str(partition).strip().upper()
    if part == "NONE":
        return {"partition": "NONE", "verified": True}
    if part not in ("A", "B"):
        raise ValueError(f"Invalid vault partition {partition!r}; expected 'A', 'B', or 'NONE'.")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing vault salted manifest: {manifest_path}")
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    salt_bytes = str(spec.get("salt", "")).encode("utf-8")
    parts = spec.get("partitions", {})
    matched_key = next((k for k in parts if k.upper() == part or k.upper().endswith(f"-{part}")), None)
    if matched_key is None:
        raise KeyError(f"Partition {part!r} not found in {manifest_path}")
    entry = parts[matched_key]
    enc_path = Path(vault_dir) / str(entry["filename"])
    if not enc_path.is_file():
        raise FileNotFoundError(f"Missing required encrypted vault partition file: {enc_path}")
    got = hashlib.sha256(salt_bytes + enc_path.read_bytes()).hexdigest()
    expected = str(entry["salted_sha256"]).strip().lower()
    if got != expected:
        raise RuntimeError(f"Vault partition {matched_key} SHA-256 mismatch: {got} != {expected}")
    # Ensure VAULT_V2-B is never accidentally present when only partition A was requested
    if part == "A" and (Path(vault_dir) / "vault_v2_b.enc").exists():
        raise RuntimeError("Sealed VAULT_V2-B must NOT be uploaded for partition A runs!")
    return {"partition": matched_key, "filename": entry["filename"], "bytes": enc_path.stat().st_size, "sha256_ok": True}


def remote_helper_write_substage_manifest(substage_dir: Path) -> Dict[str, Any]:
    """Writes SHA-256 manifest of all non-weight outputs in `substage_dir`."""
    d = Path(substage_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"Sub-stage directory not found: {d}")
    skip_names = {"substage.pid", "substage.done", "substage.rc", "run_substage.sh", "substage_sha256_manifest.json"}
    files: List[Dict[str, Any]] = []
    for p in sorted(d.rglob("*")):
        if not p.is_file() or p.name in skip_names or p.suffix.lower() in {".safetensors", ".pt", ".bin"}:
            continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        files.append({"filename": p.relative_to(d).as_posix(), "bytes": p.stat().st_size, "sha256": h.hexdigest()})
    payload = {"substage": d.name, "files": files}
    atomic_write_json(d / "substage_sha256_manifest.json", payload)
    return payload


def resolve_local_staging_inputs(
    *,
    vault_partition: str = "A",
    clean_data_dir: Path = DEFAULT_CLEAN_DATA_DIR,
    vault_dir: Path = DEFAULT_SEALED_VAULT_V2_DIR,
    vault_key_file: Path = DEFAULT_VAULT_V2_KEY_FILE,
    vault_manifest_path: Path = DEFAULT_VAULT_V2_SALTED_MANIFEST,
    allow_vault_v2b_upload: bool = False,
) -> Dict[str, Any]:
    """Validates ALL required local inputs before any upload/pod creation; fails immediately if any is missing."""
    part = str(vault_partition).strip().upper()
    if part not in ("A", "B", "NONE"):
        raise ValueError(f"Invalid vault_partition {vault_partition!r}; expected 'A', 'B', or 'NONE'.")
    if part == "B" and not allow_vault_v2b_upload:
        raise PermissionError("Refusing to upload VAULT_V2-B without explicit allow_vault_v2b_upload=True.")

    data_dir = Path(clean_data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Required untracked clean dataset directory missing: {data_dir}")
    data_files = sorted(p for p in data_dir.rglob("*.jsonl") if p.is_file())
    if not data_files:
        raise FileNotFoundError(f"No .jsonl splits found under required clean dataset dir: {data_dir}")

    staged: Dict[str, Any] = {
        "clean_data_dir": data_dir,
        "clean_data_files": data_files,
        "vault_partition": part,
        "vault_enc_path": None,
        "vault_key_path": None,
        "vault_manifest_path": None,
    }
    if part != "NONE":
        mf = Path(vault_manifest_path)
        if not mf.is_file():
            raise FileNotFoundError(f"Missing vault salted manifest: {mf}")
        spec = json.loads(mf.read_text(encoding="utf-8"))
        parts = spec.get("partitions", {})
        matched_key = next((k for k in parts if k.upper() == part or k.upper().endswith(f"-{part}")), None)
        if matched_key is None:
            raise FileNotFoundError(f"Partition {part!r} not listed in vault manifest {mf}")
        enc_path = Path(vault_dir) / str(parts[matched_key]["filename"])
        if not enc_path.is_file():
            raise FileNotFoundError(f"Missing required encrypted vault partition: {enc_path}")
        k_path = Path(vault_key_file)
        if not k_path.is_file():
            raise FileNotFoundError(f"Missing required vault key file: {k_path}")
        staged["vault_enc_path"] = enc_path
        staged["vault_key_path"] = k_path
        staged["vault_manifest_path"] = mf
    return staged


def download_substage_transcripts_verified(
    *,
    ssh_info: Mapping[str, Any],
    remote_substage_dir: str,
    local_substage_dir: Path,
    max_retries: int = 3,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> Dict[str, Any]:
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
    remote_repo_dir: str = "/workspace/armstrong",
    remote_python: str = "python3",
    remote_work_root: str = "/workspace/armstrong_v111_out",
    local_output_root: Path = _REPO_ROOT / "artifacts/audit_overhaul_v110/phase6_downloads",
    poll_interval_sec: float = 15.0,
    max_wait_sec: int = 3600,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> Dict[str, Any]:
    """Launch or resume a detached sub-stage on the pod (zero `python3 -c`), poll until done, and download SHA-256-verified outputs."""
    rdir = f"{remote_work_root.rstrip('/')}/{substage_name}"
    pid_file = f"{rdir}/substage.pid"
    done_file = f"{rdir}/substage.done"
    rc_file = f"{rdir}/substage.rc"
    log_file = f"{rdir}/substage.log"

    manifest_cmd = (
        f"{shlex.quote(remote_python)} {shlex.quote(remote_repo_dir + '/scripts/20_runpod_v080_edge_cloud_driver.py')} "
        f"--remote-helper write_substage_manifest --helper-substage-dir {shlex.quote(rdir)}"
    )

    wrapper_cmd = (
        f"rc=0; bash {shlex.quote(rdir + '/run_substage.sh')} > {shlex.quote(log_file)} 2>&1 || rc=$?; "
        f"{manifest_cmd} >/dev/null 2>&1 || true; "
        f"echo \"$rc\" > {shlex.quote(rc_file)}; touch {shlex.quote(done_file)}"
    )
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
            "ARMSTRONG_SUBSTAGE_EOF",
            f"chmod +x {shlex.quote(rdir + '/run_substage.sh')}",
            f"nohup bash -c {shlex.quote(wrapper_cmd)} >/dev/null 2>&1 < /dev/null &",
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
    runner_script: str = "scripts/34_run_phase6_audit_pod.py",
    substage: str = "preflight",
    extra_substage_args: Sequence[str] = (),
    vault_partition: str = "A",
    remote_python: str = "python3",
    remote_repo_dir: str = "/workspace/armstrong",
    remote_output_dir: str = "/workspace/armstrong_v111_out/substage",
    remote_vault_dir: str = "/root/.local/share/armstrong_sealed_vault_v2",
    remote_vault_key_file: str = "/root/.config/armstrong/vault_v2_key",
    remote_vault_manifest: str = "artifacts/provenance/vault_v2_salted_manifest.json",
    remote_token_file: str = "/root/.config/armstrong/hf_token",
    nvme_cache_dir: str = DEFAULT_NVME_CACHE_DIR,
    min_throughput_mb_s: float = DEFAULT_MIN_THROUGHPUT_MB_S,
    require_cuda: bool = True,
) -> str:
    """Constructs the unattended remote shell script executing ONLY `scripts/34` or `scripts/35`
    and file-based helpers in `scripts/20`. Contains ZERO `python3 -c` strings, ZERO `scripts/18`
    references, and NEVER overwrites the pod's CUDA PyTorch with `+cpu` packages.
    """
    if runner_script not in VALID_RUNNER_SCRIPTS:
        raise ValueError(f"runner_script must be one of {VALID_RUNNER_SCRIPTS}; got {runner_script!r}")
    part = str(vault_partition).strip().upper()
    if part not in ("A", "B", "NONE"):
        raise ValueError(f"Invalid vault_partition {vault_partition!r}; expected 'A', 'B', or 'NONE'.")

    py = shlex.quote(remote_python)
    cuda_flag = "" if require_cuda else "--helper-allow-cpu"
    extra_str = " ".join(shlex.quote(str(a)) for a in extra_substage_args)
    runner_cmd_parts = [
        py,
        "-u",
        shlex.quote(runner_script),
        "--substage",
        shlex.quote(substage),
        "--output-dir",
        shlex.quote(remote_output_dir),
    ]
    if runner_script == "scripts/34_run_phase6_audit_pod.py":
        runner_cmd_parts.extend([
            "--vault-dir", shlex.quote(remote_vault_dir),
            "--vault-key-file", shlex.quote(remote_vault_key_file),
            "--vault-partition", shlex.quote(part),
            "--vault-manifest", shlex.quote(remote_vault_manifest),
        ])
    elif runner_script == "scripts/35_phase6b_sub8b_gen0.py":
        runner_cmd_parts.extend([
            "--vault-dir", shlex.quote(remote_vault_dir),
            "--vault-key-file", shlex.quote(remote_vault_key_file),
        ])
    if extra_str:
        runner_cmd_parts.append(extra_str)

    return "\n".join(
        [
            "set -euo pipefail",
            f"trap 'rm -f {shlex.quote(remote_token_file)} {shlex.quote(remote_vault_key_file)}' EXIT INT TERM",
            f"if [ -f {shlex.quote(remote_token_file)} ]; then export HF_TOKEN=\"$(cat {shlex.quote(remote_token_file)})\"; fi",
            f"export HF_HOME={shlex.quote(nvme_cache_dir)}",
            "export HF_XET_HIGH_PERFORMANCE=1",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            f"mkdir -p {shlex.quote(nvme_cache_dir)} {shlex.quote(remote_output_dir)}",
            f"cd {shlex.quote(remote_repo_dir)}",
            "export PYTHONPATH=\"${PWD}/src:${PYTHONPATH:-}\"",
            # File-based remote helpers (ZERO `python3 -c`, NEVER replaces CUDA torch with +cpu lockfile!)
            f"{py} scripts/20_runpod_v080_edge_cloud_driver.py --remote-helper verify_env {cuda_flag} "
            f"--helper-min-mb-s {float(min_throughput_mb_s)} --helper-probe-dir {shlex.quote(nvme_cache_dir)}",
            f"{py} scripts/20_runpod_v080_edge_cloud_driver.py --remote-helper verify_vault "
            f"--helper-vault-dir {shlex.quote(remote_vault_dir)} "
            f"--helper-vault-manifest {shlex.quote(remote_vault_manifest)} "
            f"--helper-vault-partition {shlex.quote(part)}",
            " ".join(runner_cmd_parts),
            f"{py} scripts/20_runpod_v080_edge_cloud_driver.py --remote-helper write_substage_manifest "
            f"--helper-substage-dir {shlex.quote(remote_output_dir)}",
        ]
    )


def build_live_ssh_remote_runner(
    *,
    runpod_cli: Callable[..., Any],
    sub_env: Mapping[str, str],
    hf_token: str,
    local_output_dir: Path,
    max_runtime_sec: int,
    vault_partition: str = "A",
    clean_data_dir: Path = DEFAULT_CLEAN_DATA_DIR,
    vault_dir: Path = DEFAULT_SEALED_VAULT_V2_DIR,
    vault_key_file: Path = DEFAULT_VAULT_V2_KEY_FILE,
    vault_manifest_path: Path = DEFAULT_VAULT_V2_SALTED_MANIFEST,
    allow_vault_v2b_upload: bool = False,
    remote_repo_dir: str = "/workspace/armstrong",
    remote_output_dir: str = "/workspace/armstrong_v111_out/substage",
    remote_vault_dir: str = "/root/.local/share/armstrong_sealed_vault_v2",
    remote_token_file: str = "/root/.config/armstrong/hf_token",
    remote_vault_key_file: str = "/root/.config/armstrong/vault_v2_key",
    ssh_ready_timeout_sec: int = DEFAULT_SSH_READY_TIMEOUT_SEC,
    ssh_poll_interval_sec: float = 5.0,
    api_base: str = DEFAULT_RUNPOD_API_BASE,
    graphql_ssh_fetcher: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    subprocess_run: Callable[..., Any] = subprocess.run,
    repo_root: Path = _REPO_ROOT,
) -> Callable[[str, str], Dict[str, Any]]:
    """Constructs the live OpenSSH/SCP remote runner that:
      1. Validates all required local inputs (`data/clean_v110`, single vault partition, key, manifest) — fails if missing.
      2. Uploads git bundle, `data/clean_v110` archive, and ONLY the single required encrypted vault partition.
      3. Pipes `HF_TOKEN` and vault key strictly via SSH stdin into `chmod 0600` files (shredded on exit).
      4. Executes the remote script and downloads SHA-256-verified sub-stage outputs via `download_substage_transcripts_verified`.
    """
    staged = resolve_local_staging_inputs(
        vault_partition=vault_partition,
        clean_data_dir=clean_data_dir,
        vault_dir=vault_dir,
        vault_key_file=vault_key_file,
        vault_manifest_path=vault_manifest_path,
        allow_vault_v2b_upload=allow_vault_v2b_upload,
    )

    def _run(pod_id: str, remote_script: str) -> Dict[str, Any]:
        ssh_info = resolve_pod_ssh_info(
            pod_id,
            runpod_cli=runpod_cli,
            sub_env=sub_env,
            api_base=api_base,
            ssh_ready_timeout_sec=ssh_ready_timeout_sec,
            ssh_poll_interval_sec=ssh_poll_interval_sec,
            graphql_ssh_fetcher=graphql_ssh_fetcher,
        )
        remote_target = f"{ssh_info['user']}@{ssh_info['host']}"

        with tempfile.TemporaryDirectory(prefix="armstrong_stage_") as td:
            td_p = Path(td)
            bundle_path = td_p / "armstrong.bundle"
            b_res = subprocess_run(
                ["git", "-C", str(repo_root), "bundle", "create", str(bundle_path), "HEAD"],
                capture_output=True, text=True, check=False, timeout=120,
            )
            if int(getattr(b_res, "returncode", 1)) != 0:
                raise RuntimeError(f"git bundle create failed: {str(getattr(b_res, 'stderr', ''))[:200]}")

            data_tar = td_p / "clean_v110.tar.gz"
            with tarfile.open(data_tar, "w:gz") as tf:
                for df in staged["clean_data_files"]:
                    tf.add(df, arcname=df.relative_to(staged["clean_data_dir"]).as_posix())

            # 1. Prepare remote dirs + upload git bundle + clean_v110 archive
            r_tok_dir = str(Path(remote_token_file).parent)
            prep_cmd = build_ssh_command(
                ssh_info,
                f"mkdir -p {shlex.quote(str(Path(remote_repo_dir).parent))} {shlex.quote(r_tok_dir)} "
                f"{shlex.quote(remote_vault_dir)} {shlex.quote(remote_output_dir)}",
            )
            p_res = subprocess_run(prep_cmd, capture_output=True, text=True, check=False, timeout=90)
            if int(getattr(p_res, "returncode", 1)) != 0:
                raise RuntimeError(f"Remote mkdir failed: {str(getattr(p_res, 'stderr', ''))[:200]}")

            remote_bundle = f"{str(Path(remote_output_dir).parent)}/armstrong.bundle"
            remote_data_tar = f"{str(Path(remote_output_dir).parent)}/clean_v110.tar.gz"
            for local_f, rem_f in ((bundle_path, remote_bundle), (data_tar, remote_data_tar)):
                u_res = subprocess_run(
                    build_scp_command(ssh_info, str(local_f), f"{remote_target}:{rem_f}"),
                    capture_output=True, text=True, check=False, timeout=300,
                )
                if int(getattr(u_res, "returncode", 1)) != 0:
                    raise RuntimeError(f"scp upload failed for {local_f.name}: {str(getattr(u_res, 'stderr', ''))[:200]}")

            # Upload ONLY the single required encrypted vault partition (never VAULT_V2-B unless explicitly permitted!)
            uploaded_vault_file: Optional[str] = None
            if staged["vault_enc_path"] is not None:
                enc_local: Path = staged["vault_enc_path"]
                rem_enc = f"{remote_vault_dir.rstrip('/')}/{enc_local.name}"
                v_res = subprocess_run(
                    build_scp_command(ssh_info, str(enc_local), f"{remote_target}:{rem_enc}"),
                    capture_output=True, text=True, check=False, timeout=300,
                )
                if int(getattr(v_res, "returncode", 1)) != 0:
                    raise RuntimeError(f"scp vault partition upload failed: {str(getattr(v_res, 'stderr', ''))[:200]}")
                uploaded_vault_file = enc_local.name

        # 2. Unpack repo + clean_v110 + pipe HF_TOKEN and vault key over SSH stdin into chmod 0600 files
        boot_cmd = (
            f"umask 077 && cat > {shlex.quote(remote_token_file)} && chmod 600 {shlex.quote(remote_token_file)} && "
            f"rm -rf {shlex.quote(remote_repo_dir)} && git clone {shlex.quote(remote_bundle)} {shlex.quote(remote_repo_dir)} && "
            f"mkdir -p {shlex.quote(remote_repo_dir + '/data/clean_v110')} && "
            f"tar -xzf {shlex.quote(remote_data_tar)} -C {shlex.quote(remote_repo_dir + '/data/clean_v110')} && "
            f"rm -f {shlex.quote(remote_bundle)} {shlex.quote(remote_data_tar)}"
        )
        t_res = subprocess_run(
            build_ssh_command(ssh_info, boot_cmd),
            input=f"{hf_token.strip()}\n",
            capture_output=True, text=True, check=False, timeout=180,
        )
        if int(getattr(t_res, "returncode", 1)) != 0:
            raise RuntimeError(f"Remote repo/data bootstrap failed: {str(getattr(t_res, 'stderr', ''))[:200]}")

        if staged["vault_key_path"] is not None:
            vk_txt = Path(staged["vault_key_path"]).read_text(encoding="utf-8").strip()
            vk_cmd = f"umask 077 && cat > {shlex.quote(remote_vault_key_file)} && chmod 600 {shlex.quote(remote_vault_key_file)}"
            vk_res = subprocess_run(
                build_ssh_command(ssh_info, vk_cmd),
                input=f"{vk_txt}\n",
                capture_output=True, text=True, check=False, timeout=60,
            )
            if int(getattr(vk_res, "returncode", 1)) != 0:
                raise RuntimeError("Remote vault key upload failed (stderr redacted).")

        # 3. Execute remote script + download SHA-256-verified outputs
        try:
            exec_res = subprocess_run(
                build_ssh_command(ssh_info, f"bash -c {shlex.quote(remote_script)}"),
                capture_output=True, text=True, check=False, timeout=int(max_runtime_sec),
            )
        finally:
            subprocess_run(
                build_ssh_command(ssh_info, f"rm -f {shlex.quote(remote_token_file)} {shlex.quote(remote_vault_key_file)}"),
                capture_output=True, text=True, check=False, timeout=30,
            )

        out_txt = str(getattr(exec_res, "stdout", "") or "")
        err_txt = str(getattr(exec_res, "stderr", "") or "")
        if int(getattr(exec_res, "returncode", 1)) != 0:
            raise RuntimeError(f"Remote execution failed (rc={exec_res.returncode}): {(err_txt + chr(10) + out_txt)[-600:]}")

        dl = download_substage_transcripts_verified(
            ssh_info=ssh_info,
            remote_substage_dir=remote_output_dir,
            local_substage_dir=Path(local_output_dir) / "downloaded_substage",
            max_retries=3,
            subprocess_run=subprocess_run,
        )
        return {
            "pod_id": pod_id,
            "ssh_host": ssh_info["host"],
            "ssh_port": ssh_info["port"],
            "uploaded_vault_partition": staged["vault_partition"],
            "uploaded_vault_file": uploaded_vault_file,
            "download": dl,
        }

    return _run


def run_cloud_driver(
    *,
    runner_script: str = "scripts/34_run_phase6_audit_pod.py",
    substage: str = "preflight",
    extra_substage_args: Sequence[str] = (),
    vault_partition: str = "A",
    allow_vault_v2b_upload: bool = False,
    clean_data_dir: Path = DEFAULT_CLEAN_DATA_DIR,
    vault_dir: Path = DEFAULT_SEALED_VAULT_V2_DIR,
    vault_key_file: Path = DEFAULT_VAULT_V2_KEY_FILE,
    vault_manifest_path: Path = DEFAULT_VAULT_V2_SALTED_MANIFEST,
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
    max_low_stock_attempts: int = DEFAULT_MAX_LOW_STOCK_ATTEMPTS,
    api_base: str = DEFAULT_RUNPOD_API_BASE,
    task_id: str = DEFAULT_TASK_ID,
    next_task_id: str = DEFAULT_NEXT_TASK_ID,
    output_dir: Path = _REPO_ROOT / "artifacts/phase6_cloud_driver",
    dry_run: bool = False,
    runpod_cli: Optional[Callable[..., Any]] = None,
    remote_runner: Optional[Callable[[str, str], Dict[str, Any]]] = None,
    use_live_ssh: bool = False,
    env: Optional[Mapping[str, str]] = None,
    home_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    creds = resolve_cloud_credentials(env=env, home_dir=home_dir, include_secret_values=True)
    secrets_to_scrub = [creds.get("_runpod_api_key", ""), creds.get("_hf_token", "")]
    public_creds = {k: v for k, v in creds.items() if not k.startswith("_")}
    eff_remaining_cap = min(float(cost_cap_usd), float(remaining_cost_cap_usd))
    eff_max_attempts = max(1, int(max_create_attempts))
    eff_max_low_attempts = max(0, int(max_low_stock_attempts))
    if "rest.runpod.io" in str(api_base or "").lower():
        raise ValueError("rest.runpod.io fails DNS resolution in WSL2; use https://api.runpod.io.")
    eff_api_base = str(api_base or DEFAULT_RUNPOD_API_BASE).strip().rstrip("/")

    eff_cascade: List[Tuple[str, float]] = list(gpu_cascade) if gpu_cascade is not None else list(DEFAULT_GPU_CASCADE)
    if gpu_type and all(g != gpu_type for g, _r in eff_cascade):
        eff_cascade.insert(0, (gpu_type, 4.39))
    elif gpu_type and enable_cascade:
        eff_cascade = [x for x in eff_cascade if x[0] == gpu_type] + [x for x in eff_cascade if x[0] != gpu_type]
    elif gpu_type and not enable_cascade:
        eff_cascade = [(gpu_type, dict(DEFAULT_GPU_CASCADE).get(gpu_type, 4.39))]

    preview_cmd = build_pod_create_cmd(
        gpu_id=eff_cascade[0][0],
        template_id=template_id,
        image=image,
        ports=ports,
        container_disk_gb=container_disk_gb,
        wait_timeout=wait_timeout,
    )
    remote_script = build_remote_execution_script(
        runner_script=runner_script,
        substage=substage,
        extra_substage_args=extra_substage_args,
        vault_partition=vault_partition,
    )

    if dry_run:
        report: Dict[str, Any] = {
            "schema": "armstrong_v111_cloud_driver_v5",
            "timestamp_utc": utc_now_iso(),
            "mode": "dry_run",
            "runner_script": runner_script,
            "substage": substage,
            "vault_partition": str(vault_partition).upper(),
            "gpu_type": gpu_type,
            "gpu_cascade": [{"gpu_id": g, "secure_usd_hr": r} for g, r in eff_cascade],
            "template_id": (template_id or "").strip() or None,
            "image": (image or DEFAULT_RUNPOD_IMAGE).strip(),
            "api_base": eff_api_base,
            "ports": ports,
            "container_disk_gb": int(container_disk_gb),
            "wait_timeout": wait_timeout,
            "ssh_ready_timeout_sec": int(ssh_ready_timeout_sec),
            "cost_cap_usd": float(cost_cap_usd),
            "remaining_cost_cap_usd": round(eff_remaining_cap, 4),
            "max_create_attempts": eff_max_attempts,
            "max_low_stock_attempts": eff_max_low_attempts,
            "pod_create_cmd_preview": preview_cmd,
            "credentials": public_creds,
            "pods_provisioned": 0,
            "pod_deleted": True,
            "cloud_spend_usd": 0.0,
            "remote_command_preview": remote_script,
        }
        findings = scan_text_for_secrets(json.dumps(report), extra_secrets=secrets_to_scrub)
        report["secret_scan_clean"] = len(findings) == 0
        report["secret_scan_findings"] = findings
        atomic_write_json(output_dir / "cloud_driver_report.json", report)
        return report

    if not creds["both_configured"]:
        raise RuntimeError(
            f"Missing cloud credentials (runpod_configured={creds['runpod_configured']}, "
            f"hf_configured={creds['hf_configured']}). Run: bash scripts/configure_local_cloud_auth.sh"
        )

    # Validate local staging inputs BEFORE provisioning any pod!
    resolve_local_staging_inputs(
        vault_partition=vault_partition,
        clean_data_dir=clean_data_dir,
        vault_dir=vault_dir,
        vault_key_file=vault_key_file,
        vault_manifest_path=vault_manifest_path,
        allow_vault_v2b_upload=allow_vault_v2b_upload,
    )

    rp = _default_runpod_cli if runpod_cli is None else runpod_cli
    sub_env = dict(os.environ if env is None else env)
    sub_env["RUNPOD_API_KEY"] = creds["_runpod_api_key"]
    sub_env["HF_TOKEN"] = creds["_hf_token"]

    existing_pods = _list_all_pods(rp, sub_env)
    if existing_pods:
        raise RuntimeError(f"Hard <=1 pod guard blocked provisioning: {len(existing_pods)} existing pod(s) active.")

    candidates = select_gpu_cascade_candidates(
        rp, sub_env, gpu_cascade=eff_cascade, cost_cap_usd=cost_cap_usd, remaining_cost_cap_usd=eff_remaining_cap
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
        attempts_cnt = 0
        low_stock_attempts = 0
        for cand in candidates:
            gpu_id = str(cand["gpu_id"])
            if gpu_id in attempted_gpus or attempts_cnt >= eff_max_attempts:
                continue
            cand_stock = str(cand.get("stock_status", "unknown"))
            cand_dc_stock = str(cand.get("dc_stock_status", "unknown"))
            is_low_stock = (cand_stock == "Low") or (
                not _is_us_datacenter(cand.get("preferred_dc")) and cand_dc_stock == "Low"
            )
            if is_low_stock and low_stock_attempts >= eff_max_low_attempts:
                last_create_err = (
                    f"Low-stock pod creation cap reached ({low_stock_attempts}/{eff_max_low_attempts}); "
                    "failing fast instead of cascading across Low-stock DCs."
                )
                break
            remaining_budget = max(0.0, eff_remaining_cap - est_stalled_spend_usd)
            rate = float(cand.get("secure_usd_hr") or 4.39)
            if remaining_budget < 0.25:
                last_create_err = f"Remaining budget exhausted (${remaining_budget:.4f} < $0.25)."
                break
            cand_eff = dict(cand)
            cand_eff["remaining_cost_cap_usd"] = round(remaining_budget, 4)
            cand_eff["max_runtime_sec"] = max(60, int(math.floor((remaining_budget / max(rate, 0.01)) * 3600.0)))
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
            attempts_cnt += 1
            if is_low_stock:
                low_stock_attempts += 1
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
                "attempt_index": attempts_cnt,
                "gpu_id": gpu_id,
                "stock_status": cand_stock,
                "is_low_stock": is_low_stock,
                "rc": rc,
                "pod_id": extracted_id or None,
                "attempt_elapsed_sec": round(attempt_elapsed, 3),
                "deleted": False,
            }
            if rc != 0:
                last_create_err = c_err[:240] or c_out[:240]
                if extracted_id:
                    pod_id = extracted_id
                    selected_candidate = cand_eff
                    del_ok, rem_after = _delete_specific_pod(extracted_id)
                    remaining_pods = rem_after
                    attempt_rec["deleted"] = del_ok
                    create_attempts.append(attempt_rec)
                    est_stalled_spend_usd += (min(max(attempt_elapsed, 0.0), float(wait_timeout_sec)) * rate) / 3600.0
                    if not del_ok:
                        pod_deleted = False
                        raise RuntimeError(f"Stalled pod {extracted_id} deletion failed: {last_create_err}")
                    pod_deleted = True
                    if is_low_stock and low_stock_attempts >= eff_max_low_attempts:
                        raise RuntimeError(
                            f"Low-stock pod {extracted_id} stalled during container init (deleted); "
                            f"failing fast at cap {low_stock_attempts}/{eff_max_low_attempts}: {last_create_err}"
                        )
                    if is_retryable_pod_create_failure(c_out, c_err) and attempts_cnt < eff_max_attempts:
                        pod_id = None
                        continue
                    raise RuntimeError(f"runpodctl pod create failed (deleted {extracted_id}): {last_create_err}")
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
            raise RuntimeError(f"runpodctl pod create failed across cascade: {last_create_err}")

        if remote_runner is None and use_live_ssh:
            remote_runner = build_live_ssh_remote_runner(
                runpod_cli=rp,
                sub_env=sub_env,
                hf_token=creds["_hf_token"],
                local_output_dir=output_dir,
                max_runtime_sec=int(selected_candidate["max_runtime_sec"]),
                vault_partition=vault_partition,
                clean_data_dir=clean_data_dir,
                vault_dir=vault_dir,
                vault_key_file=vault_key_file,
                vault_manifest_path=vault_manifest_path,
                allow_vault_v2b_upload=allow_vault_v2b_upload,
                ssh_ready_timeout_sec=max(int(ssh_ready_timeout_sec), wait_timeout_sec),
                api_base=eff_api_base,
            )
        if remote_runner is None:
            raise RuntimeError("No remote_runner configured. Pass remote_runner, --live-ssh, or --dry-run.")
        remote_result = remote_runner(pod_id, remote_script)
    except BaseException as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        _teardown_pod()
        final_status = "COMPLETED" if error_msg is None else "FAILED_CLOUD_HALT"
        final_pod_deleted = bool(pod_deleted or pod_id is None)
        ts_now = utc_now_iso()
        final_report: Dict[str, Any] = {
            "schema": "armstrong_v111_cloud_driver_v5",
            "timestamp_utc": ts_now,
            "mode": "live_cloud",
            "status": final_status,
            "error": error_msg,
            "runner_script": runner_script,
            "substage": substage,
            "vault_partition": str(vault_partition).upper(),
            "selected_gpu": selected_candidate,
            "create_attempts": create_attempts,
            "credentials": public_creds,
            "pod_id": pod_id,
            "pods_provisioned": pods_provisioned,
            "delete_attempts": delete_attempts,
            "pod_deleted": final_pod_deleted,
            "remaining_pods_after_teardown": len(remaining_pods),
            "queue_continuity_plan": build_queue_continuity_plan(
                task_id=task_id,
                status=final_status,
                pod_deleted=final_pod_deleted,
                remaining_pods=len(remaining_pods),
                reason=error_msg or "",
                timestamp_utc=ts_now,
                next_task_id=next_task_id,
            ),
            "remote_result": remote_result,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        findings = scan_text_for_secrets(json.dumps(final_report), extra_secrets=secrets_to_scrub)
        final_report["secret_scan_clean"] = len(findings) == 0
        final_report["secret_scan_findings"] = findings
        atomic_write_json(output_dir / "cloud_driver_report.json", final_report)

    return final_report


def build_wave17dr_stage00_cmd(
    *,
    source_ckpt_repo: str = DEFAULT_TARGET_REPO,
    v120_dir: str = "/tmp/armstrong_v120b",
    nvme_cache_dir: str = DEFAULT_NVME_CACHE_DIR,
    remote_repo_dir: str = "/workspace/armstrong",
    fla_version: str = DEFAULT_WAVE17DR_PINNED_FLA_VERSION,
) -> str:
    """Builds Stage 00 setup for Wave 17DR: pins `flash-linear-attention==0.6.2` + `causal-conv1d`
    (split pip install on torch291+cu128) and hard-fails in <60s if fast kernels fall back."""
    return "\n".join(
        [
            "set -euo pipefail",
            "export HF_TOKEN=\"$(cat /root/.config/armstrong/hf_token)\"",
            f"export HF_HOME={shlex.quote(nvme_cache_dir)}",
            "export HF_XET_HIGH_PERFORMANCE=1",
            f"cd {shlex.quote(remote_repo_dir)}",
            "export PYTHONPATH=\"${PWD}/src:${PYTHONPATH:-}\"",
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
            "free -h",
            f"python3 scripts/20_runpod_v080_edge_cloud_driver.py --remote-helper verify_env --helper-min-mb-s 45 --helper-probe-dir {shlex.quote(nvme_cache_dir)}",
            "pip install -q --break-system-packages ninja numpy scipy pillow einops transformers accelerate safetensors bitsandbytes sympy z3-solver sentencepiece protobuf huggingface_hub hf_xet",
            f"pip install -q --break-system-packages --no-deps \"fla-core=={fla_version}\" \"flash-linear-attention=={fla_version}\"",
            "pip install -q --break-system-packages --no-build-isolation causal-conv1d",
            f"python3 scripts/20_runpod_v080_edge_cloud_driver.py --remote-helper verify_env --helper-min-mb-s 0 --helper-probe-dir {shlex.quote(nvme_cache_dir)}",
            "timeout 60 python3 scripts/20_runpod_v080_edge_cloud_driver.py --remote-helper verify_fla_kernels",
            f"hf download {shlex.quote(source_ckpt_repo)} --local-dir {shlex.quote(v120_dir)} --token \"$HF_TOKEN\"",
            f"ls -lh {shlex.quote(v120_dir)}",
        ]
    )


def _query_runpod_balance(api_key: str, *, api_base: str = DEFAULT_RUNPOD_API_BASE) -> Tuple[float, float]:
    base = str(api_base or DEFAULT_RUNPOD_API_BASE).strip().rstrip("/")
    endpoint = base if base.endswith("/graphql") else f"{base}/graphql"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps({"query": "{ myself { clientBalance currentSpendPerHr } }"}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "armstrong-w17dr/1.3",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            d = json.loads(resp.read().decode("utf-8"))["data"]["myself"]
            return float(d.get("clientBalance") or 0.0), float(d.get("currentSpendPerHr") or 0.0)
    except Exception:
        return -1.0, -1.0


def run_wave17dr_cloud_orchestrator(
    *,
    task_id: str = "TASK-20261231-17DR",
    next_task_id: str = "TASK-20261229-17E",
    output_dir: Path = _REPO_ROOT / "artifacts/v130_frontier_agentic_eval",
    cost_cap_usd: float = DEFAULT_WAVE17DR_COST_CAP_USD,
    watchdog_cap_usd: float = DEFAULT_WAVE17DR_WATCHDOG_CAP_USD,
    max_secure_usd_hr: float = DEFAULT_WAVE17DR_MAX_USD_HR,
    allow_premium_sku_override: bool = False,
    gpu_cascade: Sequence[Tuple[str, float]] = DEFAULT_WAVE17DR_GPU_CASCADE,
    allowed_dc_prefixes: Sequence[str] = DEFAULT_WAVE17DR_ALLOWED_DC_PREFIXES,
    stage02_substages: Sequence[Tuple[str, str, int]] = DEFAULT_WAVE17DR_STAGE02_SUBSTAGES,
    container_disk_gb: int = DEFAULT_NVME_GB,
    image: str = DEFAULT_RUNPOD_IMAGE,
    api_base: str = DEFAULT_RUNPOD_API_BASE,
    dry_run: bool = False,
    runpod_cli: Optional[Callable[..., Any]] = None,
    env: Optional[Mapping[str, str]] = None,
    home_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Committed Wave 17DR cloud orchestrator inside `scripts/20` (zero scratch scripts!).

    Enforces:
      - US/CA High/Medium 80 GB GPUs ONLY, sorted by lowest $/hr first, `secure_usd_hr <= 2.95`
        (blocks $4.39+ H100 SXM / $5.29 H200).
      - Hard `<= $12.00` `stopAt` + detached `setsid` in-pod self-delete watchdog + `finally` pod teardown.
      - Stage 00 FLA + causal-conv1d install & `<60s` hard assertion (zero reference PyTorch fallback).
      - Stage 01 fixed QS/QE+OPSDM delta refinement (strict `h_select_ppl_after <= h_select_ppl_before`, no H_test read).
      - Stage 02 split into 4 incremental substages (`02a_armstrong_v120b`, `02b_armstrong_v130_k1`, `02c_armstrong_v130_k4`, `02d_qwen_baselines_4b_9b_35b`)
        with tensor-batched `PREACT K=4` and immediate per-substage SHA-256 receipt pulls.
    """
    if float(cost_cap_usd) > DEFAULT_WAVE17DR_COST_CAP_USD + 1e-9:
        raise ValueError(f"Wave 17DR cost_cap_usd=${cost_cap_usd:.2f} exceeds hard cap ${DEFAULT_WAVE17DR_COST_CAP_USD:.2f}")
    if (not allow_premium_sku_override) and float(max_secure_usd_hr) > DEFAULT_WAVE17DR_MAX_USD_HR + 1e-9:
        raise ValueError(f"Wave 17DR max_secure_usd_hr=${max_secure_usd_hr:.2f} exceeds ${DEFAULT_WAVE17DR_MAX_USD_HR:.2f}")

    t0 = time.perf_counter()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    log_file = out_root / "wave17dr_driver.log"
    receipt_file = out_root / "wave17dr_driver_receipt.json"

    def _log(msg: str) -> None:
        line = f"[w17dr {utc_now_iso()}] {msg}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    creds = resolve_cloud_credentials(env=env, home_dir=home_dir, include_secret_values=True)
    secrets_to_scrub = [creds.get("_runpod_api_key", ""), creds.get("_hf_token", "")]
    eff_watchdog_cap = min(float(cost_cap_usd), float(watchdog_cap_usd))
    stage00_cmd = build_wave17dr_stage00_cmd()

    if dry_run:
        plan = {
            "schema": "armstrong_wave17dr_driver_receipt_v1",
            "mode": "dry_run",
            "task_id": task_id,
            "next_task_id": next_task_id,
            "timestamp_utc": utc_now_iso(),
            "hard_cap_usd": float(cost_cap_usd),
            "watchdog_cap_usd": eff_watchdog_cap,
            "max_secure_usd_hr": float(max_secure_usd_hr),
            "allowed_dc_prefixes": list(allowed_dc_prefixes),
            "min_stock_rank": 2,
            "sort_by_lowest_price": True,
            "gpu_cascade": [{"gpu_id": g, "secure_usd_hr": r} for g, r in gpu_cascade],
            "stage00_cmd": stage00_cmd,
            "stage02_substages": [
                {"substage": s_name, "arms": arms_csv, "gen_batch_size": gbs}
                for s_name, arms_csv, gbs in stage02_substages
            ],
            "pod_deleted": True,
            "remaining_pods": 0,
        }
        findings = scan_text_for_secrets(json.dumps(plan), extra_secrets=secrets_to_scrub)
        plan["secret_scan_clean"] = len(findings) == 0
        plan["secret_scan_findings"] = findings
        atomic_write_json(receipt_file, plan)
        return plan

    if not creds["both_configured"]:
        raise RuntimeError("Missing RUNPOD_API_KEY or HF_TOKEN for live Wave 17DR execution.")
    rp_key = creds["_runpod_api_key"]
    hf_tok = creds["_hf_token"]
    sub_env = dict(os.environ if env is None else env)
    sub_env["RUNPOD_API_KEY"] = rp_key
    sub_env["HF_TOKEN"] = hf_tok
    rp = _default_runpod_cli if runpod_cli is None else runpod_cli

    head_sha = subprocess.check_output(["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    existing = _list_all_pods(rp, sub_env)
    if existing:
        raise RuntimeError(f"Hard <=1 pod guard blocked start: {len(existing)} active pod(s)")

    bal_before, spend_hr = _query_runpod_balance(rp_key, api_base=api_base)
    _log(f"Preflight OK: HEAD={head_sha[:12]}, existing_pods=0, balance=${bal_before:.4f}, spend/hr={spend_hr}")

    candidates = select_gpu_cascade_candidates(
        rp,
        sub_env,
        gpu_cascade=gpu_cascade,
        cost_cap_usd=float(cost_cap_usd),
        remaining_cost_cap_usd=eff_watchdog_cap,
        max_secure_usd_hr=float(max_secure_usd_hr),
        allowed_dc_prefixes=allowed_dc_prefixes,
        min_stock_rank=2,
        sort_by_lowest_price=True,
    )
    _log(f"Eligible US/CA High/Medium <=${max_secure_usd_hr:.2f}/hr GPU candidates: {json.dumps(candidates)}")
    if not candidates and allow_premium_sku_override:
        _log("No <=$2.95/hr US/CA High/Medium stock; --allow-premium-sku-override active, checking H100 SXM / H200...")
        candidates = select_gpu_cascade_candidates(
            rp,
            sub_env,
            gpu_cascade=DEFAULT_WAVE17DR_PREMIUM_FALLBACK_CASCADE,
            cost_cap_usd=float(cost_cap_usd),
            remaining_cost_cap_usd=eff_watchdog_cap,
            max_secure_usd_hr=5.50,
            allowed_dc_prefixes=allowed_dc_prefixes,
            min_stock_rank=2,
            sort_by_lowest_price=True,
        )
        _log(f"Premium override candidates: {json.dumps(candidates)}")
    if not candidates:
        raise RuntimeError(
            f"No eligible US/CA High/Medium 80GB GPUs with secure_usd_hr <= ${max_secure_usd_hr:.2f} in stock."
        )

    pod_id = ""
    selected: Optional[Dict[str, Any]] = None
    ssh_info: Optional[Dict[str, Any]] = None
    status = "FAILED_CLOUD_HALT"
    error_msg: Optional[str] = None
    stages_completed: List[str] = []
    pod_deleted = True
    remaining_pods = 0

    def _force_delete_pod(target_pid: str) -> Tuple[bool, int]:
        for attempt in range(1, 6):
            try:
                res = rp(["pod", "delete", target_pid], env=sub_env, timeout=60)
                _log(f"pod delete attempt {attempt} for {target_pid}: rc={getattr(res, 'returncode', 1)}")
            except Exception as exc:
                _log(f"pod delete attempt {attempt} CLI exception for {target_pid}: {exc}; falling back to GraphQL")
            try:
                pl = build_graphql_pod_terminate_payload(target_pid, api_base=api_base)
                req = urllib.request.Request(
                    pl["endpoint"],
                    data=json.dumps({"query": pl["query"], "variables": pl["variables"]}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {rp_key}",
                        "User-Agent": "armstrong-w17dr/1.3",
                    },
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=15).read()
            except Exception:
                pass
            time.sleep(2)
            rem = _list_all_pods(rp, sub_env)
            if len(rem) == 0:
                _log(f"Pod {target_pid} deleted cleanly (remaining_pods=0, attempt={attempt})")
                return True, 0
        rem = _list_all_pods(rp, sub_env)
        return len(rem) == 0, len(rem)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _handle_signal(signum: int, _frame: Any) -> None:
        if pod_id:
            _force_delete_pod(pod_id)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        for cand in candidates:
            _log(
                f"Creating pod: {cand['gpu_id']} dc={cand.get('preferred_dc')} "
                f"stock={cand['stock_status']}/{cand['dc_stock_status']} rate=${cand['secure_usd_hr']}/hr"
            )
            create_cmd = build_pod_create_cmd(
                gpu_id=str(cand["gpu_id"]),
                template_id="",
                image=image,
                ports=DEFAULT_RUNPOD_PORTS,
                container_disk_gb=int(container_disk_gb),
                wait_timeout="5m",
                preferred_dc=cand.get("preferred_dc"),
                pod_name="armstrong-wave17dr-v130",
            )
            c_res = rp(create_cmd, env=sub_env, timeout=360)
            extracted = extract_pod_id_from_payload(str(getattr(c_res, "stdout", "") or ""), str(getattr(c_res, "stderr", "") or ""))
            if int(getattr(c_res, "returncode", 1)) == 0 and extracted:
                pod_id = extracted
                selected = cand
                pod_deleted = False
                _log(f"Pod created: {pod_id} ({cand['gpu_id']} @ {cand.get('preferred_dc')}), max_sec={cand['max_runtime_sec']}s")
                break
            if extracted:
                _force_delete_pod(extracted)
            _log(f"Pod create failed for {cand['gpu_id']} (rc={getattr(c_res, 'returncode', 1)})")

        if not pod_id or selected is None:
            raise RuntimeError("Failed to provision any eligible US/CA <=$2.95/hr 80GB pod.")

        ssh_info = resolve_pod_ssh_info(
            pod_id,
            runpod_cli=rp,
            sub_env=sub_env,
            api_base=api_base,
            ssh_ready_timeout_sec=300,
            ssh_poll_interval_sec=5.0,
        )
        _log(f"SSH resolved ({ssh_info.get('source', 'cli')}): {ssh_info['user']}@{ssh_info['host']}:{ssh_info['port']}")

        for _ in range(18):
            chk = subprocess.run(build_ssh_command(ssh_info, "echo SSH_OK"), capture_output=True, text=True, timeout=30)
            if chk.returncode == 0 and "SSH_OK" in chk.stdout:
                break
            time.sleep(5)
        else:
            raise RuntimeError("SSH port opened but sshd did not accept connection within 90s")

        # Arm detached in-pod self-delete watchdog BEFORE weight download (separate key pipe from setsid!)
        wd_sec = max(300, int(selected["max_runtime_sec"]) - 120)
        key_cmd = (
            "mkdir -p /root/.config/armstrong /workspace/armstrong_w17dr_out /tmp/hf_nvme && "
            "umask 077 && cat > /root/.config/armstrong/rp_key && chmod 600 /root/.config/armstrong/rp_key"
        )
        k_res = subprocess.run(build_ssh_command(ssh_info, key_cmd), input=f"{rp_key}\n", capture_output=True, text=True, timeout=60)
        if k_res.returncode != 0:
            raise RuntimeError(f"Watchdog key upload failed: {k_res.stderr[:200]}")

        wd_cmd = (
            "cat <<'WD_EOF' > /workspace/armstrong_w17dr_out/self_delete_watchdog.sh\n"
            "#!/usr/bin/env bash\n"
            f"sleep {wd_sec}\n"
            "if [ -f /root/.config/armstrong/rp_key ]; then\n"
            "  RK=\"$(cat /root/.config/armstrong/rp_key)\"\n"
            f"  curl -sS -X POST {api_base.rstrip('/')}/graphql -H 'Content-Type: application/json' "
            f"-H \"Authorization: Bearer $RK\" -d '{{\"query\":\"mutation {{ podTerminate(input: {{ podId: \\\"{pod_id}\\\" }}) }}\"}}' >/tmp/wd_term.log 2>&1 || true\n"
            "fi\n"
            "WD_EOF\n"
            "chmod 700 /workspace/armstrong_w17dr_out/self_delete_watchdog.sh\n"
            "setsid -f bash /workspace/armstrong_w17dr_out/self_delete_watchdog.sh >/tmp/wd.log 2>&1 < /dev/null\n"
            "echo WATCHDOG_ARMED_OK"
        )
        wd_res = subprocess.run(build_ssh_command(ssh_info, wd_cmd), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        if wd_res.returncode != 0:
            raise RuntimeError(f"Watchdog arming failed: {wd_res.stderr[:200]}")
        _log(f"In-pod api.runpod.io self-delete watchdog armed for {wd_sec}s: {wd_res.stdout.strip()}")

        # Stage committed HEAD bundle + data/clean_v110 + HF_TOKEN (VAULT_V2-B strictly sealed!)
        with tempfile.TemporaryDirectory(prefix="armstrong_w17dr_stage_") as td:
            td_p = Path(td)
            bundle = td_p / "armstrong.bundle"
            subprocess.run(["git", "-C", str(_REPO_ROOT), "bundle", "create", str(bundle), "HEAD"], check=True, capture_output=True)
            data_tar = td_p / "clean_v110.tar.gz"
            with tarfile.open(data_tar, "w:gz") as tf:
                for df in sorted((_REPO_ROOT / "data/clean_v110").rglob("*.jsonl")):
                    tf.add(df, arcname=df.relative_to(_REPO_ROOT / "data/clean_v110").as_posix())
            remote_target = f"{ssh_info['user']}@{ssh_info['host']}"
            for lf, rf in (
                (bundle, "/workspace/armstrong_w17dr_out/armstrong.bundle"),
                (data_tar, "/workspace/armstrong_w17dr_out/clean_v110.tar.gz"),
            ):
                u = subprocess.run(build_scp_command(ssh_info, str(lf), f"{remote_target}:{rf}"), capture_output=True, text=True, timeout=300)
                if u.returncode != 0:
                    raise RuntimeError(f"scp failed for {lf.name}: {u.stderr[:200]}")

        boot_cmd = (
            "umask 077 && cat > /root/.config/armstrong/hf_token && chmod 600 /root/.config/armstrong/hf_token && "
            "rm -rf /workspace/armstrong && git clone /workspace/armstrong_w17dr_out/armstrong.bundle /workspace/armstrong && "
            "mkdir -p /workspace/armstrong/data/clean_v110 && "
            "tar -xzf /workspace/armstrong_w17dr_out/clean_v110.tar.gz -C /workspace/armstrong/data/clean_v110 && "
            "rm -f /workspace/armstrong_w17dr_out/armstrong.bundle /workspace/armstrong_w17dr_out/clean_v110.tar.gz"
        )
        b_res = subprocess.run(build_ssh_command(ssh_info, boot_cmd), input=f"{hf_tok}\n", capture_output=True, text=True, timeout=180)
        if b_res.returncode != 0:
            raise RuntimeError(f"Remote repo bootstrap failed: {b_res.stderr[:200]}")
        _log(f"Staged signed HEAD {head_sha[:12]} + data/clean_v110 + HF_TOKEN (VAULT_V2-B sealed).")

        dl_root = out_root / "phase_downloads_17dr"

        # Stage 00: FLA + causal-conv1d install + hard assertion + pull Gen-0 v3
        r00 = run_detached_resumable_substage(
            ssh_info=ssh_info,
            substage_name="00_env_and_pull_v120b",
            remote_cmd=stage00_cmd,
            remote_work_root="/workspace/armstrong_w17dr_out",
            local_output_root=dl_root,
            poll_interval_sec=15.0,
            max_wait_sec=1800,
        )
        stages_completed.append("00_env_and_pull_v120b")
        _log(f"Stage 00_env_and_pull_v120b DONE: {len(r00['download']['verified_files'])} files downloaded")

        # Stage 01: Fixed QS/QE + OPSDM delta refinement (strict H_select <= before, no H_test read)
        cmd_01 = "\n".join(
            [
                "export HF_TOKEN=\"$(cat /root/.config/armstrong/hf_token)\"",
                "export HF_HOME=/tmp/hf_nvme",
                "export PYTORCH_ALLOC_CONF=expandable_segments:True",
                "cd /workspace/armstrong",
                "export PYTHONPATH=\"${PWD}/src:${PYTHONPATH:-}\"",
                "python3 -u scripts/37_run_wave17d_v130_cloud.py "
                "--substage refine_v130_deltas "
                "--v120-dir /tmp/armstrong_v120b "
                "--v130-dir /tmp/armstrong_v130 "
                "--refine-steps 100 --refine-lr 1.0e-5 --qs-qe-samples 40 --tool-sft-samples 36 --distractor-chars 1200 --max-seq-len 768 "
                "--output-dir /workspace/armstrong_w17dr_out/01_refine_v130_deltas",
            ]
        )
        r01 = run_detached_resumable_substage(
            ssh_info=ssh_info,
            substage_name="01_refine_v130_deltas",
            remote_cmd=cmd_01,
            remote_work_root="/workspace/armstrong_w17dr_out",
            local_output_root=dl_root,
            poll_interval_sec=20.0,
            max_wait_sec=3600,
        )
        stages_completed.append("01_refine_v130_deltas")
        _log(f"Stage 01_refine_v130_deltas DONE: {len(r01['download']['verified_files'])} files downloaded")

        # Stage 02: 4 per-arm incremental substages with immediate receipt pulls
        merged_arms: Dict[str, Any] = {}
        merged_diagnostics: Dict[str, Any] = {}
        for st_name, arms_csv, gbs in stage02_substages:
            cmd_st = "\n".join(
                [
                    "export HF_TOKEN=\"$(cat /root/.config/armstrong/hf_token)\"",
                    "export HF_HOME=/tmp/hf_nvme",
                    "export HF_XET_HIGH_PERFORMANCE=1",
                    "export PYTORCH_ALLOC_CONF=expandable_segments:True",
                    "cd /workspace/armstrong",
                    "export PYTHONPATH=\"${PWD}/src:${PYTHONPATH:-}\"",
                    f"python3 -u scripts/37_run_wave17d_v130_cloud.py "
                    f"--substage eval_frontier_shootout "
                    f"--v120-dir /tmp/armstrong_v120b "
                    f"--v130-dir /tmp/armstrong_v130 "
                    f"--arms {shlex.quote(arms_csv)} "
                    f"--max-turns 3 --max-new-tokens-per-turn 512 --gen-batch-size {int(gbs)} "
                    f"--output-dir /workspace/armstrong_w17dr_out/{st_name}",
                ]
            )
            r_st = run_detached_resumable_substage(
                ssh_info=ssh_info,
                substage_name=st_name,
                remote_cmd=cmd_st,
                remote_work_root="/workspace/armstrong_w17dr_out",
                local_output_root=dl_root,
                poll_interval_sec=15.0,
                max_wait_sec=2400,
            )
            stages_completed.append(st_name)
            rep_st = json.loads((dl_root / st_name / "v130_frontier_shootout_report.json").read_text(encoding="utf-8"))
            merged_arms.update(rep_st.get("arms", {}))
            if rep_st.get("v130_diagnostics"):
                merged_diagnostics = rep_st["v130_diagnostics"]
            _log(f"Stage {st_name} DONE: arms={list(rep_st.get('arms', {}).keys())}, files={len(r_st['download']['verified_files'])}")

        merged_tx_lines: List[str] = []
        for st_name, _arms_csv, _gbs in stage02_substages:
            tx_f = dl_root / st_name / "transcripts_sample.jsonl"
            if tx_f.is_file():
                merged_tx_lines.extend(ln for ln in tx_f.read_text(encoding="utf-8").splitlines() if ln.strip())
        if merged_tx_lines:
            (out_root / "transcripts_sample.jsonl").write_text("\n".join(merged_tx_lines) + "\n", encoding="utf-8")

        merged_report = {
            "schema": "armstrong_v130_frontier_shootout_merged_v1",
            "timestamp_utc": utc_now_iso(),
            "signed_commit_sha": head_sha,
            "evidence_class": "real_weights_gpu",
            "headline_metric": "tool_enabled_open_book_accuracy",
            "max_new_tokens_per_turn": 512,
            "mute_model_canary_accuracy": 0.0,
            "arms": merged_arms,
            "v130_diagnostics": merged_diagnostics,
        }
        atomic_write_json(out_root / "v130_frontier_shootout_merged.json", merged_report)

        # Conditional Stage 03: delta-only in-place HF update ONLY if promoted AND non-regressed vs v1.2.0b
        ref_sum = json.loads((dl_root / "01_refine_v130_deltas" / "v130_refine_summary.json").read_text(encoding="utf-8"))
        v120_acc = float(merged_arms.get("armstrong_v120b_k1", {}).get("tool_enabled_open_book_accuracy", 0.0))
        v130_acc = float(merged_arms.get("armstrong_v130_k1", {}).get("tool_enabled_open_book_accuracy", 0.0))
        v130_k4_acc = float(merged_arms.get("armstrong_v130_preact_k4", {}).get("tool_enabled_open_book_accuracy", 0.0))
        if ref_sum.get("promoted") and max(v130_acc, v130_k4_acc) >= v120_acc:
            _log("v1.3.0 promoted & non-regressed; pushing delta-only shard in-place to private HF...")
            cmd_03 = "\n".join(
                [
                    "export HF_TOKEN=\"$(cat /root/.config/armstrong/hf_token)\"",
                    "hf upload beyblado5/armstrong-qwen3.6-sub8b /tmp/armstrong_v130/model-deltas-00001-of-00001.safetensors model-deltas-00001-of-00001.safetensors --token \"$HF_TOKEN\" --commit-message \"v1.3.0 Wave 17DR QS/QE+OPSDM delta shard\"",
                ]
            )
            run_detached_resumable_substage(
                ssh_info=ssh_info,
                substage_name="03_push_v130_hf",
                remote_cmd=cmd_03,
                remote_work_root="/workspace/armstrong_w17dr_out",
                local_output_root=dl_root,
                poll_interval_sec=10.0,
                max_wait_sec=600,
            )
            stages_completed.append("03_push_v130_hf")
        else:
            _log(
                f"v1.3.0 NOT pushed to HF (promoted={ref_sum.get('promoted')}, v130_k1={v130_acc:.4f}, "
                f"k4={v130_k4_acc:.4f}, v120b_k1={v120_acc:.4f}); v1.2.0b retained on HF."
            )

        status = "COMPLETED"
    except BaseException as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        _log(f"ERROR: {error_msg}")
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        if ssh_info is not None:
            try:
                subprocess.run(
                    build_ssh_command(ssh_info, "rm -f /root/.config/armstrong/hf_token /root/.config/armstrong/rp_key"),
                    capture_output=True, text=True, timeout=20,
                )
            except Exception:
                pass
        if pod_id:
            pod_deleted, remaining_pods = _force_delete_pod(pod_id)
        bal_after, spend_hr_after = _query_runpod_balance(rp_key, api_base=api_base)
        actual_spend = round(max(0.0, bal_before - bal_after), 4) if (bal_before >= 0 and bal_after >= 0) else None
        receipt: Dict[str, Any] = {
            "schema": "armstrong_wave17dr_driver_receipt_v1",
            "task_id": task_id,
            "signed_commit_sha": head_sha,
            "timestamp_utc": utc_now_iso(),
            "status": status,
            "error": error_msg,
            "pod_id": pod_id or None,
            "selected_gpu": selected,
            "pod_deleted": bool(pod_deleted),
            "remaining_pods": int(remaining_pods),
            "balance_before_usd": bal_before,
            "balance_after_usd": bal_after,
            "actual_spend_usd": actual_spend,
            "current_spend_per_hr": spend_hr_after,
            "hard_cap_usd": float(cost_cap_usd),
            "watchdog_cap_usd": eff_watchdog_cap,
            "max_secure_usd_hr": float(max_secure_usd_hr),
            "stages_completed": stages_completed,
            "elapsed_total_sec": round(time.perf_counter() - t0, 2),
        }
        findings = scan_text_for_secrets(json.dumps(receipt), extra_secrets=secrets_to_scrub)
        receipt["secret_scan_clean"] = len(findings) == 0
        receipt["secret_scan_findings"] = findings
        atomic_write_json(receipt_file, receipt)
        _log(f"Receipt saved: status={status} spend=${actual_spend} pod_deleted={pod_deleted} rem_pods={remaining_pods}")

    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Project Armstrong RunPod v3.2 Cloud Driver for scripts/34, scripts/35 & scripts/37")
    ap.add_argument("--remote-helper", choices=("verify_env", "verify_fla_kernels", "verify_vault", "write_substage_manifest"), default=None)
    ap.add_argument("--helper-allow-cpu", action="store_true")
    ap.add_argument("--helper-min-mb-s", type=float, default=0.0)
    ap.add_argument("--helper-probe-dir", default="/tmp")
    ap.add_argument("--helper-vault-dir", default=str(DEFAULT_SEALED_VAULT_V2_DIR))
    ap.add_argument("--helper-vault-manifest", default=str(DEFAULT_VAULT_V2_SALTED_MANIFEST))
    ap.add_argument("--helper-vault-partition", default="A")
    ap.add_argument("--helper-substage-dir", default="")

    ap.add_argument("--runner-script", choices=VALID_RUNNER_SCRIPTS, default="scripts/34_run_phase6_audit_pod.py")
    ap.add_argument("--substage", default="preflight")
    ap.add_argument("--extra-substage-arg", action="append", default=[], help="Extra argument forwarded verbatim to the runner script (repeatable).")
    ap.add_argument("--vault-partition", choices=("A", "B", "NONE"), default="A")
    ap.add_argument("--allow-vault-v2b-upload", action="store_true")
    ap.add_argument("--gpu-type", default=DEFAULT_GPU_TYPE)
    ap.add_argument("--no-cascade", action="store_true")
    ap.add_argument("--template-id", default=DEFAULT_RUNPOD_TEMPLATE_ID)
    ap.add_argument("--image", default=DEFAULT_RUNPOD_IMAGE)
    ap.add_argument("--ports", default=DEFAULT_RUNPOD_PORTS)
    ap.add_argument("--container-disk-gb", type=int, default=DEFAULT_NVME_GB)
    ap.add_argument("--wait-timeout", default=DEFAULT_WAIT_TIMEOUT)
    ap.add_argument("--ssh-ready-timeout-sec", type=int, default=DEFAULT_SSH_READY_TIMEOUT_SEC)
    ap.add_argument("--cost-cap-usd", type=float, default=DEFAULT_RUNTIME_COST_CAP_USD)
    ap.add_argument("--remaining-cost-cap-usd", type=float, default=DEFAULT_REMAINING_COST_CAP_USD)
    ap.add_argument("--max-create-attempts", type=int, default=DEFAULT_MAX_CREATE_ATTEMPTS)
    ap.add_argument("--max-low-stock-attempts", type=int, default=DEFAULT_MAX_LOW_STOCK_ATTEMPTS)
    ap.add_argument("--api-base", default=DEFAULT_RUNPOD_API_BASE)
    ap.add_argument("--live-ssh", action="store_true")
    ap.add_argument("--output-dir", default=str(_REPO_ROOT / "artifacts/phase6_cloud_driver"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wave17dr", action="store_true", help="Run committed Wave 17DR multi-stage cloud orchestrator (US/CA <=$2.95/hr, <=$12 cap).")
    ap.add_argument("--max-usd-per-hr", type=float, default=DEFAULT_WAVE17DR_MAX_USD_HR, help="Max allowed $/hr SKU price (default 2.95).")
    ap.add_argument("--allow-premium-sku-override", action="store_true", help="Allow H100 SXM ($4.39) / H200 ($5.29) fallback ONLY if <=$2.95/hr stock is unavailable.")
    ap.add_argument("--drain-explicit-queue", action="store_true", help="Emit zero-idle 17A->17B->17C->17D sequential handoff plan and exit.")
    args = ap.parse_args()

    if args.drain_explicit_queue:
        print(json.dumps(build_explicit_queue_drain_plan(), indent=2))
        return 0

    if args.wave17dr:
        rep_w = run_wave17dr_cloud_orchestrator(
            output_dir=Path(args.output_dir) if args.output_dir != str(_REPO_ROOT / "artifacts/phase6_cloud_driver") else (_REPO_ROOT / "artifacts/v130_frontier_agentic_eval"),
            cost_cap_usd=min(float(args.cost_cap_usd), DEFAULT_WAVE17DR_COST_CAP_USD),
            watchdog_cap_usd=min(float(args.remaining_cost_cap_usd), DEFAULT_WAVE17DR_WATCHDOG_CAP_USD),
            max_secure_usd_hr=float(args.max_usd_per_hr),
            allow_premium_sku_override=bool(args.allow_premium_sku_override),
            container_disk_gb=int(args.container_disk_gb),
            image=args.image,
            api_base=args.api_base,
            dry_run=bool(args.dry_run),
        )
        print(json.dumps({"mode": rep_w.get("mode", "live_cloud"), "status": rep_w.get("status", "DRY_RUN_OK"), "secret_scan_clean": rep_w.get("secret_scan_clean", False)}, indent=2))
        return 0 if rep_w.get("secret_scan_clean", False) else 1

    if args.remote_helper == "verify_env":
        print(json.dumps(remote_helper_verify_env(require_cuda=not bool(args.helper_allow_cpu), min_throughput_mb_s=args.helper_min_mb_s, probe_dir=args.helper_probe_dir)))
        return 0
    if args.remote_helper == "verify_fla_kernels":
        print(json.dumps(remote_helper_verify_fla_kernels(require_cuda=not bool(args.helper_allow_cpu))))
        return 0
    if args.remote_helper == "verify_vault":
        print(json.dumps(remote_helper_verify_vault_partition(vault_dir=Path(args.helper_vault_dir), manifest_path=Path(args.helper_vault_manifest), partition=args.helper_vault_partition)))
        return 0
    if args.remote_helper == "write_substage_manifest":
        print(json.dumps(remote_helper_write_substage_manifest(Path(args.helper_substage_dir))))
        return 0

    rep = run_cloud_driver(
        runner_script=args.runner_script,
        substage=args.substage,
        extra_substage_args=list(args.extra_substage_arg or ()),
        vault_partition=args.vault_partition,
        allow_vault_v2b_upload=bool(args.allow_vault_v2b_upload),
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
        max_low_stock_attempts=args.max_low_stock_attempts,
        api_base=args.api_base,
        use_live_ssh=bool(args.live_ssh),
        output_dir=Path(args.output_dir),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps({
        "mode": rep["mode"],
        "status": rep.get("status", "DRY_RUN_OK"),
        "runner_script": rep["runner_script"],
        "substage": rep["substage"],
        "vault_partition": rep["vault_partition"],
        "pod_deleted": rep["pod_deleted"],
        "secret_scan_clean": rep["secret_scan_clean"],
    }, indent=2))
    return 0 if rep.get("secret_scan_clean", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
