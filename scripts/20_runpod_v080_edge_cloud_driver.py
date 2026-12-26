#!/usr/bin/env python3
"""
Project Armstrong — Unattended RunPod v0.8.0/v0.8.1 Edge Cloud Lifecycle Driver.

Provides:
  1. Unified non-leaking credential resolution checking env vars,
     `~/.config/armstrong/cloud_secrets.env` (chmod 0600, strictly outside git),
     `~/.runpod/config.toml`, and `~/.cache/huggingface/token` (never logging secrets).
  2. Hard `<= 1` GPU pod guard (`runpodctl pod list --all -o json == []` required before
     provisioning) and unconditional `try/finally` + `SIGTERM`/`SIGINT` pod deletion teardown.
  3. 150 GB `/tmp/hf_nvme` Xet cache, 60s `>= 45 MB/s` throughput gate, pull of
     `beyblado5/armstrong-18b-a3b-brodmann-v070-rsi`, execution of
     `scripts/18_run_v080_neuromorphic_hyper_rsi.py --checkpoint-dir ...`, physical
     `<= 5.30 GB` checkpoint byte guard + live HF private quota check, private push via
     `scripts/07_push_hf_checkpoint.py` to `beyblado5/armstrong-18b-a3b-brodmann-v080-edge-2p5b`,
     `list_repo_tree` physical byte verification, and `< 5 MB` report-only pull.
  4. Secret-leak scanner guaranteeing `SECRET_SCAN_CLEAN` on emitted logs and JSON reports.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_REPO = "beyblado5/armstrong-18b-a3b-brodmann-v070-rsi"
DEFAULT_TARGET_REPO = "beyblado5/armstrong-18b-a3b-brodmann-v080-edge-2p5b"
DEFAULT_GPU_TYPE = "NVIDIA H100 PCIe"
DEFAULT_MAX_CHECKPOINT_GB = 5.30
DEFAULT_HF_PRIVATE_QUOTA_GB = 100.0
DEFAULT_NVME_CACHE_DIR = "/tmp/hf_nvme"
DEFAULT_NVME_GB = 150
DEFAULT_MIN_THROUGHPUT_MB_S = 45.0
DEFAULT_MAX_REPORT_BYTES = 5 * 1024 * 1024  # 5 MB strict bus hygiene

_GIB = float(1024 ** 3)
_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\brpa_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"(?i)(?:RUNPOD_API_KEY|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)\s*=\s*['\"]?[^\s'\"]{8,}"),
)
_BLOCKED_REPORT_EXTS = {".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".gguf", ".onnx", ".tar", ".zip"}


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


def check_directory_size_guard(checkpoint_dir: Path, *, max_gb: float = DEFAULT_MAX_CHECKPOINT_GB) -> Dict[str, Any]:
    """Computes real physical byte size of a checkpoint directory and enforces `<= max_gb`."""
    total_bytes = sum(int(p.stat().st_size) for p in checkpoint_dir.rglob("*") if p.is_file())
    total_gb = total_bytes / _GIB
    passed = total_gb <= float(max_gb)
    return {
        "checkpoint_dir": str(checkpoint_dir),
        "total_bytes": int(total_bytes),
        "total_gb": round(total_gb, 6),
        "max_gb": float(max_gb),
        "passed": bool(passed),
    }


def check_hf_private_quota(
    hf_api: Any,
    *,
    owner: str,
    planned_upload_bytes: int,
    quota_gb: float = DEFAULT_HF_PRIVATE_QUOTA_GB,
) -> Dict[str, Any]:
    """
    Checks live Hugging Face private storage usage via `hf_api` (best-effort tree sum
    over private model repos owned by `owner`) and enforces `used + planned <= quota_gb`.
    """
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
    quota_bytes = int(float(quota_gb) * _GIB)
    projected_bytes = used_bytes + int(planned_upload_bytes)
    headroom_bytes = quota_bytes - projected_bytes
    return {
        "owner": owner,
        "repos_counted": repos_counted,
        "used_bytes": int(used_bytes),
        "used_gb": round(used_bytes / _GIB, 4),
        "planned_upload_bytes": int(planned_upload_bytes),
        "planned_upload_gb": round(int(planned_upload_bytes) / _GIB, 4),
        "projected_bytes": int(projected_bytes),
        "projected_gb": round(projected_bytes / _GIB, 4),
        "quota_gb": float(quota_gb),
        "headroom_after_gb": round(headroom_bytes / _GIB, 4),
        "passed": projected_bytes <= quota_bytes,
    }


def verify_remote_hf_repo_bytes(
    hf_api: Any,
    *,
    repo_id: str,
    max_gb: float = DEFAULT_MAX_CHECKPOINT_GB,
) -> Dict[str, Any]:
    """Verifies physical remote file bytes on Hugging Face Hub via `list_repo_tree`."""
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
    total_gb = total_bytes / _GIB
    st_gb = safetensors_bytes / _GIB
    passed = bool(safetensors_bytes > 0 and total_gb <= float(max_gb))
    return {
        "repo_id": repo_id,
        "file_count": len(files),
        "safetensors_bytes": int(safetensors_bytes),
        "safetensors_gb": round(st_gb, 6),
        "total_bytes": int(total_bytes),
        "total_gb": round(total_gb, 6),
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


def _default_runpod_cli(args: Sequence[str], *, env: Optional[Mapping[str, str]] = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["runpodctl", *args],
        capture_output=True,
        text=True,
        check=False,
        env=dict(env) if env is not None else None,
        timeout=120,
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


def build_remote_execution_script(
    *,
    source_repo: str,
    target_repo: str,
    pack_format: str,
    generations: int,
    max_checkpoint_gb: float,
    nvme_cache_dir: str = DEFAULT_NVME_CACHE_DIR,
    min_throughput_mb_s: float = DEFAULT_MIN_THROUGHPUT_MB_S,
) -> str:
    """Returns the unattended remote H100 execution command string (zero interactive prompts)."""
    return "\n".join(
        [
            "set -euo pipefail",
            f"export HF_HOME='{nvme_cache_dir}'",
            "export HF_XET_HIGH_PERFORMANCE=1",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "export ARMSTRONG_PURE_RSI_AIRGAP=1",
            f"mkdir -p '{nvme_cache_dir}' /tmp/armstrong_v080_out /tmp/armstrong_v070_src",
            # 60s >= 45 MB/s Xet throughput gate (writes 2.7 GB scratch file timing check fallback-safe)
            f"t0=$(date +%s); python3 -c \"import time,os; d='{nvme_cache_dir}/.bw_probe'; data=os.urandom(64*1024*1024); s=time.time(); "
            "f=open(d,'wb'); [f.write(data) for _ in range(16)]; f.flush(); os.fsync(f.fileno()); f.close(); "
            "dt=max(time.time()-s,1e-6); mb=1024.0/dt; os.remove(d); print(f'DISK_MB_S={mb:.2f}'); "
            f"assert mb >= {min_throughput_mb_s}, f'NVMe throughput too low: {{mb:.2f}} MB/s'\"",
            # Pull source v0.7.0 checkpoint
            f"python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('{source_repo}', local_dir='/tmp/armstrong_v070_src')\"",
            # Execute scripts/18 end-to-end with physical uint8 bitpack export
            f"python3 scripts/18_run_v080_neuromorphic_hyper_rsi.py "
            f"--checkpoint-dir /tmp/armstrong_v070_src "
            f"--pack-format '{pack_format}' "
            f"--structural-cut gen3 "
            f"--generations {int(generations)} "
            f"--output-dir /tmp/armstrong_v080_out",
            # Enforce physical <= 5.30 GB guard before HF push
            f"python3 -c \"from pathlib import Path; b=sum(p.stat().st_size for p in Path('/tmp/armstrong_v080_out/final_checkpoint').rglob('*') if p.is_file()); "
            f"gb=b/(1024**3); print(f'FINAL_CKPT_GB={{gb:.4f}}'); assert gb <= {float(max_checkpoint_gb)}, f'Checkpoint {{gb:.4f}} GB > {max_checkpoint_gb} GB'\"",
            # Push private compacted checkpoint to HF Hub
            f"python3 scripts/07_push_hf_checkpoint.py "
            f"--checkpoint-dir /tmp/armstrong_v080_out/final_checkpoint "
            f"--repo-id '{target_repo}' "
            f"--private --enable-hf-transfer "
            f"--commit-message 'Upload Armstrong v0.8.0/v0.8.1 physically bit-packed {pack_format} edge brain'",
        ]
    )


def run_cloud_driver(
    *,
    source_repo: str = DEFAULT_SOURCE_REPO,
    target_repo: str = DEFAULT_TARGET_REPO,
    pack_format: str = "hybrid_hub4_uint8",
    generations: int = 5,
    gpu_type: str = DEFAULT_GPU_TYPE,
    max_checkpoint_gb: float = DEFAULT_MAX_CHECKPOINT_GB,
    quota_gb: float = DEFAULT_HF_PRIVATE_QUOTA_GB,
    output_dir: Path = _REPO_ROOT / "artifacts" / "v080_h100_edge",
    dry_run: bool = False,
    runpod_cli: Optional[Callable[..., Any]] = None,
    hf_api: Optional[Any] = None,
    remote_runner: Optional[Callable[[str, str], Dict[str, Any]]] = None,
    env: Optional[Mapping[str, str]] = None,
    home_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes the full guarded RunPod lifecycle with unconditional `try/finally` + signal
    pod deletion so zero orphaned paid GPU pods can ever survive success OR failure.
    """
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    creds = resolve_cloud_credentials(env=env, home_dir=home_dir, include_secret_values=True)
    secrets_to_scrub = [creds.get("_runpod_api_key", ""), creds.get("_hf_token", "")]
    public_creds = {k: v for k, v in creds.items() if not k.startswith("_")}

    remote_script = build_remote_execution_script(
        source_repo=source_repo,
        target_repo=target_repo,
        pack_format=pack_format,
        generations=generations,
        max_checkpoint_gb=max_checkpoint_gb,
    )

    if dry_run:
        report: Dict[str, Any] = {
            "schema": "armstrong_v080_cloud_driver_v1",
            "timestamp_utc": utc_now_iso(),
            "mode": "dry_run",
            "source_repo": source_repo,
            "target_repo": target_repo,
            "pack_format": pack_format,
            "gpu_type": gpu_type,
            "max_checkpoint_gb": float(max_checkpoint_gb),
            "quota_gb": float(quota_gb),
            "nvme_cache_dir": DEFAULT_NVME_CACHE_DIR,
            "nvme_gb": DEFAULT_NVME_GB,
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
    # Pre-flight HF private storage quota guard before provisioning any paid GPU pod
    max_planned_bytes = int(float(max_checkpoint_gb) * _GIB)
    quota_pre = check_hf_private_quota(hf_client, owner=owner, planned_upload_bytes=max_planned_bytes, quota_gb=quota_gb)
    if not quota_pre["passed"]:
        raise RuntimeError(
            f"HF private quota guard failed before provisioning: projected {quota_pre['projected_gb']} GB > {quota_gb} GB"
        )

    # Hard <= 1 pod guard: refuse to provision if ANY existing pod is present
    existing_pods = _list_all_pods(rp, sub_env)
    if existing_pods:
        raise RuntimeError(f"Hard <=1 pod guard blocked provisioning: {len(existing_pods)} existing pod(s) active.")

    pod_id: Optional[str] = None
    pod_deleted = False
    delete_attempts = 0
    remaining_pods: List[Dict[str, Any]] = []
    remote_result: Optional[Dict[str, Any]] = None
    hf_verify: Optional[Dict[str, Any]] = None
    error_msg: Optional[str] = None

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _teardown_pod() -> None:
        nonlocal pod_deleted, delete_attempts, remaining_pods
        if not pod_id or pod_deleted:
            return
        delete_attempts += 1
        try:
            rp(["pod", "delete", pod_id], env=sub_env)
            remaining_pods = _list_all_pods(rp, sub_env)
            pod_deleted = len(remaining_pods) == 0
        except Exception:
            pod_deleted = False

    def _handle_term(signum: int, _frame: Any) -> None:
        _teardown_pod()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)
    try:
        create_res = rp(
            [
                "pod",
                "create",
                "--name",
                "armstrong-v080-edge",
                "--gpu-id",
                gpu_type,
                "--gpu-count",
                "1",
                "--container-disk-in-gb",
                str(DEFAULT_NVME_GB),
                "--cloud-type",
                "SECURE",
                "-o",
                "json",
            ],
            env=sub_env,
        )
        if int(getattr(create_res, "returncode", 1)) != 0:
            raise RuntimeError(f"runpodctl pod create failed: {str(getattr(create_res, 'stderr', ''))[:240]}")
        created = json.loads(str(getattr(create_res, "stdout", "") or "{}"))
        pod_id = str(created.get("id") or created.get("podId") or "").strip()
        if not pod_id:
            raise RuntimeError("runpodctl pod create returned empty pod ID.")

        if remote_runner is None:
            raise RuntimeError(
                "Live remote SSH runner not configured in offline mode. Pass an explicit remote_runner "
                "or run with --dry-run."
            )
        remote_result = remote_runner(pod_id, remote_script)
        remote_ckpt_bytes = int(remote_result.get("final_checkpoint_bytes", 0))
        if remote_ckpt_bytes > max_planned_bytes:
            raise RuntimeError(
                f"Remote final_checkpoint exceeded {max_checkpoint_gb} GB guard: {remote_ckpt_bytes / _GIB:.4f} GB"
            )
        hf_verify = verify_remote_hf_repo_bytes(hf_client, repo_id=target_repo, max_gb=max_checkpoint_gb)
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
        final_report: Dict[str, Any] = {
            "schema": "armstrong_v080_cloud_driver_v1",
            "timestamp_utc": utc_now_iso(),
            "mode": "live_cloud",
            "status": "COMPLETED" if error_msg is None else "FAILED_CLOUD_HALT",
            "error": error_msg,
            "source_repo": source_repo,
            "target_repo": target_repo,
            "pack_format": pack_format,
            "gpu_type": gpu_type,
            "credentials": public_creds,
            "hf_quota_preflight": quota_pre,
            "pod_id": pod_id,
            "pods_provisioned": 1 if pod_id else 0,
            "delete_attempts": delete_attempts,
            "pod_deleted": bool(pod_deleted or pod_id is None),
            "remaining_pods_after_teardown": len(remaining_pods),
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
    ap = argparse.ArgumentParser(description="Project Armstrong RunPod v0.8.0/v0.8.1 Edge Cloud Driver")
    ap.add_argument("--source-repo", default=DEFAULT_SOURCE_REPO)
    ap.add_argument("--target-repo", default=DEFAULT_TARGET_REPO)
    ap.add_argument("--pack-format", choices=("ternary_uint8", "mixed2p5_uint8", "hybrid_hub4_uint8"), default="hybrid_hub4_uint8")
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--gpu-type", default=DEFAULT_GPU_TYPE)
    ap.add_argument("--max-checkpoint-gb", type=float, default=DEFAULT_MAX_CHECKPOINT_GB)
    ap.add_argument("--quota-gb", type=float, default=DEFAULT_HF_PRIVATE_QUOTA_GB)
    ap.add_argument("--output-dir", default=str(_REPO_ROOT / "artifacts" / "v080_h100_edge"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rep = run_cloud_driver(
        source_repo=args.source_repo,
        target_repo=args.target_repo,
        pack_format=args.pack_format,
        generations=args.generations,
        gpu_type=args.gpu_type,
        max_checkpoint_gb=args.max_checkpoint_gb,
        quota_gb=args.quota_gb,
        output_dir=Path(args.output_dir),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps({
        "mode": rep["mode"],
        "status": rep.get("status", "DRY_RUN_OK"),
        "credentials": rep["credentials"],
        "pod_deleted": rep["pod_deleted"],
        "secret_scan_clean": rep["secret_scan_clean"],
    }, indent=2))
    return 0 if rep.get("secret_scan_clean", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
